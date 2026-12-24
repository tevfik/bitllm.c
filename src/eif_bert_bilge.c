/**
 * @file eif_bert_bilge.c
 * @brief Bilge-embedding-1B encoder for bitllm.c
 *
 * Bilge is a bidirectional Llama block (RMSNorm, GQA, SwiGLU, half-split RoPE with
 * Llama-3 frequency scaling, mean pooling including BOS, L2 normalize). Two formats:
 *   - standard dense GGUF weights (F32 / Q8_0) for the fp32 reference
 *   - NanoQuant low-rank binary linears: y = s_post * (U_bin * (V_bin * (s_pre * x)))
 *     plus a q4g128 token embedding table.
 */
#if defined(__linux__)
#define _GNU_SOURCE
#endif

#include "eif_bert_bilge.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* int8 sign tables for the VNNI / AVX2 int8 activation path:
 * packed bit 0 -> +1, bit 1 -> -1; activations are quantized to u8 s.t. q = round(x/sx) + 128. */
/* (a * b) * c with the intermediate product rounded first, so -ffast-math
 * cannot reassociate the per-output scale into a different rounding order. */
static inline float bilge_mul3(float a, float b, float c)
{
    float bc = b * c;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__("" : "+x"(bc));
#elif defined(__GNUC__) && defined(__aarch64__)
    __asm__("" : "+w"(bc));
#endif
    return a * bc;
}

static int8_t BILGE_S8[256][8] __attribute__((aligned(8)));
static int bilge_signs_ready = 0;
#if defined(EIF_ARCH_X86_64)
static int bilge_has_vnni = 0;
#endif

static void bilge_init_signs(void)
{
    if (bilge_signs_ready) return;
    for (int b = 0; b < 256; b++)
        for (int k = 0; k < 8; k++)
            BILGE_S8[b][k] = ((b >> k) & 1) ? -1 : 1;
#if defined(EIF_ARCH_X86_64) && defined(__GNUC__)
    __builtin_cpu_init();
    bilge_has_vnni = __builtin_cpu_supports("avxvnni") ? 1 : 0;
#endif
    bilge_signs_ready = 1;
}

#if defined(EIF_ARCH_X86_64)
static inline int32_t bilge_hsum_i32(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

#endif /* EIF_ARCH_X86_64 */

/* expand one packed +/-1 row into int8 bytes once per row; returns popcount */
static inline int bilge_expand_row(const uint32_t *w, int nw, int8_t *out)
{
    int ones = 0;
    for (int wi = 0; wi < nw; wi++) {
        uint32_t word = w[wi];
        ones += __builtin_popcount(word);
        int8_t *o = out + (size_t)wi * 32;
        memcpy(o,      BILGE_S8[ word        & 0xFFu], 8);
        memcpy(o + 8,  BILGE_S8[(word >> 8)  & 0xFFu], 8);
        memcpy(o + 16, BILGE_S8[(word >> 16) & 0xFFu], 8);
        memcpy(o + 24, BILGE_S8[(word >> 24) & 0xFFu], 8);
    }
    return ones;
}

#if defined(EIF_ARCH_X86_64)
/* Same result as bilge_expand_row, one 32-byte store per packed word. */
static inline int bilge_expand_row_avx2(const uint32_t *w, int nw, int8_t *out)
{
    int ones = 0;
    for (int wi = 0; wi < nw; wi++) {
        uint32_t word = w[wi];
        ones += __builtin_popcount(word);
        __m128i lo_pair = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i *)BILGE_S8[ word        & 0xFFu]),
            _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 8)  & 0xFFu]));
        __m128i hi_pair = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 16) & 0xFFu]),
            _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 24) & 0xFFu]));
        __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_pair), hi_pair, 1);
        _mm256_storeu_si256((__m256i *)(out + (size_t)wi * 32), v);
    }
    return ones;
}
#endif

#if defined(EIF_ARCH_X86_64)
__attribute__((target("avx2,fma,avxvnni")))
static int32_t bilge_dot_exp_vnni(const int8_t *w, const uint8_t *xq, int nw)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int wi = 0;
    for (; wi + 3 < nw; wi += 4) {
        const uint8_t *x = xq + (size_t)wi * 32;
        const int8_t *s = w + (size_t)wi * 32;
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(x)),      _mm256_loadu_si256((const __m256i *)(s)));
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(x + 32)), _mm256_loadu_si256((const __m256i *)(s + 32)));
        a2 = _mm256_dpbusd_epi32(a2, _mm256_loadu_si256((const __m256i *)(x + 64)), _mm256_loadu_si256((const __m256i *)(s + 64)));
        a3 = _mm256_dpbusd_epi32(a3, _mm256_loadu_si256((const __m256i *)(x + 96)), _mm256_loadu_si256((const __m256i *)(s + 96)));
    }
    for (; wi < nw; wi++) {
        a0 = _mm256_dpbusd_epi32(a0,
            _mm256_loadu_si256((const __m256i *)(xq + (size_t)wi * 32)),
            _mm256_loadu_si256((const __m256i *)(w + (size_t)wi * 32)));
    }
    a0 = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    return bilge_hsum_i32(a0);
}

/* Two packed activation rows against the same expanded weight row. */
__attribute__((target("avx2,fma,avxvnni")))
static void bilge_dot_exp_x2_vnni(const int8_t *w, const uint8_t *x0, const uint8_t *x1, int nw,
                                  int32_t *d0, int32_t *d1)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    int wi = 0;
    for (; wi + 1 < nw; wi += 2) {
        const int8_t *s = w + (size_t)wi * 32;
        const uint8_t *p0 = x0 + (size_t)wi * 32, *p1 = x1 + (size_t)wi * 32;
        __m256i w0 = _mm256_loadu_si256((const __m256i *)s);
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(s + 32));
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)p0), w0);
        b0 = _mm256_dpbusd_epi32(b0, _mm256_loadu_si256((const __m256i *)p1), w0);
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(p0 + 32)), w1);
        b1 = _mm256_dpbusd_epi32(b1, _mm256_loadu_si256((const __m256i *)(p1 + 32)), w1);
    }
    if (wi < nw) {
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)wi * 32));
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(x0 + (size_t)wi * 32)), wv);
        b0 = _mm256_dpbusd_epi32(b0, _mm256_loadu_si256((const __m256i *)(x1 + (size_t)wi * 32)), wv);
    }
    *d0 = bilge_hsum_i32(_mm256_add_epi32(a0, a1));
    *d1 = bilge_hsum_i32(_mm256_add_epi32(b0, b1));
}

/* Four packed activation rows against the same expanded weight row. */
__attribute__((target("avx2,fma,avxvnni")))
static void bilge_dot_exp_x4_vnni(const int8_t *w, const uint8_t *x0, const uint8_t *x1,
                                  const uint8_t *x2, const uint8_t *x3, int nw, int32_t *d)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
    __m256i e0 = _mm256_setzero_si256(), e1 = _mm256_setzero_si256();
    int wi = 0;
    for (; wi + 1 < nw; wi += 2) {
        const int8_t *s = w + (size_t)wi * 32;
        __m256i w0 = _mm256_loadu_si256((const __m256i *)s);
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(s + 32));
        const uint8_t *p;
        p = x0 + (size_t)wi * 32;
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)p), w0);
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(p + 32)), w1);
        p = x1 + (size_t)wi * 32;
        b0 = _mm256_dpbusd_epi32(b0, _mm256_loadu_si256((const __m256i *)p), w0);
        b1 = _mm256_dpbusd_epi32(b1, _mm256_loadu_si256((const __m256i *)(p + 32)), w1);
        p = x2 + (size_t)wi * 32;
        c0 = _mm256_dpbusd_epi32(c0, _mm256_loadu_si256((const __m256i *)p), w0);
        c1 = _mm256_dpbusd_epi32(c1, _mm256_loadu_si256((const __m256i *)(p + 32)), w1);
        p = x3 + (size_t)wi * 32;
        e0 = _mm256_dpbusd_epi32(e0, _mm256_loadu_si256((const __m256i *)p), w0);
        e1 = _mm256_dpbusd_epi32(e1, _mm256_loadu_si256((const __m256i *)(p + 32)), w1);
    }
    if (wi < nw) {
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + (size_t)wi * 32));
        size_t off = (size_t)wi * 32;
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(x0 + off)), wv);
        b0 = _mm256_dpbusd_epi32(b0, _mm256_loadu_si256((const __m256i *)(x1 + off)), wv);
        c0 = _mm256_dpbusd_epi32(c0, _mm256_loadu_si256((const __m256i *)(x2 + off)), wv);
        e0 = _mm256_dpbusd_epi32(e0, _mm256_loadu_si256((const __m256i *)(x3 + off)), wv);
    }
    d[0] = bilge_hsum_i32(_mm256_add_epi32(a0, a1));
    d[1] = bilge_hsum_i32(_mm256_add_epi32(b0, b1));
    d[2] = bilge_hsum_i32(_mm256_add_epi32(c0, c1));
    d[3] = bilge_hsum_i32(_mm256_add_epi32(e0, e1));
}

/* Two weight rows against four packed activation rows: 6 loads / 8 vpdpbusd. */
__attribute__((target("avx2,fma,avxvnni")))
static void bilge_dot_exp_2x4_vnni(const int8_t *wa, const int8_t *wb,
                                   const uint8_t *x0, const uint8_t *x1,
                                   const uint8_t *x2, const uint8_t *x3, int nw,
                                   int32_t *da, int32_t *db)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    __m256i b2 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
    int wi = 0;
    for (; wi + 1 < nw; wi += 2) {
        size_t o0 = (size_t)wi * 32, o1 = o0 + 32;
        __m256i wa0 = _mm256_loadu_si256((const __m256i *)(wa + o0));
        __m256i wb0 = _mm256_loadu_si256((const __m256i *)(wb + o0));
        __m256i wa1 = _mm256_loadu_si256((const __m256i *)(wa + o1));
        __m256i wb1 = _mm256_loadu_si256((const __m256i *)(wb + o1));
        __m256i xv;
        xv = _mm256_loadu_si256((const __m256i *)(x0 + o0));
        a0 = _mm256_dpbusd_epi32(a0, xv, wa0); b0 = _mm256_dpbusd_epi32(b0, xv, wb0);
        xv = _mm256_loadu_si256((const __m256i *)(x1 + o0));
        a1 = _mm256_dpbusd_epi32(a1, xv, wa0); b1 = _mm256_dpbusd_epi32(b1, xv, wb0);
        xv = _mm256_loadu_si256((const __m256i *)(x2 + o0));
        a2 = _mm256_dpbusd_epi32(a2, xv, wa0); b2 = _mm256_dpbusd_epi32(b2, xv, wb0);
        xv = _mm256_loadu_si256((const __m256i *)(x3 + o0));
        a3 = _mm256_dpbusd_epi32(a3, xv, wa0); b3 = _mm256_dpbusd_epi32(b3, xv, wb0);
        xv = _mm256_loadu_si256((const __m256i *)(x0 + o1));
        a0 = _mm256_dpbusd_epi32(a0, xv, wa1); b0 = _mm256_dpbusd_epi32(b0, xv, wb1);
        xv = _mm256_loadu_si256((const __m256i *)(x1 + o1));
        a1 = _mm256_dpbusd_epi32(a1, xv, wa1); b1 = _mm256_dpbusd_epi32(b1, xv, wb1);
        xv = _mm256_loadu_si256((const __m256i *)(x2 + o1));
        a2 = _mm256_dpbusd_epi32(a2, xv, wa1); b2 = _mm256_dpbusd_epi32(b2, xv, wb1);
        xv = _mm256_loadu_si256((const __m256i *)(x3 + o1));
        a3 = _mm256_dpbusd_epi32(a3, xv, wa1); b3 = _mm256_dpbusd_epi32(b3, xv, wb1);
    }
    for (; wi < nw; wi++) {
        size_t off = (size_t)wi * 32;
        __m256i wva = _mm256_loadu_si256((const __m256i *)(wa + off));
        __m256i wvb = _mm256_loadu_si256((const __m256i *)(wb + off));
        __m256i xv;
        xv = _mm256_loadu_si256((const __m256i *)(x0 + off));
        a0 = _mm256_dpbusd_epi32(a0, xv, wva); b0 = _mm256_dpbusd_epi32(b0, xv, wvb);
        xv = _mm256_loadu_si256((const __m256i *)(x1 + off));
        a1 = _mm256_dpbusd_epi32(a1, xv, wva); b1 = _mm256_dpbusd_epi32(b1, xv, wvb);
        xv = _mm256_loadu_si256((const __m256i *)(x2 + off));
        a2 = _mm256_dpbusd_epi32(a2, xv, wva); b2 = _mm256_dpbusd_epi32(b2, xv, wvb);
        xv = _mm256_loadu_si256((const __m256i *)(x3 + off));
        a3 = _mm256_dpbusd_epi32(a3, xv, wva); b3 = _mm256_dpbusd_epi32(b3, xv, wvb);
    }
    da[0] = bilge_hsum_i32(a0); da[1] = bilge_hsum_i32(a1);
    da[2] = bilge_hsum_i32(a2); da[3] = bilge_hsum_i32(a3);
    db[0] = bilge_hsum_i32(b0); db[1] = bilge_hsum_i32(b1);
    db[2] = bilge_hsum_i32(b2); db[3] = bilge_hsum_i32(b3);
}

/* Two weight rows against two packed activation rows. */
__attribute__((target("avx2,fma,avxvnni")))
static void bilge_dot_exp_2x2_vnni(const int8_t *wa, const int8_t *wb,
                                   const uint8_t *x0, const uint8_t *x1, int nw,
                                   int32_t *da, int32_t *db)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    for (int wi = 0; wi < nw; wi++) {
        size_t off = (size_t)wi * 32;
        __m256i wva = _mm256_loadu_si256((const __m256i *)(wa + off));
        __m256i wvb = _mm256_loadu_si256((const __m256i *)(wb + off));
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x0 + off));
        a0 = _mm256_dpbusd_epi32(a0, xv, wva);
        b0 = _mm256_dpbusd_epi32(b0, xv, wvb);
        xv = _mm256_loadu_si256((const __m256i *)(x1 + off));
        a1 = _mm256_dpbusd_epi32(a1, xv, wva);
        b1 = _mm256_dpbusd_epi32(b1, xv, wvb);
    }
    da[0] = bilge_hsum_i32(a0); da[1] = bilge_hsum_i32(a1);
    db[0] = bilge_hsum_i32(b0); db[1] = bilge_hsum_i32(b1);
}

static int32_t bilge_dot_exp_avx2(const int8_t *w, const uint8_t *xq, int nw)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i ones = _mm256_set1_epi16(1);
    int wi = 0;
    for (; wi + 1 < nw; wi += 2) {
        const uint8_t *x = xq + (size_t)wi * 32;
        const int8_t *s = w + (size_t)wi * 32;
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(x)), _mm256_loadu_si256((const __m256i *)(s))), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(x + 32)), _mm256_loadu_si256((const __m256i *)(s + 32))), ones));
    }
    for (; wi < nw; wi++) {
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(xq + (size_t)wi * 32)),
            _mm256_loadu_si256((const __m256i *)(w + (size_t)wi * 32))), ones));
    }
    return bilge_hsum_i32(_mm256_add_epi32(a0, a1));
}
/* Register-only row kernels: expand each packed word straight into a vector
 * register and dot it with the activated row, without writing wbuf. Used for
 * the short-call (query) path where a row is consumed once. */
static inline __m256i bilge_word_signs(uint32_t word)
{
    __m128i lo_pair = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i *)BILGE_S8[ word        & 0xFFu]),
        _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 8)  & 0xFFu]));
    __m128i hi_pair = _mm_unpacklo_epi64(
        _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 16) & 0xFFu]),
        _mm_loadl_epi64((const __m128i *)BILGE_S8[(word >> 24) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo_pair), hi_pair, 1);
}

__attribute__((target("avx2,fma,avxvnni")))
static int32_t bilge_dot_packed_vnni(const uint32_t *w, int nw, const uint8_t *xq)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int ones = 0, wi = 0;
    for (; wi + 3 < nw; wi += 4) {
        uint32_t w0 = w[wi], w1 = w[wi + 1], w2 = w[wi + 2], w3 = w[wi + 3];
        ones += __builtin_popcount(w0) + __builtin_popcount(w1)
              + __builtin_popcount(w2) + __builtin_popcount(w3);
        const uint8_t *x = xq + (size_t)wi * 32;
        a0 = _mm256_dpbusd_epi32(a0, _mm256_loadu_si256((const __m256i *)(x)),      bilge_word_signs(w0));
        a1 = _mm256_dpbusd_epi32(a1, _mm256_loadu_si256((const __m256i *)(x + 32)), bilge_word_signs(w1));
        a2 = _mm256_dpbusd_epi32(a2, _mm256_loadu_si256((const __m256i *)(x + 64)), bilge_word_signs(w2));
        a3 = _mm256_dpbusd_epi32(a3, _mm256_loadu_si256((const __m256i *)(x + 96)), bilge_word_signs(w3));
    }
    for (; wi < nw; wi++) {
        ones += __builtin_popcount(w[wi]);
        a0 = _mm256_dpbusd_epi32(a0,
            _mm256_loadu_si256((const __m256i *)(xq + (size_t)wi * 32)), bilge_word_signs(w[wi]));
    }
    a0 = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    return bilge_hsum_i32(a0) - 128 * (nw * 32 - 2 * ones);
}

__attribute__((target("avx2,fma")))
static int32_t bilge_dot_packed_avx2(const uint32_t *w, int nw, const uint8_t *xq)
{
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i ones16 = _mm256_set1_epi16(1);
    int ones = 0, wi = 0;
    for (; wi + 1 < nw; wi += 2) {
        uint32_t w0 = w[wi], w1 = w[wi + 1];
        ones += __builtin_popcount(w0) + __builtin_popcount(w1);
        const uint8_t *x = xq + (size_t)wi * 32;
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(x)), bilge_word_signs(w0)), ones16));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(x + 32)), bilge_word_signs(w1)), ones16));
    }
    for (; wi < nw; wi++) {
        ones += __builtin_popcount(w[wi]);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(
            _mm256_loadu_si256((const __m256i *)(xq + (size_t)wi * 32)),
            bilge_word_signs(w[wi])), ones16));
    }
    return bilge_hsum_i32(_mm256_add_epi32(a0, a1)) - 128 * (nw * 32 - 2 * ones);
}
#endif /* EIF_ARCH_X86_64 */

__attribute__((unused)) static int32_t bilge_dot_packed_scalar(const uint32_t *w, int nw, const uint8_t *xq)
{
    int32_t acc = 0;
    for (int wi = 0; wi < nw; wi++) {
        uint32_t word = w[wi];
        int32_t base = wi * 32;
        for (int b = 0; b < 32; b++) {
            int32_t x = (int32_t)xq[base + b] - 128;
            acc += ((word >> b) & 1u) ? -x : x;
        }
    }
    return acc;
}

static inline int32_t bilge_dot_packed(const uint32_t *w, int nw, const uint8_t *xq)
{
#if defined(EIF_ARCH_X86_64)
    if (bilge_has_vnni) return bilge_dot_packed_vnni(w, nw, xq);
    return bilge_dot_packed_avx2(w, nw, xq);
#else
    return bilge_dot_packed_scalar(w, nw, xq);
#endif
}


__attribute__((unused)) static int32_t bilge_dot_exp_scalar(const int8_t *w, const uint8_t *xq, int nw)
{
    /* Unsigned activations, like the VNNI/AVX2 kernels: the caller subtracts
     * corr = 128 * sum(w) = 128 * (in - 2 * ones). */
    int32_t acc = 0;
    int n = nw * 32;
    for (int i = 0; i < n; i++) acc += (int32_t)w[i] * (int32_t)xq[i];
    return acc;
}

static inline int32_t bilge_dot_exp(const int8_t *w, const uint8_t *xq, int nw)
{
#if defined(EIF_ARCH_X86_64)
    if (bilge_has_vnni) return bilge_dot_exp_vnni(w, xq, nw);
    return bilge_dot_exp_avx2(w, xq, nw);
#else
    return bilge_dot_exp_scalar(w, xq, nw);
#endif
}

static void bilge_rmsnorm(float *out, const float *in, const float *w, int n, float eps)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += in[i] * in[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = in[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = in[i] * inv;
    }
}

static void bilge_rope(float *vec, int T, int n_heads, int head_dim, const float *inv_freq)
{
    int stride = n_heads * head_dim;
    int half = head_dim / 2;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < n_heads; h++) {
            float *v = vec + (size_t)t * stride + (size_t)h * head_dim;
            for (int i = 0; i < half; i++) {
                float angle = (float)t * inv_freq[i];
                float cs = cosf(angle), sn = sinf(angle);
                float x0 = v[i], x1 = v[i + half];
                v[i] = x0 * cs - x1 * sn;
                v[i + half] = x1 * cs + x0 * sn;
            }
        }
    }
}

/* y = s_post * (U_bin * (V_bin * (s_pre * x))) with per-token int8 activations
 * and int8 dot products against the packed +/-1 weights. */
static void bilge_nq_linear(float *Y, const float *X, int T, const bilge_nq_lin_t *L,
                            uint8_t *q1, float *s1, uint8_t *q2, float *s2, float *mid)
{
    int in = L->in, out = L->out, rank = L->rank;
    /* One parallel region for the whole layer: the four stages run in order
     * with implicit worksharing barriers, instead of spawning a team for each
     * stage. Short calls fuse expansion into the dot; longer calls expand each
     * row once into wbuf and reuse it across tokens. */
    const int fused = (T <= 2);

    #pragma omp parallel
    {
        int8_t wbuf[2][BILGE_MAX_ROW];

        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            const float *x = X + (size_t)t * in;
            float mx = 0.0f;
            for (int d = 0; d < in; d++) {
                float v = x[d] * L->scale_pre[d];
                float a = fabsf(v);
                if (a > mx) mx = a;
            }
            float inv = mx > 1e-20f ? 127.0f / mx : 0.0f;
            s1[t] = mx > 1e-20f ? mx / 127.0f : 1.0f;
            uint8_t *q = q1 + (size_t)t * in;
            for (int d = 0; d < in; d++) {
                float v = x[d] * L->scale_pre[d] * inv;
                int qi = (int)lrintf(v);
                if (qi < -127) qi = -127;
                else if (qi > 127) qi = 127;
                q[d] = (uint8_t)(qi + 128);
            }
        }

        #pragma omp for schedule(static)
        for (int r = 0; r < rank; r += 2) {
            const uint32_t *vrow = L->V + (size_t)r * L->words_in;
            if (fused) {
                for (int rr = r; rr < rank && rr < r + 2; rr++) {
                    const uint32_t *row = L->V + (size_t)rr * L->words_in;
                    for (int t = 0; t < T; t++) {
                        int32_t d = bilge_dot_packed(row, L->words_in, q1 + (size_t)t * in);
                        mid[(size_t)t * rank + rr] = (float)d * s1[t];
                    }
                }
            } else {
#if defined(EIF_ARCH_X86_64)
                if (bilge_has_vnni && r + 1 < rank) {
                    const uint32_t *vrow0 = L->V + (size_t)r * L->words_in;
                    const uint32_t *vrow1 = vrow0 + L->words_in;
                    int ones0 = bilge_expand_row_avx2(vrow0, L->words_in, wbuf[0]);
                    int ones1 = bilge_expand_row_avx2(vrow1, L->words_in, wbuf[1]);
                    int32_t corr0 = 128 * (in - 2 * ones0);
                    int32_t corr1 = 128 * (in - 2 * ones1);
                    int t = 0;
                    while (t + 3 < T) {
                        int32_t da[4], db[4];
                        bilge_dot_exp_2x4_vnni(wbuf[0], wbuf[1], q1 + (size_t)t * in,
                                               q1 + (size_t)(t + 1) * in, q1 + (size_t)(t + 2) * in,
                                               q1 + (size_t)(t + 3) * in, L->words_in, da, db);
                        for (int k = 0; k < 4; k++) {
                            mid[(size_t)(t + k) * rank + r] = (float)(da[k] - corr0) * s1[t + k];
                            mid[(size_t)(t + k) * rank + r + 1] = (float)(db[k] - corr1) * s1[t + k];
                        }
                        t += 4;
                    }
                    if (t + 1 < T) {
                        int32_t da[2], db[2];
                        bilge_dot_exp_2x2_vnni(wbuf[0], wbuf[1], q1 + (size_t)t * in,
                                               q1 + (size_t)(t + 1) * in, L->words_in, da, db);
                        mid[(size_t)t * rank + r] = (float)(da[0] - corr0) * s1[t];
                        mid[(size_t)t * rank + r + 1] = (float)(db[0] - corr1) * s1[t];
                        mid[(size_t)(t + 1) * rank + r] = (float)(da[1] - corr0) * s1[t + 1];
                        mid[(size_t)(t + 1) * rank + r + 1] = (float)(db[1] - corr1) * s1[t + 1];
                        t += 2;
                    }
                    for (; t < T; t++) {
                        int32_t d0 = bilge_dot_exp(wbuf[0], q1 + (size_t)t * in, L->words_in) - corr0;
                        int32_t d1 = bilge_dot_exp(wbuf[1], q1 + (size_t)t * in, L->words_in) - corr1;
                        mid[(size_t)t * rank + r] = (float)d0 * s1[t];
                        mid[(size_t)t * rank + r + 1] = (float)d1 * s1[t];
                    }
                } else if (bilge_has_vnni) {
                    int ones = bilge_expand_row_avx2(vrow, L->words_in, wbuf[0]);
                    int32_t corr = 128 * (in - 2 * ones);
                    int t = 0;
                    while (t + 3 < T) {
                        int32_t d[4];
                        bilge_dot_exp_x4_vnni(wbuf[0], q1 + (size_t)t * in, q1 + (size_t)(t + 1) * in,
                                              q1 + (size_t)(t + 2) * in, q1 + (size_t)(t + 3) * in,
                                              L->words_in, d);
                        for (int k = 0; k < 4; k++)
                            mid[(size_t)(t + k) * rank + r] = (float)(d[k] - corr) * s1[t + k];
                        t += 4;
                    }
                    if (t + 1 < T) {
                        int32_t d0, d1;
                        bilge_dot_exp_x2_vnni(wbuf[0], q1 + (size_t)t * in, q1 + (size_t)(t + 1) * in,
                                              L->words_in, &d0, &d1);
                        mid[(size_t)t * rank + r] = (float)(d0 - corr) * s1[t];
                        mid[(size_t)(t + 1) * rank + r] = (float)(d1 - corr) * s1[t + 1];
                        t += 2;
                    }
                    if (t < T)
                        mid[(size_t)t * rank + r] = (float)(bilge_dot_exp(wbuf[0], q1 + (size_t)t * in, L->words_in) - corr) * s1[t];
                } else
#endif
                {
                    for (int rr = r; rr < rank && rr < r + 2; rr++) {
                        const uint32_t *row = L->V + (size_t)rr * L->words_in;
                        int ones = bilge_expand_row(row, L->words_in, wbuf[0]);
                        int32_t corr = 128 * (in - 2 * ones);
                        for (int t = 0; t < T; t++) {
                            int32_t d = bilge_dot_exp(wbuf[0], q1 + (size_t)t * in, L->words_in) - corr;
                            mid[(size_t)t * rank + rr] = (float)d * s1[t];
                        }
                    }
                }
            }
        }

        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            const float *m = mid + (size_t)t * rank;
            float mx = 0.0f;
            for (int r = 0; r < rank; r++) {
                float a = fabsf(m[r]);
                if (a > mx) mx = a;
            }
            float inv = mx > 1e-20f ? 127.0f / mx : 0.0f;
            s2[t] = mx > 1e-20f ? mx / 127.0f : 1.0f;
            uint8_t *q = q2 + (size_t)t * rank;
            for (int r = 0; r < rank; r++) {
                int qi = (int)lrintf(m[r] * inv);
                if (qi < -127) qi = -127;
                else if (qi > 127) qi = 127;
                q[r] = (uint8_t)(qi + 128);
            }
        }

        #pragma omp for schedule(static)
        for (int o = 0; o < out; o += 2) {
            const uint32_t *urow = L->U + (size_t)o * L->words_rank;
            float sp = L->scale_post[o];
            if (fused) {
                for (int oo = o; oo < out && oo < o + 2; oo++) {
                    const uint32_t *row = L->U + (size_t)oo * L->words_rank;
                    float spo = L->scale_post[oo];
                    for (int t = 0; t < T; t++) {
                        int32_t d = bilge_dot_packed(row, L->words_rank, q2 + (size_t)t * rank);
                        Y[(size_t)t * out + oo] = bilge_mul3(spo, s2[t], (float)d);
                    }
                }
            } else {
#if defined(EIF_ARCH_X86_64)
                if (bilge_has_vnni && o + 1 < out) {
                    const uint32_t *urow0 = L->U + (size_t)o * L->words_rank;
                    const uint32_t *urow1 = urow0 + L->words_rank;
                    int ones0 = bilge_expand_row_avx2(urow0, L->words_rank, wbuf[0]);
                    int ones1 = bilge_expand_row_avx2(urow1, L->words_rank, wbuf[1]);
                    int32_t corr0 = 128 * (rank - 2 * ones0);
                    int32_t corr1 = 128 * (rank - 2 * ones1);
                    float sp1 = L->scale_post[o + 1];
                    int t = 0;
                    while (t + 3 < T) {
                        int32_t da[4], db[4];
                        bilge_dot_exp_2x4_vnni(wbuf[0], wbuf[1], q2 + (size_t)t * rank,
                                               q2 + (size_t)(t + 1) * rank, q2 + (size_t)(t + 2) * rank,
                                               q2 + (size_t)(t + 3) * rank, L->words_rank, da, db);
                        for (int k = 0; k < 4; k++) {
                            Y[(size_t)(t + k) * out + o] = bilge_mul3(sp, s2[t + k], (float)(da[k] - corr0));
                            Y[(size_t)(t + k) * out + o + 1] = bilge_mul3(sp1, s2[t + k], (float)(db[k] - corr1));
                        }
                        t += 4;
                    }
                    if (t + 1 < T) {
                        int32_t da[2], db[2];
                        bilge_dot_exp_2x2_vnni(wbuf[0], wbuf[1], q2 + (size_t)t * rank,
                                               q2 + (size_t)(t + 1) * rank, L->words_rank, da, db);
                        Y[(size_t)t * out + o] = bilge_mul3(sp, s2[t], (float)(da[0] - corr0));
                        Y[(size_t)t * out + o + 1] = bilge_mul3(sp1, s2[t], (float)(db[0] - corr1));
                        Y[(size_t)(t + 1) * out + o] = bilge_mul3(sp, s2[t + 1], (float)(da[1] - corr0));
                        Y[(size_t)(t + 1) * out + o + 1] = bilge_mul3(sp1, s2[t + 1], (float)(db[1] - corr1));
                        t += 2;
                    }
                    for (; t < T; t++) {
                        int32_t d0 = bilge_dot_exp(wbuf[0], q2 + (size_t)t * rank, L->words_rank) - corr0;
                        int32_t d1 = bilge_dot_exp(wbuf[1], q2 + (size_t)t * rank, L->words_rank) - corr1;
                        Y[(size_t)t * out + o] = bilge_mul3(sp, s2[t], (float)d0);
                        Y[(size_t)t * out + o + 1] = bilge_mul3(sp1, s2[t], (float)d1);
                    }
                } else if (bilge_has_vnni) {
                    int ones = bilge_expand_row_avx2(urow, L->words_rank, wbuf[0]);
                    int32_t corr = 128 * (rank - 2 * ones);
                    int t = 0;
                    while (t + 3 < T) {
                        int32_t d[4];
                        bilge_dot_exp_x4_vnni(wbuf[0], q2 + (size_t)t * rank, q2 + (size_t)(t + 1) * rank,
                                              q2 + (size_t)(t + 2) * rank, q2 + (size_t)(t + 3) * rank,
                                              L->words_rank, d);
                        for (int k = 0; k < 4; k++)
                            Y[(size_t)(t + k) * out + o] = bilge_mul3(sp, s2[t + k], (float)(d[k] - corr));
                        t += 4;
                    }
                    if (t + 1 < T) {
                        int32_t d0, d1;
                        bilge_dot_exp_x2_vnni(wbuf[0], q2 + (size_t)t * rank, q2 + (size_t)(t + 1) * rank,
                                              L->words_rank, &d0, &d1);
                        Y[(size_t)t * out + o] = bilge_mul3(sp, s2[t], (float)(d0 - corr));
                        Y[(size_t)(t + 1) * out + o] = bilge_mul3(sp, s2[t + 1], (float)(d1 - corr));
                        t += 2;
                    }
                    if (t < T)
                        Y[(size_t)t * out + o] = bilge_mul3(sp, s2[t], (float)(bilge_dot_exp(wbuf[0], q2 + (size_t)t * rank, L->words_rank) - corr));
                } else
#endif
                {
                    for (int oo = o; oo < out && oo < o + 2; oo++) {
                        const uint32_t *row = L->U + (size_t)oo * L->words_rank;
                        float spo = L->scale_post[oo];
                        int ones = bilge_expand_row(row, L->words_rank, wbuf[0]);
                        int32_t corr = 128 * (rank - 2 * ones);
                        for (int t = 0; t < T; t++) {
                            int32_t d = bilge_dot_exp(wbuf[0], q2 + (size_t)t * rank, L->words_rank) - corr;
                            Y[(size_t)t * out + oo] = bilge_mul3(spo, s2[t], (float)d);
                        }
                    }
                }
            }
        }
    }
}

static void bilge_linear(eif_bilge_model_t *m, float *Y, const float *X, int T,
                         const bilge_nq_lin_t *nq, const void *dense,
                         int rows, int cols,
                         uint8_t *q1, float *s1, uint8_t *q2, float *s2, float *mid)
{
    if (m->nq) {
        bilge_nq_linear(Y, X, T, nq, q1, s1, q2, s2, mid);
    } else {
        bert_gemm(Y, dense, NULL, X, NULL, T, rows, cols, m->dense_qtype);
    }
}

/* A norm vector of the hidden width, NULL when it is absent or too short. */
static const float *bilge_norm(const gguf_tensor_desc_t *tdescs, int n_tensors, const uint8_t *data_start, const char *name, int dim)
{
    const gguf_tensor_desc_t *t = gguf_find_desc(tdescs, (uint64_t)n_tensors, name);
    return t && bert_tensor_covers(t, GGUF_TYPE_F32, (uint64_t)dim) ? (const float *)(data_start + t->offset) : NULL;
}

int eif_bilge_bind(eif_bert_t *bert, const gguf_tensor_desc_t *tdescs, int n_tensors, const uint8_t *data_start)
{
    int dim = bert->config.dim;
    int inter_dim = bert->config.intermediate_dim;
    int n_layers = bert->config.n_layers;
    int n_heads = bert->config.n_heads;
    int n_kv = bert->config.n_kv_heads > 0 ? bert->config.n_kv_heads : n_heads;
    if (n_layers <= 0 || n_layers > BILGE_MAX_LAYERS || dim <= 0 || inter_dim <= 0 || n_heads <= 0 || (dim % n_heads) != 0) {
        fprintf(stderr, "eif_bilge: bad model dims (layers=%d dim=%d ff=%d heads=%d)\n", n_layers, dim, inter_dim, n_heads);
        return -10;
    }
    int head_dim = dim / n_heads;
    if (head_dim > 2 * (int)(sizeof(((eif_bilge_model_t *)0)->inv_freq) / sizeof(float)) || n_kv > n_heads || n_heads % n_kv != 0) {
        fprintf(stderr, "eif_bilge: unsupported head layout (heads=%d kv=%d head dim=%d)\n", n_heads, n_kv, head_dim);
        return -10;
    }
    bilge_init_signs();
    eif_bilge_model_t *m = (eif_bilge_model_t *)calloc(1, sizeof(*m));
    if (!m) return -8;
    m->n_layers = n_layers; m->dim = dim; m->inter_dim = inter_dim;
    m->n_heads = n_heads; m->n_kv = n_kv; m->head_dim = head_dim;

    char name[128];
    m->out_norm = bilge_norm(tdescs, n_tensors, data_start, "output_norm.weight", dim);
    if (!m->out_norm) { fprintf(stderr, "eif_bilge: missing or short output_norm.weight\n"); free(m); return -10; }
    for (int l = 0; l < n_layers; l++) {
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", l);
        m->attn_norm[l] = bilge_norm(tdescs, n_tensors, data_start, name, dim);
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", l);
        m->ffn_norm[l] = bilge_norm(tdescs, n_tensors, data_start, name, dim);
        if (!m->attn_norm[l] || !m->ffn_norm[l]) {
            fprintf(stderr, "eif_bilge: missing or short norm weights in layer %d\n", l);
            free(m); return -10;
        }
    }

    /* embedding table */
    uint32_t et = 0; uint64_t e0 = 0, e1 = 0;
    const void *e = find_gguf_tensor_dims(tdescs, n_tensors, data_start, "token_embd.q4_packed", &et, &e0, &e1);
    if (e) {
        uint32_t st = 0, mt = 0; uint64_t s0 = 0, s1 = 0, m0 = 0, m1 = 0;
        const void *sc = find_gguf_tensor_dims(tdescs, n_tensors, data_start, "token_embd.q4_scale", &st, &s0, &s1);
        const void *mn = find_gguf_tensor_dims(tdescs, n_tensors, data_start, "token_embd.q4_min", &mt, &m0, &m1);
        if (!sc || !mn || st != 0 || mt != 0 || et != 0 || dim % 128 != 0 || e0 * 4 != (uint64_t)dim / 2 ||
            s0 * s1 < e1 * (uint64_t)(dim / 128) || m0 * m1 < e1 * (uint64_t)(dim / 128)) {
            fprintf(stderr, "eif_bilge: malformed q4 embedding tensors\n");
            free(m); return -10;
        }
        m->emb_mode = 3; m->emb_data = e;
        m->emb_scale = (const float *)sc;
        m->emb_min = (const float *)mn;
    } else {
        e = find_gguf_tensor_dims(tdescs, n_tensors, data_start, "token_embd.weight", &et, &e0, &e1);
        if (!e || (et != 0 && et != 8) || e0 != (uint64_t)dim || (et == 8 && dim % 32 != 0)) {
            fprintf(stderr, "eif_bilge: missing or unsupported token embedding (type %u)\n", et);
            free(m); return -10;
        }
        m->emb_mode = (et == 8) ? 2 : 0;
        m->emb_data = e;
    }
    if (e1 == 0 || e1 > INT32_MAX) { fprintf(stderr, "eif_bilge: the token embedding is empty\n"); free(m); return -10; }
    bert->config.vocab_size = (int)e1; /* rows of the table: bounds the token ids */

    /* columns and rows of attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down */
    const int kv_dim = n_kv * head_dim;
    const int cols[7] = {dim, dim, dim, dim, dim, dim, inter_dim};
    const int rows[7] = {dim, kv_dim, kv_dim, dim, inter_dim, inter_dim, dim};

    /* dense or NanoQuant linears? */
    snprintf(name, sizeof(name), "blk.0.attn_q.V");
    int has_nq = find_gguf_tensor(tdescs, n_tensors, data_start, name, NULL) != NULL;
    m->nq = has_nq;
    if (has_nq) {
        const char *suf[7] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
        bilge_nq_lin_t *dst[7] = {m->nq_q, m->nq_k, m->nq_v, m->nq_o, m->nq_gate, m->nq_up, m->nq_down};
        for (int l = 0; l < n_layers; l++) {
            for (int k = 0; k < 7; k++) {
                uint32_t vt = 0, ut = 0, pt = 0, ot = 0;
                uint64_t ne0 = 0, ne1 = 0, ue0 = 0, ue1 = 0, pe0 = 0, oe0 = 0;
                snprintf(name, sizeof(name), "blk.%d.%s.V", l, suf[k]);
                const void *vp = find_gguf_tensor_dims(tdescs, n_tensors, data_start, name, &vt, &ne0, &ne1);
                snprintf(name, sizeof(name), "blk.%d.%s.U", l, suf[k]);
                const void *up = find_gguf_tensor_dims(tdescs, n_tensors, data_start, name, &ut, &ue0, &ue1);
                snprintf(name, sizeof(name), "blk.%d.%s.scale_pre", l, suf[k]);
                const void *pp = find_gguf_tensor_dims(tdescs, n_tensors, data_start, name, &pt, &pe0, NULL);
                snprintf(name, sizeof(name), "blk.%d.%s.scale_post", l, suf[k]);
                const void *op = find_gguf_tensor_dims(tdescs, n_tensors, data_start, name, &ot, &oe0, NULL);
                if (!vp || !up || !pp || !op || vt != 0 || ut != 0 || pt != 0 || ot != 0) {
                    fprintf(stderr, "eif_bilge: missing NanoQuant tensors for layer %d %s\n", l, suf[k]);
                    free(m); return -10;
                }
                if (pe0 != (uint64_t)cols[k] || ue1 != (uint64_t)rows[k] || pe0 > BILGE_MAX_ROW || ne1 == 0 || ne1 > BILGE_MAX_ROW ||
                    ne0 > BILGE_MAX_ROW || ue0 > BILGE_MAX_ROW || oe0 != ue1) {
                    fprintf(stderr, "eif_bilge: NanoQuant tensors of layer %d %s do not fit the model\n", l, suf[k]);
                    free(m); return -10;
                }
                bilge_nq_lin_t *L = &dst[k][l];
                L->words_in = (int)ne0;
                L->rank = (int)ne1;
                L->out = (int)ue1;
                L->words_rank = (int)ue0;
                L->in = (int)pe0;
                if (L->in != L->words_in * 32 || L->words_rank * 32 != L->rank || L->out != (int)oe0) {
                    fprintf(stderr, "eif_bilge: inconsistent NanoQuant shapes layer %d %s (in=%d Vwords=%d rank=%d rankwords=%d out=%d)\n",
                            l, suf[k], L->in, L->words_in, L->rank, L->words_rank, L->out);
                    free(m); return -10;
                }
                L->V = (const uint32_t *)vp;
                L->U = (const uint32_t *)up;
                L->scale_pre = (const float *)pp;
                L->scale_post = (const float *)op;
            }
        }
    } else {
        const char *suf[7] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
        const void **dst[7] = {m->q_w, m->k_w, m->v_w, m->o_w, m->gate_w, m->up_w, m->down_w};
        int qtype = -1;
        for (int l = 0; l < n_layers; l++) {
            for (int k = 0; k < 7; k++) {
                uint32_t t = 0;
                snprintf(name, sizeof(name), "blk.%d.%s.weight", l, suf[k]);
                const void *p = find_gguf_tensor(tdescs, n_tensors, data_start, name, &t);
                if (!p || (t != 0 && t != 8)) {
                    fprintf(stderr, "eif_bilge: missing/unsupported weight blk.%d.%s.weight (type %u)\n", l, suf[k], t);
                    free(m); return -10;
                }
                if (!bert_tensor_covers(gguf_find_desc(tdescs, (uint64_t)n_tensors, name), t, (uint64_t)cols[k] * (uint64_t)rows[k]) ||
                    (t == 8 && cols[k] % 32 != 0)) {
                    fprintf(stderr, "eif_bilge: %s is smaller than the model configuration needs\n", name);
                    free(m); return -10;
                }
                int qt = (t == 8) ? 2 : 0;
                if (qtype < 0) qtype = qt;
                else if (qtype != qt) { fprintf(stderr, "eif_bilge: mixed weight types are not supported\n"); free(m); return -10; }
                dst[k][l] = p;
            }
        }
        m->dense_qtype = qtype;
    }

    /* Llama-3 RoPE frequency scaling: theta 500000, factor 32, low 1, high 4, orig_max 8192 */
    {
        float theta = bert->config.rope_freq_base > 0.0f ? bert->config.rope_freq_base : 500000.0f;
        float factor = bert->config.rope_scale_factor > 0.0f ? bert->config.rope_scale_factor : 1.0f;
        float low_freq = bert->config.rope_low_freq > 0.0f ? bert->config.rope_low_freq : 1.0f;
        float high_freq = bert->config.rope_high_freq > 0.0f ? bert->config.rope_high_freq : 4.0f;
        float orig_max = bert->config.rope_orig_max > 0.0f ? bert->config.rope_orig_max : 8192.0f;
        int half = head_dim / 2;
        float low_wl = orig_max / low_freq;
        float high_wl = orig_max / high_freq;
        for (int i = 0; i < half; i++) {
            float inv = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            if (factor > 1.0f) {
                float wavelen = 2.0f * 3.14159265358979323846f / inv;
                if (wavelen > low_wl) inv = inv / factor;
                else if (wavelen >= high_wl) {
                    float smooth = (orig_max / wavelen - low_freq) / (high_freq - low_freq);
                    inv = (1.0f - smooth) * inv / factor + smooth * inv;
                }
            }
            m->inv_freq[i] = inv;
        }
    }

    bert->bilge = m;
    return 0;
}

void eif_bilge_free(eif_bert_t *bert)
{
    if (!bert) return;
    if (bert->bilge) { eif_bilge_gpu_release((eif_bilge_model_t *)bert->bilge); free(bert->bilge); bert->bilge = NULL; }
}

void eif_bilge_embed_tokens_cpu(const eif_bilge_model_t *m, const int32_t *tokens, int T, int vocab_size, float *X)
{
    int dim = m->dim;
    int blocks = dim / 32;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        int tid = tokens[t];
        if (tid < 0 || tid >= vocab_size) tid = 0;
        float *x = X + (size_t)t * dim;
        if (m->emb_mode == 0) {
            memcpy(x, (const float *)m->emb_data + (size_t)tid * dim, (size_t)dim * sizeof(float));
        } else if (m->emb_mode == 2) {
            const uint8_t *row = (const uint8_t *)m->emb_data + (size_t)tid * (size_t)blocks * 34;
            for (int b = 0; b < blocks; b++) {
                const uint8_t *blk = row + (size_t)b * 34;
                uint16_t sh; memcpy(&sh, blk, 2);
                float sc = fp16_to_fp32(sh);
                const int8_t *q = (const int8_t *)(blk + 2);
                for (int c = 0; c < 32; c++) x[b * 32 + c] = (float)q[c] * sc;
            }
        } else {
            /* q4g128: packed nibbles [vocab, dim/2], scale/min [vocab, 16] f32 */
            const uint8_t *row = (const uint8_t *)m->emb_data + (size_t)tid * (size_t)(dim / 2);
            int groups = dim / 128;
            const float *sc = m->emb_scale + (size_t)tid * groups;
            const float *mn = m->emb_min + (size_t)tid * groups;
            for (int g = 0; g < groups; g++) {
                float s = sc[g], o = mn[g];
                const uint8_t *p = row + (size_t)g * 64;
                float *out = x + (size_t)g * 128;
                for (int i = 0; i < 128; i++) {
                    uint8_t byte = p[i >> 1];
                    int q = (i & 1) ? (byte >> 4) : (byte & 0x0F);
                    out[i] = (float)q * s + o;
                }
            }
        }
    }
}

int eif_bilge_embed(eif_bert_t *bert, const char *text, float *out_embedding)
{
    if (!bert || !bert->is_initialized || !text || !out_embedding) return -1;
    eif_bilge_model_t *m = (eif_bilge_model_t *)bert->bilge;
    if (!m) return -1;
    int dim = m->dim, inter = m->inter_dim, n_layers = m->n_layers;
    int n_heads = m->n_heads, n_kv = m->n_kv, hd = m->head_dim;
    int kv_dim = n_kv * hd;
    float eps = bert->config.norm_eps > 0.0f ? bert->config.norm_eps : 1e-5f;

    int max_tokens = bert_token_cap(bert);
    int32_t *tokens = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    if (!tokens) return -1;
    int T = eif_bert_tokenize(bert, text, tokens, max_tokens);
    if (T <= 0) { free(tokens); return -2; }

    if (eif_bilge_gpu_try(bert, m, tokens, T, out_embedding)) { free(tokens); return 0; }

    float *X = bert->scratch_seq_x;
    float *XB = bert->scratch_seq_xb;
    float *Q = bert->scratch_q;
    float *K = bert->scratch_k;
    float *V = bert->scratch_v;
    float *H = bert->scratch_inter;                 /* [T, inter] x 2 */
    float *GATE = H + (size_t)T * inter;
    float *PROJ = bert->scratch_proj;

    int known = bert->vocab.vocab_size < bert->config.vocab_size ? bert->vocab.vocab_size : bert->config.vocab_size;
    eif_bilge_embed_tokens_cpu(m, tokens, T, known, X);
    free(tokens);

    int max_in = dim > inter ? dim : inter;
    int max_rank = 1;
    if (m->nq) {
        const bilge_nq_lin_t *all[7] = {m->nq_q, m->nq_k, m->nq_v, m->nq_o, m->nq_gate, m->nq_up, m->nq_down};
        for (int k = 0; k < 7; k++)
            for (int l = 0; l < n_layers; l++)
                if (all[k][l].rank > max_rank) max_rank = all[k][l].rank;
    }
    uint8_t *Q1 = m->nq ? (uint8_t *)malloc((size_t)T * (size_t)max_in) : NULL;
    uint8_t *Q2 = m->nq ? (uint8_t *)malloc((size_t)T * (size_t)max_rank) : NULL;
    float *S1 = m->nq ? (float *)malloc((size_t)T * sizeof(float)) : NULL;
    float *S2 = m->nq ? (float *)malloc((size_t)T * sizeof(float)) : NULL;
    float *MID = m->nq ? (float *)malloc((size_t)T * (size_t)max_rank * sizeof(float)) : NULL;
    if (m->nq && (!Q1 || !Q2 || !S1 || !S2 || !MID)) { free(Q1); free(Q2); free(S1); free(S2); free(MID); return -8; }

    float attn_scale = 1.0f / sqrtf((float)hd);
    int kv_group = n_heads / n_kv;

    for (int l = 0; l < n_layers; l++) {
        /* 1. attention block: pre-attn RMSNorm */
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++)
            bilge_rmsnorm(XB + (size_t)t * dim, X + (size_t)t * dim, m->attn_norm[l], dim, eps);

        bilge_linear(m, Q, XB, T, &m->nq_q[l], m->q_w[l], dim, dim, Q1, S1, Q2, S2, MID);
        bilge_linear(m, K, XB, T, &m->nq_k[l], m->k_w[l], kv_dim, dim, Q1, S1, Q2, S2, MID);
        bilge_linear(m, V, XB, T, &m->nq_v[l], m->v_w[l], kv_dim, dim, Q1, S1, Q2, S2, MID);

        bilge_rope(Q, T, n_heads, hd, m->inv_freq);
        bilge_rope(K, T, n_kv, hd, m->inv_freq);

        /* 2. bidirectional GQA attention: softmax over all T positions, per (t, head) */
        #pragma omp parallel
        {
            float *scores = (float *)malloc((size_t)T * sizeof(float));
            if (scores) {
                #pragma omp for schedule(dynamic, 1)
                for (int th = 0; th < T * n_heads; th++) {
                    int t = th / n_heads, h = th % n_heads;
                    int kvh = h / kv_group;
                    const float *q = Q + (size_t)t * dim + (size_t)h * hd;
                    float *out = PROJ + (size_t)t * dim + (size_t)h * hd;
                    float mx = -1e30f;
                    for (int j = 0; j < T; j++) {
                        const float *k = K + (size_t)j * kv_dim + (size_t)kvh * hd;
                        float s = 0.0f;
                        for (int d = 0; d < hd; d++) s += q[d] * k[d];
                        s *= attn_scale;
                        scores[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int j = 0; j < T; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                    float inv_sum = 1.0f / sum;
                    for (int d = 0; d < hd; d++) out[d] = 0.0f;
                    for (int j = 0; j < T; j++) {
                        float wgt = scores[j] * inv_sum;
                        const float *v = V + (size_t)j * kv_dim + (size_t)kvh * hd;
                        for (int d = 0; d < hd; d++) out[d] += wgt * v[d];
                    }
                }
                free(scores);
            }
        }

        /* output projection + residual */
        bilge_linear(m, XB, PROJ, T, &m->nq_o[l], m->o_w[l], dim, dim, Q1, S1, Q2, S2, MID);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)T * dim; i++) X[i] += XB[i];

        /* 3. FFN: pre-ffn RMSNorm -> gate/up -> silu(gate)*up -> down + residual */
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; t++)
            bilge_rmsnorm(XB + (size_t)t * dim, X + (size_t)t * dim, m->ffn_norm[l], dim, eps);

        bilge_linear(m, GATE, XB, T, &m->nq_gate[l], m->gate_w[l], inter, dim, Q1, S1, Q2, S2, MID);
        bilge_linear(m, H, XB, T, &m->nq_up[l], m->up_w[l], inter, dim, Q1, S1, Q2, S2, MID);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)T * inter; i++) {
            float g = GATE[i];
            H[i] = (g / (1.0f + expf(-g))) * H[i];
        }
        bilge_linear(m, PROJ, H, T, &m->nq_down[l], m->down_w[l], dim, inter, Q1, S1, Q2, S2, MID);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)T * dim; i++) X[i] += PROJ[i];
    }

    free(Q1); free(Q2); free(S1); free(S2); free(MID);

    /* 4. final RMSNorm -> mean pool (all tokens, BOS included) -> L2 normalize */
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++)
        bilge_rmsnorm(X + (size_t)t * dim, X + (size_t)t * dim, m->out_norm, dim, eps);

    memset(out_embedding, 0, (size_t)dim * sizeof(float));
    for (int t = 0; t < T; t++) {
        const float *x = X + (size_t)t * dim;
        for (int d = 0; d < dim; d++) out_embedding[d] += x[d];
    }
    float inv_T = 1.0f / (float)T;
    float ss = 0.0f;
    for (int d = 0; d < dim; d++) { out_embedding[d] *= inv_T; ss += out_embedding[d] * out_embedding[d]; }
    float norm = sqrtf(ss);
    if (norm > 1e-12f) {
        float inv_norm = 1.0f / norm;
        for (int d = 0; d < dim; d++) out_embedding[d] *= inv_norm;
    }
    return 0;
}
