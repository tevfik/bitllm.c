/**
 * @file eif_bert_internal.h
 * @brief Shared SIMD setup, kernels and entry points of the BERT runtime (not a public API).
 */
#ifndef EIF_BERT_INTERNAL_H
#define EIF_BERT_INTERNAL_H

#include "eif_bert.h"
#include "eif_gguf.h"
#include <math.h>
#include <stdint.h>

/* Cross-platform SIMD setup and reduction helpers */

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__)
#include <immintrin.h>
#define EIF_ARCH_X86_64 1
#endif
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_NEON)
#include <arm_neon.h>
#define EIF_ARCH_ARM64 1
#endif
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(EIF_ARCH_X86_64)
/* Fast horizontal addition of 8 single-precision floats (AVX) without haddps stalls */
static inline float hsum_float_8(__m256 x)
{
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline int32_t hsum_epi32_8(__m256i x)
{
    __m128i l = _mm256_castsi256_si128(x);
    __m128i h = _mm256_extracti128_si256(x, 1);
    __m128i s = _mm_add_epi32(l, h);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

#if defined(EIF_ARCH_ARM64)
/* The SDOT (dotprod) kernels live in their own translation unit, eif_bert_dotprod.c, which CMake compiles with
 * -march=armv8.2-a+dotprod and defines EIF_HAVE_DOTPROD_TU for. Every other file stays at the default armv8-a
 * (GCC < 12 cannot use <arm_neon.h> intrinsics under a target attribute or pragma). The _dp entry points must be
 * reached only after arm_has_dotprod() returned 1; a CPU without dotprod runs the plain-NEON _base variants. */
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#elif defined(_WIN32)
#include <windows.h>
#endif

static inline int arm_has_dotprod(void)
{
#if !defined(EIF_HAVE_DOTPROD_TU)
    return 0;
#elif defined(__APPLE__)
    return 1; /* every Apple Silicon core (M1 and later) implements dotprod */
#elif defined(__linux__)
    static int cached = -1;
    if (cached < 0) cached = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) ? 1 : 0;
    return cached;
#elif defined(_WIN32)
    return IsProcessorFeaturePresent(43 /* PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE */) ? 1 : 0;
#else
    return 0;
#endif
}

/* 32 int8 products accumulated into 4 int32 lanes.
 * When the translation unit is compiled with +dotprod (__ARM_FEATURE_DOTPROD),
 * use SDOT directly so the static inline _base row kernels stay inline in the
 * GEMM without out-of-line call overhead (same lanes and accumulation order as
 * eif_bert_dotprod.c). Otherwise use baseline NEON widening multiplies. */
static inline int32x4_t arm_dot32_v_base(const int8_t *wb, const int8_t *xb)
{
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vld1q_s8(wb), vld1q_s8(xb));
    return vdotq_s32(acc, vld1q_s8(wb + 16), vld1q_s8(xb + 16));
#else
    int8x16_t w0 = vld1q_s8(wb), w1 = vld1q_s8(wb + 16), x0 = vld1q_s8(xb), x1 = vld1q_s8(xb + 16);
    int32x4_t acc = vdupq_n_s32(0);
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
    return acc;
#endif
}

/* Per-row block loops of the GGUF int8 GEMM (34-byte blocks: fp16 scale + 32 int8), instantiated once with the
 * plain-NEON dot (eif_bert_kernels.c) and once with SDOT (eif_bert_dotprod.c). Same accumulation order. */
#define EIF_ARM_ROW_KERNELS(LINKAGE, ROW4, ROW1, DOT_V)                                                               \
    LINKAGE void ROW4(const uint8_t *w_row, int nblk, const int8_t *xq0, const int8_t *xq1,       \
                                         const int8_t *xq2, const int8_t *xq3, const float *xs0, const float *xs1,   \
                                         const float *xs2, const float *xs3, float32x4_t *va0, float32x4_t *va1,     \
                                         float32x4_t *va2, float32x4_t *va3)                                         \
    {                                                                                                                \
        float32x4_t a0 = *va0, a1 = *va1, a2 = *va2, a3 = *va3; /* locals: the stores through va* may alias xs* */   \
        for (int b_idx = 0; b_idx < nblk; b_idx++) {                                                                 \
            const uint8_t *blk = w_row + (size_t)b_idx * 34;                                                         \
            float w_scale = fp16_to_fp32(*(const uint16_t *)blk);                                                    \
            const int8_t *wb = (const int8_t *)(blk + 2);                                                            \
            size_t off = (size_t)b_idx * 32;                                                                         \
            a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(DOT_V(wb, xq0 + off)), w_scale * xs0[b_idx]);                         \
            a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(DOT_V(wb, xq1 + off)), w_scale * xs1[b_idx]);                         \
            a2 = vfmaq_n_f32(a2, vcvtq_f32_s32(DOT_V(wb, xq2 + off)), w_scale * xs2[b_idx]);                         \
            a3 = vfmaq_n_f32(a3, vcvtq_f32_s32(DOT_V(wb, xq3 + off)), w_scale * xs3[b_idx]);                         \
        }                                                                                                            \
        *va0 = a0; *va1 = a1; *va2 = a2; *va3 = a3;                                                                  \
    }                                                                                                                \
    LINKAGE float ROW1(const uint8_t *w_row, int nblk, const int8_t *xqt, const float *xst)       \
    {                                                                                                                \
        float acc = 0.0f;                                                                                            \
        for (int b_idx = 0; b_idx < nblk; b_idx++) {                                                                 \
            const uint8_t *blk = w_row + (size_t)b_idx * 34;                                                         \
            float w_scale = fp16_to_fp32(*(const uint16_t *)blk);                                                    \
            const int8_t *wb = (const int8_t *)(blk + 2);                                                            \
            int32_t sum_int = vaddvq_s32(DOT_V(wb, xqt + (size_t)b_idx * 32));                                       \
            acc += (float)sum_int * (w_scale * xst[b_idx]);                                                          \
        }                                                                                                            \
        return acc;                                                                                                  \
    }

#if defined(EIF_HAVE_DOTPROD_TU)
void bert_arm_row4_dp(const uint8_t *w_row, int nblk, const int8_t *xq0, const int8_t *xq1, const int8_t *xq2,
                      const int8_t *xq3, const float *xs0, const float *xs1, const float *xs2, const float *xs3,
                      float32x4_t *va0, float32x4_t *va1, float32x4_t *va2, float32x4_t *va3);
float bert_arm_row1_dp(const uint8_t *w_row, int nblk, const int8_t *xqt, const float *xst);
#else
#define bert_arm_row4_dp arm_row4_base
#define bert_arm_row1_dp arm_row1_base
#endif
#endif

/* Standard ALiBi geometric slope sequence (Press et al., 2021) for H heads */
static inline float bert_alibi_slope(int h, int n_heads)
{
    int n_head_log2 = 1;
    while ((n_head_log2 << 1) <= n_heads) {
        n_head_log2 <<= 1;
    }
    if (n_head_log2 == n_heads) {
        return powf(2.0f, -8.0f * (float)(h + 1) / (float)n_heads);
    }
    float m0 = powf(2.0f, -8.0f / (float)n_head_log2);
    float m1 = powf(2.0f, -4.0f / (float)n_head_log2);
    if (h < n_head_log2) {
        return powf(m0, (float)(h + 1));
    } else {
        return powf(m1, (float)(2 * (h - n_head_log2) + 1));
    }
}

/* eif_bert_kernels.c */
void bert_layernorm(float *out, const float *in, const float *gamma, const float *beta, int dim, float eps);
void bert_gelu(float *out, const float *in, int n);
void bert_gelu_exact(float *out, const float *in, int n);
/** Y[T, rows] = X[T, cols] * W[rows, cols]^T + bias; qtype 0 = F32, 1 = INT8 + scales, 2 = GGUF Q8_0 blocks. */
void bert_gemm(float *Y, const void *W, const float *W_scales, const float *X, const float *bias,
               int T, int rows, int cols, int qtype);

/* eif_bert_gpu.c: optional Vulkan offload (BITLLM_BERT_GPU=1). bert_gpu_gemm returns 1 when it computed Y. */
void eif_bert_gpu_attach(eif_bert_t *bert);
void eif_bert_gpu_detach(eif_bert_t *bert);
int bert_gpu_layers(eif_bert_t *bert, int T); /* 1 when the layers ran on the GPU (hidden states in scratch_seq_x) */
int bert_gpu_gemm(float *Y, const void *W, const float *X, const float *bias, int T, int rows, int cols);

void bert_rope_neox(float *x, int pos, int hd, float freq_base);

/* Whether a tensor holds `elems` elements in the layout `type`, in which the forward pass reads it. */
static inline bool bert_tensor_covers(const gguf_tensor_desc_t *t, uint32_t type, uint64_t elems)
{
    return gguf_type_bytes(t->type, gguf_tensor_elems(t)) >= gguf_type_bytes(type, elems);
}

/* eif_bert.c */
int bert_token_cap(const eif_bert_t *bert);
bool bert_tokens_valid(const eif_bert_t *bert, const int32_t *tokens, int T); /* all have an embedding row */

/* eif_bert_modern.c */
int eif_bert_forward_modern(eif_bert_t *bert, const int32_t *tokens, int T);

/* eif_bert_bilge.c */
int eif_bilge_bind(eif_bert_t *bert, const gguf_tensor_desc_t *tdescs, int n_tensors, const uint8_t *data_start);
int eif_bilge_embed(eif_bert_t *bert, const char *text, float *out_embedding);
void eif_bilge_free(eif_bert_t *bert);

/* eif_bert_gemma.c: Gemma-embedding encoders (norm_style 1) */
int eif_bert_embed_gemma(eif_bert_t *bert, const char *text, float *out_embedding);
int eif_bert_embed_gemma2(eif_bert_t *bert, const char *text, float *out_embedding);

#endif
