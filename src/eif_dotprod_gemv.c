/**
 * @file eif_dotprod_gemv.c
 * @brief SDOT (armv8.2 dotprod) GEMV kernels of the tinyllm and qwen35 runtimes.
 *
 * Compiled with -march=armv8.2-a+dotprod (see CMakeLists.txt) in a translation unit of its own: the rest of the
 * library stays at the default armv8-a, and GCC < 12 cannot use <arm_neon.h> intrinsics (nor OpenMP outlined
 * bodies) under a target attribute or pragma. The callers in eif_tinyllm.c / eif_qwen35.c reach these only after
 * their getauxval(HWCAP_ASIMDDP) check, so a CPU without dotprod never executes a dotprod instruction.
 */
#if defined(__aarch64__) && defined(__linux__) && defined(EIF_HAVE_DOTPROD_TU)
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* from eif_tinyllm.c */
#define TL_I8_BLK 32
void bitllm_tl_int8_rowscale_dot(float *y, const int8_t *w, const float *x, int cols, int rows, const float *scales)
{
    int nb = cols / TL_I8_BLK;
    int8_t xq[cols] __attribute__((aligned(16)));
    float xs[nb];
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * TL_I8_BLK;
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int i = 0; i < TL_I8_BLK; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        float amax = vmaxvq_f32(m);
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? 127.0f / amax : 0.0f;
        xs[b] = d;
        for (int i = 0; i < TL_I8_BLK; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i), id));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + i + 4), id));
            int16x8_t q = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            vst1_s8(xq + b * TL_I8_BLK + i, vqmovn_s16(q));
        }
    }

    #pragma omp parallel for schedule(static) if((int64_t)rows * cols >= 16384)
    for (int r = 0; r < (rows & ~3); r += 4) {
        const int8_t *w0 = w + (size_t)r * cols;
        const int8_t *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
        for (int b = 0; b < nb; b++) {
            int o = b * TL_I8_BLK;
            int8x16_t xa = vld1q_s8(xq + o), xb = vld1q_s8(xq + o + 16);
            int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + o), xa), vld1q_s8(w0 + o + 16), xb);
            int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1 + o), xa), vld1q_s8(w1 + o + 16), xb);
            int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2 + o), xa), vld1q_s8(w2 + o + 16), xb);
            int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3 + o), xa), vld1q_s8(w3 + o + 16), xb);
            f0 = vfmaq_n_f32(f0, vcvtq_f32_s32(i0), xs[b]);
            f1 = vfmaq_n_f32(f1, vcvtq_f32_s32(i1), xs[b]);
            f2 = vfmaq_n_f32(f2, vcvtq_f32_s32(i2), xs[b]);
            f3 = vfmaq_n_f32(f3, vcvtq_f32_s32(i3), xs[b]);
        }
        y[r]     = vaddvq_f32(f0) * (scales ? scales[r] : 1.0f);
        y[r + 1] = vaddvq_f32(f1) * (scales ? scales[r + 1] : 1.0f);
        y[r + 2] = vaddvq_f32(f2) * (scales ? scales[r + 2] : 1.0f);
        y[r + 3] = vaddvq_f32(f3) * (scales ? scales[r + 3] : 1.0f);
    }
    for (int r = (rows & ~3); r < rows; r++) {
        const int8_t *wr = w + (size_t)r * cols;
        float32x4_t f = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            int o = b * TL_I8_BLK;
            int32x4_t i = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wr + o), vld1q_s8(xq + o)),
                                    vld1q_s8(wr + o + 16), vld1q_s8(xq + o + 16));
            f = vfmaq_n_f32(f, vcvtq_f32_s32(i), xs[b]);
        }
        y[r] = vaddvq_f32(f) * (scales ? scales[r] : 1.0f);
    }
}

/* from eif_qwen35.c */
void bitllm_q35_int4_gemv_dot(float *out, const uint8_t *W, const float *sc, const float *x, int rows, int cols)
{
    int nb = cols / 32, pcols = cols / 2;
    int8_t xq[cols] __attribute__((aligned(16)));
    float xs[nb];
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        float amax = vmaxvq_f32(m), id = amax > 0.0f ? 127.0f / amax : 0.0f;
        xs[b] = amax / 127.0f;
        for (int i = 0; i < 32; i++) xq[b * 32 + i] = (int8_t)lrintf(xb[i] * id);
    }
    const int8x16_t eight = vdupq_n_s8(8);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = W + (size_t)r * pcols;
        float32x4_t f = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            uint8x16_t wb = vld1q_u8(row + b * 16);
            int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wb, 4)), eight);
            int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wb, vdupq_n_u8(0x0F))), eight);
            int8x16x2_t xv = vld2q_s8(xq + b * 32); /* val[0] = even columns, val[1] = odd */
            int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi, xv.val[0]), lo, xv.val[1]);
            f = vfmaq_n_f32(f, vcvtq_f32_s32(acc), xs[b]);
        }
        out[r] = sc[r] * vaddvq_f32(f);
    }
}

void bitllm_q35_tern_g_gemv_dot(float *out, const uint8_t *W, const float *sc, const float *x,
                            int rows, int cols, int group)
{
    const int nb = cols / 64, rb = cols / 4, ng = cols / group, bpg = group / 64;
    int8_t xp[cols] __attribute__((aligned(16)));
    float xs[nb];
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 64;
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        float amax = vmaxvq_f32(m), id = amax > 0.0f ? 127.0f / amax : 0.0f;
        xs[b] = amax / 127.0f;
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 16; i++) xp[b * 64 + j * 16 + i] = (int8_t)lrintf(xb[4 * i + j] * id);
    }
    static const int8_t lut_v[16] = {0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int8x16_t lut = vld1q_s8(lut_v);
    const uint8x16_t m3 = vdupq_n_u8(3);
    #pragma omp parallel for schedule(static)
    for (int r0 = 0; r0 < (rows & ~3); r0 += 4) {
        const uint8_t *w0 = W + (size_t)r0 * rb;
        float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
        for (int g = 0; g < ng; g++) {
            const float s0 = sc[(size_t)(r0 + 0) * ng + g], s1 = sc[(size_t)(r0 + 1) * ng + g];
            const float s2 = sc[(size_t)(r0 + 2) * ng + g], s3 = sc[(size_t)(r0 + 3) * ng + g];
            for (int bb = 0; bb < bpg; bb++) {
                const int b = g * bpg + bb;
                const int8x16_t x0 = vld1q_s8(xp + b * 64), x1 = vld1q_s8(xp + b * 64 + 16);
                const int8x16_t x2 = vld1q_s8(xp + b * 64 + 32), x3 = vld1q_s8(xp + b * 64 + 48);
                const float xsb = xs[b];
#define ROW(R, F, SR) { \
                    uint8x16_t wb = vld1q_u8(w0 + (size_t)(R) * rb + b * 16); \
                    int32x4_t a = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(wb, m3)), x0); \
                    a = vdotq_s32(a, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(wb, 2), m3)), x1); \
                    a = vdotq_s32(a, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(wb, 4), m3)), x2); \
                    a = vdotq_s32(a, vqtbl1q_s8(lut, vshrq_n_u8(wb, 6)), x3); \
                    F = vfmaq_n_f32(F, vcvtq_f32_s32(a), (SR) * xsb); }
                ROW(0, f0, s0) ROW(1, f1, s1) ROW(2, f2, s2) ROW(3, f3, s3)
#undef ROW
            }
        }
        out[r0 + 0] = vaddvq_f32(f0); out[r0 + 1] = vaddvq_f32(f1);
        out[r0 + 2] = vaddvq_f32(f2); out[r0 + 3] = vaddvq_f32(f3);
    }
    for (int r = rows & ~3; r < rows; r++) { /* tail rows: one at a time */
        const uint8_t *wr = W + (size_t)r * rb;
        float32x4_t f = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; b++) {
            uint8x16_t wb = vld1q_u8(wr + b * 16);
            int32x4_t a = vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(wb, m3)), vld1q_s8(xp + b * 64));
            a = vdotq_s32(a, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(wb, 2), m3)), vld1q_s8(xp + b * 64 + 16));
            a = vdotq_s32(a, vqtbl1q_s8(lut, vandq_u8(vshrq_n_u8(wb, 4), m3)), vld1q_s8(xp + b * 64 + 32));
            a = vdotq_s32(a, vqtbl1q_s8(lut, vshrq_n_u8(wb, 6)), vld1q_s8(xp + b * 64 + 48));
            f = vfmaq_n_f32(f, vcvtq_f32_s32(a), sc[(size_t)r * ng + (b / bpg)] * xs[b]);
        }
        out[r] = vaddvq_f32(f);
    }
}
#else
typedef int eif_dotprod_gemv_unused; /* keep the translation unit non-empty */
#endif
