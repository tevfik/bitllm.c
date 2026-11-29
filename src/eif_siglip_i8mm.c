/**
 * @file eif_siglip_i8mm.c
 * @brief SMMLA (armv8.6 i8mm) packed INT8 GEMM of the SigLIP ViT projections.
 *
 * Compiled with -march=armv8.2-a+i8mm (see CMakeLists.txt) in a translation unit of its own: the rest of the
 * library stays at the default armv8-a, and GCC < 12 cannot use <arm_neon.h> intrinsics (nor OpenMP outlined
 * bodies) under a target attribute. eif_siglip.c calls this only after its getauxval(HWCAP2_I8MM) check.
 */
#if defined(__aarch64__) && defined(__linux__) && defined(__GNUC__) && defined(EIF_HAVE_I8MM_TU)
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline float siglip_gelu_tanh(float v)
{
    const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(u));
}

/* mode: 0 = store, 1 = GELU then store, 2 = add to C (residual) */
void bitllm_siglip_gemm_i8mm(const int8_t *Ap, const float *sa, const int8_t *Wp, const float *sw,
                             const float *bias, float *C, int M, int N, int K, int G, int mode)
{
    const int KB = K / 8, ng = K / G, gkb = G / 8;
    #pragma omp parallel for schedule(static) if(!omp_in_parallel())
    for (int mb = 0; mb < M; mb += 8) {
        const int8_t *a0 = Ap + (size_t)(mb / 2 + 0) * KB * 16;
        const int8_t *a1 = a0 + (size_t)KB * 16;
        const int8_t *a2 = a1 + (size_t)KB * 16;
        const int8_t *a3 = a2 + (size_t)KB * 16;
        for (int nb = 0; nb < N; nb += 8) {
            const int8_t *b0 = Wp + (size_t)(nb / 2 + 0) * KB * 16;
            const int8_t *b1 = b0 + (size_t)KB * 16;
            const int8_t *b2 = b1 + (size_t)KB * 16;
            const int8_t *b3 = b2 + (size_t)KB * 16;
            /* facc[i][j] = 2x2 block (rows 2i, 2i+1 x cols 2j, 2j+1) of sum_g sa[row][g] * int32 partial sum */
            float32x4_t facc[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) facc[i][j] = vdupq_n_f32(0.0f);
            for (int g = 0; g < ng; g++) {
                int32x4_t acc[4][4];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) acc[i][j] = vdupq_n_s32(0);
                for (int kb = g * gkb; kb < (g + 1) * gkb; kb++) {
                    const size_t o = (size_t)kb * 16;
                    const int8x16_t va[4] = {vld1q_s8(a0 + o), vld1q_s8(a1 + o), vld1q_s8(a2 + o), vld1q_s8(a3 + o)};
                    const int8x16_t vb[4] = {vld1q_s8(b0 + o), vld1q_s8(b1 + o), vld1q_s8(b2 + o), vld1q_s8(b3 + o)};
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) acc[i][j] = vmmlaq_s32(acc[i][j], va[i], vb[j]);
                }
                for (int i = 0; i < 4; i++) {
                    const int r0 = mb + 2 * i;
                    const float s0 = sa[(size_t)r0 * ng + g], s1 = sa[(size_t)(r0 + 1) * ng + g];
                    const float sv[4] = {s0, s0, s1, s1}; /* lanes: (r0,c0) (r0,c1) (r1,c0) (r1,c1) */
                    const float32x4_t vs = vld1q_f32(sv);
                    for (int j = 0; j < 4; j++) facc[i][j] = vfmaq_f32(facc[i][j], vcvtq_f32_s32(acc[i][j]), vs);
                }
            }
            for (int i = 0; i < 4; i++) {
                const int r0 = mb + 2 * i, r1 = r0 + 1;
                for (int j = 0; j < 4; j++) {
                    const int c0 = nb + 2 * j, c1 = c0 + 1;
                    float v[4];
                    vst1q_f32(v, facc[i][j]);
                    float o00 = v[0] * sw[c0] + (bias ? bias[c0] : 0.0f);
                    float o01 = v[1] * sw[c1] + (bias ? bias[c1] : 0.0f);
                    float o10 = v[2] * sw[c0] + (bias ? bias[c0] : 0.0f);
                    float o11 = v[3] * sw[c1] + (bias ? bias[c1] : 0.0f);
                    float *p0 = C + (size_t)r0 * N, *p1 = C + (size_t)r1 * N;
                    if (mode == 1) {
                        p0[c0] = siglip_gelu_tanh(o00); p0[c1] = siglip_gelu_tanh(o01);
                        p1[c0] = siglip_gelu_tanh(o10); p1[c1] = siglip_gelu_tanh(o11);
                    } else if (mode == 2) {
                        p0[c0] += o00; p0[c1] += o01; p1[c0] += o10; p1[c1] += o11;
                    } else {
                        p0[c0] = o00; p0[c1] = o01; p1[c0] = o10; p1[c1] = o11;
                    }
                }
            }
        }
    }
}
#else
typedef int eif_siglip_i8mm_unused; /* keep the translation unit non-empty */
#endif
