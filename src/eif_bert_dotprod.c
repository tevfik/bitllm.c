/**
 * @file eif_bert_dotprod.c
 * @brief SDOT (armv8.2 dotprod) GEMM row kernels, compiled with -march=armv8.2-a+dotprod (see CMakeLists.txt).
 *
 * Kept in its own translation unit so the rest of the library builds at the default armv8-a, and because GCC < 12
 * cannot use <arm_neon.h> intrinsics under a target attribute or pragma. Nothing here is inline or shared through
 * a header: the only entry points are bert_arm_row4_dp / bert_arm_row1_dp, which callers reach only after
 * arm_has_dotprod() returned 1, so a CPU without dotprod never executes a dotprod instruction.
 */
#include "eif_bert_internal.h"

#if defined(EIF_ARCH_ARM64) && defined(EIF_HAVE_DOTPROD_TU)
static inline int32x4_t arm_dot32_v_dp(const int8_t *wb, const int8_t *xb)
{
    int32x4_t vacc = vdupq_n_s32(0);
    vacc = vdotq_s32(vacc, vld1q_s8(wb), vld1q_s8(xb));
    return vdotq_s32(vacc, vld1q_s8(wb + 16), vld1q_s8(xb + 16));
}

EIF_ARM_ROW_KERNELS(, bert_arm_row4_dp, bert_arm_row1_dp, arm_dot32_v_dp)
#else
typedef int eif_bert_dotprod_unused; /* keep the translation unit non-empty */
#endif
