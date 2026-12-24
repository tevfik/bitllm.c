/* Shared Bilge model structs for the CPU kernel (eif_bert_bilge.c) and the optional Vulkan path
 * (eif_bilge_gpu.c). */
#ifndef EIF_BERT_BILGE_H
#define EIF_BERT_BILGE_H

#include "eif_bert_internal.h"

#define BILGE_MAX_LAYERS 64
#define BILGE_MAX_ROW 8192 /* longest NanoQuant row (width or rank) the kernels expand */
#define BILGE_LIN(t, l) ((t) * BILGE_MAX_LAYERS + (l))

typedef struct {
    const float *scale_pre;   /* [in] */
    const float *scale_post;  /* [out] */
    const uint32_t *V;        /* [rank, words_in] packed bits (bit 0 = +1, bit 1 = -1, LSB first) */
    const uint32_t *U;        /* [out, words_rank] */
    int in, out, rank, words_in, words_rank;
} bilge_nq_lin_t;

typedef struct {
    int n_layers, dim, inter_dim, n_heads, n_kv, head_dim;
    int nq;                 /* 1 = NanoQuant low-rank linears, 0 = standard dense weights */
    int dense_qtype;        /* 0 = F32, 2 = Q8_0 */
    int emb_mode;           /* 0 = F32, 2 = Q8_0, 3 = q4g128 */
    const void *emb_data;
    const float *emb_scale; /* q4: [vocab, dim/128] */
    const float *emb_min;
    const float *attn_norm[BILGE_MAX_LAYERS];
    const float *ffn_norm[BILGE_MAX_LAYERS];
    const float *out_norm;
    const void *q_w[BILGE_MAX_LAYERS], *k_w[BILGE_MAX_LAYERS], *v_w[BILGE_MAX_LAYERS], *o_w[BILGE_MAX_LAYERS];
    const void *gate_w[BILGE_MAX_LAYERS], *up_w[BILGE_MAX_LAYERS], *down_w[BILGE_MAX_LAYERS];
    bilge_nq_lin_t nq_q[BILGE_MAX_LAYERS], nq_k[BILGE_MAX_LAYERS], nq_v[BILGE_MAX_LAYERS], nq_o[BILGE_MAX_LAYERS];
    bilge_nq_lin_t nq_gate[BILGE_MAX_LAYERS], nq_up[BILGE_MAX_LAYERS], nq_down[BILGE_MAX_LAYERS];
    float inv_freq[64];
} eif_bilge_model_t;

/* CPU q4/f32 token embedding decode into X[T, dim] (used by the GPU path as upload source). */
void eif_bilge_embed_tokens_cpu(const eif_bilge_model_t *m, const int32_t *tokens, int T, int vocab_size, float *X);

/* Optional Vulkan forward; returns 1 on success (output written), 0 to fall back to the CPU kernel. */
int eif_bilge_gpu_try(eif_bert_t *bert, eif_bilge_model_t *m, const int32_t *tokens, int T, float *out_embedding);
void eif_bilge_gpu_release(eif_bilge_model_t *m);

#endif /* EIF_BERT_BILGE_H */
