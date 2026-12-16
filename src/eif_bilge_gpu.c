/**
 * @file eif_bilge_gpu.c
 * @brief Optional Vulkan GPU forward for Bilge-embedding-1B (NanoQuant low-rank binary linears).
 *
 * Enabled with BITLLM_BILGE_GPU=1 (or BITLLM_BERT_GPU=1). Falls back to the CPU VNNI path on
 * any failure, when the device lacks a required kernel, when T > 1024, or when the weights do
 * not fit one storage buffer binding. Tokenization and the q4 embedding lookup stay on the CPU.
 * One forward = one command buffer (one submit); not thread-safe (serialized by a spin lock).
 */
#include "eif_bert_bilge.h"
#include "eif_gpu_internal.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t v_off, u_off, sp_off, so_off;
    uint32_t in, out, rank, words_in, words_rank;
} nq_ref_t;

typedef struct {
    eif_gpu_context_t ctx;
    int state; /* -1 not tried, 0 unavailable, 1 ready */
    int env_tried;
    eif_bilge_model_t *model;
    eif_gpu_buf_t *wbuf;
    size_t wbytes;
    nq_ref_t lin[BILGE_MAX_LAYERS][7];
    uint32_t norm_att[BILGE_MAX_LAYERS], norm_ffn[BILGE_MAX_LAYERS], norm_out;
    uint32_t max_rank;
    uint32_t dim, n_heads, n_kv, head_dim;
    float rope_factor, rope_low, rope_high, rope_orig, theta;
    eif_gpu_buf_t *gx, *gxb, *gq, *gk, *gv, *ggate, *gup, *gh, *gmid, *gxs, *gout;
    eif_gpu_buf_t *gq8, *gs8;   /* quantized int8 activations + per-token scales */
    uint32_t max_k;
    int use_i8;
    int cap_t, cap_rank;
    float *out_map;
    float eps;
} bilge_gpu_t;

static bilge_gpu_t G = { .state = -1 };
static atomic_flag G_LOCK = ATOMIC_FLAG_INIT;

static void lock(void) { while (atomic_flag_test_and_set_explicit(&G_LOCK, memory_order_acquire)) {} }
static void unlock(void) { atomic_flag_clear_explicit(&G_LOCK, memory_order_release); }

static int env_enabled(void)
{
    const char *e = getenv("BITLLM_GPU");
    if (e && *e) return *e != '0';
    e = getenv("BITLLM_BILGE_GPU");
    if (!e || !*e) e = getenv("BITLLM_BERT_GPU");
    return e && *e && *e != '0';
}

static int env_on_local(const char *name)
{
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
}

static bilge_nq_lin_t *lin_at(eif_bilge_model_t *m, int l, int k)
{
    switch (k) {
    case 0: return &m->nq_q[l];
    case 1: return &m->nq_k[l];
    case 2: return &m->nq_v[l];
    case 3: return &m->nq_o[l];
    case 4: return &m->nq_gate[l];
    case 5: return &m->nq_up[l];
    default: return &m->nq_down[l];
    }
}

static void destroy_acts(void)
{
    eif_gpu_buf_t **bs[] = {&G.gx, &G.gxb, &G.gq, &G.gk, &G.gv, &G.ggate, &G.gup, &G.gh, &G.gmid, &G.gxs, &G.gq8, &G.gs8};
    for (size_t i = 0; i < sizeof(bs) / sizeof(bs[0]); i++) {
        if (*bs[i]) { eif_gpu_buf_destroy(&G.ctx, *bs[i]); *bs[i] = NULL; }
    }
    G.cap_t = 0;
    G.cap_rank = 0;
}

static void destroy_weights(void)
{
    if (G.wbuf) { eif_gpu_buf_destroy(&G.ctx, G.wbuf); G.wbuf = NULL; }
    G.wbytes = 0;
    G.model = NULL;
}

static int gpu_ready(void)
{
    if (G.state >= 0) return G.state;
    if (!env_enabled()) return 0;
    G.state = 0;
    memset(&G.ctx, 0, sizeof(G.ctx));
    if (!eif_gpu_init(&G.ctx)) {
        fprintf(stderr, "eif_bilge: BITLLM_BILGE_GPU set but no usable Vulkan device, using the CPU\n");
        return 0;
    }
    const int ks[] = {EIF_GPU_K_BILGE_SCALE, EIF_GPU_K_BILGE_NQ, EIF_GPU_K_BILGE_RMSNORM, EIF_GPU_K_BILGE_ROPE,
                      EIF_GPU_K_BILGE_ATTN, EIF_GPU_K_BILGE_SILU_MUL, EIF_GPU_K_BILGE_POOL_NORM};
    for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
        if (!eif_gpu_kernel_available(&G.ctx, ks[i])) {
            fprintf(stderr, "eif_bilge: Vulkan kernel %d unavailable, using the CPU\n", ks[i]);
            return 0;
        }
    }
    fprintf(stderr, "eif_bilge: Vulkan device: %s\n", G.ctx.device_name);
    G.use_i8 = eif_gpu_kernel_available(&G.ctx, EIF_GPU_K_BILGE_QUANT) &&
               eif_gpu_kernel_available(&G.ctx, EIF_GPU_K_BILGE_NQ_I8);
    if (env_on_local("BITLLM_BILGE_GPU_FLOAT")) G.use_i8 = 0;
    if (G.use_i8) fprintf(stderr, "eif_bilge: int8 dot path enabled\n");
    G.state = 1;
    return 1;
}

static int upload_weights(eif_bilge_model_t *m)
{
    destroy_weights();
    int dim = m->dim, nl = m->n_layers;
    if (nl <= 0 || nl > BILGE_MAX_LAYERS) return 0;
    uint64_t off = 0;
    for (int l = 0; l < nl; l++) {
        G.norm_att[l] = (uint32_t)off; off += (uint64_t)dim;
        G.norm_ffn[l] = (uint32_t)off; off += (uint64_t)dim;
    }
    G.norm_out = (uint32_t)off; off += (uint64_t)dim;
    uint32_t max_rank = 1;
    for (int l = 0; l < nl; l++) {
        for (int k = 0; k < 7; k++) {
            bilge_nq_lin_t *L = lin_at(m, l, k);
            nq_ref_t *r = &G.lin[l][k];
            r->in = (uint32_t)L->in;
            r->out = (uint32_t)L->out;
            r->rank = (uint32_t)L->rank;
            r->words_in = (uint32_t)L->words_in;
            r->words_rank = (uint32_t)L->words_rank;
            if ((uint32_t)L->rank > max_rank) max_rank = (uint32_t)L->rank;
            r->v_off = (uint32_t)off; off += (uint64_t)L->rank * (uint64_t)L->words_in;
            r->u_off = (uint32_t)off; off += (uint64_t)L->out * (uint64_t)L->words_rank;
            r->sp_off = (uint32_t)off; off += (uint64_t)L->in;
            r->so_off = (uint32_t)off; off += (uint64_t)L->out;
        }
    }
    if (off > 0xFFFFFFFFull) { fprintf(stderr, "eif_bilge: weights exceed uint32 offsets\n"); return 0; }
    size_t bytes = (size_t)off * sizeof(uint32_t);
    size_t maxb = eif_gpu_max_binding_bytes(&G.ctx);
    if (bytes > maxb) {
        fprintf(stderr, "eif_bilge: weights (%zu bytes) exceed the GPU storage binding limit (%zu), using the CPU\n", bytes, maxb);
        return 0;
    }
    uint32_t *h = (uint32_t *)malloc(bytes);
    if (!h) return 0;
    for (int l = 0; l < nl; l++) {
        memcpy(h + G.norm_att[l], m->attn_norm[l], (size_t)dim * sizeof(float));
        memcpy(h + G.norm_ffn[l], m->ffn_norm[l], (size_t)dim * sizeof(float));
    }
    memcpy(h + G.norm_out, m->out_norm, (size_t)dim * sizeof(float));
    for (int l = 0; l < nl; l++) {
        for (int k = 0; k < 7; k++) {
            bilge_nq_lin_t *L = lin_at(m, l, k);
            nq_ref_t *r = &G.lin[l][k];
            /* transpose to word-major: Vt[wi * rank + r], Ut[wi * out + o] so n-consecutive threads coalesce */
            for (int wi = 0; wi < L->words_in; wi++)
                for (int rr = 0; rr < L->rank; rr++)
                    h[r->v_off + (uint64_t)wi * r->rank + rr] = L->V[(size_t)rr * L->words_in + wi];
            for (int wr = 0; wr < L->words_rank; wr++)
                for (int oo = 0; oo < L->out; oo++)
                    h[r->u_off + (uint64_t)wr * r->out + oo] = L->U[(size_t)oo * L->words_rank + wr];
            memcpy(h + r->sp_off, L->scale_pre, (size_t)L->in * sizeof(float));
            memcpy(h + r->so_off, L->scale_post, (size_t)L->out * sizeof(float));
        }
    }
    G.wbuf = eif_gpu_buf_create(&G.ctx, bytes, false);
    if (!G.wbuf || !eif_gpu_buf_upload(&G.ctx, G.wbuf, 0, h, bytes)) {
        free(h);
        destroy_weights();
        return 0;
    }
    free(h);
    G.wbytes = bytes;
    G.max_rank = max_rank;
    G.dim = (uint32_t)dim;
    G.max_k = (uint32_t)(dim > m->inter_dim ? dim : m->inter_dim);
    G.n_heads = (uint32_t)m->n_heads;
    G.n_kv = (uint32_t)m->n_kv;
    G.head_dim = (uint32_t)m->head_dim;
    if (G.gout) { eif_gpu_buf_destroy(&G.ctx, G.gout); G.gout = NULL; G.out_map = NULL; }
    G.gout = eif_gpu_buf_create(&G.ctx, (size_t)dim * sizeof(float), true);
    G.out_map = G.gout ? (float *)eif_gpu_buf_map(G.gout) : NULL;
    if (!G.out_map) { destroy_weights(); return 0; }
    G.model = m;
    return 1;
}

static int same_model(eif_bilge_model_t *a, eif_bilge_model_t *b)
{
    if (!a || !b) return 0;
    if (a->n_layers != b->n_layers || a->dim != b->dim || a->inter_dim != b->inter_dim ||
        a->n_heads != b->n_heads || a->n_kv != b->n_kv || a->head_dim != b->head_dim) return 0;
    int dim = a->dim;
    if (memcmp(a->attn_norm[0], b->attn_norm[0], (size_t)dim * sizeof(float)) != 0) return 0;
    if (memcmp(a->out_norm, b->out_norm, (size_t)dim * sizeof(float)) != 0) return 0;
    for (int l = 0; l < a->n_layers; l++) {
        for (int k = 0; k < 7; k++) {
            bilge_nq_lin_t *x = lin_at(a, l, k), *y = lin_at(b, l, k);
            if (x->in != y->in || x->out != y->out || x->rank != y->rank ||
                x->words_in != y->words_in || x->words_rank != y->words_rank) return 0;
            size_t nw = (size_t)x->rank * (size_t)x->words_in;
            size_t sample = nw < 16 ? nw : 16;
            if (sample && memcmp(x->V, y->V, sample * sizeof(uint32_t)) != 0) return 0;
            size_t nu = (size_t)x->out * (size_t)x->words_rank;
            size_t su = nu < 16 ? nu : 16;
            if (su && memcmp(x->U, y->U, su * sizeof(uint32_t)) != 0) return 0;
            if (memcmp(x->scale_pre, y->scale_pre, (size_t)(x->in < 16 ? x->in : 16) * sizeof(float)) != 0) return 0;
            if (memcmp(x->scale_post, y->scale_post, (size_t)(x->out < 16 ? x->out : 16) * sizeof(float)) != 0) return 0;
        }
    }
    return 1;
}

static int ensure_acts(eif_bilge_model_t *m, int T)
{
    int dim = m->dim, inter = m->inter_dim, kv = m->n_kv * m->head_dim;
    if (G.cap_t >= T && G.cap_rank >= (int)G.max_rank && G.gx && G.gq8 && G.gs8) return 1;
    destroy_acts();
    size_t fdim = (size_t)T * (size_t)dim * sizeof(float);
    size_t fkv = (size_t)T * (size_t)kv * sizeof(float);
    size_t finter = (size_t)T * (size_t)inter * sizeof(float);
    size_t fmid = (size_t)T * (size_t)G.max_rank * sizeof(float);
    G.gx = eif_gpu_buf_create(&G.ctx, fdim, false);
    G.gxb = eif_gpu_buf_create(&G.ctx, fdim, false);
    G.gq = eif_gpu_buf_create(&G.ctx, fdim, false);
    G.gk = eif_gpu_buf_create(&G.ctx, fkv, false);
    G.gv = eif_gpu_buf_create(&G.ctx, fkv, false);
    G.ggate = eif_gpu_buf_create(&G.ctx, finter, false);
    G.gup = eif_gpu_buf_create(&G.ctx, finter, false);
    G.gh = eif_gpu_buf_create(&G.ctx, finter, false);
    G.gmid = eif_gpu_buf_create(&G.ctx, fmid, false);
    G.gxs = eif_gpu_buf_create(&G.ctx, fdim, false);
    G.gq8 = eif_gpu_buf_create(&G.ctx, (size_t)T * (size_t)(G.max_k / 4u) * sizeof(uint32_t), false);
    G.gs8 = eif_gpu_buf_create(&G.ctx, (size_t)T * sizeof(float), false);
    if (!G.gx || !G.gxb || !G.gq || !G.gk || !G.gv || !G.ggate || !G.gup || !G.gh || !G.gmid || !G.gxs ||
        !G.gq8 || !G.gs8) {
        destroy_acts();
        return 0;
    }
    G.cap_t = T;
    G.cap_rank = (int)G.max_rank;
    return 1;
}

typedef struct { uint32_t M, N, K, words, b_off, s_off, flags; } nq_pc_t;
typedef struct { float eps; uint32_t rows, dim, w_off; } rms_pc_t;
typedef struct { float theta, factor, low, high, orig_max; uint32_t T, heads, head_dim; } rope_pc_t;
typedef struct { float scale; uint32_t T, heads, kv_heads, head_dim; } attn_pc_t;
typedef struct { uint32_t n; } silu_pc_t;
typedef struct { uint32_t T, dim; } pool_pc_t;

typedef struct { uint32_t K, s_off, use_scale; } quant_pc_t;

static int rec_quant(int T, eif_gpu_buf_t *A, uint32_t K, uint32_t s_off, uint32_t use_scale)
{
    quant_pc_t p = {K, s_off, use_scale};
    eif_gpu_buf_t *b[5] = {A, G.wbuf, G.gs8, NULL, G.gq8};
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_QUANT, b, &p, sizeof(p), (uint32_t)T, 1, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_nq(int T, int l, int k, eif_gpu_buf_t *A, eif_gpu_buf_t *C, uint32_t residual)
{
    nq_ref_t *r = &G.lin[l][k];
    uint32_t gy = (uint32_t)((T + 7) / 8);
    if (G.use_i8) {
        if (!rec_quant(T, A, r->in, r->sp_off, 1u)) return 0;
        nq_pc_t p1 = {(uint32_t)T, r->rank, r->in, r->words_in, r->v_off, r->sp_off, 0u};
        eif_gpu_buf_t *b1[5] = {G.gq8, G.wbuf, G.gs8, NULL, G.gmid};
        uint32_t gx1 = (r->rank + 63u) / 64u;
        if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_NQ_I8, b1, &p1, sizeof(p1), gx1, gy, 1)) return 0;
        eif_gpu_cmd_barrier(&G.ctx);
        if (!rec_quant(T, G.gmid, r->rank, 0u, 0u)) return 0;
        nq_pc_t p2 = {(uint32_t)T, r->out, r->rank, r->words_rank, r->u_off, r->so_off, 1u | (residual ? 2u : 0u)};
        eif_gpu_buf_t *b2[5] = {G.gq8, G.wbuf, G.gs8, NULL, C};
        uint32_t gx2 = (r->out + 63u) / 64u;
        if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_NQ_I8, b2, &p2, sizeof(p2), gx2, gy, 1)) return 0;
        eif_gpu_cmd_barrier(&G.ctx);
        return 1;
    }
    nq_pc_t p1 = {(uint32_t)T, r->rank, r->in, r->words_in, r->v_off, r->sp_off, 0u};
    eif_gpu_buf_t *b1[5] = {A, G.wbuf, NULL, NULL, G.gmid};
    uint32_t gx1 = (r->rank + 63u) / 64u;
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_NQ, b1, &p1, sizeof(p1), gx1, gy, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    nq_pc_t p2 = {(uint32_t)T, r->out, r->rank, r->words_rank, r->u_off, r->so_off, 1u | (residual ? 2u : 0u)};
    eif_gpu_buf_t *b2[5] = {G.gmid, G.wbuf, NULL, NULL, C};
    uint32_t gx2 = (r->out + 63u) / 64u;
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_NQ, b2, &p2, sizeof(p2), gx2, gy, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_rms(int T, int dim, eif_gpu_buf_t *A, eif_gpu_buf_t *C, uint32_t w_off)
{
    rms_pc_t p = {G.eps, (uint32_t)T, (uint32_t)dim, w_off};
    eif_gpu_buf_t *b[5] = {A, G.wbuf, NULL, NULL, C};
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_RMSNORM, b, &p, sizeof(p), (uint32_t)T, 1, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_rope(int T, int heads, eif_gpu_buf_t *buf)
{
    rope_pc_t p = {G.theta, G.rope_factor, G.rope_low, G.rope_high, G.rope_orig,
                   (uint32_t)T, (uint32_t)heads, G.head_dim};
    uint64_t pairs = (uint64_t)T * (uint64_t)heads * (uint64_t)(G.head_dim / 2u);
    uint32_t gx = (uint32_t)((pairs + 63ull) / 64ull);
    eif_gpu_buf_t *b[5] = {buf, NULL, NULL, NULL, buf};
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_ROPE, b, &p, sizeof(p), gx, 1, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_attn(int T)
{
    attn_pc_t p = {1.0f / sqrtf((float)G.head_dim), (uint32_t)T, G.n_heads, G.n_kv, G.head_dim};
    eif_gpu_buf_t *b[5] = {G.gq, G.gk, G.gv, NULL, G.gxb};
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_ATTN, b, &p, sizeof(p), (uint32_t)T, G.n_heads, 1u)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_silu_mul(int n)
{
    silu_pc_t p = {(uint32_t)n};
    eif_gpu_buf_t *b[5] = {G.ggate, G.gup, NULL, NULL, G.gh};
    uint32_t gx = (uint32_t)(((uint32_t)n + 255u) / 256u);
    if (!eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_SILU_MUL, b, &p, sizeof(p), gx, 1, 1)) return 0;
    eif_gpu_cmd_barrier(&G.ctx);
    return 1;
}

static int rec_pool_norm(int T, int dim)
{
    pool_pc_t p = {(uint32_t)T, (uint32_t)dim};
    eif_gpu_buf_t *b[5] = {G.gxb, NULL, NULL, NULL, G.gout};
    return eif_gpu_cmd_dispatch(&G.ctx, EIF_GPU_K_BILGE_POOL_NORM, b, &p, sizeof(p), 1, 1, 1);
}

static int record_forward(eif_bilge_model_t *m, int T)
{
    int dim = m->dim, inter = m->inter_dim, nl = m->n_layers;
    if (!eif_gpu_cmd_begin(&G.ctx)) return 0;
    int ok = 1;
    for (int l = 0; l < nl && ok; l++) {
        ok = ok && rec_rms(T, dim, G.gx, G.gxb, G.norm_att[l]);
        ok = ok && rec_nq(T, l, 0, G.gxb, G.gq, 0);
        ok = ok && rec_nq(T, l, 1, G.gxb, G.gk, 0);
        ok = ok && rec_nq(T, l, 2, G.gxb, G.gv, 0);
        ok = ok && rec_rope(T, (int)G.n_heads, G.gq);
        ok = ok && rec_rope(T, (int)G.n_kv, G.gk);
        ok = ok && rec_attn(T);
        ok = ok && rec_nq(T, l, 3, G.gxb, G.gx, 1);
        ok = ok && rec_rms(T, dim, G.gx, G.gxb, G.norm_ffn[l]);
        ok = ok && rec_nq(T, l, 4, G.gxb, G.ggate, 0);
        ok = ok && rec_nq(T, l, 5, G.gxb, G.gup, 0);
        ok = ok && rec_silu_mul(T * inter);
        ok = ok && rec_nq(T, l, 6, G.gh, G.gx, 1);
    }
    ok = ok && rec_rms(T, dim, G.gx, G.gxb, G.norm_out);
    ok = ok && rec_pool_norm(T, dim);
    return ok;
}

static int gpu_try_locked(eif_bert_t *bert, eif_bilge_model_t *m, const int32_t *tokens, int T, float *out_embedding)
{
    if (!m->nq || T <= 0 || T > 1024) return 0;
    if (m->head_dim <= 0 || m->head_dim > 128 || (m->head_dim & 1) || m->n_heads <= 0 || m->n_kv <= 0 ||
        m->n_heads % m->n_kv != 0) return 0;
    if (!gpu_ready()) return 0;
    if (G.model != m) {
        if (G.wbuf && same_model(G.model, m)) G.model = m;
        else if (!upload_weights(m)) return 0;
    }
    if (!ensure_acts(m, T)) return 0;
    G.eps = bert->config.norm_eps > 0.0f ? bert->config.norm_eps : 1e-5f;
    G.rope_factor = bert->config.rope_scale_factor > 0.0f ? bert->config.rope_scale_factor : 1.0f;
    G.rope_low = bert->config.rope_low_freq > 0.0f ? bert->config.rope_low_freq : 1.0f;
    G.rope_high = bert->config.rope_high_freq > 0.0f ? bert->config.rope_high_freq : 4.0f;
    G.rope_orig = bert->config.rope_orig_max > 0.0f ? bert->config.rope_orig_max : 8192.0f;
    G.theta = bert->config.rope_freq_base > 0.0f ? bert->config.rope_freq_base : 500000.0f;
    float *X = bert->scratch_seq_x;
    eif_bilge_embed_tokens_cpu(m, tokens, T, bert->vocab.vocab_size, X);
    if (!eif_gpu_buf_upload(&G.ctx, G.gx, 0, X, (size_t)T * (size_t)m->dim * sizeof(float))) return 0;
    if (!record_forward(m, T)) {
        eif_gpu_cmd_submit(&G.ctx); /* close the recording; fall back to the CPU */
        return 0;
    }
    if (!eif_gpu_cmd_submit(&G.ctx)) return 0;
    memcpy(out_embedding, G.out_map, (size_t)m->dim * sizeof(float));
    return 1;
}

int eif_bilge_gpu_try(eif_bert_t *bert, eif_bilge_model_t *m, const int32_t *tokens, int T, float *out_embedding)
{
    if (!m || !m->nq || !env_enabled()) return 0;
    lock();
    int ok = gpu_try_locked(bert, m, tokens, T, out_embedding);
    unlock();
    return ok;
}

void eif_bilge_gpu_release(eif_bilge_model_t *m)
{
    lock();
    if (G.state == 1) {
        if (G.model == m) {
            destroy_acts();
            destroy_weights();
        }
    }
    unlock();
}
