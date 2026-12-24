/**
 * @file eif_bert.c
 * @brief High-Performance Cross-Platform (x86_64 AVX2 / ARM64 NEON) BERT Runtime
 */

#if defined(__linux__)
#define _GNU_SOURCE
#endif

#include "eif_bert_internal.h"
#include "eif_bert_tokenizer.h"
#include "eif_gguf.h"
#include "eif_bpe_tokenizer.h"
#include "eif_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

/* Longest token sequence the scratch buffers can hold (never more than the model context). */
int bert_token_cap(const eif_bert_t *bert)
{
    int cap = bert->config.max_seq_len > 0 ? bert->config.max_seq_len : 512;
    if (bert->max_t_alloc > 0 && cap > bert->max_t_alloc) cap = bert->max_t_alloc;
    return cap;
}

bool bert_tokens_valid(const eif_bert_t *bert, const int32_t *tokens, int T)
{
    for (int t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= bert->config.vocab_size) return false;
    return true;
}

/* =============================================================================
 * Model Loading (Zero-Copy mmap)
 * ============================================================================= */

static inline size_t align64(size_t sz)
{
    return (sz + 63) & ~63;
}

/* Limits far above any real encoder; inside them no size computed from the configuration overflows. */
static bool bert_config_plausible(const eif_bert_config_t *c)
{
    return c->dim > 0 && c->dim <= 1 << 17 && c->intermediate_dim > 0 && c->intermediate_dim <= 1 << 18 &&
           c->n_layers > 0 && c->n_layers <= 1024 && c->n_heads > 0 && c->n_heads <= 4096 && c->n_heads <= c->dim &&
           c->max_seq_len > 0;
}

/* The INT8 layouts store rows of whole 32-element blocks. */
static bool bert_blocks_whole(const eif_bert_config_t *c)
{
    return c->qtype == 0 || (c->dim % 32 == 0 && c->intermediate_dim % 32 == 0);
}

/* Common setup for vocab hash table and scratch memory */
static int bert_setup_vocab_and_scratch(eif_bert_t *bert)
{
    int dim = bert->config.dim;
    int inter_dim = bert->config.intermediate_dim;
    int max_t = bert->config.max_seq_len;

    /* Detect tokenizer type:
     * 1. BPE (RoBERTa / GPT-2 / Granite): presence of byte-level Ġ (\xc4\xa0) tokens
     * 2. SentencePiece (XLM-RoBERTa / Multilingual-E5): presence of \xe2\x96\x81 tokens
     * 3. WordPiece (Classic MiniLM / BERT): ## subwords
     */
    int bpe_prefix_count = 0;
    int spm_prefix_count = 0;
    for (int t = 0; t < bert->vocab.vocab_size && t < 5000; t++) {
        if (!bert->vocab.tokens[t]) continue;
        const uint8_t *tk = (const uint8_t *)bert->vocab.tokens[t];
        if (tk[0] == 0xC4 && tk[1] == 0xA0) {
            bpe_prefix_count++;
        } else if (tk[0] == 0xE2 && tk[1] == 0x96 && tk[2] == 0x81) {
            spm_prefix_count++;
        }
    }

    if (bpe_prefix_count > 50) {
        bert->vocab.tok_type = EBERT_TOKENIZER_BPE;
        bert->vocab.is_spm_prefix = false;
        if (eif_bpe_tokenizer_init_from_vocab(&bert->vocab.bpe_tok, bert->vocab.tokens, NULL, bert->vocab.vocab_size,
                                              bert->vocab.cls_id, bert->vocab.sep_id) != 0) return -8;
        bert->vocab.bpe_tok.pretok_gpt2 = true;
    } else if (spm_prefix_count > 50) {
        bert->vocab.tok_type = EBERT_TOKENIZER_SPM;
        bert->vocab.is_spm_prefix = true;
    } else {
        bert->vocab.tok_type = EBERT_TOKENIZER_WORDPIECE;
        bert->vocab.is_spm_prefix = false;
    }

    /* Build fast O(1) hash lookup table dynamically sized to prevent collisions */
    int hash_size = 131072;
    while (hash_size < bert->vocab.vocab_size * 2) {
        hash_size <<= 1;
    }
    bert->vocab.hash_size = hash_size;
    bert->vocab.hash_mask = (uint32_t)hash_size - 1;

    bert->vocab.hash_table = (int32_t *)malloc((size_t)hash_size * sizeof(int32_t));
    if (!bert->vocab.hash_table) return -7;
    for (int i = 0; i < hash_size; i++) bert->vocab.hash_table[i] = -1;
    for (int t = 0; t < bert->vocab.vocab_size; t++) {
        if (!bert->vocab.tokens[t]) continue;
        uint32_t idx = ebert_hash_str(bert->vocab.tokens[t]) & bert->vocab.hash_mask;
        for (int step = 0; step < 256; step++) {
            uint32_t slot = (idx + step) & bert->vocab.hash_mask;
            if (bert->vocab.hash_table[slot] == -1) {
                bert->vocab.hash_table[slot] = (int32_t)t;
                break;
            }
        }
    }

    /* Allocate Scratch Activation Memory */
    /* Backbone dim (gemma-embedding2 embeds 512-d activations, outputs 768) */
    int dim_a = bert->config.dim_model > 0 ? bert->config.dim_model : dim;
    /* Hard cap on activation length: published RoPE encoders may advertise huge
     * contexts (EmbeddingGemma-2: 262144) -> scratch would be terabytes. */
    if (max_t > 4096) max_t = 2048;
    bert->max_t_alloc = max_t;
    /* gemma-embedding2 global layers use up to 512-d heads: Q scratch widens */
    int q_dim = (bert->config.n_embd_per_layer > 0 && bert->weights.g2_max_q_dim > dim_a)
                    ? bert->weights.g2_max_q_dim : dim_a;
    int proj_dim = (dim > dim_a) ? dim : dim_a; /* output projection may widen */
    bert->scratch_seq_x  = (float *)malloc((size_t)max_t * dim_a * sizeof(float));
    bert->scratch_seq_xb = (float *)malloc((size_t)max_t * dim_a * sizeof(float));
    bert->scratch_q      = (float *)malloc((size_t)max_t * q_dim * sizeof(float));
    bert->scratch_k      = (float *)malloc((size_t)max_t * dim_a * sizeof(float));
    bert->scratch_v      = (float *)malloc((size_t)max_t * dim_a * sizeof(float));
    bert->scratch_att    = (float *)malloc((size_t)bert->config.n_heads * max_t * max_t * sizeof(float));
    /* Gated FFN (GEGLU) needs a second [T x inter] buffer for the gate branch */
    size_t inter_mult = bert->config.arch_modern ? 3 : (bert->weights.ffn_gate_w || bert->config.arch_bilge ? 2 : 1); /* modern: fused up [2 ff] + gated result [ff] */
    bert->scratch_inter  = (float *)malloc((size_t)max_t * inter_dim * inter_mult * sizeof(float));
    bert->scratch_proj   = (float *)malloc((size_t)max_t * proj_dim * sizeof(float));
    if (bert->config.n_embd_per_layer > 0) {
        int dim_pl = bert->config.dim_model > 0 ? bert->config.dim_model : dim;
        bert->scratch_pl = (float *)malloc((size_t)max_t * (size_t)dim_pl * (size_t)bert->config.n_layers * sizeof(float));
        bert->scratch_g2 = (float *)malloc((size_t)max_t * dim_pl * sizeof(float));
        bert->scratch_attout = (float *)malloc((size_t)max_t * (size_t)bert->weights.g2_max_q_dim * sizeof(float));
    } else {
        bert->scratch_pl = NULL;
        bert->scratch_g2 = NULL;
        bert->scratch_attout = NULL;
    }

    if (!bert->scratch_seq_x || !bert->scratch_seq_xb || !bert->scratch_q ||
        !bert->scratch_k || !bert->scratch_v || !bert->scratch_att ||
        !bert->scratch_inter || !bert->scratch_proj ||
        (bert->config.n_embd_per_layer > 0 && (!bert->scratch_pl || !bert->scratch_g2 || !bert->scratch_attout))) {
        return -8;
    }

    bert->is_initialized = true;
    eif_bert_gpu_attach(bert);
    return 0;
}

/* The per-layer pointer arrays, zeroed; eif_bert_free releases what was allocated when one fails. */
static int bert_alloc_layer_arrays(eif_bert_t *bert, bool scales)
{
    const size_t n = (size_t)bert->config.n_layers;
    const void ***mats[] = {&bert->weights.q_w, &bert->weights.k_w, &bert->weights.v_w, &bert->weights.out_w,
                            &bert->weights.ffn_up_w, &bert->weights.ffn_down_w};
    const float ***vecs[] = {&bert->weights.q_b, &bert->weights.k_b, &bert->weights.v_b, &bert->weights.out_b,
                             &bert->weights.ffn_up_b, &bert->weights.ffn_down_b, &bert->weights.att_norm_w,
                             &bert->weights.att_norm_b, &bert->weights.ffn_norm_w, &bert->weights.ffn_norm_b};
    const float ***scale[] = {&bert->weights.q_w_scales, &bert->weights.k_w_scales, &bert->weights.v_w_scales,
                              &bert->weights.out_w_scales, &bert->weights.ffn_up_w_scales, &bert->weights.ffn_down_w_scales};
    for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++)
        if (!(*mats[i] = (const void **)calloc(n, sizeof(void *)))) return -1;
    for (size_t i = 0; i < sizeof(vecs) / sizeof(vecs[0]); i++)
        if (!(*vecs[i] = (const float **)calloc(n, sizeof(float *)))) return -1;
    for (size_t i = 0; scales && i < sizeof(scale) / sizeof(scale[0]); i++)
        if (!(*scale[i] = (const float **)calloc(n, sizeof(float *)))) return -1;
    return 0;
}

/* What the forward passes read of a layer's tensors, given as columns x rows: 'd' hidden width, 'i' FFN width,
 * '3' = 3 d (fused Q, K, V), 'I' = 2 i (fused gate), 'q' all heads, 'k' all KV heads, 'h' one head, '1' = 1. */
enum { ENC_PLAIN = 1, ENC_MODERN = 2, ENC_GEMMA = 4, ENC_GEMMA2 = 8, ENC_ALL = 15 };
static const struct { const char *fmt; char cols, rows; uint8_t enc; } LAYER_TENSORS[] = {
    {"blk.%d.attn_q.weight", 'd', 'q', ENC_ALL}, {"blk.%d.attn_k.weight", 'd', 'k', ENC_ALL},
    {"blk.%d.attn_v.weight", 'd', 'k', ENC_ALL}, {"blk.%d.attn_qkv.weight", 'd', '3', ENC_PLAIN | ENC_MODERN},
    {"blk.%d.attn_output.weight", 'q', 'd', ENC_ALL}, {"blk.%d.ffn_up.weight", 'd', 'i', ENC_ALL & ~ENC_MODERN},
    {"blk.%d.ffn_up.weight", 'd', 'I', ENC_MODERN}, {"blk.%d.ffn_gate.weight", 'd', 'i', ENC_ALL & ~ENC_MODERN},
    {"blk.%d.ffn_down.weight", 'i', 'd', ENC_ALL}, {"blk.%d.inp_gate.weight", 'd', 'd', ENC_GEMMA2},
    {"blk.%d.proj.weight", 'd', 'd', ENC_GEMMA2},
    /* the vectors are F32 whatever the type of the weights */
    {"blk.%d.attn_q.bias", 'q', '1', ENC_PLAIN | ENC_GEMMA}, {"blk.%d.attn_k.bias", 'k', '1', ENC_PLAIN | ENC_GEMMA},
    {"blk.%d.attn_v.bias", 'k', '1', ENC_PLAIN | ENC_GEMMA}, {"blk.%d.attn_qkv.bias", '3', '1', ENC_PLAIN},
    {"blk.%d.attn_output.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.ffn_up.bias", 'i', '1', ENC_PLAIN},
    {"blk.%d.ffn_down.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.attn_output_norm.weight", 'd', '1', ENC_PLAIN},
    {"blk.%d.attn_output_norm.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.layer_output_norm.weight", 'd', '1', ENC_PLAIN},
    {"blk.%d.layer_output_norm.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.attn_norm_2.weight", 'd', '1', ENC_PLAIN},
    {"blk.%d.attn_norm_2.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.attn_q_norm.weight", 'd', '1', ENC_PLAIN},
    {"blk.%d.attn_q_norm.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.attn_k_norm.weight", 'd', '1', ENC_PLAIN},
    {"blk.%d.attn_k_norm.bias", 'd', '1', ENC_PLAIN}, {"blk.%d.attn_q_norm.weight", 'h', '1', ENC_GEMMA | ENC_GEMMA2},
    {"blk.%d.attn_k_norm.weight", 'h', '1', ENC_GEMMA | ENC_GEMMA2},
    {"blk.%d.attn_norm.weight", 'd', '1', ENC_ALL & ~ENC_PLAIN}, {"blk.%d.ffn_norm.weight", 'd', '1', ENC_ALL & ~ENC_PLAIN},
    {"blk.%d.post_attention_norm.weight", 'd', '1', ENC_GEMMA | ENC_GEMMA2},
    {"blk.%d.post_ffw_norm.weight", 'd', '1', ENC_GEMMA | ENC_GEMMA2}, {"blk.%d.post_norm.weight", 'd', '1', ENC_GEMMA2},
    {"blk.%d.layer_output_scale.weight", '1', '1', ENC_GEMMA2} };

/* Refuses (-9) a model with a tensor smaller than its configuration says: it would be read past its end. */
static int bert_check_tensor_sizes(const eif_bert_t *bert, const gguf_tensor_desc_t *tdescs, uint64_t n_tensors)
{
    const eif_bert_config_t *c = &bert->config;
    const int enc = c->arch_modern ? ENC_MODERN : c->norm_style == 0 ? ENC_PLAIN : c->n_embd_per_layer > 0 ? ENC_GEMMA2 : ENC_GEMMA;
    const uint64_t dim = (uint64_t)(c->dim_model > 0 ? c->dim_model : c->dim), inter = (uint64_t)c->intermediate_dim;
    const uint32_t weight_type = c->qtype == 2 ? GGUF_TYPE_Q8_0 : GGUF_TYPE_F32;
    const gguf_tensor_desc_t *td;
    char name[128];
    for (int l = 0; l < c->n_layers; l++) {
        uint64_t head = dim / (uint64_t)c->n_heads, all_q = dim, all_kv = dim;
        if (enc == ENC_GEMMA && c->n_kv_heads > 0) all_kv = head * (uint64_t)c->n_kv_heads;
        if (enc == ENC_GEMMA2) {
            head = (uint64_t)bert->weights.g2_head_dim[l];
            all_q = head * (uint64_t)c->n_heads;
            all_kv = head * (uint64_t)bert->weights.g2_n_kv[l];
        }
        for (size_t u = 0; u < sizeof(LAYER_TENSORS) / sizeof(LAYER_TENSORS[0]); u++) {
            if (!(LAYER_TENSORS[u].enc & enc)) continue;
            snprintf(name, sizeof(name), LAYER_TENSORS[u].fmt, l);
            if (!(td = gguf_find_desc(tdescs, n_tensors, name))) continue;
            uint64_t want = 1;
            const char shape[2] = {LAYER_TENSORS[u].cols, LAYER_TENSORS[u].rows};
            for (int s = 0; s < 2; s++) {
                switch (shape[s]) {
                case 'd': want *= dim; break;
                case '3': want *= 3 * dim; break;
                case 'i': want *= inter; break;
                case 'I': want *= 2 * inter; break;
                case 'q': want *= all_q; break;
                case 'k': want *= all_kv; break;
                case 'h': want *= head; break;
                default: break;
                }
            }
            if (!bert_tensor_covers(td, shape[1] == '1' ? GGUF_TYPE_F32 : weight_type, want)) goto too_small;
        }
    }
    const struct { const char *name; uint64_t want; uint32_t type; } once[] = {
        {"token_embd_norm.weight", dim, GGUF_TYPE_F32}, {"token_embd_norm.bias", dim, GGUF_TYPE_F32},
        {"token_types.weight", dim * (uint64_t)bert->weights.type_rows, GGUF_TYPE_F32},
        {"output_norm.weight", dim, GGUF_TYPE_F32}, {"per_layer_proj_norm.weight", dim, GGUF_TYPE_F32},
        {"output.weight", dim * (uint64_t)c->dim, weight_type} };
    for (size_t u = 0; u < sizeof(once) / sizeof(once[0]); u++) {
        if (strcmp(once[u].name, "output.weight") == 0 && enc != ENC_GEMMA2) continue; /* not read */
        snprintf(name, sizeof(name), "%s", once[u].name);
        td = gguf_find_desc(tdescs, n_tensors, name);
        if (td && !bert_tensor_covers(td, once[u].type, once[u].want)) goto too_small;
    }
    return 0;

too_small:
    fprintf(stderr, "eif_bert: tensor %s (type %u) is smaller than the model configuration needs\n", name, td->type);
    return -9;
}

/* 1. Native GGUF BERT Loader */
static int eif_bert_load_gguf(eif_bert_t *bert, const uint8_t *addr, size_t file_sz)
{
    const uint8_t *p = addr;
    const uint8_t *end = addr + file_sz;
    if (!gguf_has_bytes(p, end, 24)) return -5;
    uint32_t magic = gguf_read_u32(&p);
    uint32_t ver   = gguf_read_u32(&p);
    uint64_t n_tensors = gguf_read_u64(&p);
    uint64_t n_kv      = gguf_read_u64(&p);

    if (magic != GGUF_MAGIC) return -5;
    (void)ver;

    uint32_t alignment = 32;
    int dim = 384, inter_dim = 1536, n_layers = 6, n_heads = 12, max_seq = 512;
    int n_kv_heads = 0, n_embd_pl = 0, dim_out = 0;
    float rope_freq = 0.0f, rope_freq_swa = 0.0f, rms_eps = 0.0f;
    int sliding_window = 0;
    int tok_model_bert = 0, tok_model_known = 0, tok_model_unigram = 0, tok_model_spm = 0, tok_model_gemma4 = 0, add_space_prefix = 1, pre_kind = 0, tok_model_gpt2 = 0, swa_pattern = 0;
    float nq_rope_factor = 0.0f, nq_rope_low = 0.0f, nq_rope_high = 0.0f, nq_rope_orig = 0.0f;
    int nq_version = 0;
    char hidden_act[16] = "";
    char arch_name[64] = {0};
    uint64_t n_scores = 0;
    const uint64_t max_strings = 1u << 28; /* tokens or merges */

    for (uint64_t i = 0; i < n_kv; i++) {
        char key[128];
        if (gguf_read_str_bounded(&p, end, key, sizeof(key)) != 0) return -6;
        if (!gguf_has_bytes(p, end, 4)) return -6;
        uint32_t vtype = gguf_read_u32(&p);
        /* The branches below read the value without checks of their own. A few
         * read a u32 whatever the type, hence the 4 bytes. */
        const uint8_t *value_end = p;
        if (gguf_skip_value(&value_end, end, vtype) != 0 || !gguf_has_bytes(p, end, 4)) {
            fprintf(stderr, "eif_bert: corrupt or unsupported value (type %u) for key '%s'\n", vtype, key);
            return -6;
        }

        if (strcmp(key, "general.architecture") == 0 && vtype == 8) {
            if (gguf_read_str_bounded(&p, end, arch_name, sizeof(arch_name)) != 0) return -6;
            continue;
        } else if (strcmp(key, "tokenizer.ggml.model") == 0 && vtype == 8) {
            char tm[32];
            if (gguf_read_str_bounded(&p, end, tm, sizeof(tm)) != 0) return -6;
            tok_model_bert = (strcmp(tm, "bert") == 0);
            tok_model_unigram = (strcmp(tm, "t5") == 0);
            tok_model_spm = (strcmp(tm, "llama") == 0 || strcmp(tm, "gemma4") == 0);
            tok_model_gemma4 = (strcmp(tm, "gemma4") == 0);
            tok_model_gpt2 = (strcmp(tm, "gpt2") == 0);
            tok_model_known = 1;
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && vtype == 8) {
            char pre[64];
            gguf_read_str(&p, pre, sizeof(pre));
            pre_kind = strcmp(pre, "granite-embed-multi-97m") == 0 ? 2 : strcmp(pre, "bilge") == 0 ? 3 : (strcmp(pre, "roberta-bpe") == 0 || strcmp(pre, "gpt-2") == 0 || strcmp(pre, "jina-v2-code") == 0 || strcmp(pre, "jina-v2-de") == 0 || strcmp(pre, "jina-v2-es") == 0 || strcmp(pre, "default") == 0) ? 1 : 0;
        } else if ((strcmp(key, "nanoquant.version") == 0 || strcmp(key, "bilge.nanoquant_version") == 0) && vtype == 4) {
            nq_version = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "nanoquant.rope.factor") == 0 && vtype == 6) {
            memcpy(&nq_rope_factor, p, 4); p += 4;
        } else if (strcmp(key, "nanoquant.rope.low_freq_factor") == 0 && vtype == 6) {
            memcpy(&nq_rope_low, p, 4); p += 4;
        } else if (strcmp(key, "nanoquant.rope.high_freq_factor") == 0 && vtype == 6) {
            memcpy(&nq_rope_high, p, 4); p += 4;
        } else if (strcmp(key, "nanoquant.rope.original_context_length") == 0 && vtype == 6) {
            memcpy(&nq_rope_orig, p, 4); p += 4;
        } else if (strstr(key, "attention.sliding_window_pattern") && vtype == 4) {
            swa_pattern = (int)gguf_read_u32(&p);
        } else if (strstr(key, ".hidden_activation") && vtype == 8) {
            gguf_read_str(&p, hidden_act, sizeof(hidden_act));
        } else if (strcmp(key, "general.alignment") == 0) {
            alignment = gguf_read_u32(&p);
        } else if (strstr(key, ".embedding_length") && strcmp(strstr(key, ".embedding_length"), ".embedding_length") == 0 && vtype == 4) {
            /* exact-suffix match: must not swallow "..._per_layer_input" / "..._out" */
            dim = (int)gguf_read_u32(&p);
        } else if (strstr(key, ".embedding_length_per_layer_input") && vtype == 4) {
            n_embd_pl = (int)gguf_read_u32(&p);
        } else if (strstr(key, ".embedding_length_out") && vtype == 4) {
            dim_out = (int)gguf_read_u32(&p);
        } else if (strstr(key, "feed_forward_length") && !strstr(key, "expert") && vtype == 4) {
            inter_dim = (int)gguf_read_u32(&p);
        } else if (strstr(key, "block_count") && vtype == 4) {
            n_layers = (int)gguf_read_u32(&p);
        } else if (strstr(key, "head_count_kv")) {
            if (vtype == 4 || vtype == 5) n_kv_heads = (int)gguf_read_u32(&p);
            else if (vtype == 0 || vtype == 1 || vtype == 7) n_kv_heads = *p++;
            else if (gguf_skip_value(&p, end, vtype) != 0) return -6; /* array (gemma-embedding2): per-layer values derived from tensor dims */
        } else if (strstr(key, "head_count") && vtype == 4) {
            n_heads = (int)gguf_read_u32(&p);
        } else if (strstr(key, "attention.sliding_window") && !strstr(key, "pattern") && vtype == 4) {
            sliding_window = (int)gguf_read_u32(&p);
        } else if (strstr(key, "rope.freq_base_swa")) {
            if (vtype == 6) { float f; memcpy(&f, p, 4); p += 4; rope_freq_swa = f; } else if (gguf_skip_value(&p, end, vtype) != 0) return -6;
        } else if (strstr(key, ".rope.freq_base") && vtype == 6) {
            float f; memcpy(&f, p, 4); p += 4; rope_freq = f;
        } else if ((strstr(key, "rms_epsilon") || strstr(key, "norm_epsilon")) && vtype == 6) {
            float f; memcpy(&f, p, 4); p += 4; rms_eps = f;
        } else if (strstr(key, "context_length") && vtype == 4) {
            max_seq = (int)gguf_read_u32(&p);
        } else if (strstr(key, "attention.alibi")) {
            if (vtype == 7) {
                bert->config.use_alibi = (*p++ != 0);
            } else if (vtype == 4) {
                bert->config.use_alibi = (gguf_read_u32(&p) != 0);
            } else if (gguf_skip_value(&p, end, vtype) != 0) return -6;
        } else if (strstr(key, "pooling_type") && vtype == 4) {
            bert->config.pooling_type = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            bert->vocab.cls_id = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            bert->vocab.sep_id = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.unknown_token_id") == 0) {
            bert->vocab.unk_id = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0) {
            bert->vocab.pad_id = (int)gguf_read_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.add_space_prefix") == 0 && vtype == 7) {
            add_space_prefix = (*p++ != 0);
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vtype == 9) {
            if (!gguf_has_bytes(p, end, 12)) return -6;
            uint32_t itype = gguf_read_u32(&p);
            uint64_t count = gguf_read_u64(&p);
            if (itype != 8) { fprintf(stderr, "eif_bert: tokenizer.ggml.merges is not a string array\n"); return -6; }
            if (count > (uint64_t)(end - p) / 8 + 1 || count > max_strings || bert->vocab.merge_strs) return -6;
            bert->vocab.merge_strs = (char **)calloc((size_t)count, sizeof(char *));
            if (!bert->vocab.merge_strs) return -8;
            bert->vocab.n_merges = (int)count;
            for (uint64_t mi = 0; mi < count; mi++) {
                if (!gguf_has_bytes(p, end, 8)) return -6;
                uint64_t slen = gguf_read_u64(&p);
                if (slen == UINT64_MAX || !gguf_has_bytes(p, end, slen)) return -6;
                bert->vocab.merge_strs[mi] = (char *)malloc((size_t)slen + 1);
                if (!bert->vocab.merge_strs[mi]) return -8;
                memcpy(bert->vocab.merge_strs[mi], p, (size_t)slen);
                bert->vocab.merge_strs[mi][slen] = '\0';
                p += slen;
            }
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && vtype == 9) {
            if (!gguf_has_bytes(p, end, 12)) return -6;
            uint32_t itype = gguf_read_u32(&p);
            uint64_t count = gguf_read_u64(&p);
            if (itype != 6) { fprintf(stderr, "eif_bert: tokenizer.ggml.scores is not float32\n"); return -6; }
            if (count > (uint64_t)(end - p) / 4 || bert->vocab.scores) return -6;
            n_scores = count;
            bert->vocab.scores = (float *)malloc((size_t)count * sizeof(float));
            if (!bert->vocab.scores) return -8;
            memcpy(bert->vocab.scores, p, (size_t)count * sizeof(float));
            p += count * 4;
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0) {
            if (vtype != 9) { fprintf(stderr, "eif_bert: tokenizer.ggml.tokens wrong type %u\n", vtype); return -6; }
            if (!gguf_has_bytes(p, end, 12)) return -6;
            uint32_t itype = gguf_read_u32(&p);
            uint64_t count = gguf_read_u64(&p);
            if (itype != 8) { fprintf(stderr, "eif_bert: tokenizer.ggml.tokens is not a string array\n"); return -6; }
            if (count > (uint64_t)(end - p) / 8 + 1 || count > max_strings || bert->vocab.tokens) return -6;

            bert->vocab.vocab_size = (int)count;
            bert->vocab.tokens = (char **)calloc((size_t)count, sizeof(char *));
            if (!bert->vocab.tokens) return -8;
            if (bert->vocab.cls_id < 0) bert->vocab.cls_id = 101;
            if (bert->vocab.sep_id < 0) bert->vocab.sep_id = 102;
            if (bert->vocab.unk_id < 0) bert->vocab.unk_id = 100;
            if (bert->vocab.pad_id < 0) bert->vocab.pad_id = 0;

            for (uint64_t t = 0; t < count; t++) {
                if (!gguf_has_bytes(p, end, 8)) return -6;
                uint64_t slen = gguf_read_u64(&p);
                if (slen == UINT64_MAX || !gguf_has_bytes(p, end, slen)) return -6;
                bert->vocab.tokens[t] = (char *)malloc((size_t)slen + 1);
                if (!bert->vocab.tokens[t]) return -8;
                memcpy(bert->vocab.tokens[t], p, (size_t)slen);
                bert->vocab.tokens[t][slen] = '\0';
                p += slen;

                if (strcmp(bert->vocab.tokens[t], "[CLS]") == 0 || strcmp(bert->vocab.tokens[t], "<s>") == 0) bert->vocab.cls_id = (int)t;
                else if (strcmp(bert->vocab.tokens[t], "[SEP]") == 0 || strcmp(bert->vocab.tokens[t], "</s>") == 0) bert->vocab.sep_id = (int)t;
                else if (strcmp(bert->vocab.tokens[t], "[UNK]") == 0 || strcmp(bert->vocab.tokens[t], "<unk>") == 0) bert->vocab.unk_id = (int)t;
                else if (strcmp(bert->vocab.tokens[t], "[PAD]") == 0 || strcmp(bert->vocab.tokens[t], "<pad>") == 0) bert->vocab.pad_id = (int)t;
            }
        } else {
            p = value_end; /* not used by the loader */
        }
    }

    bert->config.dim = dim;
    bert->config.dim_model = 0;
    bert->config.intermediate_dim = inter_dim;
    bert->config.n_layers = n_layers;
    bert->config.n_heads = n_heads;
    bert->config.max_seq_len = max_seq;
    if (!bert_config_plausible(&bert->config)) {
        fprintf(stderr, "eif_bert: implausible model configuration (dim %d, ffn %d, layers %d, heads %d, context %d)\n",
                dim, inter_dim, n_layers, n_heads, max_seq);
        return -6;
    }
    if (bert->vocab.scores && n_scores < (uint64_t)bert->vocab.vocab_size) {
        fprintf(stderr, "eif_bert: tokenizer.ggml.scores has fewer entries than tokenizer.ggml.tokens\n");
        return -6;
    }
    bert->config.n_kv_heads = n_kv_heads;
    bert->config.rope_freq_base = rope_freq > 0.0f ? rope_freq : 10000.0f;
    bert->config.rope_freq_base_swa = rope_freq_swa > 0.0f ? rope_freq_swa : 10000.0f;
    bert->config.sliding_window = sliding_window;
    /* llama.cpp lowercases for tokenizer.ggml.model == "bert" (uncased WordPiece, stored with a
     * "\xe2\x96\x81" word-start marker) and not for SentencePiece models; the SPM branch used to
     * skip lowercasing altogether, so every capitalised word of MiniLM/BGE/E5/Arctic became [UNK]. */
    bert->vocab.unigram = tok_model_unigram && bert->vocab.scores != NULL;
    bert->vocab.spm_bigram = tok_model_spm && bert->vocab.scores != NULL && !(tok_model_gemma4 && bert->vocab.n_merges > 0);
    bert->vocab.bpe_merges = tok_model_gemma4 && bert->vocab.n_merges > 0;
    bert->vocab.byte_bpe = (tok_model_gpt2 && bert->vocab.n_merges > 0) ? pre_kind : 0;
    if ((bert->vocab.bpe_merges || bert->vocab.byte_bpe) && ebert_build_merge_table(&bert->vocab) != 0) return -8;
    bert->vocab.add_space_prefix = add_space_prefix != 0;
    bert->vocab.lowercase = tok_model_known ? (tok_model_bert != 0) : true;
    { const char *kc = getenv("EIF_SPM_KEEP_CASE"); if (kc && kc[0] == '1') bert->vocab.lowercase = false; }
    if (alignment == 0) alignment = 32;
    if (alignment < 4 || (alignment & (alignment - 1)) != 0) return -6;
    bert->config.norm_eps = rms_eps > 0.0f ? rms_eps : 1e-12f;
    bert->config.head_dim = dim / n_heads;
    bert->config.att_type = 0;
    bert->config.norm_style = 0;
    bert->config.use_rope = false;
    bert->config.ffn_silu = false;
    if (strcmp(arch_name, "nomic-bert") == 0) { bert->config.use_rope = true; bert->config.ffn_silu = true; }
    bert->config.arch_modern = strcmp(arch_name, "modern-bert") == 0;
    bert->config.arch_bilge = (strcmp(arch_name, "llama") == 0) && (pre_kind == 3 || nq_version > 0);
    if (bert->config.arch_bilge && bert->config.norm_eps <= 0.0f) bert->config.norm_eps = 1e-5f;
    bert->config.rope_scale_factor = nq_rope_factor > 0.0f ? nq_rope_factor : (pre_kind == 3 ? 32.0f : 1.0f);
    bert->config.rope_low_freq = nq_rope_low > 0.0f ? nq_rope_low : 1.0f;
    bert->config.rope_high_freq = nq_rope_high > 0.0f ? nq_rope_high : 4.0f;
    bert->config.rope_orig_max = nq_rope_orig > 0.0f ? nq_rope_orig : 8192.0f;
    bert->config.swa_pattern = swa_pattern > 0 ? swa_pattern : 3;
    if (bert->config.arch_modern) bert->config.ffn_silu = strcmp(hidden_act, "silu") == 0;
    bert->config.emb_scale = 0.0f;
    bert->config.attn_scale = 0.0f;
    bert->config.n_embd_per_layer = 0;

    if (strstr(arch_name, "gemma-embedding") != NULL) {
        /* Gemma-embedding family (EmbeddingGemma 1/2 text encoder):
         * bidirectional RoPE attention + GQA + QK-RMSNorm + gated-GELU FFN,
         * Gemma RMS * (1+w) normalization everywhere, mean pooling. */
        bert->config.att_type = 2;
        bert->config.norm_style = 1;
        bert->config.emb_scale = sqrtf((float)dim); /* gemma3: embd *= sqrt(n_embd) */
        {
            const char *env = getenv("EIF_GEMMA_SCALE");
            if (env && env[0] == '0') bert->config.emb_scale = 0.0f;
        }
    }
    if (strstr(arch_name, "gemma-embedding2") != NULL) {
        /* EmbeddingGemma-2 (Gemma4 backbone, 0.3B text): per-layer embeddings +
         * per-layer GQA head config + mixed rope bases + final 768-d projection.
         * QK-norm makes attention scaling unnecessary (attn_scale == 1.0). */
        bert->config.n_embd_per_layer = n_embd_pl > 0 ? n_embd_pl : dim;
        bert->config.dim_model = dim;
        /* config.dim becomes the OUTPUT embedding dim (embedding_length_out) */
        if (dim_out > 0 && dim_out != dim) dim = dim_out;
        if (dim > 1 << 17 || (int64_t)bert->config.dim_model * n_layers > 1 << 18) return -6;
        bert->config.dim = dim;
        bert->config.attn_scale = 1.0f;
    }

    /* Parse tensor directory */
    if (n_tensors > (uint64_t)(end - p) / 16 + 1 || n_tensors > INT32_MAX) return -6;
    gguf_tensor_desc_t *tdescs = (gguf_tensor_desc_t *)calloc((size_t)n_tensors, sizeof(gguf_tensor_desc_t));
    if (!tdescs) return -7;

    for (uint64_t t = 0; t < n_tensors; t++) {
        if (gguf_read_tensor_desc(&p, end, &tdescs[t]) != 0) {
            free(tdescs);
            return -6;
        }
    }

    size_t header_len = (size_t)(p - addr);
    size_t data_start_offset = (header_len + alignment - 1) & ~(size_t)(alignment - 1);
    const uint8_t *data_start = addr + data_start_offset;
    if (data_start_offset > file_sz ||
        !gguf_tensors_in_file(tdescs, n_tensors, (uint64_t)file_sz - data_start_offset)) {
        fprintf(stderr, "eif_bert: tensor data runs past the end of the file; the model is incomplete, download it again\n");
        free(tdescs);
        return -6;
    }

    if (bert->config.arch_bilge) {
        int rc = eif_bilge_bind(bert, tdescs, (int)n_tensors, data_start);
        free(tdescs);
        if (rc != 0) return rc;
        return bert_setup_vocab_and_scratch(bert);
    }

    uint32_t tok_type = 0;
    bert->weights.token_emb = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "token_embd.weight", &tok_type);
    bert->config.qtype = (tok_type == 8) ? 2 : 0; /* 2 = Native GGUF Q8_0 interleaved */
    {   /* The encoder kernels take F32 or Q8_0 weights only. An F16 (or K-quant) file would otherwise be read as
         * F32 and crash in the GEMM, so refuse it here with a usable message. */
        uint32_t q0_type = tok_type;
        int has_q0 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "blk.0.attn_q.weight", &q0_type) != NULL;
        if (bert->weights.token_emb && ((tok_type != 0 && tok_type != 8) || (has_q0 && q0_type != tok_type))) {
            fprintf(stderr, "eif_bert: weight type %u (token_embd) / %u (blk.0.attn_q) is not supported: "
                    "use an F32 or Q8_0 GGUF of this model\n", tok_type, q0_type);
            free(tdescs);
            return -10;
        }
    }

    /* The rows the table really has: config.vocab_size bounds the token ids in the forward pass. */
    if (bert->weights.token_emb) {
        const int width = bert->config.dim_model > 0 ? bert->config.dim_model : dim;
        uint64_t rows = gguf_tensor_elems(gguf_find_desc(tdescs, n_tensors, "token_embd.weight")) / (uint64_t)width;
        bert->config.vocab_size = rows < INT32_MAX ? (int)rows : INT32_MAX;
        if (bert->config.qtype != 0 && (width % 32 != 0 || !bert_blocks_whole(&bert->config))) {
            fprintf(stderr, "eif_bert: Q8_0 weights need widths of whole 32-element blocks (dim %d, ffn %d)\n", width, inter_dim);
            free(tdescs);
            return -9;
        }
    }

    uint32_t pos_type = 0;
    const void *raw_pos = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "position_embd.weight", &pos_type);
    /* Actual row count of the position table: never trust max_seq blindly —
     * several published GGUF encoders store fewer positional rows than
     * bert.context_length, and reading past the table produces NaN. */
    bert->weights.pos_rows = max_seq;
    if (raw_pos) {
        uint64_t rows = gguf_tensor_elems(gguf_find_desc(tdescs, n_tensors, "position_embd.weight")) / (uint64_t)dim;
        if (rows == 0 || rows > INT32_MAX || (pos_type == 8 && dim % 32 != 0) || (pos_type != 0 && pos_type != 1 && pos_type != 8)) {
            fprintf(stderr, "eif_bert: position_embd.weight (type %u, %llu rows) is not usable\n", pos_type, (unsigned long long)rows);
            free(tdescs);
            return -10;
        }
        bert->weights.pos_rows = (int)rows;
    }
    if (raw_pos && pos_type != 0) { /* Q8_0 or F16: expand to F32, only the rows that exist in the file */
        const size_t n_pos = (size_t)bert->weights.pos_rows * (size_t)dim;
        float *table = (float *)malloc(n_pos * sizeof(float));
        if (!table) { free(tdescs); return -8; }
        if (pos_type == 8) {
            for (size_t b = 0; b < n_pos / 32; b++) {
                const uint8_t *blk = (const uint8_t *)raw_pos + b * 34;
                float scale = fp16_to_fp32(*(const uint16_t *)blk);
                const int8_t *wb = (const int8_t *)(blk + 2);
                for (int c = 0; c < 32; c++) table[b * 32 + c] = (float)wb[c] * scale;
            }
        } else {
            for (size_t i = 0; i < n_pos; i++) table[i] = fp16_to_fp32(((const uint16_t *)raw_pos)[i]);
        }
        bert->weights.pos_emb = table;
        bert->weights.pos_emb_allocated = true;
    } else {
        bert->weights.pos_emb = (const float *)raw_pos;
        bert->weights.pos_emb_allocated = false;
    }
    if (raw_pos == NULL) {
        /* RoPE models (gemma-embedding) have no absolute position table on
         * purpose — they use rotary embeddings, not ALiBi. */
        if (bert->config.norm_style == 0 && !bert->config.use_rope && !bert->config.arch_modern) bert->config.use_alibi = true;
    }
    bert->weights.type_emb   = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "token_types.weight", NULL);
    bert->weights.type_rows  = 1;
    if (bert->weights.type_emb) {
        const gguf_tensor_desc_t *tt = gguf_find_desc(tdescs, n_tensors, "token_types.weight");
        if (tt->n_dims > 1 && tt->ne[1] > 0) bert->weights.type_rows = tt->ne[1] < 256 ? (int)tt->ne[1] : 256; /* segment ids are bytes */
    }
    {   /* cross-encoder / reranker head, see cls_mode in eif_bert.h */
        uint32_t ct = 0, cot = 0;
        const void *cw = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "cls.weight", &ct);
        const float *cb = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "cls.bias", NULL);
        const void *co = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "cls.output.weight", &cot);
        const float *cob = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "cls.output.bias", NULL);
        int cw_rows = 0;   /* second dimension of cls.weight: dim for a dense layer, 1 (or absent) for a projection */
        for (int ti = 0; ti < (int)n_tensors; ti++)
            if (strcmp(tdescs[ti].name, "cls.weight") == 0) cw_rows = tdescs[ti].n_dims > 1 ? (int)tdescs[ti].ne[1] : 1;
        {   /* the sizes each of the three layouts below reads */
            const int dense = cw && cb && co && cw_rows == dim;
            const struct { const char *name; uint64_t want; } head[] = {
                {"cls.weight", dense ? (uint64_t)dim * (uint64_t)dim : (uint64_t)dim}, {"cls.bias", dense ? (uint64_t)dim : 1},
                {"cls.output.weight", (uint64_t)dim}, {"cls.output.bias", 1} };
            for (size_t u = 0; u < sizeof(head) / sizeof(head[0]); u++) {
                const gguf_tensor_desc_t *td = gguf_find_desc(tdescs, n_tensors, head[u].name);
                if (!td || (gguf_tensor_elems(td) >= head[u].want && (u % 2 == 0 || td->type == GGUF_TYPE_F32) &&
                            (td->type != GGUF_TYPE_Q8_0 || dim % 32 == 0))) continue;
                fprintf(stderr, "eif_bert: reranker head tensor %s (type %u) does not fit the model\n", td->name, td->type);
                free(tdescs);
                return -9;
            }
        }
        /* [dim] vector as FP32: used in place when FP32, converted when FP16 */
        #define CLS_VEC_F32(src, type, owned, out) do { \
            if ((type) == 0) (out) = (const float *)(src); \
            else if ((type) == 1) { \
                float *f_ = (float *)malloc((size_t)dim * sizeof(float)); \
                if (!f_) { free(tdescs); return -8; } \
                for (int i_ = 0; i_ < dim; i_++) f_[i_] = fp16_to_fp32(((const uint16_t *)(src))[i_]); \
                (owned) = f_; (out) = f_; \
            } else { fprintf(stderr, "eif_bert: reranker head tensor type %u unsupported\n", (type)); free(tdescs); return -10; } \
        } while (0)
        if (cw && cb && co && cw_rows == dim) {
            if (ct == 8) { bert->weights.cls_w = cw; bert->weights.cls_qtype = 2; }
            else if (ct == 0) { bert->weights.cls_w = cw; bert->weights.cls_qtype = 0; }
            else if (ct == 1) {
                float *f = (float *)malloc((size_t)dim * dim * sizeof(float));
                if (!f) { free(tdescs); return -8; }
                for (size_t i = 0; i < (size_t)dim * dim; i++) f[i] = fp16_to_fp32(((const uint16_t *)cw)[i]);
                bert->weights.cls_w_owned = f; bert->weights.cls_w = f; bert->weights.cls_qtype = 0;
            } else { fprintf(stderr, "eif_bert: cls.weight type %u unsupported\n", ct); free(tdescs); return -10; }
            bert->weights.cls_b = cb;
            CLS_VEC_F32(co, cot, bert->weights.cls_out_w_owned, bert->weights.cls_out_w);
            bert->weights.cls_out_b = cob ? cob[0] : 0.0f;
            bert->weights.cls_mode = 1;
        } else if (!cw && co) {
            CLS_VEC_F32(co, cot, bert->weights.cls_out_w_owned, bert->weights.cls_out_w);
            bert->weights.cls_out_b = cob ? cob[0] : 0.0f;
            bert->weights.cls_mode = 2;
        } else if (cw && !co && cw_rows == 1) {
            CLS_VEC_F32(cw, ct, bert->weights.cls_out_w_owned, bert->weights.cls_out_w);
            bert->weights.cls_out_b = cb ? cb[0] : 0.0f;
            bert->weights.cls_mode = 3;
        }
        #undef CLS_VEC_F32
    }
    bert->weights.emb_norm_w = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "token_embd_norm.weight", NULL);
    bert->weights.emb_norm_b = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "token_embd_norm.bias", NULL);

    if (bert_alloc_layer_arrays(bert, false) != 0) { free(tdescs); return -8; }
    bert->weights.ffn_gate_w     = NULL;
    bert->weights.q_norm_w = bert->weights.q_norm_b = NULL;
    bert->weights.k_norm_w = bert->weights.k_norm_b = NULL;

    /* Optional tensors: probe layer 0 to decide whether to allocate the arrays */
    {
        int has_gate  = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "blk.0.ffn_gate.weight", NULL) != NULL;
        int has_qkn   = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "blk.0.attn_q_norm.weight", NULL) != NULL;
        int has_norm2 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "blk.0.attn_norm_2.weight", NULL) != NULL;
        if (has_gate) bert->weights.ffn_gate_w = (const void **)calloc((size_t)n_layers, sizeof(void *));
        if (has_qkn) {
            bert->weights.q_norm_w = (const float **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.q_norm_b = (const float **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.k_norm_w = (const float **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.k_norm_b = (const float **)calloc((size_t)n_layers, sizeof(void *));
        }
        if (has_norm2) {
            bert->weights.att_norm2_w = (const float **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.att_norm2_b = (const float **)calloc((size_t)n_layers, sizeof(void *));
        }
        if ((has_gate && !bert->weights.ffn_gate_w) ||
            (has_qkn && (!bert->weights.q_norm_w || !bert->weights.q_norm_b || !bert->weights.k_norm_w || !bert->weights.k_norm_b)) ||
            (has_norm2 && (!bert->weights.att_norm2_w || !bert->weights.att_norm2_b))) {
            free(tdescs);
            return -8;
        }
    }

    char tname[128];
    for (int l = 0; l < n_layers; l++) {
        snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);
        bert->weights.q_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.attn_q.bias", l);
        bert->weights.q_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);
        bert->weights.k_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.attn_k.bias", l);
        bert->weights.k_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);
        bert->weights.v_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.attn_v.bias", l);
        bert->weights.v_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);
        bert->weights.out_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.attn_output.bias", l);
        bert->weights.out_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.attn_output_norm.weight", l);
        bert->weights.att_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.attn_output_norm.bias", l);
        bert->weights.att_norm_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);
        bert->weights.ffn_up_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.bias", l);
        bert->weights.ffn_up_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);
        bert->weights.ffn_down_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.bias", l);
        bert->weights.ffn_down_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        snprintf(tname, sizeof(tname), "blk.%d.layer_output_norm.weight", l);
        bert->weights.ffn_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        snprintf(tname, sizeof(tname), "blk.%d.layer_output_norm.bias", l);
        bert->weights.ffn_norm_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);

        if (bert->weights.ffn_gate_w) {
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);
            bert->weights.ffn_gate_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        }
        if (bert->weights.q_norm_w) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l);
            bert->weights.q_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.bias", l);
            bert->weights.q_norm_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l);
            bert->weights.k_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.bias", l);
            bert->weights.k_norm_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        }
        if (bert->weights.att_norm2_w) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_norm_2.weight", l);
            bert->weights.att_norm2_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_norm_2.bias", l);
            bert->weights.att_norm2_b[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        }
    }

    /* Fused attn_qkv (nomic-bert): rows [0,dim) are Q, [dim,2dim) K, [2dim,3dim) V, so the three projections
     * are plain row offsets into the same tensor (Q8_0 / F32 only, the layouts bert_gemm reads). */
    for (int l = 0; l < n_layers; l++) {
        if (bert->weights.q_w[l] || !(bert->config.use_rope || bert->config.arch_modern)) continue; /* the two fused layouts we know */
        uint32_t ft = 0;
        snprintf(tname, sizeof(tname), "blk.%d.attn_qkv.weight", l);
        const uint8_t *f = (const uint8_t *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, &ft);
        size_t row = (bert->config.qtype == 2 && ft == 8) ? (size_t)(dim / 32) * 34 : (bert->config.qtype == 0 && ft == 0) ? (size_t)dim * 4 : 0;
        if (!f || !row) continue;
        bert->weights.q_w[l] = f;
        bert->weights.k_w[l] = f + row * (size_t)dim;
        bert->weights.v_w[l] = f + 2 * row * (size_t)dim;
        snprintf(tname, sizeof(tname), "blk.%d.attn_qkv.bias", l);
        const float *fb = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
        if (fb) { bert->weights.q_b[l] = fb; bert->weights.k_b[l] = fb + dim; bert->weights.v_b[l] = fb + 2 * dim; }
    }

    /* A missing projection used to load "successfully" and crash in the first GEMM. Refuse such files up front. */
    for (int l = 0; l < n_layers; l++) {
        if (!bert->weights.q_w[l] || !bert->weights.k_w[l] || !bert->weights.v_w[l] || !bert->weights.out_w[l] ||
            !bert->weights.ffn_up_w[l] || !bert->weights.ffn_down_w[l]) {
            fprintf(stderr, "eif_bert: architecture '%s' is not supported: layer %d lacks separate attn_q/k/v/output or ffn_up/down tensors "
                            "(unsupported fused layout)\n", arch_name, l);
            free(tdescs);
            return -9;
        }
    }

    /* The post-norm encoders use these norms in every layer without a NULL check. */
    if (!bert->weights.token_emb) {
        fprintf(stderr, "eif_bert: token_embd.weight is missing\n");
        free(tdescs);
        return -9;
    }
    if (bert->config.norm_style == 0 && !bert->config.arch_modern) {
        int bad = bert->weights.emb_norm_w ? -1 : 0;
        for (int l = 0; l < n_layers && bad < 0; l++)
            if (!bert->weights.att_norm_w[l] || !bert->weights.ffn_norm_w[l] ||
                (bert->weights.att_norm2_w && !bert->weights.att_norm2_w[l]) ||
                (bert->weights.q_norm_w && (!bert->weights.q_norm_w[l] || !bert->weights.k_norm_w[l])) ||
                (bert->weights.ffn_gate_w && !bert->weights.ffn_gate_w[l])) bad = l;
        if (bad >= 0) {
            fprintf(stderr, "eif_bert: architecture '%s' is not supported: token_embd_norm or the norm or gate "
                            "tensors of layer %d are missing\n", arch_name, bad);
            free(tdescs);
            return -9;
        }
    }

    /* ModernBERT: pre-norm weights (layer 0 has no attention norm) and the final norm */
    if (bert->config.arch_modern) {
        bert->weights.pre_attn_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
        bert->weights.pre_ffn_norm_w  = (const float **)calloc((size_t)n_layers, sizeof(float *));
        if (!bert->weights.pre_attn_norm_w || !bert->weights.pre_ffn_norm_w) { free(tdescs); return -8; }
        for (int l = 0; l < n_layers; l++) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
            bert->weights.pre_attn_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
            bert->weights.pre_ffn_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            if (!bert->weights.pre_ffn_norm_w[l] || (l > 0 && !bert->weights.pre_attn_norm_w[l])) {
                fprintf(stderr, "eif_bert: modern-bert layer %d lacks its norm weights\n", l);
                free(tdescs);
                return -9;
            }
        }
        bert->weights.output_norm_w = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "output_norm.weight", NULL);
        if (!bert->weights.output_norm_w || !bert->weights.emb_norm_w || bert->config.qtype != 2 ||
            bert->weights.token_emb == NULL) {
            fprintf(stderr, "eif_bert: modern-bert needs token_embd_norm, output_norm and Q8_0 weights\n");
            free(tdescs);
            return -9;
        }
    }

    /* gemma-embedding family: dedicated norm arrays + final norm + QK norms */
    if (bert->config.norm_style == 1) {
        bert->weights.pre_attn_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
        bert->weights.attn_post_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
        bert->weights.pre_ffn_norm_w  = (const float **)calloc((size_t)n_layers, sizeof(float *));
        bert->weights.post_ffw_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
        if (bert->weights.ffn_gate_w == NULL)
            bert->weights.ffn_gate_w = (const void **)calloc((size_t)n_layers, sizeof(void *));
        if (bert->weights.q_norm_w == NULL) {
            bert->weights.q_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
            bert->weights.k_norm_w = (const float **)calloc((size_t)n_layers, sizeof(float *));
        }
        if (!bert->weights.pre_attn_norm_w || !bert->weights.attn_post_norm_w || !bert->weights.pre_ffn_norm_w ||
            !bert->weights.post_ffw_norm_w || !bert->weights.ffn_gate_w || !bert->weights.q_norm_w || !bert->weights.k_norm_w) {
            free(tdescs);
            return -8;
        }
        const int kv_heads = bert->config.n_kv_heads > 0 ? bert->config.n_kv_heads : n_heads;
        if (bert->config.n_embd_per_layer == 0 && (kv_heads > n_heads || n_heads % kv_heads != 0)) {
            fprintf(stderr, "eif_bert: gemma-embedding bad head layout (%d heads, %d KV heads)\n", n_heads, kv_heads);
            free(tdescs);
            return -9;
        }
        for (int l = 0; l < n_layers; l++) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
            bert->weights.pre_attn_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.post_attention_norm.weight", l);
            bert->weights.attn_post_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
            bert->weights.pre_ffn_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", l);
            bert->weights.post_ffw_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l);
            bert->weights.q_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l);
            bert->weights.k_norm_w[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);
            bert->weights.ffn_gate_w[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
            if (!bert->weights.ffn_gate_w[l] ||
                (bert->config.n_embd_per_layer > 0 && (!bert->weights.q_norm_w[l] || !bert->weights.k_norm_w[l]))) {
                fprintf(stderr, "eif_bert: gemma-embedding layer %d lacks its ffn_gate or Q/K norm weights\n", l);
                free(tdescs);
                return -9;
            }
        }
        bert->weights.output_norm_w = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "output_norm.weight", NULL);
        /* Q/K RoPE norms carry no bias in this family */
        if (bert->weights.q_norm_b) memset(bert->weights.q_norm_b, 0, (size_t)n_layers * sizeof(float *));
        if (bert->weights.k_norm_b) memset(bert->weights.k_norm_b, 0, (size_t)n_layers * sizeof(float *));

        /* EmbeddingGemma-300m: the two sentence-transformers Dense layers (768->3072->768, no
         * activation) that run after mean pooling. llama.cpp applies them when the GGUF carries them;
         * without them the vectors live in a different space (cosine ~0 to llama.cpp). */
        {
            uint32_t t2 = 0, t3 = 0, tb2 = 0, tb3 = 0;
            const void *d2 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "dense_2.weight", &t2);
            const void *d3 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "dense_3.weight", &t3);
            const void *b2 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "dense_2.bias", &tb2);
            const void *b3 = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "dense_3.bias", &tb3);
            if (d2 || d3 || b2 || b3) {
                uint32_t want = bert->config.qtype == 2 ? 8u : 0u;
                int64_t n2[2] = {0, 0}, n3[2] = {0, 0};
                int nd2 = 0, nd3 = 0;
                int64_t nb2 = 0, nb3 = 0;
                for (int i = 0; i < (int)n_tensors; i++) {
                    if (strcmp(tdescs[i].name, "dense_2.weight") == 0) { nd2 = tdescs[i].n_dims; n2[0] = (int64_t)tdescs[i].ne[0]; n2[1] = (int64_t)tdescs[i].ne[1]; }
                    if (strcmp(tdescs[i].name, "dense_3.weight") == 0) { nd3 = tdescs[i].n_dims; n3[0] = (int64_t)tdescs[i].ne[0]; n3[1] = (int64_t)tdescs[i].ne[1]; }
                    if (strcmp(tdescs[i].name, "dense_2.bias") == 0) nb2 = (int64_t)tdescs[i].ne[0];
                    if (strcmp(tdescs[i].name, "dense_3.bias") == 0) nb3 = (int64_t)tdescs[i].ne[0];
                }
                int64_t dd = n2[1];
                if (!d2 || !d3 || t2 != want || t3 != want) {
                    fprintf(stderr, "eif_bert: gemma-embedding dense_2/dense_3 heads unsupported: need both, "
                                    "of the backbone's weight type %u (dense_2 %s type %u, dense_3 %s type %u)\n",
                            want, d2 ? "has" : "missing,", t2, d3 ? "has" : "missing,", t3);
                    free(tdescs);
                    return -10;
                }
                /* llama.cpp asserts dense_2_feat_in == n_embd and dense_3_feat_out == n_embd; a different
                 * shape would make the GEMM read past the tensor. Q8_0 rows are whole 32-blocks. */
                if (nd2 != 2 || nd3 != 2 || n2[0] != dim || dd <= 0 || dd > 1 << 24 || n3[0] != dd || n3[1] != dim ||
                    (want == 8u && (dd % 32) != 0) || bert->config.n_embd_per_layer > 0) {
                    fprintf(stderr, "eif_bert: gemma-embedding dense head has the wrong shape: dense_2 [%lld x %lld], "
                                    "dense_3 [%lld x %lld], expected [%d x N] and [N x %d]\n",
                            (long long)n2[0], (long long)n2[1], (long long)n3[0], (long long)n3[1], dim, dim);
                    free(tdescs);
                    return -10;
                }
                if ((b2 && (tb2 != 0 || nb2 != dd)) || (b3 && (tb3 != 0 || nb3 != dim))) {
                    fprintf(stderr, "eif_bert: gemma-embedding dense bias must be an F32 vector of the layer's output width\n");
                    free(tdescs);
                    return -10;
                }
                bert->weights.dense_2_w = d2;
                bert->weights.dense_3_w = d3;
                bert->weights.dense_2_b = (const float *)b2;
                bert->weights.dense_3_b = (const float *)b3;
                bert->weights.dense_dim = (int)dd;
            }
        }

        /* gemma-embedding2 (EmbeddingGemma-2): per-layer embeddings (PLE),
         * per-layer GQA head dims derived from tensor shapes, final output
         * projection. Reference: llama.cpp PR #30054 (models/gemma-embedding2.cpp). */
        if (bert->config.n_embd_per_layer > 0) {
            int dim_m = bert->config.dim_model;
            int max_head_dim = 0, min_kv = 1 << 30, max_q_dim = 0;
            bert->weights.g2_inp_gate  = (const void  **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.g2_proj      = (const void  **)calloc((size_t)n_layers, sizeof(void *));
            bert->weights.g2_post_norm = (const float **)calloc((size_t)n_layers, sizeof(float *));
            bert->weights.g2_out_scale = (const float **)calloc((size_t)n_layers, sizeof(float *));
            bert->weights.g2_head_dim  = (int *)calloc((size_t)n_layers, sizeof(int));
            bert->weights.g2_n_kv      = (int *)calloc((size_t)n_layers, sizeof(int));
            if (!bert->weights.g2_inp_gate || !bert->weights.g2_proj ||
                !bert->weights.g2_post_norm || !bert->weights.g2_out_scale ||
                !bert->weights.g2_head_dim || !bert->weights.g2_n_kv) {
                free(tdescs);
                return -7;
            }
            for (int l = 0; l < n_layers; l++) {
                uint64_t q_rows = 0, k_rows = 0;
                uint32_t qt = 0, kt = 0;
                char qname[128], kname[128];
                snprintf(qname, sizeof(qname), "blk.%d.attn_q.weight", l);
                snprintf(kname, sizeof(kname), "blk.%d.attn_k.weight", l);
                if (!find_gguf_tensor_dims(tdescs, (int)n_tensors, data_start, qname, &qt, NULL, &q_rows) ||
                    !find_gguf_tensor_dims(tdescs, (int)n_tensors, data_start, kname, &kt, NULL, &k_rows) ||
                    q_rows == 0 || k_rows == 0) {
                    fprintf(stderr, "eif_bert: gemma-embedding2 missing Q/K dims for layer %d\n", l);
                    free(tdescs);
                    return -7;
                }
                int hd = (int)(q_rows / (uint64_t)n_heads);
                int nkv = hd > 0 ? (int)(k_rows / (uint64_t)hd) : 0;
                if (hd <= 0 || hd > dim_m || nkv <= 0 || n_heads % nkv != 0 || nkv * hd > dim_m ||
                    (bert->config.qtype == 2 && n_heads * hd % 32 != 0)) {
                    fprintf(stderr, "eif_bert: gemma-embedding2 bad head layout in layer %d (q_rows=%llu k_rows=%llu heads=%d)\n",
                            l, (unsigned long long)q_rows, (unsigned long long)k_rows, n_heads);
                    free(tdescs);
                    return -7;
                }
                bert->weights.g2_head_dim[l] = hd;
                bert->weights.g2_n_kv[l] = nkv;
                if (hd > max_head_dim) max_head_dim = hd;
                if (nkv < min_kv) min_kv = nkv;
                int q_dim = n_heads * hd;
                if (q_dim > max_q_dim) max_q_dim = q_dim;

                snprintf(tname, sizeof(tname), "blk.%d.inp_gate.weight", l);
                bert->weights.g2_inp_gate[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
                snprintf(tname, sizeof(tname), "blk.%d.proj.weight", l);
                bert->weights.g2_proj[l] = find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
                snprintf(tname, sizeof(tname), "blk.%d.post_norm.weight", l);
                bert->weights.g2_post_norm[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
                snprintf(tname, sizeof(tname), "blk.%d.layer_output_scale.weight", l);
                bert->weights.g2_out_scale[l] = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, tname, NULL);
                if (!bert->weights.g2_inp_gate[l] || !bert->weights.g2_proj[l] ||
                    !bert->weights.g2_post_norm[l] || !bert->weights.g2_out_scale[l]) {
                    fprintf(stderr, "eif_bert: gemma-embedding2 missing PLE tensors in layer %d\n", l);
                    free(tdescs);
                    return -7;
                }
            }
            bert->config.head_dim = max_head_dim;   /* 512 (global layers) */
            bert->config.n_kv_heads = min_kv;       /* 1 (global layers) */
            bert->weights.g2_max_q_dim = max_q_dim; /* 4*512 = 2048 */

            /* per-layer input table projection: per_layer_model_proj
             * [dim_model, dim_model*n_layers], stored as BF16 here -> dequantize. */
            uint32_t plm_type = 0;
            uint64_t plm_ne0 = 0, plm_ne1 = 0;
            const void *plm = find_gguf_tensor_dims(tdescs, (int)n_tensors, data_start,
                                                    "per_layer_model_proj.weight", &plm_type, &plm_ne0, &plm_ne1);
            if (!plm || plm_ne0 != (uint64_t)dim_m || plm_ne1 < (uint64_t)dim_m * (uint64_t)n_layers) {
                fprintf(stderr, "eif_bert: gemma-embedding2 requires per_layer_model_proj [%d rows x %d*n_layers]\n",
                        dim_m, dim_m);
                free(tdescs);
                return -7;
            }
            size_t plm_elems = (size_t)plm_ne0 * (size_t)plm_ne1;
            float *plm_f = (float *)malloc(plm_elems * sizeof(float));
            if (!plm_f) { free(tdescs); return -8; }
            if (plm_type == 30) { /* BF16 */
                const uint16_t *src = (const uint16_t *)plm;
                for (size_t i = 0; i < plm_elems; i++) {
                    uint32_t bits = ((uint32_t)src[i]) << 16;
                    memcpy(&plm_f[i], &bits, sizeof(float));
                }
            } else if (plm_type == 1) { /* F16 */
                const uint16_t *src = (const uint16_t *)plm;
                for (size_t i = 0; i < plm_elems; i++) plm_f[i] = fp16_to_fp32(src[i]);
            } else if (plm_type == 8) { /* Q8_0 (standard quantized GGUF) */
                const uint8_t *src_bytes = (const uint8_t *)plm;
                size_t n_blocks = plm_elems / 32;
                for (size_t b = 0; b < n_blocks; b++) {
                    const uint8_t *blk = src_bytes + b * 34;
                    uint16_t scale_h; /* 34-byte blocks: the scale is unaligned, so no pointer cast (UB, SIGBUS risk on strict ARM) */
                    memcpy(&scale_h, blk, sizeof scale_h);
                    float scale = fp16_to_fp32(scale_h);
                    const int8_t *qs = (const int8_t *)(blk + 2);
                    for (int j = 0; j < 32; j++) {
                        plm_f[b * 32 + j] = (float)qs[j] * scale;
                    }
                }
            } else if (plm_type == 0) {
                memcpy(plm_f, plm, plm_elems * sizeof(float));
            } else {
                fprintf(stderr, "eif_bert: per_layer_model_proj type %u unsupported\n", plm_type);
                free(plm_f);
                free(tdescs);
                return -10;
            }
            bert->weights.g2_pl_model_proj = plm_f; /* freed in eif_bert_free */

            bert->weights.g2_pl_proj_norm = (const float *)find_gguf_tensor(tdescs, (int)n_tensors, data_start, "per_layer_proj_norm.weight", NULL);
            bert->weights.g2_out = find_gguf_tensor(tdescs, (int)n_tensors, data_start, "output.weight", NULL);
            if (!bert->weights.g2_pl_proj_norm || !bert->weights.g2_out) {
                fprintf(stderr, "eif_bert: gemma-embedding2 missing per_layer_proj_norm / output projection\n");
                free(tdescs);
                return -7;
            }
        }
    }
    int size_rc = bert_check_tensor_sizes(bert, tdescs, n_tensors);
    free(tdescs);
    if (size_rc != 0) return size_rc;

    return bert_setup_vocab_and_scratch(bert);
}

/* 2. EIFM Binary Loader */

/* The sections of the file, one after the other, each padded to 64 bytes. */
typedef struct { const uint8_t *base; size_t size, pos; bool truncated; } eifm_reader_t;

static const void *eifm_section(eifm_reader_t *r, size_t bytes)
{
    const void *p = r->base + r->pos;
    if (bytes > r->size - r->pos) { r->truncated = true; return p; }
    const size_t padded = align64(bytes);
    r->pos += padded < r->size - r->pos ? padded : r->size - r->pos; /* the last one may lack its padding */
    return p;
}

/* A weight matrix, for INT8 followed by one scale per 32 columns. */
static const void *eifm_matrix(eifm_reader_t *r, int rows, int cols, int qtype, const float **scales)
{
    const void *w = eifm_section(r, (size_t)rows * (size_t)cols * (qtype == 1 ? 1 : sizeof(float)));
    if (qtype == 1) *scales = (const float *)eifm_section(r, (size_t)rows * (size_t)(cols / 32) * sizeof(float));
    return w;
}

static const float *eifm_vector(eifm_reader_t *r, int n)
{
    return (const float *)eifm_section(r, (size_t)n * sizeof(float));
}

static int eif_bert_load_eifm(eif_bert_t *bert, const uint8_t *addr, size_t file_sz)
{
    const uint32_t *h32 = (const uint32_t *)addr;
    if (h32[0] != EBERT_MAGIC) return -5;

    bert->config.dim              = (int)h32[2];
    bert->config.intermediate_dim = (int)h32[3];
    bert->config.n_layers         = (int)h32[4];
    bert->config.n_heads          = (int)h32[5];
    bert->config.max_seq_len      = (int)h32[6];
    bert->config.vocab_size       = (int)h32[7];
    bert->config.qtype            = (int)h32[8];

    int dim = bert->config.dim;
    int inter_dim = bert->config.intermediate_dim;
    int n_layers = bert->config.n_layers;
    int qtype = bert->config.qtype;
    if (!bert_config_plausible(&bert->config) || bert->config.vocab_size <= 0 || (qtype != 0 && qtype != 1) ||
        !bert_blocks_whole(&bert->config)) {
        fprintf(stderr, "eif_bert: implausible model configuration (dim %d, ffn %d, layers %d, heads %d, context %d, vocabulary %d, type %d)\n",
                dim, inter_dim, n_layers, bert->config.n_heads, bert->config.max_seq_len, bert->config.vocab_size, qtype);
        return -6;
    }

    eifm_reader_t r = {addr, file_sz, 64, false};
    bert->weights.token_emb = eifm_matrix(&r, bert->config.vocab_size, dim, qtype, &bert->weights.token_emb_scales);
    bert->weights.pos_emb = (const float *)eifm_section(&r, (size_t)bert->config.max_seq_len * (size_t)dim * sizeof(float));
    bert->weights.pos_emb_allocated = false;
    bert->weights.type_emb = eifm_vector(&r, 2 * dim);
    bert->weights.type_rows = 2;
    bert->weights.emb_norm_w = eifm_vector(&r, dim);
    bert->weights.emb_norm_b = eifm_vector(&r, dim);

    if (bert_alloc_layer_arrays(bert, true) != 0) return -8;
    for (int l = 0; l < n_layers; l++) {
        bert->weights.q_w[l] = eifm_matrix(&r, dim, dim, qtype, &bert->weights.q_w_scales[l]);
        bert->weights.q_b[l] = eifm_vector(&r, dim);
        bert->weights.k_w[l] = eifm_matrix(&r, dim, dim, qtype, &bert->weights.k_w_scales[l]);
        bert->weights.k_b[l] = eifm_vector(&r, dim);
        bert->weights.v_w[l] = eifm_matrix(&r, dim, dim, qtype, &bert->weights.v_w_scales[l]);
        bert->weights.v_b[l] = eifm_vector(&r, dim);
        bert->weights.out_w[l] = eifm_matrix(&r, dim, dim, qtype, &bert->weights.out_w_scales[l]);
        bert->weights.out_b[l] = eifm_vector(&r, dim);
        bert->weights.att_norm_w[l] = eifm_vector(&r, dim);
        bert->weights.att_norm_b[l] = eifm_vector(&r, dim);
        bert->weights.ffn_up_w[l] = eifm_matrix(&r, inter_dim, dim, qtype, &bert->weights.ffn_up_w_scales[l]);
        bert->weights.ffn_up_b[l] = eifm_vector(&r, inter_dim);
        bert->weights.ffn_down_w[l] = eifm_matrix(&r, dim, inter_dim, qtype, &bert->weights.ffn_down_w_scales[l]);
        bert->weights.ffn_down_b[l] = eifm_vector(&r, dim);
        bert->weights.ffn_norm_w[l] = eifm_vector(&r, dim);
        bert->weights.ffn_norm_b[l] = eifm_vector(&r, dim);
    }
    if (r.truncated) {
        fprintf(stderr, "eif_bert: the file is shorter than its configuration says; the model is incomplete\n");
        return -6;
    }

    /* Vocabulary Table */
    const uint8_t *ptr = addr + r.pos, *end = addr + file_sz;
    if (ptr < end) {
        if (end - ptr < 4) return -6;
        uint32_t n_tok;
        memcpy(&n_tok, ptr, 4);
        ptr += 4;
        if (n_tok > (size_t)(end - ptr) / 2 || n_tok > INT32_MAX / 4) return -6;
        bert->vocab.tokens = (char **)calloc((size_t)n_tok + 1, sizeof(char *));
        if (!bert->vocab.tokens) return -8;
        bert->vocab.vocab_size = (int)n_tok;
        bert->vocab.cls_id = 101;
        bert->vocab.sep_id = 102;
        bert->vocab.unk_id = 100;
        bert->vocab.pad_id = 0;

        for (uint32_t t = 0; t < n_tok; t++) {
            uint16_t tlen;
            if (end - ptr < 2) return -6;
            memcpy(&tlen, ptr, 2);
            ptr += 2;
            if ((size_t)(end - ptr) < tlen) return -6;
            bert->vocab.tokens[t] = (char *)malloc((size_t)tlen + 1);
            if (!bert->vocab.tokens[t]) return -8;
            memcpy(bert->vocab.tokens[t], ptr, tlen);
            bert->vocab.tokens[t][tlen] = '\0';
            ptr += tlen;

            if (strcmp(bert->vocab.tokens[t], "[CLS]") == 0) bert->vocab.cls_id = (int)t;
            else if (strcmp(bert->vocab.tokens[t], "[SEP]") == 0) bert->vocab.sep_id = (int)t;
            else if (strcmp(bert->vocab.tokens[t], "[UNK]") == 0) bert->vocab.unk_id = (int)t;
            else if (strcmp(bert->vocab.tokens[t], "[PAD]") == 0) bert->vocab.pad_id = (int)t;
        }
    }

    return bert_setup_vocab_and_scratch(bert);
}

/* 3. Polymorphic BERT Loader (GGUF or EIFM) */
int eif_bert_load(eif_bert_t *bert, const char *model_path)
{
    if (!bert || !model_path) return -1;
    memset(bert, 0, sizeof(eif_bert_t));

#if defined(_WIN32)
    HANDLE hFile = CreateFileA(model_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "eif_bert_load: failed to open '%s'\n", model_path);
        return -2;
    }

    LARGE_INTEGER liSize;
    if (!GetFileSizeEx(hFile, &liSize)) {
        CloseHandle(hFile);
        return -3;
    }
    size_t file_sz = (size_t)liSize.QuadPart;
    if (file_sz < 64) {
        CloseHandle(hFile);
        return -4;
    }

    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        CloseHandle(hFile);
        return -4;
    }

    void *addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, file_sz);
    CloseHandle(hMap);
    CloseHandle(hFile);
    if (!addr) {
        fprintf(stderr, "eif_bert_load MapViewOfFile failed for '%s'\n", model_path);
        return -4;
    }
#else
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) {
        perror("eif_bert_load open");
        return -2;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -3;
    }
    size_t file_sz = (size_t)st.st_size;
    if (file_sz < 64) {
        close(fd);
        return -4;
    }

    void *addr = mmap(NULL, file_sz, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (addr == MAP_FAILED) {
        perror("eif_bert_load mmap");
        return -4;
    }
#endif

    bert->mmap_addr = addr;
    bert->mmap_size = file_sz;
    bert->is_mmap = true;

    uint32_t magic = *(const uint32_t *)addr;
    if (magic == GGUF_MAGIC) {
        int rc = eif_bert_load_gguf(bert, (const uint8_t *)addr, file_sz);
        if (rc != 0) {
            eif_bert_free(bert);
            return rc;
        }
        return 0;
    } else if (magic == EBERT_MAGIC) {
        int rc = eif_bert_load_eifm(bert, (const uint8_t *)addr, file_sz);
        if (rc != 0) {
            eif_bert_free(bert);
            return rc;
        }
        return 0;
    } else {
        fprintf(stderr, "eif_bert_load: Unsupported model magic 0x%08X in '%s' (expected GGUF or BERT)\n", magic, model_path);
        eif_bert_free(bert);
        return -5;
    }
}

void eif_bert_free(eif_bert_t *bert)
{
    if (!bert) return;
    eif_bilge_free(bert);

    if (bert->weights.pos_emb_allocated && bert->weights.pos_emb) {
        free((void *)bert->weights.pos_emb);
        bert->weights.pos_emb = NULL;
        bert->weights.pos_emb_allocated = false;
    }

    if (bert->weights.q_w) free((void *)bert->weights.q_w);
    if (bert->weights.q_w_scales) free((void *)bert->weights.q_w_scales);
    if (bert->weights.q_b) free((void *)bert->weights.q_b);
    if (bert->weights.k_w) free((void *)bert->weights.k_w);
    if (bert->weights.k_w_scales) free((void *)bert->weights.k_w_scales);
    if (bert->weights.k_b) free((void *)bert->weights.k_b);
    if (bert->weights.v_w) free((void *)bert->weights.v_w);
    if (bert->weights.v_w_scales) free((void *)bert->weights.v_w_scales);
    if (bert->weights.v_b) free((void *)bert->weights.v_b);
    if (bert->weights.out_w) free((void *)bert->weights.out_w);
    if (bert->weights.out_w_scales) free((void *)bert->weights.out_w_scales);
    if (bert->weights.out_b) free((void *)bert->weights.out_b);
    if (bert->weights.att_norm_w) free((void *)bert->weights.att_norm_w);
    if (bert->weights.att_norm_b) free((void *)bert->weights.att_norm_b);
    if (bert->weights.ffn_up_w) free((void *)bert->weights.ffn_up_w);
    if (bert->weights.ffn_up_w_scales) free((void *)bert->weights.ffn_up_w_scales);
    if (bert->weights.ffn_up_b) free((void *)bert->weights.ffn_up_b);
    if (bert->weights.ffn_down_w) free((void *)bert->weights.ffn_down_w);
    if (bert->weights.ffn_down_w_scales) free((void *)bert->weights.ffn_down_w_scales);
    if (bert->weights.ffn_down_b) free((void *)bert->weights.ffn_down_b);
    if (bert->weights.ffn_norm_w) free((void *)bert->weights.ffn_norm_w);
    if (bert->weights.ffn_norm_b) free((void *)bert->weights.ffn_norm_b);
    if (bert->weights.ffn_gate_w) free((void *)bert->weights.ffn_gate_w);
    if (bert->weights.q_norm_w) free((void *)bert->weights.q_norm_w);
    if (bert->weights.q_norm_b) free((void *)bert->weights.q_norm_b);
    if (bert->weights.k_norm_w) free((void *)bert->weights.k_norm_w);
    if (bert->weights.k_norm_b) free((void *)bert->weights.k_norm_b);
    if (bert->weights.att_norm2_w) free((void *)bert->weights.att_norm2_w);
    if (bert->weights.att_norm2_b) free((void *)bert->weights.att_norm2_b);

    if (bert->vocab.tokens) {
        for (int i = 0; i < bert->vocab.vocab_size; i++) {
            if (bert->vocab.tokens[i]) free(bert->vocab.tokens[i]);
        }
        free(bert->vocab.tokens);
        bert->vocab.tokens = NULL;
    }
    if (bert->vocab.scores) {
        free(bert->vocab.scores);
        bert->vocab.scores = NULL;
    }
    if (bert->vocab.merge_strs) {
        for (int mi = 0; mi < bert->vocab.n_merges; mi++) {
            if (bert->vocab.merge_strs[mi]) free(bert->vocab.merge_strs[mi]);
        }
        free(bert->vocab.merge_strs);
        bert->vocab.merge_strs = NULL;
    }
    if (bert->vocab.merge_hash) {
        free(bert->vocab.merge_hash);
        bert->vocab.merge_hash = NULL;
    }
    bert->vocab.n_merges = 0;
    if (bert->vocab.hash_table) {
        free(bert->vocab.hash_table);
    }
    if (bert->vocab.tok_type == EBERT_TOKENIZER_BPE) {
        bert->vocab.bpe_tok.vocab = NULL;
        eif_bpe_tokenizer_free(&bert->vocab.bpe_tok);
    }

    if (bert->scratch_seq_x) free(bert->scratch_seq_x);
    if (bert->scratch_seq_xb) free(bert->scratch_seq_xb);
    if (bert->scratch_q) free(bert->scratch_q);
    if (bert->scratch_k) free(bert->scratch_k);
    if (bert->scratch_v) free(bert->scratch_v);
    if (bert->scratch_att) free(bert->scratch_att);
    if (bert->scratch_inter) free(bert->scratch_inter);
    if (bert->scratch_proj) free(bert->scratch_proj);
    if (bert->scratch_pl) free(bert->scratch_pl);
    if (bert->scratch_g2) free(bert->scratch_g2);
    if (bert->scratch_attout) free(bert->scratch_attout);
    if (bert->weights.cls_w_owned) free(bert->weights.cls_w_owned);
    if (bert->weights.cls_out_w_owned) free(bert->weights.cls_out_w_owned);
    if (bert->weights.g2_pl_model_proj) free((void *)bert->weights.g2_pl_model_proj);
    free((void *)bert->weights.pre_attn_norm_w); free((void *)bert->weights.attn_post_norm_w);
    free((void *)bert->weights.pre_ffn_norm_w); free((void *)bert->weights.post_ffw_norm_w);
    if (bert->weights.g2_inp_gate) free((void *)bert->weights.g2_inp_gate);
    if (bert->weights.g2_proj) free((void *)bert->weights.g2_proj);
    if (bert->weights.g2_post_norm) free((void *)bert->weights.g2_post_norm);
    if (bert->weights.g2_out_scale) free((void *)bert->weights.g2_out_scale);
    if (bert->weights.g2_head_dim) free((void *)bert->weights.g2_head_dim);
    if (bert->weights.g2_n_kv) free((void *)bert->weights.g2_n_kv);

    eif_bert_gpu_detach(bert);
    if (bert->is_mmap && bert->mmap_addr) {
#if defined(_WIN32)
        UnmapViewOfFile(bert->mmap_addr);
#else
        munmap(bert->mmap_addr, bert->mmap_size);
#endif
    }

    memset(bert, 0, sizeof(*bert));
}

/* =============================================================================
 * Forward Pass (Bidirectional Multi-Head Attention + FFN)
 * ============================================================================= */

/* Encoder forward pass over T tokens (optional segment ids): the hidden states of all tokens are left in
 * bert->scratch_seq_x [T x dim]. Shared by embedding (pooling) and ranking (CLS head). */
static int bert_forward(eif_bert_t *bert, const int32_t *tokens, const uint8_t *type_ids, int T)
{
    if (!bert_tokens_valid(bert, tokens, T)) return -1;
    if (bert->config.arch_modern) return eif_bert_forward_modern(bert, tokens, T);
    int dim = bert->config.dim;
    int inter_dim = bert->config.intermediate_dim;
    int n_layers = bert->config.n_layers;
    int n_heads = bert->config.n_heads;
    int head_dim = dim / n_heads;
    int qtype = bert->config.qtype;
    int blocks_dim = dim / 32;
    float inv_sqrt_head = 1.0f / sqrtf((float)head_dim);

    float *X = bert->scratch_seq_x;
    float *XB = bert->scratch_seq_xb;
    float *Q = bert->scratch_q;
    float *K = bert->scratch_k;
    float *V = bert->scratch_v;
    float *ATT = bert->scratch_att;
    float *H_INTER = bert->scratch_inter;
    float *PROJ = bert->scratch_proj;

    /* 1. Embedding Layer: Word + Pos + Token_Type -> LayerNorm */
    #pragma omp parallel for schedule(dynamic, 8) if(T >= 32)
    for (int t = 0; t < T; t++) {
        int tid = tokens[t];
        float *x_t = X + t * dim;

        if (qtype == 2) {
            /* Native GGUF Q8_0 interleaved (2B FP16 scale + 32B INT8 weights) */
            const uint8_t *w_row = (const uint8_t *)bert->weights.token_emb + (size_t)tid * (blocks_dim * 34);
            for (int b = 0; b < blocks_dim; b++) {
                const uint8_t *blk = w_row + b * 34;
                float scale = fp16_to_fp32(*(const uint16_t *)blk);
                const int8_t *wb = (const int8_t *)(blk + 2);
                for (int c = 0; c < 32; c++) {
                    x_t[b * 32 + c] = (float)wb[c] * scale;
                }
            }
        } else if (qtype == 1) {
            const int8_t *w_tok = (const int8_t *)bert->weights.token_emb + (size_t)tid * dim;
            const float *s_tok = bert->weights.token_emb_scales + (size_t)tid * blocks_dim;
            for (int b = 0; b < blocks_dim; b++) {
                float scale = s_tok[b];
                for (int c = 0; c < 32; c++) {
                    x_t[b * 32 + c] = (float)w_tok[b * 32 + c] * scale;
                }
            }
        } else {
            const float *w_tok = (const float *)bert->weights.token_emb + (size_t)tid * dim;
            memcpy(x_t, w_tok, dim * sizeof(float));
        }

        /* Add Position and Segment Embeddings */
        if (bert->weights.pos_emb) {
            const float *pos_row = bert->weights.pos_emb + (size_t)t * dim;
            for (int d = 0; d < dim; d++) {
                x_t[d] += pos_row[d];
            }
        }
        if (bert->weights.type_emb) {
            int seg = type_ids ? type_ids[t] : 0;
            if (seg >= bert->weights.type_rows) seg = bert->weights.type_rows - 1;
            const float *type_row = bert->weights.type_emb + (size_t)seg * dim;
            for (int d = 0; d < dim; d++) {
                x_t[d] += type_row[d];
            }
        }

        /* Embedding LayerNorm */
        bert_layernorm(x_t, x_t, bert->weights.emb_norm_w, bert->weights.emb_norm_b, dim, 1e-12f);
    }

    /* 2. Transformer Layers */
    bool use_alibi = !bert->config.use_rope && (bert->config.use_alibi || (bert->weights.pos_emb == NULL));
    if (bert_gpu_layers(bert, T)) return 0;

    for (int l = 0; l < n_layers; l++) {
        /* 2a. Batched Q, K, V Projections for all T tokens */
        bert_gemm(Q, bert->weights.q_w[l], bert->weights.q_w_scales ? bert->weights.q_w_scales[l] : NULL,
                  X, bert->weights.q_b[l], T, dim, dim, qtype);
        bert_gemm(K, bert->weights.k_w[l], bert->weights.k_w_scales ? bert->weights.k_w_scales[l] : NULL,
                  X, bert->weights.k_b[l], T, dim, dim, qtype);
        bert_gemm(V, bert->weights.v_w[l], bert->weights.v_w_scales ? bert->weights.v_w_scales[l] : NULL,
                  X, bert->weights.v_b[l], T, dim, dim, qtype);

        /* 2a'. Optional Q/K LayerNorm over the full hidden vector (Jina v2 code) */
        if (bert->weights.q_norm_w) {
            #pragma omp parallel for schedule(dynamic, 8) if(T >= 32)
            for (int t = 0; t < T; t++) {
                bert_layernorm(Q + t * dim, Q + t * dim, bert->weights.q_norm_w[l], bert->weights.q_norm_b[l], dim, 1e-12f);
                bert_layernorm(K + t * dim, K + t * dim, bert->weights.k_norm_w[l], bert->weights.k_norm_b[l], dim, 1e-12f);
            }
        }

        if (bert->config.use_rope) {
            for (int t = 0; t < T; t++)
                for (int h = 0; h < n_heads; h++) {
                    bert_rope_neox(Q + (size_t)t * dim + (size_t)h * head_dim, t, head_dim, bert->config.rope_freq_base);
                    bert_rope_neox(K + (size_t)t * dim + (size_t)h * head_dim, t, head_dim, bert->config.rope_freq_base);
                }
        }

        /* 2b. Multi-Head Bidirectional Self-Attention */
        /* One task per (head, query row): heads alone (16 on 20 cores of two speeds) left cores idle, and rows
         * are independent. Dynamic scheduling keeps the slower cores from setting the pace. */
        #pragma omp parallel for schedule(dynamic, 4) if((int64_t)n_heads * T >= 64)
        for (int hi = 0; hi < n_heads * T; hi++) {
            const int h = hi / T, i = hi % T;
            float *att_h = ATT + (size_t)h * T * T;
            float slope = use_alibi ? bert_alibi_slope(h, n_heads) : 0.0f;
            {
                const float *q_i = Q + i * dim + h * head_dim;
                float max_val = -1e9f;

                /* Dot-product Q_i and K_j across all j (no causal mask!) */
                for (int j = 0; j < T; j++) {
                    const float *k_j = K + j * dim + h * head_dim;
                    float score = 0.0f;
#if defined(EIF_ARCH_X86_64)
                    __m256 sacc = _mm256_setzero_ps();
                    for (int d = 0; d <= head_dim - 8; d += 8) {
                        sacc = _mm256_fmadd_ps(_mm256_loadu_ps(&q_i[d]), _mm256_loadu_ps(&k_j[d]), sacc);
                    }
                    score = hsum_float_8(sacc);
                    for (int d = (head_dim & ~7); d < head_dim; d++) {
                        score += q_i[d] * k_j[d];
                    }
#elif defined(EIF_ARCH_ARM64)
                    float32x4_t sacc = vdupq_n_f32(0.0f);
                    for (int d = 0; d <= head_dim - 4; d += 4) {
                        sacc = vfmaq_f32(sacc, vld1q_f32(&q_i[d]), vld1q_f32(&k_j[d]));
                    }
                    score = vaddvq_f32(sacc);
                    for (int d = (head_dim & ~3); d < head_dim; d++) {
                        score += q_i[d] * k_j[d];
                    }
#else
                    for (int d = 0; d < head_dim; d++) {
                        score += q_i[d] * k_j[d];
                    }
#endif
                    score *= inv_sqrt_head;

                    if (use_alibi) {
                        float dist = (float)(i > j ? i - j : j - i);
                        score -= slope * dist;
                    }

                    att_h[i * T + j] = score;
                    if (score > max_val) max_val = score;
                }

                /* Softmax */
                float sum_exp = 0.0f;
                for (int j = 0; j < T; j++) {
                    float ex = expf(att_h[i * T + j] - max_val);
                    att_h[i * T + j] = ex;
                    sum_exp += ex;
                }
                float inv_sum = 1.0f / (sum_exp > 1e-12f ? sum_exp : 1.0f);
                for (int j = 0; j < T; j++) {
                    att_h[i * T + j] *= inv_sum;
                }
            }
        }

        /* 2c. Context Accumulation: C = Attn * V */
        memset(XB, 0, (size_t)T * dim * sizeof(float));
        #pragma omp parallel for schedule(dynamic, 4) if((int64_t)n_heads * T >= 64)
        for (int hi = 0; hi < n_heads * T; hi++) {
            const int h = hi / T, i = hi % T;
            const float *att_h = ATT + (size_t)h * T * T;
            {
                float *c_ih = XB + i * dim + h * head_dim;
                for (int j = 0; j < T; j++) {
                    float p_ij = att_h[i * T + j];
                    const float *v_jh = V + j * dim + h * head_dim;
#if defined(EIF_ARCH_X86_64)
                    __m256 vp = _mm256_set1_ps(p_ij);
                    for (int d = 0; d <= head_dim - 8; d += 8) {
                        __m256 cv = _mm256_loadu_ps(&c_ih[d]);
                        __m256 vv = _mm256_loadu_ps(&v_jh[d]);
                        _mm256_storeu_ps(&c_ih[d], _mm256_fmadd_ps(vp, vv, cv));
                    }
                    for (int d = (head_dim & ~7); d < head_dim; d++) {
                        c_ih[d] += p_ij * v_jh[d];
                    }
#elif defined(EIF_ARCH_ARM64)
                    float32x4_t vp = vdupq_n_f32(p_ij);
                    for (int d = 0; d <= head_dim - 4; d += 4) {
                        float32x4_t cv = vld1q_f32(&c_ih[d]);
                        float32x4_t vv = vld1q_f32(&v_jh[d]);
                        vst1q_f32(&c_ih[d], vfmaq_f32(cv, vp, vv));
                    }
                    for (int d = (head_dim & ~3); d < head_dim; d++) {
                        c_ih[d] += p_ij * v_jh[d];
                    }
#else
                    for (int d = 0; d < head_dim; d++) {
                        c_ih[d] += p_ij * v_jh[d];
                    }
#endif
                }
            }
        }

        /* 2d. Output Projection: PROJ = XB * W_out + b */
        bert_gemm(PROJ, bert->weights.out_w[l], bert->weights.out_w_scales ? bert->weights.out_w_scales[l] : NULL,
                  XB, bert->weights.out_b[l], T, dim, dim, qtype);

        /* Residual Connection + LayerNorm */
        if (bert->weights.att_norm2_w) {
            #pragma omp parallel for schedule(dynamic, 8) if(T >= 32)
            for (int t = 0; t < T; t++) {
                float *x_t = X + t * dim;
                const float *p_t = PROJ + t * dim;
                float *c_t = XB + t * dim;
                for (int d = 0; d < dim; d++) {
                    c_t[d] = x_t[d] + p_t[d];
                }
                bert_layernorm(c_t, c_t, bert->weights.att_norm_w[l], bert->weights.att_norm_b[l], dim, 1e-12f);
                for (int d = 0; d < dim; d++) {
                    c_t[d] += x_t[d];
                }
                bert_layernorm(x_t, c_t, bert->weights.att_norm2_w[l], bert->weights.att_norm2_b[l], dim, 1e-12f);
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 8) if(T >= 32)
            for (int t = 0; t < T; t++) {
                float *x_t = X + t * dim;
                const float *p_t = PROJ + t * dim;
                for (int d = 0; d < dim; d++) {
                    x_t[d] += p_t[d];
                }
                bert_layernorm(x_t, x_t, bert->weights.att_norm_w[l], bert->weights.att_norm_b[l], dim, 1e-12f);
            }
        }

        /* 2e. Feed-Forward Network: H_INTER = GELU(X * W_up + b) */
        bert_gemm(H_INTER, bert->weights.ffn_up_w[l], bert->weights.ffn_up_w_scales ? bert->weights.ffn_up_w_scales[l] : NULL,
                  X, bert->weights.ffn_up_b[l], T, inter_dim, dim, qtype);

        if (bert->weights.ffn_gate_w) {
            /* GEGLU: H = GELU(X * W_gate) * (X * W_up + b) */
            float *H_GATE = H_INTER + (size_t)T * inter_dim;
            bert_gemm(H_GATE, bert->weights.ffn_gate_w[l], NULL,
                      X, NULL, T, inter_dim, dim, qtype);
            if (bert->config.ffn_silu) {
                for (int i = 0; i < T * inter_dim; i++) H_GATE[i] = H_GATE[i] / (1.0f + expf(-H_GATE[i]));
            } else {
                bert_gelu(H_GATE, H_GATE, T * inter_dim);
            }
            for (int i = 0; i < T * inter_dim; i++) H_INTER[i] *= H_GATE[i];
        } else {
            bert_gelu(H_INTER, H_INTER, T * inter_dim);
        }

        /* FFN Down: PROJ = H_INTER * W_down + b */
        bert_gemm(PROJ, bert->weights.ffn_down_w[l], bert->weights.ffn_down_w_scales ? bert->weights.ffn_down_w_scales[l] : NULL,
                  H_INTER, bert->weights.ffn_down_b[l], T, dim, inter_dim, qtype);

        /* Residual Connection + LayerNorm */
        #pragma omp parallel for schedule(dynamic, 8) if(T >= 32)
        for (int t = 0; t < T; t++) {
            float *x_t = X + t * dim;
            const float *f_t = PROJ + t * dim;
            for (int d = 0; d < dim; d++) {
                x_t[d] += f_t[d];
            }
            bert_layernorm(x_t, x_t, bert->weights.ffn_norm_w[l], bert->weights.ffn_norm_b[l], dim, 1e-12f);
        }
    }
    return 0;
}

int eif_bert_embed(eif_bert_t *bert, const char *text, float *out_embedding)
{
    if (!bert || !bert->is_initialized || !text || !out_embedding) return -1;
    if (bert->config.arch_bilge) return eif_bilge_embed(bert, text, out_embedding);
    if (bert->config.norm_style == 1) {
        if (bert->config.n_embd_per_layer > 0) return eif_bert_embed_gemma2(bert, text, out_embedding);
        return eif_bert_embed_gemma(bert, text, out_embedding);
    }


    /* Inputs longer than 512 tokens used to be cut silently (fixed int32_t tokens[512]) although encoders such as
     * bge-m3 / jina advertise 8192; the cap is the scratch capacity actually allocated. */
    int max_tokens = bert_token_cap(bert);
    int32_t *tokens = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    if (!tokens) return -1;
    int T = eif_bert_tokenize(bert, text, tokens, max_tokens);
    if (T <= 0) { free(tokens); return -2; }

    /* Position table may be shorter than the advertised context (see loader);
     * clamping prevents out-of-bounds positional reads -> NaN vectors. */
    if (bert->weights.pos_emb && bert->weights.pos_rows > 0 && T > bert->weights.pos_rows)
        T = bert->weights.pos_rows;

    if (bert_forward(bert, tokens, NULL, T) != 0) { free(tokens); return -3; }
    const int dim = bert->config.dim;
    const float *X = bert->scratch_seq_x;

    /* 3. Pooling: CLS (token 0) or Mean (all tokens) */
    if (bert->config.pooling_type == 2) {
        /* CLS Pooling (e.g. Granite-30M) */
        memcpy(out_embedding, X, (size_t)dim * sizeof(float));
    } else {
        /* Mean Pooling (e.g. Multilingual-E5, MiniLM) */
        memset(out_embedding, 0, (size_t)dim * sizeof(float));
        for (int t = 0; t < T; t++) {
            const float *x_t = X + t * dim;
            for (int d = 0; d < dim; d++) {
                out_embedding[d] += x_t[d];
            }
        }
        float inv_T = 1.0f / (float)T;
        for (int d = 0; d < dim; d++) {
            out_embedding[d] *= inv_T;
        }
    }

    /* 4. L2 Normalization */
    float sum_sq = 0.0f;
    for (int d = 0; d < dim; d++) {
        sum_sq += out_embedding[d] * out_embedding[d];
    }
    float norm = sqrtf(sum_sq);
    if (norm > 1e-12f) {
        float inv_norm = 1.0f / norm;
        for (int d = 0; d < dim; d++) {
            out_embedding[d] *= inv_norm;
        }
    }

    free(tokens);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Cross-encoder ranking (bge-reranker-v2-m3 and friends)
 * score = cls.output . tanh(cls.weight . h[CLS] + cls.bias) + cls.output.bias (cls_mode 1; modes 2/3 project h[CLS]
 * directly), on the pair
 * "<s> query </s></s> doc </s>" (RoBERTa/XLM-R) or "[CLS] query [SEP] doc [SEP]" with segment ids (BERT).
 * ------------------------------------------------------------------------- */
int eif_bert_is_ranker(const eif_bert_t *bert)
{
    return bert && bert->is_initialized && bert->weights.cls_mode != 0 && bert->weights.cls_out_w;
}

int eif_bert_rank(eif_bert_t *bert, const char *query, const char *doc, float *score)
{
    if (!bert || !bert->is_initialized || !query || !doc || !score) return -1;
    if (!eif_bert_is_ranker(bert) || bert->config.norm_style == 1) return -3;
    int max_tokens = bert_token_cap(bert);
    if (bert->weights.pos_emb && bert->weights.pos_rows > 0 && max_tokens > bert->weights.pos_rows)
        max_tokens = bert->weights.pos_rows;
    int32_t *tokens = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    uint8_t *types = (uint8_t *)malloc((size_t)max_tokens);
    if (!tokens || !types) { free(tokens); free(types); return -1; }
    int T = eif_bert_tokenize_pair(bert, query, doc, tokens, types, max_tokens);
    if (T <= 0) { free(tokens); free(types); return -2; }
    int rc = bert_forward(bert, tokens, types, T);
    free(tokens); free(types);
    if (rc != 0) return -3;

    const int dim = bert->config.dim;
    double acc = bert->weights.cls_out_b;
    if (bert->weights.cls_mode == 1) {
        float *hid = bert->scratch_proj;             /* [dim], free after the forward pass */
        bert_gemm(hid, bert->weights.cls_w, NULL, bert->scratch_seq_x, bert->weights.cls_b, 1, dim, dim, bert->weights.cls_qtype);
        for (int d = 0; d < dim; d++) acc += (double)tanhf(hid[d]) * bert->weights.cls_out_w[d];
    } else {                                         /* modes 2 and 3: one projection of h[CLS] */
        const float *h = bert->scratch_seq_x;
        for (int d = 0; d < dim; d++) acc += (double)h[d] * bert->weights.cls_out_w[d];
    }
    *score = (float)acc;
    return 0;
}

int eif_bert_rank_batch(eif_bert_t *bert, const char *query, const char **docs, int n_docs, float *scores)
{
    if (!bert || !query || !docs || n_docs <= 0 || !scores) return -1;
    for (int i = 0; i < n_docs; i++) {
        if (!docs[i]) return -1;
        int rc = eif_bert_rank(bert, query, docs[i], &scores[i]);
        if (rc != 0) return rc;
    }
    return 0;
}

int eif_bert_embed_batch(eif_bert_t *bert, const char **texts, int n_texts, float *out_embeddings)
{
    if (!bert || !bert->is_initialized || !texts || n_texts <= 0 || !out_embeddings) return -1;
    int dim = bert->config.dim;
    for (int i = 0; i < n_texts; i++) {
        if (!texts[i]) return -1;
        int rc = eif_bert_embed(bert, texts[i], out_embeddings + (size_t)i * dim);
        if (rc != 0) return rc;
    }
    return 0;
}
