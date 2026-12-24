/* Damaged or mismatched model files must be refused, and calls outside the model's limits must fail cleanly. All files
 * are generated: small valid models are written first (they must load and run), then changed in one place.
 * Run it under ASan/UBSan for full value. With an argument only the case of that name runs. */
#include "eif_bert.h"
#include "eif_bpe_tokenizer.h"
#include "eif_llm.h"
#include "eif_tinyllm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

/* ---- file building ---------------------------------------------------------------------------------------------- */
static uint8_t buf[1 << 21];
static size_t len;
static void raw(const void *p, size_t n) { if (len + n > sizeof buf) exit(3); memcpy(buf + len, p, n); len += n; }
static void u32(uint32_t v) { raw(&v, 4); }
static void u64(uint64_t v) { raw(&v, 8); }
static void f32(float v) { raw(&v, 4); }
static void str(const char *s) { u64(strlen(s)); raw(s, strlen(s)); }
static void kv_u32(const char *k, uint32_t v) { str(k); u32(4); u32(v); }
static void kv_str(const char *k, const char *v) { str(k); u32(8); str(v); }
static void pad(size_t to) { while (len % to) { uint8_t z = 0; raw(&z, 1); } }
static void weights(size_t n) { for (size_t i = 0; i < n; i++) f32(0.01f * (float)(i % 17) - 0.08f); }
static void save(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(buf, 1, len, f) != len || fclose(f) != 0) exit(3);
}

typedef struct { char name[64]; int cols, rows; } tensor_t;
static tensor_t tens[64];
static int n_tens;
static void tensor(const char *name, int cols, int rows)
{
    snprintf(tens[n_tens].name, sizeof tens[0].name, "%s", name);
    tens[n_tens].cols = cols;
    tens[n_tens++].rows = rows;
}
static void header(uint64_t n_kv) { len = 0; u32(0x46554747); u32(3); u64((uint64_t)n_tens); u64(n_kv); }
static void tensors(void)
{
    uint64_t off = 0;
    for (int i = 0; i < n_tens; i++) {
        str(tens[i].name); u32(2); u64((uint64_t)tens[i].cols); u64((uint64_t)tens[i].rows); u32(0); u64(off);
        off += ((uint64_t)tens[i].cols * tens[i].rows * 4 + 31) / 32 * 32;
    }
    pad(32);
    for (int i = 0; i < n_tens; i++) { weights((size_t)tens[i].cols * tens[i].rows); pad(32); }
}

/* ---- a decoder of one layer --------------------------------------------------------------------------------------- */
enum { L_DIM = 32, L_HID = 64, L_VOC = 300 };
static const char *const LLM = "test_loader_bounds_llm.gguf";

/* Token `next` has the largest logit whatever the input is; token 2 is `second`, tokens 3.. are single bytes. */
static void build_llm(int next, const char *second)
{
    n_tens = 0;
    tensor("token_embd.weight", L_DIM, L_VOC); tensor("output.weight", L_DIM, L_VOC);
    tensor("blk.0.attn_norm.weight", L_DIM, 1); tensor("blk.0.ffn_norm.weight", L_DIM, 1); tensor("output_norm.weight", L_DIM, 1);
    tensor("blk.0.attn_q.weight", L_DIM, L_DIM); tensor("blk.0.attn_k.weight", L_DIM, L_DIM);
    tensor("blk.0.attn_v.weight", L_DIM, L_DIM); tensor("blk.0.attn_output.weight", L_DIM, L_DIM);
    tensor("blk.0.ffn_gate.weight", L_DIM, L_HID); tensor("blk.0.ffn_up.weight", L_DIM, L_HID);
    tensor("blk.0.ffn_down.weight", L_HID, L_DIM);
    header(9);
    kv_str("general.architecture", "llama");
    kv_u32("llama.embedding_length", L_DIM); kv_u32("llama.feed_forward_length", L_HID); kv_u32("llama.block_count", 1);
    kv_u32("llama.attention.head_count", 2); kv_u32("llama.attention.head_count_kv", 2); kv_u32("llama.context_length", 64);
    kv_u32("general.alignment", 32);
    str("tokenizer.ggml.tokens"); u32(9); u32(8); u64(L_VOC);
    for (int i = 0; i < L_VOC; i++) {
        char t[16];
        if (i >= 3 + '!' && i <= 3 + '~') snprintf(t, sizeof t, "%c", i - 3); else snprintf(t, sizeof t, "[%d]", i);
        str(i == 2 ? second : t);
    }
    tensors();
    /* embeddings of all ones, a zero attention output and FFN: the last state is constant, so output.weight decides */
    size_t at = len;
    for (int i = n_tens - 1; i >= 0; i--) {
        size_t n = (size_t)tens[i].cols * tens[i].rows;
        at -= (n * 4 + 31) / 32 * 32;
        for (size_t k = 0; k < n; k++) {
            float v = 1.0f;
            if (strcmp(tens[i].name, "output.weight") == 0) v = k / L_DIM == (size_t)next ? 1.0f : -0.001f * (float)(k / L_DIM);
            if (strstr(tens[i].name, "attn_output.") || strstr(tens[i].name, "ffn_down")) v = 0.0f;
            memcpy(buf + at + 4 * k, &v, 4);
        }
    }
}

/* ---- an encoder of one layer -------------------------------------------------------------------------------------- */
enum { E_DIM = 32, E_FF = 64, E_VOC = 40, E_CTX = 24, E_KV = 11 };
static const char *const ENC = "test_loader_bounds_enc.gguf", *const EIFM = "test_loader_bounds_enc.eifm";
typedef struct { uint32_t dim, ff, layers, heads, ctx; int scores, vocab, dup_tokens; const char *cut; } enc_t;
static const enc_t ENC_OK = {E_DIM, E_FF, 1, 4, E_CTX, E_VOC, E_VOC, 0, NULL};

static const char *enc_token(int i, char *t)
{
    static const char *const first[] = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world"};
    if (i < 6) return first[i];
    sprintf(t, "%c", 'a' + i - 6 < 'z' + 1 ? 'a' + i - 6 : '0' + i - 32);
    return t;
}

/* e.cut: this tensor is stored with one row (or column) less */
static void build_enc(enc_t e)
{
    static const struct { const char *n; int c, r; } all[] = {
        {"token_embd.weight", E_DIM, E_VOC}, {"position_embd.weight", E_DIM, E_CTX}, {"token_types.weight", E_DIM, 2},
        {"token_embd_norm.weight", E_DIM, 1}, {"token_embd_norm.bias", E_DIM, 1}, {"cls.weight", E_DIM, E_DIM},
        {"cls.bias", E_DIM, 1}, {"cls.output.weight", E_DIM, 1}, {"cls.output.bias", 1, 1},
        {"blk.0.attn_q.weight", E_DIM, E_DIM}, {"blk.0.attn_k.weight", E_DIM, E_DIM}, {"blk.0.attn_v.weight", E_DIM, E_DIM},
        {"blk.0.attn_output.weight", E_DIM, E_DIM}, {"blk.0.ffn_up.weight", E_DIM, E_FF}, {"blk.0.ffn_down.weight", E_FF, E_DIM},
        {"blk.0.attn_q.bias", E_DIM, 1}, {"blk.0.attn_k.bias", E_DIM, 1}, {"blk.0.attn_v.bias", E_DIM, 1},
        {"blk.0.attn_output.bias", E_DIM, 1}, {"blk.0.ffn_up.bias", E_FF, 1}, {"blk.0.ffn_down.bias", E_DIM, 1},
        {"blk.0.attn_output_norm.weight", E_DIM, 1}, {"blk.0.attn_output_norm.bias", E_DIM, 1},
        {"blk.0.layer_output_norm.weight", E_DIM, 1}, {"blk.0.layer_output_norm.bias", E_DIM, 1} };
    n_tens = 0;
    /* the tensor that is cut comes last, so that it ends with the file */
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
            int cut = e.cut && strcmp(e.cut, all[i].n) == 0;
            if (cut == pass) tensor(all[i].n, all[i].c - (cut && all[i].r == 1), all[i].r - (cut && all[i].r > 1));
        }
    header(E_KV + (uint64_t)e.dup_tokens);
    kv_str("general.architecture", "bert");
    kv_u32("bert.embedding_length", e.dim); kv_u32("bert.feed_forward_length", e.ff); kv_u32("bert.block_count", e.layers);
    kv_u32("bert.attention.head_count", e.heads); kv_u32("bert.context_length", e.ctx);
    kv_u32("tokenizer.ggml.token_type_count", 2); kv_u32("general.alignment", 32);
    kv_str("tokenizer.ggml.model", "bert");
    str("tokenizer.ggml.scores"); u32(9); u32(6); u64((uint64_t)e.scores);
    for (int i = 0; i < e.scores; i++) f32(-(float)i);
    for (int d = 0; d <= e.dup_tokens; d++) {
        str("tokenizer.ggml.tokens"); u32(9); u32(8); u64((uint64_t)e.vocab);
        char t[8];
        for (int i = 0; i < e.vocab; i++) str(i < E_VOC ? enc_token(i, t) : i == E_VOC ? "outside" : "x");
    }
    tensors();
}

/* The same encoder as an .eifm file; returns the length without the vocabulary. */
static size_t build_eifm(enc_t e, int qtype, uint32_t vocab_rows)
{
    const size_t w = qtype == 1 ? 1 : 4, dim = E_DIM, ff = E_FF;
    const struct { size_t rows, cols; int matrix; } layer[] = {
        {dim, dim, 1}, {1, dim, 0}, {dim, dim, 1}, {1, dim, 0}, {dim, dim, 1}, {1, dim, 0}, {dim, dim, 1}, {1, dim, 0},
        {1, dim, 0}, {1, dim, 0}, {ff, dim, 1}, {1, ff, 0}, {dim, ff, 1}, {1, dim, 0}, {1, dim, 0}, {1, dim, 0} };
    len = 0;
    u32(EBERT_MAGIC); u32(1); u32(e.dim); u32(e.ff); u32(e.layers); u32(e.heads); u32(e.ctx); u32(vocab_rows); u32((uint32_t)qtype);
    pad(64);
    for (int s = -5; s < (int)(sizeof layer / sizeof layer[0]); s++) {
        size_t rows = s >= 0 ? layer[s].rows : s == -5 ? E_VOC : s == -4 ? E_CTX : s == -3 ? 2 : 1, cols = s >= 0 ? layer[s].cols : dim;
        int matrix = s >= 0 ? layer[s].matrix : s == -5;
        if (matrix && w == 1) {
            for (size_t i = 0; i < rows * cols; i++) { int8_t v = (int8_t)(i % 17 - 8); raw(&v, 1); }
            pad(64);
            for (size_t i = 0; i < rows * cols / 32; i++) f32(0.01f);
        } else weights(rows * cols);
        pad(64);
    }
    size_t tables = len;
    u32((uint32_t)e.vocab);
    for (int i = 0; i < e.vocab; i++) {
        char t[8];
        const char *s = enc_token(i, t);
        uint16_t n = (uint16_t)strlen(s);
        raw(&n, 2); raw(s, n);
    }
    return tables;
}

/* Loads the file in buf and uses it; the load result, or 1000 + the result of a failing call. */
static int run_enc(const char *path, const char *text)
{
    save(path);
    eif_bert_t *b = calloc(1, sizeof *b);
    int rc = eif_bert_load(b, path);
    if (rc == 0) {
        float *out = calloc((size_t)b->config.dim, sizeof(float)), score = 0.0f;
        int e = eif_bert_embed(b, text, out);
        if (e == 0 && eif_bert_is_ranker(b)) e = eif_bert_rank(b, "hello", text, &score);
        if (e != 0) rc = 1000 + e;
        for (int i = 0; i < b->config.dim; i++) if (!isfinite(out[i])) rc = 2000;
        eif_bert_free(b);
        free(out);
    }
    free(b);
    remove(path);
    return rc;
}

/* ---- cases -------------------------------------------------------------------------------------------------------- */
static void case_file_name(void)
{
    static const char *const names[] = {"smollm2-135m-q8.gguf", "qwen3.5-0.8b.eifm", "granite-docling.bin"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        len = 4096;
        memset(buf, 0, len);
        save(names[i]);
        eif_llm_t *llm = calloc(1, sizeof *llm);
        CHECK(eif_llm_detect_arch(names[i]) == EIF_LLM_ARCH_UNKNOWN, "a file of zeros called %s has an architecture", names[i]);
        CHECK(eif_llm_load(llm, names[i], NULL, NULL, 0) != 0, "a file of zeros called %s loads", names[i]);
        free(llm);
        remove(names[i]);
    }
}

static void case_config(void)
{
    /* TTML and SVLM: dim, hidden, layers, heads, KV heads, vocabulary, context */
    static const int32_t bad[][7] = {
        {32, 64, 1, 0, 1, 40, 16}, {32, 64, 1, 2, 0, 40, 16}, {0, 64, 1, 2, 2, 40, 16}, {32, 64, 1, 2, 2, 0, 16},
        {32, 64, -1, 2, 2, 40, 16}, {32, -64, 1, 2, 2, 40, 16}, {32, 64, 1, 3, 2, 40, 16}, {-32, 64, 1, 2, 2, 40, 16},
        {INT32_MAX, INT32_MAX, INT32_MAX, 1, 1, INT32_MAX, INT32_MAX}, {32, 64, 1, 2, 2, 40, 16} };
    const char *path = "test_loader_bounds_cfg.bin";
    for (int svlm = 0; svlm < 2; svlm++)
        for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
            const int32_t *c = bad[i];
            len = 0;
            u32(svlm ? 0x53564C4D : 0x54544D4C);
            for (int k = 1; k < (svlm ? 12 : 9); k++) u32(k == 1);
            if (svlm) {
                const int32_t v[13] = {c[0], c[1], c[2], c[3], c[4], 0, c[5], c[6], 0, 0, 0, 0, TINYLLM_QTYPE_INT8};
                raw(v, sizeof v);
                for (int k = 13; k < 32; k++) u32(0);
            } else {
                tinyllm_config_t cfg;
                memset(&cfg, 0, sizeof cfg);
                cfg.dim = c[0]; cfg.hidden_dim = c[1]; cfg.n_layers = c[2]; cfg.n_heads = c[3]; cfg.n_kv_heads = c[4];
                cfg.vocab_size = c[5]; cfg.seq_len = c[6]; cfg.qtype = TINYLLM_QTYPE_INT8;
                raw(&cfg, sizeof cfg);
            }
            save(path); /* the last configuration is fine, but no weights follow */
            eif_llm_t *llm = calloc(1, sizeof *llm);
            CHECK(eif_llm_load(llm, path, NULL, NULL, 0) != 0, "%s configuration %zu loads", svlm ? "SVLM" : "TTML", i);
            free(llm);
        }
    remove(path);
}

static void tokenizer_bin(int n)
{
    len = 0;
    u32(8);
    for (int i = 0; i < n; i++) { char t[16]; snprintf(t, sizeof t, "tok%d", i); f32(0.0f); u32((uint32_t)strlen(t)); raw(t, strlen(t)); }
}

static void case_tokenizer_file(void)
{
    const char *path = "test_loader_bounds_tok.bin";
    tokenizer_bin(6);
    const size_t whole = len, five = 4 + 5 * (8 + 4);
    eif_bpe_tokenizer_t tok;
    /* freed blocks with old contents, so that memory that was never written does not happen to be zero */
    void *dirty[64];
    for (size_t cut = five + 4; cut < whole; cut++) {
        for (int i = 0; i < 64; i++) memset(dirty[i] = malloc((size_t)16 * (i + 1)), 0xA5, (size_t)16 * (i + 1));
        for (int i = 0; i < 64; i++) free(dirty[i]);
        tokenizer_bin(6);
        len = cut;
        save(path);
        CHECK(eif_bpe_tokenizer_load(&tok, path, 100) != EIF_STATUS_OK, "a tokenizer cut at %zu of %zu loads", cut, whole);
        tinyllm_t llm;
        memset(&llm, 0, sizeof llm);
        llm.config.vocab_size = 100;
        CHECK(tinyllm_load_tokenizer(&llm, path) != 0, "tinyllm loads a tokenizer cut at %zu of %zu", cut, whole);
        tinyllm_free_tokenizer(&llm);
    }
    tokenizer_bin(6);
    uint32_t huge = 0x7fffff00;
    memcpy(buf + five + 4, &huge, 4);
    save(path);
    CHECK(eif_bpe_tokenizer_load(&tok, path, 100) != EIF_STATUS_OK, "a token longer than the file loads");
    tokenizer_bin(6);
    save(path);
    CHECK(eif_bpe_tokenizer_load(&tok, path, 100) == EIF_STATUS_OK && tok.vocab_size == 6, "an intact tokenizer does not load");
    eif_bpe_tokenizer_free(&tok);
    remove(path);
}

static void case_foreign_tokenizer(void)
{
    tokenizer_bin(6);
    save("tokenizer.bin");
    build_llm('b' + 3, "#");
    save(LLM);
    eif_llm_t *llm = calloc(1, sizeof *llm);
    CHECK(eif_llm_load(llm, LLM, NULL, NULL, 0) == 0, "the decoder does not load next to a tokenizer.bin");
    CHECK(llm->tokenizer.vocab_size == L_VOC, "a tokenizer.bin of another model replaced the vocabulary of the GGUF");
    eif_llm_free(llm);
    CHECK(eif_llm_load(llm, LLM, "tokenizer.bin", NULL, 0) == 0 && llm->tokenizer.vocab_size == 6, "an explicit tokenizer path is ignored");
    eif_llm_free(llm);
    free(llm);
    remove("tokenizer.bin");
    remove(LLM);
}

static void case_encoder_config(void)
{
    static const char long_text[] = "hello world a b c d e f g h i j k l m n o p q r s t u v w x y z hello world a b c d e f";
    build_enc(ENC_OK);
    CHECK(run_enc(ENC, long_text) == 0, "the intact encoder does not run");
    for (int field = 0; field < 5; field++)
        for (int v = 0; v < 3; v++) {
            enc_t e = ENC_OK;
            uint32_t *f[] = {&e.ctx, &e.dim, &e.ff, &e.layers, &e.heads};
            *f[field] = v == 0 ? 0 : v == 1 ? (uint32_t)-1 : 0x7fffffff;
            if (field == 0 && v == 2) continue; /* a long context is fine: the position table bounds it */
            build_enc(e);
            CHECK(run_enc(ENC, long_text) < 0, "an encoder with configuration field %d = %d loads", field, (int)*f[field]);
        }
    enc_t tiny = ENC_OK;
    for (tiny.ctx = 1; tiny.ctx < 9; tiny.ctx++) { build_enc(tiny); run_enc(ENC, long_text); } /* any clean result */
}

static void case_gguf_lengths(void)
{
    static const uint64_t huge[] = {UINT64_MAX, UINT64_MAX - 7, (uint64_t)1 << 63, ((uint64_t)1 << 63) - 1, (uint64_t)1 << 40};
    for (size_t h = 0; h < sizeof huge / sizeof huge[0]; h++)
        for (int kind = 0; kind < 5; kind++) {
            len = 0;
            u32(0x46554747); u32(3); u64(0); u64(kind == 3 ? huge[h] : kind == 4 ? (uint64_t)1 << 62 : 2);
            if (kind == 0) { str("general.name"); u32(8); u64(huge[h]); }
            if (kind == 1) { str("tokenizer.x"); u32(9); u32(4); u64(huge[h]); }
            if (kind == 2) { u64(huge[h]); }
            if (kind == 4) { str("general.name"); u32(8); u64(UINT64_MAX - 31); } /* a length is not a step back */
            while (len < 85) { uint8_t z = 0; raw(&z, 1); }
            save(LLM);
            tinyllm_config_t cfg;
            eif_bpe_tokenizer_t tok;
            char arch[32];
            CHECK(eif_llm_detect_arch(LLM) == EIF_LLM_ARCH_UNKNOWN, "85 bytes have an architecture");
            CHECK(eif_llm_compute_buffer_size(LLM) < (size_t)1 << 32, "85 bytes need a huge buffer");
            CHECK(tinyllm_read_gguf_config(LLM, &cfg, arch, sizeof arch) != 0, "85 bytes have a configuration (kind %d)", kind);
            CHECK(tinyllm_load_gguf_tokenizer(LLM, &tok) != 0, "85 bytes have a tokenizer (kind %d)", kind);
        }
    remove(LLM);
}

static void case_cache_size(void)
{
    tinyllm_config_t c;
    memset(&c, 0, sizeof c);
    c.dim = 6656; c.hidden_dim = 17920; c.n_layers = 60; c.n_heads = c.n_kv_heads = 52; c.vocab_size = 32000; c.seq_len = 4096;
    const uint64_t cache = (uint64_t)2 * 60 * 4096 * 6656 * 4;
    CHECK(tinyllm_memory_size(&c) > cache, "%zu bytes for a KV cache of %llu", tinyllm_memory_size(&c), (unsigned long long)cache);
    c.n_heads = 0;
    CHECK(tinyllm_memory_size(&c) == SIZE_MAX, "a model without heads has a size");
    tinyllm_t llm;
    CHECK(tinyllm_init(&llm, &c, buf, sizeof buf) != 0, "a model without heads is initialised");
}

static void case_token_ids(void)
{
    static const int bad[] = {-1, L_VOC, 100352, INT32_MAX, INT32_MIN};
    build_llm('b' + 3, "#");
    save(LLM);
    eif_llm_t *llm = calloc(1, sizeof *llm);
    CHECK(eif_llm_load(llm, LLM, NULL, NULL, 0) == 0, "the decoder does not load");
    CHECK(eif_llm_forward(llm, L_VOC - 1, 0) == 0, "the last token is refused");
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        float e[L_DIM];
        CHECK(eif_llm_forward(llm, bad[i], 1) != 0, "forward takes token %d", bad[i]);
        CHECK(eif_llm_forward_no_logits(llm, bad[i], 1) != 0, "forward_no_logits takes token %d", bad[i]);
        tinyllm_get_token_embedding(&llm->backend.tinyllm, bad[i], e);
        for (int d = 0; d < L_DIM; d++) CHECK(e[d] == 0.0f, "token %d has an embedding", bad[i]);
    }
    /* the vision prompt has token ids and widths of its own model only */
    float *embeds = calloc((size_t)128 * 576, sizeof(float));
    eif_llm_vision_input_t vin = {embeds, 128, 1, 1};
    eif_llm_gen_config_t cfg = {.max_new_tokens = 1, .top_p = 1.0f, .repetition_penalty = 1.0f, .eos_token_id = -1};
    CHECK(eif_llm_generate_vision_docling_from(llm, &vin, "x", &cfg, NULL, NULL) < 0, "a text model takes an image");
    free(embeds);
    eif_llm_free(llm);
    free(llm);
    remove(LLM);

    /* a vocabulary with more words than the embedding table has rows */
    enc_t e = ENC_OK;
    e.vocab = e.scores = 20000;
    build_enc(e);
    CHECK(run_enc(ENC, "hello") == 0, "words with an embedding do not run");
    build_enc(e);
    CHECK(run_enc(ENC, "outside") == 1000 - 3, "a word without an embedding runs");
}

static void case_encoder_sizes(void)
{
    static const char *const small[] = {
        "token_embd_norm.weight", "token_embd_norm.bias", "cls.weight", "cls.bias", "cls.output.weight",
        "blk.0.attn_q.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.bias", "blk.0.attn_k.bias",
        "blk.0.attn_v.bias", "blk.0.attn_output.bias", "blk.0.ffn_up.bias", "blk.0.ffn_down.bias",
        "blk.0.attn_output_norm.bias", "blk.0.layer_output_norm.bias" };
    enc_t e = ENC_OK;
    for (size_t i = 0; i < sizeof small / sizeof small[0]; i++) {
        e.cut = small[i];
        build_enc(e);
        int rc = run_enc(ENC, "hello world");
        /* a dense head without its full width is no dense head: then the encoder may load without it */
        CHECK(rc < 0 || (strcmp(small[i], "cls.weight") == 0 && rc == 0), "an encoder with a short %s loads", small[i]);
    }
    e = ENC_OK;
    e.scores = 3;
    build_enc(e);
    CHECK(run_enc(ENC, "hello") < 0, "an encoder with fewer scores than tokens loads");
    e = ENC_OK;
    e.dup_tokens = 1;
    build_enc(e);
    CHECK(run_enc(ENC, "hello") < 0, "an encoder with two vocabularies loads");
}

static void case_eifm(void)
{
    static uint8_t good[sizeof buf];
    for (int q = 0; q < 2; q++) {
        const size_t tables = build_eifm(ENC_OK, q, E_VOC), n = len;
        memcpy(good, buf, n);
        CHECK(run_enc(EIFM, "hello world") == 0, "the intact .eifm (type %d) does not run", q);
        for (size_t cut = 64; cut < n - 1; cut += cut < tables ? 997 : 1) {
            memcpy(buf, good, n);
            len = cut;
            if (cut == tables) continue; /* a file without a vocabulary */
            CHECK(run_enc(EIFM, "hello world") < 0, "an .eifm (type %d) cut at %zu of %zu loads", q, cut, n);
        }
        for (int field = 2; field <= 8; field++) {
            static const uint32_t v[] = {0, 0xffffffffu, 0x7fffffff, 0x10000, 7};
            for (size_t i = 0; i < sizeof v / sizeof v[0]; i++) {
                if (v[i] == 7 && (field == 6 || field == 7)) continue; /* smaller tables: valid sizes, other offsets */
                if (v[i] == 7 && field == 5) continue;                 /* another number of heads is no damage */
                memcpy(buf, good, len = n);
                if (memcmp(buf + 4 * field, &v[i], 4) == 0) continue;
                memcpy(buf + 4 * field, &v[i], 4);
                CHECK(run_enc(EIFM, "hello world") < 0, "an .eifm (type %d) with header field %d = %u loads", q, field, v[i]);
            }
        }
        memcpy(buf, good, len = n);
        uint32_t words = 0x7fffffff;
        memcpy(buf + tables, &words, 4);
        CHECK(run_enc(EIFM, "hello world") < 0, "an .eifm with a vocabulary larger than the file loads");
    }
}

/* A Bilge encoder of two layers. rank > 0: NanoQuant tensors, k_out rows in attn_k and rank2 in the second layer. */
static void build_bilge(int dim, int heads, int kv, int rank, int rank2, int k_out, const char *cut)
{
    static const char *const lin[7] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
    const int kv_dim = dim / heads * kv, ff = 64;
    char n[64];
    n_tens = 0;
    tensor("token_embd.weight", dim, E_VOC); tensor("output_norm.weight", dim, 1);
    for (int l = 0; l < 2; l++) {
        const int rk = l ? rank2 : rank;
        const int cols[7] = {dim, dim, dim, dim, dim, dim, ff}, rows[7] = {dim, k_out ? k_out : kv_dim, kv_dim, dim, ff, ff, dim};
        snprintf(n, sizeof n, "blk.%d.attn_norm.weight", l); tensor(n, dim, 1);
        snprintf(n, sizeof n, "blk.%d.ffn_norm.weight", l); tensor(n, dim, 1);
        for (int k = 0; k < 7; k++) {
            if (rank) {
                snprintf(n, sizeof n, "blk.%d.%s.V", l, lin[k]); tensor(n, cols[k] / 32, rk);
                snprintf(n, sizeof n, "blk.%d.%s.U", l, lin[k]); tensor(n, rk / 32, rows[k]);
                snprintf(n, sizeof n, "blk.%d.%s.scale_pre", l, lin[k]); tensor(n, cols[k], 1);
                snprintf(n, sizeof n, "blk.%d.%s.scale_post", l, lin[k]); tensor(n, rows[k], 1);
            } else {
                snprintf(n, sizeof n, "blk.%d.%s.weight", l, lin[k]); tensor(n, cols[k], rows[k]);
            }
        }
    }
    for (int i = 0; cut && i < n_tens; i++) if (strcmp(tens[i].name, cut) == 0) *(tens[i].rows > 1 ? &tens[i].rows : &tens[i].cols) -= 1;
    header(9);
    kv_str("general.architecture", "llama"); kv_u32("bilge.nanoquant_version", 1);
    kv_u32("llama.embedding_length", (uint32_t)dim); kv_u32("llama.feed_forward_length", (uint32_t)ff);
    kv_u32("llama.block_count", 2); kv_u32("llama.attention.head_count", (uint32_t)heads);
    kv_u32("llama.attention.head_count_kv", (uint32_t)kv); kv_u32("llama.context_length", E_CTX);
    str("tokenizer.ggml.tokens"); u32(9); u32(8); u64(E_VOC);
    char t[8];
    for (int i = 0; i < E_VOC; i++) str(enc_token(i, t));
    tensors();
}

static void case_bilge(void)
{
    static const char *const small[] = {"blk.1.ffn_down.weight", "blk.0.attn_k.weight", "blk.1.ffn_norm.weight", "output_norm.weight"};
    static const char text[] = "hello world a b c d e f g h i j k l m n o p";
    build_bilge(64, 4, 2, 0, 0, 0, NULL);
    CHECK(run_enc(ENC, text) == 0, "the intact Bilge encoder does not run");
    build_bilge(64, 4, 2, 32, 32, 0, NULL);
    CHECK(run_enc(ENC, text) == 0, "the intact NanoQuant encoder does not run");
    build_bilge(64, 4, 2, 32, 512, 0, NULL);
    CHECK(run_enc(ENC, text) == 0, "a NanoQuant encoder with a wider second layer does not run");
    build_bilge(64, 4, 2, 32, 32, 2048, NULL);
    CHECK(run_enc(ENC, text) < 0, "a NanoQuant attn_k with too many rows loads");
    build_bilge(160, 1, 1, 0, 0, 0, NULL);
    CHECK(run_enc(ENC, text) < 0, "heads wider than the RoPE table load");
    build_bilge(64, 2, 4, 0, 0, 0, NULL);
    CHECK(run_enc(ENC, text) < 0, "more KV heads than heads load");
    for (size_t i = 0; i < sizeof small / sizeof small[0]; i++) {
        build_bilge(64, 4, 2, 0, 0, 0, small[i]);
        CHECK(run_enc(ENC, text) < 0, "a Bilge encoder with a short %s loads", small[i]);
    }
}

static int count_cb;
static void on_token(const char *piece, int id, void *u) { (void)piece; (void)u; if (id == 2) count_cb++; }

static void case_token_two(void)
{
    static const struct { const char *text; int ends; } two[] = {
        {"#", 0}, {"the", 0}, {"</s>", 1}, {"<|im_end|>", 1}, {"<|endoftext|>", 1} };
    for (size_t i = 0; i < sizeof two / sizeof two[0]; i++) {
        build_llm(2, two[i].text);
        save(LLM);
        eif_llm_t *llm = calloc(1, sizeof *llm);
        CHECK(eif_llm_load(llm, LLM, NULL, NULL, 0) == 0, "the decoder does not load");
        eif_llm_gen_config_t cfg = {.max_new_tokens = 5, .temperature = 0.0f, .top_p = 1.0f, .repetition_penalty = 1.0f, .eos_token_id = -1};
        count_cb = 0;
        int n = eif_llm_generate(llm, "ab", &cfg, on_token, NULL);
        CHECK(n == (two[i].ends ? 0 : 5) && count_cb == n, "token 2 = \"%s\": %d tokens, expected %d", two[i].text, n, two[i].ends ? 0 : 5);
        eif_llm_free(llm);
        free(llm);
    }
    remove(LLM);
}

static void case_decode_threads(void)
{
#ifdef _OPENMP
    char **v = calloc(3, sizeof *v);
    static const char *const words[] = {"\xC4\xA0", "one", "two"};
    for (int i = 0; i < 3; i++) strcpy(v[i] = malloc(8), words[i]);
    eif_bpe_tokenizer_t tok;
    CHECK(eif_bpe_tokenizer_init_from_vocab(&tok, v, NULL, 3, -1, -1) == EIF_STATUS_OK, "the vocabulary is refused");
    const char *got[2] = {"one", "two"};
    char kept[2][8] = {"one", "two"};
#pragma omp parallel num_threads(2)
    if (omp_get_num_threads() == 2) {
        int t = omp_get_thread_num();
        got[t] = eif_bpe_tokenizer_decode(&tok, t + 1);
#pragma omp barrier
        snprintf(kept[t], sizeof kept[t], "%s", got[t]);
    }
    CHECK(strcmp(kept[0], "one") == 0 && strcmp(kept[1], "two") == 0, "decoding on two threads gives \"%s\" and \"%s\"", kept[0], kept[1]);
    eif_bpe_tokenizer_free(&tok);
#endif
}

static void case_encoder_memory(void)
{
    build_enc(ENC_OK);
    save(ENC);
    eif_llm_t *llm = calloc(1, sizeof *llm);
    CHECK(eif_llm_load(llm, ENC, NULL, NULL, 0) == 0, "the encoder does not load as an LLM");
    CHECK(llm->buffer_size == 0, "the encoder holds a buffer of %zu bytes it does not use", llm->buffer_size);
    float e[E_DIM];
    CHECK(eif_llm_embed(llm, "hello world", e, EIF_LLM_POOL_MEAN) == 0, "the encoder does not run without the buffer");
    eif_llm_free(llm);
    free(llm);
    remove(ENC);
}

/* The merge rule itself, one full scan per merge: best score first, leftmost among equals. */
static int merge_slow(const eif_bpe_tokenizer_t *tok, int32_t *t, int n)
{
    for (;;) {
        int at = -1, id = -1;
        float best = -1e10f;
        for (int i = 0; i + 1 < n; i++) {
            char m[512];
            if (tok->vocab[t[i]][0] == '<' || tok->vocab[t[i + 1]][0] == '<') continue;
            snprintf(m, sizeof m, "%s%s", tok->vocab[t[i]], tok->vocab[t[i + 1]]);
            for (int k = 0; k < tok->vocab_size; k++)
                if (strcmp(tok->vocab[k], m) == 0 && tok->scores[k] > best) { best = tok->scores[k]; at = i; id = k; }
        }
        if (at < 0) return n;
        t[at] = id;
        memmove(t + at + 1, t + at + 2, (size_t)(n - at - 2) * sizeof *t);
        n--;
    }
}

static void case_merge(void)
{
    enum { V = 200, N = 60000 };
    static char text[N + 1];
    static int32_t a[N + 32], b[N + 32];
    uint32_t seed = 1;
#define RND(n) ((int)((seed = seed * 1103515245u + 12345u) >> 16) % (n))
    for (int round = 0; round < 40; round++) {
        char **v = calloc(V, sizeof *v);
        float score[V];
        int used = 0;
        for (int i = 0; used < V; i++) {
            char w[16];
            int l = i < 4 ? 1 : 2 + RND(5);
            for (int k = 0; k < l; k++) w[k] = (char)('a' + (i < 4 ? i : RND(4)));
            w[l] = 0;
            int seen = 0;
            for (int k = 0; k < used; k++) seen |= strcmp(v[k], w) == 0;
            if (seen) continue;
            strcpy(v[used] = malloc(16), w);
            score[used++] = (float)-RND(round % 2 ? 6 : 1000); /* few distinct scores: many ties */
        }
        eif_bpe_tokenizer_t tok;
        if (eif_bpe_tokenizer_init_from_vocab(&tok, v, score, V, -1, -1) != EIF_STATUS_OK) exit(3);
        for (int k = 0; k < 6; k++) {
            int l = 1 + RND(300), n;
            for (int i = 0; i < l; i++) { text[i] = (char)('a' + RND(4)); a[i] = text[i] - 'a'; }
            text[l] = 0;
            l = merge_slow(&tok, a, l);
            n = eif_bpe_tokenizer_encode(&tok, text, 0, 0, b, N);
            CHECK(n == l && memcmp(a, b, (size_t)n * sizeof *a) == 0, "round %d: %d tokens differ from the %d expected", round, n, l);
        }
        if (round == 39) { /* one long word: must not take minutes */
            for (int i = 0; i < N; i++) text[i] = (char)('a' + RND(4));
            text[N] = 0;
            CHECK(eif_bpe_tokenizer_encode(&tok, text, 0, 0, b, N) > 0, "a long word is refused");
        }
        eif_bpe_tokenizer_free(&tok);
    }
}

int main(int argc, char **argv)
{
    static const struct { const char *name; void (*run)(void); } cases[] = {
        {"file_name", case_file_name}, {"config", case_config}, {"tokenizer_file", case_tokenizer_file},
        {"foreign_tokenizer", case_foreign_tokenizer}, {"encoder_config", case_encoder_config},
        {"gguf_lengths", case_gguf_lengths}, {"cache_size", case_cache_size}, {"token_ids", case_token_ids},
        {"encoder_sizes", case_encoder_sizes}, {"eifm", case_eifm}, {"bilge", case_bilge}, {"token_two", case_token_two},
        {"decode_threads", case_decode_threads}, {"encoder_memory", case_encoder_memory}, {"merge", case_merge} };
    int ran = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        if (argc > 1 && strcmp(argv[1], cases[i].name) != 0) continue;
#ifndef _WIN32
        alarm(60); /* a loader that does not come back is a failure too */
#endif
        cases[i].run();
        ran++;
    }
    fprintf(stderr, fails ? "%d checks failed\n" : "all cases passed\n", fails);
    return fails != 0 || ran == 0;
}
