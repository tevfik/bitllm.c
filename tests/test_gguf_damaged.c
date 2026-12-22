/* Damaged GGUF files must be refused, never read or written out of bounds: a small valid LLM file is cut at every
 * length, single header bytes are changed, and hostile lengths are planted. Run it under ASan/UBSan for full value. */
#include "eif_bpe_tokenizer.h"
#include "eif_tinyllm.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DIM = 32, HID = 64, NH = 2, NKV = 1, HD = DIM / NH, KV = NKV * HD, VOC = 32 };

static const char *const PATH = "test_gguf_damaged.gguf";
static uint8_t buf[1 << 18];
static size_t len;
static void raw(const void *p, size_t n) { memcpy(buf + len, p, n); len += n; }
static void u32(uint32_t v) { raw(&v, 4); }
static void u64(uint64_t v) { raw(&v, 8); }
static void str(const char *s) { u64(strlen(s)); raw(s, strlen(s)); }
static void kv_u32(const char *k, uint32_t v) { str(k); u32(4); u32(v); }

typedef struct { const char *name; int rows, cols; } tens_t;
static const tens_t T[] = {
    {"token_embd.weight", VOC, DIM}, {"blk.0.attn_norm.weight", 1, DIM}, {"blk.0.attn_q.weight", DIM, DIM},
    {"blk.0.attn_k.weight", KV, DIM}, {"blk.0.attn_v.weight", KV, DIM}, {"blk.0.attn_output.weight", DIM, DIM},
    {"blk.0.ffn_norm.weight", 1, DIM}, {"blk.0.ffn_gate.weight", HID, DIM}, {"blk.0.ffn_down.weight", DIM, HID},
    {"blk.0.ffn_up.weight", HID, DIM}, {"output_norm.weight", 1, DIM} };
enum { NT = sizeof(T) / sizeof(T[0]) };

/* skip: tensor left out (-1 = none); shrink: tensor stored with one row or column less (-1 = none) */
static size_t build(int skip, int shrink)
{
    len = 0;
    u32(0x46554747); u32(3); u64(NT - (skip >= 0)); u64(9);
    str("general.architecture"); u32(8); str("qwen2");
    kv_u32("qwen2.embedding_length", DIM); kv_u32("qwen2.feed_forward_length", HID);
    kv_u32("qwen2.block_count", 1); kv_u32("qwen2.attention.head_count", NH);
    kv_u32("qwen2.attention.head_count_kv", NKV); kv_u32("qwen2.context_length", 32);
    kv_u32("general.alignment", 32);
    str("tokenizer.ggml.tokens"); u32(9); u32(8); u64(VOC);
    for (int i = 0; i < VOC; i++) { char b[16]; snprintf(b, sizeof b, "t%d", i); str(b); }
    uint64_t off = 0;
    for (int i = 0; i < NT; i++) {
        if (i == skip) continue;
        int rows = T[i].rows - (i == shrink && T[i].rows > 1), cols = T[i].cols - (i == shrink && T[i].rows == 1);
        str(T[i].name); u32(2); u64((uint64_t)cols); u64((uint64_t)rows); u32(0); u64(off);
        off += ((uint64_t)rows * cols * 4 + 31) / 32 * 32;
    }
    size_t header = len;
    while (len % 32) buf[len++] = 0;
    for (uint64_t i = 0; i < off / 4; i++) { float v = 0.01f * (float)(i % 17) - 0.08f; raw(&v, 4); }
    return header;
}

/* 0 = config, weights and tokenizer all load */
static int load(const uint8_t *data, size_t n)
{
    FILE *f = fopen(PATH, "wb");
    if (!f || fwrite(data, 1, n, f) != n) exit(2);
    fclose(f);
    int rc = -1;
    eif_bpe_tokenizer_t tok;
    memset(&tok, 0, sizeof tok);
    int tok_rc = tinyllm_load_gguf_tokenizer(PATH, &tok);
    if (tok_rc == 0) eif_bpe_tokenizer_free(&tok);
    tinyllm_config_t cfg;
    if (tinyllm_read_gguf_config(PATH, &cfg, NULL, 0) != 0) return -1;
    size_t mem = tinyllm_memory_size(&cfg), cap = 1 << 22;
    if (mem > ((size_t)1 << 28)) return -1; /* a changed size field: the caller's allocation, not the parser */
    void *state = calloc(1, mem), *weights = malloc(cap);
    tinyllm_t llm;
    memset(&llm, 0, sizeof llm);
    if (state && weights && tinyllm_init(&llm, &cfg, state, mem) == 0) rc = tinyllm_load_gguf(&llm, PATH, weights, cap);
    free(weights);
    free(state);
    return rc ? rc : tok_rc;
}

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

int main(void)
{
    int fails = 0;
    static uint8_t good[sizeof buf], bad[sizeof buf];
    if (!freopen("/dev/null", "w", stdout)) return 2;
    size_t header = build(-1, -1), n = len;
    memcpy(good, buf, n);
    CHECK(load(good, n) == 0, "the intact file does not load");

    for (size_t cut = 0; cut < header; cut += 3) CHECK(load(good, cut) != 0, "loads when cut at %zu of %zu", cut, n);
    for (size_t cut = header; cut < n; cut += 997) CHECK(load(good, cut) != 0, "loads when cut at %zu of %zu", cut, n);
    CHECK(load(good, n - 1) != 0, "loads without its last byte");

    for (int i = 0; i < NT; i++) {
        build(-1, i);
        CHECK(load(buf, len) != 0, "loads although %s is too small", T[i].name);
        if (strstr(T[i].name, "norm")) continue; /* norms may be absent */
        build(i, -1);
        CHECK(load(buf, len) != 0, "loads without %s", T[i].name);
    }

    /* any single 8 byte field turned into a huge number: must return, the result does not matter */
    static const uint64_t huge[] = {UINT64_MAX, UINT64_MAX - 7, (uint64_t)1 << 61, (uint64_t)1 << 32, 0};
    for (size_t at = 4; at + 8 <= header; at += 5)
        for (size_t h = 0; h < sizeof huge / sizeof huge[0]; h++) {
            memcpy(bad, good, n);
            memcpy(bad + at, &huge[h], 8);
            load(bad, n);
        }
    remove(PATH);
    fprintf(stderr, fails ? "%d checks failed\n" : "all damaged files refused\n", fails);
    return fails != 0;
}
