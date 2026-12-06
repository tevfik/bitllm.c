/* The EmbeddingGemma-300m loader must refuse a damaged Dense head instead of reading past a tensor.
 * Patches tensor descriptors in a temporary copy of the GGUF named by EIF_EGEMMA300_GGUF (skips without it):
 * a missing dense_3, a type that differs from the backbone, a wrong input width, dense_2/dense_3 widths that
 * disagree, and a width that is no multiple of the Q8_0 block. The unpatched copy must still load. */
#include "eif_bert.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define HDR (8u << 20)

/* offset of the descriptor fields (n_dims) right after the tensor name, or -1 */
static long find_desc(const unsigned char *h, size_t n, const char *name)
{
    size_t L = strlen(name);
    for (size_t i = 8; i + L + 4 < n; i++)
        if (memcmp(h + i, name, L) == 0) {
            uint64_t sl;
            memcpy(&sl, h + i - 8, 8);
            if (sl == L) return (long)(i + L);
        }
    return -1;
}

static int copy_file(const char *src, const char *dst)
{
    FILE *a = fopen(src, "rb"), *b = fopen(dst, "wb");
    if (!a || !b) return -1;
    static char buf[1 << 20];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, a)) > 0)
        if (fwrite(buf, 1, n, b) != n) return -1;
    fclose(a);
    return fclose(b);
}

static void put(const char *path, long off, const void *v, size_t n)
{
    FILE *f = fopen(path, "r+b");
    fseek(f, off, SEEK_SET);
    fwrite(v, 1, n, f);
    fclose(f);
}

static int try_load(const char *path)
{
    eif_bert_t b;
    memset(&b, 0, sizeof b);
    int rc = eif_bert_load(&b, path);
    if (rc == 0) eif_bert_free(&b);
    return rc;
}

int main(void)
{
    const char *model = getenv("EIF_EGEMMA300_GGUF");
    FILE *f = model && model[0] ? fopen(model, "rb") : NULL;
    if (!f) { printf("test_egemma_dense_refusal: SKIPPED (EIF_EGEMMA300_GGUF not set)\n"); return 0; }
    unsigned char *hdr = malloc(HDR);
    size_t hn = fread(hdr, 1, HDR, f);
    fclose(f);
    long d2 = find_desc(hdr, hn, "dense_2.weight"), d3 = find_desc(hdr, hn, "dense_3.weight");
    if (d2 < 0 || d3 < 0) { printf("test_egemma_dense_refusal: SKIPPED (model has no dense tensors)\n"); return 0; }
    /* descriptor: u32 n_dims, u64 ne[2], u32 type, u64 offset */
    const long NE0 = 4, NE1 = 12, TYPE = 20;
    const char *tmpdir = getenv("TMPDIR");
    char path[512];
    snprintf(path, sizeof path, "%s/egemma_dense_XXXXXX", tmpdir && tmpdir[0] ? tmpdir : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0) { puts("mkstemp failed"); return 1; }
    close(fd);

    int fail = 0;
    struct { const char *what; long off; uint64_t v64; uint32_t v32; int is32; long off2; uint64_t v2; } cases[] = {
        {"dense_2 stored as F32 under a Q8_0 backbone", d2 + TYPE, 0, 0, 1, -1, 0},
        {"dense_2 input width 767", d2 + NE0, 767, 0, 0, -1, 0},
        {"dense_3 input width differs from dense_2 output", d3 + NE0, 3040, 0, 0, -1, 0},
        {"dense_3 output width not the model width", d3 + NE1, 760, 0, 0, -1, 0},
        {"dense width 3070 is no multiple of 32", d2 + NE1, 3070, 0, 0, d3 + NE0, 3070},
    };
    if (copy_file(model, path) != 0) { puts("copy failed"); return 1; }
    if (try_load(path) != 0) { puts("  FAIL: the unpatched copy does not load"); fail++; }
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        if (copy_file(model, path) != 0) { puts("copy failed"); return 1; }
        if (cases[i].is32) put(path, cases[i].off, &cases[i].v32, 4);
        else put(path, cases[i].off, &cases[i].v64, 8);
        if (cases[i].off2 >= 0) put(path, cases[i].off2, &cases[i].v2, 8);
        int rc = try_load(path);
        if (rc == 0) { printf("  FAIL: loaded with %s\n", cases[i].what); fail++; }
        else printf("  ok: refused (%d): %s\n", rc, cases[i].what);
    }
    /* a missing dense_3: rename the tensor so that only dense_2 remains */
    if (copy_file(model, path) != 0) { puts("copy failed"); return 1; }
    put(path, d3 - (long)strlen("dense_3.weight") + 6, "9", 1);
    if (try_load(path) == 0) { puts("  FAIL: loaded with dense_2 but no dense_3"); fail++; }
    else puts("  ok: refused: dense_2 without dense_3");
    remove(path);
    free(hdr);
    printf(fail ? "test_egemma_dense_refusal: FAILED\n" : "test_egemma_dense_refusal: ALL PASSED\n");
    return fail ? 1 : 0;
}
