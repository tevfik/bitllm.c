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

static void get(const char *path, long off, void *v, size_t n)
{
    FILE *f = fopen(path, "rb");
    fseek(f, off, SEEK_SET);
    if (fread(v, 1, n, f) != n) memset(v, 0, n);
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
    if (d2 < 0 || d3 < 0) {
        printf("test_egemma_dense_refusal: FAILED (EIF_EGEMMA300_GGUF is set but dense_2/dense_3 descriptors were not found in %s)\n", model);
        return 1;
    }
    /* descriptor: u32 n_dims, u64 ne[2], u32 type, u64 offset */
    const long NE0 = 4, NE1 = 12, TYPE = 20;
    const char *tmpdir = getenv("TMPDIR");
    char path[512];
    snprintf(path, sizeof path, "%s/egemma_dense_XXXXXX", tmpdir && tmpdir[0] ? tmpdir : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0) { puts("mkstemp failed"); return 1; }
    close(fd);

    int fail = 0;
    /* each case patches bytes of the one temporary copy, loads, and restores them; the loader must refuse with
     * -10 and say why on stderr (captured), so a case cannot pass through the wrong check */
    struct { const char *what, *expect; long off; unsigned long long v; int sz; long off2; unsigned long long v2; } cases[] = {
        {"dense_2 stored as F32 under a Q8_0 backbone", "heads unsupported", d2 + TYPE, 0, 4, -1, 0},
        {"dense_2 input width 767", "wrong shape", d2 + NE0, 767, 8, -1, 0},
        {"dense_3 input width differs from dense_2 output", "wrong shape", d3 + NE0, 3040, 8, -1, 0},
        {"dense_3 output width not the model width", "wrong shape", d3 + NE1, 760, 8, -1, 0},
        {"dense width 3070 is no multiple of 32", "wrong shape", d2 + NE1, 3070, 8, d3 + NE0, 3070},
        {"dense_2 without dense_3 (tensor renamed)", "heads unsupported", d3 - (long)strlen("dense_3.weight") + 6, '9', 1, -1, 0},
    };
    if (copy_file(model, path) != 0) { puts("copy failed"); return 1; }
    if (try_load(path) != 0) { puts("  FAIL: the unpatched copy does not load"); fail++; }
    char errpath[600];
    snprintf(errpath, sizeof errpath, "%s.err", path);
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        unsigned char save1[8], save2[8];
        get(path, cases[i].off, save1, cases[i].sz);
        if (cases[i].off2 >= 0) get(path, cases[i].off2, save2, 8);
        put(path, cases[i].off, &cases[i].v, cases[i].sz);
        if (cases[i].off2 >= 0) put(path, cases[i].off2, &cases[i].v2, 8);
        fflush(stderr);
        int saved = dup(2);
        FILE *ef = freopen(errpath, "w", stderr);
        int rc = try_load(path);
        fflush(stderr);
        dup2(saved, 2);
        close(saved);
        (void)ef;
        char msg[2048] = {0};
        FILE *r = fopen(errpath, "rb");
        if (r) { size_t n = fread(msg, 1, sizeof msg - 1, r); msg[n] = 0; fclose(r); }
        if (rc != -10) { printf("  FAIL: %s: load returned %d, expected -10\n", cases[i].what, rc); fail++; }
        else if (!strstr(msg, cases[i].expect)) { printf("  FAIL: %s: refused by another check (%s)\n", cases[i].what, msg); fail++; }
        else printf("  ok: refused (-10, %s): %s\n", cases[i].expect, cases[i].what);
        put(path, cases[i].off, save1, cases[i].sz);
        if (cases[i].off2 >= 0) put(path, cases[i].off2, save2, 8);
    }
    remove(errpath);
    remove(path);
    free(hdr);
    printf(fail ? "test_egemma_dense_refusal: FAILED\n" : "test_egemma_dense_refusal: ALL PASSED\n");
    return fail ? 1 : 0;
}
