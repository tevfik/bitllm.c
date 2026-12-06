/* EmbeddingGemma-300m parity with llama.cpp.
 *
 *   test_egemma_parity                       skip (exit 0) unless EIF_EGEMMA300_GGUF names the Q8_0/F32 GGUF
 *   test_egemma_parity ref.tsv               compare against llama.cpp vectors (min cosine >= 0.999)
 *   test_egemma_parity --dump texts.txt      print "text<TAB>v0 v1 ..." for every line (eif vectors)
 *   test_egemma_parity --tokens texts.txt    print the token ids of every line
 *
 * ref.tsv is "text<TAB>768 floats" per line, produced by llama-server --embedding --pooling mean.
 * Without the sentence-transformers Dense head (dense_2/dense_3) the vectors are a different
 * space (cosine ~0.3 to llama.cpp), which this test catches.
 */
#include "eif_bert.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 768
#define MAXTOK 2048

static double cosine(const float *a, const float *b, int n)
{
    double d = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { d += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
    return d / (sqrt(na) * sqrt(nb) + 1e-30);
}

static char *read_line(FILE *f)
{
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap);
    int c;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (n + 1 >= cap) { char *nb = realloc(buf, cap * 2); if (!nb) { free(buf); return NULL; } buf = nb; cap *= 2; }
        buf[n++] = (char)c;
    }
    if (c == EOF && n == 0) { free(buf); return NULL; }
    buf[n] = 0;
    return buf;
}

int main(int argc, char **argv)
{
    const char *model = getenv("EIF_EGEMMA300_GGUF");
    if (!model || !model[0]) { printf("test_egemma_parity: SKIPPED (EIF_EGEMMA300_GGUF not set)\n"); return 0; }
    FILE *probe = fopen(model, "rb");
    if (!probe) { printf("test_egemma_parity: SKIPPED (%s not readable)\n", model); return 0; }
    fclose(probe);

    eif_bert_t bert;
    memset(&bert, 0, sizeof(bert));
    int rc = eif_bert_load(&bert, model);
    if (rc != 0) { printf("test_egemma_parity: load failed (%d)\n", rc); return 1; }
    if (bert.config.dim != DIM) { printf("test_egemma_parity: dim %d, expected %d\n", bert.config.dim, DIM); return 1; }

    const char *mode = argc > 1 ? argv[1] : "";
    int dump = strcmp(mode, "--dump") == 0, tok = strcmp(mode, "--tokens") == 0;
    const char *path = (dump || tok) ? (argc > 2 ? argv[2] : NULL) : (argc > 1 ? argv[1] : NULL);
    if (!path) { printf("test_egemma_parity: no reference file given; loaded OK\n"); eif_bert_free(&bert); return 0; }
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 1; }

    float emb[DIM], ref[DIM];
    int n = 0, bad = 0;
    double mn = 2.0, sum = 0;
    char *line;
    while ((line = read_line(f))) {
        char *tab = strchr(line, '\t');
        if (tab && !dump && !tok) *tab = 0;
        if (tok) {
            int32_t ids[MAXTOK];
            int T = eif_bert_tokenize(&bert, line, ids, MAXTOK);
            for (int i = 0; i < T; i++) printf("%d%c", ids[i], i + 1 < T ? ' ' : '\n');
            free(line);
            continue;
        }
        if (eif_bert_embed(&bert, line, emb) != 0) { printf("embed failed: %s\n", line); bad++; free(line); continue; }
        if (dump) {
            printf("%s\t", line);
            for (int i = 0; i < DIM; i++) printf("%.7g%c", emb[i], i + 1 < DIM ? ' ' : '\n');
        } else if (tab) {
            char *p = tab + 1;
            int k = 0;
            for (; k < DIM; k++) { char *e; ref[k] = strtof(p, &e); if (e == p) break; p = e; }
            if (k != DIM) { printf("bad reference row for: %s\n", line); bad++; free(line); continue; }
            double c = cosine(emb, ref, DIM);
            if (c < mn) mn = c;
            sum += c;
            n++;
            if (c < 0.999) { printf("  cosine %.5f  %.60s\n", c, line); bad++; }
        }
        free(line);
    }
    fclose(f);
    eif_bert_free(&bert);
    if (dump || tok) return 0;
    if (n == 0) { printf("test_egemma_parity: no reference rows\n"); return 1; }
    printf("test_egemma_parity: %d strings, min cosine %.5f, mean %.5f -> %s\n", n, mn, sum / n, bad ? "FAILED" : "ALL PASSED");
    return bad ? 1 : 0;
}
