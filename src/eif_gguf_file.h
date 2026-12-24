/**
 * @file eif_gguf_file.h
 * @brief Metadata of a GGUF file, read through a read-only mapping with every length checked against its end.
 *
 * For the callers that only need the key/value part: architecture detection, model configuration, tokenizer.
 */
#ifndef EIF_GGUF_FILE_H
#define EIF_GGUF_FILE_H

#include "eif_gguf.h"

#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *addr, *p, *end;
    size_t size;
    uint64_t n_tensors, n_kv;
} gguf_file_t;

typedef struct {
    char key[256];
    uint32_t type;
    const uint8_t *value; /* lies inside the file, including all elements of an array */
} gguf_kv_t;

static inline void gguf_file_close(gguf_file_t *f)
{
    if (f->addr) munmap((void *)f->addr, f->size);
    memset(f, 0, sizeof(*f));
}

/* 0, or -1 cannot be read, -2 shorter than a header, -3 not a GGUF file */
static inline int gguf_file_open(gguf_file_t *f, const char *path)
{
    memset(f, 0, sizeof(*f));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    if (st.st_size < 24) { close(fd); return -2; }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;
    f->addr = f->p = (const uint8_t *)m;
    f->size = (size_t)st.st_size;
    f->end = f->addr + f->size;
    if (gguf_read_u32(&f->p) != GGUF_MAGIC) { gguf_file_close(f); return -3; }
    f->p += 4; /* version */
    f->n_tensors = gguf_read_u64(&f->p);
    f->n_kv = gguf_read_u64(&f->p);
    return 0;
}

/* Next key/value pair; -1 when it runs past the end of the file or has an unknown type. */
static inline int gguf_file_next_kv(gguf_file_t *f, gguf_kv_t *kv)
{
    if (gguf_read_str_bounded(&f->p, f->end, kv->key, sizeof(kv->key)) != 0 || !gguf_has_bytes(f->p, f->end, 4))
        return -1;
    kv->type = gguf_read_u32(&f->p);
    kv->value = f->p;
    return gguf_skip_value(&f->p, f->end, kv->type);
}

/* Stores a 32 or 64 bit integer value; other types leave *out as it is. */
static inline void gguf_kv_int(const gguf_kv_t *kv, int *out)
{
    const uint8_t *v = kv->value;
    if (kv->type == 4 || kv->type == 5) *out = (int)gguf_read_u32(&v);
    else if (kv->type == 10 || kv->type == 11) {
        uint64_t u = gguf_read_u64(&v);
        *out = (kv->type == 11 && (int64_t)u < 0) ? -1 : u > INT_MAX ? INT_MAX : (int)u;
    }
}

#endif /* EIF_GGUF_FILE_H */
