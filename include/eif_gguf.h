/**
 * @file eif_gguf.h
 * @brief Unified C99 GGUF (v2/v3) Binary Container Parser for EIF Engine
 *
 * Provides fast, zero-copy parsing of GGUF models for both:
 * 1. Encoder models: BERT, MiniLM, BGE embeddings
 * 2. Decoder/Causal models: Qwen2/2.5, LLaMA, Granite, BitNet b1.58
 */

#ifndef EIF_GGUF_H
#define EIF_GGUF_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef GGUF_MAGIC
#define GGUF_MAGIC 0x46554747u /* 'GGUF' in Little Endian */
#endif

/** Standard GGML Tensor Quantization Types */
typedef enum {
    GGUF_TYPE_F32     = 0,
    GGUF_TYPE_F16     = 1,
    GGUF_TYPE_Q4_0    = 2,
    GGUF_TYPE_Q4_1    = 3,
    GGUF_TYPE_Q5_0    = 6,
    GGUF_TYPE_Q5_1    = 7,
    GGUF_TYPE_Q8_0    = 8,
    GGUF_TYPE_Q8_1    = 9,
    GGUF_TYPE_Q2_K    = 10,
    GGUF_TYPE_Q3_K    = 11,
    GGUF_TYPE_Q4_K    = 12,
    GGUF_TYPE_Q5_K    = 13,
    GGUF_TYPE_Q6_K    = 14,
    GGUF_TYPE_IQ2_XXS = 16,
    GGUF_TYPE_IQ2_XS  = 17,
    GGUF_TYPE_IQ1_S   = 19,
    GGUF_TYPE_TL1     = 34, /* BitNet b1.58 Ternary {-1, 0, +1} in bitnet.cpp / ggml */
    GGUF_TYPE_TL2     = 35,
    GGUF_TYPE_BF16    = 30, /* bfloat16 (EmbeddingGemma-2 per_layer_model_proj) */
} gguf_tensor_type_t;

typedef struct {
    char name[128];
    uint32_t type;
    uint64_t offset;
    uint32_t n_dims;
    uint64_t ne[4];
} gguf_tensor_desc_t;

static inline float fp16_to_fp32(uint16_t h) {
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_FP) || defined(__ARM_NEON))
    __fp16 f16;
    memcpy(&f16, &h, 2);
    return (float)f16;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    if (exp == 0) {
        if (mant == 0) return (sign) ? -0.0f : 0.0f;
        while (!(mant & 0x0400)) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400;
    } else if (exp == 31) {
        return (mant == 0) ? ((sign) ? -1.0f/0.0f : 1.0f/0.0f) : 0.0f/0.0f;
    }
    exp = exp + (127 - 15);
    uint32_t f32_u = sign | (exp << 23) | (mant << 13);
    float out;
    memcpy(&out, &f32_u, 4);
    return out;
#endif
}

static inline uint32_t gguf_read_u32(const uint8_t **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static inline uint64_t gguf_read_u64(const uint8_t **p) {
    uint64_t v;
    memcpy(&v, *p, 8);
    *p += 8;
    return v;
}

static inline void gguf_read_str(const uint8_t **p, char *out, size_t max_out) {
    uint64_t len = gguf_read_u64(p);
    size_t copy_len = (len < max_out - 1) ? len : (max_out - 1);
    memcpy(out, *p, copy_len);
    out[copy_len] = '\0';
    *p += len;
}

/* ---- Bounded parsing: a GGUF file is untrusted input ---- */

static inline int gguf_has_bytes(const uint8_t *p, const uint8_t *end, uint64_t n)
{
    return p <= end && n <= (uint64_t)(end - p);
}

/* Generic GGUF metadata value skipper: advances *pp past a value of the given
 * type (including arrays of any element type). Returns 0 on success, -1 if
 * the type is unknown or the value runs past end (caller treats both as a
 * corrupt file). */
static inline int gguf_skip_value(const uint8_t **pp, const uint8_t *end, uint32_t vtype)
{
    /* Element size by GGUF value type; 0 = string, array or unknown */
    static const uint8_t elem[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    const uint8_t *p = *pp;
    uint64_t count = 1;
    if (vtype == 9) {
        if (!gguf_has_bytes(p, end, 12)) return -1;
        vtype = gguf_read_u32(&p);
        count = gguf_read_u64(&p);
    }
    if (vtype == 8) {
        for (uint64_t k = 0; k < count; k++) {
            if (!gguf_has_bytes(p, end, 8)) return -1;
            uint64_t len = gguf_read_u64(&p);
            if (!gguf_has_bytes(p, end, len)) return -1;
            p += len;
        }
    } else {
        if (vtype > 12 || elem[vtype] == 0) return -1;
        if (count > (uint64_t)(end - p) / elem[vtype]) return -1;
        p += count * elem[vtype];
    }
    *pp = p;
    return 0;
}

static inline int gguf_read_str_bounded(const uint8_t **pp, const uint8_t *end, char *dst, size_t dst_sz)
{
    if (!gguf_has_bytes(*pp, end, 8)) return -1;
    uint64_t slen = gguf_read_u64(pp);
    if (!gguf_has_bytes(*pp, end, slen)) return -1;
    if (dst && dst_sz > 0) {
        size_t copy = slen < (uint64_t)(dst_sz - 1) ? (size_t)slen : (dst_sz - 1);
        memcpy(dst, *pp, copy);
        dst[copy] = '\0';
    }
    *pp += slen;
    return 0;
}

/* Bytes that `elems` elements of a tensor type take, 0 when the type is not known here.
 * The caller bounds elems so that the product cannot overflow. */
static inline uint64_t gguf_type_bytes(uint32_t type, uint64_t elems)
{
    switch (type) {
    case GGUF_TYPE_F32:  return elems * 4;
    case GGUF_TYPE_F16:
    case GGUF_TYPE_BF16: return elems * 2;
    case GGUF_TYPE_Q4_0: return elems / 32 * 18;
    case GGUF_TYPE_Q4_1: return elems / 32 * 20;
    case GGUF_TYPE_Q5_0: return elems / 32 * 22;
    case GGUF_TYPE_Q5_1: return elems / 32 * 24;
    case GGUF_TYPE_Q8_0: return elems / 32 * 34;
    case GGUF_TYPE_Q2_K: return elems / 256 * 84;
    case GGUF_TYPE_Q3_K: return elems / 256 * 110;
    case GGUF_TYPE_Q4_K: return elems / 256 * 144;
    case GGUF_TYPE_Q5_K: return elems / 256 * 176;
    case GGUF_TYPE_Q6_K: return elems / 256 * 210;
    case 24: return elems;     /* I8 */
    case 25: return elems * 2; /* I16 */
    case 26: return elems * 4; /* I32 */
    default: return 0;
    }
}

/* Element count of a tensor, UINT64_MAX when the shape is absurd. */
static inline uint64_t gguf_tensor_elems(const gguf_tensor_desc_t *t)
{
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->n_dims && d < 4; d++) {
        if (t->ne[d] != 0 && elems > UINT64_MAX / 1024 / t->ne[d]) return UINT64_MAX;
        elems *= t->ne[d];
    }
    return elems;
}

/* Checks that every tensor lies inside the `avail` bytes of tensor data. A partly downloaded model has a
 * complete header, so without this it loads and faults, or answers with garbage, on first use. */
static inline int gguf_tensors_in_file(const gguf_tensor_desc_t *t, uint64_t n, uint64_t avail)
{
    for (uint64_t i = 0; i < n; i++) {
        uint64_t elems = gguf_tensor_elems(&t[i]);
        if (elems == UINT64_MAX) return 0;
        uint64_t bytes = gguf_type_bytes(t[i].type, elems);
        /* unknown types: only the start is checked; the readers access floats in place, so 4-byte alignment is needed */
        if (t[i].offset % 4 != 0 || t[i].offset > avail || bytes > avail - t[i].offset) return 0;
    }
    return 1;
}

/* Reads the tensor directory at *pp. Returns 0, or -1 when it is damaged. */
static inline int gguf_read_tensor_desc(const uint8_t **pp, const uint8_t *end, gguf_tensor_desc_t *t)
{
    if (gguf_read_str_bounded(pp, end, t->name, sizeof(t->name)) != 0 || !gguf_has_bytes(*pp, end, 4)) return -1;
    uint32_t ndims = gguf_read_u32(pp);
    if (ndims > 16 || !gguf_has_bytes(*pp, end, (uint64_t)ndims * 8 + 12)) return -1;
    t->n_dims = ndims > 4 ? 4 : ndims;
    for (uint32_t d = 0; d < ndims; d++) {
        uint64_t v = gguf_read_u64(pp);
        if (d < 4) t->ne[d] = v;
        else if (v != 1) return -1;
    }
    t->type = gguf_read_u32(pp);
    t->offset = gguf_read_u64(pp);
    return 0;
}

static inline const gguf_tensor_desc_t *gguf_find_desc(const gguf_tensor_desc_t *t, uint64_t n, const char *name)
{
    for (uint64_t i = 0; i < n; i++) if (strcmp(t[i].name, name) == 0) return &t[i];
    return NULL;
}

static inline const void *find_gguf_tensor(
    const gguf_tensor_desc_t *tensors,
    int n_tensors,
    const uint8_t *data_start,
    const char *name,
    uint32_t *out_type)
{
    for (int i = 0; i < n_tensors; i++) {
        if (strcmp(tensors[i].name, name) == 0) {
            if (out_type) *out_type = tensors[i].type;
            return data_start + tensors[i].offset;
        }
    }
    return NULL;
}

static inline const void *find_gguf_tensor_dims(
    const gguf_tensor_desc_t *tensors,
    int n_tensors,
    const uint8_t *data_start,
    const char *name,
    uint32_t *out_type,
    uint64_t *out_ne0,
    uint64_t *out_ne1)
{
    if (out_ne0) *out_ne0 = 0;
    if (out_ne1) *out_ne1 = 0;
    for (int i = 0; i < n_tensors; i++) {
        if (strcmp(tensors[i].name, name) == 0) {
            if (out_type) *out_type = tensors[i].type;
            if (out_ne0 && tensors[i].n_dims > 0) *out_ne0 = tensors[i].ne[0];
            if (out_ne1 && tensors[i].n_dims > 1) *out_ne1 = tensors[i].ne[1];
            return data_start + tensors[i].offset;
        }
    }
    return NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* EIF_GGUF_H */
