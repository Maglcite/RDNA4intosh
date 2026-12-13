/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Full .metallib (MTLB) and raw AIR LLVM bitcode container parser.
 * Extracts function names, stage types, embedded LLVM bitcode slices,
 * and SHA-256 content hashes for persistent shader caching.
 */

#ifndef RDNA4_METALLIB_PARSER_H
#define RDNA4_METALLIB_PARSER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_MTL_FUNC_NAME_MAX 256u
#define RDNA4_SHA256_BYTES      32u
#define RDNA4_SHA256_HEX_LEN    65u

/* Metal library function type tag values (TYPE tag in MTLB) */
enum rdna4_mtl_func_type {
    RDNA4_MTLB_TYPE_VERTEX       = 0,
    RDNA4_MTLB_TYPE_FRAGMENT     = 1,
    RDNA4_MTLB_TYPE_KERNEL       = 2,
    RDNA4_MTLB_TYPE_VISIBLE      = 3,
    RDNA4_MTLB_TYPE_INTERSECTION = 4,
    RDNA4_MTLB_TYPE_MESH         = 5,
    RDNA4_MTLB_TYPE_OBJECT       = 6,
    RDNA4_MTLB_TYPE_UNKNOWN      = 255
};

enum rdna4_metallib_err {
    RDNA4_MTLB_OK             = 0,
    RDNA4_MTLB_ERR_ARGS       = -1,
    RDNA4_MTLB_ERR_MAGIC      = -2,
    RDNA4_MTLB_ERR_BOUNDS     = -3,
    RDNA4_MTLB_ERR_TAG        = -4,
    RDNA4_MTLB_ERR_INCOMPLETE = -5,
    RDNA4_MTLB_ERR_BITCODE    = -6
};

struct rdna4_metallib_func {
    char     name[RDNA4_MTL_FUNC_NAME_MAX];
    uint8_t  type;            /* enum rdna4_mtl_func_type */
    uint8_t  air_major;       /* AIR version major if present */
    uint8_t  air_minor;       /* AIR version minor if present */
    uint8_t  has_hash;        /* 1 if HASH tag was present in MTLB */
    uint64_t pub_meta_off;    /* Offset into public metadata section */
    uint64_t priv_meta_off;   /* Offset into private metadata section */
    uint64_t bitcode_off;     /* Byte offset from start of container */
    uint64_t bitcode_size;    /* Byte length of LLVM bitcode slice */
    uint8_t  sha256[RDNA4_SHA256_BYTES]; /* SHA-256 of bitcode slice */
};

struct rdna4_metallib_header {
    uint16_t format_major;
    uint16_t format_minor;
    uint16_t platform;
    uint16_t container_type;
    uint64_t file_size;
    uint64_t func_list_off;
    uint64_t func_list_size;
    uint64_t pub_meta_off;
    uint64_t pub_meta_size;
    uint64_t priv_meta_off;
    uint64_t priv_meta_size;
    uint64_t bitcode_off;
    uint64_t bitcode_size;
    uint32_t func_count;
    uint8_t  is_raw_bitcode;  /* 1 if input was raw LLVM bitcode, 0 if MTLB */
};

/* Check if buffer begins with valid LLVM bitcode magic (plain or Apple/LLVM wrapper). */
int rdna4_is_llvm_bitcode(const uint8_t *data, size_t size);

/* Check if buffer begins with "MTLB" metallib container magic. */
int rdna4_is_metallib(const uint8_t *data, size_t size);

/* Compute SHA-256 digest and optional lowercase hex string (hex_out >= 65 bytes). */
void rdna4_sha256(const void *data, size_t size,
                  uint8_t digest_out[RDNA4_SHA256_BYTES],
                  char hex_out[RDNA4_SHA256_HEX_LEN]);

/*
 * Parse a .metallib container OR raw AIR LLVM bitcode buffer.
 * - hdr_out: optional header summary output.
 * - funcs_out: optional caller-provided array of capacity `max_funcs`.
 * - count_out: receives total number of functions found in container.
 * Returns RDNA4_MTLB_OK (0) on success, negative enum rdna4_metallib_err on failure.
 */
int rdna4_metallib_parse(const uint8_t *data, size_t size,
                         struct rdna4_metallib_header *hdr_out,
                         struct rdna4_metallib_func *funcs_out,
                         uint32_t max_funcs,
                         uint32_t *count_out);

/*
 * Find a specific function by name inside a parsed container.
 * Returns pointer to matching entry in `funcs` or NULL if not found.
 */
const struct rdna4_metallib_func *
rdna4_metallib_find(const struct rdna4_metallib_func *funcs,
                    uint32_t count, const char *name);

/* Map MTLB function type (0=vs, 1=fs, 2=cs) to rdna4_air_stage. */
uint32_t rdna4_metallib_type_to_air_stage(uint8_t mtlb_type);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_METALLIB_PARSER_H */
