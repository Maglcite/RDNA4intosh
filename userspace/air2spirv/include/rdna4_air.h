/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Clean C ABI seam between BSD-3 RDNA4MTLDriver.bundle and the standalone
 * dynamically loaded LGPL-3.0 AIR-to-SPIR-V translator shared library
 * (librdna4_air2spirv.dylib, loaded via dlopen).
 */

#ifndef RDNA4_AIR_H
#define RDNA4_AIR_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_AIR_ABI_VERSION 1u

enum rdna4_air_stage {
    RDNA4_AIR_STAGE_COMPUTE  = 0,
    RDNA4_AIR_STAGE_VERTEX   = 1,
    RDNA4_AIR_STAGE_FRAGMENT = 2,
    RDNA4_AIR_STAGE_TESS_CTL = 3,
    RDNA4_AIR_STAGE_TESS_EVL = 4
};

enum rdna4_air_binding_kind {
    RDNA4_AIR_BIND_BUFFER  = 0,
    RDNA4_AIR_BIND_TEXTURE = 1,
    RDNA4_AIR_BIND_SAMPLER = 2,
    RDNA4_AIR_BIND_PUSH    = 3
};

enum rdna4_air_scalar_type {
    RDNA4_AIR_TYPE_FLOAT = 0,
    RDNA4_AIR_TYPE_UINT  = 1,
    RDNA4_AIR_TYPE_SINT  = 2,
    RDNA4_AIR_TYPE_HALF  = 3
};

#define RDNA4_AIR_MAX_BINDINGS 64u
#define RDNA4_AIR_MAX_INPUTS   32u

struct rdna4_air_binding {
    uint32_t kind;            /* enum rdna4_air_binding_kind */
    uint32_t metal_index;     /* [[buffer(N)]] / [[texture(N)]] / [[sampler(N)]] */
    uint32_t vk_set;          /* Vulkan descriptor set */
    uint32_t vk_binding;      /* Vulkan descriptor binding */
    uint32_t size_bytes;      /* Push constant or UBO size if known */
    uint32_t read_write;      /* 0=RO, 1=RW */
    char     name[64];        /* Reflection name (e.g. vs_tex_0, fs_smp_0, uniform_buffer, ubo_0) */
};

struct rdna4_air_vertex_input {
    uint32_t location;        /* [[attribute(N)]] */
    uint32_t scalar_type;     /* enum rdna4_air_scalar_type (UINT/SINT/FLOAT for Vulkan format matching!) */
    uint32_t components;      /* 1..4 */
};

struct rdna4_air_result {
    uint32_t *spirv_words;
    size_t    spirv_word_count;
    uint32_t  stage;
    uint32_t  local_size[3];  /* Compute workgroup size if fixed */
    uint32_t  push_const_size;
    uint32_t  num_bindings;
    struct rdna4_air_binding      bindings[RDNA4_AIR_MAX_BINDINGS];
    uint32_t  num_inputs;
    struct rdna4_air_vertex_input inputs[RDNA4_AIR_MAX_INPUTS];
    uint32_t  uses_tessellation;
    uint32_t  uses_int64;
    uint32_t  uses_atomics;
    char      entry_name[128];
    char      error_msg[256];
};

/*
 * Translate raw AIR LLVM bitcode (or .metallib container) for `entry_name`
 * (or NULL for first function matching `stage`) into SPIR-V.
 *
 * The translator checks the module's structure as it builds it, but the result is NOT run
 * through `spirv-val` (that needs an external binary the host app may not ship). Callers that
 * need a validated module must validate the returned words themselves.
 *
 * flags: bit 0 = GLCoreIR mode (AppleMetalOpenGLRenderer reflection naming:
 *                vs_/fs_ + tex_N, smp_N, uniform_buffer, ubo_k for buffer 18+k).
 * Returns 0 on success, negative on error (error_msg populated).
 */
typedef int  (*rdna4_air_translate_fn)(const uint8_t *air_data, size_t air_size,
                                       const char *entry_name, uint32_t stage,
                                       uint32_t flags, struct rdna4_air_result *out);
typedef void (*rdna4_air_free_fn)(struct rdna4_air_result *res);
typedef uint32_t (*rdna4_air_abi_version_fn)(void);
typedef void (*rdna4_air_set_raster_sample_count_fn)(uint32_t samples);

struct rdna4_air_linked_dep {
    const char    *symbol;    /* Logical Metal function name */
    const uint8_t *air_data;  /* AIR bitcode, .metallib, or LLVM IR text */
    size_t         air_size;
};

typedef int (*rdna4_air_translate_linked_fn)(const uint8_t *air_data, size_t air_size,
                                             const char *entry_name, uint32_t stage,
                                             uint32_t flags,
                                             const struct rdna4_air_linked_dep *deps,
                                             size_t num_deps,
                                             struct rdna4_air_result *out);

#define RDNA4_AIR_FLAG_GLCORE_IR (1u << 0)

int      rdna4_air_translate(const uint8_t *air_data, size_t air_size,
                             const char *entry_name, uint32_t stage,
                             uint32_t flags, struct rdna4_air_result *out);
int      rdna4_air_translate_linked(const uint8_t *air_data, size_t air_size,
                                    const char *entry_name, uint32_t stage,
                                    uint32_t flags,
                                    const struct rdna4_air_linked_dep *deps,
                                    size_t num_deps,
                                    struct rdna4_air_result *out);
void     rdna4_air_set_raster_sample_count(uint32_t samples);
void     rdna4_air_free(struct rdna4_air_result *res);
uint32_t rdna4_air_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_AIR_H */
