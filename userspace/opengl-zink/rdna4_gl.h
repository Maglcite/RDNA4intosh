/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from this
 *    software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef RDNA4_GL_H
#define RDNA4_GL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_GL_RENDERER_NAME "AMD Radeon RX 9060 XT 16GB (RDNA4intosh Zink/RADV)"
#define RDNA4_GL_VENDOR_NAME   "AMD / RDNA4intosh (Mesa Zink)"
#define RDNA4_GL_VRAM_MB       16384u
#define RDNA4_GL_RENDERER_ID   0x00021C00

typedef struct rdna4_gl_context rdna4_gl_context_t;

typedef struct rdna4_gl_info {
    char renderer_name[256];
    char vendor_name[128];
    char gl_version[256];
    char glsl_version[128];
    char live_zink_renderer[256];
    char zink_lib_dir[512];
    char egl_lib_path[512];
    char gallium_lib_path[512];
    char vulkan_icd_path[512];
    char shader_cache_dir[512];
    char descriptor_mode[64];
    uint32_t vram_mb;
    uint32_t max_gl_major;
    uint32_t max_gl_minor;
    uint32_t width;
    uint32_t height;
    uint32_t samples;
    uint64_t draw_calls;
    uint64_t frames_presented;
    bool zink_libs_loaded;
    bool live_zink_active;
    bool glthread_enabled;
    bool async_shader_compile;
    bool iosurface_attached;
} rdna4_gl_info_t;

/*
 * Configure Zink + RADV environment variables (mesa_glthread=true,
 * ZINK_DESCRIPTORS=auto, MESA_SHADER_CACHE_DIR, VK_ICD_FILENAMES, etc.).
 * Safe to call multiple times; preserves explicit user overrides unless
 * non-NULL override parameters are provided.
 */
int rdna4_gl_configure_env(const char *zink_dir_override,
                           const char *icd_override);

/*
 * Create an offscreen OpenGL 4.6 context backed by Mesa Zink -> Vulkan RADV
 * with an IOSurface zero-copy presentation surface.
 */
rdna4_gl_context_t *rdna4_gl_create_offscreen_context(uint32_t width,
                                                      uint32_t height,
                                                      uint32_t samples);

/* Bind context on the calling thread. Returns 0 on success, < 0 on error. */
int rdna4_gl_make_current(rdna4_gl_context_t *ctx);

/* Query diagnostic & runtime state. ctx may be NULL for global backend info. */
int rdna4_gl_get_info(rdna4_gl_context_t *ctx, rdna4_gl_info_t *out_info);

/* Resolve an OpenGL 4.6 / extension function pointer from Mesa Zink glapi. */
void *rdna4_gl_get_proc_address(const char *name);

/* Flush and present the context's backbuffer via IOSurface / CAMetalLayer. */
int rdna4_gl_flush_present(rdna4_gl_context_t *ctx);

/* Attach an IOSurfaceRef (bridged as void*) for zero-copy presentation. */
int rdna4_gl_attach_iosurface(rdna4_gl_context_t *ctx, void *iosurface_ref);

/* Attach a CAMetalLayer (bridged as void*) for direct display scanout. */
int rdna4_gl_attach_metal_layer(rdna4_gl_context_t *ctx, void *metal_layer);

/* Destroy an offscreen context and release its EGL/IOSurface resources. */
void rdna4_gl_destroy_context(rdna4_gl_context_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_GL_H */
