/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef RDNA4_GL_INTERNAL_H
#define RDNA4_GL_INTERNAL_H

#include "rdna4_gl.h"

#include <atomic>
#include <mutex>
#include <stdint.h>

/* Minimal EGL ABI types so we have zero compile-time dependency on Mesa headers. */
typedef int32_t      RDNA4_EGLint;
typedef unsigned int RDNA4_EGLBoolean;
typedef unsigned int RDNA4_EGLenum;
typedef void        *RDNA4_EGLDisplay;
typedef void        *RDNA4_EGLConfig;
typedef void        *RDNA4_EGLSurface;
typedef void        *RDNA4_EGLContext;
typedef void        *RDNA4_EGLNativeDisplayType;
typedef intptr_t     RDNA4_EGLAttrib;

#define RDNA4_EGL_FALSE                         0
#define RDNA4_EGL_TRUE                          1
#define RDNA4_EGL_DEFAULT_DISPLAY               ((RDNA4_EGLNativeDisplayType)0)
#define RDNA4_EGL_NO_DISPLAY                    ((RDNA4_EGLDisplay)0)
#define RDNA4_EGL_NO_SURFACE                    ((RDNA4_EGLSurface)0)
#define RDNA4_EGL_NO_CONTEXT                    ((RDNA4_EGLContext)0)
#define RDNA4_EGL_NONE                          0x3038
#define RDNA4_EGL_RED_SIZE                      0x3024
#define RDNA4_EGL_GREEN_SIZE                    0x3023
#define RDNA4_EGL_BLUE_SIZE                     0x3022
#define RDNA4_EGL_ALPHA_SIZE                    0x3021
#define RDNA4_EGL_DEPTH_SIZE                    0x3025
#define RDNA4_EGL_STENCIL_SIZE                  0x3026
#define RDNA4_EGL_SAMPLE_BUFFERS                0x3032
#define RDNA4_EGL_SAMPLES                       0x3031
#define RDNA4_EGL_SURFACE_TYPE                  0x3033
#define RDNA4_EGL_PBUFFER_BIT                   0x0001
#define RDNA4_EGL_RENDERABLE_TYPE               0x3040
#define RDNA4_EGL_OPENGL_BIT                    0x0008
#define RDNA4_EGL_OPENGL_API                    0x30A2
#define RDNA4_EGL_WIDTH                         0x3057
#define RDNA4_EGL_HEIGHT                        0x3056
#define RDNA4_EGL_CONTEXT_MAJOR_VERSION         0x3098
#define RDNA4_EGL_CONTEXT_MINOR_VERSION         0x30FB
#define RDNA4_EGL_CONTEXT_OPENGL_PROFILE_MASK   0x30FD
#define RDNA4_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001
#define RDNA4_EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT 0x00000002
#define RDNA4_EGL_PLATFORM_SURFACELESS_MESA     0x31DD
#define RDNA4_EGL_VENDOR                        0x3053
#define RDNA4_EGL_VERSION                       0x3054
#define RDNA4_EGL_DRAW                          0x3059
#define RDNA4_EGL_READ                          0x305A

typedef RDNA4_EGLDisplay (*pfn_eglGetPlatformDisplay)(RDNA4_EGLenum, void *, const RDNA4_EGLAttrib *);
typedef RDNA4_EGLDisplay (*pfn_eglGetDisplay)(RDNA4_EGLNativeDisplayType);
typedef RDNA4_EGLBoolean (*pfn_eglInitialize)(RDNA4_EGLDisplay, RDNA4_EGLint *, RDNA4_EGLint *);
typedef RDNA4_EGLBoolean (*pfn_eglTerminate)(RDNA4_EGLDisplay);
typedef RDNA4_EGLBoolean (*pfn_eglBindAPI)(RDNA4_EGLenum);
typedef RDNA4_EGLBoolean (*pfn_eglChooseConfig)(RDNA4_EGLDisplay, const RDNA4_EGLint *, RDNA4_EGLConfig *, RDNA4_EGLint, RDNA4_EGLint *);
typedef RDNA4_EGLSurface (*pfn_eglCreatePbufferSurface)(RDNA4_EGLDisplay, RDNA4_EGLConfig, const RDNA4_EGLint *);
typedef RDNA4_EGLContext (*pfn_eglCreateContext)(RDNA4_EGLDisplay, RDNA4_EGLConfig, RDNA4_EGLContext, const RDNA4_EGLint *);
typedef RDNA4_EGLBoolean (*pfn_eglMakeCurrent)(RDNA4_EGLDisplay, RDNA4_EGLSurface, RDNA4_EGLSurface, RDNA4_EGLContext);
typedef RDNA4_EGLBoolean (*pfn_eglSwapBuffers)(RDNA4_EGLDisplay, RDNA4_EGLSurface);
typedef RDNA4_EGLBoolean (*pfn_eglDestroySurface)(RDNA4_EGLDisplay, RDNA4_EGLSurface);
typedef RDNA4_EGLBoolean (*pfn_eglDestroyContext)(RDNA4_EGLDisplay, RDNA4_EGLContext);
typedef void            *(*pfn_eglGetProcAddress)(const char *);
typedef const char      *(*pfn_eglQueryString)(RDNA4_EGLDisplay, RDNA4_EGLint);
typedef RDNA4_EGLint     (*pfn_eglGetError)(void);
typedef RDNA4_EGLDisplay (*pfn_eglGetCurrentDisplay)(void);
typedef RDNA4_EGLSurface (*pfn_eglGetCurrentSurface)(RDNA4_EGLint);
typedef RDNA4_EGLContext (*pfn_eglGetCurrentContext)(void);

struct rdna4_egl_vtbl {
    void *gallium_dl;
    void *egl_dl;
    pfn_eglGetPlatformDisplay eglGetPlatformDisplay;
    pfn_eglGetDisplay         eglGetDisplay;
    pfn_eglInitialize         eglInitialize;
    pfn_eglTerminate          eglTerminate;
    pfn_eglBindAPI            eglBindAPI;
    pfn_eglChooseConfig       eglChooseConfig;
    pfn_eglCreatePbufferSurface eglCreatePbufferSurface;
    pfn_eglCreateContext      eglCreateContext;
    pfn_eglMakeCurrent        eglMakeCurrent;
    pfn_eglSwapBuffers        eglSwapBuffers;
    pfn_eglDestroySurface     eglDestroySurface;
    pfn_eglDestroyContext     eglDestroyContext;
    pfn_eglGetProcAddress     eglGetProcAddress;
    pfn_eglQueryString        eglQueryString;
    pfn_eglGetError           eglGetError;
    pfn_eglGetCurrentDisplay  eglGetCurrentDisplay;
    pfn_eglGetCurrentSurface  eglGetCurrentSurface;
    pfn_eglGetCurrentContext  eglGetCurrentContext;
    bool loaded;
};

struct rdna4_gl_present_state;

struct rdna4_gl_context {
    uint32_t magic;
    std::atomic<uint32_t> refcount;
    uint32_t width;
    uint32_t height;
    uint32_t samples;
    uint32_t color_bits;
    uint32_t depth_bits;
    uint32_t stencil_bits;

    RDNA4_EGLDisplay egl_dpy;
    RDNA4_EGLConfig  egl_config;
    RDNA4_EGLSurface egl_surf;
    RDNA4_EGLContext egl_ctx;
    bool live_zink_active;
    bool core_profile;

    uint32_t gl_major;
    uint32_t gl_minor;
    char live_renderer[256];
    char live_version[256];
    char live_glsl_version[128];

    std::atomic<uint64_t> draw_calls;
    std::atomic<uint64_t> frames_presented;
    uint32_t last_gl_error;

    /* Cross-thread binding & deferred resize tracking */
    std::atomic<uint64_t> bound_tid;
    std::atomic<uint64_t> pending_size; /* (uint64_t(w) << 32) | h, 0 = none */

    /* CGL interposer state */
    std::recursive_mutex cgl_lock;
    void *cgl_pixel_format;
    void (*cgl_pixfmt_release)(void *);
    int32_t virtual_screen;
    std::atomic<int32_t> swap_interval;
    int32_t surface_opacity;
    int32_t surface_order;
    int32_t backing_size[2];
    int32_t swap_rect[4];

    /* GL-thread shadow state for zero-stall present_flush (avoids 6x glGetIntegerv) */
    uint32_t shadow_pack_pbo;
    uint32_t shadow_read_fbo;
    uint32_t shadow_draw_fbo;
    int32_t  shadow_pack_row_length;
    int32_t  shadow_pack_skip_rows;
    int32_t  shadow_pack_skip_pixels;
    int32_t  shadow_pack_alignment;
    bool     shadow_scissor_enabled;
    bool     shadow_pack_dirty;

    rdna4_gl_present_state *present;
};

#define RDNA4_GL_CTX_MAGIC 0x52444E34u /* 'RDN4' */

#ifdef __cplusplus
extern thread_local rdna4_gl_context_t *g_rdna4_tls_ctx;
static inline rdna4_gl_context_t *rdna4_gl_fast_thread_context(void) {
    return g_rdna4_tls_ctx;
}
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Internal helpers implemented in rdna4_gl_zink_ctx.cpp */
const struct rdna4_egl_vtbl *rdna4_gl_ensure_zink_loaded(void);
void *rdna4_gl_get_raw_proc_address(const char *name);
void *rdna4_gl_lookup_state_wrapper(const char *name);
void rdna4_gl_get_global_paths(rdna4_gl_info_t *info);
rdna4_gl_context_t *rdna4_gl_get_thread_context(void);
void rdna4_gl_set_thread_context(rdna4_gl_context_t *ctx);
rdna4_gl_context_t *rdna4_gl_create_offscreen_context_ex(uint32_t width,
                                                         uint32_t height,
                                                         uint32_t samples,
                                                         uint32_t depth_bits,
                                                         uint32_t stencil_bits,
                                                         bool core_profile,
                                                         rdna4_gl_context_t *share_ctx);
rdna4_gl_context_t *rdna4_gl_create_offscreen_context_shared(uint32_t width,
                                                             uint32_t height,
                                                             uint32_t samples,
                                                             rdna4_gl_context_t *share_ctx);
int rdna4_gl_resize_surface(rdna4_gl_context_t *ctx, uint32_t width, uint32_t height);
void rdna4_gl_apply_pending_resize(rdna4_gl_context_t *ctx);

/* Internal presentation bridge implemented in rdna4_gl_present.mm */
struct rdna4_gl_present_state *rdna4_gl_present_create(uint32_t width, uint32_t height);
void rdna4_gl_present_drain(struct rdna4_gl_present_state *state);
void rdna4_gl_present_destroy(struct rdna4_gl_present_state *state);
int  rdna4_gl_present_resize(struct rdna4_gl_present_state *state, uint32_t width, uint32_t height);
int  rdna4_gl_present_attach_iosurface(struct rdna4_gl_present_state *state, void *iosurface_ref);
int  rdna4_gl_present_attach_metal_layer(struct rdna4_gl_present_state *state, void *metal_layer);
void rdna4_gl_present_clear_drawable(struct rdna4_gl_present_state *state);
bool rdna4_gl_present_has_iosurface(const struct rdna4_gl_present_state *state);
int  rdna4_gl_present_flush(rdna4_gl_context_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_GL_INTERNAL_H */
