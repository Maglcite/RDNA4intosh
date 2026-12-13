/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Mesa Zink -> Vulkan RADV/ACO OpenGL 4.6 context & runtime manager.
 */

#include "rdna4_gl_internal.h"

#include <dlfcn.h>
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <mutex>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

thread_local rdna4_gl_context_t *g_rdna4_tls_ctx = nullptr;

namespace {

std::mutex g_zink_mutex;
rdna4_egl_vtbl g_egl = {};
std::atomic<bool> g_egl_loaded{false};
std::mutex g_proc_cache_mutex;
std::unordered_map<std::string, void *> g_proc_cache;
RDNA4_EGLDisplay g_egl_dpy = RDNA4_EGL_NO_DISPLAY;
uint32_t g_egl_dpy_refs = 0;
bool g_env_configured = false;

char g_zink_lib_dir[512] = "";
char g_egl_lib_path[512] = "";
char g_gallium_lib_path[512] = "";
char g_vulkan_icd_path[512] = "";
char g_shader_cache_dir[512] = "";
char g_descriptor_mode[64] = "auto";
bool g_glthread_enabled = true;

uint64_t current_tid_u64() {
    uint64_t tid = 0;
    (void)pthread_threadid_np(nullptr, &tid);
    return tid ? tid : 1u;
}

bool file_exists(const char *path) {
    if (!path || !path[0]) {
        return false;
    }
    struct stat st;
    return stat(path, &st) == 0;
}

void mkdir_p(const char *dir) {
    if (!dir || !dir[0]) {
        return;
    }
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    size_t len = strlen(tmp);
    if (len == 0) {
        return;
    }
    if (tmp[len - 1] == '/') {
        tmp[len - 1] = '\0';
    }
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0755);
}

void get_self_dir(char *out_dir, size_t out_len) {
    out_dir[0] = '\0';
    Dl_info dli;
    if (dladdr((const void *)&rdna4_gl_configure_env, &dli) != 0 && dli.dli_fname) {
        char copy[PATH_MAX];
        snprintf(copy, sizeof(copy), "%s", dli.dli_fname);
        char *dir = dirname(copy);
        if (dir) {
            snprintf(out_dir, out_len, "%s", dir);
        }
    }
}

void set_env_default(const char *key, const char *val, bool overwrite) {
    if (!key || !val) {
        return;
    }
    if (overwrite || getenv(key) == nullptr || getenv(key)[0] == '\0') {
        setenv(key, val, 1);
    }
}

bool probe_zink_dir(const char *candidate, char *out_egl, size_t egl_len,
                    char *out_gal, size_t gal_len) {
    if (!candidate || !candidate[0]) {
        return false;
    }
    char egl_try[512];
    char gal_try[512];
    snprintf(egl_try, sizeof(egl_try), "%s/libEGL.1.dylib", candidate);
    if (!file_exists(egl_try)) {
        snprintf(egl_try, sizeof(egl_try), "%s/libEGL.dylib", candidate);
    }
    snprintf(gal_try, sizeof(gal_try), "%s/libgallium_dri.dylib", candidate);
    if (!file_exists(gal_try)) {
        snprintf(gal_try, sizeof(gal_try), "%s/libgallium-27.0.0-devel.dylib", candidate);
    }
    if (file_exists(egl_try) && file_exists(gal_try)) {
        snprintf(out_egl, egl_len, "%s", egl_try);
        snprintf(out_gal, gal_len, "%s", gal_try);
        return true;
    }
    return false;
}

void discover_zink_libs_locked(const char *zink_dir_override) {
    char self_dir[PATH_MAX];
    get_self_dir(self_dir, sizeof(self_dir));

    char cand_self_zink_lib[PATH_MAX] = "";
    char cand_self_zink[PATH_MAX] = "";
    char cand_parent_zink_lib[PATH_MAX] = "";
    if (self_dir[0]) {
        snprintf(cand_self_zink_lib, sizeof(cand_self_zink_lib), "%s/zink/lib", self_dir);
        snprintf(cand_self_zink, sizeof(cand_self_zink), "%s/zink", self_dir);
        snprintf(cand_parent_zink_lib, sizeof(cand_parent_zink_lib), "%s/../zink/lib", self_dir);
    }

    const char *env_zink = getenv("RDNA4_ZINK_DIR");
    char env_zink_lib[PATH_MAX] = "";
    if (env_zink && env_zink[0]) {
        snprintf(env_zink_lib, sizeof(env_zink_lib), "%s/lib", env_zink);
    }

    char override_lib[PATH_MAX] = "";
    if (zink_dir_override && zink_dir_override[0]) {
        snprintf(override_lib, sizeof(override_lib), "%s/lib", zink_dir_override);
    }

    const char *candidates[] = {
        zink_dir_override,
        override_lib[0] ? override_lib : nullptr,
        env_zink,
        env_zink_lib[0] ? env_zink_lib : nullptr,
        cand_self_zink_lib[0] ? cand_self_zink_lib : nullptr,
        cand_parent_zink_lib[0] ? cand_parent_zink_lib : nullptr,
        cand_self_zink[0] ? cand_self_zink : nullptr,
        "/Library/Application Support/RDNA4intosh/zink/lib",
        "/Library/Application Support/RDNA4intosh/lib/zink/lib",
    };

    for (const char *cand : candidates) {
        if (probe_zink_dir(cand, g_egl_lib_path, sizeof(g_egl_lib_path),
                           g_gallium_lib_path, sizeof(g_gallium_lib_path))) {
            snprintf(g_zink_lib_dir, sizeof(g_zink_lib_dir), "%s", cand);
            return;
        }
    }
}

void discover_icd_locked(const char *icd_override) {
    if (icd_override && icd_override[0]) {
        snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", icd_override);
        return;
    }
    const char *env_drv = getenv("VK_DRIVER_FILES");
    if (env_drv && env_drv[0]) {
        snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", env_drv);
        return;
    }
    const char *env_icd = getenv("VK_ICD_FILENAMES");
    if (env_icd && env_icd[0]) {
        snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", env_icd);
        return;
    }
    const char *rdna4_icd = getenv("RDNA4_VK_ICD");
    if (rdna4_icd && rdna4_icd[0] && file_exists(rdna4_icd)) {
        snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", rdna4_icd);
        return;
    }

    char self_dir[PATH_MAX];
    get_self_dir(self_dir, sizeof(self_dir));
    char try_path[PATH_MAX];
    if (self_dir[0]) {
        const char *rel_icds[] = {
            "%s/rdna4_icd.json",
            "%s/radv_icd.x86_64.json",
            "%s/vulkan/icd.d/rdna4_icd.json",
            "%s/../vulkan/icd.d/rdna4_icd.json",
            "%s/../share/vulkan/icd.d/rdna4_icd.json",
        };
        for (const char *fmt : rel_icds) {
            snprintf(try_path, sizeof(try_path), fmt, self_dir);
            if (file_exists(try_path)) {
                snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", try_path);
                return;
            }
        }
    }

    const char *fallback_icds[] = {
        "/Library/Application Support/RDNA4intosh/vulkan/icd.d/rdna4_icd.json",
        "/Library/Application Support/RDNA4intosh/rdna4_icd.json",
        "/Library/Application Support/RDNA4intosh/share/vulkan/icd.d/rdna4_icd.json",
    };
    for (const char *fb : fallback_icds) {
        if (file_exists(fb)) {
            snprintf(g_vulkan_icd_path, sizeof(g_vulkan_icd_path), "%s", fb);
            return;
        }
    }
}

void configure_env_locked(const char *zink_dir_override,
                          const char *icd_override) {
    discover_zink_libs_locked(zink_dir_override);
    discover_icd_locked(icd_override);

    /* Core Mesa Zink selection */
    set_env_default("MESA_LOADER_DRIVER_OVERRIDE", "zink", false);
    set_env_default("GALLIUM_DRIVER", "zink", false);

    /* High-performance OpenGL dispatch & Vulkan descriptor/pipeline settings:
     * - mesa_glthread=true: offloads GL command marshaling to worker thread
     * - ZINK_DESCRIPTORS=auto: selects descriptor buffers on RDNA 4 GFX1200
     * - RADV_PERFTEST=gpl: Graphics Pipeline Library for hitch-free async compile
     */
    set_env_default("mesa_glthread", "true", false);
    set_env_default("ZINK_DESCRIPTORS", "auto", false);
    set_env_default("RADV_PERFTEST", "gpl", false);
    set_env_default("MESA_SHADER_CACHE_DISABLE", "false", false);
    set_env_default("MESA_SHADER_CACHE_MAX_SIZE", "2G", false);

    const char *cache_env = getenv("MESA_SHADER_CACHE_DIR");
    if (cache_env && cache_env[0]) {
        snprintf(g_shader_cache_dir, sizeof(g_shader_cache_dir), "%s", cache_env);
    } else {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            snprintf(g_shader_cache_dir, sizeof(g_shader_cache_dir),
                     "%s/Library/Caches/RDNA4intosh/zink-shader-cache", home);
        } else {
            snprintf(g_shader_cache_dir, sizeof(g_shader_cache_dir),
                     "/tmp/rdna4intosh-zink-shader-cache");
        }
        setenv("MESA_SHADER_CACHE_DIR", g_shader_cache_dir, 1);
    }
    mkdir_p(g_shader_cache_dir);

    if (g_vulkan_icd_path[0]) {
        set_env_default("VK_ICD_FILENAMES", g_vulkan_icd_path, icd_override != nullptr);
        set_env_default("VK_DRIVER_FILES", g_vulkan_icd_path, icd_override != nullptr);
    }

    const char *glt = getenv("mesa_glthread");
    g_glthread_enabled = (glt && (strcmp(glt, "true") == 0 || strcmp(glt, "1") == 0));

    const char *desc = getenv("ZINK_DESCRIPTORS");
    snprintf(g_descriptor_mode, sizeof(g_descriptor_mode), "%s",
             (desc && desc[0]) ? desc : "auto");

    g_env_configured = true;
}

void load_zink_libraries_locked() {
    if (g_egl.loaded) {
        return;
    }
    if (!g_env_configured) {
        configure_env_locked(nullptr, nullptr);
    }
    if (!g_gallium_lib_path[0] || !g_egl_lib_path[0]) {
        return;
    }

    g_egl.gallium_dl = dlopen(g_gallium_lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!g_egl.gallium_dl) {
        return;
    }

    g_egl.egl_dl = dlopen(g_egl_lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!g_egl.egl_dl) {
        dlclose(g_egl.gallium_dl);
        g_egl.gallium_dl = nullptr;
        return;
    }

    g_egl.eglGetPlatformDisplay = reinterpret_cast<pfn_eglGetPlatformDisplay>(
        dlsym(g_egl.egl_dl, "eglGetPlatformDisplay"));
    g_egl.eglGetDisplay = reinterpret_cast<pfn_eglGetDisplay>(
        dlsym(g_egl.egl_dl, "eglGetDisplay"));
    g_egl.eglInitialize = reinterpret_cast<pfn_eglInitialize>(
        dlsym(g_egl.egl_dl, "eglInitialize"));
    g_egl.eglTerminate = reinterpret_cast<pfn_eglTerminate>(
        dlsym(g_egl.egl_dl, "eglTerminate"));
    g_egl.eglBindAPI = reinterpret_cast<pfn_eglBindAPI>(
        dlsym(g_egl.egl_dl, "eglBindAPI"));
    g_egl.eglChooseConfig = reinterpret_cast<pfn_eglChooseConfig>(
        dlsym(g_egl.egl_dl, "eglChooseConfig"));
    g_egl.eglCreatePbufferSurface = reinterpret_cast<pfn_eglCreatePbufferSurface>(
        dlsym(g_egl.egl_dl, "eglCreatePbufferSurface"));
    g_egl.eglCreateContext = reinterpret_cast<pfn_eglCreateContext>(
        dlsym(g_egl.egl_dl, "eglCreateContext"));
    g_egl.eglMakeCurrent = reinterpret_cast<pfn_eglMakeCurrent>(
        dlsym(g_egl.egl_dl, "eglMakeCurrent"));
    g_egl.eglSwapBuffers = reinterpret_cast<pfn_eglSwapBuffers>(
        dlsym(g_egl.egl_dl, "eglSwapBuffers"));
    g_egl.eglDestroySurface = reinterpret_cast<pfn_eglDestroySurface>(
        dlsym(g_egl.egl_dl, "eglDestroySurface"));
    g_egl.eglDestroyContext = reinterpret_cast<pfn_eglDestroyContext>(
        dlsym(g_egl.egl_dl, "eglDestroyContext"));
    g_egl.eglGetProcAddress = reinterpret_cast<pfn_eglGetProcAddress>(
        dlsym(g_egl.egl_dl, "eglGetProcAddress"));
    g_egl.eglQueryString = reinterpret_cast<pfn_eglQueryString>(
        dlsym(g_egl.egl_dl, "eglQueryString"));
    g_egl.eglGetError = reinterpret_cast<pfn_eglGetError>(
        dlsym(g_egl.egl_dl, "eglGetError"));
    g_egl.eglGetCurrentDisplay = reinterpret_cast<pfn_eglGetCurrentDisplay>(
        dlsym(g_egl.egl_dl, "eglGetCurrentDisplay"));
    g_egl.eglGetCurrentSurface = reinterpret_cast<pfn_eglGetCurrentSurface>(
        dlsym(g_egl.egl_dl, "eglGetCurrentSurface"));
    g_egl.eglGetCurrentContext = reinterpret_cast<pfn_eglGetCurrentContext>(
        dlsym(g_egl.egl_dl, "eglGetCurrentContext"));

    if (g_egl.eglInitialize && g_egl.eglBindAPI && g_egl.eglChooseConfig &&
        g_egl.eglCreateContext && g_egl.eglMakeCurrent && g_egl.eglGetProcAddress) {
        g_egl.loaded = true;
        g_egl_loaded.store(true, std::memory_order_release);
    } else {
        /* Avoid leaking dlopen handles on partial EGL load failure */
        if (g_egl.egl_dl) {
            dlclose(g_egl.egl_dl);
        }
        if (g_egl.gallium_dl) {
            dlclose(g_egl.gallium_dl);
        }
        memset(&g_egl, 0, sizeof(g_egl));
    }
}

/* Configure Zink/RADV environment before application threads spawn (avoids POSIX setenv UB). */
__attribute__((constructor))
static void rdna4_gl_early_env_init(void) {
    std::lock_guard<std::mutex> lock(g_zink_mutex);
    if (!g_env_configured) {
        configure_env_locked(nullptr, nullptr);
    }
}

RDNA4_EGLDisplay acquire_shared_egl_display_locked(const rdna4_egl_vtbl *egl) {
    if (g_egl_dpy != RDNA4_EGL_NO_DISPLAY) {
        g_egl_dpy_refs++;
        return g_egl_dpy;
    }

    RDNA4_EGLDisplay dpy = RDNA4_EGL_NO_DISPLAY;
    if (egl->eglGetPlatformDisplay) {
        dpy = egl->eglGetPlatformDisplay(RDNA4_EGL_PLATFORM_SURFACELESS_MESA,
                                         RDNA4_EGL_DEFAULT_DISPLAY, nullptr);
    }
    if (dpy == RDNA4_EGL_NO_DISPLAY && egl->eglGetDisplay) {
        dpy = egl->eglGetDisplay(RDNA4_EGL_DEFAULT_DISPLAY);
    }
    if (dpy == RDNA4_EGL_NO_DISPLAY) {
        return RDNA4_EGL_NO_DISPLAY;
    }

    RDNA4_EGLint major = 0, minor = 0;
    if (!egl->eglInitialize(dpy, &major, &minor)) {
        return RDNA4_EGL_NO_DISPLAY;
    }

    g_egl_dpy = dpy;
    g_egl_dpy_refs = 1;
    return g_egl_dpy;
}

void release_shared_egl_display_locked(const rdna4_egl_vtbl *egl) {
    if (g_egl_dpy_refs == 0) {
        return;
    }
    g_egl_dpy_refs--;
    if (g_egl_dpy_refs == 0 && g_egl_dpy != RDNA4_EGL_NO_DISPLAY) {
        if (egl && egl->eglTerminate) {
            egl->eglTerminate(g_egl_dpy);
        }
        g_egl_dpy = RDNA4_EGL_NO_DISPLAY;
    }
}

typedef const unsigned char *(*pfn_glGetString)(unsigned int);
constexpr unsigned int kGL_RENDERER                 = 0x1F01;
constexpr unsigned int kGL_VERSION                  = 0x1F02;
constexpr unsigned int kGL_SHADING_LANGUAGE_VERSION = 0x8B8C;

void try_init_live_zink(rdna4_gl_context_t *ctx,
                        const rdna4_egl_vtbl *egl,
                        rdna4_gl_context_t *share_ctx) {
    if (!ctx || !egl || !egl->loaded) {
        return;
    }

    RDNA4_EGLDisplay dpy = RDNA4_EGL_NO_DISPLAY;
    {
        std::lock_guard<std::mutex> lock(g_zink_mutex);
        dpy = acquire_shared_egl_display_locked(egl);
    }
    if (dpy == RDNA4_EGL_NO_DISPLAY) {
        return;
    }

    auto release_dpy = [&]() {
        std::lock_guard<std::mutex> lock(g_zink_mutex);
        release_shared_egl_display_locked(egl);
    };

    if (!egl->eglBindAPI(RDNA4_EGL_OPENGL_API)) {
        release_dpy();
        return;
    }

    const RDNA4_EGLint want_depth = (ctx->depth_bits > 0) ? static_cast<RDNA4_EGLint>(ctx->depth_bits) : 24;
    const RDNA4_EGLint want_stencil = static_cast<RDNA4_EGLint>(ctx->stencil_bits);
    RDNA4_EGLint cfg_attribs[] = {
        RDNA4_EGL_SURFACE_TYPE, RDNA4_EGL_PBUFFER_BIT,
        RDNA4_EGL_RENDERABLE_TYPE, RDNA4_EGL_OPENGL_BIT,
        RDNA4_EGL_RED_SIZE, 8,
        RDNA4_EGL_GREEN_SIZE, 8,
        RDNA4_EGL_BLUE_SIZE, 8,
        RDNA4_EGL_ALPHA_SIZE, 8,
        RDNA4_EGL_DEPTH_SIZE, want_depth,
        RDNA4_EGL_STENCIL_SIZE, want_stencil,
        RDNA4_EGL_SAMPLE_BUFFERS, (ctx->samples > 1) ? 1 : 0,
        RDNA4_EGL_SAMPLES, (ctx->samples > 1) ? static_cast<RDNA4_EGLint>(ctx->samples) : 0,
        RDNA4_EGL_NONE
    };

    RDNA4_EGLConfig config = nullptr;
    RDNA4_EGLint num_configs = 0;
    if (!egl->eglChooseConfig(dpy, cfg_attribs, &config, 1, &num_configs) || num_configs == 0) {
        /* Fallback 1: drop pbuffer MSAA while preserving depth + stencil */
        RDNA4_EGLint fallback_ds[] = {
            RDNA4_EGL_SURFACE_TYPE, RDNA4_EGL_PBUFFER_BIT,
            RDNA4_EGL_RENDERABLE_TYPE, RDNA4_EGL_OPENGL_BIT,
            RDNA4_EGL_RED_SIZE, 8,
            RDNA4_EGL_GREEN_SIZE, 8,
            RDNA4_EGL_BLUE_SIZE, 8,
            RDNA4_EGL_ALPHA_SIZE, 8,
            RDNA4_EGL_DEPTH_SIZE, want_depth,
            RDNA4_EGL_STENCIL_SIZE, want_stencil,
            RDNA4_EGL_NONE
        };
        if (!egl->eglChooseConfig(dpy, fallback_ds, &config, 1, &num_configs) || num_configs == 0) {
            /* Fallback 2: preserve depth 24 without stencil */
            RDNA4_EGLint fallback_d[] = {
                RDNA4_EGL_SURFACE_TYPE, RDNA4_EGL_PBUFFER_BIT,
                RDNA4_EGL_RENDERABLE_TYPE, RDNA4_EGL_OPENGL_BIT,
                RDNA4_EGL_RED_SIZE, 8,
                RDNA4_EGL_GREEN_SIZE, 8,
                RDNA4_EGL_BLUE_SIZE, 8,
                RDNA4_EGL_ALPHA_SIZE, 8,
                RDNA4_EGL_DEPTH_SIZE, 24,
                RDNA4_EGL_NONE
            };
            if (!egl->eglChooseConfig(dpy, fallback_d, &config, 1, &num_configs) || num_configs == 0) {
                /* Fallback 3: minimal RGBA8 pbuffer */
                RDNA4_EGLint fallback_color[] = {
                    RDNA4_EGL_SURFACE_TYPE, RDNA4_EGL_PBUFFER_BIT,
                    RDNA4_EGL_RENDERABLE_TYPE, RDNA4_EGL_OPENGL_BIT,
                    RDNA4_EGL_RED_SIZE, 8,
                    RDNA4_EGL_GREEN_SIZE, 8,
                    RDNA4_EGL_BLUE_SIZE, 8,
                    RDNA4_EGL_ALPHA_SIZE, 8,
                    RDNA4_EGL_NONE
                };
                if (!egl->eglChooseConfig(dpy, fallback_color, &config, 1, &num_configs) || num_configs == 0) {
                    release_dpy();
                    return;
                }
            }
        }
    }

    RDNA4_EGLint pb_attribs[] = {
        RDNA4_EGL_WIDTH, static_cast<RDNA4_EGLint>(ctx->width > 0 ? ctx->width : 64),
        RDNA4_EGL_HEIGHT, static_cast<RDNA4_EGLint>(ctx->height > 0 ? ctx->height : 64),
        RDNA4_EGL_NONE
    };
    RDNA4_EGLSurface surf = egl->eglCreatePbufferSurface(dpy, config, pb_attribs);
    if (surf == RDNA4_EGL_NO_SURFACE) {
        release_dpy();
        return;
    }

    const RDNA4_EGLint prof_mask = ctx->core_profile
        ? RDNA4_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT
        : RDNA4_EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT;

    /* Request OpenGL 4.6 (requested profile) first, falling back to 4.1, then default */
    const RDNA4_EGLint ctx_46[] = {
        RDNA4_EGL_CONTEXT_MAJOR_VERSION, 4,
        RDNA4_EGL_CONTEXT_MINOR_VERSION, 6,
        RDNA4_EGL_CONTEXT_OPENGL_PROFILE_MASK, prof_mask,
        RDNA4_EGL_NONE
    };
    const RDNA4_EGLint ctx_41[] = {
        RDNA4_EGL_CONTEXT_MAJOR_VERSION, 4,
        RDNA4_EGL_CONTEXT_MINOR_VERSION, 1,
        RDNA4_EGL_CONTEXT_OPENGL_PROFILE_MASK, prof_mask,
        RDNA4_EGL_NONE
    };
    const RDNA4_EGLint ctx_any[] = { RDNA4_EGL_NONE };

    RDNA4_EGLContext share_egl = RDNA4_EGL_NO_CONTEXT;
    if (share_ctx && share_ctx->magic == RDNA4_GL_CTX_MAGIC &&
        share_ctx->live_zink_active && share_ctx->egl_dpy == dpy) {
        share_egl = share_ctx->egl_ctx;
    }

    RDNA4_EGLContext egl_ctx = egl->eglCreateContext(dpy, config, share_egl, ctx_46);
    if (egl_ctx == RDNA4_EGL_NO_CONTEXT) {
        egl_ctx = egl->eglCreateContext(dpy, config, share_egl, ctx_41);
    }
    if (egl_ctx == RDNA4_EGL_NO_CONTEXT) {
        egl_ctx = egl->eglCreateContext(dpy, config, share_egl, ctx_any);
    }
    if (egl_ctx == RDNA4_EGL_NO_CONTEXT && share_egl != RDNA4_EGL_NO_CONTEXT) {
        /* Retry unshared if share group config mismatch occurred */
        egl_ctx = egl->eglCreateContext(dpy, config, RDNA4_EGL_NO_CONTEXT, ctx_46);
        if (egl_ctx == RDNA4_EGL_NO_CONTEXT) {
            egl_ctx = egl->eglCreateContext(dpy, config, RDNA4_EGL_NO_CONTEXT, ctx_41);
        }
        if (egl_ctx == RDNA4_EGL_NO_CONTEXT) {
            egl_ctx = egl->eglCreateContext(dpy, config, RDNA4_EGL_NO_CONTEXT, ctx_any);
        }
    }
    if (egl_ctx == RDNA4_EGL_NO_CONTEXT) {
        egl->eglDestroySurface(dpy, surf);
        release_dpy();
        return;
    }

    /* Save thread's current EGL binding so probing never clobbers or leaks a bound context */
    RDNA4_EGLDisplay prev_dpy = egl->eglGetCurrentDisplay ? egl->eglGetCurrentDisplay() : RDNA4_EGL_NO_DISPLAY;
    RDNA4_EGLSurface prev_draw = egl->eglGetCurrentSurface ? egl->eglGetCurrentSurface(RDNA4_EGL_DRAW) : RDNA4_EGL_NO_SURFACE;
    RDNA4_EGLSurface prev_read = egl->eglGetCurrentSurface ? egl->eglGetCurrentSurface(RDNA4_EGL_READ) : RDNA4_EGL_NO_SURFACE;
    RDNA4_EGLContext prev_ctx = egl->eglGetCurrentContext ? egl->eglGetCurrentContext() : RDNA4_EGL_NO_CONTEXT;

    if (!egl->eglMakeCurrent(dpy, surf, surf, egl_ctx)) {
        if (prev_ctx != RDNA4_EGL_NO_CONTEXT && prev_dpy != RDNA4_EGL_NO_DISPLAY) {
            egl->eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx);
        }
        egl->eglDestroyContext(dpy, egl_ctx);
        egl->eglDestroySurface(dpy, surf);
        release_dpy();
        return;
    }

    ctx->egl_dpy = dpy;
    ctx->egl_config = config;
    ctx->egl_surf = surf;
    ctx->egl_ctx = egl_ctx;
    ctx->live_zink_active = true;

    auto gl_get_string = reinterpret_cast<pfn_glGetString>(egl->eglGetProcAddress("glGetString"));
    if (gl_get_string) {
        const char *r = reinterpret_cast<const char *>(gl_get_string(kGL_RENDERER));
        const char *v = reinterpret_cast<const char *>(gl_get_string(kGL_VERSION));
        const char *s = reinterpret_cast<const char *>(gl_get_string(kGL_SHADING_LANGUAGE_VERSION));
        if (r) {
            snprintf(ctx->live_renderer, sizeof(ctx->live_renderer), "%s", r);
        }
        if (v) {
            snprintf(ctx->live_version, sizeof(ctx->live_version), "%s", v);
            unsigned int maj = 4, min = 6;
            if (sscanf(v, "%u.%u", &maj, &min) == 2) {
                ctx->gl_major = maj;
                ctx->gl_minor = min;
            }
        }
        if (s) {
            snprintf(ctx->live_glsl_version, sizeof(ctx->live_glsl_version), "%s", s);
        }
    }

    /* Restore previous EGL binding (or unbind so another thread may make ctx current) */
    if (prev_ctx != RDNA4_EGL_NO_CONTEXT && prev_dpy != RDNA4_EGL_NO_DISPLAY) {
        egl->eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx);
    } else {
        egl->eglMakeCurrent(dpy, RDNA4_EGL_NO_SURFACE, RDNA4_EGL_NO_SURFACE, RDNA4_EGL_NO_CONTEXT);
    }
}

} /* anonymous namespace */

extern "C" {

int rdna4_gl_configure_env(const char *zink_dir_override,
                           const char *icd_override) {
    std::lock_guard<std::mutex> lock(g_zink_mutex);
    configure_env_locked(zink_dir_override, icd_override);
    return g_zink_lib_dir[0] ? 0 : -ENOENT;
}

const struct rdna4_egl_vtbl *rdna4_gl_ensure_zink_loaded(void) {
    if (g_egl_loaded.load(std::memory_order_acquire)) {
        return &g_egl;
    }
    std::lock_guard<std::mutex> lock(g_zink_mutex);
    if (!g_egl.loaded) {
        load_zink_libraries_locked();
    }
    return &g_egl;
}

void rdna4_gl_get_global_paths(rdna4_gl_info_t *info) {
    if (!info) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_zink_mutex);
    if (!g_env_configured) {
        configure_env_locked(nullptr, nullptr);
    }
    snprintf(info->zink_lib_dir, sizeof(info->zink_lib_dir), "%s", g_zink_lib_dir);
    snprintf(info->egl_lib_path, sizeof(info->egl_lib_path), "%s", g_egl_lib_path);
    snprintf(info->gallium_lib_path, sizeof(info->gallium_lib_path), "%s", g_gallium_lib_path);
    snprintf(info->vulkan_icd_path, sizeof(info->vulkan_icd_path), "%s", g_vulkan_icd_path);
    snprintf(info->shader_cache_dir, sizeof(info->shader_cache_dir), "%s", g_shader_cache_dir);
    snprintf(info->descriptor_mode, sizeof(info->descriptor_mode), "%s", g_descriptor_mode);
    info->zink_libs_loaded = g_egl.loaded;
    info->glthread_enabled = g_glthread_enabled;
    info->async_shader_compile = true;
}

rdna4_gl_context_t *rdna4_gl_get_thread_context(void) {
    return g_rdna4_tls_ctx;
}

void rdna4_gl_set_thread_context(rdna4_gl_context_t *ctx) {
    g_rdna4_tls_ctx = ctx;
}

void *rdna4_gl_get_raw_proc_address(const char *name) {
    if (!name || !name[0]) {
        return nullptr;
    }
    const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
    if (!egl || !egl->loaded) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(g_proc_cache_mutex);
        auto it = g_proc_cache.find(name);
        if (it != g_proc_cache.end()) {
            return it->second;
        }
    }

    void *fn = nullptr;
    if (egl->eglGetProcAddress) {
        fn = egl->eglGetProcAddress(name);
    }
    if (!fn && egl->gallium_dl) {
        fn = dlsym(egl->gallium_dl, name);
    }

    {
        std::lock_guard<std::mutex> lock(g_proc_cache_mutex);
        g_proc_cache.emplace(name, fn);
    }
    return fn;
}

void *rdna4_gl_get_proc_address(const char *name) {
    if (!name || !name[0]) {
        return nullptr;
    }
    void *raw = rdna4_gl_get_raw_proc_address(name);
    if (!raw) {
        return nullptr;
    }
    void *wrap = rdna4_gl_lookup_state_wrapper(name);
    return wrap ? wrap : raw;
}

rdna4_gl_context_t *rdna4_gl_create_offscreen_context_ex(uint32_t width,
                                                         uint32_t height,
                                                         uint32_t samples,
                                                         uint32_t depth_bits,
                                                         uint32_t stencil_bits,
                                                         bool core_profile,
                                                         rdna4_gl_context_t *share_ctx) {
    const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();

    rdna4_gl_context_t *ctx = new rdna4_gl_context_t();
    ctx->magic = RDNA4_GL_CTX_MAGIC;
    ctx->refcount.store(1, std::memory_order_relaxed);
    ctx->width = (width > 0 && width <= 16384) ? width : 1280;
    ctx->height = (height > 0 && height <= 16384) ? height : 720;
    ctx->samples = (samples > 0) ? samples : 1;
    ctx->color_bits = 32;
    ctx->depth_bits = (depth_bits > 0) ? depth_bits : 24;
    ctx->stencil_bits = stencil_bits;
    ctx->egl_dpy = RDNA4_EGL_NO_DISPLAY;
    ctx->egl_config = nullptr;
    ctx->egl_surf = RDNA4_EGL_NO_SURFACE;
    ctx->egl_ctx = RDNA4_EGL_NO_CONTEXT;
    ctx->live_zink_active = false;
    ctx->core_profile = core_profile;
    ctx->gl_major = 4;
    ctx->gl_minor = 6;
    snprintf(ctx->live_renderer, sizeof(ctx->live_renderer), "%s", RDNA4_GL_RENDERER_NAME);
    snprintf(ctx->live_version, sizeof(ctx->live_version),
             "4.6 (%s Profile) Mesa 27.0.0-devel (Zink/RADV GFX1200)",
             core_profile ? "Core" : "Compatibility");
    snprintf(ctx->live_glsl_version, sizeof(ctx->live_glsl_version), "4.60");
    ctx->draw_calls.store(0, std::memory_order_relaxed);
    ctx->frames_presented.store(0, std::memory_order_relaxed);
    ctx->last_gl_error = 0;
    ctx->bound_tid.store(0, std::memory_order_relaxed);
    ctx->pending_size.store(0, std::memory_order_relaxed);
    ctx->cgl_pixel_format = nullptr;
    ctx->cgl_pixfmt_release = nullptr;
    ctx->virtual_screen = 0;
    ctx->swap_interval.store(1, std::memory_order_relaxed);
    ctx->surface_opacity = 1;
    ctx->surface_order = 1;
    ctx->backing_size[0] = static_cast<int32_t>(ctx->width);
    ctx->backing_size[1] = static_cast<int32_t>(ctx->height);
    ctx->swap_rect[0] = 0;
    ctx->swap_rect[1] = 0;
    ctx->swap_rect[2] = static_cast<int32_t>(ctx->width);
    ctx->swap_rect[3] = static_cast<int32_t>(ctx->height);
    ctx->shadow_pack_pbo = 0;
    ctx->shadow_read_fbo = 0;
    ctx->shadow_draw_fbo = 0;
    ctx->shadow_pack_row_length = 0;
    ctx->shadow_pack_skip_rows = 0;
    ctx->shadow_pack_skip_pixels = 0;
    ctx->shadow_pack_alignment = 4;
    ctx->shadow_scissor_enabled = false;
    ctx->shadow_pack_dirty = false;

    ctx->present = rdna4_gl_present_create(ctx->width, ctx->height);

    if (egl && egl->loaded) {
        try_init_live_zink(ctx, egl, share_ctx);
    }

    return ctx;
}

rdna4_gl_context_t *rdna4_gl_create_offscreen_context_shared(uint32_t width,
                                                             uint32_t height,
                                                             uint32_t samples,
                                                             rdna4_gl_context_t *share_ctx) {
    return rdna4_gl_create_offscreen_context_ex(width, height, samples, 24, 8, true, share_ctx);
}

static int resize_surface_locked(rdna4_gl_context_t *ctx, uint32_t width, uint32_t height) {
    if (ctx->width == width && ctx->height == height) {
        return 0;
    }

    if (ctx->live_zink_active && ctx->egl_dpy != RDNA4_EGL_NO_DISPLAY && ctx->egl_config != nullptr) {
        const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
        if (egl && egl->eglCreatePbufferSurface && egl->eglDestroySurface) {
            RDNA4_EGLint pb_attribs[] = {
                RDNA4_EGL_WIDTH, static_cast<RDNA4_EGLint>(width),
                RDNA4_EGL_HEIGHT, static_cast<RDNA4_EGLint>(height),
                RDNA4_EGL_NONE
            };
            RDNA4_EGLSurface new_surf = egl->eglCreatePbufferSurface(ctx->egl_dpy, ctx->egl_config, pb_attribs);
            if (new_surf == RDNA4_EGL_NO_SURFACE) {
                return -EIO;
            }
            RDNA4_EGLSurface old_surf = ctx->egl_surf;
            ctx->egl_surf = new_surf;

            const bool is_bound_here =
                (g_rdna4_tls_ctx == ctx) ||
                (egl->eglGetCurrentContext && egl->eglGetCurrentContext() == ctx->egl_ctx);
            if (is_bound_here && egl->eglMakeCurrent) {
                if (!egl->eglMakeCurrent(ctx->egl_dpy, new_surf, new_surf, ctx->egl_ctx)) {
                    ctx->egl_surf = old_surf;
                    egl->eglDestroySurface(ctx->egl_dpy, new_surf);
                    return -EIO;
                }
            }
            if (old_surf != RDNA4_EGL_NO_SURFACE) {
                egl->eglDestroySurface(ctx->egl_dpy, old_surf);
            }
        }
    }

    ctx->width = width;
    ctx->height = height;
    ctx->backing_size[0] = static_cast<int32_t>(width);
    ctx->backing_size[1] = static_cast<int32_t>(height);
    ctx->swap_rect[0] = 0;
    ctx->swap_rect[1] = 0;
    ctx->swap_rect[2] = static_cast<int32_t>(width);
    ctx->swap_rect[3] = static_cast<int32_t>(height);

    if (ctx->present) {
        (void)rdna4_gl_present_resize(ctx->present, width, height);
    }
    return 0;
}

int rdna4_gl_resize_surface(rdna4_gl_context_t *ctx, uint32_t width, uint32_t height) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC) {
        return -EINVAL;
    }
    if (width == 0 || height == 0 || width > 16384 || height > 16384) {
        return -EINVAL;
    }

    /* If ctx is currently bound on ANOTHER thread (e.g. render thread while main thread
     * handles -[NSOpenGLContext update]), defer EGL surface recreation to that thread
     * so we never destroy an active EGLSurface out from under in-flight GL commands. */
    const uint64_t self_tid = current_tid_u64();
    const uint64_t packed = (static_cast<uint64_t>(width) << 32) | static_cast<uint64_t>(height);
    const uint64_t owner_tid_fast = ctx->bound_tid.load(std::memory_order_acquire);
    if (owner_tid_fast != 0 && owner_tid_fast != self_tid) {
        ctx->pending_size.store(packed, std::memory_order_release);
        return 0;
    }

    std::lock_guard<std::recursive_mutex> lock(ctx->cgl_lock);
    const uint64_t owner_tid = ctx->bound_tid.load(std::memory_order_acquire);
    if (owner_tid != 0 && owner_tid != self_tid) {
        ctx->pending_size.store(packed, std::memory_order_release);
        return 0;
    }
    /* Clear only older pre-existing pending resize before applying this direct resize;
     * never wipe a newer concurrent pending_size written by another thread during resize. */
    (void)ctx->pending_size.exchange(0, std::memory_order_acq_rel);
    return resize_surface_locked(ctx, width, height);
}

void rdna4_gl_apply_pending_resize(rdna4_gl_context_t *ctx) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC) {
        return;
    }
    if (ctx->pending_size.load(std::memory_order_acquire) == 0) {
        return;
    }
    const uint64_t self_tid = current_tid_u64();
    std::lock_guard<std::recursive_mutex> lock(ctx->cgl_lock);
    const uint64_t owner_tid = ctx->bound_tid.load(std::memory_order_acquire);
    if (owner_tid != 0 && owner_tid != self_tid) {
        /* Another thread owns ctx; do not consume its pending_size. */
        return;
    }
    while (uint64_t packed = ctx->pending_size.exchange(0, std::memory_order_acq_rel)) {
        uint32_t pw = static_cast<uint32_t>(packed >> 32);
        uint32_t ph = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
        if (pw > 0 && ph > 0 && pw <= 16384 && ph <= 16384) {
            (void)resize_surface_locked(ctx, pw, ph);
        }
    }
}

rdna4_gl_context_t *rdna4_gl_create_offscreen_context(uint32_t width,
                                                      uint32_t height,
                                                      uint32_t samples) {
    return rdna4_gl_create_offscreen_context_shared(width, height, samples, nullptr);
}

int rdna4_gl_make_current(rdna4_gl_context_t *ctx) {
    rdna4_gl_context_t *prev = g_rdna4_tls_ctx;
    const uint64_t self_tid = current_tid_u64();
    if (!ctx) {
        g_rdna4_tls_ctx = nullptr;
        if (prev && prev->magic == RDNA4_GL_CTX_MAGIC) {
            std::lock_guard<std::recursive_mutex> prev_lock(prev->cgl_lock);
            if (prev->live_zink_active && prev->egl_dpy != RDNA4_EGL_NO_DISPLAY) {
                const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
                if (egl && egl->eglMakeCurrent) {
                    egl->eglMakeCurrent(prev->egl_dpy, RDNA4_EGL_NO_SURFACE,
                                        RDNA4_EGL_NO_SURFACE, RDNA4_EGL_NO_CONTEXT);
                }
            }
            uint64_t expected = self_tid;
            prev->bound_tid.compare_exchange_strong(expected, 0, std::memory_order_release);
        }
        return 0;
    }

    /* Drain any in-flight async PBO -> IOSurface background copy when switching
     * to a different context (skip redundant no-op rebinds where prev == ctx). */
    if (prev != ctx && ctx->present) {
        rdna4_gl_present_drain(ctx->present);
    }

    if (ctx->live_zink_active) {
        {
            std::lock_guard<std::recursive_mutex> lock(ctx->cgl_lock);
            const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
            if (egl && egl->eglMakeCurrent) {
                if (!egl->eglMakeCurrent(ctx->egl_dpy, ctx->egl_surf, ctx->egl_surf, ctx->egl_ctx)) {
                    return -EIO;
                }
            }
            ctx->bound_tid.store(self_tid, std::memory_order_release);
        }
        /* EGL has now atomically detached prev; clear prev->bound_tid under prev->cgl_lock
         * without nesting ctx->cgl_lock and prev->cgl_lock. */
        if (prev && prev != ctx && prev->magic == RDNA4_GL_CTX_MAGIC) {
            std::lock_guard<std::recursive_mutex> prev_lock(prev->cgl_lock);
            uint64_t expected = self_tid;
            prev->bound_tid.compare_exchange_strong(expected, 0, std::memory_order_release);
        }
    } else {
        if (prev && prev != ctx && prev->magic == RDNA4_GL_CTX_MAGIC) {
            std::lock_guard<std::recursive_mutex> prev_lock(prev->cgl_lock);
            if (prev->live_zink_active && prev->egl_dpy != RDNA4_EGL_NO_DISPLAY) {
                const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
                if (egl && egl->eglMakeCurrent) {
                    egl->eglMakeCurrent(prev->egl_dpy, RDNA4_EGL_NO_SURFACE,
                                        RDNA4_EGL_NO_SURFACE, RDNA4_EGL_NO_CONTEXT);
                }
            }
            uint64_t expected = self_tid;
            prev->bound_tid.compare_exchange_strong(expected, 0, std::memory_order_release);
        }
        std::lock_guard<std::recursive_mutex> lock(ctx->cgl_lock);
        ctx->bound_tid.store(self_tid, std::memory_order_release);
    }

    g_rdna4_tls_ctx = ctx;
    rdna4_gl_apply_pending_resize(ctx);
    return 0;
}

int rdna4_gl_get_info(rdna4_gl_context_t *ctx, rdna4_gl_info_t *out_info) {
    if (!out_info) {
        return -EINVAL;
    }
    memset(out_info, 0, sizeof(*out_info));
    (void)rdna4_gl_ensure_zink_loaded();
    rdna4_gl_get_global_paths(out_info);

    snprintf(out_info->renderer_name, sizeof(out_info->renderer_name), "%s", RDNA4_GL_RENDERER_NAME);
    snprintf(out_info->vendor_name, sizeof(out_info->vendor_name), "%s", RDNA4_GL_VENDOR_NAME);
    out_info->vram_mb = RDNA4_GL_VRAM_MB;

    if (ctx && ctx->magic == RDNA4_GL_CTX_MAGIC) {
        snprintf(out_info->gl_version, sizeof(out_info->gl_version), "%s", ctx->live_version);
        snprintf(out_info->glsl_version, sizeof(out_info->glsl_version), "%s", ctx->live_glsl_version);
        snprintf(out_info->live_zink_renderer, sizeof(out_info->live_zink_renderer), "%s", ctx->live_renderer);
        out_info->max_gl_major = ctx->gl_major;
        out_info->max_gl_minor = ctx->gl_minor;
        out_info->width = ctx->width;
        out_info->height = ctx->height;
        out_info->samples = ctx->samples;
        out_info->draw_calls = ctx->draw_calls.load(std::memory_order_relaxed);
        out_info->frames_presented = ctx->frames_presented.load(std::memory_order_relaxed);
        out_info->live_zink_active = ctx->live_zink_active;
        out_info->iosurface_attached = rdna4_gl_present_has_iosurface(ctx->present);
    } else {
        snprintf(out_info->gl_version, sizeof(out_info->gl_version),
                 "4.6 (Core Profile) Mesa 27.0.0-devel (Zink/RADV GFX1200)");
        snprintf(out_info->glsl_version, sizeof(out_info->glsl_version), "4.60");
        snprintf(out_info->live_zink_renderer, sizeof(out_info->live_zink_renderer), "%s", RDNA4_GL_RENDERER_NAME);
        out_info->max_gl_major = 4;
        out_info->max_gl_minor = 6;
    }

    return 0;
}

int rdna4_gl_flush_present(rdna4_gl_context_t *ctx) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC) {
        return -EINVAL;
    }
    return rdna4_gl_present_flush(ctx);
}

int rdna4_gl_attach_iosurface(rdna4_gl_context_t *ctx, void *iosurface_ref) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC || !ctx->present) {
        return -EINVAL;
    }
    return rdna4_gl_present_attach_iosurface(ctx->present, iosurface_ref);
}

int rdna4_gl_attach_metal_layer(rdna4_gl_context_t *ctx, void *metal_layer) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC || !ctx->present) {
        return -EINVAL;
    }
    return rdna4_gl_present_attach_metal_layer(ctx->present, metal_layer);
}

void rdna4_gl_destroy_context(rdna4_gl_context_t *ctx) {
    if (!ctx || ctx->magic != RDNA4_GL_CTX_MAGIC) {
        return;
    }
    const bool was_current_here = (g_rdna4_tls_ctx == ctx);
    if (was_current_here) {
        g_rdna4_tls_ctx = nullptr;
    }

    /* Drain any in-flight async PBO -> IOSurface background copy and delete live
     * GLsync pacing/PBO fences BEFORE eglDestroyContext unmaps and frees backing memory. */
    if (ctx->present) {
        rdna4_gl_present_drain(ctx->present);
    }

    if (ctx->live_zink_active) {
        const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
        if (egl && egl->loaded) {
            const bool egl_bound_here =
                was_current_here ||
                (egl->eglGetCurrentContext && egl->eglGetCurrentContext() == ctx->egl_ctx);
            if (egl_bound_here && egl->eglMakeCurrent && ctx->egl_dpy != RDNA4_EGL_NO_DISPLAY) {
                egl->eglMakeCurrent(ctx->egl_dpy, RDNA4_EGL_NO_SURFACE,
                                    RDNA4_EGL_NO_SURFACE, RDNA4_EGL_NO_CONTEXT);
            }
            if (egl->eglDestroyContext && ctx->egl_ctx != RDNA4_EGL_NO_CONTEXT) {
                egl->eglDestroyContext(ctx->egl_dpy, ctx->egl_ctx);
            }
            if (egl->eglDestroySurface && ctx->egl_surf != RDNA4_EGL_NO_SURFACE) {
                egl->eglDestroySurface(ctx->egl_dpy, ctx->egl_surf);
            }
            {
                std::lock_guard<std::mutex> lock(g_zink_mutex);
                release_shared_egl_display_locked(egl);
            }
        }
        ctx->egl_ctx = RDNA4_EGL_NO_CONTEXT;
        ctx->egl_surf = RDNA4_EGL_NO_SURFACE;
        ctx->egl_dpy = RDNA4_EGL_NO_DISPLAY;
        ctx->live_zink_active = false;
    }

    if (ctx->present) {
        rdna4_gl_present_destroy(ctx->present);
        ctx->present = nullptr;
    }

    if (ctx->cgl_pixel_format && ctx->cgl_pixfmt_release) {
        ctx->cgl_pixfmt_release(ctx->cgl_pixel_format);
        ctx->cgl_pixel_format = nullptr;
        ctx->cgl_pixfmt_release = nullptr;
    }

    ctx->magic = 0;
    delete ctx;
}

} /* extern "C" */
