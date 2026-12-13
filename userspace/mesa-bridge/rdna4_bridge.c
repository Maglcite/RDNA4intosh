/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Dual-transport userspace bridge to RDNA4Core (IOKit live HW + RDNA4_SIM=1
 * Virtual Navi 44 Silicon Simulator via dynamic dlopen of librdna4_sim.dylib),
 * plus userspace BO slab recycler and WSI display scanout helpers.
 */

#include "rdna4_bridge.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#endif

/* =========================================================================
 * Dynamic Simulation Library Loader (librdna4_sim.dylib)
 * ========================================================================= */

typedef void *rdna4_sim_handle_t;
typedef rdna4_sim_handle_t (*fn_sim_open_t)(const char *fw_dir);
typedef void (*fn_sim_close_t)(rdna4_sim_handle_t handle);
typedef int (*fn_sim_call_t)(rdna4_sim_handle_t handle, uint32_t selector,
                             const void *in_buf, size_t in_size,
                             void *out_buf, size_t *out_size);
typedef int (*fn_sim_mmap_t)(rdna4_sim_handle_t handle, uint64_t mmap_token,
                             void **out_cpu_ptr, uint64_t *out_size);
typedef int (*fn_sim_munmap_t)(rdna4_sim_handle_t handle, void *cpu_ptr, uint64_t size);
typedef int (*fn_sim_get_stats_t)(rdna4_sim_handle_t handle,
                                  struct rdna4_bridge_sim_stats *out_stats);
typedef int (*fn_sim_get_display_mode_t)(rdna4_sim_handle_t handle,
                                         uint32_t *out_width,
                                         uint32_t *out_height,
                                         uint32_t *out_stride);

struct rdna4_sim_vtable {
    void                     *dl_handle;
    fn_sim_open_t             open_fn;
    fn_sim_close_t            close_fn;
    fn_sim_call_t             call_fn;
    fn_sim_mmap_t             mmap_fn;
    fn_sim_munmap_t           munmap_fn;
    fn_sim_get_stats_t        get_stats_fn;
    fn_sim_get_display_mode_t get_display_mode_fn;
};

static pthread_mutex_t g_sim_dl_lock = PTHREAD_MUTEX_INITIALIZER;
static struct rdna4_sim_vtable g_sim_vt;
static bool g_sim_loaded = false;

static int rdna4_bridge_debug_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("RDNA4_BRIDGE_DEBUG");
        cached = (env && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached;
}

/* =========================================================================
 * Temporary submit-path profiling (enable with RDNA4_SUBMIT_PROF=1).
 * Zero-cost when disabled; dumps per-selector call counts + wall time at exit.
 * ========================================================================= */
static uint64_t g_prof_calls[RDNA4_UC_METHOD_COUNT];
static uint64_t g_prof_ns[RDNA4_UC_METHOD_COUNT];

static int rdna4_submit_prof_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("RDNA4_SUBMIT_PROF");
        cached = (env && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached;
}

static uint64_t rdna4_prof_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void rdna4_bridge_prof_dump(void) __attribute__((destructor));
static void rdna4_bridge_prof_dump(void)
{
    if (!rdna4_submit_prof_enabled())
        return;
    static const char *const names[RDNA4_UC_METHOD_COUNT] = {
        "GET_INFO", "BO_CREATE", "BO_DESTROY", "BO_GET_MMAP_TOKEN",
        "BO_IMPORT_IOSURFACE", "BO_GET_SCANOUT", "VA_OP", "CTX_OP",
        "CS_SUBMIT", "SYNCOBJ_OP", "SMU_PERF_OP", "DISPLAY_FLIP",
        "RING_RESET", "FW_STAGE", "DEBUG_STATS", "BO_IMPORT_HOST",
    };
    fprintf(stderr, "[rdna4-bridge] per-selector totals (transport calls):\n");
    for (unsigned i = 0; i < RDNA4_UC_METHOD_COUNT; i++) {
        if (!g_prof_calls[i])
            continue;
        fprintf(stderr, "  %-20s calls=%llu  total=%.3f ms  avg=%.1f ns\n",
                names[i], (unsigned long long)g_prof_calls[i],
                (double)g_prof_ns[i] / 1e6,
                (double)g_prof_ns[i] / (double)g_prof_calls[i]);
    }
}

static bool rdna4_want_sim_mode(void)
{
    const char *env = getenv("RDNA4_SIM");
    return env && env[0] != '\0' && strcmp(env, "0") != 0;
}

static void *try_dlopen_path(const char *path)
{
    if (!path || !path[0])
        return NULL;
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h && rdna4_bridge_debug_enabled()) {
        fprintf(stderr, "rdna4-bridge: loaded simulator library '%s'\n", path);
    }
    return h;
}

static int ensure_sim_library_loaded(void)
{
    pthread_mutex_lock(&g_sim_dl_lock);
    if (g_sim_loaded) {
        pthread_mutex_unlock(&g_sim_dl_lock);
        return 0;
    }

    void *h = NULL;
    const char *env_path = getenv("RDNA4_SIM_LIB");
    if (env_path && env_path[0]) {
        h = try_dlopen_path(env_path);
    }

    /* Search @loader_path (same directory as libvulkan_radeon.dylib) */
    if (!h) {
        Dl_info info;
        if (dladdr((const void *)&ensure_sim_library_loaded, &info) && info.dli_fname) {
            char dir_buf[PATH_MAX];
            snprintf(dir_buf, sizeof(dir_buf), "%s", info.dli_fname);
            char *slash = strrchr(dir_buf, '/');
            if (slash) {
                *slash = '\0';
                char candidate[PATH_MAX];
                snprintf(candidate, sizeof(candidate), "%s/librdna4_sim.dylib", dir_buf);
                h = try_dlopen_path(candidate);
            }
        }
    }

    if (!h)
        h = try_dlopen_path("build/Release/librdna4_sim.dylib");
    if (!h)
        h = try_dlopen_path("./librdna4_sim.dylib");
    if (!h)
        h = try_dlopen_path("librdna4_sim.dylib");

    if (!h) {
        if (rdna4_bridge_debug_enabled()) {
            /* dlerror() clears the error state, so it must be read exactly once. */
            const char *dl_err = dlerror();
            fprintf(stderr, "rdna4-bridge: failed to dlopen librdna4_sim.dylib: %s\n",
                    dl_err ? dl_err : "unknown");
        }
        pthread_mutex_unlock(&g_sim_dl_lock);
        return -ENOENT;
    }

    g_sim_vt.dl_handle    = h;
    g_sim_vt.open_fn      = (fn_sim_open_t)dlsym(h, "rdna4_sim_open");
    g_sim_vt.close_fn     = (fn_sim_close_t)dlsym(h, "rdna4_sim_close");
    g_sim_vt.call_fn      = (fn_sim_call_t)dlsym(h, "rdna4_sim_call");
    g_sim_vt.mmap_fn      = (fn_sim_mmap_t)dlsym(h, "rdna4_sim_mmap");
    g_sim_vt.munmap_fn           = (fn_sim_munmap_t)dlsym(h, "rdna4_sim_munmap");
    g_sim_vt.get_stats_fn        = (fn_sim_get_stats_t)dlsym(h, "rdna4_sim_get_stats");
    g_sim_vt.get_display_mode_fn = (fn_sim_get_display_mode_t)dlsym(h, "rdna4_sim_get_display_mode");

    if (!g_sim_vt.open_fn || !g_sim_vt.close_fn || !g_sim_vt.call_fn ||
        !g_sim_vt.mmap_fn || !g_sim_vt.munmap_fn || !g_sim_vt.get_stats_fn) {
        fprintf(stderr, "rdna4-bridge: librdna4_sim.dylib missing required symbols\n");
        dlclose(h);
        memset(&g_sim_vt, 0, sizeof(g_sim_vt));
        pthread_mutex_unlock(&g_sim_dl_lock);
        return -ENOSYS;
    }

    g_sim_loaded = true;
    pthread_mutex_unlock(&g_sim_dl_lock);
    return 0;
}

/* =========================================================================
 * Userspace BO Slab Recycler (Power-of-2 Buckets: 4 KiB .. 256 KiB)
 * ========================================================================= */

#define RDNA4_SLAB_MIN_SHIFT    12u /* 4 KiB */
#define RDNA4_SLAB_MAX_SHIFT    18u /* 256 KiB */
#define RDNA4_SLAB_NUM_BUCKETS  (RDNA4_SLAB_MAX_SHIFT - RDNA4_SLAB_MIN_SHIFT + 1u)
#define RDNA4_SLAB_PER_BUCKET   16u
#define RDNA4_SLAB_MAX_TOTAL    64u

struct rdna4_slab_bucket {
    struct rdna4_slab_bo entries[RDNA4_SLAB_PER_BUCKET];
    uint32_t             count;
};

#define RDNA4_MAX_SCANOUT_SURFACES 5u

struct rdna4_scanout_surface {
    bool     mapped;
    uint32_t bo_handle;
    uint64_t mmap_token;
    void    *cpu_ptr;
    uint64_t size;
    uint32_t width;
    uint32_t height;
    uint32_t pitch_bytes;
};

struct rdna4_bridge_session {
    bool               is_sim;
    rdna4_sim_handle_t sim_handle;
#ifdef __APPLE__
    io_service_t       io_service;
    io_connect_t       io_conn;
#endif
    pthread_mutex_t           info_lock;
    struct rdna4_uapi_hw_info hw_info;

    /* Userspace BO slab recycler */
    pthread_mutex_t          slab_lock;
    struct rdna4_slab_bucket slab[RDNA4_SLAB_NUM_BUCKETS];
    uint32_t                 slab_total;
    uint64_t                 slab_hits;
    uint64_t                 slab_misses;

    /* Distinct per-surface scanout BO cache for headless WSI */
    pthread_mutex_t              scanout_lock;
    struct rdna4_scanout_surface scanouts[RDNA4_MAX_SCANOUT_SURFACES];
};

/* Active session registry for WSI & simulation validation stats */
#define RDNA4_MAX_ACTIVE_SESSIONS 16u
static pthread_mutex_t g_active_lock = PTHREAD_MUTEX_INITIALIZER;
static struct rdna4_bridge_session *g_active_sessions[RDNA4_MAX_ACTIVE_SESSIONS];

static void register_active_session(struct rdna4_bridge_session *s)
{
    pthread_mutex_lock(&g_active_lock);
    for (uint32_t i = 0; i < RDNA4_MAX_ACTIVE_SESSIONS; i++) {
        if (!g_active_sessions[i]) {
            g_active_sessions[i] = s;
            break;
        }
    }
    pthread_mutex_unlock(&g_active_lock);
}

static void unregister_active_session(struct rdna4_bridge_session *s)
{
    pthread_mutex_lock(&g_active_lock);
    for (uint32_t i = 0; i < RDNA4_MAX_ACTIVE_SESSIONS; i++) {
        if (g_active_sessions[i] == s) {
            g_active_sessions[i] = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_active_lock);
}

static struct rdna4_bridge_session *get_first_active_session_locked(void)
{
    for (uint32_t i = 0; i < RDNA4_MAX_ACTIVE_SESSIONS; i++) {
        if (g_active_sessions[i])
            return g_active_sessions[i];
    }
    return NULL;
}

#ifdef __APPLE__
static int kern_return_to_errno(kern_return_t kr)
{
    switch (kr) {
    case KERN_SUCCESS:          return 0;
    case kIOReturnNoMemory:     return -ENOMEM;
    case kIOReturnBadArgument:  return -EINVAL;
    case kIOReturnBusy:         return -EBUSY;
    case kIOReturnTimeout:      return -ETIMEDOUT;
    case kIOReturnNotFound:     return -ENOENT;
    case kIOReturnNoDevice:
    case kIOReturnNotAttached:  return -ENODEV;
    case kIOReturnAborted:      return -ECONNRESET;
    case kIOReturnNotPermitted:
    case kIOReturnNotPrivileged:return -EACCES;
    case kIOReturnUnsupported:  return -ENOTSUP;
    default:                    return -EIO;
    }
}
#endif

static int slab_bucket_for_size(uint64_t size)
{
    if (size == 0 || size > (1ULL << RDNA4_SLAB_MAX_SHIFT))
        return -1;
    uint32_t shift = RDNA4_SLAB_MIN_SHIFT;
    while (shift < RDNA4_SLAB_MAX_SHIFT && (1ULL << shift) < size)
        shift++;
    return (int)(shift - RDNA4_SLAB_MIN_SHIFT);
}

static int slab_exact_bucket_for_size(uint64_t size)
{
    if (size < (1ULL << RDNA4_SLAB_MIN_SHIFT) || size > (1ULL << RDNA4_SLAB_MAX_SHIFT))
        return -1;
    if ((size & (size - 1ULL)) != 0ULL)
        return -1;
    uint32_t shift = RDNA4_SLAB_MIN_SHIFT;
    while ((1ULL << shift) < size)
        shift++;
    return (int)(shift - RDNA4_SLAB_MIN_SHIFT);
}

/* =========================================================================
 * Public Session API
 * ========================================================================= */

int rdna4_bridge_open(rdna4_bridge_session_t **out_session)
{
    if (!out_session)
        return -EINVAL;
    *out_session = NULL;

    struct rdna4_bridge_session *s =
        (struct rdna4_bridge_session *)calloc(1, sizeof(*s));
    if (!s)
        return -ENOMEM;

    pthread_mutex_init(&s->info_lock, NULL);
    pthread_mutex_init(&s->slab_lock, NULL);
    pthread_mutex_init(&s->scanout_lock, NULL);

    if (rdna4_want_sim_mode()) {
        int rc = ensure_sim_library_loaded();
        if (rc != 0) {
            pthread_mutex_destroy(&s->scanout_lock);
            pthread_mutex_destroy(&s->slab_lock);
            pthread_mutex_destroy(&s->info_lock);
            free(s);
            return rc;
        }
        const char *fw_dir = getenv("RDNA4_FW_DIR");
        s->sim_handle = g_sim_vt.open_fn(fw_dir);
        if (!s->sim_handle) {
            if (rdna4_bridge_debug_enabled())
                fprintf(stderr, "rdna4-bridge: rdna4_sim_open failed\n");
            pthread_mutex_destroy(&s->scanout_lock);
            pthread_mutex_destroy(&s->slab_lock);
            pthread_mutex_destroy(&s->info_lock);
            free(s);
            return -ENODEV;
        }
        s->is_sim = true;
    } else {
#ifdef __APPLE__
        CFMutableDictionaryRef match = IOServiceMatching(RDNA4_SERVICE_NAME);
        if (!match) {
            pthread_mutex_destroy(&s->scanout_lock);
            pthread_mutex_destroy(&s->slab_lock);
            pthread_mutex_destroy(&s->info_lock);
            free(s);
            return -ENOMEM;
        }
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, match);
        if (!svc) {
            pthread_mutex_destroy(&s->scanout_lock);
            pthread_mutex_destroy(&s->slab_lock);
            pthread_mutex_destroy(&s->info_lock);
            free(s);
            return -ENODEV;
        }
        kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &s->io_conn);
        if (kr != KERN_SUCCESS) {
            IOObjectRelease(svc);
            pthread_mutex_destroy(&s->scanout_lock);
            pthread_mutex_destroy(&s->slab_lock);
            pthread_mutex_destroy(&s->info_lock);
            free(s);
            return kern_return_to_errno(kr);
        }
        s->io_service = svc;
        s->is_sim = false;
#else
        pthread_mutex_destroy(&s->scanout_lock);
        pthread_mutex_destroy(&s->slab_lock);
        pthread_mutex_destroy(&s->info_lock);
        free(s);
        return -ENODEV;
#endif
    }

    size_t out_sz = sizeof(s->hw_info);
    int rc = rdna4_bridge_call(s, RDNA4_UC_GET_INFO, NULL, 0, &s->hw_info, &out_sz);
    if (rc != 0) {
        if (rdna4_bridge_debug_enabled())
            fprintf(stderr, "rdna4-bridge: RDNA4_UC_GET_INFO failed (%d)\n", rc);
        rdna4_bridge_close(s);
        return rc;
    }

    if (s->hw_info.uapi_version_major != RDNA4_UAPI_VERSION_MAJOR) {
        fprintf(stderr, "rdna4-bridge: UAPI version mismatch (kernel %u.%u, expected %u.x)\n",
                s->hw_info.uapi_version_major, s->hw_info.uapi_version_minor,
                RDNA4_UAPI_VERSION_MAJOR);
        rdna4_bridge_close(s);
        return -EINVAL;
    }

    if (rdna4_bridge_debug_enabled()) {
        fprintf(stderr,
                "rdna4-bridge: opened '%s' (PCI %04x:%04x, mode=%s, CUs=%u, VRAM=%llu MiB)\n",
                s->hw_info.device_name,
                s->hw_info.vendor_id, s->hw_info.device_id,
                s->is_sim ? "SIM" : "IOKIT",
                s->hw_info.num_active_cu,
                (unsigned long long)(s->hw_info.vram_size >> 20));
    }

    register_active_session(s);
    *out_session = s;
    return 0;
}

void rdna4_bridge_close(rdna4_bridge_session_t *s)
{
    if (!s)
        return;

    unregister_active_session(s);

    /* Release all cached scanout BOs if mapped */
    pthread_mutex_lock(&s->scanout_lock);
    for (uint32_t i = 0; i < RDNA4_MAX_SCANOUT_SURFACES; i++) {
        struct rdna4_scanout_surface *sf = &s->scanouts[i];
        if (!sf->mapped)
            continue;
        if (sf->cpu_ptr)
            (void)rdna4_bridge_munmap(s, sf->mmap_token, sf->cpu_ptr, sf->size);
        if (sf->bo_handle != 0) {
            uint32_t h = sf->bo_handle;
            (void)rdna4_bridge_call(s, RDNA4_UC_BO_DESTROY, &h, sizeof(h), NULL, NULL);
        }
        memset(sf, 0, sizeof(*sf));
    }
    pthread_mutex_unlock(&s->scanout_lock);

    /* Drain slab cache before closing connection */
    rdna4_bridge_slab_flush(s);

    if (s->is_sim) {
        if (s->sim_handle && g_sim_vt.close_fn)
            g_sim_vt.close_fn(s->sim_handle);
        s->sim_handle = NULL;
    } else {
#ifdef __APPLE__
        if (s->io_conn) {
            IOServiceClose(s->io_conn);
            s->io_conn = MACH_PORT_NULL;
        }
        if (s->io_service) {
            IOObjectRelease(s->io_service);
            s->io_service = MACH_PORT_NULL;
        }
#endif
    }

    pthread_mutex_destroy(&s->scanout_lock);
    pthread_mutex_destroy(&s->slab_lock);
    pthread_mutex_destroy(&s->info_lock);
    free(s);
}

bool rdna4_bridge_is_simulated(const rdna4_bridge_session_t *s)
{
    return s ? s->is_sim : false;
}

int rdna4_bridge_call(rdna4_bridge_session_t *s,
                      uint32_t selector,
                      const void *in_buf, size_t in_size,
                      void *out_buf, size_t *out_size)
{
    if (!s)
        return -EINVAL;

    const bool prof = rdna4_submit_prof_enabled() && selector < RDNA4_UC_METHOD_COUNT;
    uint64_t prof_t0 = 0;
    if (prof)
        prof_t0 = rdna4_prof_now_ns();
    int rc;

    if (s->is_sim) {
        if (!s->sim_handle || !g_sim_vt.call_fn)
            return -ENODEV;
        rc = g_sim_vt.call_fn(s->sim_handle, selector, in_buf, in_size, out_buf, out_size);
        if (rc != 0 && rdna4_bridge_debug_enabled()) {
            fprintf(stderr, "rdna4-bridge: sim_call(sel=%u) -> %d\n", selector, rc);
        }
        goto out;
    }

#ifdef __APPLE__
    {
    size_t out_sz_local = out_size ? *out_size : 0;
    kern_return_t kr = IOConnectCallStructMethod(
        s->io_conn,
        selector,
        in_buf, in_size,
        out_buf, out_size ? &out_sz_local : NULL);
    if (out_size)
        *out_size = out_sz_local;
    rc = kern_return_to_errno(kr);
    if (rc != 0 && rdna4_bridge_debug_enabled()) {
        fprintf(stderr, "rdna4-bridge: IOConnectCallStructMethod(sel=%u) -> kr=0x%x (%d)\n",
                selector, (unsigned)kr, rc);
    }
    }
#else
    (void)selector; (void)in_buf; (void)in_size; (void)out_buf; (void)out_size;
    rc = -ENODEV;
#endif

out:
    if (prof) {
        g_prof_calls[selector]++;
        g_prof_ns[selector] += rdna4_prof_now_ns() - prof_t0;
    }
    return rc;
}

int rdna4_bridge_mmap(rdna4_bridge_session_t *s,
                      uint64_t mmap_token,
                      void **out_cpu_ptr,
                      uint64_t *out_size)
{
    if (!s || !out_cpu_ptr)
        return -EINVAL;

    if (s->is_sim) {
        if (!s->sim_handle || !g_sim_vt.mmap_fn)
            return -ENODEV;
        return g_sim_vt.mmap_fn(s->sim_handle, mmap_token, out_cpu_ptr, out_size);
    }

#ifdef __APPLE__
    mach_vm_address_t addr = 0;
    mach_vm_size_t len = 0;
    kern_return_t kr = IOConnectMapMemory64(
        s->io_conn,
        (uint32_t)(mmap_token & 0xFFFFFFFFu),
        mach_task_self(),
        &addr,
        &len,
        kIOMapAnywhere);
    if (kr != KERN_SUCCESS)
        return kern_return_to_errno(kr);
    *out_cpu_ptr = (void *)(uintptr_t)addr;
    if (out_size)
        *out_size = (uint64_t)len;
    return 0;
#else
    (void)mmap_token; (void)out_size;
    return -ENODEV;
#endif
}

int rdna4_bridge_munmap(rdna4_bridge_session_t *s,
                        uint64_t mmap_token,
                        void *cpu_ptr,
                        uint64_t size)
{
    if (!s || !cpu_ptr)
        return -EINVAL;

    if (s->is_sim) {
        (void)mmap_token;
        if (!s->sim_handle || !g_sim_vt.munmap_fn)
            return -ENODEV;
        return g_sim_vt.munmap_fn(s->sim_handle, cpu_ptr, size);
    }

#ifdef __APPLE__
    (void)size;
    kern_return_t kr = IOConnectUnmapMemory64(
        s->io_conn,
        (uint32_t)(mmap_token & 0xFFFFFFFFu),
        mach_task_self(),
        (mach_vm_address_t)(uintptr_t)cpu_ptr);
    return kern_return_to_errno(kr);
#else
    (void)mmap_token; (void)size;
    return -ENODEV;
#endif
}

int rdna4_bridge_get_hw_info(rdna4_bridge_session_t *s,
                             struct rdna4_uapi_hw_info *out_info)
{
    if (!s || !out_info)
        return -EINVAL;
    size_t out_sz = sizeof(*out_info);
    int rc = rdna4_bridge_call(s, RDNA4_UC_GET_INFO, NULL, 0, out_info, &out_sz);
    if (rc == 0) {
        pthread_mutex_lock(&s->info_lock);
        s->hw_info = *out_info;
        pthread_mutex_unlock(&s->info_lock);
    }
    return rc;
}

int rdna4_bridge_get_sim_stats(rdna4_bridge_session_t *s,
                               struct rdna4_bridge_sim_stats *out_stats)
{
    if (!s || !out_stats)
        return -EINVAL;
    if (!s->is_sim || !s->sim_handle || !g_sim_vt.get_stats_fn)
        return -ENOTSUP;
    return g_sim_vt.get_stats_fn(s->sim_handle, out_stats);
}

int rdna4_bridge_get_debug_stats(rdna4_bridge_session_t *s,
                                 struct rdna4_uapi_debug_stats *out_stats)
{
    if (!s || !out_stats)
        return -EINVAL;
    size_t out_sz = sizeof(*out_stats);
    return rdna4_bridge_call(s, RDNA4_UC_DEBUG_STATS, NULL, 0, out_stats, &out_sz);
}

/* =========================================================================
 * Userspace BO Slab Recycler Implementation
 * ========================================================================= */

bool rdna4_bridge_slab_try_acquire(rdna4_bridge_session_t *s,
                                   uint64_t min_size,
                                   uint32_t desired_flags,
                                   struct rdna4_slab_bo *out_bo)
{
    if (!s || !out_bo)
        return false;

    int b = slab_bucket_for_size(min_size);
    if (b < 0)
        return false;

    /* Match cacheability bits strictly so UC/USWC semantics are preserved */
    const uint32_t match_mask = RDNA4_BO_UNCACHED | RDNA4_BO_CPU_GTT_USWC;
    const uint32_t want_bits  = desired_flags & match_mask;

    pthread_mutex_lock(&s->slab_lock);
    struct rdna4_slab_bucket *bk = &s->slab[b];
    for (uint32_t i = bk->count; i > 0; i--) {
        uint32_t idx = i - 1u;
        if ((bk->entries[idx].flags & match_mask) == want_bits &&
            bk->entries[idx].allocated_size >= min_size) {
            *out_bo = bk->entries[idx];
            /* Pop entry (swap with last) */
            if (idx != bk->count - 1u)
                bk->entries[idx] = bk->entries[bk->count - 1u];
            bk->count--;
            if (s->slab_total > 0)
                s->slab_total--;
            s->slab_hits++;
            pthread_mutex_unlock(&s->slab_lock);
            return true;
        }
    }
    s->slab_misses++;
    pthread_mutex_unlock(&s->slab_lock);
    return false;
}

bool rdna4_bridge_slab_try_release(rdna4_bridge_session_t *s,
                                   const struct rdna4_slab_bo *bo)
{
    if (!s || !bo || bo->handle == 0 || bo->domain != RDNA4_DOMAIN_GTT)
        return false;

    int b = slab_exact_bucket_for_size(bo->allocated_size);
    if (b < 0)
        return false;

    pthread_mutex_lock(&s->slab_lock);
    struct rdna4_slab_bucket *bk = &s->slab[b];
    if (bk->count >= RDNA4_SLAB_PER_BUCKET || s->slab_total >= RDNA4_SLAB_MAX_TOTAL) {
        pthread_mutex_unlock(&s->slab_lock);
        return false;
    }

    /* Reject duplicate handles across all buckets to prevent double-release aliasing */
    for (uint32_t bi = 0; bi < RDNA4_SLAB_NUM_BUCKETS; bi++) {
        const struct rdna4_slab_bucket *cbk = &s->slab[bi];
        for (uint32_t j = 0; j < cbk->count; j++) {
            if (cbk->entries[j].handle == bo->handle) {
                pthread_mutex_unlock(&s->slab_lock);
                return false;
            }
        }
    }

    bk->entries[bk->count++] = *bo;
    s->slab_total++;
    pthread_mutex_unlock(&s->slab_lock);
    return true;
}

void rdna4_bridge_slab_flush(rdna4_bridge_session_t *s)
{
    if (!s)
        return;

    struct rdna4_slab_bo to_free[RDNA4_SLAB_MAX_TOTAL];
    uint32_t n = 0;

    pthread_mutex_lock(&s->slab_lock);
    for (uint32_t b = 0; b < RDNA4_SLAB_NUM_BUCKETS; b++) {
        struct rdna4_slab_bucket *bk = &s->slab[b];
        for (uint32_t i = 0; i < bk->count && n < RDNA4_SLAB_MAX_TOTAL; i++) {
            to_free[n++] = bk->entries[i];
        }
        bk->count = 0;
    }
    s->slab_total = 0;
    pthread_mutex_unlock(&s->slab_lock);

    for (uint32_t i = 0; i < n; i++) {
        if (to_free[i].cpu_ptr)
            (void)rdna4_bridge_munmap(s, to_free[i].mmap_token,
                                      to_free[i].cpu_ptr, to_free[i].cpu_map_size);
        uint32_t h = to_free[i].handle;
        (void)rdna4_bridge_call(s, RDNA4_UC_BO_DESTROY, &h, sizeof(h), NULL, NULL);
    }
}

void rdna4_bridge_slab_stats(rdna4_bridge_session_t *s,
                             uint64_t *out_hits,
                             uint64_t *out_misses,
                             uint32_t *out_cached)
{
    if (!s)
        return;
    pthread_mutex_lock(&s->slab_lock);
    if (out_hits)   *out_hits = s->slab_hits;
    if (out_misses) *out_misses = s->slab_misses;
    if (out_cached) *out_cached = s->slab_total;
    pthread_mutex_unlock(&s->slab_lock);
}

/* =========================================================================
 * Exported Active-Session Stats & WSI Display Scanout Helpers
 * ========================================================================= */

int rdna4_bridge_get_active_sim_stats(struct rdna4_bridge_sim_stats *out_stats)
{
    if (!out_stats)
        return -EINVAL;
    pthread_mutex_lock(&g_active_lock);
    struct rdna4_bridge_session *s = get_first_active_session_locked();
    if (!s) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENODEV;
    }
    int rc = rdna4_bridge_get_sim_stats(s, out_stats);
    pthread_mutex_unlock(&g_active_lock);
    return rc;
}

int rdna4_bridge_get_active_debug_stats(struct rdna4_uapi_debug_stats *out_stats)
{
    if (!out_stats)
        return -EINVAL;
    pthread_mutex_lock(&g_active_lock);
    struct rdna4_bridge_session *s = get_first_active_session_locked();
    if (!s) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENODEV;
    }
    int rc = rdna4_bridge_get_debug_stats(s, out_stats);
    pthread_mutex_unlock(&g_active_lock);
    return rc;
}

static bool session_has_display(struct rdna4_bridge_session *s)
{
    pthread_mutex_lock(&s->info_lock);
    bool has_disp = (s->hw_info.has_display != 0);
    pthread_mutex_unlock(&s->info_lock);
    return has_disp;
}

#ifdef __APPLE__
static bool read_ioreg_u32(io_service_t svc, CFStringRef key, uint32_t *out_val)
{
    if (!svc || !out_val)
        return false;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(svc, key, kCFAllocatorDefault, 0);
    if (!prop)
        return false;
    bool ok = false;
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt64Type, &v) && v > 0) {
            *out_val = (uint32_t)v;
            ok = true;
        }
    }
    CFRelease(prop);
    return ok;
}
#endif

static void query_live_display_mode(struct rdna4_bridge_session *s,
                                    uint32_t *out_w, uint32_t *out_h, uint32_t *out_pitch)
{
    uint32_t w = 0, h = 0, pitch = 0;

    if (s->is_sim) {
        if (s->sim_handle && g_sim_vt.get_display_mode_fn) {
            (void)g_sim_vt.get_display_mode_fn(s->sim_handle, &w, &h, &pitch);
        }
    } else {
#ifdef __APPLE__
        if (s->io_service) {
            (void)read_ioreg_u32(s->io_service, CFSTR("RDNA4Width"), &w);
            (void)read_ioreg_u32(s->io_service, CFSTR("RDNA4Height"), &h);
            (void)read_ioreg_u32(s->io_service, CFSTR("RDNA4Stride"), &pitch);
        }
#endif
    }

    if (w == 0 || h == 0) {
        /* Fallback: probe primary scanout allocation size if available */
        struct rdna4_uapi_bo_create_out out;
        memset(&out, 0, sizeof(out));
        size_t out_sz = sizeof(out);
        if (rdna4_bridge_call(s, RDNA4_UC_BO_GET_SCANOUT, NULL, 0, &out, &out_sz) == 0) {
            uint64_t sz = out.allocated_size;
            uint32_t dh = out.handle;
            (void)rdna4_bridge_call(s, RDNA4_UC_BO_DESTROY, &dh, sizeof(dh), NULL, NULL);
            if (sz >= 3840ULL * 2160ULL * 4ULL) {
                w = 3840u; h = 2160u;
            } else if (sz >= 2560ULL * 1440ULL * 4ULL) {
                w = 2560u; h = 1440u;
            } else {
                w = 1920u; h = 1080u;
            }
        } else {
            w = 1920u; h = 1080u;
        }
    }

    if (pitch < w * 4u)
        pitch = (w * 4u + 255u) & ~255u;

    *out_w = w;
    *out_h = h;
    *out_pitch = pitch;
}

bool rdna4_bridge_lookup_scanout_bo(rdna4_bridge_session_t *s,
                                    const void *cpu_ptr,
                                    uint64_t size,
                                    uint32_t *out_handle,
                                    uint64_t *out_size,
                                    uint64_t *out_mmap_token)
{
    if (!s || !cpu_ptr)
        return false;

    pthread_mutex_lock(&s->scanout_lock);
    for (uint32_t i = 0; i < RDNA4_MAX_SCANOUT_SURFACES; i++) {
        const struct rdna4_scanout_surface *sf = &s->scanouts[i];
        if (sf->mapped && sf->cpu_ptr == cpu_ptr && size <= sf->size) {
            if (out_handle)     *out_handle     = sf->bo_handle;
            if (out_size)       *out_size       = sf->size;
            if (out_mmap_token) *out_mmap_token = sf->mmap_token;
            pthread_mutex_unlock(&s->scanout_lock);
            return true;
        }
    }
    pthread_mutex_unlock(&s->scanout_lock);
    return false;
}

int rdna4_bridge_scanout_info(uint32_t *width, uint32_t *height,
                              uint32_t *pitch_bytes, uint32_t *surfaces)
{
    pthread_mutex_lock(&g_active_lock);
    struct rdna4_bridge_session *s = get_first_active_session_locked();
    if (!s || !session_has_display(s)) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENODEV;
    }

    uint32_t w = 0, h = 0, pitch = 0;
    query_live_display_mode(s, &w, &h, &pitch);

    if (width)       *width = w;
    if (height)      *height = h;
    if (pitch_bytes) *pitch_bytes = pitch;
    if (surfaces)    *surfaces = RDNA4_MAX_SCANOUT_SURFACES;
    pthread_mutex_unlock(&g_active_lock);
    return 0;
}

int rdna4_bridge_scanout(uint32_t surface, uint32_t *width, uint32_t *height,
                         uint32_t *pitch_bytes, void **cpu, size_t *len)
{
    if (surface >= RDNA4_MAX_SCANOUT_SURFACES)
        return -EINVAL;

    pthread_mutex_lock(&g_active_lock);
    struct rdna4_bridge_session *s = get_first_active_session_locked();
    if (!s || !session_has_display(s)) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENODEV;
    }

    uint32_t w = 0, h = 0, pitch = 0;
    query_live_display_mode(s, &w, &h, &pitch);
    const uint64_t needed_bytes = (((uint64_t)pitch * (uint64_t)h) + 65535ULL) & ~65535ULL;

    pthread_mutex_lock(&s->scanout_lock);
    struct rdna4_scanout_surface *sf = &s->scanouts[surface];

    /* Reallocate if mode changed and existing surface is too small or mismatched */
    if (sf->mapped && (sf->width != w || sf->height != h || sf->size < needed_bytes)) {
        if (sf->cpu_ptr)
            (void)rdna4_bridge_munmap(s, sf->mmap_token, sf->cpu_ptr, sf->size);
        if (sf->bo_handle != 0) {
            uint32_t old_h = sf->bo_handle;
            (void)rdna4_bridge_call(s, RDNA4_UC_BO_DESTROY, &old_h, sizeof(old_h), NULL, NULL);
        }
        memset(sf, 0, sizeof(*sf));
    }

    if (!sf->mapped) {
        struct rdna4_uapi_bo_create_out out;
        memset(&out, 0, sizeof(out));
        size_t out_sz = sizeof(out);
        int rc;

        if (surface == 0u) {
            rc = rdna4_bridge_call(s, RDNA4_UC_BO_GET_SCANOUT, NULL, 0, &out, &out_sz);
        } else {
            /* Allocate a distinct CPU-visible VRAM scanout BO per swapchain surface */
            struct rdna4_uapi_bo_create_in in;
            memset(&in, 0, sizeof(in));
            in.size      = needed_bytes;
            in.alignment = 65536ULL;
            in.domains   = RDNA4_DOMAIN_VRAM;
            in.flags     = RDNA4_BO_SCANOUT | RDNA4_BO_CPU_ACCESS_REQUIRED | RDNA4_BO_VRAM_CLEARED;
            rc = rdna4_bridge_call(s, RDNA4_UC_BO_CREATE, &in, sizeof(in), &out, &out_sz);
        }
        if (rc != 0) {
            pthread_mutex_unlock(&s->scanout_lock);
            pthread_mutex_unlock(&g_active_lock);
            return rc;
        }
        void *ptr = NULL;
        uint64_t map_sz = 0;
        rc = rdna4_bridge_mmap(s, out.mmap_token, &ptr, &map_sz);
        if (rc != 0) {
            uint32_t dh = out.handle;
            (void)rdna4_bridge_call(s, RDNA4_UC_BO_DESTROY, &dh, sizeof(dh), NULL, NULL);
            pthread_mutex_unlock(&s->scanout_lock);
            pthread_mutex_unlock(&g_active_lock);
            return rc;
        }
        sf->bo_handle   = out.handle;
        sf->mmap_token  = out.mmap_token;
        sf->cpu_ptr     = ptr;
        sf->size        = map_sz ? map_sz : out.allocated_size;
        sf->width       = w;
        sf->height      = h;
        sf->pitch_bytes = pitch;
        sf->mapped      = true;
    }

    if (width)       *width = sf->width;
    if (height)      *height = sf->height;
    if (pitch_bytes) *pitch_bytes = sf->pitch_bytes;
    if (cpu)         *cpu = sf->cpu_ptr;
    if (len)         *len = (size_t)sf->size;

    pthread_mutex_unlock(&s->scanout_lock);
    pthread_mutex_unlock(&g_active_lock);
    return 0;
}

int rdna4_bridge_present(uint32_t surface, int wait)
{
    if (surface >= RDNA4_MAX_SCANOUT_SURFACES)
        return -EINVAL;

    pthread_mutex_lock(&g_active_lock);
    struct rdna4_bridge_session *s = get_first_active_session_locked();
    if (!s || !session_has_display(s)) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENODEV;
    }

    pthread_mutex_lock(&s->scanout_lock);
    const struct rdna4_scanout_surface *sf = &s->scanouts[surface];
    uint32_t bo_handle = sf->mapped ? sf->bo_handle : 0u;
    uint32_t w         = sf->width;
    uint32_t h         = sf->height;
    uint32_t pitch     = sf->pitch_bytes;
    pthread_mutex_unlock(&s->scanout_lock);
    if (bo_handle == 0) {
        pthread_mutex_unlock(&g_active_lock);
        return -ENOENT;
    }

    struct rdna4_uapi_display_flip_in flip;
    memset(&flip, 0, sizeof(flip));
    flip.bo_handle    = bo_handle;
    flip.pipe_index   = 0;
    flip.width        = w;
    flip.height       = h;
    flip.stride_bytes = pitch;
    flip.format       = 0; /* BGRA8888 */
    flip.flags        = wait ? 1u : 2u; /* vsync vs immediate */

    int rc = rdna4_bridge_call(s, RDNA4_UC_DISPLAY_FLIP, &flip, sizeof(flip), NULL, NULL);
    pthread_mutex_unlock(&g_active_lock);
    return rc;
}
