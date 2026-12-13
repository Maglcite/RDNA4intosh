/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * stress_bridge.c — LANE B1 memory-safety / race stress for the Mesa RADV
 * macOS bridge (userspace/mesa-bridge):
 *   1. ac_drm_bo_alloc request validation (NULL/zero/heap-bits edge cases).
 *   2. BO lifecycle matrix across sizes (256 KiB slab-recycler threshold),
 *      heaps, alignment and GEM_CREATE flags, with CPU map/unmap refcounting.
 *   3. rdna4_bridge_slab_try_acquire/release/flush + mmap/munmap churn
 *      (the userspace BO slab recycler's cpu_ptr/mmap_token handoff).
 *   4. Multi-threaded alloc/map/unmap/free + slab traffic + slab_flush hammer.
 *
 * Run under ASan+UBSan with RDNA4_SIM=1, RDNA4_SIM_LIB=<build>/librdna4_sim.dylib,
 * RDNA4_FW_DIR=<root>/firmware/navi44. No live GPU required.
 */

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ac_apple_iokit.h"
#include "amdgpu.h"
#include "rdna4_bridge.h"

static int g_findings = 0;
static pthread_mutex_t g_findings_mu = PTHREAD_MUTEX_INITIALIZER;

static void finding(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
static void finding(const char *fmt, ...) {
    va_list ap;
    pthread_mutex_lock(&g_findings_mu);
    va_start(ap, fmt);
    fprintf(stderr, "FINDING: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    g_findings++;
    pthread_mutex_unlock(&g_findings_mu);
}

/* =========================================================================
 * 1. Request validation
 * ========================================================================= */
static void case_invalid_requests(ac_drm_device *dev) {
    ac_drm_bo bo;
    struct amdgpu_bo_alloc_request req;

    memset(&req, 0, sizeof(req));
    req.alloc_size = 4096;
    req.preferred_heap = AMDGPU_GEM_DOMAIN_GTT;

    if (ac_drm_bo_alloc(NULL, &req, &bo) != -EINVAL)
        finding("alloc(NULL dev) did not return -EINVAL");
    if (ac_drm_bo_alloc(dev, NULL, &bo) != -EINVAL)
        finding("alloc(NULL req) did not return -EINVAL");
    if (ac_drm_bo_alloc(dev, &req, NULL) != -EINVAL)
        finding("alloc(NULL out) did not return -EINVAL");

    req.alloc_size = 0;
    if (ac_drm_bo_alloc(dev, &req, &bo) != -EINVAL)
        finding("alloc(size=0) did not return -EINVAL");

    req.alloc_size = 4096;
    req.preferred_heap = 0x80000000u; /* bogus heap bit */
    if (ac_drm_bo_alloc(dev, &req, &bo) != -EINVAL)
        finding("alloc(bogus heap bits) did not return -EINVAL");

    /* map/unmap NULL edges */
    void *ptr = NULL;
    if (ac_drm_bo_cpu_map(dev, (ac_drm_bo){.abo = NULL}, &ptr) != -EINVAL)
        finding("cpu_map(NULL bo) did not return -EINVAL");
    if (ac_drm_bo_cpu_map(dev, (ac_drm_bo){.abo = NULL}, NULL) != -EINVAL)
        finding("cpu_map(NULL out) did not return -EINVAL");
    (void)ac_drm_bo_cpu_unmap(dev, (ac_drm_bo){.abo = NULL}); /* must be no-op */
}

/* =========================================================================
 * 2. Lifecycle matrix
 * ========================================================================= */
static void case_lifecycle(ac_drm_device *dev) {
    static const uint64_t sizes[] = {1, 4096, 65536, 262144 /* slab cap */,
                                     262145, 1048576};
    static const uint32_t heaps[] = {AMDGPU_GEM_DOMAIN_GTT,
                                     AMDGPU_GEM_DOMAIN_VRAM,
                                     AMDGPU_GEM_DOMAIN_VRAM | AMDGPU_GEM_DOMAIN_GTT};
    static const uint64_t aligns[] = {0, 4096, 65536};
    static const uint64_t flags[] = {
        0,
        AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
        AMDGPU_GEM_CREATE_NO_CPU_ACCESS,
        AMDGPU_GEM_CREATE_CPU_GTT_USWC,
        AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | AMDGPU_GEM_CREATE_CPU_GTT_USWC,
    };

    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        for (size_t h = 0; h < sizeof(heaps) / sizeof(heaps[0]); h++) {
            for (size_t a = 0; a < sizeof(aligns) / sizeof(aligns[0]); a++) {
                for (size_t f = 0; f < sizeof(flags) / sizeof(flags[0]); f++) {
                    struct amdgpu_bo_alloc_request req = {
                        .alloc_size = sizes[s],
                        .phys_alignment = aligns[a],
                        .preferred_heap = heaps[h],
                        .flags = flags[f],
                    };
                    ac_drm_bo bo;
                    memset(&bo, 0, sizeof(bo));
                    int rc = ac_drm_bo_alloc(dev, &req, &bo);
                    if (rc != 0) {
                        /* VRAM-only allocs may fail gracefully in sim; only
                         * flag unexpected errno-style failures */
                        if (rc != -ENOMEM && rc != -ENODEV)
                            finding("alloc(size=%" PRIu64 " heap=0x%x align=%" PRIu64
                                    " flags=0x%" PRIx64 ") rc=%d",
                                    sizes[s], heaps[h], aligns[a], flags[f], rc);
                        continue;
                    }
                    void *ptr = NULL;
                    int mrc = ac_drm_bo_cpu_map(dev, bo, &ptr);
                    if (mrc == 0 && ptr) {
                        memset(ptr, (int)(s * 7 + f), sizes[s] < 4096 ? sizes[s] : 4096);
                        /* cached mapping: second map returns same pointer */
                        void *ptr2 = NULL;
                        if (ac_drm_bo_cpu_map(dev, bo, &ptr2) == 0 && ptr2 != ptr)
                            finding("cpu_map twice returned different pointers");
                        ac_drm_bo_cpu_unmap(dev, bo);
                        ac_drm_bo_cpu_unmap(dev, bo);
                        /* over-unmap must stay harmless */
                        ac_drm_bo_cpu_unmap(dev, bo);
                    } else if (mrc != 0 &&
                               !(flags[f] & AMDGPU_GEM_CREATE_NO_CPU_ACCESS)) {
                        finding("cpu_map failed rc=%d (size=%" PRIu64 " flags=0x%" PRIx64 ")",
                                mrc, sizes[s], flags[f]);
                    }
                    uint32_t shared = 0;
                    (void)ac_drm_bo_export(dev, bo, amdgpu_bo_handle_type_kms, &shared);
                    (void)ac_drm_bo_free(dev, bo);
                }
            }
        }
    }
}

/* =========================================================================
 * 3. Slab recycler + mmap/munmap direct API
 * ========================================================================= */
static void case_slab_api(rdna4_bridge_session_t *s) {
    struct rdna4_slab_bo e;
    /* acquire from empty recycler must fail */
    memset(&e, 0, sizeof(e));
    if (rdna4_bridge_slab_try_acquire(s, 4096, 0, &e))
        finding("slab_try_acquire succeeded on empty recycler");

    /* Push a few same-size entries, then acquire: entries must round-trip */
    struct rdna4_slab_bo sent[3];
    for (int i = 0; i < 3; i++) {
        memset(&sent[i], 0, sizeof(sent[i]));
        sent[i].allocated_size = 4096;
        sent[i].domain = 2; /* GTT */
        sent[i].flags = 0;
        sent[i].handle = 0; /* handle not validated by recycler */
        sent[i].cpu_ptr = NULL;
        if (!rdna4_bridge_slab_try_release(s, &sent[i]))
            finding("slab_try_release(%d) failed", i);
    }
    /* size filter: an entry of 4096 must NOT satisfy min_size=8192 */
    if (rdna4_bridge_slab_try_acquire(s, 8192, 0, &e))
        finding("slab_try_acquire(8192) matched a 4096 entry");
    /* cacheability filter mismatch must not match either */
    if (rdna4_bridge_slab_try_acquire(s, 4096, RDNA4_BO_UNCACHED, &e))
        finding("slab_try_acquire(desired UNCACHED) matched a WB entry");

    int got = 0;
    struct rdna4_slab_bo out[3];
    while (got < 3 && rdna4_bridge_slab_try_acquire(s, 4096, 0, &out[got])) {
        if (out[got].allocated_size < 4096)
            finding("slab entry round-trip lost allocated_size");
        got++;
    }
    if (got != 3) finding("slab_try_acquire returned %d/3 entries", got);

    /* mmap/munmap churn on bogus tokens must fail cleanly (no crash) */
    void *p = NULL;
    uint64_t sz = 0;
    int rc = rdna4_bridge_mmap(s, 0xBAADF00DULL, &p, &sz);
    if (rc == 0 && p) {
        (void)rdna4_bridge_munmap(s, 0xBAADF00DULL, p, sz);
    }
    /* NULL output edges */
    if (rdna4_bridge_mmap(s, 0, NULL, &sz) == 0)
        finding("mmap(NULL out_ptr) returned success");
    if (rdna4_bridge_mmap(s, 0, &p, NULL) == 0)
        finding("mmap(NULL out_sz) returned success");

    /* release everything back and flush */
    for (int i = 0; i < got; i++) {
        if (!rdna4_bridge_slab_try_release(s, &out[i]))
            finding("slab re-release(%d) failed", i);
    }
    rdna4_bridge_slab_flush(s);
}

/* =========================================================================
 * 4. Multithreaded churn
 * ========================================================================= */
struct churn_arg {
    ac_drm_device *dev;
    rdna4_bridge_session_t *session;
    int iters;
    uint64_t seed;
    atomic_int *stop;
};

static uint64_t rnd64(uint64_t *seed) {
    uint64_t x = *seed;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *seed = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void *bo_churn_thread(void *p) {
    struct churn_arg *a = (struct churn_arg *)p;
    uint64_t seed = a->seed ? a->seed : 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < a->iters && !atomic_load(a->stop); i++) {
        uint64_t r = rnd64(&seed);
        struct amdgpu_bo_alloc_request req = {
            .alloc_size = 1 + (r % (300u * 1024u)),
            .phys_alignment = (r & 4) ? 4096 : 0,
            .preferred_heap = (r & 1) ? AMDGPU_GEM_DOMAIN_GTT
                                      : (AMDGPU_GEM_DOMAIN_VRAM | AMDGPU_GEM_DOMAIN_GTT),
            .flags = (r & 2) ? AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED : 0,
        };
        ac_drm_bo bo;
        memset(&bo, 0, sizeof(bo));
        if (ac_drm_bo_alloc(a->dev, &req, &bo) != 0) continue;
        void *ptr = NULL;
        if (ac_drm_bo_cpu_map(a->dev, bo, &ptr) == 0 && ptr) {
            volatile uint8_t *vp = (volatile uint8_t *)ptr;
            *vp = (uint8_t)r;
            (void)*vp;
            ac_drm_bo_cpu_unmap(a->dev, bo);
        }
        (void)ac_drm_bo_free(a->dev, bo);
    }
    return NULL;
}

static void *slab_churn_thread(void *p) {
    struct churn_arg *a = (struct churn_arg *)p;
    uint64_t seed = a->seed ? a->seed : 0xC2B2AE3D27D4EB4FULL;
    for (int i = 0; i < a->iters && !atomic_load(a->stop); i++) {
        struct rdna4_slab_bo e;
        if (rdna4_bridge_slab_try_acquire(a->session, 4096, 0, &e)) {
            if (e.cpu_ptr && e.cpu_map_size) {
                volatile uint8_t *vp = (volatile uint8_t *)e.cpu_ptr;
                *vp = 0xA5;
                (void)*vp;
            }
            if (e.mmap_token && !e.cpu_ptr) {
                void *p2 = NULL;
                uint64_t sz = 0;
                if (rdna4_bridge_mmap(a->session, e.mmap_token, &p2, &sz) == 0 && p2) {
                    volatile uint8_t *vp = (volatile uint8_t *)p2;
                    *vp = 0x5A;
                    (void)*vp;
                    (void)rdna4_bridge_munmap(a->session, e.mmap_token, p2, sz);
                }
            }
            (void)rdna4_bridge_slab_try_release(a->session, &e);
        } else {
            /* fabricate an entry occasionally to churn the store side */
            memset(&e, 0, sizeof(e));
            e.allocated_size = 4096;
            e.domain = 2;
            rnd64(&seed);
            (void)rdna4_bridge_slab_try_release(a->session, &e);
        }
    }
    return NULL;
}

static void *flush_thread(void *p) {
    struct churn_arg *a = (struct churn_arg *)p;
    while (!atomic_load(a->stop)) {
        rdna4_bridge_slab_flush(a->session);
        usleep(200);
    }
    return NULL;
}

static void case_multithread(ac_drm_device *dev, rdna4_bridge_session_t *s,
                             int iters) {
    enum { kBO = 4, kSlab = 3, kFlush = 1 };
    pthread_t th[kBO + kSlab + kFlush];
    struct churn_arg args[kBO + kSlab + kFlush];
    atomic_int stop = 0;

    for (int i = 0; i < kBO; i++) {
        args[i] = (struct churn_arg){dev, s, iters, 0x1000 + (uint64_t)i, &stop};
        pthread_create(&th[i], NULL, bo_churn_thread, &args[i]);
    }
    for (int i = 0; i < kSlab; i++) {
        args[kBO + i] = (struct churn_arg){dev, s, iters, 0x2000 + (uint64_t)i, &stop};
        pthread_create(&th[kBO + i], NULL, slab_churn_thread, &args[kBO + i]);
    }
    args[kBO + kSlab] = (struct churn_arg){dev, s, 0, 0, &stop};
    pthread_create(&th[kBO + kSlab], NULL, flush_thread, &args[kBO + kSlab]);

    for (int i = 0; i < kBO + kSlab; i++) pthread_join(th[i], NULL);
    atomic_store(&stop, 1);
    pthread_join(th[kBO + kSlab], NULL);

    rdna4_bridge_slab_flush(s);
}

/* ========================================================================= */

int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 400;
    printf("stress_bridge: starting (iters=%d)\n", iters);
    printf("stress_bridge: RDNA4_SIM=%s RDNA4_SIM_LIB=%s\n",
           getenv("RDNA4_SIM") ? getenv("RDNA4_SIM") : "(unset)",
           getenv("RDNA4_SIM_LIB") ? getenv("RDNA4_SIM_LIB") : "(unset)");
    fflush(stdout);

    rdna4_bridge_session_t *session = NULL;
    int rc = rdna4_bridge_open(&session);
    if (rc != 0 || !session) {
        fprintf(stderr, "FINDING: rdna4_bridge_open rc=%d (set RDNA4_SIM=1 "
                        "RDNA4_SIM_LIB=<build>/librdna4_sim.dylib)\n", rc);
        return 2;
    }
    printf("stress_bridge: session open, simulated=%d\n",
           (int)rdna4_bridge_is_simulated(session));

    uint32_t maj = 0, min = 0;
    ac_drm_device *dev = NULL;
    rc = ac_drm_device_initialize(-1, false, &maj, &min, &dev);
    if (rc != 0 || !dev) {
        fprintf(stderr, "FINDING: ac_drm_device_initialize rc=%d\n", rc);
        rdna4_bridge_close(session);
        return 2;
    }
    printf("stress_bridge: device up (uapi %u.%u)\n", maj, min);

    printf("stress_bridge: [1] invalid request validation\n");
    case_invalid_requests(dev);

    printf("stress_bridge: [2] BO lifecycle matrix\n");
    case_lifecycle(dev);

    printf("stress_bridge: [3] slab recycler + mmap/munmap API\n");
    case_slab_api(session);

    printf("stress_bridge: [4] multithreaded BO + slab churn\n");
    case_multithread(dev, session, iters);

    printf("stress_bridge: teardown\n");
    ac_drm_device_deinitialize(dev);
    rdna4_bridge_close(session);

    printf("stress_bridge: DONE — %d findings\n", g_findings);
    return g_findings ? 1 : 0;
}
