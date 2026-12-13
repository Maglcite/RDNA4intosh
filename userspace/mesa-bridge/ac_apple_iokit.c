/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Complete Mesa ac_drm_* winsys & util_sync_provider implementation for macOS
 * targeting RDNA4Core (AMD Radeon RX 9060 XT 16GB / Navi 44 / GFX1200).
 *
 * Works identically over both transports provided by rdna4_bridge.c:
 *   - Live Hardware Mode (IOKit IOServiceMatching("RDNA4Core"))
 *   - Virtual Navi 44 Silicon Simulation Mode (RDNA4_SIM=1 -> librdna4_sim.dylib)
 */

#include "ac_apple_iokit.h"
#include "ac_gpu_info.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

/* =========================================================================
 * Constants & Internal Data Structures
 * ========================================================================= */

#define RDNA4_PAGE_SIZE              4096ULL
#define RDNA4_MAX_TRACKED_BOS        16384u
#define RDNA4_MAX_TRACKED_SYNCS      4096u
#define RDNA4_VA_32BIT_START         0x0000000100000000ULL /* 4 GiB (address32_hi = 1) */
#define RDNA4_VA_32BIT_END           0x0000000200000000ULL /* 8 GiB */
#define RDNA4_VA_HIGH_START          0x0000000200000000ULL /* 8 GiB */
#define RDNA4_VA_HIGH_END            0x00003FFF00000000ULL /* < 1<<46 (PRT WA bit = 46) */
#define RDNA4_PRT_WA_CONTROL_BIT     46u

#define RDNA4_RING_MAX_INST          4u

#ifndef DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE
#define DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE (1u << 2)
#endif

/* UAPI 1.1+ zero-syscall piggybacked fence watermark (matches kernel/include/rdna4_uapi.h).
 * Safe both before and after kernel header update because completed_seqno aliases submit_time_ns
 * inside the fixed 16-byte struct rdna4_uapi_cs_submit_out. */
#ifdef RDNA4_CAP_CS_COMPLETED_SEQNO
#define RDNA4_CS_OUT_COMPLETED(o) ((o).completed_seqno)
#else
#define RDNA4_CAP_CS_COMPLETED_SEQNO      (1u << 3)
#define RDNA4_CS_FLAG_RET_COMPLETED_SEQNO (1u << 1)
#define RDNA4_CS_OUT_COMPLETED(o) ((o).submit_time_ns)
#endif

#define RDNA4_HW_MAP_RING            64u

static int bridge_debug_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("RDNA4_BRIDGE_DEBUG");
        cached = (env && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached;
}

static uint64_t monotonic_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t abs_to_rel_timeout_ns(int64_t abs_timeout_nsec)
{
    if (abs_timeout_nsec <= 0)
        return 0ULL;
    if (abs_timeout_nsec == INT64_MAX)
        return UINT64_MAX;
    uint64_t now = monotonic_now_ns();
    uint64_t target = (uint64_t)abs_timeout_nsec;
    return (target <= now) ? 0ULL : (target - now);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    if (a <= 1ULL)
        return v;
    return (v + a - 1ULL) & ~(a - 1ULL);
}

/* =========================================================================
 * Temporary submit-path profiling (RDNA4_SUBMIT_PROF=1). Zero-cost when off.
 * ========================================================================= */
static struct {
    uint64_t submits;
    uint64_t ibs;
    uint64_t kernel_batches;
    uint64_t total_ns;       /* full ac_drm_cs_submit_raw2 wall time */
    uint64_t collect_ns;     /* chunk parsing / staging */
    uint64_t bridge_ns;      /* RDNA4_UC_CS_SUBMIT transport calls (incl. lock hold) */
    uint64_t lock_ns;        /* ring_submit_lock + ring_lock hold time */
    uint64_t so_track_ns;    /* sync_track bookkeeping */
    uint64_t wait_calls, wait_fast_hits, wait_kernel;
    uint64_t signal_calls;
    uint64_t batch_sync_flag, batch_sync_flag_ns;   /* kernel submits w/ RDNA4_CS_FLAG_EMIT_MEM_SYNC */
    uint64_t batch_no_flag, batch_no_flag_ns;       /* kernel submits without it */
} g_sub_prof;

static int submit_prof_on(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("RDNA4_SUBMIT_PROF");
        cached = (env && env[0] != '\0' && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached;
}

static void submit_prof_dump(void) __attribute__((destructor));
static void submit_prof_dump(void)
{
    if (!submit_prof_on())
        return;
    fprintf(stderr,
            "[ac-apple-iokit] submits=%llu ibs=%llu kernel_batches=%llu\n"
            "  submit_raw2: total=%.3f ms (avg %.1f ns/submit)\n"
            "    collect=%.3f ms  bridge_cs_submit=%.3f ms  locks=%.3f ms  so_track=%.3f ms\n"
            "  syncobj_wait: calls=%llu fast_hits=%llu kernel=%llu\n"
            "  syncobj_signal: calls=%llu\n"
            "  kernel batches: mem_sync_flag=%llu (avg %.1f ns)  no_flag=%llu (avg %.1f ns)\n",
            (unsigned long long)g_sub_prof.submits,
            (unsigned long long)g_sub_prof.ibs,
            (unsigned long long)g_sub_prof.kernel_batches,
            (double)g_sub_prof.total_ns / 1e6,
            g_sub_prof.submits ? (double)g_sub_prof.total_ns / (double)g_sub_prof.submits : 0.0,
            (double)g_sub_prof.collect_ns / 1e6,
            (double)g_sub_prof.bridge_ns / 1e6,
            (double)g_sub_prof.lock_ns / 1e6,
            (double)g_sub_prof.so_track_ns / 1e6,
            (unsigned long long)g_sub_prof.wait_calls,
            (unsigned long long)g_sub_prof.wait_fast_hits,
            (unsigned long long)g_sub_prof.wait_kernel,
            (unsigned long long)g_sub_prof.signal_calls,
            (unsigned long long)g_sub_prof.batch_sync_flag,
            g_sub_prof.batch_sync_flag ? (double)g_sub_prof.batch_sync_flag_ns / (double)g_sub_prof.batch_sync_flag : 0.0,
            (unsigned long long)g_sub_prof.batch_no_flag,
            g_sub_prof.batch_no_flag ? (double)g_sub_prof.batch_no_flag_ns / (double)g_sub_prof.batch_no_flag : 0.0);
}

/* Sorted non-overlapping free-span VA allocator */
struct va_span {
    uint64_t start;
    uint64_t end;
};

struct va_pool {
    struct va_span *spans;
    size_t          count;
    size_t          cap;
    uint64_t        limit_start;
    uint64_t        limit_end;
};

struct amdgpu_va {
    struct ac_drm_device *dev;
    bool                  is_32bit;
    uint64_t              start;
    uint64_t              size;
};

struct amdgpu_bo {
    struct ac_drm_device *dev;
    pthread_mutex_t       map_lock;
    uint32_t              handle;
    uint32_t              domain;
    uint32_t              rdna4_flags;
    uint32_t              preferred_heap;
    uint64_t              alloc_flags;
    uint64_t              alloc_size;
    uint64_t              phys_alignment;
    uint64_t              mmap_token;
    void                 *cpu_ptr;
    uint64_t              cpu_map_size;
    uint32_t              map_refcount;
    bool                  is_userptr;
    bool                  host_readonly;
    bool                  owns_handle;
    bool                  recyclable;
    bool                  has_free_seq;
    uint64_t              free_ring_seq[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
};

struct bo_meta_entry {
    bool                      valid;
    bool                      host_readonly;
    const struct amdgpu_bo   *owner;
    struct amdgpu_bo_info     info;
};

#define RDNA4_SYNC_TRACK_RING    32u
#define RDNA4_DEFERRED_SLAB_CAP  32u

enum syncobj_track_kind {
    SO_TRACK_UNKNOWN      = 0,
    SO_TRACK_CPU_SIG      = 1,
    SO_TRACK_RING_PENDING = 2,
};

struct syncobj_pending_entry {
    uint64_t point;
    uint64_t ring_seq;
    uint64_t hw_seq;
    uint8_t  ip;
    uint8_t  inst;
    uint8_t  valid;
};

struct syncobj_track {
    /* Binary syncobj state (point == 0) */
    uint8_t  binary_state;
    uint8_t  binary_ip;
    uint8_t  binary_inst;
    uint64_t binary_ring_seq;
    uint64_t binary_hw_seq;

    /* Monotonic timeline state (point > 0): watermark + 32-entry pending ring */
    uint64_t completed_point;
    uint64_t submitted_point;
    /* Non-zero while an untracked kernel transfer to this timeline may advance it
     * beyond completed_point (UINT64_MAX while transfer ioctl is in flight). */
    uint64_t untracked_target_point;
    uint32_t ring_head;
    struct syncobj_pending_entry ring[RDNA4_SYNC_TRACK_RING];
};

struct ring_hw_seq_entry {
    uint64_t client_seq;
    uint64_t hw_seq;
};

struct deferred_slab_entry {
    struct rdna4_slab_bo slab;
    uint64_t             free_ring_seq[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
};

struct rdna4_sync_provider {
    struct util_sync_provider base;
    struct ac_drm_device     *dev;
};

struct ac_drm_device {
    int                         refcount;
    rdna4_bridge_session_t     *session;
    struct rdna4_uapi_hw_info   hw;
    struct drm_amdgpu_info_device dev_info;
    char                        marketing_name[96];

    pthread_mutex_t             va_lock;
    struct va_pool              va_32bit;
    struct va_pool              va_general;

    pthread_mutex_t             bo_lock;
    struct bo_meta_entry       *bo_meta; /* [RDNA4_MAX_TRACKED_BOS] */

    pthread_mutex_t             ring_lock;
    pthread_mutex_t             ring_submit_lock[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
    uint32_t                    ring_syncobj[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
    uint64_t                    ring_seqno[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
    uint64_t                    ring_retired_seqno[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
    uint64_t                    hw_ring_retired_seqno[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
    struct ring_hw_seq_entry    ring_hw_map[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST][RDNA4_HW_MAP_RING];
    bool                        has_cs_completed_seqno;

    pthread_mutex_t             sync_track_lock;
    struct syncobj_track       *sync_track; /* [RDNA4_MAX_TRACKED_SYNCS] */

    pthread_mutex_t             deferred_slab_lock;
    struct deferred_slab_entry  deferred_slab[RDNA4_DEFERRED_SLAB_CAP];
    uint32_t                    deferred_slab_count;

    struct rdna4_sync_provider  sync_provider;
};

static void ac_apple_drain_deferred_slab(struct ac_drm_device *dev, bool force_destroy);

/* =========================================================================
 * Device Refcounting (shared with util_sync_provider clones)
 * ========================================================================= */

static void ac_dev_ref(struct ac_drm_device *dev)
{
    __atomic_add_fetch(&dev->refcount, 1, __ATOMIC_RELAXED);
}

static void va_pool_destroy(struct va_pool *p)
{
    free(p->spans);
    p->spans = NULL;
    p->count = 0;
    p->cap   = 0;
}

static void ac_dev_unref(struct ac_drm_device *dev)
{
    if (!dev)
        return;
    if (__atomic_sub_fetch(&dev->refcount, 1, __ATOMIC_ACQ_REL) != 0)
        return;

    /* Destroy deferred slab entries and internal per-ring fence syncobjs */
    if (dev->session) {
        ac_apple_drain_deferred_slab(dev, true);
        for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
            for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++) {
                uint32_t h = dev->ring_syncobj[ip][inst];
                if (h != 0) {
                    struct rdna4_uapi_syncobj_in in;
                    struct rdna4_uapi_syncobj_out out;
                    size_t out_sz = sizeof(out);
                    memset(&in, 0, sizeof(in));
                    in.opcode = RDNA4_SYNCOBJ_DESTROY;
                    in.count = 1;
                    in.points[0].handle = h;
                    (void)rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                                            &in, sizeof(in), &out, &out_sz);
                }
            }
        }
        rdna4_bridge_close(dev->session);
        dev->session = NULL;
    }

    va_pool_destroy(&dev->va_32bit);
    va_pool_destroy(&dev->va_general);
    free(dev->bo_meta);
    free(dev->sync_track);
    for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
        for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++)
            pthread_mutex_destroy(&dev->ring_submit_lock[ip][inst]);
    }
    pthread_mutex_destroy(&dev->deferred_slab_lock);
    pthread_mutex_destroy(&dev->sync_track_lock);
    pthread_mutex_destroy(&dev->ring_lock);
    pthread_mutex_destroy(&dev->bo_lock);
    pthread_mutex_destroy(&dev->va_lock);
    free(dev);
}

/* =========================================================================
 * Userspace VA Range Allocator (Free-Span List with Coalescing)
 * ========================================================================= */

static int va_pool_init(struct va_pool *p, uint64_t start, uint64_t end)
{
    p->cap = 64;
    p->spans = (struct va_span *)calloc(p->cap, sizeof(*p->spans));
    if (!p->spans)
        return -ENOMEM;
    p->spans[0].start = start;
    p->spans[0].end   = end;
    p->count = 1;
    p->limit_start = start;
    p->limit_end   = end;
    return 0;
}

static int va_pool_ensure_cap(struct va_pool *p, size_t needed)
{
    if (needed <= p->cap)
        return 0;
    size_t new_cap = p->cap ? (p->cap * 2) : 64;
    while (new_cap < needed)
        new_cap *= 2;
    struct va_span *ns = (struct va_span *)realloc(p->spans, new_cap * sizeof(*ns));
    if (!ns)
        return -ENOMEM;
    p->spans = ns;
    p->cap = new_cap;
    return 0;
}

static int va_pool_alloc(struct va_pool *p, uint64_t size, uint64_t align,
                         uint64_t fixed_addr, uint64_t *out_addr)
{
    if (size == 0 || size > UINT64_MAX - (RDNA4_PAGE_SIZE - 1ULL))
        return -EINVAL;
    if (fixed_addr != 0 && (fixed_addr & (RDNA4_PAGE_SIZE - 1ULL)) != 0ULL)
        return -EINVAL;
    size = align_up_u64(size, RDNA4_PAGE_SIZE);
    if (align < RDNA4_PAGE_SIZE)
        align = RDNA4_PAGE_SIZE;

    for (size_t i = 0; i < p->count; i++) {
        uint64_t s = p->spans[i].start;
        uint64_t e = p->spans[i].end;
        uint64_t cand;

        if (fixed_addr != 0) {
            if (fixed_addr < s || fixed_addr >= e)
                continue;
            cand = fixed_addr;
        } else {
            cand = align_up_u64(s, align);
        }

        if (cand < s || cand > e || (e - cand) < size)
            continue;

        uint64_t cand_end = cand + size;
        if (cand == s && cand_end == e) {
            /* Consume entire span */
            memmove(&p->spans[i], &p->spans[i + 1], (p->count - i - 1) * sizeof(*p->spans));
            p->count--;
        } else if (cand == s) {
            p->spans[i].start = cand_end;
        } else if (cand_end == e) {
            p->spans[i].end = cand;
        } else {
            /* Split span into [s, cand) and [cand_end, e) */
            if (va_pool_ensure_cap(p, p->count + 1) != 0)
                return -ENOMEM;
            memmove(&p->spans[i + 2], &p->spans[i + 1], (p->count - i - 1) * sizeof(*p->spans));
            p->spans[i].end = cand;
            p->spans[i + 1].start = cand_end;
            p->spans[i + 1].end = e;
            p->count++;
        }

        *out_addr = cand;
        return 0;
    }

    return -ENOMEM;
}

static void va_pool_free(struct va_pool *p, uint64_t start, uint64_t size)
{
    if (size == 0 || (start & (RDNA4_PAGE_SIZE - 1ULL)) != 0ULL)
        return;
    if (size > UINT64_MAX - (RDNA4_PAGE_SIZE - 1ULL))
        return;
    size = align_up_u64(size, RDNA4_PAGE_SIZE);
    if (start > UINT64_MAX - size)
        return;
    uint64_t end = start + size;

    /* Clamp/reject spans outside pool bounds */
    if (start < p->limit_start || end > p->limit_end)
        return;

    /* Find first span with span.end >= start */
    size_t idx = 0;
    while (idx < p->count && p->spans[idx].end < start)
        idx++;

    /* Reject duplicate free or coalesce overlapping/adjacent spans cleanly */
    if (idx < p->count && p->spans[idx].start <= end) {
        if (p->spans[idx].start <= start && p->spans[idx].end >= end)
            return;
        if (start < p->spans[idx].start)
            p->spans[idx].start = start;
        if (end > p->spans[idx].end)
            p->spans[idx].end = end;

        size_t next = idx + 1;
        while (next < p->count && p->spans[next].start <= p->spans[idx].end) {
            if (p->spans[next].end > p->spans[idx].end)
                p->spans[idx].end = p->spans[next].end;
            next++;
        }
        if (next > idx + 1) {
            memmove(&p->spans[idx + 1], &p->spans[next],
                    (p->count - next) * sizeof(*p->spans));
            p->count -= (next - (idx + 1));
        }
        return;
    }

    /* Strictly disjoint and non-adjacent: insert [start, end) at idx */
    if (va_pool_ensure_cap(p, p->count + 1) != 0)
        return;
    memmove(&p->spans[idx + 1], &p->spans[idx], (p->count - idx) * sizeof(*p->spans));
    p->spans[idx].start = start;
    p->spans[idx].end   = end;
    p->count++;
}

/* =========================================================================
 * Syncobj & util_sync_provider Implementation (with Userspace Fence Watermark)
 * ========================================================================= */

static void note_ring_retired(struct ac_drm_device *dev, uint32_t ip, uint32_t inst, uint64_t seq)
{
    if (!dev || ip >= RDNA4_HW_IP_COUNT || inst >= RDNA4_RING_MAX_INST || seq == 0)
        return;
    uint64_t cur = __atomic_load_n(&dev->ring_retired_seqno[ip][inst], __ATOMIC_RELAXED);
    while (seq > cur &&
           !__atomic_compare_exchange_n(&dev->ring_retired_seqno[ip][inst], &cur, seq,
                                        false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
        ;
}

static void note_ring_hw_retired(struct ac_drm_device *dev, uint32_t ip, uint32_t inst, uint64_t hw_seq)
{
    if (!dev || ip >= RDNA4_HW_IP_COUNT || inst >= RDNA4_RING_MAX_INST || hw_seq == 0)
        return;
    uint64_t cur = __atomic_load_n(&dev->hw_ring_retired_seqno[ip][inst], __ATOMIC_RELAXED);
    while (hw_seq > cur &&
           !__atomic_compare_exchange_n(&dev->hw_ring_retired_seqno[ip][inst], &cur, hw_seq,
                                        false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
        ;
}

/* Must be called while holding dev->ring_submit_lock[ip][inst].
 * Advances hw_ring_retired_seqno and promotes any committed client seqnos whose
 * kernel hw_seqno has retired into ring_retired_seqno (powering sync_track,
 * bo_cache, deferred_slab, bo_wait_for_idle, and cs_query_fence_status). */
static void note_ring_hw_retired_locked(struct ac_drm_device *dev, uint32_t ip, uint32_t inst,
                                        uint64_t hw_seq)
{
    if (!dev || ip >= RDNA4_HW_IP_COUNT || inst >= RDNA4_RING_MAX_INST || hw_seq == 0)
        return;
    note_ring_hw_retired(dev, ip, inst, hw_seq);
    uint64_t max_client = 0;
    const struct ring_hw_seq_entry *map = dev->ring_hw_map[ip][inst];
    for (uint32_t k = 0; k < RDNA4_HW_MAP_RING; k++) {
        if (map[k].hw_seq > 0 && map[k].hw_seq <= hw_seq && map[k].client_seq > max_client)
            max_client = map[k].client_seq;
    }
    if (max_client > 0)
        note_ring_retired(dev, ip, inst, max_client);
}

static void sync_track_clear(struct ac_drm_device *dev, uint32_t handle)
{
    if (!dev || !dev->sync_track || handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
        return;
    pthread_mutex_lock(&dev->sync_track_lock);
    memset(&dev->sync_track[handle], 0, sizeof(dev->sync_track[handle]));
    pthread_mutex_unlock(&dev->sync_track_lock);
}

static void sync_track_advance_retired_locked(struct ac_drm_device *dev, struct syncobj_track *t)
{
    for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
        struct syncobj_pending_entry *e = &t->ring[k];
        if (!e->valid)
            continue;
        uint64_t retired    = __atomic_load_n(&dev->ring_retired_seqno[e->ip][e->inst], __ATOMIC_ACQUIRE);
        uint64_t hw_retired = __atomic_load_n(&dev->hw_ring_retired_seqno[e->ip][e->inst], __ATOMIC_ACQUIRE);
        if (e->ring_seq <= retired || (e->hw_seq > 0 && e->hw_seq <= hw_retired)) {
            if (e->ring_seq > retired)
                note_ring_retired(dev, e->ip, e->inst, e->ring_seq);
            if (e->point > t->completed_point)
                t->completed_point = e->point;
            e->valid = 0;
        }
    }
}

static void sync_track_retire_up_to_locked(struct ac_drm_device *dev, struct syncobj_track *t, uint64_t completed_pt)
{
    if (completed_pt == 0)
        return;
    if (completed_pt > t->completed_point)
        t->completed_point = completed_pt;
    if (t->untracked_target_point != 0 && t->completed_point >= t->untracked_target_point)
        t->untracked_target_point = 0;
    if (t->untracked_target_point == 0 && completed_pt > t->submitted_point)
        t->submitted_point = completed_pt;
    for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
        struct syncobj_pending_entry *e = &t->ring[k];
        if (e->valid && e->point > 0 && e->point <= completed_pt) {
            note_ring_retired(dev, e->ip, e->inst, e->ring_seq);
            if (e->hw_seq > 0)
                note_ring_hw_retired(dev, e->ip, e->inst, e->hw_seq);
            e->valid = 0;
        }
    }
}

/* Pre-CPU-signal invalidation: clear pending GPU ring entries BEFORE issuing
 * RDNA4_SYNCOBJ_SIGNAL so a concurrent waiter waking on the CPU signal can never
 * falsely retire an in-flight GPU ring seqno (preventing premature BO recycling). */
static void sync_track_invalidate_pending(struct ac_drm_device *dev, uint32_t handle, uint64_t point)
{
    if (!dev || !dev->sync_track || handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
        return;
    pthread_mutex_lock(&dev->sync_track_lock);
    struct syncobj_track *t = &dev->sync_track[handle];
    if (point == 0) {
        t->binary_state    = SO_TRACK_UNKNOWN;
        t->binary_ring_seq = 0;
        t->binary_hw_seq   = 0;
    } else {
        for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
            if (t->ring[k].valid && t->ring[k].point > 0 && t->ring[k].point <= point)
                t->ring[k].valid = 0;
        }
    }
    pthread_mutex_unlock(&dev->sync_track_lock);
}

static void sync_track_set_cpu_sig(struct ac_drm_device *dev, uint32_t handle, uint64_t point)
{
    if (!dev || !dev->sync_track || handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
        return;
    pthread_mutex_lock(&dev->sync_track_lock);
    struct syncobj_track *t = &dev->sync_track[handle];
    if (point == 0) {
        t->binary_state    = SO_TRACK_CPU_SIG;
        t->binary_ring_seq = 0;
        t->binary_hw_seq   = 0;
    } else {
        if (point > t->completed_point)
            t->completed_point = point;
        if (t->untracked_target_point != 0 && t->completed_point >= t->untracked_target_point)
            t->untracked_target_point = 0;
        if (point > t->submitted_point)
            t->submitted_point = point;
        for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
            if (t->ring[k].valid && t->ring[k].point <= point)
                t->ring[k].valid = 0;
        }
    }
    pthread_mutex_unlock(&dev->sync_track_lock);
}

/* Batched pre-submit invalidation: clear binary payloads (which get replaced
 * on signal) while preserving monotonic timeline watermarks and in-flight rings. */
static void sync_track_clear_many(struct ac_drm_device *dev,
                                  const struct rdna4_uapi_syncobj_point *pts, uint32_t count)
{
    if (!dev || !dev->sync_track || count == 0)
        return;
    pthread_mutex_lock(&dev->sync_track_lock);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t handle = pts[i].handle;
        if (handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
            continue;
        if (pts[i].point == 0) {
            dev->sync_track[handle].binary_state    = SO_TRACK_UNKNOWN;
            dev->sync_track[handle].binary_ring_seq = 0;
            dev->sync_track[handle].binary_hw_seq   = 0;
        }
    }
    pthread_mutex_unlock(&dev->sync_track_lock);
}

static void sync_track_set_ring_pending_many(struct ac_drm_device *dev,
                                             const struct rdna4_uapi_syncobj_point *pts, uint32_t count,
                                             uint32_t ip, uint32_t inst, uint64_t ring_seq,
                                             uint64_t hw_seq)
{
    if (!dev || !dev->sync_track || count == 0 || ring_seq == 0)
        return;
    if (ip >= RDNA4_HW_IP_COUNT || inst >= RDNA4_RING_MAX_INST)
        return;
    pthread_mutex_lock(&dev->sync_track_lock);
    for (uint32_t i = 0; i < count; i++) {
        uint32_t handle = pts[i].handle;
        if (handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
            continue;
        struct syncobj_track *t = &dev->sync_track[handle];
        uint64_t pt = pts[i].point;
        if (pt == 0) {
            t->binary_state    = SO_TRACK_RING_PENDING;
            t->binary_ip       = (uint8_t)ip;
            t->binary_inst     = (uint8_t)inst;
            t->binary_ring_seq = ring_seq;
            t->binary_hw_seq   = hw_seq;
        } else {
            if (pt > t->submitted_point)
                t->submitted_point = pt;
            /* Reap retired slots first and prefer an empty slot before overwriting */
            sync_track_advance_retired_locked(dev, t);
            uint32_t slot = RDNA4_SYNC_TRACK_RING;
            for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
                if (!t->ring[k].valid) {
                    slot = k;
                    break;
                }
            }
            if (slot == RDNA4_SYNC_TRACK_RING) {
                slot = t->ring_head++ & (RDNA4_SYNC_TRACK_RING - 1u);
            }
            t->ring[slot].point    = pt;
            t->ring[slot].ring_seq = ring_seq;
            t->ring[slot].hw_seq   = hw_seq;
            t->ring[slot].ip       = (uint8_t)ip;
            t->ring[slot].inst     = (uint8_t)inst;
            t->ring[slot].valid    = 1;
        }
    }
    pthread_mutex_unlock(&dev->sync_track_lock);
}

static bool sync_track_is_done_locked(struct ac_drm_device *dev, uint32_t handle, uint64_t req_point)
{
    if (!dev->sync_track || handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
        return false;
    struct syncobj_track *t = &dev->sync_track[handle];
    if (req_point == 0) {
        if (t->binary_state == SO_TRACK_CPU_SIG)
            return true;
        if (t->binary_state == SO_TRACK_RING_PENDING) {
            uint64_t retired    = __atomic_load_n(&dev->ring_retired_seqno[t->binary_ip][t->binary_inst],
                                                  __ATOMIC_ACQUIRE);
            uint64_t hw_retired = __atomic_load_n(&dev->hw_ring_retired_seqno[t->binary_ip][t->binary_inst],
                                                  __ATOMIC_ACQUIRE);
            if (t->binary_ring_seq <= retired || (t->binary_hw_seq > 0 && t->binary_hw_seq <= hw_retired)) {
                if (t->binary_ring_seq > retired)
                    note_ring_retired(dev, t->binary_ip, t->binary_inst, t->binary_ring_seq);
                t->binary_state    = SO_TRACK_CPU_SIG;
                t->binary_ring_seq = 0;
                t->binary_hw_seq   = 0;
                return true;
            }
        }
        return false;
    }
    if (t->completed_point >= req_point)
        return true;
    sync_track_advance_retired_locked(dev, t);
    return t->completed_point >= req_point;
}

static bool sync_track_is_available_locked(struct ac_drm_device *dev, uint32_t handle, uint64_t req_point)
{
    if (!dev->sync_track || handle == 0 || handle >= RDNA4_MAX_TRACKED_SYNCS)
        return false;
    struct syncobj_track *t = &dev->sync_track[handle];
    if (req_point == 0)
        return t->binary_state == SO_TRACK_CPU_SIG || t->binary_state == SO_TRACK_RING_PENDING;
    return t->submitted_point >= req_point || t->completed_point >= req_point;
}

static int rdna4_syncobj_create_raw(struct ac_drm_device *dev, uint32_t flags, uint32_t *handle)
{
    struct rdna4_uapi_syncobj_in in;
    struct rdna4_uapi_syncobj_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));

    in.opcode = RDNA4_SYNCOBJ_CREATE;
    in.flags  = (flags & DRM_SYNCOBJ_CREATE_SIGNALED) ? (1u << 1) : 0u;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0) {
        errno = -rc;
        return -1;
    }
    *handle = out.handle;
    if (flags & DRM_SYNCOBJ_CREATE_SIGNALED)
        sync_track_set_cpu_sig(dev, out.handle, 0ULL);
    else
        sync_track_clear(dev, out.handle);
    return 0;
}

static int rdna4_syncobj_destroy_raw(struct ac_drm_device *dev, uint32_t handle)
{
    sync_track_clear(dev, handle);

    struct rdna4_uapi_syncobj_in in;
    struct rdna4_uapi_syncobj_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    in.opcode = RDNA4_SYNCOBJ_DESTROY;
    in.count  = 1;
    in.points[0].handle = handle;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0) {
        errno = -rc;
        return -1;
    }
    return 0;
}

static int rdna4_syncobj_wait_impl(struct ac_drm_device *dev,
                                   uint32_t *handles,
                                   uint64_t *points,
                                   unsigned num_handles,
                                   int64_t abs_timeout_nsec,
                                   unsigned flags,
                                   uint32_t *first_signaled)
{
    if (num_handles == 0)
        return 0;

    const bool prof = submit_prof_on() != 0;
    if (prof)
        g_sub_prof.wait_calls++;

    const bool wait_all       = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) != 0;
    const bool wait_available = (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0;

    /* Userspace watermark fast-path: zero IOKit traps for already-retired (or submitted,
     * for WAIT_AVAILABLE) fences */
    if (dev->sync_track) {
        unsigned done_cnt = 0;
        int first_idx = -1;
        pthread_mutex_lock(&dev->sync_track_lock);
        for (unsigned i = 0; i < num_handles; i++) {
            uint64_t req_pt = points ? points[i] : 0ULL;
            bool ready = wait_available
                             ? sync_track_is_available_locked(dev, handles[i], req_pt)
                             : sync_track_is_done_locked(dev, handles[i], req_pt);
            if (ready) {
                done_cnt++;
                if (first_idx < 0)
                    first_idx = (int)i;
                if (!wait_all)
                    break;
            } else if (wait_all) {
                break;
            }
        }
        pthread_mutex_unlock(&dev->sync_track_lock);
        if (wait_all ? (done_cnt == num_handles) : (first_idx >= 0)) {
            if (first_signaled)
                *first_signaled = (first_idx >= 0) ? (uint32_t)first_idx : 0u;
            if (prof)
                g_sub_prof.wait_fast_hits++;
            return 0;
        }
    }
    if (prof)
        g_sub_prof.wait_kernel++;

    const uint64_t rel_timeout_ns = abs_to_rel_timeout_ns(abs_timeout_nsec);

    if (num_handles <= RDNA4_CS_MAX_SYNCOBJS) {
        struct rdna4_uapi_syncobj_in in;
        struct rdna4_uapi_syncobj_out out;
        size_t out_sz = sizeof(out);
        memset(&in, 0, sizeof(in));
        memset(&out, 0, sizeof(out));

        in.opcode     = RDNA4_SYNCOBJ_WAIT;
        in.count      = num_handles;
        in.flags      = (wait_all ? RDNA4_SYNCOBJ_FLAG_WAIT_ALL : 0u) |
                        (wait_available ? RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE : 0u);
        in.timeout_ns = rel_timeout_ns;
        for (unsigned i = 0; i < num_handles; i++) {
            in.points[i].handle = handles[i];
            in.points[i].point  = points ? points[i] : 0ULL;
        }

        int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                                   &in, sizeof(in), &out, &out_sz);
        if (rc == 0) {
            /* Advance per-ring retired high-water marks ONLY from completion waits
             * (WAIT_AVAILABLE succeeds as soon as a fence is submitted, not retired). */
            if (dev->sync_track && !wait_available) {
                pthread_mutex_lock(&dev->sync_track_lock);
                for (unsigned i = 0; i < num_handles; i++) {
                    if (!wait_all && i != out.handle)
                        continue;
                    uint32_t h = handles[i];
                    uint64_t req_pt = points ? points[i] : 0ULL;
                    if (h > 0 && h < RDNA4_MAX_TRACKED_SYNCS) {
                        struct syncobj_track *t = &dev->sync_track[h];
                        if (req_pt == 0) {
                            if (t->binary_state == SO_TRACK_RING_PENDING) {
                                note_ring_retired(dev, t->binary_ip, t->binary_inst, t->binary_ring_seq);
                                if (t->binary_hw_seq > 0)
                                    note_ring_hw_retired(dev, t->binary_ip, t->binary_inst, t->binary_hw_seq);
                                t->binary_state    = SO_TRACK_CPU_SIG;
                                t->binary_ring_seq = 0;
                                t->binary_hw_seq   = 0;
                            }
                        } else {
                            sync_track_retire_up_to_locked(dev, t, req_pt);
                        }
                    }
                }
                pthread_mutex_unlock(&dev->sync_track_lock);
            }
            if (first_signaled)
                *first_signaled = out.handle;
            return 0;
        }
        if (rc == -ETIMEDOUT || rc == -60) {
            errno = ETIME;
        } else {
            /* Propagate kernel ring reset/hang/disconnect errors immediately (never
             * mask as ETIME or retry) so RADV surfaces wait failure instead of hanging. */
            if (bridge_debug_enabled()) {
                fprintf(stderr, "rdna4-bridge: SYNCOBJ_WAIT count=%u failed: rc=%d\n",
                        num_handles, rc);
            }
            errno = (rc < 0) ? -rc : EIO;
        }
        return -1;
    }

    /* Multi-chunk wait when num_handles > 16 */
    if (wait_all) {
        uint64_t deadline = (abs_timeout_nsec == INT64_MAX) ? UINT64_MAX :
                            (abs_timeout_nsec <= 0 ? 0ULL : (uint64_t)abs_timeout_nsec);
        for (unsigned off = 0; off < num_handles; off += RDNA4_CS_MAX_SYNCOBJS) {
            unsigned chunk = num_handles - off;
            if (chunk > RDNA4_CS_MAX_SYNCOBJS)
                chunk = RDNA4_CS_MAX_SYNCOBJS;
            int64_t sub_abs = (deadline == UINT64_MAX) ? INT64_MAX : (int64_t)deadline;
            int r = rdna4_syncobj_wait_impl(dev, handles + off,
                                            points ? (points + off) : NULL,
                                            chunk, sub_abs, flags, NULL);
            if (r != 0)
                return r;
        }
        if (first_signaled)
            *first_signaled = 0;
        return 0;
    } else {
        uint64_t deadline = (abs_timeout_nsec == INT64_MAX) ? UINT64_MAX :
                            (abs_timeout_nsec <= 0 ? 0ULL : (uint64_t)abs_timeout_nsec);
        for (;;) {
            for (unsigned off = 0; off < num_handles; off += RDNA4_CS_MAX_SYNCOBJS) {
                unsigned chunk = num_handles - off;
                if (chunk > RDNA4_CS_MAX_SYNCOBJS)
                    chunk = RDNA4_CS_MAX_SYNCOBJS;
                uint32_t local_idx = 0;
                int r = rdna4_syncobj_wait_impl(dev, handles + off,
                                                points ? (points + off) : NULL,
                                                chunk, 0, flags & ~DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                                &local_idx);
                if (r == 0) {
                    if (first_signaled)
                        *first_signaled = off + local_idx;
                    return 0;
                }
                if (errno != ETIME)
                    return r;
            }
            if (deadline == 0 || monotonic_now_ns() >= deadline) {
                errno = ETIME;
                return -1;
            }
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 100000 }; /* 100 us */
            nanosleep(&ts, NULL);
        }
    }
}

static int rdna4_syncobj_signal_impl(struct ac_drm_device *dev,
                                     const uint32_t *handles,
                                     const uint64_t *points,
                                     uint32_t count)
{
    for (uint32_t off = 0; off < count; off += RDNA4_CS_MAX_SYNCOBJS) {
        uint32_t chunk = count - off;
        if (chunk > RDNA4_CS_MAX_SYNCOBJS)
            chunk = RDNA4_CS_MAX_SYNCOBJS;

        struct rdna4_uapi_syncobj_in in;
        struct rdna4_uapi_syncobj_out out;
        size_t out_sz = sizeof(out);
        memset(&in, 0, sizeof(in));
        in.opcode = RDNA4_SYNCOBJ_SIGNAL;
        in.count  = chunk;
        for (uint32_t i = 0; i < chunk; i++) {
            in.points[i].handle = handles[off + i];
            in.points[i].point  = points ? points[off + i] : 0ULL;
            /* Invalidate any GPU ring_seq entries <= signaled point BEFORE the kernel
             * CPU signal becomes visible to concurrent waiters/queriers. */
            sync_track_invalidate_pending(dev, handles[off + i], points ? points[off + i] : 0ULL);
        }
        int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                                   &in, sizeof(in), &out, &out_sz);
        if (rc != 0) {
            errno = -rc;
            return -1;
        }
        for (uint32_t i = 0; i < chunk; i++) {
            sync_track_set_cpu_sig(dev, handles[off + i], points ? points[off + i] : 0ULL);
        }
    }
    return 0;
}

static int rdna4_syncobj_reset_impl(struct ac_drm_device *dev,
                                    const uint32_t *handles,
                                    uint32_t count)
{
    for (uint32_t i = 0; i < count; i++)
        sync_track_clear(dev, handles[i]);

    for (uint32_t off = 0; off < count; off += RDNA4_CS_MAX_SYNCOBJS) {
        uint32_t chunk = count - off;
        if (chunk > RDNA4_CS_MAX_SYNCOBJS)
            chunk = RDNA4_CS_MAX_SYNCOBJS;

        struct rdna4_uapi_syncobj_in in;
        struct rdna4_uapi_syncobj_out out;
        size_t out_sz = sizeof(out);
        memset(&in, 0, sizeof(in));
        in.opcode = RDNA4_SYNCOBJ_RESET;
        in.count  = chunk;
        for (uint32_t i = 0; i < chunk; i++)
            in.points[i].handle = handles[off + i];

        int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                                   &in, sizeof(in), &out, &out_sz);
        if (rc != 0) {
            errno = -rc;
            return -1;
        }
    }
    return 0;
}

static int rdna4_syncobj_query_impl(struct ac_drm_device *dev,
                                    uint32_t *handles,
                                    uint64_t *points,
                                    uint32_t count)
{
    for (uint32_t i = 0; i < count; i++) {
        uint32_t h = handles[i];
        /* Userspace fast-path: if all tracked submissions on this timeline have
         * already retired via ring_retired_seqno, answer with zero IOKit traps. */
        if (dev->sync_track && h > 0 && h < RDNA4_MAX_TRACKED_SYNCS) {
            bool hit = false;
            uint64_t val = 0;
            pthread_mutex_lock(&dev->sync_track_lock);
            struct syncobj_track *t = &dev->sync_track[h];
            sync_track_advance_retired_locked(dev, t);
            if (t->untracked_target_point == 0 &&
                t->completed_point > 0 && t->submitted_point == t->completed_point) {
                bool any_pending = false;
                for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++) {
                    if (t->ring[k].valid && t->ring[k].point > t->completed_point) {
                        any_pending = true;
                        break;
                    }
                }
                if (!any_pending) {
                    val = t->completed_point;
                    hit = true;
                }
            }
            pthread_mutex_unlock(&dev->sync_track_lock);
            if (hit) {
                points[i] = val;
                continue;
            }
        }

        struct rdna4_uapi_syncobj_in in;
        struct rdna4_uapi_syncobj_out out;
        size_t out_sz = sizeof(out);
        memset(&in, 0, sizeof(in));
        memset(&out, 0, sizeof(out));
        in.opcode = RDNA4_SYNCOBJ_QUERY;
        in.count  = 1;
        in.points[0].handle = h;

        int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                                   &in, sizeof(in), &out, &out_sz);
        if (rc != 0) {
            errno = -rc;
            return -1;
        }
        points[i] = out.value;
        if (dev->sync_track && h > 0 && h < RDNA4_MAX_TRACKED_SYNCS && out.value > 0) {
            pthread_mutex_lock(&dev->sync_track_lock);
            sync_track_retire_up_to_locked(dev, &dev->sync_track[h], out.value);
            pthread_mutex_unlock(&dev->sync_track_lock);
        }
    }
    return 0;
}

static int rdna4_syncobj_transfer_impl(struct ac_drm_device *dev,
                                       uint32_t dst_handle, uint64_t dst_point,
                                       uint32_t src_handle, uint64_t src_point,
                                       uint32_t flags)
{
    if (src_handle == 0) {
        if (dst_point == 0)
            return rdna4_syncobj_reset_impl(dev, &dst_handle, 1);
        return 0;
    }

    /* Before async kernel transfer: clear binary state or mark timeline untracked-pending
     * so concurrent SYNCOBJ_QUERY calls never cache a stale pre-transfer value. */
    if (dst_point == 0) {
        sync_track_clear(dev, dst_handle);
    } else if (dev->sync_track && dst_handle > 0 && dst_handle < RDNA4_MAX_TRACKED_SYNCS) {
        pthread_mutex_lock(&dev->sync_track_lock);
        struct syncobj_track *t = &dev->sync_track[dst_handle];
        for (uint32_t k = 0; k < RDNA4_SYNC_TRACK_RING; k++)
            t->ring[k].valid = 0;
        t->untracked_target_point = UINT64_MAX;
        pthread_mutex_unlock(&dev->sync_track_lock);
    }

    /* Asynchronous kernel payload transfer (never blocks calling thread!) */
    struct rdna4_uapi_syncobj_in in;
    struct rdna4_uapi_syncobj_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));

    in.opcode           = RDNA4_SYNCOBJ_TRANSFER;
    in.count            = 2u;
    in.flags            = flags;
    in.points[0].handle = src_handle;
    in.points[0].point  = src_point;
    in.points[1].handle = dst_handle;
    in.points[1].point  = dst_point;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SYNCOBJ_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0) {
        errno = -rc;
        return -1;
    }
    if (dst_point > 0 && dev->sync_track && dst_handle > 0 && dst_handle < RDNA4_MAX_TRACKED_SYNCS) {
        pthread_mutex_lock(&dev->sync_track_lock);
        struct syncobj_track *t = &dev->sync_track[dst_handle];
        if (dst_point > t->submitted_point)
            t->submitted_point = dst_point;
        if (t->completed_point >= dst_point) {
            if (t->untracked_target_point == UINT64_MAX)
                t->untracked_target_point = 0;
        } else if (t->untracked_target_point == UINT64_MAX || dst_point > t->untracked_target_point) {
            t->untracked_target_point = dst_point;
        }
        pthread_mutex_unlock(&dev->sync_track_lock);
    }
    return 0;
}

/* util_sync_provider callbacks */
static struct ac_drm_device *sp_dev(struct util_sync_provider *p)
{
    return ((struct rdna4_sync_provider *)p)->dev;
}

static int sp_create(struct util_sync_provider *p, uint32_t flags, uint32_t *handle)
{
    return rdna4_syncobj_create_raw(sp_dev(p), flags, handle);
}

static int sp_destroy(struct util_sync_provider *p, uint32_t handle)
{
    return rdna4_syncobj_destroy_raw(sp_dev(p), handle);
}

static int sp_handle_to_fd(struct util_sync_provider *p, uint32_t handle, int *out_obj_fd)
{
    (void)p; (void)handle; (void)out_obj_fd;
    errno = ENOTSUP;
    return -1;
}

static int sp_fd_to_handle(struct util_sync_provider *p, int obj_fd, uint32_t *handle)
{
    (void)p; (void)obj_fd; (void)handle;
    errno = ENOTSUP;
    return -1;
}

static int sp_import_sync_file(struct util_sync_provider *p, uint32_t handle, int sync_file_fd)
{
    (void)p; (void)handle; (void)sync_file_fd;
    errno = ENOTSUP;
    return -1;
}

static int sp_export_sync_file(struct util_sync_provider *p, uint32_t handle, int *out_sync_file_fd)
{
    (void)p; (void)handle; (void)out_sync_file_fd;
    errno = ENOTSUP;
    return -1;
}

static int sp_wait(struct util_sync_provider *p, uint32_t *handles, unsigned num_handles,
                   int64_t timeout_nsec, unsigned flags, uint32_t *first_signaled)
{
    return rdna4_syncobj_wait_impl(sp_dev(p), handles, NULL, num_handles,
                                   timeout_nsec, flags, first_signaled);
}

static int sp_reset(struct util_sync_provider *p, const uint32_t *handles, uint32_t handle_count)
{
    return rdna4_syncobj_reset_impl(sp_dev(p), handles, handle_count);
}

static int sp_signal(struct util_sync_provider *p, const uint32_t *handles, uint32_t handle_count)
{
    return rdna4_syncobj_signal_impl(sp_dev(p), handles, NULL, handle_count);
}

static int sp_timeline_signal(struct util_sync_provider *p, const uint32_t *handles,
                              uint64_t *points, uint32_t handle_count)
{
    return rdna4_syncobj_signal_impl(sp_dev(p), handles, points, handle_count);
}

static int sp_timeline_wait(struct util_sync_provider *p, uint32_t *handles, uint64_t *points,
                            unsigned num_handles, int64_t timeout_nsec, unsigned flags,
                            uint32_t *first_signaled)
{
    return rdna4_syncobj_wait_impl(sp_dev(p), handles, points, num_handles,
                                   timeout_nsec, flags, first_signaled);
}

static int sp_query(struct util_sync_provider *p, uint32_t *handles, uint64_t *points,
                    uint32_t handle_count, uint32_t flags)
{
    (void)flags;
    return rdna4_syncobj_query_impl(sp_dev(p), handles, points, handle_count);
}

static int sp_transfer(struct util_sync_provider *p, uint32_t dst_handle, uint64_t dst_point,
                       uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
    return rdna4_syncobj_transfer_impl(sp_dev(p), dst_handle, dst_point,
                                       src_handle, src_point, flags);
}

static void sp_finalize(struct util_sync_provider *p)
{
    struct rdna4_sync_provider *sp = (struct rdna4_sync_provider *)p;
    struct ac_drm_device *dev = sp->dev;
    /* Clones are heap-allocated; the embedded sync_provider lives inside dev */
    if (sp != &dev->sync_provider)
        free(sp);
    ac_dev_unref(dev);
}

static struct util_sync_provider *sp_clone(struct util_sync_provider *p)
{
    struct rdna4_sync_provider *src = (struct rdna4_sync_provider *)p;
    struct rdna4_sync_provider *dst =
        (struct rdna4_sync_provider *)malloc(sizeof(*dst));
    if (!dst)
        return NULL;
    *dst = *src;
    ac_dev_ref(dst->dev);
    return &dst->base;
}

static void init_sync_provider(struct ac_drm_device *dev)
{
    struct rdna4_sync_provider *sp = &dev->sync_provider;
    memset(sp, 0, sizeof(*sp));
    sp->dev                   = dev;
    sp->base.create           = sp_create;
    sp->base.destroy          = sp_destroy;
    sp->base.handle_to_fd     = sp_handle_to_fd;
    sp->base.fd_to_handle     = sp_fd_to_handle;
    sp->base.import_sync_file = sp_import_sync_file;
    sp->base.export_sync_file = sp_export_sync_file;
    sp->base.wait             = sp_wait;
    sp->base.reset            = sp_reset;
    sp->base.signal           = sp_signal;
    sp->base.timeline_signal  = sp_timeline_signal;
    sp->base.timeline_wait    = sp_timeline_wait;
    sp->base.query            = sp_query;
    sp->base.transfer         = sp_transfer;
    sp->base.finalize         = sp_finalize;
    sp->base.clone            = sp_clone;
}

/* =========================================================================
 * Populate drm_amdgpu_info_device for Navi 44 XT (CHIP_GFX1200 / FAMILY_NV4)
 * ========================================================================= */

static void populate_dev_info(struct ac_drm_device *dev)
{
    const struct rdna4_uapi_hw_info *hw = &dev->hw;
    struct drm_amdgpu_info_device *di = &dev->dev_info;
    memset(di, 0, sizeof(*di));

    di->device_id = hw->device_id ? hw->device_id : 0x7590u;
    di->chip_rev  = 0x01u;
    /*
     * Mesa amdgpu_asic_addr.h requires:
     *   AMDGPU_GFX1200_RANGE: 0x40 <= external_rev < 0x50 (Navi 44 / RX 9060 XT)
     *   AMDGPU_GFX1201_RANGE: 0x50 <= external_rev < 0xFF (Navi 48 / RX 9070)
     */
    if (hw->chip_external_rev >= 0x40u && hw->chip_external_rev < 0xFFu)
        di->external_rev = hw->chip_external_rev;
    else
        di->external_rev = 0x41u;

    di->pci_rev = hw->revision_id ? hw->revision_id : 0xC0u;
    di->family  = hw->family_id ? hw->family_id : 152u; /* AMDGPU_FAMILY_GC_12_0_0 (FAMILY_NV4) */

    di->num_shader_engines            = hw->num_se ? hw->num_se : 2u;
    di->num_shader_arrays_per_engine  = hw->num_sh_per_se ? hw->num_sh_per_se : 2u;
    di->num_cu_per_sh                 = hw->num_cu_per_sh ? hw->num_cu_per_sh : 8u;
    di->cu_active_number              = hw->num_active_cu ? hw->num_active_cu : 32u;

    bool have_cu_bits = false;
    for (int se = 0; se < 4; se++) {
        for (int sh = 0; sh < 4; sh++) {
            di->cu_bitmap[se][sh] = hw->cu_bitmap[se][sh];
            if (hw->cu_bitmap[se][sh])
                have_cu_bits = true;
        }
    }
    if (!have_cu_bits) {
        uint32_t mask = (1u << di->num_cu_per_sh) - 1u;
        for (uint32_t se = 0; se < di->num_shader_engines && se < 4; se++)
            for (uint32_t sh = 0; sh < di->num_shader_arrays_per_engine && sh < 4; sh++)
                di->cu_bitmap[se][sh] = mask;
    }

    di->num_rb_pipes          = hw->num_rb_pipes ? hw->num_rb_pipes : 8u;
    di->enabled_rb_pipes_mask = hw->enabled_rb_pipes_mask
                                ? hw->enabled_rb_pipes_mask
                                : ((1u << di->num_rb_pipes) - 1u);
    di->num_hw_gfx_contexts   = 8u;

    di->gpu_counter_freq = hw->gpu_counter_freq_khz ? hw->gpu_counter_freq_khz : 100000u;
    di->max_engine_clock = hw->max_engine_clk_khz ? hw->max_engine_clk_khz : 3130000ULL;
    di->min_engine_clock = 500000ULL;
    /*
     * Mesa ac_gpu_info.c multiplies GDDR6 max_memory_clock (kHz) by
     * ac_memory_ops_per_clock(GDDR6) == 16 (matching Linux amdgpu UCLK).
     * RX 9060 XT 20 Gbps GDDR6 = 1250 MHz UCLK (1250000 kHz -> 320 GB/s).
     */
    if (hw->max_memory_clk_khz == 0u) {
        di->max_memory_clock = 1250000ULL;
    } else if ((hw->vram_type == 0u || hw->vram_type == 9u) && hw->max_memory_clk_khz > 2000000u) {
        di->max_memory_clock = (uint64_t)hw->max_memory_clk_khz / 2ULL;
    } else {
        di->max_memory_clock = hw->max_memory_clk_khz;
    }
    di->min_memory_clock = 96000ULL;

    di->pcie_gen       = hw->is_egpu_tunnel ? 3u : 5u;
    di->pcie_num_lanes = hw->is_egpu_tunnel ? 4u : 16u;
    di->ids_flags      = AMDGPU_IDS_FLAGS_CONFORMANT_TRUNC_COORD;

    di->virtual_address_offset    = hw->va_start ? hw->va_start : 0x0000000000200000ULL;
    di->virtual_address_max       = hw->va_end   ? hw->va_end   : 0x0000800000000000ULL;
    di->virtual_address_alignment = 4096u;
    di->pte_fragment_size         = 2097152u; /* 2 MiB */
    di->gart_page_size            = 4096u;

    di->high_va_offset = RDNA4_VA_HIGH_START;
    di->high_va_max    = RDNA4_VA_HIGH_END;

    di->vram_type      = hw->vram_type ? hw->vram_type : 9u; /* GDDR6 */
    di->vram_bit_width = hw->vram_bit_width ? hw->vram_bit_width : 128u;

    /* GFX1200 (Navi 44) shader & cache hierarchy */
    di->wave_front_size          = 32u;
    di->num_shader_visible_vgprs = 1536u;
    di->gc_double_offchip_lds_buf = 64u;
    di->gs_vgt_table_depth       = 32u;
    di->gs_prim_buffer_depth     = 1792u;
    di->max_gs_waves_per_vgt     = 32u;
    di->num_tcc_blocks           = 16u; /* 4 MiB L2 = 16 x 256 KiB TCC blocks on Navi 44 (matches Mesa gfx1201 = 32 for 8 MiB) */
    di->pa_sc_tile_steering_override = hw->pa_sc_tile_steering_override;

    di->tcp_cache_size      = 32u;  /* 32 KiB GL0 / VMEM cache */
    di->num_sqc_per_wgp     = 1u;
    di->sqc_data_cache_size = 16u;  /* 16 KiB SMEM cache */
    di->sqc_inst_cache_size = 32u;  /* 32 KiB I$ */
    di->gl1c_cache_size     = 256u; /* 256 KiB GL1 */
    di->gl2c_cache_size     = hw->l2_cache_size_bytes
                              ? (hw->l2_cache_size_bytes / 1024u)
                              : 4096u; /* 4 MiB L2 */
    di->mall_size           = hw->mall_size_bytes
                              ? (uint64_t)hw->mall_size_bytes
                              : (32ULL * 1024ULL * 1024ULL); /* 32 MiB Infinity Cache */

    if (hw->device_name[0] != '\0') {
        snprintf(dev->marketing_name, sizeof(dev->marketing_name), "%s", hw->device_name);
    } else {
        snprintf(dev->marketing_name, sizeof(dev->marketing_name),
                 "AMD Radeon RX 9060 XT 16GB");
    }
}

/* =========================================================================
 * Device Lifecycle
 * ========================================================================= */

int ac_drm_device_initialize(int fd, bool is_virtio,
                             uint32_t *major_version, uint32_t *minor_version,
                             ac_drm_device **device_handle)
{
    (void)fd;
    (void)is_virtio;
    if (!device_handle)
        return -EINVAL;
    *device_handle = NULL;

    struct ac_drm_device *dev = (struct ac_drm_device *)calloc(1, sizeof(*dev));
    if (!dev)
        return -ENOMEM;

    dev->refcount = 1;
    pthread_mutex_init(&dev->va_lock, NULL);
    pthread_mutex_init(&dev->bo_lock, NULL);
    pthread_mutex_init(&dev->ring_lock, NULL);
    pthread_mutex_init(&dev->sync_track_lock, NULL);
    pthread_mutex_init(&dev->deferred_slab_lock, NULL);
    for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
        for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++)
            pthread_mutex_init(&dev->ring_submit_lock[ip][inst], NULL);
    }

    dev->bo_meta = (struct bo_meta_entry *)calloc(RDNA4_MAX_TRACKED_BOS, sizeof(*dev->bo_meta));
    dev->sync_track = (struct syncobj_track *)calloc(RDNA4_MAX_TRACKED_SYNCS, sizeof(*dev->sync_track));
    if (!dev->bo_meta || !dev->sync_track) {
        ac_dev_unref(dev);
        return -ENOMEM;
    }

    int rc = rdna4_bridge_open(&dev->session);
    if (rc != 0) {
        ac_dev_unref(dev);
        return rc;
    }

    rc = rdna4_bridge_get_hw_info(dev->session, &dev->hw);
    if (rc != 0) {
        ac_dev_unref(dev);
        return rc;
    }
    dev->has_cs_completed_seqno = (dev->hw.marketing_flags & RDNA4_CAP_CS_COMPLETED_SEQNO) != 0u;

    if (va_pool_init(&dev->va_32bit, RDNA4_VA_32BIT_START, RDNA4_VA_32BIT_END) != 0 ||
        va_pool_init(&dev->va_general, RDNA4_VA_HIGH_START, RDNA4_VA_HIGH_END) != 0) {
        ac_dev_unref(dev);
        return -ENOMEM;
    }

    populate_dev_info(dev);
    init_sync_provider(dev);

    /* Report DRM 3.61 (supports GFX12, timeline syncobjs, DCC write compress disable) */
    if (major_version) *major_version = 3u;
    if (minor_version) *minor_version = 61u;

    *device_handle = dev;
    return 0;
}

void ac_drm_device_deinitialize(ac_drm_device *dev)
{
    ac_dev_unref(dev);
}

int ac_drm_device_get_fd(ac_drm_device *dev)
{
    (void)dev;
    return -1;
}

struct util_sync_provider *ac_drm_device_get_sync_provider(ac_drm_device *dev)
{
    return dev ? &dev->sync_provider.base : NULL;
}

uintptr_t ac_drm_device_get_cookie(ac_drm_device *dev)
{
    return (uintptr_t)dev;
}

const char *ac_drm_get_marketing_name(ac_drm_device *dev)
{
    return dev ? dev->marketing_name : "AMD Radeon RX 9060 XT 16GB";
}

bool ac_drm_apple_has_userptr(ac_drm_device *dev)
{
    return dev && (dev->hw.marketing_flags & RDNA4_CAP_BO_IMPORT_HOST) != 0u;
}

/* =========================================================================
 * Device / HW IP / Memory / Firmware / Sensor Queries
 * ========================================================================= */

int ac_drm_query_pci_bus_info(ac_drm_device *dev, struct radeon_info *info)
{
    if (!dev || !info)
        return -EINVAL;
    info->pci.domain = (uint16_t)dev->hw.pci_domain;
    info->pci.bus    = (uint8_t)dev->hw.pci_bus;
    info->pci.dev    = (uint8_t)dev->hw.pci_dev;
    info->pci.func   = (uint8_t)dev->hw.pci_func;
    info->pci.valid  = true;
    return 0;
}

void ac_drm_query_has_vm_always_valid(ac_drm_device *dev, struct radeon_info *info)
{
    (void)dev;
    if (info)
        info->has_vm_always_valid = true;
}

int ac_drm_query_sw_info(ac_drm_device *dev, enum amdgpu_sw_info info, void *value)
{
    if (!dev || !value)
        return -EINVAL;
    switch (info) {
    case amdgpu_sw_info_address32_hi:
        *(uint32_t *)value = (uint32_t)(RDNA4_VA_32BIT_START >> 32);
        return 0;
    case amdgpu_sw_info_address_prt_wa_control_bit:
        /*
         * Mesa 27.x ac_gpu_info.c rejects UINT32_MAX when has_smem_with_null_prt_bug
         * is true on GFX12. All bridge VAs live strictly below (1ULL << 46), so
         * control bit 46 is always 0 and never alters any valid shader/buffer VA.
         */
        *(uint32_t *)value = RDNA4_PRT_WA_CONTROL_BIT;
        return 0;
    default:
        return -EINVAL;
    }
}

int ac_drm_query_hw_ip_count(ac_drm_device *dev, unsigned type, uint32_t *count)
{
    if (!dev || !count)
        return -EINVAL;
    switch (type) {
    case AMDGPU_HW_IP_GFX:
        *count = dev->hw.has_gfx_queue ? 1u : 0u;
        return 0;
    case AMDGPU_HW_IP_COMPUTE:
        *count = dev->hw.has_compute_queues ? 1u : 0u;
        return 0;
    case AMDGPU_HW_IP_DMA:
        *count = dev->hw.has_sdma_queues ? 1u : 0u;
        return 0;
    default:
        *count = 0u;
        return 0;
    }
}

int ac_drm_query_hw_ip_info(ac_drm_device *dev, unsigned type, unsigned ip_instance,
                            struct drm_amdgpu_info_hw_ip *info)
{
    (void)ip_instance;
    if (!dev || !info)
        return -EINVAL;
    memset(info, 0, sizeof(*info));

    uint32_t gc_ver = dev->hw.ip_gc_ver ? dev->hw.ip_gc_ver : 0x000C0000u; /* 12.0.0 */
    uint32_t sdma_ver = dev->hw.ip_sdma_ver ? dev->hw.ip_sdma_ver : 0x00070000u; /* 7.0.0 */

    switch (type) {
    case AMDGPU_HW_IP_GFX:
        info->hw_ip_version_major  = (gc_ver >> 16) & 0xFFu;
        info->hw_ip_version_minor  = (gc_ver >> 8) & 0xFFu;
        info->ib_start_alignment   = 32u;
        info->ib_size_alignment    = 32u;
        info->available_rings      = dev->hw.has_gfx_queue ? 0x1u : 0u;
        info->ip_discovery_version = gc_ver;
        return 0;

    case AMDGPU_HW_IP_COMPUTE: {
        uint32_t nq = dev->hw.has_compute_queues;
        if (nq > 4u) nq = 4u;
        info->hw_ip_version_major  = (gc_ver >> 16) & 0xFFu;
        info->hw_ip_version_minor  = (gc_ver >> 8) & 0xFFu;
        info->ib_start_alignment   = 32u;
        info->ib_size_alignment    = 32u;
        info->available_rings      = nq ? ((1u << nq) - 1u) : 0u;
        info->ip_discovery_version = gc_ver;
        return 0;
    }

    case AMDGPU_HW_IP_DMA: {
        uint32_t nq = dev->hw.has_sdma_queues;
        if (nq > 2u) nq = 2u;
        info->hw_ip_version_major  = (sdma_ver >> 16) & 0xFFu;
        info->hw_ip_version_minor  = (sdma_ver >> 8) & 0xFFu;
        info->ib_start_alignment   = 256u;
        info->ib_size_alignment    = 4u;
        info->available_rings      = nq ? ((1u << nq) - 1u) : 0u;
        info->ip_discovery_version = sdma_ver;
        return 0;
    }

    default:
        info->available_rings = 0u;
        return 0;
    }
}

int ac_drm_query_firmware_version(ac_drm_device *dev, unsigned fw_type, unsigned ip_instance,
                                  unsigned index, uint32_t *version, uint32_t *feature)
{
    (void)ip_instance;
    (void)index;
    if (!dev || !version || !feature)
        return -EINVAL;

    *feature = 29u;
    switch (fw_type) {
    case AMDGPU_INFO_FW_GFX_PFP:
        *version = dev->hw.pfp_fw_version ? dev->hw.pfp_fw_version : 3220u;
        return 0;
    case AMDGPU_INFO_FW_GFX_ME:
        *version = dev->hw.me_fw_version ? dev->hw.me_fw_version : 3110u;
        return 0;
    case AMDGPU_INFO_FW_GFX_MEC:
        *version = dev->hw.mec_fw_version ? dev->hw.mec_fw_version : 3490u;
        return 0;
    case AMDGPU_INFO_FW_SDMA:
        *version = dev->hw.sdma_fw_version ? dev->hw.sdma_fw_version : 700u;
        return 0;
    default:
        *version = 0u;
        *feature = 0u;
        return 0;
    }
}

int ac_drm_query_gpu_info(ac_drm_device *dev, struct amdgpu_gpu_info *info)
{
    if (!dev || !info)
        return -EINVAL;
    memset(info, 0, sizeof(*info));

    const struct drm_amdgpu_info_device *di = &dev->dev_info;
    info->asic_id                      = di->device_id;
    info->chip_rev                     = di->chip_rev;
    info->chip_external_rev            = di->external_rev;
    info->family_id                    = di->family;
    info->ids_flags                    = di->ids_flags;
    info->max_engine_clk               = di->max_engine_clock;
    info->max_memory_clk               = di->max_memory_clock;
    info->num_shader_engines           = di->num_shader_engines;
    info->num_shader_arrays_per_engine = di->num_shader_arrays_per_engine;
    info->num_hw_gfx_contexts          = di->num_hw_gfx_contexts;
    info->rb_pipes                     = di->num_rb_pipes;
    info->enabled_rb_pipes_mask        = di->enabled_rb_pipes_mask;
    info->gpu_counter_freq             = di->gpu_counter_freq;
    info->gb_addr_cfg                  = dev->hw.gb_addr_config ? dev->hw.gb_addr_config : 0x00000243u;
    info->cu_active_number             = di->cu_active_number;
    memcpy(info->cu_bitmap, di->cu_bitmap, sizeof(info->cu_bitmap));
    info->vram_type                    = di->vram_type;
    info->vram_bit_width               = di->vram_bit_width;
    info->ce_ram_size                  = di->ce_ram_size;
    info->vce_harvest_config           = di->vce_harvest_config;
    info->pci_rev_id                   = di->pci_rev;
    return 0;
}

static void fill_memory_info(struct ac_drm_device *dev, struct drm_amdgpu_memory_info *mem)
{
    struct rdna4_uapi_hw_info live_hw;
    if (rdna4_bridge_get_hw_info(dev->session, &live_hw) != 0)
        live_hw = dev->hw;

    uint64_t vram_total = live_hw.vram_size ? live_hw.vram_size : (16ULL << 30);
    uint64_t vis_total  = live_hw.vram_cpu_visible_size ? live_hw.vram_cpu_visible_size : (256ULL << 20);
    /*
     * User RDNA4_DOMAIN_GTT buffers are host-RAM pages mapped into per-client
     * 4-level GPUVM (not restricted to the 512 MiB kernel GART aperture).
     * Match Linux amdgpu_ttm_init by exposing half of host RAM (4..16 GiB) so
     * multi-256 MiB host staging buffers never hit a false 512 MiB heap cap.
     */
    uint64_t host_gtt = 8ULL << 30;
    uint64_t host_mem = 0;
    size_t host_mem_sz = sizeof(host_mem);
    if (sysctlbyname("hw.memsize", &host_mem, &host_mem_sz, NULL, 0) == 0 && host_mem > 0) {
        host_gtt = host_mem / 2ULL;
        if (host_gtt < (4ULL << 30))
            host_gtt = 4ULL << 30;
        if (host_gtt > (16ULL << 30))
            host_gtt = 16ULL << 30;
    }
    uint64_t gtt_total = live_hw.gtt_size > host_gtt ? live_hw.gtt_size : host_gtt;
    if (vis_total > vram_total)
        vis_total = vram_total;

    memset(mem, 0, sizeof(*mem));

    mem->vram.total_heap_size  = vram_total;
    mem->vram.usable_heap_size = vram_total - (64ULL << 20); /* 64 MiB reserved for TMR/fw */
    mem->vram.heap_usage       = live_hw.vram_usage;
    mem->vram.max_allocation   = (mem->vram.usable_heap_size * 3ULL) / 4ULL;

    struct rdna4_uapi_debug_stats dbg;
    memset(&dbg, 0, sizeof(dbg));
    uint64_t vis_usage = (rdna4_bridge_get_debug_stats(dev->session, &dbg) == 0)
                         ? dbg.vram_visible_allocated_bytes
                         : live_hw.vram_usage;
    if (vis_usage > vis_total)
        vis_usage = vis_total;

    mem->cpu_accessible_vram.total_heap_size  = vis_total;
    mem->cpu_accessible_vram.usable_heap_size = vis_total > (16ULL << 20) ? (vis_total - (16ULL << 20)) : vis_total;
    mem->cpu_accessible_vram.heap_usage       = vis_usage;
    mem->cpu_accessible_vram.max_allocation   = (mem->cpu_accessible_vram.usable_heap_size * 3ULL) / 4ULL;

    mem->gtt.total_heap_size  = gtt_total;
    mem->gtt.usable_heap_size = gtt_total;
    mem->gtt.heap_usage       = live_hw.gtt_usage;
    mem->gtt.max_allocation   = (gtt_total * 3ULL) / 4ULL;
}

int ac_drm_query_info(ac_drm_device *dev, unsigned info_id, unsigned size, void *value)
{
    if (!dev || !value)
        return -EINVAL;

    switch (info_id) {
    case AMDGPU_INFO_ACCEL_WORKING: {
        uint32_t v = (dev->hw.has_gfx_queue || dev->hw.has_compute_queues) ? 1u : 0u;
        memcpy(value, &v, size < sizeof(v) ? size : sizeof(v));
        return 0;
    }

    case AMDGPU_INFO_DEV_INFO: {
        size_t n = size < sizeof(dev->dev_info) ? size : sizeof(dev->dev_info);
        memcpy(value, &dev->dev_info, n);
        return 0;
    }

    case AMDGPU_INFO_MEMORY: {
        struct drm_amdgpu_memory_info mem;
        fill_memory_info(dev, &mem);
        size_t n = size < sizeof(mem) ? size : sizeof(mem);
        memcpy(value, &mem, n);
        return 0;
    }

    case AMDGPU_INFO_VRAM_GTT: {
        struct drm_amdgpu_memory_info mem;
        fill_memory_info(dev, &mem);
        struct drm_amdgpu_info_vram_gtt vg;
        vg.vram_size                = mem.vram.total_heap_size;
        vg.vram_cpu_accessible_size = mem.cpu_accessible_vram.total_heap_size;
        vg.gtt_size                 = mem.gtt.total_heap_size;
        size_t n = size < sizeof(vg) ? size : sizeof(vg);
        memcpy(value, &vg, n);
        return 0;
    }

    case AMDGPU_INFO_VRAM_USAGE:
    case AMDGPU_INFO_VIS_VRAM_USAGE:
    case AMDGPU_INFO_GTT_USAGE: {
        struct rdna4_uapi_debug_stats st;
        memset(&st, 0, sizeof(st));
        (void)rdna4_bridge_get_debug_stats(dev->session, &st);
        uint64_t v = (info_id == AMDGPU_INFO_VRAM_USAGE)     ? st.vram_allocated_bytes :
                     (info_id == AMDGPU_INFO_VIS_VRAM_USAGE) ? st.vram_visible_allocated_bytes :
                                                               st.gtt_allocated_bytes;
        memcpy(value, &v, size < sizeof(v) ? size : sizeof(v));
        return 0;
    }

    case AMDGPU_INFO_TIMESTAMP: {
        /* 100 MHz GPU reference counter (10 ns ticks) */
        uint64_t ticks = monotonic_now_ns() / 10ULL;
        memcpy(value, &ticks, size < sizeof(ticks) ? size : sizeof(ticks));
        return 0;
    }

    case AMDGPU_INFO_NUM_BYTES_MOVED:
    case AMDGPU_INFO_NUM_EVICTIONS:
    case AMDGPU_INFO_NUM_VRAM_CPU_PAGE_FAULTS: {
        uint64_t zero = 0ULL;
        memcpy(value, &zero, size < sizeof(zero) ? size : sizeof(zero));
        return 0;
    }

    case AMDGPU_INFO_GPUVM_FAULT: {
        struct rdna4_uapi_debug_stats st;
        memset(&st, 0, sizeof(st));
        (void)rdna4_bridge_get_debug_stats(dev->session, &st);
        struct drm_amdgpu_info_gpuvm_fault fault;
        memset(&fault, 0, sizeof(fault));
        fault.addr   = st.last_vm_fault_addr;
        fault.status = st.last_vm_fault_status;
        fault.vmhub  = 0;
        size_t n = size < sizeof(fault) ? size : sizeof(fault);
        memcpy(value, &fault, n);
        return 0;
    }

    case AMDGPU_INFO_MAX_IBS:
        /* Return -EINVAL so Mesa uses its defaults (192 GFX, 124 Compute, 50 SDMA);
         * ac_drm_cs_submit_raw2 transparently batches into 16-IB kernel submits. */
        return -EINVAL;

    default:
        return -EOPNOTSUPP;
    }
}

int ac_drm_query_heap_info(ac_drm_device *dev, uint32_t heap, uint32_t flags,
                           struct amdgpu_heap_info *info)
{
    if (!dev || !info)
        return -EINVAL;
    struct drm_amdgpu_memory_info mem;
    fill_memory_info(dev, &mem);

    switch (heap) {
    case AMDGPU_GEM_DOMAIN_VRAM:
        if (flags & AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED) {
            info->heap_size      = mem.cpu_accessible_vram.total_heap_size;
            info->heap_usage     = mem.cpu_accessible_vram.heap_usage;
            info->max_allocation = mem.cpu_accessible_vram.max_allocation;
        } else {
            info->heap_size      = mem.vram.total_heap_size;
            info->heap_usage     = mem.vram.heap_usage;
            info->max_allocation = mem.vram.max_allocation;
        }
        return 0;

    case AMDGPU_GEM_DOMAIN_GTT:
        info->heap_size      = mem.gtt.total_heap_size;
        info->heap_usage     = mem.gtt.heap_usage;
        info->max_allocation = mem.gtt.max_allocation;
        return 0;

    default:
        return -EINVAL;
    }
}

int ac_drm_query_sensor_info(ac_drm_device *dev, unsigned sensor_type, unsigned size, void *value)
{
    if (!dev || !value || size < sizeof(uint32_t))
        return -EINVAL;

    struct rdna4_uapi_smu_in in;
    struct rdna4_uapi_smu_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.opcode = RDNA4_SMU_OP_GET_TELEMETRY;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_SMU_PERF_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0)
        return -EOPNOTSUPP;

    uint32_t val = 0;
    switch (sensor_type) {
    case AMDGPU_INFO_SENSOR_GFX_SCLK:
        val = out.gfxclk_mhz;
        break;
    case AMDGPU_INFO_SENSOR_GFX_MCLK:
        val = out.uclk_mhz;
        break;
    case AMDGPU_INFO_SENSOR_GPU_TEMP:
        val = out.temp_edge_c * 1000u; /* millidegrees C */
        break;
    case AMDGPU_INFO_SENSOR_GPU_LOAD:
        val = out.gfx_busy_pct;
        break;
    case AMDGPU_INFO_SENSOR_GPU_AVG_POWER:
        val = out.power_mw / 1000u; /* Watts */
        break;
    default:
        return -EOPNOTSUPP;
    }

    memcpy(value, &val, sizeof(val));
    return 0;
}

int ac_drm_query_video_caps_info(ac_drm_device *dev, unsigned cap_type, unsigned size, void *value)
{
    (void)dev; (void)cap_type; (void)size; (void)value;
    return -EOPNOTSUPP;
}

int ac_drm_query_uq_fw_area_info(ac_drm_device *dev, unsigned type, unsigned ip_instance,
                                 struct drm_amdgpu_info_uq_metadata *info)
{
    (void)dev; (void)type; (void)ip_instance; (void)info;
    return -EOPNOTSUPP;
}

int ac_drm_query_gpuvm_fault_info(ac_drm_device *dev, unsigned size, void *value)
{
    return ac_drm_query_info(dev, AMDGPU_INFO_GPUVM_FAULT, size, value);
}

int ac_drm_read_mm_registers(ac_drm_device *dev, unsigned dword_offset, unsigned count,
                             uint32_t instance, uint32_t flags, uint32_t *values)
{
    (void)instance; (void)flags;
    if (!dev || !values || count == 0)
        return -EINVAL;
    /* Serve GB_ADDR_CONFIG (0x263e) from cached HW info */
    if (dword_offset == 0x263eu && count == 1) {
        values[0] = dev->hw.gb_addr_config ? dev->hw.gb_addr_config : 0x00000243u;
        return 0;
    }
    return -EOPNOTSUPP;
}

int ac_drm_vm_reserve_vmid(ac_drm_device *dev, uint32_t flags)
{
    (void)dev; (void)flags;
    return 0;
}

int ac_drm_vm_unreserve_vmid(ac_drm_device *dev, uint32_t flags)
{
    (void)dev; (void)flags;
    return 0;
}

/* =========================================================================
 * Buffer Object (BO) Lifecycle with Userspace Slab Recycler
 * ========================================================================= */

static uint32_t translate_bo_flags(uint64_t amdgpu_flags)
{
    uint32_t f = 0;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED)
        f |= RDNA4_BO_CPU_ACCESS_REQUIRED;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_NO_CPU_ACCESS)
        f |= RDNA4_BO_NO_CPU_ACCESS;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_CPU_GTT_USWC)
        f |= RDNA4_BO_CPU_GTT_USWC;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_VRAM_CLEARED)
        f |= RDNA4_BO_VRAM_CLEARED;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_GFX12_DCC)
        f |= RDNA4_BO_GFX12_DCC;
    if (amdgpu_flags & AMDGPU_GEM_CREATE_UNCACHED)
        f |= RDNA4_BO_UNCACHED;
    return f;
}

static void record_bo_meta(struct ac_drm_device *dev, const struct amdgpu_bo *bo)
{
    if (bo->handle == 0 || bo->handle >= RDNA4_MAX_TRACKED_BOS)
        return;
    pthread_mutex_lock(&dev->bo_lock);
    struct bo_meta_entry *e = &dev->bo_meta[bo->handle];
    memset(e, 0, sizeof(*e));
    e->valid               = true;
    e->host_readonly       = bo->host_readonly;
    e->owner               = bo;
    e->info.alloc_size     = bo->alloc_size;
    e->info.phys_alignment = bo->phys_alignment;
    e->info.preferred_heap = bo->preferred_heap;
    e->info.alloc_flags    = bo->alloc_flags;
    pthread_mutex_unlock(&dev->bo_lock);
}

static void clear_bo_meta(struct ac_drm_device *dev, const struct amdgpu_bo *bo)
{
    if (!bo || bo->handle == 0 || bo->handle >= RDNA4_MAX_TRACKED_BOS)
        return;
    pthread_mutex_lock(&dev->bo_lock);
    /* Only clear if this BO still owns the slot (prevents handle-reuse race). */
    if (dev->bo_meta[bo->handle].owner == bo) {
        dev->bo_meta[bo->handle].valid = false;
        dev->bo_meta[bo->handle].host_readonly = false;
        dev->bo_meta[bo->handle].owner = NULL;
    }
    pthread_mutex_unlock(&dev->bo_lock);
}

int ac_drm_bo_alloc(ac_drm_device *dev, struct amdgpu_bo_alloc_request *req, ac_drm_bo *out_bo)
{
    if (!dev || !req || !out_bo || req->alloc_size == 0)
        return -EINVAL;
    if (req->preferred_heap & ~(uint32_t)(AMDGPU_GEM_DOMAIN_VRAM | AMDGPU_GEM_DOMAIN_GTT))
        return -EINVAL;

    struct amdgpu_bo *bo = (struct amdgpu_bo *)calloc(1, sizeof(*bo));
    if (!bo)
        return -ENOMEM;

    const bool no_cpu_access = (req->flags & AMDGPU_GEM_CREATE_NO_CPU_ACCESS) != 0 &&
                               (req->flags & AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED) == 0;
    const bool want_gtt_only = (req->preferred_heap == AMDGPU_GEM_DOMAIN_GTT);
    const bool allow_vram    = (req->preferred_heap & AMDGPU_GEM_DOMAIN_VRAM) != 0;
    const bool allow_gtt     = (req->preferred_heap & AMDGPU_GEM_DOMAIN_GTT) != 0;

    uint32_t rdna4_flags = translate_bo_flags(req->flags);
    uint32_t domains = 0;

    /*
     * Placement strategy:
     *   - Pure device-local (NO_CPU_ACCESS) -> 16 GiB VRAM (supports 8x MSAA RTs, DCC!)
     *   - Large or DCC CPU-mappable VRAM|GTT (ReBAR buffers) -> CPU-visible VRAM (with GTT fallback)
     *   - GTT-only or small non-DCC staging (<= 256 KiB) -> GTT (fast coherent CPU access +
     *     eligible for userspace BO slab recycler!)
     *   - Explicit VRAM-only -> CPU-visible WC VRAM
     */
    const bool small_non_dcc_staging = !no_cpu_access && allow_gtt &&
                                       req->alloc_size <= (256ULL * 1024ULL) &&
                                       (req->flags & AMDGPU_GEM_CREATE_GFX12_DCC) == 0;
    const bool use_gtt_primary = want_gtt_only || small_non_dcc_staging;

    if (allow_vram && !use_gtt_primary) {
        domains |= RDNA4_DOMAIN_VRAM;
        if (!no_cpu_access)
            rdna4_flags |= RDNA4_BO_CPU_ACCESS_REQUIRED;
    }
    if (allow_gtt) {
        domains |= RDNA4_DOMAIN_GTT;
    }
    if (domains == 0)
        domains = RDNA4_DOMAIN_GTT;

    const bool slab_eligible   = use_gtt_primary &&
                                 req->alloc_size <= (256ULL * 1024ULL) &&
                                 req->phys_alignment <= RDNA4_PAGE_SIZE &&
                                 (req->flags & AMDGPU_GEM_CREATE_GFX12_DCC) == 0;

    if (slab_eligible) {
        if (__atomic_load_n(&dev->deferred_slab_count, __ATOMIC_RELAXED) > 0)
            ac_apple_drain_deferred_slab(dev, false);
        struct rdna4_slab_bo recycled;
        if (rdna4_bridge_slab_try_acquire(dev->session, req->alloc_size, rdna4_flags, &recycled)) {
            bool usable = true;
            if (req->flags & AMDGPU_GEM_CREATE_VRAM_CLEARED) {
                if (!recycled.cpu_ptr) {
                    void *ptr = NULL;
                    uint64_t map_sz = 0;
                    if (rdna4_bridge_mmap(dev->session, recycled.mmap_token, &ptr, &map_sz) == 0 && ptr) {
                        recycled.cpu_ptr = ptr;
                        recycled.cpu_map_size = map_sz ? map_sz : recycled.allocated_size;
                    } else {
                        /* Cannot zero recycled BO; destroy and fall through to fresh allocation */
                        uint32_t dh = recycled.handle;
                        (void)rdna4_bridge_call(dev->session, RDNA4_UC_BO_DESTROY,
                                                &dh, sizeof(dh), NULL, NULL);
                        usable = false;
                    }
                }
                if (usable && recycled.cpu_ptr) {
                    if (recycled.cpu_map_size < recycled.allocated_size) {
                        /* Partial CPU mapping cannot guarantee a full VRAM_CLEARED
                         * clear and must never be overrun: unmap and destroy the
                         * recycled BO and fall through to a fresh allocation */
                        (void)rdna4_bridge_munmap(dev->session, recycled.mmap_token,
                                                  recycled.cpu_ptr, recycled.cpu_map_size);
                        uint32_t dh = recycled.handle;
                        (void)rdna4_bridge_call(dev->session, RDNA4_UC_BO_DESTROY,
                                                &dh, sizeof(dh), NULL, NULL);
                        usable = false;
                    } else {
                        memset(recycled.cpu_ptr, 0, (size_t)recycled.allocated_size);
                    }
                }
            }
            if (usable) {
                pthread_mutex_init(&bo->map_lock, NULL);
                bo->dev            = dev;
                bo->handle         = recycled.handle;
                bo->domain         = recycled.domain;
                bo->rdna4_flags    = recycled.flags;
                bo->preferred_heap = req->preferred_heap;
                bo->alloc_flags    = req->flags;
                bo->alloc_size     = recycled.allocated_size;
                bo->phys_alignment = RDNA4_PAGE_SIZE;
                bo->mmap_token     = recycled.mmap_token;
                bo->cpu_ptr        = recycled.cpu_ptr;
                bo->cpu_map_size   = recycled.cpu_map_size;
                bo->owns_handle    = true;
                bo->recyclable     = true;
                record_bo_meta(dev, bo);
                out_bo->abo = bo;
                return 0;
            }
        }
    }

    /* Round small recyclable GTT buffers up to power-of-2 bucket size */
    uint64_t req_size = req->alloc_size;
    if (slab_eligible) {
        uint64_t pow2 = RDNA4_PAGE_SIZE;
        while (pow2 < req_size && pow2 < (256ULL * 1024ULL))
            pow2 <<= 1;
        req_size = pow2;
    }

    struct rdna4_uapi_bo_create_in in;
    struct rdna4_uapi_bo_create_out out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.size      = req_size;
    in.alignment = req->phys_alignment;
    in.domains   = use_gtt_primary ? RDNA4_DOMAIN_GTT : domains;
    in.flags     = rdna4_flags;

    size_t out_sz = sizeof(out);
    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_BO_CREATE,
                               &in, sizeof(in), &out, &out_sz);
    if (rc == -ENOMEM) {
        /* Reclaim retired deferred BOs and slab cache, then retry once */
        ac_apple_drain_deferred_slab(dev, false);
        rdna4_bridge_slab_flush(dev->session);
        out_sz = sizeof(out);
        rc = rdna4_bridge_call(dev->session, RDNA4_UC_BO_CREATE,
                               &in, sizeof(in), &out, &out_sz);
    }
    if (rc != 0 && (in.domains & RDNA4_DOMAIN_VRAM) != 0 &&
        (allow_gtt || !no_cpu_access) && (in.flags & RDNA4_BO_SCANOUT) == 0) {
        /* Match Linux TTM spill behavior: when the 256 MiB BAR0 CPU-visible VRAM
         * window is under pressure, spill CPU-accessible non-scanout BOs to GTT
         * even if RADV requested preferred_heap=VRAM only (e.g. vkCreateDevice
         * internal buffers/shader arenas), preventing VK_ERROR_OUT_OF_DEVICE_MEMORY. */
        if (bridge_debug_enabled()) {
            fprintf(stderr, "rdna4-bridge: BO_CREATE VRAM size=%llu flags=0x%x rc=%d -> spilling to GTT\n",
                    (unsigned long long)in.size, in.flags, rc);
        }
        in.domains = RDNA4_DOMAIN_GTT;
        in.flags  &= ~(RDNA4_BO_NO_CPU_ACCESS | RDNA4_BO_GFX12_DCC);
        out_sz = sizeof(out);
        rc = rdna4_bridge_call(dev->session, RDNA4_UC_BO_CREATE,
                               &in, sizeof(in), &out, &out_sz);
    }
    if (rc != 0) {
        if (bridge_debug_enabled()) {
            fprintf(stderr, "rdna4-bridge: BO_CREATE failed size=%llu domains=0x%x flags=0x%x rc=%d\n",
                    (unsigned long long)in.size, in.domains, in.flags, rc);
        }
        free(bo);
        return rc;
    }

    pthread_mutex_init(&bo->map_lock, NULL);
    bo->dev            = dev;
    bo->handle         = out.handle;
    bo->domain         = out.actual_domain;
    bo->rdna4_flags    = in.flags;
    bo->preferred_heap = req->preferred_heap;
    bo->alloc_flags    = req->flags;
    bo->alloc_size     = out.allocated_size;
    bo->phys_alignment = req->phys_alignment ? req->phys_alignment : RDNA4_PAGE_SIZE;
    bo->mmap_token     = out.mmap_token;
    bo->owns_handle    = true;
    bo->recyclable     = slab_eligible && (out.actual_domain == RDNA4_DOMAIN_GTT);

    record_bo_meta(dev, bo);
    out_bo->abo = bo;
    return 0;
}

static void ac_apple_snapshot_ring_seqs(struct ac_drm_device *dev,
                                        uint64_t out_seq[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST])
{
    for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
        for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++) {
            out_seq[ip][inst] = __atomic_load_n(&dev->ring_seqno[ip][inst], __ATOMIC_ACQUIRE);
        }
    }
}

static bool ac_apple_ring_seqs_retired(struct ac_drm_device *dev,
                                       const uint64_t seqs[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST])
{
    for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
        for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++) {
            if (seqs[ip][inst] > __atomic_load_n(&dev->ring_retired_seqno[ip][inst], __ATOMIC_ACQUIRE))
                return false;
        }
    }
    return true;
}

static void ac_apple_destroy_slab_bo(struct ac_drm_device *dev, const struct rdna4_slab_bo *e)
{
    if (e->cpu_ptr)
        (void)rdna4_bridge_munmap(dev->session, e->mmap_token, e->cpu_ptr, e->cpu_map_size);
    if (e->handle != 0) {
        uint32_t h = e->handle;
        (void)rdna4_bridge_call(dev->session, RDNA4_UC_BO_DESTROY, &h, sizeof(h), NULL, NULL);
    }
}

static void ac_apple_drain_deferred_slab(struct ac_drm_device *dev, bool force_destroy)
{
    if (!dev)
        return;
    struct rdna4_slab_bo ready[RDNA4_DEFERRED_SLAB_CAP];
    uint32_t n = 0;

    pthread_mutex_lock(&dev->deferred_slab_lock);
    uint32_t cnt = __atomic_load_n(&dev->deferred_slab_count, __ATOMIC_RELAXED);
    uint32_t i = 0;
    while (i < cnt) {
        if (force_destroy || ac_apple_ring_seqs_retired(dev, dev->deferred_slab[i].free_ring_seq)) {
            ready[n++] = dev->deferred_slab[i].slab;
            cnt--;
            if (i < cnt)
                dev->deferred_slab[i] = dev->deferred_slab[cnt];
        } else {
            i++;
        }
    }
    __atomic_store_n(&dev->deferred_slab_count, cnt, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&dev->deferred_slab_lock);

    for (uint32_t j = 0; j < n; j++) {
        if (force_destroy || !rdna4_bridge_slab_try_release(dev->session, &ready[j]))
            ac_apple_destroy_slab_bo(dev, &ready[j]);
    }
}

/* Exported for radv_amdgpu_bo_cache GPU-fence retirement tracking */
void ac_apple_bo_mark_cached(ac_drm_device *dev, ac_drm_bo abo);
void ac_apple_bo_clear_cached(ac_drm_bo abo);
bool ac_apple_bo_is_retired(ac_drm_device *dev, ac_drm_bo abo);

void ac_apple_bo_mark_cached(ac_drm_device *dev, ac_drm_bo abo)
{
    struct amdgpu_bo *bo = abo.abo;
    if (!dev || !bo)
        return;
    ac_apple_snapshot_ring_seqs(dev, bo->free_ring_seq);
    bo->has_free_seq = true;
}

void ac_apple_bo_clear_cached(ac_drm_bo abo)
{
    struct amdgpu_bo *bo = abo.abo;
    if (bo)
        bo->has_free_seq = false;
}

bool ac_apple_bo_is_retired(ac_drm_device *dev, ac_drm_bo abo)
{
    struct amdgpu_bo *bo = abo.abo;
    if (!dev || !bo)
        return true;
    if (!bo->has_free_seq) {
        uint64_t cur[RDNA4_HW_IP_COUNT][RDNA4_RING_MAX_INST];
        ac_apple_snapshot_ring_seqs(dev, cur);
        return ac_apple_ring_seqs_retired(dev, cur);
    }
    return ac_apple_ring_seqs_retired(dev, bo->free_ring_seq);
}

int ac_drm_bo_free(ac_drm_device *dev, ac_drm_bo abo)
{
    struct amdgpu_bo *bo = abo.abo;
    if (!dev || !bo)
        return 0;

    clear_bo_meta(dev, bo);

    if (bo->recyclable && bo->owns_handle && !bo->is_userptr && bo->handle != 0) {
        struct rdna4_slab_bo entry;
        pthread_mutex_lock(&bo->map_lock);
        entry.handle         = bo->handle;
        entry.domain         = bo->domain;
        entry.flags          = bo->rdna4_flags;
        entry.allocated_size = bo->alloc_size;
        entry.mmap_token     = bo->mmap_token;
        entry.cpu_ptr        = bo->cpu_ptr;
        entry.cpu_map_size   = bo->cpu_map_size;
        pthread_mutex_unlock(&bo->map_lock);

        if (!bo->has_free_seq) {
            ac_apple_snapshot_ring_seqs(dev, bo->free_ring_seq);
            bo->has_free_seq = true;
        }
        if (ac_apple_ring_seqs_retired(dev, bo->free_ring_seq)) {
            if (rdna4_bridge_slab_try_release(dev->session, &entry)) {
                pthread_mutex_destroy(&bo->map_lock);
                free(bo);
                return 0;
            }
        } else {
            /* Keep in-flight BO quarantined until its pre-free ring seqnos retire
             * so slab recycling never hands live GPU pages to a new caller. */
            if (__atomic_load_n(&dev->deferred_slab_count, __ATOMIC_RELAXED) >= RDNA4_DEFERRED_SLAB_CAP)
                ac_apple_drain_deferred_slab(dev, false);
            bool queued = false;
            pthread_mutex_lock(&dev->deferred_slab_lock);
            uint32_t cur_cnt = __atomic_load_n(&dev->deferred_slab_count, __ATOMIC_RELAXED);
            if (cur_cnt < RDNA4_DEFERRED_SLAB_CAP) {
                struct deferred_slab_entry *slot = &dev->deferred_slab[cur_cnt];
                slot->slab = entry;
                memcpy(slot->free_ring_seq, bo->free_ring_seq, sizeof(slot->free_ring_seq));
                __atomic_store_n(&dev->deferred_slab_count, cur_cnt + 1u, __ATOMIC_RELEASE);
                queued = true;
            }
            pthread_mutex_unlock(&dev->deferred_slab_lock);
            if (queued) {
                pthread_mutex_destroy(&bo->map_lock);
                free(bo);
                return 0;
            }
            /* Quarantine full: wait for this BO's pre-free seqnos before destroying */
            bool busy = false;
            (void)ac_drm_bo_wait_for_idle(dev, abo, AMDGPU_TIMEOUT_INFINITE, &busy);
        }
    }

    pthread_mutex_lock(&bo->map_lock);
    void *ptr = bo->cpu_ptr;
    uint64_t map_sz = bo->cpu_map_size;
    uint64_t tok = bo->mmap_token;
    bo->cpu_ptr = NULL;
    bo->cpu_map_size = 0;
    bo->map_refcount = 0;
    pthread_mutex_unlock(&bo->map_lock);

    if (ptr && !bo->is_userptr) {
        (void)rdna4_bridge_munmap(dev->session, tok, ptr, map_sz);
    }

    if (bo->owns_handle && bo->handle != 0) {
        uint32_t h = bo->handle;
        (void)rdna4_bridge_call(dev->session, RDNA4_UC_BO_DESTROY, &h, sizeof(h), NULL, NULL);
    }

    pthread_mutex_destroy(&bo->map_lock);
    free(bo);
    return 0;
}

int ac_drm_bo_cpu_map(ac_drm_device *dev, ac_drm_bo abo, void **cpu)
{
    struct amdgpu_bo *bo = abo.abo;
    if (!dev || !bo || !cpu)
        return -EINVAL;

    pthread_mutex_lock(&bo->map_lock);
    if (bo->cpu_ptr) {
        bo->map_refcount++;
        *cpu = bo->cpu_ptr;
        pthread_mutex_unlock(&bo->map_lock);
        return 0;
    }

    void *ptr = NULL;
    uint64_t map_sz = 0;
    int rc = rdna4_bridge_mmap(dev->session, bo->mmap_token, &ptr, &map_sz);
    if (rc != 0) {
        pthread_mutex_unlock(&bo->map_lock);
        return rc;
    }

    bo->cpu_ptr      = ptr;
    bo->cpu_map_size = map_sz ? map_sz : bo->alloc_size;
    bo->map_refcount = 1;
    *cpu = ptr;
    pthread_mutex_unlock(&bo->map_lock);
    return 0;
}

int ac_drm_bo_cpu_unmap(ac_drm_device *dev, ac_drm_bo abo)
{
    struct amdgpu_bo *bo = abo.abo;
    if (!dev || !bo)
        return 0;

    /* Keep CPU mapping cached per BO until ac_drm_bo_free() (matches Linux/Darwin winsys;
     * avoids repeated IOConnectMapMemory64/UnmapMemory64 traps and Mach TLB shootdowns). */
    pthread_mutex_lock(&bo->map_lock);
    if (bo->map_refcount > 0)
        bo->map_refcount--;
    pthread_mutex_unlock(&bo->map_lock);
    return 0;
}

int ac_drm_bo_export(ac_drm_device *dev, ac_drm_bo abo,
                     enum amdgpu_bo_handle_type type, uint32_t *shared_handle)
{
    (void)dev;
    struct amdgpu_bo *bo = abo.abo;
    if (!bo || !shared_handle)
        return -EINVAL;

    switch (type) {
    case amdgpu_bo_handle_type_kms:
    case amdgpu_bo_handle_type_kms_noimport:
        *shared_handle = bo->handle;
        return 0;
    default:
        return -EOPNOTSUPP;
    }
}

int ac_drm_bo_import(ac_drm_device *dev, enum amdgpu_bo_handle_type type,
                     uint32_t shared_handle, struct ac_drm_bo_import_result *output)
{
    (void)dev; (void)type; (void)shared_handle; (void)output;
    return -EOPNOTSUPP;
}

int ac_drm_create_bo_from_user_mem(ac_drm_device *dev, void *cpu,
                                   uint64_t size, ac_drm_bo *out_bo)
{
    if (!dev || !cpu || size == 0 || !out_bo)
        return -EINVAL;

    /*
     * Zero-copy WSI scanout aliasing: if cpu points to an active VRAM scanout BO
     * allocated by rdna4_bridge_scanout(), wrap that kernel BO handle directly
     * so GPU blits render straight into the scanout surface presented to DCN 4.0.1.
     */
    uint32_t scanout_handle = 0;
    uint64_t scanout_size = 0;
    uint64_t scanout_token = 0;
    if (rdna4_bridge_lookup_scanout_bo(dev->session, cpu, size,
                                       &scanout_handle, &scanout_size, &scanout_token)) {
        struct amdgpu_bo *bo = (struct amdgpu_bo *)calloc(1, sizeof(*bo));
        if (!bo)
            return -ENOMEM;
        pthread_mutex_init(&bo->map_lock, NULL);
        bo->dev            = dev;
        bo->handle         = scanout_handle;
        bo->domain         = RDNA4_DOMAIN_VRAM;
        bo->rdna4_flags    = RDNA4_BO_SCANOUT | RDNA4_BO_CPU_ACCESS_REQUIRED;
        bo->preferred_heap = AMDGPU_GEM_DOMAIN_VRAM;
        bo->alloc_flags    = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        bo->alloc_size     = scanout_size;
        bo->phys_alignment = RDNA4_PAGE_SIZE;
        bo->mmap_token     = scanout_token;
        bo->cpu_ptr        = cpu;
        bo->cpu_map_size   = scanout_size;
        bo->is_userptr     = true;
        bo->owns_handle    = false; /* owned by rdna4_bridge_session scanout cache */
        bo->recyclable     = false;
        record_bo_meta(dev, bo);
        out_bo->abo = bo;
        return 0;
    }

    /*
     * True zero-copy host page pinning via RDNA4_UC_BO_IMPORT_HOST (UAPI 1.1+ / v1.0.7):
     * pins caller's 4 KiB-aligned host pages directly into per-client GPUVM GART!
     */
    if ((dev->hw.marketing_flags & RDNA4_CAP_BO_IMPORT_HOST) != 0u) {
        uint64_t aligned_size = align_up_u64(size, RDNA4_PAGE_SIZE);
        if (((uintptr_t)cpu & (RDNA4_PAGE_SIZE - 1ULL)) != 0ULL ||
            aligned_size == 0 || aligned_size > RDNA4_HOST_IMPORT_MAX_BO) {
            return -EINVAL;
        }

        struct rdna4_uapi_bo_import_host_in in;
        struct rdna4_uapi_bo_import_host_out out;
        memset(&in, 0, sizeof(in));
        memset(&out, 0, sizeof(out));
        in.host_va  = (uint64_t)(uintptr_t)cpu;
        in.size     = aligned_size;
        in.flags    = 0u;
        in.reserved = 0u;

        size_t out_sz = sizeof(out);
        int rc = rdna4_bridge_call(dev->session, RDNA4_UC_BO_IMPORT_HOST,
                                   &in, sizeof(in), &out, &out_sz);
        if (rc != 0)
            return rc;

        struct amdgpu_bo *bo = (struct amdgpu_bo *)calloc(1, sizeof(*bo));
        if (!bo) {
            uint32_t h = out.handle;
            (void)rdna4_bridge_call(dev->session, RDNA4_UC_BO_DESTROY, &h, sizeof(h), NULL, NULL);
            return -ENOMEM;
        }
        pthread_mutex_init(&bo->map_lock, NULL);
        bo->dev            = dev;
        bo->handle         = out.handle;
        bo->domain         = out.actual_domain ? out.actual_domain : RDNA4_DOMAIN_GTT;
        bo->rdna4_flags    = out.out_flags;
        bo->preferred_heap = AMDGPU_GEM_DOMAIN_GTT;
        bo->alloc_flags    = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
        /* Clamp to the caller's exact size: the GPU must never see host bytes
         * past the user's allocation even if the kernel pinned whole pages */
        uint64_t imp_size = out.allocated_size ? out.allocated_size : aligned_size;
        if (imp_size > size)
            imp_size = size;
        bo->alloc_size     = imp_size;
        bo->phys_alignment = RDNA4_PAGE_SIZE;
        bo->mmap_token     = 0;
        bo->cpu_ptr        = cpu;
        bo->cpu_map_size   = imp_size;
        bo->is_userptr     = true;
        bo->host_readonly  = (out.out_flags & RDNA4_BO_HOST_READONLY) != 0u;
        bo->owns_handle    = true;
        bo->recyclable     = false;
        record_bo_meta(dev, bo);
        out_bo->abo = bo;
        return 0;
    }

    /* Fallback for v1.0.6 kernels without RDNA4_CAP_BO_IMPORT_HOST: coherent GTT staging BO */
    struct amdgpu_bo_alloc_request req;
    memset(&req, 0, sizeof(req));
    req.alloc_size     = align_up_u64(size, RDNA4_PAGE_SIZE);
    req.phys_alignment = RDNA4_PAGE_SIZE;
    req.preferred_heap = AMDGPU_GEM_DOMAIN_GTT;
    req.flags          = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;

    int rc = ac_drm_bo_alloc(dev, &req, out_bo);
    if (rc != 0)
        return rc;

    /* Mark non-recyclable BEFORE unmapping so cpu_unmap does not retain a stale mapping */
    out_bo->abo->recyclable = false;

    void *mapped = NULL;
    if (ac_drm_bo_cpu_map(dev, *out_bo, &mapped) == 0 && mapped) {
        memcpy(mapped, cpu, (size_t)size);
        (void)ac_drm_bo_cpu_unmap(dev, *out_bo);
    } else {
        /* Never hand out a staging BO whose host contents were never copied */
        (void)ac_drm_bo_free(dev, *out_bo);
        out_bo->abo = NULL;
        return -ENOMEM;
    }
    return 0;
}

int ac_drm_bo_set_metadata(ac_drm_device *dev, uint32_t bo_handle,
                           struct amdgpu_bo_metadata *info)
{
    if (!dev || !info || bo_handle == 0 || bo_handle >= RDNA4_MAX_TRACKED_BOS)
        return -EINVAL;
    pthread_mutex_lock(&dev->bo_lock);
    dev->bo_meta[bo_handle].info.metadata = *info;
    pthread_mutex_unlock(&dev->bo_lock);
    return 0;
}

int ac_drm_bo_query_info(ac_drm_device *dev, uint32_t bo_handle, struct amdgpu_bo_info *info)
{
    if (!dev || !info || bo_handle == 0 || bo_handle >= RDNA4_MAX_TRACKED_BOS)
        return -EINVAL;
    pthread_mutex_lock(&dev->bo_lock);
    if (!dev->bo_meta[bo_handle].valid) {
        pthread_mutex_unlock(&dev->bo_lock);
        return -ENOENT;
    }
    *info = dev->bo_meta[bo_handle].info;
    pthread_mutex_unlock(&dev->bo_lock);
    return 0;
}

int ac_drm_bo_wait_for_idle(ac_drm_device *dev, ac_drm_bo abo, uint64_t timeout_ns, bool *busy)
{
    if (!dev || !busy)
        return -EINVAL;

    const struct amdgpu_bo *bo = abo.abo;
    const bool use_free_seq = (bo && bo->has_free_seq);

    uint32_t handles[RDNA4_HW_IP_COUNT * RDNA4_RING_MAX_INST];
    uint64_t points[RDNA4_HW_IP_COUNT * RDNA4_RING_MAX_INST];
    uint32_t ips[RDNA4_HW_IP_COUNT * RDNA4_RING_MAX_INST];
    uint32_t insts[RDNA4_HW_IP_COUNT * RDNA4_RING_MAX_INST];
    unsigned cnt = 0;

    pthread_mutex_lock(&dev->ring_lock);
    for (uint32_t ip = 0; ip < RDNA4_HW_IP_COUNT; ip++) {
        for (uint32_t inst = 0; inst < RDNA4_RING_MAX_INST; inst++) {
            uint64_t seq = use_free_seq ? bo->free_ring_seq[ip][inst] : dev->ring_seqno[ip][inst];
            if (dev->ring_syncobj[ip][inst] != 0 && seq > 0 &&
                seq > __atomic_load_n(&dev->ring_retired_seqno[ip][inst], __ATOMIC_ACQUIRE)) {
                handles[cnt] = dev->ring_syncobj[ip][inst];
                points[cnt]  = seq;
                ips[cnt]     = ip;
                insts[cnt]   = inst;
                cnt++;
            }
        }
    }
    pthread_mutex_unlock(&dev->ring_lock);

    if (cnt == 0) {
        *busy = false;
        return 0;
    }

    int64_t abs_to = (timeout_ns == AMDGPU_TIMEOUT_INFINITE)
                     ? INT64_MAX
                     : (timeout_ns == 0 ? 0 : (int64_t)(monotonic_now_ns() + timeout_ns));
    int r = rdna4_syncobj_wait_impl(dev, handles, points, cnt, abs_to,
                                    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
    if (r == 0) {
        for (unsigned i = 0; i < cnt; i++)
            note_ring_retired(dev, ips[i], insts[i], points[i]);
        *busy = false;
        return 0;
    }
    if (errno == ETIME) {
        *busy = true;
        return 0;
    }
    return -errno;
}

/* =========================================================================
 * GPU Virtual Address (VA) Management
 * ========================================================================= */

int ac_drm_va_range_alloc(ac_drm_device *dev, enum amdgpu_gpu_va_range va_range_type,
                          uint64_t size, uint64_t va_base_alignment,
                          uint64_t va_base_required, uint64_t *va_base_allocated,
                          amdgpu_va_handle *va_range_handle, uint64_t flags)
{
    (void)va_range_type;
    if (!dev || !va_base_allocated || !va_range_handle || size == 0)
        return -EINVAL;

    struct amdgpu_va *va = (struct amdgpu_va *)calloc(1, sizeof(*va));
    if (!va)
        return -ENOMEM;

    const bool want_32bit = (flags & AMDGPU_VA_RANGE_32_BIT) != 0 ||
                            (va_base_required >= RDNA4_VA_32BIT_START &&
                             va_base_required < RDNA4_VA_32BIT_END);

    pthread_mutex_lock(&dev->va_lock);
    struct va_pool *pool = want_32bit ? &dev->va_32bit : &dev->va_general;
    uint64_t addr = 0;
    int rc = va_pool_alloc(pool, size, va_base_alignment, va_base_required, &addr);
    pthread_mutex_unlock(&dev->va_lock);

    if (rc != 0) {
        free(va);
        return rc;
    }

    va->dev      = dev;
    va->is_32bit = want_32bit;
    va->start    = addr;
    va->size     = align_up_u64(size, RDNA4_PAGE_SIZE);

    *va_base_allocated = addr;
    *va_range_handle   = va;
    return 0;
}

int ac_drm_va_range_free(amdgpu_va_handle va_range_handle)
{
    if (!va_range_handle)
        return 0;
    struct ac_drm_device *dev = va_range_handle->dev;
    pthread_mutex_lock(&dev->va_lock);
    struct va_pool *pool = va_range_handle->is_32bit ? &dev->va_32bit : &dev->va_general;
    va_pool_free(pool, va_range_handle->start, va_range_handle->size);
    pthread_mutex_unlock(&dev->va_lock);
    free(va_range_handle);
    return 0;
}

int ac_drm_va_range_query(ac_drm_device *dev, enum amdgpu_gpu_va_range type,
                          uint64_t *start, uint64_t *end)
{
    (void)type;
    if (!dev || !start || !end)
        return -EINVAL;
    *start = RDNA4_VA_32BIT_START;
    *end   = RDNA4_VA_HIGH_END;
    return 0;
}

static uint32_t translate_va_flags(uint64_t amdgpu_flags)
{
    uint32_t f = 0;
    if (amdgpu_flags & AMDGPU_VM_PAGE_READABLE)   f |= RDNA4_VM_PAGE_READABLE;
    if (amdgpu_flags & AMDGPU_VM_PAGE_WRITEABLE)  f |= RDNA4_VM_PAGE_WRITEABLE;
    if (amdgpu_flags & AMDGPU_VM_PAGE_EXECUTABLE) f |= RDNA4_VM_PAGE_EXECUTABLE;
    if (amdgpu_flags & AMDGPU_VM_PAGE_PRT)        f |= RDNA4_VM_PAGE_PRT;
    if (amdgpu_flags & AMDGPU_VM_PAGE_NOALLOC)    f |= RDNA4_VM_PAGE_NOALLOC;

    uint64_t mtype = amdgpu_flags & AMDGPU_VM_MTYPE_MASK;
    if (mtype == AMDGPU_VM_MTYPE_UC)
        f |= RDNA4_VM_MTYPE_UC;
    else if (mtype == AMDGPU_VM_MTYPE_NC)
        f |= RDNA4_VM_MTYPE_NC;

    /* Ensure mapped pages are readable, writable, and executable if no permission bits specified
     * (GFX12 UTCL2 strictly enforces AMDGPU_PTE_EXECUTABLE on CPF/CPC/SQC fetches). */
    if ((f & (RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE | RDNA4_VM_PAGE_EXECUTABLE)) == 0)
        f |= RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE | RDNA4_VM_PAGE_EXECUTABLE;

    return f;
}

int ac_drm_bo_va_op_raw2(ac_drm_device *dev, uint32_t bo_handle, uint64_t offset, uint64_t size,
                         uint64_t addr, uint64_t flags, uint32_t ops,
                         uint32_t vm_timeline_syncobj_out, uint64_t vm_timeline_point,
                         uint64_t input_fence_syncobj_handles, uint32_t num_syncobj_handles)
{
    if (!dev || size == 0)
        return -EINVAL;

    /* Wait on any prerequisite timeline/binary input syncobjs */
    if (num_syncobj_handles > 0 && input_fence_syncobj_handles != 0) {
        uint32_t *handles = (uint32_t *)(uintptr_t)input_fence_syncobj_handles;
        (void)rdna4_syncobj_wait_impl(dev, handles, NULL, num_syncobj_handles,
                                      INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
    }

    /* Sparse/PRT unbacked mappings (bo_handle == 0): treat as no-op success */
    int rc = 0;
    if (bo_handle != 0 || ops == AMDGPU_VA_OP_UNMAP || ops == AMDGPU_VA_OP_CLEAR) {
        struct rdna4_uapi_va_op_in in;
        memset(&in, 0, sizeof(in));
        in.bo_handle    = bo_handle;
        in.flags        = translate_va_flags(flags);
        if (bo_handle > 0 && bo_handle < RDNA4_MAX_TRACKED_BOS) {
            pthread_mutex_lock(&dev->bo_lock);
            if (dev->bo_meta[bo_handle].valid && dev->bo_meta[bo_handle].host_readonly)
                in.flags &= ~RDNA4_VM_PAGE_WRITEABLE;
            pthread_mutex_unlock(&dev->bo_lock);
        }
        in.va_address   = addr;
        in.offset_in_bo = offset;
        in.map_size     = align_up_u64(size, RDNA4_PAGE_SIZE);

        switch (ops) {
        case AMDGPU_VA_OP_MAP:     in.opcode = RDNA4_VA_OP_MAP;     break;
        case AMDGPU_VA_OP_UNMAP:   in.opcode = RDNA4_VA_OP_UNMAP;   break;
        case AMDGPU_VA_OP_CLEAR:   in.opcode = RDNA4_VA_OP_CLEAR;   break;
        case AMDGPU_VA_OP_REPLACE: in.opcode = RDNA4_VA_OP_REPLACE; break;
        default:                   return -EINVAL;
        }

        rc = rdna4_bridge_call(dev->session, RDNA4_UC_VA_OP, &in, sizeof(in), NULL, NULL);
    }

    if (rc == 0 && vm_timeline_syncobj_out != 0) {
        uint64_t pt = vm_timeline_point ? vm_timeline_point : 1ULL;
        (void)rdna4_syncobj_signal_impl(dev, &vm_timeline_syncobj_out, &pt, 1);
    }

    return rc;
}

int ac_drm_bo_va_op_raw(ac_drm_device *dev, uint32_t bo_handle, uint64_t offset, uint64_t size,
                        uint64_t addr, uint64_t flags, uint32_t ops)
{
    return ac_drm_bo_va_op_raw2(dev, bo_handle, offset, size, addr, flags, ops, 0, 0, 0, 0);
}

int ac_drm_bo_va_op(ac_drm_device *dev, uint32_t bo_handle, uint64_t offset, uint64_t size,
                    uint64_t addr, uint64_t flags, uint32_t ops)
{
    return ac_drm_bo_va_op_raw2(dev, bo_handle, offset, size, addr, flags, ops, 0, 0, 0, 0);
}

/* =========================================================================
 * Context & Batched Multi-IB Command Submission
 * ========================================================================= */

static int map_amdgpu_ip_to_rdna4(uint32_t amdgpu_ip, uint32_t *out_ip)
{
    switch (amdgpu_ip) {
    case AMDGPU_HW_IP_GFX:     *out_ip = RDNA4_HW_IP_GFX;     return 0;
    case AMDGPU_HW_IP_COMPUTE: *out_ip = RDNA4_HW_IP_COMPUTE; return 0;
    case AMDGPU_HW_IP_DMA:     *out_ip = RDNA4_HW_IP_DMA;     return 0;
    default:                   return -EINVAL;
    }
}

static uint32_t normalize_ring_inst(uint32_t mapped_ip, uint32_t ring)
{
    switch (mapped_ip) {
    case RDNA4_HW_IP_GFX:     return 0u;
    case RDNA4_HW_IP_COMPUTE: return ring % 4u;
    case RDNA4_HW_IP_DMA:     return ring % 2u;
    default:                  return 0u;
    }
}

static uint32_t ensure_ring_syncobj_locked(struct ac_drm_device *dev,
                                           uint32_t ip, uint32_t inst)
{
    if (ip >= RDNA4_HW_IP_COUNT || inst >= RDNA4_RING_MAX_INST)
        return 0;
    if (dev->ring_syncobj[ip][inst] == 0) {
        uint32_t h = 0;
        if (rdna4_syncobj_create_raw(dev, 0, &h) == 0)
            dev->ring_syncobj[ip][inst] = h;
    }
    return dev->ring_syncobj[ip][inst];
}

int ac_drm_cs_ctx_create2(ac_drm_device *dev, uint32_t priority, uint32_t *ctx_id)
{
    if (!dev || !ctx_id)
        return -EINVAL;

    struct rdna4_uapi_ctx_in in;
    struct rdna4_uapi_ctx_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));

    in.opcode = RDNA4_CTX_OP_ALLOC;
    if (priority == (uint32_t)AMDGPU_CTX_PRIORITY_VERY_HIGH)
        in.priority = 2;
    else if (priority == (uint32_t)AMDGPU_CTX_PRIORITY_HIGH)
        in.priority = 1;
    else
        in.priority = 0;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_CTX_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0)
        return rc;

    *ctx_id = out.ctx_id;
    return 0;
}

int ac_drm_cs_ctx_free(ac_drm_device *dev, uint32_t ctx_id)
{
    if (!dev || ctx_id == 0)
        return 0;

    struct rdna4_uapi_ctx_in in;
    struct rdna4_uapi_ctx_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    in.opcode = RDNA4_CTX_OP_FREE;
    in.ctx_id = ctx_id;

    return rdna4_bridge_call(dev->session, RDNA4_UC_CTX_OP,
                             &in, sizeof(in), &out, &out_sz);
}

int ac_drm_cs_ctx_stable_pstate(ac_drm_device *dev, uint32_t ctx_id, uint32_t op,
                                uint32_t flags, uint32_t *out_flags)
{
    (void)dev; (void)ctx_id; (void)op;
    if (out_flags)
        *out_flags = flags;
    return 0;
}

int ac_drm_cs_query_reset_state2(ac_drm_device *dev, uint32_t ctx_id, uint64_t *flags)
{
    if (!dev || !flags)
        return -EINVAL;

    struct rdna4_uapi_ctx_in in;
    struct rdna4_uapi_ctx_out out;
    size_t out_sz = sizeof(out);
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.opcode = RDNA4_CTX_OP_QUERY_STATE;
    in.ctx_id = ctx_id;

    int rc = rdna4_bridge_call(dev->session, RDNA4_UC_CTX_OP,
                               &in, sizeof(in), &out, &out_sz);
    if (rc != 0) {
        *flags = 0;
        return 0;
    }

    uint64_t f = 0;
    if (out.guilty_resets > 0)
        f |= AMDGPU_CTX_QUERY2_FLAGS_RESET | AMDGPU_CTX_QUERY2_FLAGS_GUILTY | AMDGPU_CTX_QUERY2_FLAGS_VRAMLOST;
    else if (out.innocent_resets > 0)
        /* Completed innocent reset: RESET set, GUILTY and RESET_IN_PROGRESS clear */
        f |= AMDGPU_CTX_QUERY2_FLAGS_RESET;
    *flags = f;
    return 0;
}

void ac_drm_cs_chunk_fence_info_to_data(uint32_t bo_handle, uint64_t offset,
                                        struct drm_amdgpu_cs_chunk_data *data)
{
    if (!data)
        return;
    data->fence_data.handle = bo_handle;
    data->fence_data.offset = offset * sizeof(int64_t);
}

#define MAX_COLLECTED_IBS      256u
#define MAX_COLLECTED_SYNCS    64u

int ac_drm_cs_submit_raw2(ac_drm_device *dev, uint32_t ctx_id, uint32_t bo_list_handle,
                          int num_chunks, struct drm_amdgpu_cs_chunk *chunks,
                          uint64_t *seq_no)
{
    (void)bo_list_handle;
    if (!dev || (num_chunks > 0 && !chunks))
        return -EINVAL;

    struct rdna4_uapi_ib_info       ibs[MAX_COLLECTED_IBS];
    uint32_t                        ib_ips[MAX_COLLECTED_IBS];
    uint32_t                        ib_insts[MAX_COLLECTED_IBS];
    uint32_t                        ib_rings[MAX_COLLECTED_IBS];
    uint32_t                        num_ibs = 0;
    struct rdna4_uapi_syncobj_point waits[MAX_COLLECTED_SYNCS];
    uint32_t                        num_waits = 0;
    struct rdna4_uapi_syncobj_point signals[MAX_COLLECTED_SYNCS];
    uint32_t                        num_signals = 0;

    const bool prof = submit_prof_on() != 0;
    uint64_t prof_t0 = 0, prof_mark = 0;
    if (prof) {
        prof_t0 = prof_mark = monotonic_now_ns();
        g_sub_prof.submits++;
    }

    for (int i = 0; i < num_chunks; i++) {
        const struct drm_amdgpu_cs_chunk *c = &chunks[i];
        const void *ptr = (const void *)(uintptr_t)c->chunk_data;
        if (!ptr)
            continue;

        switch (c->chunk_id) {
        case AMDGPU_CHUNK_ID_IB: {
            /* Validate the declared chunk length before reading any struct field: a short chunk
             * would otherwise be an out-of-bounds read of the caller's buffer. */
            if ((uint64_t)c->length_dw * 4u < (uint64_t)sizeof(struct drm_amdgpu_cs_chunk_ib))
                return -EINVAL;
            const struct drm_amdgpu_cs_chunk_ib *ib =
                (const struct drm_amdgpu_cs_chunk_ib *)ptr;
            if (ib->ib_bytes == 0)
                break;
            /* PM4 IBs are dword streams; a partial trailing dword would be silently truncated. */
            if ((ib->ib_bytes & 3u) != 0u)
                return -EINVAL;
            if (num_ibs >= MAX_COLLECTED_IBS)
                return -EINVAL;

            uint32_t mapped_ip = RDNA4_HW_IP_GFX;
            if (map_amdgpu_ip_to_rdna4(ib->ip_type, &mapped_ip) != 0)
                return -EINVAL;

            ibs[num_ibs].gpu_addr = ib->va_start;
            ibs[num_ibs].dw_count = ib->ib_bytes / 4u;
            ibs[num_ibs].flags    = ib->flags;
            ib_ips[num_ibs]       = mapped_ip;
            ib_rings[num_ibs]     = ib->ring;
            ib_insts[num_ibs]     = normalize_ring_inst(mapped_ip, ib->ring);
            num_ibs++;
            break;
        }

        case AMDGPU_CHUNK_ID_SYNCOBJ_IN: {
            const struct drm_amdgpu_cs_chunk_sem *sems =
                (const struct drm_amdgpu_cs_chunk_sem *)ptr;
            /* 64-bit math: length_dw * 4 wraps in 32 bits for a crafted length. */
            uint32_t cnt = (uint32_t)(((uint64_t)c->length_dw * 4u) / (uint64_t)sizeof(*sems));
            if (cnt > MAX_COLLECTED_SYNCS - num_waits)
                return -EINVAL;
            for (uint32_t j = 0; j < cnt; j++) {
                waits[num_waits].handle = sems[j].handle;
                waits[num_waits].flags  = 0;
                waits[num_waits].point  = 0;
                num_waits++;
            }
            break;
        }

        case AMDGPU_CHUNK_ID_SYNCOBJ_OUT: {
            const struct drm_amdgpu_cs_chunk_sem *sems =
                (const struct drm_amdgpu_cs_chunk_sem *)ptr;
            uint32_t cnt = (uint32_t)(((uint64_t)c->length_dw * 4u) / (uint64_t)sizeof(*sems));
            if (cnt > MAX_COLLECTED_SYNCS - num_signals)
                return -EINVAL;
            for (uint32_t j = 0; j < cnt; j++) {
                signals[num_signals].handle = sems[j].handle;
                signals[num_signals].flags  = 0;
                signals[num_signals].point  = 0;
                num_signals++;
            }
            break;
        }

        case AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT: {
            const struct drm_amdgpu_cs_chunk_syncobj *sos =
                (const struct drm_amdgpu_cs_chunk_syncobj *)ptr;
            uint32_t cnt = (uint32_t)(((uint64_t)c->length_dw * 4u) / (uint64_t)sizeof(*sos));
            if (cnt > MAX_COLLECTED_SYNCS - num_waits)
                return -EINVAL;
            for (uint32_t j = 0; j < cnt; j++) {
                waits[num_waits].handle = sos[j].handle;
                waits[num_waits].flags  = sos[j].flags;
                waits[num_waits].point  = sos[j].point;
                num_waits++;
            }
            break;
        }

        case AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: {
            const struct drm_amdgpu_cs_chunk_syncobj *sos =
                (const struct drm_amdgpu_cs_chunk_syncobj *)ptr;
            uint32_t cnt = (uint32_t)(((uint64_t)c->length_dw * 4u) / (uint64_t)sizeof(*sos));
            if (cnt > MAX_COLLECTED_SYNCS - num_signals)
                return -EINVAL;
            for (uint32_t j = 0; j < cnt; j++) {
                signals[num_signals].handle = sos[j].handle;
                signals[num_signals].flags  = sos[j].flags;
                signals[num_signals].point  = sos[j].point;
                num_signals++;
            }
            break;
        }

        default:
            /* BO_HANDLES, DEPENDENCIES, FENCE, etc. handled cleanly */
            break;
        }
    }

    /* Handle sync-only (0-IB) submissions directly without invoking kernel ring scheduler */
    if (num_ibs == 0) {
        if (prof) {
            uint64_t now = monotonic_now_ns();
            g_sub_prof.collect_ns += now - prof_mark;
            g_sub_prof.total_ns += now - prof_t0;
        }
        if (num_waits > 0) {
            uint32_t wh[MAX_COLLECTED_SYNCS];
            uint64_t wp[MAX_COLLECTED_SYNCS];
            for (uint32_t j = 0; j < num_waits; j++) {
                wh[j] = waits[j].handle;
                wp[j] = waits[j].point;
            }
            int wr = rdna4_syncobj_wait_impl(dev, wh, wp, num_waits,
                                             INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
            if (wr != 0)
                return -errno;
        }
        if (num_signals > 0) {
            uint32_t sh[MAX_COLLECTED_SYNCS];
            uint64_t sp[MAX_COLLECTED_SYNCS];
            for (uint32_t j = 0; j < num_signals; j++) {
                sh[j] = signals[j].handle;
                sp[j] = signals[j].point;
            }
            int sr = rdna4_syncobj_signal_impl(dev, sh, sp, num_signals);
            if (sr != 0)
                return -errno;
        }
        if (seq_no)
            *seq_no = 0;
        return 0;
    }

    if (prof) {
        uint64_t now = monotonic_now_ns();
        g_sub_prof.collect_ns += now - prof_mark;
        g_sub_prof.ibs += num_ibs;
    }

    /* If > 16 wait syncobjs, wait extra ones up-front before the kernel submit */
    uint32_t wait_off = 0;
    if (num_waits > RDNA4_CS_MAX_SYNCOBJS) {
        uint32_t extra = num_waits - RDNA4_CS_MAX_SYNCOBJS;
        uint32_t wh[MAX_COLLECTED_SYNCS];
        uint64_t wp[MAX_COLLECTED_SYNCS];
        for (uint32_t j = 0; j < extra; j++) {
            wh[j] = waits[j].handle;
            wp[j] = waits[j].point;
        }
        int wr = rdna4_syncobj_wait_impl(dev, wh, wp, extra,
                                         INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
        if (wr != 0)
            return -errno;
        wait_off = extra;
    }

    /*
     * Group consecutive IBs that target the same (ip, inst, ring).
     * For normal single-IP submits this executes in a single group with zero extra overhead.
     * For RADV gang submits (e.g. follower Compute IB + leader GFX IB), each IP's IBs are
     * routed to its own hardware ring, and the final (leader) group signals the fence/syncobjs
     * (matching radv_amdgpu_cs.c: "Last CS is the gang leader").
     */
    uint32_t leader_ring_so = 0;
    uint64_t leader_seqno   = 0;
    uint64_t hw_seqno       = 0;
    /* Partial-queue tracking: if a later kernel batch fails, earlier batches of
     * this call are already queued on the ring but their fence/syncobj signals
     * (attached to the final batch) will never fire. Remember what was queued
     * so the failure path can drain/reset before returning. */
    bool     any_queued     = false;
    uint32_t queued_ring_so = 0;
    uint64_t queued_seqno   = 0;
    uint32_t max_kern_sig   = RDNA4_CS_MAX_SYNCOBJS;

    for (uint32_t grp_start = 0; grp_start < num_ibs; ) {
        const uint32_t target_ip   = ib_ips[grp_start];
        const uint32_t target_inst = ib_insts[grp_start];
        const uint32_t target_ring = ib_rings[grp_start];

        uint32_t grp_end = grp_start + 1u;
        while (grp_end < num_ibs &&
               ib_ips[grp_end] == target_ip &&
               ib_insts[grp_end] == target_inst &&
               ib_rings[grp_end] == target_ring) {
            grp_end++;
        }

        const bool is_first_grp = (grp_start == 0);
        const bool is_last_grp  = (grp_end >= num_ibs);

        /*
         * Serialize per-ring seqno allocation + kernel CS_SUBMIT so concurrent threads
         * never race ring_seqno ordering and failed submits never leave ring_seqno ahead.
         */
        uint64_t prof_lock0 = prof ? monotonic_now_ns() : 0;
        pthread_mutex_lock(&dev->ring_submit_lock[target_ip][target_inst]);

        pthread_mutex_lock(&dev->ring_lock);
        uint32_t ring_so = ensure_ring_syncobj_locked(dev, target_ip, target_inst);
        uint64_t my_seqno = dev->ring_seqno[target_ip][target_inst] + 1ULL;
        pthread_mutex_unlock(&dev->ring_lock);

        /* Always reserve 1 kernel signal slot for ring_so so waiting on my_seqno never deadlocks */
        const uint32_t grp_max_sig = (ring_so != 0)
                                     ? (RDNA4_CS_MAX_SYNCOBJS - 1u)
                                     : RDNA4_CS_MAX_SYNCOBJS;
        if (is_last_grp) {
            leader_ring_so = ring_so;
            leader_seqno   = my_seqno;
            max_kern_sig   = grp_max_sig;
        }

        /* Batch this group's IBs into RDNA4_CS_MAX_IBS (16) kernel submits */
        uint64_t grp_hw_seqno     = 0;
        uint64_t grp_completed_hw = 0;
        for (uint32_t ib_off = grp_start; ib_off < grp_end; ib_off += RDNA4_CS_MAX_IBS) {
            uint32_t batch = grp_end - ib_off;
            if (batch > RDNA4_CS_MAX_IBS)
                batch = RDNA4_CS_MAX_IBS;
            bool is_first_in_grp = (ib_off == grp_start);
            bool is_last_in_grp  = (ib_off + batch >= grp_end);

            struct rdna4_uapi_cs_submit_in in;
            struct rdna4_uapi_cs_submit_out out;
            memset(&in, 0, sizeof(in));
            memset(&out, 0, sizeof(out));

            in.ctx_id      = ctx_id;
            in.ip_type     = target_ip;
            in.ip_instance = target_inst;
            in.ring_index  = target_ring;
            in.num_ibs     = batch;
            if (dev->has_cs_completed_seqno)
                in.flags |= RDNA4_CS_FLAG_RET_COMPLETED_SEQNO;
            for (uint32_t j = 0; j < batch; j++) {
                in.ibs[j] = ibs[ib_off + j];
                if (in.ibs[j].flags & AMDGPU_IB_FLAG_EMIT_MEM_SYNC)
                    in.flags |= RDNA4_CS_FLAG_EMIT_MEM_SYNC;
            }

            if (is_first_grp && is_first_in_grp && num_waits > wait_off) {
                uint32_t wcnt = num_waits - wait_off;
                if (wcnt > RDNA4_CS_MAX_SYNCOBJS)
                    wcnt = RDNA4_CS_MAX_SYNCOBJS;
                in.num_wait_syncobjs = wcnt;
                for (uint32_t j = 0; j < wcnt; j++)
                    in.wait_syncobjs[j] = waits[wait_off + j];
                /* Cross-engine dependency hand-off: rinse L2/MALL so CPU-written
                 * GTT/host-import data is visible to the waiting engine. Kept off
                 * the common no-dependency path (lazy mem-sync, UAPI 1.1). */
                in.flags |= RDNA4_CS_FLAG_EMIT_MEM_SYNC;
            }

            if (is_last_in_grp) {
                if (is_last_grp) {
                    uint64_t prof_so0 = prof ? monotonic_now_ns() : 0;
                    uint32_t scnt = num_signals;
                    if (scnt > grp_max_sig)
                        scnt = grp_max_sig;
                    for (uint32_t j = 0; j < scnt; j++)
                        in.signal_syncobjs[j] = signals[j];
                    sync_track_clear_many(dev, signals, scnt);
                    in.num_signal_syncobjs = scnt;
                    if (prof)
                        g_sub_prof.so_track_ns += monotonic_now_ns() - prof_so0;
                }
                if (ring_so != 0) {
                    in.signal_syncobjs[in.num_signal_syncobjs].handle = ring_so;
                    in.signal_syncobjs[in.num_signal_syncobjs].flags  = 0;
                    in.signal_syncobjs[in.num_signal_syncobjs].point  = my_seqno;
                    in.num_signal_syncobjs++;
                }
            }

            size_t out_sz = sizeof(out);
            uint64_t prof_b0 = prof ? monotonic_now_ns() : 0;
            int rc = rdna4_bridge_call(dev->session, RDNA4_UC_CS_SUBMIT,
                                       &in, sizeof(in), &out, &out_sz);
            if (prof) {
                uint64_t bdt = monotonic_now_ns() - prof_b0;
                g_sub_prof.bridge_ns += bdt;
                g_sub_prof.kernel_batches++;
                if (in.flags & RDNA4_CS_FLAG_EMIT_MEM_SYNC) {
                    g_sub_prof.batch_sync_flag++;
                    g_sub_prof.batch_sync_flag_ns += bdt;
                } else {
                    g_sub_prof.batch_no_flag++;
                    g_sub_prof.batch_no_flag_ns += bdt;
                }
            }
            if (rc != 0) {
                if (bridge_debug_enabled()) {
                    fprintf(stderr, "rdna4-bridge: CS_SUBMIT ip=%u inst=%u ibs=%u failed: %d\n",
                            target_ip, target_inst, batch, rc);
                }
                pthread_mutex_unlock(&dev->ring_submit_lock[target_ip][target_inst]);
                if (any_queued) {
                    /* Earlier batches of this call are queued on the ring, but their
                     * fence/syncobj signals ride on the final batch and will never
                     * fire. RADV maps any submit failure to VK_ERROR_DEVICE_LOST and
                     * frees its BOs, so the queued work must not execute against
                     * freed/unmapped memory. When the device is still alive, bounded-
                     * wait the last signaled ring point to drain what has a signal;
                     * then reset the ring to cover unsignaled partial-group work
                     * (no-op when the device is truly gone; best-effort otherwise). */
                    const bool lost = (rc == -ECONNRESET || rc == -ENODEV);
                    if (!lost && queued_ring_so != 0) {
                        uint32_t wh = queued_ring_so;
                        uint64_t wp = queued_seqno;
                        (void)rdna4_syncobj_wait_impl(dev, &wh, &wp, 1,
                                      (int64_t)(monotonic_now_ns() +
                                                100ULL * 1000ULL * 1000ULL /* 100ms bound */),
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
                    }
                    uint32_t rst_in[2] = { target_ip, target_inst };
                    int rrc = rdna4_bridge_call(dev->session, RDNA4_UC_RING_RESET,
                                                rst_in, sizeof(rst_in), NULL, NULL);
                    if (bridge_debug_enabled() && rrc != 0)
                        fprintf(stderr, "rdna4-bridge: RING_RESET after partial queue failed: %d\n", rrc);
                }
                /* Map kernel RDNA4_ERR_RESET (-ECONNRESET) / -ENODEV to -ECANCELED so
                 * radv_amdgpu_cs_submit cleanly reports VK_ERROR_DEVICE_LOST. */
                if (rc == -ECONNRESET || rc == -ENODEV)
                    return -ECANCELED;
                return rc;
            }
            hw_seqno = out.seqno;
            grp_hw_seqno = out.seqno;
            if (dev->has_cs_completed_seqno) {
                uint64_t cseq = RDNA4_CS_OUT_COMPLETED(out);
                if (cseq > grp_completed_hw)
                    grp_completed_hw = cseq;
                if (!is_last_in_grp && cseq > 0)
                    note_ring_hw_retired_locked(dev, target_ip, target_inst, cseq);
            }
            any_queued = true;
            if (is_last_in_grp && ring_so != 0) {
                queued_ring_so = ring_so;
                queued_seqno   = my_seqno;
            }
        }

        /* Record client_seq <-> hw_seqno mapping and commit ring_seqno ONLY after
         * the final batch of this group succeeded. */
        if (grp_hw_seqno > 0) {
            struct ring_hw_seq_entry *m =
                &dev->ring_hw_map[target_ip][target_inst][my_seqno & (RDNA4_HW_MAP_RING - 1u)];
            m->client_seq = my_seqno;
            m->hw_seq     = grp_hw_seqno;
        }
        pthread_mutex_lock(&dev->ring_lock);
        __atomic_store_n(&dev->ring_seqno[target_ip][target_inst], my_seqno, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&dev->ring_lock);

        if (is_last_grp && ring_so != 0) {
            uint64_t prof_so1 = prof ? monotonic_now_ns() : 0;
            uint32_t scnt = num_signals < grp_max_sig ? num_signals : grp_max_sig;
            sync_track_set_ring_pending_many(dev, signals, scnt, target_ip, target_inst,
                                             my_seqno, grp_hw_seqno);
            if (prof)
                g_sub_prof.so_track_ns += monotonic_now_ns() - prof_so1;
        }

        /* Advance hardware + client retired watermarks from piggybacked CS_SUBMIT completion */
        if (dev->has_cs_completed_seqno && grp_completed_hw > 0)
            note_ring_hw_retired_locked(dev, target_ip, target_inst, grp_completed_hw);

        pthread_mutex_unlock(&dev->ring_submit_lock[target_ip][target_inst]);
        if (prof)
            g_sub_prof.lock_ns += monotonic_now_ns() - prof_lock0;
        grp_start = grp_end;
    }

    /* Signal any overflow signal syncobjs (> max_kern_sig) after waiting for completion */
    if (num_signals > max_kern_sig) {
        if (leader_ring_so != 0) {
            if (rdna4_syncobj_wait_impl(dev, &leader_ring_so, &leader_seqno, 1,
                                        INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL) != 0) {
                int err = errno ? errno : EIO;
                return (err == ECONNRESET || err == ENODEV) ? -ECANCELED : -err;
            }
        } else {
            /*
             * No internal ring fence to wait on (ring syncobj allocation failed), but the IBs are
             * already queued. The only correct barrier is the set of signal syncobjs the kernel
             * attached to the last submit: wait on those before signalling the overflow ones by
             * hand, otherwise the overflow syncobjs would be observable as signalled while the
             * IBs are still executing.
             */
            uint32_t kh[MAX_COLLECTED_SYNCS];
            uint64_t kp[MAX_COLLECTED_SYNCS];
            for (uint32_t j = 0; j < max_kern_sig; j++) {
                kh[j] = signals[j].handle;
                kp[j] = signals[j].point;
            }
            if (rdna4_syncobj_wait_impl(dev, kh, kp, max_kern_sig,
                                        INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL) != 0) {
                int err = errno ? errno : EIO;
                return (err == ECONNRESET || err == ENODEV) ? -ECANCELED : -err;
            }
        }
        uint32_t extra = num_signals - max_kern_sig;
        uint32_t sh[MAX_COLLECTED_SYNCS];
        uint64_t sp[MAX_COLLECTED_SYNCS];
        for (uint32_t j = 0; j < extra; j++) {
            sh[j] = signals[max_kern_sig + j].handle;
            sp[j] = signals[max_kern_sig + j].point;
        }
        (void)rdna4_syncobj_signal_impl(dev, sh, sp, extra);
    }

    if (prof)
        g_sub_prof.total_ns += monotonic_now_ns() - prof_t0;
    if (seq_no)
        *seq_no = leader_ring_so ? leader_seqno : hw_seqno;
    return 0;
}

int ac_drm_cs_query_fence_status(ac_drm_device *dev, uint32_t ctx_id, uint32_t ip_type,
                                 uint32_t ip_instance, uint32_t ring, uint64_t fence_seq_no,
                                 uint64_t timeout_ns, uint64_t flags, uint32_t *expired)
{
    (void)ctx_id; (void)ip_instance;
    if (!dev || !expired)
        return -EINVAL;

    if (fence_seq_no == 0) {
        *expired = 1;
        return 0;
    }

    uint32_t mapped_ip = RDNA4_HW_IP_GFX;
    if (map_amdgpu_ip_to_rdna4(ip_type, &mapped_ip) != 0) {
        *expired = 1;
        return 0;
    }
    uint32_t inst = normalize_ring_inst(mapped_ip, ring);

    /* Zero-trap atomic fast-path when ring watermark already retired fence_seq_no */
    if (fence_seq_no <= __atomic_load_n(&dev->ring_retired_seqno[mapped_ip][inst], __ATOMIC_ACQUIRE)) {
        *expired = 1;
        return 0;
    }

    pthread_mutex_lock(&dev->ring_lock);
    uint32_t ring_so = dev->ring_syncobj[mapped_ip][inst];
    pthread_mutex_unlock(&dev->ring_lock);

    if (ring_so == 0) {
        *expired = 1;
        return 0;
    }

    int64_t abs_to;
    if (timeout_ns == AMDGPU_TIMEOUT_INFINITE) {
        abs_to = INT64_MAX;
    } else if (timeout_ns == 0) {
        abs_to = 0;
    } else if (flags & AMDGPU_QUERY_FENCE_TIMEOUT_IS_ABSOLUTE) {
        abs_to = (int64_t)timeout_ns;
    } else {
        abs_to = (int64_t)(monotonic_now_ns() + timeout_ns);
    }

    int r = rdna4_syncobj_wait_impl(dev, &ring_so, &fence_seq_no, 1,
                                    abs_to, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
    if (r == 0) {
        note_ring_retired(dev, mapped_ip, inst, fence_seq_no);
        *expired = 1;
        return 0;
    }
    if (errno == ETIME) {
        *expired = 0;
        return 0;
    }
    return -errno;
}

/* =========================================================================
 * Direct ac_drm_cs_* Syncobj Entry Points
 * ========================================================================= */

int ac_drm_cs_create_syncobj2(ac_drm_device *dev, uint32_t flags, uint32_t *handle)
{
    if (!dev || !handle)
        return -EINVAL;
    return rdna4_syncobj_create_raw(dev, flags, handle) == 0 ? 0 : -errno;
}

int ac_drm_cs_destroy_syncobj(ac_drm_device *dev, uint32_t handle)
{
    if (!dev)
        return -EINVAL;
    return rdna4_syncobj_destroy_raw(dev, handle) == 0 ? 0 : -errno;
}

int ac_drm_cs_syncobj_wait(ac_drm_device *dev, uint32_t *handles, unsigned num_handles,
                           int64_t timeout_nsec, unsigned flags, uint32_t *first_signaled)
{
    if (!dev)
        return -EINVAL;
    return rdna4_syncobj_wait_impl(dev, handles, NULL, num_handles,
                                   timeout_nsec, flags, first_signaled) == 0 ? 0 : -errno;
}

int ac_drm_cs_syncobj_timeline_wait(ac_drm_device *dev, uint32_t *handles, uint64_t *points,
                                    unsigned num_handles, int64_t timeout_nsec, unsigned flags,
                                    uint32_t *first_signaled)
{
    if (!dev)
        return -EINVAL;
    return rdna4_syncobj_wait_impl(dev, handles, points, num_handles,
                                   timeout_nsec, flags, first_signaled) == 0 ? 0 : -errno;
}

int ac_drm_cs_syncobj_query2(ac_drm_device *dev, uint32_t *handles, uint64_t *points,
                             unsigned num_handles, uint32_t flags)
{
    (void)flags;
    if (!dev)
        return -EINVAL;
    return rdna4_syncobj_query_impl(dev, handles, points, num_handles) == 0 ? 0 : -errno;
}

int ac_drm_cs_syncobj_transfer(ac_drm_device *dev, uint32_t dst_handle, uint64_t dst_point,
                               uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
    if (!dev)
        return -EINVAL;
    return rdna4_syncobj_transfer_impl(dev, dst_handle, dst_point,
                                       src_handle, src_point, flags) == 0 ? 0 : -errno;
}

int ac_drm_cs_import_syncobj(ac_drm_device *dev, int shared_fd, uint32_t *handle)
{
    (void)dev; (void)shared_fd; (void)handle;
    return -EOPNOTSUPP;
}

int ac_drm_cs_syncobj_export_sync_file(ac_drm_device *dev, uint32_t syncobj, int *sync_file_fd)
{
    (void)dev; (void)syncobj; (void)sync_file_fd;
    return -EOPNOTSUPP;
}

int ac_drm_cs_syncobj_import_sync_file(ac_drm_device *dev, uint32_t syncobj, int sync_file_fd)
{
    (void)dev; (void)syncobj; (void)sync_file_fd;
    return -EOPNOTSUPP;
}

int ac_drm_cs_syncobj_export_sync_file2(ac_drm_device *dev, uint32_t syncobj, uint64_t point,
                                        uint32_t flags, int *sync_file_fd)
{
    (void)dev; (void)syncobj; (void)point; (void)flags; (void)sync_file_fd;
    return -EOPNOTSUPP;
}

/* =========================================================================
 * Userqueue Stubs (RDNA4Core uses kernel-managed MES 12.0 rings)
 * ========================================================================= */

int ac_drm_create_userqueue(ac_drm_device *dev, uint32_t ip_type, uint32_t doorbell_handle,
                            uint32_t doorbell_offset, uint64_t queue_va, uint64_t queue_size,
                            uint64_t wptr_va, uint64_t rptr_va, void *mqd_in, uint32_t flags,
                            uint32_t *queue_id)
{
    (void)dev; (void)ip_type; (void)doorbell_handle; (void)doorbell_offset;
    (void)queue_va; (void)queue_size; (void)wptr_va; (void)rptr_va;
    (void)mqd_in; (void)flags; (void)queue_id;
    return -EOPNOTSUPP;
}

int ac_drm_free_userqueue(ac_drm_device *dev, uint32_t queue_id)
{
    (void)dev; (void)queue_id;
    return -EOPNOTSUPP;
}

int ac_drm_userq_signal(ac_drm_device *dev, struct drm_amdgpu_userq_signal *signal_data)
{
    (void)dev; (void)signal_data;
    return -EOPNOTSUPP;
}

int ac_drm_userq_wait(ac_drm_device *dev, struct drm_amdgpu_userq_wait *wait_data)
{
    (void)dev; (void)wait_data;
    return -EOPNOTSUPP;
}
