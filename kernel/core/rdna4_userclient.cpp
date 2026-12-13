/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Dual-mode UAPI Client Engine & XNU IOUserClient for RDNA4Core.
 *
 * Both the XNU kernel IOUserClient (RDNA4UserClient) and the host-side
 * Virtual Navi 44 Silicon Simulator (librdna4_sim) execute the EXACT same
 * portable rdna4_client_state engine: BO management, 48-bit GPUVA mapping,
 * GPU context table, timeline & binary syncobjs, batched multi-IB CS
 * submission, SMU 14.0.2 perf/telemetry, DCN 4.0.1 display flips, firmware
 * staging, debug stats, and leak-free teardown on close.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef KERNEL
#include <string.h>
#include <kern/clock.h>
#include <libkern/libkern.h>
#include <libkern/copyio.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOMemoryDescriptor.h>
#else
#include <string.h>
#endif

#include "rdna4_compat.h"
#include "rdna4_uapi.h"
#include "rdna4_device.h"

/* =========================================================================
 * Client Engine Constants & Structures (Heap-Allocated; Zero Stack Bloat)
 * ========================================================================= */
#define RDNA4_CLIENT_MAX_BOS        16384u
#define RDNA4_CLIENT_MAX_VA_MAPS    16384u
#define RDNA4_CLIENT_MAX_CTXS       64u
#define RDNA4_CLIENT_MAX_SYNCOBJS   512u
#define RDNA4_SYNCOBJ_MAX_PENDING   128u
#define RDNA4_MMAP_TOKEN_PREFIX     0x52340000u
#define RDNA4_MMAP_TOKEN_HANDLE_MSK 0x0000FFFFu
#define RDNA4_FW_MAX_STAGE_BYTES    (16u * 1024u * 1024u)
#define RDNA4_WB_FENCE_OFFSET       0x80u

struct rdna4_client_bo {
    bool                     in_use;
    bool                     is_scanout;
    bool                     is_iosurface;
    bool                     is_host_import;
    bool                     host_ro;
    uint32_t                 handle;
    uint32_t                 domain;       /* RDNA4_DOMAIN_VRAM or RDNA4_DOMAIN_GTT */
    uint32_t                 flags;        /* RDNA4_BO_* */
    uint32_t                 iosurface_id;
    uint64_t                 size;         /* Aligned allocated size */
    uint64_t                 alignment;
    uint64_t                 mmap_token;   /* Fits in uint32_t for IOConnectMapMemory64 */
    struct rdna4_vram_region vram_reg;     /* Valid when domain == RDNA4_DOMAIN_VRAM */
    struct rdna4_dma_buf     dma_buf;      /* Valid when domain == RDNA4_DOMAIN_GTT */
};

struct rdna4_client_va_map {
    bool     in_use;
    uint32_t bo_handle;
    uint32_t flags;
    uint64_t va_start;
    uint64_t size;
    uint64_t offset_in_bo;
};

struct rdna4_client_ctx {
    bool     in_use;
    uint32_t ctx_id;
    int32_t  priority;
    uint32_t flags;
    uint32_t reset_counter;
    uint32_t guilty_resets;
    uint32_t innocent_resets;
};

struct rdna4_syncobj_pending {
    uint8_t  ip;           /* enum rdna4_ip_type */
    uint8_t  inst;         /* ring instance */
    uint16_t reserved;
    uint32_t span;         /* seqno span covered by this bucket (>= 1) */
    uint64_t seqno;        /* max hardware ring seqno in this bucket */
    uint64_t target_value; /* max timeline value in this bucket */
};

struct rdna4_client_syncobj {
    bool                         in_use;
    uint32_t                     handle;
    uint32_t                     pending_count;
    uint64_t                     value;
    struct rdna4_syncobj_pending pending[RDNA4_SYNCOBJ_MAX_PENDING];
};

struct rdna4_client_state {
    struct rdna4_device        *adev;
    struct rdna4_vm_context    *vm;
    void                       *owning_task; /* task_t on XNU; NULL in host sim */
    rdna4_mutex_t               lock;
    rdna4_event_t               sync_event;
    uint32_t                    sync_waiters; /* Atomic count of threads waiting on sync_event */
    bool                        closed;
    bool                        destroyed;
    uint32_t                    num_bos;
    uint32_t                    bos_hi;      /* High-water mark: slots >= bos_hi are free */
    uint32_t                    num_va_maps;
    uint32_t                    va_maps_hi;  /* High-water mark: slots >= va_maps_hi are free */
    uint32_t                    num_ctxs;
    uint32_t                    num_syncobjs;
    uint64_t                    host_import_bytes;
    struct rdna4_client_bo     *bos;       /* [RDNA4_CLIENT_MAX_BOS] */
    struct rdna4_client_va_map *va_maps;   /* [RDNA4_CLIENT_MAX_VA_MAPS] */
    struct rdna4_client_ctx    *ctxs;      /* [RDNA4_CLIENT_MAX_CTXS] */
    struct rdna4_client_syncobj *syncobjs; /* [RDNA4_CLIENT_MAX_SYNCOBJS] */
};

/* =========================================================================
 * Internal Helpers
 * ========================================================================= */

static inline bool rdna4_is_pow2(uint64_t v) {
    return v != 0 && (v & (v - 1ULL)) == 0;
}

static inline uint32_t rdna4_popcount32(uint32_t x) {
    return (uint32_t)__builtin_popcount(x);
}

static struct rdna4_ring *rdna4_get_ring(struct rdna4_device *adev,
                                         enum rdna4_ip_type ip_type,
                                         uint32_t inst) {
    if (!adev)
        return nullptr;
    switch (ip_type) {
    case RDNA4_HW_IP_GFX:
        return (inst == 0) ? &adev->gfx_ring : nullptr;
    case RDNA4_HW_IP_COMPUTE:
        return (inst < RDNA4_NUM_COMPUTE_RINGS) ? &adev->compute_rings[inst] : nullptr;
    case RDNA4_HW_IP_DMA:
        return (inst < RDNA4_NUM_SDMA_RINGS) ? &adev->sdma_rings[inst] : nullptr;
    default:
        return nullptr;
    }
}

static struct rdna4_client_bo *rdna4_find_bo_locked(struct rdna4_client_state *c,
                                                    uint32_t handle) {
    if (handle == 0 || handle > c->bos_hi || handle > RDNA4_CLIENT_MAX_BOS)
        return nullptr;
    struct rdna4_client_bo *bo = &c->bos[handle - 1u];
    return bo->in_use ? bo : nullptr;
}

static uint32_t rdna4_alloc_bo_slot_locked(struct rdna4_client_state *c) {
    for (uint32_t i = 0; i < c->bos_hi; i++) {
        if (!c->bos[i].in_use)
            return i;
    }
    if (c->bos_hi < RDNA4_CLIENT_MAX_BOS)
        return c->bos_hi;
    return RDNA4_CLIENT_MAX_BOS;
}

static inline void rdna4_trim_bos_hi_locked(struct rdna4_client_state *c) {
    while (c->bos_hi > 0u && !c->bos[c->bos_hi - 1u].in_use)
        c->bos_hi--;
}

static uint32_t rdna4_alloc_va_slot_locked(struct rdna4_client_state *c) {
    for (uint32_t i = 0; i < c->va_maps_hi; i++) {
        if (!c->va_maps[i].in_use)
            return i;
    }
    if (c->va_maps_hi < RDNA4_CLIENT_MAX_VA_MAPS)
        return c->va_maps_hi;
    return RDNA4_CLIENT_MAX_VA_MAPS;
}

static inline void rdna4_trim_va_maps_hi_locked(struct rdna4_client_state *c) {
    while (c->va_maps_hi > 0u && !c->va_maps[c->va_maps_hi - 1u].in_use)
        c->va_maps_hi--;
}

static struct rdna4_client_ctx *rdna4_find_ctx_locked(struct rdna4_client_state *c,
                                                      uint32_t ctx_id) {
    if (ctx_id == 0 || ctx_id > RDNA4_CLIENT_MAX_CTXS)
        return nullptr;
    struct rdna4_client_ctx *ctx = &c->ctxs[ctx_id - 1u];
    return __atomic_load_n(&ctx->in_use, __ATOMIC_ACQUIRE) ? ctx : nullptr;
}

static inline bool rdna4_ctx_exists_fast(const struct rdna4_client_state *c,
                                         uint32_t ctx_id) {
    if (ctx_id == 0 || ctx_id > RDNA4_CLIENT_MAX_CTXS)
        return false;
    return __atomic_load_n(&c->ctxs[ctx_id - 1u].in_use, __ATOMIC_ACQUIRE);
}

static inline void rdna4_wake_sync_waiters_if_needed(struct rdna4_client_state *c,
                                                     bool has_waiters) {
    if (has_waiters && c->sync_event)
        rdna4_event_signal_all(c->sync_event);
}

static struct rdna4_client_syncobj *rdna4_find_syncobj_locked(struct rdna4_client_state *c,
                                                              uint32_t handle) {
    if (handle == 0 || handle > RDNA4_CLIENT_MAX_SYNCOBJS)
        return nullptr;
    struct rdna4_client_syncobj *so = &c->syncobjs[handle - 1u];
    return so->in_use ? so : nullptr;
}

static uint64_t rdna4_ring_observed_seqno(struct rdna4_ring *ring) {
    if (!ring)
        return 0;
    uint64_t completed = __atomic_load_n(&ring->completed_seqno, __ATOMIC_ACQUIRE);
    /* Read 64-bit hardware fence writeback at RDNA4_WB_FENCE_OFFSET (+0x080) */
    if (ring->wb_buf.cpu_addr &&
        ring->wb_buf.size >= (uint64_t)RDNA4_WB_FENCE_OFFSET + sizeof(uint64_t)) {
        rdna4_dma_sync_for_cpu(&ring->wb_buf);
        rdna4_rmb();
        const volatile uint64_t *wb_fence =
            (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                        RDNA4_WB_FENCE_OFFSET);
        uint64_t hw_seq   = *wb_fence;
        uint64_t last_seq = __atomic_load_n(&ring->last_seqno, __ATOMIC_ACQUIRE);
        if (hw_seq > completed && hw_seq <= last_seq)
            completed = hw_seq;
    }
    return completed;
}

static inline uint64_t rdna4_pending_seqno_lo(const struct rdna4_syncobj_pending *p) {
    uint64_t back = (p->span > 1u) ? (uint64_t)(p->span - 1u) : 0ULL;
    return (p->seqno > back) ? (p->seqno - back) : 0ULL;
}

static inline uint64_t rdna4_pending_merged_span(const struct rdna4_syncobj_pending *a,
                                                 const struct rdna4_syncobj_pending *b) {
    uint64_t lo_a = rdna4_pending_seqno_lo(a);
    uint64_t lo_b = rdna4_pending_seqno_lo(b);
    uint64_t lo   = (lo_a < lo_b) ? lo_a : lo_b;
    uint64_t hi   = (a->seqno > b->seqno) ? a->seqno : b->seqno;
    return (hi >= lo) ? (hi - lo + 1ULL) : 1ULL;
}

/* Remove any pending entries already covered by so->value. */
static void rdna4_syncobj_prune_satisfied_locked(struct rdna4_client_syncobj *so) {
    if (!so || so->pending_count == 0u)
        return;
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < so->pending_count; i++) {
        if (so->pending[i].target_value > so->value) {
            if (keep != i)
                so->pending[keep] = so->pending[i];
            keep++;
        }
    }
    so->pending_count = keep;
}

/* Poll all attached CS fences on a syncobj and advance its timeline value as each retires.
 * Keeping a per-syncobj pending point queue ensures concurrent in-flight submissions on a
 * shared timeline semaphore (such as Mesa Zink's global screen->sem) never overwrite earlier
 * points — each frame's timeline value advances as soon as its own GPU seqno retires. */
static void rdna4_poll_syncobj_locked(struct rdna4_client_state *c,
                                      struct rdna4_client_syncobj *so) {
    if (!so || !so->in_use || so->pending_count == 0u)
        return;

    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < so->pending_count; i++) {
        const struct rdna4_syncobj_pending *p = &so->pending[i];
        struct rdna4_ring *ring = rdna4_get_ring(c->adev, (enum rdna4_ip_type)p->ip, p->inst);
        bool done = (!ring) || (rdna4_ring_observed_seqno(ring) >= p->seqno);
        if (done) {
            if (p->target_value > so->value)
                so->value = p->target_value;
        } else if (p->target_value > so->value) {
            if (keep != i)
                so->pending[keep] = *p;
            keep++;
        }
    }
    so->pending_count = keep;
    rdna4_syncobj_prune_satisfied_locked(so);
}

static void rdna4_syncobj_add_pending_locked(struct rdna4_client_state *c,
                                             struct rdna4_client_syncobj *so,
                                             enum rdna4_ip_type ip,
                                             uint32_t inst,
                                             uint64_t seqno,
                                             uint64_t target_value,
                                             bool is_binary) {
    if (!so || !so->in_use)
        return;

    rdna4_poll_syncobj_locked(c, so);

    if (is_binary) {
        so->value         = 0ULL;
        so->pending_count = 0u;
        target_value      = 1ULL;
    } else if (target_value <= so->value) {
        return;
    }

    /* Update in-place if the same (ring, seqno) is already queued */
    for (uint32_t i = 0u; i < so->pending_count; i++) {
        if (so->pending[i].ip == (uint8_t)ip && so->pending[i].inst == (uint8_t)inst &&
            so->pending[i].seqno == seqno) {
            if (target_value > so->pending[i].target_value)
                so->pending[i].target_value = target_value;
            if (so->pending[i].span == 0u)
                so->pending[i].span = 1u;
            rdna4_poll_syncobj_locked(c, so);
            return;
        }
    }

    /* Bounded overflow safety: coalesce the adjacent same-ring pair with the
     * smallest merged seqno span (preserving pending[0] exact on pass 0 and
     * breaking ties toward newer entries) so no single bucket ever rolls forward
     * into an unbounded super-bucket / sawtooth stall. */
    if (so->pending_count >= RDNA4_SYNCOBJ_MAX_PENDING) {
        uint32_t merge_a   = RDNA4_SYNCOBJ_MAX_PENDING;
        uint32_t merge_b   = RDNA4_SYNCOBJ_MAX_PENDING;
        uint64_t best_span = UINT64_MAX;
        for (uint32_t pass = 0u; pass < 2u && merge_a == RDNA4_SYNCOBJ_MAX_PENDING; pass++) {
            const uint32_t min_a = (pass == 0u) ? 1u : 0u;
            for (uint32_t bi = 1u; bi < so->pending_count; bi++) {
                uint32_t ai = RDNA4_SYNCOBJ_MAX_PENDING;
                for (uint32_t k = bi; k > min_a; k--) {
                    uint32_t cand = k - 1u;
                    if (so->pending[cand].ip == so->pending[bi].ip &&
                        so->pending[cand].inst == so->pending[bi].inst) {
                        ai = cand;
                        break;
                    }
                }
                if (ai == RDNA4_SYNCOBJ_MAX_PENDING)
                    continue;
                uint64_t mspan = rdna4_pending_merged_span(&so->pending[ai], &so->pending[bi]);
                if (mspan <= best_span) {
                    best_span = mspan;
                    merge_a   = ai;
                    merge_b   = bi;
                }
            }
        }
        if (merge_b < so->pending_count) {
            uint64_t mspan = rdna4_pending_merged_span(&so->pending[merge_a], &so->pending[merge_b]);
            if (so->pending[merge_b].seqno > so->pending[merge_a].seqno)
                so->pending[merge_a].seqno = so->pending[merge_b].seqno;
            if (so->pending[merge_b].target_value > so->pending[merge_a].target_value)
                so->pending[merge_a].target_value = so->pending[merge_b].target_value;
            so->pending[merge_a].span = (mspan > UINT32_MAX) ? UINT32_MAX : (uint32_t)mspan;
            for (uint32_t k = merge_b + 1u; k < so->pending_count; k++)
                so->pending[k - 1u] = so->pending[k];
            so->pending_count--;
        } else {
            /* Defensive fallback: drop newest slot */
            so->pending_count--;
        }
    }

    struct rdna4_syncobj_pending *slot = &so->pending[so->pending_count++];
    slot->ip           = (uint8_t)ip;
    slot->inst         = (uint8_t)inst;
    slot->reserved     = 0u;
    slot->span         = 1u;
    slot->seqno        = seqno;
    slot->target_value = target_value;

    rdna4_poll_syncobj_locked(c, so);
}

/* Find the earliest pending timeline point whose target_value satisfies `target`. */
static bool rdna4_syncobj_find_wait_fence_locked(const struct rdna4_client_syncobj *so,
                                                 uint64_t target,
                                                 struct rdna4_syncobj_pending *out_pt) {
    if (!so || !so->in_use || so->pending_count == 0u || !out_pt)
        return false;
    bool found = false;
    struct rdna4_syncobj_pending best = {};
    for (uint32_t i = 0u; i < so->pending_count; i++) {
        const struct rdna4_syncobj_pending *p = &so->pending[i];
        if (p->target_value < target)
            continue;
        if (!found ||
            p->target_value < best.target_value ||
            (p->target_value == best.target_value && p->seqno < best.seqno)) {
            best  = *p;
            found = true;
        }
    }
    if (found)
        *out_pt = best;
    return found;
}

static void rdna4_zero_vram_range(struct rdna4_device *adev, uint64_t vram_off, uint64_t size) {
    if (!adev || size == 0)
        return;

    if (adev->bus.vram_cpu_ptr) {
        void *ptr = adev->bus.vram_cpu_ptr(adev->bus.ctx, vram_off, size);
        if (ptr) {
            memset(ptr, 0, (size_t)size);
            rdna4_wmb();
            return;
        }
    }

    if (adev->bus.vram_write) {
        uint8_t *zeros = (uint8_t *)rdna4_zalloc(RDNA4_PAGE_SIZE);
        if (!zeros)
            return;
        uint64_t done = 0;
        while (done < size) {
            uint64_t chunk = RDNA4_MIN(size - done, RDNA4_PAGE_SIZE);
            if (adev->bus.vram_write(adev->bus.ctx, vram_off + done, zeros, chunk) != RDNA4_OK)
                break;
            done += chunk;
        }
        rdna4_free(zeros, RDNA4_PAGE_SIZE);
    }
}

static inline void stats_sub_sat_u64(uint64_t *val, uint64_t delta) {
    uint64_t cur = __atomic_load_n(val, __ATOMIC_RELAXED);
    for (;;) {
        uint64_t next = (cur >= delta) ? (cur - delta) : 0ULL;
        if (__atomic_compare_exchange_n(val, &cur, next, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

static inline void stats_sub_sat_u32(uint32_t *val, uint32_t delta) {
    uint32_t cur = __atomic_load_n(val, __ATOMIC_RELAXED);
    for (;;) {
        uint32_t next = (cur >= delta) ? (cur - delta) : 0u;
        if (__atomic_compare_exchange_n(val, &cur, next, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

static void rdna4_detach_bo_locked(struct rdna4_client_state *c,
                                   struct rdna4_client_bo *bo,
                                   struct rdna4_vram_region *out_vram,
                                   struct rdna4_dma_buf *out_dma,
                                   bool *out_need_vm_drain) {
    if (out_vram)          memset(out_vram, 0, sizeof(*out_vram));
    if (out_dma)           memset(out_dma, 0, sizeof(*out_dma));
    if (out_need_vm_drain) *out_need_vm_drain = false;

    if (!bo || !bo->in_use)
        return;

    struct rdna4_device *adev = c->adev;
    bool had_va_maps = false;

    /* Unmap any GPUVA ranges still referencing this BO (bounded by va_maps_hi) */
    for (uint32_t i = 0; i < c->va_maps_hi; i++) {
        struct rdna4_client_va_map *m = &c->va_maps[i];
        if (m->in_use && m->bo_handle == bo->handle) {
            if (c->vm)
                (void)rdna4_vm_unmap(c->vm, m->va_start, m->size);
            m->in_use = false;
            had_va_maps = true;
            if (c->num_va_maps > 0)
                c->num_va_maps--;
        }
    }
    if (had_va_maps) {
        rdna4_trim_va_maps_hi_locked(c);
        /*
         * BO still had active GPUVA mappings when destroyed (caller did not
         * explicitly unmap first): drain in-flight GPU work and flush TLBs
         * before releasing physical VRAM/GTT backing.
         */
        if (out_need_vm_drain)
            *out_need_vm_drain = true;
    }

    if (bo->domain == RDNA4_DOMAIN_VRAM) {
        if (!bo->is_scanout && bo->vram_reg.size > 0 && out_vram)
            *out_vram = bo->vram_reg;
    } else if (bo->domain == RDNA4_DOMAIN_GTT) {
        if (bo->dma_buf.size > 0) {
            stats_sub_sat_u64(&adev->stats.gtt_allocated_bytes, bo->dma_buf.size);
            if (bo->is_host_import) {
                if (c->host_import_bytes >= bo->dma_buf.size)
                    c->host_import_bytes -= bo->dma_buf.size;
                else
                    c->host_import_bytes = 0ULL;
                if (out_need_vm_drain)
                    *out_need_vm_drain = true;
            }
            if (out_dma)
                *out_dma = bo->dma_buf;
        }
    }

    stats_sub_sat_u32(&adev->stats.active_bos, 1u);

    memset(bo, 0, sizeof(*bo));
    if (c->num_bos > 0)
        c->num_bos--;
    rdna4_trim_bos_hi_locked(c);
}

static void rdna4_destroy_bo_locked(struct rdna4_client_state *c, struct rdna4_client_bo *bo) {
    struct rdna4_vram_region vram_reg;
    struct rdna4_dma_buf dma_buf;
    rdna4_detach_bo_locked(c, bo, &vram_reg, &dma_buf, nullptr);

    struct rdna4_device *adev = c->adev;
    if (vram_reg.size > 0)
        rdna4_vram_free(adev, &vram_reg);
    if (dma_buf.size > 0)
        rdna4_dma_free_guarded(adev, &dma_buf);

    uint64_t vram_used = 0, vis_used = 0;
    rdna4_vram_get_usage(adev, &vram_used, &vis_used);
    __atomic_store_n(&adev->stats.vram_allocated_bytes, vram_used, __ATOMIC_RELAXED);
    __atomic_store_n(&adev->stats.vram_visible_allocated_bytes, vis_used, __ATOMIC_RELAXED);
}

/* =========================================================================
 * Individual Selector Handlers
 * ========================================================================= */

static int uc_handle_get_info(struct rdna4_client_state *c,
                              void *out_buf, size_t *out_size) {
    if (!out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_hw_info))
        return RDNA4_ERR_INVAL;

    struct rdna4_device *adev = c->adev;
    struct rdna4_uapi_hw_info *info = (struct rdna4_uapi_hw_info *)out_buf;
    memcpy(info, &adev->hw_info, sizeof(*info));

    info->uapi_version_major = RDNA4_UAPI_VERSION_MAJOR;
    info->uapi_version_minor = RDNA4_UAPI_VERSION_MINOR;
    info->vendor_id          = adev->vendor_id ? adev->vendor_id : 0x1002u;
    info->device_id          = adev->device_id ? adev->device_id : 0x7590u;
    info->revision_id        = adev->revision_id;
    info->pci_domain         = adev->pci_domain;
    info->pci_bus            = adev->pci_bus;
    info->pci_dev            = adev->pci_dev;
    info->pci_func           = adev->pci_func;

    if (info->va_start == 0)
        info->va_start = 0x0000000000200000ULL;
    if (info->va_end == 0)
        info->va_end = 0x0000800000000000ULL;

    uint64_t vram_used = 0, vis_used = 0;
    rdna4_vram_get_usage(adev, &vram_used, &vis_used);
    info->vram_usage = vram_used;
    info->gtt_usage  = adev->stats.gtt_allocated_bytes;

    if (adev->smu.initialized) {
        info->cur_engine_clk_khz = adev->smu.last_telemetry.gfxclk_mhz * 1000u;
        info->cur_memory_clk_khz = adev->smu.last_telemetry.uclk_mhz * 1000u;
        info->smu_fw_version     = adev->smu.smu_version;
    }

    if (adev->fw[RDNA4_FW_GC_PFP].ucode_version != 0u)
        info->pfp_fw_version  = adev->fw[RDNA4_FW_GC_PFP].ucode_version;
    if (adev->fw[RDNA4_FW_GC_ME].ucode_version != 0u)
        info->me_fw_version   = adev->fw[RDNA4_FW_GC_ME].ucode_version;
    if (adev->fw[RDNA4_FW_GC_MEC].ucode_version != 0u)
        info->mec_fw_version  = adev->fw[RDNA4_FW_GC_MEC].ucode_version;
    if (adev->mes.mes_version != 0u)
        info->mes_fw_version  = adev->mes.mes_version;
    else if (adev->fw[RDNA4_FW_GC_UNI_MES].ucode_version != 0u)
        info->mes_fw_version  = adev->fw[RDNA4_FW_GC_UNI_MES].ucode_version;
    else if (adev->fw[RDNA4_FW_GC_MES].ucode_version != 0u)
        info->mes_fw_version  = adev->fw[RDNA4_FW_GC_MES].ucode_version;
    if (adev->fw[RDNA4_FW_SDMA0].ucode_version != 0u)
        info->sdma_fw_version = adev->fw[RDNA4_FW_SDMA0].ucode_version;
    if (adev->fw[RDNA4_FW_DCN_DMUB].ucode_version != 0u)
        info->dmub_fw_version = adev->fw[RDNA4_FW_DCN_DMUB].ucode_version;

    info->has_display    = adev->display.active ? 1u : 0u;
    info->is_egpu_tunnel = adev->is_egpu_tunnel ? 1u : 0u;
    info->is_simulated   = adev->is_simulated ? 1u : 0u;
    info->marketing_flags |= (RDNA4_CAP_BO_IMPORT_HOST | RDNA4_CAP_LAZY_MEM_SYNC |
                              RDNA4_CAP_CS_COMPLETED_SEQNO);

    *out_size = sizeof(struct rdna4_uapi_hw_info);
    return RDNA4_OK;
}

/*
 * Clear a VRAM allocation using SDMA 7.0 CONST_FILL with RDNA4_SDMA_FILL_COMPRESS
 * (SDMA_PKT_CONSTANT_FILL_HEADER_COMPRESS(1)), matching Linux amdgpu_ttm_clear_buffer().
 * On GFX12, this zeroes both raw GDDR6 bytes and the hardware's hidden per-256B-sector
 * DCC compression metadata table via VMID-0 MC addressing (adev->gmc.vram_start + offset).
 * Must be called OUTSIDE c->lock.
 */
static int rdna4_clear_vram_bo_sdma(struct rdna4_device *adev,
                                    const struct rdna4_vram_region *reg) {
    if (!adev || !reg || reg->size == 0ULL)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost || !adev->gmc.initialized)
        return RDNA4_ERR_NODEV;

    uint32_t sdma_inst = RDNA4_NUM_SDMA_RINGS;
    for (uint32_t i = 0u; i < RDNA4_NUM_SDMA_RINGS; i++) {
        if (adev->sdma_rings[i].ready) {
            sdma_inst = i;
            break;
        }
    }
    if (sdma_inst >= RDNA4_NUM_SDMA_RINGS)
        return RDNA4_ERR_NODEV;

    const uint64_t mc_addr = adev->gmc.vram_start + reg->offset;
    uint64_t fill_seq = 0ULL;
    int rc = rdna4_sdma7_const_fill(adev, sdma_inst, mc_addr, reg->size, 0u, &fill_seq);
    if (rc != RDNA4_OK)
        return rc;

    const uint64_t cfg_ms = adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000ULL;
    const uint64_t wait_ms = adev->is_simulated ? cfg_ms : RDNA4_MAX(cfg_ms, 5000ULL);
    return rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, sdma_inst, fill_seq, wait_ms);
}

static int uc_handle_bo_create(struct rdna4_client_state *c,
                               const void *in_buf, size_t in_size,
                               void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_bo_create_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_bo_create_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_bo_create_in *in =
        (const struct rdna4_uapi_bo_create_in *)in_buf;
    struct rdna4_uapi_bo_create_out *out =
        (struct rdna4_uapi_bo_create_out *)out_buf;

    if (in->size == 0 || in->domains == 0)
        return RDNA4_ERR_INVAL;
    if (in->alignment != 0 && (!rdna4_is_pow2(in->alignment) || in->alignment > RDNA4_HUGE_2M))
        return RDNA4_ERR_INVAL;

    struct rdna4_device *adev = c->adev;

    /* Pick target domain */
    uint32_t target_domain = 0;
    if (in->domains & RDNA4_DOMAIN_VRAM)
        target_domain = RDNA4_DOMAIN_VRAM;
    else if (in->domains & (RDNA4_DOMAIN_GTT | RDNA4_DOMAIN_CPU))
        target_domain = RDNA4_DOMAIN_GTT;
    else
        return RDNA4_ERR_INVAL;

    /* Compute alignment: automatic 64 KiB / 2 MiB huge-page alignment */
    uint64_t align = in->alignment;
    if (align == 0) {
        if (in->size >= RDNA4_HUGE_2M) {
            align = RDNA4_HUGE_2M;
        } else if ((in->flags & RDNA4_BO_HUGE_PAGE_HINT) != 0) {
            align = (in->size >= RDNA4_HUGE_2M) ? RDNA4_HUGE_2M : RDNA4_HUGE_64K;
        } else if (target_domain == RDNA4_DOMAIN_VRAM && in->size >= RDNA4_HUGE_64K) {
            align = RDNA4_HUGE_64K;
        } else {
            align = RDNA4_PAGE_SIZE;
        }
    } else if (align < RDNA4_PAGE_SIZE) {
        align = RDNA4_PAGE_SIZE;
    }

    /*
     * GFX12 hardware DCC requires 64 KiB physical alignment and size rounding on
     * Navi 44 (16 TCCs: gmc_v12_0_get_dcc_alignment = (16 / 4) * 16 * 1024 = 64 KiB).
     */
    if (target_domain == RDNA4_DOMAIN_VRAM &&
        (in->flags & RDNA4_BO_GFX12_DCC) != 0u &&
        align < RDNA4_HUGE_64K) {
        align = RDNA4_HUGE_64K;
    }

    /* Check overflow on alignment round-up and device memory bounds */
    if (in->size > UINT64_MAX - (align - 1ULL))
        return RDNA4_ERR_OVERFLOW;
    uint64_t alloc_size = RDNA4_ALIGN_UP(in->size, align);
    uint64_t max_bo_size = RDNA4_MAX(adev->gmc.vram_size, adev->hw_info.gtt_size);
    if (max_bo_size == 0)
        max_bo_size = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    if (alloc_size == 0 || alloc_size > max_bo_size)
        return RDNA4_ERR_NOMEM;

    /*
     * Perform VRAM allocation, BAR0 zero-fill, and GTT scatter-gather DMA
     * allocation + page zeroing OUTSIDE c->lock so concurrent CS_SUBMIT and
     * SYNCOBJ_WAIT on the render thread never stall behind BO churn.
     */
    struct rdna4_client_bo tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.in_use    = true;
    tmp.flags     = in->flags;
    tmp.alignment = align;
    tmp.size      = alloc_size;

    int rc = RDNA4_ERR_NOMEM;
    if (target_domain == RDNA4_DOMAIN_VRAM) {
        bool cpu_vis = ((in->flags & RDNA4_BO_NO_CPU_ACCESS) == 0) &&
                       (((in->flags & RDNA4_BO_CPU_ACCESS_REQUIRED) != 0) ||
                        ((in->flags & RDNA4_BO_SCANOUT) != 0));
        rc = rdna4_vram_alloc(adev, alloc_size, align, cpu_vis, &tmp.vram_reg);
        if (rc == RDNA4_OK) {
            tmp.domain = RDNA4_DOMAIN_VRAM;
            if ((tmp.flags & RDNA4_BO_GFX12_DCC) != 0u) {
                /*
                 * Always initialize every new/reused GFX12_DCC VRAM BO (including
                 * NO_CPU_ACCESS / !visible) via SDMA7 CONST_FILL(COMPRESS=1) so hidden
                 * GFX12 DCC metadata never contains stale keys from prior allocations.
                 */
                int clear_rc = rdna4_clear_vram_bo_sdma(adev, &tmp.vram_reg);
                if (clear_rc != RDNA4_OK) {
                    if (adev->device_lost) {
                        rdna4_vram_free(adev, &tmp.vram_reg);
                        return RDNA4_ERR_NODEV;
                    }
                    RDNA4_WARN("uc: SDMA7 DCC clear skipped/failed (rc=%d, size=%llu) — disabling PTE.D\n",
                               clear_rc, (unsigned long long)tmp.vram_reg.size);
                    tmp.flags &= ~RDNA4_BO_GFX12_DCC;
                    if ((in->flags & RDNA4_BO_VRAM_CLEARED) != 0u && tmp.vram_reg.visible)
                        rdna4_zero_vram_range(adev, tmp.vram_reg.offset, tmp.vram_reg.size);
                }
            } else if ((in->flags & RDNA4_BO_VRAM_CLEARED) != 0u) {
                if (tmp.vram_reg.visible) {
                    rdna4_zero_vram_range(adev, tmp.vram_reg.offset, tmp.vram_reg.size);
                } else {
                    (void)rdna4_clear_vram_bo_sdma(adev, &tmp.vram_reg);
                }
            }
        } else if (((in->domains & RDNA4_DOMAIN_GTT) != 0) ||
                   (cpu_vis && (in->flags & RDNA4_BO_SCANOUT) == 0)) {
            /*
             * Fallback to GTT when allowed by caller domains OR when the
             * 256 MiB BAR0 CPU-visible VRAM window is full for a non-scanout
             * CPU-accessible BO (matches Linux amdgpu TTM VRAM|GTT placement).
             * Private (NO_CPU_ACCESS) BOs stay strictly in 16 GiB local VRAM.
             */
            target_domain = RDNA4_DOMAIN_GTT;
        }
    }

    if (target_domain == RDNA4_DOMAIN_GTT) {
        /* GTT / system-memory PTEs must never carry GFX12 VRAM DCC (AMDGPU_PTE_DCC) */
        tmp.flags &= ~RDNA4_BO_GFX12_DCC;
        uint32_t dma_flags = RDNA4_DMA_ZERO;
        if (in->flags & RDNA4_BO_UNCACHED)
            dma_flags |= RDNA4_DMA_UNCACHED;
        else if (in->flags & RDNA4_BO_CPU_GTT_USWC)
            dma_flags |= RDNA4_DMA_WRITECOMBINE;
        else
            dma_flags |= RDNA4_DMA_COHERENT;

        /* Scatter-gather GTT BOs use 4 KiB host pages; GPUVA alignment is handled in VA_OP_MAP */
        rc = rdna4_dma_alloc(&tmp.dma_buf, alloc_size, RDNA4_PAGE_SIZE, dma_flags);
        if (rc == RDNA4_OK) {
            tmp.domain = RDNA4_DOMAIN_GTT;
            tmp.size   = tmp.dma_buf.size;
            if (adev->bus.sim_register_dma && tmp.dma_buf.cpu_addr) {
                adev->bus.sim_register_dma(adev->bus.ctx, tmp.dma_buf.dma_addr,
                                           tmp.dma_buf.cpu_addr, tmp.dma_buf.size);
            }
        }
    }

    if (rc != RDNA4_OK)
        return rc;

    /* Commit BO slot briefly under c->lock */
    rdna4_mutex_lock(c->lock);
    if (c->closed) {
        rdna4_mutex_unlock(c->lock);
        if (tmp.domain == RDNA4_DOMAIN_VRAM)
            rdna4_vram_free(adev, &tmp.vram_reg);
        else
            rdna4_dma_free_guarded(adev, &tmp.dma_buf);
        return RDNA4_ERR_NODEV;
    }

    uint32_t slot = rdna4_alloc_bo_slot_locked(c);
    if (slot >= RDNA4_CLIENT_MAX_BOS) {
        rdna4_mutex_unlock(c->lock);
        if (tmp.domain == RDNA4_DOMAIN_VRAM)
            rdna4_vram_free(adev, &tmp.vram_reg);
        else
            rdna4_dma_free_guarded(adev, &tmp.dma_buf);
        return RDNA4_ERR_NOMEM;
    }

    tmp.handle     = slot + 1u;
    tmp.mmap_token = (uint64_t)(RDNA4_MMAP_TOKEN_PREFIX | (tmp.handle & RDNA4_MMAP_TOKEN_HANDLE_MSK));
    c->bos[slot]   = tmp;
    c->num_bos++;
    if (slot + 1u > c->bos_hi)
        c->bos_hi = slot + 1u;

    if (tmp.domain == RDNA4_DOMAIN_GTT)
        __atomic_add_fetch(&adev->stats.gtt_allocated_bytes, tmp.dma_buf.size, __ATOMIC_RELAXED);
    __atomic_add_fetch(&adev->stats.active_bos, 1u, __ATOMIC_RELAXED);

    uint64_t vram_used = 0, vis_used = 0;
    rdna4_vram_get_usage(adev, &vram_used, &vis_used);
    __atomic_store_n(&adev->stats.vram_allocated_bytes, vram_used, __ATOMIC_RELAXED);
    __atomic_store_n(&adev->stats.vram_visible_allocated_bytes, vis_used, __ATOMIC_RELAXED);

    memset(out, 0, sizeof(*out));
    out->handle         = tmp.handle;
    out->actual_domain  = tmp.domain;
    out->allocated_size = tmp.size;
    out->mmap_token     = tmp.mmap_token;
    out->vram_offset    = (tmp.domain == RDNA4_DOMAIN_VRAM) ? tmp.vram_reg.offset : 0ULL;

    rdna4_mutex_unlock(c->lock);
    *out_size = sizeof(struct rdna4_uapi_bo_create_out);
    return RDNA4_OK;
}

static int uc_handle_bo_destroy(struct rdna4_client_state *c,
                                const void *in_buf, size_t in_size) {
    if (!in_buf || in_size < sizeof(uint32_t))
        return RDNA4_ERR_INVAL;

    uint32_t handle = 0;
    memcpy(&handle, in_buf, sizeof(handle));

    struct rdna4_vram_region vram_reg;
    struct rdna4_dma_buf dma_buf;
    bool need_vm_drain = false;
    uint64_t vm_id = 0ULL;

    rdna4_mutex_lock(c->lock);
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, handle);
    if (!bo) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOENT;
    }
    vm_id = c->vm ? rdna4_vm_get_id(c->vm) : 0ULL;
    rdna4_detach_bo_locked(c, bo, &vram_reg, &dma_buf, &need_vm_drain);
    rdna4_mutex_unlock(c->lock);

    struct rdna4_device *adev = c->adev;
    /*
     * For host-imported BOs or BOs destroyed while still holding active GPUVA
     * mappings, drain all in-flight GPU fences on this VM and flush TLBs
     * OUTSIDE c->lock BEFORE freeing VRAM or unwiring/releasing DMA pages.
     */
    if (need_vm_drain && adev && vm_id != 0ULL)
        rdna4_gmc12_flush_vm_if_active(adev, vm_id, true);

    if (vram_reg.size > 0) {
        rdna4_vram_free(adev, &vram_reg);
        uint64_t vram_used = 0, vis_used = 0;
        rdna4_vram_get_usage(adev, &vram_used, &vis_used);
        __atomic_store_n(&adev->stats.vram_allocated_bytes, vram_used, __ATOMIC_RELAXED);
        __atomic_store_n(&adev->stats.vram_visible_allocated_bytes, vis_used, __ATOMIC_RELAXED);
    }
    if (dma_buf.size > 0)
        rdna4_dma_free_guarded(adev, &dma_buf);

    return RDNA4_OK;
}

static int uc_handle_bo_get_mmap_token(struct rdna4_client_state *c,
                                       const void *in_buf, size_t in_size,
                                       void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(uint32_t) || !out_buf || !out_size ||
        *out_size < sizeof(uint64_t))
        return RDNA4_ERR_INVAL;

    uint32_t handle = 0;
    memcpy(&handle, in_buf, sizeof(handle));

    rdna4_mutex_lock(c->lock);
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, handle);
    if (!bo) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOENT;
    }

    if (bo->is_host_import) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_ACCESS;
    }

    if (bo->domain == RDNA4_DOMAIN_VRAM && !bo->vram_reg.visible &&
        (bo->vram_reg.offset + bo->size > c->adev->gmc.vram_visible_size)) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_ACCESS;
    }

    if (*out_size >= sizeof(struct rdna4_uapi_bo_create_out)) {
        struct rdna4_uapi_bo_create_out *out = (struct rdna4_uapi_bo_create_out *)out_buf;
        memset(out, 0, sizeof(*out));
        out->handle         = bo->handle;
        out->actual_domain  = bo->domain;
        out->allocated_size = bo->size;
        out->mmap_token     = bo->mmap_token;
        out->vram_offset    = (bo->domain == RDNA4_DOMAIN_VRAM) ? bo->vram_reg.offset : 0ULL;
        *out_size = sizeof(struct rdna4_uapi_bo_create_out);
    } else {
        uint64_t token = bo->mmap_token;
        memcpy(out_buf, &token, sizeof(token));
        *out_size = sizeof(token);
    }

    rdna4_mutex_unlock(c->lock);
    return RDNA4_OK;
}

static int uc_handle_bo_import_iosurface(struct rdna4_client_state *c,
                                         const void *in_buf, size_t in_size,
                                         void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_bo_import_iosurface_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_bo_create_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_bo_import_iosurface_in *in =
        (const struct rdna4_uapi_bo_import_iosurface_in *)in_buf;
    if (in->iosurface_id == 0)
        return RDNA4_ERR_INVAL;

    /*
     * Allocate a coherent GTT staging BO tagged with the IOSurfaceID.
     * RDNA4Core remains strictly BootKC-safe (no direct IOSurface.kext symbol
     * import); WindowServer/RDNA4Accel perform zero-copy scanout presentation.
     */
    struct rdna4_uapi_bo_create_in create_in;
    memset(&create_in, 0, sizeof(create_in));
    create_in.size      = RDNA4_HUGE_64K;
    create_in.alignment = RDNA4_PAGE_SIZE;
    create_in.domains   = RDNA4_DOMAIN_GTT;
    create_in.flags     = in->flags | RDNA4_BO_CPU_ACCESS_REQUIRED;

    int rc = uc_handle_bo_create(c, &create_in, sizeof(create_in), out_buf, out_size);
    if (rc != RDNA4_OK)
        return rc;

    struct rdna4_uapi_bo_create_out *out = (struct rdna4_uapi_bo_create_out *)out_buf;
    rdna4_mutex_lock(c->lock);
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, out->handle);
    if (bo) {
        bo->is_iosurface = true;
        bo->iosurface_id = in->iosurface_id;
    }
    rdna4_mutex_unlock(c->lock);
    return RDNA4_OK;
}

static int uc_handle_bo_get_scanout(struct rdna4_client_state *c,
                                    void *out_buf, size_t *out_size) {
    if (!out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_bo_create_out))
        return RDNA4_ERR_INVAL;

    struct rdna4_device *adev = c->adev;
    if (adev->display.scanout_size == 0)
        return RDNA4_ERR_NOENT;

    rdna4_mutex_lock(c->lock);
    uint32_t slot = rdna4_alloc_bo_slot_locked(c);
    if (slot >= RDNA4_CLIENT_MAX_BOS) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOMEM;
    }

    struct rdna4_client_bo *bo = &c->bos[slot];
    memset(bo, 0, sizeof(*bo));
    bo->in_use           = true;
    bo->is_scanout       = true;
    bo->handle           = slot + 1u;
    bo->domain           = RDNA4_DOMAIN_VRAM;
    bo->flags            = RDNA4_BO_SCANOUT | RDNA4_BO_CPU_ACCESS_REQUIRED;
    bo->alignment        = RDNA4_HUGE_64K;
    bo->size             = RDNA4_ALIGN_UP(adev->display.scanout_size, RDNA4_PAGE_SIZE);
    bo->vram_reg.offset  = adev->display.scanout_vram_offset;
    bo->vram_reg.size    = bo->size;
    bo->vram_reg.visible = true;
    bo->mmap_token       = (uint64_t)(RDNA4_MMAP_TOKEN_PREFIX | (bo->handle & RDNA4_MMAP_TOKEN_HANDLE_MSK));

    c->num_bos++;
    if (slot + 1u > c->bos_hi)
        c->bos_hi = slot + 1u;
    __atomic_add_fetch(&adev->stats.active_bos, 1u, __ATOMIC_RELAXED);

    struct rdna4_uapi_bo_create_out *out = (struct rdna4_uapi_bo_create_out *)out_buf;
    memset(out, 0, sizeof(*out));
    out->handle         = bo->handle;
    out->actual_domain  = bo->domain;
    out->allocated_size = bo->size;
    out->mmap_token     = bo->mmap_token;
    out->vram_offset    = bo->vram_reg.offset;

    rdna4_mutex_unlock(c->lock);
    *out_size = sizeof(struct rdna4_uapi_bo_create_out);
    return RDNA4_OK;
}

static int uc_handle_bo_import_host(struct rdna4_client_state *c,
                                    const void *in_buf, size_t in_size,
                                    void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_bo_import_host_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_bo_import_host_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_bo_import_host_in *in =
        (const struct rdna4_uapi_bo_import_host_in *)in_buf;
    struct rdna4_uapi_bo_import_host_out *out =
        (struct rdna4_uapi_bo_import_host_out *)out_buf;

    if (in->reserved != 0u)
        return RDNA4_ERR_INVAL;
    if ((in->flags & ~(RDNA4_BO_UNCACHED | RDNA4_BO_HOST_READONLY)) != 0u)
        return RDNA4_ERR_INVAL;
    if (in->size < RDNA4_PAGE_SIZE || in->size > RDNA4_HOST_IMPORT_MAX_BO)
        return RDNA4_ERR_INVAL;
    if (!RDNA4_IS_ALIGNED(in->host_va, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(in->size, RDNA4_PAGE_SIZE) ||
        in->host_va < 0x10000ULL || in->host_va > UINT64_MAX - in->size)
        return RDNA4_ERR_INVAL;

    /* Advisory quota & task capture under brief c->lock (prepare() runs unlocked!) */
    void *owning_task = nullptr;
    rdna4_mutex_lock(c->lock);
    if (c->closed) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NODEV;
    }
    if (c->num_bos >= RDNA4_CLIENT_MAX_BOS ||
        in->size > RDNA4_HOST_IMPORT_CLIENT_CAP ||
        c->host_import_bytes > RDNA4_HOST_IMPORT_CLIENT_CAP - in->size) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOMEM;
    }
    owning_task = c->owning_task;
    rdna4_mutex_unlock(c->lock);

    struct rdna4_device *adev = c->adev;
    struct rdna4_bar_range bars[3];
    uint32_t nbars = 0u;
    if (adev->bar0_phys != 0ULL && adev->bar0_size != 0ULL) {
        bars[nbars].base = adev->bar0_phys;
        bars[nbars].size = adev->bar0_size;
        nbars++;
    }
    if (adev->bar2_phys != 0ULL && adev->bar2_size != 0ULL) {
        bars[nbars].base = adev->bar2_phys;
        bars[nbars].size = adev->bar2_size;
        nbars++;
    }
    if (adev->bar5_phys != 0ULL && adev->bar5_size != 0ULL) {
        bars[nbars].base = adev->bar5_phys;
        bars[nbars].size = adev->bar5_size;
        nbars++;
    }

    struct rdna4_client_bo tmp;
    memset(&tmp, 0, sizeof(tmp));
    bool is_ro = false;
    int rc = rdna4_dma_import_host(&tmp.dma_buf,
                                   owning_task,
                                   in->host_va,
                                   in->size,
                                   (in->flags & RDNA4_BO_HOST_READONLY) != 0u,
                                   bars,
                                   nbars,
                                   &is_ro);
    if (rc != RDNA4_OK)
        return rc;

    tmp.in_use         = true;
    tmp.is_host_import = true;
    tmp.host_ro        = is_ro;
    tmp.domain         = RDNA4_DOMAIN_GTT;
    tmp.flags          = (in->flags & RDNA4_BO_UNCACHED) | (is_ro ? RDNA4_BO_HOST_READONLY : 0u);
    tmp.alignment      = RDNA4_PAGE_SIZE;
    tmp.size           = tmp.dma_buf.size;
    tmp.mmap_token     = 0ULL; /* Host-imported BOs cannot be remapped via clientMemoryForType */

    /* Authoritative cap check and slot commit under c->lock */
    rdna4_mutex_lock(c->lock);
    if (c->closed) {
        rdna4_mutex_unlock(c->lock);
        rdna4_dma_free_guarded(adev, &tmp.dma_buf);
        return RDNA4_ERR_NODEV;
    }
    if (tmp.size > RDNA4_HOST_IMPORT_CLIENT_CAP ||
        c->host_import_bytes > RDNA4_HOST_IMPORT_CLIENT_CAP - tmp.size) {
        rdna4_mutex_unlock(c->lock);
        rdna4_dma_free_guarded(adev, &tmp.dma_buf);
        return RDNA4_ERR_NOMEM;
    }
    uint32_t slot = rdna4_alloc_bo_slot_locked(c);
    if (slot >= RDNA4_CLIENT_MAX_BOS) {
        rdna4_mutex_unlock(c->lock);
        rdna4_dma_free_guarded(adev, &tmp.dma_buf);
        return RDNA4_ERR_NOMEM;
    }

    tmp.handle   = slot + 1u;
    c->bos[slot] = tmp;
    c->num_bos++;
    if (slot + 1u > c->bos_hi)
        c->bos_hi = slot + 1u;
    c->host_import_bytes += tmp.size;

    __atomic_add_fetch(&adev->stats.gtt_allocated_bytes, tmp.size, __ATOMIC_RELAXED);
    __atomic_add_fetch(&adev->stats.active_bos, 1u, __ATOMIC_RELAXED);

    memset(out, 0, sizeof(*out));
    out->handle         = tmp.handle;
    out->actual_domain  = RDNA4_DOMAIN_GTT;
    out->allocated_size = tmp.size;
    out->out_flags      = is_ro ? RDNA4_BO_HOST_READONLY : 0u;
    out->reserved       = 0u;

    rdna4_mutex_unlock(c->lock);
    *out_size = sizeof(struct rdna4_uapi_bo_import_host_out);
    return RDNA4_OK;
}

static int uc_handle_va_op(struct rdna4_client_state *c,
                           const void *in_buf, size_t in_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_va_op_in))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_va_op_in *in = (const struct rdna4_uapi_va_op_in *)in_buf;
    if (in->map_size == 0 ||
        !RDNA4_IS_ALIGNED(in->va_address, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(in->map_size, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(in->offset_in_bo, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;

    if (in->va_address > UINT64_MAX - in->map_size)
        return RDNA4_ERR_OVERFLOW;

    uint64_t va_min = c->adev->hw_info.va_start ? c->adev->hw_info.va_start : 0x200000ULL;
    uint64_t va_max = c->adev->hw_info.va_end   ? c->adev->hw_info.va_end   : 0x0000800000000000ULL;
    if (in->va_address < va_min || (in->va_address + in->map_size) > va_max)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(c->lock);
    if (c->closed || !c->vm) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NODEV;
    }
    int rc = RDNA4_OK;
    uint64_t req_start = in->va_address;
    uint64_t req_end   = in->va_address + in->map_size;

    if (in->opcode == RDNA4_VA_OP_UNMAP || in->opcode == RDNA4_VA_OP_CLEAR ||
        in->opcode == RDNA4_VA_OP_REPLACE) {
        /* Pre-check slot capacity for any interior split before mutating VM or table */
        uint32_t splits_needed = 0u;
        for (uint32_t i = 0; i < c->va_maps_hi; i++) {
            const struct rdna4_client_va_map *m = &c->va_maps[i];
            if (!m->in_use)
                continue;
            uint64_t m_end = m->va_start + m->size;
            if (m->va_start < req_start && m_end > req_end)
                splits_needed++;
        }
        uint32_t replace_slot_need = (in->opcode == RDNA4_VA_OP_REPLACE) ? 1u : 0u;
        if (splits_needed > 0u &&
            c->num_va_maps + splits_needed + replace_slot_need > RDNA4_CLIENT_MAX_VA_MAPS) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOMEM;
        }

        rc = rdna4_vm_unmap(c->vm, req_start, in->map_size);
        uint32_t scan_hi = c->va_maps_hi;
        for (uint32_t i = 0; i < scan_hi; i++) {
            struct rdna4_client_va_map *m = &c->va_maps[i];
            if (!m->in_use)
                continue;
            uint64_t m_start = m->va_start;
            uint64_t m_end   = m_start + m->size;
            if (m_end <= req_start || m_start >= req_end)
                continue;

            if (m_start >= req_start && m_end <= req_end) {
                /* Wholly covered */
                m->in_use = false;
                if (c->num_va_maps > 0)
                    c->num_va_maps--;
            } else if (m_start < req_start && m_end <= req_end) {
                /* Trim right tail */
                m->size = req_start - m_start;
            } else if (m_start >= req_start && m_end > req_end) {
                /* Trim left head */
                uint64_t trim = req_end - m_start;
                m->va_start      = req_end;
                m->size          = m_end - req_end;
                m->offset_in_bo += trim;
            } else {
                /* Interior split: keep [m_start, req_start) in m, create [req_end, m_end) */
                uint32_t split_slot = rdna4_alloc_va_slot_locked(c);
                if (split_slot < RDNA4_CLIENT_MAX_VA_MAPS) {
                    struct rdna4_client_va_map *r = &c->va_maps[split_slot];
                    r->in_use       = true;
                    r->bo_handle    = m->bo_handle;
                    r->flags        = m->flags;
                    r->va_start     = req_end;
                    r->size         = m_end - req_end;
                    r->offset_in_bo = m->offset_in_bo + (req_end - m_start);
                    c->num_va_maps++;
                    if (split_slot + 1u > c->va_maps_hi)
                        c->va_maps_hi = split_slot + 1u;
                }
                m->size = req_start - m_start;
            }
        }
        rdna4_trim_va_maps_hi_locked(c);
        if (in->opcode != RDNA4_VA_OP_REPLACE) {
            rdna4_mutex_unlock(c->lock);
            return rc;
        }
    }

    if (in->opcode == RDNA4_VA_OP_MAP || in->opcode == RDNA4_VA_OP_REPLACE) {
        if (in->opcode == RDNA4_VA_OP_MAP) {
            for (uint32_t i = 0; i < c->va_maps_hi; i++) {
                const struct rdna4_client_va_map *m = &c->va_maps[i];
                if (!m->in_use)
                    continue;
                uint64_t m_end = m->va_start + m->size;
                if (m->va_start < req_end && m_end > req_start) {
                    rdna4_mutex_unlock(c->lock);
                    return RDNA4_ERR_INVAL;
                }
            }
        }

        struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, in->bo_handle);
        if (!bo) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOENT;
        }
        if (in->offset_in_bo > bo->size || in->map_size > bo->size - in->offset_in_bo) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_INVAL;
        }

        uint32_t vm_flags = in->flags;
        if (bo->host_ro && (vm_flags & RDNA4_VM_PAGE_WRITEABLE) != 0u) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_ACCESS;
        }
        if ((bo->flags & RDNA4_BO_GFX12_DCC) != 0)
            vm_flags |= RDNA4_VM_PAGE_DCC;
        if ((bo->flags & RDNA4_BO_UNCACHED) != 0)
            vm_flags = (vm_flags & ~RDNA4_VM_MTYPE_MASK) | RDNA4_VM_MTYPE_UC;

        uint32_t map_slot = rdna4_alloc_va_slot_locked(c);
        if (map_slot >= RDNA4_CLIENT_MAX_VA_MAPS) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOMEM;
        }

        if (bo->domain == RDNA4_DOMAIN_VRAM) {
            rc = rdna4_vm_map_vram(c->vm, in->va_address,
                                   bo->vram_reg.offset + in->offset_in_bo,
                                   in->map_size, vm_flags);
        } else {
            rc = rdna4_vm_map_dma(c->vm, in->va_address,
                                  &bo->dma_buf, in->offset_in_bo,
                                  in->map_size, vm_flags);
        }

        if (rc == RDNA4_OK) {
            struct rdna4_client_va_map *m = &c->va_maps[map_slot];
            m->in_use       = true;
            m->va_start     = in->va_address;
            m->size         = in->map_size;
            m->bo_handle    = bo->handle;
            m->flags        = vm_flags;
            m->offset_in_bo = in->offset_in_bo;
            c->num_va_maps++;
            if (map_slot + 1u > c->va_maps_hi)
                c->va_maps_hi = map_slot + 1u;
        }
    } else {
        rc = RDNA4_ERR_INVAL;
    }

    rdna4_mutex_unlock(c->lock);
    return rc;
}

static int uc_handle_ctx_op(struct rdna4_client_state *c,
                            const void *in_buf, size_t in_size,
                            void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_ctx_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_ctx_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_ctx_in *in = (const struct rdna4_uapi_ctx_in *)in_buf;
    struct rdna4_uapi_ctx_out *out = (struct rdna4_uapi_ctx_out *)out_buf;
    memset(out, 0, sizeof(*out));

    rdna4_mutex_lock(c->lock);
    int rc = RDNA4_OK;

    switch (in->opcode) {
    case RDNA4_CTX_OP_ALLOC: {
        uint32_t slot = RDNA4_CLIENT_MAX_CTXS;
        for (uint32_t i = 0; i < RDNA4_CLIENT_MAX_CTXS; i++) {
            if (!c->ctxs[i].in_use) {
                slot = i;
                break;
            }
        }
        if (slot == RDNA4_CLIENT_MAX_CTXS) {
            rc = RDNA4_ERR_NOMEM;
            break;
        }
        struct rdna4_client_ctx *ctx = &c->ctxs[slot];
        ctx->ctx_id          = slot + 1u;
        ctx->priority        = in->priority;
        ctx->flags           = in->flags;
        ctx->reset_counter   = 0u;
        ctx->guilty_resets   = 0u;
        ctx->innocent_resets = 0u;
        __atomic_store_n(&ctx->in_use, true, __ATOMIC_RELEASE);
        c->num_ctxs++;
        out->ctx_id = ctx->ctx_id;
        break;
    }
    case RDNA4_CTX_OP_FREE: {
        struct rdna4_client_ctx *ctx = rdna4_find_ctx_locked(c, in->ctx_id);
        if (!ctx) {
            rc = RDNA4_ERR_NOENT;
            break;
        }
        __atomic_store_n(&ctx->in_use, false, __ATOMIC_RELEASE);
        ctx->ctx_id          = 0u;
        ctx->priority        = 0;
        ctx->flags           = 0u;
        ctx->reset_counter   = 0u;
        ctx->guilty_resets   = 0u;
        ctx->innocent_resets = 0u;
        if (c->num_ctxs > 0)
            c->num_ctxs--;
        out->ctx_id = in->ctx_id;
        break;
    }
    case RDNA4_CTX_OP_QUERY_STATE: {
        struct rdna4_client_ctx *ctx = rdna4_find_ctx_locked(c, in->ctx_id);
        if (!ctx) {
            rc = RDNA4_ERR_NOENT;
            break;
        }
        out->ctx_id          = ctx->ctx_id;
        out->reset_counter   = ctx->reset_counter;
        out->guilty_resets   = ctx->guilty_resets;
        out->innocent_resets = ctx->innocent_resets;
        break;
    }
    default:
        rc = RDNA4_ERR_INVAL;
        break;
    }

    rdna4_mutex_unlock(c->lock);
    if (rc == RDNA4_OK)
        *out_size = sizeof(struct rdna4_uapi_ctx_out);
    return rc;
}

static int uc_wait_syncobjs(struct rdna4_client_state *c,
                            const struct rdna4_uapi_syncobj_point *pts,
                            uint32_t count,
                            bool wait_all,
                            bool wait_available,
                            uint64_t timeout_ns,
                            uint32_t *out_first_idx,
                            uint32_t *out_signaled_count,
                            uint64_t *out_value) {
    if (count == 0 || count > RDNA4_CS_MAX_SYNCOBJS)
        return RDNA4_ERR_INVAL;

    uint64_t start_ns = rdna4_time_ns();
    uint64_t deadline = (timeout_ns > UINT64_MAX - start_ns) ? UINT64_MAX : (start_ns + timeout_ns);

    for (;;) {
        uint32_t signaled = 0;
        uint32_t first_idx = 0;
        bool     have_first = false;
        uint64_t first_val = 0;
        bool     have_fence = false;
        enum rdna4_ip_type wait_ip = RDNA4_HW_IP_GFX;
        uint32_t wait_inst = 0;
        uint64_t wait_seqno = 0;

        rdna4_mutex_lock(c->lock);
        if (c->closed || !c->adev || c->adev->device_lost) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NODEV;
        }
        for (uint32_t i = 0; i < count; i++) {
            struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, pts[i].handle);
            if (!so) {
                rdna4_mutex_unlock(c->lock);
                return RDNA4_ERR_NOENT;
            }
            rdna4_poll_syncobj_locked(c, so);
            uint64_t target = (pts[i].point != 0) ? pts[i].point : 1ULL;
            if (so->value >= target) {
                signaled++;
                if (!have_first) {
                    have_first = true;
                    first_idx  = i;
                    first_val  = so->value;
                }
            } else {
                struct rdna4_syncobj_pending pt;
                if (rdna4_syncobj_find_wait_fence_locked(so, target, &pt)) {
                    if (wait_available) {
                        /* WAIT_AVAILABLE: fence for `target` is submitted/materialized */
                        signaled++;
                        if (!have_first) {
                            have_first = true;
                            first_idx  = i;
                            first_val  = pt.target_value;
                        }
                    } else if (!have_fence) {
                        have_fence = true;
                        wait_ip    = (enum rdna4_ip_type)pt.ip;
                        wait_inst  = pt.inst;
                        wait_seqno = pt.seqno;
                    }
                }
            }
        }
        const bool is_done = (wait_all && signaled == count) || (!wait_all && signaled > 0);
        bool registered_waiter = false;
        if (!is_done && !have_fence && timeout_ns != 0ULL) {
            __atomic_fetch_add(&c->sync_waiters, 1u, __ATOMIC_ACQ_REL);
            registered_waiter = true;
        }
        rdna4_mutex_unlock(c->lock);

        if (is_done) {
            if (out_first_idx)      *out_first_idx = first_idx;
            if (out_signaled_count) *out_signaled_count = signaled;
            if (out_value)          *out_value = first_val;
            return RDNA4_OK;
        }

        uint64_t now = rdna4_time_ns();
        if (timeout_ns == 0 || now >= deadline) {
            if (registered_waiter)
                __atomic_fetch_sub(&c->sync_waiters, 1u, __ATOMIC_ACQ_REL);
            return RDNA4_ERR_TIMEOUT;
        }

        uint64_t rem_ns = deadline - now;
        uint64_t rem_ms = (rem_ns + 999999ULL) / 1000000ULL;
        uint64_t slice_ms = RDNA4_MIN(rem_ms, have_fence ? 50ULL : 5ULL);
        if (slice_ms == 0)
            slice_ms = 1ULL;

        if (have_fence) {
            int wrc = rdna4_sched_wait_fence(c->adev, wait_ip, wait_inst, wait_seqno, slice_ms);
            if (wrc == RDNA4_ERR_RESET || wrc == RDNA4_ERR_NODEV)
                return wrc;
        } else {
            (void)rdna4_event_wait_timeout(c->sync_event, slice_ms);
            if (registered_waiter)
                __atomic_fetch_sub(&c->sync_waiters, 1u, __ATOMIC_ACQ_REL);
        }
    }
}

static int uc_handle_cs_submit(struct rdna4_client_state *c,
                               const void *in_buf, size_t in_size,
                               void *out_buf, size_t *out_size) {
    /* Flush any write-combined BAR0 CPU writes before queuing GPU work */
    rdna4_wmb();

    if (!in_buf || in_size < sizeof(struct rdna4_uapi_cs_submit_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_cs_submit_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_cs_submit_in *in =
        (const struct rdna4_uapi_cs_submit_in *)in_buf;
    struct rdna4_uapi_cs_submit_out *out =
        (struct rdna4_uapi_cs_submit_out *)out_buf;

    if (in->ip_type >= RDNA4_HW_IP_COUNT ||
        in->num_ibs > RDNA4_CS_MAX_IBS ||
        in->num_wait_syncobjs > RDNA4_CS_MAX_SYNCOBJS ||
        in->num_signal_syncobjs > RDNA4_CS_MAX_SYNCOBJS)
        return RDNA4_ERR_INVAL;

    if (c->adev->device_lost || !c->vm)
        return RDNA4_ERR_NODEV;

    /* Lock-free context validation avoids an extra c->lock round-trip on every CS submit */
    if (in->ctx_id != 0 && !rdna4_ctx_exists_fast(c, in->ctx_id))
        return RDNA4_ERR_NOENT;

    /* Wait on any prerequisite timeline/binary syncobjs before ring emission */
    if (in->num_wait_syncobjs > 0) {
        uint64_t wait_ms = c->adev->cfg.hang_timeout_ms ? c->adev->cfg.hang_timeout_ms : 2000ULL;
        int wrc = uc_wait_syncobjs(c, in->wait_syncobjs, in->num_wait_syncobjs,
                                   true, false, wait_ms * 1000000ULL,
                                   nullptr, nullptr, nullptr);
        if (wrc != RDNA4_OK)
            return wrc;
    }

    memset(out, 0, sizeof(*out));
    int rc = rdna4_sched_submit(c->adev, c->vm, in, out);
    if (rc != RDNA4_OK)
        return rc;

    if ((in->flags & RDNA4_CS_FLAG_RET_COMPLETED_SEQNO) == 0u && out->submit_time_ns == 0)
        out->submit_time_ns = rdna4_time_ns();

    /* Attach returned hardware fence to all signal syncobjs */
    if (in->num_signal_syncobjs > 0) {
        rdna4_mutex_lock(c->lock);
        for (uint32_t i = 0; i < in->num_signal_syncobjs; i++) {
            struct rdna4_client_syncobj *so =
                rdna4_find_syncobj_locked(c, in->signal_syncobjs[i].handle);
            if (!so)
                continue;
            const bool is_binary = (in->signal_syncobjs[i].point == 0ULL);
            uint64_t target = is_binary ? 1ULL : in->signal_syncobjs[i].point;
            rdna4_syncobj_add_pending_locked(c, so,
                                             (enum rdna4_ip_type)in->ip_type,
                                             in->ip_instance,
                                             out->seqno,
                                             target,
                                             is_binary);
        }
        const bool has_waiters = (__atomic_load_n(&c->sync_waiters, __ATOMIC_ACQUIRE) != 0u);
        rdna4_mutex_unlock(c->lock);
        rdna4_wake_sync_waiters_if_needed(c, has_waiters);
    }

    *out_size = sizeof(struct rdna4_uapi_cs_submit_out);
    return RDNA4_OK;
}

static int uc_handle_syncobj_op(struct rdna4_client_state *c,
                                const void *in_buf, size_t in_size,
                                void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_syncobj_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_syncobj_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_syncobj_in *in =
        (const struct rdna4_uapi_syncobj_in *)in_buf;
    struct rdna4_uapi_syncobj_out *out =
        (struct rdna4_uapi_syncobj_out *)out_buf;
    memset(out, 0, sizeof(*out));

    int rc = RDNA4_OK;

    switch (in->opcode) {
    case RDNA4_SYNCOBJ_CREATE: {
        rdna4_mutex_lock(c->lock);
        uint32_t slot = RDNA4_CLIENT_MAX_SYNCOBJS;
        for (uint32_t i = 0; i < RDNA4_CLIENT_MAX_SYNCOBJS; i++) {
            if (!c->syncobjs[i].in_use) {
                slot = i;
                break;
            }
        }
        if (slot == RDNA4_CLIENT_MAX_SYNCOBJS) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOMEM;
        }
        struct rdna4_client_syncobj *so = &c->syncobjs[slot];
        memset(so, 0, sizeof(*so));
        so->in_use = true;
        so->handle = slot + 1u;
        so->value  = ((in->flags & RDNA4_SYNCOBJ_FLAG_CREATE_SIGNALED) != 0) ? 1ULL : 0ULL;
        c->num_syncobjs++;
        out->handle = so->handle;
        out->value  = so->value;
        rdna4_mutex_unlock(c->lock);
        break;
    }
    case RDNA4_SYNCOBJ_DESTROY: {
        uint32_t cnt = (in->count > 0) ? RDNA4_MIN(in->count, RDNA4_CS_MAX_SYNCOBJS) : 1u;
        rdna4_mutex_lock(c->lock);
        for (uint32_t i = 0; i < cnt; i++) {
            struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, in->points[i].handle);
            if (!so) {
                rc = RDNA4_ERR_NOENT;
                break;
            }
            memset(so, 0, sizeof(*so));
            if (c->num_syncobjs > 0)
                c->num_syncobjs--;
        }
        rdna4_mutex_unlock(c->lock);
        break;
    }
    case RDNA4_SYNCOBJ_SIGNAL: {
        uint32_t cnt = (in->count > 0) ? RDNA4_MIN(in->count, RDNA4_CS_MAX_SYNCOBJS) : 1u;
        rdna4_mutex_lock(c->lock);
        for (uint32_t i = 0; i < cnt; i++) {
            struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, in->points[i].handle);
            if (!so) {
                rc = RDNA4_ERR_NOENT;
                break;
            }
            uint64_t val = in->points[i].point ? in->points[i].point : 1ULL;
            if (val > so->value)
                so->value = val;
            if (in->points[i].point == 0ULL)
                so->pending_count = 0u;
            else
                rdna4_syncobj_prune_satisfied_locked(so);
            out->signaled_count++;
            out->value = so->value;
        }
        const bool has_waiters = (__atomic_load_n(&c->sync_waiters, __ATOMIC_ACQUIRE) != 0u);
        rdna4_mutex_unlock(c->lock);
        rdna4_wake_sync_waiters_if_needed(c, has_waiters);
        break;
    }
    case RDNA4_SYNCOBJ_RESET: {
        uint32_t cnt = (in->count > 0) ? RDNA4_MIN(in->count, RDNA4_CS_MAX_SYNCOBJS) : 1u;
        rdna4_mutex_lock(c->lock);
        for (uint32_t i = 0; i < cnt; i++) {
            struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, in->points[i].handle);
            if (!so) {
                rc = RDNA4_ERR_NOENT;
                break;
            }
            so->value = 0ULL;
            so->pending_count = 0u;
        }
        rdna4_mutex_unlock(c->lock);
        break;
    }
    case RDNA4_SYNCOBJ_QUERY: {
        rdna4_mutex_lock(c->lock);
        struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, in->points[0].handle);
        if (!so) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOENT;
        }
        rdna4_poll_syncobj_locked(c, so);
        out->handle         = so->handle;
        out->value          = so->value;
        out->signaled_count = (so->value > 0ULL) ? 1u : 0u;
        rdna4_mutex_unlock(c->lock);
        break;
    }
    case RDNA4_SYNCOBJ_WAIT: {
        uint32_t cnt = (in->count > 0) ? in->count : 1u;
        if (cnt > RDNA4_CS_MAX_SYNCOBJS)
            return RDNA4_ERR_INVAL;
        bool wait_all       = ((in->flags & RDNA4_SYNCOBJ_FLAG_WAIT_ALL) != 0);
        bool wait_available = ((in->flags & RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE) != 0);
        rc = uc_wait_syncobjs(c, in->points, cnt, wait_all, wait_available, in->timeout_ns,
                              &out->handle, &out->signaled_count, &out->value);
        break;
    }
    case RDNA4_SYNCOBJ_TRANSFER: {
        /* Asynchronous payload transfer: points[0] = src, points[1] = dst */
        uint32_t src_handle = in->points[0].handle;
        uint64_t src_point  = in->points[0].point;
        uint32_t dst_handle = in->points[1].handle;
        uint64_t dst_point  = in->points[1].point;
        bool wake_waiters = false;

        rdna4_mutex_lock(c->lock);
        struct rdna4_client_syncobj *dst = rdna4_find_syncobj_locked(c, dst_handle);
        if (!dst) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOENT;
        }

        if (src_handle == 0u) {
            if (dst_point == 0ULL) {
                dst->value         = 0ULL;
                dst->pending_count = 0u;
            }
            out->handle         = dst->handle;
            out->value          = dst->value;
            out->signaled_count = (dst->value > 0ULL) ? 1u : 0u;
            rdna4_mutex_unlock(c->lock);
            break;
        }

        struct rdna4_client_syncobj *src = rdna4_find_syncobj_locked(c, src_handle);
        if (!src) {
            rdna4_mutex_unlock(c->lock);
            return RDNA4_ERR_NOENT;
        }

        rdna4_poll_syncobj_locked(c, src);
        rdna4_poll_syncobj_locked(c, dst);

        /* Snapshot src state before mutating dst (handles src == dst safely) */
        const uint64_t src_val = src->value;
        const bool     src_has_latest = (src->pending_count > 0u);
        struct rdna4_syncobj_pending src_latest = {};
        if (src_has_latest) {
            src_latest = src->pending[0];
            for (uint32_t i = 1u; i < src->pending_count; i++) {
                const struct rdna4_syncobj_pending *p = &src->pending[i];
                if (p->target_value > src_latest.target_value ||
                    (p->target_value == src_latest.target_value && p->seqno > src_latest.seqno))
                    src_latest = *p;
            }
        }

        const bool     dst_is_binary = (dst_point == 0ULL);
        const uint64_t dst_target = dst_is_binary ? 1ULL : dst_point;

        if (src_point == 0ULL) {
            /* Resolve src_point == 0 to latest pending point on src (binary or timeline) */
            if (src_has_latest) {
                rdna4_syncobj_add_pending_locked(c, dst,
                                                 (enum rdna4_ip_type)src_latest.ip, src_latest.inst,
                                                 src_latest.seqno, dst_target,
                                                 dst_is_binary);
                wake_waiters = true;
            } else if (src_val > 0ULL) {
                if (dst_is_binary) {
                    dst->value         = 1ULL;
                    dst->pending_count = 0u;
                } else {
                    if (dst_target > dst->value)
                        dst->value = dst_target;
                    rdna4_syncobj_prune_satisfied_locked(dst);
                }
                wake_waiters = true;
            } else {
                /* Unsignaled empty src */
                if (dst_is_binary) {
                    dst->value         = 0ULL;
                    dst->pending_count = 0u;
                }
            }
        } else {
            /* Explicit timeline src_point > 0 */
            struct rdna4_syncobj_pending src_matched = {};
            if (src_val >= src_point) {
                if (dst_is_binary) {
                    dst->value         = 1ULL;
                    dst->pending_count = 0u;
                } else {
                    if (dst_target > dst->value)
                        dst->value = dst_target;
                    rdna4_syncobj_prune_satisfied_locked(dst);
                }
                wake_waiters = true;
            } else if (rdna4_syncobj_find_wait_fence_locked(src, src_point, &src_matched)) {
                rdna4_syncobj_add_pending_locked(c, dst,
                                                 (enum rdna4_ip_type)src_matched.ip, src_matched.inst,
                                                 src_matched.seqno, dst_target,
                                                 dst_is_binary);
                wake_waiters = true;
            } else {
                rc = RDNA4_ERR_NOENT;
            }
        }

        if (rc == RDNA4_OK) {
            out->handle         = dst->handle;
            out->value          = dst->value;
            out->signaled_count = (dst->value >= dst_target) ? 1u : 0u;
        }
        const bool has_waiters =
            wake_waiters && (__atomic_load_n(&c->sync_waiters, __ATOMIC_ACQUIRE) != 0u);
        rdna4_mutex_unlock(c->lock);
        rdna4_wake_sync_waiters_if_needed(c, has_waiters);
        break;
    }
    default:
        return RDNA4_ERR_INVAL;
    }

    if (rc == RDNA4_OK)
        *out_size = sizeof(struct rdna4_uapi_syncobj_out);
    return rc;
}

static int uc_handle_smu_perf_op(struct rdna4_client_state *c,
                                 const void *in_buf, size_t in_size,
                                 void *out_buf, size_t *out_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_smu_in) ||
        !out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_smu_out))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_smu_in *in = (const struct rdna4_uapi_smu_in *)in_buf;
    struct rdna4_uapi_smu_out *out = (struct rdna4_uapi_smu_out *)out_buf;
    memset(out, 0, sizeof(*out));

    int rc = RDNA4_OK;
    switch (in->opcode) {
    case RDNA4_SMU_OP_GET_TELEMETRY:
        rc = rdna4_smu14_get_telemetry(c->adev, out);
        break;
    case RDNA4_SMU_OP_SET_PROFILE:
        rc = rdna4_smu14_set_perf_profile(c->adev, in->profile);
        if (rc == RDNA4_OK)
            (void)rdna4_smu14_get_telemetry(c->adev, out);
        break;
    case RDNA4_SMU_OP_SET_CLOCKS:
        rc = rdna4_smu14_set_clocks(c->adev, in->min_gfxclk_mhz, in->max_gfxclk_mhz);
        if (rc == RDNA4_OK)
            (void)rdna4_smu14_get_telemetry(c->adev, out);
        break;
    default:
        return RDNA4_ERR_INVAL;
    }

    if (rc == RDNA4_OK)
        *out_size = sizeof(struct rdna4_uapi_smu_out);
    return rc;
}

static int uc_handle_display_flip(struct rdna4_client_state *c,
                                  const void *in_buf, size_t in_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_display_flip_in))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_display_flip_in *in =
        (const struct rdna4_uapi_display_flip_in *)in_buf;

    const uint32_t bpp = (in->format == 2u) ? 8u : 4u;
    uint32_t eff_w = in->width;
    uint32_t eff_h = in->height;
    if ((eff_w == 0u || eff_h == 0u) && c->adev->display.num_modes > 0u &&
        c->adev->display.active_mode_idx < c->adev->display.num_modes) {
        const struct rdna4_display_mode *dm =
            &c->adev->display.modes[c->adev->display.active_mode_idx];
        if (eff_w == 0u) eff_w = dm->width;
        if (eff_h == 0u) eff_h = dm->height;
    }
    if (eff_w == 0u) eff_w = 1920u;
    if (eff_h == 0u) eff_h = 1080u;
    uint32_t eff_stride = in->stride_bytes
                              ? in->stride_bytes
                              : (uint32_t)(RDNA4_ALIGN_UP(eff_w, 64u) * bpp);
    if (eff_stride == 0u ||
        (uint64_t)eff_stride < (uint64_t)eff_w * (uint64_t)bpp ||
        (uint64_t)eff_stride > UINT64_MAX / (uint64_t)eff_h) {
        return RDNA4_ERR_INVAL;
    }
    const uint64_t req_bytes = (uint64_t)eff_stride * (uint64_t)eff_h;

    rdna4_mutex_lock(c->lock);
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, in->bo_handle);
    if (!bo) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOENT;
    }
    if (bo->domain != RDNA4_DOMAIN_VRAM || bo->size < req_bytes) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_INVAL;
    }
    uint64_t vram_off = bo->vram_reg.offset;
    rdna4_mutex_unlock(c->lock);

    int rc = rdna4_dcn401_flip(c->adev, in, vram_off);
    if (rc != RDNA4_OK)
        return rc;

    if (in->syncobj_handle != 0) {
        rdna4_mutex_lock(c->lock);
        struct rdna4_client_syncobj *so = rdna4_find_syncobj_locked(c, in->syncobj_handle);
        if (so) {
            so->value++;
            rdna4_syncobj_prune_satisfied_locked(so);
        }
        const bool has_waiters = (__atomic_load_n(&c->sync_waiters, __ATOMIC_ACQUIRE) != 0u);
        rdna4_mutex_unlock(c->lock);
        rdna4_wake_sync_waiters_if_needed(c, has_waiters);
    }

    return RDNA4_OK;
}

static int uc_handle_ring_reset(struct rdna4_client_state *c,
                                const void *in_buf, size_t in_size) {
    if (!in_buf || in_size < sizeof(uint32_t))
        return RDNA4_ERR_INVAL;

    uint32_t ip_type = 0;
    uint32_t inst = 0;
    memcpy(&ip_type, in_buf, sizeof(ip_type));
    if (in_size >= 2u * sizeof(uint32_t))
        memcpy(&inst, (const uint8_t *)in_buf + sizeof(uint32_t), sizeof(inst));

    if (ip_type >= RDNA4_HW_IP_COUNT)
        return RDNA4_ERR_INVAL;

    int rc = rdna4_sched_reset_ring(c->adev, (enum rdna4_ip_type)ip_type, inst);
    if (rc == RDNA4_OK) {
        __atomic_add_fetch(&c->adev->stats.queue_resets, 1u, __ATOMIC_RELAXED);
        rdna4_mutex_lock(c->lock);
        for (uint32_t i = 0; i < RDNA4_CLIENT_MAX_CTXS; i++) {
            if (c->ctxs[i].in_use) {
                c->ctxs[i].reset_counter++;
                c->ctxs[i].innocent_resets++;
            }
        }
        rdna4_mutex_unlock(c->lock);
    }
    return rc;
}

static int uc_handle_fw_stage(struct rdna4_client_state *c,
                              const void *in_buf, size_t in_size) {
    if (!in_buf || in_size < sizeof(struct rdna4_uapi_fw_stage_in))
        return RDNA4_ERR_INVAL;

    const struct rdna4_uapi_fw_stage_in *in =
        (const struct rdna4_uapi_fw_stage_in *)in_buf;
    if (in->fw_id >= RDNA4_FW_COUNT || in->size_bytes == 0 ||
        in->size_bytes > RDNA4_FW_MAX_STAGE_BYTES || in->user_ptr == 0)
        return RDNA4_ERR_INVAL;

#ifdef KERNEL
    uint8_t *kbuf = (uint8_t *)rdna4_alloc(in->size_bytes);
    if (!kbuf)
        return RDNA4_ERR_NOMEM;
    int cerr = copyin((user_addr_t)in->user_ptr, kbuf, (size_t)in->size_bytes);
    if (cerr != 0) {
        rdna4_free(kbuf, in->size_bytes);
        return RDNA4_ERR_ACCESS;
    }
    int rc = rdna4_fw_stage_blob(c->adev, (enum rdna4_fw_blob_id)in->fw_id,
                                 kbuf, in->size_bytes, true);
    rdna4_free(kbuf, in->size_bytes);
    return rc;
#else
    const uint8_t *ptr = (const uint8_t *)(uintptr_t)in->user_ptr;
    return rdna4_fw_stage_blob(c->adev, (enum rdna4_fw_blob_id)in->fw_id,
                               ptr, in->size_bytes, true);
#endif
}

static uint64_t uc_poll_ring_rptr(struct rdna4_ring *ring) {
    if (!ring)
        return 0ULL;

    uint64_t wptr = ring->wptr;
    uint64_t rptr = ring->last_rptr;
    if (!ring->wb_buf.cpu_addr)
        return rptr;

    rdna4_dma_sync_for_cpu(&ring->wb_buf);
    rdna4_rmb();

    /* If HW fence writeback caught up to last_seqno, ring is fully drained */
    if (ring->last_seqno > 0ULL &&
        ring->wb_buf.size >= (uint64_t)RDNA4_WB_FENCE_OFFSET + sizeof(uint64_t)) {
        const volatile uint64_t *fence_ptr =
            (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                        RDNA4_WB_FENCE_OFFSET);
        uint64_t wb_seq = *fence_ptr;
        uint64_t completed = __atomic_load_n(&ring->completed_seqno, __ATOMIC_ACQUIRE);
        if (wb_seq >= ring->last_seqno || completed >= ring->last_seqno)
            return wptr;
    }

    uint64_t pending = (wptr > rptr) ? (wptr - rptr) : 0ULL;
    if (pending == 0ULL)
        return rptr;

    if (ring->ip_type == RDNA4_HW_IP_DMA) {
        const volatile uint64_t *rptr64 =
            (const volatile uint64_t *)ring->wb_buf.cpu_addr;
        uint64_t hw_rptr_dw = (*rptr64) >> 2;
        if (hw_rptr_dw >= rptr && hw_rptr_dw <= wptr)
            return hw_rptr_dw;
        uint32_t delta = (uint32_t)(hw_rptr_dw - rptr) & ring->buf_mask;
        if ((uint64_t)delta <= pending)
            return rptr + (uint64_t)delta;
    } else {
        const volatile uint32_t *rptr32 =
            (const volatile uint32_t *)ring->wb_buf.cpu_addr;
        uint64_t hw_rptr_dw = (uint64_t)(*rptr32);
        uint32_t delta = (uint32_t)(hw_rptr_dw - rptr) & ring->buf_mask;
        if ((uint64_t)delta <= pending)
            return rptr + (uint64_t)delta;
    }
    return rptr;
}

static int uc_handle_debug_stats(struct rdna4_client_state *c,
                                 void *out_buf, size_t *out_size) {
    if (!out_buf || !out_size || *out_size < sizeof(struct rdna4_uapi_debug_stats))
        return RDNA4_ERR_INVAL;

    struct rdna4_device *adev = c->adev;
    struct rdna4_uapi_debug_stats *st = (struct rdna4_uapi_debug_stats *)out_buf;
    memcpy(st, &adev->stats, sizeof(*st));

    st->total_irqs           = adev->ih.total_irqs;
    st->total_vm_faults      = adev->gmc.total_vm_faults;
    st->last_vm_fault_addr   = adev->gmc.last_fault_addr;
    st->last_vm_fault_status = adev->gmc.last_fault_status;
    st->gfx_wptr             = adev->gfx_ring.wptr;
    st->gfx_rptr             = uc_poll_ring_rptr(&adev->gfx_ring);
    st->sdma0_wptr           = adev->sdma_rings[0].wptr;
    st->sdma0_rptr           = uc_poll_ring_rptr(&adev->sdma_rings[0]);
    st->active_vmids         = rdna4_popcount32(adev->gmc.vmid_in_use_mask);

    uint64_t vram_used = 0, vis_used = 0;
    rdna4_vram_get_usage(adev, &vram_used, &vis_used);
    st->vram_allocated_bytes         = vram_used;
    st->vram_visible_allocated_bytes = vis_used;

    if (st->total_submits > 0)
        st->avg_submit_latency_ns = adev->total_submit_latency_ns / st->total_submits;
    else
        st->avg_submit_latency_ns = 0;

    *out_size = sizeof(struct rdna4_uapi_debug_stats);
    return RDNA4_OK;
}

/* =========================================================================
 * Portable C API (Shared by XNU IOUserClient and Virtual Navi 44 Simulator)
 * ========================================================================= */

extern "C" {

/* Release everything rdna4_client_open allocated, including the state struct itself. */
static void rdna4_client_free_allocations(struct rdna4_client_state *c) {
    if (!c)
        return;
    if (c->syncobjs)   rdna4_free(c->syncobjs, sizeof(struct rdna4_client_syncobj) * RDNA4_CLIENT_MAX_SYNCOBJS);
    if (c->ctxs)       rdna4_free(c->ctxs, sizeof(struct rdna4_client_ctx) * RDNA4_CLIENT_MAX_CTXS);
    if (c->va_maps)    rdna4_free(c->va_maps, sizeof(struct rdna4_client_va_map) * RDNA4_CLIENT_MAX_VA_MAPS);
    if (c->bos)        rdna4_free(c->bos, sizeof(struct rdna4_client_bo) * RDNA4_CLIENT_MAX_BOS);
    if (c->sync_event) rdna4_event_destroy(c->sync_event);
    if (c->lock)       rdna4_mutex_destroy(c->lock);
    rdna4_free(c, sizeof(*c));
}

struct rdna4_client_state *rdna4_client_open(struct rdna4_device *adev) {
    if (!adev)
        return nullptr;

    struct rdna4_client_state *c =
        (struct rdna4_client_state *)rdna4_zalloc(sizeof(struct rdna4_client_state));
    if (!c)
        return nullptr;

    c->adev       = adev;
    c->lock       = rdna4_mutex_create();
    c->sync_event = rdna4_event_create();
    c->bos        = (struct rdna4_client_bo *)rdna4_zalloc(
                        sizeof(struct rdna4_client_bo) * RDNA4_CLIENT_MAX_BOS);
    c->va_maps    = (struct rdna4_client_va_map *)rdna4_zalloc(
                        sizeof(struct rdna4_client_va_map) * RDNA4_CLIENT_MAX_VA_MAPS);
    c->ctxs       = (struct rdna4_client_ctx *)rdna4_zalloc(
                        sizeof(struct rdna4_client_ctx) * RDNA4_CLIENT_MAX_CTXS);
    c->syncobjs   = (struct rdna4_client_syncobj *)rdna4_zalloc(
                        sizeof(struct rdna4_client_syncobj) * RDNA4_CLIENT_MAX_SYNCOBJS);

    if (!c->lock || !c->sync_event || !c->bos || !c->va_maps || !c->ctxs || !c->syncobjs) {
        rdna4_client_free_allocations(c);
        return nullptr;
    }

    if (adev->gmc.initialized) {
        c->vm = rdna4_vm_create(adev);
        if (!c->vm) {
            /* Without a VM context every VA/CS path fails with RDNA4_ERR_NODEV. Fail the open
             * instead of handing back a half-initialized client the caller cannot distinguish
             * from "GMC not initialized". */
            RDNA4_ERR("client: failed to create VM context\n");
            rdna4_client_free_allocations(c);
            return nullptr;
        }
    }

    __atomic_add_fetch(&adev->stats.active_clients, 1u, __ATOMIC_RELAXED);
    return c;
}

#ifdef KERNEL
static void rdna4_client_mark_closing(struct rdna4_client_state *c) {
    if (!c)
        return;
    rdna4_mutex_lock(c->lock);
    c->closed = true;
    rdna4_mutex_unlock(c->lock);
    if (c->sync_event)
        rdna4_event_signal_all(c->sync_event);
}

static int rdna4_client_get_mmap_backing_retained(struct rdna4_client_state *c,
                                                  uint64_t mmap_token,
                                                  uint32_t *out_domain,
                                                  uint32_t *out_flags,
                                                  uint64_t *out_vram_offset,
                                                  uint64_t *out_size,
                                                  void **out_retained_md) {
    if (!c)
        return RDNA4_ERR_NODEV;

    uint32_t tok32 = (uint32_t)(mmap_token & 0xFFFFFFFFULL);
    if ((tok32 & ~RDNA4_MMAP_TOKEN_HANDLE_MSK) != RDNA4_MMAP_TOKEN_PREFIX)
        return RDNA4_ERR_INVAL;

    uint32_t handle = tok32 & RDNA4_MMAP_TOKEN_HANDLE_MSK;

    rdna4_mutex_lock(c->lock);
    if (c->closed) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NODEV;
    }
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, handle);
    if (!bo) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOENT;
    }
    if (bo->is_host_import) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_ACCESS;
    }
    if (out_domain)      *out_domain      = bo->domain;
    if (out_flags)       *out_flags       = bo->flags;
    if (out_vram_offset) *out_vram_offset = (bo->domain == RDNA4_DOMAIN_VRAM) ? bo->vram_reg.offset : 0ULL;
    if (out_size)        *out_size        = bo->size;
    if (out_retained_md) {
        *out_retained_md = (bo->domain == RDNA4_DOMAIN_GTT)
                               ? rdna4_dma_retain_descriptor(&bo->dma_buf)
                               : nullptr;
    }
    rdna4_mutex_unlock(c->lock);
    return RDNA4_OK;
}
#endif

void rdna4_client_close(struct rdna4_client_state *c) {
    if (!c)
        return;

    rdna4_mutex_lock(c->lock);
    if (c->destroyed) {
        rdna4_mutex_unlock(c->lock);
        return;
    }
    c->closed    = true;
    c->destroyed = true;
    uint64_t vm_id = c->vm ? rdna4_vm_get_id(c->vm) : 0ULL;
    rdna4_mutex_unlock(c->lock);

    /*
     * Drain all in-flight GPU fences and detach this VM's hardware VMID BEFORE
     * unmapping GPUVAs or freeing VRAM/GTT BOs, preventing GPU DMA UAF & VM faults
     * when a client exits or crashes with work still executing on the GPU.
     */
    rdna4_event_signal_all(c->sync_event);
    if (c->adev && vm_id != 0ULL)
        rdna4_gmc12_release_vm(c->adev, vm_id);

    rdna4_mutex_lock(c->lock);

    /* Destroy all remaining BOs (automatically unmaps GPUVAs and frees VRAM/GTT) */
    uint32_t bo_hi = c->bos_hi;
    for (uint32_t i = 0; i < bo_hi; i++) {
        if (c->bos[i].in_use)
            rdna4_destroy_bo_locked(c, &c->bos[i]);
    }
    c->bos_hi = 0u;

    /* Unmap any lingering GPUVA entries */
    uint32_t va_hi = c->va_maps_hi;
    for (uint32_t i = 0; i < va_hi; i++) {
        if (c->va_maps[i].in_use) {
            if (c->vm)
                (void)rdna4_vm_unmap(c->vm, c->va_maps[i].va_start, c->va_maps[i].size);
            c->va_maps[i].in_use = false;
        }
    }
    c->num_va_maps = 0;
    c->va_maps_hi  = 0u;

    /* Clear contexts & syncobjs */
    memset(c->ctxs, 0, sizeof(struct rdna4_client_ctx) * RDNA4_CLIENT_MAX_CTXS);
    c->num_ctxs = 0;
    memset(c->syncobjs, 0, sizeof(struct rdna4_client_syncobj) * RDNA4_CLIENT_MAX_SYNCOBJS);
    c->num_syncobjs = 0;

    struct rdna4_vm_context *vm = c->vm;
    c->vm = nullptr;

    if (c->adev)
        stats_sub_sat_u32(&c->adev->stats.active_clients, 1u);

    rdna4_mutex_unlock(c->lock);

    if (vm)
        rdna4_vm_destroy(vm);

    rdna4_free(c->syncobjs, sizeof(struct rdna4_client_syncobj) * RDNA4_CLIENT_MAX_SYNCOBJS);
    rdna4_free(c->ctxs, sizeof(struct rdna4_client_ctx) * RDNA4_CLIENT_MAX_CTXS);
    rdna4_free(c->va_maps, sizeof(struct rdna4_client_va_map) * RDNA4_CLIENT_MAX_VA_MAPS);
    rdna4_free(c->bos, sizeof(struct rdna4_client_bo) * RDNA4_CLIENT_MAX_BOS);
    rdna4_event_destroy(c->sync_event);
    rdna4_mutex_destroy(c->lock);
    rdna4_free(c, sizeof(*c));
}

/*
 * P0-2 device-global op gate: every userclient dispatch runs under an adev-wide
 * in-flight counter (active_ops). RDNA4Core::stop() / rdna4_device_teardown()
 * flip dev_state to RDNA4_DEV_QUIESCING (refusing new work) and drain active_ops
 * to 0 BEFORE rdna4_device_teardown() frees rings, ring_reset_lock[], gmc.lock /
 * tlb_lock and the VRAM allocator. The bump + recheck pattern closes the race
 * where teardown flips the gate between a caller's check and its registration.
 */
static bool rdna4_client_op_begin(struct rdna4_device *adev) {
    if (!adev || rdna4_dev_state_get(adev) != RDNA4_DEV_LIVE)
        return false;
    __atomic_add_fetch(&adev->active_ops, 1, __ATOMIC_SEQ_CST);
    if (rdna4_dev_state_get(adev) != RDNA4_DEV_LIVE) {
        __atomic_sub_fetch(&adev->active_ops, 1, __ATOMIC_SEQ_CST);
        return false;
    }
    return true;
}

static void rdna4_client_op_end(struct rdna4_device *adev) {
    if (adev)
        __atomic_sub_fetch(&adev->active_ops, 1, __ATOMIC_SEQ_CST);
}

/*
 * Close-side variant of the op gate (P0-2): a client teardown (release_vm,
 * BO frees) runs concurrently with rdna4_device_teardown(), it must not race
 * the free of gmc.lock / ring_reset_lock[] / the VRAM allocator. Unlike new
 * dispatch (refused at QUIESCING), close is allowed while QUIESCING — teardown
 * drains active_ops BEFORE setting RDNA4_DEV_DEAD, so a close that registered
 * keeps teardown waiting. The bump-then-recheck against DEAD closes the race
 * where the drain has already observed active_ops == 0: a closer that bumps
 * afterwards sees DEAD at recheck (or at entry) and bounces, leaking its client
 * state on a dying device rather than touching freed driver state.
 */
#ifdef KERNEL
static bool rdna4_client_op_begin_close(struct rdna4_device *adev) {
    if (!adev || rdna4_dev_state_get(adev) == RDNA4_DEV_DEAD)
        return false;
    __atomic_add_fetch(&adev->active_ops, 1, __ATOMIC_SEQ_CST);
    if (rdna4_dev_state_get(adev) == RDNA4_DEV_DEAD) {
        __atomic_sub_fetch(&adev->active_ops, 1, __ATOMIC_SEQ_CST);
        return false;
    }
    return true;
}
#endif

/*
 * P0-2 drain: bounded wait for every in-flight device op (dispatches and
 * client closes) to retire before teardown frees rings, ring_reset_lock[],
 * gmc.lock / tlb_lock and the VRAM allocator. Stage A waits hang_timeout_ms
 * (+250 ms slack) in 10 ms slices; on expiry the device is force-failed
 * (mark_lost makes every bounded wait / backpressure loop inside a straggler
 * exit promptly) and stage B grants a further 5 s window covering
 * rdna4_sched_wait_fence()'s internal hang detector before proceeding anyway.
 */
void rdna4_device_drain_ops(struct rdna4_device *adev) {
    if (!adev)
        return;
    const uint64_t timeout_ms = adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u;
    uint64_t deadline = rdna4_time_ns() + (timeout_ms + 250u) * 1000000ULL;
    while (__atomic_load_n(&adev->active_ops, __ATOMIC_SEQ_CST) != 0) {
        if (rdna4_time_ns() >= deadline)
            break;
        rdna4_msleep(10u);
    }
    if (__atomic_load_n(&adev->active_ops, __ATOMIC_SEQ_CST) == 0)
        return;

    RDNA4_ERR("rdna4_device_drain_ops: %d op(s) still in flight after %llu ms; "
              "force-failing stragglers\n",
              __atomic_load_n(&adev->active_ops, __ATOMIC_SEQ_CST),
              (unsigned long long)(timeout_ms + 250u));
    rdna4_device_mark_lost(adev);

    deadline = rdna4_time_ns() + 5000000000ULL; /* covers wait_fence's 5 s hang detector */
    while (__atomic_load_n(&adev->active_ops, __ATOMIC_SEQ_CST) != 0) {
        if (rdna4_time_ns() >= deadline) {
            RDNA4_ERR("rdna4_device_drain_ops: proceeding with %d straggler op(s) "
                      "(leaked, device torn down)\n",
                      __atomic_load_n(&adev->active_ops, __ATOMIC_SEQ_CST));
            break;
        }
        rdna4_msleep(10u);
    }
}

int rdna4_client_dispatch(struct rdna4_client_state *c,
                          uint32_t selector,
                          const void *in_buf, size_t in_size,
                          void *out_buf, size_t *out_size) {
    if (!c || c->closed || !c->adev)
        return RDNA4_ERR_NODEV;

    /* Register as in-flight device work; refuse once teardown has begun (P0-2) */
    if (!rdna4_client_op_begin(c->adev))
        return RDNA4_ERR_NODEV;

    int rc;
    switch (selector) {
    case RDNA4_UC_GET_INFO:
        rc = uc_handle_get_info(c, out_buf, out_size);
        break;
    case RDNA4_UC_BO_CREATE:
        rc = uc_handle_bo_create(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_BO_DESTROY:
        rc = uc_handle_bo_destroy(c, in_buf, in_size);
        break;
    case RDNA4_UC_BO_GET_MMAP_TOKEN:
        rc = uc_handle_bo_get_mmap_token(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_BO_IMPORT_IOSURFACE:
        rc = uc_handle_bo_import_iosurface(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_BO_GET_SCANOUT:
        rc = uc_handle_bo_get_scanout(c, out_buf, out_size);
        break;
    case RDNA4_UC_VA_OP:
        rc = uc_handle_va_op(c, in_buf, in_size);
        break;
    case RDNA4_UC_CTX_OP:
        rc = uc_handle_ctx_op(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_CS_SUBMIT:
        rc = uc_handle_cs_submit(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_SYNCOBJ_OP:
        rc = uc_handle_syncobj_op(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_SMU_PERF_OP:
        rc = uc_handle_smu_perf_op(c, in_buf, in_size, out_buf, out_size);
        break;
    case RDNA4_UC_DISPLAY_FLIP:
        rc = uc_handle_display_flip(c, in_buf, in_size);
        break;
    case RDNA4_UC_RING_RESET:
        rc = uc_handle_ring_reset(c, in_buf, in_size);
        break;
    case RDNA4_UC_FW_STAGE:
        rc = uc_handle_fw_stage(c, in_buf, in_size);
        break;
    case RDNA4_UC_DEBUG_STATS:
        rc = uc_handle_debug_stats(c, out_buf, out_size);
        break;
    case RDNA4_UC_BO_IMPORT_HOST:
        rc = uc_handle_bo_import_host(c, in_buf, in_size, out_buf, out_size);
        break;
    default:
        rc = RDNA4_ERR_NOSYS;
        break;
    }

    rdna4_client_op_end(c->adev);
    return rc;
}

/*
 * Host/simulator mmap backing lookup.
 *
 * Every output is copied out while c->lock is held; in particular the GTT CPU address is copied
 * instead of returning a pointer to the BO's embedded rdna4_dma_buf, which a concurrent
 * BO_DESTROY / client close could free and zero before the caller dereferences it.
 *
 * Lifetime note: unlike the XNU path (rdna4_client_get_mmap_backing_retained, which retains the
 * IOMemoryDescriptor for the lifetime of the mapping), this variant cannot keep the backing alive
 * after the call returns. Callers must not destroy the BO while a mapping made through it is in use.
 */
int rdna4_client_get_mmap_backing(struct rdna4_client_state *c,
                                  uint64_t mmap_token,
                                  uint32_t *out_domain,
                                  uint32_t *out_flags,
                                  uint64_t *out_vram_offset,
                                  uint64_t *out_size,
                                  void **out_cpu_addr) {
    if (!c || c->closed)
        return RDNA4_ERR_NODEV;

    uint32_t tok32 = (uint32_t)(mmap_token & 0xFFFFFFFFULL);
    if ((tok32 & ~RDNA4_MMAP_TOKEN_HANDLE_MSK) != RDNA4_MMAP_TOKEN_PREFIX)
        return RDNA4_ERR_INVAL;

    uint32_t handle = tok32 & RDNA4_MMAP_TOKEN_HANDLE_MSK;

    rdna4_mutex_lock(c->lock);
    struct rdna4_client_bo *bo = rdna4_find_bo_locked(c, handle);
    if (!bo) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_NOENT;
    }
    if (bo->is_host_import) {
        rdna4_mutex_unlock(c->lock);
        return RDNA4_ERR_ACCESS;
    }
    if (out_domain)      *out_domain      = bo->domain;
    if (out_flags)       *out_flags       = bo->flags;
    if (out_vram_offset) *out_vram_offset = (bo->domain == RDNA4_DOMAIN_VRAM) ? bo->vram_reg.offset : 0ULL;
    if (out_size)        *out_size        = bo->size;
    if (out_cpu_addr)    *out_cpu_addr    = (bo->domain == RDNA4_DOMAIN_GTT) ? bo->dma_buf.cpu_addr : nullptr;
    rdna4_mutex_unlock(c->lock);
    return RDNA4_OK;
}

} /* extern "C" */

/* =========================================================================
 * XNU Kernel IOUserClient Wrapper (#ifdef KERNEL)
 * ========================================================================= */
#ifdef KERNEL

static IOReturn rdna4_err_to_ioreturn(int rc) {
    switch (rc) {
    case RDNA4_OK:           return kIOReturnSuccess;
    case RDNA4_ERR_INVAL:    return kIOReturnBadArgument;
    case RDNA4_ERR_NOMEM:    return kIOReturnNoMemory;
    case RDNA4_ERR_BUSY:     return kIOReturnBusy;
    case RDNA4_ERR_TIMEOUT:  return kIOReturnTimeout;
    case RDNA4_ERR_IO:       return kIOReturnIOError;
    case RDNA4_ERR_NOENT:    return kIOReturnNotFound;
    case RDNA4_ERR_NOSYS:    return kIOReturnUnsupported;
    case RDNA4_ERR_NODEV:    return kIOReturnNotAttached;
    case RDNA4_ERR_ACCESS:   return kIOReturnNotPrivileged;
    case RDNA4_ERR_OVERFLOW: return kIOReturnOverrun;
    case RDNA4_ERR_RESET:    return kIOReturnAborted;
    default:                 return kIOReturnError;
    }
}

class RDNA4UserClient : public IOUserClient {
    OSDeclareDefaultStructors(RDNA4UserClient)

private:
    struct rdna4_device       *m_adev;
    struct rdna4_client_state *m_client;
    task_t                     m_task;
    IOService                 *m_owner;
    IOService                 *m_core_ref;
    IOLock                    *m_client_lock;
    uint32_t                   m_active_calls;
    bool                       m_closing;
    bool                       m_accel_proxy;

    struct rdna4_client_state *beginClientCall();
    void                       endClientCall();
    void                       closeClientAndDrain();

    static IOReturn sDispatch(OSObject *target, void *reference,
                              IOExternalMethodArguments *args);

public:
    bool initWithDevice(struct rdna4_device *adev, task_t owningTask, bool accelProxy);
    bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
    void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    void free() APPLE_KEXT_OVERRIDE;
    IOReturn clientClose() APPLE_KEXT_OVERRIDE;
    IOReturn externalMethod(uint32_t selector,
                            IOExternalMethodArguments *arguments,
                            IOExternalMethodDispatch *dispatch,
                            OSObject *target,
                            void *reference) APPLE_KEXT_OVERRIDE;
    IOReturn clientMemoryForType(UInt32 type,
                                 IOOptionBits *options,
                                 IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;
};

OSDefineMetaClassAndStructors(RDNA4UserClient, IOUserClient)

bool RDNA4UserClient::initWithDevice(struct rdna4_device *adev,
                                     task_t owningTask,
                                     bool accelProxy) {
    if (!IOUserClient::init())
        return false;
    m_adev         = adev;
    m_task         = owningTask;
    m_client       = nullptr;
    m_owner        = nullptr;
    m_core_ref     = nullptr;
    m_client_lock  = IOLockAlloc();
    m_active_calls = 0u;
    m_closing      = false;
    m_accel_proxy  = accelProxy;
    if (!m_client_lock)
        return false;
    return true;
}

bool RDNA4UserClient::start(IOService *provider) {
    if (!IOUserClient::start(provider))
        return false;
    m_owner = provider;
    if (!m_adev || !provider)
        return false;
    /*
     * Retain RDNA4Core for the entire lifetime of RDNA4UserClient so that
     * proxy-detached clients (attached to RDNA4Accel) never UAF m_adev if
     * RDNA4Core::stop() runs before RDNA4Accel::stop().
     */
    m_core_ref = provider;
    m_core_ref->retain();

    m_client = rdna4_client_open(m_adev);
    if (!m_client) {
        m_core_ref->release();
        m_core_ref = nullptr;
        return false;
    }
    m_client->owning_task = static_cast<void *>(m_task);
    return true;
}

struct rdna4_client_state *RDNA4UserClient::beginClientCall() {
    if (!m_client_lock)
        return nullptr;
    IOLockLock(m_client_lock);
    struct rdna4_client_state *c = (!m_closing) ? m_client : nullptr;
    if (c)
        m_active_calls++;
    IOLockUnlock(m_client_lock);
    return c;
}

void RDNA4UserClient::endClientCall() {
    if (!m_client_lock)
        return;
    IOLockLock(m_client_lock);
    if (m_active_calls > 0u)
        m_active_calls--;
    if (m_active_calls == 0u && m_closing)
        IOLockWakeup(m_client_lock, &m_active_calls, false);
    IOLockUnlock(m_client_lock);
}

void RDNA4UserClient::closeClientAndDrain() {
    if (!m_client_lock)
        return;

    IOLockLock(m_client_lock);
    m_closing = true;
    struct rdna4_client_state *wake_c = m_client;
    if (wake_c)
        rdna4_client_mark_closing(wake_c);

    while (m_active_calls > 0u) {
        if (m_client && m_client->sync_event)
            rdna4_event_signal_all(m_client->sync_event);
        uint64_t dl = 0ULL;
        clock_interval_to_deadline(10u, kMillisecondScale, &dl);
        IOLockSleepDeadline(m_client_lock, &m_active_calls,
                            static_cast<AbsoluteTime>(dl), THREAD_UNINT);
    }

    struct rdna4_client_state *c = m_client;
    m_client = nullptr;
    IOLockUnlock(m_client_lock);

    if (c) {
        /*
         * P0-2: run the client teardown under the device op gate so it can
         * never race rdna4_device_teardown() freeing gmc.lock / ring locks /
         * the VRAM allocator. If teardown already passed the drain point, the
         * close is refused and the client state is leaked on the dying device
         * (safe: all its DMA frees are additionally quarantine-guarded).
         * NOTE: rdna4_client_close() frees c, so keep adev across the call.
         */
        struct rdna4_device *adev = c->adev;
        if (rdna4_client_op_begin_close(adev)) {
            rdna4_client_close(c);
            rdna4_client_op_end(adev);
        } else {
            RDNA4_WARN("closeClientAndDrain: refusing client teardown; device teardown in progress (leaking client state)\n");
        }
    }
}

IOReturn RDNA4UserClient::clientClose() {
    closeClientAndDrain();
    if (!isInactive())
        terminate();
    return kIOReturnSuccess;
}

void RDNA4UserClient::stop(IOService *provider) {
    closeClientAndDrain();
    IOUserClient::stop(provider);
}

void RDNA4UserClient::free() {
    closeClientAndDrain();
    m_adev  = nullptr;
    m_owner = nullptr;
    if (m_core_ref) {
        m_core_ref->release();
        m_core_ref = nullptr;
    }
    if (m_client_lock) {
        IOLockFree(m_client_lock);
        m_client_lock = nullptr;
    }
    IOUserClient::free();
}

IOReturn RDNA4UserClient::sDispatch(OSObject *target, void *reference,
                                    IOExternalMethodArguments *args) {
    RDNA4UserClient *uc = OSDynamicCast(RDNA4UserClient, target);
    if (!uc || !args)
        return kIOReturnNotReady;

    /* v1.0.7: refuse new work the moment the device is marked lost (hot-unplug);
     * in-flight ops check device_lost internally before touching hardware.
     * P0-2/P0-3: also refuse while rdna4_device_teardown() is quiescing hardware
     * (dev_state != RDNA4_DEV_LIVE), before device_lost is set. */
    if (uc->m_adev && uc->m_adev->device_lost)
        return kIOReturnNotAttached;
    if (uc->m_adev && rdna4_dev_state_get(uc->m_adev) != RDNA4_DEV_LIVE)
        return kIOReturnNotAttached;

    uint32_t selector = (uint32_t)(uintptr_t)reference;

    /* Enforce administrator privilege & route-based restriction on accel-proxied clients */
    bool requires_admin = (selector == RDNA4_UC_FW_STAGE || selector == RDNA4_UC_RING_RESET);
    /*
     * BO_GET_SCANOUT hands out a BO that aliases the live DCN scanout surface (the composited
     * desktop), CPU-mappable read/write. The Mesa bridge WSI needs it for direct presentation, so
     * it stays available to direct clients by default; rdna4_scanout_export=0 restricts it to
     * administrator clients, and it is never available through the accel proxy (see below).
     */
    if (selector == RDNA4_UC_BO_GET_SCANOUT && uc->m_adev && !uc->m_adev->cfg.allow_scanout_export)
        requires_admin = true;
    bool smu_mutates = false;
    if (selector == RDNA4_UC_SMU_PERF_OP && args->structureInput &&
        args->structureInputSize >= sizeof(struct rdna4_uapi_smu_in)) {
        const struct rdna4_uapi_smu_in *smu_in =
            static_cast<const struct rdna4_uapi_smu_in *>(args->structureInput);
        if (smu_in->opcode != RDNA4_SMU_OP_GET_TELEMETRY) {
            requires_admin = true;
            smu_mutates = true;
        }
    }
    const bool is_accel_proxy =
        uc->m_accel_proxy || (uc->getProperty("RDNA4AccelProxy") == kOSBooleanTrue);
    if (is_accel_proxy) {
        if (selector == RDNA4_UC_FW_STAGE ||
            selector == RDNA4_UC_RING_RESET ||
            selector == RDNA4_UC_DISPLAY_FLIP ||
            selector == RDNA4_UC_BO_GET_SCANOUT ||
            smu_mutates) {
            return kIOReturnNotPrivileged;
        }
    }
    if (requires_admin) {
        if (IOUserClient::clientHasPrivilege(uc->m_task, kIOClientPrivilegeAdministrator) !=
            kIOReturnSuccess) {
            return kIOReturnNotPrivileged;
        }
    }

    struct rdna4_client_state *client = uc->beginClientCall();
    if (!client)
        return kIOReturnNotReady;

    size_t out_size = (size_t)args->structureOutputSize;
    int rc = rdna4_client_dispatch(client, selector,
                                   args->structureInput, (size_t)args->structureInputSize,
                                   args->structureOutput, &out_size);
    uc->endClientCall();

    if (rc == RDNA4_OK)
        args->structureOutputSize = (uint32_t)out_size;
    return rdna4_err_to_ioreturn(rc);
}

IOReturn RDNA4UserClient::externalMethod(uint32_t selector,
                                         IOExternalMethodArguments *arguments,
                                         IOExternalMethodDispatch *dispatch,
                                         OSObject *target,
                                         void *reference) {
    static const IOExternalMethodDispatch sMethods[RDNA4_UC_METHOD_COUNT] = {
        /* 0: RDNA4_UC_GET_INFO */
        { &RDNA4UserClient::sDispatch, 0, 0, 0, sizeof(struct rdna4_uapi_hw_info) },
        /* 1: RDNA4_UC_BO_CREATE */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_bo_create_in),
          0, sizeof(struct rdna4_uapi_bo_create_out) },
        /* 2: RDNA4_UC_BO_DESTROY */
        { &RDNA4UserClient::sDispatch, 0, sizeof(uint32_t), 0, 0 },
        /* 3: RDNA4_UC_BO_GET_MMAP_TOKEN */
        { &RDNA4UserClient::sDispatch, 0, sizeof(uint32_t), 0, kIOUCVariableStructureSize },
        /* 4: RDNA4_UC_BO_IMPORT_IOSURFACE */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_bo_import_iosurface_in),
          0, sizeof(struct rdna4_uapi_bo_create_out) },
        /* 5: RDNA4_UC_BO_GET_SCANOUT */
        { &RDNA4UserClient::sDispatch, 0, 0, 0, sizeof(struct rdna4_uapi_bo_create_out) },
        /* 6: RDNA4_UC_VA_OP */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_va_op_in), 0, 0 },
        /* 7: RDNA4_UC_CTX_OP */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_ctx_in),
          0, sizeof(struct rdna4_uapi_ctx_out) },
        /* 8: RDNA4_UC_CS_SUBMIT */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_cs_submit_in),
          0, sizeof(struct rdna4_uapi_cs_submit_out) },
        /* 9: RDNA4_UC_SYNCOBJ_OP */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_syncobj_in),
          0, sizeof(struct rdna4_uapi_syncobj_out) },
        /* 10: RDNA4_UC_SMU_PERF_OP */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_smu_in),
          0, sizeof(struct rdna4_uapi_smu_out) },
        /* 11: RDNA4_UC_DISPLAY_FLIP */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_display_flip_in), 0, 0 },
        /* 12: RDNA4_UC_RING_RESET */
        { &RDNA4UserClient::sDispatch, 0, kIOUCVariableStructureSize, 0, 0 },
        /* 13: RDNA4_UC_FW_STAGE */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_fw_stage_in), 0, 0 },
        /* 14: RDNA4_UC_DEBUG_STATS */
        { &RDNA4UserClient::sDispatch, 0, 0, 0, sizeof(struct rdna4_uapi_debug_stats) },
        /* 15: RDNA4_UC_BO_IMPORT_HOST */
        { &RDNA4UserClient::sDispatch, 0, sizeof(struct rdna4_uapi_bo_import_host_in),
          0, sizeof(struct rdna4_uapi_bo_import_host_out) },
    };

    if (selector >= RDNA4_UC_METHOD_COUNT)
        return kIOReturnUnsupported;

    dispatch  = const_cast<IOExternalMethodDispatch *>(&sMethods[selector]);
    target    = this;
    reference = (void *)(uintptr_t)selector;
    return IOUserClient::externalMethod(selector, arguments, dispatch, target, reference);
}

IOReturn RDNA4UserClient::clientMemoryForType(UInt32 type,
                                              IOOptionBits *options,
                                              IOMemoryDescriptor **memory) {
    if (!m_adev || !memory)
        return kIOReturnNotReady;

    struct rdna4_client_state *client = beginClientCall();
    if (!client)
        return kIOReturnNotReady;

    uint32_t domain = 0, flags = 0;
    uint64_t vram_off = 0, size = 0;
    void *retained_md = nullptr;

    int rc = rdna4_client_get_mmap_backing_retained(client, (uint64_t)type,
                                                    &domain, &flags, &vram_off, &size,
                                                    &retained_md);
    endClientCall();

    if (rc != RDNA4_OK)
        return rdna4_err_to_ioreturn(rc);

    IOMemoryDescriptor *md = nullptr;
    IOOptionBits map_opts = kIOMapDefaultCache;

    if (domain == RDNA4_DOMAIN_VRAM) {
        if (m_adev->device_lost || m_adev->bar0_phys == 0 ||
            vram_off > m_adev->bar0_size || size > m_adev->bar0_size - vram_off)
            return kIOReturnNotPrivileged;

        md = IOMemoryDescriptor::withPhysicalAddress(
            (IOPhysicalAddress)(m_adev->bar0_phys + vram_off),
            (IOByteCount)size,
            kIODirectionInOut);
        map_opts = ((flags & RDNA4_BO_UNCACHED) != 0)
                       ? kIOMapInhibitCache
                       : kIOMapWriteCombineCache;
    } else if (domain == RDNA4_DOMAIN_GTT && retained_md) {
        /* Return the retained backing IOBufferMemoryDescriptor directly (prevents physical UAF) */
        md = static_cast<IOMemoryDescriptor *>(retained_md);
        if ((flags & RDNA4_BO_UNCACHED) != 0)
            map_opts = kIOMapInhibitCache;
        else if ((flags & RDNA4_BO_CPU_GTT_USWC) != 0)
            map_opts = kIOMapWriteCombineCache;
        else
            map_opts = kIOMapCopybackCache;
    } else {
        return kIOReturnNoMemory;
    }

    if (!md)
        return kIOReturnNoMemory;

    if (options)
        *options = map_opts;
    *memory = md; /* Caller releases the returned IOMemoryDescriptor */
    return kIOReturnSuccess;
}

extern IOUserClient *rdna4_create_user_client(IOService *provider,
                                              struct rdna4_device *adev,
                                              task_t owningTask,
                                              bool accelProxy) {
    if (!provider || !adev)
        return nullptr;

    RDNA4UserClient *uc = OSTypeAlloc(RDNA4UserClient);
    if (!uc)
        return nullptr;

    if (!uc->initWithDevice(adev, owningTask, accelProxy) ||
        !uc->attach(provider) ||
        !uc->start(provider)) {
        uc->detach(provider);
        uc->release();
        return nullptr;
    }

    return uc;
}

#endif /* KERNEL */
