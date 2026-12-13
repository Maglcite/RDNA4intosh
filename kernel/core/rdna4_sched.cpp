/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Ultra-low-latency pipelined command scheduler for RDNA4Core
 * (Navi 44 / GFX1200 / RDNA 4).
 *
 * Features:
 *  - Multi-engine scheduling across primary GFX 12.0.0 ring, 4x Async Compute
 *    rings, and 2x SDMA 7.0.0 engines registered with MES 12.0.
 *  - Batched multi-IB submission (up to RDNA4_CS_MAX_IBS = 16 IBs per commit),
 *    each supporting the full 20-bit hardware dword limit (0xFFFFF dwords).
 *  - Lazy VMID context switch & TLB invalidation (emitted ONLY when VMID or
 *    root page directory address changes on the target ring).
 *  - Atomic 64-bit fence writeback + IH 7.0 IRQ completion via RELEASE_MEM
 *    (SEND_DATA_AND_WRITE_CONFIRM) on GFX/Compute and SDMA_OP_FENCE + TRAP
 *    on SDMA.
 *  - Smart progress-based ring-full backpressure: waits while hardware rptr
 *    keeps advancing; declares a hang ONLY after hang_timeout_ms (default
 *    2000 ms) of zero rptr progress, triggering clean MES per-queue reset.
 *  - Lock-free fast-path fence wait with instant IH 7.0 IRQ wakeup and
 *    writeback polling safety net.
 *
 * Packet sequences derived from upstream Linux amdgpu
 * drivers/gpu/drm/amd/amdgpu/{gfx_v12_0,sdma_v7_0,gmc_v12_0}.c (MIT License).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "rdna4_smu14.h"
#include "hw/gc_12_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/pm4_gfx12.h"
#include "hw/sdma_7_0_0_regs.h"
#include "hw/mes_v12_api.h"

/* Maximum 20-bit hardware IB dword count */
#define RDNA4_IB_MAX_DWORDS             0xFFFFFu

extern "C" void rdna4_gfx12_set_clockgating(struct rdna4_device *adev, bool enable);
extern "C" void rdna4_gfx12_cp_gfx_start(struct rdna4_device *adev);

/* Shared writeback page layout (identical across GFX, Compute, SDMA, MES) */
#define RDNA4_WB_RPTR_OFFSET            0x000u
#define RDNA4_WB_WPTR_OFFSET            0x040u
#define RDNA4_WB_FENCE_OFFSET           0x080u
#define RDNA4_WB_TEST_OFFSET            0x100u

/* SDMA packet field helpers */
#define RDNA4_SDMA_INDIRECT_VMID(v)     (((uint32_t)(v) & 0xFu) << 16)
#define RDNA4_SDMA_FENCE_MTYPE_UC       (3u << 16)
#define RDNA4_SDMA_POLL_RETRY(r)        (((uint32_t)(r) & 0xFFFu) << 16)
#define RDNA4_SDMA_POLL_INTERVAL(i)     ((uint32_t)(i) & 0xFFFFu)

/* Total hardware rings managed by scheduler: 1 GFX + 4 Compute + 2 SDMA = 7 (slots 0..6) */
#define RDNA4_SCHED_MAX_RINGS           (1u + RDNA4_NUM_COMPUTE_RINGS + RDNA4_NUM_SDMA_RINGS)

/* The per-ring tracking arrays live in struct rdna4_device and are sized [8]. */
static_assert(RDNA4_SCHED_MAX_RINGS <= 8u, "ring tracking arrays in rdna4_device are sized [8]");

/*
 * Persistent per-ring hang progress state lives in adev->ring_hang_{rptr,fence,last_ns}[slot]
 * (protected by ring->lock). It accumulates zero-progress duration across repeated short-slice
 * waits (e.g. uc_wait_syncobjs() calling rdna4_sched_wait_fence with 50 ms slices), and must be
 * per device so two GPUs never clobber each other's progress tracking.
 */

static inline void rdna4_sched_note_completion_busy(struct rdna4_device *adev,
                                                    struct rdna4_ring *ring,
                                                    enum rdna4_ip_type ip_type,
                                                    int slot,
                                                    uint64_t completed_seqno)
{
    if (!adev || !ring || slot < 0 || slot >= (int)RDNA4_SCHED_MAX_RINGS)
        return;
    if (ip_type != RDNA4_HW_IP_GFX && ip_type != RDNA4_HW_IP_COMPUTE)
        return;

    const uint64_t now = rdna4_time_ns();
    const uint64_t emitted = __atomic_load_n(&ring->last_seqno, __ATOMIC_ACQUIRE);
    const uint64_t next_start = (completed_seqno < emitted) ? now : 0ULL;
    const uint64_t prev_start =
        __atomic_exchange_n(&adev->ring_busy_start_ns[slot], next_start, __ATOMIC_ACQ_REL);
    if (prev_start != 0ULL && now > prev_start)
        rdna4_smu14_note_gpu_busy(adev, now - prev_start);
}

static inline uint64_t rdna4_atomic_load_u64(const uint64_t *ptr)
{
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

static inline bool rdna4_atomic_max_u64(uint64_t *ptr, uint64_t val)
{
    uint64_t cur = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
    while (val > cur) {
        if (__atomic_compare_exchange_n(ptr, &cur, val, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return true;
    }
    return false;
}

static struct rdna4_ring *rdna4_sched_ring_by_slot(struct rdna4_device *adev, uint32_t slot)
{
    if (!adev)
        return NULL;
    if (slot == 0u)
        return &adev->gfx_ring;
    if (slot >= 1u && slot < 1u + RDNA4_NUM_COMPUTE_RINGS)
        return &adev->compute_rings[slot - 1u];
    if (slot >= 1u + RDNA4_NUM_COMPUTE_RINGS && slot < RDNA4_SCHED_MAX_RINGS)
        return &adev->sdma_rings[slot - (1u + RDNA4_NUM_COMPUTE_RINGS)];
    return NULL;
}

static int rdna4_sched_ring_slot(enum rdna4_ip_type ip_type, uint32_t inst)
{
    switch (ip_type) {
    case RDNA4_HW_IP_GFX:
        return (inst == 0u) ? 0 : -1;
    case RDNA4_HW_IP_COMPUTE:
        return (inst < RDNA4_NUM_COMPUTE_RINGS) ? (int)(1u + inst) : -1;
    case RDNA4_HW_IP_DMA:
        return (inst < RDNA4_NUM_SDMA_RINGS)
                   ? (int)(1u + RDNA4_NUM_COMPUTE_RINGS + inst)
                   : -1;
    default:
        return -1;
    }
}

static struct rdna4_ring *rdna4_sched_get_ring(struct rdna4_device *adev,
                                               enum rdna4_ip_type ip_type,
                                               uint32_t inst)
{
    if (!adev)
        return NULL;

    switch (ip_type) {
    case RDNA4_HW_IP_GFX:
        return (inst == 0u) ? &adev->gfx_ring : NULL;
    case RDNA4_HW_IP_COMPUTE:
        return (inst < RDNA4_NUM_COMPUTE_RINGS) ? &adev->compute_rings[inst] : NULL;
    case RDNA4_HW_IP_DMA:
        return (inst < RDNA4_NUM_SDMA_RINGS) ? &adev->sdma_rings[inst] : NULL;
    default:
        return NULL;
    }
}

static inline void rdna4_ring_write_dw(struct rdna4_ring *ring, uint32_t val)
{
    uint32_t *dw = (uint32_t *)ring->ring_buf.cpu_addr;
    dw[(uint32_t)ring->wptr & ring->buf_mask] = val;
    ring->wptr++;
}

static inline uint64_t rdna4_sched_read_wb_fence(struct rdna4_ring *ring)
{
    if (!ring || !ring->wb_buf.cpu_addr)
        return 0ULL;
    rdna4_dma_sync_for_cpu(&ring->wb_buf);
    rdna4_rmb();
    const volatile uint64_t *fence_ptr =
        (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                    RDNA4_WB_FENCE_OFFSET);
    return *fence_ptr;
}

static inline uint64_t rdna4_sched_update_rptr(struct rdna4_ring *ring)
{
    if (!ring || !ring->wb_buf.cpu_addr)
        return 0ULL;
    rdna4_dma_sync_for_cpu(&ring->wb_buf);
    rdna4_rmb();

    /*
     * Advance completed_seqno from the hardware 64-bit writeback fence.
     * Because RELEASE_MEM / SDMA_OP_FENCE is the final packet of every submit,
     * completed_seqno >= last_seqno mathematically guarantees the ring is 100%
     * drained — preventing false hangs from RB_BLKSZ lag or full-ring modular
     * rptr wraparound where (hw_rptr_dw - last_rptr) & buf_mask == 0.
     */
    const volatile uint64_t *fence_ptr =
        (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                    RDNA4_WB_FENCE_OFFSET);
    uint64_t wb_seq = *fence_ptr;
    if (wb_seq > ring->completed_seqno)
        (void)rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq);

    if (ring->last_seqno > 0ULL &&
        rdna4_atomic_load_u64(&ring->completed_seqno) >= ring->last_seqno) {
        ring->last_rptr = ring->wptr;
        return ring->last_rptr;
    }

    uint64_t pending = (ring->wptr > ring->last_rptr) ? (ring->wptr - ring->last_rptr) : 0ULL;
    if (pending == 0ULL)
        return ring->last_rptr;

    if (ring->ip_type == RDNA4_HW_IP_DMA) {
        const volatile uint64_t *rptr64 =
            (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                        RDNA4_WB_RPTR_OFFSET);
        /* SDMA v7 writes a monotonic 64-bit byte offset; convert to dwords */
        uint64_t hw_rptr_dw = (*rptr64) >> 2;
        if (hw_rptr_dw >= ring->last_rptr && hw_rptr_dw <= ring->wptr) {
            ring->last_rptr = hw_rptr_dw;
        } else {
            uint32_t delta = (uint32_t)(hw_rptr_dw - ring->last_rptr) & ring->buf_mask;
            if ((uint64_t)delta <= pending)
                ring->last_rptr += (uint64_t)delta;
        }
    } else {
        const volatile uint32_t *rptr32 =
            (const volatile uint32_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                        RDNA4_WB_RPTR_OFFSET);
        /* GFX12 / Compute hardware writes 32-bit dword offset */
        uint64_t hw_rptr_dw = (uint64_t)(*rptr32);
        uint32_t delta = (uint32_t)(hw_rptr_dw - ring->last_rptr) & ring->buf_mask;
        if ((uint64_t)delta <= pending)
            ring->last_rptr += (uint64_t)delta;
    }

    return ring->last_rptr;
}

static inline void rdna4_sched_mirror_ring_stats(struct rdna4_device *adev,
                                                 const struct rdna4_ring *ring)
{
    if (ring->ip_type == RDNA4_HW_IP_GFX) {
        adev->stats.gfx_wptr = ring->wptr;
        adev->stats.gfx_rptr = ring->last_rptr;
    } else if (ring->ip_type == RDNA4_HW_IP_DMA && ring->instance == 0u) {
        adev->stats.sdma0_wptr = ring->wptr;
        adev->stats.sdma0_rptr = ring->last_rptr;
    }
}

/* =========================================================================
 * PM4 Packet Emitters (GFX 12.0.0 & Async Compute)
 * ========================================================================= */

static void rdna4_pm4_emit_wreg(struct rdna4_ring *ring, uint32_t reg_dw, uint32_t val)
{
    /* Match gfx_v12_0_ring_emit_wreg (gfx_v12_0.c:4721-4731): PFP on GFX, ME on Compute */
    uint32_t eng = (ring->ip_type == RDNA4_HW_IP_GFX)
                       ? WRITE_DATA_ENGINE_PFP
                       : WRITE_DATA_ENGINE_ME;
    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_WRITE_DATA, 3u));
    rdna4_ring_write_dw(ring,
                        WRITE_DATA_DST_SEL(WRITE_DATA_DST_REG) |
                        WRITE_DATA_WR_CONFIRM |
                        WRITE_DATA_ENGINE_SEL(eng));
    rdna4_ring_write_dw(ring, reg_dw);
    rdna4_ring_write_dw(ring, 0u);
    rdna4_ring_write_dw(ring, val);
}

static void rdna4_pm4_emit_wait_reg_mem(struct rdna4_ring *ring,
                                        uint32_t engine,
                                        uint32_t mem_space,
                                        uint32_t op,
                                        uint32_t addr0,
                                        uint32_t addr1,
                                        uint32_t ref,
                                        uint32_t mask,
                                        uint32_t poll_interval)
{
    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_WAIT_REG_MEM, 5u));
    rdna4_ring_write_dw(ring,
                        WAIT_REG_MEM_FUNCTION(WAIT_REG_MEM_FUNC_EQ) |
                        WAIT_REG_MEM_MEM_SPACE(mem_space) |
                        WAIT_REG_MEM_OPERATION(op) |
                        WAIT_REG_MEM_ENGINE(engine));
    rdna4_ring_write_dw(ring, addr0);
    rdna4_ring_write_dw(ring, addr1);
    rdna4_ring_write_dw(ring, ref);
    rdna4_ring_write_dw(ring, mask);
    rdna4_ring_write_dw(ring, poll_interval);
}

static void rdna4_pm4_emit_hdp_flush(struct rdna4_device *adev,
                                     struct rdna4_ring *ring)
{
    uint32_t req_off  = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ);
    uint32_t done_off = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE);
    /*
     * Match amdgpu_gfx_get_hdp_flush_mask() (amdgpu_gfx.c:1377-1385):
     *   GFX pipe 0      -> CP0 (bit 0) via PFP (engine 1)
     *   Compute pipe 0/1 -> CP2 << (inst & 1) (bits 2..3) via ME (engine 0)
     */
    uint32_t ref_mask = (ring->ip_type == RDNA4_HW_IP_GFX)
                            ? BIF_BX_PF0_GPU_HDP_FLUSH_REQ__CP0_MASK
                            : (BIF_BX_PF0_GPU_HDP_FLUSH_REQ__CP2_MASK <<
                               (ring->instance & 1u));
    uint32_t engine = (ring->ip_type == RDNA4_HW_IP_GFX) ? 1u : 0u; /* PFP for GFX, ME for Compute */

    rdna4_pm4_emit_wait_reg_mem(ring, engine, 0u, 1u,
                                req_off, done_off, ref_mask, ref_mask, 0x20u);
}

static uint32_t rdna4_gfxhub_inv_req(uint32_t vmid)
{
    uint32_t req = 0u;
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              PER_VMID_INVALIDATE_REQ, (1u << (vmid & 0xFu)));
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, FLUSH_TYPE, 0u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, INVALIDATE_L2_PTES, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, INVALIDATE_L2_PDE0, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, INVALIDATE_L2_PDE1, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, INVALIDATE_L2_PDE2, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ, INVALIDATE_L1_PTES, 1u);
    return req;
}

static void rdna4_pm4_emit_vm_flush(struct rdna4_device *adev,
                                    struct rdna4_ring *ring,
                                    uint32_t vmid,
                                    uint64_t pd_addr,
                                    uint32_t vm_inv_eng)
{
    uint32_t ctx_stride =
        regGCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 -
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
    uint32_t eng_stride =
        regGCVM_INVALIDATE_ENG1_REQ - regGCVM_INVALIDATE_ENG0_REQ;

    uint32_t ptb_lo_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_BASE_IDX,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + (ctx_stride * vmid));
    uint32_t ptb_hi_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_BASE_IDX,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32 + (ctx_stride * vmid));

    /* Update per-VMID root page directory base */
    rdna4_pm4_emit_wreg(ring, ptb_lo_reg, (uint32_t)(pd_addr & 0xFFFFFFFFULL));
    rdna4_pm4_emit_wreg(ring, ptb_hi_reg, (uint32_t)(pd_addr >> 32));

    /*
     * Trigger GFXHUB UTCL2 TLB invalidation on this ring's dedicated
     * invalidation engine (slot 0..6, disjoint from CPU ENG17) and wait for ACK.
     */
    uint32_t inv_req_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_INVALIDATE_ENG0_REQ_BASE_IDX,
        regGCVM_INVALIDATE_ENG0_REQ + (eng_stride * vm_inv_eng));
    uint32_t inv_ack_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_INVALIDATE_ENG0_ACK_BASE_IDX,
        regGCVM_INVALIDATE_ENG0_ACK + (eng_stride * vm_inv_eng));
    uint32_t req = rdna4_gfxhub_inv_req(vmid);

    uint32_t use_pfp = (ring->ip_type == RDNA4_HW_IP_GFX) ? 1u : 0u;
    rdna4_pm4_emit_wait_reg_mem(ring, use_pfp, 0u, 1u,
                                inv_req_reg, inv_ack_reg,
                                req, (1u << (vmid & 0xFu)), 0x20u);

    /* Sync PFP to ME on GFX rings before PFP fetches new VMID IBs */
    if (ring->ip_type == RDNA4_HW_IP_GFX) {
        rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_PFP_SYNC_ME, 0u));
        rdna4_ring_write_dw(ring, 0u);
    }
}

/* Full GFX12 GCR cache rinse (ACQUIRE_MEM; matches gfx_v12_0_emit_mem_sync) */
static void rdna4_pm4_emit_mem_sync(struct rdna4_ring *ring)
{
    uint32_t gcr_cntl =
        PACKET3_ACQUIRE_MEM_GCR_GL2_INV |
        PACKET3_ACQUIRE_MEM_GCR_GL2_WB |
        PACKET3_ACQUIRE_MEM_GCR_GLM_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLM_WB |
        PACKET3_ACQUIRE_MEM_GCR_GL1_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLV_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLK_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLI_INV(1u);

    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_ACQUIRE_MEM, 6u));
    rdna4_ring_write_dw(ring, 0u);          /* CP_COHER_CNTL */
    rdna4_ring_write_dw(ring, 0xFFFFFFFFu); /* CP_COHER_SIZE */
    rdna4_ring_write_dw(ring, 0x00FFFFFFu); /* CP_COHER_SIZE_HI */
    rdna4_ring_write_dw(ring, 0u);          /* CP_COHER_BASE */
    rdna4_ring_write_dw(ring, 0u);          /* CP_COHER_BASE_HI */
    rdna4_ring_write_dw(ring, 0x0000000Au); /* POLL_INTERVAL */
    rdna4_ring_write_dw(ring, gcr_cntl);    /* GCR_CNTL */
}

/* GFX12 CONTEXT_CONTROL preamble (matches gfx_v12_0_ring_emit_cntxcntl) */
static void rdna4_pm4_emit_cntxcntl(struct rdna4_ring *ring, bool ctx_switch)
{
    uint32_t dw2 = 0x80000000u; /* load_enable */
    if (ctx_switch) {
        dw2 |= 0x00008001u; /* load_global_config & load_global_uconfig */
        dw2 |= 0x01000000u; /* load_cs_sh_regs */
        dw2 |= 0x00010002u; /* load_per_context_state & load_gfx_sh_regs */
    }
    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_CONTEXT_CONTROL, 1u));
    rdna4_ring_write_dw(ring, dw2);
    rdna4_ring_write_dw(ring, 0u);
}

static void rdna4_pm4_emit_ib(struct rdna4_ring *ring,
                              const struct rdna4_uapi_ib_info *ib,
                              uint32_t vmid)
{
    uint32_t control = (ib->dw_count & RDNA4_IB_MAX_DWORDS) |
                       PACKET3_INDIRECT_BUFFER_VMID(vmid);
    if (ring->ip_type == RDNA4_HW_IP_COMPUTE)
        control |= PACKET3_INDIRECT_BUFFER_VALID;

    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_INDIRECT_BUFFER, 2u));
    rdna4_ring_write_dw(ring, (uint32_t)(ib->gpu_addr & 0xFFFFFFFCULL));
    rdna4_ring_write_dw(ring, (uint32_t)(ib->gpu_addr >> 32));
    rdna4_ring_write_dw(ring, control);
}

static void rdna4_pm4_emit_release_mem_fence(struct rdna4_ring *ring,
                                             uint64_t fence_gpu_addr,
                                             uint64_t seqno)
{
    /*
     * RELEASE_MEM: flush GL2 + write 64-bit fence seqno + raise IH 7.0 IRQ
     * via INT_SEL = RELEASE_MEM_INT_AFTER_WRITE_CONFIRM (SEND_DATA_AND_WRITE_CONFIRM).
     */
    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_RELEASE_MEM, 6u));
    rdna4_ring_write_dw(ring,
                        PACKET3_RELEASE_MEM_GCR_SEQ |
                        PACKET3_RELEASE_MEM_GCR_GL2_WB |
                        PACKET3_RELEASE_MEM_CACHE_POLICY(3u) |
                        PACKET3_RELEASE_MEM_EVENT_TYPE(VGT_EVENT_CACHE_FLUSH_AND_INV_TS) |
                        PACKET3_RELEASE_MEM_EVENT_INDEX(EVENT_INDEX_EOP));
    rdna4_ring_write_dw(ring,
                        PACKET3_RELEASE_MEM_DATA_SEL(RELEASE_MEM_DATA_IMM64) |
                        PACKET3_RELEASE_MEM_INT_SEL(RELEASE_MEM_INT_AFTER_WRITE_CONFIRM));
    rdna4_ring_write_dw(ring, (uint32_t)(fence_gpu_addr & 0xFFFFFFF8ULL));
    rdna4_ring_write_dw(ring, (uint32_t)(fence_gpu_addr >> 32));
    rdna4_ring_write_dw(ring, (uint32_t)(seqno & 0xFFFFFFFFULL));
    rdna4_ring_write_dw(ring, (uint32_t)(seqno >> 32));
    rdna4_ring_write_dw(ring, 0u); /* interrupt context ID */
}

/* =========================================================================
 * SDMA 7.0.0 Ring Emitters (for CS Submit on RDNA4_HW_IP_DMA)
 * ========================================================================= */

static void rdna4_sdma_cs_emit_hdp_flush(struct rdna4_device *adev,
                                         struct rdna4_ring *ring)
{
    uint32_t done_off = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE);
    uint32_t req_off  = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ);
    uint32_t ref_mask = BIF_BX_PF0_GPU_HDP_FLUSH_REQ__SDMA0_MASK << ring->instance;

    rdna4_ring_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_POLL_REGMEM,
                                        SDMA_SUBOP_POLL_REGMEM_HDP_FLUSH) |
                        SDMA_PKT_POLL_REGMEM_HDP_FLUSH |
                        SDMA_PKT_POLL_REGMEM_FUNC(3u));
    rdna4_ring_write_dw(ring, done_off << 2);
    rdna4_ring_write_dw(ring, req_off << 2);
    rdna4_ring_write_dw(ring, ref_mask);
    rdna4_ring_write_dw(ring, ref_mask);
    rdna4_ring_write_dw(ring,
                        RDNA4_SDMA_POLL_RETRY(0xFFFu) |
                        RDNA4_SDMA_POLL_INTERVAL(10u));
}

static void rdna4_sdma_cs_emit_wreg(struct rdna4_ring *ring,
                                    uint32_t reg_dw,
                                    uint32_t val)
{
    /*
     * Per sdma_v7_0.c:1211-1220: SDMA v7 Register Write uses plain
     * SDMA_OP_SRBM_WRITE header (no SRBM BYTE_EN bits) and byte offset reg << 2.
     */
    rdna4_ring_write_dw(ring, SDMA_PKT_HEADER(SDMA_OP_SRBM_WRITE, 0u));
    rdna4_ring_write_dw(ring, reg_dw << 2);
    rdna4_ring_write_dw(ring, val);
}

static void rdna4_sdma_cs_emit_reg_wait(struct rdna4_ring *ring,
                                        uint32_t reg_dw,
                                        uint32_t val,
                                        uint32_t mask)
{
    /* Per sdma_v7_0.c:1222-1234: SDMA_OP_POLL_REGMEM with byte offset reg << 2 */
    rdna4_ring_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_POLL_REGMEM, 0u) |
                        SDMA_PKT_POLL_REGMEM_FUNC(3u)); /* == */
    rdna4_ring_write_dw(ring, reg_dw << 2);
    rdna4_ring_write_dw(ring, 0u);
    rdna4_ring_write_dw(ring, val);
    rdna4_ring_write_dw(ring, mask);
    rdna4_ring_write_dw(ring,
                        RDNA4_SDMA_POLL_RETRY(0xFFFu) |
                        RDNA4_SDMA_POLL_INTERVAL(10u));
}

static void rdna4_sdma_cs_emit_vm_flush(struct rdna4_device *adev,
                                        struct rdna4_ring *ring,
                                        uint32_t vmid,
                                        uint64_t pd_addr,
                                        uint32_t vm_inv_eng)
{
    uint32_t ctx_stride =
        regGCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 -
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
    uint32_t eng_stride =
        regGCVM_INVALIDATE_ENG1_REQ - regGCVM_INVALIDATE_ENG0_REQ;

    uint32_t ptb_lo_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32_BASE_IDX,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + (ctx_stride * vmid));
    uint32_t ptb_hi_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32_BASE_IDX,
        regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32 + (ctx_stride * vmid));

    uint32_t inv_req_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_INVALIDATE_ENG0_REQ_BASE_IDX,
        regGCVM_INVALIDATE_ENG0_REQ + (eng_stride * vm_inv_eng));
    uint32_t inv_ack_reg = rdna4_reg_addr(
        adev, RDNA4_GC_HWIP, 0,
        regGCVM_INVALIDATE_ENG0_ACK_BASE_IDX,
        regGCVM_INVALIDATE_ENG0_ACK + (eng_stride * vm_inv_eng));
    uint32_t req = rdna4_gfxhub_inv_req(vmid);
    uint32_t ack_mask = 1u << (vmid & 0xFu);

    /* 1. Write PD base lo/hi via SDMA v7 Register Write (reg << 2) */
    rdna4_sdma_cs_emit_wreg(ring, ptb_lo_reg, (uint32_t)(pd_addr & 0xFFFFFFFFULL));
    rdna4_sdma_cs_emit_wreg(ring, ptb_hi_reg, (uint32_t)(pd_addr >> 32));

    /*
     * 2. GPU-side UTCL2 TLB invalidation on SDMA's dedicated VM inv engine
     *    (matches sdma_v7_0_ring_emit_reg_write_reg_wait, sdma_v7_0.c:1236-1244).
     */
    rdna4_sdma_cs_emit_wreg(ring, inv_req_reg, req);
    /* Wait a cycle for vm_inv_eng*_ack to reset before polling ACK */
    rdna4_sdma_cs_emit_reg_wait(ring, inv_req_reg, 0u, 0u);
    rdna4_sdma_cs_emit_reg_wait(ring, inv_ack_reg, ack_mask, ack_mask);
}

/* SDMA v7 GCR cache rinse (matches sdma_v7_0_ring_emit_mem_sync, VMID=0 full cache) */
static void rdna4_sdma_cs_emit_mem_sync(struct rdna4_ring *ring)
{
    uint32_t gcr_cntl =
        PACKET3_ACQUIRE_MEM_GCR_GL2_INV |
        PACKET3_ACQUIRE_MEM_GCR_GL2_WB |
        PACKET3_ACQUIRE_MEM_GCR_GLM_INV |
        PACKET3_ACQUIRE_MEM_GCR_GL1_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLV_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLK_INV |
        PACKET3_ACQUIRE_MEM_GCR_GLI_INV(1u);

    rdna4_ring_write_dw(ring, SDMA_PKT_HEADER(SDMA_OP_GCR_REQ, 0u));
    rdna4_ring_write_dw(ring, 0u);
    rdna4_ring_write_dw(ring, (gcr_cntl & 0xFFFFu) << 16);
    rdna4_ring_write_dw(ring, (gcr_cntl >> 16) & 0x7u);
    rdna4_ring_write_dw(ring, 0u); /* limit_va_47_32=0, vmid=0 */
}

static void rdna4_sdma_cs_emit_ib(struct rdna4_ring *ring,
                                  const struct rdna4_uapi_ib_info *ib,
                                  uint32_t vmid)
{
    /* SDMA v7 requires the 6-dword SDMA_OP_INDIRECT packet to end on an 8-dw boundary */
    uint32_t pad = (2u - (uint32_t)ring->wptr) & 7u;
    for (uint32_t i = 0; i < pad; i++)
        rdna4_ring_write_dw(ring, SDMA_OP_NOP);

    rdna4_ring_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_INDIRECT, 0u) |
                        RDNA4_SDMA_INDIRECT_VMID(vmid));
    rdna4_ring_write_dw(ring, (uint32_t)(ib->gpu_addr & 0xFFFFFFE0ULL));
    rdna4_ring_write_dw(ring, (uint32_t)(ib->gpu_addr >> 32));
    rdna4_ring_write_dw(ring, ib->dw_count & RDNA4_IB_MAX_DWORDS);
    rdna4_ring_write_dw(ring, 0u); /* CSA lo */
    rdna4_ring_write_dw(ring, 0u); /* CSA hi */
}

static void rdna4_sdma_cs_emit_fence_and_trap(struct rdna4_ring *ring,
                                              uint64_t fence_gpu_addr,
                                              uint64_t seqno)
{
    /* Low 32 bits */
    rdna4_ring_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_FENCE, 0u) |
                        RDNA4_SDMA_FENCE_MTYPE_UC);
    rdna4_ring_write_dw(ring, (uint32_t)(fence_gpu_addr & 0xFFFFFFFCULL));
    rdna4_ring_write_dw(ring, (uint32_t)(fence_gpu_addr >> 32));
    rdna4_ring_write_dw(ring, (uint32_t)(seqno & 0xFFFFFFFFULL));

    /* High 32 bits */
    uint64_t hi_addr = fence_gpu_addr + 4ULL;
    rdna4_ring_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_FENCE, 0u) |
                        RDNA4_SDMA_FENCE_MTYPE_UC);
    rdna4_ring_write_dw(ring, (uint32_t)(hi_addr & 0xFFFFFFFCULL));
    rdna4_ring_write_dw(ring, (uint32_t)(hi_addr >> 32));
    rdna4_ring_write_dw(ring, (uint32_t)(seqno >> 32));

    /* Trigger IH 7.0 SRCID_SDMA_TRAP */
    rdna4_ring_write_dw(ring, SDMA_PKT_HEADER(SDMA_OP_TRAP, 0u));
    rdna4_ring_write_dw(ring, ring->instance);
}

/* =========================================================================
 * Scheduler Lifecycle: rdna4_sched_init / rdna4_sched_fini
 * ========================================================================= */

static void rdna4_sched_grbm_select(struct rdna4_device *adev,
                                    uint32_t me, uint32_t pipe,
                                    uint32_t queue, uint32_t vmid)
{
    uint32_t val = 0u;
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, PIPEID, pipe);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, MEID, me);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, VMID, vmid);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, QUEUEID, queue);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL, val);
    (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL);
}

/*
 * Dump full GC 12.0 / HQD / NBIF doorbell / WB diagnostic state on ring self-test
 * failure or runtime hang (GFXOFF-safe via rdna4_smu14_gfxoff_pause/resume).
 */
static void rdna4_sched_dump_ring_diag(struct rdna4_device *adev,
                                       struct rdna4_ring *ring,
                                       const char *tag)
{
    if (!adev || !ring || adev->device_lost)
        return;

    const bool paused_gfxoff = (!adev->is_simulated && adev->smu.initialized);
    if (paused_gfxoff)
        rdna4_smu14_gfxoff_pause(adev);

    uint32_t grbm_st   = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_STATUS);
    uint32_t grbm_st2  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_STATUS2);
    uint32_t cp_stat   = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_STAT);
    uint32_t cp_me     = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL);
    uint32_t cp_mec    = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL);
    uint32_t rb_lo     = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_DOORBELL_RANGE_LOWER);
    uint32_t rb_hi     = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_DOORBELL_RANGE_UPPER);
    uint32_t mec_lo    = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_DOORBELL_RANGE_LOWER);
    uint32_t mec_hi    = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_DOORBELL_RANGE_UPPER);
    uint32_t hqd_gctl  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_GFX_CONTROL);
    uint32_t s2a_e0    = RREG32_SOC24(adev, RDNA4_NBIF_HWIP, 0, regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL);
    uint32_t s2a_e3    = RREG32_SOC24(adev, RDNA4_NBIF_HWIP, 0, regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL);
    uint32_t db_aper   = RREG32_SOC24(adev, RDNA4_NBIF_HWIP, 0, regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN);

    RDNA4_ERR("sched-diag[%s/%s]: GRBM_ST=0x%08x GRBM_ST2=0x%08x CP_STAT=0x%08x CP_ME=0x%08x CP_MEC=0x%08x HQD_GCTL=0x%08x\n",
              ring->name ? ring->name : "ring", tag ? tag : "?",
              grbm_st, grbm_st2, cp_stat, cp_me, cp_mec, hqd_gctl);
    RDNA4_ERR("sched-diag[%s/%s]: DB_RANGE rb=[0x%08x..0x%08x] mec=[0x%08x..0x%08x] NBIF e0=0x%08x e3=0x%08x aper=0x%08x\n",
              ring->name ? ring->name : "ring", tag ? tag : "?",
              rb_lo, rb_hi, mec_lo, mec_hi, s2a_e0, s2a_e3, db_aper);

    if (ring->ip_type == RDNA4_HW_IP_GFX) {
        rdna4_sched_grbm_select(adev, 0u, 0u, 0u, 0u);
        uint32_t h_act  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_ACTIVE);
        uint32_t h_map  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_MAPPED);
        uint32_t h_rptr = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_RPTR);
        uint32_t h_wlo  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_WPTR);
        uint32_t h_whi  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_WPTR_HI);
        uint32_t h_cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_CNTL);
        uint32_t h_db   = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_DOORBELL_CONTROL);
        uint32_t h_base = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_GFX_HQD_BASE);
        RDNA4_ERR("sched-diag[%s/%s]: GFX_HQD active=0x%x mapped=0x%x base=0x%08x rptr=0x%x wptr=0x%x:%08x cntl=0x%08x db=0x%08x\n",
                  ring->name ? ring->name : "ring", tag ? tag : "?",
                  h_act, h_map, h_base, h_rptr, h_whi, h_wlo, h_cntl, h_db);
    } else if (ring->ip_type == RDNA4_HW_IP_COMPUTE) {
        uint32_t pipe  = ring->instance & 1u;
        uint32_t queue = ring->instance >> 1;
        rdna4_sched_grbm_select(adev, 1u, pipe, queue, 0u);
        uint32_t h_act  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_ACTIVE);
        uint32_t h_rptr = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_RPTR);
        uint32_t h_wlo  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_LO);
        uint32_t h_whi  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_HI);
        uint32_t h_cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_CONTROL);
        uint32_t h_db   = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_DOORBELL_CONTROL);
        rdna4_sched_grbm_select(adev, 0u, 0u, 0u, 0u);
        RDNA4_ERR("sched-diag[%s/%s]: COMP_HQD(p%uq%u) active=0x%x rptr=0x%x wptr=0x%x:%08x cntl=0x%08x db=0x%08x\n",
                  ring->name ? ring->name : "ring", tag ? tag : "?",
                  pipe, queue, h_act, h_rptr, h_whi, h_wlo, h_cntl, h_db);
    }

    if (ring->wb_buf.cpu_addr) {
        rdna4_dma_sync_for_cpu(&ring->wb_buf);
        rdna4_rmb();
        const uint8_t *wb = (const uint8_t *)ring->wb_buf.cpu_addr;
        uint64_t wb_rptr  = *(const volatile uint64_t *)(wb + RDNA4_WB_RPTR_OFFSET);
        uint64_t wb_wptr  = *(const volatile uint64_t *)(wb + RDNA4_WB_WPTR_OFFSET);
        uint64_t wb_fence = *(const volatile uint64_t *)(wb + RDNA4_WB_FENCE_OFFSET);
        uint32_t wb_test  = *(const volatile uint32_t *)(wb + RDNA4_WB_TEST_OFFSET);
        RDNA4_ERR("sched-diag[%s/%s]: WB rptr=0x%llx wptr=0x%llx fence=%llu test=0x%08x sw_wptr=%llu sw_seq=%llu\n",
                  ring->name ? ring->name : "ring", tag ? tag : "?",
                  (unsigned long long)wb_rptr, (unsigned long long)wb_wptr,
                  (unsigned long long)wb_fence, wb_test,
                  (unsigned long long)ring->wptr, (unsigned long long)ring->last_seqno);
    }

    if (paused_gfxoff)
        rdna4_smu14_gfxoff_resume(adev);
}

/*
 * Boot-time GFX / Compute PM4 hardware ring self-test:
 * Emits PACKET3_WRITE_DATA (0xDEADBEEF -> WB test scratch) + PACKET3_RELEASE_MEM
 * (64-bit fence + IH7 EOP IRQ) and polls for completion. Logs full HQD/GRBM/NBIF
 * register diagnostics on timeout so real-silicon failures are immediately pinpointed.
 */
static int rdna4_sched_ring_self_test(struct rdna4_device *adev,
                                      struct rdna4_ring *ring,
                                      const char *tag)
{
    if (!adev || !ring || !ring->ready || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_NODEV;

    volatile uint32_t *test_ptr =
        (volatile uint32_t *)((uint8_t *)ring->wb_buf.cpu_addr + RDNA4_WB_TEST_OFFSET);
    uint64_t test_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_TEST_OFFSET;
    uint64_t fence_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_FENCE_OFFSET;

    *test_ptr = 0xCAFEDEADu;
    rdna4_dma_sync_for_device(&ring->wb_buf);

    uint64_t ih_before = __atomic_load_n(&adev->stats.total_irqs, __ATOMIC_RELAXED);
    uint64_t t0 = rdna4_time_ns();

    rdna4_spinlock_lock(ring->lock);
    uint64_t seqno = ++ring->last_seqno;
    uint32_t eng = (ring->ip_type == RDNA4_HW_IP_GFX)
                       ? WRITE_DATA_ENGINE_PFP
                       : WRITE_DATA_ENGINE_ME;

    /* 1. Write 0xDEADBEEF directly to uncached WB test slot (VMID 0 GART) */
    rdna4_ring_write_dw(ring, RDNA4_PACKET3(PACKET3_WRITE_DATA, 3u));
    rdna4_ring_write_dw(ring,
                        WRITE_DATA_DST_SEL(WRITE_DATA_DST_MEMORY) |
                        WRITE_DATA_WR_CONFIRM |
                        WRITE_DATA_ENGINE_SEL(eng));
    rdna4_ring_write_dw(ring, (uint32_t)(test_gpu & 0xFFFFFFFCULL));
    rdna4_ring_write_dw(ring, (uint32_t)(test_gpu >> 32));
    rdna4_ring_write_dw(ring, 0xDEADBEEFu);

    /* 2. Emit RELEASE_MEM 64-bit fence + IH 7.0 EOP interrupt */
    rdna4_pm4_emit_release_mem_fence(ring, fence_gpu, seqno);

    /* 3. Pad to ring->align_mask (256 dw), sync, write wptr poll slot & ring BAR2 doorbell */
    while ((ring->wptr & (uint64_t)ring->align_mask) != 0ULL)
        rdna4_ring_write_dw(ring, ring->nop_dword);

    rdna4_dma_sync_for_device(&ring->ring_buf);
    volatile uint64_t *wptr_ptr =
        (volatile uint64_t *)((uint8_t *)ring->wb_buf.cpu_addr + RDNA4_WB_WPTR_OFFSET);
    *wptr_ptr = ring->wptr;
    rdna4_dma_sync_for_device(&ring->wb_buf);
    rdna4_ring_doorbell64(adev, ring->doorbell_index, ring->wptr);
    rdna4_spinlock_unlock(ring->lock);

    const uint32_t max_us = adev->is_simulated ? 5000u : 100000u; /* 100 ms HW / 5 ms sim */
    uint32_t val = 0xCAFEDEADu;
    uint64_t wb_seq = 0ULL;
    for (uint32_t elapsed = 0u; elapsed < max_us; elapsed += 10u) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;
        rdna4_dma_sync_for_cpu(&ring->wb_buf);
        rdna4_rmb();
        val = *test_ptr;
        wb_seq = rdna4_sched_read_wb_fence(ring);
        if (val == 0xDEADBEEFu && wb_seq >= seqno) {
            (void)rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq);
            rdna4_spinlock_lock(ring->lock);
            uint64_t rptr = rdna4_sched_update_rptr(ring);
            rdna4_sched_mirror_ring_stats(adev, ring);
            rdna4_spinlock_unlock(ring->lock);

            uint64_t dt_us = (rdna4_time_ns() - t0) / 1000ULL;
            uint64_t ih_delta = __atomic_load_n(&adev->stats.total_irqs, __ATOMIC_RELAXED) - ih_before;
            RDNA4_INFO("sched: ring '%s' self-test (%s) PASS (test=0x%08x, fence=%llu, ih_delta=%llu, wptr=%llu, rptr=%llu, %llu us)\n",
                       ring->name ? ring->name : "ring", tag ? tag : "?",
                       val, (unsigned long long)wb_seq, (unsigned long long)ih_delta,
                       (unsigned long long)ring->wptr, (unsigned long long)rptr,
                       (unsigned long long)dt_us);
            return RDNA4_OK;
        }
        rdna4_udelay(10u);
    }

    RDNA4_ERR("sched: ring '%s' self-test (%s) TIMEOUT (test=0x%08x, wb_fence=%llu, want=%llu)\n",
              ring->name ? ring->name : "ring", tag ? tag : "?",
              val, (unsigned long long)wb_seq, (unsigned long long)seqno);
    rdna4_sched_dump_ring_diag(adev, ring, tag);
    return RDNA4_ERR_TIMEOUT;
}

static int rdna4_sched_register_ring(struct rdna4_device *adev,
                                     struct rdna4_ring *ring)
{
    if (!ring || !ring->ring_buf.cpu_addr)
        return RDNA4_OK;

    if (!ring->lock) {
        ring->lock = rdna4_spinlock_create();
        if (!ring->lock)
            return RDNA4_ERR_NOMEM;
    }
    if (!ring->fence_event) {
        ring->fence_event = rdna4_event_create();
        if (!ring->fence_event)
            return RDNA4_ERR_NOMEM;
    }

    if (adev->mes.initialized) {
        if (!ring->ready) {
            /* Flush HDP before MES reads MQD (matches amdgpu_gfx.c:810) */
            rdna4_nbif_hdp_flush(adev);
            int rc = rdna4_mes12_add_queue(adev, ring, 0u);
            if (rc != RDNA4_OK) {
                RDNA4_ERR("sched: failed to register '%s' with MES 12.0 (%d)\n",
                          ring->name ? ring->name : "ring", rc);
                return rc;
            }
        }
    } else {
        /* Direct bringup / simulator mode without MES */
        ring->ready = true;
    }

    return RDNA4_OK;
}

extern "C" int rdna4_sched_init(struct rdna4_device *adev)
{
    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    memset(adev->ring_vmid_cache, 0, sizeof(adev->ring_vmid_cache));
    memset(adev->ring_pd_cache, 0, sizeof(adev->ring_pd_cache));
    memset(adev->ring_resetting, 0, sizeof(adev->ring_resetting));

    uint64_t init_ns = rdna4_time_ns();
    for (uint32_t i = 0; i < RDNA4_SCHED_MAX_RINGS; i++) {
        adev->ring_hang_rptr[i]     = 0ULL;
        adev->ring_hang_fence[i]    = 0ULL;
        adev->ring_hang_last_ns[i]  = init_ns;
        __atomic_store_n(&adev->ring_busy_start_ns[i], 0ULL, __ATOMIC_RELEASE);
    }

    for (uint32_t i = 0; i < RDNA4_SCHED_MAX_RINGS; i++) {
        if (!adev->ring_reset_lock[i]) {
            adev->ring_reset_lock[i] = rdna4_mutex_create();
            if (!adev->ring_reset_lock[i]) {
                for (uint32_t j = 0; j < i; j++) {
                    rdna4_mutex_destroy(adev->ring_reset_lock[j]);
                    adev->ring_reset_lock[j] = NULL;
                }
                return RDNA4_ERR_NOMEM;
            }
        }
    }

    if (adev->cfg.hang_timeout_ms == 0u)
        adev->cfg.hang_timeout_ms = 2000u;

    /* Register primary GFX 12.0.0 ring, then call cp_gfx_start (gfx_v12_0.c:3152-3156) */
    int rc = rdna4_sched_register_ring(adev, &adev->gfx_ring);
    if (rc != RDNA4_OK)
        goto fail;
    rdna4_gfx12_cp_gfx_start(adev);

    /* Register 4x Async Compute rings */
    for (uint32_t i = 0; i < RDNA4_NUM_COMPUTE_RINGS; i++) {
        rc = rdna4_sched_register_ring(adev, &adev->compute_rings[i]);
        if (rc != RDNA4_OK)
            goto fail;
    }

    /* Register 2x SDMA 7.0.0 rings */
    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; i++) {
        rc = rdna4_sched_register_ring(adev, &adev->sdma_rings[i]);
        if (rc != RDNA4_OK)
            goto fail;
    }

    /* Pre-CG boot self-test on GFX0 & Compute0 + telemetry snapshot (non-fatal diagnostics) */
    (void)rdna4_sched_ring_self_test(adev, &adev->gfx_ring, "pre-cg");
    (void)rdna4_sched_ring_self_test(adev, &adev->compute_rings[0], "pre-cg");
    if (!adev->is_simulated)
        rdna4_smu14_log_telemetry(adev, "pre-cg");

    /* Enable GC 12.0.0 CGCG/CGLS/MGCG/FGCG clock gating + GUI idle interrupts now that all rings are up */
    rdna4_gfx12_set_clockgating(adev, true);

    /* Post-CG boot self-test on GFX0 & Compute0 + telemetry snapshot */
    (void)rdna4_sched_ring_self_test(adev, &adev->gfx_ring, "post-cg");
    (void)rdna4_sched_ring_self_test(adev, &adev->compute_rings[0], "post-cg");
    if (!adev->is_simulated)
        rdna4_smu14_log_telemetry(adev, "post-cg");

    RDNA4_INFO("sched: initialized (1 GFX + %u Compute + %u SDMA rings, hang_timeout=%u ms)\n",
               RDNA4_NUM_COMPUTE_RINGS, RDNA4_NUM_SDMA_RINGS,
               adev->cfg.hang_timeout_ms);
    return RDNA4_OK;

fail:
    rdna4_sched_fini(adev);
    return rc;
}

static void rdna4_sched_unregister_ring(struct rdna4_device *adev,
                                        struct rdna4_ring *ring)
{
    if (!ring)
        return;

    if (ring->ready && adev->mes.initialized && ring->ip_type != RDNA4_HW_IP_DMA)
        (void)rdna4_mes12_remove_queue(adev, ring);
    ring->ready = false;

    if (ring->fence_event)
        rdna4_event_signal_all(ring->fence_event);
}

/*
 * P1-2 reset-failure policy at every internal hang-detector reset: if
 * rdna4_sched_reset_ring() cannot prove the wedged ring stopped while the GPU is
 * still alive, arm the device-wide DMA quarantine (device_lost + leak-only
 * frees) instead of letting later BO / ring frees run under a live DMA engine.
 */
static void sched_reset_or_quarantine(struct rdna4_device *adev,
                                      enum rdna4_ip_type ip_type, uint32_t inst)
{
    int rc = rdna4_sched_reset_ring(adev, ip_type, inst);
    if (rc != RDNA4_OK && !rdna4_device_is_lost(adev)) {
        RDNA4_ERR("sched: reset failed (%d) on live GPU (ip=%u inst=%u) - quarantining DMA frees\n",
                  rc, (unsigned)ip_type, (unsigned)inst);
        rdna4_device_quarantine_dma(adev);
    }
}

extern "C" void rdna4_sched_quiesce(struct rdna4_device *adev)
{
    if (!adev)
        return;

    rdna4_gfx12_set_clockgating(adev, false);

    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; i++)
        rdna4_sched_unregister_ring(adev, &adev->sdma_rings[i]);

    for (uint32_t i = 0; i < RDNA4_NUM_COMPUTE_RINGS; i++)
        rdna4_sched_unregister_ring(adev, &adev->compute_rings[i]);

    rdna4_sched_unregister_ring(adev, &adev->gfx_ring);
}

extern "C" void rdna4_sched_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    /* P0-3: queue removal / clock-gating MMIO first (ring_reset_locks below are frees) */
    rdna4_sched_quiesce(adev);

    for (uint32_t i = 0; i < RDNA4_SCHED_MAX_RINGS; i++) {
        if (adev->ring_reset_lock[i]) {
            rdna4_mutex_destroy(adev->ring_reset_lock[i]);
            adev->ring_reset_lock[i] = NULL;
        }
    }

    memset(adev->ring_vmid_cache, 0, sizeof(adev->ring_vmid_cache));
    memset(adev->ring_pd_cache, 0, sizeof(adev->ring_pd_cache));
    memset(adev->ring_resetting, 0, sizeof(adev->ring_resetting));

    uint64_t init_ns = rdna4_time_ns();
    for (uint32_t i = 0; i < RDNA4_SCHED_MAX_RINGS; i++) {
        adev->ring_hang_rptr[i]     = 0ULL;
        adev->ring_hang_fence[i]    = 0ULL;
        adev->ring_hang_last_ns[i]  = init_ns;
        __atomic_store_n(&adev->ring_busy_start_ns[i], 0ULL, __ATOMIC_RELEASE);
    }
    RDNA4_INFO("sched: shutdown complete\n");
}

/*
 * P0-3 fence drain: bounded wait for every ring's fence to retire BEFORE teardown
 * MMIO stops the queues and their buffers are freed. Rings still pending at the
 * shared deadline are force-reset (the same recovery used by the hang detector);
 * per P1-2 a reset that fails on a live GPU arms the DMA quarantine.
 */
extern "C" void rdna4_sched_drain_fences(struct rdna4_device *adev, uint64_t timeout_ms)
{
    if (!adev)
        return;
    if (timeout_ms == 0ULL)
        timeout_ms = 2000ULL;
    const uint64_t deadline_ns = rdna4_time_ns() + timeout_ms * 1000000ULL;

    for (uint32_t s = 0; s < RDNA4_SCHED_MAX_RINGS; s++) {
        struct rdna4_ring *ring = rdna4_sched_ring_by_slot(adev, s);
        if (!ring || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
            continue;

        uint64_t want = __atomic_load_n(&ring->last_seqno, __ATOMIC_ACQUIRE);
        if (rdna4_atomic_load_u64(&ring->completed_seqno) >= want)
            continue;

        uint64_t now = rdna4_time_ns();
        if (now >= deadline_ns) {
            RDNA4_WARN("sched: fence drain deadline - force-resetting ring '%s' (want=%llu)\n",
                       ring->name ? ring->name : "ring", (unsigned long long)want);
            sched_reset_or_quarantine(adev, ring->ip_type, ring->instance);
            continue;
        }

        uint64_t rem_ms = (deadline_ns - now) / 1000000ULL;
        if (rem_ms == 0ULL)
            rem_ms = 1ULL;
        int rc = rdna4_sched_wait_fence(adev, ring->ip_type, ring->instance, want, rem_ms);
        if (rc != RDNA4_OK &&
            rdna4_atomic_load_u64(&ring->completed_seqno) < want) {
            RDNA4_WARN("sched: fence drain could not retire ring '%s' (rc=%d) - force-resetting\n",
                       ring->name ? ring->name : "ring", rc);
            sched_reset_or_quarantine(adev, ring->ip_type, ring->instance);
        }
    }
}

extern "C" void rdna4_sched_invalidate_vmid_cache(struct rdna4_device *adev, uint32_t vmid)
{
    if (!adev || vmid == 0u || vmid >= RDNA4_MAX_VMIDS)
        return;

    for (uint32_t s = 0; s < RDNA4_SCHED_MAX_RINGS; s++) {
        struct rdna4_ring *ring = rdna4_sched_ring_by_slot(adev, s);
        if (ring && ring->lock)
            rdna4_spinlock_lock(ring->lock);

        if (adev->ring_vmid_cache[s] == vmid) {
            adev->ring_vmid_cache[s] = 0u;
            adev->ring_pd_cache[s]   = 0ULL;
        }

        if (ring && ring->lock)
            rdna4_spinlock_unlock(ring->lock);
    }
}

/* =========================================================================
 * Command Submission with Smart Progress-Based Ring-Full Backpressure
 * ========================================================================= */

extern "C" int rdna4_sched_submit(struct rdna4_device *adev,
                                  struct rdna4_vm_context *vm,
                                  const struct rdna4_uapi_cs_submit_in *in,
                                  struct rdna4_uapi_cs_submit_out *out)
{
    uint64_t t_start = rdna4_time_ns();

    if (!adev || !in || !out)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;
    if (in->num_ibs == 0u || in->num_ibs > RDNA4_CS_MAX_IBS)
        return RDNA4_ERR_INVAL;

    enum rdna4_ip_type ip_type = (enum rdna4_ip_type)in->ip_type;
    struct rdna4_ring *ring = rdna4_sched_get_ring(adev, ip_type, in->ip_instance);
    int slot = rdna4_sched_ring_slot(ip_type, in->ip_instance);
    if (!ring || slot < 0)
        return RDNA4_ERR_INVAL;
    if (!ring->ready || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_NODEV;

    /* Validate all IBs against alignment (32B for SDMA_OP_INDIRECT, 4B for PM4) and 20-bit HW limit */
    uint64_t ib_align_mask = (ip_type == RDNA4_HW_IP_DMA) ? 0x1FULL : 0x3ULL;
    for (uint32_t i = 0; i < in->num_ibs; i++) {
        if (in->ibs[i].gpu_addr == 0ULL ||
            in->ibs[i].dw_count == 0u ||
            in->ibs[i].dw_count > RDNA4_IB_MAX_DWORDS)
            return RDNA4_ERR_INVAL;
        if ((in->ibs[i].gpu_addr & ib_align_mask) != 0ULL)
            return RDNA4_ERR_INVAL;
    }

    uint32_t vmid = 0u;
    uint64_t pd_addr = 0ULL;
    bool grab_need_flush = false;
    uint64_t flushed_gen = 0ULL;
    bool vmid_grabbed = false;
    if (vm != NULL) {
        pd_addr = rdna4_vm_get_pd_addr(vm);
        int grab_rc = rdna4_gmc12_grab_vmid(adev, vm, (uint32_t)slot,
                                            &vmid, &grab_need_flush, &flushed_gen);
        if (grab_rc != RDNA4_OK)
            return grab_rc;
        vmid_grabbed = (vmid > 0u);
    }

    /* Conservative worst-case dword estimate for ring space check (slack from ring->align_mask) */
    uint32_t needed_dw;
    if (ip_type == RDNA4_HW_IP_DMA) {
        /* 6 (HDP) + 21 (VM flush: 2*wreg + inv_req + 2*reg_wait) + 5 (GCR) + 13*num_ibs + 10 (fence+trap) + align */
        needed_dw = 6u + 21u + 5u + (in->num_ibs * 13u) + 10u + (ring->align_mask + 1u);
    } else {
        /* 7 (HDP) + 19 (VM flush+PFP_SYNC) + 8 (ACQUIRE) + 3 (CNTX_CTRL) + 4*num_ibs (IB) + 8 (RELEASE_MEM) + align */
        needed_dw = 7u + 19u + 8u + 3u + (in->num_ibs * 4u) + 8u + (ring->align_mask + 1u);
    }

    uint64_t hang_timeout_ns =
        (uint64_t)(adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u) *
        1000000ULL;

    rdna4_spinlock_lock(ring->lock);

    /*
     * Smart ring-full backpressure:
     * Wait while hardware rptr keeps advancing; ONLY declare a hang if rptr
     * makes ZERO progress for hang_timeout_ms (default 2000 ms), then trigger
     * a clean per-queue MES reset via rdna4_sched_reset_ring().
     * Fast-path: single rptr read and zero extra timestamp calls when ring has room.
     */
    uint64_t prev_rptr = 0ULL;
    uint64_t last_progress_ns = 0ULL;
    uint64_t submit_rptr = 0ULL;
    bool waited_for_space = false;

    for (;;) {
        if (adev->device_lost) {
            rdna4_spinlock_unlock(ring->lock);
            if (vmid_grabbed)
                rdna4_gmc12_commit_vmid(adev, vmid, (uint32_t)slot, 0ULL, false, 0ULL);
            return RDNA4_ERR_NODEV;
        }
        if (!ring->ready || adev->ring_resetting[slot]) {
            rdna4_spinlock_unlock(ring->lock);
            if (vmid_grabbed)
                rdna4_gmc12_commit_vmid(adev, vmid, (uint32_t)slot, 0ULL, false, 0ULL);
            return RDNA4_ERR_RESET;
        }

        uint64_t cur_rptr = rdna4_sched_update_rptr(ring);
        uint64_t used_dw = (ring->wptr >= cur_rptr) ? (ring->wptr - cur_rptr) : 0ULL;

        if (used_dw + (uint64_t)needed_dw + 64ULL <= (uint64_t)ring->ring_size_dw) {
            submit_rptr = cur_rptr;
            break;
        }

        uint64_t now = rdna4_time_ns();
        if (!waited_for_space || cur_rptr != prev_rptr) {
            /* Hardware is actively draining the ring — never declare a false hang! */
            prev_rptr = cur_rptr;
            last_progress_ns = now;
            waited_for_space = true;
        } else if ((now - last_progress_ns) >= hang_timeout_ns) {
            RDNA4_ERR("sched: ring '%s' stalled (wptr=%llu, rptr=%llu, 0 progress for %u ms) — resetting queue\n",
                      ring->name ? ring->name : "ring",
                      (unsigned long long)ring->wptr,
                      (unsigned long long)cur_rptr,
                      adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u);
            rdna4_spinlock_unlock(ring->lock);
            if (vmid_grabbed)
                rdna4_gmc12_commit_vmid(adev, vmid, (uint32_t)slot, 0ULL, false, 0ULL);
            sched_reset_or_quarantine(adev, ip_type, in->ip_instance);
            return RDNA4_ERR_RESET;
        }

        rdna4_spinlock_unlock(ring->lock);
        if ((now - last_progress_ns) < 20000ULL) {
            /* Brief spin while ring is actively draining to avoid 1ms sleep stalls */
            rdna4_udelay(1u);
        } else if (ring->fence_event) {
            (void)rdna4_event_wait_timeout(ring->fence_event, 1u);
        } else {
            rdna4_udelay(50u);
        }
        rdna4_spinlock_lock(ring->lock);
    }

    /* Check whether VMID / root PD / map generation changed on this device+ring */
    bool need_vm_flush = false;
    if (vm != NULL && vmid > 0u) {
        if (grab_need_flush ||
            adev->ring_vmid_cache[slot] != vmid ||
            adev->ring_pd_cache[slot] != pd_addr) {
            need_vm_flush = true;
            adev->ring_vmid_cache[slot] = vmid;
            adev->ring_pd_cache[slot]   = pd_addr;
        }
    }

    /* On idle->busy transition, reset persistent hang timer so an idle ring never false-trips */
    uint64_t prev_completed = rdna4_atomic_load_u64(&ring->completed_seqno);
    uint64_t submit_now_ns = waited_for_space ? rdna4_time_ns() : t_start;
    if (prev_completed >= ring->last_seqno || adev->ring_hang_last_ns[slot] == 0ULL) {
        adev->ring_hang_rptr[slot]    = submit_rptr;
        adev->ring_hang_fence[slot]   = prev_completed;
        adev->ring_hang_last_ns[slot] = submit_now_ns;
        if (ip_type == RDNA4_HW_IP_GFX || ip_type == RDNA4_HW_IP_COMPUTE) {
            __atomic_store_n(&adev->ring_busy_start_ns[slot], submit_now_ns, __ATOMIC_RELEASE);
        }
    } else if ((ip_type == RDNA4_HW_IP_GFX || ip_type == RDNA4_HW_IP_COMPUTE) &&
               __atomic_load_n(&adev->ring_busy_start_ns[slot], __ATOMIC_ACQUIRE) == 0ULL) {
        __atomic_store_n(&adev->ring_busy_start_ns[slot], submit_now_ns, __ATOMIC_RELEASE);
    }

    uint64_t seqno = ring->last_seqno + 1ULL;
    __atomic_store_n(&ring->last_seqno, seqno, __ATOMIC_RELEASE);
    uint64_t fence_gpu_addr = ring->wb_buf.gpu_addr + RDNA4_WB_FENCE_OFFSET;

    /*
     * Only emit a full GCR L2 + MALL cache rinse when switching/flushing VMID
     * translations or explicitly requested via RDNA4_CS_FLAG_EMIT_MEM_SYNC
     * (matches upstream Linux amdgpu_ib_schedule). Keeps 4 MiB L2 + 32 MiB MALL
     * hot across back-to-back submits while RELEASE_MEM(GL2_WB | SEQ) at submit
     * end guarantees CPU/host visibility of completed work.
     */
    const bool emit_mem_sync = need_vm_flush ||
                               ((in->flags & RDNA4_CS_FLAG_EMIT_MEM_SYNC) != 0u);

    /* Ensure any CPU write-combined BAR0 stores are visible before doorbell kick */
    rdna4_wmb();

    if (ip_type == RDNA4_HW_IP_DMA) {
        /* 1. HDP flush */
        rdna4_sdma_cs_emit_hdp_flush(adev, ring);

        /* 2. Lazy VMID context switch + GPU-side TLB invalidation on dedicated ENG[slot] */
        if (need_vm_flush)
            rdna4_sdma_cs_emit_vm_flush(adev, ring, vmid, pd_addr, (uint32_t)slot);

        /* 2b. GCR cache rinse only on VM flush or explicit EMIT_MEM_SYNC */
        if (emit_mem_sync)
            rdna4_sdma_cs_emit_mem_sync(ring);

        /* 3. Chained SDMA_OP_INDIRECT packets */
        for (uint32_t i = 0; i < in->num_ibs; i++)
            rdna4_sdma_cs_emit_ib(ring, &in->ibs[i], vmid);

        /* 4. 64-bit fence writeback + TRAP IRQ */
        rdna4_sdma_cs_emit_fence_and_trap(ring, fence_gpu_addr, seqno);
    } else {
        /* 1. HDP flush */
        rdna4_pm4_emit_hdp_flush(adev, ring);

        /* 2. Lazy VMID context switch + GPU-side TLB invalidation on dedicated ENG[slot] */
        if (need_vm_flush)
            rdna4_pm4_emit_vm_flush(adev, ring, vmid, pd_addr, (uint32_t)slot);

        /* 2b. GFX12 GCR cache rinse only on VM flush or explicit EMIT_MEM_SYNC */
        if (emit_mem_sync)
            rdna4_pm4_emit_mem_sync(ring);
        if (ip_type == RDNA4_HW_IP_GFX)
            rdna4_pm4_emit_cntxcntl(ring, need_vm_flush);

        /* 3. Chained PACKET3_INDIRECT_BUFFER packets */
        for (uint32_t i = 0; i < in->num_ibs; i++)
            rdna4_pm4_emit_ib(ring, &in->ibs[i], vmid);

        /* 4. RELEASE_MEM 64-bit fence writeback + IH 7.0 IRQ */
        rdna4_pm4_emit_release_mem_fence(ring, fence_gpu_addr, seqno);
    }

    /* 5. NOP alignment padding */
    while ((ring->wptr & (uint64_t)ring->align_mask) != 0ULL)
        rdna4_ring_write_dw(ring, ring->nop_dword);

    rdna4_dma_sync_for_device(&ring->ring_buf);

    /* 6. Write wptr poll slot + single 64-bit BAR2 doorbell write */
    uint64_t db_val = (ip_type == RDNA4_HW_IP_DMA) ? (ring->wptr << 2) : ring->wptr;
    volatile uint64_t *wptr_ptr =
        (volatile uint64_t *)((uint8_t *)ring->wb_buf.cpu_addr +
                              RDNA4_WB_WPTR_OFFSET);
    *wptr_ptr = db_val;
    rdna4_dma_sync_for_device(&ring->wb_buf);
    rdna4_ring_doorbell64(adev, ring->doorbell_index, db_val);

    /* 7. Update latency & per-engine submission counters atomically */
    uint64_t t_end = rdna4_time_ns();
    uint64_t latency_ns = (t_end >= t_start) ? (t_end - t_start) : 0ULL;

    ring->submit_count++;
    uint64_t total_subs = __atomic_add_fetch(&adev->stats.total_submits, 1ULL, __ATOMIC_RELAXED);
    if (ip_type == RDNA4_HW_IP_GFX)
        __atomic_add_fetch(&adev->stats.gfx_submits, 1ULL, __ATOMIC_RELAXED);
    else if (ip_type == RDNA4_HW_IP_COMPUTE)
        __atomic_add_fetch(&adev->stats.compute_submits, 1ULL, __ATOMIC_RELAXED);
    else if (ip_type == RDNA4_HW_IP_DMA)
        __atomic_add_fetch(&adev->stats.sdma_submits, 1ULL, __ATOMIC_RELAXED);

    uint64_t total_lat = __atomic_add_fetch(&adev->total_submit_latency_ns,
                                            latency_ns, __ATOMIC_RELAXED);
    if (total_subs > 0ULL) {
        __atomic_store_n(&adev->stats.avg_submit_latency_ns,
                         total_lat / total_subs, __ATOMIC_RELAXED);
    }
    rdna4_sched_mirror_ring_stats(adev, ring);

    rdna4_spinlock_unlock(ring->lock);

    if (vmid_grabbed)
        rdna4_gmc12_commit_vmid(adev, vmid, (uint32_t)slot, seqno, need_vm_flush, flushed_gen);

    out->seqno = seqno;
    if ((in->flags & RDNA4_CS_FLAG_RET_COMPLETED_SEQNO) != 0u) {
        /*
         * Piggyback the live retired hardware fence watermark on CS_SUBMIT_OUT
         * (~3 ns coherent writeback RAM read, zero MMIO) so userspace can
         * retire prior syncobjs/BOs without extra SYNCOBJ_WAIT/QUERY traps.
         */
        uint64_t wb_seq = rdna4_sched_read_wb_fence(ring);
        uint64_t last_seq = rdna4_atomic_load_u64(&ring->last_seqno);
        if (wb_seq <= last_seq && rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq))
            rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);
        out->completed_seqno = rdna4_atomic_load_u64(&ring->completed_seqno);
    } else {
        out->submit_time_ns = t_end;
    }
    return RDNA4_OK;
}

/* =========================================================================
 * Fence Wait (Lock-Free Atomic Fast Path + IH 7.0 IRQ Wakeup + WB Poll Safety)
 * ========================================================================= */

extern "C" int rdna4_sched_wait_fence(struct rdna4_device *adev,
                                      enum rdna4_ip_type ip_type,
                                      uint32_t inst,
                                      uint64_t seqno,
                                      uint64_t timeout_ms)
{
    if (!adev)
        return RDNA4_ERR_INVAL;

    struct rdna4_ring *ring = rdna4_sched_get_ring(adev, ip_type, inst);
    int slot = rdna4_sched_ring_slot(ip_type, inst);
    if (!ring || slot < 0)
        return RDNA4_ERR_INVAL;
    if (seqno == 0ULL)
        return RDNA4_OK;

    /* Capture reset generation before checking completion so concurrent reset returns RDNA4_ERR_RESET */
    const uint32_t start_resets = __atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE);

    /* Fast-path lock-free atomic check against cached completed_seqno & writeback word */
    if (RDNA4_LIKELY(rdna4_atomic_load_u64(&ring->completed_seqno) >= seqno))
        return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                   ? RDNA4_ERR_RESET
                   : RDNA4_OK;

    uint64_t wb_seq = rdna4_sched_read_wb_fence(ring);
    if (wb_seq >= seqno) {
        if (rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq))
            rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);
        return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                   ? RDNA4_ERR_RESET
                   : RDNA4_OK;
    }

    if (timeout_ms == 0ULL)
        return RDNA4_ERR_TIMEOUT;

    uint64_t start_ns = rdna4_time_ns();
    uint64_t deadline_ns;
    if (timeout_ms > (UINT64_MAX - start_ns) / 1000000ULL)
        deadline_ns = UINT64_MAX;
    else
        deadline_ns = start_ns + (timeout_ms * 1000000ULL);

    /*
     * Adaptive spin-poll fast path (50 us on real silicon, 20 us on sim):
     * Most small CBs / bench-submit fences complete in 3-25 us; polling the
     * uncached writeback fence avoids a 20-60 us sleep/wakeup context switch
     * and eliminates missed-wakeup stalls on rapid consecutive submits.
     */
    const uint64_t spin_budget_ns = adev->is_simulated ? 20000ULL : 50000ULL;
    const uint64_t spin_until_ns =
        (deadline_ns > start_ns && (deadline_ns - start_ns) > spin_budget_ns)
            ? (start_ns + spin_budget_ns)
            : deadline_ns;

    while (rdna4_time_ns() < spin_until_ns) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;
        if (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
            return RDNA4_ERR_RESET;
        if (rdna4_atomic_load_u64(&ring->completed_seqno) >= seqno)
            return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                       ? RDNA4_ERR_RESET
                       : RDNA4_OK;
        wb_seq = rdna4_sched_read_wb_fence(ring);
        if (wb_seq >= seqno) {
            if (rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq))
                rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);
            return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                       ? RDNA4_ERR_RESET
                       : RDNA4_OK;
        }
#if defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }

    /*
     * Persistent progress-based hang guard (accumulates across 50 ms SYNCOBJ_WAIT slices):
     * Never false-triggers while rptr or fence seqno advances, and preserves caller
     * RDNA4_ERR_TIMEOUT when total stall time < wait_hang_ns. Once BOTH rptr and fence
     * make ZERO progress for wait_hang_ns, dumps HQD/GRBM/NBIF diagnostics, soft-resets
     * the wedged ring, and returns RDNA4_ERR_RESET so userspace never deadlocks.
     */
    const uint64_t cfg_hang_ns =
        (uint64_t)(adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u) * 1000000ULL;
    const uint64_t wait_hang_ns =
        adev->is_simulated ? cfg_hang_ns : RDNA4_MAX(cfg_hang_ns, 5000ULL * 1000000ULL);

    for (;;) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;
        if (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
            return RDNA4_ERR_RESET;

        uint64_t cur_completed = rdna4_atomic_load_u64(&ring->completed_seqno);
        if (cur_completed >= seqno)
            return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                       ? RDNA4_ERR_RESET
                       : RDNA4_OK;

        wb_seq = rdna4_sched_read_wb_fence(ring);
        if (wb_seq >= seqno) {
            if (rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq))
                rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);
            return (__atomic_load_n(&ring->reset_count, __ATOMIC_ACQUIRE) != start_resets)
                       ? RDNA4_ERR_RESET
                       : RDNA4_OK;
        }
        if (wb_seq > cur_completed) {
            if (rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq))
                rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);
            cur_completed = wb_seq;
        }

        uint64_t now = rdna4_time_ns();

        /* Update persistent per-slot hang tracker BEFORE slice timeout check */
        uint64_t cur_rptr = 0ULL;
        uint64_t stall_ns = 0ULL;
        if (ring->lock) {
            rdna4_spinlock_lock(ring->lock);
            cur_rptr = rdna4_sched_update_rptr(ring);
            if (adev->ring_hang_last_ns[slot] == 0ULL ||
                cur_rptr != adev->ring_hang_rptr[slot] ||
                cur_completed != adev->ring_hang_fence[slot]) {
                adev->ring_hang_rptr[slot]    = cur_rptr;
                adev->ring_hang_fence[slot]   = cur_completed;
                adev->ring_hang_last_ns[slot] = now;
            }
            stall_ns = (now >= adev->ring_hang_last_ns[slot])
                           ? (now - adev->ring_hang_last_ns[slot])
                           : 0ULL;
            rdna4_spinlock_unlock(ring->lock);
        }

        if (stall_ns >= wait_hang_ns) {
            RDNA4_ERR("sched: ring '%s' hung waiting for seqno=%llu (completed=%llu, wptr=%llu, rptr=%llu, 0 progress for %llu ms) — dumping state & resetting\n",
                      ring->name ? ring->name : "ring",
                      (unsigned long long)seqno,
                      (unsigned long long)cur_completed,
                      (unsigned long long)ring->wptr,
                      (unsigned long long)cur_rptr,
                      (unsigned long long)(stall_ns / 1000000ULL));
            rdna4_sched_dump_ring_diag(adev, ring, "wait-hang");
            sched_reset_or_quarantine(adev, ip_type, inst);
            return RDNA4_ERR_RESET;
        }

        if (now >= deadline_ns)
            return RDNA4_ERR_TIMEOUT;

        uint64_t rem_ns = deadline_ns - now;
        uint64_t rem_ms = (rem_ns > UINT64_MAX - 999999ULL)
                              ? (rem_ns / 1000000ULL)
                              : ((rem_ns + 999999ULL) / 1000000ULL);
        /* IH 7.0 MSI-X wakes ring->fence_event immediately; 50 ms safety cap avoids 1 kHz wakeups */
        uint64_t slice_ms = RDNA4_MIN(rem_ms, 50ULL);

        if (ring->fence_event)
            (void)rdna4_event_wait_timeout(ring->fence_event, slice_ms);
        else
            rdna4_udelay(100u);
    }
}

/* =========================================================================
 * Fence Signal (Called from IH 7.0 IRQ Handler)
 * ========================================================================= */

extern "C" void rdna4_sched_signal_fence(struct rdna4_device *adev,
                                         enum rdna4_ip_type ip_type,
                                         uint32_t inst,
                                         uint64_t seqno)
{
    (void)seqno;

    struct rdna4_ring *ring = rdna4_sched_get_ring(adev, ip_type, inst);
    int slot = rdna4_sched_ring_slot(ip_type, inst);
    if (!ring)
        return;

    /*
     * Advance completed_seqno strictly from the hardware 64-bit writeback fence
     * (never from IH IV src_data, which carries interrupt context / doorbell info).
     */
    uint64_t wb_seq = rdna4_sched_read_wb_fence(ring);
    bool advanced = false;

    if (ring->lock)
        rdna4_spinlock_lock(ring->lock);

    if (rdna4_atomic_max_u64(&ring->completed_seqno, wb_seq)) {
        advanced = true;
        __atomic_add_fetch(&adev->stats.total_fences_signaled, 1ULL, __ATOMIC_RELAXED);
    }

    (void)rdna4_sched_update_rptr(ring);
    rdna4_sched_mirror_ring_stats(adev, ring);

    if (ring->lock)
        rdna4_spinlock_unlock(ring->lock);

    if (advanced)
        rdna4_sched_note_completion_busy(adev, ring, ip_type, slot, wb_seq);

    if (ring->fence_event)
        rdna4_event_signal_all(ring->fence_event);
}

/* =========================================================================
 * Per-Queue Soft Reset via MES 12.0 (or MMIO in non-MES mode)
 * ========================================================================= */

static void rdna4_sched_mmio_reset_ring(struct rdna4_device *adev,
                                        enum rdna4_ip_type ip_type,
                                        uint32_t inst)
{
    if (ip_type == RDNA4_HW_IP_GFX) {
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_WPTR, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_WPTR_HI, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_RPTR, 0u);
    } else if (ip_type == RDNA4_HW_IP_COMPUTE) {
        uint32_t grbm = 0u;
        grbm = RDNA4_REG_SET_FIELD(grbm, GRBM_GFX_CNTL, MEID, 1u);
        grbm = RDNA4_REG_SET_FIELD(grbm, GRBM_GFX_CNTL, PIPEID, inst & 1u);
        grbm = RDNA4_REG_SET_FIELD(grbm, GRBM_GFX_CNTL, QUEUEID, inst >> 1);
        grbm = RDNA4_REG_SET_FIELD(grbm, GRBM_GFX_CNTL, VMID, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL, grbm);
        (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL);

        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_ACTIVE, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_RPTR, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_LO, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_HI, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_ACTIVE, 1u);

        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL, 0u);
        (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL);
    } else if (ip_type == RDNA4_HW_IP_DMA) {
        uint32_t delta = (inst == 1u) ? 0x600u : 0u;
        uint32_t rb_cntl_reg = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_RB_CNTL + delta);
        uint32_t minor_reg   = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_MINOR_PTR_UPDATE + delta);
        uint32_t rptr_lo_reg = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_RB_RPTR + delta);
        uint32_t rptr_hi_reg = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_RB_RPTR_HI + delta);
        uint32_t wptr_lo_reg = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_RB_WPTR + delta);
        uint32_t wptr_hi_reg = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, 0u,
                                              regSDMA0_QUEUE0_RB_WPTR_HI + delta);

        uint32_t rb_cntl = rdna4_rreg32(adev, rb_cntl_reg);
        uint32_t rb_off  = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_ENABLE, 0u);
        rdna4_wreg32(adev, rb_cntl_reg, rb_off);
        rdna4_wreg32(adev, minor_reg, 1u);
        rdna4_wreg32(adev, rptr_lo_reg, 0u);
        rdna4_wreg32(adev, rptr_hi_reg, 0u);
        rdna4_wreg32(adev, wptr_lo_reg, 0u);
        rdna4_wreg32(adev, wptr_hi_reg, 0u);
        rdna4_wreg32(adev, minor_reg, 0u);
        rdna4_wreg32(adev, rb_cntl_reg, rb_cntl);
    }
}

extern "C" int rdna4_sched_reset_ring(struct rdna4_device *adev,
                                      enum rdna4_ip_type ip_type,
                                      uint32_t inst)
{
    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    struct rdna4_ring *ring = rdna4_sched_get_ring(adev, ip_type, inst);
    int slot = rdna4_sched_ring_slot(ip_type, inst);
    if (!ring || slot < 0)
        return RDNA4_ERR_INVAL;

    /* Serialize concurrent resets on this ring with per-ring mutex */
    if (adev->ring_reset_lock[slot])
        rdna4_mutex_lock(adev->ring_reset_lock[slot]);

    /* 1. Mark ring resetting & not-ready under ring->lock to block new submits */
    uint64_t snap_wptr = 0ULL;
    uint64_t snap_rptr = 0ULL;
    if (ring->lock)
        rdna4_spinlock_lock(ring->lock);

    adev->ring_resetting[slot] = true;
    ring->ready = false;
    snap_wptr = ring->wptr;
    snap_rptr = ring->last_rptr;

    if (ring->lock)
        rdna4_spinlock_unlock(ring->lock);

    RDNA4_WARN("sched: resetting ring '%s' (ip=%u inst=%u wptr=%llu rptr=%llu)\n",
               ring->name ? ring->name : "ring",
               (unsigned)ip_type, inst,
               (unsigned long long)snap_wptr,
               (unsigned long long)snap_rptr);

    /*
     * 2. Reset BEFORE unmapping when MES is active (MES requires the queue to
     *    still be mapped when RESET is issued), or reset MMIO pointers in non-MES mode.
     *    Bare-metal kernel SDMA QUEUE0 is managed directly via MMIO, not MES.
     */
    const bool use_mes = adev->mes.initialized && (ip_type != RDNA4_HW_IP_DMA);
    if (use_mes) {
        (void)rdna4_mes12_reset_queue(adev, ring);
        (void)rdna4_mes12_remove_queue(adev, ring);
    } else {
        rdna4_sched_mmio_reset_ring(adev, ip_type, inst);
    }

    /* 3. Reset ring pointers, clear ring with NOPs, reset MQD rptr/wptr */
    if (ring->lock)
        rdna4_spinlock_lock(ring->lock);

    ring->wptr = 0ULL;
    ring->last_rptr = 0ULL;

    if (ring->ring_buf.cpu_addr) {
        uint32_t *dw = (uint32_t *)ring->ring_buf.cpu_addr;
        for (uint32_t i = 0; i < ring->ring_size_dw; i++)
            dw[i] = ring->nop_dword;
        rdna4_dma_sync_for_device(&ring->ring_buf);
    }

    /* Bump reset_count BEFORE advancing WB/completed_seqno so concurrent waiters return RDNA4_ERR_RESET */
    __atomic_add_fetch(&ring->reset_count, 1u, __ATOMIC_RELEASE);

    if (ring->wb_buf.cpu_addr) {
        uint8_t *wb = (uint8_t *)ring->wb_buf.cpu_addr;
        *(volatile uint64_t *)(wb + RDNA4_WB_RPTR_OFFSET) = 0ULL;
        *(volatile uint64_t *)(wb + RDNA4_WB_WPTR_OFFSET) = 0ULL;
        /* Advance writeback & completed_seqno so blocked waiters unblock cleanly */
        *(volatile uint64_t *)(wb + RDNA4_WB_FENCE_OFFSET) = ring->last_seqno;
        (void)rdna4_atomic_max_u64(&ring->completed_seqno, ring->last_seqno);
        rdna4_dma_sync_for_device(&ring->wb_buf);
    }

    if (ring->mqd_buf.cpu_addr) {
        if (ip_type == RDNA4_HW_IP_GFX) {
            struct v12_gfx_mqd *mqd = (struct v12_gfx_mqd *)ring->mqd_buf.cpu_addr;
            mqd->cp_gfx_hqd_rptr = 0u;
            mqd->cp_gfx_hqd_csmd_rptr = 0u;
            mqd->cp_gfx_hqd_wptr = 0u;
            mqd->cp_gfx_hqd_wptr_hi = 0u;
            mqd->cp_gfx_hqd_active = 1u;
        } else if (ip_type == RDNA4_HW_IP_COMPUTE) {
            struct v12_compute_mqd *mqd = (struct v12_compute_mqd *)ring->mqd_buf.cpu_addr;
            mqd->cp_hqd_pq_rptr = 0u;
            mqd->cp_hqd_pq_wptr_lo = 0u;
            mqd->cp_hqd_pq_wptr_hi = 0u;
            mqd->cp_hqd_dequeue_request = 0u;
            mqd->cp_hqd_eop_rptr = 0u;
            mqd->cp_hqd_eop_wptr = 0u;
            mqd->cp_hqd_active = 0u;
        } else if (ip_type == RDNA4_HW_IP_DMA) {
            struct v12_sdma_mqd *mqd = (struct v12_sdma_mqd *)ring->mqd_buf.cpu_addr;
            mqd->sdmax_rlcx_rb_rptr = 0u;
            mqd->sdmax_rlcx_rb_rptr_hi = 0u;
            mqd->sdmax_rlcx_rb_wptr = 0u;
            mqd->sdmax_rlcx_rb_wptr_hi = 0u;
        }
        rdna4_dma_sync_for_device(&ring->mqd_buf);
    }

    adev->ring_vmid_cache[slot] = 0u;
    adev->ring_pd_cache[slot]   = 0ULL;
    adev->ring_hang_rptr[slot]      = 0ULL;
    adev->ring_hang_fence[slot]     = ring->last_seqno;
    adev->ring_hang_last_ns[slot]   = rdna4_time_ns();
    __atomic_store_n(&adev->ring_busy_start_ns[slot], 0ULL, __ATOMIC_RELEASE);
    __atomic_add_fetch(&adev->stats.queue_resets, 1ULL, __ATOMIC_RELAXED);
    rdna4_sched_mirror_ring_stats(adev, ring);

    if (ring->lock)
        rdna4_spinlock_unlock(ring->lock);

    /* 4. Re-register queue with MES 12.0 (or mark ready in non-MES / bare-metal SDMA mode) */
    int rc = RDNA4_OK;
    if (use_mes) {
        rc = rdna4_mes12_add_queue(adev, ring, 0u);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("sched: failed to re-add ring '%s' after reset (%d)\n",
                      ring->name ? ring->name : "ring", rc);
        }
    }

    if (ring->lock)
        rdna4_spinlock_lock(ring->lock);

    adev->ring_resetting[slot] = false;
    if (!use_mes)
        ring->ready = true;
    else if (rc != RDNA4_OK)
        ring->ready = false;

    if (ring->lock)
        rdna4_spinlock_unlock(ring->lock);

    if (ring->fence_event)
        rdna4_event_signal_all(ring->fence_event);

    if (adev->ring_reset_lock[slot])
        rdna4_mutex_unlock(adev->ring_reset_lock[slot]);

    return rc;
}
