/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * SDMA 7.0.0 (Navi 44 / GFX1200 / RDNA 4) dual-engine asynchronous DMA driver.
 * Implements 2 independent 32 KiB SDMA rings with v12_sdma_mqd descriptors,
 * MTYPE_UC writeback pages, MES 12.0 mapping + BAR2 doorbells, and high-speed
 * linear buffer copy / constant fill / HDP flush / 64-bit fence / trap packets.
 *
 * Register and packet layouts derived from upstream Linux amdgpu
 * drivers/gpu/drm/amd/amdgpu/sdma_v7_0.c (MIT License, Copyright AMD).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/sdma_7_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/mes_v12_api.h"

/* SDMA ring & buffer sizes */
#define RDNA4_SDMA_RING_SIZE_BYTES      (32u * 1024u)   /* 32 KiB = 8,192 dwords */
#define RDNA4_SDMA_RING_SIZE_DW         (RDNA4_SDMA_RING_SIZE_BYTES / 4u)
#define RDNA4_SDMA_MQD_SIZE_BYTES       4096u
#define RDNA4_SDMA_WB_SIZE_BYTES        4096u

/* Split copies/fills > 64 MiB into back-to-back packets (SDMA v7 supports up to 1 GiB / 30-bit count) */
#define RDNA4_SDMA_CHUNK_MAX_BYTES      SDMA_V7_COPY_MAX_BYTES

/* Shared writeback page layout (64-byte cacheline aligned, MTYPE_UC) */
#define RDNA4_WB_RPTR_OFFSET            0x000u  /* 64-bit byte rptr from SDMA HW */
#define RDNA4_WB_WPTR_OFFSET            0x040u  /* 64-bit byte wptr poll slot */
#define RDNA4_WB_FENCE_OFFSET           0x080u  /* 64-bit fence seqno writeback */
#define RDNA4_WB_TEST_OFFSET            0x100u  /* 32-bit ring self-test scratch */

/* SDMA v7 packet field helpers */
#define RDNA4_SDMA_COPY_CPV             (1u << 19)
#define RDNA4_SDMA_FILL_COMPRESS        (1u << 16)
#define RDNA4_SDMA_FILL_SIZE_DW         (2u << 30) /* 32-bit dword fill */
#define RDNA4_SDMA_FILL_SIZE_BYTE       (0u << 30) /* 8-bit byte fill */
#define RDNA4_SDMA_FENCE_MTYPE_UC       (3u << 16) /* Uncached writeback */
#define RDNA4_SDMA_POLL_RETRY(r)        (((uint32_t)(r) & 0xFFFu) << 16)
#define RDNA4_SDMA_POLL_INTERVAL(i)     ((uint32_t)(i) & 0xFFFFu)

/* Standard GART PTE flag sets for GFX12 (upstream gmc_v12_0.c unconditionally sets EXECUTABLE) */
#define RDNA4_GART_PTE_RW_NC \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | \
     AMDGPU_PTE_MTYPE_NC | AMDGPU_PTE_IS_PTE)

#define RDNA4_GART_PTE_RW_UC \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | \
     AMDGPU_PTE_MTYPE_UC | AMDGPU_PTE_IS_PTE)

static inline uint32_t rdna4_sdma_ilog2(uint32_t v)
{
    uint32_t r = 0;
    while (v > 1u) {
        v >>= 1;
        r++;
    }
    return r;
}

static inline uint32_t rdna4_sdma_reg(struct rdna4_device *adev,
                                      uint32_t inst,
                                      uint32_t reg_sdma0,
                                      uint32_t base_idx)
{
    /* SDMA0 and SDMA1 live inside GC 12.0.0 space separated by 0x600 (seg 0) or 0x20 (seg 1) */
    uint32_t delta = 0u;
    if (inst == 1u)
        delta = (base_idx == 0u) ? 0x600u : 0x20u;
    return rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0, base_idx, reg_sdma0 + delta);
}

static inline void rdna4_sdma_write_dw(struct rdna4_ring *ring, uint32_t val)
{
    uint32_t *dw = (uint32_t *)ring->ring_buf.cpu_addr;
    dw[(uint32_t)ring->wptr & ring->buf_mask] = val;
    ring->wptr++;
}

static inline uint64_t rdna4_sdma_atomic_load_u64(const uint64_t *p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void rdna4_sdma_atomic_max_u64(uint64_t *p, uint64_t val)
{
    uint64_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
    while (val > cur) {
        if (__atomic_compare_exchange_n(p, &cur, val, false,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return;
    }
}

static inline uint64_t rdna4_sdma_update_rptr(struct rdna4_ring *ring)
{
    rdna4_dma_sync_for_cpu(&ring->wb_buf);
    rdna4_rmb();

    const volatile uint64_t *fence_ptr =
        (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                    RDNA4_WB_FENCE_OFFSET);
    uint64_t wb_seq = *fence_ptr;
    uint64_t last_seq = rdna4_sdma_atomic_load_u64(&ring->last_seqno);
    if (wb_seq <= last_seq)
        rdna4_sdma_atomic_max_u64(&ring->completed_seqno, wb_seq);
    uint64_t completed = rdna4_sdma_atomic_load_u64(&ring->completed_seqno);
    if (last_seq > 0ULL && completed >= last_seq) {
        ring->last_rptr = ring->wptr;
        return ring->last_rptr;
    }

    const volatile uint64_t *rptr_ptr =
        (const volatile uint64_t *)((const uint8_t *)ring->wb_buf.cpu_addr +
                                    RDNA4_WB_RPTR_OFFSET);
    /* SDMA v7 hardware writes monotonic 64-bit byte offset; convert to dwords */
    uint64_t hw_rptr_dw = (*rptr_ptr) >> 2;
    uint64_t pending = (ring->wptr > ring->last_rptr) ? (ring->wptr - ring->last_rptr) : 0ULL;
    if (hw_rptr_dw >= ring->last_rptr && hw_rptr_dw <= ring->wptr) {
        ring->last_rptr = hw_rptr_dw;
    } else if (pending > 0ULL) {
        uint32_t delta = (uint32_t)(hw_rptr_dw - ring->last_rptr) & ring->buf_mask;
        if ((uint64_t)delta <= pending)
            ring->last_rptr += (uint64_t)delta;
    }
    return ring->last_rptr;
}

static int rdna4_sdma_wait_space_locked(struct rdna4_device *adev,
                                        struct rdna4_ring *ring,
                                        uint32_t needed_dw)
{
    uint64_t hang_timeout_ns =
        (uint64_t)(adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u) *
        1000000ULL;
    uint64_t prev_rptr = rdna4_sdma_update_rptr(ring);
    uint64_t last_progress_ns = rdna4_time_ns();

    for (;;) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;
        if (!ring->ready)
            return RDNA4_ERR_RESET;

        uint64_t cur_rptr = rdna4_sdma_update_rptr(ring);
        uint64_t used_dw = (ring->wptr >= cur_rptr) ? (ring->wptr - cur_rptr) : 0ULL;

        if (used_dw + (uint64_t)needed_dw + 64ULL <= (uint64_t)ring->ring_size_dw)
            return RDNA4_OK;

        uint64_t now = rdna4_time_ns();
        if (cur_rptr != prev_rptr) {
            prev_rptr = cur_rptr;
            last_progress_ns = now;
        } else if ((now - last_progress_ns) >= hang_timeout_ns) {
            RDNA4_ERR("sdma7[%u]: ring full with zero rptr progress for %u ms\n",
                      ring->instance,
                      adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u);
            return RDNA4_ERR_TIMEOUT;
        }

        rdna4_spinlock_unlock(ring->lock);
        if (ring->fence_event)
            (void)rdna4_event_wait_timeout(ring->fence_event, 1u);
        else
            rdna4_udelay(50u);
        rdna4_spinlock_lock(ring->lock);
    }
}

/* =========================================================================
 * High-Speed SDMA 7.0.0 Packet Emitters
 * ========================================================================= */

static void rdna4_sdma7_emit_hdp_flush(struct rdna4_device *adev,
                                       struct rdna4_ring *ring)
{
    uint32_t done_off = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_DONE);
    uint32_t req_off  = rdna4_reg_addr(adev, RDNA4_NBIF_HWIP, 0,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ_BASE_IDX,
                                       regBIF_BX_PF0_GPU_HDP_FLUSH_REQ);
    uint32_t ref_mask = BIF_BX_PF0_GPU_HDP_FLUSH_REQ__SDMA0_MASK << ring->instance;

    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_POLL_REGMEM,
                                        SDMA_SUBOP_POLL_REGMEM_HDP_FLUSH) |
                        SDMA_PKT_POLL_REGMEM_HDP_FLUSH |
                        SDMA_PKT_POLL_REGMEM_FUNC(3u)); /* == */
    rdna4_sdma_write_dw(ring, done_off << 2);
    rdna4_sdma_write_dw(ring, req_off << 2);
    rdna4_sdma_write_dw(ring, ref_mask); /* reference */
    rdna4_sdma_write_dw(ring, ref_mask); /* mask */
    rdna4_sdma_write_dw(ring,
                        RDNA4_SDMA_POLL_RETRY(0xFFFu) |
                        RDNA4_SDMA_POLL_INTERVAL(10u));
}

static void rdna4_sdma7_emit_copy_linear_pkt(struct rdna4_ring *ring,
                                             uint64_t src_gpu_addr,
                                             uint64_t dst_gpu_addr,
                                             uint32_t byte_count)
{
    /*
     * 8-dword SDMA v7 linear copy packet (SDMA_OP_COPY / SDMA_SUBOP_COPY_LINEAR).
     * Per upstream sdma_v7_0.c:1756-1775 & .copy_num_dw = 8 (line 1802):
     * CPV=1 (bit 19) requires an 8th metadata/DCC dword (0 for uncompressed linear).
     * (In the host simulator, the trailing 0x00000000 dword is a 1-dw SDMA_OP_NOP.)
     */
    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_COPY, SDMA_SUBOP_COPY_LINEAR) |
                        RDNA4_SDMA_COPY_CPV);
    rdna4_sdma_write_dw(ring, byte_count - 1u);
    rdna4_sdma_write_dw(ring, 0u); /* endian swap = none */
    rdna4_sdma_write_dw(ring, (uint32_t)(src_gpu_addr & 0xFFFFFFFFULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(src_gpu_addr >> 32));
    rdna4_sdma_write_dw(ring, (uint32_t)(dst_gpu_addr & 0xFFFFFFFFULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(dst_gpu_addr >> 32));
    rdna4_sdma_write_dw(ring, 0u); /* DCC / compression metadata (uncompressed) */
}

static void rdna4_sdma7_emit_const_fill_pkt(struct rdna4_ring *ring,
                                            uint64_t dst_gpu_addr,
                                            uint32_t byte_count,
                                            uint32_t fill_value)
{
    /*
     * 5-dword SDMA v7 constant fill packet (SDMA_OP_CONST_FILL).
     * Matches upstream sdma_v7_0_emit_fill_buffer() (sdma_v7_0.c:1792-1798):
     * COMPRESS=1, FILLSIZE=0, byte_count - 1.
     */
    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_CONST_FILL, 0u) |
                        RDNA4_SDMA_FILL_COMPRESS);
    rdna4_sdma_write_dw(ring, (uint32_t)(dst_gpu_addr & 0xFFFFFFFFULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(dst_gpu_addr >> 32));
    rdna4_sdma_write_dw(ring, fill_value);
    rdna4_sdma_write_dw(ring, byte_count - 1u);
}

static void rdna4_sdma7_emit_fence64(struct rdna4_ring *ring,
                                     uint64_t fence_gpu_addr,
                                     uint64_t seqno)
{
    /* Low 32 bits (MTYPE_UC) */
    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_FENCE, 0u) |
                        RDNA4_SDMA_FENCE_MTYPE_UC);
    rdna4_sdma_write_dw(ring, (uint32_t)(fence_gpu_addr & 0xFFFFFFFCULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(fence_gpu_addr >> 32));
    rdna4_sdma_write_dw(ring, (uint32_t)(seqno & 0xFFFFFFFFULL));

    /* High 32 bits (MTYPE_UC) */
    uint64_t hi_addr = fence_gpu_addr + 4ULL;
    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_FENCE, 0u) |
                        RDNA4_SDMA_FENCE_MTYPE_UC);
    rdna4_sdma_write_dw(ring, (uint32_t)(hi_addr & 0xFFFFFFFCULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(hi_addr >> 32));
    rdna4_sdma_write_dw(ring, (uint32_t)(seqno >> 32));
}

static void rdna4_sdma7_emit_trap(struct rdna4_ring *ring, uint32_t int_ctx)
{
    /* Triggers IH 7.0 SRCID_SDMA_TRAP interrupt */
    rdna4_sdma_write_dw(ring, SDMA_PKT_HEADER(SDMA_OP_TRAP, 0u));
    rdna4_sdma_write_dw(ring, int_ctx);
}

static void rdna4_sdma7_commit_locked(struct rdna4_device *adev,
                                      struct rdna4_ring *ring)
{
    /* Align ring write pointer to 16-dword boundary (align_mask = 0xF) using SDMA_OP_NOP */
    while ((ring->wptr & (uint64_t)ring->align_mask) != 0ULL)
        rdna4_sdma_write_dw(ring, ring->nop_dword);

    rdna4_dma_sync_for_device(&ring->ring_buf);

    /* SDMA hardware expects 64-bit BYTE offset in wptr poll slot & BAR2 doorbell */
    uint64_t wptr_bytes = ring->wptr << 2;
    volatile uint64_t *wptr_ptr =
        (volatile uint64_t *)((uint8_t *)ring->wb_buf.cpu_addr +
                              RDNA4_WB_WPTR_OFFSET);
    *wptr_ptr = wptr_bytes;
    rdna4_dma_sync_for_device(&ring->wb_buf);

    rdna4_ring_doorbell64(adev, ring->doorbell_index, wptr_bytes);

    ring->submit_count++;
    __atomic_add_fetch(&adev->stats.sdma_submits, 1ULL, __ATOMIC_RELAXED);
    __atomic_add_fetch(&adev->stats.total_submits, 1ULL, __ATOMIC_RELAXED);
    if (ring->instance == 0u) {
        adev->stats.sdma0_wptr = ring->wptr;
        adev->stats.sdma0_rptr = ring->last_rptr;
    }
}

/* =========================================================================
 * SDMA 7.0.0 Engine Initialization & Teardown
 * ========================================================================= */

static void rdna4_sdma7_stop_instance(struct rdna4_device *adev, uint32_t inst)
{
    if (adev->device_lost)
        return;

    uint32_t rb_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_CNTL, 0u);
    uint32_t rb_cntl = rdna4_rreg32(adev, rb_addr);
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_ENABLE, 0u);
    rdna4_wreg32(adev, rb_addr, rb_cntl);

    uint32_t ib_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_IB_CNTL, 0u);
    uint32_t ib_cntl = rdna4_rreg32(adev, ib_addr);
    ib_cntl = RDNA4_REG_SET_FIELD(ib_cntl, SDMA0_QUEUE0_IB_CNTL, IB_ENABLE, 0u);
    rdna4_wreg32(adev, ib_addr, ib_cntl);

    uint32_t mcu_addr = rdna4_sdma_reg(adev, inst, regSDMA0_MCU_CNTL,
                                       regSDMA0_MCU_CNTL_BASE_IDX);
    uint32_t mcu = rdna4_rreg32(adev, mcu_addr);
    mcu = RDNA4_REG_SET_FIELD(mcu, SDMA0_MCU_CNTL, HALT, 1u);
    rdna4_wreg32(adev, mcu_addr, mcu);
}

static void rdna4_sdma7_free_ring(struct rdna4_device *adev,
                                  struct rdna4_ring *ring)
{
    if (!ring)
        return;

    ring->ready = false;

    if (ring->wb_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &ring->wb_buf);
        rdna4_dma_free_guarded(adev, &ring->wb_buf);
    }
    if (ring->mqd_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &ring->mqd_buf);
        rdna4_dma_free_guarded(adev, &ring->mqd_buf);
    }
    if (ring->ring_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &ring->ring_buf);
        rdna4_dma_free_guarded(adev, &ring->ring_buf);
    }
    if (ring->fence_event) {
        rdna4_event_destroy(ring->fence_event);
        ring->fence_event = NULL;
    }
    if (ring->lock) {
        rdna4_spinlock_destroy(ring->lock);
        ring->lock = NULL;
    }
}

/* Populate v12_sdma_mqd directly in DMA memory (zero stack allocation!) */
static void rdna4_sdma7_init_mqd(struct rdna4_device *adev,
                                 struct rdna4_ring *ring,
                                 uint32_t inst)
{
    struct v12_sdma_mqd *mqd = (struct v12_sdma_mqd *)ring->mqd_buf.cpu_addr;
    memset(mqd, 0, sizeof(*mqd));

    uint64_t rb_base   = ring->ring_buf.gpu_addr >> 8;
    uint64_t rptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_RPTR_OFFSET;
    uint64_t wptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;
    uint64_t mqd_gpu   = ring->mqd_buf.gpu_addr;

    uint32_t rb_cntl = 0u;
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_ENABLE, 1u);
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_SIZE,
                                  rdna4_sdma_ilog2(ring->ring_size_dw));
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                  RPTR_WRITEBACK_ENABLE, 1u);
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                  RPTR_WRITEBACK_TIMER, 4u);
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                  MCU_WPTR_POLL_ENABLE, 1u);
    rb_cntl = RDNA4_REG_SET_FIELD(rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_PRIV, 1u);
    mqd->sdmax_rlcx_rb_cntl = rb_cntl;

    mqd->sdmax_rlcx_rb_base    = (uint32_t)(rb_base & 0xFFFFFFFFULL);
    mqd->sdmax_rlcx_rb_base_hi = (uint32_t)(rb_base >> 32);

    mqd->sdmax_rlcx_rb_rptr_addr_lo = (uint32_t)(rptr_gpu & 0xFFFFFFFCULL);
    mqd->sdmax_rlcx_rb_rptr_addr_hi = (uint32_t)(rptr_gpu >> 32);

    mqd->sdmax_rlcx_rb_wptr_poll_addr_lo = (uint32_t)(wptr_gpu & 0xFFFFFFFCULL);
    mqd->sdmax_rlcx_rb_wptr_poll_addr_hi = (uint32_t)(wptr_gpu >> 32);

    uint32_t ib_cntl = 0u;
    ib_cntl = RDNA4_REG_SET_FIELD(ib_cntl, SDMA0_QUEUE0_IB_CNTL, IB_ENABLE, 1u);
    ib_cntl = RDNA4_REG_SET_FIELD(ib_cntl, SDMA0_QUEUE0_IB_CNTL,
                                  SWITCH_INSIDE_IB, 1u);
    mqd->sdmax_rlcx_ib_cntl = ib_cntl;

    /* Hardware doorbell offset is DWORD index = qword_index << 1 */
    mqd->sdmax_rlcx_doorbell_offset = RDNA4_REG_SET_FIELD(
        0u, SDMA0_QUEUE0_DOORBELL_OFFSET, OFFSET, (ring->doorbell_index << 1));
    mqd->sdmax_rlcx_doorbell = RDNA4_REG_SET_FIELD(
        0u, SDMA0_QUEUE0_DOORBELL, ENABLE, 1u);
    mqd->sdmax_rlcx_doorbell_log = 0u;

    mqd->sdmax_rlcx_rb_aql_cntl = 0x4000u;
    mqd->sdmax_rlcx_dummy_reg   = 0x000Fu;

    mqd->sdmax_rlcx_mqd_base_addr_lo = (uint32_t)(mqd_gpu & 0xFFFFFFFFULL);
    mqd->sdmax_rlcx_mqd_base_addr_hi = (uint32_t)(mqd_gpu >> 32);

    mqd->sdmax_rlcx_mcu_dbg0 = 0u;
    mqd->sdmax_rlcx_mcu_dbg1 = 0u;

    mqd->sdma_engine_id = inst;
    mqd->sdma_queue_id  = 0u;

    rdna4_dma_sync_for_device(&ring->mqd_buf);

    /*
     * Program SDMA instance MMIO registers strictly matching
     * sdma_v7_0_gfx_resume_instance() (sdma_v7_0.c:485-597):
     * configure RB/RPTR/WPTR/DOORBELL/UTCL1 BEFORE unhalting MCU and enabling RB!
     */
    uint32_t cntl_addr = rdna4_sdma_reg(adev, inst, regSDMA0_CNTL,
                                        regSDMA0_CNTL_BASE_IDX);
    uint32_t cntl = rdna4_rreg32(adev, cntl_addr);
    cntl = RDNA4_REG_SET_FIELD(cntl, SDMA0_CNTL, TRAP_ENABLE, 1u);
    cntl = RDNA4_REG_SET_FIELD(cntl, SDMA0_CNTL, CTXEMPTY_INT_ENABLE, 0u);
    rdna4_wreg32(adev, cntl_addr, cntl);

    /* 1. Read-modify-write RB_CNTL preserving HW defaults; disable RB during setup */
    uint32_t rb_cntl_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_CNTL, 0u);
    uint32_t hw_rb_cntl = rdna4_rreg32(adev, rb_cntl_addr);
    if (hw_rb_cntl == 0xFFFFFFFFu)
        hw_rb_cntl = 0u;
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_SIZE,
                                     rdna4_sdma_ilog2(ring->ring_size_dw));
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_PRIV, 1u);
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_ENABLE, 0u);
    rdna4_wreg32(adev, rb_cntl_addr, hw_rb_cntl);

    /* 2. Zero hardware read/write pointers */
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_RPTR, 0u), 0u);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_RPTR_HI, 0u), 0u);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR, 0u), 0u);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR_HI, 0u), 0u);

    /* 3. Program WPTR poll, RPTR writeback, and ring base addresses */
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_LO, 0u),
                 mqd->sdmax_rlcx_rb_wptr_poll_addr_lo);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_HI, 0u),
                 mqd->sdmax_rlcx_rb_wptr_poll_addr_hi);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_RPTR_ADDR_HI, 0u),
                 mqd->sdmax_rlcx_rb_rptr_addr_hi);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_RPTR_ADDR_LO, 0u),
                 mqd->sdmax_rlcx_rb_rptr_addr_lo);

    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                     RPTR_WRITEBACK_ENABLE, 1u);
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                     WPTR_POLL_ENABLE, 0u);
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL,
                                     MCU_WPTR_POLL_ENABLE, 1u);

    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_BASE, 0u),
                 mqd->sdmax_rlcx_rb_base);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_BASE_HI, 0u),
                 mqd->sdmax_rlcx_rb_base_hi);

    /* 4. Re-zero WPTR & program doorbell (RMW) under MINOR_PTR_UPDATE guard */
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_MINOR_PTR_UPDATE, 0u), 1u);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR, 0u), 0u);
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_RB_WPTR_HI, 0u), 0u);
    {
        uint32_t db_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_DOORBELL, 0u);
        uint32_t db_off_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_DOORBELL_OFFSET, 0u);
        uint32_t hw_db = rdna4_rreg32(adev, db_addr);
        uint32_t hw_db_off = rdna4_rreg32(adev, db_off_addr);
        if (hw_db == 0xFFFFFFFFu) hw_db = 0u;
        if (hw_db_off == 0xFFFFFFFFu) hw_db_off = 0u;
        hw_db = RDNA4_REG_SET_FIELD(hw_db, SDMA0_QUEUE0_DOORBELL, ENABLE, 1u);
        hw_db_off = RDNA4_REG_SET_FIELD(hw_db_off, SDMA0_QUEUE0_DOORBELL_OFFSET,
                                        OFFSET, (ring->doorbell_index << 1));
        rdna4_wreg32(adev, db_addr, hw_db);
        rdna4_wreg32(adev, db_off_addr, hw_db_off);
    }
    rdna4_wreg32(adev, rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_MINOR_PTR_UPDATE, 0u), 0u);

    /* 4b. Configure SDMA hang watchdog (100 ms per unit; matches sdma_v7_0.c:558-563) */
    {
        uint32_t wd_addr = rdna4_sdma_reg(adev, inst, regSDMA0_WATCHDOG_CNTL,
                                          regSDMA0_WATCHDOG_CNTL_BASE_IDX);
        uint32_t wd = rdna4_rreg32(adev, wd_addr);
        wd = RDNA4_REG_SET_FIELD(wd, SDMA0_WATCHDOG_CNTL, QUEUE_HANG_COUNT, 100u);
        rdna4_wreg32(adev, wd_addr, wd);
    }

    /* 5. Program UTCL1_CNTL (RESP_MODE=3, REDO_DELAY=9) and UTCL1_PAGE L2 cache policy */
    {
        uint32_t utcl1_cntl_addr = rdna4_sdma_reg(adev, inst, regSDMA0_UTCL1_CNTL,
                                                  regSDMA0_UTCL1_CNTL_BASE_IDX);
        uint32_t utcl1 = rdna4_rreg32(adev, utcl1_cntl_addr);
        utcl1 = RDNA4_REG_SET_FIELD(utcl1, SDMA0_UTCL1_CNTL, RESP_MODE, 3u);
        utcl1 = RDNA4_REG_SET_FIELD(utcl1, SDMA0_UTCL1_CNTL, REDO_DELAY, 9u);
        rdna4_wreg32(adev, utcl1_cntl_addr, utcl1);

        uint32_t utcl1_page_addr = rdna4_sdma_reg(adev, inst, regSDMA0_UTCL1_PAGE,
                                                  regSDMA0_UTCL1_PAGE_BASE_IDX);
        uint32_t page = rdna4_rreg32(adev, utcl1_page_addr);
        page &= 0xFF0FFFu;
        /* CACHE_READ_POLICY_L2__NOA (2) << 12 | CACHE_WRITE_POLICY_L2__BYPASS (3) << 14 */
        page |= ((2u << 12) | (3u << 14));
        rdna4_wreg32(adev, utcl1_page_addr, page);
    }

    /* 6. Unhalt SDMA MCU only after all queue & UTCL1 registers are configured */
    uint32_t mcu_addr = rdna4_sdma_reg(adev, inst, regSDMA0_MCU_CNTL,
                                       regSDMA0_MCU_CNTL_BASE_IDX);
    uint32_t mcu = rdna4_rreg32(adev, mcu_addr);
    mcu = RDNA4_REG_SET_FIELD(mcu, SDMA0_MCU_CNTL, HALT, 0u);
    mcu = RDNA4_REG_SET_FIELD(mcu, SDMA0_MCU_CNTL, RESET, 0u);
    rdna4_wreg32(adev, mcu_addr, mcu);

    /* 7. Enable DMA ring buffer & IB execution (RMW IB_CNTL); mark QUEUE0 ready */
    hw_rb_cntl = RDNA4_REG_SET_FIELD(hw_rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_ENABLE, 1u);
    rdna4_wreg32(adev, rb_cntl_addr, hw_rb_cntl);
    {
        uint32_t ib_addr = rdna4_sdma_reg(adev, inst, regSDMA0_QUEUE0_IB_CNTL, 0u);
        uint32_t hw_ib = rdna4_rreg32(adev, ib_addr);
        if (hw_ib == 0xFFFFFFFFu) hw_ib = 0u;
        hw_ib = RDNA4_REG_SET_FIELD(hw_ib, SDMA0_QUEUE0_IB_CNTL, IB_ENABLE, 1u);
        rdna4_wreg32(adev, ib_addr, hw_ib);
    }
    ring->ready = true;
}

/*
 * Lightweight bare-metal SDMA 7.0.0 ring self-test matching upstream
 * sdma_v7_0_ring_test_ring() (sdma_v7_0.c:919-970): writes 0xDEADBEEF to
 * wb_buf + RDNA4_WB_TEST_OFFSET via SDMA_OP_WRITE / SDMA_SUBOP_WRITE_LINEAR.
 */
static int rdna4_sdma7_ring_test(struct rdna4_device *adev,
                                 struct rdna4_ring *ring)
{
    volatile uint32_t *test_ptr =
        (volatile uint32_t *)((uint8_t *)ring->wb_buf.cpu_addr +
                              RDNA4_WB_TEST_OFFSET);
    uint64_t test_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_TEST_OFFSET;

    *test_ptr = 0xCAFEDEADu;
    rdna4_dma_sync_for_device(&ring->wb_buf);

    rdna4_spinlock_lock(ring->lock);
    rdna4_sdma_write_dw(ring,
                        SDMA_PKT_HEADER(SDMA_OP_WRITE, SDMA_SUBOP_WRITE_LINEAR));
    rdna4_sdma_write_dw(ring, (uint32_t)(test_gpu & 0xFFFFFFFFULL));
    rdna4_sdma_write_dw(ring, (uint32_t)(test_gpu >> 32));
    rdna4_sdma_write_dw(ring, 0u); /* count - 1 = 0 -> 1 dword */
    rdna4_sdma_write_dw(ring, 0xDEADBEEFu);
    rdna4_sdma7_commit_locked(adev, ring);
    rdna4_spinlock_unlock(ring->lock);

    const uint32_t max_us = 100000u; /* 100 ms */
    uint32_t val = 0xCAFEDEADu;
    for (uint32_t elapsed = 0u; elapsed < max_us; elapsed += 10u) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;
        rdna4_dma_sync_for_cpu(&ring->wb_buf);
        rdna4_rmb();
        val = *test_ptr;
        if (val == 0xDEADBEEFu) {
            /* Refresh cached rptr (snap to wptr if HW WB timer hasn't flushed yet) */
            rdna4_spinlock_lock(ring->lock);
            (void)rdna4_sdma_update_rptr(ring);
            if (ring->last_rptr < ring->wptr)
                ring->last_rptr = ring->wptr;
            if (ring->instance == 0u) {
                adev->stats.sdma0_wptr = ring->wptr;
                adev->stats.sdma0_rptr = ring->last_rptr;
            }
            rdna4_spinlock_unlock(ring->lock);
            return RDNA4_OK;
        }
        rdna4_udelay(10u);
    }

    RDNA4_WARN("sdma7[%u]: ring self-test timeout (got=0x%08x, wptr=%llu, rptr=%llu)\n",
               ring->instance, val,
               (unsigned long long)ring->wptr,
               (unsigned long long)rdna4_sdma_update_rptr(ring));
    return RDNA4_ERR_TIMEOUT;
}

extern "C" int rdna4_sdma7_init(struct rdna4_device *adev)
{
    static const char *const sdma_names[RDNA4_NUM_SDMA_RINGS] = {
        "sdma_7.0.0", "sdma_7.0.1"
    };
    static const uint32_t sdma_doorbells[RDNA4_NUM_SDMA_RINGS] = {
        RDNA4_DOORBELL_SDMA_ENGINE0, RDNA4_DOORBELL_SDMA_ENGINE1
    };

    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    uint32_t ucode_rev = rdna4_rreg32(
        adev, rdna4_sdma_reg(adev, 0u, regSDMA0_UCODE_REV,
                             regSDMA0_UCODE_REV_BASE_IDX));
    if (ucode_rev != 0xFFFFFFFFu && ucode_rev != 0u)
        adev->hw_info.sdma_fw_version = ucode_rev;

    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; i++) {
        struct rdna4_ring *ring = &adev->sdma_rings[i];
        memset(ring, 0, sizeof(*ring));

        ring->name           = sdma_names[i];
        ring->ip_type        = RDNA4_HW_IP_DMA;
        ring->instance       = i;
        ring->ring_index     = 0u;
        ring->ring_size_dw   = RDNA4_SDMA_RING_SIZE_DW;
        ring->buf_mask       = RDNA4_SDMA_RING_SIZE_DW - 1u;
        ring->doorbell_index = sdma_doorbells[i];
        ring->nop_dword      = SDMA_OP_NOP;
        ring->align_mask     = 0xFu;

        int rc = rdna4_dma_alloc(&ring->ring_buf, RDNA4_SDMA_RING_SIZE_BYTES,
                                 RDNA4_PAGE_SIZE,
                                 RDNA4_DMA_WRITECOMBINE | RDNA4_DMA_ZERO);
        if (rc == RDNA4_OK)
            rc = rdna4_gmc12_gart_map(adev, &ring->ring_buf, RDNA4_GART_PTE_RW_NC);
        if (rc == RDNA4_OK) {
            rc = rdna4_dma_alloc(&ring->mqd_buf, RDNA4_SDMA_MQD_SIZE_BYTES,
                                 RDNA4_PAGE_SIZE,
                                 RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
        }
        if (rc == RDNA4_OK)
            rc = rdna4_gmc12_gart_map(adev, &ring->mqd_buf, RDNA4_GART_PTE_RW_UC);
        if (rc == RDNA4_OK) {
            rc = rdna4_dma_alloc(&ring->wb_buf, RDNA4_SDMA_WB_SIZE_BYTES,
                                 RDNA4_PAGE_SIZE,
                                 RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
        }
        if (rc == RDNA4_OK)
            rc = rdna4_gmc12_gart_map(adev, &ring->wb_buf, RDNA4_GART_PTE_RW_UC);

        if (rc == RDNA4_OK) {
            ring->lock = rdna4_spinlock_create();
            ring->fence_event = rdna4_event_create();
            if (!ring->lock || !ring->fence_event)
                rc = RDNA4_ERR_NOMEM;
        }

        if (rc != RDNA4_OK) {
            RDNA4_ERR("sdma7: failed to allocate SDMA engine %u (%d)\n", i, rc);
            rdna4_sdma7_free_ring(adev, ring);
            for (uint32_t j = 0; j < i; j++) {
                rdna4_sdma7_stop_instance(adev, j);
                rdna4_sdma7_free_ring(adev, &adev->sdma_rings[j]);
            }
            return rc;
        }

        /*
         * Configure and enable bare-metal KMD QUEUE0 directly via MMIO
         * (matches upstream sdma_v7_0_gfx_resume_instance()). Do NOT
         * double-map QUEUE0 onto MES 12.0.
         */
        rdna4_sdma7_init_mqd(adev, ring, i);

        int test_rc = RDNA4_OK;
        if (!adev->is_simulated)
            test_rc = rdna4_sdma7_ring_test(adev, ring);

        RDNA4_INFO("sdma7[%u]: initialized (32 KiB, gpu=0x%llx, mqd=0x%llx, db=0x%x, self-test=%s)\n",
                   i, (unsigned long long)ring->ring_buf.gpu_addr,
                   (unsigned long long)ring->mqd_buf.gpu_addr,
                   ring->doorbell_index,
                   adev->is_simulated ? "sim" : (test_rc == RDNA4_OK ? "PASS" : "TIMEOUT"));
    }

    adev->hw_info.has_sdma_queues = RDNA4_NUM_SDMA_RINGS;
    return RDNA4_OK;
}

extern "C" void rdna4_sdma7_quiesce(struct rdna4_device *adev)
{
    if (!adev)
        return;

    /* Bare-metal KMD QUEUE0 is stopped directly via MMIO (no MES remove_queue) */
    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; i++)
        rdna4_sdma7_stop_instance(adev, i);
}

extern "C" void rdna4_sdma7_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    /* P0-3: stop SDMA queues via MMIO before their ring buffers are freed */
    rdna4_sdma7_quiesce(adev);

    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; i++) {
        rdna4_sdma7_free_ring(adev, &adev->sdma_rings[i]);
    }

    RDNA4_INFO("sdma7: shutdown complete\n");
}

/* =========================================================================
 * Asynchronous Linear Copy & Constant Fill APIs
 * ========================================================================= */

extern "C" int rdna4_sdma7_copy_buffer(struct rdna4_device *adev, uint32_t inst,
                                       uint64_t src_gpu_addr, uint64_t dst_gpu_addr,
                                       uint64_t byte_count, uint64_t *out_seqno)
{
    if (!adev || inst >= RDNA4_NUM_SDMA_RINGS || byte_count == 0ULL)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    struct rdna4_ring *ring = &adev->sdma_rings[inst];
    const uint32_t slot = 1u + RDNA4_NUM_COMPUTE_RINGS + inst;
    if (!ring->ready || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_NODEV;

    /* Maximum copy packets per single ring commit (8 dw/pkt with CPV=1; sdma_v7_0.c:1802) */
    const uint32_t max_pkts_per_commit = (ring->ring_size_dw - 128u) / 8u;
    uint64_t remaining = byte_count;
    uint64_t cur_src   = src_gpu_addr;
    uint64_t cur_dst   = dst_gpu_addr;
    uint64_t final_seq = 0ULL;

    while (remaining > 0ULL) {
        uint64_t total_chunks =
            (remaining + RDNA4_SDMA_CHUNK_MAX_BYTES - 1ULL) / RDNA4_SDMA_CHUNK_MAX_BYTES;
        uint32_t batch_chunks = (total_chunks > (uint64_t)max_pkts_per_commit)
                                    ? max_pkts_per_commit
                                    : (uint32_t)total_chunks;
        /* 6 (HDP) + 8*chunks (COPY) + 8 (FENCE64) + 2 (TRAP) + align_mask (align) */
        uint32_t needed_dw = 6u + (batch_chunks * 8u) + 8u + 2u + ring->align_mask;

        rdna4_spinlock_lock(ring->lock);
        if (adev->ring_resetting[slot]) {
            rdna4_spinlock_unlock(ring->lock);
            return RDNA4_ERR_RESET;
        }
        int rc = rdna4_sdma_wait_space_locked(adev, ring, needed_dw);
        if (rc != RDNA4_OK) {
            rdna4_spinlock_unlock(ring->lock);
            return rc;
        }

        /* Reset idle->busy hang tracker so rdna4_sched_wait_fence never false-trips */
        uint64_t prev_completed = rdna4_sdma_atomic_load_u64(&ring->completed_seqno);
        if (prev_completed >= ring->last_seqno || adev->ring_hang_last_ns[slot] == 0ULL) {
            adev->ring_hang_rptr[slot]    = ring->last_rptr;
            adev->ring_hang_fence[slot]   = prev_completed;
            adev->ring_hang_last_ns[slot] = rdna4_time_ns();
        }

        rdna4_sdma7_emit_hdp_flush(adev, ring);

        for (uint32_t c = 0; c < batch_chunks && remaining > 0ULL; c++) {
            uint32_t chunk = (remaining > (uint64_t)RDNA4_SDMA_CHUNK_MAX_BYTES)
                                 ? RDNA4_SDMA_CHUNK_MAX_BYTES
                                 : (uint32_t)remaining;
            rdna4_sdma7_emit_copy_linear_pkt(ring, cur_src, cur_dst, chunk);
            cur_src   += chunk;
            cur_dst   += chunk;
            remaining -= chunk;
        }

        uint64_t seq = ring->last_seqno + 1ULL;
        __atomic_store_n(&ring->last_seqno, seq, __ATOMIC_RELEASE);
        final_seq = seq;

        rdna4_sdma7_emit_fence64(ring, ring->wb_buf.gpu_addr + RDNA4_WB_FENCE_OFFSET, seq);
        rdna4_sdma7_emit_trap(ring, inst);
        rdna4_sdma7_commit_locked(adev, ring);

        rdna4_spinlock_unlock(ring->lock);
    }

    if (out_seqno)
        *out_seqno = final_seq;
    return RDNA4_OK;
}

extern "C" int rdna4_sdma7_const_fill(struct rdna4_device *adev, uint32_t inst,
                                      uint64_t dst_gpu_addr, uint64_t byte_count,
                                      uint32_t fill_value, uint64_t *out_seqno)
{
    if (!adev || inst >= RDNA4_NUM_SDMA_RINGS || byte_count == 0ULL)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    struct rdna4_ring *ring = &adev->sdma_rings[inst];
    const uint32_t slot = 1u + RDNA4_NUM_COMPUTE_RINGS + inst;
    if (!ring->ready || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_NODEV;

    /* Keep multi-chunk fills 64 KiB aligned for GFX12 DCC surfaces (gmc_v12_0_get_dcc_alignment) */
    const uint32_t max_chunk = RDNA4_SDMA_CHUNK_MAX_BYTES & ~0xFFFFu;
    const uint32_t max_pkts_per_commit = (ring->ring_size_dw - 128u) / 5u;
    uint64_t remaining = byte_count;
    uint64_t cur_dst   = dst_gpu_addr;
    uint64_t final_seq = 0ULL;

    while (remaining > 0ULL) {
        uint64_t total_chunks = (remaining + (uint64_t)max_chunk - 1ULL) / (uint64_t)max_chunk;
        uint32_t batch_chunks = (total_chunks > (uint64_t)max_pkts_per_commit)
                                    ? max_pkts_per_commit
                                    : (uint32_t)total_chunks;
        /* 6 (HDP) + 5*chunks (FILL) + 8 (FENCE64) + 2 (TRAP) + align_mask (align) */
        uint32_t needed_dw = 6u + (batch_chunks * 5u) + 8u + 2u + ring->align_mask;

        rdna4_spinlock_lock(ring->lock);
        if (adev->ring_resetting[slot]) {
            rdna4_spinlock_unlock(ring->lock);
            return RDNA4_ERR_RESET;
        }
        int rc = rdna4_sdma_wait_space_locked(adev, ring, needed_dw);
        if (rc != RDNA4_OK) {
            rdna4_spinlock_unlock(ring->lock);
            return rc;
        }

        /* Reset idle->busy hang tracker so rdna4_sched_wait_fence never false-trips */
        uint64_t prev_completed = rdna4_sdma_atomic_load_u64(&ring->completed_seqno);
        if (prev_completed >= ring->last_seqno || adev->ring_hang_last_ns[slot] == 0ULL) {
            adev->ring_hang_rptr[slot]    = ring->last_rptr;
            adev->ring_hang_fence[slot]   = prev_completed;
            adev->ring_hang_last_ns[slot] = rdna4_time_ns();
        }

        rdna4_sdma7_emit_hdp_flush(adev, ring);

        for (uint32_t c = 0; c < batch_chunks && remaining > 0ULL; c++) {
            uint32_t chunk = (remaining > (uint64_t)max_chunk)
                                 ? max_chunk
                                 : (uint32_t)remaining;
            rdna4_sdma7_emit_const_fill_pkt(ring, cur_dst, chunk, fill_value);
            cur_dst   += chunk;
            remaining -= chunk;
        }

        uint64_t seq = ring->last_seqno + 1ULL;
        __atomic_store_n(&ring->last_seqno, seq, __ATOMIC_RELEASE);
        final_seq = seq;

        rdna4_sdma7_emit_fence64(ring, ring->wb_buf.gpu_addr + RDNA4_WB_FENCE_OFFSET, seq);
        rdna4_sdma7_emit_trap(ring, inst);
        rdna4_sdma7_commit_locked(adev, ring);

        rdna4_spinlock_unlock(ring->lock);
    }

    if (out_seqno)
        *out_seqno = final_seq;
    return RDNA4_OK;
}
