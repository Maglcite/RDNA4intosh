/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * MES v12.0 (Micro Engine Scheduler) driver for Navi 44 / GFX1200 (RDNA 4).
 *
 * Hard-won Navi 44 MES 12.0 requirements enforced here:
 *  - event_log_buf MUST be 2 * (0xC000 + 0x40000) = 0x98000 bytes (48 KiB event
 *    log + 256 KiB MSCRATCH per pipe for pipes 0 & 1) to prevent MES firmware
 *    scratch overrun and CPC page faults.
 *  - sched_ring (32 KiB), kiq_ring (64 KiB), event_log_buf, and shared_buf
 *    MUST be mapped in MTYPE_UC GART host memory.
 *  - MES scheduler API ring uses align_mask=1, nop=0 (exact 64-dword MES API
 *    frames, NO PM4 NOP padding); legacy PM4 KIQ ring uses align_mask=0xFF and
 *    RDNA4_PM4_NOP_DWORD (0xFFFF1000).
 *  - Zero stack allocation of 256-byte MESAPI_* or 2048-byte v12_*_mqd structs
 *    (XNU kernel stack is only 16 KiB).
 *
 * Packet layouts and activation sequences derived from upstream Linux amdgpu
 * drivers/gpu/drm/amd/amdgpu/mes_v12_0.c (MIT License, Copyright AMD).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/amd_ucode_hdr.h"
#include "hw/gc_12_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/pm4_gfx12.h"
#include "hw/mes_v12_api.h"

/* Required MES buffer sizes (per mes_v12_0.c:1461-1469, 1977-1979) */
#define RDNA4_MES_NUM_PIPES             2u
#define RDNA4_MES_LOG_SIZE_BYTES        AMDGPU_MES_LOG_BUFFER_SIZE /* 0xC000 = 48 KiB event log */
#define RDNA4_MES_MSCRATCH_SIZE_BYTES   0x40000u                   /* 256 KiB firmware scratch */
#define RDNA4_MES_PER_PIPE_LOG_BYTES    (RDNA4_MES_LOG_SIZE_BYTES + RDNA4_MES_MSCRATCH_SIZE_BYTES) /* 0x4C000 */
#define RDNA4_MES_EVENT_LOG_TOTAL_BYTES (RDNA4_MES_NUM_PIPES * RDNA4_MES_PER_PIPE_LOG_BYTES)       /* 0x98000 */
#define RDNA4_MES_SHARED_BUF_BYTES      0x10000u                   /* 64 KiB shared contexts & staging */

#define RDNA4_MES_SCHED_RING_BYTES      (32u * 1024u) /* 32 KiB = 8,192 dwords */
#define RDNA4_MES_SCHED_RING_DW         (RDNA4_MES_SCHED_RING_BYTES / 4u)
#define RDNA4_MES_KIQ_RING_BYTES        (64u * 1024u) /* 64 KiB = 16,384 dwords */
#define RDNA4_MES_KIQ_RING_DW           (RDNA4_MES_KIQ_RING_BYTES / 4u)
#define RDNA4_MES_MQD_BYTES             4096u
#define RDNA4_MES_EOP_BYTES             4096u
#define RDNA4_MES_WB_BYTES              4096u

/* Shared writeback page layout (identical across all rings) */
#define RDNA4_WB_RPTR_OFFSET            0x000u
#define RDNA4_WB_WPTR_OFFSET            0x040u
#define RDNA4_WB_FENCE_OFFSET           0x080u
#define RDNA4_WB_API_STATUS_OFFSET      0x0C0u
#define RDNA4_WB_QUERY_FENCE_OFFSET     0x100u

/* Layout inside adev->mes.shared_buf (64 KiB MTYPE_UC GART) */
#define RDNA4_MES_OFF_SCH_CTX           0x0000u /* 4 KiB Pipe 0 scheduler context */
#define RDNA4_MES_OFF_DOORBELL_INFO     0x1000u /* 4 KiB doorbell info / aux */
#define RDNA4_MES_OFF_PROC_CTX_BASE     0x2000u /* 16 * 512 B = 8 KiB process contexts */
#define RDNA4_MES_OFF_PROC_CTX_STRIDE   0x0200u
#define RDNA4_MES_OFF_GANG_CTX_BASE     0x4000u /* 16 * 512 B = 8 KiB gang contexts */
#define RDNA4_MES_OFF_GANG_CTX_STRIDE   0x0200u
#define RDNA4_MES_OFF_HUNG_DB_ARRAY     0x6000u /* 4 KiB hung queue doorbell array */
#define RDNA4_MES_OFF_PKT_STAGING       0x8000u /* 256 B primary MES API packet */
#define RDNA4_MES_OFF_QUERY_STAGING     0x8100u /* 256 B QUERY_SCHEDULER_STATUS packet */
#define RDNA4_MES_OFF_KIQ_SCH_CTX       0x9000u /* 4 KiB Pipe 1 (KIQ) scheduler context */
#define RDNA4_MES_OFF_RSRC1_PIPE0       0xA000u /* 4 KiB Pipe 0 SET_HW_RESOURCES_1 fence */
#define RDNA4_MES_OFF_RSRC1_PIPE1       0xB000u /* 4 KiB Pipe 1 SET_HW_RESOURCES_1 fence */

#define RDNA4_MES_DEFAULT_UC_START_ADDR 0xFFFFFFFFF0005000ULL
#define RDNA4_MES_VERSION_MASK          0x00000FFFu

/* MTYPE_UC GART PTE flags required for all MES memory (CPF requires EXECUTABLE=1) */
#define RDNA4_GART_PTE_RW_UC \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | \
     AMDGPU_PTE_MTYPE_UC | AMDGPU_PTE_IS_PTE)

static inline bool rdna4_mes_use_uni_mes(const struct rdna4_device *adev)
{
    return adev && adev->fw[RDNA4_FW_GC_UNI_MES].valid && !adev->is_simulated;
}

static uint64_t rdna4_mes_get_uc_start_addr(const struct rdna4_device *adev,
                                            uint32_t pipe)
{
    const struct rdna4_fw_blob *blob = NULL;

    if (adev->fw[RDNA4_FW_GC_UNI_MES].valid) {
        blob = &adev->fw[RDNA4_FW_GC_UNI_MES];
    } else if (pipe == 0u) {
        blob = &adev->fw[RDNA4_FW_GC_MES];
    } else {
        blob = &adev->fw[RDNA4_FW_GC_MES1];
    }

    if (blob && blob->valid && blob->data &&
        blob->size >= sizeof(struct mes_firmware_header_v1_0)) {
        const struct mes_firmware_header_v1_0 *hdr =
            (const struct mes_firmware_header_v1_0 *)blob->data;
        uint64_t addr = (uint64_t)hdr->mes_uc_start_addr_lo |
                        ((uint64_t)hdr->mes_uc_start_addr_hi << 32);
        if (addr != 0ULL)
            return addr;
    }

    return RDNA4_MES_DEFAULT_UC_START_ADDR;
}

static inline uint32_t rdna4_mes_ilog2(uint32_t v)
{
    uint32_t r = 0;
    while (v > 1u) {
        v >>= 1;
        r++;
    }
    return r;
}

static void rdna4_mes_grbm_select(struct rdna4_device *adev,
                                  uint32_t me, uint32_t pipe,
                                  uint32_t queue, uint32_t vmid)
{
    uint32_t val = 0;
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, PIPEID, pipe);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, MEID, me);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, VMID, vmid);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, QUEUEID, queue);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL, val);
    (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL);
}

static enum MES_QUEUE_TYPE rdna4_mes_queue_type(enum rdna4_ip_type ip_type)
{
    switch (ip_type) {
    case RDNA4_HW_IP_GFX:
        return MES_QUEUE_TYPE_GFX;
    case RDNA4_HW_IP_COMPUTE:
        return MES_QUEUE_TYPE_COMPUTE;
    case RDNA4_HW_IP_DMA:
        return MES_QUEUE_TYPE_SDMA;
    default:
        return MES_QUEUE_TYPE_GFX;
    }
}

static uint32_t rdna4_mes_queue_slot_bit(const struct rdna4_ring *ring)
{
    switch (ring->ip_type) {
    case RDNA4_HW_IP_GFX:
        return 0u;
    case RDNA4_HW_IP_COMPUTE:
        return 1u + (ring->instance & 0x7u);
    case RDNA4_HW_IP_DMA:
        return 8u + (ring->instance & 0x7u);
    default:
        return 15u;
    }
}

static void rdna4_mes_free_ring(struct rdna4_device *adev,
                                struct rdna4_ring *ring)
{
    if (!ring)
        return;

    ring->ready = false;

    if (ring->wb_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &ring->wb_buf);
        rdna4_dma_free_guarded(adev, &ring->wb_buf);
    }
    if (ring->eop_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &ring->eop_buf);
        rdna4_dma_free_guarded(adev, &ring->eop_buf);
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

static int rdna4_mes_alloc_ring(struct rdna4_device *adev,
                                struct rdna4_ring *ring,
                                const char *name,
                                uint32_t pipe_idx,
                                uint32_t ring_bytes,
                                uint32_t doorbell_idx,
                                uint32_t nop_dword,
                                uint32_t align_mask)
{
    int rc;

    memset(ring, 0, sizeof(*ring));
    ring->name           = name;
    ring->ip_type        = RDNA4_HW_IP_COMPUTE;
    ring->instance       = pipe_idx;
    ring->ring_index     = pipe_idx;
    ring->ring_size_dw   = ring_bytes / 4u;
    ring->buf_mask       = ring->ring_size_dw - 1u;
    ring->doorbell_index = doorbell_idx;
    ring->nop_dword      = nop_dword;
    ring->align_mask     = align_mask;

    /* Ring command buffer in MTYPE_UC GART host memory */
    rc = rdna4_dma_alloc(&ring->ring_buf, ring_bytes, RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &ring->ring_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* Pre-fill PM4 KIQ ring with 0xFFFF1000; MES API ring remains zero-initialized */
    if (nop_dword != 0u) {
        uint32_t *dw = (uint32_t *)ring->ring_buf.cpu_addr;
        for (uint32_t i = 0; i < ring->ring_size_dw; i++)
            dw[i] = nop_dword;
        rdna4_dma_sync_for_device(&ring->ring_buf);
    }

    /* MQD buffer in MTYPE_UC GART */
    rc = rdna4_dma_alloc(&ring->mqd_buf, RDNA4_MES_MQD_BYTES, RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &ring->mqd_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* EOP buffer in MTYPE_UC GART */
    rc = rdna4_dma_alloc(&ring->eop_buf, RDNA4_MES_EOP_BYTES, RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &ring->eop_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* Writeback page in MTYPE_UC GART */
    rc = rdna4_dma_alloc(&ring->wb_buf, RDNA4_MES_WB_BYTES, RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &ring->wb_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    ring->lock = rdna4_spinlock_create();
    if (!ring->lock) {
        rc = RDNA4_ERR_NOMEM;
        goto fail;
    }
    ring->fence_event = rdna4_event_create();
    if (!ring->fence_event) {
        rc = RDNA4_ERR_NOMEM;
        goto fail;
    }

    return RDNA4_OK;

fail:
    rdna4_mes_free_ring(adev, ring);
    return rc;
}

/* Populate MES pipe v12_compute_mqd directly in DMA memory (zero stack usage!) */
static void rdna4_mes_init_mqd_only(struct rdna4_ring *ring)
{
    struct v12_compute_mqd *mqd = (struct v12_compute_mqd *)ring->mqd_buf.cpu_addr;
    memset(mqd, 0, sizeof(*mqd));

    uint64_t mqd_gpu  = ring->mqd_buf.gpu_addr;
    uint64_t pq_base  = ring->ring_buf.gpu_addr >> 8;
    uint64_t eop_base = ring->eop_buf.gpu_addr >> 8;
    uint64_t rptr_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_RPTR_OFFSET;
    uint64_t wptr_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;

    mqd->header = 0xC0310800u;
    mqd->compute_pipelinestat_enable = 0x00000001u;
    mqd->compute_static_thread_mgmt_se0 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se1 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se2 = 0xFFFFFFFFu;
    mqd->compute_static_thread_mgmt_se3 = 0xFFFFFFFFu;
    mqd->compute_misc_reserved = 0x00000007u;

    mqd->cp_hqd_eop_base_addr_lo = (uint32_t)(eop_base & 0xFFFFFFFFULL);
    mqd->cp_hqd_eop_base_addr_hi = (uint32_t)(eop_base >> 32);
    mqd->cp_hqd_eop_control = RDNA4_REG_SET_FIELD(
        regCP_HQD_EOP_CONTROL_DEFAULT, CP_HQD_EOP_CONTROL, EOP_SIZE,
        (rdna4_mes_ilog2(RDNA4_MES_EOP_BYTES / 4u) - 1u));

    mqd->cp_mqd_base_addr_lo = (uint32_t)(mqd_gpu & 0xFFFFFFFCULL);
    mqd->cp_mqd_base_addr_hi = (uint32_t)(mqd_gpu >> 32);
    mqd->cp_mqd_control = RDNA4_REG_SET_FIELD(regCP_MQD_CONTROL_DEFAULT,
                                              CP_MQD_CONTROL, VMID, 0u);

    mqd->cp_hqd_pq_base_lo = (uint32_t)(pq_base & 0xFFFFFFFFULL);
    mqd->cp_hqd_pq_base_hi = (uint32_t)(pq_base >> 32);

    mqd->cp_hqd_pq_rptr_report_addr_lo = (uint32_t)(rptr_gpu & 0xFFFFFFFCULL);
    mqd->cp_hqd_pq_rptr_report_addr_hi = (uint32_t)((rptr_gpu >> 32) & 0xFFFFu);
    mqd->cp_hqd_pq_wptr_poll_addr_lo   = (uint32_t)(wptr_gpu & 0xFFFFFFF8ULL);
    mqd->cp_hqd_pq_wptr_poll_addr_hi   = (uint32_t)((wptr_gpu >> 32) & 0xFFFFu);

    uint32_t pq_cntl = regCP_HQD_PQ_CONTROL_DEFAULT;
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, QUEUE_SIZE,
                                  (rdna4_mes_ilog2(ring->ring_size_dw) - 1u));
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, RPTR_BLOCK_SIZE,
                                  (rdna4_mes_ilog2(RDNA4_PAGE_SIZE / 4u) - 1u));
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, UNORD_DISPATCH, 1u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, TUNNEL_DISPATCH, 0u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, PRIV_STATE, 1u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, KMD_QUEUE, 1u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, NO_UPDATE_RPTR, 1u);
    mqd->cp_hqd_pq_control = pq_cntl;

    uint32_t db_cntl = regCP_HQD_PQ_DOORBELL_CONTROL_DEFAULT;
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_OFFSET, (ring->doorbell_index << 1));
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_EN, 1u);
    mqd->cp_hqd_pq_doorbell_control = db_cntl;

    mqd->cp_hqd_vmid = 0u;
    mqd->cp_hqd_active = 1u;
    mqd->cp_hqd_persistent_state = RDNA4_REG_SET_FIELD(
        regCP_HQD_PERSISTENT_STATE_DEFAULT, CP_HQD_PERSISTENT_STATE,
        PRELOAD_SIZE, 0x55u);
    mqd->cp_hqd_ib_control = regCP_HQD_IB_CONTROL_DEFAULT;
    mqd->cp_hqd_iq_timer   = regCP_HQD_IQ_TIMER_DEFAULT;
    mqd->cp_hqd_quantum    = regCP_HQD_QUANTUM_DEFAULT;
    /* Enable unmapped doorbell notification bit (CP_HQD_GFX_CONTROL.DB_UPDATED_MSG_EN) */
    mqd->reserved_184 = (1u << 15);

    rdna4_dma_sync_for_device(&ring->mqd_buf);
}

/* Populate MES pipe MQD and directly program its HQD MMIO registers (ME=3, PIPE=pipe, Q=0) */
static void rdna4_mes_init_mqd_and_hw(struct rdna4_device *adev,
                                      struct rdna4_ring *ring,
                                      uint32_t pipe)
{
    rdna4_mes_init_mqd_only(ring);

    const struct v12_compute_mqd *mqd =
        (const struct v12_compute_mqd *)ring->mqd_buf.cpu_addr;

    /* Program MES pipe HQD registers (ME=3, PIPE=pipe, QUEUE=0) */
    rdna4_mes_grbm_select(adev, 3u, pipe, 0u, 0u);

    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_DEQUEUE_REQUEST, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_VMID, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_DOORBELL_CONTROL, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_EOP_BASE_ADDR, mqd->cp_hqd_eop_base_addr_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_EOP_BASE_ADDR_HI, mqd->cp_hqd_eop_base_addr_hi);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_EOP_CONTROL, mqd->cp_hqd_eop_control);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MQD_BASE_ADDR, mqd->cp_mqd_base_addr_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MQD_BASE_ADDR_HI, mqd->cp_mqd_base_addr_hi);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MQD_CONTROL, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_BASE, mqd->cp_hqd_pq_base_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_BASE_HI, mqd->cp_hqd_pq_base_hi);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_RPTR, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_LO, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_HI, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_RPTR_REPORT_ADDR,
                 mqd->cp_hqd_pq_rptr_report_addr_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_RPTR_REPORT_ADDR_HI,
                 mqd->cp_hqd_pq_rptr_report_addr_hi);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_CONTROL, mqd->cp_hqd_pq_control);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_POLL_ADDR,
                 mqd->cp_hqd_pq_wptr_poll_addr_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_WPTR_POLL_ADDR_HI,
                 mqd->cp_hqd_pq_wptr_poll_addr_hi);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PQ_DOORBELL_CONTROL,
                 mqd->cp_hqd_pq_doorbell_control);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_PERSISTENT_STATE,
                 mqd->cp_hqd_persistent_state);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_IB_CONTROL, mqd->cp_hqd_ib_control);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_IQ_TIMER, mqd->cp_hqd_iq_timer);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_QUANTUM, mqd->cp_hqd_quantum);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_ACTIVE, 1u);

    rdna4_mes_grbm_select(adev, 0u, 0u, 0u, 0u);
    ring->ready = true;
}

/* Tell RLC which queue is KIQ (ME=3, PIPE=1, QUEUE=0; per mes_v12_0.c:2092-2102) */
static void rdna4_mes_init_rlc_kiq_scheduler(struct rdna4_device *adev)
{
    uint32_t data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CP_SCHEDULERS);
    data &= 0xFFFFFF00u;
    data |= (3u << 5) | (1u << 3) | 0u;
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CP_SCHEDULERS, data | 0x80u);
}

/* Program aggregated doorbells (CP_MES_DOORBELL_CONTROL1..5) and CP_HQD_GFX_CONTROL
 * (per mes_v12_0.c:1116-1168) */
static void rdna4_mes_init_aggregated_doorbells(struct rdna4_device *adev)
{
    static const uint32_t db_ctrl_regs[AMD_PRIORITY_NUM_LEVELS] = {
        regCP_MES_DOORBELL_CONTROL1,
        regCP_MES_DOORBELL_CONTROL2,
        regCP_MES_DOORBELL_CONTROL3,
        regCP_MES_DOORBELL_CONTROL4,
        regCP_MES_DOORBELL_CONTROL5
    };
    uint32_t data;

    for (uint32_t i = 0; i < (uint32_t)AMD_PRIORITY_NUM_LEVELS; i++) {
        uint32_t addr = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0,
                                       regCP_MES_DOORBELL_CONTROL1_BASE_IDX,
                                       db_ctrl_regs[i]);
        uint32_t db_off = ((uint32_t)RDNA4_DOORBELL_USERQUEUE_START + i) << 1;
        data = rdna4_rreg32(adev, addr);
        data &= ~(CP_MES_DOORBELL_CONTROL1__DOORBELL_OFFSET_MASK |
                  CP_MES_DOORBELL_CONTROL1__DOORBELL_EN_MASK |
                  CP_MES_DOORBELL_CONTROL1__DOORBELL_HIT_MASK);
        data |= (db_off << CP_MES_DOORBELL_CONTROL1__DOORBELL_OFFSET__SHIFT) &
                CP_MES_DOORBELL_CONTROL1__DOORBELL_OFFSET_MASK;
        data |= (1u << CP_MES_DOORBELL_CONTROL1__DOORBELL_EN__SHIFT);
        rdna4_wreg32(adev, addr, data);
    }

    /* Enable doorbell update messages on GFX HQDs */
    data = (1u << CP_HQD_GFX_CONTROL__DB_UPDATED_MSG_EN__SHIFT);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_HQD_GFX_CONTROL, data);
}

/* Enable or disable unmapped doorbell handling (matching unmapped_doorbell_handling = 2,
 * per mes_v12_0.c:1171-1189) */
static void rdna4_mes_enable_unmapped_doorbell(struct rdna4_device *adev, bool enable)
{
    uint32_t data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_UNMAPPED_DOORBELL);
    data &= ~(CP_UNMAPPED_DOORBELL__PROC_LSB_MASK |
              CP_UNMAPPED_DOORBELL__ENABLE_MASK);
    data |= (0xDu << CP_UNMAPPED_DOORBELL__PROC_LSB__SHIFT);
    if (enable)
        data |= (1u << CP_UNMAPPED_DOORBELL__ENABLE__SHIFT);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_UNMAPPED_DOORBELL, data);
}

static uint32_t rdna4_mes_read_pipe_version(struct rdna4_device *adev, uint32_t pipe)
{
    rdna4_mes_grbm_select(adev, 3u, pipe, 0u, 0u);
    uint32_t ver = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_GP3_LO);
    rdna4_mes_grbm_select(adev, 0u, 0u, 0u, 0u);
    return ver;
}

static void rdna4_mes_enable_hw(struct rdna4_device *adev, bool enable)
{
    uint32_t data;

    if (enable) {
        const bool use_uni_mes = rdna4_mes_use_uni_mes(adev);

        /* Clear the entire 0x98000-byte per-pipe event log + MSCRATCH buffer before unhalting */
        if (adev->mes.event_log_buf.cpu_addr) {
            memset(adev->mes.event_log_buf.cpu_addr, 0,
                   RDNA4_MES_EVENT_LOG_TOTAL_BYTES);
            rdna4_dma_sync_for_device(&adev->mes.event_log_buf);
        }

        for (uint32_t pipe = 0; pipe < RDNA4_MES_NUM_PIPES; pipe++) {
            uint64_t mscratch_gpu = adev->mes.event_log_buf.gpu_addr +
                                    ((uint64_t)pipe * RDNA4_MES_PER_PIPE_LOG_BYTES) +
                                    RDNA4_MES_LOG_SIZE_BYTES;
            uint64_t uc_start_addr = rdna4_mes_get_uc_start_addr(adev, pipe);

            rdna4_mes_grbm_select(adev, 3u, pipe, 0u, 0u);

            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_MSCRATCH_LO,
                         (uint32_t)(mscratch_gpu & 0xFFFFFFFFULL));
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_MSCRATCH_HI,
                         (uint32_t)(mscratch_gpu >> 32));

            /* Assert per-pipe reset before programming RS64 entry PC (mes_v12_0.c:1476-1487) */
            data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL);
            if (pipe == 0u)
                data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE0_RESET, 1u);
            else
                data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE1_RESET, 1u);
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL, data);

            /* Program MES RS64 program counter start address (dword address = byte_addr >> 2) */
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_PRGRM_CNTR_START,
                         (uint32_t)((uc_start_addr >> 2) & 0xFFFFFFFFULL));
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_PRGRM_CNTR_START_HI,
                         (uint32_t)((uc_start_addr >> 34) & 0x3FFFFFFFu));

            /* Unhalt MES and activate one pipe per iteration (mes_v12_0.c:1489-1495) */
            data = RDNA4_REG_SET_FIELD(0u, CP_MES_CNTL, MES_PIPE0_ACTIVE, 1u);
            if (pipe != 0u)
                data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE1_ACTIVE, 1u);
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL, data);
        }

        /* Allow MES firmware to initialize (500 us for unified MES, 50 us legacy; mes_v12_0.c:1503-1506) */
        rdna4_mes_grbm_select(adev, 0u, 0u, 0u, 0u);
        rdna4_udelay(use_uni_mes ? 500u : 50u);

        adev->mes.mes_version = rdna4_mes_read_pipe_version(adev, 0u);
        if (adev->mes.mes_version == 0u && use_uni_mes)
            adev->mes.mes_version = rdna4_mes_read_pipe_version(adev, 1u);
        adev->hw_info.mes_fw_version = adev->mes.mes_version;
    } else {
        data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_UNMAPPED_DOORBELL);
        data &= ~CP_UNMAPPED_DOORBELL__ENABLE_MASK;
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_UNMAPPED_DOORBELL, data);

        data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE0_ACTIVE, 0u);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE1_ACTIVE, 0u);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_INVALIDATE_ICACHE, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE0_RESET, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_PIPE1_RESET, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_MES_CNTL, MES_HALT, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL, data);
    }
}

/*
 * Write a 64-dword MES API packet (already staged in DMA memory) followed by
 * a 64-dword MES_SCH_API_QUERY_SCHEDULER_STATUS packet, pad according to
 * ring->align_mask / ring->nop_dword (no padding on MES sched_ring where
 * align_mask=1, nop_dword=0), ring BAR2 doorbell, and poll for completion.
 *
 * Caller MUST hold adev->mes.lock.
 */
static int rdna4_mes_submit_and_poll(struct rdna4_device *adev,
                                     struct rdna4_ring *ring,
                                     const uint32_t *pkt_dwords,
                                     size_t api_status_offset)
{
    if (!ring || !ring->ready || !ring->ring_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    uint8_t *wb_base = (uint8_t *)ring->wb_buf.cpu_addr;
    volatile uint64_t *status_ptr =
        (volatile uint64_t *)(wb_base + RDNA4_WB_API_STATUS_OFFSET);
    volatile uint64_t *fence_ptr =
        (volatile uint64_t *)(wb_base + RDNA4_WB_QUERY_FENCE_OFFSET);
    volatile uint64_t *wptr_ptr =
        (volatile uint64_t *)(wb_base + RDNA4_WB_WPTR_OFFSET);

    uint64_t status_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_API_STATUS_OFFSET;
    uint64_t fence_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_QUERY_FENCE_OFFSET;

    /* Check free space against completed query fence so timeouts cannot overwrite unread frames */
    rdna4_dma_sync_for_cpu(&ring->wb_buf);
    rdna4_rmb();
    {
        uint64_t cur_fence = *fence_ptr;
        /* Guard against MES_ERR_CODE (bit 63 set, lo32 == 0) corrupting completed_seqno */
        if ((cur_fence & (1ULL << 63)) == 0ULL && cur_fence > ring->completed_seqno)
            ring->completed_seqno = cur_fence;
        uint64_t frame_dw = ((2ULL * (uint64_t)API_FRAME_SIZE_IN_DWORDS) +
                             (uint64_t)ring->align_mask) &
                            ~(uint64_t)ring->align_mask;
        uint64_t in_flight = (ring->last_seqno > ring->completed_seqno)
                                 ? (ring->last_seqno - ring->completed_seqno)
                                 : 0ULL;
        if ((in_flight + 1ULL) * frame_dw >= (uint64_t)ring->ring_size_dw) {
            RDNA4_ERR("mes12: ring '%s' full (%llu in-flight frames / %u ring_dw)\n",
                      ring->name ? ring->name : "mes",
                      (unsigned long long)in_flight, ring->ring_size_dw);
            return RDNA4_ERR_BUSY;
        }
    }

    /* Reset API completion status slot to 0 (and clear any stale bit-63 query error) */
    *status_ptr = 0ULL;
    if ((*fence_ptr & (1ULL << 63)) != 0ULL)
        *fence_ptr = ring->completed_seqno;
    rdna4_wmb();

    uint64_t seq = ++ring->last_seqno;

    /* Patch api_status directly inside the DMA-staged command frame */
    struct MES_API_STATUS *pkt_status =
        (struct MES_API_STATUS *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                  RDNA4_MES_OFF_PKT_STAGING + api_status_offset);
    pkt_status->api_completion_fence_addr  = status_gpu;
    pkt_status->api_completion_fence_value = 1ULL;

    /* Build QUERY_SCHEDULER_STATUS frame in DMA staging buffer (zero stack!) */
    union MESAPI__QUERY_MES_STATUS *q_pkt =
        (union MESAPI__QUERY_MES_STATUS *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                           RDNA4_MES_OFF_QUERY_STAGING);
    memset(q_pkt, 0, sizeof(*q_pkt));
    q_pkt->header.type   = MES_API_TYPE_SCHEDULER;
    q_pkt->header.opcode = MES_SCH_API_QUERY_SCHEDULER_STATUS;
    q_pkt->header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    q_pkt->api_status.api_completion_fence_addr  = fence_gpu;
    q_pkt->api_status.api_completion_fence_value = seq;

    uint32_t *ring_dw = (uint32_t *)ring->ring_buf.cpu_addr;
    uint32_t mask     = ring->buf_mask;

    /* Emit primary 64-dword MES API command */
    for (uint32_t i = 0; i < (uint32_t)API_FRAME_SIZE_IN_DWORDS; i++) {
        ring_dw[(uint32_t)ring->wptr & mask] = pkt_dwords[i];
        ring->wptr++;
    }

    /* Emit 64-dword QUERY_SCHEDULER_STATUS fence command */
    const uint32_t *q_dw = q_pkt->max_dwords_in_api;
    for (uint32_t i = 0; i < (uint32_t)API_FRAME_SIZE_IN_DWORDS; i++) {
        ring_dw[(uint32_t)ring->wptr & mask] = q_dw[i];
        ring->wptr++;
    }

    /*
     * Align commit using ring->align_mask & ring->nop_dword:
     * - MES sched_ring uses align_mask=1, nop_dword=0 -> exact 64-dword frames,
     *   no 0xFFFF1000 PM4 padding (which would corrupt MES API framing!).
     * - Legacy PM4 KIQ ring uses align_mask=0xFF, nop_dword=0xFFFF1000.
     */
    while ((ring->wptr & (uint64_t)ring->align_mask) != 0ULL) {
        ring_dw[(uint32_t)ring->wptr & mask] = ring->nop_dword;
        ring->wptr++;
    }

    rdna4_dma_sync_for_device(&ring->ring_buf);

    /* Update wptr poll slot & ring BAR2 64-bit doorbell */
    *wptr_ptr = ring->wptr;
    rdna4_dma_sync_for_device(&ring->wb_buf);
    rdna4_ring_doorbell64(adev, ring->doorbell_index, ring->wptr);

    ring->submit_count++;

    /* Poll for both query status fence and API completion status */
    const uint64_t timeout_ns =
        (adev->is_simulated ? 200ULL : 2000ULL) * 1000000ULL;
    uint64_t start_ns = rdna4_time_ns();

    for (;;) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;

        rdna4_dma_sync_for_cpu(&ring->wb_buf);
        rdna4_rmb();

        uint64_t cur_fence  = *fence_ptr;
        uint64_t cur_status = *status_ptr;

        /*
         * Check MES_ERR_CODE (bit 63 set) BEFORE comparing cur_fence >= seq so an
         * error status written to the query fence slot never falsely passes or
         * corrupts ring->completed_seqno.
         */
        if ((cur_fence & (1ULL << 63)) != 0ULL) {
            RDNA4_ERR("mes12: query fence error=0x%08x_%08x (opcode=%u, api_status=0x%016llx)\n",
                      (uint32_t)(cur_fence >> 32),
                      (uint32_t)(cur_fence & 0xFFFFFFFFULL),
                      (pkt_dwords[0] >> 4) & 0xFFu,
                      (unsigned long long)cur_status);
            return RDNA4_ERR_IO;
        }

        if (cur_fence >= seq) {
            ring->completed_seqno = cur_fence;
            uint32_t lo = (uint32_t)(cur_status & 0xFFFFFFFFULL);
            uint32_t hi = (uint32_t)(cur_status >> 32);
            if ((cur_status & (1ULL << 63)) == 0ULL && lo != 0u) {
                return RDNA4_OK;
            }
            /* MES firmware completed query but signaled an API error */
            RDNA4_ERR("mes12: API error status=0x%08x_%08x (opcode=%u)\n",
                      hi, lo, (pkt_dwords[0] >> 4) & 0xFFu);
            return RDNA4_ERR_IO;
        }

        if ((rdna4_time_ns() - start_ns) >= timeout_ns) {
            RDNA4_ERR("mes12: timeout waiting for opcode=%u (seq=%llu, fence=%llu, status=0x%016llx)\n",
                      (pkt_dwords[0] >> 4) & 0xFFu,
                      (unsigned long long)seq,
                      (unsigned long long)cur_fence,
                      (unsigned long long)cur_status);
            return RDNA4_ERR_TIMEOUT;
        }

        rdna4_udelay(10u);
    }
}

static int rdna4_mes_set_hw_resources(struct rdna4_device *adev,
                                      struct rdna4_ring *ring,
                                      uint32_t pipe)
{
    union MESAPI_SET_HW_RESOURCES *pkt =
        (union MESAPI_SET_HW_RESOURCES *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                          RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    pkt->header.type   = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode = MES_SCH_API_SET_HW_RSRC;
    pkt->header.dwsize = API_FRAME_SIZE_IN_DWORDS;

    if (pipe == 0u) {
        /*
         * Match upstream amdgpu_ids.c:657-663 & gmc_v12_0.c:1004:
         * VMID 0 = GART/system, VMIDs 1..7 = KMD legacy graphics/compute,
         * VMIDs 8..15 (0xFF00) = MES user-queue / KFD pool.
         */
        pkt->vmid_mask_gfxhub = 0x0000FF00u;
        pkt->vmid_mask_mmhub  = 0x0000FF00u;
        pkt->gds_size         = 0u;
        pkt->paging_vmid      = 0u;

        /*
         * HQD availability masks for MES dynamic scheduling (excluding KMD legacy
         * queues mapped via map_legacy_kq=1; matches amdgpu_mes.c:115-176 &
         * gfx_v12_0.c:1428-1434 on GC 12.0.0):
         *  - GFX ME0 pipe 0: 8 queues total; queue 0 reserved for KMD -> 0xFE
         *  - Compute MEC1 pipes 0..1: 4 queues/pipe; queues 0..1 reserved -> 0x0C each
         *  - SDMA 0..1: queues 2..7 for MES, queue 0 for KMD -> 0xFC each
         */
        pkt->gfx_hqd_mask[0]     = 0x000000FEu;
        pkt->compute_hqd_mask[0] = 0x0000000Cu;
        pkt->compute_hqd_mask[1] = 0x0000000Cu;
        pkt->sdma_hqd_mask[0]    = 0x000000FCu;
        pkt->sdma_hqd_mask[1]    = 0x000000FCu;

        /* Aggregated doorbell offsets (DWORD indices = QWORD slot << 1) */
        for (uint32_t i = 0; i < (uint32_t)AMD_PRIORITY_NUM_LEVELS; i++) {
            pkt->aggregated_doorbells[i] =
                ((uint32_t)RDNA4_DOORBELL_USERQUEUE_START + i) << 1;
        }
    }

    pkt->g_sch_ctx_gpu_mc_ptr = adev->mes.shared_buf.gpu_addr +
        ((pipe == 0u) ? RDNA4_MES_OFF_SCH_CTX : RDNA4_MES_OFF_KIQ_SCH_CTX);
    pkt->query_status_fence_gpu_mc_ptr =
        ring->wb_buf.gpu_addr + RDNA4_WB_QUERY_FENCE_OFFSET;

    /* Populate IP Discovery register bases (GC, MMHUB, OSSSYS) */
    for (uint32_t i = 0; i < 5u; i++) {
        pkt->gc_base[i]     = adev->reg_offset[RDNA4_GC_HWIP][0][i];
        pkt->mmhub_base[i]  = adev->reg_offset[RDNA4_MMHUB_HWIP][0][i];
        pkt->osssys_base[i] = adev->reg_offset[RDNA4_OSSSYS_HWIP][0][i];
    }

    /* Match mes_v12_0_set_hw_resources() (mes_v12_0.c:1082-1106) */
    uint32_t mes_rev = adev->mes.mes_version & RDNA4_MES_VERSION_MASK;
    pkt->disable_reset                      = 1u;
    pkt->disable_mes_log                    = 1u;
    pkt->use_different_vmid_compute         = 1u;
    pkt->enable_reg_active_poll             = 1u;
    pkt->enable_level_process_quantum_check = 1u;
    pkt->oversubscription_timer             = (mes_rev < 0x8Bu) ? 0u : 50u;
    pkt->unmapped_doorbell_handling         = 2u; /* basic+ */
    pkt->enable_mes_event_int_logging       = 1u;
    pkt->enable_mes_fence_int               = adev->is_simulated ? 1u : 0u;
    pkt->doorbell_info                      = 0ULL;
    pkt->event_intr_history_gpu_mc_ptr = adev->mes.event_log_buf.gpu_addr +
        ((uint64_t)pipe * RDNA4_MES_PER_PIPE_LOG_BYTES);

    return rdna4_mes_submit_and_poll(
        adev, ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI_SET_HW_RESOURCES, api_status));
}

/* Submit MES_SCH_API_SET_HW_RSRC_1 (matching mes_v12_0.c:1013-1029, zero stack usage) */
static int rdna4_mes_set_hw_resources_1(struct rdna4_device *adev,
                                        struct rdna4_ring *ring,
                                        uint32_t pipe)
{
    union MESAPI_SET_HW_RESOURCES_1 *pkt =
        (union MESAPI_SET_HW_RESOURCES_1 *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                            RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    pkt->header.type   = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode = MES_SCH_API_SET_HW_RSRC_1;
    pkt->header.dwsize = API_FRAME_SIZE_IN_DWORDS;

    pkt->mes_kiq_unmap_timeout        = 0xAu; /* 10 * 100 ms = 1 s */
    pkt->cleaner_shader_fence_mc_addr = adev->mes.shared_buf.gpu_addr +
        ((pipe == 0u) ? RDNA4_MES_OFF_RSRC1_PIPE0 : RDNA4_MES_OFF_RSRC1_PIPE1);
    pkt->timestamp = rdna4_time_ns();

    return rdna4_mes_submit_and_poll(
        adev, ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI_SET_HW_RESOURCES_1, api_status));
}

/*
 * Map Pipe 0 (sched_ring) via Pipe 1 (kiq_ring) in unified MES mode
 * (matching mes_v12_0.c:782-816, 1852-1858). Caller holds adev->mes.lock.
 */
static int rdna4_mes_map_sched_pipe_via_kiq(struct rdna4_device *adev)
{
    struct rdna4_ring *sched = &adev->mes.sched_ring;
    union MESAPI__ADD_QUEUE *pkt =
        (union MESAPI__ADD_QUEUE *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                    RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    pkt->header.type     = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode   = MES_SCH_API_ADD_QUEUE;
    pkt->header.dwsize   = API_FRAME_SIZE_IN_DWORDS;

    pkt->pipe_id         = 0u;
    pkt->queue_id        = 0u;
    pkt->doorbell_offset = sched->doorbell_index << 1;
    pkt->mqd_addr        = sched->mqd_buf.gpu_addr;
    pkt->wptr_addr       = sched->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;
    pkt->queue_type      = MES_QUEUE_TYPE_SCHQ;
    pkt->map_legacy_kq   = 1u;
    pkt->timestamp       = rdna4_time_ns();

    return rdna4_mes_submit_and_poll(
        adev, &adev->mes.kiq_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__ADD_QUEUE, api_status));
}

/*
 * Unmap Pipe 0 (sched_ring) via Pipe 1 (kiq_ring) during unified MES teardown
 * (matching mes_v12_0.c:818-871, 2168-2177). Caller holds adev->mes.lock.
 */
static int rdna4_mes_unmap_sched_pipe_via_kiq(struct rdna4_device *adev)
{
    struct rdna4_ring *sched = &adev->mes.sched_ring;
    union MESAPI__REMOVE_QUEUE *pkt =
        (union MESAPI__REMOVE_QUEUE *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                       RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    pkt->header.type        = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode      = MES_SCH_API_REMOVE_QUEUE;
    pkt->header.dwsize      = API_FRAME_SIZE_IN_DWORDS;
    pkt->doorbell_offset    = sched->doorbell_index << 1;
    pkt->gang_context_addr  = 0ULL;
    pkt->unmap_legacy_queue = 1u;
    pkt->pipe_id            = 0u;
    pkt->queue_id           = 0u;
    pkt->queue_type         = MES_QUEUE_TYPE_SCHQ;
    pkt->timestamp          = rdna4_time_ns();

    return rdna4_mes_submit_and_poll(
        adev, &adev->mes.kiq_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__REMOVE_QUEUE, api_status));
}

static int rdna4_mes_query_scheduler_status(struct rdna4_device *adev)
{
    union MESAPI__QUERY_MES_STATUS *pkt =
        (union MESAPI__QUERY_MES_STATUS *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                           RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    pkt->header.type   = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode = MES_SCH_API_QUERY_SCHEDULER_STATUS;
    pkt->header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    pkt->timestamp     = rdna4_time_ns();

    return rdna4_mes_submit_and_poll(
        adev, &adev->mes.sched_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__QUERY_MES_STATUS, api_status));
}

extern "C" int rdna4_mes12_init(struct rdna4_device *adev)
{
    int rc;

    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    const bool use_uni_mes = rdna4_mes_use_uni_mes(adev);

    memset(&adev->mes, 0, sizeof(adev->mes));
    adev->mes.lock = rdna4_mutex_create();
    if (!adev->mes.lock)
        return RDNA4_ERR_NOMEM;

    /* 1. Allocate 0x98000-byte event_log_buf (2 * (0xC000 log + 0x40000 scratch)) in MTYPE_UC GART */
    rc = rdna4_dma_alloc(&adev->mes.event_log_buf, RDNA4_MES_EVENT_LOG_TOTAL_BYTES,
                         RDNA4_PAGE_SIZE, RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &adev->mes.event_log_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* 2. Allocate 64 KiB shared_buf in MTYPE_UC GART (contexts + API staging) */
    rc = rdna4_dma_alloc(&adev->mes.shared_buf, RDNA4_MES_SHARED_BUF_BYTES,
                         RDNA4_PAGE_SIZE, RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;
    rc = rdna4_gmc12_gart_map(adev, &adev->mes.shared_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /*
     * 3. Allocate sched_ring (32 KiB, MES API framing: align_mask=1, nop=0) & kiq_ring (64 KiB).
     *    In unified MES mode (gc_12_0_0_uni_mes.bin), Pipe 1 (kiq_ring) ALSO uses MES API
     *    framing (align_mask=1, nop=0); legacy/simulator mode keeps PM4 KIQ framing.
     */
    rc = rdna4_mes_alloc_ring(adev, &adev->mes.sched_ring, "mes_sched_0",
                              0u, RDNA4_MES_SCHED_RING_BYTES,
                              RDNA4_DOORBELL_MES_RING0,
                              0u, 1u);
    if (rc != RDNA4_OK)
        goto fail;

    rc = rdna4_mes_alloc_ring(adev, &adev->mes.kiq_ring, "mes_kiq_1",
                              1u, RDNA4_MES_KIQ_RING_BYTES,
                              RDNA4_DOORBELL_MES_RING1,
                              use_uni_mes ? 0u : RDNA4_PM4_NOP_DWORD,
                              use_uni_mes ? 1u : 0xFFu);
    if (rc != RDNA4_OK)
        goto fail;

    /* 4. Program RLC KIQ scheduler pointer and unhalt MES hardware pipes */
    rdna4_mes_init_rlc_kiq_scheduler(adev);
    if (!use_uni_mes)
        rdna4_mes_enable_unmapped_doorbell(adev, true);
    rdna4_mes_enable_hw(adev, true);

    if (use_uni_mes) {
        /*
         * Unified MES bring-up sequence (mes_v12_0.c:1852-1860, 2141-2157, 2213-2229):
         *  - Bring up ONLY Pipe 1 (kiq_ring) via HQD MMIO registers.
         *  - Submit SET_HW_RESOURCES + SET_HW_RESOURCES_1 on Pipe 1.
         *  - Populate Pipe 0 (sched_ring) MQD in DMA memory ONLY (no Pipe 0 HQD MMIO).
         *  - Map Pipe 0 (MES_QUEUE_TYPE_SCHQ) via ADD_QUEUE on Pipe 1.
         *  - Submit SET_HW_RESOURCES + SET_HW_RESOURCES_1 + QUERY_SCHEDULER_STATUS on Pipe 0.
         */
        rdna4_mes_init_mqd_and_hw(adev, &adev->mes.kiq_ring, 1u);

        /* Refresh Pipe 1 KIQ firmware version after HQD activation (mes_v12_0.c:1863-1875) */
        {
            uint32_t kiq_ver = rdna4_mes_read_pipe_version(adev, 1u);
            if (kiq_ver != 0u && kiq_ver != 0xFFFFFFFFu) {
                adev->mes.mes_version = kiq_ver;
                adev->hw_info.mes_fw_version = kiq_ver;
            }
        }

        rdna4_mutex_lock(adev->mes.lock);

        rc = rdna4_mes_set_hw_resources(adev, &adev->mes.kiq_ring, 1u);
        if (rc == RDNA4_OK)
            rc = rdna4_mes_set_hw_resources_1(adev, &adev->mes.kiq_ring, 1u);
        if (rc != RDNA4_OK) {
            rdna4_mutex_unlock(adev->mes.lock);
            RDNA4_ERR("mes12: uni_mes Pipe 1 SET_HW_RESOURCES[_1] failed (%d, ver=0x%08x, CP_MES_CNTL=0x%08x)\n",
                      rc, adev->mes.mes_version,
                      RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MES_CNTL));
            goto fail;
        }

        rdna4_mes_enable_unmapped_doorbell(adev, true);
        rdna4_mes_init_mqd_only(&adev->mes.sched_ring);

        rc = rdna4_mes_map_sched_pipe_via_kiq(adev);
        if (rc != RDNA4_OK) {
            rdna4_mutex_unlock(adev->mes.lock);
            RDNA4_ERR("mes12: uni_mes Pipe 1 failed to map Pipe 0 SCHQ (%d)\n", rc);
            goto fail;
        }
        adev->mes.sched_ring.ready = true;

        /* Refresh Pipe 0 scheduler firmware version once SCHQ is active */
        uint32_t sched_ver = rdna4_mes_read_pipe_version(adev, 0u);
        if (sched_ver != 0u) {
            adev->mes.mes_version = sched_ver;
            adev->hw_info.mes_fw_version = sched_ver;
        }

        rc = rdna4_mes_set_hw_resources(adev, &adev->mes.sched_ring, 0u);
        if (rc == RDNA4_OK)
            rc = rdna4_mes_set_hw_resources_1(adev, &adev->mes.sched_ring, 0u);
        if (rc == RDNA4_OK) {
            rdna4_mes_init_aggregated_doorbells(adev);
            rc = rdna4_mes_query_scheduler_status(adev);
        }

        rdna4_mutex_unlock(adev->mes.lock);
    } else {
        /* Legacy split-firmware / host simulator bring-up (direct MMIO for both pipes) */
        rdna4_mes_init_mqd_and_hw(adev, &adev->mes.sched_ring, 0u);
        rdna4_mes_init_mqd_and_hw(adev, &adev->mes.kiq_ring, 1u);

        rdna4_mutex_lock(adev->mes.lock);
        rc = rdna4_mes_set_hw_resources(adev, &adev->mes.sched_ring, 0u);
        if (rc == RDNA4_OK &&
            (adev->is_simulated || (adev->mes.mes_version & RDNA4_MES_VERSION_MASK) >= 0x4Bu))
            rc = rdna4_mes_set_hw_resources_1(adev, &adev->mes.sched_ring, 0u);
        if (rc == RDNA4_OK) {
            rdna4_mes_init_aggregated_doorbells(adev);
            rc = rdna4_mes_query_scheduler_status(adev);
        }
        rdna4_mutex_unlock(adev->mes.lock);
    }

    if (rc != RDNA4_OK) {
        RDNA4_ERR("mes12: SET_HW_RESOURCES / health query failed (%d)\n", rc);
        goto fail;
    }

    adev->mes.initialized = true;
    RDNA4_INFO("mes12: initialized (%s, ver=0x%08x, event_log=0x%x @ 0x%llx, sched=32KiB, kiq=64KiB)\n",
               use_uni_mes ? "uni_mes" : "legacy",
               adev->mes.mes_version,
               RDNA4_MES_EVENT_LOG_TOTAL_BYTES,
               (unsigned long long)adev->mes.event_log_buf.gpu_addr);
    return RDNA4_OK;

fail:
    rdna4_mes12_fini(adev);
    return rc;
}

extern "C" void rdna4_mes12_quiesce(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost)
        return;

    if (rdna4_mes_use_uni_mes(adev) &&
        adev->mes.sched_ring.ready &&
        adev->mes.kiq_ring.ready &&
        adev->mes.lock &&
        adev->mes.shared_buf.cpu_addr) {
        rdna4_mutex_lock(adev->mes.lock);
        (void)rdna4_mes_unmap_sched_pipe_via_kiq(adev);
        rdna4_mutex_unlock(adev->mes.lock);
        adev->mes.sched_ring.ready = false;
    }
    rdna4_mes_enable_hw(adev, false);
}

extern "C" void rdna4_mes12_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    adev->mes.initialized = false;
    adev->mes.mapped_queues_mask = 0u;

    /* P0-3: MES sched-pipe unmap + engine disable MMIO first (no-op once
     * device_lost is set); the frees below only run afterwards. */
    rdna4_mes12_quiesce(adev);

    rdna4_mes_free_ring(adev, &adev->mes.kiq_ring);
    rdna4_mes_free_ring(adev, &adev->mes.sched_ring);

    if (adev->mes.shared_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &adev->mes.shared_buf);
        rdna4_dma_free_guarded(adev, &adev->mes.shared_buf);
    }
    if (adev->mes.event_log_buf.cpu_addr) {
        rdna4_gmc12_gart_unmap(adev, &adev->mes.event_log_buf);
        rdna4_dma_free_guarded(adev, &adev->mes.event_log_buf);
    }
    if (adev->mes.lock) {
        rdna4_mutex_destroy(adev->mes.lock);
        adev->mes.lock = NULL;
    }

    RDNA4_INFO("mes12: shutdown complete\n");
}

extern "C" int rdna4_mes12_add_queue(struct rdna4_device *adev,
                                     struct rdna4_ring *ring,
                                     uint32_t vmid)
{
    if (!adev || !ring || !ring->mqd_buf.cpu_addr || !ring->wb_buf.cpu_addr)
        return RDNA4_ERR_INVAL;
    if (!adev->mes.initialized)
        return RDNA4_ERR_NODEV;

    (void)vmid;
    uint32_t slot = rdna4_mes_queue_slot_bit(ring);

    rdna4_mutex_lock(adev->mes.lock);

    union MESAPI__ADD_QUEUE *pkt =
        (union MESAPI__ADD_QUEUE *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                    RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    /*
     * Match mes_v12_0_map_legacy_queue() (mes_v12_0.c:782-816):
     * For map_legacy_kq = 1, leave user-queue process/gang/PTB fields zeroed
     * and populate only the legacy kernel queue fields.
     */
    pkt->header.type     = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode   = MES_SCH_API_ADD_QUEUE;
    pkt->header.dwsize   = API_FRAME_SIZE_IN_DWORDS;

    /*
     * GC 12.0.0 compute rings distribute across MEC1 pipes 0..1, queues 0..1
     * (ring 0 -> p0q0, ring 1 -> p1q0, ring 2 -> p0q1, ring 3 -> p1q1;
     * matching gfx_v12_0.c:1549-1555 and disjoint from compute_hqd_mask=0x0C).
     */
    if (ring->ip_type == RDNA4_HW_IP_COMPUTE) {
        pkt->pipe_id  = ring->instance & 1u;
        pkt->queue_id = ring->instance >> 1;
    } else if (ring->ip_type == RDNA4_HW_IP_DMA) {
        pkt->pipe_id  = ring->instance;
        pkt->queue_id = ring->ring_index;
    } else {
        pkt->pipe_id  = 0u;
        pkt->queue_id = ring->ring_index;
    }
    pkt->doorbell_offset = ring->doorbell_index << 1;
    pkt->mqd_addr        = ring->mqd_buf.gpu_addr;
    pkt->wptr_addr       = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;
    pkt->queue_type      = rdna4_mes_queue_type(ring->ip_type);
    pkt->map_legacy_kq   = 1u;

    int rc = rdna4_mes_submit_and_poll(
        adev, &adev->mes.sched_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__ADD_QUEUE, api_status));

    if (rc == RDNA4_OK) {
        adev->mes.mapped_queues_mask |= (1u << slot);
        ring->ready = true;
        RDNA4_DBG("mes12: mapped legacy queue '%s' (type=%u, db=0x%x, mqd=0x%llx)\n",
                  ring->name ? ring->name : "unknown",
                  (unsigned)pkt->queue_type,
                  ring->doorbell_index,
                  (unsigned long long)ring->mqd_buf.gpu_addr);
    }

    rdna4_mutex_unlock(adev->mes.lock);
    return rc;
}

extern "C" int rdna4_mes12_remove_queue(struct rdna4_device *adev,
                                        struct rdna4_ring *ring)
{
    if (!adev || !ring)
        return RDNA4_ERR_INVAL;
    if (!adev->mes.initialized) {
        ring->ready = false;
        return RDNA4_OK;
    }

    uint32_t slot = rdna4_mes_queue_slot_bit(ring);

    rdna4_mutex_lock(adev->mes.lock);

    union MESAPI__REMOVE_QUEUE *pkt =
        (union MESAPI__REMOVE_QUEUE *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                       RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    /* Match mes_v12_0_unmap_legacy_queue() (mes_v12_0.c:818-856) */
    pkt->header.type         = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode       = MES_SCH_API_REMOVE_QUEUE;
    pkt->header.dwsize       = API_FRAME_SIZE_IN_DWORDS;
    pkt->doorbell_offset     = ring->doorbell_index << 1;
    pkt->gang_context_addr   = 0ULL;
    pkt->unmap_legacy_queue  = 1u;
    if (ring->ip_type == RDNA4_HW_IP_COMPUTE) {
        pkt->pipe_id  = ring->instance & 1u;
        pkt->queue_id = ring->instance >> 1;
    } else if (ring->ip_type == RDNA4_HW_IP_DMA) {
        pkt->pipe_id  = ring->instance;
        pkt->queue_id = ring->ring_index;
    } else {
        pkt->pipe_id  = 0u;
        pkt->queue_id = ring->ring_index;
    }
    pkt->queue_type          = rdna4_mes_queue_type(ring->ip_type);

    int rc = rdna4_mes_submit_and_poll(
        adev, &adev->mes.sched_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__REMOVE_QUEUE, api_status));

    adev->mes.mapped_queues_mask &= ~(1u << slot);
    ring->ready = false;

    rdna4_mutex_unlock(adev->mes.lock);
    return rc;
}

extern "C" int rdna4_mes12_reset_queue(struct rdna4_device *adev,
                                       struct rdna4_ring *ring)
{
    if (!adev || !ring)
        return RDNA4_ERR_INVAL;
    if (!adev->mes.initialized)
        return RDNA4_ERR_NODEV;

    rdna4_mutex_lock(adev->mes.lock);

    union MESAPI__RESET *pkt =
        (union MESAPI__RESET *)((uint8_t *)adev->mes.shared_buf.cpu_addr +
                                RDNA4_MES_OFF_PKT_STAGING);
    memset(pkt, 0, sizeof(*pkt));

    /* Match mes_v12_0_reset_hw_queue() (mes_v12_0.c:1215-1231) */
    pkt->header.type   = MES_API_TYPE_SCHEDULER;
    pkt->header.opcode = MES_SCH_API_RESET;
    pkt->header.dwsize = API_FRAME_SIZE_IN_DWORDS;
    pkt->queue_type    = rdna4_mes_queue_type(ring->ip_type);
    pkt->timestamp     = rdna4_time_ns();

    if (ring->ip_type == RDNA4_HW_IP_GFX) {
        pkt->reset_legacy_gfx   = 1u;
        pkt->pipe_id_lp         = 0u;
        pkt->queue_id_lp        = ring->ring_index;
        pkt->mqd_mc_addr_lp     = ring->mqd_buf.gpu_addr;
        pkt->doorbell_offset_lp = ring->doorbell_index << 1;
        pkt->wptr_addr_lp       = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;
        pkt->vmid_id_lp         = 0u;
    } else {
        pkt->reset_queue_only   = 1u;
        pkt->doorbell_offset    = ring->doorbell_index << 1;
    }

    int rc = rdna4_mes_submit_and_poll(
        adev, &adev->mes.sched_ring, pkt->max_dwords_in_api,
        offsetof(union MESAPI__RESET, api_status));

    rdna4_mutex_unlock(adev->mes.lock);
    return rc;
}
