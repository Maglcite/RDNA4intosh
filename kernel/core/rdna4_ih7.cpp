/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * OSSSYS / IH 7.0.0 Interrupt Handler for Navi 44 (GFX1200):
 * - 64 KiB primary IV ring 0 (2048 x 32-byte entries) + uncached wptr writeback
 * - GFX/Compute EOP fence IRQ dispatch
 * - SDMA 7.0.0 trap/fence IRQ dispatch
 * - GFXHUB 12.0 & MMHUB 4.1.0 VM fault decoding + client ID table
 * - DCN 4.0.1 VBLANK / flip IRQ dispatch
 *
 * Register programming sequences and client ID tables derived from upstream
 * Linux amdgpu ({ih_v7_0,gmc_v12_0,gfxhub_v12_0,mmhub_v4_1_0,nbif_v6_3_1}.c,
 * Copyright Advanced Micro Devices, Inc., MIT).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/ih_7_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"

/* =========================================================================
 * Constants
 * ========================================================================= */
#define RDNA4_IH7_RING0_BYTES             (64u * 1024u) /* 64 KiB = 2048 x 32-byte IVs */
#define RDNA4_IH7_RING0_RB_SIZE_LOG2_DW   14u           /* log2(65536 / 4) = 14 */
#define RDNA4_IH7_MAX_IVS_PER_CALL        (RDNA4_IH7_RING0_BYTES / RDNA4_IH_IV_ENTRY_BYTES)
#define RDNA4_IH7_DOORBELL_DWORD_IDX      ((uint32_t)RDNA4_DOORBELL_IH << 1)

/* GFXHUB 12.0 UTCL2 client ID names (from gfxhub_v12_0.c, MIT) */
static const char *const k_gfxhub_client_ids[] = {
    "CB",
    "DB",
    "GE1",
    "GE2",
    "CPF",
    "CPC",
    "CPG",
    "RLC",
    "TCP",
    "SQC (inst)",
    "SQC (data)",
    "SQG/PC/SC",
    "Reserved",
    "SDMA0",
    "SDMA1",
    "GCR",
    "Reserved",
    "Reserved",
    "WGS",
    "DSM",
    "PA"
};

/* MMHUB 4.1.0 client ID lookup helper (from mmhub_v4_1_0.c, MIT) */
static const char *ih7_mmhub_client_name(uint32_t cid, uint32_t rw)
{
    if (rw == 0u) {
        switch (cid) {
        case 0u:  return "VMC";
        case 4u:  return "DCEDMC";
        case 6u:  return "MP0";
        case 7u:  return "MP1";
        case 8u:  return "MPIO";
        case 16u: return "LSDMA";
        case 17u: return "JPEG";
        case 19u: return "VCNU";
        case 22u: return "VSCH";
        case 23u: return "HDP";
        case 55u: return "VCNRD";
        default:  return "unknown";
        }
    } else {
        switch (cid) {
        case 3u:  return "DCEDWB";
        case 4u:  return "DCEDMC";
        case 6u:  return "MP0";
        case 7u:  return "MP1";
        case 8u:  return "MPIO";
        case 10u: return "DBGU0";
        case 11u: return "DBGU1";
        case 12u: return "DBGUNBIO";
        case 14u: return "XDP";
        case 15u: return "OSSSYS";
        case 16u: return "LSDMA";
        case 17u: return "JPEG";
        case 18u: return "VCNWR";
        case 19u: return "VCNU";
        case 22u: return "VSCH";
        case 23u: return "HDP";
        default:  return "unknown";
        }
    }
}

/* =========================================================================
 * Internal Helpers
 * ========================================================================= */
static void ih7_program_nbif_ih_control(struct rdna4_device *adev, bool enable_doorbell)
{
    enum rdna4_hwip nbio_ip;
    uint32_t tmp;

    if (adev->reg_offset[RDNA4_NBIO_HWIP][0][regBIF_BX0_INTERRUPT_CNTL_BASE_IDX] != 0u)
        nbio_ip = RDNA4_NBIO_HWIP;
    else if (adev->reg_offset[RDNA4_NBIF_HWIP][0][regBIF_BX0_INTERRUPT_CNTL_BASE_IDX] != 0u)
        nbio_ip = RDNA4_NBIF_HWIP;
    else
        return;

    /* NBIF interrupt control (matches nbif_v6_3_1_ih_control:327 using dummy_page_addr) */
    uint64_t dummy_pa = (adev->gmc.dummy_page.dma_addr != 0ULL)
                            ? adev->gmc.dummy_page.dma_addr
                            : adev->ih.wptr_buf.dma_addr;
    WREG32_SOC24(adev, nbio_ip, 0, regBIF_BX0_INTERRUPT_CNTL2,
                 (uint32_t)(dummy_pa >> 8));

    tmp = RREG32_SOC24(adev, nbio_ip, 0, regBIF_BX0_INTERRUPT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, BIF_BX0_INTERRUPT_CNTL, IH_DUMMY_RD_OVERRIDE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, BIF_BX0_INTERRUPT_CNTL, IH_REQ_NONSNOOP_EN, 0u);
    WREG32_SOC24(adev, nbio_ip, 0, regBIF_BX0_INTERRUPT_CNTL, tmp);

    /* NBIF S2A doorbell port 1 range for IH (matches nbif_v6_3_1_ih_doorbell_range) */
    tmp = RREG32_SOC24(adev, nbio_ip, 0, regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL);
    if (enable_doorbell) {
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_ENABLE, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_AWID, 0u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_RANGE_OFFSET,
                                  RDNA4_IH7_DOORBELL_DWORD_IDX);
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_RANGE_SIZE, 8u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_AWADDR_31_28_VALUE, 0u);
    } else {
        tmp = RDNA4_REG_SET_FIELD(tmp, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                                  S2A_DOORBELL_PORT1_RANGE_SIZE, 0u);
    }
    WREG32_SOC24(adev, nbio_ip, 0, regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL, tmp);
}

static void ih7_toggle_ring0(struct rdna4_device *adev, bool enable)
{
    uint32_t tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL);

    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, RB_ENABLE, enable ? 1u : 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, ENABLE_INTR, enable ? 1u : 0u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL, tmp);

    if (!enable) {
        WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_RPTR, 0u);
        WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_WPTR, 0u);
        adev->ih.rptr = 0u;
    }
}

static uint32_t ih7_get_wptr_locked(struct rdna4_device *adev)
{
    uint32_t ptr_mask = adev->ih.ring_size_bytes - 1u;
    uint32_t wptr;

    rdna4_dma_sync_for_cpu(&adev->ih.wptr_buf);
    rdna4_rmb();

    wptr = *(volatile uint32_t *)adev->ih.wptr_buf.cpu_addr;

    if (!RDNA4_REG_GET_FIELD(wptr, IH_RB_WPTR, RB_OVERFLOW))
        return wptr & ptr_mask;

    /* Confirm overflow via hardware register & recover per ih_v7_0_get_wptr */
    wptr = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_WPTR);
    if (!RDNA4_REG_GET_FIELD(wptr, IH_RB_WPTR, RB_OVERFLOW))
        return wptr & ptr_mask;

    wptr = RDNA4_REG_SET_FIELD(wptr, IH_RB_WPTR, RB_OVERFLOW, 0u);
    uint32_t next_rptr = (wptr + RDNA4_IH_IV_ENTRY_BYTES) & ptr_mask;
    RDNA4_WARN("ih7: IV ring 0 overflow (wptr=0x%08x, old_rptr=0x%08x, new_rptr=0x%08x)\n",
               wptr, adev->ih.rptr, next_rptr);
    adev->ih.rptr = next_rptr;

    /* Pulse WPTR_OVERFLOW_CLEAR = 1 then 0 */
    uint32_t cntl = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL);
    cntl = RDNA4_REG_SET_FIELD(cntl, IH_RB_CNTL, WPTR_OVERFLOW_CLEAR, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL, cntl);
    cntl = RDNA4_REG_SET_FIELD(cntl, IH_RB_CNTL, WPTR_OVERFLOW_CLEAR, 0u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL, cntl);

    return wptr & ptr_mask;
}

static void ih7_set_rptr_locked(struct rdna4_device *adev)
{
    uint32_t rptr = adev->ih.rptr;

    if (adev->bus.doorbell_write32 && !adev->device_lost) {
        rdna4_wmb();
        adev->bus.doorbell_write32(adev->bus.ctx, RDNA4_IH7_DOORBELL_DWORD_IDX, rptr);
    } else {
        WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_RPTR, rptr);
    }
}

static void ih7_handle_vm_fault(struct rdna4_device *adev,
                                const struct rdna4_ih_iv_entry *iv)
{
    uint32_t client_id = RDNA4_IV_CLIENT_ID(iv->dw[0]);
    uint32_t src_id    = RDNA4_IV_SRC_ID(iv->dw[0]);
    uint32_t ring_id   = RDNA4_IV_RING_ID(iv->dw[0]);
    uint32_t vmid      = RDNA4_IV_VMID(iv->dw[0]);
    uint32_t vmid_src  = RDNA4_IV_VMID_SRC(iv->dw[0]);
    uint32_t pasid     = RDNA4_IV_PASID(iv->dw[3]);
    uint32_t src_data0 = RDNA4_IV_SRC_DATA(iv, 0u);
    uint32_t src_data1 = RDNA4_IV_SRC_DATA(iv, 1u);
    bool is_mmhub      = (client_id == SOC21_IH_CLIENTID_VMC) || (vmid_src != 0u);
    uint64_t fault_addr;
    uint32_t status;
    uint32_t cid;
    uint32_t rw;
    const char *cid_name;

    /* 48-bit faulting page address from IV src_data[0..1] (per gmc_v12_0.c) */
    fault_addr = ((uint64_t)src_data0 << 12) |
                 (((uint64_t)src_data1 & 0xFULL) << 44);

    if (is_mmhub) {
        status = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_STATUS_LO32);
        /* Clear latched fault status */
        uint32_t cntl = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL);
        cntl = RDNA4_REG_SET_FIELD(cntl, MMVM_L2_PROTECTION_FAULT_CNTL,
                                   CLEAR_PROTECTION_FAULT_STATUS_ADDR, 1u);
        WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL, cntl);

        cid = RDNA4_REG_GET_FIELD(status, MMVM_L2_PROTECTION_FAULT_STATUS_LO32, CID);
        rw  = RDNA4_REG_GET_FIELD(status, MMVM_L2_PROTECTION_FAULT_STATUS_LO32, RW);
        cid_name = ih7_mmhub_client_name(cid, rw);
    } else {
        /* Dummy read required on GFXHUB fast GRBM interface before reading status */
        (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_STATUS_LO32);
        status = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_STATUS_LO32);

        uint32_t cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL);
        cntl = RDNA4_REG_SET_FIELD(cntl, GCVM_L2_PROTECTION_FAULT_CNTL,
                                   CLEAR_PROTECTION_FAULT_STATUS_ADDR, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL, cntl);

        cid = RDNA4_REG_GET_FIELD(status, GCVM_L2_PROTECTION_FAULT_STATUS_LO32, CID);
        rw  = RDNA4_REG_GET_FIELD(status, GCVM_L2_PROTECTION_FAULT_STATUS_LO32, RW);
        cid_name = (cid < RDNA4_ARRAY_SIZE(k_gfxhub_client_ids))
                       ? k_gfxhub_client_ids[cid]
                       : "unknown";
    }

    /* Record fault diagnostics into both GMC and debug stats */
    adev->gmc.last_fault_addr     = fault_addr;
    adev->gmc.last_fault_status   = status;
    adev->gmc.total_vm_faults++;

    adev->stats.last_vm_fault_addr   = fault_addr;
    adev->stats.last_vm_fault_status = status;
    __atomic_add_fetch(&adev->stats.total_vm_faults, 1ULL, __ATOMIC_RELAXED);

    adev->ih.vm_fault_irqs++;

    RDNA4_ERR("ih7: [%s] GPU VM fault: addr=0x%012llx vmid=%u pasid=%u client=%s(0x%x) "
              "rw=%s status=0x%08x (ih_cid=0x%x src_id=%u ring=%u)\n",
              is_mmhub ? "mmhub" : "gfxhub",
              (unsigned long long)fault_addr,
              vmid, pasid, cid_name, cid,
              rw ? "WRITE" : "READ",
              status, client_id, src_id, ring_id);
}

static void ih7_dispatch_iv(struct rdna4_device *adev,
                            const struct rdna4_ih_iv_entry *iv)
{
    uint32_t client_id = RDNA4_IV_CLIENT_ID(iv->dw[0]);
    uint32_t src_id    = RDNA4_IV_SRC_ID(iv->dw[0]);
    uint32_t ring_id   = RDNA4_IV_RING_ID(iv->dw[0]);

    switch (client_id) {
    /*
     * Per upstream gfx_v12_0.c:1484-1505 & sdma_v7_0.c:1310-1320:
     * - Real Navi 44 CP EOP / CP_GENERIC / CP error IVs arrive under
     *   SOC21_IH_CLIENTID_GRBM_CP (0x14).
     * - Real Navi 44 SDMA TRAP/FENCE & GFXHUB UTCL2 fault IVs (and host-sim
     *   synthetic CP EOP IVs) arrive under SOC21_IH_CLIENTID_GFX (0x0A).
     */
    case SOC21_IH_CLIENTID_GRBM_CP:
    case SOC21_IH_CLIENTID_GFX:
        switch (src_id) {
        case GFX_12_0_0__SRCID__CP_EOP_INTERRUPT:
        case GFX_12_0_0__SRCID__CP_GENERIC_INT: {
            /*
             * Decode CP EOP ring_id (matches gfx_v12_0_eop_irq):
             *   me_id    = (ring_id & 0x0C) >> 2
             *   pipe_id  = (ring_id & 0x03)
             *   queue_id = (ring_id & 0x70) >> 4
             * me_id == 0 -> GFX ring 0
             * me_id == 1..2 -> Compute ring (deterministic (pipe_id, queue_id) match)
             * me_id == 3 -> MES internal pipe (ignore)
             * Note: never pass IV src_data as a fence seqno; rdna4_sched_signal_fence()
             * reads the authoritative 64-bit writeback fence in memory.
             */
            uint32_t me_id    = (ring_id & 0x0Cu) >> 2;
            uint32_t pipe_id  = (ring_id & 0x03u);
            uint32_t queue_id = (ring_id & 0x70u) >> 4;

            adev->ih.gfx_eop_irqs++;

            if (me_id == 3u) {
                RDNA4_DBG("ih7: MES EOP notification (src_data0=0x%08x)\n",
                          RDNA4_IV_SRC_DATA(iv, 0u));
            } else if (me_id == 0u) {
                rdna4_sched_signal_fence(adev, RDNA4_HW_IP_GFX, 0u, 0ULL);
            } else if (me_id == 1u || me_id == 2u) {
                /*
                 * Deterministic mapping matching both real GFX12 MEC1 queue layout
                 * (pipe_id = inst & 1, queue_id = inst >> 1 -> inst = (queue_id << 1) | pipe_id)
                 * and sim_engines per-pipe compute rings (pipe_id = 0..3, queue_id = 0).
                 */
                if (pipe_id < 2u && queue_id < 2u) {
                    uint32_t inst = (queue_id << 1) | pipe_id;
                    rdna4_sched_signal_fence(adev, RDNA4_HW_IP_COMPUTE, inst, 0ULL);
                } else if (queue_id == 0u && pipe_id < RDNA4_NUM_COMPUTE_RINGS) {
                    rdna4_sched_signal_fence(adev, RDNA4_HW_IP_COMPUTE, pipe_id, 0ULL);
                } else {
                    RDNA4_DBG("ih7: ignoring unmatched compute EOP (me=%u pipe=%u q=%u)\n",
                              me_id, pipe_id, queue_id);
                }
            }
            break;
        }

        case GFX_12_0_0__SRCID__SDMA_TRAP:
        case GFX_12_0_0__SRCID__SDMA_FENCE: {
            /*
             * SDMA 7.0.0 places instance in bits [7:4] (per sdma_v7_0_process_trap_irq),
             * while simple harnesses may encode instance in bits [3:0].
             */
            uint32_t hi_inst = (ring_id & 0xF0u) >> 4;
            uint32_t lo_q    = (ring_id & 0x0Fu);
            uint32_t inst;

            if (hi_inst > 0u && hi_inst < RDNA4_NUM_SDMA_RINGS)
                inst = hi_inst;
            else if (lo_q < RDNA4_NUM_SDMA_RINGS)
                inst = lo_q;
            else
                inst = 0u;

            adev->ih.sdma_trap_irqs++;
            rdna4_sched_signal_fence(adev, RDNA4_HW_IP_DMA, inst, 0ULL);
            break;
        }

        case GFX_12_0_0__SRCID__UTCL2_FAULT:
        case GFX_12_0_0__SRCID__SDMA_PAGE_FAULT:
        case GFX_12_0_0__SRCID__SDMA_VM_HOLE:
            ih7_handle_vm_fault(adev, iv);
            break;

        case GFX_12_0_0__SRCID__CP_BAD_OPCODE_ERROR:
        case GFX_12_0_0__SRCID__CP_PRIV_REG_FAULT:
        case GFX_12_0_0__SRCID__CP_PRIV_INSTR_FAULT:
        case GFX_12_0_0__SRCID__CP_GPF:
        case GFX_12_0_0__SRCID__SDMA_DOORBELL_INVALID:
        case GFX_12_0_0__SRCID__SDMA_QUEUE_HANG:
            RDNA4_ERR("ih7: HW engine error IRQ (cid=0x%x src_id=%u ring_id=0x%x vmid=%u data0=0x%08x data1=0x%08x)\n",
                      client_id, src_id, ring_id, RDNA4_IV_VMID(iv->dw[0]),
                      RDNA4_IV_SRC_DATA(iv, 0u), RDNA4_IV_SRC_DATA(iv, 1u));
            break;

        default:
            RDNA4_DBG("ih7: unhandled GFX/CP IRQ (cid=0x%x src_id=%u ring_id=0x%x)\n",
                      client_id, src_id, ring_id);
            break;
        }
        break;

    case SOC21_IH_CLIENTID_VMC:
    case SOC21_IH_CLIENTID_UTCL2:
        ih7_handle_vm_fault(adev, iv);
        break;

    case SOC21_IH_CLIENTID_DCN:
        switch (src_id) {
        case DCN_1_0__SRCID__DC_D1_OTG_VSTARTUP:
        case DCN_1_0__SRCID__DC_D2_OTG_VSTARTUP:
        case DCN_1_0__SRCID__DC_D3_OTG_VSTARTUP:
        case DCN_1_0__SRCID__DC_D4_OTG_VSTARTUP:
        case DCN_1_0__SRCID__OTG1_VERTICAL_INTERRUPT0_CONTROL:
        case DCN_1_0__SRCID__OTG2_VERTICAL_INTERRUPT0_CONTROL:
        case DCN_1_0__SRCID__OTG3_VERTICAL_INTERRUPT0_CONTROL:
        case DCN_1_0__SRCID__OTG4_VERTICAL_INTERRUPT0_CONTROL:
        case DCN_1_0__SRCID__HUBP0_FLIP_INTERRUPT:
        case DCN_1_0__SRCID__HUBP1_FLIP_INTERRUPT:
        case DCN_1_0__SRCID__HUBP2_FLIP_INTERRUPT:
        case DCN_1_0__SRCID__HUBP3_FLIP_INTERRUPT:
            adev->ih.dcn_vblank_irqs++;
            rdna4_dcn401_handle_vblank_irq(adev);
            break;
        default:
            RDNA4_DBG("ih7: unhandled DCN IRQ (src_id=%u)\n", src_id);
            break;
        }
        break;

    default:
        RDNA4_DBG("ih7: unhandled IRQ (client_id=0x%x src_id=%u ring_id=0x%x)\n",
                  client_id, src_id, ring_id);
        break;
    }
}

/* =========================================================================
 * Public IH 7.0.0 API
 * ========================================================================= */
int rdna4_ih7_init(struct rdna4_device *adev)
{
    uint64_t rb_addr;
    uint64_t wptr_dma;
    uint32_t tmp;
    bool use_bus_addr;
    int r;

    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->ih.initialized)
        return RDNA4_OK;

    adev->ih.lock = rdna4_spinlock_create();
    if (!adev->ih.lock)
        return RDNA4_ERR_NOMEM;

    /* 1. Allocate 64 KiB primary IV ring 0 in uncached coherent host DMA memory */
    r = rdna4_dma_alloc(&adev->ih.ring0_buf, RDNA4_IH7_RING0_BYTES, RDNA4_PAGE_SIZE,
                        RDNA4_DMA_UNCACHED | RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO);
    if (r != RDNA4_OK) {
        RDNA4_ERR("ih7: failed to allocate 64 KiB IV ring 0 (err=%d)\n", r);
        rdna4_spinlock_destroy(adev->ih.lock);
        adev->ih.lock = NULL;
        return r;
    }

    /* 2. Allocate 4 KiB uncached wptr writeback buffer */
    r = rdna4_dma_alloc(&adev->ih.wptr_buf, RDNA4_PAGE_SIZE, RDNA4_PAGE_SIZE,
                        RDNA4_DMA_UNCACHED | RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO);
    if (r != RDNA4_OK) {
        RDNA4_ERR("ih7: failed to allocate wptr writeback buffer (err=%d)\n", r);
        rdna4_dma_free(&adev->ih.ring0_buf);
        rdna4_spinlock_destroy(adev->ih.lock);
        adev->ih.lock = NULL;
        return r;
    }

    /* Register buffers with simulator if active */
    if (adev->bus.sim_register_dma) {
        if (adev->ih.ring0_buf.dma_addr && adev->ih.ring0_buf.cpu_addr) {
            adev->bus.sim_register_dma(adev->bus.ctx,
                                       adev->ih.ring0_buf.dma_addr,
                                       adev->ih.ring0_buf.cpu_addr,
                                       adev->ih.ring0_buf.size);
        }
        if (adev->ih.wptr_buf.dma_addr && adev->ih.wptr_buf.cpu_addr) {
            adev->bus.sim_register_dma(adev->bus.ctx,
                                       adev->ih.wptr_buf.dma_addr,
                                       adev->ih.wptr_buf.cpu_addr,
                                       adev->ih.wptr_buf.size);
        }
    }

    adev->ih.ring_size_bytes = RDNA4_IH7_RING0_BYTES;
    adev->ih.rptr            = 0u;
    adev->ih.total_irqs      = 0ULL;
    adev->ih.gfx_eop_irqs    = 0ULL;
    adev->ih.sdma_trap_irqs  = 0ULL;
    adev->ih.vm_fault_irqs   = 0ULL;
    adev->ih.dcn_vblank_irqs = 0ULL;

    /*
     * On real hardware with PSP boot + GMC initialized, map both ring 0 and
     * wptr_buf into GART (MC_SPACE = 4, VMID = 0, MTYPE_UC) matching
     * ih_v7_0_sw_init / amdgpu_ih.c:88-102; under host simulation or early init
     * before GMC, use physical bus DMA addresses (MC_SPACE = 2).
     */
    use_bus_addr = (adev->is_simulated || !adev->gmc.initialized);
    if (!use_bus_addr) {
        uint64_t gart_flags = AMDGPU_PTE_VALID |
                              AMDGPU_PTE_SYSTEM |
                              AMDGPU_PTE_SNOOPED |
                              AMDGPU_PTE_READABLE |
                              AMDGPU_PTE_WRITEABLE |
                              AMDGPU_PTE_MTYPE_UC |
                              AMDGPU_PTE_IS_PTE;
        r = rdna4_gmc12_gart_map(adev, &adev->ih.ring0_buf, gart_flags);
        if (r != RDNA4_OK) {
            RDNA4_WARN("ih7: GART map of ring 0 failed (err=%d), falling back to bus DMA addr\n", r);
            use_bus_addr = true;
        } else {
            r = rdna4_gmc12_gart_map(adev, &adev->ih.wptr_buf, gart_flags);
            if (r != RDNA4_OK) {
                RDNA4_WARN("ih7: GART map of wptr_buf failed (err=%d), falling back to bus DMA addr\n", r);
                rdna4_gmc12_gart_unmap(adev, &adev->ih.ring0_buf);
                use_bus_addr = true;
            }
        }
    }

    rb_addr  = use_bus_addr ? adev->ih.ring0_buf.dma_addr : adev->ih.ring0_buf.gpu_addr;
    wptr_dma = use_bus_addr ? adev->ih.wptr_buf.dma_addr  : adev->ih.wptr_buf.gpu_addr;

    /* 3. Disable ring 0 interrupts before programming */
    ih7_toggle_ring0(adev, false);
    ih7_program_nbif_ih_control(adev, true);

    if (use_bus_addr) {
        tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CHICKEN);
        tmp = RDNA4_REG_SET_FIELD(tmp, IH_CHICKEN, MC_SPACE_GPA_ENABLE, 1u);
        WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CHICKEN, tmp);
    }

    /* 4. Program ring 0 base address ([39:8] in BASE, [47:40] in BASE_HI) */
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_BASE,
                 (uint32_t)(rb_addr >> 8));
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_BASE_HI,
                 (uint32_t)((rb_addr >> 40) & IH_RB_BASE_HI__ADDR_MASK));

    /* 5. Program IH_RB_CNTL (ring size, MC_SPACE, snoop, wptr writeback, overflow) */
    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, MC_SPACE, use_bus_addr ? 2u : 4u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, WPTR_OVERFLOW_CLEAR, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, WPTR_OVERFLOW_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, RB_SIZE, RDNA4_IH7_RING0_RB_SIZE_LOG2_DW);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, WPTR_WRITEBACK_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, MC_SNOOP, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, MC_RO, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, MC_VMID, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, RPTR_REARM, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL, tmp);

    /* 6. Program WPTR writeback physical address */
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_WPTR_ADDR_LO,
                 (uint32_t)(wptr_dma & 0xFFFFFFFFULL));
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_WPTR_ADDR_HI,
                 (uint32_t)((wptr_dma >> 32) & IH_RB_WPTR_ADDR_HI__ADDR_MASK));

    /* 7. Zero WPTR / RPTR and writeback slot */
    *(volatile uint32_t *)adev->ih.wptr_buf.cpu_addr = 0u;
    rdna4_dma_sync_for_device(&adev->ih.wptr_buf);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_WPTR, 0u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_RPTR, 0u);

    /* 8. Enable IH doorbell RPTR */
    tmp = 0u;
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_DOORBELL_RPTR, OFFSET, RDNA4_IH7_DOORBELL_DWORD_IDX);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_DOORBELL_RPTR, ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_DOORBELL_RPTR, tmp);

    /* 9. Storm / flood mitigation (matches ih_v7_0_irq_init) */
    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_STORM_CLIENT_LIST_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_STORM_CLIENT_LIST_CNTL, CLIENT18_IS_STORM_CLIENT, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_STORM_CLIENT_LIST_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_INT_FLOOD_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_INT_FLOOD_CNTL, FLOOD_CNTL_ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_INT_FLOOD_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_MSI_STORM_CTRL);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_MSI_STORM_CTRL, DELAY, 3u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_MSI_STORM_CTRL, tmp);

    /* 10. Enable IH ring 0 & interrupt generation (RB_ENABLE | ENABLE_INTR) */
    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, WPTR_OVERFLOW_CLEAR, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, RB_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_RB_CNTL, ENABLE_INTR, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_RB_CNTL, tmp);

    /* Enable self-interrupt force WPTR update timeout */
    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_CNTL2, SELF_IV_FORCE_WPTR_UPDATE_TIMEOUT, 8u);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_CNTL2, SELF_IV_FORCE_WPTR_UPDATE_ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CNTL2, tmp);

    adev->ih.initialized = true;

    RDNA4_INFO("ih7: initialized 64 KiB IV ring 0 (addr=0x%012llx %s, wptr_pa=0x%012llx, db=0x%x)\n",
               (unsigned long long)rb_addr,
               use_bus_addr ? "bus" : "gart",
               (unsigned long long)wptr_dma,
               RDNA4_IH7_DOORBELL_DWORD_IDX);

    return RDNA4_OK;
}

void rdna4_ih7_quiesce(struct rdna4_device *adev)
{
    uint32_t tmp;

    if (!adev || !adev->ih.initialized)
        return;

    /* Disable self-interrupt force WPTR update and ring 0 interrupts */
    tmp = RREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, IH_CNTL2, SELF_IV_FORCE_WPTR_UPDATE_ENABLE, 0u);
    WREG32_SOC24(adev, RDNA4_OSSSYS_HWIP, 0, regIH_CNTL2, tmp);

    ih7_toggle_ring0(adev, false);
    ih7_program_nbif_ih_control(adev, false);

    if (!adev->is_simulated)
        rdna4_udelay(1000u);
}

void rdna4_ih7_fini(struct rdna4_device *adev)
{
    if (!adev || !adev->ih.initialized)
        return;

    /* P0-3: disable IH ring + NBIF interrupt routing before the IV ring is freed */
    rdna4_ih7_quiesce(adev);

    if (adev->ih.wptr_buf.gpu_addr != 0ULL && adev->gmc.initialized)
        rdna4_gmc12_gart_unmap(adev, &adev->ih.wptr_buf);
    if (adev->ih.ring0_buf.gpu_addr != 0ULL && adev->gmc.initialized)
        rdna4_gmc12_gart_unmap(adev, &adev->ih.ring0_buf);

    if (adev->bus.sim_unregister_dma) {
        if (adev->ih.ring0_buf.dma_addr)
            adev->bus.sim_unregister_dma(adev->bus.ctx, adev->ih.ring0_buf.dma_addr);
        if (adev->ih.wptr_buf.dma_addr)
            adev->bus.sim_unregister_dma(adev->bus.ctx, adev->ih.wptr_buf.dma_addr);
    }

    rdna4_dma_free_guarded(adev, &adev->ih.wptr_buf);
    rdna4_dma_free_guarded(adev, &adev->ih.ring0_buf);

    if (adev->ih.lock) {
        rdna4_spinlock_destroy(adev->ih.lock);
        adev->ih.lock = NULL;
    }

    adev->ih.initialized = false;
}

uint32_t rdna4_ih7_process_irqs(struct rdna4_device *adev)
{
    uint32_t handled = 0u;
    uint32_t ptr_mask;

    if (!adev || !adev->ih.initialized || adev->device_lost)
        return 0u;

    ptr_mask = adev->ih.ring_size_bytes - 1u;

    while (handled < RDNA4_IH7_MAX_IVS_PER_CALL) {
        struct rdna4_ih_iv_entry iv;
        uint32_t wptr;
        uint32_t rptr;
        const volatile uint32_t *entry_ptr;

        rdna4_spinlock_lock(adev->ih.lock);

        wptr = ih7_get_wptr_locked(adev);
        rptr = adev->ih.rptr & ptr_mask;

        if (rptr == wptr) {
            rdna4_spinlock_unlock(adev->ih.lock);
            break;
        }

        rdna4_dma_sync_for_cpu(&adev->ih.ring0_buf);
        rdna4_rmb();

        entry_ptr = (const volatile uint32_t *)((const uint8_t *)adev->ih.ring0_buf.cpu_addr + rptr);
        for (uint32_t d = 0u; d < RDNA4_IH_IV_ENTRY_DWORDS; d++)
            iv.dw[d] = entry_ptr[d];

        rptr = (rptr + RDNA4_IH_IV_ENTRY_BYTES) & ptr_mask;
        adev->ih.rptr = rptr;
        adev->ih.total_irqs++;
        __atomic_add_fetch(&adev->stats.total_irqs, 1ULL, __ATOMIC_RELAXED);

        rdna4_spinlock_unlock(adev->ih.lock);

        /* Dispatch outside ih.lock to avoid lock-ordering hazards with scheduler/DCN */
        ih7_dispatch_iv(adev, &iv);
        handled++;
    }

    /*
     * Always commit the authoritative adev->ih.rptr under adev->ih.lock
     * (even when handled == 0) so concurrent drains cannot regress HW RPTR
     * and RPTR_REARM=1 is guaranteed to re-arm MSI delivery.
     */
    rdna4_spinlock_lock(adev->ih.lock);
    ih7_set_rptr_locked(adev);
    rdna4_spinlock_unlock(adev->ih.lock);

    return handled;
}
