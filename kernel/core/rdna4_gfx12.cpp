/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * GC 12.0.0 (Navi 44 / GFX1200 / RDNA 4) graphics and async compute engine
 * initialization, golden register sequences, hardware topology readout,
 * and primary GFX + 4x Async Compute ring / MQD setup.
 *
 * Register programming sequences derived from upstream Linux amdgpu
 * drivers/gpu/drm/amd/amdgpu/gfx_v12_0.c (MIT License, Copyright AMD).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/gc_12_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/pm4_gfx12.h"
#include "hw/mes_v12_api.h"
#include "hw/amd_ucode_hdr.h"

/* Ring buffer sizes */
#define RDNA4_GFX_RING_SIZE_BYTES       (64u * 1024u)   /* 64 KiB = 16,384 dwords */
#define RDNA4_GFX_RING_SIZE_DW          (RDNA4_GFX_RING_SIZE_BYTES / 4u)
#define RDNA4_COMPUTE_RING_SIZE_BYTES   (32u * 1024u)   /* 32 KiB = 8,192 dwords */
#define RDNA4_COMPUTE_RING_SIZE_DW      (RDNA4_COMPUTE_RING_SIZE_BYTES / 4u)
#define RDNA4_MQD_BUF_SIZE_BYTES        4096u
#define RDNA4_EOP_BUF_SIZE_BYTES        4096u
#define RDNA4_WB_BUF_SIZE_BYTES         4096u

/* Shared writeback page layout (64-byte cacheline aligned, MTYPE_UC) */
#define RDNA4_WB_RPTR_OFFSET            0x000u
#define RDNA4_WB_WPTR_OFFSET            0x040u
#define RDNA4_WB_FENCE_OFFSET           0x080u

/* Standard GART PTE flag sets for GFX12 (upstream gmc_v12_0.c unconditionally sets EXECUTABLE) */
#define RDNA4_GART_PTE_RW_NC \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | \
     AMDGPU_PTE_MTYPE_NC | AMDGPU_PTE_IS_PTE)

#define RDNA4_GART_PTE_RW_UC \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE | \
     AMDGPU_PTE_MTYPE_UC | AMDGPU_PTE_IS_PTE)

/* Navi 44 XT defaults (2 SE, 2 SH/SE, 8 CU/SH = 32 CUs, 8 RB pipes / 64 ROPs) */
#define RDNA4_NAVI44_DEFAULT_GB_ADDR_CONFIG   0x00000243u
#define RDNA4_NAVI44_NUM_SE                   2u
#define RDNA4_NAVI44_NUM_SH_PER_SE            2u
#define RDNA4_NAVI44_NUM_CU_PER_SH            8u
#define RDNA4_NAVI44_NUM_RB_PER_SE            4u
#define RDNA4_RS64_DEFAULT_START_ADDR         0x0007000000003000ULL

static inline uint32_t rdna4_ilog2_u32(uint32_t v)
{
    uint32_t r = 0;
    while (v > 1u) {
        v >>= 1;
        r++;
    }
    return r;
}

static inline uint32_t rdna4_popcount32(uint32_t v)
{
    uint32_t c = 0;
    while (v != 0u) {
        c += (v & 1u);
        v >>= 1;
    }
    return c;
}

static void rdna4_gfx12_grbm_select(struct rdna4_device *adev,
                                    uint32_t me, uint32_t pipe,
                                    uint32_t queue, uint32_t vmid)
{
    uint32_t val = 0;
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, PIPEID, pipe);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, MEID, me);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, VMID, vmid);
    val = RDNA4_REG_SET_FIELD(val, GRBM_GFX_CNTL, QUEUEID, queue);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL, val);
    /* Dummy read ensures GRBM index takes effect before subsequent MMIO */
    (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_CNTL);
}

static void rdna4_gfx12_select_se_sh(struct rdna4_device *adev,
                                     uint32_t se_num, uint32_t sh_num,
                                     uint32_t instance)
{
    uint32_t data = 0;

    if (instance == 0xFFFFFFFFu) {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   INSTANCE_BROADCAST_WRITES, 1u);
    } else {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   INSTANCE_INDEX, instance);
    }

    if (se_num == 0xFFFFFFFFu) {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   SE_BROADCAST_WRITES, 1u);
    } else {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   SE_INDEX, se_num);
    }

    if (sh_num == 0xFFFFFFFFu) {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   SA_BROADCAST_WRITES, 1u);
    } else {
        data = RDNA4_REG_SET_FIELD(data, GRBM_GFX_INDEX,
                                   SA_INDEX, sh_num);
    }

    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_INDEX, data);
    (void)RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_GFX_INDEX);
}

static void rdna4_gfx12_apply_golden_table(struct rdna4_device *adev,
                                           const struct rdna4_reg_golden *table,
                                           size_t count)
{
    for (size_t i = 0; i < count; i++) {
        const struct rdna4_reg_golden *g = &table[i];
        uint32_t addr = rdna4_reg_addr(adev, RDNA4_GC_HWIP, 0,
                                       g->base_idx, g->reg);
        uint32_t orig = rdna4_rreg32(adev, addr);
        if (orig == 0xFFFFFFFFu && adev->device_lost)
            return;
        uint32_t val = (orig & ~g->and_mask) | (g->or_value & g->and_mask);
        if (val != orig)
            rdna4_wreg32(adev, addr, val);
    }
}

static void rdna4_gfx12_wait_rlc_autoload(struct rdna4_device *adev)
{
    const uint32_t max_iters = adev->is_simulated ? 10u : 200000u;
    uint32_t cp_stat = 0u;
    uint32_t st = 0u;

    for (uint32_t i = 0; i < max_iters; i++) {
        cp_stat = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_STAT);
        st = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                          regRLC_RLCS_BOOTLOAD_STATUS);
        if ((cp_stat == 0xFFFFFFFFu || st == 0xFFFFFFFFu) && adev->device_lost)
            return;
        if (cp_stat == 0u &&
            (st & RLC_RLCS_BOOTLOAD_STATUS__BOOTLOAD_COMPLETE_MASK) != 0u) {
            RDNA4_DBG("gfx12: RLC autoload complete (status=0x%08x, cp_stat=0x%08x)\n",
                      st, cp_stat);
            return;
        }
        if (adev->is_simulated && cp_stat == 0u && st != 0u) {
            RDNA4_DBG("gfx12: sim RLC autoload ready (status=0x%08x)\n", st);
            return;
        }
        rdna4_udelay(1u);
    }

    if (!adev->is_simulated) {
        RDNA4_WARN("gfx12: RLC autoload timeout (RLC_RLCS_BOOTLOAD_STATUS=0x%08x, CP_STAT=0x%08x); continuing\n",
                   st, cp_stat);
    }
}

static uint64_t rdna4_gfx12_get_rs64_start_addr(const struct rdna4_device *adev,
                                                enum rdna4_fw_blob_id fw_id)
{
    const struct rdna4_fw_blob *blob = &adev->fw[fw_id];
    if (blob->valid && blob->data != NULL &&
        blob->size >= sizeof(struct gfx_firmware_header_v2_0) &&
        blob->hdr_ver_major == 2u) {
        const struct gfx_firmware_header_v2_0 *hdr =
            (const struct gfx_firmware_header_v2_0 *)blob->data;
        uint64_t addr = ((uint64_t)hdr->ucode_start_addr_hi << 32) |
                        (uint64_t)hdr->ucode_start_addr_lo;
        if (addr != 0ULL)
            return addr;
    }
    return RDNA4_RS64_DEFAULT_START_ADDR;
}

/*
 * Program RS64 PFP, ME, and MEC instruction start addresses and pulse pipe
 * resets so CP latches PRGRM_CNTR_START/_HI before unhalting.
 * Matches upstream Linux gfx_v12_0_config_gfx_rs64() (gfx_v12_0.c:2154-2237).
 */
static void rdna4_gfx12_config_gfx_rs64(struct rdna4_device *adev)
{
    uint64_t pfp_start = rdna4_gfx12_get_rs64_start_addr(adev, RDNA4_FW_GC_PFP) >> 2;
    uint64_t me_start  = rdna4_gfx12_get_rs64_start_addr(adev, RDNA4_FW_GC_ME)  >> 2;
    uint64_t mec_start = rdna4_gfx12_get_rs64_start_addr(adev, RDNA4_FW_GC_MEC) >> 2;
    uint32_t tmp;

    /* 1. Configure PFP program counter start addr across pipes 0..1 */
    for (uint32_t pipe_id = 0; pipe_id < 2u; pipe_id++) {
        rdna4_gfx12_grbm_select(adev, 0u, pipe_id, 0u, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_PFP_PRGRM_CNTR_START,
                     (uint32_t)(pfp_start & 0xFFFFFFFFULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_PFP_PRGRM_CNTR_START_HI,
                     (uint32_t)((pfp_start >> 32) & 0x3FFFFFFFu));
    }
    rdna4_gfx12_grbm_select(adev, 0u, 0u, 0u, 0u);

    /* Pulse PFP pipe 0/1 reset */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_PIPE0_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_PIPE1_RESET, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);

    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_PIPE0_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_PIPE1_RESET, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);

    /* 2. Configure ME program counter start addr across pipes 0..1 */
    for (uint32_t pipe_id = 0; pipe_id < 2u; pipe_id++) {
        rdna4_gfx12_grbm_select(adev, 0u, pipe_id, 0u, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_PRGRM_CNTR_START,
                     (uint32_t)(me_start & 0xFFFFFFFFULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_PRGRM_CNTR_START_HI,
                     (uint32_t)((me_start >> 32) & 0x3FFFFFFFu));
    }
    rdna4_gfx12_grbm_select(adev, 0u, 0u, 0u, 0u);

    /* Pulse ME pipe 0/1 reset */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_PIPE0_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_PIPE1_RESET, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);

    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_PIPE0_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_PIPE1_RESET, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);

    /* 3. Configure MEC RS64 program counter start addr across ME=1 pipes 0..3 */
    for (uint32_t pipe_id = 0; pipe_id < 4u; pipe_id++) {
        rdna4_gfx12_grbm_select(adev, 1u, pipe_id, 0u, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_PRGRM_CNTR_START,
                     (uint32_t)(mec_start & 0xFFFFFFFFULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_PRGRM_CNTR_START_HI,
                     (uint32_t)((mec_start >> 32) & 0x3FFFFFFFu));
    }
    rdna4_gfx12_grbm_select(adev, 0u, 0u, 0u, 0u);

    /* Pulse MEC pipe 0..3 reset */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_RESET, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL, tmp);

    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_RESET, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL, tmp);

    RDNA4_DBG("gfx12: RS64 PC start configured (pfp=0x%llx me=0x%llx mec=0x%llx)\n",
              (unsigned long long)(pfp_start << 2),
              (unsigned long long)(me_start << 2),
              (unsigned long long)(mec_start << 2));
}

static void rdna4_gfx12_init_imu_rlc_cp(struct rdna4_device *adev)
{
    uint32_t tmp;

    /* 1. Verify IMU reset control & scratch status */
    uint32_t imu_reset = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                      regGFX_IMU_GFX_RESET_CTRL);
    uint32_t imu_ctrl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                     regGFX_IMU_CORE_CTRL);
    uint32_t imu_scratch = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                        regGFX_IMU_SCRATCH_10);
    if ((imu_ctrl & GFX_IMU_CORE_CTRL__CRESET_MASK) != 0u && !adev->is_simulated) {
        /* Release IMU core from reset if still asserted */
        imu_ctrl = RDNA4_REG_SET_FIELD(imu_ctrl, GFX_IMU_CORE_CTRL, CRESET, 0u);
        imu_ctrl = RDNA4_REG_SET_FIELD(imu_ctrl, GFX_IMU_CORE_CTRL, CSTALL, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGFX_IMU_CORE_CTRL, imu_ctrl);
    }
    RDNA4_DBG("gfx12: IMU reset_ctrl=0x%08x core_ctrl=0x%08x scratch10=0x%08x\n",
              imu_reset, imu_ctrl, imu_scratch);

    /* 2. Enable RLC Save/Restore Machine (gfx_v12_0_rlc_resume / rlc_enable_srm) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_SRM_CNTL);
    tmp |= RLC_SRM_CNTL__AUTO_INCR_ADDR_MASK | RLC_SRM_CNTL__SRM_ENABLE_MASK;
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_SRM_CNTL, tmp);

    /* In PSP mode (gfx_v12_0_rlc_resume:2120-2125), RLC F32 is already started by PSP;
     * only write RLC_CNTL if it is not yet enabled (or in host simulator). */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CNTL);
    if (adev->is_simulated || !RDNA4_REG_GET_FIELD(tmp, RLC_CNTL, RLC_ENABLE_F32)) {
        tmp = RDNA4_REG_SET_FIELD(tmp, RLC_CNTL, RLC_ENABLE_F32, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CNTL, tmp);
    }

    /* 3. Program GRBM_CNTL read timeout = 0xFF (matches gfx_v12_0_constants_init) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, GRBM_CNTL, READ_TIMEOUT, 0xFFu);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGRBM_CNTL, tmp);

    /* 4. Configure DB_RING_CONTROL for single GFX pipe (all counters -> pipe 0) */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regDB_RING_CONTROL, 0x1u);

    /* 5. Configure SH_MEM_CONFIG & SH_MEM_BASES across VMIDs 0..15 */
    for (uint32_t vmid = 0; vmid < RDNA4_MAX_VMIDS; vmid++) {
        rdna4_gfx12_grbm_select(adev, 0, 0, 0, vmid);
        /* Flat 64-bit addressing mode, unaligned access enabled */
        uint32_t sh_cfg = 0;
        sh_cfg = RDNA4_REG_SET_FIELD(sh_cfg, SH_MEM_CONFIG, ADDRESS_MODE, 0u);
        sh_cfg = RDNA4_REG_SET_FIELD(sh_cfg, SH_MEM_CONFIG, ALIGNMENT_MODE, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSH_MEM_CONFIG, sh_cfg);

        if (vmid != 0u) {
            /*
             * Per gmc_v12_0.c:677-687 & gfx_v12_0.c:1808-1822, 1872-1876:
             * Graphics VMIDs 1..7 place PRIVATE_BASE at 0x1000 (0x1000<<48)
             * and SHARED_BASE at 0x2000 (0x2000<<48); compute/KFD VMIDs 8..15
             * use 0x2 / 0x1 with SPI_GDBG_PER_VMID_CNTL.TRAP_EN = 1.
             */
            uint32_t bases = 0;
            if (vmid < 8u) {
                bases = RDNA4_REG_SET_FIELD(bases, SH_MEM_BASES, PRIVATE_BASE, 0x1000u);
                bases = RDNA4_REG_SET_FIELD(bases, SH_MEM_BASES, SHARED_BASE, 0x2000u);
                WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSH_MEM_BASES, bases);
            } else {
                bases = RDNA4_REG_SET_FIELD(bases, SH_MEM_BASES, PRIVATE_BASE, 0x2u);
                bases = RDNA4_REG_SET_FIELD(bases, SH_MEM_BASES, SHARED_BASE, 0x1u);
                WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSH_MEM_BASES, bases);

                uint32_t dbg_cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                                 regSPI_GDBG_PER_VMID_CNTL);
                dbg_cntl = RDNA4_REG_SET_FIELD(dbg_cntl, SPI_GDBG_PER_VMID_CNTL,
                                               TRAP_EN, 1u);
                WREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                             regSPI_GDBG_PER_VMID_CNTL, dbg_cntl);
            }
        }
    }
    rdna4_gfx12_grbm_select(adev, 0, 0, 0, 0);

    /* 6. Program GFX and MEC BAR2 doorbell ranges (DWORD offsets shifted << 2) */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_DOORBELL_RANGE_LOWER,
                 ((uint32_t)RDNA4_DOORBELL_GFX_RING0 << 1) << 2);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_DOORBELL_RANGE_UPPER,
                 ((uint32_t)RDNA4_DOORBELL_GFX_USERQUEUE_END << 1) << 2);

    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_DOORBELL_RANGE_LOWER,
                 ((uint32_t)RDNA4_DOORBELL_KIQ << 1) << 2);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_DOORBELL_RANGE_UPPER,
                 ((uint32_t)RDNA4_DOORBELL_USERQUEUE_END << 1) << 2);

    /* 7. Unhalt RS64 MEC pipes 0..3 (matches gfx_v12_0_cp_compute_enable, line 2824) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_INVALIDATE_ICACHE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_RESET, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_ACTIVE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_ACTIVE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_ACTIVE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_ACTIVE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_HALT, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL, tmp);
    rdna4_udelay(50u);

    /* 8. Unhalt RS64 CP GFX (PFP + ME) and wait for CP_STAT==0 (gfx_v12_0_cp_gfx_enable) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_HALT, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_HALT, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);

    {
        const uint32_t max_wait = adev->is_simulated ? 10u : 100000u;
        uint32_t cp_stat = 0u;
        uint32_t w;
        for (w = 0u; w < max_wait; w++) {
            cp_stat = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_STAT);
            if (cp_stat == 0u || (cp_stat == 0xFFFFFFFFu && adev->device_lost))
                break;
            rdna4_udelay(1u);
        }
        if (w >= max_wait && !adev->is_simulated) {
            RDNA4_WARN("gfx12: CP_STAT did not clear after unhalt (CP_STAT=0x%08x)\n",
                       cp_stat);
        }
    }

    /* 9. Enable CP EOP / timestamp interrupts on GFX ring0 and MEC1 pipes 0..1
     *    (matches gfx_v12_0_set_{gfx,compute}_eop_interrupt_state, lines 4786-4844) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_INT_CNTL_RING0, GENERIC0_INT_ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE0_INT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, TIME_STAMP_INT_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, GENERIC0_INT_ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE0_INT_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE1_INT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE1_INT_CNTL, TIME_STAMP_INT_ENABLE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE1_INT_CNTL, GENERIC0_INT_ENABLE, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE1_INT_CNTL, tmp);
}

static void rdna4_gfx12_read_hw_config(struct rdna4_device *adev)
{
    struct rdna4_uapi_hw_info *info = &adev->hw_info;

    /* 1. Read GB_ADDR_CONFIG */
    uint32_t gb_cfg = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGB_ADDR_CONFIG);
    if (gb_cfg != 0u && gb_cfg != 0xFFFFFFFFu) {
        info->gb_addr_config = gb_cfg;
    } else if (info->gb_addr_config == 0u) {
        info->gb_addr_config = RDNA4_NAVI44_DEFAULT_GB_ADDR_CONFIG;
    }

    /*
     * 2. PA_SC_TILE_STEERING_OVERRIDE:
     * GFX12 uses GL2_PIPE_STEER_0..3 instead of legacy PA_SC_TILE_STEERING_OVERRIDE;
     * upstream Linux gfx_v12_0_constants_init explicitly sets this to 0.
     */
    info->pa_sc_tile_steering_override = 0u;

    /* 3. Determine SE / SH / CU / RB topology */
    if (info->num_se == 0u)
        info->num_se = RDNA4_NAVI44_NUM_SE;
    if (info->num_sh_per_se == 0u)
        info->num_sh_per_se = RDNA4_NAVI44_NUM_SH_PER_SE;
    if (info->num_cu_per_sh == 0u)
        info->num_cu_per_sh = RDNA4_NAVI44_NUM_CU_PER_SH;

    uint32_t num_se = RDNA4_MIN(info->num_se, 4u);
    uint32_t num_sh = RDNA4_MIN(info->num_sh_per_se, 4u);
    uint32_t rb_per_se = RDNA4_NAVI44_NUM_RB_PER_SE;
    uint32_t full_rb_mask_per_se = (1u << rb_per_se) - 1u;
    uint32_t enabled_rb_mask = 0u;

    /* Read active SA bitmap (GRBM_CC_GC_SA_UNIT_DISABLE | GRBM_GC_USER_SA_UNIT_DISABLE) */
    uint32_t max_sa = num_se * num_sh;
    uint32_t full_sa_mask = (max_sa >= 32u) ? 0xFFFFFFFFu : ((1u << max_sa) - 1u);
    uint32_t sa_dis_cc = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                      regGRBM_CC_GC_SA_UNIT_DISABLE);
    uint32_t sa_dis_usr = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                       regGRBM_GC_USER_SA_UNIT_DISABLE);
    uint32_t sa_dis = 0u;
    if (sa_dis_cc != 0xFFFFFFFFu) {
        sa_dis |= RDNA4_REG_GET_FIELD(sa_dis_cc, GRBM_CC_GC_SA_UNIT_DISABLE, SA_DISABLE);
    }
    if (sa_dis_usr != 0xFFFFFFFFu) {
        sa_dis |= RDNA4_REG_GET_FIELD(sa_dis_usr, GRBM_GC_USER_SA_UNIT_DISABLE, SA_DISABLE);
    }
    uint32_t active_sa_bitmap = full_sa_mask & (~sa_dis);
    if (active_sa_bitmap == 0u)
        active_sa_bitmap = full_sa_mask;

    /* Read CC_RB_BACKEND_DISABLE & GC_USER_RB_BACKEND_DISABLE per SE and mask by active SAs */
    uint32_t rb_per_sa = (num_sh > 0u) ? (rb_per_se / num_sh) : rb_per_se;
    uint32_t rb_mask_per_sa = (rb_per_sa > 0u) ? ((1u << rb_per_sa) - 1u) : 0u;
    uint32_t sa_rb_mask = 0u;
    for (uint32_t sa = 0; sa < max_sa; sa++) {
        if ((active_sa_bitmap & (1u << sa)) != 0u)
            sa_rb_mask |= (rb_mask_per_sa << (sa * rb_per_sa));
    }

    for (uint32_t se = 0; se < num_se; se++) {
        rdna4_gfx12_select_se_sh(adev, se, 0xFFFFFFFFu, 0xFFFFFFFFu);
        uint32_t cc_dis = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                       regCC_RB_BACKEND_DISABLE);
        uint32_t usr_dis = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                        regGC_USER_RB_BACKEND_DISABLE);
        uint32_t dis_bits = 0u;
        if (cc_dis != 0xFFFFFFFFu) {
            dis_bits |= RDNA4_REG_GET_FIELD(cc_dis, CC_RB_BACKEND_DISABLE,
                                            BACKEND_DISABLE);
        }
        if (usr_dis != 0xFFFFFFFFu) {
            dis_bits |= RDNA4_REG_GET_FIELD(usr_dis, GC_USER_RB_BACKEND_DISABLE,
                                            BACKEND_DISABLE);
        }
        uint32_t se_active_rbs = (~dis_bits) & full_rb_mask_per_se;
        enabled_rb_mask |= (se_active_rbs << (se * rb_per_se));
    }
    if (sa_rb_mask != 0u)
        enabled_rb_mask &= sa_rb_mask;

    if (enabled_rb_mask == 0u) {
        enabled_rb_mask = (1u << (num_se * rb_per_se)) - 1u;
    }
    info->enabled_rb_pipes_mask = enabled_rb_mask;
    info->num_rb_pipes = rdna4_popcount32(enabled_rb_mask);

    /* Read active CU / WGP bitmaps per [se][sh] */
    uint32_t full_cu_mask = (info->num_cu_per_sh >= 32u)
                                ? 0xFFFFFFFFu
                                : ((1u << info->num_cu_per_sh) - 1u);
    uint32_t total_active_cus = 0u;
    memset(info->cu_bitmap, 0, sizeof(info->cu_bitmap));

    for (uint32_t se = 0; se < num_se; se++) {
        for (uint32_t sh = 0; sh < num_sh; sh++) {
            rdna4_gfx12_select_se_sh(adev, se, sh, 0xFFFFFFFFu);
            uint32_t cc_sa = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                          regCC_GC_SHADER_ARRAY_CONFIG);
            uint32_t usr_sa = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0,
                                           regGC_USER_SHADER_ARRAY_CONFIG);
            uint32_t inactive_wgps = 0u;
            if (cc_sa != 0xFFFFFFFFu)
                inactive_wgps |= (cc_sa >> 16) & 0xFFFFu;
            if (usr_sa != 0xFFFFFFFFu) {
                inactive_wgps |= RDNA4_REG_GET_FIELD(
                    usr_sa, GC_USER_SHADER_ARRAY_CONFIG, INACTIVE_WGPS);
            }
            /* Each WGP consists of 2 CUs */
            uint32_t active_cu_mask = 0u;
            uint32_t num_wgps = info->num_cu_per_sh / 2u;
            for (uint32_t w = 0; w < num_wgps; w++) {
                if ((inactive_wgps & (1u << w)) == 0u)
                    active_cu_mask |= (0x3u << (w * 2u));
            }
            active_cu_mask &= full_cu_mask;
            if (active_cu_mask == 0u)
                active_cu_mask = full_cu_mask;
            info->cu_bitmap[se][sh] = active_cu_mask;
            total_active_cus += rdna4_popcount32(active_cu_mask);
        }
    }

    /* Restore broadcast selection */
    rdna4_gfx12_select_se_sh(adev, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    info->num_active_cu = total_active_cus;
    info->max_wave64_per_simd = 16u;
    info->simds_per_cu = 2u;
    info->num_physical_sgprs_per_simd = 128u;
    info->num_physical_wave64_vgprs_per_simd = 192u;
    info->has_gfx_queue = 1u;
    info->has_compute_queues = RDNA4_NUM_COMPUTE_RINGS;

    RDNA4_INFO("gfx12: GB_ADDR_CONFIG=0x%08x, SE=%u SH/SE=%u active_CU=%u RBs=%u (mask=0x%x)\n",
               info->gb_addr_config, info->num_se, info->num_sh_per_se,
               info->num_active_cu, info->num_rb_pipes,
               info->enabled_rb_pipes_mask);
}

static void rdna4_gfx12_free_ring(struct rdna4_device *adev,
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

static int rdna4_gfx12_alloc_ring_buffers(struct rdna4_device *adev,
                                          struct rdna4_ring *ring,
                                          uint32_t ring_size_bytes)
{
    int rc;

    /* 1. Ring command buffer (write-combined GART) */
    rc = rdna4_dma_alloc(&ring->ring_buf, ring_size_bytes, RDNA4_PAGE_SIZE,
                         RDNA4_DMA_WRITECOMBINE | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;

    rc = rdna4_gmc12_gart_map(adev, &ring->ring_buf, RDNA4_GART_PTE_RW_NC);
    if (rc != RDNA4_OK)
        goto fail;

    /* Pre-fill ring with GFX12 NOP dword (0xFFFF1000) — never zero dwords */
    {
        uint32_t *dw = (uint32_t *)ring->ring_buf.cpu_addr;
        uint32_t count = ring_size_bytes / 4u;
        for (uint32_t i = 0; i < count; i++)
            dw[i] = RDNA4_PM4_NOP_DWORD;
        rdna4_dma_sync_for_device(&ring->ring_buf);
    }

    /* 2. MQD buffer (MTYPE_UC GART, >= 2 KiB) */
    rc = rdna4_dma_alloc(&ring->mqd_buf, RDNA4_MQD_BUF_SIZE_BYTES,
                         RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;

    rc = rdna4_gmc12_gart_map(adev, &ring->mqd_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* 3. EOP / HDP scratch buffer (MTYPE_UC GART) */
    rc = rdna4_dma_alloc(&ring->eop_buf, RDNA4_EOP_BUF_SIZE_BYTES,
                         RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;

    rc = rdna4_gmc12_gart_map(adev, &ring->eop_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* 4. Writeback page for rptr + wptr-poll + fence (MTYPE_UC GART!) */
    rc = rdna4_dma_alloc(&ring->wb_buf, RDNA4_WB_BUF_SIZE_BYTES,
                         RDNA4_PAGE_SIZE,
                         RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK)
        goto fail;

    rc = rdna4_gmc12_gart_map(adev, &ring->wb_buf, RDNA4_GART_PTE_RW_UC);
    if (rc != RDNA4_OK)
        goto fail;

    /* 5. Synchronization primitives */
    if (!ring->lock) {
        ring->lock = rdna4_spinlock_create();
        if (!ring->lock) {
            rc = RDNA4_ERR_NOMEM;
            goto fail;
        }
    }
    if (!ring->fence_event) {
        ring->fence_event = rdna4_event_create();
        if (!ring->fence_event) {
            rc = RDNA4_ERR_NOMEM;
            goto fail;
        }
    }

    return RDNA4_OK;

fail:
    rdna4_gfx12_free_ring(adev, ring);
    return rc;
}

/* Populate v12_gfx_mqd directly in DMA memory (zero stack usage!) */
static void rdna4_gfx12_init_gfx_mqd(struct rdna4_ring *ring)
{
    struct v12_gfx_mqd *mqd = (struct v12_gfx_mqd *)ring->mqd_buf.cpu_addr;
    memset(mqd, 0, sizeof(*mqd));

    uint64_t mqd_gpu   = ring->mqd_buf.gpu_addr;
    uint64_t rb_base   = ring->ring_buf.gpu_addr >> 8;
    uint64_t rptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_RPTR_OFFSET;
    uint64_t wptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;

    mqd->cp_mqd_base_addr    = (uint32_t)(mqd_gpu & 0xFFFFFFFCULL);
    mqd->cp_mqd_base_addr_hi = (uint32_t)(mqd_gpu >> 32);

    /* VMID=0, PRIV_STATE=1 (kernel queue), CACHE_POLICY=0 (gfx_v12_0.c:3032-3052) */
    uint32_t mqd_cntl = regCP_GFX_MQD_CONTROL_DEFAULT;
    mqd_cntl = RDNA4_REG_SET_FIELD(mqd_cntl, CP_GFX_MQD_CONTROL, VMID, 0u);
    mqd_cntl = RDNA4_REG_SET_FIELD(mqd_cntl, CP_GFX_MQD_CONTROL, PRIV_STATE, 1u);
    mqd_cntl = RDNA4_REG_SET_FIELD(mqd_cntl, CP_GFX_MQD_CONTROL, CACHE_POLICY, 0u);
    mqd->cp_gfx_mqd_control = mqd_cntl;
    mqd->cp_gfx_hqd_vmid = regCP_GFX_HQD_VMID_DEFAULT;
    mqd->cp_gfx_hqd_queue_priority = regCP_GFX_HQD_QUEUE_PRIORITY_DEFAULT;
    mqd->cp_gfx_hqd_quantum = RDNA4_REG_SET_FIELD(regCP_GFX_HQD_QUANTUM_DEFAULT,
                                                  CP_GFX_HQD_QUANTUM,
                                                  QUANTUM_EN, 1u);

    mqd->cp_gfx_hqd_base    = (uint32_t)(rb_base & 0xFFFFFFFFULL);
    mqd->cp_gfx_hqd_base_hi = (uint32_t)(rb_base >> 32);

    mqd->cp_gfx_hqd_rptr_addr    = (uint32_t)(rptr_gpu & 0xFFFFFFFCULL);
    mqd->cp_gfx_hqd_rptr_addr_hi = (uint32_t)((rptr_gpu >> 32) & 0xFFFFu);

    mqd->cp_rb_wptr_poll_addr_lo = (uint32_t)(wptr_gpu & 0xFFFFFFFCULL);
    mqd->cp_rb_wptr_poll_addr_hi = (uint32_t)((wptr_gpu >> 32) & 0xFFFFu);

    uint32_t rb_bufsz = rdna4_ilog2_u32(ring->ring_size_dw) - 1u;
    uint32_t hqd_cntl = regCP_GFX_HQD_CNTL_DEFAULT;
    hqd_cntl = RDNA4_REG_SET_FIELD(hqd_cntl, CP_GFX_HQD_CNTL, RB_BUFSZ, rb_bufsz);
    hqd_cntl = RDNA4_REG_SET_FIELD(hqd_cntl, CP_GFX_HQD_CNTL, RB_BLKSZ, rb_bufsz - 2u);
    hqd_cntl = RDNA4_REG_SET_FIELD(hqd_cntl, CP_GFX_HQD_CNTL, KMD_QUEUE, 1u);
    mqd->cp_gfx_hqd_cntl = hqd_cntl;

    /* Hardware doorbell offset is DWORD index = qword_index << 1 */
    uint32_t db_cntl = regCP_RB_DOORBELL_CONTROL_DEFAULT;
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_RB_DOORBELL_CONTROL,
                                  DOORBELL_OFFSET, (ring->doorbell_index << 1));
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_RB_DOORBELL_CONTROL,
                                  DOORBELL_EN, 1u);
    mqd->cp_rb_doorbell_control = db_cntl;

    mqd->cp_gfx_hqd_rptr    = regCP_GFX_HQD_RPTR_DEFAULT;
    mqd->cp_gfx_hqd_wptr    = 0u;
    mqd->cp_gfx_hqd_wptr_hi = 0u;
    mqd->cp_gfx_hqd_active  = 1u;

    /* Leave UQ fence_address zeroed for KMD legacy queue (amdgpu_ring_to_mqd_prop) */
    mqd->fence_address_lo = 0u;
    mqd->fence_address_hi = 0u;

    rdna4_dma_sync_for_device(&ring->mqd_buf);
}

/* Populate v12_compute_mqd directly in DMA memory (zero stack usage!) */
static void rdna4_gfx12_init_compute_mqd(struct rdna4_ring *ring)
{
    struct v12_compute_mqd *mqd = (struct v12_compute_mqd *)ring->mqd_buf.cpu_addr;
    memset(mqd, 0, sizeof(*mqd));

    uint64_t mqd_gpu   = ring->mqd_buf.gpu_addr;
    uint64_t pq_base   = ring->ring_buf.gpu_addr >> 8;
    uint64_t eop_base  = ring->eop_buf.gpu_addr >> 8;
    uint64_t rptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_RPTR_OFFSET;
    uint64_t wptr_gpu  = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;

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
        (rdna4_ilog2_u32(RDNA4_EOP_BUF_SIZE_BYTES / 4u) - 1u));

    mqd->cp_mqd_base_addr_lo = (uint32_t)(mqd_gpu & 0xFFFFFFFCULL);
    mqd->cp_mqd_base_addr_hi = (uint32_t)(mqd_gpu >> 32);
    mqd->cp_mqd_control = RDNA4_REG_SET_FIELD(regCP_MQD_CONTROL_DEFAULT,
                                              CP_MQD_CONTROL, VMID, 0u);

    mqd->cp_hqd_pq_base_lo = (uint32_t)(pq_base & 0xFFFFFFFFULL);
    mqd->cp_hqd_pq_base_hi = (uint32_t)(pq_base >> 32);

    uint32_t pq_cntl = regCP_HQD_PQ_CONTROL_DEFAULT;
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, QUEUE_SIZE,
                                  (rdna4_ilog2_u32(ring->ring_size_dw) - 1u));
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, RPTR_BLOCK_SIZE,
                                  (rdna4_ilog2_u32(RDNA4_PAGE_SIZE / 4u) - 1u));
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, UNORD_DISPATCH, 1u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, PRIV_STATE, 1u);
    pq_cntl = RDNA4_REG_SET_FIELD(pq_cntl, CP_HQD_PQ_CONTROL, KMD_QUEUE, 1u);
    mqd->cp_hqd_pq_control = pq_cntl;

    mqd->cp_hqd_pq_rptr_report_addr_lo = (uint32_t)(rptr_gpu & 0xFFFFFFFCULL);
    mqd->cp_hqd_pq_rptr_report_addr_hi = (uint32_t)((rptr_gpu >> 32) & 0xFFFFu);

    mqd->cp_hqd_pq_wptr_poll_addr_lo = (uint32_t)(wptr_gpu & 0xFFFFFFFCULL);
    mqd->cp_hqd_pq_wptr_poll_addr_hi = (uint32_t)((wptr_gpu >> 32) & 0xFFFFu);

    uint32_t db_cntl = regCP_HQD_PQ_DOORBELL_CONTROL_DEFAULT;
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_OFFSET, (ring->doorbell_index << 1));
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_EN, 1u);
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_SOURCE, 0u);
    db_cntl = RDNA4_REG_SET_FIELD(db_cntl, CP_HQD_PQ_DOORBELL_CONTROL,
                                  DOORBELL_HIT, 0u);
    mqd->cp_hqd_pq_doorbell_control = db_cntl;

    mqd->cp_hqd_pq_rptr = regCP_HQD_PQ_RPTR_DEFAULT;
    mqd->cp_hqd_pq_wptr_lo = 0u;
    mqd->cp_hqd_pq_wptr_hi = 0u;
    mqd->cp_hqd_vmid = 0u;

    mqd->cp_hqd_persistent_state = RDNA4_REG_SET_FIELD(
        regCP_HQD_PERSISTENT_STATE_DEFAULT, CP_HQD_PERSISTENT_STATE,
        PRELOAD_SIZE, 0x55u);
    mqd->cp_hqd_ib_control = RDNA4_REG_SET_FIELD(
        regCP_HQD_IB_CONTROL_DEFAULT, CP_HQD_IB_CONTROL, MIN_IB_AVAIL_SIZE, 3u);

    uint32_t quantum = 0u;
    quantum = RDNA4_REG_SET_FIELD(quantum, CP_HQD_QUANTUM, QUANTUM_EN, 1u);
    quantum = RDNA4_REG_SET_FIELD(quantum, CP_HQD_QUANTUM, QUANTUM_SCALE, 1u);
    quantum = RDNA4_REG_SET_FIELD(quantum, CP_HQD_QUANTUM, QUANTUM_DURATION, 1u);
    mqd->cp_hqd_quantum = quantum;

    /*
     * Match amdgpu_ring_to_mqd_prop() + gfx_v12_0_compute_mqd_init():
     * MES map_legacy_kq activates the HQD itself (hqd_active=0), and UQ
     * fence_address must stay 0 so MES/CP never overwrites KMD wb_buf fence.
     */
    mqd->cp_hqd_active    = 0u;
    mqd->fence_address_lo = 0u;
    mqd->fence_address_hi = 0u;

    rdna4_dma_sync_for_device(&ring->mqd_buf);
}

/*
 * Populate the GFX 12.0.0 Clear State Buffer (CSB) into gfx_ring.eop_buf
 * (4 KiB MTYPE_UC GART, unused by GFX ring) and program RLC_CSIB_ADDR_LO/HI +
 * RLC_CSIB_LENGTH, matching upstream gfx_v12_0_init_csb() + clearstate_gfx12.h.
 */
static void rdna4_gfx12_init_csb(struct rdna4_device *adev)
{
    static const struct {
        uint32_t reg_index;
        uint32_t reg_count;
    } kGfx12CsbExtents[] = {
        { 0x0000A03Eu, 34u },
        { 0x0000A0CCu,  2u },
        { 0x0000A0D8u,  1u },
        { 0x0000A0DBu,  6u },
        { 0x0000A2E5u, 11u },
        { 0x0000A3C0u,  8u },
    };

    struct rdna4_dma_buf *csb = &adev->gfx_ring.eop_buf;
    if (!csb->cpu_addr || csb->gpu_addr == 0ULL)
        return;

    uint32_t *buf = (uint32_t *)csb->cpu_addr;
    memset(buf, 0, csb->size);

    uint32_t count = 1u;
    const uint32_t num_extents = (uint32_t)RDNA4_ARRAY_SIZE(kGfx12CsbExtents);
    for (uint32_t e = 0u; e < num_extents; e++) {
        buf[count++] = kGfx12CsbExtents[e].reg_count;
        buf[count++] = kGfx12CsbExtents[e].reg_index;
        /* All 6 GFX12 clear-state extents are zero-initialized per clearstate_gfx12.h */
        count += kGfx12CsbExtents[e].reg_count;
    }
    buf[0] = num_extents;
    rdna4_dma_sync_for_device(csb);

    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CSIB_ADDR_HI,
                 (uint32_t)(csb->gpu_addr >> 32));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CSIB_ADDR_LO,
                 (uint32_t)(csb->gpu_addr & 0xFFFFFFFCULL));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CSIB_LENGTH, count);

    RDNA4_DBG("gfx12: programmed RLC CSB (gpu=0x%llx, dwords=%u, extents=%u)\n",
              (unsigned long long)csb->gpu_addr, count, num_extents);
}

/*
 * Program CP_MAX_CONTEXT & CP_DEVICE_ID AFTER MES maps the legacy GFX KGQ,
 * matching upstream gfx_v12_0_cp_async_gfx_ring_resume() -> gfx_v12_0_cp_gfx_start()
 * (gfx_v12_0.c:2711-2722, 3152-3156).
 */
extern "C" void rdna4_gfx12_cp_gfx_start(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost)
        return;
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MAX_CONTEXT, 7u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_DEVICE_ID, 1u);
}

static int rdna4_gfx12_setup_gfx_ring(struct rdna4_device *adev)
{
    struct rdna4_ring *ring = &adev->gfx_ring;
    if (!ring->ring_buf.cpu_addr) {
        memset(ring, 0, sizeof(*ring));

        ring->name           = "gfx_12.0.0";
        ring->ip_type        = RDNA4_HW_IP_GFX;
        ring->instance       = 0u;
        ring->ring_index     = 0u;
        ring->ring_size_dw   = RDNA4_GFX_RING_SIZE_DW;
        ring->buf_mask       = RDNA4_GFX_RING_SIZE_DW - 1u;
        ring->doorbell_index = RDNA4_DOORBELL_GFX_RING0;
        ring->nop_dword      = RDNA4_PM4_NOP_DWORD;
        ring->align_mask     = 0xFFu;

        int rc = rdna4_gfx12_alloc_ring_buffers(adev, ring, RDNA4_GFX_RING_SIZE_BYTES);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("gfx12: failed to allocate primary GFX ring (%d)\n", rc);
            return rc;
        }
    }

    rdna4_gfx12_init_gfx_mqd(ring);

    /*
     * On real Navi 44 silicon with MES 12.0 active (amdgpu_async_gfx_ring),
     * upstream gfx_v12_0_cp_async_gfx_ring_resume() configures the primary GFX
     * queue exclusively via v12_gfx_mqd + MES ADD_QUEUE (never touching legacy
     * CP_RB0_* MMIO). Keep CP_RB0_* programming only on the host simulator.
     */
    if (adev->is_simulated) {
        uint64_t rb_base  = ring->ring_buf.gpu_addr >> 8;
        uint64_t rptr_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_RPTR_OFFSET;
        uint64_t wptr_gpu = ring->wb_buf.gpu_addr + RDNA4_WB_WPTR_OFFSET;

        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_BASE,
                     (uint32_t)(rb_base & 0xFFFFFFFFULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_BASE_HI,
                     (uint32_t)(rb_base >> 32));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_RPTR_ADDR,
                     (uint32_t)(rptr_gpu & 0xFFFFFFFCULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_RPTR_ADDR_HI,
                     (uint32_t)(rptr_gpu >> 32));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_WPTR_POLL_ADDR_LO,
                     (uint32_t)(wptr_gpu & 0xFFFFFFFCULL));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_WPTR_POLL_ADDR_HI,
                     (uint32_t)(wptr_gpu >> 32));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_WPTR, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB0_WPTR_HI, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_VMID, 0u);
    }

    RDNA4_INFO("gfx12: primary GFX ring ready (64 KiB, gpu=0x%llx, mqd=0x%llx, db=0x%x)\n",
               (unsigned long long)ring->ring_buf.gpu_addr,
               (unsigned long long)ring->mqd_buf.gpu_addr,
               ring->doorbell_index);
    return RDNA4_OK;
}

static int rdna4_gfx12_setup_compute_rings(struct rdna4_device *adev)
{
    static const char *const comp_names[RDNA4_NUM_COMPUTE_RINGS] = {
        "comp_12.0.0", "comp_12.0.1", "comp_12.0.2", "comp_12.0.3"
    };

    for (uint32_t i = 0; i < RDNA4_NUM_COMPUTE_RINGS; i++) {
        struct rdna4_ring *ring = &adev->compute_rings[i];
        memset(ring, 0, sizeof(*ring));

        ring->name           = comp_names[i];
        ring->ip_type        = RDNA4_HW_IP_COMPUTE;
        ring->instance       = i;
        ring->ring_index     = i;
        ring->ring_size_dw   = RDNA4_COMPUTE_RING_SIZE_DW;
        ring->buf_mask       = RDNA4_COMPUTE_RING_SIZE_DW - 1u;
        ring->doorbell_index = (uint32_t)RDNA4_DOORBELL_MEC_RING0 + i;
        ring->nop_dword      = RDNA4_PM4_NOP_DWORD;
        ring->align_mask     = 0xFFu;

        int rc = rdna4_gfx12_alloc_ring_buffers(adev, ring,
                                                RDNA4_COMPUTE_RING_SIZE_BYTES);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("gfx12: failed to allocate compute ring %u (%d)\n", i, rc);
            for (uint32_t j = 0; j < i; j++)
                rdna4_gfx12_free_ring(adev, &adev->compute_rings[j]);
            return rc;
        }

        rdna4_gfx12_init_compute_mqd(ring);
        RDNA4_DBG("gfx12: compute ring %u configured (32 KiB, gpu=0x%llx, mqd=0x%llx, db=0x%x)\n",
                  i, (unsigned long long)ring->ring_buf.gpu_addr,
                  (unsigned long long)ring->mqd_buf.gpu_addr,
                  ring->doorbell_index);
    }

    RDNA4_INFO("gfx12: %u async compute rings configured (32 KiB each)\n",
               RDNA4_NUM_COMPUTE_RINGS);
    return RDNA4_OK;
}

extern "C" int rdna4_gfx12_init(struct rdna4_device *adev)
{
    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    /* 1. Wait for RLC firmware autoload completion */
    rdna4_gfx12_wait_rlc_autoload(adev);

    /*
     * 2. Apply GC 12.0.0 golden register settings (gfx_v12_0_init_golden_registers order).
     * Upstream Linux gates golden_settings_gc_12_0_rev0 on adev->rev_id == 0 read from
     * NBIF regRCC_STRAP0_RCC_DEV0_EPF0_STRAP0.STRAP_ATI_REV_ID_DEV0_F0 (nbif_v6_3_1_get_rev_id),
     * NOT PCI revision_id low nibble (retail Navi 44 rev=0xc0 may have ati_rev_id != 0).
     */
    rdna4_gfx12_apply_golden_table(adev, rdna4_golden_settings_gc_12_0,
                                   RDNA4_ARRAY_SIZE(rdna4_golden_settings_gc_12_0));
    uint32_t strap0 = RREG32_SOC24(adev, RDNA4_NBIF_HWIP, 0,
                                   regRCC_STRAP0_RCC_DEV0_EPF0_STRAP0);
    uint32_t ati_rev_id = (strap0 != 0u && strap0 != 0xFFFFFFFFu)
                              ? RDNA4_REG_GET_FIELD(strap0, RCC_STRAP0_RCC_DEV0_EPF0_STRAP0,
                                                    STRAP_ATI_REV_ID_DEV0_F0)
                              : (uint32_t)(adev->revision_id & 0x0Fu);
    if (ati_rev_id == 0u) {
        rdna4_gfx12_apply_golden_table(adev, rdna4_golden_settings_gc_12_0_rev0,
                                       RDNA4_ARRAY_SIZE(rdna4_golden_settings_gc_12_0_rev0));
    }
    RDNA4_INFO("gfx12: golden regs applied (pci_rev=0x%02x, strap0=0x%08x, ati_rev_id=%u, rev0=%s)\n",
               adev->revision_id, strap0, ati_rev_id, (ati_rev_id == 0u) ? "on" : "off");

    /* 2b. Program RS64 PFP/ME/MEC start PC & pulse pipe resets before GFXHUB enable */
    rdna4_gfx12_config_gfx_rs64(adev);

    /* 2c. Enable deferred GFXHUB 12.0 now that GC 12.0.0 is out of reset */
    rdna4_gmc12_enable_gfxhub(adev);

    /* 2d. Re-initialize NBIF 6.3.1 GC/GFX S2A doorbell routing AFTER PSP/RLC autoload
     *     (matches gfx_v12_0.c:3850 nbif_v6_3_1_gc_doorbell_init) */
    rdna4_nbif_gc_doorbell_init(adev);

    /* 2e. Pre-allocate primary GFX ring buffers & program RLC Clear State Buffer (CSB)
     *     before enabling RLC SRM (matches gfx_v12_0_rlc_resume -> gfx_v12_0_init_csb) */
    {
        struct rdna4_ring *ring = &adev->gfx_ring;
        /* A re-init that skipped rdna4_gfx12_fini must not leak the previous ring's DMA buffers,
         * GART mappings, fence event and lock: release them before the struct is zeroed. */
        if (ring->ring_buf.cpu_addr || ring->mqd_buf.cpu_addr || ring->eop_buf.cpu_addr ||
            ring->wb_buf.cpu_addr || ring->fence_event || ring->lock)
            rdna4_gfx12_free_ring(adev, ring);
        memset(ring, 0, sizeof(*ring));
        ring->name           = "gfx_12.0.0";
        ring->ip_type        = RDNA4_HW_IP_GFX;
        ring->instance       = 0u;
        ring->ring_index     = 0u;
        ring->ring_size_dw   = RDNA4_GFX_RING_SIZE_DW;
        ring->buf_mask       = RDNA4_GFX_RING_SIZE_DW - 1u;
        ring->doorbell_index = RDNA4_DOORBELL_GFX_RING0;
        ring->nop_dword      = RDNA4_PM4_NOP_DWORD;
        ring->align_mask     = 0xFFu;

        int alloc_rc = rdna4_gfx12_alloc_ring_buffers(adev, ring, RDNA4_GFX_RING_SIZE_BYTES);
        if (alloc_rc != RDNA4_OK) {
            RDNA4_ERR("gfx12: failed to allocate primary GFX ring (%d)\n", alloc_rc);
            return alloc_rc;
        }
        rdna4_gfx12_init_csb(adev);
    }

    /* 3. Initialize IMU, RLC SRM, GRBM, SH_MEM, doorbell ranges, and unhalt RS64 CP */
    rdna4_gfx12_init_imu_rlc_cp(adev);

    /* 4. Read hardware geometry & tiling config into adev->hw_info */
    rdna4_gfx12_read_hw_config(adev);

    /* 5. Allocate and initialize primary GFX 12.0.0 ring */
    int rc = rdna4_gfx12_setup_gfx_ring(adev);
    if (rc != RDNA4_OK)
        return rc;

    /* 6. Allocate and initialize 4 Async Compute rings */
    rc = rdna4_gfx12_setup_compute_rings(adev);
    if (rc != RDNA4_OK) {
        rdna4_gfx12_free_ring(adev, &adev->gfx_ring);
        return rc;
    }

    return RDNA4_OK;
}

/*
 * GC 12.0.0 Coarse/Medium/Fine-Grain Clock Gating + GUI Idle Interrupts
 * Matches upstream gfx_v12_0_update_gfx_clock_gating() (gfx_v12_0.c:4157-4374)
 * and soc24.c Navi 44 cg_flags (CGCG|CGLS|MGCG|3D_CGCG|3D_CGLS|REPEATER_FGCG|
 * GFX_FGCG|PERF_CLK). Hardware boots with all GC clock gating overrides set;
 * enabling them after MES/rings are up allows GC 12.0 to clock-gate when idle.
 */
static void rdna4_gfx12_enter_rlc_safe_mode(struct rdna4_device *adev)
{
    uint32_t rlc_cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CNTL);
    if (!RDNA4_REG_GET_FIELD(rlc_cntl, RLC_CNTL, RLC_ENABLE_F32))
        return;

    uint32_t data = RLC_SAFE_MODE__CMD_MASK | (1u << RLC_SAFE_MODE__MESSAGE__SHIFT);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_SAFE_MODE, data);

    const uint32_t max_wait = adev->is_simulated ? 4u : 50000u;
    for (uint32_t i = 0u; i < max_wait; i++) {
        uint32_t st = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_SAFE_MODE);
        if (!RDNA4_REG_GET_FIELD(st, RLC_SAFE_MODE, CMD) ||
            (st == 0xFFFFFFFFu && adev->device_lost))
            break;
        rdna4_udelay(1u);
    }
}

static void rdna4_gfx12_exit_rlc_safe_mode(struct rdna4_device *adev)
{
    uint32_t rlc_cntl = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CNTL);
    if (!RDNA4_REG_GET_FIELD(rlc_cntl, RLC_CNTL, RLC_ENABLE_F32))
        return;

    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_SAFE_MODE, RLC_SAFE_MODE__CMD_MASK);
}

extern "C" void rdna4_gfx12_set_clockgating(struct rdna4_device *adev, bool enable)
{
    if (!adev || adev->device_lost)
        return;

    rdna4_gfx12_enter_rlc_safe_mode(adev);

    /* 1. Clear or set all GC 12.0.0 clock-gating overrides in RLC_CGTT_MGCG_OVERRIDE */
    uint32_t def = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGTT_MGCG_OVERRIDE);
    uint32_t data = def;
    const uint32_t cg_override_bits =
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_CGCG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_CGLS_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_GFX3D_CG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GRBM_CGTT_SCLK_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__RLC_CGTT_SCLK_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_MGCG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_REPEATER_FGCG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__RLC_REPEATER_FGCG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__GFXIP_FGCG_OVERRIDE_MASK |
        RLC_CGTT_MGCG_OVERRIDE__PERFMON_CLOCK_STATE_MASK;
    if (enable)
        data &= ~cg_override_bits;
    else
        data |= cg_override_bits;
    if (data != def)
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGTT_MGCG_OVERRIDE, data);

    /* 2. Program RLC_CGCG_CGLS_CTRL & RLC_CGCG_CGLS_CTRL_3D */
    def = data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGCG_CGLS_CTRL);
    if (enable) {
        data &= ~(RLC_CGCG_CGLS_CTRL__CGCG_GFX_IDLE_THRESHOLD_MASK |
                  RLC_CGCG_CGLS_CTRL__CGLS_REP_COMPANSAT_DELAY_MASK);
        data |= (0x36u << RLC_CGCG_CGLS_CTRL__CGCG_GFX_IDLE_THRESHOLD__SHIFT) |
                (0x0Fu << RLC_CGCG_CGLS_CTRL__CGLS_REP_COMPANSAT_DELAY__SHIFT) |
                RLC_CGCG_CGLS_CTRL__CGCG_EN_MASK |
                RLC_CGCG_CGLS_CTRL__CGLS_EN_MASK;
    } else {
        data &= ~(RLC_CGCG_CGLS_CTRL__CGCG_EN_MASK | RLC_CGCG_CGLS_CTRL__CGLS_EN_MASK);
    }
    if (data != def)
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGCG_CGLS_CTRL, data);

    def = data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGCG_CGLS_CTRL_3D);
    if (enable) {
        data &= ~(RLC_CGCG_CGLS_CTRL_3D__CGCG_GFX_IDLE_THRESHOLD_MASK |
                  RLC_CGCG_CGLS_CTRL_3D__CGLS_REP_COMPANSAT_DELAY_MASK);
        data |= (0x36u << RLC_CGCG_CGLS_CTRL_3D__CGCG_GFX_IDLE_THRESHOLD__SHIFT) |
                (0x0Fu << RLC_CGCG_CGLS_CTRL_3D__CGLS_REP_COMPANSAT_DELAY__SHIFT) |
                RLC_CGCG_CGLS_CTRL_3D__CGCG_EN_MASK |
                RLC_CGCG_CGLS_CTRL_3D__CGLS_EN_MASK;
    } else {
        data &= ~(RLC_CGCG_CGLS_CTRL_3D__CGCG_EN_MASK | RLC_CGCG_CGLS_CTRL_3D__CGLS_EN_MASK);
    }
    if (data != def)
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regRLC_CGCG_CGLS_CTRL_3D, data);

    if (enable) {
        /* 3. Set CP_RB_WPTR_POLL_CNTL (POLL_FREQUENCY=0x0100, IDLE_POLL_COUNT=0x0090) */
        def = data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_WPTR_POLL_CNTL);
        data &= ~(CP_RB_WPTR_POLL_CNTL__POLL_FREQUENCY_MASK |
                  CP_RB_WPTR_POLL_CNTL__IDLE_POLL_COUNT_MASK);
        data |= (0x0100u << CP_RB_WPTR_POLL_CNTL__POLL_FREQUENCY__SHIFT) |
                (0x0090u << CP_RB_WPTR_POLL_CNTL__IDLE_POLL_COUNT__SHIFT);
        if (data != def)
            WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_RB_WPTR_POLL_CNTL, data);

        /* 4. Enable GUI/Compute busy & idle interrupts in CP_INT_CNTL & SDMA RLC CGCG */
        data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL);
        data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL, CNTX_BUSY_INT_ENABLE, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL, CNTX_EMPTY_INT_ENABLE, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL, CMP_BUSY_INT_ENABLE, 1u);
        data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL, GFX_IDLE_INT_ENABLE, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL, data);

        data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSDMA0_RLC_CGCG_CTRL);
        data = RDNA4_REG_SET_FIELD(data, SDMA0_RLC_CGCG_CTRL, CGCG_INT_ENABLE, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSDMA0_RLC_CGCG_CTRL, data);

        data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSDMA1_RLC_CGCG_CTRL);
        data = RDNA4_REG_SET_FIELD(data, SDMA1_RLC_CGCG_CTRL, CGCG_INT_ENABLE, 1u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regSDMA1_RLC_CGCG_CTRL, data);
    }

    /* 5. Toggle GUI idle interrupts on CP_INT_CNTL_RING0 (gfx_v12_0_enable_gui_idle_interrupt) */
    data = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0);
    data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL_RING0, CNTX_BUSY_INT_ENABLE, enable ? 1u : 0u);
    data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL_RING0, CNTX_EMPTY_INT_ENABLE, enable ? 1u : 0u);
    data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL_RING0, CMP_BUSY_INT_ENABLE, enable ? 1u : 0u);
    data = RDNA4_REG_SET_FIELD(data, CP_INT_CNTL_RING0, GFX_IDLE_INT_ENABLE, enable ? 1u : 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0, data);

    rdna4_gfx12_exit_rlc_safe_mode(adev);

    if (enable)
        RDNA4_INFO("gfx12: enabled CGCG/CGLS/MGCG/FGCG clock gating + GUI idle interrupts\n");
}

extern "C" void rdna4_gfx12_quiesce(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost)
        return;

    uint32_t tmp;

    rdna4_gfx12_set_clockgating(adev, false);

    /* Disable CP EOP / timestamp interrupts on GFX ring0 and MEC1 pipes 0..1 */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_INT_CNTL_RING0, TIME_STAMP_INT_ENABLE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_INT_CNTL_RING0, GENERIC0_INT_ENABLE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_INT_CNTL_RING0, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE0_INT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, TIME_STAMP_INT_ENABLE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, GENERIC0_INT_ENABLE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE0_INT_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE1_INT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, TIME_STAMP_INT_ENABLE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME1_PIPE0_INT_CNTL, GENERIC0_INT_ENABLE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME1_PIPE1_INT_CNTL, tmp);

    /* Halt RS64 MEC pipes (gfx_v12_0_cp_compute_enable(false)) */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_INVALIDATE_ICACHE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_RESET, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE0_ACTIVE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE1_ACTIVE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE2_ACTIVE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_PIPE3_ACTIVE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_MEC_RS64_CNTL, MEC_HALT, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_MEC_RS64_CNTL, tmp);

    /* Halt CP PFP + ME */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, ME_HALT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, CP_ME_CNTL, PFP_HALT, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regCP_ME_CNTL, tmp);
}

extern "C" void rdna4_gfx12_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    /* P0-3: halt CP/MEC/ME/PFP MMIO first (no-op when device_lost is set) */
    rdna4_gfx12_quiesce(adev);

    for (uint32_t i = 0; i < RDNA4_NUM_COMPUTE_RINGS; i++)
        rdna4_gfx12_free_ring(adev, &adev->compute_rings[i]);

    rdna4_gfx12_free_ring(adev, &adev->gfx_ring);
    RDNA4_INFO("gfx12: shutdown complete\n");
}
