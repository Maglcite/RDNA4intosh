/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * NBIF 6.3.1 / HDP 7.0.0 initialization, doorbell aperture setup,
 * HDP flush handshake, VRAM sizing, and indirect MM_INDEX/MM_DATA access.
 */

#include "rdna4_device.h"
#include "hw/nbif_6_3_1_regs.h"

#include <string.h>

namespace {

/* Navi 44 / SOC24 NBIF 6.3.1 segment 2 pre-discovery fallback base (0x0DE3 - 0x00C3) */
static constexpr uint32_t kNbifSeg2DefaultBase = 0x0D20u;

static inline uint32_t nbif_reg_offset(const struct rdna4_device *adev,
                                       uint32_t seg, uint32_t reg)
{
    uint32_t base = adev->reg_offset[RDNA4_NBIO_HWIP][0][seg];
    if (base == 0 && seg == 2u) {
        base = kNbifSeg2DefaultBase;
    }
    return base + reg;
}

static inline uint32_t nbif_rreg32(struct rdna4_device *adev, uint32_t seg, uint32_t reg)
{
    return rdna4_rreg32(adev, nbif_reg_offset(adev, seg, reg));
}

static inline void nbif_wreg32(struct rdna4_device *adev, uint32_t seg, uint32_t reg, uint32_t val)
{
    rdna4_wreg32(adev, nbif_reg_offset(adev, seg, reg), val);
}

static inline uint32_t nbif_read_vram_dw(struct rdna4_device *adev,
                                         uint64_t aligned_pos,
                                         uint32_t *cached_hi)
{
    const uint32_t hi = static_cast<uint32_t>(aligned_pos >> 31);
    const uint32_t lo = static_cast<uint32_t>(aligned_pos & 0x7FFFFFFCu) | 0x80000000u;

    if (hi != *cached_hi) {
        rdna4_wreg32(adev, NBIF_MM_INDEX_HI, hi);
        *cached_hi = hi;
    }
    rdna4_wreg32(adev, NBIF_MM_INDEX, lo);
    return rdna4_rreg32(adev, NBIF_MM_DATA);
}

} /* anonymous namespace */

extern "C" {

int rdna4_nbif_init(struct rdna4_device *adev)
{
    if (!adev) {
        return RDNA4_ERR_INVAL;
    }
    if (!rdna4_pci_check_alive(adev)) {
        return RDNA4_ERR_NODEV;
    }

    /* 1. Ensure BAR0 framebuffer read/write paths are enabled */
    uint32_t fb_en = nbif_rreg32(adev, regBIF_BX0_BIF_FB_EN_BASE_IDX, regBIF_BX0_BIF_FB_EN);
    if (fb_en != 0xFFFFFFFFu) {
        fb_en = RDNA4_REG_SET_FIELD(fb_en, BIF_BX0_BIF_FB_EN, FB_READ_EN, 1u);
        fb_en = RDNA4_REG_SET_FIELD(fb_en, BIF_BX0_BIF_FB_EN, FB_WRITE_EN, 1u);
        nbif_wreg32(adev, regBIF_BX0_BIF_FB_EN_BASE_IDX, regBIF_BX0_BIF_FB_EN, fb_en);
    }

    /* 2. Enable BAR2 PCIe doorbell aperture */
    uint32_t aper_en = nbif_rreg32(adev,
                                   regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN_BASE_IDX,
                                   regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN);
    if (aper_en == 0xFFFFFFFFu) {
        adev->device_lost = true;
        return RDNA4_ERR_NODEV;
    }
    aper_en = RDNA4_REG_SET_FIELD(aper_en,
                                  RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN,
                                  BIF_DOORBELL_APER_EN, 1u);
    nbif_wreg32(adev,
                regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN_BASE_IDX,
                regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN,
                aper_en);

    /* 2b. Enable doorbell self-ring GPA aperture (matches soc24.c:422 / nbif_v6_3_1.c:260-280) */
    if (adev->bar2_phys != 0ULL) {
        nbif_wreg32(adev,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_LOW_BASE_IDX,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_LOW,
                    static_cast<uint32_t>(adev->bar2_phys & 0xFFFFFFFFULL));
        nbif_wreg32(adev,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_HIGH_BASE_IDX,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_BASE_HIGH,
                    static_cast<uint32_t>(adev->bar2_phys >> 32));
        uint32_t selfring_cntl = 0u;
        selfring_cntl = RDNA4_REG_SET_FIELD(selfring_cntl,
                                            BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL,
                                            DOORBELL_SELFRING_GPA_APER_EN, 1u);
        selfring_cntl = RDNA4_REG_SET_FIELD(selfring_cntl,
                                            BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL,
                                            DOORBELL_SELFRING_GPA_APER_MODE, 1u);
        selfring_cntl = RDNA4_REG_SET_FIELD(selfring_cntl,
                                            BIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL,
                                            DOORBELL_SELFRING_GPA_APER_SIZE, 0u);
        nbif_wreg32(adev,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL_BASE_IDX,
                    regBIF_BX_PF0_DOORBELL_SELFRING_GPA_APER_CNTL,
                    selfring_cntl);
    }

    /* 3. Program SOC24 / NBIF 6.3.1 S2A doorbell routing entries (matching nbif_v6_3_1.c) */
    /* Entries 0 & 3: GC doorbells */
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL,
                0x30000007u);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL,
                0x3000000du);

    /* Entry 1: IH (DWORD offset = QWORD << 1, size = 8, AWID = 0x0, AWADDR = 0x0) */
    uint32_t db1 = nbif_rreg32(adev,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL_BASE_IDX,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL);
    db1 = RDNA4_REG_SET_FIELD(db1, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                              S2A_DOORBELL_PORT1_ENABLE, 1u);
    db1 = RDNA4_REG_SET_FIELD(db1, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                              S2A_DOORBELL_PORT1_AWID, 0x0u);
    db1 = RDNA4_REG_SET_FIELD(db1, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                              S2A_DOORBELL_PORT1_RANGE_OFFSET, (RDNA4_DOORBELL_IH << 1));
    db1 = RDNA4_REG_SET_FIELD(db1, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                              S2A_DOORBELL_PORT1_RANGE_SIZE, 8u);
    db1 = RDNA4_REG_SET_FIELD(db1, GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                              S2A_DOORBELL_PORT1_AWADDR_31_28_VALUE, 0x0u);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL,
                db1);

    /* Entry 2: SDMA (DWORD offset = QWORD << 1, size = 20 * num_instances = 40, AWID = 0xe, AWADDR = 0x3) */
    uint32_t db2 = nbif_rreg32(adev,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL_BASE_IDX,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL);
    db2 = RDNA4_REG_SET_FIELD(db2, GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                              S2A_DOORBELL_PORT2_ENABLE, 1u);
    db2 = RDNA4_REG_SET_FIELD(db2, GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                              S2A_DOORBELL_PORT2_AWID, 0xeu);
    db2 = RDNA4_REG_SET_FIELD(db2, GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                              S2A_DOORBELL_PORT2_RANGE_OFFSET, (RDNA4_DOORBELL_SDMA_ENGINE0 << 1));
    db2 = RDNA4_REG_SET_FIELD(db2, GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                              S2A_DOORBELL_PORT2_RANGE_SIZE,
                              RDNA4_DOORBELL_SDMA_RANGE * RDNA4_NUM_SDMA_RINGS);
    db2 = RDNA4_REG_SET_FIELD(db2, GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                              S2A_DOORBELL_PORT2_AWADDR_31_28_VALUE, 0x3u);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL,
                db2);

    /* Entry 4: VCN0 (DWORD offset = QWORD << 1, size = 8, AWID = 0x4, AWADDR = 0x4) */
    uint32_t db4 = nbif_rreg32(adev,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL_BASE_IDX,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL);
    db4 = RDNA4_REG_SET_FIELD(db4, GDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                              S2A_DOORBELL_PORT4_ENABLE, 1u);
    db4 = RDNA4_REG_SET_FIELD(db4, GDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                              S2A_DOORBELL_PORT4_AWID, 0x4u);
    db4 = RDNA4_REG_SET_FIELD(db4, GDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                              S2A_DOORBELL_PORT4_RANGE_OFFSET, (RDNA4_DOORBELL_VCN0_1 << 1));
    db4 = RDNA4_REG_SET_FIELD(db4, GDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                              S2A_DOORBELL_PORT4_RANGE_SIZE, 8u);
    db4 = RDNA4_REG_SET_FIELD(db4, GDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                              S2A_DOORBELL_PORT4_AWADDR_31_28_VALUE, 0x4u);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_4_CTRL,
                db4);

    /* Entry 5: VPE (DWORD offset = QWORD << 1, size = 4, AWID = 0xf, AWADDR = 0xf) */
    uint32_t db5 = nbif_rreg32(adev,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL_BASE_IDX,
                               regGDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL);
    db5 = RDNA4_REG_SET_FIELD(db5, GDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                              S2A_DOORBELL_PORT5_ENABLE, 1u);
    db5 = RDNA4_REG_SET_FIELD(db5, GDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                              S2A_DOORBELL_PORT5_AWID, 0xfu);
    db5 = RDNA4_REG_SET_FIELD(db5, GDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                              S2A_DOORBELL_PORT5_RANGE_OFFSET, (RDNA4_DOORBELL_VPE << 1));
    db5 = RDNA4_REG_SET_FIELD(db5, GDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                              S2A_DOORBELL_PORT5_RANGE_SIZE, 4u);
    db5 = RDNA4_REG_SET_FIELD(db5, GDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                              S2A_DOORBELL_PORT5_AWADDR_31_28_VALUE, 0xfu);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_5_CTRL,
                db5);

    rdna4_nbif_hdp_flush(adev);

    RDNA4_INFO("NBIF 6.3.1 initialized (doorbell aperture + S2A ranges enabled)");
    return RDNA4_OK;
}

void rdna4_nbif_gc_doorbell_init(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost) {
        return;
    }

    /*
     * Matches upstream Linux nbif_v6_3_1_gc_doorbell_init() called from
     * gfx_v12_0_hw_init() (gfx_v12_0.c:3850) AFTER PSP/RLC autoload &
     * GFXHUB enable so any PSP/RLC reset of S2A doorbell routing is restored.
     */
    uint32_t pre_aper = nbif_rreg32(adev,
                                    regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN_BASE_IDX,
                                    regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN);
    uint32_t pre_e0 = nbif_rreg32(adev,
                                  regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL_BASE_IDX,
                                  regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL);
    uint32_t pre_e3 = nbif_rreg32(adev,
                                  regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL_BASE_IDX,
                                  regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL);

    if (pre_aper != 0xFFFFFFFFu &&
        RDNA4_REG_GET_FIELD(pre_aper, RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN,
                            BIF_DOORBELL_APER_EN) == 0u) {
        uint32_t aper = RDNA4_REG_SET_FIELD(pre_aper,
                                            RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN,
                                            BIF_DOORBELL_APER_EN, 1u);
        nbif_wreg32(adev,
                    regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN_BASE_IDX,
                    regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN,
                    aper);
    }

    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL,
                0x30000007u);
    nbif_wreg32(adev,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL_BASE_IDX,
                regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL,
                0x3000000du);

    uint32_t post_e0 = nbif_rreg32(adev,
                                   regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL_BASE_IDX,
                                   regGDC_S2A0_S2A_DOORBELL_ENTRY_0_CTRL);
    uint32_t post_e3 = nbif_rreg32(adev,
                                   regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL_BASE_IDX,
                                   regGDC_S2A0_S2A_DOORBELL_ENTRY_3_CTRL);

    RDNA4_INFO("nbif: gc_doorbell_init aper=0x%08x ENTRY0 0x%08x->0x%08x ENTRY3 0x%08x->0x%08x\n",
               pre_aper, pre_e0, post_e0, pre_e3, post_e3);
}

void rdna4_nbif_hdp_flush(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost) {
        return;
    }

    rdna4_wmb();

    /* Direct CPU HDP memory coherency flush + RCC_CONFIG_MEMSIZE readback
     * (matches upstream amdgpu_hdp_generic_flush; avoids racing CP0 on
     * GPU_HDP_FLUSH_REQ and avoids 1ms stalls during early boot). */
    nbif_wreg32(adev,
                regBIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL_BASE_IDX,
                regBIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL,
                0u);

    uint32_t memsize = nbif_rreg32(adev,
                                   regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE_BASE_IDX,
                                   regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE);
    if (RDNA4_UNLIKELY(memsize == 0xFFFFFFFFu)) {
        if (!rdna4_pci_check_alive(adev)) {
            adev->device_lost = true;
        }
    }
    rdna4_mb();
}

uint64_t rdna4_nbif_get_vram_size(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost) {
        return 0;
    }

    uint32_t reg_val = nbif_rreg32(adev,
                                   regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE_BASE_IDX,
                                   regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE);
    if (reg_val == 0xFFFFFFFFu) {
        adev->device_lost = true;
        return 0;
    }

    uint32_t memsize_mb = RDNA4_REG_GET_FIELD(reg_val,
                                              RCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE,
                                              CONFIG_MEMSIZE);
    if (memsize_mb == 0) {
        return 0;
    }

    return static_cast<uint64_t>(memsize_mb) << 20;
}

int rdna4_nbif_read_vram_indirect(struct rdna4_device *adev,
                                  uint64_t vram_off,
                                  void *dst,
                                  uint32_t len)
{
    if (!adev || (!dst && len > 0)) {
        return RDNA4_ERR_INVAL;
    }
    if (len == 0) {
        return RDNA4_OK;
    }
    if (adev->device_lost) {
        return RDNA4_ERR_NODEV;
    }

    /* Fast path: BAR0 CPU-visible VRAM window */
    uint64_t vis_size = adev->gmc.vram_visible_size ? adev->gmc.vram_visible_size : adev->bar0_size;
    if (adev->bus.vram_read && vis_size > 0 &&
        vram_off < vis_size && static_cast<uint64_t>(len) <= (vis_size - vram_off)) {
        int rc = adev->bus.vram_read(adev->bus.ctx, vram_off, dst, static_cast<uint64_t>(len));
        if (rc == RDNA4_OK) {
            return RDNA4_OK;
        }
    }

    if (!adev->bus.mmio_read32 || !adev->bus.mmio_write32) {
        return RDNA4_ERR_IO;
    }

    /* Indirect MM_INDEX (bit 31 = VRAM) + MM_INDEX_HI + MM_DATA path */
    if (adev->global_lock) {
        rdna4_mutex_lock(adev->global_lock);
    }

    auto *out = static_cast<uint8_t *>(dst);
    uint32_t remaining = len;
    uint64_t pos = vram_off;
    uint32_t cached_hi = 0xFFFFFFFFu;

    /* Leading unaligned bytes */
    uint32_t misalign = static_cast<uint32_t>(pos & 3u);
    if (misalign != 0) {
        uint32_t dw = nbif_read_vram_dw(adev, pos & ~3ULL, &cached_hi);
        if (RDNA4_UNLIKELY(dw == 0xFFFFFFFFu) && !rdna4_pci_check_alive(adev)) {
            adev->device_lost = true;
            goto out_unlock;
        }
        uint32_t take = RDNA4_MIN(remaining, 4u - misalign);
        uint8_t tmp[4];
        memcpy(tmp, &dw, 4u);
        memcpy(out, tmp + misalign, take);
        out += take;
        pos += take;
        remaining -= take;
    }

    /* Aligned 32-bit dword bulk loop */
    while (remaining >= 4u) {
        uint32_t dw = nbif_read_vram_dw(adev, pos, &cached_hi);
        if (RDNA4_UNLIKELY(dw == 0xFFFFFFFFu) && !rdna4_pci_check_alive(adev)) {
            adev->device_lost = true;
            goto out_unlock;
        }
        memcpy(out, &dw, 4u);
        out += 4u;
        pos += 4u;
        remaining -= 4u;
    }

    /* Trailing partial bytes */
    if (remaining > 0) {
        uint32_t dw = nbif_read_vram_dw(adev, pos, &cached_hi);
        if (RDNA4_UNLIKELY(dw == 0xFFFFFFFFu) && !rdna4_pci_check_alive(adev)) {
            adev->device_lost = true;
            goto out_unlock;
        }
        uint8_t tmp[4];
        memcpy(tmp, &dw, 4u);
        memcpy(out, tmp, remaining);
    }

out_unlock:
    if (adev->global_lock) {
        rdna4_mutex_unlock(adev->global_lock);
    }

    return adev->device_lost ? RDNA4_ERR_NODEV : RDNA4_OK;
}

} /* extern "C" */
