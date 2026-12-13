/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * PSP 14.0.2 / 14.0.3 (MP0 / MPASP) bring-up, bootloader component staging,
 * GPCOM kernel ring, TMR reservation, IP firmware authentication, and autoload
 * for Navi 44 / Navi 48 (RDNA 4 / GFX1200).
 *
 * Register polling and command sequences derived from upstream Linux
 * amdgpu psp_v14_0.c / amdgpu_psp.c (Copyright Advanced Micro Devices, Inc., MIT).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/amd_ucode_hdr.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/ip_discovery.h"
#include "hw/psp_14_0_2_regs.h"
#include "hw/smu_14_0_2_regs.h"

static_assert(sizeof(struct psp_gfx_rb_frame) == 64u, "psp_gfx_rb_frame must be 64 bytes");
static_assert(sizeof(struct psp_gfx_cmd_resp) == 1024u, "psp_gfx_cmd_resp must be 1024 bytes");

/* PSP Bootloader C2PMSG_35 Command IDs (from amdgpu_psp.h, MIT) */
#define PSP14_BL_LOAD_SYSDRV        0x00010000u
#define PSP14_BL_LOAD_SOSDRV        0x00020000u
#define PSP14_BL_LOAD_KEY_DATABASE  0x00080000u
#define PSP14_BL_LOAD_SOCDRV        0x000B0000u
#define PSP14_BL_LOAD_HADDRV        0x000C0000u
#define PSP14_BL_LOAD_INTFDRV       0x000D0000u
#define PSP14_BL_LOAD_RASDRV        0x000E0000u
#define PSP14_BL_LOAD_IPKEYMGRDRV   0x000F0000u
#define PSP14_BL_LOAD_TOS_SPL_TABLE 0x10000000u
#define PSP14_BL_LOAD_SPDMDRV       0x20000000u

/* PSP GFX Control C2PMSG_64 Command/Status Masks (from psp_gfx_if.h, MIT) */
#define PSP14_GFX_CTRL_DESTROY_RINGS  0x00030000u
#define PSP14_MBOX_TOS_RESP_FLAG      0x80000000u
#define PSP14_MBOX_TOS_RESP_MASK      0x8000FFFFu
#define PSP14_BL_STATUS_MASK          0x0000FFFFu

/* Buffer & TMR Sizing Constants */
#define PSP14_RING_SIZE_BYTES         RDNA4_PAGE_SIZE
#define PSP14_CMD_BUF_SIZE_BYTES      RDNA4_PAGE_SIZE
#define PSP14_FENCE_BUF_SIZE_BYTES    RDNA4_PAGE_SIZE
#define PSP14_BL_STAGING_SIZE_BYTES   (1ULL * 1024ULL * 1024ULL)
#define PSP14_TMR_DEFAULT_SIZE        (4ULL * 1024ULL * 1024ULL)
#define PSP14_TMR_ALIGNMENT           (1ULL * 1024ULL * 1024ULL)

#define PSP14_WAIT_TIMEOUT_US         5000000u  /* 5 s register poll timeout (matches psp_v14_0 retry loop) */
#define PSP14_FENCE_TIMEOUT_US        5000000u  /* 5 s ring command timeout */

#define PSP14_GART_UC_PTE_FLAGS \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_MTYPE_UC | \
     AMDGPU_PTE_IS_PTE)

static inline uint64_t psp14_buf_mc_addr(const struct rdna4_dma_buf *buf)
{
    return (buf->gpu_addr != 0ULL) ? buf->gpu_addr : buf->dma_addr;
}

static bool psp14_uses_boot_time_tmr(const struct rdna4_device *adev)
{
    uint32_t mp0_ver = rdna4_ip_version(adev, RDNA4_MP0_HWIP, 0u);
    /* Linux amdgpu_psp.c:192-193, 1119-1135: PSP 14.0.2/14.0.3 (Navi 44/48)
     * use IFWI boot-time TMR with autoload_supported=true, skipping SETUP/DESTROY_TMR. */
    return (mp0_ver == RDNA4_NAVI44_PSP_VER || mp0_ver == RDNA4_NAVI48_PSP_VER);
}

static int psp14_dma_alloc(struct rdna4_device *adev,
                           struct rdna4_dma_buf *buf,
                           uint64_t size,
                           uint64_t align)
{
    uint32_t flags = RDNA4_DMA_COHERENT | RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO;
    uint64_t host_align = RDNA4_PAGE_SIZE;

    /*
     * When GART is active, avoid requesting physically contiguous multi-page
     * host allocations (e.g. 256 contiguous 1 MiB-aligned pages on XNU); GART
     * mapping provides the exact GPU MC VA alignment required by PSP.
     */
    if (!adev->gmc.initialized) {
        flags |= RDNA4_DMA_CONTIGUOUS;
        host_align = align;
    }

    int rc = rdna4_dma_alloc(buf, size, host_align, flags);
    if (rc != RDNA4_OK)
        return rc;

    if (adev->gmc.initialized) {
        rc = rdna4_gmc12_gart_map_aligned(adev, buf, PSP14_GART_UC_PTE_FLAGS, align);
        if (rc != RDNA4_OK) {
            rdna4_dma_free_guarded(adev, buf);
            return rc;
        }
    }

    return RDNA4_OK;
}

static void psp14_dma_free(struct rdna4_device *adev, struct rdna4_dma_buf *buf)
{
    if (!buf || !buf->cpu_addr)
        return;

    if (buf->gpu_addr != 0ULL && adev != NULL && adev->gmc.initialized)
        rdna4_gmc12_gart_unmap(adev, buf);

    rdna4_dma_free_guarded(adev, buf);
}

static int psp14_wait_reg(struct rdna4_device *adev,
                          uint32_t reg_offset,
                          uint32_t expected,
                          uint32_t mask,
                          bool check_changed,
                          uint32_t timeout_us,
                          uint32_t *out_val)
{
    uint32_t val = 0;
    uint32_t elapsed = 0;
    const uint32_t spin_limit_us = 1000u;

    while (elapsed <= timeout_us) {
        if (RDNA4_UNLIKELY(adev->device_lost))
            return RDNA4_ERR_NODEV;

        val = rdna4_rreg32(adev, reg_offset);
        if (RDNA4_UNLIKELY(val == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(adev)) {
                adev->device_lost = true;
                return RDNA4_ERR_NODEV;
            }
        }

        if (check_changed) {
            if (val != expected && val != 0xFFFFFFFFu) {
                if (out_val)
                    *out_val = val;
                return RDNA4_OK;
            }
        } else {
            if ((val & mask) == expected) {
                if (out_val)
                    *out_val = val;
                return RDNA4_OK;
            }
        }

        if (elapsed < spin_limit_us) {
            rdna4_udelay(10u);
            elapsed += 10u;
        } else {
            rdna4_msleep(1u);
            elapsed += 1000u;
        }
    }

    if (out_val)
        *out_val = val;
    RDNA4_ERR("psp14: reg 0x%x poll timeout (val=0x%08x, mask=0x%08x, exp=0x%08x)\n",
              reg_offset, val, mask, expected);
    return RDNA4_ERR_TIMEOUT;
}

static bool psp14_is_sos_alive(struct rdna4_device *adev)
{
    uint32_t sol = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_81);
    if (RDNA4_UNLIKELY(sol == 0xFFFFFFFFu)) {
        if (!rdna4_pci_check_alive(adev))
            adev->device_lost = true;
        return false;
    }
    return sol != 0u;
}

static int psp14_wait_for_bootloader(struct rdna4_device *adev)
{
    uint32_t reg_addr = rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                                       regMPASP_SMN_C2PMSG_35_BASE_IDX,
                                       regMPASP_SMN_C2PMSG_35);
    uint32_t val = 0;
    int rc = psp14_wait_reg(adev, reg_addr, PSP_BL_READY_FLAG, PSP_BL_READY_FLAG,
                            false, PSP14_WAIT_TIMEOUT_US, &val);
    if (rc != RDNA4_OK)
        return rc;

    if ((val & PSP14_BL_STATUS_MASK) != 0u) {
        RDNA4_WARN("psp14: bootloader C2PMSG_35 status=0x%04x\n",
                   val & PSP14_BL_STATUS_MASK);
    }

    return RDNA4_OK;
}

struct psp14_bl_staging {
    struct rdna4_dma_buf     dma;
    struct rdna4_vram_region vram;
    bool                     in_vram;
    void                    *cpu_addr;
    uint64_t                 mc_addr;
    uint64_t                 size;
};

static void psp14_log_regs(struct rdna4_device *adev, const char *tag)
{
    uint32_t c35 = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_35);
    uint32_t c36 = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_36);
    uint32_t c64 = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_64);
    uint32_t c81 = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_81);
    uint32_t mm_fault = adev->gmc.initialized
                            ? RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0,
                                           regMMVM_L2_PROTECTION_FAULT_STATUS_LO32)
                            : 0u;
    uint32_t smu_flags = (!adev->is_simulated)
                             ? rdna4_smn_rreg32(adev, SMU14_MP1_FIRMWARE_FLAGS_SMN_ADDR)
                             : 0u;
    RDNA4_INFO("psp14: [%s] C2PMSG_35=0x%08x C2PMSG_36=0x%08x C2PMSG_64=0x%08x "
               "C2PMSG_81=0x%08x MM_FAULT=0x%08x SMU_FLAGS=0x%08x\n",
               tag, c35, c36, c64, c81, mm_fault, smu_flags);
}

static int psp14_bl_staging_alloc(struct rdna4_device *adev, struct psp14_bl_staging *st)
{
    memset(st, 0, sizeof(*st));
    st->size = PSP14_BL_STAGING_SIZE_BYTES;

    /*
     * Prefer 1 MiB-aligned CPU-visible BAR0 VRAM on real Navi 44 silicon
     * (matching upstream amdgpu_psp.c:709 debug_use_vram_fw_buf / SR-IOV path).
     * This removes any PCIe/TB3 GART walk dependency during PSP bootloader bring-up.
     */
    if (!adev->is_simulated && adev->vram_alloc != NULL && adev->bus.vram_cpu_ptr != NULL) {
        int vrc = rdna4_vram_alloc(adev, st->size, PSP14_BL_STAGING_SIZE_BYTES,
                                   true, &st->vram);
        if (vrc == RDNA4_OK) {
            void *cpu = adev->bus.vram_cpu_ptr(adev->bus.ctx, st->vram.offset, st->size);
            if (cpu != NULL) {
                st->in_vram  = true;
                st->cpu_addr = cpu;
                st->mc_addr  = adev->gmc.vram_start + st->vram.offset;
                return RDNA4_OK;
            }
            RDNA4_WARN("psp14: vram_cpu_ptr returned NULL for BL staging off=0x%llx; falling back to GART\n",
                       (unsigned long long)st->vram.offset);
            rdna4_vram_free(adev, &st->vram);
            memset(&st->vram, 0, sizeof(st->vram));
        } else {
            RDNA4_WARN("psp14: VRAM BL staging alloc failed (rc=%d); falling back to GART\n", vrc);
        }
    }

    int rc = psp14_dma_alloc(adev, &st->dma, st->size, PSP14_BL_STAGING_SIZE_BYTES);
    if (rc != RDNA4_OK)
        return rc;

    st->in_vram  = false;
    st->cpu_addr = st->dma.cpu_addr;
    st->mc_addr  = psp14_buf_mc_addr(&st->dma);
    return RDNA4_OK;
}

static void psp14_bl_staging_free(struct rdna4_device *adev, struct psp14_bl_staging *st)
{
    if (!st)
        return;
    if (st->in_vram) {
        if (adev && adev->vram_alloc != NULL && st->vram.size > 0ULL)
            rdna4_vram_free(adev, &st->vram);
    } else {
        psp14_dma_free(adev, &st->dma);
    }
    memset(st, 0, sizeof(*st));
}

static int psp14_bl_load_component(struct rdna4_device *adev,
                                   struct psp14_bl_staging *staging,
                                   const uint8_t *comp_data,
                                   uint32_t comp_size,
                                   uint32_t bl_cmd,
                                   bool is_sos,
                                   const char *comp_name)
{
    if (!comp_data || comp_size == 0u)
        return RDNA4_OK;

    if (psp14_is_sos_alive(adev))
        return RDNA4_OK;

    if (comp_size > staging->size) {
        RDNA4_ERR("psp14: bootloader component size %u exceeds staging %llu\n",
                  comp_size, (unsigned long long)staging->size);
        return RDNA4_ERR_OVERFLOW;
    }

    int rc = psp14_wait_for_bootloader(adev);
    if (rc != RDNA4_OK) {
        psp14_log_regs(adev, "bl-pre-timeout");
        return rc;
    }

    memset(staging->cpu_addr, 0, (size_t)staging->size);
    memcpy(staging->cpu_addr, comp_data, comp_size);
    if (staging->in_vram) {
        rdna4_wmb();
        rdna4_nbif_hdp_flush(adev);
    } else {
        rdna4_dma_sync_for_device(&staging->dma);
        rdna4_wmb();
    }

    uint64_t mc_addr = staging->mc_addr;
    if ((mc_addr & 0xFFFFFULL) != 0ULL) {
        RDNA4_ERR("psp14: bootloader staging mc_addr 0x%llx is not 1 MiB aligned\n",
                  (unsigned long long)mc_addr);
        return RDNA4_ERR_INVAL;
    }
    uint32_t sol_before = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_81);

    RDNA4_INFO("psp14: %s -> C2PMSG_36=0x%08x (mc=0x%012llx, %s) C2PMSG_35=0x%08x\n",
               comp_name, (uint32_t)(mc_addr >> 20), (unsigned long long)mc_addr,
               staging->in_vram ? "VRAM" : "GART", bl_cmd);

    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_36,
                 (uint32_t)(mc_addr >> 20));
    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_35, bl_cmd);

    if (is_sos) {
        if (!adev->is_simulated)
            rdna4_msleep(20);
        uint32_t sol_addr = rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                                           regMPASP_SMN_C2PMSG_81_BASE_IDX,
                                           regMPASP_SMN_C2PMSG_81);
        rc = psp14_wait_reg(adev, sol_addr, sol_before, 0xFFFFFFFFu,
                            true, PSP14_WAIT_TIMEOUT_US, NULL);
    } else {
        rc = psp14_wait_for_bootloader(adev);
    }

    if (rc != RDNA4_OK || !adev->is_simulated)
        psp14_log_regs(adev, comp_name);

    return rc;
}

static const struct psp_fw_bin_desc *
psp14_find_sos_bin(const struct psp_fw_bin_desc *bins, uint32_t count, enum psp_fw_type type)
{
    for (uint32_t i = 0; i < count; i++) {
        if (bins[i].fw_type == (uint32_t)type && bins[i].size_bytes > 0u)
            return &bins[i];
    }
    return NULL;
}

static bool psp14_parse_sos_bins(const struct rdna4_fw_blob *sos_blob,
                                 const struct common_firmware_header **out_common,
                                 const struct psp_fw_bin_desc **out_bins,
                                 uint32_t *out_count)
{
    if (!sos_blob || !sos_blob->valid || !sos_blob->data)
        return false;

    if (sos_blob->hdr_ver_major != 2u ||
        sos_blob->size < sizeof(struct psp_firmware_header_v2_0))
        return false;

    const struct common_firmware_header *common =
        (const struct common_firmware_header *)sos_blob->data;
    const struct psp_fw_bin_desc *bins = NULL;
    uint32_t raw_count = 0u;
    uint32_t bin_count = 0u;
    uint32_t table_off = 0u;

    if (sos_blob->hdr_ver_minor == 1u) {
        if (sos_blob->size < sizeof(struct psp_firmware_header_v2_1))
            return false;
        const struct psp_firmware_header_v2_1 *hdr21 =
            (const struct psp_firmware_header_v2_1 *)sos_blob->data;
        raw_count = hdr21->psp_fw_bin_count;
        bin_count = raw_count;
        /* Per amdgpu_psp.c:4770-4773: trim aux entries for primary SOS boot */
        if (hdr21->psp_aux_fw_bin_index <= bin_count)
            bin_count -= hdr21->psp_aux_fw_bin_index;
        table_off = (uint32_t)offsetof(struct psp_firmware_header_v2_1, psp_fw_bin);
        bins = hdr21->psp_fw_bin;
    } else if (sos_blob->hdr_ver_minor == 0u) {
        const struct psp_firmware_header_v2_0 *hdr20 =
            (const struct psp_firmware_header_v2_0 *)sos_blob->data;
        raw_count = hdr20->psp_fw_bin_count;
        bin_count = raw_count;
        table_off = (uint32_t)offsetof(struct psp_firmware_header_v2_0, psp_fw_bin);
        bins = hdr20->psp_fw_bin;
    } else {
        return false;
    }

    if (raw_count == 0u ||
        (uint64_t)table_off + (uint64_t)raw_count * (uint64_t)sizeof(struct psp_fw_bin_desc) >
            (uint64_t)sos_blob->size) {
        return false;
    }

    if (out_common)
        *out_common = common;
    if (out_bins)
        *out_bins = bins;
    if (out_count)
        *out_count = bin_count;
    return true;
}

static bool psp14_find_embedded_toc(const struct rdna4_device *adev,
                                    const uint8_t **out_data,
                                    uint32_t *out_size)
{
    if (out_data)
        *out_data = NULL;
    if (out_size)
        *out_size = 0u;
    if (!adev)
        return false;

    const struct rdna4_fw_blob *sos_blob = &adev->fw[RDNA4_FW_PSP_SOS];
    const struct common_firmware_header *common = NULL;
    const struct psp_fw_bin_desc *bins = NULL;
    uint32_t bin_count = 0u;

    if (!psp14_parse_sos_bins(sos_blob, &common, &bins, &bin_count))
        return false;

    const struct psp_fw_bin_desc *desc =
        psp14_find_sos_bin(bins, bin_count, PSP_FW_TYPE_PSP_TOC);
    if (!desc)
        return false;

    uint64_t comp_off = (uint64_t)common->ucode_array_offset_bytes +
                        (uint64_t)desc->offset_bytes;
    if (comp_off > (uint64_t)sos_blob->size ||
        (uint64_t)desc->size_bytes > (uint64_t)sos_blob->size - comp_off) {
        RDNA4_ERR("psp14: embedded PSP_TOC descriptor out of bounds (off=0x%llx, size=%u, blob=%u)\n",
                  (unsigned long long)comp_off, desc->size_bytes, sos_blob->size);
        return false;
    }

    if (out_data)
        *out_data = sos_blob->data + comp_off;
    if (out_size)
        *out_size = desc->size_bytes;
    return true;
}

static bool psp14_has_toc_available(const struct rdna4_device *adev)
{
    if (!adev)
        return false;

    const uint8_t *toc_data = NULL;
    uint32_t toc_size = 0u;
    if (psp14_find_embedded_toc(adev, &toc_data, &toc_size))
        return true;

    const struct rdna4_fw_blob *gc_toc = &adev->fw[RDNA4_FW_GC_TOC];
    return (gc_toc->valid && gc_toc->data != NULL && gc_toc->ucode_size > 0u);
}

static int psp14_bootloader_bringup(struct rdna4_device *adev)
{
    RDNA4_INFO("psp14: MP0 bases=[0x%x,0x%x,0x%x,0x%x] C2PMSG_35_off=0x%x C2PMSG_81_off=0x%x\n",
               adev->reg_offset[RDNA4_MP0_HWIP][0][0],
               adev->reg_offset[RDNA4_MP0_HWIP][0][1],
               adev->reg_offset[RDNA4_MP0_HWIP][0][2],
               adev->reg_offset[RDNA4_MP0_HWIP][0][3],
               rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                              regMPASP_SMN_C2PMSG_35_BASE_IDX, regMPASP_SMN_C2PMSG_35),
               rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                              regMPASP_SMN_C2PMSG_81_BASE_IDX, regMPASP_SMN_C2PMSG_81));
    psp14_log_regs(adev, "bl-entry");

    /* Fast path: SOS already alive (VBIOS / pre-booted ASP / warm resume). */
    if (psp14_is_sos_alive(adev)) {
        RDNA4_INFO("psp14: SOS already alive (C2PMSG_81=0x%08x)\n",
                   RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_81));
        adev->psp.sos_loaded = true;
        return RDNA4_OK;
    }

    int rc = psp14_wait_for_bootloader(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("psp14: bootloader not ready (rc=%d)\n", rc);
        psp14_log_regs(adev, "bl-not-ready");
        return rc;
    }

    const struct rdna4_fw_blob *sos_blob = &adev->fw[RDNA4_FW_PSP_SOS];
    if (!sos_blob->valid || !sos_blob->data) {
        RDNA4_ERR("psp14: SOS not alive and psp_14_0_*_sos.bin not staged\n");
        return RDNA4_ERR_NOENT;
    }

    const struct common_firmware_header *common = NULL;
    const struct psp_fw_bin_desc *bins = NULL;
    uint32_t bin_count = 0u;

    if (!psp14_parse_sos_bins(sos_blob, &common, &bins, &bin_count)) {
        RDNA4_ERR("psp14: unsupported or invalid SOS firmware header %u.%u\n",
                  sos_blob->hdr_ver_major, sos_blob->hdr_ver_minor);
        return RDNA4_ERR_INVAL;
    }

    struct psp14_bl_staging staging;
    rc = psp14_bl_staging_alloc(adev, &staging);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("psp14: failed to allocate 1 MiB bootloader staging buffer\n");
        return rc;
    }

    /*
     * Exact psp_v14_0 bootloader load order (from upstream amdgpu_psp.c psp_hw_start
     * + psp_v14_0.c psp_v14_0_funcs:679-700). Note: psp_v14_0_funcs intentionally
     * does NOT hook bootloader_load_spdm_drv even though type 11 is present in SOS bin.
     */
    static const struct {
        enum psp_fw_type fw_type;
        uint32_t         bl_cmd;
        bool             is_sos;
        const char      *name;
    } bl_seq[] = {
        { PSP_FW_TYPE_PSP_KDB,          PSP14_BL_LOAD_KEY_DATABASE,  false, "KDB" },
        { PSP_FW_TYPE_PSP_SPL,          PSP14_BL_LOAD_TOS_SPL_TABLE, false, "SPL" },
        { PSP_FW_TYPE_PSP_SYS_DRV,      PSP14_BL_LOAD_SYSDRV,        false, "SYS_DRV" },
        { PSP_FW_TYPE_PSP_SOC_DRV,      PSP14_BL_LOAD_SOCDRV,        false, "SOC_DRV" },
        { PSP_FW_TYPE_PSP_INTF_DRV,     PSP14_BL_LOAD_INTFDRV,       false, "INTF_DRV" },
        { PSP_FW_TYPE_PSP_DBG_DRV,      PSP14_BL_LOAD_HADDRV,        false, "HAD_DRV" },
        { PSP_FW_TYPE_PSP_RAS_DRV,      PSP14_BL_LOAD_RASDRV,        false, "RAS_DRV" },
        { PSP_FW_TYPE_PSP_IPKEYMGR_DRV, PSP14_BL_LOAD_IPKEYMGRDRV,   false, "IPKEYMGR_DRV" },
        { PSP_FW_TYPE_PSP_SOS,          PSP14_BL_LOAD_SOSDRV,        true,  "SOS" },
    };

    for (uint32_t i = 0; i < (uint32_t)RDNA4_ARRAY_SIZE(bl_seq); i++) {
        const struct psp_fw_bin_desc *desc =
            psp14_find_sos_bin(bins, bin_count, bl_seq[i].fw_type);
        if (!desc)
            continue;

        uint64_t comp_off = (uint64_t)common->ucode_array_offset_bytes +
                            (uint64_t)desc->offset_bytes;
        if (comp_off + (uint64_t)desc->size_bytes > (uint64_t)sos_blob->size) {
            RDNA4_ERR("psp14: %s descriptor out of bounds\n", bl_seq[i].name);
            rc = RDNA4_ERR_INVAL;
            break;
        }

        RDNA4_INFO("psp14: bootloader loading %s (ver=0x%08x, %u bytes)\n",
                   bl_seq[i].name, desc->fw_version, desc->size_bytes);
        rc = psp14_bl_load_component(adev, &staging,
                                     sos_blob->data + comp_off,
                                     desc->size_bytes,
                                     bl_seq[i].bl_cmd,
                                     bl_seq[i].is_sos,
                                     bl_seq[i].name);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("psp14: bootloader failed to load %s (rc=%d)\n",
                      bl_seq[i].name, rc);
            break;
        }
    }

    psp14_bl_staging_free(adev, &staging);

    if (rc != RDNA4_OK)
        return rc;

    if (!psp14_is_sos_alive(adev)) {
        RDNA4_ERR("psp14: SOS sign-of-life (C2PMSG_81) remained zero after load\n");
        return RDNA4_ERR_TIMEOUT;
    }

    adev->psp.sos_loaded = true;
    RDNA4_INFO("psp14: SOS alive (C2PMSG_81=0x%08x)\n",
               RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_81));
    return RDNA4_OK;
}

static int psp14_ring_create(struct rdna4_device *adev)
{
    struct rdna4_psp_state *psp = &adev->psp;
    uint32_t c2p64_addr = rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                                         regMPASP_SMN_C2PMSG_64_BASE_IDX,
                                         regMPASP_SMN_C2PMSG_64);

    /* Wait for sOS ready for ring creation (psp_v14_0.c:308 checks bit 31 only) */
    int rc = psp14_wait_reg(adev, c2p64_addr,
                            PSP14_MBOX_TOS_RESP_FLAG, PSP14_MBOX_TOS_RESP_FLAG,
                            false, PSP14_WAIT_TIMEOUT_US, NULL);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("psp14: sOS not ready for ring creation (rc=%d)\n", rc);
        return rc;
    }

    uint64_t ring_mc = psp14_buf_mc_addr(&psp->ring_buf);

    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_69,
                 (uint32_t)(ring_mc & 0xFFFFFFFFULL));
    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_70,
                 (uint32_t)(ring_mc >> 32));
    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_71,
                 (uint32_t)psp->ring_buf.size);
    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_64,
                 ((uint32_t)PSP_RING_TYPE_KM) << 16);

    if (!adev->is_simulated)
        rdna4_msleep(20);

    rc = psp14_wait_reg(adev, c2p64_addr,
                        PSP14_MBOX_TOS_RESP_FLAG, PSP14_MBOX_TOS_RESP_MASK,
                        false, PSP14_WAIT_TIMEOUT_US, NULL);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("psp14: KM ring creation failed (rc=%d)\n", rc);
        psp14_log_regs(adev, "ring-create-fail");
        return rc;
    }

    psp->ring_wptr = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_67);
    RDNA4_INFO("psp14: KM ring created at mc=0x%llx size=%u wptr=%u\n",
               (unsigned long long)ring_mc, (uint32_t)psp->ring_buf.size, psp->ring_wptr);
    return RDNA4_OK;
}

static int psp14_ring_stop(struct rdna4_device *adev)
{
    if (adev->device_lost)
        return RDNA4_ERR_NODEV;

    uint32_t c2p64_addr = rdna4_reg_addr(adev, RDNA4_MP0_HWIP, 0,
                                         regMPASP_SMN_C2PMSG_64_BASE_IDX,
                                         regMPASP_SMN_C2PMSG_64);

    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_64,
                 PSP14_GFX_CTRL_DESTROY_RINGS);

    if (!adev->is_simulated)
        rdna4_msleep(20);

    return psp14_wait_reg(adev, c2p64_addr,
                          PSP14_MBOX_TOS_RESP_FLAG, PSP14_MBOX_TOS_RESP_MASK,
                          false, PSP14_WAIT_TIMEOUT_US, NULL);
}

/*
 * Caller must hold adev->psp.lock and have populated the command payload in
 * (struct psp_gfx_cmd_resp *)adev->psp.cmd_buf.cpu_addr.
 * Never allocates psp_gfx_cmd_resp on the kernel stack.
 */
static int psp14_submit_cmd_locked(struct rdna4_device *adev)
{
    struct rdna4_psp_state *psp = &adev->psp;
    if (RDNA4_UNLIKELY(adev->device_lost))
        return RDNA4_ERR_NODEV;

    struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)psp->cmd_buf.cpu_addr;
    cmd->buf_size    = (uint32_t)sizeof(struct psp_gfx_cmd_resp);
    cmd->buf_version = PSP_GFX_CMD_BUF_VERSION;
    memset(&cmd->resp, 0, sizeof(cmd->resp));

    rdna4_dma_sync_for_device(&psp->cmd_buf);
    rdna4_wmb();

    uint32_t ring_size_dw  = (uint32_t)(psp->ring_buf.size / 4u);
    uint32_t frame_size_dw = (uint32_t)(sizeof(struct psp_gfx_rb_frame) / 4u);
    uint32_t num_frames    = ring_size_dw / frame_size_dw;

    uint32_t wptr = RREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_67);
    if (RDNA4_UNLIKELY(wptr == 0xFFFFFFFFu)) {
        if (!rdna4_pci_check_alive(adev)) {
            adev->device_lost = true;
            return RDNA4_ERR_NODEV;
        }
    }

    wptr %= ring_size_dw;
    uint32_t frame_idx = wptr / frame_size_dw;
    if (frame_idx >= num_frames)
        frame_idx = 0u;

    struct psp_gfx_rb_frame *frames = (struct psp_gfx_rb_frame *)psp->ring_buf.cpu_addr;
    struct psp_gfx_rb_frame *frame  = &frames[frame_idx];

    uint64_t cmd_mc   = psp14_buf_mc_addr(&psp->cmd_buf);
    uint64_t fence_mc = psp14_buf_mc_addr(&psp->fence_buf);
    uint32_t next_seq = ++psp->fence_seq;

    memset(frame, 0, sizeof(*frame));
    frame->cmd_buf_addr_lo = (uint32_t)(cmd_mc & 0xFFFFFFFFULL);
    frame->cmd_buf_addr_hi = (uint32_t)(cmd_mc >> 32);
    frame->cmd_buf_size    = (uint32_t)sizeof(struct psp_gfx_cmd_resp);
    frame->fence_addr_lo   = (uint32_t)(fence_mc & 0xFFFFFFFFULL);
    frame->fence_addr_hi   = (uint32_t)(fence_mc >> 32);
    frame->fence_value     = next_seq;

    rdna4_dma_sync_for_device(&psp->ring_buf);
    rdna4_nbif_hdp_flush(adev);
    rdna4_wmb();

    uint32_t next_wptr = (wptr + frame_size_dw) % ring_size_dw;
    psp->ring_wptr = next_wptr;
    WREG32_SOC24(adev, RDNA4_MP0_HWIP, 0, regMPASP_SMN_C2PMSG_67, next_wptr);

    volatile uint32_t *fence_ptr = (volatile uint32_t *)psp->fence_buf.cpu_addr;
    uint32_t elapsed = 0;
    uint32_t sleep_ms = 0;
    const uint32_t spin_limit_us = 1000u;
    bool signaled = false;

    while (elapsed <= PSP14_FENCE_TIMEOUT_US) {
        if (RDNA4_UNLIKELY(adev->device_lost))
            return RDNA4_ERR_NODEV;

        rdna4_dma_sync_for_cpu(&psp->fence_buf);
        rdna4_rmb();
        if (*fence_ptr == next_seq) {
            signaled = true;
            break;
        }

        if (elapsed < spin_limit_us) {
            rdna4_udelay(20u);
            elapsed += 20u;
        } else {
            rdna4_msleep(1u);
            elapsed += 1000u;
            sleep_ms++;
            if ((sleep_ms % 50u) == 0u && !rdna4_pci_check_alive(adev))
                return RDNA4_ERR_NODEV;
        }
    }

    if (!signaled) {
        RDNA4_ERR("psp14: cmd 0x%x fence timeout (got=%u, exp=%u)\n",
                  cmd->cmd_id, *fence_ptr, next_seq);
        psp14_log_regs(adev, "cmd-fence-timeout");
        return RDNA4_ERR_TIMEOUT;
    }

    rdna4_dma_sync_for_cpu(&psp->cmd_buf);
    rdna4_rmb();

    if (cmd->resp.status != 0u) {
        RDNA4_ERR("psp14: cmd 0x%x failed with resp.status=0x%08x\n",
                  cmd->cmd_id, cmd->resp.status);
        return RDNA4_ERR_IO;
    }

    return RDNA4_OK;
}

static int psp14_ensure_blob_staging(struct rdna4_device *adev,
                                     struct rdna4_fw_blob *blob,
                                     uint32_t slice_size)
{
    uint64_t need = RDNA4_ALIGN_UP((uint64_t)slice_size, RDNA4_PAGE_SIZE);
    if (blob->gpu_buf.cpu_addr != NULL && blob->gpu_buf.size >= need)
        return RDNA4_OK;

    if (blob->gpu_buf.cpu_addr != NULL)
        psp14_dma_free(adev, &blob->gpu_buf);

    return psp14_dma_alloc(adev, &blob->gpu_buf, need, RDNA4_PAGE_SIZE);
}

static int psp14_load_toc_locked(struct rdna4_device *adev, uint64_t *out_tmr_size)
{
    const uint8_t *toc_data = NULL;
    uint32_t toc_size = 0u;
    bool from_sos = psp14_find_embedded_toc(adev, &toc_data, &toc_size);

    /*
     * Upstream psp_v14_0.c:69-78 + amdgpu_psp.c:1094-1103, 4582-4587:
     * PSP 14.0.2/14.0.3 always extracts PSP_FW_TYPE_PSP_TOC from psp_14_0_*_sos.bin
     * (even when SOS was already alive). Fall back to RDNA4_FW_GC_TOC only if SOS
     * is absent or has no embedded PSP_TOC entry (e.g. synthetic unit tests).
     */
    if (!from_sos) {
        const struct rdna4_fw_blob *gc_toc = &adev->fw[RDNA4_FW_GC_TOC];
        if (!gc_toc->valid || !gc_toc->data || gc_toc->ucode_size == 0u ||
            (uint64_t)gc_toc->ucode_offset + (uint64_t)gc_toc->ucode_size >
                (uint64_t)gc_toc->size) {
            return RDNA4_ERR_NOENT;
        }
        toc_data = gc_toc->data + gc_toc->ucode_offset;
        toc_size = gc_toc->ucode_size;
    }

    uint64_t need = RDNA4_ALIGN_UP((uint64_t)toc_size, RDNA4_PAGE_SIZE);
    struct rdna4_dma_buf toc_buf;
    memset(&toc_buf, 0, sizeof(toc_buf));
    int rc = psp14_dma_alloc(adev, &toc_buf, need, RDNA4_PAGE_SIZE);
    if (rc != RDNA4_OK)
        return rc;

    memset(toc_buf.cpu_addr, 0, (size_t)toc_buf.size);
    memcpy(toc_buf.cpu_addr, toc_data, toc_size);
    rdna4_dma_sync_for_device(&toc_buf);
    rdna4_wmb();

    uint64_t toc_mc = psp14_buf_mc_addr(&toc_buf);
    struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)adev->psp.cmd_buf.cpu_addr;
    memset(cmd, 0, sizeof(*cmd));
    cmd->cmd_id = GFX_CMD_ID_LOAD_TOC;
    cmd->cmd.cmd_load_toc.toc_phy_addr_lo = (uint32_t)(toc_mc & 0xFFFFFFFFULL);
    cmd->cmd.cmd_load_toc.toc_phy_addr_hi = (uint32_t)(toc_mc >> 32);
    cmd->cmd.cmd_load_toc.toc_size        = toc_size;

    rc = psp14_submit_cmd_locked(adev);
    uint32_t reported_tmr_size = cmd->resp.tmr_size;
    psp14_dma_free(adev, &toc_buf);
    if (rc != RDNA4_OK)
        return rc;

    adev->psp.loaded_fw_mask |= (1u << (uint32_t)RDNA4_FW_GC_TOC);
    if (out_tmr_size != NULL && reported_tmr_size != 0u)
        *out_tmr_size = (uint64_t)reported_tmr_size;

    RDNA4_INFO("psp14: LOAD_TOC (%s, %u bytes) succeeded (reported tmr_size=0x%x)\n",
               from_sos ? "embedded SOS PSP_TOC" : "fallback GC_TOC",
               toc_size, reported_tmr_size);
    return RDNA4_OK;
}

static int psp14_setup_tmr_locked(struct rdna4_device *adev, uint64_t requested_size)
{
    struct rdna4_psp_state *psp = &adev->psp;
    if (psp->tmr_ready)
        return RDNA4_OK;

    uint64_t tmr_size = (requested_size != 0ULL) ? requested_size : PSP14_TMR_DEFAULT_SIZE;
    tmr_size = RDNA4_ALIGN_UP(tmr_size, PSP14_TMR_ALIGNMENT);

    uint64_t tmr_vram_off = 0ULL;
    bool vram_allocated = false;
    if (adev->vram_alloc != NULL) {
        struct rdna4_vram_region reg;
        memset(&reg, 0, sizeof(reg));
        int rc = rdna4_vram_alloc(adev, tmr_size, PSP14_TMR_ALIGNMENT, false, &reg);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("psp14: failed to allocate %llu-byte TMR in VRAM (rc=%d)\n",
                      (unsigned long long)tmr_size, rc);
            return rc;
        }
        tmr_vram_off = reg.offset;
        vram_allocated = true;
    } else {
        uint64_t vram_total = (adev->gmc.vram_size != 0ULL)
                                  ? adev->gmc.vram_size
                                  : (16ULL * 1024ULL * 1024ULL * 1024ULL);
        uint64_t reserve = tmr_size + (16ULL * 1024ULL * 1024ULL);
        tmr_vram_off = RDNA4_ALIGN_DOWN((vram_total > reserve) ? (vram_total - reserve) : 0ULL,
                                        PSP14_TMR_ALIGNMENT);
    }

    uint64_t tmr_mc = adev->gmc.vram_start + tmr_vram_off;

    struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)psp->cmd_buf.cpu_addr;
    memset(cmd, 0, sizeof(*cmd));
    cmd->cmd_id = GFX_CMD_ID_SETUP_TMR;
    cmd->cmd.cmd_setup_tmr.buf_phy_addr_lo    = (uint32_t)(tmr_mc & 0xFFFFFFFFULL);
    cmd->cmd.cmd_setup_tmr.buf_phy_addr_hi    = (uint32_t)(tmr_mc >> 32);
    cmd->cmd.cmd_setup_tmr.buf_size           = (uint32_t)tmr_size;
    cmd->cmd.cmd_setup_tmr.tmr_flags          = (1u << 1); /* virt_phy_addr = 1 */
    cmd->cmd.cmd_setup_tmr.system_phy_addr_lo = (uint32_t)(tmr_vram_off & 0xFFFFFFFFULL);
    cmd->cmd.cmd_setup_tmr.system_phy_addr_hi = (uint32_t)(tmr_vram_off >> 32);

    int rc = psp14_submit_cmd_locked(adev);
    if (rc != RDNA4_OK) {
        if (vram_allocated && adev->vram_alloc != NULL) {
            struct rdna4_vram_region reg;
            memset(&reg, 0, sizeof(reg));
            reg.offset = tmr_vram_off;
            reg.size   = tmr_size;
            rdna4_vram_free(adev, &reg);
        }
        psp->tmr_vram_allocated = false;
        return rc;
    }

    psp->tmr_vram_offset    = tmr_vram_off;
    psp->tmr_size           = tmr_size;
    psp->tmr_vram_allocated = vram_allocated;
    psp->tmr_ready          = true;

    RDNA4_INFO("psp14: SETUP_TMR succeeded (vram_off=0x%llx, mc=0x%llx, size=0x%llx)\n",
               (unsigned long long)tmr_vram_off,
               (unsigned long long)tmr_mc,
               (unsigned long long)tmr_size);
    return RDNA4_OK;
}

static int psp14_load_fw_slice_locked(struct rdna4_device *adev,
                                      struct rdna4_fw_blob *blob,
                                      uint32_t offset,
                                      uint32_t length,
                                      enum psp_gfx_fw_type fw_type)
{
    if (length == 0u)
        return RDNA4_OK;

    if ((uint64_t)offset + (uint64_t)length > (uint64_t)blob->size)
        return RDNA4_ERR_INVAL;

    int rc = psp14_ensure_blob_staging(adev, blob, length);
    if (rc != RDNA4_OK)
        return rc;

    memset(blob->gpu_buf.cpu_addr, 0, (size_t)blob->gpu_buf.size);
    memcpy(blob->gpu_buf.cpu_addr, blob->data + offset, length);
    rdna4_dma_sync_for_device(&blob->gpu_buf);
    rdna4_wmb();

    uint64_t fw_mc = psp14_buf_mc_addr(&blob->gpu_buf);
    struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)adev->psp.cmd_buf.cpu_addr;
    memset(cmd, 0, sizeof(*cmd));
    cmd->cmd_id = GFX_CMD_ID_LOAD_IP_FW;
    cmd->cmd.cmd_load_ip_fw.fw_phy_addr_lo = (uint32_t)(fw_mc & 0xFFFFFFFFULL);
    cmd->cmd.cmd_load_ip_fw.fw_phy_addr_hi = (uint32_t)(fw_mc >> 32);
    cmd->cmd.cmd_load_ip_fw.fw_size        = length;
    cmd->cmd.cmd_load_ip_fw.fw_type        = (uint32_t)fw_type;

    return psp14_submit_cmd_locked(adev);
}

static int psp14_load_ip_fw_locked(struct rdna4_device *adev, enum rdna4_fw_blob_id id)
{
    if ((uint32_t)id >= (uint32_t)RDNA4_FW_COUNT)
        return RDNA4_ERR_INVAL;

    if (id == RDNA4_FW_GC_TOC) {
        uint64_t tmr_sz = 0;
        int rc = psp14_load_toc_locked(adev, &tmr_sz);
        if (rc == RDNA4_OK && tmr_sz != 0ULL && adev->psp.tmr_size == 0ULL)
            adev->psp.tmr_size = tmr_sz;
        return rc;
    }

    struct rdna4_fw_blob *blob = &adev->fw[id];
    if (!blob->valid || !blob->data)
        return RDNA4_ERR_NOENT;

    int rc = RDNA4_OK;

    switch (id) {
    case RDNA4_FW_SMU:
        rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                        GFX_FW_TYPE_SMU);
        break;

    case RDNA4_FW_GC_IMU:
        if (blob->hdr_ver_major == 1u && blob->size >= sizeof(struct imu_firmware_header_v1_0)) {
            const struct imu_firmware_header_v1_0 *imu =
                (const struct imu_firmware_header_v1_0 *)blob->data;
            uint32_t base = imu->header.ucode_array_offset_bytes;
            rc = psp14_load_fw_slice_locked(adev, blob, base, imu->imu_iram_ucode_size_bytes,
                                            GFX_FW_TYPE_IMU_I);
            if (rc == RDNA4_OK && imu->imu_dram_ucode_size_bytes > 0u) {
                uint64_t dram_off = (uint64_t)base + (uint64_t)imu->imu_iram_ucode_size_bytes;
                if (dram_off > (uint64_t)blob->size) {
                    rc = RDNA4_ERR_INVAL;
                } else {
                    rc = psp14_load_fw_slice_locked(adev, blob,
                                                    (uint32_t)dram_off,
                                                    imu->imu_dram_ucode_size_bytes,
                                                    GFX_FW_TYPE_IMU_D);
                }
            }
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_IMU_I);
        }
        break;

    case RDNA4_FW_GC_RLC:
        /*
         * Exact upstream AMDGPU_UCODE_ID load order: restore lists, IRAM, and
         * DRAM_BOOT must be loaded BEFORE GFX_FW_TYPE_RLC_G (which triggers
         * immediate AUTOLOAD_RLC).
         */
        if (blob->hdr_ver_major == 2u && blob->hdr_ver_minor >= 1u &&
            blob->size >= sizeof(struct rlc_firmware_header_v2_1)) {
            const struct rlc_firmware_header_v2_1 *rlc21 =
                (const struct rlc_firmware_header_v2_1 *)blob->data;
            if (rlc21->save_restore_list_cntl_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob,
                                                rlc21->save_restore_list_cntl_offset_bytes,
                                                rlc21->save_restore_list_cntl_size_bytes,
                                                GFX_FW_TYPE_RLC_RESTORE_LIST_SRM_CNTL);
            }
            if (rc == RDNA4_OK && rlc21->save_restore_list_gpm_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob,
                                                rlc21->save_restore_list_gpm_offset_bytes,
                                                rlc21->save_restore_list_gpm_size_bytes,
                                                GFX_FW_TYPE_RLC_RESTORE_LIST_GPM_MEM);
            }
            if (rc == RDNA4_OK && rlc21->save_restore_list_srm_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob,
                                                rlc21->save_restore_list_srm_offset_bytes,
                                                rlc21->save_restore_list_srm_size_bytes,
                                                GFX_FW_TYPE_RLC_RESTORE_LIST_SRM_MEM);
            }
        }
        if (rc == RDNA4_OK && blob->hdr_ver_major == 2u && blob->hdr_ver_minor >= 2u &&
            blob->size >= sizeof(struct rlc_firmware_header_v2_2)) {
            const struct rlc_firmware_header_v2_2 *rlc22 =
                (const struct rlc_firmware_header_v2_2 *)blob->data;
            if (rlc22->rlc_iram_ucode_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob,
                                                rlc22->rlc_iram_ucode_offset_bytes,
                                                rlc22->rlc_iram_ucode_size_bytes,
                                                GFX_FW_TYPE_RLC_IRAM);
            }
            if (rc == RDNA4_OK && rlc22->rlc_dram_ucode_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob,
                                                rlc22->rlc_dram_ucode_offset_bytes,
                                                rlc22->rlc_dram_ucode_size_bytes,
                                                GFX_FW_TYPE_RLC_DRAM_BOOT);
            }
        }
        if (rc == RDNA4_OK) {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_RLC_G);
        }
        break;

    case RDNA4_FW_GC_PFP:
        if (blob->hdr_ver_major == 2u && blob->size >= sizeof(struct gfx_firmware_header_v2_0)) {
            const struct gfx_firmware_header_v2_0 *hdr =
                (const struct gfx_firmware_header_v2_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, hdr->ucode_offset_bytes,
                                            hdr->ucode_size_bytes, GFX_FW_TYPE_RS64_PFP);
            if (rc == RDNA4_OK && hdr->data_size_bytes > 0u)
                rc = psp14_load_fw_slice_locked(adev, blob, hdr->data_offset_bytes,
                                                hdr->data_size_bytes, GFX_FW_TYPE_RS64_PFP_P0_STACK);
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_PFP);
        }
        break;

    case RDNA4_FW_GC_ME:
        if (blob->hdr_ver_major == 2u && blob->size >= sizeof(struct gfx_firmware_header_v2_0)) {
            const struct gfx_firmware_header_v2_0 *hdr =
                (const struct gfx_firmware_header_v2_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, hdr->ucode_offset_bytes,
                                            hdr->ucode_size_bytes, GFX_FW_TYPE_RS64_ME);
            if (rc == RDNA4_OK && hdr->data_size_bytes > 0u)
                rc = psp14_load_fw_slice_locked(adev, blob, hdr->data_offset_bytes,
                                                hdr->data_size_bytes, GFX_FW_TYPE_RS64_ME_P0_STACK);
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_ME);
        }
        break;

    case RDNA4_FW_GC_MEC:
        if (blob->hdr_ver_major == 2u && blob->size >= sizeof(struct gfx_firmware_header_v2_0)) {
            const struct gfx_firmware_header_v2_0 *hdr =
                (const struct gfx_firmware_header_v2_0 *)blob->data;
            static const enum psp_gfx_fw_type mec_stacks[2] = {
                GFX_FW_TYPE_RS64_MEC_P0_STACK,
                GFX_FW_TYPE_RS64_MEC_P1_STACK,
            };
            rc = psp14_load_fw_slice_locked(adev, blob, hdr->ucode_offset_bytes,
                                            hdr->ucode_size_bytes, GFX_FW_TYPE_RS64_MEC);
            for (uint32_t s = 0; rc == RDNA4_OK && hdr->data_size_bytes > 0u && s < 2u; s++) {
                rc = psp14_load_fw_slice_locked(adev, blob, hdr->data_offset_bytes,
                                                hdr->data_size_bytes, mec_stacks[s]);
            }
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_MEC);
        }
        break;

    case RDNA4_FW_GC_MES:
        if (blob->size >= sizeof(struct mes_firmware_header_v1_0)) {
            const struct mes_firmware_header_v1_0 *mes =
                (const struct mes_firmware_header_v1_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_offset_bytes,
                                            mes->mes_ucode_size_bytes, GFX_FW_TYPE_CP_MES);
            if (rc == RDNA4_OK && mes->mes_ucode_data_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_data_offset_bytes,
                                                mes->mes_ucode_data_size_bytes,
                                                GFX_FW_TYPE_MES_STACK);
            }
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_MES);
        }
        break;

    case RDNA4_FW_GC_UNI_MES:
        /*
         * Unified MES (gc_12_0_0_uni_mes.bin) serves both scheduler (pipe 0)
         * and KIQ (pipe 1): submit all 4 PSP slices from the single image.
         */
        if (blob->size >= sizeof(struct mes_firmware_header_v1_0)) {
            const struct mes_firmware_header_v1_0 *mes =
                (const struct mes_firmware_header_v1_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_offset_bytes,
                                            mes->mes_ucode_size_bytes, GFX_FW_TYPE_CP_MES);
            if (rc == RDNA4_OK && mes->mes_ucode_data_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_data_offset_bytes,
                                                mes->mes_ucode_data_size_bytes,
                                                GFX_FW_TYPE_MES_STACK);
            }
            if (rc == RDNA4_OK) {
                rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_offset_bytes,
                                                mes->mes_ucode_size_bytes, GFX_FW_TYPE_CP_MES_KIQ);
            }
            if (rc == RDNA4_OK && mes->mes_ucode_data_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob, mes->mes_ucode_data_offset_bytes,
                                                mes->mes_ucode_data_size_bytes,
                                                GFX_FW_TYPE_MES_KIQ_STACK);
            }
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_MES);
            if (rc == RDNA4_OK) {
                rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                                GFX_FW_TYPE_CP_MES_KIQ);
            }
        }
        if (rc == RDNA4_OK)
            adev->psp.loaded_fw_mask |= (1u << (uint32_t)RDNA4_FW_GC_MES1);
        break;

    case RDNA4_FW_GC_MES1:
        if (blob->size >= sizeof(struct mes_firmware_header_v1_0)) {
            const struct mes_firmware_header_v1_0 *mes1 =
                (const struct mes_firmware_header_v1_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, mes1->mes_ucode_offset_bytes,
                                            mes1->mes_ucode_size_bytes, GFX_FW_TYPE_CP_MES_KIQ);
            if (rc == RDNA4_OK && mes1->mes_ucode_data_size_bytes > 0u) {
                rc = psp14_load_fw_slice_locked(adev, blob, mes1->mes_ucode_data_offset_bytes,
                                                mes1->mes_ucode_data_size_bytes,
                                                GFX_FW_TYPE_MES_KIQ_STACK);
            }
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_CP_MES_KIQ);
        }
        break;

    case RDNA4_FW_SDMA0:
        if (blob->hdr_ver_major == 3u && blob->size >= sizeof(struct sdma_firmware_header_v3_0)) {
            const struct sdma_firmware_header_v3_0 *sdma =
                (const struct sdma_firmware_header_v3_0 *)blob->data;
            rc = psp14_load_fw_slice_locked(adev, blob, sdma->ucode_offset_bytes,
                                            sdma->ucode_size_bytes, GFX_FW_TYPE_SDMA_UCODE_TH0);
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_SDMA0);
        }
        break;

    case RDNA4_FW_DCN_DMUB:
        if (blob->hdr_ver_major == 1u && blob->size >= sizeof(struct dmcub_firmware_header_v1_0)) {
            const struct dmcub_firmware_header_v1_0 *dmcub =
                (const struct dmcub_firmware_header_v1_0 *)blob->data;
            uint32_t len = (dmcub->inst_const_bytes > 0u) ? dmcub->inst_const_bytes : blob->ucode_size;
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, len, GFX_FW_TYPE_DMUB);
        } else {
            rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                            GFX_FW_TYPE_DMUB);
        }
        break;

    case RDNA4_FW_VCN0:
        rc = psp14_load_fw_slice_locked(adev, blob, blob->ucode_offset, blob->ucode_size,
                                        GFX_FW_TYPE_VCN);
        break;

    default:
        return RDNA4_ERR_INVAL;
    }

    if (rc == RDNA4_OK)
        adev->psp.loaded_fw_mask |= (1u << (uint32_t)id);

    return rc;
}

extern "C" int rdna4_psp14_init(struct rdna4_device *adev)
{
    if (!adev)
        return RDNA4_ERR_INVAL;

    struct rdna4_psp_state *psp = &adev->psp;
    if (psp->initialized)
        return RDNA4_OK;

    psp->lock = rdna4_mutex_create();
    if (!psp->lock)
        return RDNA4_ERR_NOMEM;

    uint64_t tmr_size = PSP14_TMR_DEFAULT_SIZE;
    int rc = psp14_bootloader_bringup(adev);
    if (rc != RDNA4_OK)
        goto err_out;

    rc = psp14_dma_alloc(adev, &psp->ring_buf, PSP14_RING_SIZE_BYTES, RDNA4_PAGE_SIZE);
    if (rc != RDNA4_OK)
        goto err_out;

    rc = psp14_dma_alloc(adev, &psp->cmd_buf, PSP14_CMD_BUF_SIZE_BYTES, RDNA4_PAGE_SIZE);
    if (rc != RDNA4_OK)
        goto err_out;

    rc = psp14_dma_alloc(adev, &psp->fence_buf, PSP14_FENCE_BUF_SIZE_BYTES, RDNA4_PAGE_SIZE);
    if (rc != RDNA4_OK)
        goto err_out;

    rc = psp14_ring_create(adev);
    if (rc != RDNA4_OK)
        goto err_out;

    psp->initialized = true;

    /* If embedded PSP_TOC (in SOS) or fallback GC_TOC is staged, load TOC first to obtain exact TMR size. */
    rdna4_mutex_lock(psp->lock);
    if (psp14_has_toc_available(adev)) {
        rc = psp14_load_toc_locked(adev, &tmr_size);
        if (rc != RDNA4_OK) {
            rdna4_mutex_unlock(psp->lock);
            goto err_out;
        }
        if (tmr_size != 0ULL && psp->tmr_size == 0ULL)
            psp->tmr_size = tmr_size;
    }

    if (psp14_uses_boot_time_tmr(adev)) {
        /* IFWI owns boot-time TMR on PSP 14.0.2/14.0.3; skip SETUP_TMR. */
        psp->tmr_ready          = true;
        psp->tmr_vram_allocated = false;
        RDNA4_INFO("psp14: using IFWI boot-time TMR (skipping SETUP_TMR)\n");
        rc = RDNA4_OK;
    } else {
        rc = psp14_setup_tmr_locked(adev, tmr_size);
    }
    rdna4_mutex_unlock(psp->lock);
    if (rc != RDNA4_OK)
        goto err_out;

    return RDNA4_OK;

err_out:
    rdna4_psp14_fini(adev);
    return rc;
}

extern "C" int rdna4_psp14_load_ip_fw(struct rdna4_device *adev, enum rdna4_fw_blob_id id)
{
    if (!adev || !adev->psp.initialized)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->psp.lock);
    int rc = psp14_load_ip_fw_locked(adev, id);
    rdna4_mutex_unlock(adev->psp.lock);
    return rc;
}

extern "C" int rdna4_psp14_boot_all_fw(struct rdna4_device *adev)
{
    if (!adev || !adev->psp.initialized)
        return RDNA4_ERR_INVAL;

    struct rdna4_psp_state *psp = &adev->psp;
    rdna4_mutex_lock(psp->lock);

    int rc = RDNA4_OK;

    /* Load TOC if staged after rdna4_psp14_init() */
    if (psp14_has_toc_available(adev) &&
        (psp->loaded_fw_mask & (1u << (uint32_t)RDNA4_FW_GC_TOC)) == 0u) {
        uint64_t tmr_sz = 0;
        rc = psp14_load_toc_locked(adev, &tmr_sz);
        if (rc != RDNA4_OK) {
            rdna4_mutex_unlock(psp->lock);
            return rc;
        }
        if (tmr_sz != 0ULL && psp->tmr_size == 0ULL)
            psp->tmr_size = tmr_sz;
    }

    if (!psp->tmr_ready) {
        if (psp14_uses_boot_time_tmr(adev)) {
            psp->tmr_ready          = true;
            psp->tmr_vram_allocated = false;
        } else {
            rc = psp14_setup_tmr_locked(adev, psp->tmr_size);
            if (rc != RDNA4_OK) {
                rdna4_mutex_unlock(psp->lock);
                return rc;
            }
        }
    }

    /*
     * Exact upstream amdgpu_psp.c:4014-4085 pre-autoload load order:
     * SMU -> SDMA -> PFP -> ME -> MEC -> UNI_MES (or MES + MES1) -> IMU -> RLC,
     * followed immediately by GFX_CMD_ID_AUTOLOAD_RLC.
     */
    static const enum rdna4_fw_blob_id pre_autoload_order[] = {
        RDNA4_FW_SMU,
        RDNA4_FW_SDMA0,
        RDNA4_FW_GC_PFP,
        RDNA4_FW_GC_ME,
        RDNA4_FW_GC_MEC,
        RDNA4_FW_GC_UNI_MES,
        RDNA4_FW_GC_MES,
        RDNA4_FW_GC_MES1,
        RDNA4_FW_GC_IMU,
        RDNA4_FW_GC_RLC,
    };

    const bool use_uni_mes = adev->fw[RDNA4_FW_GC_UNI_MES].valid;

    for (uint32_t i = 0; i < (uint32_t)RDNA4_ARRAY_SIZE(pre_autoload_order); i++) {
        enum rdna4_fw_blob_id id = pre_autoload_order[i];

        if (use_uni_mes && (id == RDNA4_FW_GC_MES || id == RDNA4_FW_GC_MES1))
            continue;
        if (!use_uni_mes && id == RDNA4_FW_GC_UNI_MES)
            continue;

        if (!adev->fw[id].valid)
            continue;

        if ((psp->loaded_fw_mask & (1u << (uint32_t)id)) != 0u)
            continue;

        rc = psp14_load_ip_fw_locked(adev, id);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("psp14: failed to load IP fw id=%u (rc=%d)\n", (uint32_t)id, rc);
            rdna4_mutex_unlock(psp->lock);
            return rc;
        }
    }

    /* Trigger RLC autoload immediately after RDNA4_FW_GC_RLC if TOC was loaded */
    if (!psp->autoload_done &&
        (psp->loaded_fw_mask & (1u << (uint32_t)RDNA4_FW_GC_TOC)) != 0u) {
        struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)psp->cmd_buf.cpu_addr;
        memset(cmd, 0, sizeof(*cmd));
        cmd->cmd_id = GFX_CMD_ID_AUTOLOAD_RLC;
        rc = psp14_submit_cmd_locked(adev);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("psp14: GFX_CMD_ID_AUTOLOAD_RLC failed (rc=%d)\n", rc);
            rdna4_mutex_unlock(psp->lock);
            return rc;
        }
    }

    psp->autoload_done = true;

    /* Post-autoload multimedia & display firmwares */
    static const enum rdna4_fw_blob_id post_autoload_order[] = {
        RDNA4_FW_VCN0,
        RDNA4_FW_DCN_DMUB,
    };

    for (uint32_t i = 0; i < (uint32_t)RDNA4_ARRAY_SIZE(post_autoload_order); i++) {
        enum rdna4_fw_blob_id id = post_autoload_order[i];

        if (!adev->fw[id].valid)
            continue;

        if ((psp->loaded_fw_mask & (1u << (uint32_t)id)) != 0u)
            continue;

        rc = psp14_load_ip_fw_locked(adev, id);
        if (rc != RDNA4_OK) {
            if (adev->is_simulated) {
                RDNA4_ERR("psp14: failed to load post-autoload IP fw id=%u (rc=%d)\n",
                          (uint32_t)id, rc);
                rdna4_mutex_unlock(psp->lock);
                return rc;
            }
            RDNA4_WARN("psp14: non-fatal post-autoload IP fw id=%u load failed (rc=%d); continuing 3D bring-up\n",
                       (uint32_t)id, rc);
        }
    }

    RDNA4_INFO("psp14: all staged IP firmwares booted (mask=0x%08x)\n", psp->loaded_fw_mask);
    rdna4_mutex_unlock(psp->lock);
    return RDNA4_OK;
}

extern "C" void rdna4_psp14_quiesce(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost)
        return;

    struct rdna4_psp_state *psp = &adev->psp;
    if (!psp->initialized)
        return;

    if (psp->lock)
        rdna4_mutex_lock(psp->lock);

    if (psp->tmr_ready && !psp14_uses_boot_time_tmr(adev) &&
        !adev->device_lost && psp->cmd_buf.cpu_addr != NULL) {
        struct psp_gfx_cmd_resp *cmd = (struct psp_gfx_cmd_resp *)psp->cmd_buf.cpu_addr;
        memset(cmd, 0, sizeof(*cmd));
        cmd->cmd_id = GFX_CMD_ID_DESTROY_TMR;
        (void)psp14_submit_cmd_locked(adev);
        psp->tmr_ready = false;
    }

    (void)psp14_ring_stop(adev);

    if (psp->lock)
        rdna4_mutex_unlock(psp->lock);
}

extern "C" void rdna4_psp14_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    struct rdna4_psp_state *psp = &adev->psp;

    if (psp->initialized) {
        /*
         * P0-3: DESTROY_TMR + PSP ring stop MMIO first (skipped once device_lost
         * is set) so the PSP firmware stops fetching from the host ring/cmd/fence
         * buffers below before they are freed.
         */
        rdna4_psp14_quiesce(adev);

        if (psp->lock)
            rdna4_mutex_lock(psp->lock);

        if (psp->tmr_vram_allocated && psp->tmr_size != 0ULL && adev->vram_alloc != NULL) {
            struct rdna4_vram_region reg;
            memset(&reg, 0, sizeof(reg));
            reg.offset = psp->tmr_vram_offset;
            reg.size   = psp->tmr_size;
            rdna4_vram_free(adev, &reg);
            psp->tmr_vram_allocated = false;
        }

        if (psp->lock)
            rdna4_mutex_unlock(psp->lock);
    }

    psp14_dma_free(adev, &psp->fence_buf);
    psp14_dma_free(adev, &psp->cmd_buf);
    psp14_dma_free(adev, &psp->ring_buf);

    if (psp->lock) {
        rdna4_mutex_destroy(psp->lock);
        psp->lock = NULL;
    }

    memset(psp, 0, sizeof(*psp));
}
