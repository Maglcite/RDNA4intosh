/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * GMC 12.0 + GFXHUB 12.0 + MMHUB 4.1.0 initialization, GART page-table
 * management, TLB invalidation, and VMID allocation for Navi 44 (GFX1200).
 *
 * Register programming sequences and golden defaults derived from upstream
 * Linux amdgpu ({gmc_v12_0,gfxhub_v12_0,mmhub_v4_1_0}.c, Copyright Advanced
 * Micro Devices, Inc., MIT).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/gmc_12_0_regs.h"

/* =========================================================================
 * Constants & Golden Register Defaults (from gfxhub_v12_0.c / mmhub_v4_1_0.c)
 * ========================================================================= */
#define RDNA4_GMC12_VRAM_MC_BASE          0x8000000000ULL  /* 512 GiB SOC24 MC base */
#define RDNA4_GMC12_DEFAULT_VRAM_SIZE     (16ULL * 1024ULL * 1024ULL * 1024ULL)
#define RDNA4_GMC12_GART_ALIGN            0x10000000ULL    /* 256 MiB alignment */
#define RDNA4_GMC12_GART_SIZE             (512ULL * 1024ULL * 1024ULL) /* 512 MiB */
#define RDNA4_GMC12_MAX_PFN               (1ULL << 36)     /* 48-bit VA = 256 TiB */
#define RDNA4_GMC12_NUM_INV_ENG           18u

#define RDNA4_GCVM_L2_CNTL3_DEFAULT       0x80120007u
#define RDNA4_GCVM_L2_CNTL4_DEFAULT       0x000000C1u
#define RDNA4_GCVM_L2_CNTL5_DEFAULT       0x00003FE0u

#define RDNA4_MMVM_L2_CNTL3_DEFAULT       0x80100007u
#define RDNA4_MMVM_L2_CNTL4_DEFAULT       0x000000C1u
#define RDNA4_MMVM_L2_CNTL5_DEFAULT       0x00003FE0u

#define RDNA4_GMC12_CTX_DISTANCE          (regGCVM_CONTEXT1_CNTL - regGCVM_CONTEXT0_CNTL)
#define RDNA4_GMC12_CTX_ADDR_DISTANCE     (regGCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 - \
                                           regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32)
#define RDNA4_GMC12_ENG_DISTANCE          (regGCVM_INVALIDATE_ENG1_REQ - \
                                           regGCVM_INVALIDATE_ENG0_REQ)
#define RDNA4_GMC12_ENG_ADDR_DISTANCE     (regGCVM_INVALIDATE_ENG1_ADDR_RANGE_LO32 - \
                                           regGCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32)

#define RDNA4_MMHUB_CTX_DISTANCE          (regMMVM_CONTEXT1_CNTL - regMMVM_CONTEXT0_CNTL)
#define RDNA4_MMHUB_CTX_ADDR_DISTANCE     (regMMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 - \
                                           regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32)
#define RDNA4_MMHUB_ENG_DISTANCE          (regMMVM_INVALIDATE_ENG1_REQ - \
                                           regMMVM_INVALIDATE_ENG0_REQ)
#define RDNA4_MMHUB_ENG_ADDR_DISTANCE     (regMMVM_INVALIDATE_ENG1_ADDR_RANGE_LO32 - \
                                           regMMVM_INVALIDATE_ENG0_ADDR_RANGE_LO32)

/* CPU TLB invalidation uses dedicated engine 17 per gmc_v12_0.c */
#define RDNA4_GMC12_CPU_INV_ENG           17u

/* MMHUB 4.1.0 FB_LOCATION_TOP (offset 0x0555 in mmhub_4_1_0_offset.h) */
#ifndef regMMMC_VM_FB_LOCATION_TOP
#define regMMMC_VM_FB_LOCATION_TOP            0x0555u
#define regMMMC_VM_FB_LOCATION_TOP_BASE_IDX   0u
#define MMMC_VM_FB_LOCATION_TOP__FB_TOP_MASK  0x00FFFFFFu
#endif
#ifndef MMMC_VM_FB_OFFSET__FB_OFFSET_MASK
#define MMMC_VM_FB_OFFSET__FB_OFFSET_MASK     0x00FFFFFFu
#endif

#define RREG32_SOC24_OFFSET(adev, hwip, inst, reg_sym, offset) \
    rdna4_rreg32((adev), rdna4_reg_addr((adev), (hwip), (inst), reg_sym##_BASE_IDX, (reg_sym) + (offset)))

#define WREG32_SOC24_OFFSET(adev, hwip, inst, reg_sym, offset, val) \
    rdna4_wreg32((adev), rdna4_reg_addr((adev), (hwip), (inst), reg_sym##_BASE_IDX, (reg_sym) + (offset)), (val))

/* =========================================================================
 * Internal Helpers
 * ========================================================================= */
static uint32_t gfxhub_v12_0_get_invalidate_req(uint32_t vmid, uint32_t flush_type)
{
    uint32_t req = 0;

    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              PER_VMID_INVALIDATE_REQ, 1u << vmid);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              FLUSH_TYPE, flush_type & 0x7u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PTES, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE0, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE1, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE2, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L1_PTES, 1u);
    req = RDNA4_REG_SET_FIELD(req, GCVM_INVALIDATE_ENG0_REQ,
                              CLEAR_PROTECTION_FAULT_STATUS_ADDR, 0u);
    return req;
}

static uint32_t mmhub_v4_1_0_get_invalidate_req(uint32_t vmid)
{
    uint32_t req = 0;

    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              PER_VMID_INVALIDATE_REQ, 1u << vmid);
    /* MMHUB 4.1.0 only uses legacy flush_type = 0 */
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              FLUSH_TYPE, 0u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PTES, 1u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE0, 1u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE1, 1u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L2_PDE2, 1u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              INVALIDATE_L1_PTES, 1u);
    req = RDNA4_REG_SET_FIELD(req, MMVM_INVALIDATE_ENG0_REQ,
                              CLEAR_PROTECTION_FAULT_STATUS_ADDR, 0u);
    return req;
}

/*
 * GTT usage accounting. The user client updates adev->stats.gtt_allocated_bytes with atomic
 * read-modify-writes under its own per-client lock, so every writer here must be atomic too;
 * mixing plain and atomic RMW on the same counter is a data race that can lose updates.
 */
static inline void gmc12_stats_add_u64(uint64_t *counter, uint64_t delta)
{
    __atomic_fetch_add(counter, delta, __ATOMIC_RELAXED);
}

static inline void gmc12_stats_sub_sat_u64(uint64_t *counter, uint64_t delta)
{
    uint64_t cur = __atomic_load_n(counter, __ATOMIC_RELAXED);
    for (;;) {
        const uint64_t next = (cur > delta) ? (cur - delta) : 0ULL;
        if (__atomic_compare_exchange_n(counter, &cur, next, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return;
    }
}

static void gmc12_sim_register_buf(struct rdna4_device *adev,
                                   const struct rdna4_dma_buf *buf)
{
    if (!adev->bus.sim_register_dma || !buf || !buf->cpu_addr || buf->size == 0)
        return;

    if (buf->page_addrs && buf->num_pages > 0) {
        const uint8_t *base = (const uint8_t *)buf->cpu_addr;
        for (uint32_t i = 0; i < buf->num_pages; i++) {
            adev->bus.sim_register_dma(adev->bus.ctx,
                                       buf->page_addrs[i],
                                       (void *)(base + (uint64_t)i * RDNA4_PAGE_SIZE),
                                       RDNA4_PAGE_SIZE);
        }
    } else if (buf->dma_addr != 0) {
        adev->bus.sim_register_dma(adev->bus.ctx,
                                   buf->dma_addr,
                                   buf->cpu_addr,
                                   buf->size);
    }
}

static void gmc12_sim_unregister_buf(struct rdna4_device *adev,
                                     const struct rdna4_dma_buf *buf)
{
    if (!adev->bus.sim_unregister_dma || !buf)
        return;

    if (buf->page_addrs && buf->num_pages > 0) {
        for (uint32_t i = 0; i < buf->num_pages; i++) {
            adev->bus.sim_unregister_dma(adev->bus.ctx, buf->page_addrs[i]);
        }
    } else if (buf->dma_addr != 0) {
        adev->bus.sim_unregister_dma(adev->bus.ctx, buf->dma_addr);
    }
}

static void gmc12_init_gfxhub(struct rdna4_device *adev, uint64_t pt_base)
{
    uint64_t vram_start = adev->gmc.vram_start;
    uint64_t vram_end   = vram_start + adev->gmc.vram_size - 1ULL;
    uint64_t aper_end   = vram_end;
    bool write_fb_location = adev->is_simulated;
    uint64_t gart_start = adev->gmc.gart_start;
    uint64_t gart_end   = gart_start + adev->gmc.gart_size - 1ULL;
    uint64_t max_pfn_m1 = RDNA4_GMC12_MAX_PFN - 1ULL;
    uint64_t dummy_pfn  = adev->gmc.dummy_page.dma_addr >> 12;
    uint32_t dummy_lo   = (uint32_t)(dummy_pfn & 0xFFFFFFFFULL);
    uint32_t dummy_hi   = (uint32_t)((dummy_pfn >> 32) & 0xFu);
    uint64_t def_addr   = adev->gmc.scratch_in_vram
                              ? (adev->gmc.fb_offset + adev->gmc.scratch_vram.offset)
                              : adev->gmc.dummy_page.dma_addr;
    uint32_t def_lo     = (uint32_t)((def_addr >> 12) & 0xFFFFFFFFULL);
    uint32_t def_hi     = (uint32_t)((def_addr >> 44) & 0xFu);
    uint32_t tmp;

    /*
     * 1. Framebuffer location (16 MiB granularity >> 24) & FB offset.
     * Per upstream gfxhub_v12_0.c:367-377, IFWI/PSP owns GCMC_VM_FB_LOCATION_* on
     * bare metal (and FB_LOCATION_TOP covers top-of-VRAM PSP/TMR carveout). Never
     * clobber a non-zero IFWI base/top, and span IFWI's full FB_LOCATION_TOP in
     * GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR.
     */
    if (!adev->is_simulated) {
        uint32_t gc_fb_base = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_LOCATION_BASE);
        uint32_t gc_fb_top  = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_LOCATION_TOP);
        if (gc_fb_top == 0u || gc_fb_top == 0xFFFFFFFFu)
            gc_fb_top = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_LOCATION_TOP);
        if (gc_fb_top != 0u && gc_fb_top != 0xFFFFFFFFu) {
            uint64_t top_val = ((uint64_t)(gc_fb_top & GCMC_VM_FB_LOCATION_TOP__FB_TOP_MASK) << 24) |
                               0xFFFFFFULL;
            if (top_val > aper_end)
                aper_end = top_val;
        }
        if (gc_fb_base == 0u)
            write_fb_location = true;
    }

    if (write_fb_location) {
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_LOCATION_BASE,
                     (uint32_t)((vram_start >> 24) & GCMC_VM_FB_LOCATION_BASE__FB_BASE_MASK));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_LOCATION_TOP,
                     (uint32_t)((aper_end >> 24) & GCMC_VM_FB_LOCATION_TOP__FB_TOP_MASK));
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_OFFSET,
                     (uint32_t)((adev->gmc.fb_offset >> 24) & GCMC_VM_FB_OFFSET__FB_OFFSET_MASK));
    }

    /* 2. Disable AGP aperture (BOT > TOP disables AGP) */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_AGP_BASE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_AGP_BOT, 0x00FFFFFFu);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_AGP_TOP, 0u);

    /* 3. System aperture bounds (256 KiB granularity >> 18) & default VRAM scratch page */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_SYSTEM_APERTURE_LOW_ADDR,
                 (uint32_t)((vram_start >> 18) & GCMC_VM_SYSTEM_APERTURE_LOW_ADDR__LOGICAL_ADDR_MASK));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_SYSTEM_APERTURE_HIGH_ADDR,
                 (uint32_t)((aper_end >> 18) & GCMC_VM_SYSTEM_APERTURE_HIGH_ADDR__LOGICAL_ADDR_MASK));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB, def_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB, def_hi);

    /* Protection fault default address & retry fault interrupt setup */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32, dummy_lo);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32, dummy_hi);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL2,
                              ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL2,
                              ENABLE_RETRY_FAULT_INTERRUPT, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL2, tmp);

    /* Redirect faults to default page instead of crashing GPU */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, PDE1_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, PDE2_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, TRANSLATE_FURTHER_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, NACK_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, CRASH_ON_NO_RETRY_FAULT, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_PROTECTION_FAULT_CNTL, CRASH_ON_RETRY_FAULT, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_PROTECTION_FAULT_CNTL, tmp);

    /* 4. L1 TLB control */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_MX_L1_TLB_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, ENABLE_L1_TLB, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, SYSTEM_ACCESS_MODE, 3u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, ENABLE_ADVANCED_DRIVER_MODEL, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, SYSTEM_APERTURE_UNMAPPED_ACCESS, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, ECO_BITS, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, MTYPE, (uint32_t)RDNA4_MTYPE_UC);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_MX_L1_TLB_CNTL, tmp);

    /* 5. VM L2 cache golden defaults */
    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, ENABLE_L2_CACHE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, ENABLE_L2_FRAGMENT_PROCESSING, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, ENABLE_DEFAULT_PAGE_OUT_TO_SYSTEM_MEMORY, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, L2_PDE0_CACHE_TAG_GENERATION_MODE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, PDE_FAULT_CLASSIFICATION, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, CONTEXT1_IDENTITY_ACCESS_MODE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, IDENTITY_MODE_FRAGMENT_SIZE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL2, INVALIDATE_ALL_L1_TLBS, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL2, INVALIDATE_L2_CACHE, 1u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL2, tmp);

    tmp = RDNA4_GCVM_L2_CNTL3_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL3, BANK_SELECT, 9u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL3, L2_CACHE_BIGK_FRAGMENT_SIZE, 6u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL3, tmp);

    tmp = RDNA4_GCVM_L2_CNTL4_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL4, VMC_TAP_PDE_REQUEST_PHYSICAL, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL4, VMC_TAP_PTE_REQUEST_PHYSICAL, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL4, tmp);

    tmp = RDNA4_GCVM_L2_CNTL5_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL5, L2_CACHE_SMALLK_FRAGMENT_SIZE, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL5, tmp);

    /* 6. Disable identity aperture */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32, 0xFFFFFFFFu);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32, 0x0000000Fu);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32, 0u);

    /* 7. Program VMID 0 (kernel GART, 1-level flat page table) */
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
                 (uint32_t)(pt_base & 0xFFFFFFFFULL));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
                 (uint32_t)(pt_base >> 32));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,
                 (uint32_t)(gart_start >> 12));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,
                 (uint32_t)(gart_start >> 44));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32,
                 (uint32_t)(gart_end >> 12));
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32,
                 (uint32_t)(gart_end >> 44));

    tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT0_CNTL, ENABLE_CONTEXT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT0_CNTL, PAGE_TABLE_DEPTH, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT0_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
    WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_CNTL, tmp);

    /* 8. Initialize VMIDs 1..15 to 4-level 48-bit GPUVM (enabled per gfxhub_v12_0.c:311 so MES VMIDs 8..15 work out of the box) */
    for (uint32_t i = 0; i < 15u; i++) {
        tmp = 0u;
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, ENABLE_CONTEXT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH, 3u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, PAGE_TABLE_BLOCK_SIZE, 0u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_CONTEXT1_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_CNTL,
                            i * RDNA4_GMC12_CTX_DISTANCE, tmp);

        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
                            i * RDNA4_GMC12_CTX_ADDR_DISTANCE, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
                            i * RDNA4_GMC12_CTX_ADDR_DISTANCE, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
                            i * RDNA4_GMC12_CTX_ADDR_DISTANCE, (uint32_t)(max_pfn_m1 & 0xFFFFFFFFULL));
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
                            i * RDNA4_GMC12_CTX_ADDR_DISTANCE, (uint32_t)(max_pfn_m1 >> 32));
    }

    /* 9. Program full-range TLB invalidation address range for all 18 engines */
    for (uint32_t i = 0; i < RDNA4_GMC12_NUM_INV_ENG; i++) {
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32,
                            i * RDNA4_GMC12_ENG_ADDR_DISTANCE, 0xFFFFFFFFu);
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_ADDR_RANGE_HI32,
                            i * RDNA4_GMC12_ENG_ADDR_DISTANCE, 0x1Fu);
    }
}

static void gmc12_init_mmhub(struct rdna4_device *adev, uint64_t pt_base,
                             bool write_fb_location, uint64_t sys_aper_end)
{
    uint64_t vram_start = adev->gmc.vram_start;
    uint64_t vram_end   = vram_start + adev->gmc.vram_size - 1ULL;
    uint64_t aper_end   = (sys_aper_end > vram_end) ? sys_aper_end : vram_end;
    uint64_t gart_start = adev->gmc.gart_start;
    uint64_t gart_end   = gart_start + adev->gmc.gart_size - 1ULL;
    uint64_t max_pfn_m1 = RDNA4_GMC12_MAX_PFN - 1ULL;
    uint64_t dummy_pfn  = adev->gmc.dummy_page.dma_addr >> 12;
    uint32_t dummy_lo   = (uint32_t)(dummy_pfn & 0xFFFFFFFFULL);
    uint32_t dummy_hi   = (uint32_t)((dummy_pfn >> 32) & 0xFu);
    uint64_t def_addr   = adev->gmc.scratch_in_vram
                              ? (adev->gmc.fb_offset + adev->gmc.scratch_vram.offset)
                              : adev->gmc.dummy_page.dma_addr;
    uint32_t def_lo     = (uint32_t)((def_addr >> 12) & 0xFFFFFFFFULL);
    uint32_t def_hi     = (uint32_t)((def_addr >> 44) & 0xFu);
    uint32_t tmp;

    /*
     * 1. Framebuffer location (BASE + TOP) & FB offset.
     * Per upstream mmhub_v4_1_0.c, IFWI/PSP owns MMMC_VM_FB_LOCATION_BASE/TOP/OFFSET
     * on real Navi 44 hardware (and FB_LOCATION_TOP covers top-of-VRAM PSP/TMR carveout).
     * Never overwrite IFWI's FB_LOCATION on bare metal unless unprogrammed (0).
     */
    if (write_fb_location) {
        WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_LOCATION_BASE,
                     (uint32_t)((vram_start >> 24) & MMMC_VM_FB_LOCATION_BASE__FB_BASE_MASK));
        WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_LOCATION_TOP,
                     (uint32_t)((vram_end >> 24) & MMMC_VM_FB_LOCATION_TOP__FB_TOP_MASK));
        WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_OFFSET,
                     (uint32_t)((adev->gmc.fb_offset >> 24) & MMMC_VM_FB_OFFSET__FB_OFFSET_MASK));
    }

    /* 2. Disable AGP aperture */
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_AGP_BASE, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_AGP_BOT, 0x00FFFFFFu);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_AGP_TOP, 0u);

    /* 3. System aperture bounds & VRAM scratch default address (mmhub_v4_1_0.c:170-189) */
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_SYSTEM_APERTURE_LOW_ADDR,
                 (uint32_t)((vram_start >> 18) & MMMC_VM_SYSTEM_APERTURE_LOW_ADDR__LOGICAL_ADDR_MASK));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_SYSTEM_APERTURE_HIGH_ADDR,
                 (uint32_t)((aper_end >> 18) & MMMC_VM_SYSTEM_APERTURE_HIGH_ADDR__LOGICAL_ADDR_MASK));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_LSB, def_lo);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR_MSB, def_hi);

    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_LO32, dummy_lo);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_DEFAULT_ADDR_HI32, dummy_hi);

    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL2,
                              ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY, 1u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL2, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, PDE1_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, PDE2_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, TRANSLATE_FURTHER_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, NACK_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, CRASH_ON_NO_RETRY_FAULT, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_PROTECTION_FAULT_CNTL, CRASH_ON_RETRY_FAULT, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_PROTECTION_FAULT_CNTL, tmp);

    /* 4. L1 TLB control */
    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_MX_L1_TLB_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, ENABLE_L1_TLB, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, SYSTEM_ACCESS_MODE, 3u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, ENABLE_ADVANCED_DRIVER_MODEL, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, SYSTEM_APERTURE_UNMAPPED_ACCESS, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, ECO_BITS, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, MTYPE, (uint32_t)RDNA4_MTYPE_UC);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_MX_L1_TLB_CNTL, tmp);

    /* 5. VM L2 cache golden defaults */
    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, ENABLE_L2_CACHE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, ENABLE_L2_FRAGMENT_PROCESSING, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, ENABLE_DEFAULT_PAGE_OUT_TO_SYSTEM_MEMORY, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, L2_PDE0_CACHE_TAG_GENERATION_MODE, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, PDE_FAULT_CLASSIFICATION, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, CONTEXT1_IDENTITY_ACCESS_MODE, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, IDENTITY_MODE_FRAGMENT_SIZE, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL2);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL2, INVALIDATE_ALL_L1_TLBS, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL2, INVALIDATE_L2_CACHE, 1u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL2, tmp);

    tmp = RDNA4_MMVM_L2_CNTL3_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL3, BANK_SELECT, 9u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL3, L2_CACHE_BIGK_FRAGMENT_SIZE, 6u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL3, tmp);

    tmp = RDNA4_MMVM_L2_CNTL4_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL4, VMC_TAP_PDE_REQUEST_PHYSICAL, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL4, VMC_TAP_PTE_REQUEST_PHYSICAL, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL4, tmp);

    tmp = RDNA4_MMVM_L2_CNTL5_DEFAULT;
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL5, L2_CACHE_SMALLK_FRAGMENT_SIZE, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL5, tmp);

    /* 6. Disable identity aperture */
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_LO32, 0xFFFFFFFFu);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR_HI32, 0x0000000Fu);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_LO32, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR_HI32, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_LO32, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET_HI32, 0u);

    /* 7. Program VMID 0 (kernel GART) */
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
                 (uint32_t)(pt_base & 0xFFFFFFFFULL));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
                 (uint32_t)(pt_base >> 32));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32,
                 (uint32_t)(gart_start >> 12));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_START_ADDR_HI32,
                 (uint32_t)(gart_start >> 44));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32,
                 (uint32_t)(gart_end >> 12));
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_END_ADDR_HI32,
                 (uint32_t)(gart_end >> 44));

    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT0_CNTL, ENABLE_CONTEXT, 1u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT0_CNTL, PAGE_TABLE_DEPTH, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT0_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_CNTL, tmp);

    /* 8. Initialize VMIDs 1..15 to 4-level 48-bit GPUVM (enabled per mmhub_v4_1_0.c:313 so MES VMIDs 8..15 work out of the box) */
    for (uint32_t i = 0; i < 15u; i++) {
        tmp = 0u;
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, ENABLE_CONTEXT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH, 3u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, PAGE_TABLE_BLOCK_SIZE, 0u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_CONTEXT1_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_CNTL,
                            i * RDNA4_MMHUB_CTX_DISTANCE, tmp);

        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
                            i * RDNA4_MMHUB_CTX_ADDR_DISTANCE, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
                            i * RDNA4_MMHUB_CTX_ADDR_DISTANCE, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
                            i * RDNA4_MMHUB_CTX_ADDR_DISTANCE, (uint32_t)(max_pfn_m1 & 0xFFFFFFFFULL));
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
                            i * RDNA4_MMHUB_CTX_ADDR_DISTANCE, (uint32_t)(max_pfn_m1 >> 32));
    }

    /* 9. Program full-range TLB invalidation address range for all 18 engines */
    for (uint32_t i = 0; i < RDNA4_GMC12_NUM_INV_ENG; i++) {
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_ADDR_RANGE_LO32,
                            i * RDNA4_MMHUB_ENG_ADDR_DISTANCE, 0xFFFFFFFFu);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_ADDR_RANGE_HI32,
                            i * RDNA4_MMHUB_ENG_ADDR_DISTANCE, 0x1Fu);
    }
}

/* =========================================================================
 * Public GMC 12.0 API
 * ========================================================================= */
int rdna4_gmc12_init(struct rdna4_device *adev)
{
    uint64_t ptb_size;
    uint64_t pt_base;
    int r;

    if (!adev)
        return RDNA4_ERR_INVAL;
    if (adev->gmc.initialized)
        return RDNA4_OK;

    adev->gmc.lock = rdna4_mutex_create();
    if (!adev->gmc.lock)
        return RDNA4_ERR_NOMEM;

    adev->gmc.tlb_lock = rdna4_spinlock_create();
    if (!adev->gmc.tlb_lock) {
        rdna4_mutex_destroy(adev->gmc.lock);
        adev->gmc.lock = NULL;
        return RDNA4_ERR_NOMEM;
    }

    /* Determine VRAM geometry */
    if (adev->gmc.vram_size == 0) {
        uint64_t detected = rdna4_nbif_get_vram_size(adev);
        if (detected > 0)
            adev->gmc.vram_size = detected;
        else if (adev->hw_info.vram_size > 0)
            adev->gmc.vram_size = adev->hw_info.vram_size;
        else
            adev->gmc.vram_size = RDNA4_GMC12_DEFAULT_VRAM_SIZE;
    }

    if (adev->gmc.vram_visible_size == 0) {
        if (adev->bar0_size > 0)
            adev->gmc.vram_visible_size = RDNA4_MIN(adev->bar0_size, adev->gmc.vram_size);
        else
            adev->gmc.vram_visible_size = RDNA4_MIN(256ULL * 1024ULL * 1024ULL, adev->gmc.vram_size);
    }

    /*
     * Read VBIOS/PSP-configured FB_LOCATION_BASE/TOP and FB_OFFSET on bare metal
     * (per gmc_v12_0.c:711, 734 & mmhub_v4_1_0.c); fall back to 0x8000000000ULL / 0
     * on sim or uninitialized hardware.
     */
    adev->gmc.vram_start = RDNA4_GMC12_VRAM_MC_BASE;
    adev->gmc.fb_offset  = 0ULL;
    bool write_mmhub_fb_loc = adev->is_simulated;
    uint32_t raw_fb_base = 0u, raw_fb_top = 0u, raw_fb_off = 0u;
    uint64_t sys_aper_end = 0ULL;

    if (!adev->is_simulated) {
        raw_fb_base = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_LOCATION_BASE);
        raw_fb_top  = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_LOCATION_TOP);
        raw_fb_off  = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_FB_OFFSET);

        uint32_t hw_fb_base = raw_fb_base;
        if (hw_fb_base == 0u || hw_fb_base == 0xFFFFFFFFu)
            hw_fb_base = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_LOCATION_BASE);
        if (hw_fb_base != 0xFFFFFFFFu) {
            uint64_t base_val = (uint64_t)(hw_fb_base & MMMC_VM_FB_LOCATION_BASE__FB_BASE_MASK) << 24;
            if (base_val != 0ULL)
                adev->gmc.vram_start = base_val;
            else
                write_mmhub_fb_loc = true;
        }

        if (raw_fb_top != 0u && raw_fb_top != 0xFFFFFFFFu) {
            uint64_t top_val = ((uint64_t)(raw_fb_top & MMMC_VM_FB_LOCATION_TOP__FB_TOP_MASK) << 24) |
                               0xFFFFFFULL;
            if (top_val > adev->gmc.vram_start)
                sys_aper_end = top_val;
        }

        uint32_t hw_fb_off = raw_fb_off;
        if (hw_fb_off == 0xFFFFFFFFu)
            hw_fb_off = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_FB_OFFSET);
        if (hw_fb_off != 0xFFFFFFFFu)
            adev->gmc.fb_offset = (uint64_t)(hw_fb_off & MMMC_VM_FB_OFFSET__FB_OFFSET_MASK) << 24;
    }

    /*
     * Place 512 MiB GART using AMDGPU_GART_PLACEMENT_LOW (gmc_v12_0.c:718):
     * [0x000000000000 .. 0x00001fffffff] when VRAM starts above GART (0x8000000000),
     * matching upstream Linux amdgpu byte-for-byte.
     */
    adev->gmc.gart_size = RDNA4_GMC12_GART_SIZE;
    if (adev->gmc.vram_start >= adev->gmc.gart_size) {
        adev->gmc.gart_start = 0ULL;
    } else {
        adev->gmc.gart_start = RDNA4_ALIGN_UP(adev->gmc.vram_start + adev->gmc.vram_size,
                                              RDNA4_GMC12_GART_ALIGN);
    }

    /* Sync cached hw_info fields */
    adev->hw_info.vram_size             = adev->gmc.vram_size;
    adev->hw_info.vram_cpu_visible_size = adev->gmc.vram_visible_size;
    adev->hw_info.gtt_size              = adev->gmc.gart_size;

    /* Allocate dedicated 4 KiB host dummy page for L2 protection fault redirection */
    r = rdna4_dma_alloc(&adev->gmc.dummy_page, RDNA4_PAGE_SIZE, RDNA4_PAGE_SIZE,
                        RDNA4_DMA_UNCACHED | RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO);
    if (r != RDNA4_OK) {
        RDNA4_ERR("gmc12: failed to allocate 4 KiB dummy page (err=%d)\n", r);
        rdna4_spinlock_destroy(adev->gmc.tlb_lock);
        adev->gmc.tlb_lock = NULL;
        rdna4_mutex_destroy(adev->gmc.lock);
        adev->gmc.lock = NULL;
        return r;
    }
    gmc12_sim_register_buf(adev, &adev->gmc.dummy_page);

    /*
     * Allocate 1 MiB flat 1-level GART page table (131072 * 8 bytes).
     * Per upstream gmc_v12_0.c:836 & amdgpu_gart.c:258, discrete PCIe GPUs place
     * the GART page table in VRAM (amdgpu_gart_table_vram_alloc) with pt_base =
     * (fb_offset + vram_offset) | AMDGPU_PTE_VALID (no SYSTEM/SNOOPED bits).
     * Also allocate a 4 KiB VRAM scratch page for SYSTEM_APERTURE_DEFAULT_ADDR.
     * Fall back to host DMA memory on simulator or if BAR0 CPU VRAM is unavailable.
     */
    ptb_size = (adev->gmc.gart_size >> RDNA4_PAGE_SHIFT) * sizeof(uint64_t);
    adev->gmc.gart_ptb_in_vram = false;
    adev->gmc.gart_ptb_cpu_ptr = NULL;
    adev->gmc.scratch_in_vram  = false;

    if (!adev->is_simulated && adev->vram_alloc != NULL && adev->bus.vram_cpu_ptr != NULL) {
        int vrc = rdna4_vram_alloc(adev, ptb_size, RDNA4_PAGE_SIZE, true, &adev->gmc.gart_ptb_vram);
        if (vrc == RDNA4_OK) {
            void *cpu_ptr = adev->bus.vram_cpu_ptr(adev->bus.ctx,
                                                   adev->gmc.gart_ptb_vram.offset,
                                                   ptb_size);
            if (cpu_ptr != NULL) {
                memset(cpu_ptr, 0, (size_t)ptb_size);
                rdna4_wmb();
                rdna4_nbif_hdp_flush(adev);
                adev->gmc.gart_ptb_cpu_ptr = cpu_ptr;
                adev->gmc.gart_ptb_in_vram = true;
            } else {
                RDNA4_WARN("gmc12: vram_cpu_ptr returned NULL for GART PTB VRAM off=0x%llx; falling back to host DMA\n",
                           (unsigned long long)adev->gmc.gart_ptb_vram.offset);
                rdna4_vram_free(adev, &adev->gmc.gart_ptb_vram);
                memset(&adev->gmc.gart_ptb_vram, 0, sizeof(adev->gmc.gart_ptb_vram));
            }
        } else {
            RDNA4_WARN("gmc12: VRAM GART PTB alloc failed (rc=%d); falling back to host DMA\n", vrc);
        }

        if (rdna4_vram_alloc(adev, RDNA4_PAGE_SIZE, RDNA4_PAGE_SIZE, true,
                             &adev->gmc.scratch_vram) == RDNA4_OK) {
            void *sptr = adev->bus.vram_cpu_ptr(adev->bus.ctx,
                                                adev->gmc.scratch_vram.offset,
                                                RDNA4_PAGE_SIZE);
            if (sptr != NULL) {
                memset(sptr, 0, RDNA4_PAGE_SIZE);
                rdna4_wmb();
            }
            adev->gmc.scratch_in_vram = true;
        }
    }

    if (!adev->gmc.gart_ptb_in_vram) {
        r = rdna4_dma_alloc(&adev->gmc.gart_ptb, ptb_size, RDNA4_PAGE_SIZE,
                            RDNA4_DMA_UNCACHED | RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO);
        if (r != RDNA4_OK) {
            RDNA4_ERR("gmc12: failed to allocate %llu-byte GART PTB (err=%d)\n",
                      (unsigned long long)ptb_size, r);
            if (adev->gmc.scratch_in_vram) {
                rdna4_vram_free(adev, &adev->gmc.scratch_vram);
                adev->gmc.scratch_in_vram = false;
            }
            gmc12_sim_unregister_buf(adev, &adev->gmc.dummy_page);
            rdna4_dma_free_guarded(adev, &adev->gmc.dummy_page);
            rdna4_spinlock_destroy(adev->gmc.tlb_lock);
            adev->gmc.tlb_lock = NULL;
            rdna4_mutex_destroy(adev->gmc.lock);
            adev->gmc.lock = NULL;
            return r;
        }
        gmc12_sim_register_buf(adev, &adev->gmc.gart_ptb);
        adev->gmc.gart_ptb_cpu_ptr = adev->gmc.gart_ptb.cpu_addr;
    }

    /* Reserve page 0 of GART as a guard page so valid GART gpu_addr is never 0 */
    adev->gmc.gart_next_offset  = RDNA4_PAGE_SIZE;
    adev->gmc.vmid_in_use_mask  = 1u; /* Bit 0 permanently reserved for VMID 0 (GART) */
    adev->gmc.next_vm_id        = 0ULL;
    memset(adev->gmc.vmid_slots, 0, sizeof(adev->gmc.vmid_slots));
    adev->gmc.total_vm_faults   = 0;
    adev->gmc.last_fault_addr   = 0;
    adev->gmc.last_fault_status = 0;

    if (adev->gmc.gart_ptb_in_vram) {
        /* Exact upstream amdgpu_gmc_pd_addr + gmc_v12_0_get_vm_pde for VRAM GART BO */
        uint64_t vram_pa = adev->gmc.fb_offset + adev->gmc.gart_ptb_vram.offset;
        pt_base = (vram_pa & RDNA4_GPUVM_PTE_ADDR_MASK) | AMDGPU_PTE_VALID;
    } else {
        /* Host system DMA fallback (simulator) */
        pt_base = (adev->gmc.gart_ptb.dma_addr & RDNA4_GPUVM_PTE_ADDR_MASK) |
                  AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED;
    }
    adev->gmc.gart_ptb_mc_addr = pt_base;

    /* Always program MMHUB 4.1.0 (powered on at boot) */
    gmc12_init_mmhub(adev, pt_base, write_mmhub_fb_loc, sys_aper_end);

    /*
     * On real Navi 44 silicon, GFXHUB 12.0 lives inside GC 12.0.0 and remains
     * power-gated / in reset until PSP 14 loads IMU/RLC/SMU firmware and RLC
     * autoload completes. Defer GFXHUB init until post-PSP/RLC autoload on HW.
     */
    if (adev->is_simulated) {
        gmc12_init_gfxhub(adev, pt_base);
        adev->gmc.gfxhub_ready = true;
    } else {
        adev->gmc.gfxhub_ready = false;
        RDNA4_INFO("gmc12: GFXHUB 12.0 init deferred until post-PSP/RLC autoload\n");
    }

    adev->gmc.initialized = true;

    /* Flush HDP and invalidate VMID 0 TLB (MMHUB only until GFXHUB is enabled) */
    rdna4_nbif_hdp_flush(adev);
    rdna4_gmc12_flush_tlb(adev, 0u, 0u);

    RDNA4_INFO("gmc12: VRAM [0x%012llx..0x%012llx] (%llu MiB, hw_fb base=0x%x top=0x%x off=0x%x), "
               "GART [0x%012llx..0x%012llx] (%llu MiB), PTB(%s)=0x%012llx (pt_base=0x%016llx)\n",
               (unsigned long long)adev->gmc.vram_start,
               (unsigned long long)(adev->gmc.vram_start + adev->gmc.vram_size - 1ULL),
               (unsigned long long)(adev->gmc.vram_size >> 20),
               raw_fb_base, raw_fb_top, raw_fb_off,
               (unsigned long long)adev->gmc.gart_start,
               (unsigned long long)(adev->gmc.gart_start + adev->gmc.gart_size - 1ULL),
               (unsigned long long)(adev->gmc.gart_size >> 20),
               adev->gmc.gart_ptb_in_vram ? "VRAM" : "HOST",
               (unsigned long long)(adev->gmc.gart_ptb_in_vram
                                        ? adev->gmc.gart_ptb_vram.offset
                                        : adev->gmc.gart_ptb.dma_addr),
               (unsigned long long)pt_base);

    return RDNA4_OK;
}

extern "C" void rdna4_gmc12_enable_gfxhub(struct rdna4_device *adev)
{
    uint64_t pt_base;

    if (!adev || !adev->gmc.initialized || adev->device_lost)
        return;
    if (adev->gmc.gfxhub_ready)
        return;

    pt_base = adev->gmc.gart_ptb_mc_addr;
    if (pt_base == 0ULL) {
        pt_base = (adev->gmc.gart_ptb.dma_addr & RDNA4_GPUVM_PTE_ADDR_MASK) |
                  AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED;
    }

    gmc12_init_gfxhub(adev, pt_base);
    adev->gmc.gfxhub_ready = true;

    rdna4_nbif_hdp_flush(adev);
    rdna4_gmc12_flush_tlb(adev, 0u, 0u);

    RDNA4_INFO("gmc12: GFXHUB 12.0 enabled (pt_base=0x%016llx)\n",
               (unsigned long long)pt_base);
}

extern "C" void rdna4_gmc12_quiesce(struct rdna4_device *adev)
{
    uint32_t tmp;

    if (!adev || !adev->gmc.initialized)
        return;

    /* Disable all 16 VM contexts on GFXHUB (if enabled) and MMHUB */
    for (uint32_t i = 0; i < RDNA4_MAX_VMIDS; i++) {
        if (adev->gmc.gfxhub_ready || adev->is_simulated) {
            WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_CNTL,
                                i * RDNA4_GMC12_CTX_DISTANCE, 0u);
        }
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_CNTL,
                            i * RDNA4_MMHUB_CTX_DISTANCE, 0u);
    }

    /* Disable L1 TLB & L2 cache on GFXHUB (if enabled) */
    if (adev->gmc.gfxhub_ready || adev->is_simulated) {
        tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_MX_L1_TLB_CNTL);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, ENABLE_L1_TLB, 0u);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCMC_VM_MX_L1_TLB_CNTL, ENABLE_ADVANCED_DRIVER_MODEL, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCMC_VM_MX_L1_TLB_CNTL, tmp);

        tmp = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL);
        tmp = RDNA4_REG_SET_FIELD(tmp, GCVM_L2_CNTL, ENABLE_L2_CACHE, 0u);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL, tmp);
        WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_L2_CNTL3, 0u);
    }

    /* Disable L1 TLB & L2 cache on MMHUB */
    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_MX_L1_TLB_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, ENABLE_L1_TLB, 0u);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMMC_VM_MX_L1_TLB_CNTL, ENABLE_ADVANCED_DRIVER_MODEL, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMMC_VM_MX_L1_TLB_CNTL, tmp);

    tmp = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL);
    tmp = RDNA4_REG_SET_FIELD(tmp, MMVM_L2_CNTL, ENABLE_L2_CACHE, 0u);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL, tmp);
    WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_CNTL3, 0u);
}

/*
 * P0-3 free-side teardown: rdna4_gmc12_quiesce() (VM-context + TLB/L2 disables)
 * runs first - and is a no-op once device_lost is set - so the GART PTB, scratch
 * page and dummy page below are only freed after the GPU translation path has
 * been shut down on a live device.
 */
void rdna4_gmc12_fini(struct rdna4_device *adev)
{
    if (!adev || !adev->gmc.initialized)
        return;

    rdna4_gmc12_quiesce(adev);

    if (adev->gmc.gart_ptb_in_vram) {
        if (adev->vram_alloc != NULL && adev->gmc.gart_ptb_vram.size > 0ULL)
            rdna4_vram_free(adev, &adev->gmc.gart_ptb_vram);
        memset(&adev->gmc.gart_ptb_vram, 0, sizeof(adev->gmc.gart_ptb_vram));
        adev->gmc.gart_ptb_in_vram = false;
    } else {
        gmc12_sim_unregister_buf(adev, &adev->gmc.gart_ptb);
        rdna4_dma_free_guarded(adev, &adev->gmc.gart_ptb);
    }
    adev->gmc.gart_ptb_cpu_ptr = NULL;
    adev->gmc.gart_ptb_mc_addr = 0ULL;

    if (adev->gmc.scratch_in_vram) {
        if (adev->vram_alloc != NULL && adev->gmc.scratch_vram.size > 0ULL)
            rdna4_vram_free(adev, &adev->gmc.scratch_vram);
        memset(&adev->gmc.scratch_vram, 0, sizeof(adev->gmc.scratch_vram));
        adev->gmc.scratch_in_vram = false;
    }

    gmc12_sim_unregister_buf(adev, &adev->gmc.dummy_page);
    rdna4_dma_free_guarded(adev, &adev->gmc.dummy_page);

    if (adev->gmc.tlb_lock) {
        rdna4_spinlock_destroy(adev->gmc.tlb_lock);
        adev->gmc.tlb_lock = NULL;
    }

    if (adev->gmc.lock) {
        rdna4_mutex_destroy(adev->gmc.lock);
        adev->gmc.lock = NULL;
    }

    adev->gmc.vmid_in_use_mask = 0u;
    memset(adev->gmc.vmid_slots, 0, sizeof(adev->gmc.vmid_slots));
    adev->gmc.gfxhub_ready     = false;
    adev->gmc.initialized      = false;
}

int rdna4_gmc12_gart_map_aligned(struct rdna4_device *adev,
                                 struct rdna4_dma_buf *buf,
                                 uint64_t pte_flags,
                                 uint64_t align_bytes)
{
    uint64_t aligned_size;
    uint64_t num_pages;
    uint64_t total_gart_pages;
    uint64_t align_pages;
    uint64_t start_page = 0;
    uint64_t flags;
    volatile uint64_t *ptes;
    bool found = false;

    if (!adev || !adev->gmc.initialized || !buf || buf->size == 0)
        return RDNA4_ERR_INVAL;
    if (!buf->page_addrs && buf->dma_addr == 0)
        return RDNA4_ERR_INVAL;

    if (align_bytes < RDNA4_PAGE_SIZE)
        align_bytes = RDNA4_PAGE_SIZE;
    if ((align_bytes & (align_bytes - 1ULL)) != 0ULL)
        return RDNA4_ERR_INVAL;

    aligned_size     = RDNA4_ALIGN_UP(buf->size, RDNA4_PAGE_SIZE);
    num_pages        = aligned_size >> RDNA4_PAGE_SHIFT;
    total_gart_pages = adev->gmc.gart_size >> RDNA4_PAGE_SHIFT;
    align_pages      = align_bytes >> RDNA4_PAGE_SHIFT;

    if (num_pages == 0 || num_pages >= total_gart_pages)
        return RDNA4_ERR_NOMEM;

    /*
     * Exact GFX12 GART PTE flags for host system memory:
     * VALID | SYSTEM | SNOOPED | EXECUTABLE | READABLE | WRITEABLE | MTYPE_UC | IS_PTE.
     * MTYPE_UC (bits [55:54] = 3) is critical for MES / ring / fence writebacks.
     */
    if (pte_flags == 0) {
        flags = AMDGPU_PTE_VALID |
                AMDGPU_PTE_SYSTEM |
                AMDGPU_PTE_SNOOPED |
                AMDGPU_PTE_EXECUTABLE |
                AMDGPU_PTE_READABLE |
                AMDGPU_PTE_WRITEABLE |
                AMDGPU_PTE_MTYPE_UC |
                AMDGPU_PTE_IS_PTE;
    } else {
        /* Per upstream gmc_v12_0.c:832-834, ALL GFX12 GART PTEs must carry
         * AMDGPU_PTE_EXECUTABLE so CPF/CPC/MES fetches never hit an EXECUTE fault. */
        flags = pte_flags |
                AMDGPU_PTE_VALID |
                AMDGPU_PTE_SYSTEM |
                AMDGPU_PTE_SNOOPED |
                AMDGPU_PTE_EXECUTABLE |
                AMDGPU_PTE_IS_PTE;
        if (buf->flags & RDNA4_DMA_UNCACHED)
            flags = AMDGPU_PTE_MTYPE_GFX12(flags, RDNA4_MTYPE_UC);
    }

    rdna4_mutex_lock(adev->gmc.lock);

    ptes = (volatile uint64_t *)(adev->gmc.gart_ptb_cpu_ptr
                                     ? adev->gmc.gart_ptb_cpu_ptr
                                     : adev->gmc.gart_ptb.cpu_addr);
    if (!ptes) {
        rdna4_mutex_unlock(adev->gmc.lock);
        return RDNA4_ERR_IO;
    }

    /* Fast path: O(1) aligned bump allocation from cursor */
    {
        uint64_t cand_va  = RDNA4_ALIGN_UP(adev->gmc.gart_start + adev->gmc.gart_next_offset,
                                           align_bytes);
        uint64_t cand_off = cand_va - adev->gmc.gart_start;
        if (cand_off >= RDNA4_PAGE_SIZE &&
            cand_off + aligned_size >= cand_off &&
            cand_off + aligned_size <= adev->gmc.gart_size) {
            start_page = cand_off >> RDNA4_PAGE_SHIFT;
            adev->gmc.gart_next_offset = cand_off + aligned_size;
            found = true;
        }
    }

    if (!found) {
        /* Fallback: scan GART PTB (starting at page 1) for an aligned free contiguous run */
        uint64_t base_pfn = adev->gmc.gart_start >> RDNA4_PAGE_SHIFT;
        uint64_t p = 1ULL;
        while (p + num_pages <= total_gart_pages) {
            uint64_t aligned_abs = RDNA4_ALIGN_UP(base_pfn + p, align_pages);
            uint64_t aligned_p   = aligned_abs - base_pfn;
            if (aligned_p == 0ULL)
                aligned_p = align_pages;
            if (aligned_p + num_pages > total_gart_pages)
                break;

            bool ok = true;
            uint64_t fail_idx = aligned_p;
            for (uint64_t k = 0; k < num_pages; k++) {
                if ((ptes[aligned_p + k] & AMDGPU_PTE_VALID) != 0ULL) {
                    ok = false;
                    fail_idx = aligned_p + k;
                    break;
                }
            }
            if (ok) {
                start_page = aligned_p;
                found = true;
                break;
            }
            p = fail_idx + 1ULL;
        }
    }

    if (!found) {
        rdna4_mutex_unlock(adev->gmc.lock);
        RDNA4_ERR("gmc12: GART aperture exhausted (requested %llu pages, align=%llu)\n",
                  (unsigned long long)num_pages, (unsigned long long)align_bytes);
        return RDNA4_ERR_NOMEM;
    }

    /* Write GFX12 GART PTEs */
    for (uint64_t i = 0; i < num_pages; i++) {
        uint64_t phys;
        if (buf->page_addrs && i < buf->num_pages)
            phys = buf->page_addrs[i];
        else
            phys = buf->dma_addr + (i << RDNA4_PAGE_SHIFT);

        ptes[start_page + i] = (phys & RDNA4_GPUVM_PTE_ADDR_MASK) | flags;
    }

    buf->gpu_addr = adev->gmc.gart_start + (start_page << RDNA4_PAGE_SHIFT);
    gmc12_stats_add_u64(&adev->stats.gtt_allocated_bytes, aligned_size);
    adev->hw_info.gtt_usage = __atomic_load_n(&adev->stats.gtt_allocated_bytes, __ATOMIC_RELAXED);

    gmc12_sim_register_buf(adev, buf);

    if (!adev->gmc.gart_ptb_in_vram)
        rdna4_dma_sync_for_device(&adev->gmc.gart_ptb);
    rdna4_wmb();

    rdna4_mutex_unlock(adev->gmc.lock);

    /* Flush HDP cache and invalidate VMID 0 TLB */
    rdna4_nbif_hdp_flush(adev);
    rdna4_gmc12_flush_tlb(adev, 0u, 0u);

    return RDNA4_OK;
}

int rdna4_gmc12_gart_map(struct rdna4_device *adev,
                         struct rdna4_dma_buf *buf,
                         uint64_t pte_flags)
{
    return rdna4_gmc12_gart_map_aligned(adev, buf, pte_flags, RDNA4_PAGE_SIZE);
}

void rdna4_gmc12_gart_unmap(struct rdna4_device *adev, struct rdna4_dma_buf *buf)
{
    uint64_t gart_off;
    uint64_t aligned_size;
    uint64_t start_page;
    uint64_t num_pages;
    uint64_t total_gart_pages;
    volatile uint64_t *ptes;

    if (!adev || !adev->gmc.initialized || !buf || buf->gpu_addr == 0)
        return;

    if (buf->gpu_addr < adev->gmc.gart_start ||
        buf->gpu_addr >= adev->gmc.gart_start + adev->gmc.gart_size)
        return;

    gart_off         = buf->gpu_addr - adev->gmc.gart_start;
    aligned_size     = RDNA4_ALIGN_UP(buf->size, RDNA4_PAGE_SIZE);
    start_page       = gart_off >> RDNA4_PAGE_SHIFT;
    num_pages        = aligned_size >> RDNA4_PAGE_SHIFT;
    total_gart_pages = adev->gmc.gart_size >> RDNA4_PAGE_SHIFT;

    if (start_page + num_pages > total_gart_pages)
        num_pages = total_gart_pages - start_page;

    rdna4_mutex_lock(adev->gmc.lock);

    ptes = (volatile uint64_t *)(adev->gmc.gart_ptb_cpu_ptr
                                     ? adev->gmc.gart_ptb_cpu_ptr
                                     : adev->gmc.gart_ptb.cpu_addr);
    if (ptes) {
        for (uint64_t i = 0; i < num_pages; i++)
            ptes[start_page + i] = 0ULL;
    }

    /* Fast LIFO rewind if unmapping the tail allocation */
    if (gart_off + aligned_size == adev->gmc.gart_next_offset)
        adev->gmc.gart_next_offset = gart_off;

    gmc12_stats_sub_sat_u64(&adev->stats.gtt_allocated_bytes, aligned_size);
    adev->hw_info.gtt_usage = __atomic_load_n(&adev->stats.gtt_allocated_bytes, __ATOMIC_RELAXED);

    buf->gpu_addr = 0;

    gmc12_sim_unregister_buf(adev, buf);

    if (!adev->gmc.gart_ptb_in_vram)
        rdna4_dma_sync_for_device(&adev->gmc.gart_ptb);
    rdna4_wmb();

    rdna4_mutex_unlock(adev->gmc.lock);

    rdna4_nbif_hdp_flush(adev);
    rdna4_gmc12_flush_tlb(adev, 0u, 0u);
}

static void gmc12_flush_tlb_internal(struct rdna4_device *adev,
                                     uint32_t vmid,
                                     uint32_t flush_type,
                                     bool flush_gfxhub,
                                     bool flush_mmhub)
{
    uint32_t gc_req;
    uint32_t mm_req;
    uint32_t ack;
    uint32_t vmid_bit;
    uint32_t max_polls;
    uint32_t gc_eng_off;
    uint32_t mm_eng_off;
    uint32_t i;

    if (!adev || !adev->gmc.initialized || vmid >= RDNA4_MAX_VMIDS || adev->device_lost)
        return;

    vmid_bit   = 1u << vmid;
    max_polls  = adev->is_simulated ? 256u : 100000u;
    gc_eng_off = RDNA4_GMC12_ENG_DISTANCE * RDNA4_GMC12_CPU_INV_ENG;
    mm_eng_off = RDNA4_MMHUB_ENG_DISTANCE * RDNA4_GMC12_CPU_INV_ENG;

    /* Ensure host writes to VRAM/GART are flushed before TLB invalidation */
    rdna4_nbif_hdp_flush(adev);

    /* Serialize CPU TLB invalidations on dedicated ENG17 (per gmc_v12_0.c:224-232) */
    if (adev->gmc.tlb_lock)
        rdna4_spinlock_lock(adev->gmc.tlb_lock);

    /* 1. GFXHUB 12.0 TLB invalidation via GCVM_INVALIDATE_ENG17_REQ / ACK */
    if (flush_gfxhub && (adev->gmc.gfxhub_ready || adev->is_simulated)) {
        gc_req = gfxhub_v12_0_get_invalidate_req(vmid, flush_type);
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_REQ, gc_eng_off, gc_req);

        if (adev->is_simulated) {
            ack = RREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_ACK, gc_eng_off);
            if ((ack & vmid_bit) == 0u) {
                /* Legacy simulator fallback when only ENG0 is wired in sim_gmc12 */
                WREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_REQ, gc_req);
                for (i = 0; i < max_polls; i++) {
                    ack = RREG32_SOC24(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_ACK);
                    if (ack == 0xFFFFFFFFu && adev->device_lost)
                        goto out_unlock;
                    if (ack & vmid_bit)
                        break;
                }
            }
        } else {
            for (i = 0; i < max_polls; i++) {
                ack = RREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_INVALIDATE_ENG0_ACK, gc_eng_off);
                if (ack == 0xFFFFFFFFu) {
                    if (adev->device_lost)
                        goto out_unlock;
                    rdna4_udelay(1u);
                    continue;
                }
                if (ack & vmid_bit)
                    break;
                rdna4_udelay(1u);
            }
            if (i >= max_polls) {
                RDNA4_WARN("gmc12: timeout waiting for GFXHUB ENG17 TLB flush ACK (vmid=%u)\n", vmid);
            }
        }
    }

    /* 2. MMHUB 4.1.0 TLB invalidation via MMVM_INVALIDATE_ENG17_REQ / ACK / SEM */
    if (!flush_mmhub)
        goto out_unlock;

    if (!adev->is_simulated) {
        /* Acquire MMHUB ENG17 invalidation semaphore (prevents power-gating ACK loss) */
        for (i = 0; i < max_polls; i++) {
            uint32_t sem = RREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0,
                                               regMMVM_INVALIDATE_ENG0_SEM, mm_eng_off);
            if (sem == 0xFFFFFFFFu) {
                if (adev->device_lost)
                    goto out_unlock;
                rdna4_udelay(1u);
                continue;
            }
            if (sem & MMVM_INVALIDATE_ENG0_SEM__SEMAPHORE_MASK)
                break;
            rdna4_udelay(1u);
        }
        if (i >= max_polls) {
            RDNA4_WARN("gmc12: timeout acquiring MMHUB ENG17 semaphore (vmid=%u)\n", vmid);
        }
    }

    mm_req = mmhub_v4_1_0_get_invalidate_req(vmid);
    WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_REQ, mm_eng_off, mm_req);

    if (adev->is_simulated) {
        ack = RREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_ACK, mm_eng_off);
        if ((ack & vmid_bit) == 0u) {
            WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_REQ, mm_req);
            for (i = 0; i < max_polls; i++) {
                ack = RREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_INVALIDATE_ENG0_ACK, 0u);
                if (ack == 0xFFFFFFFFu && adev->device_lost)
                    goto out_unlock;
                if (ack & vmid_bit)
                    break;
            }
        }
    } else {
        for (i = 0; i < max_polls; i++) {
            ack = RREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0,
                                      regMMVM_INVALIDATE_ENG0_ACK, mm_eng_off);
            if (ack == 0xFFFFFFFFu) {
                if (adev->device_lost) {
                    WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0,
                                        regMMVM_INVALIDATE_ENG0_SEM, mm_eng_off, 0u);
                    goto out_unlock;
                }
                rdna4_udelay(1u);
                continue;
            }
            if (ack & vmid_bit)
                break;
            rdna4_udelay(1u);
        }

        /* Release MMHUB ENG17 invalidation semaphore */
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0,
                            regMMVM_INVALIDATE_ENG0_SEM, mm_eng_off, 0u);

        /* Additional private cache invalidation on MMHUB per gmc_v12_0_flush_vm_hub */
        uint32_t cid2 = RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_BANK_SELECT_RESERVED_CID2);
        cid2 |= MMVM_L2_BANK_SELECT_RESERVED_CID2__RESERVED_CACHE_PRIVATE_INVALIDATION_MASK;
        WREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_BANK_SELECT_RESERVED_CID2, cid2);
        (void)RREG32_SOC24(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_L2_BANK_SELECT_RESERVED_CID2);

        if (i >= max_polls) {
            RDNA4_WARN("gmc12: timeout waiting for MMHUB ENG17 TLB flush ACK (vmid=%u)\n", vmid);
        }
    }

out_unlock:
    if (adev->gmc.tlb_lock)
        rdna4_spinlock_unlock(adev->gmc.tlb_lock);
}

void rdna4_gmc12_flush_tlb(struct rdna4_device *adev,
                           uint32_t vmid,
                           uint32_t flush_type)
{
    if (!adev || !adev->gmc.initialized || vmid >= RDNA4_MAX_VMIDS || adev->device_lost)
        return;

    /*
     * On live Navi 44 silicon with GFXOFF enabled, pause GFXOFF via SMU mailbox
     * (outside tlb_lock spinlock and never nested inside gmc.lock) before touching
     * GFXHUB GCVM_INVALIDATE_ENG17 registers via CPU MMIO.
     */
    const bool pause_gfxoff = (!adev->is_simulated && adev->gmc.gfxhub_ready &&
                               adev->smu.initialized && !adev->device_lost);
    if (pause_gfxoff)
        rdna4_smu14_gfxoff_pause(adev);

    gmc12_flush_tlb_internal(adev, vmid, flush_type, true, true);

    if (pause_gfxoff)
        rdna4_smu14_gfxoff_resume(adev);
}

/* =========================================================================
 * Dynamic VMID Pool (KMD VMIDs 1..7 shared across unlimited rdna4_vm_context)
 * ========================================================================= */
static bool gmc12_slot_to_ring(uint32_t slot, enum rdna4_ip_type *out_ip, uint32_t *out_inst)
{
    if (slot == 0u) {
        *out_ip   = RDNA4_HW_IP_GFX;
        *out_inst = 0u;
        return true;
    }
    if (slot >= 1u && slot < 1u + RDNA4_NUM_COMPUTE_RINGS) {
        *out_ip   = RDNA4_HW_IP_COMPUTE;
        *out_inst = slot - 1u;
        return true;
    }
    if (slot >= 1u + RDNA4_NUM_COMPUTE_RINGS && slot < RDNA4_SCHED_RING_SLOTS) {
        *out_ip   = RDNA4_HW_IP_DMA;
        *out_inst = slot - (1u + RDNA4_NUM_COMPUTE_RINGS);
        return true;
    }
    return false;
}

static bool gmc12_vmid_fences_idle_locked(struct rdna4_device *adev,
                                          struct rdna4_vmid_slot *slot)
{
    for (uint32_t s = 0u; s < RDNA4_SCHED_RING_SLOTS; s++) {
        uint64_t seq = slot->ring_fence[s];
        if (seq == 0ULL)
            continue;
        enum rdna4_ip_type ip;
        uint32_t inst;
        if (!gmc12_slot_to_ring(s, &ip, &inst))
            continue;
        int rc = rdna4_sched_wait_fence(adev, ip, inst, seq, 0ULL);
        if (rc == RDNA4_OK || rc == RDNA4_ERR_NODEV || rc == RDNA4_ERR_INVAL) {
            slot->ring_fence[s] = 0ULL;
        } else {
            return false;
        }
    }
    return true;
}

int rdna4_gmc12_alloc_vmid(struct rdna4_device *adev, uint32_t *out_vmid)
{
    if (!adev || !adev->gmc.initialized || !out_vmid)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->gmc.lock);

    for (uint32_t v = 1u; v < RDNA4_KMD_VMID_LIMIT; v++) {
        if ((adev->gmc.vmid_in_use_mask & (1u << v)) == 0u) {
            adev->gmc.vmid_in_use_mask |= (1u << v);
            *out_vmid = v;
            rdna4_mutex_unlock(adev->gmc.lock);
            return RDNA4_OK;
        }
    }

    rdna4_mutex_unlock(adev->gmc.lock);
    return RDNA4_ERR_BUSY;
}

void rdna4_gmc12_free_vmid(struct rdna4_device *adev, uint32_t vmid)
{
    if (!adev || !adev->gmc.initialized || vmid < 1u || vmid >= RDNA4_KMD_VMID_LIMIT)
        return;

    rdna4_mutex_lock(adev->gmc.lock);
    adev->gmc.vmid_in_use_mask &= ~(1u << vmid);
    rdna4_mutex_unlock(adev->gmc.lock);
}

int rdna4_gmc12_grab_vmid(struct rdna4_device *adev,
                          struct rdna4_vm_context *vm,
                          uint32_t ring_slot,
                          uint32_t *out_vmid,
                          bool *out_need_flush,
                          uint64_t *out_flushed_gen)
{
    if (!adev || !adev->gmc.initialized || !vm || !out_vmid || !out_need_flush ||
        !out_flushed_gen || ring_slot >= RDNA4_SCHED_RING_SLOTS)
        return RDNA4_ERR_INVAL;

    const uint64_t vm_id   = rdna4_vm_get_id(vm);
    const uint64_t pd_addr = rdna4_vm_get_pd_addr(vm);
    if (vm_id == 0ULL || pd_addr == 0ULL)
        return RDNA4_ERR_INVAL;

    const uint64_t timeout_ms = adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000ULL;
    const uint64_t start_ns   = rdna4_time_ns();
    const uint64_t deadline   = start_ns + timeout_ms * 1000000ULL;

    for (;;) {
        if (adev->device_lost)
            return RDNA4_ERR_NODEV;

        rdna4_mutex_lock(adev->gmc.lock);
        if (!adev->gmc.initialized || adev->device_lost) {
            rdna4_mutex_unlock(adev->gmc.lock);
            return RDNA4_ERR_NODEV;
        }

        uint64_t cur_gen = rdna4_vm_get_generation(vm);
        uint64_t now_ns  = rdna4_time_ns();

        /* 1. Fast path: VM already owns a hardware VMID in 1..7 */
        uint32_t owned_v = 0u;
        uint32_t hint = rdna4_vm_get_last_vmid(vm);
        if (hint >= 1u && hint < RDNA4_KMD_VMID_LIMIT &&
            adev->gmc.vmid_slots[hint].owner_vm_id == vm_id) {
            owned_v = hint;
        } else {
            for (uint32_t v = 1u; v < RDNA4_KMD_VMID_LIMIT; v++) {
                if (adev->gmc.vmid_slots[v].owner_vm_id == vm_id) {
                    owned_v = v;
                    break;
                }
            }
        }

        if (owned_v != 0u) {
            struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[owned_v];
            slot->busy_count++;
            slot->last_used_ns = now_ns;
            rdna4_vm_set_last_vmid(vm, owned_v);
            *out_vmid        = owned_v;
            *out_need_flush  = (slot->flushed_gen[ring_slot] != cur_gen) ||
                               (slot->owner_pd_addr != pd_addr);
            *out_flushed_gen = cur_gen;
            rdna4_mutex_unlock(adev->gmc.lock);
            return RDNA4_OK;
        }

        /* 2. Prefer a completely free slot (owner_vm_id == 0 && busy_count == 0) */
        uint32_t free_v = 0u;
        uint32_t idle_lru_v = 0u;
        uint64_t idle_lru_ns = UINT64_MAX;
        uint32_t busy_lru_v = 0u;
        uint64_t busy_lru_ns = UINT64_MAX;

        for (uint32_t v = 1u; v < RDNA4_KMD_VMID_LIMIT; v++) {
            struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[v];
            if (slot->busy_count > 0u)
                continue;
            if (slot->owner_vm_id == 0ULL) {
                free_v = v;
                break;
            }
            if (gmc12_vmid_fences_idle_locked(adev, slot)) {
                if (slot->last_used_ns < idle_lru_ns) {
                    idle_lru_ns = slot->last_used_ns;
                    idle_lru_v  = v;
                }
            } else {
                if (slot->last_used_ns < busy_lru_ns) {
                    busy_lru_ns = slot->last_used_ns;
                    busy_lru_v  = v;
                }
            }
        }

        uint32_t chosen_v = free_v ? free_v : idle_lru_v;
        if (chosen_v != 0u) {
            struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[chosen_v];
            slot->owner_vm_id   = vm_id;
            slot->owner_pd_addr = pd_addr;
            slot->last_used_ns  = now_ns;
            slot->busy_count    = 1u;
            memset(slot->flushed_gen, 0, sizeof(slot->flushed_gen));
            memset(slot->ring_fence, 0, sizeof(slot->ring_fence));
            adev->gmc.vmid_in_use_mask |= (1u << chosen_v);
            rdna4_vm_set_last_vmid(vm, chosen_v);

            /*
             * Program MMHUB (and GFXHUB on simulator) VMID context and flush TLB
             * before dropping gmc.lock. On live silicon, GFXHUB GCVM_CONTEXTx_PTB
             * and ENG[slot] TLB invalidation are emitted in-band on the GPU ring
             * (waking RLC from GFXOFF via doorbell) because *out_need_flush = true.
             */
            rdna4_vm_program_hw_context(adev, chosen_v, pd_addr, true);
            slot->hw_initialized = true;
            gmc12_flush_tlb_internal(adev, chosen_v, 0u, adev->is_simulated, true);

            *out_vmid        = chosen_v;
            *out_need_flush  = true;
            *out_flushed_gen = cur_gen;
            rdna4_mutex_unlock(adev->gmc.lock);
            return RDNA4_OK;
        }

        /* 3. All 7 VMIDs busy: wait for LRU unpinned VMID's fences outside gmc.lock */
        uint64_t wait_fences[RDNA4_SCHED_RING_SLOTS];
        bool have_wait = false;
        memset(wait_fences, 0, sizeof(wait_fences));
        if (busy_lru_v != 0u) {
            memcpy(wait_fences, adev->gmc.vmid_slots[busy_lru_v].ring_fence,
                   sizeof(wait_fences));
            have_wait = true;
        }
        rdna4_mutex_unlock(adev->gmc.lock);

        uint64_t now = rdna4_time_ns();
        if (now >= deadline) {
            RDNA4_WARN("gmc12: timeout waiting for free VMID (vm_id=%llu)\n",
                       (unsigned long long)vm_id);
            return RDNA4_ERR_TIMEOUT;
        }

        if (have_wait) {
            uint64_t rem_ms = ((deadline - now) + 999999ULL) / 1000000ULL;
            uint64_t slice_ms = RDNA4_MIN(rem_ms, 50ULL);
            if (slice_ms == 0ULL)
                slice_ms = 1ULL;
            for (uint32_t s = 0u; s < RDNA4_SCHED_RING_SLOTS; s++) {
                if (wait_fences[s] == 0ULL)
                    continue;
                enum rdna4_ip_type ip;
                uint32_t inst;
                if (gmc12_slot_to_ring(s, &ip, &inst))
                    (void)rdna4_sched_wait_fence(adev, ip, inst, wait_fences[s], slice_ms);
            }
        } else {
            /* All 7 VMIDs are transiently inside ring emission; brief spin */
            rdna4_udelay(50u);
        }
    }
}

void rdna4_gmc12_commit_vmid(struct rdna4_device *adev,
                             uint32_t vmid,
                             uint32_t ring_slot,
                             uint64_t fence_seqno,
                             bool emitted_flush,
                             uint64_t flushed_gen)
{
    if (!adev || !adev->gmc.initialized || !adev->gmc.lock ||
        vmid < 1u || vmid >= RDNA4_KMD_VMID_LIMIT || ring_slot >= RDNA4_SCHED_RING_SLOTS)
        return;

    rdna4_mutex_lock(adev->gmc.lock);
    struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[vmid];
    if (fence_seqno > slot->ring_fence[ring_slot])
        slot->ring_fence[ring_slot] = fence_seqno;
    if (emitted_flush && flushed_gen > slot->flushed_gen[ring_slot])
        slot->flushed_gen[ring_slot] = flushed_gen;
    if (slot->busy_count > 0u)
        slot->busy_count--;
    rdna4_mutex_unlock(adev->gmc.lock);
}

/*
 * P1-1/P1-2 shared drain helper: force a per-ring MES/MMIO reset for every ring
 * with a pending fence before a wedged VMID's memory is freed (mirrors the
 * v1.0.7 reset-forcing added to rdna4_gmc12_flush_vm_if_active). A reset that
 * fails while the GPU is still alive cannot prove the DMA engines stopped, so it
 * arms the device-wide DMA quarantine (device_lost + leak-only frees).
 */
static void gmc12_force_reset_pending(struct rdna4_device *adev,
                                      const uint64_t *wait_fences)
{
    for (uint32_t s = 0u; s < RDNA4_SCHED_RING_SLOTS; s++) {
        if (wait_fences[s] == 0ULL)
            continue;
        enum rdna4_ip_type ip;
        uint32_t inst;
        if (!gmc12_slot_to_ring(s, &ip, &inst))
            continue;
        int rc = rdna4_sched_reset_ring(adev, ip, inst);
        if (rc != RDNA4_OK && !rdna4_device_is_lost(adev)) {
            RDNA4_ERR("gmc12: ring reset failed (%d) with GPU alive - quarantining DMA frees\n", rc);
            rdna4_device_quarantine_dma(adev);
        }
    }
}

void rdna4_gmc12_flush_vm_if_active(struct rdna4_device *adev, uint64_t vm_id, bool wait_idle)
{
    if (!adev || !adev->gmc.initialized || !adev->gmc.lock || vm_id == 0ULL || adev->device_lost)
        return;

    const uint64_t timeout_ms = adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000ULL;
    const uint64_t deadline   = rdna4_time_ns() + timeout_ms * 1000000ULL;

    for (;;) {
        rdna4_mutex_lock(adev->gmc.lock);
        if (!adev->gmc.initialized || adev->device_lost) {
            rdna4_mutex_unlock(adev->gmc.lock);
            return;
        }

        uint32_t found_v = 0u;
        for (uint32_t v = 1u; v < RDNA4_KMD_VMID_LIMIT; v++) {
            if (adev->gmc.vmid_slots[v].owner_vm_id == vm_id) {
                found_v = v;
                break;
            }
        }

        if (found_v == 0u) {
            /* VM does not currently own a hardware VMID: nothing in HW TLB to flush */
            rdna4_mutex_unlock(adev->gmc.lock);
            return;
        }

        struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[found_v];
        if (wait_idle) {
            bool is_idle = (slot->busy_count == 0u) && gmc12_vmid_fences_idle_locked(adev, slot);
            if (!is_idle) {
                uint64_t wait_fences[RDNA4_SCHED_RING_SLOTS];
                bool has_busy = (slot->busy_count > 0u);
                memcpy(wait_fences, slot->ring_fence, sizeof(wait_fences));
                rdna4_mutex_unlock(adev->gmc.lock);

                uint64_t now = rdna4_time_ns();
                if (now >= deadline) {
                    RDNA4_WARN("gmc12: timeout waiting for VMID %u idle before PT free\n", found_v);
                    /*
                     * v1.0.7 hardening: a wedged ring could still DMA into memory the
                     * caller is about to free. Force the same per-ring MES reset that
                     * rdna4_sched_wait_fence() uses on hang before giving up.
                     * P1-2: a failed reset on a live GPU arms the DMA quarantine.
                     */
                    gmc12_force_reset_pending(adev, wait_fences);
                    gmc12_flush_tlb_internal(adev, found_v, 0u, adev->is_simulated, true);
                    return;
                }
                if (has_busy) {
                    rdna4_udelay(50u);
                } else {
                    uint64_t rem_ms = RDNA4_MIN(((deadline - now) + 999999ULL) / 1000000ULL, 50ULL);
                    if (rem_ms == 0ULL) rem_ms = 1ULL;
                    for (uint32_t s = 0u; s < RDNA4_SCHED_RING_SLOTS; s++) {
                        if (wait_fences[s] == 0ULL)
                            continue;
                        enum rdna4_ip_type ip;
                        uint32_t inst;
                        if (gmc12_slot_to_ring(s, &ip, &inst))
                            (void)rdna4_sched_wait_fence(adev, ip, inst, wait_fences[s], rem_ms);
                    }
                }
                continue;
            }
        }

        /* Pin slot across CPU ENG17 MMHUB (and sim GFXHUB) TLB invalidation */
        slot->busy_count++;
        rdna4_mutex_unlock(adev->gmc.lock);

        gmc12_flush_tlb_internal(adev, found_v, 0u, adev->is_simulated, true);

        rdna4_mutex_lock(adev->gmc.lock);
        if (adev->gmc.initialized && adev->gmc.vmid_slots[found_v].busy_count > 0u)
            adev->gmc.vmid_slots[found_v].busy_count--;
        rdna4_mutex_unlock(adev->gmc.lock);
        return;
    }
}

void rdna4_gmc12_release_vm(struct rdna4_device *adev, uint64_t vm_id)
{
    if (!adev || !adev->gmc.initialized || !adev->gmc.lock || vm_id == 0ULL)
        return;

    const uint64_t timeout_ms = adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000ULL;
    const uint64_t deadline   = rdna4_time_ns() + timeout_ms * 1000000ULL;

    for (;;) {
        rdna4_mutex_lock(adev->gmc.lock);
        if (!adev->gmc.initialized) {
            rdna4_mutex_unlock(adev->gmc.lock);
            return;
        }

        uint32_t found_v = 0u;
        for (uint32_t v = 1u; v < RDNA4_KMD_VMID_LIMIT; v++) {
            if (adev->gmc.vmid_slots[v].owner_vm_id == vm_id) {
                found_v = v;
                break;
            }
        }

        if (found_v == 0u) {
            rdna4_mutex_unlock(adev->gmc.lock);
            return;
        }

        struct rdna4_vmid_slot *slot = &adev->gmc.vmid_slots[found_v];
        bool is_idle = adev->device_lost ||
                       ((slot->busy_count == 0u) && gmc12_vmid_fences_idle_locked(adev, slot));
        if (!is_idle) {
            uint64_t wait_fences[RDNA4_SCHED_RING_SLOTS];
            bool has_busy = (slot->busy_count > 0u);
            memcpy(wait_fences, slot->ring_fence, sizeof(wait_fences));
            rdna4_mutex_unlock(adev->gmc.lock);

            uint64_t now = rdna4_time_ns();
            if (now >= deadline) {
                RDNA4_WARN("gmc12: timeout draining VMID %u on VM destroy\n", found_v);
                /*
                 * P1-1: mirror rdna4_gmc12_flush_vm_if_active's v1.0.7 reset-forcing.
                 * This path runs on EVERY process exit via rdna4_client_close ->
                 * release_vm; without it the VMID is detached while a wedged-but-alive
                 * GPU can still DMA into the BOs client_close frees next.
                 * P1-2: a failed reset on a live GPU arms the DMA quarantine so those
                 * frees leak instead of corrupting host / user pages.
                 */
                gmc12_force_reset_pending(adev, wait_fences);
                rdna4_mutex_lock(adev->gmc.lock);
                if (adev->gmc.initialized && adev->gmc.vmid_slots[found_v].owner_vm_id == vm_id) {
                    adev->gmc.vmid_slots[found_v].owner_vm_id   = 0ULL;
                    adev->gmc.vmid_slots[found_v].owner_pd_addr = 0ULL;
                    memset(adev->gmc.vmid_slots[found_v].flushed_gen, 0,
                           sizeof(adev->gmc.vmid_slots[found_v].flushed_gen));
                    memset(adev->gmc.vmid_slots[found_v].ring_fence, 0,
                           sizeof(adev->gmc.vmid_slots[found_v].ring_fence));
                    adev->gmc.vmid_in_use_mask &= ~(1u << found_v);
                    if (!adev->device_lost) {
                        rdna4_vm_program_hw_context(adev, found_v, 0ULL, false);
                        gmc12_flush_tlb_internal(adev, found_v, 0u, adev->is_simulated, true);
                    }
                }
                rdna4_mutex_unlock(adev->gmc.lock);
                rdna4_sched_invalidate_vmid_cache(adev, found_v);
                return;
            }
            if (has_busy) {
                rdna4_udelay(50u);
            } else {
                uint64_t rem_ms = RDNA4_MIN(((deadline - now) + 999999ULL) / 1000000ULL, 50ULL);
                if (rem_ms == 0ULL) rem_ms = 1ULL;
                for (uint32_t s = 0u; s < RDNA4_SCHED_RING_SLOTS; s++) {
                    if (wait_fences[s] == 0ULL)
                        continue;
                    enum rdna4_ip_type ip;
                    uint32_t inst;
                    if (gmc12_slot_to_ring(s, &ip, &inst))
                        (void)rdna4_sched_wait_fence(adev, ip, inst, wait_fences[s], rem_ms);
                }
            }
            continue;
        }

        /* VMID is idle and unpinned: detach VM, clear HW PD, flush TLB & scheduler cache */
        slot->owner_vm_id   = 0ULL;
        slot->owner_pd_addr = 0ULL;
        memset(slot->flushed_gen, 0, sizeof(slot->flushed_gen));
        memset(slot->ring_fence, 0, sizeof(slot->ring_fence));
        adev->gmc.vmid_in_use_mask &= ~(1u << found_v);
        if (!adev->device_lost) {
            rdna4_vm_program_hw_context(adev, found_v, 0ULL, false);
            gmc12_flush_tlb_internal(adev, found_v, 0u, adev->is_simulated, true);
        }
        rdna4_mutex_unlock(adev->gmc.lock);

        rdna4_sched_invalidate_vmid_cache(adev, found_v);
        return;
    }
}
