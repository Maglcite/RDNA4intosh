/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * DCN 4.0.1 (Navi 44 / RDNA 4) display engine driver:
 *   - DMUB 4.0.1 microcontroller ring buffer setup & readiness handshake
 *   - DP 2.1a AUX channel I2C-over-AUX EDID reader & HPD connector probing
 *   - Clean headless eGPU mode with CPU-visible VRAM offscreen scanout surface
 *   - Dynamic OTG / HUBP / DPP / MPC / DIG modesetting
 *   - Tear-free double/triple-buffered VSYNC page flipping
 *   - 64x64 / 128x128 ARGB8888 hardware cursor plane
 *   - Vertical blank interrupt handling & event wakeup
 *
 * Hardware register offsets, field masks, and programming sequences derived from
 * upstream Linux amdgpu display/dc (dcn401, dcn20_hubp, dce_aux, dmub_dcn401,
 * dcn_4_1_0_{offset,sh_mask}.h), Copyright Advanced Micro Devices, Inc. (MIT).
 */

#include "rdna4_device.h"
#include "hw/dcn_4_0_1_regs.h"
#include "hw/gmc_12_0_regs.h"

#include <string.h>

namespace {

/* =========================================================================
 * Additional verified DCN 4.0.1 Cursor & OTG Field Definitions (MIT, Linux amdgpu)
 * Derived from include/asic_reg/dcn/dcn_4_1_0_{offset,sh_mask}.h
 * ========================================================================= */
static constexpr uint32_t kRegCursor0Control              = 0x0679u; /* BASE_IDX = 2 */
static constexpr uint32_t kRegCursor0SurfaceAddr          = 0x067au; /* BASE_IDX = 2 */
static constexpr uint32_t kRegCursor0SurfaceAddrHigh      = 0x067bu; /* BASE_IDX = 2 */
static constexpr uint32_t kRegCursor0Size                 = 0x067cu; /* BASE_IDX = 2 */
static constexpr uint32_t kRegCursor0Position             = 0x067du; /* BASE_IDX = 2 */
static constexpr uint32_t kRegCursor0HotSpot              = 0x067eu; /* BASE_IDX = 2 */
static constexpr uint32_t kCursorBaseIdx                  = 2u;

static constexpr uint32_t kCursorCtrlEnableMask           = 0x00000001u;
static constexpr uint32_t kCursorCtrlModeShift            = 8u;
static constexpr uint32_t kCursorCtrlPitchShift           = 16u;
static constexpr uint32_t kCursorCtrlLinesPerChunkShift   = 24u;
/* DCN cursor modes: 0=mono, 1=24bpp, 2=32bpp unpremul ARGB, 3=32bpp premul ARGB */
static constexpr uint32_t kCursorModeARGBPremul           = 3u;

/* DCN HUBP pixel format codes (SURFACE_PIXEL_FORMAT field in DCSURF_SURFACE_CONFIG) */
static constexpr uint32_t kDcnPixelFmtBGRA8888            = 8u;  /* GRPH_ARGB8888 / BGRA8888 */
static constexpr uint32_t kDcnPixelFmtRGBA1010102         = 10u; /* GRPH_ABGR2101010 */
static constexpr uint32_t kDcnPixelFmtRGBA16F             = 24u; /* GRPH_ARGB16161616F */

/* DMUB 4.0.1 window & ring geometry (64 KiB total GART allocation) */
static constexpr uint64_t kDmubRingAllocSize              = 64ULL * 1024ULL;
static constexpr uint32_t kDmubInbox1Offset               = 0x0000u;
static constexpr uint32_t kDmubInbox1Size                 = 0x4000u; /* 16 KiB */
static constexpr uint32_t kDmubOutbox1Offset              = 0x4000u;
static constexpr uint32_t kDmubOutbox1Size                = 0x4000u; /* 16 KiB */
static constexpr uint32_t kDmubOutbox0Offset              = 0x8000u;
static constexpr uint32_t kDmubOutbox0Size                = 0x4000u; /* 16 KiB */
static constexpr uint32_t kDmubScratchOffset              = 0xC000u;
static constexpr uint32_t kDmubScratchSize                = 0x4000u; /* 16 KiB */
static constexpr uint32_t kDmubCwEnableBit                = (1u << 31);
static constexpr uint32_t kDmubRegion3Inbox1Base          = 0x00100000u;
static constexpr uint32_t kDmubRegion3Outbox1Base         = 0x00104000u;
static constexpr uint32_t kDmubRegion3Outbox0Base         = 0x00108000u;
static constexpr uint32_t kDmubRegion3ScratchBase         = 0x0010C000u;

/* DP 2.1a I2C-over-AUX transaction action codes */
static constexpr uint8_t  kAuxActionI2cWrite              = 0x0u;
static constexpr uint8_t  kAuxActionI2cRead               = 0x1u;
static constexpr uint8_t  kAuxActionI2cWriteMot           = 0x4u;
static constexpr uint8_t  kAuxActionI2cReadMot            = 0x5u;
static constexpr uint8_t  kAuxReplyAck                    = 0x0u;
static constexpr uint8_t  kAuxReplyNack                   = 0x1u;
static constexpr uint8_t  kAuxReplyDefer                  = 0x2u;
static constexpr uint8_t  kAuxReplyI2cDefer               = 0x8u;
static constexpr uint32_t kDdcEdidI2cAddr                 = 0x50u;

/* OTG vertical interrupt control bits */
static constexpr uint32_t kOtgVertIntEnableBit            = (1u << 16);
static constexpr uint32_t kOtgVertIntClearBit             = (1u << 0);

/* Multi-instance DCN 4.0.1 register tables (all BASE_IDX = 2) */
static const uint32_t kHpdControlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regHPD0_DC_HPD_CONTROL,
    regHPD1_DC_HPD_CONTROL,
    regHPD2_DC_HPD_CONTROL,
    regHPD3_DC_HPD_CONTROL,
};

static const uint32_t kHpdStatusRegs[RDNA4_DCN401_MAX_DIGS] = {
    regHPD0_DC_HPD_INT_STATUS,
    regHPD1_DC_HPD_INT_STATUS,
    regHPD2_DC_HPD_INT_STATUS,
    regHPD3_DC_HPD_INT_STATUS,
};

static const uint32_t kAuxControlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_CONTROL,
    regDP_AUX1_AUX_CONTROL,
    regDP_AUX2_AUX_CONTROL,
    regDP_AUX3_AUX_CONTROL,
};

static const uint32_t kAuxSwControlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_SW_CONTROL,
    regDP_AUX1_AUX_SW_CONTROL,
    regDP_AUX2_AUX_SW_CONTROL,
    regDP_AUX3_AUX_SW_CONTROL,
};

static const uint32_t kAuxSwStatusRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_SW_STATUS,
    regDP_AUX1_AUX_SW_STATUS,
    regDP_AUX2_AUX_SW_STATUS,
    regDP_AUX3_AUX_SW_STATUS,
};

static const uint32_t kAuxSwDataRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_SW_DATA,
    regDP_AUX1_AUX_SW_DATA,
    regDP_AUX2_AUX_SW_DATA,
    regDP_AUX3_AUX_SW_DATA,
};

static const uint32_t kAuxArbControlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_ARB_CONTROL,
    0x16d0u, /* regDP_AUX1_AUX_ARB_CONTROL */
    0x16ecu, /* regDP_AUX2_AUX_ARB_CONTROL */
    0x1708u, /* regDP_AUX3_AUX_ARB_CONTROL */
};

static const uint32_t kAuxIntControlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDP_AUX0_AUX_INTERRUPT_CONTROL,
    0x16d1u, /* regDP_AUX1_AUX_INTERRUPT_CONTROL */
    0x16edu, /* regDP_AUX2_AUX_INTERRUPT_CONTROL */
    0x1709u, /* regDP_AUX3_AUX_INTERRUPT_CONTROL */
};

static const uint32_t kDigFeCntlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDIG0_DIG_FE_CNTL,
    regDIG1_DIG_FE_CNTL,
    regDIG2_DIG_FE_CNTL,
    regDIG3_DIG_FE_CNTL,
};

static const uint32_t kDigFeEnCntlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDIG0_DIG_FE_EN_CNTL,
    0x21b9u, /* regDIG1_DIG_FE_EN_CNTL */
    0x22ddu, /* regDIG2_DIG_FE_EN_CNTL */
    0x2401u, /* regDIG3_DIG_FE_EN_CNTL */
};

static const uint32_t kDigBeCntlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDIG0_DIG_BE_CNTL,
    regDIG1_DIG_BE_CNTL,
    regDIG2_DIG_BE_CNTL,
    regDIG3_DIG_BE_CNTL,
};

static const uint32_t kDigBeEnCntlRegs[RDNA4_DCN401_MAX_DIGS] = {
    regDIG0_DIG_BE_EN_CNTL,
    0x21e1u, /* regDIG1_DIG_BE_EN_CNTL */
    0x2305u, /* regDIG2_DIG_BE_EN_CNTL */
    0x2429u, /* regDIG3_DIG_BE_EN_CNTL */
};

static const uint32_t kHubpSurfCfgRegs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBP0_DCSURF_SURFACE_CONFIG,
    regHUBP1_DCSURF_SURFACE_CONFIG,
    regHUBP2_DCSURF_SURFACE_CONFIG,
    regHUBP3_DCSURF_SURFACE_CONFIG,
};

static const uint32_t kHubpreqSurfPitchRegs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBPREQ0_DCSURF_SURFACE_PITCH,
    0x06e3u, /* regHUBPREQ1_DCSURF_SURFACE_PITCH */
    0x07bfu, /* regHUBPREQ2_DCSURF_SURFACE_PITCH */
    0x089bu, /* regHUBPREQ3_DCSURF_SURFACE_PITCH */
};

static const uint32_t kHubpreqFlipCtrlRegs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBPREQ0_DCSURF_FLIP_CONTROL,
    0x06efu, /* regHUBPREQ1_DCSURF_FLIP_CONTROL */
    0x07cbu, /* regHUBPREQ2_DCSURF_FLIP_CONTROL */
    0x08a7u, /* regHUBPREQ3_DCSURF_FLIP_CONTROL */
};

static const uint32_t kHubpreqFlipCtrl2Regs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBPREQ0_DCSURF_FLIP_CONTROL2,
    0x06f0u, /* regHUBPREQ1_DCSURF_FLIP_CONTROL2 */
    0x07ccu, /* regHUBPREQ2_DCSURF_FLIP_CONTROL2 */
    0x08a8u, /* regHUBPREQ3_DCSURF_FLIP_CONTROL2 */
};

static const uint32_t kHubpreqSurfAddrLowRegs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS,
    regHUBPREQ1_DCSURF_PRIMARY_SURFACE_ADDRESS,
    regHUBPREQ2_DCSURF_PRIMARY_SURFACE_ADDRESS,
    regHUBPREQ3_DCSURF_PRIMARY_SURFACE_ADDRESS,
};

static const uint32_t kHubpreqSurfAddrHighRegs[RDNA4_DCN401_MAX_PIPES] = {
    regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH,
    regHUBPREQ1_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH,
    regHUBPREQ2_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH,
    regHUBPREQ3_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH,
};

/* Per-device auxiliary DCN 4.0.1 state (kept out of locked rdna4_device.h) */
struct dcn401_aux_state {
    struct rdna4_device     *owner;
    struct rdna4_dma_buf     dmub_ring_buf;
    bool                     dmub_ring_mapped;
    struct rdna4_vram_region scanout_region;
    bool                     scanout_allocated;
    uint32_t                 active_connector;
    bool                     cursor_enabled;
    int32_t                  cursor_x;
    int32_t                  cursor_y;
    uint32_t                 cursor_w;
    uint32_t                 cursor_h;
};

static constexpr uint32_t kMaxDcnDevices = 4u;
static dcn401_aux_state g_dcn_aux[kMaxDcnDevices];

static dcn401_aux_state *dcn401_get_aux(struct rdna4_device *adev, bool create) {
    for (uint32_t i = 0u; i < kMaxDcnDevices; i++) {
        if (g_dcn_aux[i].owner == adev)
            return &g_dcn_aux[i];
    }
    if (!create)
        return nullptr;
    for (uint32_t i = 0u; i < kMaxDcnDevices; i++) {
        if (g_dcn_aux[i].owner == nullptr) {
            memset(&g_dcn_aux[i], 0, sizeof(g_dcn_aux[i]));
            g_dcn_aux[i].owner = adev;
            return &g_dcn_aux[i];
        }
    }
    return nullptr;
}

static void dcn401_release_aux(struct rdna4_device *adev) {
    for (uint32_t i = 0u; i < kMaxDcnDevices; i++) {
        if (g_dcn_aux[i].owner == adev) {
            memset(&g_dcn_aux[i], 0, sizeof(g_dcn_aux[i]));
            return;
        }
    }
}

static inline uint32_t dcn_rreg(struct rdna4_device *adev, uint32_t base_idx, uint32_t reg) {
    return rdna4_rreg32(adev, rdna4_reg_addr(adev, RDNA4_DCE_HWIP, 0u, base_idx, reg));
}

static inline void dcn_wreg(struct rdna4_device *adev, uint32_t base_idx, uint32_t reg, uint32_t val) {
    rdna4_wreg32(adev, rdna4_reg_addr(adev, RDNA4_DCE_HWIP, 0u, base_idx, reg), val);
}

static uint32_t format_to_dcn_pixel_fmt(uint32_t uapi_fmt, uint32_t *out_bpp) {
    switch (uapi_fmt) {
    case 1u:
        if (out_bpp) *out_bpp = 4u;
        return kDcnPixelFmtRGBA1010102;
    case 2u:
        if (out_bpp) *out_bpp = 8u;
        return kDcnPixelFmtRGBA16F;
    case 0u:
    default:
        if (out_bpp) *out_bpp = 4u;
        return kDcnPixelFmtBGRA8888;
    }
}

static uint32_t align_scanout_stride(uint32_t width, uint32_t bpp) {
    /* DCN linear scanout pitch must be aligned to 64 pixels (256B for 32bpp) */
    uint32_t pitch_px = (uint32_t)RDNA4_ALIGN_UP(width, 64u);
    return pitch_px * bpp;
}

/* =========================================================================
 * DMUB 4.0.1 Microcontroller Ring & Readiness Setup
 * ========================================================================= */
static bool dcn401_has_mmio(const struct rdna4_device *adev) {
    return adev != nullptr &&
           !adev->device_lost &&
           adev->reg_offset[RDNA4_DCE_HWIP][0][2] != 0u;
}

static int dcn401_dmub_init(struct rdna4_device *adev, dcn401_aux_state *aux) {
    adev->display.dmub_ready = false;

    if (!dcn401_has_mmio(adev) || adev->cfg.force_headless || adev->display.headless)
        return RDNA4_OK;

    /* Probe DMCUB_CNTL before touching any DCN registers; bail cleanly if unmapped/gated */
    uint32_t cntl = RREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_CNTL);
    if (cntl == 0xFFFFFFFFu || adev->device_lost) {
        RDNA4_WARN("DCN401: DMCUB MMIO unreachable (DMCUB_CNTL=0x%08x); skipping DMUB init\n",
                   cntl);
        return RDNA4_OK;
    }

    /*
     * On real Navi 44 silicon, unhalting DMCUB without full DMUB firmware CW0..CW2/CW7 +
     * REGION4/REGION5 backing (dmub_dcn401.c) causes DMCUB to fetch raw unmapped addresses
     * (0x05000000 / 0x06000000..0x0601a000) through MMHUB VMID0, triggering thousands of
     * DCEDMC VM faults at boot. Only adopt an already-running GOP/IFWI DMUB on live HW,
     * and never write partial CW3..CW6 or set DMCUB_ENABLE=1 from 0 on real silicon.
     */
    if (!adev->is_simulated) {
        if ((cntl & DMCUB_CNTL__DMCUB_ENABLE_MASK) != 0u) {
            uint32_t scratch0 = RREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_SCRATCH0);
            if (scratch0 != 0u && scratch0 != 0xFFFFFFFFu) {
                adev->display.dmub_ready = true;
                adev->hw_info.dmub_fw_version = adev->fw[RDNA4_FW_DCN_DMUB].valid
                                                    ? adev->fw[RDNA4_FW_DCN_DMUB].ucode_version
                                                    : scratch0;
                RDNA4_INFO("DCN401: adopted pre-boot DMUB (SCRATCH0=0x%08x)\n", scratch0);
                return RDNA4_OK;
            }
        }
        RDNA4_INFO("DCN401: DMUB kept idle (direct MMIO display path, 0 VMID0 faults)\n");
        return RDNA4_OK;
    }

    /* Simulator path: allocate & map 64 KiB uncached GART memory for DMUB ring validation */
    int rc = rdna4_dma_alloc(&aux->dmub_ring_buf, kDmubRingAllocSize, RDNA4_PAGE_SIZE,
                             RDNA4_DMA_UNCACHED | RDNA4_DMA_ZERO);
    if (rc != RDNA4_OK) {
        RDNA4_WARN("DCN401: failed to allocate DMUB ring DMA buffer (%d)\n", rc);
        return rc;
    }

    if (adev->gmc.initialized) {
        const uint64_t pte_uc = AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED |
                                AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE |
                                AMDGPU_PTE_MTYPE_UC | AMDGPU_PTE_IS_PTE;
        if (rdna4_gmc12_gart_map(adev, &aux->dmub_ring_buf, pte_uc) == RDNA4_OK) {
            aux->dmub_ring_mapped = true;
        }
    }

    uint64_t ring_base_addr = aux->dmub_ring_buf.gpu_addr
                                  ? aux->dmub_ring_buf.gpu_addr
                                  : aux->dmub_ring_buf.dma_addr;

    /* Program DMUB Region 3 cache windows (CW3=inbox1, CW4=outbox1, CW5=scratch, CW6=outbox0) */
    uint64_t cw3_off = ring_base_addr + kDmubInbox1Offset;
    uint64_t cw4_off = ring_base_addr + kDmubOutbox1Offset;
    uint64_t cw5_off = ring_base_addr + kDmubScratchOffset;
    uint64_t cw6_off = ring_base_addr + kDmubOutbox0Offset;

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW3_OFFSET,
                 (uint32_t)(cw3_off & 0xFFFFFFFFu));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW3_OFFSET_HIGH,
                 (uint32_t)(cw3_off >> 32));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW3_BASE_ADDRESS,
                 kDmubRegion3Inbox1Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW3_TOP_ADDRESS,
                 (kDmubRegion3Inbox1Base + kDmubInbox1Size - 1u) | kDmubCwEnableBit);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW4_OFFSET,
                 (uint32_t)(cw4_off & 0xFFFFFFFFu));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW4_OFFSET_HIGH,
                 (uint32_t)(cw4_off >> 32));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW4_BASE_ADDRESS,
                 kDmubRegion3Outbox1Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW4_TOP_ADDRESS,
                 (kDmubRegion3Outbox1Base + kDmubOutbox1Size - 1u) | kDmubCwEnableBit);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW5_OFFSET,
                 (uint32_t)(cw5_off & 0xFFFFFFFFu));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW5_OFFSET_HIGH,
                 (uint32_t)(cw5_off >> 32));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW5_BASE_ADDRESS,
                 kDmubRegion3ScratchBase);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW5_TOP_ADDRESS,
                 (kDmubRegion3ScratchBase + kDmubScratchSize - 1u) | kDmubCwEnableBit);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW6_OFFSET,
                 (uint32_t)(cw6_off & 0xFFFFFFFFu));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW6_OFFSET_HIGH,
                 (uint32_t)(cw6_off >> 32));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW6_BASE_ADDRESS,
                 kDmubRegion3Outbox0Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_REGION3_CW6_TOP_ADDRESS,
                 (kDmubRegion3Outbox0Base + kDmubOutbox0Size - 1u) | kDmubCwEnableBit);

    /* Configure Inbox1, Outbox1, and Outbox0 ring registers */
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_INBOX1_BASE_ADDRESS, kDmubRegion3Inbox1Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_INBOX1_SIZE, kDmubInbox1Size);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_INBOX1_RPTR, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_INBOX1_WPTR, 0u);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX1_BASE_ADDRESS, kDmubRegion3Outbox1Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX1_SIZE, kDmubOutbox1Size);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX1_RPTR, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX1_WPTR, 0u);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX0_BASE_ADDRESS, kDmubRegion3Outbox0Base);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX0_SIZE, kDmubOutbox0Size);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX0_RPTR, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_OUTBOX0_WPTR, 0u);

    /* Release DMCUB reset only if DMUB firmware was loaded by PSP (or in simulator) */
    const bool dmub_fw_loaded =
        adev->is_simulated ||
        (adev->fw[RDNA4_FW_DCN_DMUB].valid &&
         (adev->psp.loaded_fw_mask & (1u << (uint32_t)RDNA4_FW_DCN_DMUB)) != 0u);
    if (dmub_fw_loaded && !(cntl & DMCUB_CNTL__DMCUB_ENABLE_MASK)) {
        cntl = RDNA4_REG_SET_FIELD(cntl, DMCUB_CNTL, DMCUB_ENABLE, 1u);
        cntl = RDNA4_REG_SET_FIELD(cntl, DMCUB_CNTL, DMCUB_TRACEPORT_EN, 1u);
        WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_CNTL, cntl);
        WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_CNTL2, 0u);
    }

    if (!dmub_fw_loaded && !(cntl & DMCUB_CNTL__DMCUB_ENABLE_MASK)) {
        RDNA4_INFO("DCN401: DMUB firmware not active; continuing cleanly without DMUB offload\n");
        return RDNA4_OK;
    }

    /* Poll DMCUB_SCRATCH0 for firmware boot ready status (bounded <= 50 ms on real HW) */
    const uint32_t max_polls = adev->is_simulated ? 20u : 500u;
    const uint32_t poll_us   = adev->is_simulated ? 10u : 100u;
    for (uint32_t i = 0u; i < max_polls; i++) {
        if (adev->device_lost)
            return RDNA4_OK;
        uint32_t scratch0 = RREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDMCUB_SCRATCH0);
        if (scratch0 == 0xFFFFFFFFu)
            break;
        if (scratch0 != 0u) {
            adev->display.dmub_ready = true;
            adev->hw_info.dmub_fw_version = adev->fw[RDNA4_FW_DCN_DMUB].valid
                                                ? adev->fw[RDNA4_FW_DCN_DMUB].ucode_version
                                                : scratch0;
            RDNA4_INFO("DCN401: DMUB ready (SCRATCH0=0x%08x)\n", scratch0);
            return RDNA4_OK;
        }
        rdna4_udelay(poll_us);
    }

    RDNA4_WARN("DCN401: DMUB did not signal SCRATCH0 ready (continuing without DMUB offload)\n");
    return RDNA4_OK;
}

/* =========================================================================
 * HPD Sense & DP 2.1a AUX Channel I2C-over-AUX Transaction Helper
 * ========================================================================= */
static bool dcn401_hpd_sense(struct rdna4_device *adev, uint32_t ch) {
    if (ch >= RDNA4_DCN401_MAX_DIGS || !dcn401_has_mmio(adev))
        return false;

    uint32_t ctrl = dcn_rreg(adev, 2u, kHpdControlRegs[ch]);
    if (ctrl == 0xFFFFFFFFu)
        return false;

    if (!(ctrl & HPD0_DC_HPD_CONTROL__DC_HPD_EN_MASK)) {
        ctrl = RDNA4_REG_SET_FIELD(ctrl, HPD0_DC_HPD_CONTROL, DC_HPD_EN, 1u);
        dcn_wreg(adev, 2u, kHpdControlRegs[ch], ctrl);
        rdna4_udelay(50u);
    }

    uint32_t status = dcn_rreg(adev, 2u, kHpdStatusRegs[ch]);
    if (status == 0xFFFFFFFFu)
        return false;

    return (status & (HPD0_DC_HPD_INT_STATUS__DC_HPD_SENSE_MASK |
                      HPD0_DC_HPD_INT_STATUS__DC_HPD_SENSE_DELAYED_MASK)) != 0u;
}

static int dcn401_aux_transfer(struct rdna4_device *adev, uint32_t ch,
                               uint8_t action, uint32_t address,
                               uint8_t *buf, uint32_t len, uint8_t *out_reply) {
    if (ch >= RDNA4_DCN401_MAX_DIGS || len > 16u)
        return RDNA4_ERR_INVAL;

    const bool is_write = (action == kAuxActionI2cWrite || action == kAuxActionI2cWriteMot);

    /* Enable AUX channel */
    uint32_t aux_ctrl = dcn_rreg(adev, 2u, kAuxControlRegs[ch]);
    if (aux_ctrl == 0xFFFFFFFFu)
        return RDNA4_ERR_IO;
    aux_ctrl = RDNA4_REG_SET_FIELD(aux_ctrl, DP_AUX0_AUX_CONTROL, AUX_EN, 1u);
    dcn_wreg(adev, 2u, kAuxControlRegs[ch], aux_ctrl);

    /* Acquire software arbitration and clear stale DONE status on active AUX channel */
    uint32_t arb = dcn_rreg(adev, 2u, kAuxArbControlRegs[ch]);
    arb = RDNA4_REG_SET_FIELD(arb, DP_AUX0_AUX_ARB_CONTROL, AUX_SW_USE_AUX_REG_REQ, 1u);
    dcn_wreg(adev, 2u, kAuxArbControlRegs[ch], arb);

    uint32_t irq = dcn_rreg(adev, 2u, kAuxIntControlRegs[ch]);
    irq = RDNA4_REG_SET_FIELD(irq, DP_AUX0_AUX_INTERRUPT_CONTROL, AUX_SW_DONE_ACK, 1u);
    dcn_wreg(adev, 2u, kAuxIntControlRegs[ch], irq);

    /* Program transaction byte count: 3 header bytes (+1 len byte if len>0) (+payload if write) */
    uint32_t wr_bytes = (len > 0u ? 4u : 3u) + (is_write ? len : 0u);
    uint32_t sw_ctrl = 0u;
    sw_ctrl = RDNA4_REG_SET_FIELD(sw_ctrl, DP_AUX0_AUX_SW_CONTROL, AUX_SW_WR_BYTES, wr_bytes);
    dcn_wreg(adev, 2u, kAuxSwControlRegs[ch], sw_ctrl);

    /* Load DP AUX header + optional length + optional write payload into AUX_SW_DATA FIFO */
    uint8_t hdr0 = (uint8_t)(((action & 0x0Fu) << 4) | ((address >> 16) & 0x0Fu));
    uint8_t hdr1 = (uint8_t)((address >> 8) & 0xFFu);
    uint8_t hdr2 = (uint8_t)(address & 0xFFu);

    uint32_t data_reg = 0u;
    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_INDEX, 0u);
    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA_RW, 0u);
    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_AUTOINCREMENT_DISABLE, 1u);
    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, hdr0);
    dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], data_reg);

    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_AUTOINCREMENT_DISABLE, 0u);
    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, hdr1);
    dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], data_reg);

    data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, hdr2);
    dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], data_reg);

    if (len > 0u) {
        data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, len - 1u);
        dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], data_reg);
    }

    if (is_write && buf) {
        for (uint32_t i = 0u; i < len; i++) {
            data_reg = RDNA4_REG_SET_FIELD(data_reg, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, buf[i]);
            dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], data_reg);
        }
    }

    /* Fire AUX transaction */
    sw_ctrl = RDNA4_REG_SET_FIELD(sw_ctrl, DP_AUX0_AUX_SW_CONTROL, AUX_SW_GO, 1u);
    dcn_wreg(adev, 2u, kAuxSwControlRegs[ch], sw_ctrl);

    /* Wait for AUX_SW_DONE */
    uint32_t status = 0u;
    bool done = false;
    const uint32_t max_polls = adev->is_simulated ? 16u : 500u;
    for (uint32_t i = 0u; i < max_polls; i++) {
        status = dcn_rreg(adev, 2u, kAuxSwStatusRegs[ch]);
        if (status == 0xFFFFFFFFu)
            break;
        if (status & DP_AUX0_AUX_SW_STATUS__AUX_SW_DONE_MASK) {
            done = true;
            break;
        }
        rdna4_udelay(10u);
    }

    int ret = RDNA4_ERR_TIMEOUT;
    if (done) {
        uint32_t err_mask = DP_AUX0_AUX_SW_STATUS__AUX_SW_RX_TIMEOUT_MASK |
                            DP_AUX0_AUX_SW_STATUS__AUX_SW_HPD_DISCON_MASK |
                            DP_AUX0_AUX_SW_STATUS__AUX_SW_RX_OVERFLOW_MASK |
                            DP_AUX0_AUX_SW_STATUS__AUX_SW_RX_INVALID_STOP_MASK;
        uint32_t reply_bytes = RDNA4_REG_GET_FIELD(status, DP_AUX0_AUX_SW_STATUS,
                                                   AUX_SW_REPLY_BYTE_COUNT);
        if ((status & err_mask) || reply_bytes == 0u) {
            ret = RDNA4_ERR_IO;
        } else {
            /* Read reply status byte at FIFO index 0 */
            uint32_t rd = 0u;
            rd = RDNA4_REG_SET_FIELD(rd, DP_AUX0_AUX_SW_DATA, AUX_SW_INDEX, 0u);
            rd = RDNA4_REG_SET_FIELD(rd, DP_AUX0_AUX_SW_DATA, AUX_SW_AUTOINCREMENT_DISABLE, 1u);
            rd = RDNA4_REG_SET_FIELD(rd, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA_RW, 1u);
            dcn_wreg(adev, 2u, kAuxSwDataRegs[ch], rd);

            uint32_t raw_reply = dcn_rreg(adev, 2u, kAuxSwDataRegs[ch]);
            uint8_t reply_cmd = (uint8_t)(RDNA4_REG_GET_FIELD(raw_reply, DP_AUX0_AUX_SW_DATA,
                                                              AUX_SW_DATA) >> 4);
            if (out_reply)
                *out_reply = reply_cmd;

            if (reply_cmd == kAuxReplyAck) {
                uint32_t payload_avail = (reply_bytes > 1u) ? (reply_bytes - 1u) : 0u;
                uint32_t to_read = RDNA4_MIN(len, payload_avail);
                if (!is_write && buf && to_read > 0u) {
                    /*
                     * Per AMD dce_aux.c: reads auto-increment the RX FIFO pointer
                     * after the initial INDEX=0, AUTOINCREMENT_DISABLE=1, RW=1 write.
                     * Do NOT rewrite AUX_SW_DATA here (would reset/corrupt RX FIFO index).
                     */
                    for (uint32_t i = 0u; i < to_read; i++) {
                        uint32_t bval = dcn_rreg(adev, 2u, kAuxSwDataRegs[ch]);
                        buf[i] = (uint8_t)RDNA4_REG_GET_FIELD(bval, DP_AUX0_AUX_SW_DATA,
                                                              AUX_SW_DATA);
                    }
                }
                ret = (int)to_read;
            } else {
                ret = RDNA4_ERR_BUSY;
            }
        }
    }

    arb = dcn_rreg(adev, 2u, kAuxArbControlRegs[ch]);
    arb = RDNA4_REG_SET_FIELD(arb, DP_AUX0_AUX_ARB_CONTROL, AUX_SW_DONE_USING_AUX_REG, 1u);
    dcn_wreg(adev, 2u, kAuxArbControlRegs[ch], arb);

    return ret;
}

static int dcn401_aux_i2c_retry(struct rdna4_device *adev, uint32_t ch,
                                uint8_t action, uint32_t addr,
                                uint8_t *buf, uint32_t len) {
    for (uint32_t attempt = 0u; attempt < 7u; attempt++) {
        uint8_t reply = kAuxReplyNack;
        int rc = dcn401_aux_transfer(adev, ch, action, addr, buf, len, &reply);
        if (rc >= 0)
            return rc;
        if (reply == kAuxReplyDefer || reply == kAuxReplyI2cDefer) {
            rdna4_udelay(400u);
            continue;
        }
        return rc;
    }
    return RDNA4_ERR_TIMEOUT;
}

static void dcn401_aux_i2c_stop(struct rdna4_device *adev, uint32_t ch) {
    /* Issue 0-length I2C-over-AUX read with MOT=0 to emit I2C STOP */
    (void)dcn401_aux_i2c_retry(adev, ch, kAuxActionI2cRead, kDdcEdidI2cAddr, nullptr, 0u);
}

static bool dcn401_read_edid_block_aux(struct rdna4_device *adev, uint32_t ch,
                                       uint8_t ddc_offset, uint8_t *dst) {
    uint8_t off = ddc_offset;
    if (dcn401_aux_i2c_retry(adev, ch, kAuxActionI2cWriteMot, kDdcEdidI2cAddr,
                             &off, 1u) < 0) {
        dcn401_aux_i2c_stop(adev, ch);
        return false;
    }

    uint32_t pos = 0u;
    uint32_t iters = 0u;
    while (pos < 128u && iters < 128u) {
        iters++;
        uint32_t chunk = RDNA4_MIN(16u, 128u - pos);
        int n = dcn401_aux_i2c_retry(adev, ch, kAuxActionI2cReadMot, kDdcEdidI2cAddr,
                                     dst + pos, chunk);
        if (n <= 0) {
            dcn401_aux_i2c_stop(adev, ch);
            return false;
        }
        if ((uint32_t)n > chunk)
            n = (int)chunk;
        pos += (uint32_t)n;
    }

    dcn401_aux_i2c_stop(adev, ch);
    return (pos == 128u);
}

static uint32_t dcn401_read_edid_aux(struct rdna4_device *adev, uint32_t ch,
                                     uint8_t *out_edid, uint32_t max_len) {
    if (!out_edid || max_len < 128u)
        return 0u;

    /* Read base 128-byte EDID block (handling legal short I2C-over-AUX reads) */
    if (!dcn401_read_edid_block_aux(adev, ch, 0x00u, out_edid))
        return 0u;

    /* Verify EDID base block header before attempting extension read */
    static const uint8_t kEdidHdr[8] = { 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u };
    if (memcmp(out_edid, kEdidHdr, sizeof(kEdidHdr)) != 0)
        return 0u;

    uint32_t total = 128u;

    /* Read first CEA-861 extension block if advertised and buffer fits */
    if (out_edid[126] >= 1u && max_len >= 256u) {
        if (dcn401_read_edid_block_aux(adev, ch, 128u, out_edid + 128u))
            total = 256u;
    }

    return total;
}

/* =========================================================================
 * CPU-Visible VRAM Offscreen / Scanout Surface Allocation
 * ========================================================================= */
static int dcn401_alloc_scanout(struct rdna4_device *adev, dcn401_aux_state *aux,
                                uint32_t width, uint32_t height, uint32_t uapi_fmt) {
    if (width == 0u || height == 0u || width > 16384u || height > 16384u)
        return RDNA4_ERR_INVAL;
    uint32_t bpp = 4u;
    (void)format_to_dcn_pixel_fmt(uapi_fmt, &bpp);
    uint32_t stride = align_scanout_stride(width, bpp);
    uint64_t needed = RDNA4_ALIGN_UP((uint64_t)stride * (uint64_t)height, RDNA4_HUGE_64K);

    if (aux->scanout_allocated && adev->display.scanout_size >= needed) {
        adev->display.scanout_stride = stride;
        adev->display.scanout_format = uapi_fmt;
        return RDNA4_OK;
    }

    if (adev->vram_alloc != nullptr) {
        struct rdna4_vram_region reg;
        memset(&reg, 0, sizeof(reg));
        int rc = rdna4_vram_alloc(adev, needed, RDNA4_HUGE_64K, true, &reg);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("DCN401: failed to allocate %llu-byte visible VRAM scanout (%d)\n",
                      (unsigned long long)needed, rc);
            return rc;
        }
        if (aux->scanout_allocated) {
            rdna4_vram_free(adev, &aux->scanout_region);
        }
        aux->scanout_region    = reg;
        aux->scanout_allocated = true;
        adev->display.scanout_vram_offset = reg.offset;
        adev->display.scanout_size        = reg.size;
    } else {
        /* Standalone bringup/sim without VRAM allocator */
        adev->display.scanout_vram_offset = 0ULL;
        adev->display.scanout_size        = needed;
    }

    adev->display.scanout_stride = stride;
    adev->display.scanout_format = uapi_fmt;

    /* Clear scanout surface to opaque black if CPU BAR0 aperture pointer is available */
    if (adev->bus.vram_cpu_ptr != nullptr) {
        void *ptr = adev->bus.vram_cpu_ptr(adev->bus.ctx,
                                           adev->display.scanout_vram_offset,
                                           needed);
        if (ptr != nullptr) {
            memset(ptr, 0, (size_t)needed);
        }
    }

    return RDNA4_OK;
}

} /* anonymous namespace */

extern "C" int rdna4_dcn401_init(struct rdna4_device *adev) {
    if (!adev)
        return RDNA4_ERR_INVAL;

    memset(&adev->display, 0, sizeof(adev->display));

    dcn401_aux_state *aux = dcn401_get_aux(adev, true);
    if (!aux)
        return RDNA4_ERR_NOMEM;

    adev->display.vblank_event = rdna4_event_create();

    /* Step 1: Probe HPD connectors & read monitor EDID first (pure MMIO, no DMUB needed) */
    bool found_display = false;
    if (!adev->cfg.force_headless && dcn401_has_mmio(adev)) {
        for (uint32_t ch = 0u; ch < RDNA4_DCN401_MAX_DIGS; ch++) {
            if (!dcn401_hpd_sense(adev, ch))
                continue;

            aux->active_connector = ch;
            uint32_t edid_len = dcn401_read_edid_aux(adev, ch, adev->display.edid,
                                                     sizeof(adev->display.edid));
            if (edid_len >= 128u) {
                adev->display.edid_len = edid_len;
                int parse_rc = rdna4_edid_parse(adev->display.edid, edid_len,
                                                adev->display.modes, RDNA4_MAX_DISPLAY_MODES,
                                                &adev->display.num_modes);
                if (parse_rc == RDNA4_OK && adev->display.num_modes > 0u) {
                    found_display = true;
                    RDNA4_INFO("DCN401: connector %u active (%u bytes EDID, %u modes, preferred %ux%u@%uHz)\n",
                               ch, edid_len, adev->display.num_modes,
                               adev->display.modes[0].width,
                               adev->display.modes[0].height,
                               adev->display.modes[0].refresh_hz);
                    break;
                }
            }

            /* HPD sense high without valid EDID: still treat connector as attached with CVT fallback */
            (void)rdna4_edid_parse(nullptr, 0u, adev->display.modes, RDNA4_MAX_DISPLAY_MODES,
                                   &adev->display.num_modes);
            found_display = true;
            RDNA4_INFO("DCN401: connector %u HPD high (no EDID; using CVT fallback %ux%u@%uHz)\n",
                       ch, adev->display.modes[0].width,
                       adev->display.modes[0].height,
                       adev->display.modes[0].refresh_hz);
            break;
        }
    }

    if (!found_display) {
        adev->display.headless = true;
        (void)rdna4_edid_parse(nullptr, 0u, adev->display.modes, RDNA4_MAX_DISPLAY_MODES,
                               &adev->display.num_modes);
        RDNA4_INFO("DCN401: entering clean headless eGPU mode (%ux%u BGRA8 offscreen scanout)\n",
                   adev->display.modes[0].width, adev->display.modes[0].height);
    }

    /* Step 2: Check DMUB readiness ONLY when a display is attached (never touch DMUB headless) */
    if (!adev->display.headless) {
        (void)dcn401_dmub_init(adev, aux);
    }

    /* Step 3: Allocate CPU-visible VRAM scanout surface (both live & headless eGPU!) */
    uint32_t init_w = (adev->display.num_modes > 0u) ? adev->display.modes[0].width : 1920u;
    uint32_t init_h = (adev->display.num_modes > 0u) ? adev->display.modes[0].height : 1080u;
    int rc = dcn401_alloc_scanout(adev, aux, init_w, init_h, 0u /* BGRA8888 */);
    if (rc != RDNA4_OK) {
        rdna4_dcn401_fini(adev);
        return rc;
    }

    adev->display.active_mode_idx = 0u;
    adev->display.active          = true;
    adev->hw_info.has_display     = adev->display.headless ? 0u : 1u;

    /* Step 4: If live monitor connected, program initial OTG/HUBP/DPP/MPC/DIG mode */
    if (!adev->display.headless) {
        rc = rdna4_dcn401_modeset(adev, 0u);
        if (rc != RDNA4_OK) {
            RDNA4_WARN("DCN401: initial modeset failed (%d), falling back to headless mode\n", rc);
            adev->display.headless    = true;
            adev->hw_info.has_display = 0u;
        }
    }

    return RDNA4_OK;
}

extern "C" void rdna4_dcn401_quiesce(struct rdna4_device *adev) {
    if (!adev)
        return;

    if (adev->display.active && !adev->display.headless && dcn401_has_mmio(adev)) {
        /* Disable hardware cursor & OTG0 vertical interrupt cleanly */
        dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Control, 0u);
        WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_VERTICAL_INTERRUPT0_CONTROL,
                     kOtgVertIntClearBit);
    }
}

extern "C" void rdna4_dcn401_fini(struct rdna4_device *adev) {
    if (!adev)
        return;

    dcn401_aux_state *aux = dcn401_get_aux(adev, false);

    /* P0-3: cursor + OTG vblank MMIO first (reaches HW while device_lost is false) */
    rdna4_dcn401_quiesce(adev);

    if (aux) {
        if (aux->scanout_allocated && adev->vram_alloc != nullptr) {
            rdna4_vram_free(adev, &aux->scanout_region);
            aux->scanout_allocated = false;
        }
        if (aux->dmub_ring_mapped) {
            rdna4_gmc12_gart_unmap(adev, &aux->dmub_ring_buf);
            aux->dmub_ring_mapped = false;
        }
        if (aux->dmub_ring_buf.size > 0u) {
            rdna4_dma_free_guarded(adev, &aux->dmub_ring_buf);
        }
        dcn401_release_aux(adev);
    }

    if (adev->display.vblank_event) {
        rdna4_event_signal_all(adev->display.vblank_event);
        rdna4_event_destroy(adev->display.vblank_event);
        adev->display.vblank_event = nullptr;
    }

    adev->display.active     = false;
    adev->display.dmub_ready = false;
    adev->hw_info.has_display = 0u;
}

extern "C" int rdna4_dcn401_modeset(struct rdna4_device *adev, uint32_t mode_idx) {
    if (!adev || !adev->display.active || mode_idx >= adev->display.num_modes)
        return RDNA4_ERR_INVAL;

    dcn401_aux_state *aux = dcn401_get_aux(adev, false);
    if (!aux)
        return RDNA4_ERR_NODEV;

    const struct rdna4_display_mode *m = &adev->display.modes[mode_idx];
    if (m->width == 0u || m->height == 0u || m->h_total <= m->width || m->v_total <= m->height)
        return RDNA4_ERR_INVAL;

    int rc = dcn401_alloc_scanout(adev, aux, m->width, m->height, adev->display.scanout_format);
    if (rc != RDNA4_OK)
        return rc;

    adev->display.active_mode_idx = mode_idx;

    if (adev->display.headless) {
        RDNA4_INFO("DCN401: headless modeset -> %ux%u@%uHz (stride=%u)\n",
                   m->width, m->height, m->refresh_hz, adev->display.scanout_stride);
        return RDNA4_OK;
    }

    if (!dcn401_has_mmio(adev))
        return RDNA4_ERR_NODEV;

    /* 1. Lock OTG0 master update for glitch-free atomic reprogramming */
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_MASTER_UPDATE_LOCK,
                 OTG0_OTG_MASTER_UPDATE_LOCK__OTG_MASTER_UPDATE_LOCK_MASK);

    /* 2. Disable OTG0 briefly during timing reconfiguration */
    uint32_t otg_ctrl = RREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_CONTROL);
    if (otg_ctrl != 0xFFFFFFFFu && (otg_ctrl & OTG0_OTG_CONTROL__OTG_MASTER_EN_MASK)) {
        otg_ctrl = RDNA4_REG_SET_FIELD(otg_ctrl, OTG0_OTG_CONTROL, OTG_MASTER_EN, 0u);
        WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_CONTROL, otg_ctrl);

        const uint32_t wait_iters = adev->is_simulated ? 8u : 2000u;
        for (uint32_t i = 0u; i < wait_iters; i++) {
            uint32_t cur = RREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_CONTROL);
            if (!(cur & OTG0_OTG_CONTROL__OTG_CURRENT_MASTER_EN_STATE_MASK))
                break;
            rdna4_udelay(10u);
        }
    }

    /* 3. Program OTG0 horizontal & vertical timings */
    uint32_t h_total_val = (m->h_total - 1u) & OTG0_OTG_H_TOTAL__OTG_H_TOTAL_MASK;
    uint32_t v_total_val = (m->v_total - 1u) & OTG0_OTG_V_TOTAL__OTG_V_TOTAL_MASK;
    uint32_t h_blank_val = (m->h_blank_start & 0x7FFFu) | ((m->h_blank_end & 0x7FFFu) << 16);
    uint32_t h_sync_val  = (m->h_sync_start  & 0x7FFFu) | ((m->h_sync_end  & 0x7FFFu) << 16);
    uint32_t v_blank_val = (m->v_blank_start & 0x7FFFu) | ((m->v_blank_end & 0x7FFFu) << 16);
    uint32_t v_sync_val  = (m->v_sync_start  & 0x7FFFu) | ((m->v_sync_end  & 0x7FFFu) << 16);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_H_TOTAL, h_total_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_H_BLANK_START_END, h_blank_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_H_SYNC_A, h_sync_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_H_SYNC_A_CNTL, m->h_sync_pos ? 0u : 1u);

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_TOTAL, v_total_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_TOTAL_MIN, v_total_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_TOTAL_MAX, v_total_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_TOTAL_CONTROL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_BLANK_START_END, v_blank_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_SYNC_A, v_sync_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_V_SYNC_A_CNTL, m->v_sync_pos ? 0u : 1u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_DOUBLE_BUFFER_CONTROL, 1u);

    /* Arm VBLANK vertical interrupt 0 at start of vertical blank */
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_VERTICAL_INTERRUPT0_POSITION,
                 m->v_blank_start & 0x7FFFu);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_VERTICAL_INTERRUPT0_CONTROL,
                 kOtgVertIntEnableBit | kOtgVertIntClearBit);

    /* 4. Program HUBP0 / HUBPREQ0 linear scanout surface */
    uint32_t bpp = 4u;
    uint32_t dcn_fmt = format_to_dcn_pixel_fmt(adev->display.scanout_format, &bpp);
    uint32_t pitch_px = adev->display.scanout_stride / bpp;
    uint32_t dim_val  = (m->width & 0x3FFFu) | ((m->height & 0x3FFFu) << 16);
    uint64_t mc_addr  = adev->gmc.vram_start + adev->display.scanout_vram_offset;

    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_HUBP_CLK_CNTL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCHUBP_CNTL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCSURF_TILING_CONFIG, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCSURF_ADDR_CONFIG, 0u);

    uint32_t surf_cfg = 0u;
    surf_cfg = RDNA4_REG_SET_FIELD(surf_cfg, HUBP0_DCSURF_SURFACE_CONFIG,
                                   SURFACE_PIXEL_FORMAT, dcn_fmt);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCSURF_SURFACE_CONFIG, surf_cfg);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCSURF_PRI_VIEWPORT_START, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBP0_DCSURF_PRI_VIEWPORT_DIMENSION, dim_val);

    uint32_t pitch_reg = 0u;
    pitch_reg = RDNA4_REG_SET_FIELD(pitch_reg, HUBPREQ0_DCSURF_SURFACE_PITCH,
                                    PITCH, (pitch_px > 0u ? pitch_px - 1u : 0u));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_DCSURF_SURFACE_PITCH, pitch_reg);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_DCSURF_SURFACE_CONTROL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_DCSURF_FLIP_CONTROL2,
                 HUBPREQ0_DCSURF_FLIP_CONTROL2__SURFACE_TRIPLE_BUFFER_ENABLE_MASK);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH,
                 (uint32_t)(mc_addr >> 32));
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS,
                 (uint32_t)(mc_addr & 0xFFFFFFFFu));

    /* 5. Program DPP0 / DSCL0 / CM0 (1:1 bypass) */
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDSCL0_SCL_MODE, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDSCL0_RECOUT_START, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDSCL0_RECOUT_SIZE, dim_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regDSCL0_MPC_SIZE, dim_val);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regCM0_CM_CONTROL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regCM0_CM_POST_CSC_CONTROL, 0u);

    /* 6. Program MPC0 / MPCC0 (pipe 0 -> OPP 0, top layer enabled over black background) */
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_TOP_SEL, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_BOT_SEL, 0xFu);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_OPP_ID, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_BG_R_CR, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_BG_G_Y, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_BG_B_CB, 0u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regMPCC0_MPCC_CONTROL, 3u /* MPCC_MODE = top + bg */);

    /* 7. Program DIG front-end & back-end for active connector */
    uint32_t ch = (aux->active_connector < RDNA4_DCN401_MAX_DIGS) ? aux->active_connector : 0u;
    uint32_t dig_fe = 0u;
    dig_fe = RDNA4_REG_SET_FIELD(dig_fe, DIG0_DIG_FE_CNTL, DIG_SOURCE_SELECT, 0u);
    dcn_wreg(adev, 2u, kDigFeCntlRegs[ch], dig_fe);

    uint32_t dig_be = 0u;
    dig_be = RDNA4_REG_SET_FIELD(dig_be, DIG0_DIG_BE_CNTL, DIG_FE_SOURCE_SELECT, (1u << ch));
    dig_be = RDNA4_REG_SET_FIELD(dig_be, DIG0_DIG_BE_CNTL, DIG_HPD_SELECT, ch);
    dcn_wreg(adev, 2u, kDigBeCntlRegs[ch], dig_be);

    dcn_wreg(adev, 2u, kDigFeEnCntlRegs[ch], 1u);
    dcn_wreg(adev, 2u, kDigBeEnCntlRegs[ch], 1u);

    /* 8. Enable OTG0 master and release master update lock */
    uint32_t otg_en = 0u;
    otg_en = RDNA4_REG_SET_FIELD(otg_en, OTG0_OTG_CONTROL, OTG_DISABLE_POINT_CNTL, 2u);
    otg_en = RDNA4_REG_SET_FIELD(otg_en, OTG0_OTG_CONTROL, OTG_MASTER_EN, 1u);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_CONTROL, otg_en);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_MASTER_UPDATE_LOCK, 0u);

    RDNA4_INFO("DCN401: modeset pipe 0 / DIG%u -> %ux%u@%uHz (pclk=%u kHz, stride=%u)\n",
               ch, m->width, m->height, m->refresh_hz, m->pixel_clock_khz,
               adev->display.scanout_stride);
    return RDNA4_OK;
}

extern "C" int rdna4_dcn401_flip(struct rdna4_device *adev,
                                 const struct rdna4_uapi_display_flip_in *in,
                                 uint64_t vram_offset) {
    if (!adev || !in || !adev->display.active)
        return RDNA4_ERR_INVAL;
    if (in->pipe_index >= RDNA4_DCN401_MAX_PIPES)
        return RDNA4_ERR_INVAL;

    uint32_t bpp = 4u;
    uint32_t dcn_fmt = format_to_dcn_pixel_fmt(in->format, &bpp);
    /*
     * Width fallback must match uc_handle_display_flip() (rdna4_userclient.cpp), which sizes the
     * BO against the active mode when the caller passes width == 0. Programming a 1920-wide pitch
     * for a buffer that was validated against the active mode would desynchronize the size check
     * from the programmed pitch.
     */
    uint32_t eff_width = in->width;
    if (eff_width == 0u && adev->display.num_modes > 0u &&
        adev->display.active_mode_idx < adev->display.num_modes)
        eff_width = adev->display.modes[adev->display.active_mode_idx].width;
    if (eff_width == 0u)
        eff_width = 1920u;
    uint32_t stride = in->stride_bytes
                          ? in->stride_bytes
                          : align_scanout_stride(eff_width, bpp);

    if (adev->display.headless) {
        adev->display.scanout_vram_offset = vram_offset;
        adev->display.scanout_format      = in->format;
        adev->display.scanout_stride      = stride;
        adev->display.flip_count++;
        adev->stats.display_flips++;
        return RDNA4_OK;
    }

    if (!dcn401_has_mmio(adev))
        return RDNA4_ERR_NODEV;

    const uint32_t pipe      = in->pipe_index;
    const bool immediate     = (in->flags & 2u) != 0u;
    const bool wait_vsync    = (in->flags & 1u) != 0u && !immediate;
    const uint64_t mc_addr   = adev->gmc.vram_start + vram_offset;

    /* Lock surface update, select tear-free VSYNC (0) or immediate (1) flip for pipes 0..3 */
    uint32_t flip_ctrl = dcn_rreg(adev, 2u, kHubpreqFlipCtrlRegs[pipe]);
    if (flip_ctrl == 0xFFFFFFFFu)
        return RDNA4_ERR_IO;
    flip_ctrl = RDNA4_REG_SET_FIELD(flip_ctrl, HUBPREQ0_DCSURF_FLIP_CONTROL,
                                    SURFACE_UPDATE_LOCK, 1u);
    flip_ctrl = RDNA4_REG_SET_FIELD(flip_ctrl, HUBPREQ0_DCSURF_FLIP_CONTROL,
                                    SURFACE_FLIP_TYPE, immediate ? 1u : 0u);
    dcn_wreg(adev, 2u, kHubpreqFlipCtrlRegs[pipe], flip_ctrl);

    /* Ensure triple-buffered flip latch is enabled */
    uint32_t flip_ctrl2 = dcn_rreg(adev, 2u, kHubpreqFlipCtrl2Regs[pipe]);
    if (flip_ctrl2 != 0xFFFFFFFFu) {
        flip_ctrl2 = RDNA4_REG_SET_FIELD(flip_ctrl2, HUBPREQ0_DCSURF_FLIP_CONTROL2,
                                         SURFACE_TRIPLE_BUFFER_ENABLE, 1u);
        dcn_wreg(adev, 2u, kHubpreqFlipCtrl2Regs[pipe], flip_ctrl2);
    }

    /* Update surface pitch if caller supplied a stride */
    if (stride >= bpp) {
        uint32_t pitch_px = stride / bpp;
        uint32_t pitch_reg = RDNA4_REG_SET_FIELD(0u, HUBPREQ0_DCSURF_SURFACE_PITCH,
                                                 PITCH, pitch_px - 1u);
        dcn_wreg(adev, 2u, kHubpreqSurfPitchRegs[pipe], pitch_reg);
    }

    /* Update surface pixel format */
    uint32_t surf_cfg = dcn_rreg(adev, 2u, kHubpSurfCfgRegs[pipe]);
    if (surf_cfg != 0xFFFFFFFFu) {
        surf_cfg = RDNA4_REG_SET_FIELD(surf_cfg, HUBP0_DCSURF_SURFACE_CONFIG,
                                       SURFACE_PIXEL_FORMAT, dcn_fmt);
        dcn_wreg(adev, 2u, kHubpSurfCfgRegs[pipe], surf_cfg);
    }

    /* Program HIGH first, then LOW to atomically arm the primary surface flip */
    dcn_wreg(adev, 2u, kHubpreqSurfAddrHighRegs[pipe], (uint32_t)(mc_addr >> 32));
    dcn_wreg(adev, 2u, kHubpreqSurfAddrLowRegs[pipe], (uint32_t)(mc_addr & 0xFFFFFFFFu));

    /* Unlock surface update to latch on VUPDATE/VSYNC */
    flip_ctrl = dcn_rreg(adev, 2u, kHubpreqFlipCtrlRegs[pipe]);
    if (flip_ctrl != 0xFFFFFFFFu) {
        flip_ctrl = RDNA4_REG_SET_FIELD(flip_ctrl, HUBPREQ0_DCSURF_FLIP_CONTROL,
                                        SURFACE_UPDATE_LOCK, 0u);
        dcn_wreg(adev, 2u, kHubpreqFlipCtrlRegs[pipe], flip_ctrl);
    }

    /* Update cached scanout state only after hardware writes succeeded */
    adev->display.scanout_vram_offset = vram_offset;
    adev->display.scanout_format      = in->format;
    adev->display.scanout_stride      = stride;

    if (wait_vsync) {
        const uint64_t wait_budget_ns = adev->is_simulated ? (20ULL * 1000000ULL)
                                                           : (50ULL * 1000000ULL);
        const uint64_t deadline_ns    = rdna4_time_ns() + wait_budget_ns;
        for (;;) {
            uint32_t pending = dcn_rreg(adev, 2u, kHubpreqFlipCtrlRegs[pipe]);
            if (pending == 0xFFFFFFFFu ||
                !(pending & HUBPREQ0_DCSURF_FLIP_CONTROL__SURFACE_FLIP_PENDING_MASK)) {
                break;
            }
            uint64_t now_ns = rdna4_time_ns();
            if (now_ns >= deadline_ns)
                break;
            if (adev->display.vblank_event) {
                uint64_t rem_ms = (deadline_ns - now_ns + 999999ULL) / 1000000ULL;
                if (rem_ms == 0ULL) rem_ms = 1ULL;
                if (rem_ms > 20ULL) rem_ms = 20ULL;
                (void)rdna4_event_wait_timeout(adev->display.vblank_event, rem_ms);
            } else {
                rdna4_udelay(100u);
            }
        }
    }

    adev->display.flip_count++;
    adev->stats.display_flips++;
    return RDNA4_OK;
}

extern "C" int rdna4_dcn401_set_cursor(struct rdna4_device *adev, uint64_t vram_offset,
                                       int32_t x, int32_t y, uint32_t width, uint32_t height,
                                       bool enable) {
    if (!adev || !adev->display.active)
        return RDNA4_ERR_INVAL;

    if (width > 256u || height > 256u)
        return RDNA4_ERR_INVAL;

    dcn401_aux_state *aux = dcn401_get_aux(adev, false);
    if (aux) {
        aux->cursor_enabled = enable && (width > 0u) && (height > 0u);
        aux->cursor_x       = x;
        aux->cursor_y       = y;
        aux->cursor_w       = width;
        aux->cursor_h       = height;
    }

    if (adev->display.headless)
        return RDNA4_OK;

    if (!dcn401_has_mmio(adev))
        return RDNA4_ERR_NODEV;

    if (!enable || width == 0u || height == 0u) {
        dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Control, 0u);
        return RDNA4_OK;
    }

    /* DCN pitch encoding: 0 = 64 px, 1 = 128 px, 2 = 256 px */
    uint32_t pitch_code = 0u;
    if (width > 128u)
        pitch_code = 2u;
    else if (width > 64u)
        pitch_code = 1u;

    /* Clamp negative screen coordinates via hotspot offset (DCN hardware requirement) */
    uint32_t hot_x = 0u;
    uint32_t hot_y = 0u;
    uint32_t pos_x = 0u;
    uint32_t pos_y = 0u;

    if (x < 0) {
        uint32_t neg_x = 0u - (uint32_t)x;
        if (neg_x >= width) {
            dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Control, 0u);
            return RDNA4_OK;
        }
        hot_x = neg_x;
        pos_x = 0u;
    } else {
        pos_x = (uint32_t)x;
    }

    if (y < 0) {
        uint32_t neg_y = 0u - (uint32_t)y;
        if (neg_y >= height) {
            dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Control, 0u);
            return RDNA4_OK;
        }
        hot_y = neg_y;
        pos_y = 0u;
    } else {
        pos_y = (uint32_t)y;
    }

    uint64_t mc_addr  = adev->gmc.vram_start + vram_offset;
    uint32_t size_reg = ((height - 1u) & 0x1FFu) | (((width - 1u) & 0x1FFu) << 16);
    uint32_t hot_reg  = (hot_y & 0xFFu) | ((hot_x & 0xFFu) << 16);
    uint32_t pos_reg  = (pos_y & 0x7FFFu) | ((pos_x & 0x7FFFu) << 15);
    uint32_t ctrl_reg = kCursorCtrlEnableMask |
                        (kCursorModeARGBPremul << kCursorCtrlModeShift) |
                        (pitch_code << kCursorCtrlPitchShift) |
                        (2u << kCursorCtrlLinesPerChunkShift);

    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0SurfaceAddrHigh, (uint32_t)(mc_addr >> 32));
    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0SurfaceAddr, (uint32_t)(mc_addr & 0xFFFFFFFFu));
    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Size, size_reg);
    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0HotSpot, hot_reg);
    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Position, pos_reg);
    WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regHUBPREQ0_CURSOR_SETTINGS, 0x00000001u);
    dcn_wreg(adev, kCursorBaseIdx, kRegCursor0Control, ctrl_reg);

    return RDNA4_OK;
}

extern "C" void rdna4_dcn401_handle_vblank_irq(struct rdna4_device *adev) {
    if (!adev)
        return;

    adev->display.vblank_count++;

    if (adev->display.active && !adev->display.headless && dcn401_has_mmio(adev)) {
        /* Acknowledge OTG0 vertical interrupt 0 while keeping it armed */
        WREG32_SOC24(adev, RDNA4_DCE_HWIP, 0u, regOTG0_OTG_VERTICAL_INTERRUPT0_CONTROL,
                     kOtgVertIntEnableBit | kOtgVertIntClearBit);
    }

    if (adev->display.vblank_event) {
        rdna4_event_signal_all(adev->display.vblank_event);
    }
}
