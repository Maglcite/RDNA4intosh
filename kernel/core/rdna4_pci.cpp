/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * PCIe device validation, Thunderbolt eGPU hot-unplug detection, and
 * top-level cold-boot / teardown orchestrator for AMD Navi 44 (RX 9060 XT 16GB).
 */

#include "rdna4_device.h"
#include "hw/nbif_6_3_1_regs.h"

#include <string.h>

#ifdef RDNA4_HOST_SIM
extern "C" void rdna4_host_set_dma_hooks(
    void *ctx,
    void (*register_cb)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size),
    void (*unregister_cb)(void *ctx, uint64_t phys_addr));
#endif

namespace {

static constexpr uint16_t kAmdVendorId             = 0x1002u;
static constexpr uint16_t kNavi44XtDeviceId        = 0x7590u;
static constexpr uint16_t kNavi48XtDeviceId        = 0x7550u;
static constexpr uint32_t kAmdgpuFamilyGc1200      = 152u;
static constexpr uint32_t kVramTypeGddr6           = 9u;
static constexpr uint32_t kPciCmdMemSpaceEn        = (1u << 1);
static constexpr uint32_t kPciCmdBusMasterEn       = (1u << 2);
static constexpr uint32_t kPciCmdIntxDisable       = (1u << 10);

static void copy_device_name(char *dst, size_t dst_size, const char *src)
{
    if (!dst || dst_size == 0) {
        return;
    }
    size_t i = 0;
    for (; i + 1u < dst_size && src[i] != '\0'; ++i) {
        dst[i] = src[i];
    }
    dst[i] = '\0';
}

static void populate_hw_info(struct rdna4_device *adev)
{
    struct rdna4_uapi_hw_info *hi = &adev->hw_info;

    hi->uapi_version_major = RDNA4_UAPI_VERSION_MAJOR;
    hi->uapi_version_minor = RDNA4_UAPI_VERSION_MINOR;
    hi->vendor_id          = adev->vendor_id ? adev->vendor_id : kAmdVendorId;
    hi->device_id          = adev->device_id ? adev->device_id : kNavi44XtDeviceId;
    hi->revision_id        = adev->revision_id;
    hi->pci_domain         = adev->pci_domain;
    hi->pci_bus            = adev->pci_bus;
    hi->pci_dev            = adev->pci_dev;
    hi->pci_func           = adev->pci_func;
    hi->family_id          = kAmdgpuFamilyGc1200;

    /* IP Versions */
    uint32_t gc_ver = rdna4_ip_version(adev, RDNA4_GC_HWIP, 0);
    if (gc_ver) {
        hi->ip_gc_ver = gc_ver;
    } else if (!hi->ip_gc_ver) {
        hi->ip_gc_ver = RDNA4_NAVI44_GC_VER;
    }

    const bool is_navi48 = (hi->ip_gc_ver == RDNA4_NAVI48_GC_VER) ||
                           (hi->device_id == kNavi48XtDeviceId);
    hi->chip_external_rev = (is_navi48 ? 0x50u : 0x40u) + (adev->revision_id & 0x0Fu);

    uint32_t sdma_ver  = rdna4_ip_version(adev, RDNA4_SDMA0_HWIP, 0);
    uint32_t psp_ver   = rdna4_ip_version(adev, RDNA4_MP0_HWIP, 0);
    uint32_t smu_ver   = rdna4_ip_version(adev, RDNA4_MP1_HWIP, 0);
    uint32_t dcn_ver   = rdna4_ip_version(adev, RDNA4_DCE_HWIP, 0);
    uint32_t vcn_ver   = rdna4_ip_version(adev, RDNA4_VCN_HWIP, 0);
    uint32_t mmhub_ver = rdna4_ip_version(adev, RDNA4_MMHUB_HWIP, 0);
    uint32_t ih_ver    = rdna4_ip_version(adev, RDNA4_OSSSYS_HWIP, 0);

    hi->ip_sdma_ver  = sdma_ver  ? sdma_ver  : (is_navi48 ? RDNA4_NAVI48_SDMA_VER : RDNA4_NAVI44_SDMA_VER);
    hi->ip_psp_ver   = psp_ver   ? psp_ver   : (is_navi48 ? RDNA4_NAVI48_PSP_VER  : RDNA4_NAVI44_PSP_VER);
    hi->ip_smu_ver   = smu_ver   ? smu_ver   : (is_navi48 ? RDNA4_NAVI48_SMU_VER  : RDNA4_NAVI44_SMU_VER);
    hi->ip_dcn_ver   = dcn_ver   ? dcn_ver   : RDNA4_DCN_VER;
    hi->ip_vcn_ver   = vcn_ver   ? vcn_ver   : RDNA4_VCN_VER;
    hi->ip_mmhub_ver = mmhub_ver ? mmhub_ver : RDNA4_MMHUB_VER;
    hi->ip_ih_ver    = ih_ver    ? ih_ver    : RDNA4_OSSSYS_IH_VER;

    /* Memory & Apertures */
    hi->vram_size             = adev->gmc.vram_size;
    hi->vram_cpu_visible_size = adev->gmc.vram_visible_size;
    hi->gtt_size              = adev->gmc.gart_size ? adev->gmc.gart_size : (512ULL << 20);

    uint64_t total_used = 0, vis_used = 0;
    rdna4_vram_get_usage(adev, &total_used, &vis_used);
    hi->vram_usage = total_used;
    hi->gtt_usage  = adev->stats.gtt_allocated_bytes;

    hi->va_start            = 0x0000000000200000ULL; /* 2 MiB */
    hi->va_end              = 0x0000800000000000ULL; /* 128 TiB (47-bit user VA) */
    hi->vram_type           = kVramTypeGddr6;
    hi->vram_bit_width      = is_navi48 ? 256u : 128u;
    if (!hi->mall_size_bytes) {
        hi->mall_size_bytes = is_navi48 ? (64u << 20) : (32u << 20); /* 32 MiB Infinity Cache */
    }
    if (!hi->l2_cache_size_bytes) {
        hi->l2_cache_size_bytes = is_navi48 ? (8u << 20) : (4u << 20); /* 4 MiB L2 */
    }

    /* Compute / Raster Geometry (Navi 44 XT defaults: 2 SE, 2 SH/SE, 8 CU/SH = 32 CUs) */
    if (!hi->num_se) {
        hi->num_se = is_navi48 ? 4u : 2u;
    }
    if (!hi->num_sh_per_se) {
        hi->num_sh_per_se = 2u;
    }
    if (!hi->num_cu_per_sh) {
        hi->num_cu_per_sh = 8u;
    }
    if (!hi->num_active_cu) {
        hi->num_active_cu = hi->num_se * hi->num_sh_per_se * hi->num_cu_per_sh;
    }
    if (!hi->num_rb_pipes) {
        hi->num_rb_pipes = is_navi48 ? 16u : 8u;
    }
    if (!hi->enabled_rb_pipes_mask) {
        hi->enabled_rb_pipes_mask =
            (hi->num_rb_pipes >= 32u) ? 0xFFFFFFFFu : ((1u << hi->num_rb_pipes) - 1u);
    }

    bool any_cu_mask = false;
    for (uint32_t se = 0; se < 4u; ++se) {
        for (uint32_t sh = 0; sh < 4u; ++sh) {
            if (hi->cu_bitmap[se][sh] != 0) {
                any_cu_mask = true;
            }
        }
    }
    if (!any_cu_mask) {
        uint32_t mask   = (hi->num_cu_per_sh >= 32u) ? 0xFFFFFFFFu : ((1u << hi->num_cu_per_sh) - 1u);
        uint32_t se_lim = RDNA4_MIN(hi->num_se, 4u);
        uint32_t sh_lim = RDNA4_MIN(hi->num_sh_per_se, 4u);
        for (uint32_t se = 0; se < se_lim; ++se) {
            for (uint32_t sh = 0; sh < sh_lim; ++sh) {
                hi->cu_bitmap[se][sh] = mask;
            }
        }
    }

    if (!hi->max_wave64_per_simd) {
        hi->max_wave64_per_simd = 16u;
    }
    if (!hi->num_physical_sgprs_per_simd) {
        hi->num_physical_sgprs_per_simd = 128u;
    }
    if (!hi->num_physical_wave64_vgprs_per_simd) {
        hi->num_physical_wave64_vgprs_per_simd = 768u;
    }
    hi->simds_per_cu = 2u;

    /* Clocks & Firmware Versions */
    hi->max_engine_clk_khz   = adev->smu.max_gfxclk_mhz
                                   ? (adev->smu.max_gfxclk_mhz * 1000u)
                                   : 3130000u; /* 3.13 GHz RX 9060 XT boost fallback */
    hi->max_memory_clk_khz   = adev->smu.max_uclk_mhz
                                   ? (adev->smu.max_uclk_mhz * 1000u)
                                   : 1258000u; /* 20 Gbps GDDR6 (16x UCLK) fallback */
    hi->gpu_counter_freq_khz = 100000u;  /* 100 MHz ref counter */

    if (adev->smu.initialized) {
        struct rdna4_uapi_smu_out telem;
        memset(&telem, 0, sizeof(telem));
        if (rdna4_smu14_get_telemetry(adev, &telem) == RDNA4_OK) {
            if (telem.gfxclk_mhz > 0) {
                hi->cur_engine_clk_khz = telem.gfxclk_mhz * 1000u;
            }
            if (telem.uclk_mhz > 0) {
                hi->cur_memory_clk_khz = telem.uclk_mhz * 1000u;
            }
        }
    }
    if (!hi->cur_engine_clk_khz) {
        hi->cur_engine_clk_khz = hi->max_engine_clk_khz;
    }
    if (!hi->cur_memory_clk_khz) {
        hi->cur_memory_clk_khz = hi->max_memory_clk_khz;
    }

    if (adev->fw[RDNA4_FW_GC_PFP].ucode_version != 0u)
        hi->pfp_fw_version = adev->fw[RDNA4_FW_GC_PFP].ucode_version;
    if (adev->fw[RDNA4_FW_GC_ME].ucode_version != 0u)
        hi->me_fw_version  = adev->fw[RDNA4_FW_GC_ME].ucode_version;
    if (adev->fw[RDNA4_FW_GC_MEC].ucode_version != 0u)
        hi->mec_fw_version = adev->fw[RDNA4_FW_GC_MEC].ucode_version;
    if (adev->mes.mes_version != 0u) {
        hi->mes_fw_version = adev->mes.mes_version;
    } else if (adev->fw[RDNA4_FW_GC_UNI_MES].ucode_version != 0u) {
        hi->mes_fw_version = adev->fw[RDNA4_FW_GC_UNI_MES].ucode_version;
    } else if (adev->fw[RDNA4_FW_GC_MES].ucode_version != 0u) {
        hi->mes_fw_version = adev->fw[RDNA4_FW_GC_MES].ucode_version;
    }
    if (adev->fw[RDNA4_FW_SDMA0].ucode_version != 0u)
        hi->sdma_fw_version = adev->fw[RDNA4_FW_SDMA0].ucode_version;
    if (adev->smu.smu_version != 0u)
        hi->smu_fw_version = adev->smu.smu_version;
    else if (adev->fw[RDNA4_FW_SMU].ucode_version != 0u)
        hi->smu_fw_version = adev->fw[RDNA4_FW_SMU].ucode_version;
    if (adev->fw[RDNA4_FW_DCN_DMUB].ucode_version != 0u)
        hi->dmub_fw_version = adev->fw[RDNA4_FW_DCN_DMUB].ucode_version;

    /* Feature Flags */
    hi->has_gfx_queue = adev->gfx_ring.ready ? 1u : 0u;

    uint32_t ready_comp = 0;
    for (uint32_t i = 0; i < RDNA4_NUM_COMPUTE_RINGS; ++i) {
        if (adev->compute_rings[i].ready) {
            ready_comp++;
        }
    }
    hi->has_compute_queues = ready_comp;

    uint32_t ready_sdma = 0;
    for (uint32_t i = 0; i < RDNA4_NUM_SDMA_RINGS; ++i) {
        if (adev->sdma_rings[i].ready) {
            ready_sdma++;
        }
    }
    hi->has_sdma_queues = ready_sdma;

    hi->has_dcc        = 1u;
    hi->has_huge_pages = 1u;
    hi->has_display    = (adev->display.active && !adev->display.headless) ? 1u : 0u;
    hi->is_egpu_tunnel = adev->is_egpu_tunnel ? 1u : 0u;
    hi->is_simulated   = adev->is_simulated ? 1u : 0u;

    /* Marketing Name */
    if (is_navi48) {
        copy_device_name(hi->device_name, sizeof(hi->device_name),
                         "AMD Radeon RX 9070 XT 16GB");
    } else if (hi->vram_size > 0 && hi->vram_size <= (8ULL << 30)) {
        copy_device_name(hi->device_name, sizeof(hi->device_name),
                         "AMD Radeon RX 9060 XT 8GB");
    } else {
        copy_device_name(hi->device_name, sizeof(hi->device_name),
                         "AMD Radeon RX 9060 XT 16GB");
    }
}

} /* anonymous namespace */

extern "C" {

bool rdna4_pci_check_alive(struct rdna4_device *adev)
{
    if (!adev || __atomic_load_n(&adev->device_lost, __ATOMIC_ACQUIRE)) {
        return false;
    }

    if (adev->bus.pci_read32) {
        uint32_t id = adev->bus.pci_read32(adev->bus.ctx, 0x00u);
        uint16_t vid = static_cast<uint16_t>(id & 0xFFFFu);
        uint16_t did = static_cast<uint16_t>((id >> 16) & 0xFFFFu);
        if (id == 0xFFFFFFFFu || vid == 0xFFFFu || did == 0xFFFFu || vid == 0x0000u) {
            __atomic_store_n(&adev->device_lost, true, __ATOMIC_RELEASE);
            RDNA4_ERR("PCIe link lost (vendor=0x%04x device=0x%04x) - eGPU hot-unplug?", vid, did);
            return false;
        }
    }

    if (adev->bus.mmio_read32) {
        uint32_t memsize = adev->bus.mmio_read32(adev->bus.ctx, NBIF_RCC_CONFIG_MEMSIZE_ABS);
        if (memsize == 0xFFFFFFFFu) {
            __atomic_store_n(&adev->device_lost, true, __ATOMIC_RELEASE);
            RDNA4_ERR("BAR5 MMIO returned 0xFFFFFFFF - device lost (eGPU hot-unplug?)");
            return false;
        }
    }

    return true;
}

int rdna4_pci_init(struct rdna4_device *adev)
{
    if (!adev) {
        return RDNA4_ERR_INVAL;
    }

    __atomic_store_n(&adev->device_lost, false, __ATOMIC_RELEASE);

    if (!adev->global_lock) {
        adev->global_lock = rdna4_mutex_create();
        if (!adev->global_lock) {
            return RDNA4_ERR_NOMEM;
        }
    }

    if (!adev->mmio_indirect_lock) {
        adev->mmio_indirect_lock = rdna4_spinlock_create();
        if (!adev->mmio_indirect_lock) {
            rdna4_mutex_destroy(adev->global_lock);
            adev->global_lock = nullptr;
            return RDNA4_ERR_NOMEM;
        }
    }

#ifdef RDNA4_HOST_SIM
    if (adev->bus.sim_register_dma || adev->bus.sim_unregister_dma) {
        rdna4_host_set_dma_hooks(adev->bus.ctx,
                                 adev->bus.sim_register_dma,
                                 adev->bus.sim_unregister_dma);
    }
#endif

    if (adev->bus.pci_read32) {
        uint32_t id = adev->bus.pci_read32(adev->bus.ctx, 0x00u);
        uint16_t vid = static_cast<uint16_t>(id & 0xFFFFu);
        uint16_t did = static_cast<uint16_t>((id >> 16) & 0xFFFFu);
        if (id == 0xFFFFFFFFu || vid == 0xFFFFu || did == 0xFFFFu) {
            __atomic_store_n(&adev->device_lost, true, __ATOMIC_RELEASE);
            RDNA4_ERR("PCI config read returned 0x%08x", id);
            return RDNA4_ERR_NODEV;
        }
        adev->vendor_id = vid;
        adev->device_id = did;

        uint32_t class_rev = adev->bus.pci_read32(adev->bus.ctx, 0x08u);
        if (class_rev != 0xFFFFFFFFu) {
            adev->revision_id = static_cast<uint8_t>(class_rev & 0xFFu);
        }

        if (adev->bus.pci_write32) {
            uint32_t cmd = adev->bus.pci_read32(adev->bus.ctx, 0x04u);
            if (cmd != 0xFFFFFFFFu) {
                uint32_t new_cmd = (cmd | kPciCmdMemSpaceEn | kPciCmdBusMasterEn) & ~kPciCmdIntxDisable;
                if (new_cmd != cmd) {
                    adev->bus.pci_write32(adev->bus.ctx, 0x04u, new_cmd);
                }
            }
        }
    }

    if (!rdna4_pci_check_alive(adev)) {
        return RDNA4_ERR_NODEV;
    }

    if (adev->vendor_id != 0 && adev->vendor_id != kAmdVendorId) {
        RDNA4_ERR("Unsupported PCI vendor 0x%04x (expected AMD 0x1002)", adev->vendor_id);
        return RDNA4_ERR_NODEV;
    }

    RDNA4_INFO("PCIe device ready: %04x:%02x:%02x.%u vendor=0x%04x device=0x%04x rev=0x%02x BAR0=%lluMiB BAR2=%lluMiB BAR5=%lluKiB%s",
               adev->pci_domain, adev->pci_bus, adev->pci_dev, adev->pci_func,
               adev->vendor_id, adev->device_id, adev->revision_id,
               static_cast<unsigned long long>(adev->bar0_size >> 20),
               static_cast<unsigned long long>(adev->bar2_size >> 20),
               static_cast<unsigned long long>(adev->bar5_size >> 10),
               adev->is_egpu_tunnel ? " [Thunderbolt eGPU]" : "");
    return RDNA4_OK;
}

void rdna4_pci_fini(struct rdna4_device *adev)
{
    if (!adev) {
        return;
    }

#ifdef RDNA4_HOST_SIM
    rdna4_host_set_dma_hooks(nullptr, nullptr, nullptr);
#endif

    if (adev->global_lock) {
        rdna4_mutex_destroy(adev->global_lock);
        adev->global_lock = nullptr;
    }

    /* On real XNU hardware, RDNA4Core::free() destroys mmio_indirect_lock after
     * BAR5 is unmapped and device_lost=true; under host simulation, free it here. */
    if (adev->is_simulated && adev->mmio_indirect_lock) {
        rdna4_spinlock_destroy(adev->mmio_indirect_lock);
        adev->mmio_indirect_lock = nullptr;
    }
}

static bool pci_resolve_smn_regs(const struct rdna4_device *adev,
                                 uint32_t *out_idx_reg,
                                 uint32_t *out_data_reg)
{
    const uint64_t bar5_dw = (adev->bar5_size > 0ULL) ? (adev->bar5_size / 4ULL) : 0xFFFFFFFFULL;
    const uint32_t seg1 = adev->reg_offset[RDNA4_NBIO_HWIP][0][regBIF_BX_PF0_RSMU_INDEX_BASE_IDX];
    if (seg1 != 0u) {
        const uint32_t idx  = seg1 + regBIF_BX_PF0_RSMU_INDEX;
        const uint32_t data = seg1 + regBIF_BX_PF0_RSMU_DATA;
        if ((uint64_t)idx < bar5_dw && (uint64_t)data < bar5_dw) {
            *out_idx_reg  = idx;
            *out_data_reg = data;
            return true;
        }
    }

    const uint32_t seg0 = adev->reg_offset[RDNA4_NBIO_HWIP][0][regBIF_BX0_PCIE_INDEX_BASE_IDX];
    const uint32_t idx  = seg0 + regBIF_BX0_PCIE_INDEX;
    const uint32_t data = seg0 + regBIF_BX0_PCIE_DATA;
    if ((uint64_t)idx < bar5_dw && (uint64_t)data < bar5_dw) {
        *out_idx_reg  = idx;
        *out_data_reg = data;
        return true;
    }
    return false;
}

uint32_t rdna4_smn_rreg32(struct rdna4_device *adev, uint32_t smn_addr)
{
    if (!adev || adev->device_lost) {
        return 0xFFFFFFFFu;
    }
    uint32_t idx_reg = 0u, data_reg = 0u;
    if (!pci_resolve_smn_regs(adev, &idx_reg, &data_reg)) {
        return 0xFFFFFFFFu;
    }

    /* idx_reg/data_reg are guaranteed within direct BAR5 (< bar5_size/4), so
     * rdna4_wreg32/rreg32 never recurse back into mmio_indirect_lock. */
    if (adev->mmio_indirect_lock) {
        rdna4_spinlock_lock(adev->mmio_indirect_lock);
    }
    rdna4_wreg32(adev, idx_reg, smn_addr);
    (void)rdna4_rreg32(adev, idx_reg);
    uint32_t val = rdna4_rreg32(adev, data_reg);
    if (adev->mmio_indirect_lock) {
        rdna4_spinlock_unlock(adev->mmio_indirect_lock);
    }
    return val;
}

void rdna4_smn_wreg32(struct rdna4_device *adev, uint32_t smn_addr, uint32_t val)
{
    if (!adev || adev->device_lost) {
        return;
    }
    uint32_t idx_reg = 0u, data_reg = 0u;
    if (!pci_resolve_smn_regs(adev, &idx_reg, &data_reg)) {
        return;
    }

    if (adev->mmio_indirect_lock) {
        rdna4_spinlock_lock(adev->mmio_indirect_lock);
    }
    rdna4_wreg32(adev, idx_reg, smn_addr);
    (void)rdna4_rreg32(adev, idx_reg);
    rdna4_wreg32(adev, data_reg, val);
    (void)rdna4_rreg32(adev, data_reg);
    if (adev->mmio_indirect_lock) {
        rdna4_spinlock_unlock(adev->mmio_indirect_lock);
    }
}

int rdna4_device_cold_boot(struct rdna4_device *adev)
{
    if (!adev) {
        return RDNA4_ERR_INVAL;
    }

    int rc = RDNA4_OK;
    int stage = 0;

    /* Stage 1: PCIe validation & Bus Master enable */
    rc = rdna4_pci_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at PCIe init (%d)", rc);
        goto fail;
    }
    stage = 1;

    /* Stage 2: NBIF 6.3.1 doorbell aperture & HDP setup */
    rc = rdna4_nbif_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at NBIF init (%d)", rc);
        goto fail;
    }
    stage = 2;

    /* Stage 3: IP Discovery TMR parse from top of VRAM */
    rc = rdna4_discovery_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at IP Discovery (%d)", rc);
        goto fail;
    }
    stage = 3;

    /* Re-apply NBIF init if discovered NBIF segment 2 base differs from pre-discovery default */
    if (adev->reg_offset[RDNA4_NBIO_HWIP][0][2] != 0 &&
        adev->reg_offset[RDNA4_NBIO_HWIP][0][2] != 0x0D20u) {
        rc = rdna4_nbif_init(adev);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("Cold boot failed at post-discovery NBIF init (%d)", rc);
            goto fail;
        }
    }

    /* Stage 4: VRAM Zone Allocator (CPU-visible WC + Device-local 16 GiB) */
    {
        uint64_t total_vram = rdna4_nbif_get_vram_size(adev);
        if (total_vram == 0) {
            RDNA4_ERR("Cold boot failed: VRAM size reported as 0");
            rc = RDNA4_ERR_IO;
            goto fail;
        }
        uint64_t vis_vram = adev->bar0_size
                                ? RDNA4_MIN(adev->bar0_size, total_vram)
                                : RDNA4_MIN(256ULL << 20, total_vram);
        adev->gmc.vram_size         = total_vram;
        adev->gmc.vram_visible_size = vis_vram;

        rc = rdna4_vram_init(adev, total_vram, vis_vram);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("Cold boot failed at VRAM allocator init (%d)", rc);
            goto fail;
        }
    }
    stage = 4;

    /* Safe mode: stop cleanly after probe + IP discovery + VRAM sizing */
    if (adev->cfg.safe_mode) {
        populate_hw_info(adev);
        RDNA4_INFO("RDNA4 safe mode active: probe + IP discovery + VRAM sizing complete (%s)",
                   adev->hw_info.device_name);
        return RDNA4_OK;
    }

    /* Stage 5: GMC 12.0 (GART + 48-bit 4-level GPUVM) */
    rc = rdna4_gmc12_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at GMC 12.0 init (%d)", rc);
        goto fail;
    }
    stage = 5;

    /* Stage 6: IH 7.0.0 Interrupt Handler Ring */
    rc = rdna4_ih7_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at IH 7.0.0 init (%d)", rc);
        goto fail;
    }
    stage = 6;

    /* Load Navi 44/48 firmware blobs from disk on real hardware (after IP Discovery
     * populated MP0/MP1 versions and after safe_mode returned cleanly). */
    if (!adev->is_simulated && !adev->fw[RDNA4_FW_PSP_SOS].valid) {
        static const char *const kFwDir = "/Library/Application Support/RDNA4intosh/firmware/navi44";
        rc = rdna4_fw_load_from_dir(adev, kFwDir);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("Cold boot failed loading Navi 44 firmware from %s (%d)", kFwDir, rc);
            goto fail;
        }
    }

    /* Stage 7: PSP 14.0.2/14.0.3 Security Processor + Firmware Boot */
    rc = rdna4_psp14_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at PSP 14 init (%d)", rc);
        goto fail;
    }
    stage = 7;

    rc = rdna4_psp14_boot_all_fw(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at PSP 14 firmware autoload (%d)", rc);
        goto fail;
    }

    /* Stage 8: SMU 14.0.2/14.0.3 Power/Performance + DPM profile & GFXOFF */
    rc = rdna4_smu14_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at SMU 14 init (%d)", rc);
        goto fail;
    }
    stage = 8;

    /* Stage 9: GC 12.0.0 Graphics & Compute Engine */
    rc = rdna4_gfx12_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at GC 12.0.0 init (%d)", rc);
        goto fail;
    }
    stage = 9;

    /* Stage 10: MES 12.0 Micro Engine Scheduler */
    rc = rdna4_mes12_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at MES 12.0 init (%d)", rc);
        goto fail;
    }
    stage = 10;

    /* Stage 11: SDMA 7.0.0 DMA Engines */
    rc = rdna4_sdma7_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at SDMA 7.0.0 init (%d)", rc);
        goto fail;
    }
    stage = 11;

    rdna4_smu14_log_telemetry(adev, "pre-sched");

    /* Stage 12: Multi-Ring Command Submission Scheduler */
    rc = rdna4_sched_init(adev);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Cold boot failed at command scheduler init (%d)", rc);
        goto fail;
    }
    stage = 12;

    /* Enable SMU 14.0.2 GFX power features (FEATURE_PWR_GFX) after GC/MES/SDMA are up */
    (void)rdna4_smu14_enable_gfx_features(adev);

    /* Stage 13: DCN 4.0.1 Display (non-fatal fallback to headless eGPU mode) */
    if (adev->cfg.force_headless) {
        adev->display.active   = false;
        adev->display.headless = true;
        RDNA4_INFO("DCN 4.0.1 skipped (force_headless=true)");
    } else {
        int dcn_rc = rdna4_dcn401_init(adev);
        if (dcn_rc != RDNA4_OK) {
            RDNA4_WARN("DCN 4.0.1 display init returned %d; enabling headless eGPU fallback", dcn_rc);
            adev->display.active   = false;
            adev->display.headless = true;
        }
    }

    /* Finalize hardware capability cache */
    populate_hw_info(adev);

    RDNA4_INFO("Cold boot complete: %s (CUs=%u, VRAM=%lluMiB, Boost=%uMHz, Display=%s)",
               adev->hw_info.device_name,
               adev->hw_info.num_active_cu,
               static_cast<unsigned long long>(adev->hw_info.vram_size >> 20),
               adev->hw_info.max_engine_clk_khz / 1000u,
               adev->hw_info.has_display ? "DCN 4.0.1" : "headless");
    return RDNA4_OK;

fail:
    /* Preserve discovered IP versions, CUs, VRAM size, and staged FW versions in
     * hw_info so RDNA4Core registry properties and rdna4ctl info remain useful for
     * live diagnostics even if a later cold-boot stage fails. */
    if (stage >= 3) {
        populate_hw_info(adev);
    }
    switch (stage) {
    case 12: rdna4_sched_fini(adev);  /* fallthrough */
    case 11: rdna4_sdma7_fini(adev);  /* fallthrough */
    case 10: rdna4_mes12_fini(adev);  /* fallthrough */
    case 9:  rdna4_gfx12_fini(adev);  /* fallthrough */
    case 8:  rdna4_smu14_fini(adev);  /* fallthrough */
    case 7:  rdna4_psp14_fini(adev);  /* fallthrough */
    case 6:  rdna4_ih7_fini(adev);    /* fallthrough */
    case 5:  rdna4_fw_fini(adev);
             rdna4_gmc12_fini(adev);  /* fallthrough */
    case 4:  rdna4_vram_fini(adev);   /* fallthrough */
    case 3:
    case 2:
    case 1:  rdna4_pci_fini(adev);    /* fallthrough */
    default: break;
    }
    if (stage >= 3) {
        adev->hw_info.has_gfx_queue      = 0u;
        adev->hw_info.has_compute_queues = 0u;
        adev->hw_info.has_sdma_queues    = 0u;
        adev->hw_info.has_display        = 0u;
    }
    return rc;
}

/*
 * P0-3 phase-1 "quiesce": run the teardown MMIO (queue stops, MES queue removal,
 * PSP TMR release / ring stop, SMU MP1 unload, VM-context + TLB disables) and the
 * bounded fence drain while device_lost is still FALSE so every write reaches the
 * GPU before rdna4_device_teardown() frees ring buffers, the GART PTB and the
 * dummy page. Skipped when the device is truly gone (no quiesce MMIO can reach
 * it, and no DMA can arrive, so frees are safe).
 */
void rdna4_device_quiesce(struct rdna4_device *adev)
{
    if (!adev || rdna4_device_is_lost(adev)) {
        return;
    }

    /* Wake GC 12.0 out of GFXOFF before GC/MES/GFXHUB MMIO */
    if (adev->smu.initialized) {
        (void)rdna4_smu14_set_gfxoff(adev, false);
    }

    /* Stop display flips & vblank first so no new scanout work is queued */
    if (adev->display.active || adev->display.dmub_ready || adev->display.vblank_event) {
        rdna4_dcn401_quiesce(adev);
    }

    /*
     * P0-3 fence drain with timeout: retire in-flight GPU work before the queue
     * stops below; stragglers are force-reset and (P1-2) a reset that fails on a
     * live GPU arms the DMA quarantine instead of freeing under a live engine.
     */
    rdna4_sched_drain_fences(adev, adev->cfg.hang_timeout_ms ? adev->cfg.hang_timeout_ms : 2000u);

    if (!adev->cfg.safe_mode) {
        rdna4_sched_quiesce(adev);    /* clock gating off + MES queue removal */
        rdna4_sdma7_quiesce(adev);    /* SDMA QUEUE0 MMIO stop */
        if (adev->mes.initialized) {
            rdna4_mes12_quiesce(adev);
        }
        rdna4_gfx12_quiesce(adev);    /* CP/MEC/ME/PFP halt */
        if (adev->smu.initialized) {
            rdna4_smu14_quiesce(adev);
        }
        if (adev->psp.initialized) {
            rdna4_psp14_quiesce(adev);
        }
        if (adev->ih.initialized) {
            rdna4_ih7_quiesce(adev);
        }
        if (adev->gmc.initialized) {
            rdna4_gmc12_quiesce(adev); /* VM-context + TLB/L2 disables */
        }
    }
}

void rdna4_device_teardown(struct rdna4_device *adev)
{
    if (!adev) {
        return;
    }

    /*
     * P0-2: refuse new dispatch work via the op gate and drain every in-flight
     * device op (rdna4_client_dispatch work + client closes) to zero BEFORE any
     * teardown MMIO or memory/lock free. Close-side ops remain allowed while
     * QUIESCING (they register on active_ops and are drained here); once the
     * drain returns, RDNA4_DEV_DEAD closes the gate for good — op_begin
     * rechecks state AFTER bumping the counter, so no op can register past this
     * point and slip behind the drain.
     */
    rdna4_dev_state_set(adev, RDNA4_DEV_QUIESCING);
    rdna4_device_drain_ops(adev);
    rdna4_dev_state_set(adev, RDNA4_DEV_DEAD);

    /*
     * P0-3 two-phase stop. Phase 1 "quiesce" runs teardown MMIO + fence drain
     * with device_lost still FALSE (a GPU that is still alive gets its rings
     * stopped and its VM contexts disabled); phase 2 then marks the device lost
     * so remaining MMIO is swallowed and frees memory. If the device is truly
     * gone (rdna4_pci_check_alive already failed), phase 1 is skipped.
     */
    if (!rdna4_device_is_lost(adev) && rdna4_pci_check_alive(adev)) {
        rdna4_device_quiesce(adev);
    }

    /* Phase 2: swallow further MMIO, then free memory & locks */
    rdna4_device_mark_lost(adev);

    /* Wake GC 12.0 out of GFXOFF before teardown performs GC/MES/GFXHUB MMIO */
    if (adev->smu.initialized && !adev->device_lost) {
        (void)rdna4_smu14_set_gfxoff(adev, false);
    }

    if (adev->display.active || adev->display.dmub_ready || adev->display.vblank_event) {
        rdna4_dcn401_fini(adev);
    }

    if (!adev->cfg.safe_mode) {
        rdna4_sched_fini(adev);
        rdna4_sdma7_fini(adev);
        if (adev->mes.initialized) {
            rdna4_mes12_fini(adev);
        }
        rdna4_gfx12_fini(adev);
        if (adev->smu.initialized) {
            rdna4_smu14_fini(adev);
        }
        if (adev->psp.initialized) {
            rdna4_psp14_fini(adev);
        }
        if (adev->ih.initialized) {
            rdna4_ih7_fini(adev);
        }
        if (adev->gmc.initialized) {
            rdna4_gmc12_fini(adev);
        }
    }

    rdna4_vram_fini(adev);
    rdna4_fw_fini(adev);
    rdna4_pci_fini(adev);
}

} /* extern "C" */
