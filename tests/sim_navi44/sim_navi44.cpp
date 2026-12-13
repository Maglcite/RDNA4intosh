/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Top-level Virtual Navi 44 (AMD Radeon RX 9060 XT 16GB, PCI 1002:7590)
 * Silicon Simulator: sparse 16 GiB VRAM, PCIe config space, BAR5 MMIO router,
 * BAR2 doorbells, NBIF/HDP, IH 7.0.0 IV delivery, and struct rdna4_bus_ops.
 */

#include "sim_navi44.h"

#include "hw/gmc_12_0_regs.h"
#include "hw/ih_7_0_0_regs.h"
#include "hw/nbif_6_3_1_regs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

namespace rdna4 {

namespace {

/* C trampoline callbacks for struct rdna4_bus_ops */
uint32_t bus_pci_read32(void *ctx, uint32_t offset) {
    return static_cast<SimNavi44 *>(ctx)->pci_read32(offset);
}

void bus_pci_write32(void *ctx, uint32_t offset, uint32_t val) {
    static_cast<SimNavi44 *>(ctx)->pci_write32(offset, val);
}

uint32_t bus_mmio_read32(void *ctx, uint32_t dword_offset) {
    return static_cast<SimNavi44 *>(ctx)->mmio_read32(dword_offset);
}

void bus_mmio_write32(void *ctx, uint32_t dword_offset, uint32_t val) {
    static_cast<SimNavi44 *>(ctx)->mmio_write32(dword_offset, val);
}

void bus_doorbell_write64(void *ctx, uint32_t qword_index, uint64_t val) {
    static_cast<SimNavi44 *>(ctx)->doorbell_write64(qword_index, val);
}

void bus_doorbell_write32(void *ctx, uint32_t dword_index, uint32_t val) {
    static_cast<SimNavi44 *>(ctx)->doorbell_write32(dword_index, val);
}

int bus_vram_read(void *ctx, uint64_t vram_offset, void *dst, uint64_t len) {
    return static_cast<SimNavi44 *>(ctx)->vram_read(vram_offset, dst, len);
}

int bus_vram_write(void *ctx, uint64_t vram_offset, const void *src, uint64_t len) {
    return static_cast<SimNavi44 *>(ctx)->vram_write(vram_offset, src, len);
}

void *bus_vram_cpu_ptr(void *ctx, uint64_t vram_offset, uint64_t len) {
    return static_cast<SimNavi44 *>(ctx)->vram_cpu_ptr(vram_offset, len);
}

void bus_sim_register_dma(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size) {
    static_cast<SimNavi44 *>(ctx)->register_dma(phys_addr, cpu_ptr, size);
}

void bus_sim_unregister_dma(void *ctx, uint64_t phys_addr) {
    static_cast<SimNavi44 *>(ctx)->unregister_dma(phys_addr);
}

} /* namespace */

SimNavi44::SimNavi44(const SimNavi44Config &cfg) : cfg_(cfg) {
    if (cfg_.vram_size > 0ULL) {
        void *p = mmap(nullptr, static_cast<size_t>(cfg_.vram_size),
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p != MAP_FAILED) {
            vram_base_ = static_cast<uint8_t *>(p);
        }
    }
    init_pci_config();
    init_default_regs();
    dcn_init_edid();
    build_ip_discovery_tmr();
    irq_thread_ = std::thread(&SimNavi44::irq_worker_loop, this);
}

SimNavi44::~SimNavi44() {
    {
        std::lock_guard<std::mutex> lk(irq_mtx_);
        irq_stop_ = true;
        irq_cb_   = nullptr;
        irq_ctx_  = nullptr;
    }
    irq_cv_.notify_all();
    if (irq_thread_.joinable()) {
        irq_thread_.join();
    }
    if (vram_base_ != nullptr) {
        (void)munmap(vram_base_, static_cast<size_t>(cfg_.vram_size));
        vram_base_ = nullptr;
    }
}

void SimNavi44::irq_worker_loop() {
    for (;;) {
        SimIrqCallback cb = nullptr;
        void *ctx = nullptr;
        {
            std::unique_lock<std::mutex> lk(irq_mtx_);
            irq_cv_.wait(lk, [this]() { return irq_stop_ || (irq_pending_ > 0ULL && irq_cb_ != nullptr); });
            if (irq_stop_) {
                return;
            }
            irq_pending_ = 0ULL;
            cb  = irq_cb_;
            ctx = irq_ctx_;
        }
        if (cb != nullptr) {
            cb(ctx);
        }
    }
}

struct rdna4_bus_ops SimNavi44::get_bus_ops() {
    struct rdna4_bus_ops ops{};
    ops.ctx                = this;
    ops.pci_read32         = &bus_pci_read32;
    ops.pci_write32        = &bus_pci_write32;
    ops.mmio_read32        = &bus_mmio_read32;
    ops.mmio_write32       = &bus_mmio_write32;
    ops.doorbell_write64   = &bus_doorbell_write64;
    ops.doorbell_write32   = &bus_doorbell_write32;
    ops.vram_read          = &bus_vram_read;
    ops.vram_write         = &bus_vram_write;
    ops.vram_cpu_ptr       = &bus_vram_cpu_ptr;
    ops.sim_register_dma   = &bus_sim_register_dma;
    ops.sim_unregister_dma = &bus_sim_unregister_dma;
    return ops;
}

void SimNavi44::set_irq_callback(SimIrqCallback cb, void *ctx) {
    std::lock_guard<std::mutex> lk(irq_mtx_);
    irq_cb_  = cb;
    irq_ctx_ = ctx;
    if (cb != nullptr && irq_pending_ > 0ULL) {
        irq_cv_.notify_one();
    }
}

void SimNavi44::inject_hot_unplug(bool unplugged) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    hot_unplugged_ = unplugged;
}

struct rdna4_sim_stats SimNavi44::get_stats() const {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    return stats_;
}

void SimNavi44::init_pci_config() {
    pci_cfg_.fill(0u);

    /* 0x00: Vendor ID (0x1002) | Device ID (0x7590 Navi 44 XT) */
    pci_cfg_[0x00u >> 2] =
        (static_cast<uint32_t>(cfg_.device_id) << 16) | cfg_.vendor_id;

    /* 0x04: Command (MemSpace | BusMaster) | Status (CapList) */
    pci_cfg_[0x04u >> 2] = 0x00100006u;

    /* 0x08: Class 030000 (VGA Display Controller) | Rev 0xC0 */
    pci_cfg_[0x08u >> 2] = 0x03000000u | cfg_.revision_id;

    /* 0x0C: Header type 0 (standard endpoint), cache line 64B */
    pci_cfg_[0x0Cu >> 2] = 0x00000010u;

    /* 0x10..0x24: Standard SOC24 BARs
     *   BAR0 (64-bit prefetchable): 0x0000004000000000 (16 GiB ReBAR / 256 MiB)
     *   BAR2 (64-bit prefetchable): 0x0000004400000000 (8 MiB Doorbell)
     *   BAR5 (32-bit non-prefetch): 0xF0000000         (1 MiB MMIO)
     */
    pci_cfg_[0x10u >> 2] = 0x0000000Cu; /* BAR0 lo: 64-bit prefetchable */
    pci_cfg_[0x14u >> 2] = 0x00000040u; /* BAR0 hi */
    pci_cfg_[0x18u >> 2] = 0x0000000Cu; /* BAR2 lo: 64-bit prefetchable */
    pci_cfg_[0x1Cu >> 2] = 0x00000044u; /* BAR2 hi */
    pci_cfg_[0x20u >> 2] = 0x00000000u; /* BAR4 unused */
    pci_cfg_[0x24u >> 2] = 0xF0000000u; /* BAR5: 32-bit MMIO */

    /* 0x2C: Subsystem Vendor 0x1002 | Subsystem Device 0x7590 */
    pci_cfg_[0x2Cu >> 2] =
        (static_cast<uint32_t>(cfg_.device_id) << 16) | cfg_.vendor_id;

    /* 0x34: Capabilities pointer -> 0x48 */
    pci_cfg_[0x34u >> 2] = 0x00000048u;

    /* 0x3C: Interrupt Line 11, Pin INTA */
    pci_cfg_[0x3Cu >> 2] = 0x0000010Bu;

    /* 0x48: PCIe Capability (ID 0x10, Gen4/5 x16) */
    pci_cfg_[0x48u >> 2] = 0x00025810u; /* Next cap 0x58, v2 endpoint */
    pci_cfg_[0x54u >> 2] = 0x00000104u; /* Link status: x16 Gen4 */

    /* 0x58: MSI-X Capability (ID 0x11, 8 vectors) */
    pci_cfg_[0x58u >> 2] = 0x00070011u;
}

void SimNavi44::init_default_regs() {
    gmc_.vram_mc_base = 0x8000000000ULL;
    gmc_.vram_mc_top  = gmc_.vram_mc_base + cfg_.vram_size - 1ULL;
    stats_.smu_gfxclk_mhz = smu_.gfxclk_mhz;
    stats_.smu_uclk_mhz   = smu_.uclk_mhz;
}

/* =========================================================================
 * Contiguous Demand-Paged 16 GiB VRAM Backing (mmap MAP_NORESERVE)
 * Provides zero-copy contiguous CPU pointers across arbitrary 2 MiB boundaries.
 * ========================================================================= */
void SimNavi44::mark_vram_chunks_touched(uint64_t vram_offset, uint64_t len) {
    if (len == 0ULL) {
        return;
    }
    const uint64_t first = vram_offset >> kVramChunkShift;
    const uint64_t last  = (vram_offset + len - 1ULL) >> kVramChunkShift;
    for (uint64_t c = first; c <= last; ++c) {
        vram_touched_chunks_.insert(c);
    }
    stats_.vram_chunks_allocated = vram_touched_chunks_.size();
    stats_.vram_bytes_allocated  = stats_.vram_chunks_allocated * kVramChunkSize;
}

int SimNavi44::vram_read(uint64_t vram_offset, void *dst, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return RDNA4_ERR_NODEV;
    }
    if (vram_base_ == nullptr || vram_offset > cfg_.vram_size || len > cfg_.vram_size - vram_offset) {
        return RDNA4_ERR_INVAL;
    }
    if (len == 0ULL) {
        return RDNA4_OK;
    }

    std::memcpy(dst, vram_base_ + vram_offset, static_cast<size_t>(len));
    return RDNA4_OK;
}

int SimNavi44::vram_write(uint64_t vram_offset, const void *src, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return RDNA4_ERR_NODEV;
    }
    if (vram_base_ == nullptr || vram_offset > cfg_.vram_size || len > cfg_.vram_size - vram_offset) {
        return RDNA4_ERR_INVAL;
    }
    if (len == 0ULL) {
        return RDNA4_OK;
    }

    mark_vram_chunks_touched(vram_offset, len);
    std::memcpy(vram_base_ + vram_offset, src, static_cast<size_t>(len));
    return RDNA4_OK;
}

void *SimNavi44::vram_cpu_ptr(uint64_t vram_offset, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_ || vram_base_ == nullptr ||
        vram_offset >= cfg_.vram_size || len > cfg_.vram_size - vram_offset) {
        return nullptr;
    }
    mark_vram_chunks_touched(vram_offset, len > 0ULL ? len : 1ULL);
    return vram_base_ + vram_offset;
}

/* =========================================================================
 * Host DMA Memory Registration & Unified Physical/GPU Access
 * ========================================================================= */
void SimNavi44::register_dma(uint64_t phys_addr, void *cpu_ptr, uint64_t size) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (cpu_ptr == nullptr || size == 0ULL) {
        return;
    }
    for (auto &reg : dma_regions_) {
        if (reg.phys_addr == phys_addr) {
            reg.cpu_ptr = static_cast<uint8_t *>(cpu_ptr);
            reg.size    = size;
            return;
        }
    }
    dma_regions_.push_back(SimDmaRegion{
        phys_addr, static_cast<uint8_t *>(cpu_ptr), size
    });
}

void SimNavi44::unregister_dma(uint64_t phys_addr) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    dma_regions_.erase(
        std::remove_if(dma_regions_.begin(), dma_regions_.end(),
                       [phys_addr](const SimDmaRegion &r) { return r.phys_addr == phys_addr; }),
        dma_regions_.end());
}

bool SimNavi44::dma_read(uint64_t phys_addr, void *dst, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (len == 0ULL) {
        return true;
    }
    for (const auto &reg : dma_regions_) {
        if (phys_addr >= reg.phys_addr &&
            (phys_addr - reg.phys_addr) + len <= reg.size) {
            std::memcpy(dst, reg.cpu_ptr + (phys_addr - reg.phys_addr),
                        static_cast<size_t>(len));
            return true;
        }
    }
    return false;
}

bool SimNavi44::dma_write(uint64_t phys_addr, const void *src, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (len == 0ULL) {
        return true;
    }
    for (const auto &reg : dma_regions_) {
        if (phys_addr >= reg.phys_addr &&
            (phys_addr - reg.phys_addr) + len <= reg.size) {
            std::memcpy(reg.cpu_ptr + (phys_addr - reg.phys_addr), src,
                        static_cast<size_t>(len));
            return true;
        }
    }
    return false;
}

bool SimNavi44::read_phys_or_gpu(uint32_t vmid, uint64_t addr, void *dst, uint64_t len,
                                 uint32_t access_mask) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (len == 0ULL) {
        return true;
    }
    /* 1. For user VMIDs 1..15, ALWAYS walk the 4-level GMC 12.0 GPUVM page tables! */
    if (vmid >= 1u && vmid < 16u) {
        return gmc_read(vmid, addr, dst, len, access_mask);
    }
    /* 2. For VMID 0 / physical addresses: check direct DMA first (PSP/SMU/IH/ring buffers) */
    if (dma_read(addr, dst, len)) {
        return true;
    }
    /* 3. Check VRAM MC aperture [vram_mc_base, vram_mc_base + vram_size) */
    if (addr >= gmc_.vram_mc_base &&
        (addr - gmc_.vram_mc_base) + len <= cfg_.vram_size) {
        return vram_read(addr - gmc_.vram_mc_base, dst, len) == RDNA4_OK;
    }
    /* 4. Check VMID 0 GART page table if enabled */
    const auto &c0 = gmc_.gc_ctx[0];
    const uint64_t pg = addr >> RDNA4_GPUVM_PAGE_SHIFT;
    if ((c0.cntl & 1u) != 0u && c0.pt_base != 0ULL &&
        pg >= c0.start_page && pg <= c0.end_page) {
        return gmc_read(0u, addr, dst, len, access_mask);
    }
    /* 5. Direct physical VRAM offset [0, vram_size) */
    if (addr + len <= cfg_.vram_size) {
        return vram_read(addr, dst, len) == RDNA4_OK;
    }
    return false;
}

bool SimNavi44::write_phys_or_gpu(uint32_t vmid, uint64_t addr, const void *src, uint64_t len) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (len == 0ULL) {
        return true;
    }
    if (vmid >= 1u && vmid < 16u) {
        return gmc_write(vmid, addr, src, len);
    }
    if (dma_write(addr, src, len)) {
        return true;
    }
    if (addr >= gmc_.vram_mc_base &&
        (addr - gmc_.vram_mc_base) + len <= cfg_.vram_size) {
        return vram_write(addr - gmc_.vram_mc_base, src, len) == RDNA4_OK;
    }
    const auto &c0 = gmc_.gc_ctx[0];
    const uint64_t pg = addr >> RDNA4_GPUVM_PAGE_SHIFT;
    if ((c0.cntl & 1u) != 0u && c0.pt_base != 0ULL &&
        pg >= c0.start_page && pg <= c0.end_page) {
        return gmc_write(0u, addr, src, len);
    }
    if (addr + len <= cfg_.vram_size) {
        return vram_write(addr, src, len) == RDNA4_OK;
    }
    return false;
}

/* =========================================================================
 * PCIe Configuration Space
 * ========================================================================= */
uint32_t SimNavi44::pci_read32(uint32_t offset) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return 0xFFFFFFFFu;
    }
    const uint32_t idx = offset >> 2;
    if (idx >= pci_cfg_.size()) {
        return 0xFFFFFFFFu;
    }
    return pci_cfg_[idx];
}

void SimNavi44::pci_write32(uint32_t offset, uint32_t val) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return;
    }
    const uint32_t idx = offset >> 2;
    if (idx >= pci_cfg_.size() || idx == 0u) {
        return; /* Vendor/Device ID read-only */
    }
    pci_cfg_[idx] = val;
}

/* =========================================================================
 * NBIF 6.3.1 & IH 7.0.0 Register Handlers
 * ========================================================================= */
bool SimNavi44::nbif_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out) {
    if (seg == 2u) {
        switch (reg_off) {
            case regRCC_DEV0_EPF0_RCC_CONFIG_MEMSIZE:
                *out = static_cast<uint32_t>(cfg_.vram_size / (1024ULL * 1024ULL));
                return true;
            case regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN:
                *out = doorbell_aper_en_ ? 1u : 0u;
                return true;
            case regBIF_BX_PF0_GPU_HDP_FLUSH_DONE:
                *out = hdp_flush_done_;
                return true;
            case regBIF_BX_PF0_GPU_HDP_FLUSH_REQ:
                *out = hdp_flush_done_;
                return true;
            case regBIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL:
                *out = 0u;
                return true;
            case regBIF_BX0_BIF_FB_EN:
                *out = BIF_BX0_BIF_FB_EN__FB_READ_EN_MASK | BIF_BX0_BIF_FB_EN__FB_WRITE_EN_MASK;
                return true;
            default:
                return false;
        }
    }
    if (seg == 5u && reg_off == regRCC_DEV0_EPF2_STRAP2) {
        *out = RCC_DEV0_EPF2_STRAP2__STRAP_RESIZE_BAR_EN_DEV0_F2_MASK;
        return true;
    }
    return false;
}

bool SimNavi44::nbif_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val) {
    if (seg == 2u) {
        switch (reg_off) {
            case regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN:
                doorbell_aper_en_ = (val & RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN__BIF_DOORBELL_APER_EN_MASK) != 0u;
                return true;
            case regBIF_BX_PF0_GPU_HDP_FLUSH_REQ:
                hdp_flush_done_ = val;
                stats_.hdp_flushes++;
                return true;
            case regBIF_BX_PF0_HDP_MEM_COHERENCY_FLUSH_CNTL:
                stats_.hdp_flushes++;
                return true;
            default:
                return false;
        }
    }
    return false;
}

bool SimNavi44::ih_mmio_read(uint32_t reg_off, uint32_t *out) {
    switch (reg_off) {
        case regIH_RB_CNTL:         *out = ih_.rb_cntl; return true;
        case regIH_RB_RPTR:         *out = ih_.rb_rptr; return true;
        case regIH_RB_WPTR:         *out = ih_.rb_wptr; return true;
        case regIH_RB_BASE:         *out = ih_.rb_base; return true;
        case regIH_RB_BASE_HI:      *out = ih_.rb_base_hi; return true;
        case regIH_RB_WPTR_ADDR_LO: *out = ih_.wptr_addr_lo; return true;
        case regIH_RB_WPTR_ADDR_HI: *out = ih_.wptr_addr_hi; return true;
        case regIH_DOORBELL_RPTR:   *out = ih_.doorbell_rptr; return true;
        default:                    return false;
    }
}

bool SimNavi44::ih_mmio_write(uint32_t reg_off, uint32_t val) {
    switch (reg_off) {
        case regIH_RB_CNTL:         ih_.rb_cntl = val; return true;
        case regIH_RB_RPTR:         ih_.rb_rptr = val; return true;
        case regIH_RB_WPTR:         ih_.rb_wptr = val; return true;
        case regIH_RB_BASE:         ih_.rb_base = val; return true;
        case regIH_RB_BASE_HI:      ih_.rb_base_hi = val; return true;
        case regIH_RB_WPTR_ADDR_LO: ih_.wptr_addr_lo = val; return true;
        case regIH_RB_WPTR_ADDR_HI: ih_.wptr_addr_hi = val; return true;
        case regIH_DOORBELL_RPTR:   ih_.doorbell_rptr = val; return true;
        default:                    return false;
    }
}

void SimNavi44::inject_ih_iv(uint8_t client_id, uint8_t src_id, uint8_t ring_id,
                             uint8_t vmid, uint16_t pasid,
                             uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    bool notify_irq = false;

    {
        std::lock_guard<std::recursive_mutex> lk(mtx_);
        if (hot_unplugged_) {
            return;
        }

        stats_.ih_ivs_injected++;
        if (client_id == SOC21_IH_CLIENTID_GFX && src_id == GFX_12_0_0__SRCID__CP_EOP_INTERRUPT) {
            stats_.ih_gfx_eop_ivs++;
        } else if (client_id == SOC21_IH_CLIENTID_GFX && src_id == GFX_12_0_0__SRCID__SDMA_TRAP) {
            stats_.ih_sdma_trap_ivs++;
        } else if (client_id == SOC21_IH_CLIENTID_VMC) {
            stats_.ih_vm_fault_ivs++;
        } else if (client_id == SOC21_IH_CLIENTID_DCN) {
            stats_.ih_dcn_vblank_ivs++;
        }

        const bool rb_en = (ih_.rb_cntl & IH_RB_CNTL__RB_ENABLE_MASK) != 0u;
        if (!rb_en) {
            return;
        }

        const uint32_t rb_size_log2_dw = RDNA4_REG_GET_FIELD(ih_.rb_cntl, IH_RB_CNTL, RB_SIZE);
        const uint32_t ring_bytes =
            (rb_size_log2_dw >= 5u && rb_size_log2_dw <= 18u) ? (4u << rb_size_log2_dw) : 4096u;
        const uint32_t ring_mask = ring_bytes - 1u;

        const uint64_t ring_base =
            ((static_cast<uint64_t>(ih_.rb_base_hi & 0xFFu) << 32) | ih_.rb_base) << 8;

        ih_.timestamp += 1000ULL;

        struct rdna4_ih_iv_entry iv{};
        iv.dw[0] = static_cast<uint32_t>(client_id) |
                   (static_cast<uint32_t>(src_id) << 8) |
                   (static_cast<uint32_t>(ring_id) << 16) |
                   (static_cast<uint32_t>(vmid & 0xFu) << 24);
        iv.dw[1] = static_cast<uint32_t>(ih_.timestamp & 0xFFFFFFFFULL);
        iv.dw[2] = static_cast<uint32_t>((ih_.timestamp >> 32) & 0xFFFFULL);
        iv.dw[3] = static_cast<uint32_t>(pasid);
        iv.dw[4] = d0;
        iv.dw[5] = d1;
        iv.dw[6] = d2;
        iv.dw[7] = d3;

        const uint32_t cur_wptr = ih_.rb_wptr & ring_mask;
        if (ring_base != 0ULL) {
            write_phys_or_gpu(0u, ring_base + cur_wptr, &iv, sizeof(iv));
        }

        const uint32_t next_wptr = (cur_wptr + RDNA4_IH_IV_ENTRY_BYTES) & ring_mask;
        ih_.rb_wptr = next_wptr;

        if ((ih_.rb_cntl & IH_RB_CNTL__WPTR_WRITEBACK_ENABLE_MASK) != 0u) {
            const uint64_t wptr_addr =
                (static_cast<uint64_t>(ih_.wptr_addr_hi) << 32) | ih_.wptr_addr_lo;
            if (wptr_addr != 0ULL) {
                write_phys_or_gpu(0u, wptr_addr, &next_wptr, sizeof(next_wptr));
            }
        }

        if ((ih_.rb_cntl & IH_RB_CNTL__ENABLE_INTR_MASK) != 0u) {
            notify_irq = true;
        }
    }

    /* Signal asynchronous MSI-X worker thread (never re-enters caller's spinlocks!) */
    if (notify_irq) {
        {
            std::lock_guard<std::mutex> lk(irq_mtx_);
            irq_pending_++;
        }
        irq_cv_.notify_one();
    }
}

/* =========================================================================
 * BAR5 MMIO Read / Write Router
 * ========================================================================= */
uint32_t SimNavi44::mmio_read32(uint32_t dword_offset) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return 0xFFFFFFFFu;
    }
    stats_.mmio_reads++;

    /* 1. Fixed Early Bootstrap Registers */
    if (dword_offset == RDNA4_MM_MM_INDEX) {
        return mm_index_;
    }
    if (dword_offset == RDNA4_MM_MM_INDEX_HI) {
        return mm_index_hi_;
    }
    if (dword_offset == RDNA4_MM_MM_DATA) {
        if ((mm_index_ & 0x80000000u) != 0u) {
            /* Indirect VRAM 32-bit read: byte_addr = (mm_index_hi << 31) | (mm_index & 0x7FFFFFFF) */
            const uint64_t vram_addr =
                (static_cast<uint64_t>(mm_index_hi_) << 31) | (mm_index_ & 0x7FFFFFFFu);
            uint32_t val = 0u;
            if (vram_read(vram_addr, &val, sizeof(val)) == RDNA4_OK) {
                return val;
            }
            return 0xFFFFFFFFu;
        }
        /* Indirect MMIO register read */
        return mmio_read32((mm_index_ & 0x7FFFFFFFu) >> 2);
    }
    if (dword_offset == RDNA4_MM_IP_DISCOVERY_VERSION) {
        return 0x00000004u;
    }

    uint32_t out = 0u;

    /* 2. NBIF 6.3.1 (includes 0x0DE3 = kNbifSeg2 + 0x00C3!) */
    if (dword_offset >= bar5_base::kNbifSeg2 && dword_offset < bar5_base::kNbifSeg2 + 0x02E0u) {
        if (nbif_mmio_read(2u, dword_offset - bar5_base::kNbifSeg2, &out)) return out;
    }
    if (dword_offset >= bar5_base::kNbifSeg5 && dword_offset < bar5_base::kNbifSeg5 + 0xE000u) {
        if (nbif_mmio_read(5u, dword_offset - bar5_base::kNbifSeg5, &out)) return out;
    }

    /* 3. OSSSYS / IH 7.0.0 */
    if (dword_offset >= bar5_base::kOsssysSeg0 && dword_offset < bar5_base::kOsssysSeg0 + 0x0400u) {
        if (ih_mmio_read(dword_offset - bar5_base::kOsssysSeg0, &out)) return out;
    }

    /* 4. GC 12.0.0 (seg 0: GFXHUB + SDMA + CP + GRBM; seg 1: RLC + IMU + MES + MEC) */
    if (dword_offset >= bar5_base::kGcSeg0 && dword_offset < bar5_base::kGcSeg0 + 0x2000u) {
        const uint32_t rel = dword_offset - bar5_base::kGcSeg0;
        if (gmc_gc_mmio_read(rel, &out)) return out;
        if (engines_gc_mmio_read(0u, rel, &out)) return out;
    }
    if (dword_offset >= bar5_base::kGcSeg1 && dword_offset < bar5_base::kGcSeg1 + 0x6000u) {
        const uint32_t rel = dword_offset - bar5_base::kGcSeg1;
        if (engines_gc_mmio_read(1u, rel, &out)) return out;
    }

    /* 5. MMHUB 4.1.0 */
    if (dword_offset >= bar5_base::kMmhubSeg0 && dword_offset < bar5_base::kMmhubSeg0 + 0x1000u) {
        if (gmc_mmhub_mmio_read(dword_offset - bar5_base::kMmhubSeg0, &out)) return out;
    }

    /* 6. MP0 / PSP 14.0.2 (includes 0x16061 = kMp0Seg0 + 0x0061!) */
    if (dword_offset >= bar5_base::kMp0Seg0 && dword_offset < bar5_base::kMp0Seg0 + 0x0400u) {
        if (psp_mmio_read(dword_offset - bar5_base::kMp0Seg0, &out)) return out;
    }

    /* 7. MP1 / SMU 14.0.2 */
    if (dword_offset >= bar5_base::kMp1Seg1 && dword_offset < bar5_base::kMp1Seg1 + 0x0400u) {
        if (smu_mmio_read(1u, dword_offset - bar5_base::kMp1Seg1, &out)) return out;
    }

    /* 8. DMU / DCN 4.0.1 */
    if (dword_offset >= bar5_base::kDmuSeg2 && dword_offset < bar5_base::kDmuSeg2 + 0x4000u) {
        if (dcn_mmio_read(2u, dword_offset - bar5_base::kDmuSeg2, &out)) return out;
    }

    /* 9. SDMA 7.0.0 dedicated IP space alias */
    if (dword_offset >= bar5_base::kSdma0Seg0 && dword_offset < bar5_base::kSdma0Seg0 + 0x1000u) {
        if (engines_sdma_mmio_read(0u, dword_offset - bar5_base::kSdma0Seg0, &out)) return out;
    }

    auto it = reg_shadow_.find(dword_offset);
    return (it != reg_shadow_.end()) ? it->second : 0u;
}

void SimNavi44::mmio_write32(uint32_t dword_offset, uint32_t val) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return;
    }
    stats_.mmio_writes++;

    /* 1. Fixed Early Bootstrap Registers */
    if (dword_offset == RDNA4_MM_MM_INDEX) {
        mm_index_ = val;
        return;
    }
    if (dword_offset == RDNA4_MM_MM_INDEX_HI) {
        mm_index_hi_ = val;
        return;
    }
    if (dword_offset == RDNA4_MM_MM_DATA) {
        if ((mm_index_ & 0x80000000u) != 0u) {
            const uint64_t vram_addr =
                (static_cast<uint64_t>(mm_index_hi_) << 31) | (mm_index_ & 0x7FFFFFFFu);
            vram_write(vram_addr, &val, sizeof(val));
            return;
        }
        mmio_write32((mm_index_ & 0x7FFFFFFFu) >> 2, val);
        return;
    }

    /* 2. NBIF 6.3.1 */
    if (dword_offset >= bar5_base::kNbifSeg2 && dword_offset < bar5_base::kNbifSeg2 + 0x02E0u) {
        if (nbif_mmio_write(2u, dword_offset - bar5_base::kNbifSeg2, val)) return;
    }

    /* 3. OSSSYS / IH 7.0.0 */
    if (dword_offset >= bar5_base::kOsssysSeg0 && dword_offset < bar5_base::kOsssysSeg0 + 0x0400u) {
        if (ih_mmio_write(dword_offset - bar5_base::kOsssysSeg0, val)) return;
    }

    /* 4. GC 12.0.0 */
    if (dword_offset >= bar5_base::kGcSeg0 && dword_offset < bar5_base::kGcSeg0 + 0x2000u) {
        const uint32_t rel = dword_offset - bar5_base::kGcSeg0;
        if (gmc_gc_mmio_write(rel, val)) return;
        if (engines_gc_mmio_write(0u, rel, val)) return;
    }
    if (dword_offset >= bar5_base::kGcSeg1 && dword_offset < bar5_base::kGcSeg1 + 0x6000u) {
        const uint32_t rel = dword_offset - bar5_base::kGcSeg1;
        if (engines_gc_mmio_write(1u, rel, val)) return;
    }

    /* 5. MMHUB 4.1.0 */
    if (dword_offset >= bar5_base::kMmhubSeg0 && dword_offset < bar5_base::kMmhubSeg0 + 0x1000u) {
        if (gmc_mmhub_mmio_write(dword_offset - bar5_base::kMmhubSeg0, val)) return;
    }

    /* 6. MP0 / PSP 14.0.2 */
    if (dword_offset >= bar5_base::kMp0Seg0 && dword_offset < bar5_base::kMp0Seg0 + 0x0400u) {
        if (psp_mmio_write(dword_offset - bar5_base::kMp0Seg0, val)) return;
    }

    /* 7. MP1 / SMU 14.0.2 */
    if (dword_offset >= bar5_base::kMp1Seg1 && dword_offset < bar5_base::kMp1Seg1 + 0x0400u) {
        if (smu_mmio_write(1u, dword_offset - bar5_base::kMp1Seg1, val)) return;
    }

    /* 8. DMU / DCN 4.0.1 */
    if (dword_offset >= bar5_base::kDmuSeg2 && dword_offset < bar5_base::kDmuSeg2 + 0x4000u) {
        if (dcn_mmio_write(2u, dword_offset - bar5_base::kDmuSeg2, val)) return;
    }

    /* 9. SDMA 7.0.0 dedicated IP space alias */
    if (dword_offset >= bar5_base::kSdma0Seg0 && dword_offset < bar5_base::kSdma0Seg0 + 0x1000u) {
        if (engines_sdma_mmio_write(0u, dword_offset - bar5_base::kSdma0Seg0, val)) return;
    }

    reg_shadow_[dword_offset] = val;
}

/* =========================================================================
 * BAR2 Doorbell Handlers
 * ========================================================================= */
void SimNavi44::doorbell_write64(uint32_t qword_index, uint64_t val) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (hot_unplugged_) {
        return;
    }
    stats_.doorbell_writes++;

    if (qword_index == RDNA4_DOORBELL_IH) {
        ih_.rb_rptr = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
        return;
    }

    engines_doorbell(qword_index, val);
}

void SimNavi44::doorbell_write32(uint32_t dword_index, uint32_t val) {
    doorbell_write64(dword_index >> 1, static_cast<uint64_t>(val));
}

} /* namespace rdna4 */
