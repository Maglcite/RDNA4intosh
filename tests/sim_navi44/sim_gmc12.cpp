/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * GMC 12.0 (GFXHUB 12.0 + MMHUB 4.1.0) registers and 4-level GFX12 GPUVM
 * Page-Table Walker for Virtual Navi 44 (RX 9060 XT 16GB).
 *
 * Validates GFX12-specific PTE/PDE bit layout:
 *   - AMDGPU_PTE_VALID (bit 0), SYSTEM (bit 1), EXECUTABLE/READABLE/WRITEABLE (bits 4..6)
 *   - AMDGPU_PTE_FRAG [11:7] (64KB fragment = frag >= 4)
 *   - AMDGPU_PTE_MTYPE_GFX12 [55:54] (0=NC, 3=UC)
 *   - AMDGPU_PTE_PRT_GFX12 (bit 56)
 *   - AMDGPU_PTE_DCC (bit 58)
 *   - AMDGPU_PDE_BFS_GFX12 [62:58]
 *   - AMDGPU_PDE_PTE_GFX12 / AMDGPU_PTE_IS_PTE (bit 63, 2MB PDB0 leaf superpage!)
 */

#include "sim_navi44.h"

#include "hw/gmc_12_0_regs.h"
#include "hw/ih_7_0_0_regs.h"

#ifndef regMMMC_VM_FB_LOCATION_TOP
#define regMMMC_VM_FB_LOCATION_TOP 0x0555u
#endif

#include <algorithm>
#include <cstring>

namespace rdna4 {

namespace {

bool read_pt_entry(SimNavi44 &sim, uint64_t table_base_raw, uint64_t index, uint64_t *out_entry) {
    const bool is_sys = (table_base_raw & AMDGPU_PTE_SYSTEM) != 0ULL;
    const uint64_t base_addr = table_base_raw & RDNA4_GPUVM_PTE_ADDR_MASK;
    const uint64_t entry_addr = base_addr + index * sizeof(uint64_t);

    if (is_sys) {
        return sim.dma_read(entry_addr, out_entry, sizeof(uint64_t));
    }

    /* Check VRAM MC aperture [vram_mc_base, vram_mc_base + vram_size) */
    const uint64_t vram_base = sim.gmc().vram_mc_base;
    const uint64_t vram_size = sim.config().vram_size;
    if (entry_addr >= vram_base && (entry_addr - vram_base) + 8ULL <= vram_size) {
        return sim.vram_read(entry_addr - vram_base, out_entry, sizeof(uint64_t)) == RDNA4_OK;
    }

    /* Direct physical VRAM offset [0, vram_size); host DMA page tables MUST set AMDGPU_PTE_SYSTEM */
    if (entry_addr + 8ULL <= vram_size) {
        return sim.vram_read(entry_addr, out_entry, sizeof(uint64_t)) == RDNA4_OK;
    }

    return false;
}

uint32_t check_permissions(uint64_t pte, uint32_t access_mask) {
    uint32_t perm_faults = 0u;
    if ((access_mask & SIM_VM_ACCESS_READ) != 0u && (pte & AMDGPU_PTE_READABLE) == 0ULL) {
        perm_faults |= (1u << 1); /* READ fault */
    }
    if ((access_mask & SIM_VM_ACCESS_WRITE) != 0u && (pte & AMDGPU_PTE_WRITEABLE) == 0ULL) {
        perm_faults |= (1u << 2); /* WRITE fault */
    }
    if ((access_mask & SIM_VM_ACCESS_EXEC) != 0u && (pte & AMDGPU_PTE_EXECUTABLE) == 0ULL) {
        perm_faults |= (1u << 3); /* EXEC fault */
    }
    return perm_faults;
}

} /* namespace */

void SimNavi44::gmc_bind_vmid_root(uint32_t vmid, uint64_t pd_addr, uint32_t depth) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (vmid >= 16u) {
        return;
    }
    auto &ctx = gmc_.gc_ctx[vmid];
    ctx.pt_base = pd_addr;
    ctx.bound_by_mes = true;
    if ((ctx.cntl & GCVM_CONTEXT1_CNTL__ENABLE_CONTEXT_MASK) == 0u) {
        ctx.cntl = RDNA4_REG_SET_FIELD(ctx.cntl, GCVM_CONTEXT1_CNTL, ENABLE_CONTEXT, 1u);
        ctx.cntl = RDNA4_REG_SET_FIELD(ctx.cntl, GCVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH, depth);
    }
}

void SimNavi44::gmc_record_fault(uint32_t vmid, uint64_t gpu_va, uint32_t status_bits, bool is_write) {
    uint32_t st = status_bits;
    st = RDNA4_REG_SET_FIELD(st, GCVM_L2_PROTECTION_FAULT_STATUS_LO32, VMID, vmid & 0xFu);
    st = RDNA4_REG_SET_FIELD(st, GCVM_L2_PROTECTION_FAULT_STATUS_LO32, RW, is_write ? 1u : 0u);

    gmc_.fault_status_lo         = st;
    stats_.vm_faults++;
    stats_.last_vm_fault_addr    = gpu_va;
    stats_.last_vm_fault_status  = st;

    const uint64_t page_addr = gpu_va >> RDNA4_GPUVM_PAGE_SHIFT;
    inject_ih_iv(SOC21_IH_CLIENTID_VMC,
                 VMC_1_0__SRCID__VM_FAULT,
                 0u,
                 static_cast<uint8_t>(vmid & 0xFu),
                 0u,
                 static_cast<uint32_t>(page_addr & 0xFFFFFFFFULL),
                 static_cast<uint32_t>((page_addr >> 32) & 0xFFFFFFFFULL),
                 st,
                 0u);
}

bool SimNavi44::gmc_translate(uint32_t vmid, uint64_t gpu_va, uint32_t access_mask,
                              GmcTranslation *out) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    if (vmid >= 16u || out == nullptr) {
        return false;
    }

    std::memset(out, 0, sizeof(*out));
    const bool is_write = (access_mask & SIM_VM_ACCESS_WRITE) != 0u;

    /* ---------------------------------------------------------------------
     * VMID 0: Direct VRAM MC Aperture + GART 1-Level Page Table
     * --------------------------------------------------------------------- */
    if (vmid == 0u) {
        if (gpu_va >= gmc_.vram_mc_base &&
            gpu_va < gmc_.vram_mc_base + cfg_.vram_size) {
            out->phys_addr = gpu_va - gmc_.vram_mc_base;
            out->is_system = false;
            out->mtype     = static_cast<uint8_t>(RDNA4_MTYPE_NC);
            stats_.vm_translations++;
            return true;
        }

        const auto &c0 = gmc_.gc_ctx[0];
        const bool enabled = (c0.cntl & GCVM_CONTEXT0_CNTL__ENABLE_CONTEXT_MASK) != 0u;
        const uint64_t page_num = gpu_va >> RDNA4_GPUVM_PAGE_SHIFT;

        if (enabled && c0.pt_base != 0ULL &&
            page_num >= c0.start_page && page_num <= c0.end_page) {
            const uint64_t idx = page_num - c0.start_page;
            uint64_t pte = 0ULL;
            if (!read_pt_entry(*this, c0.pt_base, idx, &pte) ||
                (pte & AMDGPU_PTE_VALID) == 0ULL) {
                uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                                  PERMISSION_FAULTS, 1u);
                gmc_record_fault(0u, gpu_va, st, is_write);
                return false;
            }
            const uint32_t pf = check_permissions(pte, access_mask);
            if (pf != 0u) {
                uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                                  PERMISSION_FAULTS, pf);
                gmc_record_fault(0u, gpu_va, st, is_write);
                return false;
            }
            out->phys_addr   = (pte & RDNA4_GPUVM_PTE_ADDR_MASK) | (gpu_va & 0xFFFULL);
            out->is_system   = (pte & AMDGPU_PTE_SYSTEM) != 0ULL;
            out->dcc_enabled = (pte & AMDGPU_PTE_DCC) != 0ULL;
            out->mtype       = static_cast<uint8_t>((pte >> 54) & 0x3ULL);
            out->frag        = static_cast<uint8_t>((pte >> 7) & 0x1FULL);
            stats_.vm_translations++;
            if (out->dcc_enabled) {
                stats_.vm_dcc_translations++;
            }
            return true;
        }

        /* Fault on unmapped VMID 0 access */
        uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                          MAPPING_ERROR, 1u);
        gmc_record_fault(0u, gpu_va, st, is_write);
        return false;
    }

    /* ---------------------------------------------------------------------
     * VMID 1..15: 4-Level GFX12 GPUVM Page-Table Walk (PDB2 -> PDB1 -> PDB0 -> PTB)
     * --------------------------------------------------------------------- */
    const auto &ctx = gmc_.gc_ctx[vmid];
    const bool enabled = (ctx.cntl & GCVM_CONTEXT1_CNTL__ENABLE_CONTEXT_MASK) != 0u ||
                         ctx.bound_by_mes;
    if (!enabled || ctx.pt_base == 0ULL) {
        uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                          WALKER_ERROR, 1u);
        gmc_record_fault(vmid, gpu_va, st, is_write);
        return false;
    }

    /* Enforce [start_page, end_page] aperture bounds for VMID 1..15 */
    const uint64_t page_num = gpu_va >> RDNA4_GPUVM_PAGE_SHIFT;
    if ((!ctx.bound_by_mes || ctx.end_page != 0ULL) &&
        (page_num < ctx.start_page || page_num > ctx.end_page)) {
        uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                          MAPPING_ERROR, 1u);
        gmc_record_fault(vmid, gpu_va, st, is_write);
        return false;
    }

    const uint32_t depth = RDNA4_REG_GET_FIELD(ctx.cntl, GCVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH);
    const uint32_t effective_depth = (depth == 0u && ctx.bound_by_mes) ? 3u : depth;

    /* 9 bits per level:
     *   level 3 (PDB2): bits [47:39]
     *   level 2 (PDB1): bits [38:30]
     *   level 1 (PDB0): bits [29:21] (2 MiB huge page if AMDGPU_PDE_PTE_GFX12 bit 63 set!)
     *   level 0 (PTB):  bits [20:12] (4 KiB page, or 64 KiB if PTE_FRAG >= 4)
     */
    uint64_t cur_table = ctx.pt_base;
    for (int level = static_cast<int>(effective_depth); level >= 0; --level) {
        const uint32_t shift = 12u + static_cast<uint32_t>(level) * 9u;
        const uint64_t idx   = (gpu_va >> shift) & 0x1FFULL;

        uint64_t entry = 0ULL;
        if (!read_pt_entry(*this, cur_table, idx, &entry)) {
            uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                              WALKER_ERROR, static_cast<uint32_t>(level + 1));
            gmc_record_fault(vmid, gpu_va, st, is_write);
            return false;
        }

        const bool is_valid = (entry & AMDGPU_PTE_VALID) != 0ULL;
        const bool is_prt   = (entry & AMDGPU_PTE_PRT_GFX12) != 0ULL;

        if (!is_valid) {
            if (level == 0 && is_prt && (entry & AMDGPU_PTE_IS_PTE) != 0ULL) {
                /* PRT (Partially Resident Texture): valid unmapped tile -> zero reads, drop writes */
                out->is_prt = true;
                stats_.vm_translations++;
                return true;
            }
            uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                              PERMISSION_FAULTS, 1u);
            gmc_record_fault(vmid, gpu_va, st, is_write);
            return false;
        }

        /* Check for 2 MiB superpage at PDB0 (level 1) via GFX12 bit 63 (AMDGPU_PDE_PTE_GFX12) */
        const bool is_leaf = (level == 0) ||
                             (level == 1 && (entry & AMDGPU_PDE_PTE_GFX12) != 0ULL);

        if (is_leaf) {
            /* GFX12 hardware requires AMDGPU_PTE_IS_PTE (bit 63) on level-0 leaf PTEs */
            if (level == 0 && (entry & AMDGPU_PTE_IS_PTE) == 0ULL) {
                uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                                  WALKER_ERROR, 1u);
                gmc_record_fault(vmid, gpu_va, st, is_write);
                return false;
            }
            const uint32_t pf = check_permissions(entry, access_mask);
            if (pf != 0u) {
                uint32_t st = RDNA4_REG_SET_FIELD(0u, GCVM_L2_PROTECTION_FAULT_STATUS_LO32,
                                                  PERMISSION_FAULTS, pf);
                gmc_record_fault(vmid, gpu_va, st, is_write);
                return false;
            }

            const uint64_t leaf_mask = (1ULL << shift) - 1ULL;
            const uint64_t base_phys = (entry & RDNA4_GPUVM_PTE_ADDR_MASK) & ~leaf_mask;
            out->phys_addr   = base_phys | (gpu_va & leaf_mask);
            out->is_system   = (entry & AMDGPU_PTE_SYSTEM) != 0ULL;
            out->dcc_enabled = (entry & AMDGPU_PTE_DCC) != 0ULL;
            out->mtype       = static_cast<uint8_t>((entry >> 54) & 0x3ULL);
            out->frag        = static_cast<uint8_t>((entry >> 7) & 0x1FULL);
            out->is_huge_2m  = (level == 1);
            out->is_huge_64k = (level == 0 && out->frag >= 4u);

            stats_.vm_translations++;
            if (out->is_huge_2m) {
                stats_.vm_huge_2m_translations++;
            } else if (out->is_huge_64k) {
                stats_.vm_huge_64k_translations++;
            }
            if (out->dcc_enabled) {
                stats_.vm_dcc_translations++;
            }
            return true;
        }

        /* Advance to next directory/table level */
        cur_table = entry;
    }

    return false;
}

bool SimNavi44::gmc_read(uint32_t vmid, uint64_t gpu_va, void *dst, uint64_t len,
                         uint32_t access_mask) {
    if (len == 0ULL) {
        return true;
    }
    auto *out_bytes = static_cast<uint8_t *>(dst);
    uint64_t done = 0ULL;

    while (done < len) {
        const uint64_t cur_va    = gpu_va + done;
        const uint64_t page_rem  = RDNA4_GPUVM_PAGE_SIZE - (cur_va & (RDNA4_GPUVM_PAGE_SIZE - 1ULL));
        const uint64_t chunk_len = std::min(len - done, page_rem);

        GmcTranslation tr{};
        if (!gmc_translate(vmid, cur_va, access_mask, &tr)) {
            return false;
        }

        if (tr.is_prt) {
            std::memset(out_bytes + done, 0, static_cast<size_t>(chunk_len));
        } else if (tr.is_system) {
            if (!dma_read(tr.phys_addr, out_bytes + done, chunk_len)) {
                return false;
            }
        } else {
            uint64_t vram_off = tr.phys_addr;
            if (vram_off >= gmc_.vram_mc_base &&
                vram_off < gmc_.vram_mc_base + cfg_.vram_size) {
                vram_off -= gmc_.vram_mc_base;
            }
            if (vram_read(vram_off, out_bytes + done, chunk_len) != RDNA4_OK) {
                return false;
            }
        }
        done += chunk_len;
    }
    return true;
}

bool SimNavi44::gmc_write(uint32_t vmid, uint64_t gpu_va, const void *src, uint64_t len) {
    if (len == 0ULL) {
        return true;
    }
    const auto *in_bytes = static_cast<const uint8_t *>(src);
    uint64_t done = 0ULL;

    while (done < len) {
        const uint64_t cur_va    = gpu_va + done;
        const uint64_t page_rem  = RDNA4_GPUVM_PAGE_SIZE - (cur_va & (RDNA4_GPUVM_PAGE_SIZE - 1ULL));
        const uint64_t chunk_len = std::min(len - done, page_rem);

        GmcTranslation tr{};
        if (!gmc_translate(vmid, cur_va, SIM_VM_ACCESS_WRITE, &tr)) {
            return false;
        }

        if (tr.is_prt) {
            /* PRT writes silently dropped */
        } else if (tr.is_system) {
            if (!dma_write(tr.phys_addr, in_bytes + done, chunk_len)) {
                return false;
            }
        } else {
            uint64_t vram_off = tr.phys_addr;
            if (vram_off >= gmc_.vram_mc_base &&
                vram_off < gmc_.vram_mc_base + cfg_.vram_size) {
                vram_off -= gmc_.vram_mc_base;
            }
            if (vram_write(vram_off, in_bytes + done, chunk_len) != RDNA4_OK) {
                return false;
            }
        }
        done += chunk_len;
    }
    return true;
}

bool SimNavi44::gmc_gc_mmio_read(uint32_t reg_off, uint32_t *out) {
    /* Per-VMID 0..15 Context Registers (GFXHUB) */
    if (reg_off >= regGCVM_CONTEXT0_CNTL && reg_off < regGCVM_CONTEXT0_CNTL + 16u) {
        *out = gmc_.gc_ctx[reg_off - regGCVM_CONTEXT0_CNTL].cntl;
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        const bool hi       = (idx & 1u) != 0u;
        *out = hi ? static_cast<uint32_t>(gmc_.gc_ctx[vmid].pt_base >> 32)
                  : static_cast<uint32_t>(gmc_.gc_ctx[vmid].pt_base & 0xFFFFFFFFULL);
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        const bool hi       = (idx & 1u) != 0u;
        *out = hi ? static_cast<uint32_t>(gmc_.gc_ctx[vmid].start_page >> 32)
                  : static_cast<uint32_t>(gmc_.gc_ctx[vmid].start_page & 0xFFFFFFFFULL);
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        const bool hi       = (idx & 1u) != 0u;
        *out = hi ? static_cast<uint32_t>(gmc_.gc_ctx[vmid].end_page >> 32)
                  : static_cast<uint32_t>(gmc_.gc_ctx[vmid].end_page & 0xFFFFFFFFULL);
        return true;
    }

    /* TLB Invalidation Engines 0..17 (ENG0..15 GPU rings, ENG17 CPU flush) */
    if (reg_off >= regGCVM_INVALIDATE_ENG0_SEM && reg_off < regGCVM_INVALIDATE_ENG0_SEM + 18u) {
        *out = GCVM_INVALIDATE_ENG0_SEM__SEMAPHORE_MASK;
        return true;
    }
    if (reg_off >= regGCVM_INVALIDATE_ENG0_ACK && reg_off < regGCVM_INVALIDATE_ENG0_ACK + 18u) {
        *out = gmc_.inv_eng_ack[reg_off - regGCVM_INVALIDATE_ENG0_ACK];
        return true;
    }

    switch (reg_off) {
        case regGCMC_VM_FB_LOCATION_BASE:
            *out = static_cast<uint32_t>((gmc_.vram_mc_base >> 24) & 0xFFFFFFULL);
            return true;
        case regGCMC_VM_FB_LOCATION_TOP:
            *out = static_cast<uint32_t>((gmc_.vram_mc_top >> 24) & 0xFFFFFFULL);
            return true;
        case regGCMC_VM_FB_OFFSET:
            *out = static_cast<uint32_t>((gmc_.fb_offset >> 24) & 0xFFFFFFULL);
            return true;
        case regGCVM_L2_CNTL:
            *out = gmc_.l2_cntl;
            return true;
        case regGCVM_L2_CNTL2:
            *out = gmc_.l2_cntl2;
            return true;
        case regGCVM_L2_CNTL3:
            *out = gmc_.l2_cntl3;
            return true;
        case regGCVM_L2_CNTL4:
            *out = gmc_.l2_cntl4;
            return true;
        case regGCVM_L2_CNTL5:
            *out = gmc_.l2_cntl5;
            return true;
        case regGCVM_L2_PROTECTION_FAULT_CNTL:
            *out = gmc_.fault_cntl;
            return true;
        case regGCVM_L2_PROTECTION_FAULT_CNTL2:
            *out = gmc_.fault_cntl2;
            return true;
        case regGCVM_L2_PROTECTION_FAULT_STATUS_LO32:
            *out = gmc_.fault_status_lo;
            return true;
        default:
            return false;
    }
}

bool SimNavi44::gmc_gc_mmio_write(uint32_t reg_off, uint32_t val) {
    if (reg_off >= regGCVM_CONTEXT0_CNTL && reg_off < regGCVM_CONTEXT0_CNTL + 16u) {
        gmc_.gc_ctx[reg_off - regGCVM_CONTEXT0_CNTL].cntl = val;
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        auto &ctx = gmc_.gc_ctx[vmid];
        if ((idx & 1u) != 0u) {
            ctx.pt_base = (ctx.pt_base & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(val) << 32);
        } else {
            ctx.pt_base = (ctx.pt_base & 0xFFFFFFFF00000000ULL) | val;
        }
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_START_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        auto &ctx = gmc_.gc_ctx[vmid];
        if ((idx & 1u) != 0u) {
            ctx.start_page = (ctx.start_page & 0x00000000FFFFFFFFULL) |
                             (static_cast<uint64_t>(val & 0xFu) << 32);
        } else {
            ctx.start_page = (ctx.start_page & 0xFFFFFFFF00000000ULL) | val;
        }
        return true;
    }
    if (reg_off >= regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32 &&
        reg_off < regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regGCVM_CONTEXT0_PAGE_TABLE_END_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        auto &ctx = gmc_.gc_ctx[vmid];
        if ((idx & 1u) != 0u) {
            ctx.end_page = (ctx.end_page & 0x00000000FFFFFFFFULL) |
                           (static_cast<uint64_t>(val & 0xFu) << 32);
        } else {
            ctx.end_page = (ctx.end_page & 0xFFFFFFFF00000000ULL) | val;
        }
        return true;
    }

    /* TLB Invalidation Engines 0..17 (ENG0..15 GPU rings, ENG17 CPU flush) */
    if (reg_off >= regGCVM_INVALIDATE_ENG0_REQ && reg_off < regGCVM_INVALIDATE_ENG0_REQ + 18u) {
        const uint32_t eng = reg_off - regGCVM_INVALIDATE_ENG0_REQ;
        const uint32_t vmid_mask = val & GCVM_INVALIDATE_ENG0_REQ__PER_VMID_INVALIDATE_REQ_MASK;
        gmc_.inv_eng_ack[eng] = vmid_mask;
        if ((val & GCVM_INVALIDATE_ENG0_REQ__CLEAR_PROTECTION_FAULT_STATUS_ADDR_MASK) != 0u) {
            gmc_.fault_status_lo = 0u;
        }
        stats_.vm_tlb_flushes++;
        return true;
    }
    if ((reg_off >= regGCVM_INVALIDATE_ENG0_SEM && reg_off < regGCVM_INVALIDATE_ENG0_SEM + 18u) ||
        (reg_off >= regGCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32 &&
         reg_off < regGCVM_INVALIDATE_ENG0_ADDR_RANGE_LO32 + 36u)) {
        return true;
    }

    switch (reg_off) {
        case regGCMC_VM_FB_LOCATION_BASE:
            gmc_.vram_mc_base = static_cast<uint64_t>(val & 0xFFFFFFu) << 24;
            return true;
        case regGCMC_VM_FB_LOCATION_TOP:
            gmc_.vram_mc_top = (static_cast<uint64_t>(val & 0xFFFFFFu) << 24) | 0xFFFFFFULL;
            return true;
        case regGCMC_VM_FB_OFFSET:
            gmc_.fb_offset = static_cast<uint64_t>(val & 0xFFFFFFu) << 24;
            return true;
        case regGCMC_VM_SYSTEM_APERTURE_LOW_ADDR:
            gmc_.sys_aper_low = static_cast<uint64_t>(val & 0x3FFFFFFFu) << 18;
            return true;
        case regGCMC_VM_SYSTEM_APERTURE_HIGH_ADDR:
            gmc_.sys_aper_high = static_cast<uint64_t>(val & 0x3FFFFFFFu) << 18;
            return true;
        case regGCVM_L2_CNTL:
            gmc_.l2_cntl = val;
            return true;
        case regGCVM_L2_CNTL2:
            gmc_.l2_cntl2 = val;
            return true;
        case regGCVM_L2_CNTL3:
            gmc_.l2_cntl3 = val;
            return true;
        case regGCVM_L2_CNTL4:
            gmc_.l2_cntl4 = val;
            return true;
        case regGCVM_L2_CNTL5:
            gmc_.l2_cntl5 = val;
            return true;
        case regGCVM_L2_PROTECTION_FAULT_CNTL:
            gmc_.fault_cntl = val;
            if ((val & GCVM_L2_PROTECTION_FAULT_CNTL__CLEAR_PROTECTION_FAULT_STATUS_ADDR_MASK) != 0u) {
                gmc_.fault_status_lo = 0u;
            }
            return true;
        case regGCVM_L2_PROTECTION_FAULT_CNTL2:
            gmc_.fault_cntl2 = val;
            return true;
        default:
            return false;
    }
}

bool SimNavi44::gmc_mmhub_mmio_read(uint32_t reg_off, uint32_t *out) {
    if (reg_off >= regMMVM_CONTEXT0_CNTL && reg_off < regMMVM_CONTEXT0_CNTL + 16u) {
        *out = gmc_.mm_ctx[reg_off - regMMVM_CONTEXT0_CNTL].cntl;
        return true;
    }
    if (reg_off >= regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 &&
        reg_off < regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        *out = ((idx & 1u) != 0u)
                   ? static_cast<uint32_t>(gmc_.mm_ctx[vmid].pt_base >> 32)
                   : static_cast<uint32_t>(gmc_.mm_ctx[vmid].pt_base & 0xFFFFFFFFULL);
        return true;
    }

    /* MMHUB TLB Invalidation Engines 0..17 */
    if (reg_off >= regMMVM_INVALIDATE_ENG0_SEM && reg_off < regMMVM_INVALIDATE_ENG0_SEM + 18u) {
        *out = MMVM_INVALIDATE_ENG0_SEM__SEMAPHORE_MASK;
        return true;
    }
    if (reg_off >= regMMVM_INVALIDATE_ENG0_ACK && reg_off < regMMVM_INVALIDATE_ENG0_ACK + 18u) {
        *out = gmc_.mm_inv_eng_ack[reg_off - regMMVM_INVALIDATE_ENG0_ACK];
        return true;
    }

    switch (reg_off) {
        case regMMMC_VM_FB_LOCATION_BASE:
            *out = static_cast<uint32_t>((gmc_.vram_mc_base >> 24) & 0xFFFFFFULL);
            return true;
        case regMMMC_VM_FB_LOCATION_TOP:
            *out = static_cast<uint32_t>((gmc_.vram_mc_top >> 24) & 0xFFFFFFULL);
            return true;
        case regMMVM_CONTEXTS_DISABLE:
            *out = gmc_.ctx_disable_mask;
            return true;
        case regMMVM_L2_PROTECTION_FAULT_STATUS_LO32:
            *out = gmc_.fault_status_lo;
            return true;
        default:
            return false;
    }
}

bool SimNavi44::gmc_mmhub_mmio_write(uint32_t reg_off, uint32_t val) {
    if (reg_off >= regMMVM_CONTEXT0_CNTL && reg_off < regMMVM_CONTEXT0_CNTL + 16u) {
        gmc_.mm_ctx[reg_off - regMMVM_CONTEXT0_CNTL].cntl = val;
        return true;
    }
    if (reg_off >= regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 &&
        reg_off < regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32 + 32u) {
        const uint32_t idx  = reg_off - regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32;
        const uint32_t vmid = idx / 2u;
        auto &ctx = gmc_.mm_ctx[vmid];
        if ((idx & 1u) != 0u) {
            ctx.pt_base = (ctx.pt_base & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(val) << 32);
        } else {
            ctx.pt_base = (ctx.pt_base & 0xFFFFFFFF00000000ULL) | val;
        }
        return true;
    }

    /* MMHUB TLB Invalidation Engines 0..17 */
    if (reg_off >= regMMVM_INVALIDATE_ENG0_REQ && reg_off < regMMVM_INVALIDATE_ENG0_REQ + 18u) {
        const uint32_t eng = reg_off - regMMVM_INVALIDATE_ENG0_REQ;
        gmc_.mm_inv_eng_ack[eng] = val & MMVM_INVALIDATE_ENG0_REQ__PER_VMID_INVALIDATE_REQ_MASK;
        stats_.vm_tlb_flushes++;
        return true;
    }
    if ((reg_off >= regMMVM_INVALIDATE_ENG0_SEM && reg_off < regMMVM_INVALIDATE_ENG0_SEM + 18u) ||
        (reg_off >= regMMVM_INVALIDATE_ENG0_ADDR_RANGE_LO32 &&
         reg_off < regMMVM_INVALIDATE_ENG0_ADDR_RANGE_LO32 + 36u)) {
        return true;
    }

    switch (reg_off) {
        case regMMMC_VM_FB_LOCATION_TOP:
            gmc_.vram_mc_top = (static_cast<uint64_t>(val & 0xFFFFFFu) << 24) | 0xFFFFFFULL;
            return true;
        case regMMVM_CONTEXTS_DISABLE:
            gmc_.ctx_disable_mask = val;
            return true;
        default:
            return false;
    }
}

} /* namespace rdna4 */
