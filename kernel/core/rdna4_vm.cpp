/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * 4-Level 48-bit GFX12 Per-Process GPU Virtual Memory Manager
 * (PDB2 -> PDB1 -> PDB0 -> PTB) with 2 MiB Superpage (PDB0 leaf) and
 * 64 KiB Fragment (PTB FRAG=4) optimizations, DCC & PRT support.
 *
 * GFX12 PDE/PTE bit layouts and VMID register formats derived from upstream
 * Linux amdgpu ({gmc_v12_0,gfxhub_v12_0,mmhub_v4_1_0,amdgpu_vm_pt}.c,
 * Copyright Advanced Micro Devices, Inc., MIT).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/gmc_12_0_regs.h"

/* =========================================================================
 * 4-Level 48-bit GFX12 Page Table Geometry
 *   VA[47:39] -> PDB2 (level 0, 512 entries, 512 GiB / entry)
 *   VA[38:30] -> PDB1 (level 1, 512 entries,   1 GiB / entry, BFS=0 since translate_further=false)
 *   VA[29:21] -> PDB0 (level 2, 512 entries,   2 MiB / entry, leaf or PTB ptr)
 *   VA[20:12] -> PTB  (level 3, 512 entries,   4 KiB / entry, FRAG=4 for 64K)
 * ========================================================================= */
#define RDNA4_VM_VA_LIMIT            (1ULL << 48)
#define RDNA4_VM_MAX_PFN             (1ULL << 36) /* 256 TiB / 4 KiB */
#define RDNA4_VM_ENTRIES_PER_TABLE   512u
#define RDNA4_VM_TABLE_BYTES         4096ULL
#define RDNA4_VM_FRAG_64K            4u           /* 4 KiB << 4 = 64 KiB */
#define RDNA4_VM_FRAG_2M             9u           /* 4 KiB << 9 = 2 MiB  */
#define RDNA4_VM_FRAG_MASK           AMDGPU_PTE_FRAG(0x1Fu)

#define RDNA4_VM_LEVEL_PDB2          0u
#define RDNA4_VM_LEVEL_PDB1          1u
#define RDNA4_VM_LEVEL_PDB0          2u
#define RDNA4_VM_LEVEL_PTB           3u
#define RDNA4_VM_PT_POOL_MAX_PAGES   512u /* Up to 2 MiB of cached 4 KiB VRAM PT blocks per VM */

/* Per gmc_v12_0.c:497-508, GC 12.0.x uses translate_further=false -> BFS=0 on all PDEs */
#define RDNA4_VM_PDE_SYS_FLAGS       (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED)

#define RDNA4_VM_GC_CTX_DIST         (regGCVM_CONTEXT1_CNTL - regGCVM_CONTEXT0_CNTL)
#define RDNA4_VM_GC_ADDR_DIST        (regGCVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 - \
                                      regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32)
#define RDNA4_VM_MM_CTX_DIST         (regMMVM_CONTEXT1_CNTL - regMMVM_CONTEXT0_CNTL)
#define RDNA4_VM_MM_ADDR_DIST        (regMMVM_CONTEXT1_PAGE_TABLE_BASE_ADDR_LO32 - \
                                      regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32)

#define WREG32_SOC24_OFFSET(adev, hwip, inst, reg_sym, offset, val) \
    rdna4_wreg32((adev), rdna4_reg_addr((adev), (hwip), (inst), reg_sym##_BASE_IDX, (reg_sym) + (offset)), (val))

/* =========================================================================
 * Internal Page-Table Node & VM Context Structures
 * ========================================================================= */
struct rdna4_vm_pt_node {
    bool                      in_vram;       /* True when backed by CPU-visible BAR0 VRAM */
    struct rdna4_vram_region  vram_reg;      /* Valid when in_vram == true */
    struct rdna4_dma_buf      dma;           /* Valid when in_vram == false (sim/fallback) */
    void                     *cpu_ptr;       /* 512 x uint64_t CPU-accessible table pointer */
    uint64_t                  pde_entry;     /* Pre-encoded PDE pointing to this node */
    struct rdna4_vm_pt_node **children;      /* 512 child ptrs (NULL on leaf PTB nodes) */
    struct rdna4_vm_pt_node  *deferred_next; /* Intrusive list for post-TLB-flush free */
    uint32_t                  frag64k_mask;  /* PTB: bit g set iff 64 KiB group [g*16..g*16+15] has FRAG!=0 */
    uint64_t                  entry_mask[8]; /* PTB: non-zero PTE bits; PDB0: 2 MiB leaf superpage bits */
};

struct rdna4_vm_context {
    struct rdna4_device     *adev;
    uint64_t                 vm_id;          /* Unique monotonic VM identifier (never reused) */
    uint64_t                 map_generation; /* Bumped on every map/unmap for lazy VM flushes */
    uint32_t                 last_vmid;      /* Last hardware VMID hint (0 or 1..7) */
    uint64_t                 pd_addr;        /* Encoded root PDB2 address for HW regs */
    struct rdna4_vm_pt_node *root;           /* PDB2 root node */
    struct rdna4_vm_pt_node *vram_pt_pool;   /* Recycled 4 KiB VRAM PT blocks (under vm->lock) */
    uint32_t                 vram_pt_pool_count;
    rdna4_mutex_t            lock;
};

/* =========================================================================
 * Page-Table Node Alloc / Free / Index Helpers
 * ========================================================================= */
static inline uint32_t vm_idx_pdb2(uint64_t va) { return (uint32_t)((va >> 39) & 0x1FFULL); }
static inline uint32_t vm_idx_pdb1(uint64_t va) { return (uint32_t)((va >> 30) & 0x1FFULL); }
static inline uint32_t vm_idx_pdb0(uint64_t va) { return (uint32_t)((va >> 21) & 0x1FFULL); }
static inline uint32_t vm_idx_ptb (uint64_t va) { return (uint32_t)((va >> 12) & 0x1FFULL); }

static inline bool vm_mask_test(const uint64_t mask[8], uint32_t idx) {
    return (mask[idx >> 6] & (1ULL << (idx & 63u))) != 0ULL;
}
static inline void vm_mask_set(uint64_t mask[8], uint32_t idx) {
    mask[idx >> 6] |= (1ULL << (idx & 63u));
}
static inline void vm_mask_clear(uint64_t mask[8], uint32_t idx) {
    mask[idx >> 6] &= ~(1ULL << (idx & 63u));
}

static inline void vm_sync_node(struct rdna4_vm_pt_node *node)
{
    if (!node)
        return;
    if (!node->in_vram)
        rdna4_dma_sync_for_device(&node->dma);
}

static struct rdna4_vm_pt_node *vm_alloc_node(struct rdna4_vm_context *vm,
                                              struct rdna4_device *adev,
                                              uint32_t level)
{
    struct rdna4_vm_pt_node *node = NULL;
    int r;

    /* Fast-path: pop a recycled 4 KiB VRAM PT block from this VM's private pool (caller holds vm->lock) */
    if (vm && vm->vram_pt_pool != NULL) {
        node = vm->vram_pt_pool;
        vm->vram_pt_pool = node->deferred_next;
        node->deferred_next = NULL;
        if (vm->vram_pt_pool_count > 0u)
            vm->vram_pt_pool_count--;

        if (level < RDNA4_VM_LEVEL_PTB && node->children == NULL) {
            node->children = (struct rdna4_vm_pt_node **)rdna4_zalloc(
                RDNA4_VM_ENTRIES_PER_TABLE * sizeof(struct rdna4_vm_pt_node *));
            if (!node->children) {
                /* Return block to pool and fail cleanly */
                node->deferred_next = vm->vram_pt_pool;
                vm->vram_pt_pool = node;
                vm->vram_pt_pool_count++;
                return NULL;
            }
        }
        node->frag64k_mask = 0u;
        memset(node->entry_mask, 0, sizeof(node->entry_mask));
        memset(node->cpu_ptr, 0, (size_t)RDNA4_VM_TABLE_BYTES);
        rdna4_wmb();
        rdna4_nbif_hdp_flush(adev);
        return node;
    }

    node = (struct rdna4_vm_pt_node *)rdna4_zalloc(sizeof(*node));
    if (!node)
        return NULL;

    /*
     * Per upstream amdgpu_vm_pt.c:463-464, discrete GFX12 GPUs place user
     * PDB2/PDB1/PDB0/PTB pages in VRAM with PDE = (vram_pa | AMDGPU_PTE_VALID)
     * (no SYSTEM/SNOOPED bits, avoiding TB3 PCIe walker round-trips). Fall back
     * to host DMA on simulator or if CPU-visible BAR0 VRAM is exhausted.
     */
    if (!adev->is_simulated && adev->vram_alloc != NULL && adev->bus.vram_cpu_ptr != NULL) {
        if (rdna4_vram_alloc(adev, RDNA4_VM_TABLE_BYTES, RDNA4_PAGE_SIZE, true,
                             &node->vram_reg) == RDNA4_OK) {
            void *ptr = adev->bus.vram_cpu_ptr(adev->bus.ctx,
                                               node->vram_reg.offset,
                                               RDNA4_VM_TABLE_BYTES);
            if (ptr != NULL) {
                uint64_t vram_pa = node->vram_reg.offset + adev->gmc.fb_offset;
                memset(ptr, 0, (size_t)RDNA4_VM_TABLE_BYTES);
                rdna4_wmb();
                /* Flush zeroed child PT through HDP before any parent PDE can point to it */
                rdna4_nbif_hdp_flush(adev);
                node->in_vram   = true;
                node->cpu_ptr   = ptr;
                node->pde_entry = (vram_pa & RDNA4_GPUVM_PTE_ADDR_MASK) | AMDGPU_PTE_VALID;
            } else {
                rdna4_vram_free(adev, &node->vram_reg);
                memset(&node->vram_reg, 0, sizeof(node->vram_reg));
            }
        }
    }

    if (!node->in_vram) {
        r = rdna4_dma_alloc(&node->dma, RDNA4_VM_TABLE_BYTES, RDNA4_PAGE_SIZE,
                            RDNA4_DMA_UNCACHED | RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO);
        if (r != RDNA4_OK) {
            rdna4_free(node, sizeof(*node));
            return NULL;
        }
        node->cpu_ptr   = node->dma.cpu_addr;
        node->pde_entry = (node->dma.dma_addr & RDNA4_GPUVM_PTE_ADDR_MASK) |
                          RDNA4_VM_PDE_SYS_FLAGS;
    }

    if (level < RDNA4_VM_LEVEL_PTB) {
        node->children = (struct rdna4_vm_pt_node **)rdna4_zalloc(
            RDNA4_VM_ENTRIES_PER_TABLE * sizeof(struct rdna4_vm_pt_node *));
        if (!node->children) {
            if (node->in_vram)
                rdna4_vram_free(adev, &node->vram_reg);
            else
                rdna4_dma_free_guarded(adev, &node->dma);
            rdna4_free(node, sizeof(*node));
            return NULL;
        }
    }

    if (!node->in_vram && adev->bus.sim_register_dma &&
        node->dma.dma_addr && node->dma.cpu_addr) {
        adev->bus.sim_register_dma(adev->bus.ctx,
                                   node->dma.dma_addr,
                                   node->dma.cpu_addr,
                                   node->dma.size);
    }

    return node;
}

/* Bounded recursion depth <= 4 (PDB2 -> PDB1 -> PDB0 -> PTB): tiny kernel stack */
static void vm_free_node(struct rdna4_device *adev,
                         struct rdna4_vm_pt_node *node,
                         uint32_t level)
{
    if (!node)
        return;

    if (node->children) {
        if (level < RDNA4_VM_LEVEL_PTB) {
            for (uint32_t i = 0; i < RDNA4_VM_ENTRIES_PER_TABLE; i++) {
                if (node->children[i]) {
                    vm_free_node(adev, node->children[i], level + 1u);
                    node->children[i] = NULL;
                }
            }
        }
        rdna4_free(node->children,
                   RDNA4_VM_ENTRIES_PER_TABLE * sizeof(struct rdna4_vm_pt_node *));
        node->children = NULL;
    }

    if (node->in_vram) {
        if (adev && adev->vram_alloc != NULL && node->vram_reg.size > 0ULL)
            rdna4_vram_free(adev, &node->vram_reg);
    } else {
        if (adev && adev->bus.sim_unregister_dma && node->dma.dma_addr)
            adev->bus.sim_unregister_dma(adev->bus.ctx, node->dma.dma_addr);
        rdna4_dma_free_guarded(adev, &node->dma);
    }

    rdna4_free(node, sizeof(*node));
}

static void vm_free_deferred_list(struct rdna4_vm_context *vm,
                                  struct rdna4_device *adev,
                                  struct rdna4_vm_pt_node *head)
{
    /*
     * Recycle VRAM-backed leaf PT blocks back into this VM's private pool
     * (after GPU/TLB flush has already completed) so freed PT blocks are reused
     * rapidly without hitting global VRAM allocator locks or aliasing user BOs.
     */
    struct rdna4_vm_pt_node *to_free = NULL;

    if (vm && vm->lock) {
        rdna4_mutex_lock(vm->lock);
        while (head) {
            struct rdna4_vm_pt_node *next = head->deferred_next;
            head->deferred_next = NULL;
            if (head->in_vram && head->children == NULL && head->cpu_ptr != NULL &&
                vm->vram_pt_pool_count < RDNA4_VM_PT_POOL_MAX_PAGES) {
                head->deferred_next = vm->vram_pt_pool;
                vm->vram_pt_pool = head;
                vm->vram_pt_pool_count++;
            } else {
                head->deferred_next = to_free;
                to_free = head;
            }
            head = next;
        }
        rdna4_mutex_unlock(vm->lock);
    } else {
        to_free = head;
    }

    while (to_free) {
        struct rdna4_vm_pt_node *next = to_free->deferred_next;
        to_free->deferred_next = NULL;
        vm_free_node(adev, to_free, RDNA4_VM_LEVEL_PTB);
        to_free = next;
    }
}

/*
 * When modifying fewer than 16 entries inside a 16-entry (64 KiB) aligned PTB
 * group, clear AMDGPU_PTE_FRAG across all 16 sibling entries so UTCL1/L2 will
 * never cache a stale 64 KiB translation spanning the modified 4 KiB pages.
 *
 * Uses the host-RAM frag64k_mask bitmask to avoid 16 uncached BAR0 WC VRAM
 * reads per 4 KiB page over Thunderbolt 3 (~63 us/page -> 32 ms per 2 MiB SG BO).
 */
static bool vm_break_frag64k_if_needed(struct rdna4_vm_pt_node *ptb,
                                       volatile uint64_t *ptb_entries,
                                       uint32_t idx_pt)
{
    const uint32_t grp_bit = 1u << (idx_pt >> 4);
    if ((ptb->frag64k_mask & grp_bit) == 0u)
        return false;

    const uint32_t base = idx_pt & ~15u;
    for (uint32_t k = 0; k < 16u; k++) {
        if ((ptb_entries[base + k] & RDNA4_VM_FRAG_MASK) != 0ULL)
            ptb_entries[base + k] &= ~RDNA4_VM_FRAG_MASK;
    }
    ptb->frag64k_mask &= ~grp_bit;
    return true;
}

static struct rdna4_vm_pt_node *vm_get_or_alloc_child(struct rdna4_vm_context *vm,
                                                      struct rdna4_device *adev,
                                                      struct rdna4_vm_pt_node *parent,
                                                      uint32_t parent_level,
                                                      uint32_t idx)
{
    struct rdna4_vm_pt_node *child;
    volatile uint64_t *entries;

    if (!parent || !parent->children || idx >= RDNA4_VM_ENTRIES_PER_TABLE)
        return NULL;

    if (parent->children[idx])
        return parent->children[idx];

    child = vm_alloc_node(vm, adev, parent_level + 1u);
    if (!child)
        return NULL;

    /*
     * GFX12 PDE flags:
     * - Normal PDEs have bit 63 (AMDGPU_PDE_PTE_GFX12) = 0 so UTCL2 walks deeper.
     * - GC 12.0.x keeps translate_further = false, so BFS must be 0 on all PDEs
     *   including PDB1 (per gmc_v12_0.c:497-508, 870-883).
     */
    parent->children[idx] = child;
    entries = (volatile uint64_t *)parent->cpu_ptr;
    entries[idx] = child->pde_entry;
    vm_sync_node(parent);

    return child;
}

/*
 * Split an existing 2 MiB leaf PTE in PDB0 into a 512-entry 4 KiB PTB so
 * partial unmaps or sub-2 MiB remaps inside a superpage remain exact.
 */
static int vm_split_pdb0_superpage(struct rdna4_vm_context *vm,
                                   struct rdna4_device *adev,
                                   struct rdna4_vm_pt_node *pdb0,
                                   uint32_t idx0)
{
    volatile uint64_t *pdb0_entries = (volatile uint64_t *)pdb0->cpu_ptr;
    uint64_t old_pte = pdb0_entries[idx0];
    struct rdna4_vm_pt_node *ptb;
    volatile uint64_t *ptb_entries;
    uint64_t base_phys;
    uint64_t leaf_flags;

    if ((old_pte & AMDGPU_PDE_PTE_GFX12) == 0ULL || pdb0->children[idx0] != NULL)
        return RDNA4_OK;

    ptb = vm_alloc_node(vm, adev, RDNA4_VM_LEVEL_PTB);
    if (!ptb)
        return RDNA4_ERR_NOMEM;

    base_phys  = old_pte & RDNA4_GPUVM_PTE_ADDR_MASK;
    leaf_flags = (old_pte & ~RDNA4_GPUVM_PTE_ADDR_MASK & ~RDNA4_VM_FRAG_MASK) |
                 AMDGPU_PTE_IS_PTE;

    ptb_entries = (volatile uint64_t *)ptb->cpu_ptr;
    for (uint32_t i = 0; i < RDNA4_VM_ENTRIES_PER_TABLE; i++) {
        uint64_t page_phys = base_phys + ((uint64_t)i << RDNA4_PAGE_SHIFT);
        ptb_entries[i] = (page_phys & RDNA4_GPUVM_PTE_ADDR_MASK) | leaf_flags;
    }
    ptb->frag64k_mask = 0u;
    memset(ptb->entry_mask, 0xFF, sizeof(ptb->entry_mask));
    vm_sync_node(ptb);
    rdna4_wmb();
    if (ptb->in_vram)
        rdna4_nbif_hdp_flush(adev);

    /* Atomically replace 2 MiB leaf PDE with pointer to the new PTB */
    vm_mask_clear(pdb0->entry_mask, idx0);
    pdb0->children[idx0] = ptb;
    pdb0_entries[idx0] = ptb->pde_entry;
    vm_sync_node(pdb0);

    return RDNA4_OK;
}

/* =========================================================================
 * GFX12 PTE Flag Translation (matches gmc_v12_0_get_vm_pte)
 * ========================================================================= */
static uint64_t vm_translate_pte_flags(uint32_t uapi_flags, bool is_system)
{
    uint64_t pte = AMDGPU_PTE_IS_PTE;

    if (uapi_flags & RDNA4_VM_PAGE_PRT) {
        /* Partially Resident Texture: non-valid, system+snooped+PRT+IS_PTE */
        pte |= AMDGPU_PTE_PRT_GFX12 |
               AMDGPU_PTE_SNOOPED |
               AMDGPU_PTE_SYSTEM |
               AMDGPU_PTE_IS_PTE;
        pte &= ~AMDGPU_PTE_VALID;
    } else {
        pte |= AMDGPU_PTE_VALID;
        if (is_system)
            pte |= AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED;
    }

    if (uapi_flags & RDNA4_VM_PAGE_READABLE)
        pte |= AMDGPU_PTE_READABLE;
    if (uapi_flags & RDNA4_VM_PAGE_WRITEABLE)
        pte |= AMDGPU_PTE_WRITEABLE;
    if (uapi_flags & RDNA4_VM_PAGE_EXECUTABLE)
        pte |= AMDGPU_PTE_EXECUTABLE;

    /*
     * On GFX12, CPF/CPC/SQC strictly enforce AMDGPU_PTE_EXECUTABLE (bit 4) on
     * indirect command buffer and shader fetches (PERMISSION_FAULTS=0x8). Match
     * Linux RADV defaults: non-PRT readable mappings (and mappings with no
     * explicit permission bits) include AMDGPU_PTE_EXECUTABLE.
     */
    if (!(uapi_flags & RDNA4_VM_PAGE_PRT)) {
        if ((uapi_flags & (RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE |
                           RDNA4_VM_PAGE_EXECUTABLE)) == 0u) {
            pte |= AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_EXECUTABLE;
        } else if (uapi_flags & RDNA4_VM_PAGE_READABLE) {
            pte |= AMDGPU_PTE_EXECUTABLE;
        }
    }

    switch (uapi_flags & RDNA4_VM_MTYPE_MASK) {
    case RDNA4_VM_MTYPE_UC:
        pte = AMDGPU_PTE_MTYPE_GFX12(pte, RDNA4_MTYPE_UC);
        break;
    case RDNA4_VM_MTYPE_DEFAULT:
    case RDNA4_VM_MTYPE_NC:
    default:
        pte = AMDGPU_PTE_MTYPE_GFX12(pte, RDNA4_MTYPE_NC);
        break;
    }

    /*
     * On GFX12, bit 58 is strictly AMDGPU_PTE_DCC (cache non-allocation is
     * controlled via MTYPE). Never set bit 58 for RDNA4_VM_PAGE_NOALLOC alone.
     */
    if (uapi_flags & RDNA4_VM_PAGE_DCC)
        pte |= AMDGPU_PTE_DCC;

    return pte;
}

/* =========================================================================
 * Hardware Per-VMID Context Programming (GFXHUB 12.0 + MMHUB 4.1.0)
 * ========================================================================= */
void rdna4_vm_program_hw_context(struct rdna4_device *adev,
                                 uint32_t vmid,
                                 uint64_t pd_addr,
                                 bool enable)
{
    uint32_t idx;
    uint32_t gc_cntl = 0u;
    uint32_t mm_cntl = 0u;
    uint64_t max_pfn_m1 = RDNA4_VM_MAX_PFN - 1ULL;

    if (!adev || vmid < 1u || vmid >= RDNA4_MAX_VMIDS)
        return;

    idx = vmid - 1u;

    const bool prog_gfxhub = adev->is_simulated;

    /*
     * On live Navi 44 silicon (!adev->is_simulated), GFXHUB 12.0 CONTEXT1..15_CNTL
     * and START/END are permanently configured once at boot (before AllowGfxOff),
     * and GCVM_CONTEXTx_PAGE_TABLE_BASE_ADDR_LO/HI + ENG[slot] TLB invalidation are
     * programmed in-band by GPU ring vm_flush packets (where the doorbell wakes RLC
     * from GFXOFF). Never touch GCVM_* via raw CPU MMIO or clear ENABLE_CONTEXT at
     * runtime on bare metal — update only MMHUB (never GFXOFF-gated) here.
     */
    if (!adev->is_simulated) {
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
                            vmid * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(pd_addr & 0xFFFFFFFFULL));
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
                            vmid * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(pd_addr >> 32));
        return;
    }

    /* Simulator path: program both GFXHUB and MMHUB context registers directly */
    if (prog_gfxhub) {
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
                            vmid * RDNA4_VM_GC_ADDR_DIST, (uint32_t)(pd_addr & 0xFFFFFFFFULL));
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
                            vmid * RDNA4_VM_GC_ADDR_DIST, (uint32_t)(pd_addr >> 32));
    }

    WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_LO32,
                        vmid * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(pd_addr & 0xFFFFFFFFULL));
    WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT0_PAGE_TABLE_BASE_ADDR_HI32,
                        vmid * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(pd_addr >> 32));

    if (enable) {
        /* 48-bit VA range [0 .. max_pfn - 1] */
        if (prog_gfxhub) {
            WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
                                idx * RDNA4_VM_GC_ADDR_DIST, 0u);
            WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
                                idx * RDNA4_VM_GC_ADDR_DIST, 0u);
            WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
                                idx * RDNA4_VM_GC_ADDR_DIST, (uint32_t)(max_pfn_m1 & 0xFFFFFFFFULL));
            WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
                                idx * RDNA4_VM_GC_ADDR_DIST, (uint32_t)(max_pfn_m1 >> 32));
        }

        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_START_ADDR_LO32,
                            idx * RDNA4_VM_MM_ADDR_DIST, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_START_ADDR_HI32,
                            idx * RDNA4_VM_MM_ADDR_DIST, 0u);
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_END_ADDR_LO32,
                            idx * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(max_pfn_m1 & 0xFFFFFFFFULL));
        WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_PAGE_TABLE_END_ADDR_HI32,
                            idx * RDNA4_VM_MM_ADDR_DIST, (uint32_t)(max_pfn_m1 >> 32));

        /* GFXHUB CONTEXTx_CNTL: 4-level (depth=3), block_size=0 (512 entries), no-retry */
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, ENABLE_CONTEXT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH, 3u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, PAGE_TABLE_BLOCK_SIZE, 0u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        gc_cntl = RDNA4_REG_SET_FIELD(gc_cntl, GCVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);

        /* MMHUB CONTEXTx_CNTL */
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, ENABLE_CONTEXT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, PAGE_TABLE_DEPTH, 3u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, PAGE_TABLE_BLOCK_SIZE, 0u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, RETRY_PERMISSION_OR_INVALID_PAGE_FAULT, 0u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_DEFAULT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, RANGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, DUMMY_PAGE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, PDE0_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, VALID_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, READ_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, WRITE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
        mm_cntl = RDNA4_REG_SET_FIELD(mm_cntl, MMVM_CONTEXT1_CNTL, EXECUTE_PROTECTION_FAULT_ENABLE_INTERRUPT, 1u);
    }

    if (prog_gfxhub) {
        WREG32_SOC24_OFFSET(adev, RDNA4_GC_HWIP, 0, regGCVM_CONTEXT1_CNTL,
                            idx * RDNA4_VM_GC_CTX_DIST, gc_cntl);
    }
    WREG32_SOC24_OFFSET(adev, RDNA4_MMHUB_HWIP, 0, regMMVM_CONTEXT1_CNTL,
                        idx * RDNA4_VM_MM_CTX_DIST, mm_cntl);
}

/* =========================================================================
 * Contiguous Physical Range Helper (supports 2 MiB & 64 KiB Superpages)
 * ========================================================================= */
static bool vm_pages_are_contiguous(const uint64_t *page_addrs,
                                    uint64_t start_idx,
                                    uint64_t count)
{
    uint64_t base = page_addrs[start_idx];
    for (uint64_t i = 1ULL; i < count; i++) {
        if (page_addrs[start_idx + i] != base + (i << RDNA4_PAGE_SHIFT))
            return false;
    }
    return true;
}

static bool vm_validate_va_range(uint64_t gpu_va, uint64_t size)
{
    if (size == 0ULL)
        return false;
    if (!RDNA4_IS_ALIGNED(gpu_va, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(size, RDNA4_PAGE_SIZE))
        return false;
    if (gpu_va + size < gpu_va) /* Overflow check */
        return false;
    if (gpu_va + size > RDNA4_VM_VA_LIMIT)
        return false;
    return true;
}

/*
 * Core mapping engine shared by VRAM and DMA mappings.
 * - If page_addrs == NULL: physically contiguous starting at base_phys.
 * - If page_addrs != NULL: per-page physical addresses starting at page_addrs[first_page].
 */
static int vm_map_range_locked(struct rdna4_vm_context *vm,
                               uint64_t gpu_va,
                               uint64_t base_phys,
                               const uint64_t *page_addrs,
                               uint64_t first_page,
                               uint64_t size,
                               uint64_t base_pte_flags,
                               struct rdna4_vm_pt_node **deferred_free_head,
                               bool *out_modified)
{
    struct rdna4_device *adev = vm->adev;
    uint64_t va = gpu_va;
    uint64_t remaining = size;
    uint64_t page_cursor = first_page;
    uint64_t phys_cursor = base_phys;
    int ret = RDNA4_OK;

    while (remaining > 0ULL) {
        uint32_t idx2 = vm_idx_pdb2(va);
        uint32_t idx1 = vm_idx_pdb1(va);
        uint32_t idx0 = vm_idx_pdb0(va);
        uint64_t cur_phys = page_addrs ? page_addrs[page_cursor] : phys_cursor;

        struct rdna4_vm_pt_node *pdb1 = vm_get_or_alloc_child(vm, adev, vm->root, RDNA4_VM_LEVEL_PDB2, idx2);
        if (!pdb1) {
            ret = RDNA4_ERR_NOMEM;
            break;
        }

        struct rdna4_vm_pt_node *pdb0 = vm_get_or_alloc_child(vm, adev, pdb1, RDNA4_VM_LEVEL_PDB1, idx1);
        if (!pdb0) {
            ret = RDNA4_ERR_NOMEM;
            break;
        }

        /*
         * 1) 2 MiB Superpage fast path (leaf PTE directly in PDB0):
         *    Requires 2 MiB alignment on VA, physical address, >= 2 MiB remaining,
         *    and physical contiguity across all 512 4 KiB pages.
         *    On GFX12 (translate_further == false), bit 63 (AMDGPU_PDE_PTE_GFX12)
         *    is SET to mark PDB0 entry as a 2 MiB leaf PTE with FRAG=9!
         */
        if (remaining >= RDNA4_HUGE_2M &&
            RDNA4_IS_ALIGNED(va, RDNA4_HUGE_2M) &&
            RDNA4_IS_ALIGNED(cur_phys, RDNA4_HUGE_2M) &&
            (!page_addrs || vm_pages_are_contiguous(page_addrs, page_cursor, 512ULL))) {

            volatile uint64_t *pdb0_entries = (volatile uint64_t *)pdb0->cpu_ptr;
            uint64_t super_pte = (cur_phys & RDNA4_GPUVM_PTE_ADDR_MASK) |
                                 base_pte_flags |
                                 AMDGPU_PDE_PTE_GFX12 |
                                 AMDGPU_PTE_FRAG(RDNA4_VM_FRAG_2M);

            /*
             * Overwrite PDB0 entry FIRST and defer freeing any previously
             * attached child PTB until AFTER rdna4_wmb() + TLB flush!
             */
            pdb0_entries[idx0] = super_pte;
            vm_mask_set(pdb0->entry_mask, idx0);
            vm_sync_node(pdb0);
            if (pdb0->children[idx0]) {
                struct rdna4_vm_pt_node *old_ptb = pdb0->children[idx0];
                pdb0->children[idx0] = NULL;
                old_ptb->deferred_next = *deferred_free_head;
                *deferred_free_head = old_ptb;
            }
            *out_modified = true;

            va          += RDNA4_HUGE_2M;
            remaining   -= RDNA4_HUGE_2M;
            page_cursor += 512ULL;
            phys_cursor += RDNA4_HUGE_2M;
            continue;
        }

        /* If an existing 2 MiB superpage occupies PDB0[idx0], split it before descending */
        if (!pdb0->children[idx0] && vm_mask_test(pdb0->entry_mask, idx0)) {
            int r = vm_split_pdb0_superpage(vm, adev, pdb0, idx0);
            if (r != RDNA4_OK) {
                ret = r;
                break;
            }
            *out_modified = true;
        }

        struct rdna4_vm_pt_node *ptb = vm_get_or_alloc_child(vm, adev, pdb0, RDNA4_VM_LEVEL_PDB0, idx0);
        if (!ptb) {
            ret = RDNA4_ERR_NOMEM;
            break;
        }

        volatile uint64_t *ptb_entries = (volatile uint64_t *)ptb->cpu_ptr;
        uint32_t idx_pt = vm_idx_ptb(va);

        /* Fill entries within this 2 MiB PTB window */
        while (remaining > 0ULL && idx_pt < RDNA4_VM_ENTRIES_PER_TABLE) {
            cur_phys = page_addrs ? page_addrs[page_cursor] : phys_cursor;

            /*
             * 2) 64 KiB Huge-Page fragment optimization (16 contiguous PTB entries
             *    marked with AMDGPU_PTE_FRAG(4)):
             */
            if (remaining >= RDNA4_HUGE_64K &&
                (idx_pt & 15u) == 0u &&
                RDNA4_IS_ALIGNED(va, RDNA4_HUGE_64K) &&
                RDNA4_IS_ALIGNED(cur_phys, RDNA4_HUGE_64K) &&
                (!page_addrs || vm_pages_are_contiguous(page_addrs, page_cursor, 16ULL))) {

                uint64_t frag_flags = base_pte_flags | AMDGPU_PTE_FRAG(RDNA4_VM_FRAG_64K);
                for (uint32_t k = 0; k < 16u; k++) {
                    uint64_t p = cur_phys + ((uint64_t)k << RDNA4_PAGE_SHIFT);
                    ptb_entries[idx_pt + k] = (p & RDNA4_GPUVM_PTE_ADDR_MASK) | frag_flags;
                }
                ptb->frag64k_mask |= (1u << (idx_pt >> 4));
                ptb->entry_mask[idx_pt >> 6] |= (0xFFFFULL << (idx_pt & 48u));
                *out_modified = true;

                idx_pt      += 16u;
                va          += RDNA4_HUGE_64K;
                remaining   -= RDNA4_HUGE_64K;
                page_cursor += 16ULL;
                phys_cursor += RDNA4_HUGE_64K;
            } else {
                /*
                 * 3) Standard 4 KiB page mapping (FRAG=0):
                 *    Break any pre-existing 64 KiB FRAG=4 block on all 16 sibling
                 *    PTEs before writing a sub-range entry.
                 */
                vm_break_frag64k_if_needed(ptb, ptb_entries, idx_pt);
                ptb_entries[idx_pt] = (cur_phys & RDNA4_GPUVM_PTE_ADDR_MASK) | base_pte_flags;
                vm_mask_set(ptb->entry_mask, idx_pt);
                *out_modified = true;

                idx_pt      += 1u;
                va          += RDNA4_PAGE_SIZE;
                remaining   -= RDNA4_PAGE_SIZE;
                page_cursor += 1ULL;
                phys_cursor += RDNA4_PAGE_SIZE;
            }
        }

        vm_sync_node(ptb);
    }

    if (*out_modified)
        rdna4_wmb();
    return ret;
}

/* =========================================================================
 * Public GPUVM API
 * ========================================================================= */
struct rdna4_vm_context *rdna4_vm_create(struct rdna4_device *adev)
{
    struct rdna4_vm_context *vm;

    if (!adev || !adev->gmc.initialized)
        return NULL;

    vm = (struct rdna4_vm_context *)rdna4_zalloc(sizeof(*vm));
    if (!vm)
        return NULL;

    vm->adev = adev;
    vm->lock = rdna4_mutex_create();
    if (!vm->lock) {
        rdna4_free(vm, sizeof(*vm));
        return NULL;
    }

    vm->root = vm_alloc_node(vm, adev, RDNA4_VM_LEVEL_PDB2);
    if (!vm->root) {
        RDNA4_ERR("vm: failed to allocate root PDB2 page\n");
        rdna4_mutex_destroy(vm->lock);
        rdna4_free(vm, sizeof(*vm));
        return NULL;
    }

    /*
     * Dynamic VMID multiplexing: do NOT statically pin a HW VMID (1..7) at
     * client open. Assign a unique monotonic vm_id; rdna4_gmc12_grab_vmid()
     * dynamically binds an active HW VMID at submission time.
     */
    vm->vm_id          = __atomic_add_fetch(&adev->gmc.next_vm_id, 1ULL, __ATOMIC_RELAXED);
    vm->map_generation = 1ULL;
    vm->last_vmid      = 0u;
    vm->pd_addr        = vm->root->pde_entry;
    if (vm->root->in_vram)
        rdna4_nbif_hdp_flush(adev);

    RDNA4_DBG("vm: created 4-level 48-bit VM context (vm_id=%llu, pt=%s, pd_addr=0x%016llx)\n",
              (unsigned long long)vm->vm_id, vm->root->in_vram ? "VRAM" : "HOST",
              (unsigned long long)vm->pd_addr);
    return vm;
}

void rdna4_vm_destroy(struct rdna4_vm_context *vm)
{
    struct rdna4_device *adev;

    if (!vm)
        return;

    adev = vm->adev;

    /*
     * Drain any in-flight GPU work on a HW VMID currently owned by this VM,
     * detach it from the dynamic VMID pool, flush its TLB, and invalidate
     * scheduler caches BEFORE freeing the page-table hierarchy.
     */
    if (adev && vm->vm_id != 0ULL)
        rdna4_gmc12_release_vm(adev, vm->vm_id);

    if (vm->lock)
        rdna4_mutex_lock(vm->lock);

    if (vm->root) {
        vm_free_node(adev, vm->root, RDNA4_VM_LEVEL_PDB2);
        vm->root = NULL;
    }
    while (vm->vram_pt_pool) {
        struct rdna4_vm_pt_node *pooled = vm->vram_pt_pool;
        vm->vram_pt_pool = pooled->deferred_next;
        pooled->deferred_next = NULL;
        vm_free_node(adev, pooled, RDNA4_VM_LEVEL_PTB);
    }
    vm->vram_pt_pool_count = 0u;
    vm->last_vmid = 0u;
    vm->vm_id     = 0ULL;

    if (vm->lock) {
        rdna4_mutex_unlock(vm->lock);
        rdna4_mutex_destroy(vm->lock);
        vm->lock = NULL;
    }

    rdna4_free(vm, sizeof(*vm));
}

int rdna4_vm_map_vram(struct rdna4_vm_context *vm,
                      uint64_t gpu_va,
                      uint64_t vram_offset,
                      uint64_t size,
                      uint32_t uapi_vm_flags)
{
    uint64_t pte_flags;
    uint64_t phys_addr;
    struct rdna4_vm_pt_node *deferred_free = NULL;
    bool modified = false;
    int r;

    if (!vm || !vm->root || !vm->adev)
        return RDNA4_ERR_INVAL;
    if (!vm_validate_va_range(gpu_va, size))
        return RDNA4_ERR_INVAL;
    if (!RDNA4_IS_ALIGNED(vram_offset, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;

    /* Hardware VRAM PTEs encode vram_offset + FB_OFFSET (per gmc_v12_0.c:734) */
    phys_addr = vram_offset + vm->adev->gmc.fb_offset;
    if (phys_addr < vram_offset)
        return RDNA4_ERR_INVAL;

    pte_flags = vm_translate_pte_flags(uapi_vm_flags, false);

    rdna4_mutex_lock(vm->lock);
    r = vm_map_range_locked(vm, gpu_va, phys_addr, NULL, 0ULL, size, pte_flags,
                            &deferred_free, &modified);
    if (modified) {
        if (vm->root && vm->root->in_vram)
            rdna4_nbif_hdp_flush(vm->adev);
        __atomic_add_fetch(&vm->map_generation, 1ULL, __ATOMIC_RELEASE);
    }
    rdna4_mutex_unlock(vm->lock);

    if (modified || deferred_free != NULL)
        rdna4_gmc12_flush_vm_if_active(vm->adev, vm->vm_id, deferred_free != NULL);

    if (deferred_free)
        vm_free_deferred_list(vm, vm->adev, deferred_free);

    return r;
}

int rdna4_vm_map_dma(struct rdna4_vm_context *vm,
                     uint64_t gpu_va,
                     const struct rdna4_dma_buf *dma_buf,
                     uint64_t bo_offset,
                     uint64_t size,
                     uint32_t uapi_vm_flags)
{
    uint64_t pte_flags;
    uint64_t first_page = 0ULL;
    uint64_t base_phys = 0ULL;
    const uint64_t *page_addrs = NULL;
    struct rdna4_vm_pt_node *deferred_free = NULL;
    bool modified = false;
    int r;

    if (!vm || !vm->root || !dma_buf)
        return RDNA4_ERR_INVAL;
    if (!vm_validate_va_range(gpu_va, size))
        return RDNA4_ERR_INVAL;
    if (!RDNA4_IS_ALIGNED(bo_offset, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;
    if (bo_offset + size < bo_offset || bo_offset + size > RDNA4_ALIGN_UP(dma_buf->size, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;

    if (dma_buf->page_addrs && dma_buf->num_pages > 0) {
        first_page = bo_offset >> RDNA4_PAGE_SHIFT;
        if (first_page + (size >> RDNA4_PAGE_SHIFT) > dma_buf->num_pages)
            return RDNA4_ERR_INVAL;
        page_addrs = dma_buf->page_addrs;
    } else if (dma_buf->dma_addr != 0ULL) {
        base_phys = dma_buf->dma_addr + bo_offset;
    } else {
        return RDNA4_ERR_INVAL;
    }

    pte_flags = vm_translate_pte_flags(uapi_vm_flags, true);
    if (dma_buf->flags & RDNA4_DMA_UNCACHED)
        pte_flags = AMDGPU_PTE_MTYPE_GFX12(pte_flags, RDNA4_MTYPE_UC);

    /* Ensure simulator knows about this host DMA buffer during GPU page walks */
    if (vm->adev->bus.sim_register_dma && dma_buf->cpu_addr) {
        if (page_addrs) {
            const uint8_t *base = (const uint8_t *)dma_buf->cpu_addr;
            uint64_t num_p = size >> RDNA4_PAGE_SHIFT;
            for (uint64_t i = 0; i < num_p; i++) {
                uint64_t p_idx = first_page + i;
                vm->adev->bus.sim_register_dma(vm->adev->bus.ctx,
                                               page_addrs[p_idx],
                                               (void *)(base + (p_idx << RDNA4_PAGE_SHIFT)),
                                               RDNA4_PAGE_SIZE);
            }
        } else {
            vm->adev->bus.sim_register_dma(vm->adev->bus.ctx,
                                           dma_buf->dma_addr,
                                           dma_buf->cpu_addr,
                                           dma_buf->size);
        }
    }

    rdna4_mutex_lock(vm->lock);
    r = vm_map_range_locked(vm, gpu_va, base_phys, page_addrs, first_page, size, pte_flags,
                            &deferred_free, &modified);
    if (modified) {
        if (vm->root && vm->root->in_vram)
            rdna4_nbif_hdp_flush(vm->adev);
        __atomic_add_fetch(&vm->map_generation, 1ULL, __ATOMIC_RELEASE);
    }
    rdna4_mutex_unlock(vm->lock);

    if (modified || deferred_free != NULL)
        rdna4_gmc12_flush_vm_if_active(vm->adev, vm->vm_id, deferred_free != NULL);

    if (deferred_free)
        vm_free_deferred_list(vm, vm->adev, deferred_free);

    return r;
}

int rdna4_vm_unmap(struct rdna4_vm_context *vm, uint64_t gpu_va, uint64_t size)
{
    uint64_t va = gpu_va;
    uint64_t remaining = size;
    struct rdna4_vm_pt_node *deferred_free = NULL;
    bool modified = false;
    int ret = RDNA4_OK;

    if (!vm || !vm->root)
        return RDNA4_ERR_INVAL;
    if (!vm_validate_va_range(gpu_va, size))
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(vm->lock);

    while (remaining > 0ULL) {
        uint32_t idx2 = vm_idx_pdb2(va);
        uint32_t idx1 = vm_idx_pdb1(va);
        uint32_t idx0 = vm_idx_pdb0(va);

        struct rdna4_vm_pt_node *pdb1 = vm->root->children[idx2];
        if (!pdb1) {
            uint64_t next_va = RDNA4_ALIGN_DOWN(va, (1ULL << 39)) + (1ULL << 39);
            uint64_t step = RDNA4_MIN(remaining, next_va - va);
            va += step;
            remaining -= step;
            continue;
        }

        struct rdna4_vm_pt_node *pdb0 = pdb1->children[idx1];
        if (!pdb0) {
            uint64_t next_va = RDNA4_ALIGN_DOWN(va, (1ULL << 30)) + (1ULL << 30);
            uint64_t step = RDNA4_MIN(remaining, next_va - va);
            va += step;
            remaining -= step;
            continue;
        }

        volatile uint64_t *pdb0_entries = (volatile uint64_t *)pdb0->cpu_ptr;

        /* Full 2 MiB slot unmap: clear PDB0 entry and defer freeing child PTB until post-TLB flush */
        if (remaining >= RDNA4_HUGE_2M && RDNA4_IS_ALIGNED(va, RDNA4_HUGE_2M)) {
            if (vm_mask_test(pdb0->entry_mask, idx0) || pdb0->children[idx0] != NULL) {
                pdb0_entries[idx0] = 0ULL;
                vm_mask_clear(pdb0->entry_mask, idx0);
                vm_sync_node(pdb0);
                if (pdb0->children[idx0]) {
                    struct rdna4_vm_pt_node *old_ptb = pdb0->children[idx0];
                    pdb0->children[idx0] = NULL;
                    old_ptb->deferred_next = deferred_free;
                    deferred_free = old_ptb;
                }
                modified = true;
            }
            va        += RDNA4_HUGE_2M;
            remaining -= RDNA4_HUGE_2M;
            continue;
        }

        /* Partial unmap inside an existing 2 MiB superpage: split first */
        if (!pdb0->children[idx0]) {
            if (vm_mask_test(pdb0->entry_mask, idx0)) {
                int r = vm_split_pdb0_superpage(vm, vm->adev, pdb0, idx0);
                if (r != RDNA4_OK) {
                    ret = r;
                    break;
                }
                modified = true;
            } else {
                uint64_t next_va = RDNA4_ALIGN_DOWN(va, RDNA4_HUGE_2M) + RDNA4_HUGE_2M;
                uint64_t step = RDNA4_MIN(remaining, next_va - va);
                va += step;
                remaining -= step;
                continue;
            }
        }

        struct rdna4_vm_pt_node *ptb = pdb0->children[idx0];
        volatile uint64_t *ptb_entries = (volatile uint64_t *)ptb->cpu_ptr;
        uint32_t idx_pt = vm_idx_ptb(va);

        while (remaining > 0ULL && idx_pt < RDNA4_VM_ENTRIES_PER_TABLE) {
            /* Full aligned 64 KiB block unmap: clears all 16 entries with zero BAR0 reads */
            if ((idx_pt & 15u) == 0u && remaining >= RDNA4_HUGE_64K) {
                const uint32_t word   = idx_pt >> 6;
                const uint64_t mask16 = 0xFFFFULL << (idx_pt & 48u);
                if ((ptb->entry_mask[word] & mask16) != 0ULL) {
                    for (uint32_t k = 0; k < 16u; k++)
                        ptb_entries[idx_pt + k] = 0ULL;
                    ptb->entry_mask[word] &= ~mask16;
                    ptb->frag64k_mask &= ~(1u << (idx_pt >> 4));
                    modified = true;
                }
                idx_pt    += 16u;
                va        += RDNA4_HUGE_64K;
                remaining -= RDNA4_HUGE_64K;
            } else {
                /* Sub-64 KiB unmap: clear FRAG across all 16 sibling entries first */
                if (vm_break_frag64k_if_needed(ptb, ptb_entries, idx_pt))
                    modified = true;
                if (vm_mask_test(ptb->entry_mask, idx_pt)) {
                    ptb_entries[idx_pt] = 0ULL;
                    vm_mask_clear(ptb->entry_mask, idx_pt);
                    modified = true;
                }
                idx_pt    += 1u;
                va        += RDNA4_PAGE_SIZE;
                remaining -= RDNA4_PAGE_SIZE;
            }
        }

        vm_sync_node(ptb);
    }

    if (modified) {
        rdna4_wmb();
        if (vm->root && vm->root->in_vram)
            rdna4_nbif_hdp_flush(vm->adev);
        __atomic_add_fetch(&vm->map_generation, 1ULL, __ATOMIC_RELEASE);
    }

    rdna4_mutex_unlock(vm->lock);

    if (modified || deferred_free != NULL)
        rdna4_gmc12_flush_vm_if_active(vm->adev, vm->vm_id, deferred_free != NULL);

    if (deferred_free)
        vm_free_deferred_list(vm, vm->adev, deferred_free);

    return ret;
}

uint64_t rdna4_vm_get_pd_addr(const struct rdna4_vm_context *vm)
{
    if (!vm)
        return 0ULL;
    return vm->pd_addr;
}

uint32_t rdna4_vm_get_vmid(const struct rdna4_vm_context *vm)
{
    if (!vm)
        return 0u;
    uint32_t v = __atomic_load_n(&vm->last_vmid, __ATOMIC_RELAXED);
    return (v >= 1u && v < RDNA4_KMD_VMID_LIMIT) ? v : 1u;
}

uint64_t rdna4_vm_get_id(const struct rdna4_vm_context *vm)
{
    if (!vm)
        return 0ULL;
    return vm->vm_id;
}

uint64_t rdna4_vm_get_generation(const struct rdna4_vm_context *vm)
{
    if (!vm)
        return 0ULL;
    return __atomic_load_n(&vm->map_generation, __ATOMIC_ACQUIRE);
}

uint32_t rdna4_vm_get_last_vmid(const struct rdna4_vm_context *vm)
{
    if (!vm)
        return 0u;
    return __atomic_load_n(&vm->last_vmid, __ATOMIC_RELAXED);
}

void rdna4_vm_set_last_vmid(struct rdna4_vm_context *vm, uint32_t vmid)
{
    if (!vm)
        return;
    __atomic_store_n(&vm->last_vmid, vmid, __ATOMIC_RELAXED);
}
