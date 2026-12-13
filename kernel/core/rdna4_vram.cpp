/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * High-performance segregated-list + AVL-indexed coalescing VRAM allocator
 * for AMD Radeon RX 9060 XT 16GB (Navi 44 / RDNA 4).
 *
 * Manages two distinct physical VRAM zones:
 *   1. CPU-visible WC VRAM zone  [reserved_bottom, visible_end)
 *      (reserving bottom 2 MiB for GART/firmware/TMR metadata)
 *   2. Device-local VRAM zone    [visible_end, total_size - reserved_top)
 *      (reserving top 64 MiB for PSP TMR + IP Discovery TMR)
 *
 * Supports strict power-of-two alignments (4 KiB, 64 KiB, 2 MiB superpages),
 * O(1) bitmask segregated bin lookup, and O(log N) AVL-indexed immediate
 * neighbor coalescing with overlap / double-free protection.
 */

#include "rdna4_device.h"

#include <string.h>

namespace {

static constexpr uint32_t kNumBins            = 32u;
static constexpr uint64_t kReserveBottomBytes = 2ULL * 1024ULL * 1024ULL;   /* 2 MiB */
static constexpr uint64_t kReserveTopBytes    = 64ULL * 1024ULL * 1024ULL;  /* 64 MiB */

struct vram_free_node {
    uint64_t        offset;
    uint64_t        size;
    vram_free_node *left;
    vram_free_node *right;
    vram_free_node *parent;
    int             height;
    vram_free_node *bin_prev;
    vram_free_node *bin_next;
    int             bin_idx;
};

struct vram_zone {
    uint64_t        base;
    uint64_t        end;
    uint64_t        total_bytes;
    uint64_t        used_bytes;
    vram_free_node *avl_root;
    vram_free_node *bins[kNumBins];
    uint32_t        non_empty_mask;
    bool            is_visible;
};

static inline bool is_power_of_two(uint64_t v)
{
    return v != 0 && (v & (v - 1ULL)) == 0;
}

static inline int node_height(const vram_free_node *n)
{
    return n ? n->height : 0;
}

static inline void update_height(vram_free_node *n)
{
    int hl = node_height(n->left);
    int hr = node_height(n->right);
    n->height = 1 + ((hl > hr) ? hl : hr);
}

static inline int size_to_bin(uint64_t size)
{
    uint64_t pages = size >> RDNA4_PAGE_SHIFT;
    if (pages <= 1ULL) {
        return 0;
    }
    int bit = 63 - __builtin_clzll(pages);
    if (bit < 0) {
        bit = 0;
    }
    if (bit >= static_cast<int>(kNumBins)) {
        bit = static_cast<int>(kNumBins - 1u);
    }
    return bit;
}

/* =========================================================================
 * Segregated Free List Helpers
 * ========================================================================= */
static void bin_insert(vram_zone *z, vram_free_node *node)
{
    int b = size_to_bin(node->size);
    node->bin_idx  = b;
    node->bin_prev = nullptr;
    node->bin_next = z->bins[b];
    if (z->bins[b]) {
        z->bins[b]->bin_prev = node;
    }
    z->bins[b] = node;
    z->non_empty_mask |= (1u << static_cast<uint32_t>(b));
}

static void bin_remove(vram_zone *z, vram_free_node *node)
{
    int b = node->bin_idx;
    if (b < 0 || b >= static_cast<int>(kNumBins)) {
        return;
    }
    if (node->bin_prev) {
        node->bin_prev->bin_next = node->bin_next;
    } else {
        z->bins[b] = node->bin_next;
    }
    if (node->bin_next) {
        node->bin_next->bin_prev = node->bin_prev;
    }
    node->bin_prev = nullptr;
    node->bin_next = nullptr;
    node->bin_idx  = -1;

    if (!z->bins[b]) {
        z->non_empty_mask &= ~(1u << static_cast<uint32_t>(b));
    }
}

/* =========================================================================
 * Iterative Parent-Linked AVL Tree (keyed by physical VRAM offset)
 * ========================================================================= */
static void replace_child(vram_free_node **root,
                          vram_free_node *parent,
                          vram_free_node *old_child,
                          vram_free_node *new_child)
{
    if (!parent) {
        *root = new_child;
    } else if (parent->left == old_child) {
        parent->left = new_child;
    } else {
        parent->right = new_child;
    }
    if (new_child) {
        new_child->parent = parent;
    }
}

static vram_free_node *rotate_left(vram_free_node **root, vram_free_node *x)
{
    vram_free_node *y = x->right;
    x->right = y->left;
    if (y->left) {
        y->left->parent = x;
    }
    replace_child(root, x->parent, x, y);
    y->left   = x;
    x->parent = y;
    update_height(x);
    update_height(y);
    return y;
}

static vram_free_node *rotate_right(vram_free_node **root, vram_free_node *y)
{
    vram_free_node *x = y->left;
    y->left = x->right;
    if (x->right) {
        x->right->parent = y;
    }
    replace_child(root, y->parent, y, x);
    x->right  = y;
    y->parent = x;
    update_height(y);
    update_height(x);
    return x;
}

static void avl_rebalance_up(vram_free_node **root, vram_free_node *cur)
{
    while (cur) {
        update_height(cur);
        int bf = node_height(cur->left) - node_height(cur->right);
        if (bf > 1) {
            if (node_height(cur->left->left) < node_height(cur->left->right)) {
                rotate_left(root, cur->left);
            }
            cur = rotate_right(root, cur);
        } else if (bf < -1) {
            if (node_height(cur->right->right) < node_height(cur->right->left)) {
                rotate_right(root, cur->right);
            }
            cur = rotate_left(root, cur);
        }
        cur = cur->parent;
    }
}

static void avl_insert(vram_free_node **root, vram_free_node *node)
{
    node->left   = nullptr;
    node->right  = nullptr;
    node->parent = nullptr;
    node->height = 1;

    if (!*root) {
        *root = node;
        return;
    }

    vram_free_node *cur = *root;
    vram_free_node *parent = nullptr;
    while (cur) {
        parent = cur;
        if (node->offset < cur->offset) {
            cur = cur->left;
        } else {
            cur = cur->right;
        }
    }

    node->parent = parent;
    if (node->offset < parent->offset) {
        parent->left = node;
    } else {
        parent->right = node;
    }

    avl_rebalance_up(root, parent);
}

static void avl_remove(vram_free_node **root, vram_free_node *node)
{
    vram_free_node *rebal_start = nullptr;

    if (node->left && node->right) {
        /* Structural swap with in-order successor (preserves successor's pointer!) */
        vram_free_node *s = node->right;
        while (s->left) {
            s = s->left;
        }
        if (s->parent == node) {
            replace_child(root, node->parent, node, s);
            s->left = node->left;
            if (s->left) {
                s->left->parent = s;
            }
            rebal_start = s;
        } else {
            vram_free_node *s_parent = s->parent;
            vram_free_node *s_right  = s->right;
            s_parent->left = s_right;
            if (s_right) {
                s_right->parent = s_parent;
            }
            replace_child(root, node->parent, node, s);
            s->left = node->left;
            if (s->left) {
                s->left->parent = s;
            }
            s->right = node->right;
            if (s->right) {
                s->right->parent = s;
            }
            rebal_start = s_parent;
        }
    } else {
        vram_free_node *child = node->left ? node->left : node->right;
        rebal_start = node->parent;
        replace_child(root, node->parent, node, child);
    }

    node->left   = nullptr;
    node->right  = nullptr;
    node->parent = nullptr;

    if (rebal_start) {
        avl_rebalance_up(root, rebal_start);
    }
}

static void avl_find_neighbors(vram_free_node *root,
                               uint64_t offset,
                               vram_free_node **out_pred,
                               vram_free_node **out_succ)
{
    vram_free_node *cur  = root;
    vram_free_node *pred = nullptr;
    vram_free_node *succ = nullptr;

    while (cur) {
        if (offset < cur->offset) {
            succ = cur;
            cur  = cur->left;
        } else {
            pred = cur;
            cur  = cur->right;
        }
    }

    *out_pred = pred;
    *out_succ = succ;
}

static void avl_destroy_all(vram_free_node *root)
{
    /* O(N) iterative right-spine destruction (zero recursion, O(1) stack) */
    while (root) {
        if (root->left) {
            vram_free_node *l = root->left;
            root->left = l->right;
            l->right   = root;
            root       = l;
        } else {
            vram_free_node *next = root->right;
            rdna4_free(root, sizeof(vram_free_node));
            root = next;
        }
    }
}

/* =========================================================================
 * Zone Operations
 * ========================================================================= */
static int zone_init(vram_zone *z, uint64_t base, uint64_t end, bool is_visible)
{
    memset(z, 0, sizeof(*z));
    z->base       = base;
    z->end        = end;
    z->is_visible = is_visible;

    if (end <= base) {
        z->total_bytes = 0;
        return RDNA4_OK;
    }

    z->total_bytes = end - base;

    auto *initial = static_cast<vram_free_node *>(rdna4_zalloc(sizeof(vram_free_node)));
    if (!initial) {
        return RDNA4_ERR_NOMEM;
    }
    initial->offset  = base;
    initial->size    = z->total_bytes;
    initial->bin_idx = -1;

    avl_insert(&z->avl_root, initial);
    bin_insert(z, initial);
    return RDNA4_OK;
}

static void zone_fini(vram_zone *z)
{
    avl_destroy_all(z->avl_root);
    memset(z, 0, sizeof(*z));
}

static bool zone_alloc(vram_zone *z, uint64_t req_size, uint64_t align, uint64_t *out_offset)
{
    if (z->total_bytes == 0 || req_size == 0 || (z->total_bytes - z->used_bytes) < req_size) {
        return false;
    }

    const int start_bin = size_to_bin(req_size);
    uint32_t mask = z->non_empty_mask & (~0u << static_cast<uint32_t>(start_bin));

    vram_free_node *chosen = nullptr;
    uint64_t chosen_off = 0;

    while (mask != 0) {
        int b = __builtin_ctz(mask);
        mask &= (mask - 1u);

        for (vram_free_node *n = z->bins[b]; n != nullptr; n = n->bin_next) {
            uint64_t aligned = RDNA4_ALIGN_UP(n->offset, align);
            if (aligned < n->offset) {
                continue; /* overflow */
            }
            uint64_t node_end = n->offset + n->size;
            if (aligned <= node_end && (node_end - aligned) >= req_size) {
                chosen     = n;
                chosen_off = aligned;
                break;
            }
        }
        if (chosen) {
            break;
        }
    }

    if (!chosen) {
        return false;
    }

    const uint64_t orig_start  = chosen->offset;
    const uint64_t orig_end    = chosen->offset + chosen->size;
    const uint64_t alloc_end   = chosen_off + req_size;
    const uint64_t prefix_size = chosen_off - orig_start;
    const uint64_t suffix_size = orig_end - alloc_end;

    if (prefix_size > 0 && suffix_size > 0) {
        /* Pre-allocate suffix node before mutating tree/bins */
        auto *suffix = static_cast<vram_free_node *>(rdna4_zalloc(sizeof(vram_free_node)));
        if (!suffix) {
            return false;
        }
        bin_remove(z, chosen);
        chosen->size = prefix_size;
        bin_insert(z, chosen);

        suffix->offset  = alloc_end;
        suffix->size    = suffix_size;
        suffix->bin_idx = -1;
        avl_insert(&z->avl_root, suffix);
        bin_insert(z, suffix);
    } else if (prefix_size > 0) {
        bin_remove(z, chosen);
        chosen->size = prefix_size;
        bin_insert(z, chosen);
    } else if (suffix_size > 0) {
        bin_remove(z, chosen);
        /* Stays strictly within its original disjoint interval; BST order unchanged */
        chosen->offset = alloc_end;
        chosen->size   = suffix_size;
        bin_insert(z, chosen);
    } else {
        bin_remove(z, chosen);
        avl_remove(&z->avl_root, chosen);
        rdna4_free(chosen, sizeof(vram_free_node));
    }

    z->used_bytes += req_size;
    *out_offset = chosen_off;
    return true;
}

static void zone_free(vram_zone *z, uint64_t offset, uint64_t size)
{
    if (size == 0 || offset < z->base || offset >= z->end || size > (z->end - offset)) {
        RDNA4_ERR("VRAM free out of zone bounds: off=0x%llx size=0x%llx zone=[0x%llx, 0x%llx)",
                  static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(size),
                  static_cast<unsigned long long>(z->base),
                  static_cast<unsigned long long>(z->end));
        return;
    }

    vram_free_node *pred = nullptr;
    vram_free_node *succ = nullptr;
    avl_find_neighbors(z->avl_root, offset, &pred, &succ);

    if ((pred && (pred->offset + pred->size) > offset) ||
        (succ && (offset + size) > succ->offset)) {
        RDNA4_ERR("VRAM double-free or overlapping free detected: off=0x%llx size=0x%llx",
                  static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(size));
        return;
    }

    const bool merge_prev = (pred != nullptr) && ((pred->offset + pred->size) == offset);
    const bool merge_next = (succ != nullptr) && ((offset + size) == succ->offset);

    if (merge_prev && merge_next) {
        bin_remove(z, pred);
        bin_remove(z, succ);
        avl_remove(&z->avl_root, succ);
        pred->size += size + succ->size;
        rdna4_free(succ, sizeof(vram_free_node));
        bin_insert(z, pred);
    } else if (merge_prev) {
        bin_remove(z, pred);
        pred->size += size;
        bin_insert(z, pred);
    } else if (merge_next) {
        bin_remove(z, succ);
        /* Stays strictly > pred->offset and < succ_next->offset; BST order unchanged */
        succ->offset = offset;
        succ->size  += size;
        bin_insert(z, succ);
    } else {
        auto *node = static_cast<vram_free_node *>(rdna4_zalloc(sizeof(vram_free_node)));
        if (!node) {
            RDNA4_ERR("VRAM free failed to allocate tracking node (leaking 0x%llx bytes)",
                      static_cast<unsigned long long>(size));
            return;
        }
        node->offset  = offset;
        node->size    = size;
        node->bin_idx = -1;
        avl_insert(&z->avl_root, node);
        bin_insert(z, node);
    }

    if (z->used_bytes >= size) {
        z->used_bytes -= size;
    } else {
        z->used_bytes = 0;
    }
}

} /* anonymous namespace */

struct rdna4_vram_allocator {
    rdna4_mutex_t lock;
    uint64_t      total_size;
    uint64_t      visible_size;
    uint64_t      reserved_bottom;
    uint64_t      reserved_top;
    vram_zone     visible_zone;
    vram_zone     local_zone;
};

extern "C" {

int rdna4_vram_init(struct rdna4_device *adev, uint64_t total_size, uint64_t visible_size)
{
    if (!adev || total_size < (4u * RDNA4_PAGE_SIZE)) {
        return RDNA4_ERR_INVAL;
    }

    if (adev->vram_alloc) {
        rdna4_vram_fini(adev);
    }

    auto *va = static_cast<struct rdna4_vram_allocator *>(
        rdna4_zalloc(sizeof(struct rdna4_vram_allocator)));
    if (!va) {
        return RDNA4_ERR_NOMEM;
    }

    va->lock = rdna4_mutex_create();
    if (!va->lock) {
        rdna4_free(va, sizeof(*va));
        return RDNA4_ERR_NOMEM;
    }

    const uint64_t aligned_total = RDNA4_ALIGN_DOWN(total_size, RDNA4_PAGE_SIZE);
    const uint64_t clamped_vis   = RDNA4_ALIGN_DOWN(RDNA4_MIN(visible_size, aligned_total),
                                                    RDNA4_PAGE_SIZE);

    /* Reserve bottom 2 MiB (GART/FW metadata) and top 64 MiB (PSP + IP Discovery TMR) */
    uint64_t res_bottom = (aligned_total > (8ULL << 20)) ? kReserveBottomBytes : RDNA4_PAGE_SIZE;
    uint64_t res_top    = (aligned_total >= (128ULL << 20))
                              ? kReserveTopBytes
                              : RDNA4_ALIGN_UP(RDNA4_DISCOVERY_TMR_OFFSET, RDNA4_PAGE_SIZE);

    if (res_bottom + res_top >= aligned_total) {
        res_bottom = RDNA4_PAGE_SIZE;
        res_top    = RDNA4_PAGE_SIZE;
    }

    const uint64_t usable_start = res_bottom;
    const uint64_t usable_end   = aligned_total - res_top;
    const uint64_t vis_end      = RDNA4_MAX(usable_start, RDNA4_MIN(clamped_vis, usable_end));

    va->total_size      = aligned_total;
    va->visible_size    = clamped_vis;
    va->reserved_bottom = res_bottom;
    va->reserved_top    = res_top;

    int rc = zone_init(&va->visible_zone, usable_start, vis_end, true);
    if (rc != RDNA4_OK) {
        rdna4_mutex_destroy(va->lock);
        rdna4_free(va, sizeof(*va));
        return rc;
    }

    rc = zone_init(&va->local_zone, vis_end, usable_end, false);
    if (rc != RDNA4_OK) {
        zone_fini(&va->visible_zone);
        rdna4_mutex_destroy(va->lock);
        rdna4_free(va, sizeof(*va));
        return rc;
    }

    adev->vram_alloc = va;
    adev->stats.vram_allocated_bytes = 0;
    adev->stats.vram_visible_allocated_bytes = 0;
    adev->hw_info.vram_usage = 0;

    RDNA4_INFO("VRAM allocator initialized: total=%lluMiB visible=[0x%llx..0x%llx) local=[0x%llx..0x%llx)",
               static_cast<unsigned long long>(aligned_total >> 20),
               static_cast<unsigned long long>(va->visible_zone.base),
               static_cast<unsigned long long>(va->visible_zone.end),
               static_cast<unsigned long long>(va->local_zone.base),
               static_cast<unsigned long long>(va->local_zone.end));
    return RDNA4_OK;
}

void rdna4_vram_fini(struct rdna4_device *adev)
{
    if (!adev || !adev->vram_alloc) {
        return;
    }

    struct rdna4_vram_allocator *va = adev->vram_alloc;
    adev->vram_alloc = nullptr;

    rdna4_mutex_lock(va->lock);
    zone_fini(&va->visible_zone);
    zone_fini(&va->local_zone);
    rdna4_mutex_unlock(va->lock);

    rdna4_mutex_destroy(va->lock);
    rdna4_free(va, sizeof(*va));

    adev->stats.vram_allocated_bytes = 0;
    adev->stats.vram_visible_allocated_bytes = 0;
    adev->hw_info.vram_usage = 0;
}

int rdna4_vram_alloc(struct rdna4_device *adev,
                     uint64_t size,
                     uint64_t align,
                     bool cpu_visible,
                     struct rdna4_vram_region *out)
{
    if (!adev || !adev->vram_alloc || !out || size == 0) {
        return RDNA4_ERR_INVAL;
    }

    uint64_t eff_align = (align == 0) ? RDNA4_PAGE_SIZE : align;
    if (eff_align < RDNA4_PAGE_SIZE) {
        eff_align = RDNA4_PAGE_SIZE;
    }
    if (!is_power_of_two(eff_align)) {
        return RDNA4_ERR_INVAL;
    }

    const uint64_t aligned_size = RDNA4_ALIGN_UP(size, RDNA4_PAGE_SIZE);
    if (aligned_size < size) {
        return RDNA4_ERR_OVERFLOW;
    }

    struct rdna4_vram_allocator *va = adev->vram_alloc;
    rdna4_mutex_lock(va->lock);

    uint64_t alloc_off = 0;
    bool ok = false;
    bool from_visible = false;

    if (cpu_visible) {
        /* Strictly allocate from CPU-visible BAR0 WC VRAM zone */
        ok = zone_alloc(&va->visible_zone, aligned_size, eff_align, &alloc_off);
        from_visible = ok;
    } else {
        /* Prefer device-local zone first; spill into visible zone (e.g., ReBAR!) */
        ok = zone_alloc(&va->local_zone, aligned_size, eff_align, &alloc_off);
        if (ok) {
            from_visible = false;
        } else {
            ok = zone_alloc(&va->visible_zone, aligned_size, eff_align, &alloc_off);
            from_visible = ok;
        }
    }

    if (ok) {
        const uint64_t vis_used   = va->visible_zone.used_bytes;
        const uint64_t total_used = vis_used + va->local_zone.used_bytes;
        adev->stats.vram_allocated_bytes         = total_used;
        adev->stats.vram_visible_allocated_bytes = vis_used;
        adev->hw_info.vram_usage                 = total_used;
    }
    rdna4_mutex_unlock(va->lock);

    if (!ok) {
        return RDNA4_ERR_NOMEM;
    }

    out->offset  = alloc_off;
    out->size    = aligned_size;
    out->flags   = 0;
    out->visible = from_visible;

    return RDNA4_OK;
}

/*
 * P1-2 reset-failure policy: a hard-wedged GPU that ignored rdna4_sched_reset_ring()
 * can still DMA into host pages. Mark the device lost AND quarantine every future
 * free: memory is intentionally leaked (stat-counted) instead of returned to the
 * host while a live DMA engine may still write it. Critical for host imports,
 * where a premature free would unpin user pages under a running DMA.
 */
extern "C" void rdna4_device_quarantine_dma(struct rdna4_device *adev)
{
    if (!adev) {
        return;
    }
    if (!__atomic_exchange_n(&adev->dma_quarantined, true, __ATOMIC_ACQ_REL)) {
        RDNA4_ERR("DMA quarantine armed: reset failed on a live GPU - "
                  "skipping all further vram/dma frees (intentional stat-counted leak)");
    }
    rdna4_device_mark_lost(adev);
}

extern "C" void rdna4_dma_free_guarded(struct rdna4_device *adev, struct rdna4_dma_buf *buf)
{
    if (!buf) {
        return;
    }
    if (adev && __atomic_load_n(&adev->dma_quarantined, __ATOMIC_ACQUIRE)) {
        /* Leak on purpose: never unmap/unpin memory a wedged GPU may still write. */
        __atomic_add_fetch(&adev->quarantined_free_count, 1ULL, __ATOMIC_RELAXED);
        __atomic_add_fetch(&adev->quarantined_free_bytes, buf->size, __ATOMIC_RELAXED);
        memset(buf, 0, sizeof(*buf));
        return;
    }
    rdna4_dma_free(buf);
}

void rdna4_vram_free(struct rdna4_device *adev, const struct rdna4_vram_region *reg)
{
    if (!adev || !adev->vram_alloc || !reg || reg->size == 0) {
        return;
    }

    if (__atomic_load_n(&adev->dma_quarantined, __ATOMIC_ACQUIRE)) {
        /* Leak on purpose (P1-2): region stays reserved; bookkeeping is discarded
         * at rdna4_vram_fini() anyway. */
        __atomic_add_fetch(&adev->quarantined_free_count, 1ULL, __ATOMIC_RELAXED);
        __atomic_add_fetch(&adev->quarantined_free_bytes, reg->size, __ATOMIC_RELAXED);
        return;
    }

    struct rdna4_vram_allocator *va = adev->vram_alloc;
    rdna4_mutex_lock(va->lock);

    if (reg->offset >= va->visible_zone.base && reg->offset < va->visible_zone.end) {
        zone_free(&va->visible_zone, reg->offset, reg->size);
    } else if (reg->offset >= va->local_zone.base && reg->offset < va->local_zone.end) {
        zone_free(&va->local_zone, reg->offset, reg->size);
    } else {
        RDNA4_ERR("VRAM free for unknown region off=0x%llx size=0x%llx",
                  static_cast<unsigned long long>(reg->offset),
                  static_cast<unsigned long long>(reg->size));
    }

    const uint64_t vis_used   = va->visible_zone.used_bytes;
    const uint64_t total_used = vis_used + va->local_zone.used_bytes;
    adev->stats.vram_allocated_bytes         = total_used;
    adev->stats.vram_visible_allocated_bytes = vis_used;
    adev->hw_info.vram_usage                 = total_used;
    rdna4_mutex_unlock(va->lock);
}

void rdna4_vram_get_usage(struct rdna4_device *adev, uint64_t *total_used, uint64_t *visible_used)
{
    uint64_t tot = 0;
    uint64_t vis = 0;

    if (adev && adev->vram_alloc) {
        struct rdna4_vram_allocator *va = adev->vram_alloc;
        rdna4_mutex_lock(va->lock);
        vis = va->visible_zone.used_bytes;
        tot = vis + va->local_zone.used_bytes;
        rdna4_mutex_unlock(va->lock);
    }

    if (total_used) {
        *total_used = tot;
    }
    if (visible_used) {
        *visible_used = vis;
    }
}

} /* extern "C" */
