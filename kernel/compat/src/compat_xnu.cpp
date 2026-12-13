/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * XNU kernel compatibility layer implementation for RDNA4Core.
 * Uses real IOKit / XNU KPIs: IOLog, IOMalloc/IOFree, IOLock, IOSimpleLock,
 * IOLockSleepDeadline/IOLockWakeup, clock_get_uptime, IODelay, IOSleep,
 * IOBufferMemoryDescriptor, and IODMACommand.
 */

#include "rdna4_compat.h"

#include <stdarg.h>
#include <string.h>

#include <kern/clock.h>
#include <kern/kern_types.h>
#include <kern/task.h>
#include <libkern/libkern.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOTypes.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>

namespace {

static enum rdna4_log_level g_xnu_log_level = RDNA4_LOG_INFO;

struct rdna4_xnu_event {
    IOLock  *lock;
    uint64_t generation;
    uint32_t waiters;
    bool     destroying;
};

struct rdna4_xnu_dma_handle {
    IOMemoryDescriptor *md;
    IODMACommand       *dma_cmd;
    IODirection         dir;
    bool                md_prepared;
    bool                cmd_attached;
    bool                is_host_import;
};

static bool rdna4_range_overlaps_bars(uint64_t base,
                                      uint64_t len,
                                      const struct rdna4_bar_range *bars,
                                      uint32_t num_bars)
{
    if (!bars || num_bars == 0u || len == 0ULL)
        return false;
    if (base > UINT64_MAX - len)
        return true;
    const uint64_t end = base + len;
    for (uint32_t i = 0; i < num_bars; ++i) {
        if (bars[i].size == 0ULL)
            continue;
        const uint64_t b_start = bars[i].base;
        const uint64_t b_end = (b_start <= UINT64_MAX - bars[i].size)
                                   ? (b_start + bars[i].size)
                                   : UINT64_MAX;
        if (base < b_end && b_start < end)
            return true;
    }
    return false;
}

} /* anonymous namespace */

extern "C" {

/* =========================================================================
 * Logging
 * ========================================================================= */
void rdna4_log(enum rdna4_log_level level, const char *fmt, ...)
{
    if (!fmt || level > g_xnu_log_level) {
        return;
    }

    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    int len = vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    if (len <= 0) {
        return;
    }

    size_t actual = (static_cast<size_t>(len) < sizeof(msg))
                        ? static_cast<size_t>(len)
                        : (sizeof(msg) - 1u);

    if (actual > 0 && msg[actual - 1u] == '\n') {
        IOLog("%s", msg);
    } else {
        IOLog("%s\n", msg);
    }
}

/* =========================================================================
 * Heap Allocation
 * ========================================================================= */
void *rdna4_alloc(size_t size)
{
    if (size == 0) {
        return nullptr;
    }
    return IOMalloc(size);
}

void *rdna4_zalloc(size_t size)
{
    if (size == 0) {
        return nullptr;
    }
    void *ptr = IOMalloc(size);
    if (ptr) {
        bzero(ptr, size);
    }
    return ptr;
}

void rdna4_free(void *ptr, size_t size)
{
    if (ptr && size > 0) {
        IOFree(ptr, size);
    }
}

/* =========================================================================
 * Mutex (IOLock)
 * ========================================================================= */
rdna4_mutex_t rdna4_mutex_create(void)
{
    return reinterpret_cast<rdna4_mutex_t>(IOLockAlloc());
}

void rdna4_mutex_destroy(rdna4_mutex_t m)
{
    if (m) {
        IOLockFree(reinterpret_cast<IOLock *>(m));
    }
}

void rdna4_mutex_lock(rdna4_mutex_t m)
{
    if (m) {
        IOLockLock(reinterpret_cast<IOLock *>(m));
    }
}

void rdna4_mutex_unlock(rdna4_mutex_t m)
{
    if (m) {
        IOLockUnlock(reinterpret_cast<IOLock *>(m));
    }
}

/* =========================================================================
 * Spinlock (IOSimpleLock)
 *
 * Contract: WorkLoop / kernel thread context ONLY. IOSimpleLockLock does NOT
 * disable hardware interrupts, so callers must never acquire rdna4_spinlock_t
 * from a primary hardware interrupt filter context.
 * ========================================================================= */
rdna4_spinlock_t rdna4_spinlock_create(void)
{
    return reinterpret_cast<rdna4_spinlock_t>(IOSimpleLockAlloc());
}

void rdna4_spinlock_destroy(rdna4_spinlock_t s)
{
    if (s) {
        IOSimpleLockFree(reinterpret_cast<IOSimpleLock *>(s));
    }
}

void rdna4_spinlock_lock(rdna4_spinlock_t s)
{
    if (s) {
        IOSimpleLockLock(reinterpret_cast<IOSimpleLock *>(s));
    }
}

void rdna4_spinlock_unlock(rdna4_spinlock_t s)
{
    if (s) {
        IOSimpleLockUnlock(reinterpret_cast<IOSimpleLock *>(s));
    }
}

/* =========================================================================
 * Wait Event (IOLockSleepDeadline / IOLockWakeup)
 * ========================================================================= */
rdna4_event_t rdna4_event_create(void)
{
    auto *ev = static_cast<rdna4_xnu_event *>(rdna4_zalloc(sizeof(rdna4_xnu_event)));
    if (!ev) {
        return nullptr;
    }

    ev->lock = IOLockAlloc();
    if (!ev->lock) {
        rdna4_free(ev, sizeof(rdna4_xnu_event));
        return nullptr;
    }
    ev->generation = 0u;
    ev->waiters    = 0u;
    ev->destroying = false;
    return reinterpret_cast<rdna4_event_t>(ev);
}

void rdna4_event_destroy(rdna4_event_t e)
{
    if (!e) {
        return;
    }
    auto *ev = reinterpret_cast<rdna4_xnu_event *>(e);
    if (ev->lock) {
        IOLockLock(ev->lock);
        ev->destroying = true;
        ev->generation++;
        IOLockWakeup(ev->lock, &ev->generation, false);
        while (ev->waiters > 0u) {
            IOLockSleep(ev->lock, &ev->waiters, THREAD_UNINT);
        }
        IOLockUnlock(ev->lock);
        IOLockFree(ev->lock);
        ev->lock = nullptr;
    }
    rdna4_free(ev, sizeof(rdna4_xnu_event));
}

void rdna4_event_signal_all(rdna4_event_t e)
{
    if (!e) {
        return;
    }
    auto *ev = reinterpret_cast<rdna4_xnu_event *>(e);
    IOLockLock(ev->lock);
    if (!ev->destroying) {
        ev->generation++;
        IOLockWakeup(ev->lock, &ev->generation, false);
    }
    IOLockUnlock(ev->lock);
}

int rdna4_event_wait_timeout(rdna4_event_t e, uint64_t timeout_ms)
{
    if (!e) {
        return RDNA4_ERR_INVAL;
    }

    auto *ev = reinterpret_cast<rdna4_xnu_event *>(e);
    IOLockLock(ev->lock);

    if (ev->destroying) {
        IOLockUnlock(ev->lock);
        return RDNA4_OK;
    }

    if (timeout_ms == 0) {
        IOLockUnlock(ev->lock);
        return RDNA4_ERR_TIMEOUT;
    }

    const uint64_t start_gen = ev->generation;
    uint32_t clamped_ms = (timeout_ms > 0xFFFFFFFFULL)
                              ? 0xFFFFFFFFu
                              : static_cast<uint32_t>(timeout_ms);
    uint64_t deadline = 0;
    clock_interval_to_deadline(clamped_ms, kMillisecondScale, &deadline);

    ev->waiters++;
    bool interrupted = false;
    while (ev->generation == start_gen && !ev->destroying) {
        int wait_res = IOLockSleepDeadline(ev->lock,
                                           &ev->generation,
                                           static_cast<AbsoluteTime>(deadline),
                                           THREAD_ABORTSAFE);
        if (ev->generation != start_gen || ev->destroying) {
            break;
        }
        if (wait_res == THREAD_INTERRUPTED) {
            interrupted = true;
            break;
        }
        if (wait_res == THREAD_TIMED_OUT) {
            break;
        }
        /* Guard against spurious THREAD_AWAKENED: check deadline before re-sleeping */
        uint64_t now_abs = 0;
        clock_get_uptime(&now_abs);
        if (now_abs >= deadline) {
            break;
        }
    }

    const bool woken = (ev->generation != start_gen) || ev->destroying;
    ev->waiters--;
    if (ev->destroying && ev->waiters == 0u) {
        IOLockWakeup(ev->lock, &ev->waiters, false);
    }
    IOLockUnlock(ev->lock);

    if (woken) {
        return RDNA4_OK;
    }
    if (interrupted) {
        return RDNA4_ERR_INTR;
    }
    return RDNA4_ERR_TIMEOUT;
}

/* =========================================================================
 * Time & Delays
 * ========================================================================= */
uint64_t rdna4_time_ns(void)
{
    uint64_t abstime = 0;
    uint64_t ns = 0;
    clock_get_uptime(&abstime);
    absolutetime_to_nanoseconds(abstime, &ns);
    return ns;
}

void rdna4_udelay(uint32_t us)
{
    if (us > 0) {
        IODelay(us);
    }
}

void rdna4_msleep(uint32_t ms)
{
    if (ms > 0) {
        IOSleep(ms);
    }
}

/* =========================================================================
 * DMA Memory Allocation (IOBufferMemoryDescriptor + IODMACommand)
 * ========================================================================= */
int rdna4_dma_alloc(struct rdna4_dma_buf *buf, uint64_t size, uint64_t align, uint32_t flags)
{
    if (!buf || size == 0) {
        return RDNA4_ERR_INVAL;
    }
    if (align > RDNA4_PAGE_SIZE) {
        if ((flags & RDNA4_DMA_CONTIGUOUS) == 0 ||
            (align & (align - 1ULL)) != 0 ||
            align > RDNA4_HUGE_2M) {
            return RDNA4_ERR_INVAL;
        }
    }

    bzero(buf, sizeof(*buf));

    const uint64_t aligned_size = RDNA4_ALIGN_UP(size, RDNA4_PAGE_SIZE);
    const uint64_t page_count64 = aligned_size >> RDNA4_PAGE_SHIFT;
    if (page_count64 == 0 || page_count64 > 0xFFFFFFFFULL) {
        return RDNA4_ERR_OVERFLOW;
    }
    const uint32_t num_pages = static_cast<uint32_t>(page_count64);

    /*
     * Use 48-bit physical mask for physically-contiguous or aligned allocations;
     * for non-contiguous scatter-gather GTT BOs (up to 256 MiB+ Shared buffers),
     * pass phys_mask=0 to IOBufferMemoryDescriptor (avoids contiguous/masked page
     * exhaustion) while IODMACommand enforces 48-bit DMA mapping below.
     */
    mach_vm_address_t phys_mask = 0ULL;
    if ((flags & RDNA4_DMA_CONTIGUOUS) != 0) {
        phys_mask = 0x0000FFFFFFFFFFFFULL;
        if (align > RDNA4_PAGE_SIZE) {
            phys_mask &= ~(align - 1ULL);
        }
    }

    /*
     * kIOMemoryKernelUserShared guarantees dedicated page-isolated kernel pages
     * that can always be mapped cleanly into user tasks via clientMemoryForType.
     */
    IOOptionBits options = kIODirectionInOut | kIOMemoryKernelUserShared;
    if (flags & RDNA4_DMA_CONTIGUOUS) {
        options |= kIOMemoryPhysicallyContiguous;
    }
    if (flags & RDNA4_DMA_UNCACHED) {
        options |= kIOMapInhibitCache;
    } else if (flags & RDNA4_DMA_WRITECOMBINE) {
        options |= kIOMapWriteCombineCache;
    } else {
        options |= kIOMapCopybackCache;
    }

    auto *handle = static_cast<rdna4_xnu_dma_handle *>(
        rdna4_zalloc(sizeof(rdna4_xnu_dma_handle)));
    if (!handle) {
        return RDNA4_ERR_NOMEM;
    }

    IOBufferMemoryDescriptor *bmd = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
        kernel_task,
        options,
        static_cast<mach_vm_size_t>(aligned_size),
        phys_mask);
    if (!bmd) {
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }
    handle->md             = bmd;
    handle->dir            = kIODirectionInOut;
    handle->is_host_import = false;

    IOReturn kr = handle->md->prepare(kIODirectionInOut);
    if (kr != kIOReturnSuccess) {
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_IO;
    }
    handle->md_prepared = true;

    handle->dma_cmd = IODMACommand::withSpecification(
        kIODMACommandOutputHost64,
        48,
        0,
        IODMACommand::kMapped,
        0,
        1,
        nullptr,
        nullptr);
    if (!handle->dma_cmd) {
        handle->md->complete(kIODirectionInOut);
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }

    kr = handle->dma_cmd->setMemoryDescriptor(handle->md, true);
    if (kr != kIOReturnSuccess) {
        handle->dma_cmd->release();
        handle->md->complete(kIODirectionInOut);
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_IO;
    }
    handle->cmd_attached = true;

    const size_t pages_bytes = static_cast<size_t>(num_pages) * sizeof(uint64_t);
    auto *page_addrs = static_cast<uint64_t *>(rdna4_zalloc(pages_bytes));
    if (!page_addrs) {
        handle->dma_cmd->clearMemoryDescriptor(true);
        handle->dma_cmd->release();
        handle->md->complete(kIODirectionInOut);
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }

    UInt64 offset = 0;
    uint32_t page_idx = 0;
    IODMACommand::Segment64 segs[16];

    while (offset < aligned_size && page_idx < num_pages) {
        UInt32 num_segs = static_cast<UInt32>(RDNA4_ARRAY_SIZE(segs));
        kr = handle->dma_cmd->gen64IOVMSegments(&offset, segs, &num_segs);
        if (kr != kIOReturnSuccess || num_segs == 0) {
            rdna4_free(page_addrs, pages_bytes);
            handle->dma_cmd->clearMemoryDescriptor(true);
            handle->dma_cmd->release();
            handle->md->complete(kIODirectionInOut);
            handle->md->release();
            rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
            return RDNA4_ERR_IO;
        }

        for (UInt32 s = 0; s < num_segs && page_idx < num_pages; ++s) {
            UInt64 seg_addr = segs[s].fIOVMAddr;
            UInt64 seg_len  = segs[s].fLength;
            UInt64 consumed = 0;
            while (consumed < seg_len && page_idx < num_pages) {
                page_addrs[page_idx++] = seg_addr + consumed;
                consumed += RDNA4_PAGE_SIZE;
            }
        }
    }

    if (page_idx != num_pages) {
        rdna4_free(page_addrs, pages_bytes);
        handle->dma_cmd->clearMemoryDescriptor(true);
        handle->dma_cmd->release();
        handle->md->complete(kIODirectionInOut);
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_IO;
    }

    void *cpu_ptr = bmd->getBytesNoCopy();
    if (!cpu_ptr) {
        rdna4_free(page_addrs, pages_bytes);
        handle->dma_cmd->clearMemoryDescriptor(true);
        handle->dma_cmd->release();
        handle->md->complete(kIODirectionInOut);
        handle->md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }

    if (flags & RDNA4_DMA_ZERO) {
        bzero(cpu_ptr, aligned_size);
    }

    buf->cpu_addr   = cpu_ptr;
    buf->dma_addr   = page_addrs[0];
    buf->page_addrs = page_addrs;
    buf->num_pages  = num_pages;
    buf->flags      = flags;
    buf->size       = aligned_size;
    buf->gpu_addr   = 0;
    buf->os_handle  = handle;

    return RDNA4_OK;
}

int rdna4_dma_import_host(struct rdna4_dma_buf *buf,
                          void *owning_task,
                          uint64_t host_va,
                          uint64_t size,
                          bool force_readonly,
                          const struct rdna4_bar_range *forbidden_bars,
                          uint32_t num_forbidden_bars,
                          bool *out_readonly)
{
    if (!buf || !owning_task || size == 0ULL)
        return RDNA4_ERR_INVAL;
    if (!RDNA4_IS_ALIGNED(host_va, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(size, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;
    if (host_va < 0x10000ULL || host_va > UINT64_MAX - size)
        return RDNA4_ERR_INVAL;

    task_t task = static_cast<task_t>(owning_task);
    if (current_task() != task)
        return RDNA4_ERR_ACCESS;

    const uint64_t page_count64 = size >> RDNA4_PAGE_SHIFT;
    if (page_count64 == 0ULL || page_count64 > 0xFFFFFFFFULL)
        return RDNA4_ERR_OVERFLOW;
    const uint32_t num_pages = static_cast<uint32_t>(page_count64);

    bzero(buf, sizeof(*buf));
    if (out_readonly)
        *out_readonly = false;

    IOMemoryDescriptor *md = nullptr;
    IODirection dir = kIODirectionInOut;
    bool readonly = false;

    if (!force_readonly) {
        md = IOMemoryDescriptor::withAddressRange(
            static_cast<mach_vm_address_t>(host_va),
            static_cast<mach_vm_size_t>(size),
            kIODirectionInOut,
            task);
        if (md) {
            if (md->prepare(kIODirectionInOut) != kIOReturnSuccess) {
                md->release();
                md = nullptr;
            }
        }
    }

    if (!md) {
        dir = kIODirectionOut; /* Device reads caller's read-only pages */
        md = IOMemoryDescriptor::withAddressRange(
            static_cast<mach_vm_address_t>(host_va),
            static_cast<mach_vm_size_t>(size),
            dir,
            task);
        if (!md)
            return RDNA4_ERR_NOMEM;
        if (md->prepare(dir) != kIOReturnSuccess) {
            md->release();
            return RDNA4_ERR_INVAL;
        }
        readonly = true;
    }

    /* Security gate: reject any raw physical page overlapping our PCI BARs */
    {
        IOByteCount walk_off = 0;
        while (walk_off < static_cast<IOByteCount>(size)) {
            IOByteCount seg_len = 0;
            addr64_t pa = md->getPhysicalSegment(walk_off, &seg_len, kIOMemoryMapperNone);
            if (pa == 0ULL || seg_len == 0u || !RDNA4_IS_ALIGNED(pa, RDNA4_PAGE_SIZE)) {
                md->complete(dir);
                md->release();
                return RDNA4_ERR_INVAL;
            }
            uint64_t check_len = static_cast<uint64_t>(seg_len);
            if (check_len > size - static_cast<uint64_t>(walk_off))
                check_len = size - static_cast<uint64_t>(walk_off);
            if (rdna4_range_overlaps_bars(static_cast<uint64_t>(pa), check_len,
                                          forbidden_bars, num_forbidden_bars)) {
                md->complete(dir);
                md->release();
                return RDNA4_ERR_ACCESS;
            }
            walk_off += static_cast<IOByteCount>(check_len);
        }
    }

    auto *handle = static_cast<rdna4_xnu_dma_handle *>(
        rdna4_zalloc(sizeof(rdna4_xnu_dma_handle)));
    if (!handle) {
        md->complete(dir);
        md->release();
        return RDNA4_ERR_NOMEM;
    }
    handle->md             = md;
    handle->dir            = dir;
    handle->md_prepared    = true;
    handle->is_host_import = true;

    handle->dma_cmd = IODMACommand::withSpecification(
        kIODMACommandOutputHost64,
        48,
        0,
        IODMACommand::kMapped,
        0,
        1,
        nullptr,
        nullptr);
    if (!handle->dma_cmd) {
        md->complete(dir);
        md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }

    IOReturn kr = handle->dma_cmd->setMemoryDescriptor(md, true);
    if (kr != kIOReturnSuccess) {
        handle->dma_cmd->release();
        md->complete(dir);
        md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_IO;
    }
    handle->cmd_attached = true;

    const size_t pages_bytes = static_cast<size_t>(num_pages) * sizeof(uint64_t);
    auto *page_addrs = static_cast<uint64_t *>(rdna4_zalloc(pages_bytes));
    if (!page_addrs) {
        handle->dma_cmd->clearMemoryDescriptor(true);
        handle->dma_cmd->release();
        md->complete(dir);
        md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return RDNA4_ERR_NOMEM;
    }

    UInt64 offset = 0;
    uint32_t page_idx = 0;
    IODMACommand::Segment64 segs[16];
    int err = RDNA4_OK;

    while (offset < size && page_idx < num_pages) {
        UInt32 num_segs = static_cast<UInt32>(RDNA4_ARRAY_SIZE(segs));
        kr = handle->dma_cmd->gen64IOVMSegments(&offset, segs, &num_segs);
        if (kr != kIOReturnSuccess || num_segs == 0u) {
            err = RDNA4_ERR_IO;
            break;
        }
        for (UInt32 s = 0; s < num_segs && page_idx < num_pages; ++s) {
            UInt64 seg_addr = segs[s].fIOVMAddr;
            UInt64 seg_len  = segs[s].fLength;
            if (seg_addr == 0ULL || !RDNA4_IS_ALIGNED(seg_addr, RDNA4_PAGE_SIZE) ||
                !RDNA4_IS_ALIGNED(seg_len, RDNA4_PAGE_SIZE) ||
                seg_addr >= (1ULL << 48) ||
                rdna4_range_overlaps_bars(seg_addr, seg_len, forbidden_bars, num_forbidden_bars)) {
                err = RDNA4_ERR_ACCESS;
                break;
            }
            UInt64 consumed = 0;
            while (consumed < seg_len && page_idx < num_pages) {
                page_addrs[page_idx++] = seg_addr + consumed;
                consumed += RDNA4_PAGE_SIZE;
            }
        }
        if (err != RDNA4_OK)
            break;
    }

    if (err != RDNA4_OK || page_idx != num_pages) {
        rdna4_free(page_addrs, pages_bytes);
        handle->dma_cmd->clearMemoryDescriptor(true);
        handle->dma_cmd->release();
        md->complete(dir);
        md->release();
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
        return (err != RDNA4_OK) ? err : RDNA4_ERR_IO;
    }

    buf->cpu_addr   = nullptr; /* Caller owns user VA; kernel never dereferences it */
    buf->dma_addr   = page_addrs[0];
    buf->page_addrs = page_addrs;
    buf->num_pages  = num_pages;
    buf->flags      = RDNA4_DMA_COHERENT | RDNA4_DMA_HOST_IMPORT;
    buf->size       = size;
    buf->gpu_addr   = 0;
    buf->os_handle  = handle;

    if (out_readonly)
        *out_readonly = readonly;
    return RDNA4_OK;
}

void rdna4_dma_free(struct rdna4_dma_buf *buf)
{
    if (!buf) {
        return;
    }

    if (buf->page_addrs && buf->num_pages > 0) {
        rdna4_free(buf->page_addrs, static_cast<size_t>(buf->num_pages) * sizeof(uint64_t));
    }

    if (buf->os_handle) {
        auto *handle = static_cast<rdna4_xnu_dma_handle *>(buf->os_handle);
        if (handle->dma_cmd) {
            if (handle->cmd_attached) {
                handle->dma_cmd->clearMemoryDescriptor(true);
                handle->cmd_attached = false;
            }
            handle->dma_cmd->release();
            handle->dma_cmd = nullptr;
        }
        if (handle->md) {
            if (handle->md_prepared) {
                handle->md->complete(handle->dir);
                handle->md_prepared = false;
            }
            handle->md->release();
            handle->md = nullptr;
        }
        rdna4_free(handle, sizeof(rdna4_xnu_dma_handle));
    }

    bzero(buf, sizeof(*buf));
}

void rdna4_dma_sync_for_device(struct rdna4_dma_buf *buf)
{
    if (!buf) {
        return;
    }
    rdna4_wmb();
    if (buf->os_handle) {
        auto *handle = static_cast<rdna4_xnu_dma_handle *>(buf->os_handle);
        if (handle->dma_cmd && handle->cmd_attached) {
            handle->dma_cmd->synchronize(kIODirectionOut);
        }
    }
}

void rdna4_dma_sync_for_cpu(struct rdna4_dma_buf *buf)
{
    if (!buf) {
        return;
    }
    if (buf->os_handle) {
        auto *handle = static_cast<rdna4_xnu_dma_handle *>(buf->os_handle);
        if (handle->dma_cmd && handle->cmd_attached) {
            handle->dma_cmd->synchronize(kIODirectionIn);
        }
    }
    rdna4_rmb();
}

void *rdna4_dma_retain_descriptor(struct rdna4_dma_buf *buf)
{
    if (!buf || !buf->os_handle) {
        return nullptr;
    }
    auto *handle = static_cast<rdna4_xnu_dma_handle *>(buf->os_handle);
    if (!handle->md || handle->is_host_import) {
        return nullptr;
    }
    handle->md->retain();
    return handle->md;
}

} /* extern "C" */
