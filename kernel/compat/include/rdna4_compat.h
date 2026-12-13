/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Portable OS compatibility layer for RDNA4Core.
 * Compiles cleanly under both XNU kernel (-mkernel / KERNEL) and host
 * user-space simulation (-DRDNA4_HOST_SIM=1) for register-level testing
 * against the Virtual Navi 44 Silicon Simulator.
 */

#ifndef RDNA4_COMPAT_H
#define RDNA4_COMPAT_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Common Bit / Alignment / Compiler Helpers
 * ========================================================================= */
#define RDNA4_ALIGN_UP(x, a)     (((uint64_t)(x) + ((uint64_t)(a) - 1ULL)) & ~((uint64_t)(a) - 1ULL))
#define RDNA4_ALIGN_DOWN(x, a)   ((uint64_t)(x) & ~((uint64_t)(a) - 1ULL))
#define RDNA4_IS_ALIGNED(x, a)   (((uint64_t)(x) & ((uint64_t)(a) - 1ULL)) == 0ULL)
#define RDNA4_ARRAY_SIZE(a)      (sizeof(a) / sizeof((a)[0]))
#define RDNA4_MIN(a, b)          ((a) < (b) ? (a) : (b))
#define RDNA4_MAX(a, b)          ((a) > (b) ? (a) : (b))
#define RDNA4_PAGE_SIZE          4096ULL
#define RDNA4_PAGE_SHIFT         12u
#define RDNA4_HUGE_64K           65536ULL
#define RDNA4_HUGE_2M            (2ULL * 1024ULL * 1024ULL)

#define RDNA4_LIKELY(x)          __builtin_expect(!!(x), 1)
#define RDNA4_UNLIKELY(x)        __builtin_expect(!!(x), 0)

/* Memory barriers (x86_64) */
static inline void rdna4_mb(void)  { __asm__ volatile("mfence" ::: "memory"); }
static inline void rdna4_rmb(void) { __asm__ volatile("lfence" ::: "memory"); }
static inline void rdna4_wmb(void) { __asm__ volatile("sfence" ::: "memory"); }
static inline void rdna4_cpu_relax(void) { __asm__ volatile("pause" ::: "memory"); }

/* Standard negative errno-style status codes */
#define RDNA4_OK                 0
#define RDNA4_ERR_INVAL         (-22)
#define RDNA4_ERR_NOMEM         (-12)
#define RDNA4_ERR_BUSY          (-16)
#define RDNA4_ERR_TIMEOUT       (-60)
#define RDNA4_ERR_IO            (-5)
#define RDNA4_ERR_NOENT         (-2)
#define RDNA4_ERR_NOSYS         (-78)
#define RDNA4_ERR_NODEV         (-19)
#define RDNA4_ERR_ACCESS        (-13)
#define RDNA4_ERR_OVERFLOW      (-75)
#define RDNA4_ERR_RESET         (-104)
#define RDNA4_ERR_INTR          (-4)

/* =========================================================================
 * Logging
 * ========================================================================= */
enum rdna4_log_level {
    RDNA4_LOG_ERR   = 0,
    RDNA4_LOG_WARN  = 1,
    RDNA4_LOG_INFO  = 2,
    RDNA4_LOG_DEBUG = 3
};

void rdna4_log(enum rdna4_log_level level, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

#define RDNA4_ERR(fmt, ...)   rdna4_log(RDNA4_LOG_ERR,   "[RDNA4 ERR] " fmt, ##__VA_ARGS__)
#define RDNA4_WARN(fmt, ...)  rdna4_log(RDNA4_LOG_WARN,  "[RDNA4 WRN] " fmt, ##__VA_ARGS__)
#define RDNA4_INFO(fmt, ...)  rdna4_log(RDNA4_LOG_INFO,  "[RDNA4 INF] " fmt, ##__VA_ARGS__)
#define RDNA4_DBG(fmt, ...)   rdna4_log(RDNA4_LOG_DEBUG, "[RDNA4 DBG] " fmt, ##__VA_ARGS__)

/* =========================================================================
 * Heap Allocation (never put big structs on XNU's 16 KB kernel stack!)
 * ========================================================================= */
void *rdna4_zalloc(size_t size);
void *rdna4_alloc(size_t size);
void  rdna4_free(void *ptr, size_t size);

/* =========================================================================
 * Synchronization Primitives (opaque handles backed by IOLock/IOSimpleLock
 * under XNU, or pthread_mutex/cond/atomic under RDNA4_HOST_SIM)
 * ========================================================================= */
typedef struct rdna4_mutex_impl    *rdna4_mutex_t;
typedef struct rdna4_spinlock_impl *rdna4_spinlock_t;
typedef struct rdna4_event_impl    *rdna4_event_t;

rdna4_mutex_t    rdna4_mutex_create(void);
void             rdna4_mutex_destroy(rdna4_mutex_t m);
void             rdna4_mutex_lock(rdna4_mutex_t m);
void             rdna4_mutex_unlock(rdna4_mutex_t m);

rdna4_spinlock_t rdna4_spinlock_create(void);
void             rdna4_spinlock_destroy(rdna4_spinlock_t s);
void             rdna4_spinlock_lock(rdna4_spinlock_t s);
void             rdna4_spinlock_unlock(rdna4_spinlock_t s);

rdna4_event_t    rdna4_event_create(void);
void             rdna4_event_destroy(rdna4_event_t e);
void             rdna4_event_signal_all(rdna4_event_t e);
/* Returns 0 if woken, RDNA4_ERR_TIMEOUT on timeout_ms expiry */
int              rdna4_event_wait_timeout(rdna4_event_t e, uint64_t timeout_ms);

/* =========================================================================
 * Time & Delays
 * ========================================================================= */
uint64_t rdna4_time_ns(void);
void     rdna4_udelay(uint32_t us);
void     rdna4_msleep(uint32_t ms);

/* =========================================================================
 * Coherent / Write-Combined DMA Memory Buffer
 * ========================================================================= */
enum rdna4_dma_flags {
    RDNA4_DMA_COHERENT      = (1u << 0), /* Cached coherent host memory (default) */
    RDNA4_DMA_WRITECOMBINE  = (1u << 1), /* Write-combined (fast ring/staging) */
    RDNA4_DMA_UNCACHED      = (1u << 2), /* Uncached (IH/MES/MQD/writeback) */
    RDNA4_DMA_CONTIGUOUS    = (1u << 3), /* Physically contiguous */
    RDNA4_DMA_ZERO          = (1u << 4), /* Zero-initialize on alloc */
    RDNA4_DMA_HOST_IMPORT   = (1u << 5)  /* Pinned caller user-space range (no kernel cpu_addr) */
};

struct rdna4_bar_range {
    uint64_t base;
    uint64_t size;
};

struct rdna4_dma_buf {
    void     *cpu_addr;     /* Kernel/host virtual pointer */
    uint64_t  dma_addr;     /* Physical / bus DMA address (contiguous or page 0) */
    uint64_t *page_addrs;   /* Array of 4KB physical addresses (num_pages entries) */
    uint32_t  num_pages;
    uint32_t  flags;
    uint64_t  size;         /* Byte size (page-aligned) */
    uint64_t  gpu_addr;     /* Assigned GART / GPUVA address (if mapped) */
    void     *os_handle;    /* IOBufferMemoryDescriptor* + IODMACommand* in XNU */
};

int   rdna4_dma_alloc(struct rdna4_dma_buf *buf, uint64_t size, uint64_t align, uint32_t flags);
int   rdna4_dma_import_host(struct rdna4_dma_buf *buf,
                            void *owning_task,
                            uint64_t host_va,
                            uint64_t size,
                            bool force_readonly,
                            const struct rdna4_bar_range *forbidden_bars,
                            uint32_t num_forbidden_bars,
                            bool *out_readonly);
void  rdna4_dma_free(struct rdna4_dma_buf *buf);
void  rdna4_dma_sync_for_device(struct rdna4_dma_buf *buf);
void  rdna4_dma_sync_for_cpu(struct rdna4_dma_buf *buf);
void *rdna4_dma_retain_descriptor(struct rdna4_dma_buf *buf);

/* =========================================================================
 * Hardware Bus / Register / Doorbell / VRAM Backend Ops
 * (In XNU, backed by IOPCIDevice BAR mappings; in RDNA4_HOST_SIM, backed by
 *  the Virtual Navi 44 Silicon Simulator!)
 * ========================================================================= */
struct rdna4_bus_ops {
    void *ctx;

    /* PCIe config space */
    uint32_t (*pci_read32)(void *ctx, uint32_t offset);
    void     (*pci_write32)(void *ctx, uint32_t offset, uint32_t val);

    /* BAR5 MMIO register access (dword_offset = register index, byte_offset = dword_offset*4) */
    uint32_t (*mmio_read32)(void *ctx, uint32_t dword_offset);
    void     (*mmio_write32)(void *ctx, uint32_t dword_offset, uint32_t val);

    /* BAR2 64-bit doorbell write (qword_index = doorbell slot index) */
    void     (*doorbell_write64)(void *ctx, uint32_t qword_index, uint64_t val);
    void     (*doorbell_write32)(void *ctx, uint32_t dword_index, uint32_t val);

    /* BAR0 CPU-visible VRAM window access (offset from start of VRAM) */
    int      (*vram_read)(void *ctx, uint64_t vram_offset, void *dst, uint64_t len);
    int      (*vram_write)(void *ctx, uint64_t vram_offset, const void *src, uint64_t len);
    void    *(*vram_cpu_ptr)(void *ctx, uint64_t vram_offset, uint64_t len);

    /* Optional simulator hook: register host DMA memory for GPU page-table walk */
    void     (*sim_register_dma)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size);
    void     (*sim_unregister_dma)(void *ctx, uint64_t phys_addr);
};

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_COMPAT_H */
