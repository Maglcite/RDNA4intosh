/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Host user-space simulation compatibility layer (-DRDNA4_HOST_SIM=1).
 * Implements rdna4_compat.h using POSIX pthreads, posix_memalign(4096),
 * clock_gettime(CLOCK_MONOTONIC), and a thread-safe simulated physical
 * DMA address registry so Virtual Navi 44 can translate GPU-visible host
 * DMA physical addresses back to host CPU pointers.
 */

#include "rdna4_compat.h"

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <mutex>
#include <vector>

namespace {

struct rdna4_host_mutex {
    pthread_mutex_t mtx;
};

struct rdna4_host_spinlock {
    pthread_mutex_t mtx;
};

struct rdna4_host_event {
    pthread_mutex_t mtx;
    pthread_cond_t  cond;
    pthread_cond_t  drain_cond;
    uint64_t        generation;
    uint32_t        waiters;
    bool            destroying;
};

struct rdna4_host_dma_entry {
    uint64_t phys_addr;
    void    *cpu_ptr;
    uint64_t size;
};

struct rdna4_host_dma_state {
    std::mutex                        lock;
    uint64_t                          next_phys = 0x100000000ULL;
    std::vector<rdna4_host_dma_entry> entries;
    void                             *hook_ctx = nullptr;
    void (*register_cb)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size) = nullptr;
    void (*unregister_cb)(void *ctx, uint64_t phys_addr) = nullptr;
};

static rdna4_host_dma_state &get_dma_state()
{
    static rdna4_host_dma_state state;
    return state;
}

static enum rdna4_log_level get_host_log_level()
{
    static bool initialized = false;
    static enum rdna4_log_level level = RDNA4_LOG_INFO;
    if (!initialized) {
        const char *env = getenv("RDNA4_LOG_LEVEL");
        if (env) {
            int parsed = atoi(env);
            if (parsed <= static_cast<int>(RDNA4_LOG_ERR)) {
                level = RDNA4_LOG_ERR;
            } else if (parsed == static_cast<int>(RDNA4_LOG_WARN)) {
                level = RDNA4_LOG_WARN;
            } else if (parsed == static_cast<int>(RDNA4_LOG_INFO)) {
                level = RDNA4_LOG_INFO;
            } else {
                level = RDNA4_LOG_DEBUG;
            }
        }
        initialized = true;
    }
    return level;
}

} /* anonymous namespace */

extern "C" {

/* =========================================================================
 * Host Simulator DMA Hook & Translation Helpers
 * ========================================================================= */
void rdna4_host_set_dma_hooks(
    void *ctx,
    void (*register_cb)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size),
    void (*unregister_cb)(void *ctx, uint64_t phys_addr))
{
    rdna4_host_dma_state &st = get_dma_state();
    std::lock_guard<std::mutex> guard(st.lock);
    st.hook_ctx      = ctx;
    st.register_cb   = register_cb;
    st.unregister_cb = unregister_cb;

    if (st.register_cb) {
        for (const auto &entry : st.entries) {
            st.register_cb(st.hook_ctx, entry.phys_addr, entry.cpu_ptr, entry.size);
        }
    }
}

void *rdna4_host_dma_phys_to_cpu(uint64_t phys_addr, uint64_t len)
{
    rdna4_host_dma_state &st = get_dma_state();
    std::lock_guard<std::mutex> guard(st.lock);
    for (const auto &entry : st.entries) {
        if (phys_addr >= entry.phys_addr) {
            uint64_t off = phys_addr - entry.phys_addr;
            if (off < entry.size && len <= (entry.size - off)) {
                return static_cast<uint8_t *>(entry.cpu_ptr) + off;
            }
        }
    }
    return nullptr;
}

/* =========================================================================
 * Logging
 * ========================================================================= */
void rdna4_log(enum rdna4_log_level level, const char *fmt, ...)
{
    if (!fmt || level > get_host_log_level()) {
        return;
    }

    char msg[1024];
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
        fputs(msg, stderr);
    } else {
        fprintf(stderr, "%s\n", msg);
    }
    fflush(stderr);
}

/* =========================================================================
 * Heap Allocation
 * ========================================================================= */
void *rdna4_alloc(size_t size)
{
    if (size == 0) {
        return nullptr;
    }
    return malloc(size);
}

void *rdna4_zalloc(size_t size)
{
    if (size == 0) {
        return nullptr;
    }
    return calloc(1, size);
}

void rdna4_free(void *ptr, size_t size)
{
    (void)size;
    free(ptr);
}

/* =========================================================================
 * Mutex
 * ========================================================================= */
rdna4_mutex_t rdna4_mutex_create(void)
{
    auto *m = static_cast<rdna4_host_mutex *>(calloc(1, sizeof(rdna4_host_mutex)));
    if (!m) {
        return nullptr;
    }
    if (pthread_mutex_init(&m->mtx, nullptr) != 0) {
        free(m);
        return nullptr;
    }
    return reinterpret_cast<rdna4_mutex_t>(m);
}

void rdna4_mutex_destroy(rdna4_mutex_t m)
{
    if (!m) {
        return;
    }
    auto *hm = reinterpret_cast<rdna4_host_mutex *>(m);
    pthread_mutex_destroy(&hm->mtx);
    free(hm);
}

void rdna4_mutex_lock(rdna4_mutex_t m)
{
    if (m) {
        pthread_mutex_lock(&reinterpret_cast<rdna4_host_mutex *>(m)->mtx);
    }
}

void rdna4_mutex_unlock(rdna4_mutex_t m)
{
    if (m) {
        pthread_mutex_unlock(&reinterpret_cast<rdna4_host_mutex *>(m)->mtx);
    }
}

/* =========================================================================
 * Spinlock
 * ========================================================================= */
rdna4_spinlock_t rdna4_spinlock_create(void)
{
    auto *s = static_cast<rdna4_host_spinlock *>(calloc(1, sizeof(rdna4_host_spinlock)));
    if (!s) {
        return nullptr;
    }
    if (pthread_mutex_init(&s->mtx, nullptr) != 0) {
        free(s);
        return nullptr;
    }
    return reinterpret_cast<rdna4_spinlock_t>(s);
}

void rdna4_spinlock_destroy(rdna4_spinlock_t s)
{
    if (!s) {
        return;
    }
    auto *hs = reinterpret_cast<rdna4_host_spinlock *>(s);
    pthread_mutex_destroy(&hs->mtx);
    free(hs);
}

void rdna4_spinlock_lock(rdna4_spinlock_t s)
{
    if (s) {
        pthread_mutex_lock(&reinterpret_cast<rdna4_host_spinlock *>(s)->mtx);
    }
}

void rdna4_spinlock_unlock(rdna4_spinlock_t s)
{
    if (s) {
        pthread_mutex_unlock(&reinterpret_cast<rdna4_host_spinlock *>(s)->mtx);
    }
}

/* =========================================================================
 * Wait Event
 * ========================================================================= */
rdna4_event_t rdna4_event_create(void)
{
    auto *e = static_cast<rdna4_host_event *>(calloc(1, sizeof(rdna4_host_event)));
    if (!e) {
        return nullptr;
    }
    if (pthread_mutex_init(&e->mtx, nullptr) != 0) {
        free(e);
        return nullptr;
    }
    if (pthread_cond_init(&e->cond, nullptr) != 0) {
        pthread_mutex_destroy(&e->mtx);
        free(e);
        return nullptr;
    }
    if (pthread_cond_init(&e->drain_cond, nullptr) != 0) {
        pthread_cond_destroy(&e->cond);
        pthread_mutex_destroy(&e->mtx);
        free(e);
        return nullptr;
    }
    e->generation = 0;
    e->waiters    = 0;
    e->destroying = false;
    return reinterpret_cast<rdna4_event_t>(e);
}

void rdna4_event_destroy(rdna4_event_t e)
{
    if (!e) {
        return;
    }
    auto *he = reinterpret_cast<rdna4_host_event *>(e);
    pthread_mutex_lock(&he->mtx);
    he->destroying = true;
    he->generation++;
    pthread_cond_broadcast(&he->cond);
    while (he->waiters > 0u) {
        pthread_cond_wait(&he->drain_cond, &he->mtx);
    }
    pthread_mutex_unlock(&he->mtx);
    pthread_cond_destroy(&he->drain_cond);
    pthread_cond_destroy(&he->cond);
    pthread_mutex_destroy(&he->mtx);
    free(he);
}

void rdna4_event_signal_all(rdna4_event_t e)
{
    if (!e) {
        return;
    }
    auto *he = reinterpret_cast<rdna4_host_event *>(e);
    pthread_mutex_lock(&he->mtx);
    if (!he->destroying) {
        he->generation++;
        pthread_cond_broadcast(&he->cond);
    }
    pthread_mutex_unlock(&he->mtx);
}

int rdna4_event_wait_timeout(rdna4_event_t e, uint64_t timeout_ms)
{
    if (!e) {
        return RDNA4_ERR_INVAL;
    }

    auto *he = reinterpret_cast<rdna4_host_event *>(e);
    pthread_mutex_lock(&he->mtx);

    if (he->destroying) {
        pthread_mutex_unlock(&he->mtx);
        return RDNA4_OK;
    }

    if (timeout_ms == 0) {
        pthread_mutex_unlock(&he->mtx);
        return RDNA4_ERR_TIMEOUT;
    }

    const uint64_t start_gen  = he->generation;
    const uint64_t now_ns     = rdna4_time_ns();
    const uint64_t add_ns     = (timeout_ms > (UINT64_MAX / 1000000ULL))
                                    ? (UINT64_MAX - now_ns)
                                    : (timeout_ms * 1000000ULL);
    const uint64_t deadline   = (now_ns > UINT64_MAX - add_ns) ? UINT64_MAX : (now_ns + add_ns);

    he->waiters++;
    int rc = 0;
    while (he->generation == start_gen && !he->destroying) {
        uint64_t cur_ns = rdna4_time_ns();
        if (cur_ns >= deadline) {
            rc = ETIMEDOUT;
            break;
        }
        uint64_t rem_ns = deadline - cur_ns;
        struct timespec rel;
        rel.tv_sec  = static_cast<time_t>(rem_ns / 1000000000ULL);
        rel.tv_nsec = static_cast<long>(rem_ns % 1000000000ULL);

#ifdef __APPLE__
        rc = pthread_cond_timedwait_relative_np(&he->cond, &he->mtx, &rel);
#else
        struct timespec abs_ts;
        clock_gettime(CLOCK_REALTIME, &abs_ts);
        abs_ts.tv_sec  += rel.tv_sec;
        abs_ts.tv_nsec += rel.tv_nsec;
        if (abs_ts.tv_nsec >= 1000000000L) {
            abs_ts.tv_sec += 1;
            abs_ts.tv_nsec -= 1000000000L;
        }
        rc = pthread_cond_timedwait(&he->cond, &he->mtx, &abs_ts);
#endif
        if (rc == ETIMEDOUT || rc == EINTR) {
            break;
        }
    }

    const bool woken = (he->generation != start_gen) || he->destroying;
    he->waiters--;
    if (he->destroying && he->waiters == 0u) {
        pthread_cond_broadcast(&he->drain_cond);
    }
    pthread_mutex_unlock(&he->mtx);

    if (woken) {
        return RDNA4_OK;
    }
    if (rc == EINTR) {
        return RDNA4_ERR_INTR;
    }
    return RDNA4_ERR_TIMEOUT;
}

/* =========================================================================
 * Time & Delays
 * ========================================================================= */
uint64_t rdna4_time_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

void rdna4_udelay(uint32_t us)
{
    if (us == 0) {
        return;
    }
    struct timespec req;
    req.tv_sec  = static_cast<time_t>(us / 1000000u);
    req.tv_nsec = static_cast<long>((us % 1000000u) * 1000u);
    nanosleep(&req, nullptr);
}

void rdna4_msleep(uint32_t ms)
{
    if (ms == 0) {
        return;
    }
    struct timespec req;
    req.tv_sec  = static_cast<time_t>(ms / 1000u);
    req.tv_nsec = static_cast<long>((ms % 1000u) * 1000000u);
    nanosleep(&req, nullptr);
}

/* =========================================================================
 * Simulated DMA Memory Allocation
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

    memset(buf, 0, sizeof(*buf));

    const uint64_t aligned_size = RDNA4_ALIGN_UP(size, RDNA4_PAGE_SIZE);
    const uint64_t page_count64 = aligned_size >> RDNA4_PAGE_SHIFT;
    if (page_count64 == 0 || page_count64 > 0xFFFFFFFFULL) {
        return RDNA4_ERR_OVERFLOW;
    }
    const uint32_t num_pages = static_cast<uint32_t>(page_count64);

    uint64_t eff_align = RDNA4_PAGE_SIZE;
    if ((flags & RDNA4_DMA_CONTIGUOUS) != 0 && align > RDNA4_PAGE_SIZE) {
        eff_align = align;
    }

    void *cpu_ptr = nullptr;
    if (posix_memalign(&cpu_ptr, static_cast<size_t>(eff_align), static_cast<size_t>(aligned_size)) != 0 ||
        !cpu_ptr) {
        return RDNA4_ERR_NOMEM;
    }

    if (flags & RDNA4_DMA_ZERO) {
        memset(cpu_ptr, 0, static_cast<size_t>(aligned_size));
    }

    auto *page_addrs = static_cast<uint64_t *>(calloc(num_pages, sizeof(uint64_t)));
    if (!page_addrs) {
        free(cpu_ptr);
        return RDNA4_ERR_NOMEM;
    }

    uint64_t base_phys = 0;
    {
        rdna4_host_dma_state &st = get_dma_state();
        std::lock_guard<std::mutex> guard(st.lock);
        base_phys    = RDNA4_ALIGN_UP(st.next_phys, eff_align);
        st.next_phys = base_phys + aligned_size;
        st.entries.push_back(rdna4_host_dma_entry{base_phys, cpu_ptr, aligned_size});
        if (st.register_cb) {
            st.register_cb(st.hook_ctx, base_phys, cpu_ptr, aligned_size);
        }
    }

    for (uint32_t i = 0; i < num_pages; ++i) {
        page_addrs[i] = base_phys + static_cast<uint64_t>(i) * RDNA4_PAGE_SIZE;
    }

    buf->cpu_addr   = cpu_ptr;
    buf->dma_addr   = base_phys;
    buf->page_addrs = page_addrs;
    buf->num_pages  = num_pages;
    buf->flags      = flags;
    buf->size       = aligned_size;
    buf->gpu_addr   = 0;
    buf->os_handle  = cpu_ptr;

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
    (void)owning_task;
    (void)forbidden_bars;
    (void)num_forbidden_bars;
    if (!buf || host_va < 0x10000ULL || size == 0ULL)
        return RDNA4_ERR_INVAL;
    if (!RDNA4_IS_ALIGNED(host_va, RDNA4_PAGE_SIZE) ||
        !RDNA4_IS_ALIGNED(size, RDNA4_PAGE_SIZE))
        return RDNA4_ERR_INVAL;
    if (host_va > UINT64_MAX - size)
        return RDNA4_ERR_INVAL;

    const uint64_t page_count64 = size >> RDNA4_PAGE_SHIFT;
    if (page_count64 == 0ULL || page_count64 > 0xFFFFFFFFULL)
        return RDNA4_ERR_OVERFLOW;
    const uint32_t num_pages = static_cast<uint32_t>(page_count64);

    memset(buf, 0, sizeof(*buf));
    if (out_readonly)
        *out_readonly = force_readonly;

    auto *page_addrs = static_cast<uint64_t *>(calloc(num_pages, sizeof(uint64_t)));
    if (!page_addrs)
        return RDNA4_ERR_NOMEM;

    void *cpu_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(host_va));
    uint64_t base_phys = 0;
    {
        rdna4_host_dma_state &st = get_dma_state();
        std::lock_guard<std::mutex> guard(st.lock);
        base_phys    = RDNA4_ALIGN_UP(st.next_phys, RDNA4_PAGE_SIZE);
        st.next_phys = base_phys + size;
        st.entries.push_back(rdna4_host_dma_entry{base_phys, cpu_ptr, size});
        if (st.register_cb) {
            st.register_cb(st.hook_ctx, base_phys, cpu_ptr, size);
        }
    }

    for (uint32_t i = 0; i < num_pages; ++i) {
        page_addrs[i] = base_phys + static_cast<uint64_t>(i) * RDNA4_PAGE_SIZE;
    }

    buf->cpu_addr   = cpu_ptr;
    buf->dma_addr   = base_phys;
    buf->page_addrs = page_addrs;
    buf->num_pages  = num_pages;
    buf->flags      = RDNA4_DMA_COHERENT | RDNA4_DMA_HOST_IMPORT;
    buf->size       = size;
    buf->gpu_addr   = 0;
    buf->os_handle  = nullptr;

    return RDNA4_OK;
}

void rdna4_dma_free(struct rdna4_dma_buf *buf)
{
    if (!buf) {
        return;
    }

    if (buf->dma_addr != 0) {
        rdna4_host_dma_state &st = get_dma_state();
        std::lock_guard<std::mutex> guard(st.lock);
        if (st.unregister_cb) {
            st.unregister_cb(st.hook_ctx, buf->dma_addr);
        }
        for (size_t i = 0; i < st.entries.size(); ++i) {
            if (st.entries[i].phys_addr == buf->dma_addr) {
                st.entries.erase(st.entries.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
    }

    free(buf->page_addrs);
    if ((buf->flags & RDNA4_DMA_HOST_IMPORT) == 0u) {
        free(buf->cpu_addr);
    }
    memset(buf, 0, sizeof(*buf));
}

void rdna4_dma_sync_for_device(struct rdna4_dma_buf *buf)
{
    (void)buf;
    rdna4_wmb();
}

void rdna4_dma_sync_for_cpu(struct rdna4_dma_buf *buf)
{
    (void)buf;
    rdna4_rmb();
}

void *rdna4_dma_retain_descriptor(struct rdna4_dma_buf *buf)
{
    (void)buf;
    return nullptr;
}

} /* extern "C" */
