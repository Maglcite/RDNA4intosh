/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * stress_concurrency.mm — LANE B1 race/stress for the Metal plugin async
 * submission paths:
 *   1. Multi-threaded commit (plain coalesced CBs) vs waitUntilCompleted from
 *      dedicated waiter threads, plus concurrent rdna4_vk_flush_pending.
 *   2. Concurrent waitUntilCompleted on one CB from many threads.
 *   3. Direct C API races on the SAME backend ctx: rdna4_vk_submit_async
 *      (coalesceable + non-coalesceable batches) vs wait_ticket/flush_pending,
 *      with buffer create/destroy churn racing the coalescing flush.
 *   4. Device/queue teardown churn with armed coalesce timers (watcher + GCD
 *      timer vs rdna4_vk_destroy / ARC dealloc UAF hunting).
 *
 * Run under ASan+UBSan (and TSan) with RDNA4_SIM=1.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <objc/message.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "RDNA4MTLInternal.h"
#include "rdna4_vk_backend.h"

static int g_findings = 0;
static std::mutex g_findings_mu;

static void finding(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
#include <cstdarg>
static void finding(const char *fmt, ...) {
    va_list ap;
    std::lock_guard<std::mutex> lk(g_findings_mu);
    va_start(ap, fmt);
    fprintf(stderr, "FINDING: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    g_findings++;
}

static id<MTLDevice> make_device(NSString *cacheDir) {
    Class devCls = objc_getClass("RDNA4MTLDevice");
    if (!devCls) {
        finding("RDNA4MTLDevice class not registered (in-process link broken?)");
        return nil;
    }
    id dev = ((id (*)(id, SEL, id))objc_msgSend)(
        devCls, sel_registerName("newStandaloneDeviceWithCacheDir:"), cacheDir);
    return (id<MTLDevice>)dev;
}

/* Encode a tiny "plain" CB: one blit fill, no completion handlers, no events
 * -> batch_is_coalesceable() == true (hits the coalescing append/flush races). */
static id<MTLCommandBuffer> make_plain_cb(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                          id<MTLBuffer> buf) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:buf range:NSMakeRange(0, 256) value:0x5A];
    [blit endEncoding];
    (void)dev;
    return cb;
}

/* =====================================================================
 * Phase 1: commit vs waitUntilCompleted vs flush_pending (mixed threads)
 * ===================================================================== */
namespace {

struct CtxRing {
    std::mutex mu;
    std::deque<id<MTLCommandBuffer>> q;
    std::atomic<bool> done{false};

    void push(id<MTLCommandBuffer> cb) {
        std::lock_guard<std::mutex> lk(mu);
        q.push_back(cb);
    }
    id<MTLCommandBuffer> pop() {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return nil;
        id<MTLCommandBuffer> cb = q.front();
        q.pop_front();
        return cb;
    }
};

} // namespace

static void phase_commit_vs_wait(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 rdna4_vk_ctx_t *ctx, int iters) {
    CtxRing ring;
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (!buf) { finding("phase1: newBufferWithLength failed"); return; }

    std::vector<std::thread> submitters, waiters;
    for (int t = 0; t < 4; t++) {
        submitters.emplace_back([&, t] {
            for (int i = 0; i < iters; i++) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = make_plain_cb(dev, q, buf);
                    [cb commit];
                    ring.push(cb);
                }
            }
        });
    }
    for (int t = 0; t < 2; t++) {
        waiters.emplace_back([&] {
            for (;;) {
                id<MTLCommandBuffer> cb = ring.pop();
                if (!cb) {
                    if (ring.done.load()) break;
                    std::this_thread::yield();
                    continue;
                }
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError)
                    finding("phase1: CB completed with error: %s",
                            cb.error ? cb.error.localizedDescription.UTF8String : "?");
            }
        });
    }
    std::thread flusher([&] {
        while (!ring.done.load()) {
            rdna4_vk_flush_pending(ctx);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    /* Direct C API traffic on the same ctx (different tickets racing the
     * Metal-layer commits and the coalesce timer) */
    std::thread csubmit([&] {
        rdna4_cmd_packet_t pkts[3];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].opcode = RDNA4_CMD_NOP;
        pkts[1].opcode = RDNA4_CMD_SET_VIEWPORT;
        pkts[2].opcode = RDNA4_CMD_NOP;
        for (int i = 0; i < iters * 2; i++) {
            rdna4_submit_batch_t b;
            memset(&b, 0, sizeof(b));
            b.packets = pkts;
            b.packet_count = 2;
            uint64_t tk = rdna4_vk_submit_async(ctx, &b);
            if (!tk) { finding("phase1: submit_async ticket 0"); continue; }
            if ((i & 0x1F) == 0) (void)rdna4_vk_wait_ticket(ctx, tk, 2000000000ULL);
        }
    });

    for (auto &t : submitters) t.join();
    ring.done.store(true);
    for (auto &t : waiters) t.join();
    flusher.join();
    csubmit.join();

    /* Drain: every committed CB must be complete now */
    rdna4_vk_flush_pending(ctx);
}

/* =====================================================================
 * Phase 2: many threads waiting on the SAME CB
 * ===================================================================== */
static void phase_shared_wait(id<MTLDevice> dev, id<MTLCommandQueue> q, int rounds) {
    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (!buf) return;
    for (int r = 0; r < rounds; r++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = make_plain_cb(dev, q, buf);
            [cb commit];
            std::vector<std::thread> ws;
            std::atomic<int> okCount{0};
            for (int t = 0; t < 4; t++) {
                ws.emplace_back([&] {
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusCompleted)
                        okCount.fetch_add(1);
                });
            }
            for (auto &t : ws) t.join();
            if (okCount.load() != 4)
                finding("phase2: shared waitUntilCompleted: %d/4 saw Completed (status=%lu)",
                        okCount.load(), (unsigned long)cb.status);
        }
    }
}

/* =====================================================================
 * Phase 3: raw backend races — submit coalescing vs buffer destroy churn
 * ===================================================================== */
static void phase_backend_races(rdna4_vk_ctx_t *ctx, int iters) {
    std::atomic<bool> stop{false};
    std::vector<std::thread> ts;

    /* Coalesceable submitters (hammer the append + timer flush path) */
    for (int t = 0; t < 3; t++) {
        ts.emplace_back([&, t] {
            unsigned seed = 0xF00D + t;
            for (int i = 0; i < iters && !stop.load(); i++) {
                rdna4_cmd_packet_t pkts[8];
                memset(pkts, 0, sizeof(pkts));
                uint32_t n = 1 + (seed = seed * 1103515245 + 12345, (seed >> 16) % 7);
                for (uint32_t k = 0; k < n; k++) pkts[k].opcode = RDNA4_CMD_NOP;
                rdna4_submit_batch_t b;
                memset(&b, 0, sizeof(b));
                b.packets = pkts;
                b.packet_count = n;
                uint64_t tk = rdna4_vk_submit_async(ctx, &b);
                if (!tk) { finding("phase3: ticket 0"); continue; }
                if ((i & 0xF) == 0) (void)rdna4_vk_is_ticket_complete(ctx, tk);
                if ((i & 0x3F) == 0) (void)rdna4_vk_wait_ticket(ctx, tk, 2000000000ULL);
            }
        });
    }
    /* Non-coalesceable interleaved batches (force flush_coalesced_locked) */
    for (int t = 0; t < 2; t++) {
        ts.emplace_back([&, t] {
            for (int i = 0; i < iters && !stop.load(); i++) {
                rdna4_cmd_packet_t pkt;
                memset(&pkt, 0, sizeof(pkt));
                pkt.opcode = (i & 1) ? RDNA4_CMD_SIGNAL_EVENT : RDNA4_CMD_WAIT_EVENT;
                rdna4_submit_batch_t b;
                memset(&b, 0, sizeof(b));
                b.packets = &pkt;
                b.packet_count = 1;
                /* t==0: rejected by opcode filter; t==1: rejected by completed_cb */
                if (t == 1) b.completed_cb = [](uint64_t, int, void *) {};
                uint64_t tk = rdna4_vk_submit_async(ctx, &b);
                if (tk && (i & 0x7) == 0) (void)rdna4_vk_wait_ticket(ctx, tk, 2000000000ULL);
            }
        });
    }
    /* Waiter + flusher */
    ts.emplace_back([&] {
        while (!stop.load()) {
            rdna4_vk_flush_pending(ctx);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });
    /* Buffer churn racing coalesced flushes */
    for (int t = 0; t < 2; t++) {
        ts.emplace_back([&] {
            for (int i = 0; i < iters / 2 && !stop.load(); i++) {
                rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(ctx, 4096,
                                                             RDNA4_STORAGE_SHARED, nullptr);
                if (!b) continue;
                rdna4_cmd_packet_t pkt;
                memset(&pkt, 0, sizeof(pkt));
                pkt.opcode = RDNA4_CMD_BLIT_SYNC_RESOURCE;
                pkt.u0 = 0;
                pkt.p0 = (uintptr_t)b;
                rdna4_submit_batch_t batch;
                memset(&batch, 0, sizeof(batch));
                batch.packets = &pkt;
                batch.packet_count = 1;
                uint64_t tk = rdna4_vk_submit_async(ctx, &batch);
                if (tk && (i & 1)) (void)rdna4_vk_wait_ticket(ctx, tk, 2000000000ULL);
                rdna4_vk_buffer_destroy(ctx, b);
            }
        });
    }

    for (auto &t : ts) t.join();
    stop.store(true);
    rdna4_vk_flush_pending(ctx);
}

/* =====================================================================
 * Phase 4: device teardown churn with armed coalesce timers
 * ===================================================================== */
static void phase_teardown_churn(NSString *cacheDir, int rounds) {
    for (int r = 0; r < rounds; r++) {
        @autoreleasepool {
            id<MTLDevice> dev = make_device(cacheDir);
            if (!dev) { finding("phase4: device create failed at round %d", r); return; }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            if (!q || !buf) { finding("phase4: queue/buffer failed"); continue; }
            rdna4_vk_ctx_t *ctx = rdna4_device_get_ctx(dev);
            /* Commit plain CBs to arm the 150 us coalesce timer, then drop
             * everything WITHOUT waiting: timer/watcher vs dealloc UAF hunt */
            for (int i = 0; i < 8; i++) {
                id<MTLCommandBuffer> cb = make_plain_cb(dev, q, buf);
                [cb commit];
            }
            if (ctx) rdna4_vk_flush_pending(ctx);
            /* Intentionally drop dev/q/buf/cb here (ARC teardown) */
        }
        /* Give dangling GCD timer blocks a chance to fire on freed ctx */
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
}

/* =====================================================================
 * Phase 5: commit/destroy-while-inflight via unretained CBs (contract probe)
 * ===================================================================== */
static void phase_unretained_inflight(id<MTLDevice> dev, id<MTLCommandQueue> q, int iters) {
    for (int i = 0; i < iters; i++) {
        @autoreleasepool {
            id<MTLBuffer> buf = [dev newBufferWithLength:256
                                                options:MTLResourceStorageModeShared];
            if (!buf) break;
            id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:buf range:NSMakeRange(0, 256) value:(uint8_t)i];
            [blit endEncoding];
            [cb commit];
            /* Drop the buffer immediately while the CB may be in flight:
             * probes rdna4_vk_buffer_destroy vs submitted-but-unretired work. */
            buf = nil;
            [cb waitUntilCompleted];
        }
    }
}

int main(int argc, const char **argv) {
    int scale = (argc > 1) ? atoi(argv[1]) : 1;
    printf("stress_concurrency: starting (scale=%d)\n", scale);
    fflush(stdout);

    NSString *cacheDir = [NSString stringWithFormat:@"/tmp/rdna4_stress_cc_%d",
                                                     (int)getpid()];
    [[NSFileManager defaultManager] createDirectoryAtPath:cacheDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];

    @autoreleasepool {
        id<MTLDevice> dev = make_device(cacheDir);
        if (!dev) {
            fprintf(stderr, "FINDING: no RDNA4MTLDevice\n");
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "FINDING: newCommandQueue failed\n");
            return 2;
        }
        rdna4_vk_ctx_t *ctx = rdna4_device_get_ctx(dev);
        if (!ctx) {
            fprintf(stderr, "FINDING: rdna4_device_get_ctx returned NULL\n");
            return 2;
        }

        printf("stress_concurrency: [1] commit vs waitUntilCompleted vs flush\n");
        phase_commit_vs_wait(dev, q, ctx, 400 * scale);

        printf("stress_concurrency: [2] shared-CB concurrent waitUntilCompleted\n");
        phase_shared_wait(dev, q, 50 * scale);

        printf("stress_concurrency: [3] backend coalescing vs buffer churn\n");
        if (getenv("RDNA4_STRESS_SKIP_BACKEND_RACES")) {
            printf("stress_concurrency: [3] SKIPPED (RDNA4_STRESS_SKIP_BACKEND_RACES set)\n");
        } else {
            phase_backend_races(ctx, 3000 * scale);
        }

        printf("stress_concurrency: [5] unretained CB destroy-while-inflight\n");
        phase_unretained_inflight(dev, q, 300 * scale);

        printf("stress_concurrency: flushing + tearing down first device\n");
        rdna4_vk_flush_pending(ctx);
    }

    printf("stress_concurrency: [4] device teardown churn (timer UAF hunt)\n");
    phase_teardown_churn(cacheDir, 15 * scale);

    [[NSFileManager defaultManager] removeItemAtPath:cacheDir error:nil];
    printf("stress_concurrency: DONE — %d findings\n", g_findings);
    return g_findings ? 1 : 0;
}
