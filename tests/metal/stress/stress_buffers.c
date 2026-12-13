/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * stress_buffers.c — LANE B1 memory-safety / race stress for the
 * rdna4_vk_backend buffer lifecycle:
 *   1. rdna4_vk_buffer_mark_dirty / rdna4_vk_note_did_modify_range edge cases
 *      (zero length, offset==size, offset+length wrap, UINT64_MAX ranges)
 *      with public-struct invariant checks (dirty_start <= dirty_end <= size).
 *   2. create/destroy churn across storage modes and the 256 KiB slab-recycler
 *      threshold, single- and multi-threaded.
 *   3. Concurrent churn vs async submit (coalescing path) + flush/wait hammering.
 *
 * Run under ASan+UBSan with RDNA4_SIM=1. Findings print with "FINDING:" prefix.
 */

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rdna4_vk_backend.h"

static int g_findings = 0;
static pthread_mutex_t g_findings_mu = PTHREAD_MUTEX_INITIALIZER;

static void finding(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
#include <stdarg.h>
static void finding(const char *fmt, ...) {
    va_list ap;
    pthread_mutex_lock(&g_findings_mu);
    va_start(ap, fmt);
    fprintf(stderr, "FINDING: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    g_findings++;
    pthread_mutex_unlock(&g_findings_mu);
}

static void expect(bool cond, const char *what) {
    if (!cond)
        finding("expectation failed: %s", what);
}

/* =========================================================================
 * 1. mark_dirty / didModifyRange edge cases
 * ========================================================================= */

static void check_dirty_invariants(const rdna4_vk_buffer_t *b, const char *tag) {
    if (!b) return;
    if (b->dirty_start > b->dirty_end)
        finding("[%s] dirty_start(%" PRIu64 ") > dirty_end(%" PRIu64 ")",
                tag, b->dirty_start, b->dirty_end);
    if (b->dirty_end > b->size)
        finding("[%s] dirty_end(%" PRIu64 ") > size(%zu) — over-read risk in "
                "staging sync", tag, b->dirty_end, b->size);
    if (b->needs_staging_sync && b->dirty_end == 0 && b->dirty_start == 0 &&
        b->size > 0) {
        /* dirty [0,0) is a zero-length range: flagging sync with an empty
         * range is at minimum a perf bug; crash-free but reported */
        finding("[%s] needs_staging_sync set with empty dirty range", tag);
    }
}

static void expect_dirty(const rdna4_vk_buffer_t *b, uint64_t ds, uint64_t de,
                         bool sync, const char *tag) {
    check_dirty_invariants(b, tag);
    if (!b) return;
    if (b->needs_staging_sync != sync || b->dirty_start != ds || b->dirty_end != de) {
        finding("[%s] dirty state mismatch: got sync=%d [%" PRIu64 ",%" PRIu64
                ") expected sync=%d [%" PRIu64 ",%" PRIu64 ")",
                tag, (int)b->needs_staging_sync, b->dirty_start, b->dirty_end,
                (int)sync, ds, de);
    }
}

typedef void (*dirty_fn)(rdna4_vk_ctx_t *, rdna4_vk_buffer_t *, uint64_t, uint64_t);

static void mark_dirty_adapter(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *b,
                              uint64_t off, uint64_t len) {
    (void)ctx;
    rdna4_vk_buffer_mark_dirty(b, off, len);
}

static void did_modify_adapter(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *b,
                              uint64_t off, uint64_t len) {
    rdna4_vk_note_did_modify_range(ctx, b, off, len);
}

static void run_dirty_cases(rdna4_vk_ctx_t *ctx, dirty_fn fn, const char *who) {
    const size_t kSize = 4096;
    char tag[96];
    uint8_t *init = (uint8_t *)calloc(1, kSize);

    struct Case {
        const char *name;
        uint64_t off, len;
        bool exp_sync;
        uint64_t exp_ds, exp_de;
    };
    static const struct Case cases[] = {
        {"zero-len@0",        0,          0,                    false, 0, 0},
        {"zero-len@mid",      2048,       0,                    false, 0, 0},
        {"zero-len@end",      4096,       0,                    false, 0, 0},
        {"off==size",         4096,       1,                    false, 0, 0},
        {"off==size,maxlen",  4096,       UINT64_MAX,           false, 0, 0},
        {"off>size",          5000,       16,                   false, 0, 0},
        {"off=huge",          UINT64_MAX, 8,                    false, 0, 0},
        {"off=max,maxlen",    UINT64_MAX, UINT64_MAX,           false, 0, 0},
        {"full@0,maxlen",     0,          UINT64_MAX,           true,  0, 4096},
        {"tail,maxlen",       4095,       UINT64_MAX,           true,  4095, 4096},
        {"mid,maxlen",        2048,       UINT64_MAX,           true,  2048, 4096},
        {"wrap:off+maxlen",   100,        UINT64_MAX,           true,  100, 4096},
        {"plain[64,128)",     64,         64,                   true,  64, 128},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(ctx, kSize,
                                                      RDNA4_STORAGE_SHARED, init);
        if (!b) { finding("[%s] buffer_create failed", who); continue; }
        snprintf(tag, sizeof(tag), "%s/%s", who, cases[i].name);
        fn(ctx, b, cases[i].off, cases[i].len);
        expect_dirty(b, cases[i].exp_ds, cases[i].exp_de, cases[i].exp_sync, tag);
        rdna4_vk_buffer_destroy(ctx, b);
    }

    /* Union/merge behavior on one buffer */
    {
        rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(ctx, kSize,
                                                      RDNA4_STORAGE_MANAGED, init);
        if (!b) { finding("[%s] buffer_create(merge) failed", who); }
        else {
            snprintf(tag, sizeof(tag), "%s/merge", who);
            fn(ctx, b, 100, 50);            /* [100,150)  */
            expect_dirty(b, 100, 150, true, tag);
            fn(ctx, b, 200, 50);            /* -> [100,250) */
            expect_dirty(b, 100, 250, true, tag);
            fn(ctx, b, 10, 20);             /* -> [10,250)  */
            expect_dirty(b, 10, 250, true, tag);
            fn(ctx, b, 4000, 100);          /* clamped -> [10,4096) */
            expect_dirty(b, 10, 4096, true, tag);
            rdna4_vk_buffer_destroy(ctx, b);
        }
    }

    /* Edge sizes: 1-byte buffer, zero-size create must fail */
    {
        rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(ctx, 1,
                                                      RDNA4_STORAGE_SHARED, init);
        if (!b) finding("[%s] 1-byte buffer_create failed", who);
        else {
            snprintf(tag, sizeof(tag), "%s/1-byte", who);
            fn(ctx, b, 0, UINT64_MAX);
            expect_dirty(b, 0, 1, true, tag);
            fn(ctx, b, 1, UINT64_MAX); /* offset==size: no-op */
            expect_dirty(b, 0, 1, true, tag);
            rdna4_vk_buffer_destroy(ctx, b);
        }
        rdna4_vk_buffer_t *z = rdna4_vk_buffer_create(ctx, 0,
                                                      RDNA4_STORAGE_SHARED, init);
        if (z) {
            finding("[%s] buffer_create(size=0) returned non-NULL", who);
            rdna4_vk_buffer_destroy(ctx, z);
        }
    }

    free(init);
}

/* =========================================================================
 * 2. create/destroy churn (slab threshold + storage modes)
 * ========================================================================= */

static uint64_t g_rng;
static uint64_t rnd64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static size_t churn_size(void) {
    static const size_t fixed[] = {1, 8, 64, 4096, 65536, 262144 /* slab cap */,
                                   262145, 300000, 1048576};
    if (rnd64() & 1)
        return fixed[rnd64() % (sizeof(fixed) / sizeof(fixed[0]))];
    return 1 + (size_t)(rnd64() % (300u * 1024u));
}

static void churn_once(rdna4_vk_ctx_t *ctx, uint64_t *rng_seed) {
    g_rng = *rng_seed;
    size_t size = churn_size();
    uint32_t mode = (uint32_t)(rnd64() % 4);
    bool with_data = (rnd64() & 1) != 0;
    uint8_t *data = NULL;
    if (with_data) {
        data = (uint8_t *)malloc(size);
        if (data) memset(data, (int)(rnd64() & 0xFF), size);
    }
    rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(ctx, size, mode, data);
    if (b) {
        if (b->size != size)
            finding("churn: created size %zu but buf->size %zu", size, b->size);
        /* dirty-range edge pokes */
        rdna4_vk_buffer_mark_dirty(b, 0, 0);
        rdna4_vk_buffer_mark_dirty(b, size, 1);
        rdna4_vk_buffer_mark_dirty(b, size / 2, UINT64_MAX);
        check_dirty_invariants(b, "churn");
        if (mode == RDNA4_STORAGE_SHARED && data && b->mapped_ptr) {
            /* shared: initial data must be visible on CPU mapping */
            if (memcmp(b->mapped_ptr, data, size > 256 ? 256 : size) != 0)
                finding("churn: shared initial data mismatch (size=%zu)", size);
        }
        rdna4_vk_buffer_destroy(ctx, b);
    }
    free(data);
    *rng_seed = g_rng;
}

struct churn_arg {
    rdna4_vk_ctx_t *ctx;
    int iters;
    uint64_t seed;
    atomic_int *stop;
};

static void *churn_thread(void *p) {
    struct churn_arg *a = (struct churn_arg *)p;
    uint64_t seed = a->seed;
    for (int i = 0; i < a->iters && !atomic_load(a->stop); i++)
        churn_once(a->ctx, &seed);
    return NULL;
}

/* =========================================================================
 * 3. Concurrent churn vs async submit (coalescing + flush races)
 * ========================================================================= */

struct submit_arg {
    rdna4_vk_ctx_t *ctx;
    int iters;
    atomic_int *stop;
    atomic_ulong *last_ticket;
};

static void *submit_thread(void *p) {
    struct submit_arg *a = (struct submit_arg *)p;
    rdna4_cmd_packet_t pkts[4];
    memset(pkts, 0, sizeof(pkts));
    /* Benign coalesceable packets (no event ops, no resource pointers) */
    pkts[0].opcode = RDNA4_CMD_NOP;
    pkts[1].opcode = RDNA4_CMD_SET_VIEWPORT;
    pkts[2].opcode = RDNA4_CMD_SET_SCISSOR;
    pkts[3].opcode = RDNA4_CMD_NOP;

    for (int i = 0; i < a->iters && !atomic_load(a->stop); i++) {
        rdna4_submit_batch_t batch;
        memset(&batch, 0, sizeof(batch));
        batch.packets = pkts;
        batch.packet_count = 2 + (uint32_t)(rnd64() % 3);
        uint64_t t = rdna4_vk_submit_async(a->ctx, &batch);
        if (t == 0) { finding("submit_async returned ticket 0"); continue; }
        atomic_store(a->last_ticket, t);
        if ((i & 0x3F) == 0) {
            rdna4_vk_flush_pending(a->ctx);
            (void)rdna4_vk_wait_ticket(a->ctx, t, 2ULL * 1000 * 1000 * 1000);
        }
        if ((i & 0x7) == 0) {
            (void)rdna4_vk_is_ticket_complete(a->ctx, t);
            (void)rdna4_vk_get_ticket_status(a->ctx, t);
        }
    }
    return NULL;
}

struct ref_arg {
    rdna4_vk_ctx_t *ctx;
    int iters;
    atomic_int *stop;
    bool wait_before_destroy;
};

/* Submits batches that reference a buffer via BLIT_SYNC_RESOURCE, then
 * destroys it. With wait_before_destroy=false this probes rdna4_vk_buffer_destroy
 * vs in-flight submits (the destroy flushes coalesced CBs first, so any UAF
 * here is a backend lifetime bug, not caller misuse of the coalesce window). */
static void *ref_destroy_thread(void *p) {
    struct ref_arg *a = (struct ref_arg *)p;
    for (int i = 0; i < a->iters && !atomic_load(a->stop); i++) {
        rdna4_vk_buffer_t *b =
            rdna4_vk_buffer_create(a->ctx, 4096, RDNA4_STORAGE_SHARED, NULL);
        if (!b) continue;
        rdna4_cmd_packet_t pkts[2];
        memset(pkts, 0, sizeof(pkts));
        pkts[0].opcode = RDNA4_CMD_BLIT_SYNC_RESOURCE;
        pkts[0].u0 = 0; /* buffer sync */
        pkts[0].p0 = (uintptr_t)b;
        pkts[1].opcode = RDNA4_CMD_NOP;
        rdna4_submit_batch_t batch;
        memset(&batch, 0, sizeof(batch));
        batch.packets = pkts;
        batch.packet_count = 2;
        uint64_t t = rdna4_vk_submit_async(a->ctx, &batch);
        if (a->wait_before_destroy && t != 0)
            (void)rdna4_vk_wait_ticket(a->ctx, t, 2ULL * 1000 * 1000 * 1000);
        rdna4_vk_buffer_destroy(a->ctx, b);
    }
    return NULL;
}

static void test_concurrent(rdna4_vk_ctx_t *ctx, bool wait_before_destroy) {
    enum { kChurn = 4, kSubmit = 2, kRef = 2 };
    pthread_t th[kChurn + kSubmit + kRef];
    struct churn_arg cargs[kChurn];
    struct submit_arg sargs[kSubmit];
    struct ref_arg rargs[kRef];
    atomic_int stop = 0;
    atomic_ulong last_ticket = 0;

    for (int i = 0; i < kChurn; i++) {
        cargs[i] = (struct churn_arg){ctx, 250, 0xC0FFEEULL + (uint64_t)i, &stop};
        pthread_create(&th[i], NULL, churn_thread, &cargs[i]);
    }
    for (int i = 0; i < kSubmit; i++) {
        sargs[i] = (struct submit_arg){ctx, 2000, &stop, &last_ticket};
        pthread_create(&th[kChurn + i], NULL, submit_thread, &sargs[i]);
    }
    for (int i = 0; i < kRef; i++) {
        rargs[i] = (struct ref_arg){ctx, 250, &stop, wait_before_destroy};
        pthread_create(&th[kChurn + kSubmit + i], NULL, ref_destroy_thread, &rargs[i]);
    }
    for (int i = 0; i < kChurn + kSubmit + kRef; i++)
        pthread_join(th[i], NULL);

    rdna4_vk_flush_pending(ctx);
    unsigned long lt = atomic_load(&last_ticket);
    if (lt)
        (void)rdna4_vk_wait_ticket(ctx, (uint64_t)lt, 5ULL * 1000 * 1000 * 1000);
}

/* =========================================================================
 * nocopy edges
 * ========================================================================= */

static void test_nocopy_edges(rdna4_vk_ctx_t *ctx) {
    /* aligned host buffer: 4096-aligned, 4096-multiple size */
    void *aligned = NULL;
    if (posix_memalign(&aligned, 4096, 4096 * 4) == 0 && aligned) {
        memset(aligned, 0x5A, 4096 * 4);
        rdna4_vk_buffer_t *b =
            rdna4_vk_buffer_create_nocopy(ctx, aligned, 4096 * 4, RDNA4_STORAGE_SHARED);
        if (b) {
            rdna4_vk_buffer_mark_dirty(b, 0, 4096 * 4);
            check_dirty_invariants(b, "nocopy/aligned");
            rdna4_vk_buffer_destroy(ctx, b);
        }
        free(aligned);
    }
    /* unaligned host pointer: must fall back cleanly */
    uint8_t stackless[64 + 16];
    void *unaligned = stackless + 1; /* deliberately unaligned */
    rdna4_vk_buffer_t *b2 =
        rdna4_vk_buffer_create_nocopy(ctx, unaligned, 64, RDNA4_STORAGE_SHARED);
    if (b2) {
        rdna4_vk_buffer_mark_dirty(b2, 0, UINT64_MAX);
        check_dirty_invariants(b2, "nocopy/unaligned");
        rdna4_vk_buffer_destroy(ctx, b2);
    }
    /* NULL / zero-size must be rejected */
    if (rdna4_vk_buffer_create_nocopy(ctx, NULL, 4096, RDNA4_STORAGE_SHARED))
        finding("nocopy(NULL host_ptr) returned non-NULL");
    if (rdna4_vk_buffer_create_nocopy(ctx, unaligned, 0, RDNA4_STORAGE_SHARED))
        finding("nocopy(size=0) returned non-NULL");
}

/* ========================================================================= */

int main(int argc, char **argv) {
    int iters_scale = (argc > 1) ? atoi(argv[1]) : 1;
    printf("stress_buffers: starting (scale=%d)\n", iters_scale);
    fflush(stdout);

    rdna4_vk_ctx_t *ctx = rdna4_vk_create(NULL);
    if (!ctx) {
        fprintf(stderr, "FINDING: rdna4_vk_create returned NULL: %s\n",
                "no ctx");
        return 2;
    }
    rdna4_vk_device_info_t info;
    memset(&info, 0, sizeof(info));
    rdna4_vk_get_device_info(ctx, &info);
    printf("stress_buffers: vulkan_device_ready=%d device=%s\n",
           (int)info.vulkan_device_ready, info.device_name);

    printf("stress_buffers: [1] mark_dirty edge cases\n");
    run_dirty_cases(ctx, mark_dirty_adapter, "mark_dirty");

    printf("stress_buffers: [2] note_did_modify_range edge cases\n");
    run_dirty_cases(ctx, did_modify_adapter, "did_modify");

    printf("stress_buffers: [3] nocopy edges\n");
    test_nocopy_edges(ctx);

    printf("stress_buffers: [4] single-thread churn\n");
    g_rng = 0x1234ABCDULL;
    uint64_t seed = g_rng;
    for (int i = 0; i < 600 * iters_scale; i++)
        churn_once(ctx, &seed);

    printf("stress_buffers: [5] concurrent churn + submit + flush\n");
    test_concurrent(ctx, true);

    printf("stress_buffers: [6] concurrent churn + submit + destroy-while-inflight\n");
    test_concurrent(ctx, false);

    printf("stress_buffers: final flush + destroy ctx\n");
    rdna4_vk_flush_pending(ctx);
    rdna4_vk_destroy(ctx);

    printf("stress_buffers: DONE — %d findings\n", g_findings);
    return g_findings ? 1 : 0;
}
