/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * repro_coalesce_destroy_uaf.c — minimal reproduction for the heap-use-after-free
 * in the plain-CB coalescing flush path (LANE B1 finding #1).
 *
 * Race:
 *   T-flush: rdna4_vk_buffer_destroy(any) / rdna4_vk_flush_pending
 *            -> flush_coalesced_locked (rdna4_vk_backend.cpp:6370)
 *               coalesce_count.store(0)            :6379   <- gate appears closed
 *               submit_batch_locked -> record_vk_batch
 *                                       ...encoding, derefs pkt.p0 buffers...
 *   T-owner: submit_async(batch{RDNA4_CMD_BLIT_SYNC_RESOURCE p0=B})
 *            rdna4_vk_buffer_destroy(B)
 *            -> gate check coalesce_count > 0     :3011   <- reads 0, SKIPS flush
 *            -> delete buf                        :3035
 *   T-flush:  ...still encoding... deref B->has_vram_twin -> UAF READ
 *
 * Build: see tests/metal/stress/build_san.sh (stress link recipe).
 * Run  : RDNA4_SIM=1 + SIM env, under ASan. A crash = bug reproduced.
 *
 * The 2048-packet batches keep record_vk_batch busy so the window between
 * coalesce_count.store(0) and the BLIT_SYNC_RESOURCE deref is wide.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rdna4_vk_backend.h"

#define NUM_PACKETS 2048u

struct thread_arg {
    rdna4_vk_ctx_t *ctx;
    atomic_bool *stop;
};

static void *owner_thread(void *p) {
    struct thread_arg *a = (struct thread_arg *)p;
    /* Packet arena: big coalesceable batch; the resource-referencing packet is
     * placed LAST so record_vk_batch reaches it late (wide race window). */
    rdna4_cmd_packet_t *pkts = (rdna4_cmd_packet_t *)calloc(NUM_PACKETS, sizeof(*pkts));
    if (!pkts) return NULL;
    for (uint32_t i = 0; i < NUM_PACKETS - 1; i++)
        pkts[i].opcode = RDNA4_CMD_NOP;
    pkts[NUM_PACKETS - 1].opcode = RDNA4_CMD_BLIT_SYNC_RESOURCE;
    pkts[NUM_PACKETS - 1].u0 = 0; /* buffer sync variant */

    while (!atomic_load(a->stop)) {
        rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(a->ctx, 4096,
                                                     RDNA4_STORAGE_SHARED, NULL);
        if (!b) continue;
        pkts[NUM_PACKETS - 1].p0 = (uintptr_t)b;

        rdna4_submit_batch_t batch;
        memset(&batch, 0, sizeof(batch));
        batch.packets = pkts;
        batch.packet_count = NUM_PACKETS;
        (void)rdna4_vk_submit_async(a->ctx, &batch);

        /* Destroy WITHOUT waiting: the destroy's flush-first guard must make
         * this safe, but its coalesce_count gate races the in-flight flush. */
        rdna4_vk_buffer_destroy(a->ctx, b);
    }
    free(pkts);
    return NULL;
}

static void *flusher_thread(void *p) {
    struct thread_arg *a = (struct thread_arg *)p;
    while (!atomic_load(a->stop)) {
        rdna4_vk_flush_pending(a->ctx);
    }
    return NULL;
}

static void *churn_thread(void *p) {
    struct thread_arg *a = (struct thread_arg *)p;
    while (!atomic_load(a->stop)) {
        rdna4_vk_buffer_t *b = rdna4_vk_buffer_create(a->ctx, 4096,
                                                     RDNA4_STORAGE_SHARED, NULL);
        if (b) rdna4_vk_buffer_destroy(a->ctx, b); /* destroy triggers flushes */
    }
    return NULL;
}

int main(int argc, char **argv) {
    int seconds = (argc > 1) ? atoi(argv[1]) : 5;
    printf("repro_coalesce_destroy_uaf: running %ds (ASan crash = reproduced)\n",
           seconds);
    fflush(stdout);

    rdna4_vk_ctx_t *ctx = rdna4_vk_create(NULL);
    if (!ctx) {
        fprintf(stderr, "rdna4_vk_create failed\n");
        return 2;
    }

    atomic_bool stop = false;
    struct thread_arg arg = {ctx, &stop};
    pthread_t t_owner, t_flush, t_churn[2];
    pthread_create(&t_owner, NULL, owner_thread, &arg);
    pthread_create(&t_flush, NULL, flusher_thread, &arg);
    for (int i = 0; i < 2; i++)
        pthread_create(&t_churn[i], NULL, churn_thread, &arg);

    struct timespec ts = {(time_t)seconds, 0};
    nanosleep(&ts, NULL);
    atomic_store(&stop, true);

    pthread_join(t_owner, NULL);
    pthread_join(t_flush, NULL);
    for (int i = 0; i < 2; i++)
        pthread_join(t_churn[i], NULL);

    rdna4_vk_flush_pending(ctx);
    rdna4_vk_destroy(ctx);
    printf("repro_coalesce_destroy_uaf: finished WITHOUT crash (race not hit "
           "this run — increase seconds)\n");
    return 0;
}
