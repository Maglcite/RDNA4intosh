/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Dual-transport userspace bridge to RDNA4Core (AMD Radeon RX 9060 XT / Navi 44):
 *   - Live Hardware Mode (default): IOKit IOServiceMatching("RDNA4Core") ->
 *     IOServiceOpen -> IOConnectCallStructMethod / IOConnectMapMemory64.
 *   - Virtual Navi 44 Silicon Simulation Mode (RDNA4_SIM=1): dlopen
 *     librdna4_sim.dylib and dispatch every UAPI call through the actual
 *     RDNA4Core kernel driver + register-level Virtual Navi 44 Simulator.
 *
 * Also provides a thread-safe userspace BO slab recycler for small command /
 * staging buffers and display scanout/page-flip helpers for Mesa WSI.
 */

#ifndef RDNA4_BRIDGE_H
#define RDNA4_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rdna4_uapi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Forward declaration of simulator stats (ABI-identical to tests/sim_navi44/sim_navi44.h) */
struct rdna4_bridge_sim_stats {
    /* VRAM / Bus */
    uint64_t vram_chunks_allocated;
    uint64_t vram_bytes_allocated;
    uint64_t mmio_reads;
    uint64_t mmio_writes;
    uint64_t doorbell_writes;
    uint64_t hdp_flushes;

    /* PSP 14.0.2 */
    uint32_t psp_cmds_processed;
    uint32_t psp_fw_loaded_count;
    uint32_t psp_fw_loaded_mask;
    uint32_t psp_tmr_setup_count;

    /* SMU 14.0.2 */
    uint32_t smu_msgs_processed;
    uint32_t smu_gfxclk_mhz;
    uint32_t smu_uclk_mhz;
    uint32_t smu_metrics_transfers;

    /* GMC 12.0 / 4-Level GPUVM */
    uint64_t vm_translations;
    uint64_t vm_huge_64k_translations;
    uint64_t vm_huge_2m_translations;
    uint64_t vm_dcc_translations;
    uint64_t vm_tlb_flushes;
    uint64_t vm_faults;
    uint64_t last_vm_fault_addr;
    uint32_t last_vm_fault_status;

    /* IH 7.0.0 */
    uint64_t ih_ivs_injected;
    uint64_t ih_gfx_eop_ivs;
    uint64_t ih_sdma_trap_ivs;
    uint64_t ih_vm_fault_ivs;
    uint64_t ih_dcn_vblank_ivs;

    /* MES 12.0 */
    uint32_t mes_cmds_processed;
    uint32_t mes_queues_added;
    uint32_t mes_queues_removed;
    uint32_t mes_resets;
    uint32_t mes_zero_dword_rejections;

    /* GFX 12.0.0 / Compute PM4 */
    uint64_t pm4_packets_parsed;
    uint64_t pm4_ibs_executed;
    uint64_t pm4_draws;
    uint64_t pm4_dispatches;
    uint64_t pm4_shader_fetches_verified;
    uint64_t pm4_fences_written;
    uint64_t pm4_errors;

    /* SDMA 7.0.0 */
    uint64_t sdma_packets_executed;
    uint64_t sdma_copies;
    uint64_t sdma_copy_bytes;
    uint64_t sdma_const_fills;
    uint64_t sdma_const_fill_bytes;
    uint64_t sdma_fences_written;
    uint64_t sdma_traps;

    /* DCN 4.0.1 */
    uint32_t dcn_aux_transactions;
    uint32_t dcn_modesets;
    uint32_t dcn_flips;
    uint32_t dcn_vblanks;
    uint64_t dcn_active_scanout_addr;
};

struct rdna4_bridge_session;
typedef struct rdna4_bridge_session rdna4_bridge_session_t;

/* Userspace BO slab entry returned by the slab recycler */
struct rdna4_slab_bo {
    uint32_t handle;
    uint32_t domain;
    uint32_t flags;
    uint64_t allocated_size;
    uint64_t mmap_token;
    void    *cpu_ptr;
    uint64_t cpu_map_size;
};

/* Open / close a dual-transport RDNA4Core client session. */
int rdna4_bridge_open(rdna4_bridge_session_t **out_session);
void rdna4_bridge_close(rdna4_bridge_session_t *session);

bool rdna4_bridge_is_simulated(const rdna4_bridge_session_t *session);

/* Dispatch any enum rdna4_uc_selector UAPI call. Returns 0 or negative errno. */
int rdna4_bridge_call(rdna4_bridge_session_t *session,
                      uint32_t selector,
                      const void *in_buf, size_t in_size,
                      void *out_buf, size_t *out_size);

/* Map / unmap BO memory by mmap_token. Returns 0 or negative errno. */
int rdna4_bridge_mmap(rdna4_bridge_session_t *session,
                      uint64_t mmap_token,
                      void **out_cpu_ptr,
                      uint64_t *out_size);
int rdna4_bridge_munmap(rdna4_bridge_session_t *session,
                        uint64_t mmap_token,
                        void *cpu_ptr,
                        uint64_t size);

/* Lookup an active scanout BO by CPU pointer (zero-copy WSI userptr aliasing). */
bool rdna4_bridge_lookup_scanout_bo(rdna4_bridge_session_t *session,
                                    const void *cpu_ptr,
                                    uint64_t size,
                                    uint32_t *out_handle,
                                    uint64_t *out_size,
                                    uint64_t *out_mmap_token);

/* Cached / live hardware info query. */
int rdna4_bridge_get_hw_info(rdna4_bridge_session_t *session,
                             struct rdna4_uapi_hw_info *out_info);

/* Query Virtual Navi 44 Simulator hardware counters (returns -ENOTSUP on real HW). */
int rdna4_bridge_get_sim_stats(rdna4_bridge_session_t *session,
                               struct rdna4_bridge_sim_stats *out_stats);

/* Query kernel driver debug stats (works in both HW and SIM modes). */
int rdna4_bridge_get_debug_stats(rdna4_bridge_session_t *session,
                                 struct rdna4_uapi_debug_stats *out_stats);

/*
 * Userspace BO slab recycler for small mappable GTT staging/command buffers
 * (up to 256 KiB). Eliminates repeated kernel BO alloc/free syscalls on hot frames.
 */
bool rdna4_bridge_slab_try_acquire(rdna4_bridge_session_t *session,
                                   uint64_t min_size,
                                   uint32_t desired_flags,
                                   struct rdna4_slab_bo *out_bo);
bool rdna4_bridge_slab_try_release(rdna4_bridge_session_t *session,
                                   const struct rdna4_slab_bo *bo);
void rdna4_bridge_slab_flush(rdna4_bridge_session_t *session);
void rdna4_bridge_slab_stats(rdna4_bridge_session_t *session,
                             uint64_t *out_hits,
                             uint64_t *out_misses,
                             uint32_t *out_cached);

/* Exported symbols visible from libvulkan_radeon.dylib for WSI & test suites */
__attribute__((visibility("default")))
int rdna4_bridge_get_active_sim_stats(struct rdna4_bridge_sim_stats *out_stats);

__attribute__((visibility("default")))
int rdna4_bridge_get_active_debug_stats(struct rdna4_uapi_debug_stats *out_stats);

__attribute__((visibility("default")))
int rdna4_bridge_scanout_info(uint32_t *width, uint32_t *height,
                              uint32_t *pitch_bytes, uint32_t *surfaces);

__attribute__((visibility("default")))
int rdna4_bridge_scanout(uint32_t surface, uint32_t *width, uint32_t *height,
                         uint32_t *pitch_bytes, void **cpu, size_t *len);

__attribute__((visibility("default")))
int rdna4_bridge_present(uint32_t surface, int wait);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_BRIDGE_H */
