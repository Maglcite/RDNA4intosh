/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * C ABI UAPI Bridge for running Mesa RADV + ACO (via RDNA4_SIM=1) and host
 * E2E tests directly against the real RDNA4Core kernel driver backed by the
 * Virtual Navi 44 Silicon Simulator.
 */

#ifndef RDNA4_SIM_UAPI_BRIDGE_H
#define RDNA4_SIM_UAPI_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#include "rdna4_uapi.h"
#include "sim_navi44.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rdna4_sim_client_handle *rdna4_sim_handle_t;

/*
 * Open a UAPI client session against the Virtual Navi 44 Silicon Simulator +
 * real RDNA4Core kernel driver. The first call boots struct rdna4_device via
 * rdna4_device_cold_boot() and stages real firmware from fw_dir (if NULL,
 * checks RDNA4_FW_DIR environment variable, defaulting to "firmware/navi44").
 * Returns NULL on failure.
 */
rdna4_sim_handle_t rdna4_sim_open(const char *fw_dir);

/* Close a UAPI client session; tears down simulated GPU when last client closes. */
void rdna4_sim_close(rdna4_sim_handle_t handle);

/* Route any enum rdna4_uc_selector UAPI call into kernel rdna4_client_dispatch(). */
int rdna4_sim_call(rdna4_sim_handle_t handle,
                   uint32_t selector,
                   const void *in_buf, size_t in_size,
                   void *out_buf, size_t *out_size);

/* Map/unmap a BO into host userland address space via mmap_token. */
int rdna4_sim_mmap(rdna4_sim_handle_t handle,
                   uint64_t mmap_token,
                   void **out_cpu_ptr,
                   uint64_t *out_size);

int rdna4_sim_munmap(rdna4_sim_handle_t handle,
                     void *cpu_ptr,
                     uint64_t size);

/* Read hardware-level Virtual Navi 44 validation counters. */
int rdna4_sim_get_stats(rdna4_sim_handle_t handle,
                        struct rdna4_sim_stats *out_stats);

/* Query live DCN 4.0.1 display mode dimensions from simulated rdna4_device. */
int rdna4_sim_get_display_mode(rdna4_sim_handle_t handle,
                               uint32_t *out_width,
                               uint32_t *out_height,
                               uint32_t *out_stride);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* RDNA4_SIM_UAPI_BRIDGE_H */
