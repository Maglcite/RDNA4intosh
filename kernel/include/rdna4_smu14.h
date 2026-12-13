/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Public SMU 14.0.2 / 14.0.3 extensions for RDNA4Core:
 *   - Clean-room lock-free sliding-window kernel auto busy-boost
 *     (default ON, overridable via boot-arg rdna4_autoboost=0|1).
 *   - Device-lost-safe zero-mailbox BAR5 THM MMIO fast telemetry
 *     (THM_TCON_CUR_TMP / CG_TACH_STATUS).
 */

#ifndef RDNA4_SMU14_H
#define RDNA4_SMU14_H

#include <stdbool.h>
#include <stdint.h>

struct rdna4_device;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Sliding-window busy-boost parameters:
 *   - 100 ms observation window
 *   - 12 ms busy threshold (12% duty) to arm peak DPM soft-min floors
 *   - 2,000 ms hold duration after the last busy arm before releasing to idle
 *   - 50 ms cap per single job sample so one long stall cannot spike a window
 */
#define RDNA4_SMU14_AUTOBOOST_WINDOW_NS      100000000ULL
#define RDNA4_SMU14_AUTOBOOST_THRESHOLD_NS    12000000ULL
#define RDNA4_SMU14_AUTOBOOST_HOLD_NS       2000000000ULL
#define RDNA4_SMU14_AUTOBOOST_SAMPLE_CAP_NS   50000000ULL

struct rdna4_smu14_boost_window {
    uint64_t window_start_ns;
    uint64_t busy_ns;
    uint64_t boost_until_ns;
    bool     boosted;
};

/*
 * Pure sliding-window state transitions (unit-testable on both host & kernel).
 * rdna4_smu14_boost_window_note() returns true iff boost should be armed at now_ns.
 * rdna4_smu14_boost_window_expired() returns true iff an armed boost just expired.
 */
bool rdna4_smu14_boost_window_note(struct rdna4_smu14_boost_window *w,
                                   uint64_t now_ns,
                                   uint64_t job_busy_ns);
bool rdna4_smu14_boost_window_expired(struct rdna4_smu14_boost_window *w,
                                      uint64_t now_ns);

/*
 * Notify SMU 14.0.2 kernel auto busy-boost of completed GPU work duration.
 * Lock-free on the hot path (never blocks rdna4_sched.cpp); asynchronous kernel
 * thread_call raises GFXCLK/UCLK/FCLK/SOCCLK soft-mins when armed and drops
 * back to 0 (12 W idle) after 2 s idle. Never downgrades explicit profile=2.
 */
void rdna4_smu14_note_gpu_busy(struct rdna4_device *dev, uint64_t busy_ns);

/*
 * Returns true when kernel auto busy-boost is active on this device
 * (boot-arg rdna4_autoboost=1 default).
 */
bool rdna4_smu14_autoboost_enabled(const struct rdna4_device *dev);

/*
 * Fast zero-mailbox BAR5 THM MMIO read (THM_TCON_CUR_TMP + CG_TACH_STATUS).
 * Safe against TB3 hot-unplug (checks device_lost + 0xFFFFFFFF + PCI alive)
 * and host simulator (falls back to last_telemetry).
 * Either out_temp_c or out_fan_rpm may be NULL (at least one must be non-NULL).
 * Returns RDNA4_OK on success, or negative RDNA4_ERR_* on error/device_lost.
 */
int rdna4_smu14_read_thm_fast(struct rdna4_device *dev,
                              int32_t *out_temp_c,
                              uint32_t *out_fan_rpm);

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_SMU14_H */
