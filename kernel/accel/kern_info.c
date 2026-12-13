/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * XNU KEXT module descriptor for RDNA4Accel.kext.
 */

#include <mach/mach_types.h>
#include <libkern/libkern.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);
extern kern_return_t rdna4_accel_module_start(kmod_info_t *ki, void *data);
extern kern_return_t rdna4_accel_module_stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(org.rdna4intosh.RDNA4Accel, "1.0.7", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = rdna4_accel_module_start;
__private_extern__ kmod_stop_func_t *_antimain = rdna4_accel_module_stop;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
