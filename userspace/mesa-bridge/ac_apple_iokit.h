/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Mesa RADV / ac_drm_* macOS bridge header for RDNA4Core (Navi 44 / GFX1200).
 */

#ifndef RDNA4_AC_APPLE_IOKIT_H
#define RDNA4_AC_APPLE_IOKIT_H

#include "ac_linux_drm.h"
#include "util/u_sync_provider.h"
#include "rdna4_bridge.h"

#include <stdbool.h>

/* Returns true when the loaded RDNA4Core kernel advertises RDNA4_CAP_BO_IMPORT_HOST
 * (true page-pinned zero-copy VK_EXT_external_memory_host). */
bool ac_drm_apple_has_userptr(ac_drm_device *dev);

#endif /* RDNA4_AC_APPLE_IOKIT_H */
