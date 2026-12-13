/*
 * SPDX-License-Identifier: MIT
 *
 * Minimal subset of libdrm's xf86drm.h required by RADV and util/os_drm.h on
 * macOS where there is no libdrm or DRM device node.
 */

#ifndef RDNA4_APPLE_XF86DRM_H
#define RDNA4_APPLE_XF86DRM_H

#include <stddef.h>
#include <stdint.h>
#include <sys/ioccom.h>
#include <sys/types.h>

#include "drm-uapi/drm.h"

#define DRM_IOC_VOID  IOC_VOID
#define DRM_IOC_READ  IOC_OUT
#define DRM_IOC_WRITE IOC_IN
#define DRM_IOC(dir, group, nr, size) _IOC(dir, group, nr, size)

#define DRM_NODE_PRIMARY 0
#define DRM_NODE_CONTROL 1
#define DRM_NODE_RENDER  2

typedef struct _drmPciBusInfo {
    uint16_t domain;
    uint8_t  bus;
    uint8_t  dev;
    uint8_t  func;
} drmPciBusInfo;

typedef struct _drmDevice {
    char **nodes;
} drmDevice, *drmDevicePtr;

static inline int
drmGetDeviceFromDevId(dev_t dev_id, uint32_t flags, drmDevicePtr *device)
{
    (void)dev_id; (void)flags; (void)device;
    return -1;
}

static inline void
drmFreeDevice(drmDevicePtr *device)
{
    (void)device;
}

static inline int
drmGetCap(int fd, uint64_t capability, uint64_t *value)
{
    (void)fd; (void)capability; (void)value;
    return -1;
}

static inline char *
drmGetFormatModifierName(uint64_t modifier)
{
    (void)modifier;
    return NULL;
}

#endif /* RDNA4_APPLE_XF86DRM_H */
