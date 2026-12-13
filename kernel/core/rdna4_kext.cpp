/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * RDNA4Core.kext — BootKC-safe XNU IOService driver for AMD Radeon RX 9060 XT
 * 16GB (Navi 44 XT / GFX1200) and Navi 44/48 RDNA 4 GPUs (including Thunderbolt
 * 3 eGPU enclosures).
 *
 * Links ONLY BootKC KPIs (IOPCIFamily, iokit, libkern, mach, bsd, unsupported)
 * so OpenCore can inject RDNA4Core.kext cleanly during early boot.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <libkern/c++/OSBoolean.h>
#include <libkern/c++/OSSymbol.h>
#include <pexpert/pexpert.h>

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOFilterInterruptEventSource.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "rdna4_compat.h"
#include "rdna4_uapi.h"
#include "rdna4_device.h"
#include "rdna4_smu14.h"
#include "hw/nbif_6_3_1_regs.h"

/* Implemented in rdna4_userclient.cpp */
extern IOUserClient *rdna4_create_user_client(IOService *provider,
                                              struct rdna4_device *adev,
                                              task_t owningTask,
                                              bool accelProxy);

/* =========================================================================
 * Supported RDNA 4 PCI Device IDs
 * ========================================================================= */
#define RDNA4_PCI_VENDOR_AMD      0x1002u
#define RDNA4_PCI_DID_NAVI44_XT   0x7590u /* Radeon RX 9060 XT 16GB / 8GB */
#define RDNA4_PCI_DID_NAVI44_XL   0x7591u /* Radeon RX 9060 */
#define RDNA4_PCI_DID_NAVI48_XT   0x7550u /* Radeon RX 9070 XT */
#define RDNA4_PCI_DID_NAVI48_XL   0x7551u /* Radeon RX 9070 */

static bool rdna4_is_supported_pci_id(uint16_t vendor, uint16_t device) {
    if (vendor != RDNA4_PCI_VENDOR_AMD)
        return false;
    switch (device) {
    case RDNA4_PCI_DID_NAVI44_XT:
    case RDNA4_PCI_DID_NAVI44_XL:
    case RDNA4_PCI_DID_NAVI48_XT:
    case RDNA4_PCI_DID_NAVI48_XL:
        return true;
    default:
        return false;
    }
}

static const char *rdna4_marketing_name(uint16_t device, uint64_t vram_bytes) {
    switch (device) {
    case RDNA4_PCI_DID_NAVI44_XT:
        return (vram_bytes >= (12ULL << 30)) ? "AMD Radeon RX 9060 XT 16GB"
                                             : "AMD Radeon RX 9060 XT";
    case RDNA4_PCI_DID_NAVI44_XL:
        return "AMD Radeon RX 9060";
    case RDNA4_PCI_DID_NAVI48_XT:
        return "AMD Radeon RX 9070 XT 16GB";
    case RDNA4_PCI_DID_NAVI48_XL:
        return "AMD Radeon RX 9070 16GB";
    default:
        return "AMD Radeon RDNA 4 GPU";
    }
}

/* =========================================================================
 * RDNA4Core IOService Class Declaration
 * ========================================================================= */
class RDNA4Core : public IOService {
    OSDeclareDefaultStructors(RDNA4Core)

private:
    IOPCIDevice                  *m_pci;
    IOMemoryMap                  *m_bar0_map; /* Bounded kernel VRAM window (WC) */
    IOMemoryMap                  *m_bar2_map; /* Doorbell aperture (UC) */
    IOMemoryMap                  *m_bar5_map; /* MMIO registers (UC) */
    volatile uint8_t             *m_bar0_va;
    volatile uint8_t             *m_bar2_va;
    volatile uint32_t            *m_bar5_va;
    uint64_t                      m_bar0_map_size;
    IOWorkLoop                   *m_workloop;
    IOFilterInterruptEventSource *m_irq_source;
    struct rdna4_device          *m_adev;
    bool                          m_irq_enabled;
    bool                          m_hw_booted;

    /*
     * P0-1: in-flight hardware-access reference count. Every BAR-touching bus
     * trampoline (sBusMmio*, sBusDoorbell*, sBusVram*) and sIrqAction holds one
     * ref for the duration of its access (bump -> recheck device_lost + BAR ->
     * access -> drop). stop() marks the device lost and drains this counter to
     * zero BEFORE releasing the IOMemoryMaps, so no access can still be using a
     * BAR mapping once it is gone.
     */
    uint32_t                      m_hw_refs;

    /* Serializes BAR MMIO platform calls against stop() teardown + BAR unmap */
    IOLock                       *m_call_lock;

    /* RDNA4FB VBLANK callback & hardware cursor state */
    IOLock                       *m_vbl_lock;
    void                        (*m_vbl_cb)(void *);
    void                         *m_vbl_ctx;
    IOLock                       *m_cursor_lock;
    struct rdna4_vram_region      m_cursor_vram;
    bool                          m_cursor_vram_alloc;
    uint32_t                      m_cursor_w;
    uint32_t                      m_cursor_h;
    int32_t                       m_cursor_x;
    int32_t                       m_cursor_y;
    bool                          m_cursor_visible;

    static void     parseBootArgs(struct rdna4_config *cfg);
    static bool     detectThunderboltTunnel(IOPCIDevice *pci);
    bool            setupInterrupts();
    void            teardownInterrupts();
    void            publishRegistryProperties();
    void            notifyVblCallback();

    /* P0-1 HW-access reference protocol (see m_hw_refs) */
    bool            hwRefBegin();
    void            hwRefEnd();
    void            drainHwRefs(const char *why);

    /* struct rdna4_bus_ops static trampolines */
    static uint32_t sBusPciRead32(void *ctx, uint32_t offset);
    static void     sBusPciWrite32(void *ctx, uint32_t offset, uint32_t val);
    static uint32_t sBusMmioRead32(void *ctx, uint32_t dword_offset);
    static void     sBusMmioWrite32(void *ctx, uint32_t dword_offset, uint32_t val);
    static void     sBusDoorbellWrite64(void *ctx, uint32_t qword_index, uint64_t val);
    static void     sBusDoorbellWrite32(void *ctx, uint32_t dword_index, uint32_t val);
    static int      sBusVramRead(void *ctx, uint64_t vram_offset, void *dst, uint64_t len);
    static int      sBusVramWrite(void *ctx, uint64_t vram_offset, const void *src, uint64_t len);
    static void    *sBusVramCpuPtr(void *ctx, uint64_t vram_offset, uint64_t len);

    /* Interrupt callbacks */
    static bool     sIrqFilter(OSObject *owner, IOFilterInterruptEventSource *src);
    static void     sIrqAction(OSObject *owner, IOInterruptEventSource *src, int count);

public:
    bool       init(OSDictionary *dict = nullptr) APPLE_KEXT_OVERRIDE;
    IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    bool       start(IOService *provider) APPLE_KEXT_OVERRIDE;
    bool       willTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    void       stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    void       free() APPLE_KEXT_OVERRIDE;

    IOReturn   newUserClient(task_t owningTask,
                             void *securityID,
                             UInt32 type,
                             OSDictionary *properties,
                             IOUserClient **handler) APPLE_KEXT_OVERRIDE;

    IOReturn   callPlatformFunction(const OSSymbol *functionName,
                                    bool waitForFunction,
                                    void *param1, void *param2,
                                    void *param3, void *param4) APPLE_KEXT_OVERRIDE;
};

OSDefineMetaClassAndStructors(RDNA4Core, IOService)

/* =========================================================================
 * Boot-Arg Configuration
 * ========================================================================= */
void RDNA4Core::parseBootArgs(struct rdna4_config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->enable_hw_init  = true;
    cfg->safe_mode       = false;
    cfg->enable_fb       = true;
    cfg->enable_accel    = true;
    cfg->disable_gfxoff  = false;  /* Allow GFXOFF idle power gating by default */
    cfg->dpm_profile     = 0u;     /* AUTO DPM default (boosts to max on load, low power idle) */
    cfg->hang_timeout_ms = 2000u;
    cfg->force_headless  = false;
    cfg->allow_scanout_export = true; /* Direct scanout export is what the Mesa bridge WSI presents to */

    uint32_t val = 0;
    if (PE_parse_boot_argn("rdna4_enable", &val, sizeof(val)))
        cfg->enable_hw_init = (val != 0);

    if (PE_parse_boot_argn("-rdna4_safe", &val, sizeof(val)))
        cfg->safe_mode = true;

    if (PE_parse_boot_argn("rdna4_fb", &val, sizeof(val)))
        cfg->enable_fb = (val != 0);

    if (PE_parse_boot_argn("rdna4_accel", &val, sizeof(val)))
        cfg->enable_accel = (val != 0);

    if (PE_parse_boot_argn("rdna4_dpm", &val, sizeof(val)) && val <= 2u)
        cfg->dpm_profile = val;

    if (PE_parse_boot_argn("rdna4_gfxoff", &val, sizeof(val)))
        cfg->disable_gfxoff = (val == 0);

    if (PE_parse_boot_argn("rdna4_hang_ms", &val, sizeof(val)) && val >= 100u && val <= 30000u)
        cfg->hang_timeout_ms = val;

    if (PE_parse_boot_argn("rdna4_headless", &val, sizeof(val)))
        cfg->force_headless = (val != 0);

    if (PE_parse_boot_argn("rdna4_scanout_export", &val, sizeof(val)))
        cfg->allow_scanout_export = (val != 0);
}

static bool rdna4_str_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle)
        return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; p++) {
        if (strncmp(p, needle, nlen) == 0)
            return true;
    }
    return false;
}

bool RDNA4Core::detectThunderboltTunnel(IOPCIDevice *pci) {
    if (!pci)
        return false;
    if (pci->getProperty("IOPCITunnelled") == kOSBooleanTrue)
        return true;

    IORegistryEntry *cur = pci->getParentEntry(gIOServicePlane);
    for (int depth = 0; cur && depth < 8; depth++) {
        if (cur->getProperty("IOPCITunnelled") == kOSBooleanTrue ||
            cur->getProperty("Thunderbolt") != nullptr)
            return true;
        const char *name = cur->getName();
        if (name && (rdna4_str_contains(name, "UPSB") ||
                     rdna4_str_contains(name, "DSB") ||
                     rdna4_str_contains(name, "NHI")))
            return true;
        cur = cur->getParentEntry(gIOServicePlane);
    }
    return false;
}

/* =========================================================================
 * P0-1 HW-Access Reference Protocol
 *
 * Writers (bus trampolines, IRQ action) do: bump m_hw_refs -> recheck
 * rdna4_device_is_lost() (and the BAR pointer) -> access -> drop ref. stop()
 * marks the device lost (RELEASE store) and then drains m_hw_refs to zero
 * BEFORE releasing the IOMemoryMaps. The bump-then-recheck pairs with the
 * mark-then-drain: either the accessor observes device_lost and bounces, or
 * stop() observes its ref and waits — there is no interleaving where an access
 * touches a BAR mapping after it has been released.
 * ========================================================================= */
bool RDNA4Core::hwRefBegin() {
    __atomic_fetch_add(&m_hw_refs, 1u, __ATOMIC_SEQ_CST);
    struct rdna4_device *adev = m_adev;
    if (!adev || rdna4_device_is_lost(adev)) {
        __atomic_fetch_sub(&m_hw_refs, 1u, __ATOMIC_SEQ_CST);
        return false;
    }
    return true;
}

void RDNA4Core::hwRefEnd() {
    __atomic_fetch_sub(&m_hw_refs, 1u, __ATOMIC_SEQ_CST);
}

void RDNA4Core::drainHwRefs(const char *why) {
    const uint64_t timeout_ms = (m_adev && m_adev->cfg.hang_timeout_ms)
                                    ? m_adev->cfg.hang_timeout_ms : 2000u;
    const uint64_t deadline = rdna4_time_ns() + (timeout_ms + 250u) * 1000000ULL;
    while (__atomic_load_n(&m_hw_refs, __ATOMIC_SEQ_CST) != 0u) {
        if (rdna4_time_ns() >= deadline) {
            RDNA4_ERR("drainHwRefs(%s): %u straggler HW ref(s) past %llu ms deadline; "
                      "forcing BAR teardown\n",
                      why ? why : "?",
                      __atomic_load_n(&m_hw_refs, __ATOMIC_SEQ_CST),
                      (unsigned long long)(timeout_ms + 250u));
            break;
        }
        rdna4_msleep(10u);
    }
}

/* =========================================================================
 * Bus Operations (PCIe Config / BAR5 MMIO / BAR2 Doorbell / BAR0 VRAM)
 * ========================================================================= */
uint32_t RDNA4Core::sBusPciRead32(void *ctx, uint32_t offset) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->m_pci || !self->m_adev || self->m_adev->device_lost)
        return 0xFFFFFFFFu;
    if (offset >= 0x1000u || (offset & 3u) != 0u)
        return 0xFFFFFFFFu;
    if (offset >= 0x100u)
        return self->m_pci->extendedConfigRead32(static_cast<IOByteCount>(offset));
    return self->m_pci->configRead32(static_cast<UInt8>(offset));
}

void RDNA4Core::sBusPciWrite32(void *ctx, uint32_t offset, uint32_t val) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->m_pci || !self->m_adev || self->m_adev->device_lost)
        return;
    if (offset >= 0x1000u || (offset & 3u) != 0u)
        return;
    if (offset >= 0x100u) {
        self->m_pci->extendedConfigWrite32(static_cast<IOByteCount>(offset), val);
        return;
    }
    self->m_pci->configWrite32(static_cast<UInt8>(offset), val);
}

static bool resolveIndirectIndexData(const struct rdna4_device *adev,
                                     uint32_t *out_idx_dw,
                                     uint32_t *out_data_dw) {
    /* Match upstream nbif_v6_3_1_get_pcie_{index,data}_offset (nbif_v6_3_1.c:372-386):
     * route indirect MMIO >= bar5_size through BIF_BX_PF0_RSMU_{INDEX,DATA} (NBIO seg 1).
     * Before IP Discovery populates NBIO seg 1, fall back to BIF_BX0_PCIE_{INDEX,DATA}
     * (0x000C/0x000D in NBIO seg 0). */
    const uint64_t bar5_dw = adev->bar5_size / 4ULL;
    const uint32_t seg1 = adev->reg_offset[RDNA4_NBIO_HWIP][0][regBIF_BX_PF0_RSMU_INDEX_BASE_IDX];
    if (seg1 != 0u) {
        const uint32_t idx  = seg1 + regBIF_BX_PF0_RSMU_INDEX;
        const uint32_t data = seg1 + regBIF_BX_PF0_RSMU_DATA;
        if ((uint64_t)idx < bar5_dw && (uint64_t)data < bar5_dw) {
            *out_idx_dw  = idx;
            *out_data_dw = data;
            return true;
        }
    }

    const uint32_t seg0 = adev->reg_offset[RDNA4_NBIO_HWIP][0][regBIF_BX0_PCIE_INDEX_BASE_IDX];
    const uint32_t idx  = seg0 + regBIF_BX0_PCIE_INDEX;
    const uint32_t data = seg0 + regBIF_BX0_PCIE_DATA;
    if ((uint64_t)idx < bar5_dw && (uint64_t)data < bar5_dw) {
        *out_idx_dw  = idx;
        *out_data_dw = data;
        return true;
    }
    return false;
}

uint32_t RDNA4Core::sBusMmioRead32(void *ctx, uint32_t dword_offset) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return 0xFFFFFFFFu;
    struct rdna4_device *adev = self->m_adev;
    volatile uint32_t *bar5   = self->m_bar5_va;

    uint32_t val = 0xFFFFFFFFu;
    const uint64_t byte_off = (uint64_t)dword_offset * 4ULL;

    if (!bar5) {
        /* BAR5 gone: bounce */
    } else if (byte_off + 4ULL <= adev->bar5_size) {
        val = bar5[dword_offset];
    } else if (byte_off <= 0xFFFFFFFCULL) {
        /* Indirect MMIO fallback for registers >= BAR5 (512 KiB = 0x20000 dw),
         * matching upstream amdgpu_device_rreg / amdgpu_device_indirect_rreg. */
        uint32_t idx_dw = 0u;
        uint32_t data_dw = 0u;
        if (!resolveIndirectIndexData(adev, &idx_dw, &data_dw)) {
            self->hwRefEnd();
            return 0xFFFFFFFFu;
        }

        rdna4_spinlock_t lock = adev->mmio_indirect_lock;
        if (lock)
            rdna4_spinlock_lock(lock);
        bar5[idx_dw] = static_cast<uint32_t>(byte_off);
        (void)bar5[idx_dw];
        val = bar5[data_dw];
        if (lock)
            rdna4_spinlock_unlock(lock);
    }

    if (RDNA4_UNLIKELY(val == 0xFFFFFFFFu && self->m_pci)) {
        /* Confirm hot-unplug via PCI vendor/device config dword */
        if (self->m_pci->configRead32(kIOPCIConfigVendorID) == 0xFFFFFFFFu) {
            rdna4_device_mark_lost(adev);
            RDNA4_ERR("PCIe link lost (eGPU hot-unplug detected on MMIO dword 0x%x)!\n",
                      dword_offset);
        }
    }
    self->hwRefEnd();
    return val;
}

void RDNA4Core::sBusMmioWrite32(void *ctx, uint32_t dword_offset, uint32_t val) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return;
    struct rdna4_device *adev = self->m_adev;
    volatile uint32_t *bar5   = self->m_bar5_va;

    const uint64_t byte_off = (uint64_t)dword_offset * 4ULL;
    if (!bar5) {
        /* BAR5 gone: bounce */
    } else if (byte_off + 4ULL <= adev->bar5_size) {
        bar5[dword_offset] = val;
        self->hwRefEnd();
        return;
    } else if (byte_off <= 0xFFFFFFFCULL) {
        /* Indirect MMIO fallback for registers >= BAR5 (512 KiB = 0x20000 dw),
         * matching upstream amdgpu_device_wreg / amdgpu_device_indirect_wreg. */
        uint32_t idx_dw = 0u;
        uint32_t data_dw = 0u;
        if (!resolveIndirectIndexData(adev, &idx_dw, &data_dw)) {
            self->hwRefEnd();
            return;
        }

        rdna4_spinlock_t lock = adev->mmio_indirect_lock;
        if (lock)
            rdna4_spinlock_lock(lock);
        bar5[idx_dw] = static_cast<uint32_t>(byte_off);
        (void)bar5[idx_dw];
        bar5[data_dw] = val;
        (void)bar5[data_dw];
        if (lock)
            rdna4_spinlock_unlock(lock);
    }
    self->hwRefEnd();
}

void RDNA4Core::sBusDoorbellWrite64(void *ctx, uint32_t qword_index, uint64_t val) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return;
    struct rdna4_device *adev = self->m_adev;
    volatile uint8_t *bar2    = self->m_bar2_va;

    uint64_t byte_off = (uint64_t)qword_index * 8ULL;
    if (bar2 && byte_off + 8ULL <= adev->bar2_size) {
        volatile uint64_t *slot =
            reinterpret_cast<volatile uint64_t *>(bar2 + byte_off);
        rdna4_wmb();
        *slot = val;
    }
    self->hwRefEnd();
}

void RDNA4Core::sBusDoorbellWrite32(void *ctx, uint32_t dword_index, uint32_t val) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return;
    struct rdna4_device *adev = self->m_adev;
    volatile uint8_t *bar2    = self->m_bar2_va;

    uint64_t byte_off = (uint64_t)dword_index * 4ULL;
    if (bar2 && byte_off + 4ULL <= adev->bar2_size) {
        volatile uint32_t *slot =
            reinterpret_cast<volatile uint32_t *>(bar2 + byte_off);
        rdna4_wmb();
        *slot = val;
    }
    self->hwRefEnd();
}

int RDNA4Core::sBusVramRead(void *ctx, uint64_t vram_offset, void *dst, uint64_t len) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return RDNA4_ERR_NODEV;
    volatile uint8_t *bar0 = self->m_bar0_va;
    int rc = RDNA4_OK;
    if (!bar0 || !dst) {
        rc = RDNA4_ERR_NODEV;
    } else if (vram_offset > self->m_bar0_map_size || len > self->m_bar0_map_size - vram_offset) {
        rc = RDNA4_ERR_INVAL;
    } else {
        const void *src = const_cast<const uint8_t *>(bar0 + vram_offset);
        memcpy(dst, src, (size_t)len);
    }
    self->hwRefEnd();
    return rc;
}

int RDNA4Core::sBusVramWrite(void *ctx, uint64_t vram_offset, const void *src, uint64_t len) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return RDNA4_ERR_NODEV;
    volatile uint8_t *bar0 = self->m_bar0_va;
    int rc = RDNA4_OK;
    if (!bar0 || !src) {
        rc = RDNA4_ERR_NODEV;
    } else if (vram_offset > self->m_bar0_map_size || len > self->m_bar0_map_size - vram_offset) {
        rc = RDNA4_ERR_INVAL;
    } else {
        void *dst = const_cast<uint8_t *>(bar0 + vram_offset);
        memcpy(dst, src, (size_t)len);
        rdna4_wmb();
    }
    self->hwRefEnd();
    return rc;
}

void *RDNA4Core::sBusVramCpuPtr(void *ctx, uint64_t vram_offset, uint64_t len) {
    RDNA4Core *self = static_cast<RDNA4Core *>(ctx);
    if (!self || !self->hwRefBegin())
        return nullptr;
    volatile uint8_t *bar0 = self->m_bar0_va;
    void *ptr = nullptr;
    if (bar0 && vram_offset <= self->m_bar0_map_size &&
        len <= self->m_bar0_map_size - vram_offset)
        ptr = const_cast<uint8_t *>(bar0 + vram_offset);
    /*
     * P0-1: the returned pointer necessarily outlives this ref. Its lifetime is
     * guaranteed by the caller's device-op registration instead: every core user
     * of vram_cpu_ptr runs inside rdna4_client_dispatch() (active_ops, drained by
     * rdna4_device_teardown) or on the teardown thread itself, and stop() drains
     * active_ops and m_hw_refs before releasing the BAR0 mapping.
     */
    self->hwRefEnd();
    return ptr;
}

/* =========================================================================
 * MSI / MSI-X Interrupt Setup & Dispatch -> rdna4_ih7_process_irqs
 * ========================================================================= */
bool RDNA4Core::sIrqFilter(OSObject *owner, IOFilterInterruptEventSource *) {
    RDNA4Core *self = OSDynamicCast(RDNA4Core, owner);
    if (!self || !self->m_adev || rdna4_device_is_lost(self->m_adev) || !self->m_adev->ih.initialized)
        return false;
    return true;
}

void RDNA4Core::notifyVblCallback() {
    if (!m_vbl_lock)
        return;
    IOLockLock(m_vbl_lock);
    if (m_vbl_cb)
        m_vbl_cb(m_vbl_ctx);
    IOLockUnlock(m_vbl_lock);
}

void RDNA4Core::sIrqAction(OSObject *owner, IOInterruptEventSource *, int) {
    RDNA4Core *self = OSDynamicCast(RDNA4Core, owner);
    /* P0-1: hold a HW ref across the whole handler so stop() cannot unmap the
     * BARs (or free m_adev) while rdna4_ih7_process_irqs() is mid-flight. */
    if (!self || !self->hwRefBegin())
        return;
    struct rdna4_device *adev = self->m_adev;
    uint64_t prev_vbl = adev->display.vblank_count;
    (void)rdna4_ih7_process_irqs(adev);
    if (adev->display.vblank_count != prev_vbl)
        self->notifyVblCallback();
    self->hwRefEnd();
}

bool RDNA4Core::setupInterrupts() {
    if (!m_pci)
        return false;

    int chosen_idx = 0;
    for (int idx = 0; idx < 16; idx++) {
        int int_type = 0;
        if (m_pci->getInterruptType(idx, &int_type) != kIOReturnSuccess)
            break;
        if ((int_type & kIOInterruptTypePCIMessaged) != 0) {
            chosen_idx = idx;
            break;
        }
    }

    m_workloop = IOWorkLoop::workLoop();
    if (!m_workloop)
        return false;

    m_irq_source = IOFilterInterruptEventSource::filterInterruptEventSource(
        this,
        &RDNA4Core::sIrqAction,
        &RDNA4Core::sIrqFilter,
        m_pci,
        chosen_idx);
    if (!m_irq_source)
        return false;

    if (m_workloop->addEventSource(m_irq_source) != kIOReturnSuccess) {
        m_irq_source->release();
        m_irq_source = nullptr;
        return false;
    }

    m_irq_source->enable();
    m_irq_enabled = true;
    RDNA4_INFO("MSI/MSI-X interrupt enabled on index %d\n", chosen_idx);
    return true;
}

void RDNA4Core::teardownInterrupts() {
    if (m_irq_source) {
        if (m_irq_enabled) {
            m_irq_source->disable();
            m_irq_enabled = false;
        }
        if (m_workloop)
            m_workloop->removeEventSource(m_irq_source);
        m_irq_source->release();
        m_irq_source = nullptr;
    }
    if (m_workloop) {
        m_workloop->release();
        m_workloop = nullptr;
    }
}

/* =========================================================================
 * IORegistry Telemetry & Sibling Kext Discovery Properties
 * ========================================================================= */
void RDNA4Core::publishRegistryProperties() {
    if (!m_adev)
        return;

    uint64_t vram_bytes = m_adev->gmc.vram_size ? m_adev->gmc.vram_size : (16ULL << 30);
    uint64_t vram_mb    = vram_bytes >> 20;
    const char *model   = rdna4_marketing_name(m_adev->device_id, vram_bytes);

    uint32_t cur_width   = 1920u;
    uint32_t cur_height  = 1080u;
    uint32_t cur_refresh = 60u;
    if (m_adev->display.num_modes > 0u &&
        m_adev->display.active_mode_idx < m_adev->display.num_modes) {
        const struct rdna4_display_mode *dm =
            &m_adev->display.modes[m_adev->display.active_mode_idx];
        if (dm->width > 0u)      cur_width   = dm->width;
        if (dm->height > 0u)     cur_height  = dm->height;
        if (dm->refresh_hz > 0u) cur_refresh = dm->refresh_hz;
    }
    const bool is_headless = m_adev->display.headless || m_adev->cfg.force_headless;
    const bool hw_cursor   = m_adev->display.active && !is_headless;

    setProperty("model", model);
    setProperty("VRAM,totalMB", vram_mb, 32);
    setProperty("RDNA4VRAMVisibleMB", m_adev->bar0_size >> 20, 32);
    setProperty("RDNA4Bar0Phys", m_adev->bar0_phys, 64);
    setProperty("RDNA4Bar0Size", m_adev->bar0_size, 64);
    setProperty("RDNA4ScanoutOffset", m_adev->display.scanout_vram_offset, 64);
    setProperty("RDNA4ScanoutPhys", m_adev->bar0_phys + m_adev->display.scanout_vram_offset, 64);
    setProperty("RDNA4ScanoutSize", m_adev->display.scanout_size, 64);
    setProperty("RDNA4ScanoutStride", m_adev->display.scanout_stride, 32);
    setProperty("RDNA4ScanoutWidth", cur_width, 32);
    setProperty("RDNA4ScanoutHeight", cur_height, 32);
    setProperty("RDNA4Width", cur_width, 32);
    setProperty("RDNA4Height", cur_height, 32);
    setProperty("RDNA4Stride", m_adev->display.scanout_stride, 32);
    setProperty("RDNA4Refresh", cur_refresh, 32);
    setProperty("RDNA4DisplayPipe", 0ULL, 32);
    setProperty("RDNA4CurrentMode", m_adev->display.active_mode_idx, 32);
    setProperty("RDNA4HardwareCursor", hw_cursor);
    setProperty("RDNA4EnableFB", m_adev->cfg.enable_fb);
    setProperty("RDNA4EnableAccel", m_adev->cfg.enable_accel);
    setProperty("RDNA4SafeMode", m_adev->cfg.safe_mode);
    setProperty("RDNA4Headless", is_headless);
    setProperty("RDNA4Tunnel", m_adev->is_egpu_tunnel);
    setProperty("IOPCITunnelCompatible", true);

    if (m_adev->display.num_modes > 0u) {
        uint32_t nmodes = RDNA4_MIN(m_adev->display.num_modes, RDNA4_MAX_DISPLAY_MODES);
        if (OSData *modesData = OSData::withBytes(
                m_adev->display.modes,
                static_cast<unsigned int>(nmodes * sizeof(struct rdna4_display_mode)))) {
            setProperty("RDNA4DisplayModes", modesData);
            modesData->release();
        }
    }

    if (m_adev->display.edid_len >= 128u) {
        uint32_t elen = RDNA4_MIN(m_adev->display.edid_len,
                                  static_cast<uint32_t>(sizeof(m_adev->display.edid)));
        if (OSData *edidData = OSData::withBytes(m_adev->display.edid, elen)) {
            setProperty("RDNA4EDID", edidData);
            edidData->release();
        }
    }

    /* Also mirror essential properties onto the parent IOPCIDevice so RDNA4Accel reads them */
    if (m_pci) {
        m_pci->setProperty("model", model);
        m_pci->setProperty("VRAM,totalMB", vram_mb, 32);
        m_pci->setProperty("RDNA4Bar0Phys", m_adev->bar0_phys, 64);
        m_pci->setProperty("RDNA4Bar0Size", m_adev->bar0_size, 64);
        m_pci->setProperty("RDNA4ScanoutOffset", m_adev->display.scanout_vram_offset, 64);
        m_pci->setProperty("RDNA4ScanoutPhys", m_adev->bar0_phys + m_adev->display.scanout_vram_offset, 64);
        m_pci->setProperty("RDNA4ScanoutSize", m_adev->display.scanout_size, 64);
        m_pci->setProperty("RDNA4ScanoutStride", m_adev->display.scanout_stride, 32);
        m_pci->setProperty("RDNA4ScanoutWidth", cur_width, 32);
        m_pci->setProperty("RDNA4ScanoutHeight", cur_height, 32);
        m_pci->setProperty("RDNA4EnableFB", m_adev->cfg.enable_fb);
        m_pci->setProperty("RDNA4EnableAccel", m_adev->cfg.enable_accel);
    }

    if (OSDictionary *ips = OSDictionary::withCapacity(8)) {
        auto addHex = [&](const char *k, uint32_t v) {
            if (OSNumber *n = OSNumber::withNumber(v, 32)) {
                ips->setObject(k, n);
                n->release();
            }
        };
        addHex("GC",    m_adev->hw_info.ip_gc_ver);
        addHex("SDMA",  m_adev->hw_info.ip_sdma_ver);
        addHex("PSP",   m_adev->hw_info.ip_psp_ver);
        addHex("SMU",   m_adev->hw_info.ip_smu_ver);
        addHex("DCN",   m_adev->hw_info.ip_dcn_ver);
        addHex("VCN",   m_adev->hw_info.ip_vcn_ver);
        addHex("MMHUB", m_adev->hw_info.ip_mmhub_ver);
        addHex("IH",    m_adev->hw_info.ip_ih_ver);
        setProperty("RDNA4IPVersions", ips);
        ips->release();
    }

    if (OSDictionary *clks = OSDictionary::withCapacity(6)) {
        auto addU32 = [&](const char *k, uint32_t v) {
            if (OSNumber *n = OSNumber::withNumber(v, 32)) {
                clks->setObject(k, n);
                n->release();
            }
        };
        addU32("gfxclk_mhz",     m_adev->smu.last_telemetry.gfxclk_mhz);
        addU32("uclk_mhz",       m_adev->smu.last_telemetry.uclk_mhz);
        addU32("fclk_mhz",       m_adev->smu.last_telemetry.fclk_mhz);
        addU32("max_gfxclk_khz", m_adev->hw_info.max_engine_clk_khz);
        addU32("max_memclk_khz", m_adev->hw_info.max_memory_clk_khz);
        addU32("dpm_profile",    m_adev->smu.active_profile);
        setProperty("RDNA4SMUClocks", clks);
        clks->release();
    }
}

/* =========================================================================
 * IOService Lifecycle
 * ========================================================================= */
bool RDNA4Core::init(OSDictionary *dict) {
    if (!IOService::init(dict))
        return false;
    m_pci               = nullptr;
    m_bar0_map          = nullptr;
    m_bar2_map          = nullptr;
    m_bar5_map          = nullptr;
    m_bar0_va           = nullptr;
    m_bar2_va           = nullptr;
    m_bar5_va           = nullptr;
    m_bar0_map_size     = 0ULL;
    m_workloop          = nullptr;
    m_irq_source        = nullptr;
    m_adev              = nullptr;
    m_irq_enabled       = false;
    m_hw_booted         = false;
    m_hw_refs           = 0u;
    m_call_lock         = IOLockAlloc();
    m_vbl_lock          = IOLockAlloc();
    m_vbl_cb            = nullptr;
    m_vbl_ctx           = nullptr;
    m_cursor_lock       = IOLockAlloc();
    memset(&m_cursor_vram, 0, sizeof(m_cursor_vram));
    m_cursor_vram_alloc = false;
    m_cursor_w          = 0u;
    m_cursor_h          = 0u;
    m_cursor_x          = 0;
    m_cursor_y          = 0;
    m_cursor_visible    = false;
    if (!m_call_lock || !m_vbl_lock || !m_cursor_lock)
        return false;
    return true;
}

IOService *RDNA4Core::probe(IOService *provider, SInt32 *score) {
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci)
        return nullptr;

    uint16_t vendor = pci->configRead16(kIOPCIConfigVendorID);
    uint16_t device = pci->configRead16(kIOPCIConfigDeviceID);
    if (!rdna4_is_supported_pci_id(vendor, device))
        return nullptr;

    uint32_t enable = 1;
    if (PE_parse_boot_argn("rdna4_enable", &enable, sizeof(enable)) && enable == 0) {
        RDNA4_INFO("Disabled via boot-arg rdna4_enable=0 (PCI %04x:%04x)\n", vendor, device);
        return nullptr;
    }

    if (score)
        *score = 30000;
    return IOService::probe(provider, score);
}

bool RDNA4Core::start(IOService *provider) {
    if (!IOService::start(provider))
        return false;

    m_pci = OSDynamicCast(IOPCIDevice, provider);
    if (!m_pci)
        return false;

    /*
     * P2-6: double-start defensive cleanup. If a previous start() left a live
     * struct rdna4_device (and BAR maps) behind, free them here so they cannot
     * leak; stop()/free() own the normal lifecycle.
     */
    if (m_adev) {
        RDNA4_WARN("start() called with a stale rdna4_device (double-start?); freeing stale state\n");
        if (m_adev->mmio_indirect_lock) {
            rdna4_spinlock_destroy(m_adev->mmio_indirect_lock);
            m_adev->mmio_indirect_lock = nullptr;
        }
        rdna4_free(m_adev, sizeof(struct rdna4_device));
        m_adev = nullptr;
        if (m_bar0_map) { m_bar0_map->release(); m_bar0_map = nullptr; m_bar0_va = nullptr; m_bar0_map_size = 0ULL; }
        if (m_bar2_map) { m_bar2_map->release(); m_bar2_map = nullptr; m_bar2_va = nullptr; }
        if (m_bar5_map) { m_bar5_map->release(); m_bar5_map = nullptr; m_bar5_va = nullptr; }
    }

    m_adev = (struct rdna4_device *)rdna4_zalloc(sizeof(struct rdna4_device));
    if (!m_adev) {
        RDNA4_ERR("Failed to allocate struct rdna4_device\n");
        return false;
    }

    parseBootArgs(&m_adev->cfg);

    /* Do NOT call m_pci->open(this) exclusively — RDNA4FB & RDNA4Accel share IOPCIDevice */
    m_pci->setMemoryEnable(true);
    m_pci->setBusMasterEnable(true);

    m_adev->vendor_id      = m_pci->configRead16(kIOPCIConfigVendorID);
    m_adev->device_id      = m_pci->configRead16(kIOPCIConfigDeviceID);
    m_adev->revision_id    = m_pci->configRead8(kIOPCIConfigRevisionID);
    m_adev->pci_domain     = 0;
    m_adev->pci_bus        = m_pci->getBusNumber();
    m_adev->pci_dev        = m_pci->getDeviceNumber();
    m_adev->pci_func       = m_pci->getFunctionNumber();
    m_adev->is_egpu_tunnel = detectThunderboltTunnel(m_pci);
    m_adev->is_simulated   = false;
    m_adev->device_lost    = false;
    m_adev->mmio_indirect_lock = rdna4_spinlock_create();

    /* Map BAR0 (VRAM WC), BAR2 (Doorbell UC), BAR5 (MMIO UC) */
    m_bar5_map = m_pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress5, kIOMapInhibitCache);
    if (!m_bar5_map) {
        RDNA4_ERR("Failed to map BAR5 MMIO register aperture\n");
        stop(provider);
        return false;
    }
    m_bar5_va         = reinterpret_cast<volatile uint32_t *>(m_bar5_map->getVirtualAddress());
    m_adev->bar5_phys = m_bar5_map->getPhysicalAddress();
    m_adev->bar5_size = m_bar5_map->getLength();

    /*
     * Query full BAR0 physical base & size first (critical for 16 GiB ReBAR where
     * mapping the entire BAR into kernel_map would fail), then map a bounded
     * kernel WC window (up to 256 MiB) for sBusVram*.
     */
    static constexpr uint64_t kMaxKernelBar0Map = 256ULL * 1024ULL * 1024ULL;
    IODeviceMemory *bar0_mem = m_pci->getDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
    if (bar0_mem) {
        m_adev->bar0_phys = bar0_mem->getPhysicalAddress();
        m_adev->bar0_size = bar0_mem->getLength();
        uint64_t map_len  = RDNA4_MIN(m_adev->bar0_size, kMaxKernelBar0Map);
        if (map_len > 0ULL) {
            m_bar0_map = bar0_mem->createMappingInTask(
                kernel_task,
                0,
                kIOMapAnywhere | kIOMapWriteCombineCache,
                0,
                static_cast<mach_vm_size_t>(map_len));
            if (m_bar0_map) {
                m_bar0_va       = reinterpret_cast<volatile uint8_t *>(m_bar0_map->getVirtualAddress());
                m_bar0_map_size = m_bar0_map->getLength();
            } else {
                m_bar0_map_size = 0ULL;
                RDNA4_WARN("BAR0 kernel window (%llu MB) mapping failed; keeping BAR0 phys=0x%llx size=%llu MB\n",
                           map_len >> 20, m_adev->bar0_phys, m_adev->bar0_size >> 20);
            }
        }
    } else {
        RDNA4_WARN("BAR0 VRAM descriptor unavailable (indirect VRAM access fallback)\n");
    }

    m_bar2_map = m_pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2, kIOMapInhibitCache);
    if (m_bar2_map) {
        m_bar2_va         = reinterpret_cast<volatile uint8_t *>(m_bar2_map->getVirtualAddress());
        m_adev->bar2_phys = m_bar2_map->getPhysicalAddress();
        m_adev->bar2_size = m_bar2_map->getLength();
    } else {
        RDNA4_WARN("BAR2 Doorbell mapping unavailable\n");
    }

    /* Wire up portable hardware bus ops */
    m_adev->bus.ctx              = this;
    m_adev->bus.pci_read32       = &RDNA4Core::sBusPciRead32;
    m_adev->bus.pci_write32      = &RDNA4Core::sBusPciWrite32;
    m_adev->bus.mmio_read32      = &RDNA4Core::sBusMmioRead32;
    m_adev->bus.mmio_write32     = &RDNA4Core::sBusMmioWrite32;
    m_adev->bus.doorbell_write64 = &RDNA4Core::sBusDoorbellWrite64;
    m_adev->bus.doorbell_write32 = &RDNA4Core::sBusDoorbellWrite32;
    m_adev->bus.vram_read        = &RDNA4Core::sBusVramRead;
    m_adev->bus.vram_write       = &RDNA4Core::sBusVramWrite;
    m_adev->bus.vram_cpu_ptr     = &RDNA4Core::sBusVramCpuPtr;

    RDNA4_INFO("Starting RDNA4Core on PCI %04x:%04x rev 0x%02x (%02x:%02x.%x) tunnel=%d "
               "BAR0=%lluMB BAR2=%lluKB BAR5=%lluKB\n",
               m_adev->vendor_id, m_adev->device_id, m_adev->revision_id,
               m_adev->pci_bus, m_adev->pci_dev, m_adev->pci_func,
               (int)m_adev->is_egpu_tunnel,
               m_adev->bar0_size >> 20, m_adev->bar2_size >> 10, m_adev->bar5_size >> 10);

    if (!setupInterrupts()) {
        RDNA4_WARN("MSI/MSI-X setup failed; continuing in polling-safe mode\n");
    }

    if (m_adev->cfg.enable_hw_init) {
        int rc = rdna4_device_cold_boot(m_adev);
        if (rc != RDNA4_OK) {
            RDNA4_WARN("rdna4_device_cold_boot returned %d (continuing with partial state)\n", rc);
        } else {
            m_hw_booted = true;
        }
    }

    publishRegistryProperties();
    registerService();
    return true;
}

bool RDNA4Core::willTerminate(IOService *provider, IOOptionBits options) {
    if (m_adev) {
        /*
         * P0-2/P0-3: gate new userclient work immediately (sDispatch honors
         * dev_state != RDNA4_DEV_LIVE) but do NOT mark the device lost while it
         * may still be reachable — rdna4_device_teardown() needs device_lost
         * == false for the quiesce MMIO that stops rings & VM contexts on a
         * live GPU (orderly kextunload / half-dead link).
         */
        rdna4_dev_state_set(m_adev, RDNA4_DEV_QUIESCING);
        rdna4_mb();
        if (!rdna4_pci_check_alive(m_adev)) {
            /* Truly gone: no quiesce MMIO can reach it; quiet bus ops now. */
            rdna4_device_mark_lost(m_adev);
            RDNA4_WARN("eGPU hot-unplug detected in willTerminate; quieting hardware access\n");
        }
    }
    if (m_irq_source && m_irq_enabled) {
        m_irq_source->disable();
        m_irq_enabled = false;
    }
    return IOService::willTerminate(provider, options);
}

void RDNA4Core::stop(IOService *provider) {
    /*
     * v1.0.7 + P0-1/P0-2/P0-3 two-phase stop.
     *
     * Ordering (each step closes one of the teardown races):
     *   1. dev_state = QUIESCING: new sDispatch/rdna4_client_dispatch work is
     *      refused (P0-2 gate); quiesce MMIO is still allowed (P0-3).
     *   2. teardownInterrupts(): no new IRQ invocations at the source.
     *   3. rdna4_device_teardown(): drains in-flight device ops to 0, quiesces
     *      hardware while device_lost is still false (P0-3), then marks the
     *      device lost and frees rings/locks/allocator (quarantine-guarded).
     *   4. drainHwRefs(): every remaining BAR accessor holds m_hw_refs; drain
     *      to zero before the IOMemoryMaps are released (P0-1).
     *   5. Release BAR mappings.
     */
    if (m_call_lock)
        IOLockLock(m_call_lock);
    if (m_adev) {
        rdna4_dev_state_set(m_adev, RDNA4_DEV_QUIESCING);
        rdna4_mb();
    }

    if (m_vbl_lock) {
        IOLockLock(m_vbl_lock);
        m_vbl_cb  = nullptr;
        m_vbl_ctx = nullptr;
        IOLockUnlock(m_vbl_lock);
    }

    teardownInterrupts();

    if (m_cursor_lock) {
        IOLockLock(m_cursor_lock);
        if (m_cursor_vram_alloc && m_adev && m_adev->vram_alloc) {
            rdna4_vram_free(m_adev, &m_cursor_vram);
            memset(&m_cursor_vram, 0, sizeof(m_cursor_vram));
            m_cursor_vram_alloc = false;
        }
        m_cursor_visible = false;
        IOLockUnlock(m_cursor_lock);
    }

    if (m_adev && m_hw_booted) {
        rdna4_device_teardown(m_adev);
        m_hw_booted = false;
    } else if (m_adev) {
        /* Never booted: nothing to quiesce; just close the gate for good. */
        rdna4_device_mark_lost(m_adev);
        rdna4_dev_state_set(m_adev, RDNA4_DEV_DEAD);
    }

    /* P0-1: device_lost is now set (new HW refs bounce). Drain the in-flight
     * BAR users (IRQ path, platform calls) before releasing the mappings. */
    if (m_adev)
        drainHwRefs("stop");

    if (m_bar0_map) {
        m_bar0_map->release();
        m_bar0_map      = nullptr;
        m_bar0_va       = nullptr;
        m_bar0_map_size = 0ULL;
    }
    if (m_bar2_map) { m_bar2_map->release(); m_bar2_map = nullptr; m_bar2_va = nullptr; }
    if (m_bar5_map) { m_bar5_map->release(); m_bar5_map = nullptr; m_bar5_va = nullptr; }

    if (m_call_lock)
        IOLockUnlock(m_call_lock);

    /*
     * Defer rdna4_free(m_adev) to RDNA4Core::free() so any RDNA4UserClient still
     * retaining RDNA4Core never dereferences a freed struct rdna4_device.
     */
    m_pci = nullptr;
    IOService::stop(provider);
}

void RDNA4Core::free() {
    teardownInterrupts();
    if (m_bar0_map) { m_bar0_map->release(); m_bar0_map = nullptr; m_bar0_va = nullptr; m_bar0_map_size = 0ULL; }
    if (m_bar2_map) { m_bar2_map->release(); m_bar2_map = nullptr; m_bar2_va = nullptr; }
    if (m_bar5_map) { m_bar5_map->release(); m_bar5_map = nullptr; m_bar5_va = nullptr; }
    if (m_adev) {
        if (m_adev->mmio_indirect_lock) {
            rdna4_spinlock_destroy(m_adev->mmio_indirect_lock);
            m_adev->mmio_indirect_lock = nullptr;
        }
        rdna4_free(m_adev, sizeof(struct rdna4_device));
        m_adev = nullptr;
    }
    if (m_cursor_lock) {
        IOLockFree(m_cursor_lock);
        m_cursor_lock = nullptr;
    }
    if (m_call_lock) {
        IOLockFree(m_call_lock);
        m_call_lock = nullptr;
    }
    if (m_vbl_lock) {
        IOLockFree(m_vbl_lock);
        m_vbl_lock = nullptr;
    }
    IOService::free();
}

IOReturn RDNA4Core::newUserClient(task_t owningTask,
                                  void *,
                                  UInt32 type,
                                  OSDictionary *,
                                  IOUserClient **handler) {
    if (!handler || !m_adev || m_adev->device_lost ||
        rdna4_dev_state_get(m_adev) != RDNA4_DEV_LIVE)
        return kIOReturnNotReady;

    const bool accel_proxy = (type == RDNA4_UAPI_MAGIC);
    IOUserClient *uc = rdna4_create_user_client(this, m_adev, owningTask, accel_proxy);
    if (!uc)
        return kIOReturnNoMemory;

    *handler = uc;
    return kIOReturnSuccess;
}

IOReturn RDNA4Core::callPlatformFunction(const OSSymbol *functionName,
                                         bool waitForFunction,
                                         void *param1, void *param2,
                                         void *param3, void *param4) {
    /* RAII guard serializing BAR MMIO against stop()'s teardown + BAR unmap */
    struct HWGuard {
        IOLock *l;
        explicit HWGuard(IOLock *lock) : l(lock) { if (l) IOLockLock(l); }
        ~HWGuard() { if (l) IOLockUnlock(l); }
    };
    if (functionName && m_adev) {
        const char *fn = functionName->getCStringNoCopy();
        /*
         * P3-1: the former "RDNA4GetDevice" hook (returned the raw m_adev with
         * no lifetime contract) is intentionally NOT provided. It had zero
         * consumers and would let callers dereference driver state with no way
         * to synchronize against stop()/teardown. Use the userclient UAPI.
         */
        if (fn && strcmp(fn, "RDNA4RefreshProperties") == 0) {
            publishRegistryProperties();
            return kIOReturnSuccess;
        }
        if (fn && strcmp(fn, "rdna4-read-thm-fast") == 0) {
            if (!m_call_lock)
                return kIOReturnNotReady;
            IOLockLock(m_call_lock);
            if (m_adev->device_lost) {
                IOLockUnlock(m_call_lock);
                return kIOReturnNotAttached;
            }
            int rc = rdna4_smu14_read_thm_fast(m_adev,
                                               static_cast<int32_t *>(param1),
                                               static_cast<uint32_t *>(param2));
            bool lost = m_adev->device_lost;
            IOLockUnlock(m_call_lock);
            return (rc == RDNA4_OK)
                       ? kIOReturnSuccess
                       : (lost ? kIOReturnNotAttached : kIOReturnIOError);
        }
        if (fn && strcmp(fn, "rdna4-register-vbl") == 0) {
            if (!m_vbl_lock)
                return kIOReturnNotReady;
            IOLockLock(m_vbl_lock);
            m_vbl_cb  = reinterpret_cast<void (*)(void *)>(param1);
            m_vbl_ctx = param2;
            IOLockUnlock(m_vbl_lock);
            return kIOReturnSuccess;
        }
        if (fn && strcmp(fn, "rdna4-set-mode") == 0) {
            if (!m_call_lock)
                return kIOReturnNotReady;
            uint32_t mode_idx = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param1));
            IOLockLock(m_call_lock);
            if (m_adev->device_lost) {
                IOLockUnlock(m_call_lock);
                return kIOReturnNotAttached;
            }
            int rc = rdna4_dcn401_modeset(m_adev, mode_idx);
            IOLockUnlock(m_call_lock);
            if (rc == RDNA4_OK) {
                publishRegistryProperties();
                return kIOReturnSuccess;
            }
            return (rc == RDNA4_ERR_NOMEM) ? kIOReturnNoMemory : kIOReturnBadArgument;
        }
        if (fn && strcmp(fn, "rdna4-cursor-image") == 0) {
            HWGuard hw_guard(m_call_lock);
            if (m_adev->device_lost || !m_cursor_lock)
                return kIOReturnNotReady;
            const void *pixels = param1;
            uintptr_t dims     = reinterpret_cast<uintptr_t>(param2);
            uint32_t w         = static_cast<uint32_t>((dims >> 16) & 0xFFFFu);
            uint32_t h         = static_cast<uint32_t>(dims & 0xFFFFu);
            if (!pixels || w == 0u || h == 0u || w > 256u || h > 256u)
                return kIOReturnBadArgument;

            uint64_t bytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4ULL;
            uint64_t need  = RDNA4_ALIGN_UP(bytes, RDNA4_HUGE_64K);

            IOLockLock(m_cursor_lock);
            if (!m_cursor_vram_alloc || m_cursor_vram.size < need) {
                if (!m_adev->vram_alloc) {
                    IOLockUnlock(m_cursor_lock);
                    return kIOReturnNotReady;
                }
                struct rdna4_vram_region reg;
                memset(&reg, 0, sizeof(reg));
                int arc = rdna4_vram_alloc(m_adev, need, RDNA4_HUGE_64K, true, &reg);
                if (arc != RDNA4_OK) {
                    IOLockUnlock(m_cursor_lock);
                    return kIOReturnNoMemory;
                }
                if (m_cursor_vram_alloc)
                    rdna4_vram_free(m_adev, &m_cursor_vram);
                m_cursor_vram       = reg;
                m_cursor_vram_alloc = true;
            }

            int wrc = sBusVramWrite(this, m_cursor_vram.offset, pixels, bytes);
            if (wrc != RDNA4_OK) {
                IOLockUnlock(m_cursor_lock);
                return kIOReturnIOError;
            }
            m_cursor_w = w;
            m_cursor_h = h;
            if (m_cursor_visible) {
                (void)rdna4_dcn401_set_cursor(m_adev, m_cursor_vram.offset,
                                              m_cursor_x, m_cursor_y,
                                              m_cursor_w, m_cursor_h, true);
            }
            IOLockUnlock(m_cursor_lock);
            return kIOReturnSuccess;
        }
        if (fn && strcmp(fn, "rdna4-cursor-state") == 0) {
            HWGuard hw_guard(m_call_lock);
            if (m_adev->device_lost || !m_cursor_lock)
                return kIOReturnNotReady;
            int32_t x    = static_cast<int32_t>(reinterpret_cast<intptr_t>(param1));
            int32_t y    = static_cast<int32_t>(reinterpret_cast<intptr_t>(param2));
            bool visible = (param3 != nullptr);

            IOLockLock(m_cursor_lock);
            m_cursor_x       = x;
            m_cursor_y       = y;
            m_cursor_visible = visible;
            bool enable_hw   = visible && m_cursor_vram_alloc &&
                               (m_cursor_w > 0u) && (m_cursor_h > 0u);
            uint64_t off     = m_cursor_vram_alloc ? m_cursor_vram.offset : 0ULL;
            int rc = rdna4_dcn401_set_cursor(m_adev, off, x, y,
                                             m_cursor_w, m_cursor_h, enable_hw);
            IOLockUnlock(m_cursor_lock);
            return (rc == RDNA4_OK) ? kIOReturnSuccess : kIOReturnError;
        }
    }
    return IOService::callPlatformFunction(functionName, waitForFunction,
                                           param1, param2, param3, param4);
}
