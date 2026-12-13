/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * RDNA4Accel.kext — macOS 26.7.3 (Darwin 25.6.0 / IOAcceleratorFamily2 487.4.4)
 * AuxKC IOGraphicsAccelerator2 driver for AMD Radeon RX 9060 XT 16GB (Navi 44)
 * and RDNA 4 GPUs (including Thunderbolt 3 eGPUs).
 *
 * Uses ONLY the live-extracted macOS 26.7.3 ABI headers in kernel/accel/generated/
 * and makes ZERO direct calls to non-exported (local `t`) superclass methods,
 * respecting kxld_vtable_patch rules verified by tools/verify_kext_kpi.py.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include <libkern/libkern.h>
#include <libkern/OSAtomic.h>
#include <mach/kmod.h>
#include <libkern/c++/OSBoolean.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <libkern/c++/OSSymbol.h>
#include <pexpert/pexpert.h>
#include <kern/thread_call.h>
#include <kern/clock.h>

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IORangeAllocator.h>
#include <IOKit/graphics/IOAccelerator.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/pci/IOPCIDevice.h>

#include "rdna4_uapi.h"

/* Exact live-extracted macOS 26.7.3 IOAcceleratorFamily2 headers */
#include "generated/IOGraphicsAccelerator2.h"
#include "generated/IOAccelEventMachineFast2.h"
#include "generated/IOAccelDisplayMachine.h"
#include "generated/IOAccelDisplayPipe.h"
#include "generated/IOAccelTask.h"
#include "generated/IOAccelClasses.h"

/* =========================================================================
 * External Exported KPI Declarations (Verified `T` in macOS 26.7.3 KCs)
 * ========================================================================= */

/* Exported non-virtual helper on IOGraphicsAccelerator2 (SystemKC `T`) */
extern "C" void _ZN22IOGraphicsAccelerator217enableAcceleratorEv(IOGraphicsAccelerator2 *accel);
extern "C" IOReturn _ZN22IOGraphicsAccelerator27messageEjP9IOServicePv(
    IOGraphicsAccelerator2 *accel, UInt32 type, IOService *provider, void *argument);

/* Exported non-virtual helpers on IOAccelDisplayPipeTransaction2 (SystemKC `T`) */
class IOAccelDisplayPipeTransaction2 : public OSObject {
public:
    void *getPlaneIOSurface(unsigned int plane, unsigned int layer) const;
    void *getPlaneResource(unsigned int plane, unsigned int layer) const;
    unsigned int getTransactionID() const;
    unsigned int getTransactionDirtyBits() const;
    unsigned int getTransactionOptions() const;
};

/* Exported non-virtual helpers on IOSurface (BootKC `T`) */
class IOSurface : public OSObject {
public:
    unsigned int getWidth() const;
    unsigned int getHeight() const;
    unsigned int getBytesPerRow() const;
    unsigned int getPixelFormat() const;
    IOMemoryDescriptor *getMemoryDescriptor() const;
};

/*
 * IOAccelSysMemory is abstract in IOAcceleratorFamily2 (66 slots, 408 bytes
 * verified from macOS 26.7.3 __DATA_CONST,__kalloc_type). Declaring it here
 * allows RDNA4SysMemory to instantiate concrete instances without direct calls
 * to any non-exported (`t`) methods (kxld_vtable_patch populates inherited slots).
 */
class IOAccelSysMemory : public IOAccelMemory {
    OSDeclareAbstractStructors(IOAccelSysMemory)
public:
    uint8_t rdna4_pad_IOAccelSysMemory[232];

    virtual long getDirtySize() const APPLE_KEXT_OVERRIDE;
    virtual long getResidentSize() const APPLE_KEXT_OVERRIDE;
    virtual long getPhysicalSegment(unsigned long long, unsigned long long*) APPLE_KEXT_OVERRIDE;
    virtual long setPurgeable(unsigned int, unsigned int*) APPLE_KEXT_OVERRIDE;
    virtual long setTag(unsigned int) APPLE_KEXT_OVERRIDE;
    virtual long getTag() APPLE_KEXT_OVERRIDE;
    virtual long matchForReuse(void*, unsigned long long) APPLE_KEXT_OVERRIDE;
    virtual long wire() APPLE_KEXT_OVERRIDE;
    virtual long unwire() APPLE_KEXT_OVERRIDE;
    virtual long increment_wire_count() APPLE_KEXT_OVERRIDE;
    virtual long decrement_wire_count() APPLE_KEXT_OVERRIDE;
    virtual void _RESERVEDIOAccelSysMemory0();
    virtual void _RESERVEDIOAccelSysMemory1();
    virtual void _RESERVEDIOAccelSysMemory2();
    virtual void _RESERVEDIOAccelSysMemory3();
    virtual void _RESERVEDIOAccelSysMemory4();
    virtual void _RESERVEDIOAccelSysMemory5();
};
static_assert(sizeof(IOAccelSysMemory) == 408,
              "IOAccelSysMemory size mismatch against macOS 26.7.3 __kalloc_type");

/* =========================================================================
 * Custom Stubs for Generated IOAccelClasses Subclasses
 * ========================================================================= */
#define RDNA4_CUSTOM_RESOURCE2_STUBS 1
#define RDNA4_CUSTOM_MEMORYMAP_STUBS 1
#define RDNA4_ACCEL_STUB_LOG(msg) IOLog("RDNA4Accel: %s", (msg))

#include "generated/accel_stubs.inc"

/* =========================================================================
 * Global Synchronized Accelerator State
 *
 * Lock order (never nested; if ever combined, strictly gAccelLock -> gXferLock):
 *   gAccelLock : protects gAccelRunning, gAccelSelf, gProviderPCI, gFramebuffer, gStampDesc
 *   gXferLock  : protects gScanoutActive, gScanoutMap, gScanoutMapPhys, gScanoutMapBytes
 *
 * gAccelLock, gXferLock, and gStampDesc live for the entire kext module lifetime
 * (freed only in rdna4_accel_module_stop when zero instances remain) so hot-unplug
 * while WindowServer / SafeEjectGPUServ still holds active user clients or
 * RDNA4EventMachine holds raw stampBaseAddress can never UAF a lock or stamp buffer.
 * ========================================================================= */
static IOLock                  *gAccelLock       = nullptr;
static IOLock                  *gXferLock        = nullptr;
static bool                     gAccelRunning    = false;
static bool                     gScanoutActive   = false;
static IOService               *gProviderPCI     = nullptr; /* Retained while non-null */
static IOGraphicsAccelerator2  *gAccelSelf       = nullptr;
static IOFramebuffer           *gFramebuffer     = nullptr; /* Retained while non-null */
static IOMemoryMap             *gScanoutMap      = nullptr;
static uint64_t                 gScanoutMapPhys  = 0;
static uint64_t                 gScanoutMapBytes = 0;

/* Shared 64 KiB stamp buffer (1000 channels x 64-byte stamp slots) */
static constexpr uint32_t kRDNA4StampBufferBytes   = 0x10000u;
static constexpr uint32_t kRDNA4StampReportedBytes = 0x108u; /* 64 x 4B + 8B header */
static constexpr uint32_t kRDNA4StampSlotStride    = 0x40u;
static constexpr uint32_t kRDNA4MaxStampChannels   = 1000u;
static IOBufferMemoryDescriptor *gStampDesc        = nullptr;

/* Live 2 s PerformanceStatistics THM telemetry timer (module-lifetime thread_call_t) */
static thread_call_t             gStatsCall        = nullptr;
static bool                      gStatsArmed       = false;
/* Invocations of rdna4StatsTick currently executing (teardown needs this: see rdna4StatsStop) */
static volatile UInt32           gStatsInFlight    = 0;

/* Runtime OSMetaClass/vtable safety gate state: 0 = untried, 1 = pass, 2 = fail */
static volatile UInt32           gLayoutGateState  = 0;

/* Kext image metadata from kern_info.c (KMOD_EXPLICIT_DECL) */
extern "C" kmod_info_t kmod_info;

static void rdna4StatsTick(thread_call_param_t p0, thread_call_param_t p1);

extern "C" kern_return_t rdna4_accel_module_start(kmod_info_t *, void *) {
    if (!gAccelLock) gAccelLock = IOLockAlloc();
    if (!gXferLock)  gXferLock  = IOLockAlloc();
    if (!gStatsCall) gStatsCall = thread_call_allocate(rdna4StatsTick, nullptr);
    if (!gAccelLock || !gXferLock) {
        if (gStatsCall) { thread_call_free(gStatsCall); gStatsCall = nullptr; }
        if (gAccelLock) { IOLockFree(gAccelLock); gAccelLock = nullptr; }
        if (gXferLock)  { IOLockFree(gXferLock);  gXferLock  = nullptr; }
        return KERN_RESOURCE_SHORTAGE;
    }
    return KERN_SUCCESS;
}

extern "C" kern_return_t rdna4_accel_module_stop(kmod_info_t *, void *) {
    gStatsArmed = false;
    if (gStatsCall) {
        /*
         * thread_call_cancel_wait() is declared in the SDK but is not exported to third-party
         * kexts on macOS 26 (kmutil refuses to link it into the AuxKC), so teardown works with
         * thread_call_cancel() plus gStatsInFlight.
         *
         * thread_call_cancel() returns FALSE both when a handler is executing AND when the
         * call is simply idle (e.g. rdna4StatsStop() already cancelled the pending tick), so
         * the FALSE case must still free the call once in-flight provably reaches 0: the tick
         * only re-arms under gAccelLock while gStatsArmed is true, which was just cleared, and
         * the grace loop below gives any dequeued-but-not-started handler time to register.
         */
        (void)thread_call_cancel(gStatsCall);
        for (uint32_t i = 0u; i < 2000u; ++i) {
            if (__atomic_load_n(&gStatsInFlight, __ATOMIC_ACQUIRE) == 0u)
                break;
            IODelay(50);
        }
        if (__atomic_load_n(&gStatsInFlight, __ATOMIC_ACQUIRE) == 0u) {
            thread_call_free(gStatsCall);
            gStatsCall = nullptr;
        }
    }
    if (gScanoutMap) {
        gScanoutMap->release();
        gScanoutMap      = nullptr;
        gScanoutMapPhys  = 0;
        gScanoutMapBytes = 0;
    }
    if (gFramebuffer) {
        gFramebuffer->release();
        gFramebuffer = nullptr;
    }
    if (gProviderPCI) {
        gProviderPCI->release();
        gProviderPCI = nullptr;
    }
    if (gStampDesc) {
        gStampDesc->release();
        gStampDesc = nullptr;
    }
    gAccelSelf     = nullptr;
    gAccelRunning  = false;
    gScanoutActive = false;
    if (gAccelLock) { IOLockFree(gAccelLock); gAccelLock = nullptr; }
    if (gXferLock)  { IOLockFree(gXferLock);  gXferLock  = nullptr; }
    return KERN_SUCCESS;
}

static IOBufferMemoryDescriptor *rdna4GetStampDesc() {
    if (!gAccelLock)
        return nullptr;
    IOLockLock(gAccelLock);
    if (!gStampDesc) {
        IOBufferMemoryDescriptor *d = IOBufferMemoryDescriptor::inTaskWithOptions(
            kernel_task,
            kIODirectionInOut | kIOMemoryKernelUserShared,
            kRDNA4StampBufferBytes,
            0x1000);
        if (d) {
            void *p = d->getBytesNoCopy();
            if (p)
                bzero(p, kRDNA4StampBufferBytes);
            gStampDesc = d;
        }
    }
    IOBufferMemoryDescriptor *ret = gStampDesc;
    IOLockUnlock(gAccelLock);
    return ret;
}

static bool rdna4ProvNumber(IOService *prov, const char *key, uint64_t *out) {
    if (!prov || !key || !out)
        return false;
    OSObject *prop = prov->copyProperty(key);
    if (!prop)
        return false;
    OSNumber *n = OSDynamicCast(OSNumber, prop);
    bool ok = false;
    if (n) {
        *out = n->unsigned64BitValue();
        ok = true;
    }
    prop->release();
    return ok;
}

static IOService *rdna4RetainProviderLockedCheck(IOGraphicsAccelerator2 **outAccel = nullptr) {
    if (outAccel)
        *outAccel = nullptr;
    if (!gAccelLock)
        return nullptr;
    IOLockLock(gAccelLock);
    IOService *pci = (gAccelRunning && gProviderPCI) ? gProviderPCI : nullptr;
    if (pci)
        pci->retain();
    if (outAccel && gAccelRunning && gAccelSelf) {
        *outAccel = gAccelSelf;
        (*outAccel)->retain();
    }
    IOLockUnlock(gAccelLock);
    return pci;
}

static void rdna4QuiesceScanout() {
    IOMemoryMap *oldMap = nullptr;
    if (gXferLock) {
        IOLockLock(gXferLock);
        gScanoutActive   = false;
        oldMap           = gScanoutMap;
        gScanoutMap      = nullptr;
        gScanoutMapPhys  = 0;
        gScanoutMapBytes = 0;
        IOLockUnlock(gXferLock);
    }
    if (oldMap)
        oldMap->release();
}

static IOService *rdna4RetainCoreService(IOService *pciProvider) {
    if (!pciProvider)
        return nullptr;
    IOService *coreSvc = nullptr;
    OSIterator *it = pciProvider->getClientIterator();
    if (it) {
        while (OSObject *obj = it->getNextObject()) {
            IOService *svc = OSDynamicCast(IOService, obj);
            if (svc && !svc->isInactive() &&
                strcmp(svc->getMetaClass()->getClassName(), RDNA4_SERVICE_NAME) == 0) {
                coreSvc = svc;
                coreSvc->retain();
                break;
            }
        }
        it->release();
    }
    return coreSvc;
}

static bool rdna4ReadThmFastFromCore(IOService *pciProvider,
                                     int32_t *outTempC,
                                     uint32_t *outFanRpm) {
    if (!pciProvider || !outTempC || !outFanRpm)
        return false;
    IOService *coreSvc = rdna4RetainCoreService(pciProvider);
    if (!coreSvc)
        return false;

    int32_t tempC = 0;
    uint32_t fanRpm = 0;
    IOReturn rc = coreSvc->callPlatformFunction("rdna4-read-thm-fast",
                                                false,
                                                &tempC,
                                                &fanRpm,
                                                nullptr,
                                                nullptr);
    coreSvc->release();
    if (rc != kIOReturnSuccess)
        return false;

    *outTempC  = tempC;
    *outFanRpm = fanRpm;
    return true;
}

static bool rdna4InjectThmStats(OSDictionary *dict, int32_t tempC, uint32_t fanRpm) {
    if (!dict)
        return false;
    bool wrote = false;
    if (tempC > 0 && tempC < 125) {
        if (OSNumber *n = OSNumber::withNumber(static_cast<unsigned long long>(tempC), 32)) {
            dict->setObject("Temperature(C)", n);
            n->release();
            wrote = true;
        }
    }
    if (fanRpm < 10000u) {
        if (OSNumber *n = OSNumber::withNumber(static_cast<unsigned long long>(fanRpm), 32)) {
            dict->setObject("Fan Speed(RPM)", n);
            n->release();
            wrote = true;
        }
    }
    return wrote;
}

static void rdna4StatsAugmentIfPerfDict(const char *key, OSObject *value) {
    if (!key || !value || strcmp(key, "PerformanceStatistics") != 0)
        return;
    OSDictionary *dict = OSDynamicCast(OSDictionary, value);
    if (!dict)
        return;
    IOService *pci = rdna4RetainProviderLockedCheck();
    if (!pci)
        return;
    int32_t tempC = 0;
    uint32_t fanRpm = 0;
    if (rdna4ReadThmFastFromCore(pci, &tempC, &fanRpm))
        (void)rdna4InjectThmStats(dict, tempC, fanRpm);
    pci->release();
}

static void rdna4StatsStop() {
    if (!gAccelLock || !gStatsCall)
        return;
    IOLockLock(gAccelLock);
    gStatsArmed = false;
    IOLockUnlock(gAccelLock);
    /*
     * Cancel outside gAccelLock so an in-flight tick can still acquire it and exit cleanly.
     * thread_call_cancel_wait() is not exported to third-party kexts on macOS 26, so this only
     * cancels pending invocations: a tick that was already dequeued can still run, and it does
     * nothing because gStatsArmed is false (it re-arms only under gAccelLock). The call itself
     * stays allocated for the next rdna4StatsStart().
     */
    (void)thread_call_cancel(gStatsCall);
}

static void rdna4StatsStart(IOGraphicsAccelerator2 *accel) {
    if (!accel || !gAccelLock || !gStatsCall)
        return;
    IOLockLock(gAccelLock);
    if (gAccelRunning && gAccelSelf == accel && !gStatsArmed) {
        gStatsArmed = true;
        uint64_t when = 0;
        clock_interval_to_deadline(2000, kMillisecondScale, &when);
        thread_call_enter_delayed(gStatsCall, when);
    }
    IOLockUnlock(gAccelLock);
}

static void rdna4StatsTickBody(void) {
    IOGraphicsAccelerator2 *accel = nullptr;
    IOService *pci = rdna4RetainProviderLockedCheck(&accel);
    if (!pci || !accel) {
        if (pci)   pci->release();
        if (accel) accel->release();
        return;
    }

    if (!accel->isInactive()) {
        int32_t tempC = 0;
        uint32_t fanRpm = 0;
        if (rdna4ReadThmFastFromCore(pci, &tempC, &fanRpm)) {
            OSObject *cur = accel->copyProperty("PerformanceStatistics");
            OSDictionary *cd = OSDynamicCast(OSDictionary, cur);
            OSDictionary *d = cd ? OSDictionary::withDictionary(cd, cd->getCount() + 2u)
                                 : OSDictionary::withCapacity(2u);
            if (cur)
                cur->release();
            if (d) {
                if (rdna4InjectThmStats(d, tempC, fanRpm)) {
                    /* Call IORegistryEntry::setProperty directly to avoid re-entering our hook */
                    accel->IORegistryEntry::setProperty("PerformanceStatistics", d);
                }
                d->release();
            }
        }
    }
    pci->release();
    accel->release();

    if (gAccelLock && gStatsCall) {
        IOLockLock(gAccelLock);
        if (gAccelRunning && gStatsArmed) {
            uint64_t when = 0;
            clock_interval_to_deadline(2000, kMillisecondScale, &when);
            thread_call_enter_delayed(gStatsCall, when);
        }
        IOLockUnlock(gAccelLock);
    }
}

/*
 * Thread-call entry point. gStatsInFlight lets teardown see whether a tick is executing, which it
 * needs because thread_call_cancel_wait() is not exported to third-party kexts on macOS 26.
 */
static void rdna4StatsTick(thread_call_param_t p0, thread_call_param_t p1) {
    (void)p0;
    (void)p1;
    __atomic_fetch_add(&gStatsInFlight, 1u, __ATOMIC_ACQ_REL);
    rdna4StatsTickBody();
    __atomic_fetch_sub(&gStatsInFlight, 1u, __ATOMIC_RELEASE);
}

static bool rdna4IsHeadless(IOService *pciProvider) {
    uint32_t headless = 0;
    if (PE_parse_boot_argn("rdna4_headless", &headless, sizeof(headless)) && headless != 0)
        return true;
    uint32_t fb = 1;
    if (PE_parse_boot_argn("rdna4_fb", &fb, sizeof(fb)) && fb == 0)
        return true;
    uint32_t forceHeadlessFb = 0;
    if (PE_parse_boot_argn("rdna4_fb_headless", &forceHeadlessFb, sizeof(forceHeadlessFb)) &&
        forceHeadlessFb != 0)
        return false;

    /* Check if sibling RDNA4Core auto-detected headless eGPU mode (no monitor connected) */
    if (IOService *coreSvc = rdna4RetainCoreService(pciProvider)) {
        bool coreHeadless = false;
        OSObject *prop = coreSvc->copyProperty("RDNA4Headless");
        if (prop) {
            coreHeadless = (prop == kOSBooleanTrue);
            prop->release();
        }
        coreSvc->release();
        if (coreHeadless)
            return true;
    }
    return false;
}

/* =========================================================================
 * Concrete Companion Subclasses
 * ========================================================================= */

/* 1. RDNA4SysMemory (concrete subclass of abstract IOAccelSysMemory, 408 B) */
class RDNA4SysMemory : public IOAccelSysMemory {
    OSDeclareDefaultStructors(RDNA4SysMemory)
public:
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4SysMemory) == 408, "RDNA4SysMemory size mismatch");
OSDefineMetaClassAndStructors(RDNA4SysMemory, IOAccelSysMemory)
void RDNA4SysMemory::rdna4Pad0() {}
void RDNA4SysMemory::rdna4Pad1() {}
void RDNA4SysMemory::rdna4Pad2() {}
void RDNA4SysMemory::rdna4Pad3() {}

/* 2. RDNA4ScanoutMemory (physical BAR0 scanout backing for display pipe, 272 B) */
class RDNA4ScanoutMemory : public IOAccelVidMemory {
    OSDeclareDefaultStructors(RDNA4ScanoutMemory)
public:
    long getPhysicalSegment(unsigned long long offset, unsigned long long *length) APPLE_KEXT_OVERRIDE;
    long allocPhysical() APPLE_KEXT_OVERRIDE;
    long deallocPhysical() APPLE_KEXT_OVERRIDE;
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4ScanoutMemory) == 272, "RDNA4ScanoutMemory size mismatch");
OSDefineMetaClassAndStructors(RDNA4ScanoutMemory, IOAccelVidMemory)
void RDNA4ScanoutMemory::rdna4Pad0() {}
void RDNA4ScanoutMemory::rdna4Pad1() {}
void RDNA4ScanoutMemory::rdna4Pad2() {}
void RDNA4ScanoutMemory::rdna4Pad3() {}

long RDNA4ScanoutMemory::getPhysicalSegment(unsigned long long offset, unsigned long long *length) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(this);
    uint64_t total = *reinterpret_cast<const uint64_t *>(b + 0x40);
    uint64_t phys  = *reinterpret_cast<const uint64_t *>(b + 0xc8);
    if (phys == 0 || offset >= total) {
        if (length) *length = 0;
        return 0;
    }
    if (length)
        *length = total - offset;
    return static_cast<long>(phys + offset);
}
long RDNA4ScanoutMemory::allocPhysical()   { return 1; }
long RDNA4ScanoutMemory::deallocPhysical() { return 1; }

/* 3. Custom RDNA4Resource2 pure virtuals (from generated/accel_stubs.inc) */
long RDNA4Resource2::rebuildPagingBuffer() { return 0; }

long RDNA4Resource2::getLevelOffset(unsigned char face, unsigned char level, int *pitchOut) {
    const uint8_t *r = reinterpret_cast<const uint8_t *>(this);
    if (pitchOut) {
        uint8_t base = r[0xae];
        uint32_t pitch = *reinterpret_cast<const uint32_t *>(r + 0xb8);
        unsigned shift = (level >= base) ? static_cast<unsigned>(level - base) : 0u;
        *pitchOut = static_cast<int>(shift < 31u ? (pitch >> shift) : 0u);
    }
    uint64_t sz = *reinterpret_cast<const uint64_t *>(r + 0xd0);
    return static_cast<long>(static_cast<uint64_t>(face) * sz);
}

long RDNA4Resource2::getBackingLevelOffset(unsigned char face, unsigned char level, int *pitchOut) {
    const uint8_t *r = reinterpret_cast<const uint8_t *>(this);
    if (pitchOut) {
        uint8_t base = r[0xae];
        uint32_t pitch = *reinterpret_cast<const uint32_t *>(r + 0xc0);
        unsigned shift = (level >= base) ? static_cast<unsigned>(level - base) : 0u;
        *pitchOut = static_cast<int>(shift < 31u ? (pitch >> shift) : 0u);
    }
    uint64_t sz = *reinterpret_cast<const uint64_t *>(r + 0xd0);
    return static_cast<long>(static_cast<uint64_t>(face) * sz);
}

long RDNA4Resource2::calculateIOSurfaceDeviceCacheVRAMBytes(unsigned long long *outBytes,
                                                            unsigned long long *outCount) {
    const uint64_t sz = *reinterpret_cast<const uint64_t *>(
        reinterpret_cast<const uint8_t *>(this) + 0xd0);
    if (outBytes) *outBytes = sz;
    if (outCount) *outCount = 1ULL;
    return static_cast<long>(sz);
}

long RDNA4Resource2::addToAperture() {
    const uint8_t *vm = *reinterpret_cast<uint8_t *const *>(
        reinterpret_cast<const uint8_t *>(this) + 0x88);
    if (!vm)
        return 0;
    uint64_t sz   = *reinterpret_cast<const uint64_t *>(vm + 0x40);
    uint64_t phys = *reinterpret_cast<const uint64_t *>(vm + 0xc8);
    return (sz != 0 && phys != 0) ? 1 : 0;
}

long RDNA4Resource2::removeFromAperture() { return 0; }
long RDNA4Resource2::getApertureMemoryDescriptor(unsigned long long *) { return 0; }

/* 4. Custom RDNA4MemoryMap pure virtuals (GPU page table handled by RDNA4Core) */
long RDNA4MemoryMap::commitIntoGPUPageTable()  { return 1; }
long RDNA4MemoryMap::updateGPUPageTable()      { return 1; }
long RDNA4MemoryMap::releaseFromGPUPageTable() { return 0; }

/* 5. RDNA4Task (concrete subclass of IOAccelTask, 600 B) */
class RDNA4Task : public IOAccelTask {
    OSDeclareDefaultStructors(RDNA4Task)
public:
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4Task) == 600, "RDNA4Task size mismatch");
OSDefineMetaClassAndStructors(RDNA4Task, IOAccelTask)
void RDNA4Task::rdna4Pad0() {}
void RDNA4Task::rdna4Pad1() {}
void RDNA4Task::rdna4Pad2() {}
void RDNA4Task::rdna4Pad3() {}

/* 6. RDNA4EventMachine (subclass of IOAccelEventMachineFast2, 3376 B) */
class RDNA4EventMachine : public IOAccelEventMachineFast2 {
    OSDeclareDefaultStructors(RDNA4EventMachine)
public:
    bool init(IOGraphicsAccelerator2 *accel, unsigned int count, int numStamps) APPLE_KEXT_OVERRIDE;
    unsigned int getStampOffset(int channel) APPLE_KEXT_OVERRIDE;
    bool checkGPUProgress() APPLE_KEXT_OVERRIDE;
    bool checkChannelProgress(int channel) APPLE_KEXT_OVERRIDE;
    void *eventTimeout(int channel) APPLE_KEXT_OVERRIDE;
    long writeStamp(int channel, vendevtCommandRec *rec, unsigned int value) APPLE_KEXT_OVERRIDE;
    long prepareBarrier(vendevtBarrierRec *barrier) APPLE_KEXT_OVERRIDE;
    long completeBarrier(vendevtBarrierRec *barrier) APPLE_KEXT_OVERRIDE;
    long writeBarrierElement(vendevtBarrierRec *barrier, int channel, unsigned int value) APPLE_KEXT_OVERRIDE;
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4EventMachine) == 3376, "RDNA4EventMachine size mismatch");
OSDefineMetaClassAndStructors(RDNA4EventMachine, IOAccelEventMachineFast2)
void RDNA4EventMachine::rdna4Pad0() {}
void RDNA4EventMachine::rdna4Pad1() {}
void RDNA4EventMachine::rdna4Pad2() {}
void RDNA4EventMachine::rdna4Pad3() {}

bool RDNA4EventMachine::init(IOGraphicsAccelerator2 *accel, unsigned int count, int /*numStamps*/) {
    IOBufferMemoryDescriptor *sd = rdna4GetStampDesc();
    void *st = sd ? sd->getBytesNoCopy() : nullptr;

    /* Pass 64 stamp channels (matching macOS device client selector 2 layout) */
    bool ok = IOAccelEventMachineFast2::init(accel, count, 64);
    if (ok && st)
        setStampBaseAddress(reinterpret_cast<volatile unsigned int *>(st));
    return ok;
}

unsigned int RDNA4EventMachine::getStampOffset(int channel) {
    if (channel < 0 || static_cast<uint32_t>(channel) >= kRDNA4MaxStampChannels)
        return 0u;
    return static_cast<unsigned int>(channel) * kRDNA4StampSlotStride;
}

bool RDNA4EventMachine::checkGPUProgress()             { return true; }
bool RDNA4EventMachine::checkChannelProgress(int)      { return true; }
void *RDNA4EventMachine::eventTimeout(int)             { return nullptr; }
long RDNA4EventMachine::writeStamp(int, vendevtCommandRec *, unsigned int) { return 0; }
long RDNA4EventMachine::prepareBarrier(vendevtBarrierRec *)                { return 0; }
long RDNA4EventMachine::completeBarrier(vendevtBarrierRec *)               { return 0; }
long RDNA4EventMachine::writeBarrierElement(vendevtBarrierRec *, int, unsigned int) { return 0; }

/* 7. RDNA4DisplayMachine (subclass of IOAccelDisplayMachine, 376 B) */
class RDNA4DisplayMachine : public IOAccelDisplayMachine {
    OSDeclareDefaultStructors(RDNA4DisplayMachine)
public:
    long displayModeWillChange() APPLE_KEXT_OVERRIDE;
    long displayModeDidChange() APPLE_KEXT_OVERRIDE;
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4DisplayMachine) == 376, "RDNA4DisplayMachine size mismatch");
OSDefineMetaClassAndStructors(RDNA4DisplayMachine, IOAccelDisplayMachine)
void RDNA4DisplayMachine::rdna4Pad0() {}
void RDNA4DisplayMachine::rdna4Pad1() {}
void RDNA4DisplayMachine::rdna4Pad2() {}
void RDNA4DisplayMachine::rdna4Pad3() {}

long RDNA4DisplayMachine::displayModeWillChange() { return 1; }

long RDNA4DisplayMachine::displayModeDidChange() {
    IOGraphicsAccelerator2 *accel = nullptr;
    if (gAccelLock) {
        IOLockLock(gAccelLock);
        if (gAccelRunning && gAccelSelf) {
            accel = gAccelSelf;
            accel->retain();
        }
        IOLockUnlock(gAccelLock);
    }
    if (accel) {
        if (!accel->isInactive())
            _ZN22IOGraphicsAccelerator217enableAcceleratorEv(accel);
        accel->release();
    }
    return 1;
}

/* 8. RDNA4DisplayPipe (subclass of IOAccelDisplayPipe, 792 B) */
class RDNA4DisplayPipe : public IOAccelDisplayPipe {
    OSDeclareDefaultStructors(RDNA4DisplayPipe)
public:
    bool init(IOGraphicsAccelerator2 *accel, IOAccelDisplayMachine *machine,
              IOFramebuffer *fb, unsigned int index) APPLE_KEXT_OVERRIDE;
    long initFramebufferResource(unsigned int index, IOAccelResource2 *res) APPLE_KEXT_OVERRIDE;
    long destroyFramebufferResource(unsigned int index, IOAccelResource2 *res) APPLE_KEXT_OVERRIDE;
    long validateTransaction(IOAccelDisplayPipeTransaction2 *tx) APPLE_KEXT_OVERRIDE;
    long performTransaction(IOAccelDisplayPipeTransaction2 *tx) APPLE_KEXT_OVERRIDE;
    bool isTransactionComplete(IOAccelDisplayPipeTransaction2 *tx) APPLE_KEXT_OVERRIDE;
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
};
static_assert(sizeof(RDNA4DisplayPipe) == 792, "RDNA4DisplayPipe size mismatch");
OSDefineMetaClassAndStructors(RDNA4DisplayPipe, IOAccelDisplayPipe)
void RDNA4DisplayPipe::rdna4Pad0() {}
void RDNA4DisplayPipe::rdna4Pad1() {}
void RDNA4DisplayPipe::rdna4Pad2() {}
void RDNA4DisplayPipe::rdna4Pad3() {}

static uint8_t *rdna4MapScanoutLocked(uint64_t phys, uint64_t bytes) {
    if (!gScanoutActive || phys == 0 || bytes == 0)
        return nullptr;
    if (gScanoutMap && (gScanoutMapPhys != phys || gScanoutMapBytes != bytes)) {
        gScanoutMap->release();
        gScanoutMap      = nullptr;
        gScanoutMapPhys  = 0;
        gScanoutMapBytes = 0;
    }
    if (!gScanoutMap) {
        IOMemoryDescriptor *md = IOMemoryDescriptor::withPhysicalAddress(
            static_cast<IOPhysicalAddress>(phys),
            static_cast<IOByteCount>(bytes),
            kIODirectionInOut);
        if (!md)
            return nullptr;
        IOMemoryMap *m = md->map(kIOMapWriteCombineCache);
        md->release();
        if (!m)
            return nullptr;
        if (m->getLength() < bytes) {
            m->release();
            return nullptr;
        }
        gScanoutMap      = m;
        gScanoutMapPhys  = phys;
        gScanoutMapBytes = bytes;
    }
    return gScanoutMap ? reinterpret_cast<uint8_t *>(gScanoutMap->getVirtualAddress()) : nullptr;
}

bool RDNA4DisplayPipe::init(IOGraphicsAccelerator2 *accel,
                            IOAccelDisplayMachine *machine,
                            IOFramebuffer *fb,
                            unsigned int index) {
    if (!IOAccelDisplayPipe::init(accel, machine, fb, index))
        return false;
    if (fb && gAccelLock) {
        IOLockLock(gAccelLock);
        if (gAccelRunning && !gFramebuffer) {
            fb->retain();
            gFramebuffer = fb;
        }
        IOLockUnlock(gAccelLock);
    }
    return true;
}

long RDNA4DisplayPipe::initFramebufferResource(unsigned int /*index*/, IOAccelResource2 *res) {
    IOGraphicsAccelerator2 *accel = nullptr;
    IOService *pci = rdna4RetainProviderLockedCheck(&accel);
    if (!pci || !accel) {
        if (pci)   pci->release();
        if (accel) accel->release();
        return 0;
    }

    uint64_t phys = 0, stride = 0, height = 0, scanoutSize = 0;
    bool ok = rdna4ProvNumber(pci, "RDNA4ScanoutPhys", &phys) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutStride", &stride) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutHeight", &height) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutSize", &scanoutSize) &&
              phys != 0 && stride != 0 && height != 0 && scanoutSize != 0;
    pci->release();
    if (!ok) {
        accel->release();
        return 0;
    }

    if (stride > UINT64_MAX / height) {
        accel->release();
        return 0;
    }
    uint64_t bytes = stride * height;
    if (scanoutSize < bytes) {
        accel->release();
        return 0;
    }

    RDNA4ScanoutMemory *mem = OSTypeAlloc(RDNA4ScanoutMemory);
    if (!mem) {
        accel->release();
        return 0;
    }

    mem->init(accel, nullptr, res, bytes, nullptr);
    accel->release();
    uint8_t *raw = reinterpret_cast<uint8_t *>(mem);
    *reinterpret_cast<uint64_t *>(raw + 0x40) = bytes;
    *reinterpret_cast<uint64_t *>(raw + 0xc8) = phys;
    return reinterpret_cast<long>(mem);
}

long RDNA4DisplayPipe::destroyFramebufferResource(unsigned int index, IOAccelResource2 *res) {
    return IOAccelDisplayPipe::destroyFramebufferResource(index, res);
}

long RDNA4DisplayPipe::validateTransaction(IOAccelDisplayPipeTransaction2 *) { return 0; }
bool RDNA4DisplayPipe::isTransactionComplete(IOAccelDisplayPipeTransaction2 *) { return true; }

long RDNA4DisplayPipe::performTransaction(IOAccelDisplayPipeTransaction2 *tx) {
    if (!tx || !gXferLock)
        return 0;

    IOService *pci = rdna4RetainProviderLockedCheck();
    if (!pci)
        return 0;

    void *surfPtr = tx->getPlaneIOSurface(0, 0);
    if (!surfPtr) {
        pci->release();
        return 0;
    }

    uint64_t phys = 0, stride = 0, width = 0, height = 0, scanoutSize = 0;
    bool ok = rdna4ProvNumber(pci, "RDNA4ScanoutPhys", &phys) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutStride", &stride) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutWidth", &width) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutHeight", &height) &&
              rdna4ProvNumber(pci, "RDNA4ScanoutSize", &scanoutSize) &&
              phys != 0 && stride != 0 && width != 0 && height != 0 && scanoutSize != 0;
    pci->release();
    if (!ok)
        return 0;

    if (stride > UINT64_MAX / height)
        return 0;
    const uint64_t dstBytes = stride * height;
    if (scanoutSize < dstBytes)
        return 0;

    IOSurface *surf = static_cast<IOSurface *>(surfPtr);
    uint32_t sw = surf->getWidth();
    uint32_t sh = surf->getHeight();
    uint32_t sp = surf->getBytesPerRow();
    uint32_t pf = surf->getPixelFormat();
    if (pf != 0x42475241u /* 'BGRA' */ || sw != width || sh != height ||
        static_cast<uint64_t>(sp) < static_cast<uint64_t>(sw) * 4ULL) {
        return 0;
    }

    const size_t copyBytes = (sp < stride) ? static_cast<size_t>(sp) : static_cast<size_t>(stride);
    if (static_cast<uint64_t>(sp) > UINT64_MAX / height)
        return 0;
    const uint64_t reqSrcBytes = (height - 1ULL) * static_cast<uint64_t>(sp) +
                                 static_cast<uint64_t>(copyBytes);

    IOMemoryDescriptor *md = surf->getMemoryDescriptor();
    if (!md)
        return 0;

    IOLockLock(gXferLock);
    uint8_t *dst = rdna4MapScanoutLocked(phys, dstBytes);
    if (dst) {
        IOReturn pr = md->prepare();
        IOMemoryMap *srcMap = (pr == kIOReturnSuccess) ? md->map(kIOMapReadOnly) : nullptr;
        if (srcMap && srcMap->getLength() >= reqSrcBytes) {
            const uint8_t *src = reinterpret_cast<const uint8_t *>(srcMap->getVirtualAddress());
            if (src) {
                for (uint64_t y = 0; y < height; y++)
                    memcpy(dst + y * stride, src + y * static_cast<uint64_t>(sp), copyBytes);
                __sync_synchronize();
            }
        }
        if (srcMap)
            srcMap->release();
        if (pr == kIOReturnSuccess)
            md->complete();
    }
    IOLockUnlock(gXferLock);
    return 0;
}

/* =========================================================================
 * RDNA4Accel : public IOGraphicsAccelerator2
 * ========================================================================= */
class RDNA4Accel : public IOGraphicsAccelerator2 {
    OSDeclareDefaultStructors(RDNA4Accel)

private:
    static void *allocFamilyByName(const char *clsName);
    void        *createTaskInternal(unsigned int numAllocators);
    void         publishAcceleratorProperties(IOService *provider);

public:
    IOService *probe(IOService *provider, SInt32 *score) APPLE_KEXT_OVERRIDE;
    bool       start(IOService *provider) APPLE_KEXT_OVERRIDE;
    bool       willTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE;
    void       stop(IOService *provider) APPLE_KEXT_OVERRIDE;
    virtual IOReturn message(UInt32 type, IOService *provider, void *argument = 0) APPLE_KEXT_OVERRIDE;
    using IORegistryEntry::setProperty;
    bool       setProperty(const OSSymbol *aKey, OSObject *anObject) APPLE_KEXT_OVERRIDE;
    bool       setProperty(const OSString *aKey, OSObject *anObject) APPLE_KEXT_OVERRIDE;
    bool       setProperty(const char *aKey, OSObject *anObject) APPLE_KEXT_OVERRIDE;
    IOReturn   newUserClient(task_t owningTask,
                             void *securityID,
                             UInt32 type,
                             OSDictionary *properties,
                             IOUserClient **handler) APPLE_KEXT_OVERRIDE;

    /* Override non-pure newDisplayPipe (slot 329) so IOAcceleratorFamily2 uses RDNA4DisplayPipe */
    void *newDisplayPipe() APPLE_KEXT_OVERRIDE;

    /* All 17 pure virtual methods of IOGraphicsAccelerator2 (macOS 26.7.3) */
    void *getStampMemory(unsigned int *size) APPLE_KEXT_OVERRIDE;
    void *newEventMachine() APPLE_KEXT_OVERRIDE;
    void *createUserGPUTask() APPLE_KEXT_OVERRIDE;
    void  populateAccelConfig(IOAccelConfig *cfg) APPLE_KEXT_OVERRIDE;
    bool  configureDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    bool  teardownDevice(IOPCIDevice *pci) APPLE_KEXT_OVERRIDE;
    void *createKernelGPUTask() APPLE_KEXT_OVERRIDE;
    void *newDisplayMachine() APPLE_KEXT_OVERRIDE;
    void *newGLContext() APPLE_KEXT_OVERRIDE;
    void *newCLContext() APPLE_KEXT_OVERRIDE;
    void *newSurface() APPLE_KEXT_OVERRIDE;
    void *new2DContext() APPLE_KEXT_OVERRIDE;
    void *newVideoContext() APPLE_KEXT_OVERRIDE;
    void *newSysMemory() APPLE_KEXT_OVERRIDE;
    void *newVidMemory() APPLE_KEXT_OVERRIDE;
    void *newResource() APPLE_KEXT_OVERRIDE;
    void *newMemoryMap() APPLE_KEXT_OVERRIDE;

    /* Vtable padding slots (satisfies kxld subclass vtable length guard) */
    virtual void rdna4Pad0();
    virtual void rdna4Pad1();
    virtual void rdna4Pad2();
    virtual void rdna4Pad3();
    virtual void rdna4Pad4();
    virtual void rdna4Pad5();
    virtual void rdna4Pad6();
    virtual void rdna4Pad7();
};

static_assert(sizeof(RDNA4Accel) == sizeof(IOGraphicsAccelerator2),
              "RDNA4Accel must preserve IOGraphicsAccelerator2 object size");

OSDefineMetaClassAndStructors(RDNA4Accel, IOGraphicsAccelerator2)

void RDNA4Accel::rdna4Pad0() {}
void RDNA4Accel::rdna4Pad1() {}
void RDNA4Accel::rdna4Pad2() {}
void RDNA4Accel::rdna4Pad3() {}
void RDNA4Accel::rdna4Pad4() {}
void RDNA4Accel::rdna4Pad5() {}
void RDNA4Accel::rdna4Pad6() {}
void RDNA4Accel::rdna4Pad7() {}

void *RDNA4Accel::allocFamilyByName(const char *clsName) {
    const OSSymbol *sym = OSSymbol::withCString(clsName);
    const OSMetaClass *mc = sym ? OSMetaClass::getMetaClassWithName(sym) : nullptr;
    if (sym)
        sym->release();
    return mc ? mc->alloc() : nullptr;
}

static uintptr_t rdna4LayoutAnchor() {
    return reinterpret_cast<uintptr_t>(&rdna4LayoutAnchor);
}

/*
 * Lightweight runtime OSMetaClass size & vtable safety gate (fail closed if a
 * future macOS point update shifts IOAcceleratorFamily2 class sizes or slots).
 */
static bool rdna4LayoutGate(const RDNA4Accel *self) {
    if (gLayoutGateState != 0)
        return gLayoutGateState == 1;

    static const struct {
        const char *name;
        uint32_t    expectedSize;
    } kExpectedClasses[] = {
        { "IOGraphicsAccelerator2",   static_cast<uint32_t>(sizeof(IOGraphicsAccelerator2)) },
        { "IOAccelDisplayPipe",       static_cast<uint32_t>(sizeof(IOAccelDisplayPipe)) },
        { "IOAccelDisplayMachine",    static_cast<uint32_t>(sizeof(IOAccelDisplayMachine)) },
        { "IOAccelEventMachineFast2", static_cast<uint32_t>(sizeof(IOAccelEventMachineFast2)) },
        { "IOAccelTask",              static_cast<uint32_t>(sizeof(IOAccelTask)) },
        { "IOAccelMemory",            static_cast<uint32_t>(sizeof(IOAccelMemory)) },
        { "IOAccelSysMemory",         static_cast<uint32_t>(sizeof(IOAccelSysMemory)) },
        { "IOAccelVidMemory",         static_cast<uint32_t>(sizeof(IOAccelVidMemory)) },
        { "IOAccelResource2",         static_cast<uint32_t>(sizeof(IOAccelResource2)) },
        { "IOAccelMemoryMap",         static_cast<uint32_t>(sizeof(IOAccelMemoryMap)) },
        { "IOAccelSubmitter2",        static_cast<uint32_t>(sizeof(IOAccelSubmitter2)) },
        { "IOAccelContext2",          static_cast<uint32_t>(sizeof(IOAccelContext2)) },
        { "IOAccelGLContext2",        static_cast<uint32_t>(sizeof(IOAccelGLContext2)) },
        { "IOAccel2DContext2",        static_cast<uint32_t>(sizeof(IOAccel2DContext2)) },
        { "IOAccelSurface",           static_cast<uint32_t>(sizeof(IOAccelSurface)) },
    };

    bool ok = true;
    for (size_t i = 0; i < sizeof(kExpectedClasses) / sizeof(kExpectedClasses[0]); i++) {
        const OSSymbol *sym = OSSymbol::withCString(kExpectedClasses[i].name);
        const OSMetaClass *mc = sym ? OSMetaClass::getMetaClassWithName(sym) : nullptr;
        if (sym)
            sym->release();
        uint32_t actual = mc ? static_cast<uint32_t>(mc->getClassSize()) : 0u;
        if (!mc || actual != kExpectedClasses[i].expectedSize) {
            IOLog("RDNA4Accel: ABI layout gate FAIL for %s (live size=%u, expected=%u)\n",
                  kExpectedClasses[i].name, actual, kExpectedClasses[i].expectedSize);
            ok = false;
            break;
        }
    }

    if (ok && self) {
        const OSMetaClass *ownMeta = self->getMetaClass();
        if (!ownMeta || static_cast<uint32_t>(ownMeta->getClassSize()) != sizeof(RDNA4Accel)) {
            IOLog("RDNA4Accel: ABI layout gate FAIL for RDNA4Accel own size\n");
            ok = false;
        }
    }

    if (ok && self) {
        const uintptr_t *vt = *reinterpret_cast<const uintptr_t *const *>(self);
        const uintptr_t anchor = rdna4LayoutAnchor();
        uintptr_t lo = 0, hi = 0;
        const uintptr_t kAddr = static_cast<uintptr_t>(kmod_info.address);
        const uintptr_t kSize = static_cast<uintptr_t>(kmod_info.size);
        if (kAddr != 0 && kSize != 0 && kAddr <= UINTPTR_MAX - kSize &&
            anchor >= kAddr && anchor < kAddr + kSize) {
            lo = kAddr;
            hi = kAddr + kSize;
        } else {
            const uintptr_t kFallbackSpan = 512ULL * 1024ULL;
            lo = (anchor > kFallbackSpan) ? (anchor - kFallbackSpan) : 0;
            hi = (anchor <= UINTPTR_MAX - kFallbackSpan) ? (anchor + kFallbackSpan) : UINTPTR_MAX;
        }

        /* Overridden RDNA4Accel slots must reside inside our kext text window */
        static const uint32_t kOurSlots[] = { 271u, 273u, 307u, 310u, 312u, 329u, 337u };
        /* Inherited family slots must be patched outside our kext (in IOAcceleratorFamily2) */
        static const uint32_t kFamSlots[] = { 266u, 268u, 322u };

        if (!vt) {
            ok = false;
        } else {
            for (size_t i = 0; i < sizeof(kOurSlots) / sizeof(kOurSlots[0]); i++) {
                uintptr_t fn = vt[kOurSlots[i]];
                if (fn < lo || fn >= hi) {
                    IOLog("RDNA4Accel: ABI vtable gate FAIL (own slot %u = 0x%lx outside [0x%lx, 0x%lx))\n",
                          kOurSlots[i], (unsigned long)fn, (unsigned long)lo, (unsigned long)hi);
                    ok = false;
                    break;
                }
            }
            for (size_t i = 0; ok && i < sizeof(kFamSlots) / sizeof(kFamSlots[0]); i++) {
                uintptr_t fn = vt[kFamSlots[i]];
                if (fn == 0 || (fn >= lo && fn < hi)) {
                    IOLog("RDNA4Accel: ABI vtable gate FAIL (family slot %u = 0x%lx invalid)\n",
                          kFamSlots[i], (unsigned long)fn);
                    ok = false;
                    break;
                }
            }
        }
    }

    if (ok)
        IOLog("RDNA4Accel: ABI layout gate PASS (15 family classes + vtable verified)\n");

    OSCompareAndSwap(0, ok ? 1 : 2, &gLayoutGateState);
    return gLayoutGateState == 1;
}

IOService *RDNA4Accel::probe(IOService *provider, SInt32 *score) {
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci)
        return nullptr;

    uint32_t enableCore = 1;
    if (PE_parse_boot_argn("rdna4_enable", &enableCore, sizeof(enableCore)) && enableCore == 0)
        return nullptr;

    uint32_t enableAccel = 1;
    if (PE_parse_boot_argn("rdna4_accel", &enableAccel, sizeof(enableAccel)) && enableAccel == 0)
        return nullptr;

    uint32_t safeMode = 0;
    if (PE_parse_boot_argn("-rdna4_safe", &safeMode, sizeof(safeMode)))
        return nullptr;

    if (!rdna4LayoutGate(this))
        return nullptr;

    if (score)
        *score = 200;
    return IOService::probe(provider, score);
}

void RDNA4Accel::publishAcceleratorProperties(IOService *provider) {
    uint64_t vramMB = 16384ULL;
    if (!rdna4ProvNumber(provider, "VRAM,totalMB", &vramMB) || vramMB == 0)
        vramMB = 16384ULL;

    setProperty("MetalPluginName", "RDNA4MTLDriver");
    setProperty("MetalPluginClassName", "RDNA4MTLDevice");
    setProperty("IOGLBundleName", "AppleMetalOpenGLRenderer");
    setProperty("VRAM,totalMB", vramMB, 32);
    setProperty("AccelCaps", 15ULL, 32);
    setProperty("IOAccelRevision", 2ULL, 32);
    setProperty("Removable", true);
    setProperty("IOPCITunnelCompatible", true);

    if (OSDictionary *plugins = OSDictionary::withCapacity(1)) {
        if (OSString *s = OSString::withCString("IOAccelerator2D.plugin")) {
            plugins->setObject("ACCF0000-0000-0000-0000-000a2789904e", s);
            s->release();
        }
        setProperty("IOCFPlugInTypes", plugins);
        plugins->release();
    }

    if (!rdna4IsHeadless(provider)) {
        if (OSDictionary *pipeCaps = OSDictionary::withCapacity(2)) {
            pipeCaps->setObject("DisplayPipeSupported", kOSBooleanTrue);
            pipeCaps->setObject("TransactionsSupported", kOSBooleanTrue);
            setProperty("IOAccelDisplayPipeCapabilities", pipeCaps);
            pipeCaps->release();
        }
    } else {
        /* Clear Info.plist default so headless eGPU does not advertise a display pipe */
        removeProperty("IOAccelDisplayPipeCapabilities");
    }
}

bool RDNA4Accel::start(IOService *provider) {
    if (!provider)
        return false;

    if (!gAccelLock || !gXferLock) {
        if (rdna4_accel_module_start(nullptr, nullptr) != KERN_SUCCESS)
            return false;
    }

    IOService *oldPci = nullptr;
    IOLockLock(gAccelLock);
    provider->retain();
    oldPci        = gProviderPCI;
    gProviderPCI  = provider;
    gAccelSelf    = this;
    gAccelRunning = true;
    IOLockUnlock(gAccelLock);
    if (oldPci)
        oldPci->release();

    IOLockLock(gXferLock);
    gScanoutActive = true;
    IOLockUnlock(gXferLock);

    if (!IOGraphicsAccelerator2::start(provider)) {
        IOLog("RDNA4Accel: IOGraphicsAccelerator2::start failed\n");
        rdna4QuiesceScanout();
        IOFramebuffer *oldFb = nullptr;
        IOService *dropPci   = nullptr;
        IOLockLock(gAccelLock);
        if (gAccelSelf == this) {
            gAccelRunning = false;
            gAccelSelf    = nullptr;
            dropPci       = gProviderPCI;
            gProviderPCI  = nullptr;
            oldFb         = gFramebuffer;
            gFramebuffer  = nullptr;
        }
        IOLockUnlock(gAccelLock);
        if (oldFb)   oldFb->release();
        if (dropPci) dropPci->release();
        return false;
    }

    publishAcceleratorProperties(provider);
    _ZN22IOGraphicsAccelerator217enableAcceleratorEv(this);
    registerService();
    rdna4StatsStart(this);
    IOLog("RDNA4Accel: started & registered for macOS 26.7.3 Metal/WindowServer\n");
    return true;
}

bool RDNA4Accel::willTerminate(IOService *provider, IOOptionBits options) {
    if (gAccelLock) {
        IOLockLock(gAccelLock);
        if (gAccelSelf == this)
            gAccelRunning = false;
        IOLockUnlock(gAccelLock);
    }
    rdna4StatsStop();
    rdna4QuiesceScanout();
    return IOService::willTerminate(provider, options);
}

void RDNA4Accel::stop(IOService *provider) {
    if (gAccelLock) {
        IOLockLock(gAccelLock);
        if (gAccelSelf == this)
            gAccelRunning = false;
        IOLockUnlock(gAccelLock);
    }
    rdna4StatsStop();
    rdna4QuiesceScanout();

    IOGraphicsAccelerator2::stop(provider);

    /* Ensure no late BAR0 mapping survived IOGraphicsAccelerator2::stop() */
    rdna4QuiesceScanout();

    IOFramebuffer *oldFb = nullptr;
    IOService *oldPci    = nullptr;
    if (gAccelLock) {
        IOLockLock(gAccelLock);
        if (gAccelSelf == this) {
            gAccelSelf   = nullptr;
            oldPci       = gProviderPCI;
            gProviderPCI = nullptr;
            oldFb        = gFramebuffer;
            gFramebuffer = nullptr;
        }
        IOLockUnlock(gAccelLock);
    }
    if (oldFb)  oldFb->release();
    if (oldPci) oldPci->release();
}

IOReturn RDNA4Accel::message(UInt32 type, IOService *provider, void *argument) {
    /*
     * Intercept AppleGPUWrangler eGPU SafeEject (0xe0016003, sent when
     * (g_gpuw_flags & 0x300) == 0x100) so IOGraphicsAccelerator2 does not set
     * SafeEjectRequested = true or mark the accelerator offline.
     */
    if (type == 0xe0016003u) {
        IOLog("RDNA4Accel: ignoring AppleGPUWrangler SafeEject (0xe0016003) on eGPU\n");
        return kIOReturnSuccess;
    }

    return _ZN22IOGraphicsAccelerator27messageEjP9IOServicePv(this, type, provider, argument);
}

bool RDNA4Accel::setProperty(const OSSymbol *aKey, OSObject *anObject) {
    if (aKey)
        rdna4StatsAugmentIfPerfDict(aKey->getCStringNoCopy(), anObject);
    return IORegistryEntry::setProperty(aKey, anObject);
}

bool RDNA4Accel::setProperty(const OSString *aKey, OSObject *anObject) {
    if (aKey)
        rdna4StatsAugmentIfPerfDict(aKey->getCStringNoCopy(), anObject);
    return IORegistryEntry::setProperty(aKey, anObject);
}

bool RDNA4Accel::setProperty(const char *aKey, OSObject *anObject) {
    rdna4StatsAugmentIfPerfDict(aKey, anObject);
    return IORegistryEntry::setProperty(aKey, anObject);
}

IOReturn RDNA4Accel::newUserClient(task_t owningTask,
                                   void *securityID,
                                   UInt32 type,
                                   OSDictionary *properties,
                                   IOUserClient **handler) {
    /*
     * Sandbox-friendly proxy: allow Metal plugin & WindowServer processes
     * (sandboxed to iokit-connection "IOAccelerator") to open RDNA4Core's
     * RDNA4UserClient by requesting type == RDNA4_UAPI_MAGIC ("RD44").
     *
     * Route-based security: pass type == RDNA4_UAPI_MAGIC (not 0) to
     * RDNA4Core::newUserClient and tag the returned client with
     * RDNA4AccelProxy=true so RDNA4UserClient unconditionally blocks
     * privileged admin/FW/reset/SMU-mutation selectors on accel-proxied clients.
     */
    if (type == RDNA4_UAPI_MAGIC) {
        if (!handler)
            return kIOReturnBadArgument;
        if (isInactive())
            return kIOReturnNotReady;

        IOService *pci = rdna4RetainProviderLockedCheck();
        if (!pci)
            return kIOReturnNotReady;

        IOService *coreSvc = rdna4RetainCoreService(pci);
        pci->release();

        if (!coreSvc)
            return kIOReturnNotReady;

        IOUserClient *uc = nullptr;
        IOReturn r = coreSvc->newUserClient(owningTask, securityID,
                                            RDNA4_UAPI_MAGIC, properties, &uc);
        if (r == kIOReturnSuccess && uc) {
            uc->setProperty("RDNA4AccelProxy", kOSBooleanTrue);
            if (isInactive() || !uc->attach(this)) {
                uc->terminate();
                uc->release();
                coreSvc->release();
                return kIOReturnNotReady;
            }
            uc->detach(coreSvc);
            *handler = uc;
        }
        coreSvc->release();
        return r;
    }

    /* Delegate all standard IOAccelerator client types to IOGraphicsAccelerator2 */
    return IOService::newUserClient(owningTask, securityID, type, properties, handler);
}

/* =========================================================================
 * All 17 Pure Virtual Implementations of IOGraphicsAccelerator2
 * ========================================================================= */

void *RDNA4Accel::getStampMemory(unsigned int *size) {
    IOBufferMemoryDescriptor *d = rdna4GetStampDesc();
    if (size)
        *size = kRDNA4StampReportedBytes;
    return d;
}

void *RDNA4Accel::newEventMachine() {
    return OSTypeAlloc(RDNA4EventMachine);
}

void *RDNA4Accel::createTaskInternal(unsigned int numAllocators) {
    if (numAllocators == 0u || numAllocators > 4u)
        return nullptr;

    RDNA4Task *taskObj = OSTypeAlloc(RDNA4Task);
    if (!taskObj)
        return nullptr;

    IORangeAllocator *allocs[4] = { nullptr, nullptr, nullptr, nullptr };
    for (unsigned int i = 0; i < numAllocators; i++) {
        allocs[i] = IORangeAllocator::withRange((1ULL << 40) - 1ULL, 0x1000u, 0u, 0u);
        if (!allocs[i]) {
            for (unsigned int j = 0; j < i; j++)
                allocs[j]->release();
            taskObj->release();
            return nullptr;
        }
        /* Reserve bottom 1 MiB so GPUVA 0 is never treated as a valid allocation */
        allocs[i]->allocateRange(0ULL, 0x100000ULL);
    }

    if (!taskObj->init(this, numAllocators, allocs)) {
        for (unsigned int i = 0; i < numAllocators; i++)
            allocs[i]->release();
        taskObj->release();
        return nullptr;
    }
    return taskObj;
}

void *RDNA4Accel::createUserGPUTask() {
    return createTaskInternal(1u);
}

void *RDNA4Accel::createKernelGPUTask() {
    return createTaskInternal(4u);
}

void RDNA4Accel::populateAccelConfig(IOAccelConfig *cfg) {
    if (!cfg)
        return;

    /*
     * Populate IOAccelConfig on top of IOGraphicsAccelerator2::initializeConfigStructure()
     * defaults (NEVER memset cfg — IOSurfaceRoot::updateLimits() latches +0x30/+0x32/
     * +0x4c/+0x50/+0x54 system-wide for the entire boot).
     */
    static const char kRDNA4AccelName[] = "RDNA4 Accelerator";
    static constexpr uint32_t kSurfaceRowAlignMask = 0xFFu; /* 256-byte GFX12 linear pitch */

    uint8_t *c = reinterpret_cast<uint8_t *>(cfg);
    *reinterpret_cast<const char **>(c + 0x00) = kRDNA4AccelName;
    *reinterpret_cast<uint32_t *>(c + 0x0c)    = 15u;          /* AccelCaps */
    *reinterpret_cast<uint32_t *>(c + 0x18)    = 8u;           /* Max channels */
    *reinterpret_cast<uint32_t *>(c + 0x28)    = 1u;
    *reinterpret_cast<uint32_t *>(c + 0x30)    = 0x40004000u;  /* 16384x16384 max texture */
    *reinterpret_cast<uint32_t *>(c + 0x34)    = 0x8000u;
    *reinterpret_cast<uint32_t *>(c + 0x38)    = 0x8000u;
    c[0x44] = 0u;
    c[0x46] = 1u;

    /* Type-4 display-pipe user client enable: 0 when headless eGPU, 1 with live display */
    IOService *pci = rdna4RetainProviderLockedCheck();
    const bool headless = rdna4IsHeadless(pci);
    if (pci)
        pci->release();
    c[0x47] = headless ? 0u : 1u;

    /*
     * Preserve family defaults while ORing 0xFF (256B) into +0x4c (kIOSurfaceBytesPerRow)
     * and +0x50 (kIOSurfacePlaneBase) so IOSurfaceRoot allocates 256-byte row-aligned
     * surfaces compatible with GFX12/RADV zero-copy linear image binding.
     */
    uint32_t lim48 = *reinterpret_cast<const uint32_t *>(c + 0x48);
    uint32_t lim4c = *reinterpret_cast<const uint32_t *>(c + 0x4c);
    uint32_t lim50 = *reinterpret_cast<const uint32_t *>(c + 0x50);
    uint32_t lim54 = *reinterpret_cast<const uint32_t *>(c + 0x54);
    if (lim48 == 0u) lim48 = 0x0000000Fu;
    lim4c |= kSurfaceRowAlignMask;
    lim50 |= kSurfaceRowAlignMask;
    if (lim54 == 0u) lim54 = 0x7FFFFFFFu;
    *reinterpret_cast<uint32_t *>(c + 0x48) = lim48;
    *reinterpret_cast<uint32_t *>(c + 0x4c) = lim4c;
    *reinterpret_cast<uint32_t *>(c + 0x50) = lim50;
    *reinterpret_cast<uint32_t *>(c + 0x54) = lim54;

    *reinterpret_cast<uint64_t *>(c + 0x58) = 0x0000000C00000000ULL;
    *reinterpret_cast<uint32_t *>(c + 0x64) = 0x4Bu;
}

bool RDNA4Accel::configureDevice(IOPCIDevice *pci) {
    if (!pci)
        return false;
    uint16_t vendor = pci->configRead16(kIOPCIConfigVendorID);
    return (vendor == 0x1002u);
}

bool RDNA4Accel::teardownDevice(IOPCIDevice * /*pci*/) {
    return true;
}

void *RDNA4Accel::newDisplayMachine() {
    return OSTypeAlloc(RDNA4DisplayMachine);
}

void *RDNA4Accel::newDisplayPipe() {
    return OSTypeAlloc(RDNA4DisplayPipe);
}

void *RDNA4Accel::newGLContext() {
    return OSTypeAlloc(RDNA4GLContext2);
}

void *RDNA4Accel::newCLContext() {
    return allocFamilyByName("IOAccelCLContext2");
}

void *RDNA4Accel::newSurface() {
    return OSTypeAlloc(RDNA4Surface);
}

void *RDNA4Accel::new2DContext() {
    return OSTypeAlloc(RDNA42DContext2);
}

void *RDNA4Accel::newVideoContext() {
    return allocFamilyByName("IOAccelVideoContext2");
}

void *RDNA4Accel::newSysMemory() {
    return OSTypeAlloc(RDNA4SysMemory);
}

void *RDNA4Accel::newVidMemory() {
    return OSTypeAlloc(RDNA4VidMemory);
}

void *RDNA4Accel::newResource() {
    return OSTypeAlloc(RDNA4Resource2);
}

void *RDNA4Accel::newMemoryMap() {
    return OSTypeAlloc(RDNA4MemoryMap);
}
