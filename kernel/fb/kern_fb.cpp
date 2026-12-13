/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * RDNA4FB.kext — AuxKC IOFramebuffer driver for AMD Radeon RX 9060 XT (Navi 44 / DCN 4.0.1).
 *
 * Lives in a separate AuxKC kext because com.apple.iokit.IOGraphicsFamily resides in
 * SystemKernelExtensions.kc rather than BootKernelExtensions.kc. Matches the published
 * RDNA4Core provider node when RDNA4EnableFB = true.
 */

#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOWorkLoop.h>
#include <IOKit/IOTimerEventSource.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/graphics/IOGraphicsInterfaceTypes.h>
#include <kern/thread.h>
#include <pexpert/pexpert.h>
#include <string.h>

#include "rdna4_device.h"

static constexpr uint32_t kRDNA4FBMaxVblRegs   = 4u;
static constexpr uint32_t kRDNA4FBCursorMaxDim = 128u;
static constexpr uintptr_t kRDNA4FBVblHandleBase  = 0x100u;
static constexpr uintptr_t kRDNA4FBConnHandle     = 0x200u;

class RDNA4Framebuffer : public IOFramebuffer {
    OSDeclareDefaultStructors(RDNA4Framebuffer)

private:
    struct VblRegistration {
        IOFBInterruptProc proc;
        OSObject         *target;
        void             *ref;
        bool              enabled;
    };

    uint64_t                   mScanoutPhys {0};
    uint64_t                   mScanoutSize {0};
    uint64_t                   mVramBarPhys {0};
    uint64_t                   mVramBarSize {0};
    uint32_t                   mWidth       {1920u};
    uint32_t                   mHeight      {1080u};
    uint32_t                   mStride      {7680u};
    uint32_t                   mRefreshHz   {60u};
    uint32_t                   mDisplayPipe {0u};
    bool                       mHeadless    {false};
    bool                       mHwCursor    {false};

    struct rdna4_display_mode  mModes[RDNA4_MAX_DISPLAY_MODES] {};
    uint32_t                   mModeCount   {0u};
    uint32_t                   mCurModeIdx  {0u};

    uint8_t                    mEdid[256]   {};
    uint32_t                   mEdidLen     {0u};

    uint32_t                  *mCursorBuf   {nullptr};
    size_t                     mCursorBufBytes {0u};
    IOLock                    *mCursorLock  {nullptr};

    IOTimerEventSource        *mVblTimer    {nullptr};
    IOLock                    *mVblLock     {nullptr};
    bool                       mStopping    {false};
    uint32_t                   mVblInFlight {0u};
    thread_t                   mVblDispatchThread {nullptr};
    uint64_t                   mVblNextAbs  {0u};
    uint64_t                   mVblLastAbs  {0u};
    uint64_t                   mVblPeriodAbs {0u};
    VblRegistration            mVblRegs[kRDNA4FBMaxVblRegs] {};

    IOFBInterruptProc          mConnProc    {nullptr};
    OSObject                  *mConnTarget  {nullptr};
    void                      *mConnRef     {nullptr};
    bool                       mConnEnabled {false};

    static bool readProviderNumber(IOService *svc, const char *key, uint64_t *out) {
        if (!svc || !key || !out)
            return false;
        OSObject *prop = svc->copyProperty(key);
        if (!prop)
            return false;
        OSNumber *num = OSDynamicCast(OSNumber, prop);
        bool ok = false;
        if (num) {
            *out = num->unsigned64BitValue();
            ok = true;
        }
        prop->release();
        return ok;
    }

    static bool readProviderBool(IOService *svc, const char *key) {
        if (!svc || !key)
            return false;
        OSObject *prop = svc->copyProperty(key);
        if (!prop)
            return false;
        bool val = (prop == kOSBooleanTrue);
        prop->release();
        return val;
    }

    uint32_t getRefreshHzSafe() const {
        uint32_t hz = 60u;
        if (mVblLock) {
            IOLockLock(mVblLock);
            hz = mRefreshHz ? mRefreshHz : 60u;
            IOLockUnlock(mVblLock);
        } else {
            hz = mRefreshHz ? mRefreshHz : 60u;
        }
        return hz;
    }

    static uint32_t computePitchBytes(uint32_t width) {
        return ((width + 63u) & ~63u) * 4u;
    }

    void initFallbackMode() {
        memset(&mModes[0], 0, sizeof(mModes[0]));
        mModes[0].width           = mWidth;
        mModes[0].height          = mHeight;
        mModes[0].refresh_hz      = mRefreshHz ? mRefreshHz : 60u;
        mModes[0].pixel_clock_khz = 148500u;
        mModes[0].h_total         = mWidth + 280u;
        mModes[0].h_sync_start    = 0u;
        mModes[0].h_sync_end      = 44u;
        mModes[0].h_blank_end     = 192u;
        mModes[0].h_blank_start   = mWidth + 192u;
        mModes[0].v_total         = mHeight + 45u;
        mModes[0].v_sync_start    = 0u;
        mModes[0].v_sync_end      = 5u;
        mModes[0].v_blank_end     = 41u;
        mModes[0].v_blank_start   = mHeight + 41u;
        mModes[0].h_sync_pos      = true;
        mModes[0].v_sync_pos      = true;
        mModes[0].preferred       = true;
        mModeCount  = 1u;
        mCurModeIdx = 0u;
    }

    void fireVblCallbacks(uint64_t nowAbs, uint64_t periodAbs) {
        if (!mVblLock)
            return;

        IOLockLock(mVblLock);
        if (mStopping) {
            IOLockUnlock(mVblLock);
            return;
        }
        mVblPeriodAbs      = periodAbs;
        mVblLastAbs        = nowAbs;
        mVblInFlight++;
        mVblDispatchThread = current_thread();

        for (uint32_t i = 0u; i < kRDNA4FBMaxVblRegs; i++) {
            if (mStopping)
                break;
            IOFBInterruptProc proc = mVblRegs[i].proc;
            OSObject *target       = mVblRegs[i].target;
            void *ref              = mVblRegs[i].ref;
            bool enabled           = mVblRegs[i].enabled;
            if (proc && enabled) {
                /*
                 * Unlock during proc() so callbacks may safely call getVBLTime()
                 * or setInterruptState() without self-deadlocking, while
                 * mVblInFlight > 0 blocks unregisterInterrupt() from returning
                 * until this callback completes (preventing target/ref UAF).
                 */
                IOLockUnlock(mVblLock);
                proc(target, ref);
                IOLockLock(mVblLock);
            }
        }

        if (mVblInFlight > 0u)
            mVblInFlight--;
        if (mVblInFlight == 0u) {
            mVblDispatchThread = nullptr;
            IOLockWakeup(mVblLock, &mVblInFlight, false);
        }
        IOLockUnlock(mVblLock);
    }

    static void vblTimerAction(OSObject *owner, IOTimerEventSource *timer) {
        RDNA4Framebuffer *self = OSDynamicCast(RDNA4Framebuffer, owner);
        if (!self || !timer)
            return;

        bool stopping = false;
        uint32_t hz   = 60u;
        if (self->mVblLock) {
            IOLockLock(self->mVblLock);
            stopping = self->mStopping;
            hz       = self->mRefreshHz ? self->mRefreshHz : 60u;
            IOLockUnlock(self->mVblLock);
        }
        if (stopping)
            return;

        uint64_t periodAbs = 0u;
        uint64_t nowAbs    = 0u;
        nanoseconds_to_absolutetime(1000000000ULL / hz, &periodAbs);
        clock_get_uptime(&nowAbs);

        uint64_t fireTime = self->mVblNextAbs ? self->mVblNextAbs : nowAbs;
        self->fireVblCallbacks(fireTime, periodAbs);

        if (self->mVblLock) {
            IOLockLock(self->mVblLock);
            stopping = self->mStopping;
            IOLockUnlock(self->mVblLock);
        }
        if (stopping)
            return;

        self->mVblNextAbs = fireTime + periodAbs;
        if (self->mVblNextAbs <= nowAbs)
            self->mVblNextAbs = nowAbs + periodAbs;
        timer->wakeAtTime(self->mVblNextAbs);
    }

    static void hwVblTrampoline(void *ctx) {
        RDNA4Framebuffer *self = static_cast<RDNA4Framebuffer *>(ctx);
        if (!self)
            return;
        uint32_t hz = self->getRefreshHzSafe();
        uint64_t periodAbs = 0u;
        uint64_t nowAbs    = 0u;
        nanoseconds_to_absolutetime(1000000000ULL / hz, &periodAbs);
        clock_get_uptime(&nowAbs);
        self->fireVblCallbacks(nowAbs, periodAbs);
    }

public:
    bool attach(IOService *provider) APPLE_KEXT_OVERRIDE {
        if (!provider)
            return false;

        /*
         * On a headless eGPU (no monitor connected to DCN 4.0.1), do not attach a
         * phantom 1920x1080 IOFramebuffer alongside the host display (Intel UHD 630)
         * unless explicitly requested via rdna4_fb_headless=1.
         */
        if (readProviderBool(provider, "RDNA4Headless")) {
            uint32_t forceHeadlessFb = 0u;
            if (!PE_parse_boot_argn("rdna4_fb_headless", &forceHeadlessFb,
                                    sizeof(forceHeadlessFb)) ||
                forceHeadlessFb == 0u) {
                IOLog("RDNA4FB: headless eGPU (no monitor connected); skipping framebuffer attach "
                      "(set rdna4_fb_headless=1 to force)\n");
                return false;
            }
        }

        /*
         * macOS 26 IOFramebuffer::attach() rejects any provider under a Thunderbolt
         * tunnel (IOPCITunnelled == true) unless the ancestor IOPCIDevice has an
         * AppleGraphicsDeviceControl child. Fall back to IOService::attach(provider)
         * (the exact super-chain call IOFramebuffer::attach() tail-jumps to) so a
         * live monitor connected to the TB3 RX 9060 XT attaches cleanly.
         */
        if (IOFramebuffer::attach(provider))
            return true;

        IOLog("RDNA4FB: IOFramebuffer::attach bypassed TB3 AGDC gate; attaching via IOService\n");
        return IOService::attach(provider);
    }

    bool start(IOService *provider) APPLE_KEXT_OVERRIDE {
        if (!provider)
            return false;

        if ((!readProviderNumber(provider, "RDNA4ScanoutPhys", &mScanoutPhys) &&
             !readProviderNumber(provider, "fb-scanout-phys", &mScanoutPhys)) ||
            mScanoutPhys == 0u) {
            IOLog("RDNA4FB: provider missing valid RDNA4ScanoutPhys property\n");
            return false;
        }

        uint64_t val = 0u;
        if (readProviderNumber(provider, "RDNA4ScanoutSize", &val))
            mScanoutSize = val;
        if (readProviderNumber(provider, "RDNA4Bar0Phys", &val))
            mVramBarPhys = val;
        if (readProviderNumber(provider, "RDNA4Bar0Size", &val))
            mVramBarSize = val;
        if (readProviderNumber(provider, "RDNA4Width", &val) && val > 0u)
            mWidth = static_cast<uint32_t>(val);
        if (readProviderNumber(provider, "RDNA4Height", &val) && val > 0u)
            mHeight = static_cast<uint32_t>(val);
        if (readProviderNumber(provider, "RDNA4Stride", &val) && val > 0u)
            mStride = static_cast<uint32_t>(val);
        else
            mStride = computePitchBytes(mWidth);
        if (readProviderNumber(provider, "RDNA4Refresh", &val) && val > 0u)
            mRefreshHz = static_cast<uint32_t>(val);
        if (readProviderNumber(provider, "RDNA4DisplayPipe", &val))
            mDisplayPipe = static_cast<uint32_t>(val);

        mHeadless = readProviderBool(provider, "RDNA4Headless");
        mHwCursor = readProviderBool(provider, "RDNA4HardwareCursor");
        mStopping = false;

        /* Load parsed display mode list published by RDNA4Core (retained via copyProperty) */
        OSObject *modeProp = provider->copyProperty("RDNA4DisplayModes");
        OSData *modeData   = OSDynamicCast(OSData, modeProp);
        if (modeData && modeData->getLength() >= sizeof(struct rdna4_display_mode)) {
            uint32_t n = static_cast<uint32_t>(modeData->getLength() /
                                               sizeof(struct rdna4_display_mode));
            if (n > RDNA4_MAX_DISPLAY_MODES)
                n = RDNA4_MAX_DISPLAY_MODES;
            const struct rdna4_display_mode *rawModes =
                static_cast<const struct rdna4_display_mode *>(modeData->getBytesNoCopy());
            uint32_t validCount = 0u;
            if (rawModes) {
                for (uint32_t i = 0u; i < n; i++) {
                    if (rawModes[i].width > 0u && rawModes[i].height > 0u &&
                        rawModes[i].width <= 16384u && rawModes[i].height <= 16384u) {
                        mModes[validCount++] = rawModes[i];
                    }
                }
            }
            if (validCount > 0u) {
                mModeCount = validCount;
                uint64_t curIdx = 0u;
                if (readProviderNumber(provider, "RDNA4CurrentMode", &curIdx) &&
                    curIdx < mModeCount) {
                    mCurModeIdx = static_cast<uint32_t>(curIdx);
                } else {
                    mCurModeIdx = 0u;
                }
                mWidth     = mModes[mCurModeIdx].width;
                mHeight    = mModes[mCurModeIdx].height;
                mRefreshHz = mModes[mCurModeIdx].refresh_hz ? mModes[mCurModeIdx].refresh_hz : 60u;
                mStride    = computePitchBytes(mWidth);
            } else {
                initFallbackMode();
            }
        } else {
            initFallbackMode();
        }
        if (modeProp)
            modeProp->release();

        if (mScanoutSize == 0u)
            mScanoutSize = static_cast<uint64_t>(mStride) * static_cast<uint64_t>(mHeight);

        /* Cache raw EDID bytes published by RDNA4Core (retained via copyProperty) */
        OSObject *edidProp = provider->copyProperty("RDNA4EDID");
        OSData *edidData   = OSDynamicCast(OSData, edidProp);
        if (edidData && edidData->getLength() >= 128u && edidData->getBytesNoCopy()) {
            uint32_t len = edidData->getLength();
            if (len > sizeof(mEdid))
                len = sizeof(mEdid);
            memcpy(mEdid, edidData->getBytesNoCopy(), len);
            mEdidLen = len;
        }
        if (edidProp)
            edidProp->release();

        /* Publish CoreDisplay / WindowServer pipe & dependency properties */
        OSData *pipeData = OSData::withBytes(&mDisplayPipe, sizeof(mDisplayPipe));
        if (pipeData) {
            setProperty("AAPL,DisplayPipe", pipeData);
            pipeData->release();
        }
        OSNumber *depIdx = OSNumber::withNumber(static_cast<uint64_t>(mDisplayPipe), 32);
        OSNumber *depId  = OSNumber::withNumber(provider->getRegistryEntryID(), 64);
        if (depIdx) {
            setProperty("IOFBDependentIndex", depIdx);
            depIdx->release();
        }
        if (depId) {
            setProperty("IOFBDependentID", depId);
            depId->release();
        }

        if (!mVblLock) {
            mVblLock = IOLockAlloc();
            if (!mVblLock) {
                IOLog("RDNA4FB: failed to allocate VBL lock\n");
                return false;
            }
        }
        if (!mCursorLock) {
            mCursorLock = IOLockAlloc();
            if (!mCursorLock) {
                IOLog("RDNA4FB: failed to allocate cursor lock\n");
                IOLockFree(mVblLock);
                mVblLock = nullptr;
                return false;
            }
        }

        if (!IOFramebuffer::start(provider)) {
            IOLog("RDNA4FB: IOFramebuffer::start failed\n");
            IOLockFree(mCursorLock);
            mCursorLock = nullptr;
            IOLockFree(mVblLock);
            mVblLock = nullptr;
            return false;
        }

        IOLog("RDNA4FB: started (%ux%u@%uHz, modes=%u, phys=0x%llx, %s)\n",
              mWidth, mHeight, mRefreshHz, mModeCount, mScanoutPhys,
              mHeadless ? "headless eGPU" : "DCN 4.0.1 live");
        return true;
    }

    bool willTerminate(IOService *provider, IOOptionBits options) APPLE_KEXT_OVERRIDE {
        if (mVblLock) {
            IOLockLock(mVblLock);
            __atomic_store_n(&mStopping, true, __ATOMIC_RELEASE);
            IOLockUnlock(mVblLock);
        } else {
            __atomic_store_n(&mStopping, true, __ATOMIC_RELEASE);
        }
        if (provider) {
            (void)provider->callPlatformFunction("rdna4-register-vbl", true,
                                                 nullptr, nullptr, nullptr, nullptr);
        }
        return IOFramebuffer::willTerminate(provider, options);
    }

    void stop(IOService *provider) APPLE_KEXT_OVERRIDE {
        if (mVblLock) {
            IOLockLock(mVblLock);
            __atomic_store_n(&mStopping, true, __ATOMIC_RELEASE);
            IOLockUnlock(mVblLock);
        } else {
            __atomic_store_n(&mStopping, true, __ATOMIC_RELEASE);
        }
        if (provider) {
            (void)provider->callPlatformFunction("rdna4-register-vbl", true,
                                                 nullptr, nullptr, nullptr, nullptr);
        }
        if (mVblTimer) {
            mVblTimer->cancelTimeout();
            IOWorkLoop *wl = getWorkLoop();
            if (wl)
                wl->removeEventSource(mVblTimer);
            mVblTimer->release();
            mVblTimer = nullptr;
        }
        if (mVblLock) {
            IOLockLock(mVblLock);
            memset(mVblRegs, 0, sizeof(mVblRegs));
            mConnProc    = nullptr;
            mConnTarget  = nullptr;
            mConnRef     = nullptr;
            mConnEnabled = false;
            while (mVblInFlight > 0u && mVblDispatchThread != current_thread()) {
                IOLockSleep(mVblLock, &mVblInFlight, THREAD_UNINT);
            }
            IOLockUnlock(mVblLock);
        }

        IOFramebuffer::stop(provider);

        /* Free cursor staging buffer AFTER IOFramebuffer::stop() so no cursor call can race */
        if (mCursorLock) {
            IOLockLock(mCursorLock);
            if (mCursorBuf) {
                IOFree(mCursorBuf, mCursorBufBytes);
                mCursorBuf      = nullptr;
                mCursorBufBytes = 0u;
            }
            IOLockUnlock(mCursorLock);
        } else if (mCursorBuf) {
            IOFree(mCursorBuf, mCursorBufBytes);
            mCursorBuf      = nullptr;
            mCursorBufBytes = 0u;
        }
    }

    void free() APPLE_KEXT_OVERRIDE {
        if (mCursorBuf) {
            IOFree(mCursorBuf, mCursorBufBytes);
            mCursorBuf      = nullptr;
            mCursorBufBytes = 0u;
        }
        if (mCursorLock) {
            IOLockFree(mCursorLock);
            mCursorLock = nullptr;
        }
        if (mVblLock) {
            IOLockFree(mVblLock);
            mVblLock = nullptr;
        }
        IOFramebuffer::free();
    }

    /* Guard against IOFramebuffer base class dereferencing null controller in PM callbacks */
    IOReturn powerStateWillChangeTo(IOPMPowerFlags /*capabilities*/,
                                    unsigned long /*stateNumber*/,
                                    IOService * /*whatDevice*/) APPLE_KEXT_OVERRIDE {
        return kIOPMAckImplied;
    }

    IOReturn powerStateDidChangeTo(IOPMPowerFlags /*capabilities*/,
                                   unsigned long /*stateNumber*/,
                                   IOService * /*whatDevice*/) APPLE_KEXT_OVERRIDE {
        return kIOPMAckImplied;
    }

    IOReturn enableController() APPLE_KEXT_OVERRIDE {
        if (mVblLock) {
            IOLockLock(mVblLock);
            bool stopping = mStopping;
            IOLockUnlock(mVblLock);
            if (stopping)
                return kIOReturnNotReady;
        }

        /* Try registering direct hardware VBLANK IRQ forwarding with RDNA4Core */
        IOService *provider = getProvider();
        IOReturn hwVblRc = kIOReturnUnsupported;
        if (provider && !mHeadless) {
            hwVblRc = provider->callPlatformFunction(
                "rdna4-register-vbl", true,
                reinterpret_cast<void *>(&RDNA4Framebuffer::hwVblTrampoline),
                this, nullptr, nullptr);
        }

        if (hwVblRc == kIOReturnSuccess) {
            /* Ensure fallback timer is not also running alongside HW VBLANK IRQ */
            if (mVblTimer) {
                mVblTimer->cancelTimeout();
                IOWorkLoop *wl = getWorkLoop();
                if (wl)
                    wl->removeEventSource(mVblTimer);
                mVblTimer->release();
                mVblTimer = nullptr;
            }
        } else {
            /* Start refresh-rate paced VBL timer if headless or provider lacks HW IRQ hook */
            IOWorkLoop *wl = getWorkLoop();
            if (wl && !mVblTimer) {
                mVblTimer = IOTimerEventSource::timerEventSource(
                    this, &RDNA4Framebuffer::vblTimerAction);
                if (mVblTimer) {
                    if (wl->addEventSource(mVblTimer) == kIOReturnSuccess) {
                        uint32_t hz = getRefreshHzSafe();
                        uint64_t periodAbs = 0u;
                        uint64_t nowAbs    = 0u;
                        nanoseconds_to_absolutetime(1000000000ULL / hz, &periodAbs);
                        clock_get_uptime(&nowAbs);
                        if (mVblLock) {
                            IOLockLock(mVblLock);
                            mVblPeriodAbs = periodAbs;
                            mVblLastAbs   = nowAbs;
                            IOLockUnlock(mVblLock);
                        } else {
                            mVblPeriodAbs = periodAbs;
                            mVblLastAbs   = nowAbs;
                        }
                        mVblNextAbs = nowAbs + periodAbs;
                        mVblTimer->wakeAtTime(mVblNextAbs);
                    } else {
                        mVblTimer->release();
                        mVblTimer = nullptr;
                    }
                }
            }
        }

        IOLog("RDNA4FB: enabled (%ux%u@%uHz, stride=%u, phys=0x%llx, %s)\n",
              mWidth, mHeight, mRefreshHz, mStride, mScanoutPhys,
              mHeadless ? "headless eGPU" : "DCN 4.0.1 live");
        return kIOReturnSuccess;
    }

    IOItemCount getDisplayModeCount() APPLE_KEXT_OVERRIDE {
        return mModeCount;
    }

    IOReturn getDisplayModes(IODisplayModeID *allDisplayModes) APPLE_KEXT_OVERRIDE {
        if (!allDisplayModes)
            return kIOReturnBadArgument;
        for (uint32_t i = 0u; i < mModeCount; i++) {
            allDisplayModes[i] = static_cast<IODisplayModeID>(i + 1u);
        }
        return kIOReturnSuccess;
    }

    IOReturn getInformationForDisplayMode(IODisplayModeID displayMode,
                                          IODisplayModeInformation *info) APPLE_KEXT_OVERRIDE {
        if (!info || displayMode < 1 || static_cast<uint32_t>(displayMode) > mModeCount)
            return kIOReturnUnsupportedMode;

        const struct rdna4_display_mode &m = mModes[displayMode - 1];
        bzero(info, sizeof(*info));
        info->nominalWidth  = m.width;
        info->nominalHeight = m.height;
        info->refreshRate   = static_cast<IOFixed1616>((m.refresh_hz ? m.refresh_hz : 60u) << 16);
        info->maxDepthIndex = 0;
        info->flags         = kDisplayModeValidFlag | kDisplayModeSafeFlag;
        if (m.preferred || displayMode == 1)
            info->flags |= kDisplayModeDefaultFlag;
        return kIOReturnSuccess;
    }

    IOReturn getTimingInfoForDisplayMode(IODisplayModeID displayMode,
                                         IOTimingInformation *info) APPLE_KEXT_OVERRIDE {
        if (!info || displayMode < 1 || static_cast<uint32_t>(displayMode) > mModeCount)
            return kIOReturnUnsupportedMode;
        bzero(info, sizeof(*info));
        info->appleTimingID = kIOTimingIDInvalid;
        info->flags         = 0;
        return kIOReturnSuccess;
    }

    IOReturn connectFlags(IOIndex /*connectIndex*/, IODisplayModeID displayMode,
                          IOOptionBits *flags) APPLE_KEXT_OVERRIDE {
        if (displayMode < 1 || static_cast<uint32_t>(displayMode) > mModeCount)
            return kIOReturnUnsupportedMode;
        if (flags) {
            *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag;
            if (mModes[displayMode - 1].preferred || displayMode == 1)
                *flags |= kDisplayModeDefaultFlag;
        }
        return kIOReturnSuccess;
    }

    const char *getPixelFormats() APPLE_KEXT_OVERRIDE {
        return IO32BitDirectPixels;
    }

    UInt64 getPixelFormatsForDisplayMode(IODisplayModeID /*displayMode*/,
                                         IOIndex /*depth*/) APPLE_KEXT_OVERRIDE {
        return 0;
    }

    IOReturn getPixelInformation(IODisplayModeID displayMode, IOIndex depth,
                                 IOPixelAperture aperture,
                                 IOPixelInformation *pixelInfo) APPLE_KEXT_OVERRIDE {
        if (!pixelInfo || displayMode < 1 || static_cast<uint32_t>(displayMode) > mModeCount ||
            depth != 0 || aperture != kIOFBSystemAperture) {
            return kIOReturnUnsupportedMode;
        }

        const struct rdna4_display_mode &m = mModes[displayMode - 1];
        bzero(pixelInfo, sizeof(*pixelInfo));
        strlcpy(pixelInfo->pixelFormat, IO32BitDirectPixels, sizeof(pixelInfo->pixelFormat));
        pixelInfo->flags             = 0;
        pixelInfo->pixelType         = kIORGBDirectPixels;
        pixelInfo->componentCount    = 3;
        pixelInfo->bitsPerComponent  = 8;
        pixelInfo->bitsPerPixel      = 32;
        pixelInfo->bytesPerRow       = computePitchBytes(m.width);
        pixelInfo->activeWidth       = m.width;
        pixelInfo->activeHeight      = m.height;
        pixelInfo->componentMasks[0] = 0x00FF0000u;
        pixelInfo->componentMasks[1] = 0x0000FF00u;
        pixelInfo->componentMasks[2] = 0x000000FFu;
        return kIOReturnSuccess;
    }

    IOReturn getCurrentDisplayMode(IODisplayModeID *displayMode,
                                   IOIndex *depth) APPLE_KEXT_OVERRIDE {
        if (displayMode)
            *displayMode = static_cast<IODisplayModeID>(mCurModeIdx + 1u);
        if (depth)
            *depth = 0;
        return kIOReturnSuccess;
    }

    IOReturn getStartupDisplayMode(IODisplayModeID *displayMode,
                                   IOIndex *depth) APPLE_KEXT_OVERRIDE {
        return getCurrentDisplayMode(displayMode, depth);
    }

    IOReturn setStartupDisplayMode(IODisplayModeID /*displayMode*/,
                                   IOIndex /*depth*/) APPLE_KEXT_OVERRIDE {
        return kIOReturnSuccess;
    }

    IOReturn setDisplayMode(IODisplayModeID displayMode, IOIndex depth) APPLE_KEXT_OVERRIDE {
        if (displayMode < 1 || static_cast<uint32_t>(displayMode) > mModeCount || depth != 0)
            return kIOReturnUnsupportedMode;

        const uint32_t targetIdx = static_cast<uint32_t>(displayMode - 1);
        if (targetIdx == mCurModeIdx)
            return kIOReturnSuccess;

        const uint32_t newW      = mModes[targetIdx].width;
        const uint32_t newH      = mModes[targetIdx].height;
        const uint32_t newHz     = mModes[targetIdx].refresh_hz ? mModes[targetIdx].refresh_hz : 60u;
        const uint32_t newStride = computePitchBytes(newW);
        if (newW == 0u || newH == 0u || newW > 16384u || newH > 16384u ||
            static_cast<uint64_t>(newStride) > UINT64_MAX / static_cast<uint64_t>(newH)) {
            return kIOReturnBadArgument;
        }
        const uint64_t newSize = static_cast<uint64_t>(newStride) * static_cast<uint64_t>(newH);

        IOService *provider = getProvider();
        if (!provider || isInactive())
            return kIOReturnNotReady;

        IOReturn rc = provider->callPlatformFunction(
            "rdna4-set-mode", true,
            reinterpret_cast<void *>(static_cast<uintptr_t>(targetIdx)),
            nullptr, nullptr, nullptr);
        if (rc != kIOReturnSuccess && !(mHeadless && rc == kIOReturnUnsupported)) {
            IOLog("RDNA4FB: provider refused mode %u (0x%x)\n", targetIdx, rc);
            return rc;
        }

        /* Refresh provider-allocated scanout bounds; never grow past RDNA4ScanoutSize */
        uint64_t candPhys = mScanoutPhys;
        uint64_t candSize = mScanoutSize;
        uint64_t updatedPhys = 0u;
        uint64_t updatedSize = 0u;
        if (readProviderNumber(provider, "RDNA4ScanoutPhys", &updatedPhys) && updatedPhys != 0u)
            candPhys = updatedPhys;
        if (readProviderNumber(provider, "RDNA4ScanoutSize", &updatedSize) && updatedSize > 0u)
            candSize = updatedSize;

        if (newSize > candSize) {
            IOLog("RDNA4FB: mode %u (%ux%u, %llu B) exceeds allocated scanout (%llu B)\n",
                  targetIdx, newW, newH, newSize, candSize);
            return kIOReturnNoMemory;
        }

        mScanoutPhys = candPhys;
        mScanoutSize = candSize;
        mCurModeIdx  = targetIdx;
        mWidth       = newW;
        mHeight      = newH;
        mStride      = newStride;

        uint64_t newPeriodAbs = 0u;
        nanoseconds_to_absolutetime(1000000000ULL / newHz, &newPeriodAbs);
        if (mVblLock) {
            IOLockLock(mVblLock);
            mRefreshHz    = newHz;
            mVblPeriodAbs = newPeriodAbs;
            IOLockUnlock(mVblLock);
        } else {
            mRefreshHz    = newHz;
            mVblPeriodAbs = newPeriodAbs;
        }

        IOLog("RDNA4FB: mode switched to %ux%u@%uHz (stride=%u)\n",
              mWidth, mHeight, newHz, mStride);
        return kIOReturnSuccess;
    }

    IODeviceMemory *getApertureRange(IOPixelAperture aperture) APPLE_KEXT_OVERRIDE {
        if (aperture != kIOFBSystemAperture || mScanoutPhys == 0u || mScanoutSize == 0u)
            return nullptr;

        IOPhysicalLength len = static_cast<IOPhysicalLength>(mScanoutSize);
        IODeviceMemory *mem = IODeviceMemory::withRange(mScanoutPhys, len);
        if (mem)
            mem->setTag(kIOMapWriteCombineCache);
        return mem;
    }

    IODeviceMemory *getVRAMRange() APPLE_KEXT_OVERRIDE {
        if (mVramBarPhys != 0u && mVramBarSize != 0u) {
            /* Cap mapped VRAM range to 256 MiB on 16 GiB ReBAR GPUs (when scanout fits) */
            static constexpr uint64_t kMaxFbVramRange = 256ULL * 1024ULL * 1024ULL;
            uint64_t rangeSize = mVramBarSize;
            if (rangeSize > kMaxFbVramRange) {
                uint64_t scanoutEnd = mScanoutSize;
                if (mScanoutPhys >= mVramBarPhys &&
                    mScanoutPhys - mVramBarPhys <= UINT64_MAX - mScanoutSize) {
                    scanoutEnd = (mScanoutPhys - mVramBarPhys) + mScanoutSize;
                }
                if (scanoutEnd <= kMaxFbVramRange)
                    rangeSize = kMaxFbVramRange;
            }
            IODeviceMemory *mem = IODeviceMemory::withRange(mVramBarPhys, rangeSize);
            if (mem)
                mem->setTag(kIOMapWriteCombineCache);
            return mem;
        }
        return getApertureRange(kIOFBSystemAperture);
    }

    IOReturn getAttribute(IOSelect attribute, uintptr_t *value) APPLE_KEXT_OVERRIDE {
        uintptr_t scratch = 0u;
        if (!value)
            value = &scratch;

        switch (attribute) {
        case kIOHardwareCursorAttribute:
            *value = mHwCursor ? 1u : 0u;
            return kIOReturnSuccess;
        case kIOWindowServerActiveAttribute:
            *value = 1u;
            return kIOReturnSuccess;
        default:
            return IOFramebuffer::getAttribute(attribute, value);
        }
    }

    IOReturn setAttribute(IOSelect attribute, uintptr_t value) APPLE_KEXT_OVERRIDE {
        if (attribute == kIOWindowServerActiveAttribute)
            return kIOReturnSuccess;
        if (attribute == kIOPowerAttribute) {
            if (value != 0u) {
                IOReturn r = IOFramebuffer::setAttribute(attribute, value);
                handleEvent(kIOFBNotifyDidPowerOn);
                return (r == kIOReturnUnsupported) ? kIOReturnSuccess : r;
            } else {
                handleEvent(kIOFBNotifyWillPowerOff);
                IOReturn r = IOFramebuffer::setAttribute(attribute, value);
                return (r == kIOReturnUnsupported) ? kIOReturnSuccess : r;
            }
        }
        return IOFramebuffer::setAttribute(attribute, value);
    }

    IOReturn setAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
                                       uintptr_t value) APPLE_KEXT_OVERRIDE {
        if (attribute == kConnectionPower)
            return kIOReturnSuccess;
        return IOFramebuffer::setAttributeForConnection(connectIndex, attribute, value);
    }

    /*
     * CRITICAL macOS pitfall: IODisplay::readFramebufferEDID calls
     * getAttributeForConnection(..., kConnectionSupportsHLDDCSense, NULL)
     * to probe support without dereferencing an output pointer.
     * ALWAYS guard NULL `value` before any write!
     */
    IOReturn getAttributeForConnection(IOIndex connectIndex, IOSelect attribute,
                                       uintptr_t *value) APPLE_KEXT_OVERRIDE {
        uintptr_t scratch = 0u;
        uintptr_t *out = value ? value : &scratch;

        switch (attribute) {
        case kConnectionFlags:
            *out = 0u;
            return kIOReturnSuccess;
        case kConnectionEnable:
        case kConnectionCheckEnable:
            *out = 1u;
            return kIOReturnSuccess;
        case kConnectionSupportsHLDDCSense: {
            bool hasDdc = hasDDCConnect(connectIndex);
            *out = hasDdc ? 1u : 0u;
            return hasDdc ? kIOReturnSuccess : kIOReturnUnsupported;
        }
        case kConnectionSupportsLLDDCSense:
            *out = 0u;
            return kIOReturnUnsupported;
        case kConnectionSupportsAppleSense:
            *out = 0u;
            return kIOReturnUnsupported;
        case kConnectionColorModesSupported:
        case kConnectionColorMode:
            *out = 1u;
            return kIOReturnSuccess;
        case kConnectionColorDepthsSupported:
        case kConnectionControllerColorDepth:
        case kConnectionControllerDepthsSupported:
            *out = 2u;
            return kIOReturnSuccess;
        case kConnectionDisplayFlags:
            *out = 0u;
            return kIOReturnSuccess;
        default:
            return IOFramebuffer::getAttributeForConnection(connectIndex, attribute, out);
        }
    }

    bool hasDDCConnect(IOIndex /*connectIndex*/) APPLE_KEXT_OVERRIDE {
        if (mEdidLen >= 128u)
            return true;
        IOService *provider = getProvider();
        if (!provider)
            return false;
        OSObject *edidProp = provider->copyProperty("RDNA4EDID");
        OSData *edidData   = OSDynamicCast(OSData, edidProp);
        bool ok = (edidData != nullptr && edidData->getLength() >= 128u);
        if (edidProp)
            edidProp->release();
        return ok;
    }

    IOReturn getDDCBlock(IOIndex /*connectIndex*/, UInt32 blockNumber, IOSelect blockType,
                         IOOptionBits /*options*/, UInt8 *data,
                         IOByteCount *length) APPLE_KEXT_OVERRIDE {
        if (!data || !length || blockType != kIODDCBlockTypeEDID || blockNumber == 0u)
            return kIOReturnUnsupported;

        const uint8_t *src  = mEdid;
        uint32_t srcLen     = mEdidLen;
        OSObject *edidProp  = nullptr;
        if (srcLen < 128u) {
            IOService *provider = getProvider();
            if (!provider)
                return kIOReturnUnsupported;
            edidProp = provider->copyProperty("RDNA4EDID");
            OSData *edidData = OSDynamicCast(OSData, edidProp);
            if (!edidData) {
                if (edidProp)
                    edidProp->release();
                return kIOReturnUnsupported;
            }
            src    = static_cast<const uint8_t *>(edidData->getBytesNoCopy());
            srcLen = edidData->getLength();
        }

        if (!src || blockNumber > (srcLen / 128u)) {
            if (edidProp)
                edidProp->release();
            return kIOReturnUnsupported;
        }

        IOByteCount copyLen = (*length > 128u) ? 128u : *length;
        memcpy(data, src + (blockNumber - 1u) * 128u, copyLen);
        if (edidProp)
            edidProp->release();
        *length = copyLen;
        return kIOReturnSuccess;
    }

    IOReturn setCursorImage(void *cursorImage) APPLE_KEXT_OVERRIDE {
        IOService *provider = getProvider();
        if (!mHwCursor || !provider || !cursorImage || isInactive())
            return kIOReturnUnsupported;
        if (!mCursorLock)
            return kIOReturnNotReady;

        IOLockLock(mCursorLock);
        if (__atomic_load_n(&mStopping, __ATOMIC_ACQUIRE) || isInactive()) {
            IOLockUnlock(mCursorLock);
            return kIOReturnNotReady;
        }

        if (!mCursorBuf) {
            mCursorBufBytes = kRDNA4FBCursorMaxDim * kRDNA4FBCursorMaxDim * sizeof(uint32_t);
            mCursorBuf = static_cast<uint32_t *>(IOMalloc(mCursorBufBytes));
            if (!mCursorBuf) {
                mCursorBufBytes = 0u;
                IOLockUnlock(mCursorLock);
                return kIOReturnNoMemory;
            }
        }

        memset(mCursorBuf, 0, mCursorBufBytes);

        IOHardwareCursorDescriptor desc;
        memset(&desc, 0, sizeof(desc));
        desc.majorVersion = kHardwareCursorDescriptorMajorVersion;
        desc.minorVersion = kHardwareCursorDescriptorMinorVersion;
        desc.width        = kRDNA4FBCursorMaxDim;
        desc.height       = kRDNA4FBCursorMaxDim;
        desc.bitDepth     = kIO32ARGBPixelFormat;

        IOHardwareCursorInfo info;
        memset(&info, 0, sizeof(info));
        info.majorVersion       = kHardwareCursorInfoMajorVersion;
        info.minorVersion       = kHardwareCursorInfoMinorVersion;
        info.hardwareCursorData = reinterpret_cast<UInt8 *>(mCursorBuf);

        if (!convertCursorImage(cursorImage, &desc, &info) ||
            info.cursorWidth == 0u || info.cursorHeight == 0u ||
            info.cursorWidth > kRDNA4FBCursorMaxDim ||
            info.cursorHeight > kRDNA4FBCursorMaxDim) {
            IOLockUnlock(mCursorLock);
            (void)provider->callPlatformFunction("rdna4-cursor-state", true,
                                                 nullptr, nullptr, nullptr, nullptr);
            return kIOReturnUnsupported;
        }

        /* Unpack tightly-packed converter rows to DCN pitch (64 or 128 pixels) */
        const uint32_t pitchPx = (info.cursorWidth <= 64u) ? 64u : 128u;
        if (info.cursorWidth < pitchPx) {
            for (int32_t row = static_cast<int32_t>(info.cursorHeight) - 1; row >= 0; row--) {
                uint32_t *dstRow = mCursorBuf + static_cast<size_t>(row) * pitchPx;
                uint32_t *srcRow = mCursorBuf + static_cast<size_t>(row) * info.cursorWidth;
                memmove(dstRow, srcRow, static_cast<size_t>(info.cursorWidth) * sizeof(uint32_t));
                memset(dstRow + info.cursorWidth, 0,
                       static_cast<size_t>(pitchPx - info.cursorWidth) * sizeof(uint32_t));
            }
        }

        const uintptr_t dims = (static_cast<uintptr_t>(pitchPx) << 16) |
                               static_cast<uintptr_t>(info.cursorHeight);
        IOReturn rc = provider->callPlatformFunction("rdna4-cursor-image", true,
                                                     mCursorBuf,
                                                     reinterpret_cast<void *>(dims),
                                                     nullptr, nullptr);
        IOLockUnlock(mCursorLock);
        return rc;
    }

    IOReturn setCursorState(SInt32 x, SInt32 y, bool visible) APPLE_KEXT_OVERRIDE {
        IOService *provider = getProvider();
        if (!mHwCursor || !provider || isInactive())
            return kIOReturnUnsupported;

        return provider->callPlatformFunction(
            "rdna4-cursor-state", true,
            reinterpret_cast<void *>(static_cast<intptr_t>(x)),
            reinterpret_cast<void *>(static_cast<intptr_t>(y)),
            visible ? reinterpret_cast<void *>(static_cast<uintptr_t>(1u)) : nullptr,
            nullptr);
    }

    IOReturn registerForInterruptType(IOSelect interruptType, IOFBInterruptProc proc,
                                      OSObject *target, void *ref,
                                      void **interruptRef) APPLE_KEXT_OVERRIDE {
        if (!proc)
            return kIOReturnBadArgument;
        if (!mVblLock)
            return kIOReturnNotReady;

        if (interruptType == kIOFBVBLInterruptType) {
            IOLockLock(mVblLock);
            if (mStopping) {
                IOLockUnlock(mVblLock);
                return kIOReturnNotReady;
            }
            for (uint32_t i = 0u; i < kRDNA4FBMaxVblRegs; i++) {
                if (!mVblRegs[i].proc) {
                    mVblRegs[i] = { proc, target, ref, true };
                    IOLockUnlock(mVblLock);
                    if (interruptRef)
                        *interruptRef = reinterpret_cast<void *>(kRDNA4FBVblHandleBase + i);
                    return kIOReturnSuccess;
                }
            }
            IOLockUnlock(mVblLock);
            return kIOReturnNoResources;
        }

        if (interruptType == kIOFBConnectInterruptType) {
            IOLockLock(mVblLock);
            if (mStopping) {
                IOLockUnlock(mVblLock);
                return kIOReturnNotReady;
            }
            mConnProc    = proc;
            mConnTarget  = target;
            mConnRef     = ref;
            mConnEnabled = true;
            IOLockUnlock(mVblLock);
            if (interruptRef)
                *interruptRef = reinterpret_cast<void *>(kRDNA4FBConnHandle);
            return kIOReturnSuccess;
        }

        return kIOReturnUnsupported;
    }

    IOReturn unregisterInterrupt(void *interruptRef) APPLE_KEXT_OVERRIDE {
        const uintptr_t handle = reinterpret_cast<uintptr_t>(interruptRef);
        if (handle >= kRDNA4FBVblHandleBase &&
            handle < kRDNA4FBVblHandleBase + kRDNA4FBMaxVblRegs) {
            if (mVblLock) {
                IOLockLock(mVblLock);
                mVblRegs[handle - kRDNA4FBVblHandleBase] = {};
                while (mVblInFlight > 0u && mVblDispatchThread != current_thread()) {
                    IOLockSleep(mVblLock, &mVblInFlight, THREAD_UNINT);
                }
                IOLockUnlock(mVblLock);
            }
            return kIOReturnSuccess;
        }
        if (handle == kRDNA4FBConnHandle) {
            if (mVblLock) {
                IOLockLock(mVblLock);
                mConnProc    = nullptr;
                mConnTarget  = nullptr;
                mConnRef     = nullptr;
                mConnEnabled = false;
                IOLockUnlock(mVblLock);
            }
            return kIOReturnSuccess;
        }
        return IOFramebuffer::unregisterInterrupt(interruptRef);
    }

    IOReturn setInterruptState(void *interruptRef, UInt32 state) APPLE_KEXT_OVERRIDE {
        const uintptr_t handle = reinterpret_cast<uintptr_t>(interruptRef);
        if (handle >= kRDNA4FBVblHandleBase &&
            handle < kRDNA4FBVblHandleBase + kRDNA4FBMaxVblRegs) {
            if (mVblLock) {
                IOLockLock(mVblLock);
                mVblRegs[handle - kRDNA4FBVblHandleBase].enabled = (state == kEnabledInterruptState);
                IOLockUnlock(mVblLock);
            }
            return kIOReturnSuccess;
        }
        if (handle == kRDNA4FBConnHandle) {
            if (mVblLock) {
                IOLockLock(mVblLock);
                mConnEnabled = (state == kEnabledInterruptState);
                IOLockUnlock(mVblLock);
            }
            return kIOReturnSuccess;
        }
        return IOFramebuffer::setInterruptState(interruptRef, state);
    }

    void getVBLTime(AbsoluteTime *time, AbsoluteTime *delta) APPLE_KEXT_OVERRIDE {
        uint64_t lastAbs   = 0u;
        uint64_t periodAbs = 0u;
        if (mVblLock) {
            IOLockLock(mVblLock);
            lastAbs   = mVblLastAbs;
            periodAbs = mVblPeriodAbs;
            IOLockUnlock(mVblLock);
        }
        if (!lastAbs) {
            IOFramebuffer::getVBLTime(time, delta);
            return;
        }
        if (time)
            AbsoluteTime_to_scalar(time) = lastAbs;
        if (delta)
            AbsoluteTime_to_scalar(delta) = periodAbs;
    }
};

OSDefineMetaClassAndStructors(RDNA4Framebuffer, IOFramebuffer)
