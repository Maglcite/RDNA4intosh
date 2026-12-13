/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * RDNA4MTLDevice: Principal class of RDNA4MTLDriver.bundle.
 * Dynamically subclasses MTLIOAccelDevice (when loaded by Metal.framework),
 * implements Metal 3 + MTLDeviceSPI + AppleMetalOpenGLRenderer SPIs, and
 * owns the high-performance Vulkan 1.4 (RADV + ACO GFX1200) backend.
 */

#import "RDNA4MTLInternal.h"

#include <IOKit/IOKitLib.h>
#include <atomic>
#include <dlfcn.h>
#include <mutex>
#include <os/log.h>
#include <string.h>
#include <time.h>
#include <unordered_map>

/* =========================================================================
 * Fast Per-Device Context Table (1-slot lock-free fast path + map fallback)
 * ========================================================================= */
namespace {

std::atomic<void *>           g_fast_dev{nullptr};
std::atomic<rdna4_vk_ctx_t *> g_fast_ctx{nullptr};
std::mutex                    g_ctx_mu;
std::unordered_map<void *, rdna4_vk_ctx_t *> g_ctx_map;
std::unordered_map<void *, bool>             g_standalone_map;

static id rdna4_fallback_stub(id self, SEL _cmd, ...) {
    (void)self; (void)_cmd;
    return nil;
}

static BOOL rdna4_resolve_instance_method(id self, SEL _cmd, SEL sel) {
    (void)_cmd;
    /* CRITICAL: Refuse -originalObject! AppleMetalOpenGLRenderer checks
     * respondsToSelector:@selector(originalObject) and crashes if nil is returned. */
    if (sel == sel_registerName("originalObject")) {
        return NO;
    }
    /* Avoid swallowing standard NSObject/Cocoa introspection selectors */
    const char *name = sel_getName(sel);
    if (!name || strncmp(name, "NS_", 3) == 0) {
        return NO;
    }
    class_addMethod((Class)self, sel, (IMP)rdna4_fallback_stub, "@@:");
    return YES;
}

static BOOL rdna4_resolve_class_method(id self, SEL _cmd, SEL sel) {
    (void)_cmd;
    if (sel == sel_registerName("originalObject")) return NO;
    class_addMethod(object_getClass(self), sel, (IMP)rdna4_fallback_stub, "@@:");
    return YES;
}

/* Query RDNA4Core's RDNA4Headless property from IORegistry WITHOUT opening a
 * RDNA4UserClient (0 VMIDs, 0 BAR0 VRAM). Cached for 1 second so repeated
 * queries are lock-free while monitor hotplug transitions take effect promptly. */
static BOOL rdna4_query_ioreg_headless(bool *foundOut) {
    static std::atomic<uint64_t> g_last_ns{0};
    static std::atomic<int>      g_cached{-1}; /* -1=uninit, 0=NO, 1=YES, 2=not found */
    const uint64_t now_ns  = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint64_t prev_ns = g_last_ns.load(std::memory_order_acquire);
    const int      cached  = g_cached.load(std::memory_order_acquire);
    if (cached >= 0 && prev_ns != 0 && (now_ns - prev_ns) < 1000000000ULL) {
        if (foundOut) *foundOut = (cached != 2);
        return (cached == 1) ? YES : NO;
    }

    BOOL result = NO;
    bool found  = false;
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault,
                                                   IOServiceMatching("RDNA4Core"));
    if (svc != IO_OBJECT_NULL) {
        CFTypeRef prop = IORegistryEntryCreateCFProperty(svc,
                                                         CFSTR("RDNA4Headless"),
                                                         kCFAllocatorDefault,
                                                         0);
        IOObjectRelease(svc);
        if (prop) {
            if (CFGetTypeID(prop) == CFBooleanGetTypeID()) {
                result = CFBooleanGetValue((CFBooleanRef)prop) ? YES : NO;
                found  = true;
            }
            CFRelease(prop);
        }
    }
    g_cached.store(found ? (result ? 1 : 0) : 2, std::memory_order_release);
    g_last_ns.store(now_ns ? now_ns : 1ULL, std::memory_order_release);
    if (foundOut) *foundOut = found;
    return result;
}

static NSError *rdna4_unsupported_lib_error(NSString *reason) {
    return [NSError errorWithDomain:MTLLibraryErrorDomain
                               code:MTLLibraryErrorUnsupported
                           userInfo:@{NSLocalizedDescriptionKey: reason ?: @"Operation is not supported on RDNA4MTLDevice"}];
}

} /* anonymous namespace */

extern "C" rdna4_vk_ctx_t *rdna4_device_get_ctx(id dev) {
    void *key = (__bridge void *)dev;
    if (g_fast_dev.load(std::memory_order_acquire) == key) {
        return g_fast_ctx.load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_ctx_map.find(key);
    return (it != g_ctx_map.end()) ? it->second : nullptr;
}

extern "C" void rdna4_device_set_ctx(id dev, rdna4_vk_ctx_t *ctx) {
    void *key = (__bridge void *)dev;
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    g_ctx_map[key] = ctx;
    if (!g_fast_dev.load(std::memory_order_relaxed)) {
        g_fast_ctx.store(ctx, std::memory_order_release);
        g_fast_dev.store(key, std::memory_order_release);
    }
}

extern "C" void rdna4_device_clear_ctx_ptr(void *key) {
    rdna4_vk_ctx_t *old = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ctx_mu);
        auto it = g_ctx_map.find(key);
        if (it != g_ctx_map.end()) {
            old = it->second;
            g_ctx_map.erase(it);
        }
        if (g_fast_dev.load(std::memory_order_relaxed) == key) {
            g_fast_dev.store(nullptr, std::memory_order_release);
            g_fast_ctx.store(nullptr, std::memory_order_release);
        }
    }
    if (old) {
        rdna4_vk_destroy(old);
    }
}

extern "C" void rdna4_device_clear_ctx(id dev) {
    rdna4_device_clear_ctx_ptr((__bridge void *)dev);
}

extern "C" void rdna4_install_safe_resolver(Class cls) {
    if (!cls) return;
    class_addMethod(object_getClass(cls), @selector(resolveInstanceMethod:),
                    (IMP)rdna4_resolve_instance_method, "B@::");
    class_addMethod(object_getClass(cls), @selector(resolveClassMethod:),
                    (IMP)rdna4_resolve_class_method, "B@::");
}

static rdna4_vk_ctx_t *ensure_device_ctx(id self) {
    rdna4_vk_ctx_t *ctx = rdna4_device_get_ctx(self);
    if (ctx) return ctx;
    void *key = (__bridge void *)self;
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_ctx_map.find(key);
    if (it != g_ctx_map.end() && it->second != nullptr) {
        return it->second;
    }
    ctx = rdna4_vk_create(nullptr);
    bool isStandalone = (g_standalone_map.find(key) != g_standalone_map.end());
    if (!isStandalone) {
        rdna4_vk_set_require_live_vulkan(ctx, true);
    }
    g_ctx_map[key] = ctx;
    if (!g_fast_dev.load(std::memory_order_relaxed)) {
        g_fast_ctx.store(ctx, std::memory_order_release);
        g_fast_dev.store(key, std::memory_order_release);
    }
    return ctx;
}

/* Helper to add/replace a method using a block IMP */
static void add_method(Class cls, Class sup, const char *sel_name, id block, const char *fallback_enc) {
    SEL sel = sel_registerName(sel_name);
    Method m = sup ? class_getInstanceMethod(sup, sel) : nullptr;
    const char *enc = (m && method_getTypeEncoding(m)) ? method_getTypeEncoding(m) : fallback_enc;
    class_replaceMethod(cls, sel, imp_implementationWithBlock(block), enc);
}

static void add_class_method(Class cls, const char *sel_name, id block, const char *enc) {
    SEL sel = sel_registerName(sel_name);
    class_replaceMethod(object_getClass(cls), sel, imp_implementationWithBlock(block), enc);
}

/* =========================================================================
 * Install All Metal 3 + Navi 44 + AppleMetalOpenGLRenderer Methods
 * ========================================================================= */
extern "C" void rdna4_install_device_methods(Class k, Class sup) {
    /* +bundleForClass: NEVER call [NSBundle bundleForClass:self] (infinite recursion!) */
    add_class_method(k, "bundleForClass", ^id(id self) {
        (void)self;
        Dl_info info;
        if (dladdr((const void *)&rdna4_install_device_methods, &info) && info.dli_fname) {
            NSString *exe = [NSString stringWithUTF8String:info.dli_fname];
            NSString *bundlePath = [[[exe stringByDeletingLastPathComponent]
                                          stringByDeletingLastPathComponent]
                                          stringByDeletingLastPathComponent];
            return [NSBundle bundleWithPath:bundlePath];
        }
        return nil;
    }, "@@:");

    /* Standalone factory methods for tests & simulator bring-up (no IOKit port required).
     * Return void * via (__bridge_retained void *) so ARC hands +1 retained ownership to new* callers! */
    add_class_method(k, "newStandaloneDeviceWithCacheDir:", ^void *(id selfCls, NSString *cacheDir) {
        id obj = class_createInstance((Class)selfCls, 0);
        if (!obj) return nullptr;
        {
            std::lock_guard<std::mutex> lk(g_ctx_mu);
            g_standalone_map[(__bridge void *)obj] = true;
        }
        rdna4_vk_ctx_t *ctx = rdna4_vk_create(cacheDir ? cacheDir.UTF8String : nullptr);
        rdna4_device_set_ctx(obj, ctx);
        return (__bridge_retained void *)obj;
    }, "@@:@");

    add_class_method(k, "newStandaloneDevice", ^void *(id selfCls) {
        id obj = class_createInstance((Class)selfCls, 0);
        if (!obj) return nullptr;
        {
            std::lock_guard<std::mutex> lk(g_ctx_mu);
            g_standalone_map[(__bridge void *)obj] = true;
        }
        rdna4_vk_ctx_t *ctx = rdna4_vk_create(nullptr);
        rdna4_device_set_ctx(obj, ctx);
        return (__bridge_retained void *)obj;
    }, "@@:");

    /* Wrap superclass initWithAcceleratorPort: if inheriting from MTLIOAccelDevice.
     * IMPORTANT: Defer Vulkan/RADV device creation (ensure_device_ctx) lazily until
     * the first real GPU operation (queue/buffer/texture/library/pipeline creation)
     * so macOS system daemons (WindowServer, Dock, Finder, Safari, etc.) calling
     * MTLCopyAllDevices() + metadata queries consume 0 VMIDs and 0 bytes of BAR0 VRAM! */
    if (sup && sup != [NSObject class]) {
        SEL initAcc = sel_registerName("initWithAcceleratorPort:");
        Method m = class_getInstanceMethod(sup, initAcc);
        if (m) {
            typedef uintptr_t (*init_port_fn)(uintptr_t, SEL, uint32_t);
            init_port_fn orig = (init_port_fn)method_getImplementation(m);
            class_addMethod(k, initAcc, imp_implementationWithBlock(^uintptr_t(uintptr_t selfPtr, uint32_t port) {
                return orig(selfPtr, initAcc, port);
            }), method_getTypeEncoding(m));
        }
    }

    /* -dealloc: take uintptr_t selfPtr so ARC NEVER emits objc_retain/objc_release on deallocating self! */
    {
        SEL deallocSel = sel_registerName("dealloc");
        Method dmSup = class_getInstanceMethod(sup, deallocSel);
        Method dmObj = class_getInstanceMethod([NSObject class], deallocSel);
        typedef void (*dealloc_fn)(uintptr_t, SEL);
        dealloc_fn origSupDealloc = dmSup ? (dealloc_fn)method_getImplementation(dmSup) : nullptr;
        dealloc_fn origObjDealloc = dmObj ? (dealloc_fn)method_getImplementation(dmObj) : nullptr;
        class_addMethod(k, deallocSel, imp_implementationWithBlock(^void(uintptr_t selfPtr) {
            void *key = reinterpret_cast<void *>(selfPtr);
            bool isStandalone = false;
            {
                std::lock_guard<std::mutex> lk(g_ctx_mu);
                auto it = g_standalone_map.find(key);
                if (it != g_standalone_map.end()) {
                    isStandalone = it->second;
                    g_standalone_map.erase(it);
                }
            }
            rdna4_device_clear_ctx_ptr(key);
            if (isStandalone) {
                if (origObjDealloc) origObjDealloc(selfPtr, deallocSel);
            } else if (origSupDealloc) {
                origSupDealloc(selfPtr, deallocSel);
            }
        }), "v@:");
    }

    /* Internal backend accessor for tests/diagnostics */
    add_method(k, sup, "rdna4BackendContext", ^void *(id self) {
        return (void *)ensure_device_ctx(self);
    }, "^v@:");

    /* =====================================================================
     * Device Identity, Memory & Hardware Properties (RX 9060 XT 16GB)
     * ===================================================================== */
    add_method(k, sup, "name", ^NSString *(id self) {
        /* Avoid spinning up Vulkan/RDNA4UserClient during MTLCopyAllDevices() enumeration;
         * return cached hardware name if the backend is already initialized. */
        rdna4_vk_ctx_t *ctx = rdna4_device_get_ctx(self);
        if (ctx) {
            rdna4_vk_device_info_t info = {};
            rdna4_vk_get_device_info(ctx, &info);
            if (info.device_name[0]) {
                return [NSString stringWithUTF8String:info.device_name];
            }
        }
        return @"AMD Radeon RX 9060 XT 16GB (RADV GFX1200)";
    }, "@@:");

    add_method(k, sup, "vendorName", ^NSString *(id self) {
        (void)self;
        return @"AMD";
    }, "@@:");

    add_method(k, sup, "registryID", ^uint64_t(id self) {
        (void)self;
        return 0x1002759000000001ull;
    }, "Q@:");

    add_method(k, sup, "recommendedMaxWorkingSetSize", ^uint64_t(id self) {
        (void)self;
        return 16ULL << 30; /* 16 GiB GDDR6 VRAM! */
    }, "Q@:");

    add_method(k, sup, "currentAllocatedSize", ^NSUInteger(id self) {
        (void)self;
        return 0;
    }, "Q@:");

    add_method(k, sup, "maxBufferLength", ^NSUInteger(id self) {
        (void)self;
        return (NSUInteger)(4ULL << 30); /* 4 GiB max single buffer */
    }, "Q@:");

    add_method(k, sup, "maxThreadgroupMemoryLength", ^NSUInteger(id self) {
        (void)self;
        return 65536; /* 64 KiB LDS per WGP on GFX1200 */
    }, "Q@:");

    add_method(k, sup, "maxThreadsPerThreadgroup", ^MTLSize(id self) {
        (void)self;
        return MTLSizeMake(1024, 1024, 1024);
    }, "{?=QQQ}@:");

    add_method(k, sup, "gpuCoreCount", ^uint32_t(id self) {
        (void)self;
        return 32u; /* 32 RDNA 4 Compute Units */
    }, "I@:");

    add_method(k, sup, "featureProfile", ^unsigned long long(id self) {
        (void)self;
        return 10002ull;
    }, "Q@:");

    add_method(k, sup, "readWriteTextureSupport", ^MTLReadWriteTextureTier(id self) {
        (void)self;
        return MTLReadWriteTextureTier2;
    }, "Q@:");

    add_method(k, sup, "argumentBuffersSupport", ^MTLArgumentBuffersTier(id self) {
        (void)self;
        return MTLArgumentBuffersTier2;
    }, "Q@:");

    /* =====================================================================
     * Boolean Capability Queries (Metal 3 + AppleMetalOpenGLRenderer SPIs)
     * ===================================================================== */
    static const struct { const char *name; BOOL val; } kBoolCaps[] = {
        {"hasUnifiedMemory",                            NO},
        {"isLowPower",                                  NO},
        {"isRemovable",                                 YES},
        {"isDepth24Stencil8PixelFormatSupported",       YES},
        {"supportsBCTextureCompression",                YES},
        {"supportsUnalignedVertexFetch",                YES},
        {"supports32BitFloatFiltering",                 YES},
        {"supports32BitMSAA",                           YES},
        {"supportsQueryTextureLOD",                     YES},
        {"supportsTextureSwizzle",                      YES},
        {"supportsInt64",                               YES},
        {"supportsBaseVertexInstanceDrawing",           YES},
        {"supportsFragmentBufferWrites",                YES},
        {"supportsRenderTextureWrites",                 YES},
        {"supportsExtendedVertexFormats",               YES},
        {"supportsInvariantVertexPosition",             YES},
        {"supportsNonUniformThreadgroupSize",           YES},
        {"supportsShaderMinLODClamp",                   YES},
        {"supportsSamplerReductionMode",                YES},
        {"supportsSamplerCompareFunction",              YES},
        {"supportsMirrorClampToEdgeSamplerMode",        YES},
        {"supportsBlackOrWhiteSamplerBorderColors",     YES},
        {"supportsFastMathInfNaNPropagation",           YES},
        {"supportsFixedLinePointFillDepthGradient",     YES},
        {"supportsRelaxedTextureViewRequirements",      YES},
        {"supportsTextureOutOfBoundsReads",             YES},
        {"supportsLinearTextureFromSharedBuffer",       YES},
        {"supportsPullModelInterpolation",              YES},
        {"supportsSharedTextureHandles",                YES},
        {"supportsDynamicAttributeStride",              YES},
        {"supportsCountingOcclusionQuery",              YES},
        {"supportsBufferlessClientStorageTexture",      YES},
        {"isFramebufferReadSupported",                  YES},
        {"supportsProgrammableBlending",                YES},
        {"supportsFloat16InfNanFiltering",              YES},
        {"supportsDynamicLibraries",                    NO},
        {"supportsRenderDynamicLibraries",              NO},
        {"supportsRaytracing",                          NO},
        {"supportsRaytracingFromRender",                NO},
        {"supportsPrimitiveMotionBlur",                 NO},
        {"supportsFunctionPointers",                    NO},
        {"supportsFunctionPointersFromRender",          NO},
        {"supportsFunctionPointersFromMesh",            NO},
        {"supportsBinaryArchives",                      NO},
        {"supportsBinaryLibraries",                     NO},
        {"supportsAIRNTBinaryArchiveFunctionPointers",  NO},
        {"supportsAIRNTBinaryArchiveSpecializedFunctions", NO},
        {"supportsAIRNTBinaryArchiveStitchedFunctions", NO},
        {"supportsShaderBarycentricCoordinates",        NO},
        {"supportsMTL4Compiler",                        NO},
        {"supportsMemorylessRenderTargets",             NO},
        {"supportsTileShaders",                         NO},
        {"supportsRasterOrderGroups",                   NO},
        {"supportsSIMDGroup",                           NO},
        {"supportsNativeHardwareFP16",                  NO},
        {"supportsYCBCRFormats12",                      NO},
        {"supportsYCBCRPackedFormats12",                NO}
    };
    for (size_t i = 0; i < sizeof(kBoolCaps) / sizeof(kBoolCaps[0]); i++) {
        BOOL v = kBoolCaps[i].val;
        add_method(k, sup, kBoolCaps[i].name, ^BOOL(id self) {
            (void)self;
            return v;
        }, "B@:");
    }

    /* Dynamic isHeadless: query RDNA4Core's RDNA4Headless property in IORegistry
     * so macOS CoreImage & system UI daemons (iconservicesagent, screencaptureui,
     * mediaanalysisd, Dock, Finder) prefer the display-attached GPU when no monitor
     * is connected to the RX 9060 XT eGPU, while automatically reporting NO once a
     * display is attached (and NO on standalone test devices). */
    {
        SEL headlessSel = sel_registerName("isHeadless");
        Method hmSup = (sup && sup != [NSObject class]) ? class_getInstanceMethod(sup, headlessSel) : nullptr;
        typedef BOOL (*headless_fn)(id, SEL);
        headless_fn origSupHeadless = hmSup ? (headless_fn)method_getImplementation(hmSup) : nullptr;
        add_method(k, sup, "isHeadless", ^BOOL(id self) {
            {
                std::lock_guard<std::mutex> lk(g_ctx_mu);
                if (g_standalone_map.find((__bridge void *)self) != g_standalone_map.end()) {
                    return NO;
                }
            }
            bool found = false;
            BOOL headless = rdna4_query_ioreg_headless(&found);
            if (found) return headless;
            return origSupHeadless ? origSupHeadless(self, headlessSel) : NO;
        }, "B@:");
    }

    /* MSAA sample counts: 1x, 2x, 4x, 8x! */
    add_method(k, sup, "supportsTextureSampleCount:", ^BOOL(id self, NSUInteger count) {
        (void)self;
        return (count == 1 || count == 2 || count == 4 || count == 8);
    }, "B@:Q");

    add_method(k, sup, "supportsSampleCount:", ^BOOL(id self, NSUInteger count) {
        (void)self;
        return (count == 1 || count == 2 || count == 4 || count == 8);
    }, "B@:Q");

    /* Metal 3 / Mac2 / Common3 Family Support */
    add_method(k, sup, "supportsFamily:", ^BOOL(id self, MTLGPUFamily family) {
        (void)self;
        NSInteger f = (NSInteger)family;
        return (f == 2001 || f == 2002 ||          /* Mac1, Mac2 */
                (f >= 3001 && f <= 3003) ||        /* Common1..3 */
                f == 5001);                        /* Metal3 */
    }, "B@:q");

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    add_method(k, sup, "supportsFeatureSet:", ^BOOL(id self, MTLFeatureSet set) {
        (void)self;
        NSUInteger s = (NSUInteger)set;
        return (s >= 10000 && s <= 10005 && s != 10002);
    }, "B@:Q");
#pragma clang diagnostic pop

    add_method(k, sup, "supportsVertexAmplificationCount:", ^BOOL(id self, NSUInteger count) {
        (void)self;
        return count == 1;
    }, "B@:Q");

    /* Numeric Device Limits (for QuartzCore / Metal / AppleMetalOpenGLRenderer) */
    static const struct { const char *name; uint64_t val; } kU64Limits[] = {
        {"maxTextureWidth1D",                       16384},
        {"maxTextureWidth2D",                       16384},
        {"maxTextureHeight2D",                      16384},
        {"maxTextureWidth3D",                       2048},
        {"maxTextureHeight3D",                      2048},
        {"maxTextureDepth3D",                       2048},
        {"maxTextureDimensionCube",                 16384},
        {"maxTextureLayers",                        2048},
        {"maxTextureBufferWidth",                   134217728},
        {"maxColorAttachments",                     8},
        {"maxVertexBuffers",                        31},
        {"maxFragmentBuffers",                      31},
        {"maxComputeBuffers",                       31},
        {"maxFragmentTextures",                     128},
        {"maxComputeTextures",                      128},
        {"maxFragmentSamplers",                     16},
        {"maxComputeSamplers",                      16},
        {"maxVertexAttributes",                     31},
        {"maxInterpolants",                         32},
        {"maxInterpolatedComponents",               124},
        {"maxTotalComputeThreadsPerThreadgroup",    1024},
        {"maxComputeThreadgroupMemory",             65536},
        {"maxConstantBufferArguments",              31},
        {"maxFunctionConstantIndices",              65536},
        {"maxTessellationFactor",                   64},
        {"maxCustomSamplePositions",                16},
        {"linearTextureAlignmentBytes",             256},
        {"deviceLinearTextureAlignmentBytes",       256},
        {"deviceLinearReadOnlyTextureAlignmentBytes", 256},
        {"iosurfaceTextureAlignmentBytes",          16},
        {"iosurfaceReadOnlyTextureAlignmentBytes",  16},
        {"minConstantBufferAlignmentBytes",         32},
        {"minBufferNoCopyAlignmentBytes",           4096},
        {"maxComputeThreadgroupMemoryAlignmentBytes", 16}
    };
    for (size_t i = 0; i < sizeof(kU64Limits) / sizeof(kU64Limits[0]); i++) {
        uint64_t v = kU64Limits[i].val;
        SEL sel = sel_registerName(kU64Limits[i].name);
        Method m = sup ? class_getInstanceMethod(sup, sel) : nullptr;
        char rt[8] = {'Q', 0};
        if (m) method_getReturnType(m, rt, sizeof(rt));
        if (rt[0] == 'I' || rt[0] == 'i') {
            uint32_t v32 = (uint32_t)v;
            add_method(k, sup, kU64Limits[i].name, ^uint32_t(id self) {
                (void)self; return v32;
            }, "I@:");
        } else {
            add_method(k, sup, kU64Limits[i].name, ^uint64_t(id self) {
                (void)self; return v;
            }, "Q@:");
        }
    }

    add_method(k, sup, "minimumLinearTextureAlignmentForPixelFormat:", ^NSUInteger(id self, MTLPixelFormat fmt) {
        (void)self; (void)fmt; return 256;
    }, "Q@:Q");

    add_method(k, sup, "minimumTextureBufferAlignmentForPixelFormat:", ^NSUInteger(id self, MTLPixelFormat fmt) {
        (void)self; (void)fmt; return 256;
    }, "Q@:Q");

    add_method(k, sup, "heapBufferSizeAndAlignWithLength:options:", ^MTLSizeAndAlign(id self, NSUInteger len, MTLResourceOptions opts) {
        (void)self; (void)opts;
        return (MTLSizeAndAlign){len, 256};
    }, "{?=QQ}@:QQ");

    /* Prevent -[_MTLCommandQueue dealloc] -> [_dev _purgeDevice] ->
     * MTLIOAccelCommandBufferStoragePoolPurge SEGV on NULL IOAccel pools. */
    add_method(k, sup, "_purgeDevice", ^void(id self) {
        (void)self;
    }, "v@:");

    /* =====================================================================
     * Command Queues (all new* IMPs return +1 via __bridge_retained void *)
     * ===================================================================== */
    add_method(k, sup, "newCommandQueue", ^void *(id self) {
        id obj = [[RDNA4MTLCommandQueue alloc] initWithDevice:(id<MTLDevice>)self
                                                          ctx:ensure_device_ctx(self)
                                        maxCommandBufferCount:64];
        return (__bridge_retained void *)obj;
    }, "@@:");

    add_method(k, sup, "newCommandQueueWithMaxCommandBufferCount:", ^void *(id self, NSUInteger maxCount) {
        id obj = [[RDNA4MTLCommandQueue alloc] initWithDevice:(id<MTLDevice>)self
                                                          ctx:ensure_device_ctx(self)
                                        maxCommandBufferCount:maxCount];
        return (__bridge_retained void *)obj;
    }, "@@:Q");

    add_method(k, sup, "newCommandQueueWithDescriptor:", ^void *(id self, MTLCommandQueueDescriptor *desc) {
        NSUInteger maxCount = desc ? desc.maxCommandBufferCount : 64;
        id obj = [[RDNA4MTLCommandQueue alloc] initWithDevice:(id<MTLDevice>)self
                                                          ctx:ensure_device_ctx(self)
                                        maxCommandBufferCount:maxCount];
        return (__bridge_retained void *)obj;
    }, "@@:@");

    /* =====================================================================
     * Buffers, Textures, Samplers, DepthStencil, Events, Fences
     * ===================================================================== */
    add_method(k, sup, "newBufferWithLength:options:", ^void *(id self, NSUInteger length, MTLResourceOptions opts) {
        id obj = [[RDNA4MTLBuffer alloc] initWithDevice:(id<MTLDevice>)self
                                                    ctx:ensure_device_ctx(self)
                                                 length:length
                                                options:opts
                                                  bytes:nullptr];
        return (__bridge_retained void *)obj;
    }, "@@:QQ");

    add_method(k, sup, "newBufferWithBytes:length:options:", ^void *(id self, const void *ptr, NSUInteger length, MTLResourceOptions opts) {
        id obj = [[RDNA4MTLBuffer alloc] initWithDevice:(id<MTLDevice>)self
                                                    ctx:ensure_device_ctx(self)
                                                 length:length
                                                options:opts
                                                  bytes:ptr];
        return (__bridge_retained void *)obj;
    }, "@@:^vQQ");

    add_method(k, sup, "newBufferWithBytesNoCopy:length:options:deallocator:",
               ^void *(id self, void *ptr, NSUInteger length, MTLResourceOptions opts, void (^dealloc)(void *, NSUInteger)) {
        RDNA4MTLBuffer *obj = [[RDNA4MTLBuffer alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                         bytesNoCopy:ptr
                                                              length:length
                                                             options:opts
                                                         deallocator:dealloc];
        return (__bridge_retained void *)obj;
    }, "@@:^vQQ@?");

    add_method(k, sup, "newTextureWithDescriptor:", ^void *(id self, MTLTextureDescriptor *desc) {
        id obj = [[RDNA4MTLTexture alloc] initWithDevice:(id<MTLDevice>)self
                                                     ctx:ensure_device_ctx(self)
                                              descriptor:desc
                                               iosurface:nullptr
                                                   plane:0];
        return (__bridge_retained void *)obj;
    }, "@@:@");

    add_method(k, sup, "newTextureWithDescriptor:iosurface:plane:",
               ^void *(id self, MTLTextureDescriptor *desc, IOSurfaceRef surf, NSUInteger plane) {
        id obj = [[RDNA4MTLTexture alloc] initWithDevice:(id<MTLDevice>)self
                                                     ctx:ensure_device_ctx(self)
                                              descriptor:desc
                                               iosurface:surf
                                                   plane:plane];
        return (__bridge_retained void *)obj;
    }, "@@:@^{__IOSurface=}Q");

    add_method(k, sup, "newSamplerStateWithDescriptor:", ^void *(id self, MTLSamplerDescriptor *desc) {
        id obj = [[RDNA4MTLSamplerState alloc] initWithDevice:(id<MTLDevice>)self
                                                          ctx:ensure_device_ctx(self)
                                                   descriptor:desc];
        return (__bridge_retained void *)obj;
    }, "@@:@");

    add_method(k, sup, "newDepthStencilStateWithDescriptor:", ^void *(id self, MTLDepthStencilDescriptor *desc) {
        id obj = [[RDNA4MTLDepthStencilState alloc] initWithDevice:(id<MTLDevice>)self
                                                        descriptor:desc];
        return (__bridge_retained void *)obj;
    }, "@@:@");

    add_method(k, sup, "newSharedEvent", ^void *(id self) {
        id obj = [[RDNA4MTLSharedEvent alloc] initWithDevice:(id<MTLDevice>)self];
        return (__bridge_retained void *)obj;
    }, "@@:");

    add_method(k, sup, "newEvent", ^void *(id self) {
        id obj = [[RDNA4MTLSharedEvent alloc] initWithDevice:(id<MTLDevice>)self];
        return (__bridge_retained void *)obj;
    }, "@@:");

    add_method(k, sup, "newFence", ^void *(id self) {
        id obj = [[RDNA4MTLFence alloc] initWithDevice:(id<MTLDevice>)self];
        return (__bridge_retained void *)obj;
    }, "@@:");

    /* =====================================================================
     * Libraries, GLCoreIR Functions & Render/Compute Pipelines
     * ===================================================================== */
    add_method(k, sup, "newLibraryWithData:error:", ^void *(id self, dispatch_data_t data, NSError **error) {
        if (error) *error = nil;
        if (!data) return nullptr;
        NSData *nsd = [data isKindOfClass:[NSData class]] ? (NSData *)data : nil;
        if (!nsd) {
            const void *buf = nullptr;
            size_t sz = 0;
            dispatch_data_t mapped = dispatch_data_create_map(data, &buf, &sz);
            if (mapped && buf && sz > 0) {
                nsd = [NSData dataWithBytes:buf length:sz];
            }
        }
        id obj = [[RDNA4MTLLibrary alloc] initWithDevice:(id<MTLDevice>)self
                                                     ctx:ensure_device_ctx(self)
                                                    data:nsd
                                                   error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithFile:error:", ^void *(id self, NSString *path, NSError **error) {
        if (error) *error = nil;
        NSData *nsd = [NSData dataWithContentsOfFile:path options:0 error:error];
        if (!nsd) return nullptr;
        id obj = [[RDNA4MTLLibrary alloc] initWithDevice:(id<MTLDevice>)self
                                                     ctx:ensure_device_ctx(self)
                                                    data:nsd
                                                   error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithURL:error:", ^void *(id self, NSURL *url, NSError **error) {
        if (error) *error = nil;
        NSData *nsd = [NSData dataWithContentsOfURL:url options:0 error:error];
        if (!nsd) return nullptr;
        id obj = [[RDNA4MTLLibrary alloc] initWithDevice:(id<MTLDevice>)self
                                                     ctx:ensure_device_ctx(self)
                                                    data:nsd
                                                   error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@^@");

    /* Stitched libraries, CoreImage DAG/Filter SPIs, dynamic libraries & binary archives:
     * NEVER fall through to -[_MTLDevice newLibraryWithStitchedDescriptor:error:] etc.,
     * which dereference NULL in createStitchingScriptHash() when given RDNA4MTLFunction
     * objects (crashing iconservicesagent, screencaptureui, mediaanalysisd!).
     * Return nil + clean MTLLibraryErrorUnsupported so CoreImage gracefully falls back. */
    add_method(k, sup, "newLibraryWithStitchedDescriptor:error:",
               ^void *(id self, id desc, NSError **error) {
        (void)self; (void)desc;
        if (error) *error = rdna4_unsupported_lib_error(@"Function stitching is not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithStitchedDescriptor:completionHandler:",
               ^void(id self, id desc, void (^handler)(id, NSError *)) {
        (void)self; (void)desc;
        if (handler) handler(nil, rdna4_unsupported_lib_error(@"Function stitching is not supported on RDNA4MTLDevice"));
    }, "v@:@@?");

    add_method(k, sup, "newLibraryWithStitchedDescriptorSPI:error:",
               ^void *(id self, id desc, NSError **error) {
        (void)self; (void)desc;
        if (error) *error = rdna4_unsupported_lib_error(@"Function stitching SPI is not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithStitchedDescriptor:destinationBinaryArchive:error:",
               ^void *(id self, id desc, id archive, NSError **error) {
        (void)self; (void)desc; (void)archive;
        if (error) *error = rdna4_unsupported_lib_error(@"Function stitching with binary archive is not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    add_method(k, sup, "newLibraryWithDAG:functions:error:",
               ^void *(id self, id dag, id funcs, NSError **error) {
        (void)self; (void)dag; (void)funcs;
        if (error) *error = rdna4_unsupported_lib_error(@"DAG library stitching is not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    add_method(k, sup, "newLibraryWithCIFilters:imageFilterFunctionInfo:error:",
               ^void *(id self, id filters, const void *info, NSError **error) {
        (void)self; (void)filters; (void)info;
        if (error) *error = rdna4_unsupported_lib_error(@"CIFilter stitched libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@r^v^@");

    add_method(k, sup, "newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
               ^void *(id self, id funcs, const void *info, NSError **error) {
        (void)self; (void)funcs; (void)info;
        if (error) *error = rdna4_unsupported_lib_error(@"ImageFilter stitched libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@r^v^@");

    add_method(k, sup, "newLibraryWithFunctionArray:error:",
               ^void *(id self, id funcs, NSError **error) {
        (void)self; (void)funcs;
        if (error) *error = rdna4_unsupported_lib_error(@"Function array libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithMPSGraphPackageURL:name:error:",
               ^void *(id self, NSURL *url, NSString *name, NSError **error) {
        (void)self; (void)url; (void)name;
        if (error) *error = rdna4_unsupported_lib_error(@"MPSGraph package libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    add_method(k, sup, "newLibraryWithMetalPackageURL:error:",
               ^void *(id self, NSURL *url, NSError **error) {
        (void)self; (void)url;
        if (error) *error = rdna4_unsupported_lib_error(@"Metal package libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    /* Dynamic libraries (supportsDynamicLibraries == NO) */
    add_method(k, sup, "newDynamicLibrary:error:",
               ^void *(id self, id lib, NSError **error) {
        (void)self; (void)lib;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newDynamicLibrary:computeDescriptor:error:",
               ^void *(id self, id lib, id desc, NSError **error) {
        (void)self; (void)lib; (void)desc;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    add_method(k, sup, "newDynamicLibraryWithURL:error:",
               ^void *(id self, NSURL *url, NSError **error) {
        (void)self; (void)url;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newDynamicLibraryFromURL:error:",
               ^void *(id self, NSURL *url, NSError **error) {
        (void)self; (void)url;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newDynamicLibraryWithURL:options:error:",
               ^void *(id self, NSURL *url, NSUInteger opts, NSError **error) {
        (void)self; (void)url; (void)opts;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@Q^@");

    add_method(k, sup, "newDynamicLibraryWithDescriptor:error:",
               ^void *(id self, id desc, NSError **error) {
        (void)self; (void)desc;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "_newDynamicLibraryWithDescriptor:computeDescriptor:error:",
               ^void *(id self, id desc, id cdesc, NSError **error) {
        (void)self; (void)desc; (void)cdesc;
        if (error) *error = rdna4_unsupported_lib_error(@"Dynamic libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    /* Binary archives & pipeline libraries (supportsBinaryArchives == NO) */
    add_method(k, sup, "newBinaryArchiveWithDescriptor:error:",
               ^void *(id self, id desc, NSError **error) {
        (void)self; (void)desc;
        if (error) *error = rdna4_unsupported_lib_error(@"Binary archives are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newBinaryLibraryWithOptions:url:error:",
               ^void *(id self, NSUInteger opts, NSURL *url, NSError **error) {
        (void)self; (void)opts; (void)url;
        if (error) *error = rdna4_unsupported_lib_error(@"Binary libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:Q@^@");

    add_method(k, sup, "newArchiveWithURL:error:",
               ^void *(id self, NSURL *url, NSError **error) {
        (void)self; (void)url;
        if (error) *error = rdna4_unsupported_lib_error(@"Binary archives are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newPipelineLibraryWithFilePath:error:",
               ^void *(id self, NSString *path, NSError **error) {
        (void)self; (void)path;
        if (error) *error = rdna4_unsupported_lib_error(@"Pipeline libraries are not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@^@");

    add_method(k, sup, "newLibraryWithDescriptor:destinationBinaryArchive:error:",
               ^void *(id self, id desc, id archive, NSError **error) {
        (void)self; (void)desc; (void)archive;
        if (error) *error = rdna4_unsupported_lib_error(@"Binary archive library compilation is not supported on RDNA4MTLDevice");
        return nullptr;
    }, "@@:@@^@");

    /* AppleMetalOpenGLRenderer SPIs: newFunctionWithGLCoreIR:... */
    add_method(k, sup, "newFunctionWithGLCoreIR:inputsDescription:functionType:",
               ^void *(id self, id irData, id inputsDesc, MTLFunctionType funcType) {
        const void *bytes = nullptr;
        size_t len = 0;
        __attribute__((objc_precise_lifetime)) dispatch_data_t mapped = nil;
        if ([irData isKindOfClass:[NSData class]]) {
            bytes = [(NSData *)irData bytes];
            len   = [(NSData *)irData length];
        } else if (irData) {
            /* Handle dispatch_data_t if passed by AppleMetalOpenGLRenderer */
            mapped = dispatch_data_create_map((dispatch_data_t)irData, &bytes, &len);
        }
        id obj = rdna4_create_glcore_ir_function((id<MTLDevice>)self, ensure_device_ctx(self),
                                                 bytes, len, inputsDesc, funcType);
        (void)mapped;
        return (__bridge_retained void *)obj;
    }, "@@:@@Q");

    add_method(k, sup, "newFunctionWithGLCoreIR:", ^void *(id self, id irData) {
        const void *bytes = nullptr;
        size_t len = 0;
        __attribute__((objc_precise_lifetime)) dispatch_data_t mapped = nil;
        if ([irData isKindOfClass:[NSData class]]) {
            bytes = [(NSData *)irData bytes];
            len   = [(NSData *)irData length];
        } else if (irData) {
            mapped = dispatch_data_create_map((dispatch_data_t)irData, &bytes, &len);
        }
        id obj = rdna4_create_glcore_ir_function((id<MTLDevice>)self, ensure_device_ctx(self),
                                                 bytes, len, nil, MTLFunctionTypeVertex);
        (void)mapped;
        return (__bridge_retained void *)obj;
    }, "@@:@");

    /* Render Pipeline State Creation (always clear *error on success for Premiere/Metal contract!) */
    add_method(k, sup, "newRenderPipelineStateWithDescriptor:error:",
               ^void *(id self, MTLRenderPipelineDescriptor *desc, NSError **error) {
        if (error) *error = nil;
        id obj = [[RDNA4MTLRenderPipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                          descriptor:desc
                                                          reflection:nullptr
                                                               error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@^@");

    add_method(k, sup, "newRenderPipelineStateWithDescriptor:options:reflection:error:",
               ^void *(id self, MTLRenderPipelineDescriptor *desc, MTLPipelineOption options,
                       MTLRenderPipelineReflection **reflection, NSError **error) {
        (void)options;
        if (error) *error = nil;
        RDNA4MTLRenderPipelineReflection *refl = nil;
        RDNA4MTLRenderPipelineState *pso = [[RDNA4MTLRenderPipelineState alloc]
            initWithDevice:(id<MTLDevice>)self
                       ctx:ensure_device_ctx(self)
                descriptor:desc
                reflection:&refl
                     error:error];
        if (pso && error) *error = nil;
        if (reflection) *reflection = (MTLRenderPipelineReflection *)refl;
        return (__bridge_retained void *)pso;
    }, "@@:@Q^@^@");

    add_method(k, sup, "newRenderPipelineStateWithDescriptor:completionHandler:",
               ^void(id self, MTLRenderPipelineDescriptor *desc, MTLNewRenderPipelineStateCompletionHandler handler) {
        NSError *err = nil;
        id pso = [[RDNA4MTLRenderPipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                          descriptor:desc
                                                          reflection:nullptr
                                                               error:&err];
        if (handler) handler(pso, err);
    }, "v@:@@?");

    add_method(k, sup, "newRenderPipelineStateWithDescriptor:options:completionHandler:",
               ^void(id self, MTLRenderPipelineDescriptor *desc, MTLPipelineOption options,
                     MTLNewRenderPipelineStateWithReflectionCompletionHandler handler) {
        (void)options;
        NSError *err = nil;
        RDNA4MTLRenderPipelineReflection *refl = nil;
        id pso = [[RDNA4MTLRenderPipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                          descriptor:desc
                                                          reflection:&refl
                                                               error:&err];
        if (handler) handler(pso, (MTLRenderPipelineReflection *)refl, err);
    }, "v@:@Q@?");

    /* Compute Pipeline State Creation */
    add_method(k, sup, "newComputePipelineStateWithFunction:error:",
               ^void *(id self, id<MTLFunction> fn, NSError **error) {
        if (error) *error = nil;
        id obj = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                  ctx:ensure_device_ctx(self)
                                                             function:fn
                                                                error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@^@");

    add_method(k, sup, "newComputePipelineStateWithFunction:options:reflection:error:",
               ^void *(id self, id<MTLFunction> fn, MTLPipelineOption options,
                       MTLComputePipelineReflection **reflection, NSError **error) {
        (void)options;
        if (error) *error = nil;
        if (reflection) *reflection = nil;
        id obj = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                  ctx:ensure_device_ctx(self)
                                                             function:fn
                                                                error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@Q^@^@");

    add_method(k, sup, "newComputePipelineStateWithDescriptor:options:reflection:error:",
               ^void *(id self, MTLComputePipelineDescriptor *desc, MTLPipelineOption options,
                       MTLComputePipelineReflection **reflection, NSError **error) {
        (void)options;
        if (error) *error = nil;
        if (reflection) *reflection = nil;
        id obj = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                  ctx:ensure_device_ctx(self)
                                                             function:desc.computeFunction
                                                                error:error];
        if (obj && error) *error = nil;
        return (__bridge_retained void *)obj;
    }, "@@:@Q^@^@");

    add_method(k, sup, "newComputePipelineStateWithFunction:completionHandler:",
               ^void(id self, id<MTLFunction> fn, MTLNewComputePipelineStateCompletionHandler handler) {
        NSError *err = nil;
        id pso = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                            function:fn
                                                               error:&err];
        if (handler) handler(pso, err);
    }, "v@:@@?");

    add_method(k, sup, "newComputePipelineStateWithFunction:options:completionHandler:",
               ^void(id self, id<MTLFunction> fn, MTLPipelineOption options,
                     MTLNewComputePipelineStateWithReflectionCompletionHandler handler) {
        (void)options;
        NSError *err = nil;
        id pso = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                            function:fn
                                                               error:&err];
        if (handler) handler(pso, nil, err);
    }, "v@:@Q@?");

    add_method(k, sup, "newComputePipelineStateWithDescriptor:options:completionHandler:",
               ^void(id self, MTLComputePipelineDescriptor *desc, MTLPipelineOption options,
                     MTLNewComputePipelineStateWithReflectionCompletionHandler handler) {
        (void)options;
        NSError *err = nil;
        id pso = [[RDNA4MTLComputePipelineState alloc] initWithDevice:(id<MTLDevice>)self
                                                                 ctx:ensure_device_ctx(self)
                                                            function:desc.computeFunction
                                                               error:&err];
        if (handler) handler(pso, nil, err);
    }, "v@:@Q@?");
}

/* =========================================================================
 * Bundle Constructor: Register RDNA4MTLDevice Subclassing MTLIOAccelDevice
 * ========================================================================= */
__attribute__((constructor))
static void rdna4_mtl_plugin_init(void) {
    /* Keep CoreImage CIKL string kernels off the nil -[_MTLDevice compiler]
     * stitchable-reflection path (fixes Preview Adjust Color & CIKL crashes).
     * Never overwrite an explicit user-supplied value. */
    if (getenv("CI_USE_MTL_DAG_FOR_CIKL_SRC") == nullptr) {
        setenv("CI_USE_MTL_DAG_FOR_CIKL_SRC", "0", 0);
    }

    if (objc_getClass("RDNA4MTLDevice") != Nil) {
        return;
    }

    Class sup = objc_getClass("MTLIOAccelDevice");
    if (!sup) {
        sup = [NSObject class];
    }

    Class k = objc_allocateClassPair(sup, "RDNA4MTLDevice", 0);
    if (!k) {
        return;
    }

    rdna4_install_safe_resolver(k);
    rdna4_install_device_methods(k, sup);

    /* Declare formal conformance to MTLDevice & MTLDeviceSPI (required by MTLAddDevice!) */
    const char *protos[] = {"MTLDevice", "MTLDeviceSPI"};
    for (size_t i = 0; i < 2; i++) {
        Protocol *p = objc_getProtocol(protos[i]);
        if (p) class_addProtocol(k, p);
    }

    objc_registerClassPair(k);
}
