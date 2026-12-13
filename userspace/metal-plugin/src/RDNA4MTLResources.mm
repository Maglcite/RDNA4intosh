/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Metal 3 resource classes: RDNA4MTLBuffer, RDNA4MTLTexture (with swizzleKey,
 * makeTextureViewRscIfNeeded, IOSurface, BC1-BC7, MSAA), RDNA4MTLSamplerState,
 * RDNA4MTLDepthStencilState, RDNA4MTLSharedEvent, RDNA4MTLFence.
 */

#import "RDNA4MTLInternal.h"

#include <mutex>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"

static uint32_t storage_mode_from_options(MTLResourceOptions options) {
    NSUInteger mode = (options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift;
    return (uint32_t)mode;
}

/* =========================================================================
 * RDNA4MTLBuffer
 * ========================================================================= */
@implementation RDNA4MTLBuffer

+ (void)initialize {
    if (self == [RDNA4MTLBuffer class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                         bytes:(const void *)bytes {
    self = [super init];
    if (!self) return nil;
    _device  = device;
    _ctx     = ctx;
    _options = options;
    uint32_t sm = storage_mode_from_options(options);
    _vkBuf = rdna4_vk_buffer_create(ctx, length ? length : 16, sm, bytes);
    if (!_vkBuf) return nil;
    return self;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                   bytesNoCopy:(void *)ptr
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator {
    self = [super init];
    if (!self) return nil;
    _device  = device;
    _ctx     = ctx;
    _options = options;
    uint32_t sm = storage_mode_from_options(options);
    _vkBuf = rdna4_vk_buffer_create_nocopy(ctx, ptr, length ? length : 16, sm);
    if (!_vkBuf) return nil;
    if (deallocator) {
        _noCopyPtr    = ptr;
        _noCopyLength = length;
        _deallocator  = [deallocator copy];
    }
    return self;
}

- (void)dealloc {
    if (_vkBuf) {
        rdna4_vk_buffer_destroy(_ctx, _vkBuf);
        _vkBuf = nullptr;
    }
    if (_deallocator && _noCopyPtr) {
        void (^cb)(void *, NSUInteger) = _deallocator;
        void *p = _noCopyPtr;
        NSUInteger len = _noCopyLength;
        _deallocator = nil;
        _noCopyPtr = nullptr;
        cb(p, len);
    }
}

- (rdna4_vk_buffer_t *)vkBuffer { return _vkBuf; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)length { return _vkBuf ? (NSUInteger)_vkBuf->size : 0; }
- (void *)contents { return _vkBuf ? _vkBuf->mapped_ptr : nullptr; }
- (uint64_t)gpuAddress {
    if (!_vkBuf) return 0;
    return _vkBuf->device_address ? _vkBuf->device_address
                                  : (0x0000001000000000ull + (_vkBuf->id << 20));
}

- (MTLStorageMode)storageMode {
    return (MTLStorageMode)(_vkBuf ? _vkBuf->storage_mode : RDNA4_STORAGE_SHARED);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)(_options & MTLResourceCPUCacheModeMask);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)((_options & MTLResourceHazardTrackingModeMask) >> 8);
}
- (MTLResourceOptions)resourceOptions { return _options; }
- (NSUInteger)allocatedSize { return _vkBuf ? (NSUInteger)_vkBuf->size : 0; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }

- (void)didModifyRange:(NSRange)range {
    if (_vkBuf) {
        rdna4_vk_note_did_modify_range(_ctx, _vkBuf, (uint64_t)range.location, (uint64_t)range.length);
    }
}

/* Honest resource completion SPIs (AppleMetalOpenGLRenderer staging-ring safety!) */
- (BOOL)isComplete {
    if (!_vkBuf || !_ctx) return YES;
    return rdna4_vk_resource_is_complete(_ctx, _vkBuf->last_submit_ticket) ? YES : NO;
}

- (void)waitUntilComplete {
    if (!_vkBuf || !_ctx) return;
    rdna4_vk_resource_wait_complete(_ctx, _vkBuf->last_submit_ticket);
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return state == MTLPurgeableStateKeepCurrent ? MTLPurgeableStateNonVolatile : state;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    (void)offset; (void)bytesPerRow;
    RDNA4MTLTexture *tex = [[RDNA4MTLTexture alloc] initWithDevice:_device
                                                               ctx:_ctx
                                                        descriptor:descriptor
                                                         iosurface:nullptr
                                                             plane:0];
    if (tex) tex->_parentBuffer = self;
    return tex;
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range { (void)marker; (void)range; }
- (void)removeAllDebugMarkers {}

@end

/* =========================================================================
 * RDNA4MTLTexture
 * ========================================================================= */
@implementation RDNA4MTLTexture

+ (void)initialize {
    if (self == [RDNA4MTLTexture class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLTextureDescriptor *)desc
                     iosurface:(IOSurfaceRef)surface
                         plane:(NSUInteger)plane {
    self = [super init];
    if (!self) return nil;
    _device         = device;
    _ctx            = ctx;
    _iosurface      = surface ? (IOSurfaceRef)CFRetain(surface) : nullptr;
    _iosurfacePlane = plane;
    _options        = desc.resourceOptions;
    _swizzle        = desc.swizzle;

    rdna4_vk_texture_desc_t vd = {};
    vd.mtl_texture_type   = (uint32_t)desc.textureType;
    vd.mtl_pixel_format   = (uint32_t)desc.pixelFormat;
    vd.width              = (uint32_t)(desc.width ? desc.width : 1);
    vd.height             = (uint32_t)(desc.height ? desc.height : 1);
    vd.depth              = (uint32_t)(desc.depth ? desc.depth : 1);
    vd.mipmap_level_count = (uint32_t)(desc.mipmapLevelCount ? desc.mipmapLevelCount : 1);
    vd.sample_count       = (uint32_t)(desc.sampleCount ? desc.sampleCount : 1);
    vd.array_length       = (uint32_t)(desc.arrayLength ? desc.arrayLength : 1);
    vd.usage              = (uint32_t)desc.usage;
    vd.storage_mode       = (uint32_t)desc.storageMode;
    vd.swizzle[0]         = (uint8_t)_swizzle.red;
    vd.swizzle[1]         = (uint8_t)_swizzle.green;
    vd.swizzle[2]         = (uint8_t)_swizzle.blue;
    vd.swizzle[3]         = (uint8_t)_swizzle.alpha;
    if (surface) {
        vd.iosurface_id  = IOSurfaceGetID(surface);
        vd.iosurface_ref = (void *)surface;
    }

    _vkTex = rdna4_vk_texture_create(ctx, &vd);
    if (!_vkTex) {
        if (_iosurface) {
            CFRelease(_iosurface);
            _iosurface = nullptr;
        }
        return nil;
    }
    return self;
}

- (instancetype)initViewWithParent:(RDNA4MTLTexture *)parent
                       pixelFormat:(MTLPixelFormat)pixelFormat
                       textureType:(MTLTextureType)textureType
                            levels:(NSRange)levelRange
                            slices:(NSRange)sliceRange
                           swizzle:(MTLTextureSwizzleChannels)swizzle {
    self = [super init];
    if (!self) return nil;
    _device        = parent->_device;
    _ctx           = parent->_ctx;
    _parentTexture = parent;
    _options       = parent->_options;
    _swizzle       = swizzle;

    uint8_t sw[4] = {(uint8_t)swizzle.red, (uint8_t)swizzle.green,
                     (uint8_t)swizzle.blue, (uint8_t)swizzle.alpha};
    _vkTex = rdna4_vk_texture_create_view(_ctx, parent->_vkTex,
                                          (uint32_t)pixelFormat,
                                          (uint32_t)textureType,
                                          (uint32_t)levelRange.location,
                                          (uint32_t)levelRange.length,
                                          (uint32_t)sliceRange.location,
                                          (uint32_t)sliceRange.length,
                                          sw);
    if (!_vkTex) return nil;
    return self;
}

- (void)dealloc {
    if (_vkTex) {
        rdna4_vk_texture_destroy(_ctx, _vkTex);
        _vkTex = nullptr;
    }
    if (_iosurface) {
        CFRelease(_iosurface);
        _iosurface = nullptr;
    }
}

- (rdna4_vk_texture_t *)vkTexture { return _vkTex; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (MTLTextureType)textureType { return (MTLTextureType)_vkTex->desc.mtl_texture_type; }
- (MTLPixelFormat)pixelFormat { return (MTLPixelFormat)_vkTex->desc.mtl_pixel_format; }
- (NSUInteger)width { return _vkTex->desc.width; }
- (NSUInteger)height { return _vkTex->desc.height; }
- (NSUInteger)depth { return _vkTex->desc.depth; }
- (NSUInteger)mipmapLevelCount { return _vkTex->desc.mipmap_level_count; }
- (NSUInteger)sampleCount { return _vkTex->desc.sample_count; }
- (NSUInteger)arrayLength { return _vkTex->desc.array_length; }
- (MTLTextureUsage)usage { return (MTLTextureUsage)_vkTex->desc.usage; }
- (MTLStorageMode)storageMode { return (MTLStorageMode)_vkTex->desc.storage_mode; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)allowGPUOptimizedContents { return YES; }
- (id<MTLTexture>)parentTexture { return _parentTexture; }
- (NSUInteger)parentRelativeLevel { return _vkTex->base_mip; }
- (NSUInteger)parentRelativeSlice { return _vkTex->base_slice; }
- (id<MTLBuffer>)buffer { return _parentBuffer; }
- (NSUInteger)bufferOffset { return 0; }
- (NSUInteger)bufferBytesPerRow { return 0; }
- (IOSurfaceRef)iosurface { return _iosurface; }
- (NSUInteger)iosurfacePlane { return _iosurfacePlane; }
- (MTLTextureSwizzleChannels)swizzle { return _swizzle; }

/* AppleMetalOpenGLRenderer SPIs! */
- (uint32_t)swizzleKey {
    return (uint32_t)_swizzle.red |
           ((uint32_t)_swizzle.green << 8) |
           ((uint32_t)_swizzle.blue << 16) |
           ((uint32_t)_swizzle.alpha << 24);
}

- (id)makeTextureViewRscIfNeeded {
    return self;
}

- (BOOL)isDeviceLocalVRAM {
    return _vkTex ? (_vkTex->is_device_local ? YES : NO) : NO;
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    rdna4_vk_texture_upload_region(_ctx, _vkTex,
                                   (uint32_t)level, (uint32_t)slice,
                                   (uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
                                   (uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth,
                                   pixelBytes, bytesPerRow, bytesPerImage);
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region mipmapLevel:level slice:0
              withBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0];
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice {
    rdna4_vk_texture_download_region(_ctx, _vkTex,
                                     (uint32_t)level, (uint32_t)slice,
                                     (uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
                                     (uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth,
                                     pixelBytes, bytesPerRow, bytesPerImage);
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0
        fromRegion:region mipmapLevel:level slice:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    return [[RDNA4MTLTexture alloc] initViewWithParent:self
                                           pixelFormat:pixelFormat
                                           textureType:self.textureType
                                                levels:NSMakeRange(0, self.mipmapLevelCount)
                                                slices:NSMakeRange(0, self.arrayLength)
                                               swizzle:_swizzle];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange {
    return [[RDNA4MTLTexture alloc] initViewWithParent:self
                                           pixelFormat:pixelFormat
                                           textureType:textureType
                                                levels:levelRange
                                                slices:sliceRange
                                               swizzle:_swizzle];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle {
    return [[RDNA4MTLTexture alloc] initViewWithParent:self
                                           pixelFormat:pixelFormat
                                           textureType:textureType
                                                levels:levelRange
                                                slices:sliceRange
                                               swizzle:swizzle];
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return state == MTLPurgeableStateKeepCurrent ? MTLPurgeableStateNonVolatile : state;
}

/* Honest resource completion SPIs (AppleMetalOpenGLRenderer texture staging safety!) */
- (BOOL)isComplete {
    if (!_vkTex || !_ctx) return YES;
    return rdna4_vk_resource_is_complete(_ctx, _vkTex->last_submit_ticket) ? YES : NO;
}

- (void)waitUntilComplete {
    if (!_vkTex || !_ctx) return;
    rdna4_vk_resource_wait_complete(_ctx, _vkTex->last_submit_ticket);
}

@end

/* =========================================================================
 * RDNA4MTLSamplerState (16x Anisotropy + Shadow Compare!)
 * ========================================================================= */
@implementation RDNA4MTLSamplerState

+ (void)initialize {
    if (self == [RDNA4MTLSamplerState class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLSamplerDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _ctx    = ctx;
    _label  = [desc.label copy];

    rdna4_vk_sampler_desc_t sd = {};
    sd.min_filter       = (uint32_t)desc.minFilter;
    sd.mag_filter       = (uint32_t)desc.magFilter;
    sd.mip_filter       = (uint32_t)desc.mipFilter;
    sd.max_anisotropy   = (uint32_t)(desc.maxAnisotropy ? desc.maxAnisotropy : 1);
    sd.s_address_mode   = (uint32_t)desc.sAddressMode;
    sd.t_address_mode   = (uint32_t)desc.tAddressMode;
    sd.r_address_mode   = (uint32_t)desc.rAddressMode;
    sd.border_color     = (uint32_t)desc.borderColor;
    sd.compare_function = (uint32_t)desc.compareFunction;
    sd.compare_enable   = (desc.compareFunction != MTLCompareFunctionNever);
    sd.lod_min_clamp    = desc.lodMinClamp;
    sd.lod_max_clamp    = desc.lodMaxClamp;
    sd.normalized_coords = desc.normalizedCoordinates ? true : false;

    _vkSampler = rdna4_vk_sampler_create(ctx, &sd);
    if (!_vkSampler) return nil;
    return self;
}

- (void)dealloc {
    if (_vkSampler) {
        rdna4_vk_sampler_destroy(_ctx, _vkSampler);
        _vkSampler = nullptr;
    }
}

- (rdna4_vk_sampler_t *)vkSampler { return _vkSampler; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

@end

/* =========================================================================
 * RDNA4MTLDepthStencilState
 * ========================================================================= */
@implementation RDNA4MTLDepthStencilState

+ (void)initialize {
    if (self == [RDNA4MTLDepthStencilState class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLDepthStencilDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label  = [desc.label copy];

    memset(&_desc, 0, sizeof(_desc));
    _desc.depth_compare_fn    = (uint32_t)desc.depthCompareFunction;
    _desc.depth_write_enabled = desc.depthWriteEnabled ? true : false;
    _desc.stencil_enabled     = (desc.frontFaceStencil != nil || desc.backFaceStencil != nil);

    /* Default both faces to Always (7) with full masks so a nil backFaceStencil or
     * frontFaceStencil never defaults to COMPARE_OP_NEVER (0) and discards fragments. */
    _desc.front_face.stencil_compare_fn = (uint32_t)MTLCompareFunctionAlways;
    _desc.front_face.read_mask          = 0xFFFFFFFFu;
    _desc.front_face.write_mask         = 0xFFFFFFFFu;
    _desc.back_face.stencil_compare_fn  = (uint32_t)MTLCompareFunctionAlways;
    _desc.back_face.read_mask           = 0xFFFFFFFFu;
    _desc.back_face.write_mask          = 0xFFFFFFFFu;

    if (desc.frontFaceStencil) {
        MTLStencilDescriptor *f = desc.frontFaceStencil;
        _desc.front_face.stencil_compare_fn    = (uint32_t)f.stencilCompareFunction;
        _desc.front_face.stencil_fail_op       = (uint32_t)f.stencilFailureOperation;
        _desc.front_face.depth_fail_op         = (uint32_t)f.depthFailureOperation;
        _desc.front_face.depth_stencil_pass_op = (uint32_t)f.depthStencilPassOperation;
        _desc.front_face.read_mask             = f.readMask;
        _desc.front_face.write_mask            = f.writeMask;
    }
    if (desc.backFaceStencil) {
        MTLStencilDescriptor *b = desc.backFaceStencil;
        _desc.back_face.stencil_compare_fn    = (uint32_t)b.stencilCompareFunction;
        _desc.back_face.stencil_fail_op       = (uint32_t)b.stencilFailureOperation;
        _desc.back_face.depth_fail_op         = (uint32_t)b.depthFailureOperation;
        _desc.back_face.depth_stencil_pass_op = (uint32_t)b.depthStencilPassOperation;
        _desc.back_face.read_mask             = b.readMask;
        _desc.back_face.write_mask            = b.writeMask;
    }
    return self;
}

- (const rdna4_vk_depth_stencil_desc_t *)vkDepthStencilDesc { return &_desc; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

@end

/* =========================================================================
 * RDNA4MTLSharedEvent & RDNA4MTLFence
 * ========================================================================= */
struct RDNA4EventWaiter {
    uint64_t                        target_value;
    dispatch_queue_t                queue;
    MTLSharedEventNotificationBlock block;
};

struct RDNA4SharedEventState {
    std::mutex                   mu;
    std::vector<RDNA4EventWaiter> waiters;
};

@interface RDNA4MTLSharedEvent () {
    RDNA4SharedEventState *_state;
}
@end

@implementation RDNA4MTLSharedEvent

+ (void)initialize {
    if (self == [RDNA4MTLSharedEvent class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _signaledValue = 0;
    _state = new RDNA4SharedEventState();
    return self;
}

- (void)dealloc {
    delete _state;
    _state = nullptr;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (uint64_t)signaledValue { return __atomic_load_n(&_signaledValue, __ATOMIC_ACQUIRE); }

- (void)setSignaledValue:(uint64_t)val {
    std::vector<RDNA4EventWaiter> ready;
    {
        std::lock_guard<std::mutex> lk(_state->mu);
        __atomic_store_n(&_signaledValue, val, __ATOMIC_RELEASE);
        auto &w = _state->waiters;
        for (auto it = w.begin(); it != w.end(); ) {
            if (val >= it->target_value) {
                ready.push_back(std::move(*it));
                it = w.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto &item : ready) {
        MTLSharedEventNotificationBlock blk = item.block;
        dispatch_queue_t q = item.queue;
        dispatch_async(q, ^{
            if (blk) blk(self, val);
        });
    }
}

- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block {
    if (!block) return;
    dispatch_queue_t q = listener.dispatchQueue ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    MTLSharedEventNotificationBlock copied = [block copy];
    uint64_t cur = 0;
    bool fire_now = false;
    {
        std::lock_guard<std::mutex> lk(_state->mu);
        cur = __atomic_load_n(&_signaledValue, __ATOMIC_ACQUIRE);
        if (cur >= value) {
            fire_now = true;
        } else {
            _state->waiters.push_back({value, q, copied});
        }
    }
    if (fire_now) {
        dispatch_async(q, ^{
            copied(self, cur);
        });
    }
}

@end

@implementation RDNA4MTLFence

+ (void)initialize {
    if (self == [RDNA4MTLFence class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

@end

#pragma clang diagnostic pop
