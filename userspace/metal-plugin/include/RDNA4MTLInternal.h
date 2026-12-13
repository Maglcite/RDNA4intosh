/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Internal Objective-C++ interfaces for RDNA4MTLDriver.bundle.
 */

#ifndef RDNA4_MTL_INTERNAL_H
#define RDNA4_MTL_INTERNAL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>

#include "rdna4_vk_backend.h"
#include "metallib_parser.h"
#include "rdna4_air.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Fast per-device Vulkan backend accessor (atomic 1-slot fast path) */
rdna4_vk_ctx_t *rdna4_device_get_ctx(id dev);
void            rdna4_device_set_ctx(id dev, rdna4_vk_ctx_t *ctx);
void            rdna4_device_clear_ctx(id dev);
void            rdna4_device_clear_ctx_ptr(void *key);

/* Safe runtime method resolver for unknown Metal SPIs (refuses -originalObject!) */
void            rdna4_install_safe_resolver(Class cls);

/* Install resource/pipeline/queue methods onto dynamically registered RDNA4MTLDevice */
void            rdna4_install_device_methods(Class dev_cls, Class super_cls);

#ifdef __cplusplus
}
#endif

/* =========================================================================
 * Resources (RDNA4MTLResources.mm)
 * ========================================================================= */
@interface RDNA4MTLBuffer : NSObject <MTLBuffer> {
@public
    id<MTLDevice>      _device;
    rdna4_vk_ctx_t    *_ctx;
    rdna4_vk_buffer_t *_vkBuf;
    MTLResourceOptions _options;
    NSString          *_label;
    void              *_noCopyPtr;
    NSUInteger         _noCopyLength;
    void             (^_deallocator)(void *pointer, NSUInteger length);
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                         bytes:(const void *)bytes;
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                   bytesNoCopy:(void *)ptr
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator;
- (rdna4_vk_buffer_t *)vkBuffer;
@end

@interface RDNA4MTLTexture : NSObject <MTLTexture> {
@public
    id<MTLDevice>       _device;
    rdna4_vk_ctx_t     *_ctx;
    rdna4_vk_texture_t *_vkTex;
    RDNA4MTLTexture    *_parentTexture;
    RDNA4MTLBuffer     *_parentBuffer;
    IOSurfaceRef        _iosurface;
    NSUInteger          _iosurfacePlane;
    MTLTextureSwizzleChannels _swizzle;
    MTLResourceOptions  _options;
    NSString           *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLTextureDescriptor *)desc
                     iosurface:(IOSurfaceRef)surface
                         plane:(NSUInteger)plane;
- (instancetype)initViewWithParent:(RDNA4MTLTexture *)parent
                       pixelFormat:(MTLPixelFormat)pixelFormat
                       textureType:(MTLTextureType)textureType
                            levels:(NSRange)levelRange
                            slices:(NSRange)sliceRange
                           swizzle:(MTLTextureSwizzleChannels)swizzle;
- (rdna4_vk_texture_t *)vkTexture;
/* AppleMetalOpenGLRenderer SPIs */
- (uint32_t)swizzleKey;
- (id)makeTextureViewRscIfNeeded;
@end

@interface RDNA4MTLSamplerState : NSObject <MTLSamplerState> {
@public
    id<MTLDevice>       _device;
    rdna4_vk_ctx_t     *_ctx;
    rdna4_vk_sampler_t *_vkSampler;
    NSString           *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLSamplerDescriptor *)desc;
- (rdna4_vk_sampler_t *)vkSampler;
@end

@interface RDNA4MTLDepthStencilState : NSObject <MTLDepthStencilState> {
@public
    id<MTLDevice> _device;
    rdna4_vk_depth_stencil_desc_t _desc;
    NSString *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(MTLDepthStencilDescriptor *)desc;
- (const rdna4_vk_depth_stencil_desc_t *)vkDepthStencilDesc;
@end

@interface RDNA4MTLSharedEvent : NSObject <MTLSharedEvent> {
@public
    id<MTLDevice> _device;
    uint64_t  _signaledValue;
    NSString *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
@end

@interface RDNA4MTLFence : NSObject <MTLFence> {
@public
    id<MTLDevice> _device;
    NSString *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
@end

/* =========================================================================
 * Shaders, Libraries, Pipelines & Reflection (RDNA4MTLPipeline.mm)
 * ========================================================================= */
@interface RDNA4MTLFunction : NSObject <MTLFunction> {
@public
    id<MTLDevice>      _device;
    rdna4_vk_ctx_t    *_ctx;
    NSString          *_name;
    NSString          *_label;
    MTLFunctionType    _functionType;
    NSData            *_airBitcode;
    uint32_t           _airStage;
    uint32_t           _airFlags;
    BOOL               _isGLCoreIR;
    rdna4_vk_shader_t *_cachedShader;
    /* Optional explicit reflection overrides (e.g. from GLCoreIR or AIR metadata) */
    uint32_t           _numBindings;
    struct rdna4_air_binding _bindings[RDNA4_AIR_MAX_BINDINGS];
    uint32_t           _numInputs;
    struct rdna4_air_vertex_input _inputs[RDNA4_AIR_MAX_INPUTS];
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                          name:(NSString *)name
                  functionType:(MTLFunctionType)ftype
                    airBitcode:(NSData *)bitcode
                      airFlags:(uint32_t)flags;
- (rdna4_vk_shader_t *)ensureCompiledShader:(NSError **)error;
@end

@interface RDNA4MTLLibrary : NSObject <MTLLibrary> {
@public
    id<MTLDevice>   _device;
    rdna4_vk_ctx_t *_ctx;
    NSData         *_rawData;
    NSString       *_label;
    NSMutableDictionary<NSString *, RDNA4MTLFunction *> *_functions;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                          data:(NSData *)data
                         error:(NSError **)error;
@end

@interface RDNA4MTLArgument : NSObject {
@public
    NSString        *_name;
    MTLBindingType   _type;
    NSUInteger       _index;
    NSUInteger       _bufferDataSize;
    MTLBindingAccess _access;
    MTLTextureType   _textureType;
    MTLDataType      _textureDataType;
    BOOL             _isDepthTexture;
}
@end

@interface RDNA4MTLRenderPipelineReflection : NSObject {
@public
    NSArray<RDNA4MTLArgument *> *_vertexArguments;
    NSArray<RDNA4MTLArgument *> *_fragmentArguments;
}
- (NSArray *)vertexArguments;
- (NSArray *)fragmentArguments;
- (NSArray *)vertexBindings;
- (NSArray *)fragmentBindings;
- (NSArray *)tileArguments;
- (NSArray *)tileBindings;
@end

@interface RDNA4MTLRenderPipelineState : NSObject <MTLRenderPipelineState> {
@public
    id<MTLDevice>          _device;
    rdna4_vk_ctx_t        *_ctx;
    rdna4_vk_render_pso_t *_vkPso;
    RDNA4MTLFunction      *_vertexFunction;
    RDNA4MTLFunction      *_fragmentFunction;
    RDNA4MTLRenderPipelineReflection *_reflection;
    NSString              *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLRenderPipelineDescriptor *)desc
                    reflection:(RDNA4MTLRenderPipelineReflection **)outReflection
                         error:(NSError **)error;
- (rdna4_vk_render_pso_t *)vkRenderPso;
@end

@interface RDNA4MTLComputePipelineState : NSObject <MTLComputePipelineState> {
@public
    id<MTLDevice>           _device;
    rdna4_vk_ctx_t         *_ctx;
    rdna4_vk_compute_pso_t *_vkPso;
    RDNA4MTLFunction       *_computeFunction;
    NSString               *_label;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                      function:(id<MTLFunction>)function
                         error:(NSError **)error;
- (rdna4_vk_compute_pso_t *)vkComputePso;
@end

/* GLCoreIR helper called by -[RDNA4MTLDevice newFunctionWithGLCoreIR:...] */
RDNA4MTLFunction *rdna4_create_glcore_ir_function(id<MTLDevice> dev,
                                                  rdna4_vk_ctx_t *ctx,
                                                  const void *ir_bytes,
                                                  size_t ir_len,
                                                  id inputsDesc,
                                                  MTLFunctionType funcType);

/* =========================================================================
 * Command Queue, Command Buffer & Encoders (RDNA4MTLCommandBuffer.mm)
 * ========================================================================= */
@interface RDNA4MTLCommandQueue : NSObject <MTLCommandQueue> {
@public
    id<MTLDevice>   _device;
    rdna4_vk_ctx_t *_ctx;
    NSString       *_label;
    NSUInteger      _maxCommandBufferCount;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
       maxCommandBufferCount:(NSUInteger)maxCount;
@end

@interface RDNA4MTLCommandBuffer : NSObject <MTLCommandBuffer>
- (instancetype)initWithQueue:(RDNA4MTLCommandQueue *)queue
                          ctx:(rdna4_vk_ctx_t *)ctx
             retainedReferences:(BOOL)retained;
- (void)appendPacket:(const rdna4_cmd_packet_t *)pkt;
- (uint32_t)appendRenderPass:(const rdna4_cmd_render_pass_t *)rp;
- (uint64_t)appendInlineBytes:(const void *)bytes length:(NSUInteger)length;
- (void)retainResourceIfNeeded:(id)obj;
@end

@interface RDNA4MTLRenderCommandEncoder : NSObject <MTLRenderCommandEncoder>
- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb
                           descriptor:(MTLRenderPassDescriptor *)desc;
/* Additional SPI methods used by AppleMetalOpenGLRenderer / Metal 3 */
- (void)setProvokingVertexMode:(NSUInteger)mode;
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(uint32_t)index;
@end

@interface RDNA4MTLComputeCommandEncoder : NSObject <MTLComputeCommandEncoder>
- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb;
@end

@interface RDNA4MTLBlitCommandEncoder : NSObject <MTLBlitCommandEncoder>
- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb;
@end

#endif /* RDNA4_MTL_INTERNAL_H */
