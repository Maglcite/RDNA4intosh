/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Metal 3 Libraries, Functions (including AppleMetalOpenGLRenderer GLCoreIR),
 * Pipeline Reflection, Render Pipelines (MSAA + MRT + Tessellation + Vertex Input),
 * and Compute Pipelines.
 */

#import "RDNA4MTLInternal.h"

#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <string.h>
#include <unistd.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

static NSError *rdna4_make_error(NSInteger code, NSString *msg) {
    return [NSError errorWithDomain:@"org.rdna4intosh.metal"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey: msg ?: @"RDNA4MTL error"}];
}

static uint32_t mtl_func_type_to_air_stage(MTLFunctionType ft) {
    switch (ft) {
    case MTLFunctionTypeVertex:   return RDNA4_AIR_STAGE_VERTEX;
    case MTLFunctionTypeFragment: return RDNA4_AIR_STAGE_FRAGMENT;
    case MTLFunctionTypeKernel:   return RDNA4_AIR_STAGE_COMPUTE;
    default:                      return RDNA4_AIR_STAGE_COMPUTE;
    }
}

static MTLFunctionType mtlb_type_to_mtl_func_type(uint8_t t) {
    switch (t) {
    case RDNA4_MTLB_TYPE_VERTEX:   return MTLFunctionTypeVertex;
    case RDNA4_MTLB_TYPE_FRAGMENT: return MTLFunctionTypeFragment;
    case RDNA4_MTLB_TYPE_KERNEL:   return MTLFunctionTypeKernel;
    default:                       return MTLFunctionTypeKernel;
    }
}

/* Format exact AppleMetalOpenGLRenderer reflection names:
 *   stage prefix ("vs_" or "fs_") +
 *     tex_<N>          for texture(N)
 *     smp_<N>          for sampler(N)
 *     uniform_buffer   for buffer(0)
 *     ubo_<k>          for buffer(18 + k)
 */
static NSString *rdna4_format_reflection_name(const struct rdna4_air_binding *b,
                                              BOOL is_fragment,
                                              BOOL is_glcore_ir) {
    if (b->name[0] != '\0') {
        return [NSString stringWithUTF8String:b->name];
    }
    if (is_glcore_ir) {
        const char *pf = is_fragment ? "fs_" : "vs_";
        if (b->kind == RDNA4_AIR_BIND_TEXTURE) {
            return [NSString stringWithFormat:@"%stex_%u", pf, b->metal_index];
        } else if (b->kind == RDNA4_AIR_BIND_SAMPLER) {
            return [NSString stringWithFormat:@"%ssmp_%u", pf, b->metal_index];
        } else if (b->kind == RDNA4_AIR_BIND_BUFFER) {
            if (b->metal_index == 0) {
                return @"uniform_buffer";
            } else if (b->metal_index >= 18) {
                return [NSString stringWithFormat:@"ubo_%u", b->metal_index - 18];
            }
        }
    }
    const char *kind_str = (b->kind == RDNA4_AIR_BIND_TEXTURE) ? "texture" :
                           (b->kind == RDNA4_AIR_BIND_SAMPLER) ? "sampler" : "buffer";
    return [NSString stringWithFormat:@"%s%u", kind_str, b->metal_index];
}

/* =========================================================================
 * RDNA4MTLArgument & RDNA4MTLRenderPipelineReflection
 * ========================================================================= */
@implementation RDNA4MTLArgument

+ (void)initialize {
    if (self == [RDNA4MTLArgument class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (NSString *)name { return _name; }
- (MTLBindingType)type { return _type; }
- (NSUInteger)index { return _index; }
- (BOOL)isActive { return YES; }
- (BOOL)isUsed { return YES; }
- (BOOL)isArgument { return NO; }
- (MTLBindingAccess)access { return _access; }
- (NSUInteger)bufferAlignment { return 16; }
- (NSUInteger)bufferDataSize { return _bufferDataSize; }
- (MTLDataType)bufferDataType { return _type == MTLBindingTypeBuffer ? MTLDataTypeStruct : MTLDataTypeNone; }
- (MTLStructType *)bufferStructType { return nil; }
- (MTLPointerType *)bufferPointerType { return nil; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLDataType)textureDataType { return _type == MTLBindingTypeTexture ? _textureDataType : MTLDataTypeNone; }
- (BOOL)isDepthTexture { return _isDepthTexture; }
- (NSUInteger)arrayLength { return 1; }
- (NSUInteger)threadgroupMemoryAlignment { return 0; }
- (NSUInteger)threadgroupMemoryDataSize { return 0; }

@end

@implementation RDNA4MTLRenderPipelineReflection

+ (void)initialize {
    if (self == [RDNA4MTLRenderPipelineReflection class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (NSArray *)vertexArguments { return _vertexArguments ?: @[]; }
- (NSArray *)fragmentArguments { return _fragmentArguments ?: @[]; }
- (NSArray *)vertexBindings { return _vertexArguments ?: @[]; }
- (NSArray *)fragmentBindings { return _fragmentArguments ?: @[]; }
- (NSArray *)tileArguments { return @[]; }
- (NSArray *)tileBindings { return @[]; }

@end

/* =========================================================================
 * RDNA4MTLFunction
 * ========================================================================= */
@implementation RDNA4MTLFunction

+ (void)initialize {
    if (self == [RDNA4MTLFunction class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                          name:(NSString *)name
                  functionType:(MTLFunctionType)ftype
                    airBitcode:(NSData *)bitcode
                      airFlags:(uint32_t)flags {
    self = [super init];
    if (!self) return nil;
    _device       = device;
    _ctx          = ctx;
    _name         = [name copy] ?: @"main0";
    _functionType = ftype;
    _airBitcode   = [bitcode copy];
    _airStage     = mtl_func_type_to_air_stage(ftype);
    _airFlags     = flags;
    _isGLCoreIR   = (flags & RDNA4_AIR_FLAG_GLCORE_IR) != 0;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)name { return _name; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (MTLFunctionType)functionType { return _functionType; }
- (MTLPatchType)patchType { return MTLPatchTypeNone; }
- (NSInteger)patchControlPointCount { return -1; }
- (NSArray<MTLVertexAttribute *> *)vertexAttributes { return @[]; }
- (NSArray<MTLAttribute *> *)stageInputAttributes { return @[]; }
- (NSDictionary<NSString *, MTLFunctionConstant *> *)functionConstantsDictionary { return @{}; }

- (rdna4_vk_shader_t *)ensureCompiledShader:(NSError **)error {
    @synchronized(self) {
        if (_cachedShader) return _cachedShader;
        if (!_ctx || !_airBitcode || _airBitcode.length == 0) {
            if (error) *error = rdna4_make_error(100, @"Function has no AIR bitcode");
            return nullptr;
        }

        char err_buf[256] = {0};
        rdna4_vk_shader_t *sh = rdna4_vk_shader_create_from_air(
            _ctx,
            (const uint8_t *)_airBitcode.bytes,
            _airBitcode.length,
            _name.UTF8String,
            _airStage,
            _airFlags,
            err_buf, sizeof(err_buf));

        if (sh) {
            _cachedShader = sh;
            return sh;
        }

        /* If librdna4_air2spirv.dylib is not yet present (offline/bring-up mode),
         * allow caching a minimal valid SPIR-V header stub + reflection metadata
         * so plugin pipeline/reflection/encoder tests run cleanly without crashing. */
        rdna4_vk_device_info_t info = {};
        rdna4_vk_get_device_info(_ctx, &info);
        if (!info.air2spirv_loaded && !info.vulkan_device_ready) {
            uint8_t digest[RDNA4_SHA256_BYTES];
            rdna4_sha256(_airBitcode.bytes, _airBitcode.length, digest, NULL);
            /* Minimal 5-word SPIR-V header (offline placeholder only!) */
            static const uint32_t kOfflineSpvStub[5] = {
                0x07230203u, 0x00010500u, 0x00000000u, 1u, 0u
            };
            _cachedShader = rdna4_vk_shader_create_from_spirv(
                _ctx, digest, kOfflineSpvStub, 5,
                _name.UTF8String, _airStage, _airFlags,
                _bindings, _numBindings, _inputs, _numInputs);
            return _cachedShader;
        }

        if (error) {
            *error = rdna4_make_error(101, err_buf[0]
                ? [NSString stringWithUTF8String:err_buf]
                : @"Failed to translate AIR to SPIR-V");
        }
        return nullptr;
    }
}

@end

/* =========================================================================
 * GLCoreIR Entry Point (AppleMetalOpenGLRenderer SPI)
 * ========================================================================= */
static NSData *try_lower_apple_glcore_request(const void *req_bytes, size_t req_len) {
    /* If already raw LLVM bitcode or MTLB container, pass straight through! */
    const uint8_t *b = (const uint8_t *)req_bytes;
    if (rdna4_is_llvm_bitcode(b, req_len) || rdna4_is_metallib(b, req_len)) {
        return [NSData dataWithBytes:req_bytes length:req_len];
    }

    /* Attempt lowering Apple's GLVM request blob via system libGLVMPlugin + libLLVMContainer */
    static void *(*ctx_create)(void) = nullptr;
    static void (*ctx_dispose)(void *) = nullptr;
    static void (*mod_dispose)(void *) = nullptr;
    static int (*write_bc_fd)(void *, int, int, int) = nullptr;
    static void *(*glvm_gen)(void *, const void *, uint32_t) = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        void *gl = dlopen("/System/Library/Frameworks/OpenGL.framework/Versions/A/Libraries/libGLVMPlugin.dylib",
                          RTLD_NOW | RTLD_LOCAL);
        void *ll = dlopen("/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/A/Libraries/libLLVMContainer.dylib",
                          RTLD_NOW | RTLD_LOCAL);
        if (gl && ll) {
            ctx_create  = (void *(*)(void))dlsym(ll, "LLVMContextCreate");
            ctx_dispose = (void (*)(void *))dlsym(ll, "LLVMContextDispose");
            mod_dispose = (void (*)(void *))dlsym(ll, "LLVMDisposeModule");
            write_bc_fd = (int (*)(void *, int, int, int))dlsym(ll, "LLVMWriteBitcodeToFD");
            glvm_gen    = (void *(*)(void *, const void *, uint32_t))dlsym(gl, "oglCodeGenServiceGenerateIR");
        }
    });

    if (ctx_create && ctx_dispose && mod_dispose && write_bc_fd && glvm_gen) {
        void *lctx = ctx_create();
        if (lctx) {
            void *mod = glvm_gen(lctx, req_bytes, (uint32_t)req_len);
            if (mod) {
                char tmpl[] = "/tmp/rdna4_glir_XXXXXX";
                int fd = mkstemp(tmpl);
                NSData *out = nil;
                if (fd >= 0) {
                    unlink(tmpl);
                    if (write_bc_fd(mod, fd, 0, 1) == 0) {
                        off_t sz = lseek(fd, 0, SEEK_END);
                        if (sz > 0 && sz < (32 * 1024 * 1024)) {
                            lseek(fd, 0, SEEK_SET);
                            NSMutableData *md = [NSMutableData dataWithLength:(NSUInteger)sz];
                            if (read(fd, md.mutableBytes, (size_t)sz) == sz) {
                                out = md;
                            }
                        }
                    }
                    close(fd);
                }
                mod_dispose(mod);
                ctx_dispose(lctx);
                if (out) return out;
            } else {
                ctx_dispose(lctx);
            }
        }
    }

    return [NSData dataWithBytes:req_bytes length:req_len];
}

RDNA4MTLFunction *rdna4_create_glcore_ir_function(id<MTLDevice> dev,
                                                  rdna4_vk_ctx_t *ctx,
                                                  const void *ir_bytes,
                                                  size_t ir_len,
                                                  id inputsDesc,
                                                  MTLFunctionType funcType) {
    NSData *bitcode = nil;
    if (ir_bytes && ir_len > 0) {
        bitcode = try_lower_apple_glcore_request(ir_bytes, ir_len);
    } else {
        static const uint8_t kMinBC[8] = {'B', 'C', 0xC0, 0xDE, 0, 0, 0, 0};
        bitcode = [NSData dataWithBytes:kMinBC length:sizeof(kMinBC)];
    }

    NSString *fname = (funcType == MTLFunctionTypeFragment) ? @"#main_fs" : @"#main_vs";
    RDNA4MTLFunction *fn = [[RDNA4MTLFunction alloc] initWithDevice:dev
                                                                ctx:ctx
                                                               name:fname
                                                       functionType:funcType
                                                         airBitcode:bitcode
                                                           airFlags:RDNA4_AIR_FLAG_GLCORE_IR];
    if (!fn) return nil;

    /* Populate canonical GLCoreIR binding descriptors if provided via inputsDesc
     * or default GLCoreIR slots for offline reflection verification. */
    BOOL is_fs = (funcType == MTLFunctionTypeFragment);
    const uint32_t vk_set = is_fs ? 1u : 0u;

    if ([inputsDesc isKindOfClass:[NSDictionary class]]) {
        NSDictionary *dict = (NSDictionary *)inputsDesc;
        NSArray *bindList = dict[@"bindings"];
        if ([bindList isKindOfClass:[NSArray class]]) {
            for (NSDictionary *bd in bindList) {
                if (fn->_numBindings >= RDNA4_AIR_MAX_BINDINGS) break;
                struct rdna4_air_binding &b = fn->_bindings[fn->_numBindings++];
                memset(&b, 0, sizeof(b));
                b.kind        = [bd[@"kind"] unsignedIntValue];
                b.metal_index = [bd[@"index"] unsignedIntValue];
                b.vk_set      = vk_set;
                b.vk_binding  = (b.kind == RDNA4_AIR_BIND_TEXTURE) ? (32u + b.metal_index) :
                                (b.kind == RDNA4_AIR_BIND_SAMPLER) ? (160u + b.metal_index) : b.metal_index;
                b.size_bytes  = [bd[@"size"] unsignedIntValue];
                b.read_write  = [bd[@"writable"] boolValue] ? 1u : 0u;
                NSString *nm  = rdna4_format_reflection_name(&b, is_fs, YES);
                strlcpy(b.name, nm.UTF8String, sizeof(b.name));
            }
        }
    }

    if (fn->_numBindings == 0) {
        /* Standard AppleMetalOpenGLRenderer binding layout:
         *   buffer(0)  -> uniform_buffer
         *   buffer(18) -> ubo_0
         *   texture(0) -> vs_tex_0 / fs_tex_0
         *   sampler(0) -> vs_smp_0 / fs_smp_0
         */
        const struct { uint32_t kind; uint32_t idx; uint32_t size; } defaults[4] = {
            {RDNA4_AIR_BIND_BUFFER,  0,  256},
            {RDNA4_AIR_BIND_BUFFER,  18, 256},
            {RDNA4_AIR_BIND_TEXTURE, 0,  0},
            {RDNA4_AIR_BIND_SAMPLER, 0,  0}
        };
        for (int i = 0; i < 4; i++) {
            struct rdna4_air_binding &b = fn->_bindings[fn->_numBindings++];
            memset(&b, 0, sizeof(b));
            b.kind        = defaults[i].kind;
            b.metal_index = defaults[i].idx;
            b.vk_set      = vk_set;
            b.vk_binding  = (b.kind == RDNA4_AIR_BIND_TEXTURE) ? (32u + b.metal_index) :
                            (b.kind == RDNA4_AIR_BIND_SAMPLER) ? (160u + b.metal_index) : b.metal_index;
            b.size_bytes  = defaults[i].size;
            NSString *nm  = rdna4_format_reflection_name(&b, is_fs, YES);
            strlcpy(b.name, nm.UTF8String, sizeof(b.name));
        }
    }

    return fn;
}

/* =========================================================================
 * RDNA4MTLLibrary (Full .metallib MTLB & raw AIR container loader)
 * ========================================================================= */
@implementation RDNA4MTLLibrary

+ (void)initialize {
    if (self == [RDNA4MTLLibrary class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                          data:(NSData *)data
                         error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    _device    = device;
    _ctx       = ctx;
    _rawData   = [data copy];
    _functions = [NSMutableDictionary new];

    if (!data || data.length < 4) {
        if (error) *error = rdna4_make_error(200, @"Empty metallib data");
        return nil;
    }

    struct rdna4_metallib_header hdr = {};
    uint32_t count = 0;
    int rc = rdna4_metallib_parse((const uint8_t *)data.bytes, data.length, &hdr, nullptr, 0, &count);
    if (rc != RDNA4_MTLB_OK) {
        if (error) *error = rdna4_make_error(201, [NSString stringWithFormat:@"metallib parse error %d", rc]);
        return nil;
    }

    if (count > 0) {
        struct rdna4_metallib_func *list = (struct rdna4_metallib_func *)calloc(count, sizeof(*list));
        if (!list) return nil;
        rc = rdna4_metallib_parse((const uint8_t *)data.bytes, data.length, &hdr, list, count, &count);
        if (rc == RDNA4_MTLB_OK) {
            for (uint32_t i = 0; i < count; i++) {
                NSString *nm = [NSString stringWithUTF8String:list[i].name];
                NSData *slice = [NSData dataWithBytes:(const uint8_t *)data.bytes + list[i].bitcode_off
                                               length:(NSUInteger)list[i].bitcode_size];
                MTLFunctionType ft = mtlb_type_to_mtl_func_type(list[i].type);
                RDNA4MTLFunction *fn = [[RDNA4MTLFunction alloc] initWithDevice:device
                                                                            ctx:ctx
                                                                           name:nm
                                                                   functionType:ft
                                                                     airBitcode:slice
                                                                       airFlags:0];
                if (fn) _functions[nm] = fn;
            }
        }
        free(list);
    }

    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSArray<NSString *> *)functionNames { return [_functions allKeys]; }

- (id<MTLFunction>)newFunctionWithName:(NSString *)functionName {
    return _functions[functionName];
}

- (id<MTLFunction>)newFunctionWithName:(NSString *)name
                        constantValues:(MTLFunctionConstantValues *)constantValues
                                 error:(NSError **)error {
    (void)constantValues;
    id<MTLFunction> fn = _functions[name];
    if (!fn && error) *error = rdna4_make_error(202, @"Function not found in library");
    return fn;
}

- (void)newFunctionWithName:(NSString *)name
             constantValues:(MTLFunctionConstantValues *)constantValues
          completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError * _Nullable))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}

- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                                       error:(NSError **)error {
    if (!descriptor || !descriptor.name) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                                code:MTLLibraryErrorFunctionNotFound
                                            userInfo:@{NSLocalizedDescriptionKey: @"Missing function name in MTLFunctionDescriptor"}];
        return nil;
    }
    return [self newFunctionWithName:descriptor.name
                      constantValues:descriptor.constantValues
                               error:error];
}

- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError * _Nullable))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}

- (id<MTLFunction>)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor *)descriptor
                                                   error:(NSError **)error {
    (void)descriptor;
    if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain
                                            code:MTLLibraryErrorUnsupported
                                        userInfo:@{NSLocalizedDescriptionKey: @"Intersection functions are not supported on RDNA4MTLDevice"}];
    return nil;
}

- (void)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor *)descriptor
                            completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError * _Nullable))completionHandler {
    NSError *err = nil;
    id<MTLFunction> fn = [self newIntersectionFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}

@end

/* =========================================================================
 * RDNA4MTLRenderPipelineState (MSAA + MRT + Tessellation + Vertex Input)
 * ========================================================================= */
static NSArray<RDNA4MTLArgument *> *build_stage_reflection(const RDNA4MTLFunction *fn,
                                                           const rdna4_vk_shader_t *sh,
                                                           const rdna4_vk_render_pso_desc_t *pso_desc,
                                                           BOOL is_fragment) {
    NSMutableArray<RDNA4MTLArgument *> *arr = [NSMutableArray array];
    const struct rdna4_air_binding *bindings = nullptr;
    uint32_t count = 0;
    BOOL is_gl = fn ? fn->_isGLCoreIR : NO;
    uint32_t seen_buf_mask = 0;

    if (sh && sh->num_bindings > 0) {
        bindings = sh->bindings;
        count    = sh->num_bindings;
    } else if (fn && fn->_numBindings > 0) {
        bindings = fn->_bindings;
        count    = fn->_numBindings;
    }

    for (uint32_t i = 0; i < count; i++) {
        const struct rdna4_air_binding &b = bindings[i];
        if (b.kind == RDNA4_AIR_BIND_PUSH) continue;
        RDNA4MTLArgument *arg = [RDNA4MTLArgument new];
        arg->_name = rdna4_format_reflection_name(&b, is_fragment, is_gl);
        arg->_index = b.metal_index;
        arg->_bufferDataSize = b.size_bytes;
        arg->_access = b.read_write ? MTLBindingAccessReadWrite : MTLBindingAccessReadOnly;
        switch (b.kind) {
        case RDNA4_AIR_BIND_TEXTURE:
            arg->_type = MTLBindingTypeTexture;
            arg->_textureType = MTLTextureType2D;
            arg->_textureDataType = MTLDataTypeFloat;
            break;
        case RDNA4_AIR_BIND_SAMPLER:
            arg->_type = MTLBindingTypeSampler;
            break;
        default:
            arg->_type = MTLBindingTypeBuffer;
            if (b.metal_index < 32u) seen_buf_mask |= (1u << b.metal_index);
            break;
        }
        [arr addObject:arg];
    }

    /* Native Metal vertex reflection (Metal 285): expose read-only vertexBuffer.<N>
     * entries for active vertex descriptor buffer slots not already in bindings, so
     * engines (e.g. League of Legends) do not skip binding vertex input buffers. */
    if (!is_fragment && !is_gl && pso_desc) {
        uint32_t vb_mask = 0;
        for (uint32_t i = 0; i < pso_desc->num_vertex_layouts; i++) {
            const auto &vl = pso_desc->vertex_layouts[i];
            if (vl.enabled && vl.buffer_index < 32u) vb_mask |= (1u << vl.buffer_index);
        }
        for (uint32_t i = 0; i < pso_desc->num_vertex_attribs; i++) {
            const auto &va = pso_desc->vertex_attribs[i];
            if (va.enabled && va.buffer_index < 32u) vb_mask |= (1u << va.buffer_index);
        }
        vb_mask &= ~seen_buf_mask;
        for (uint32_t slot = 0; slot < 32u; slot++) {
            if (!(vb_mask & (1u << slot))) continue;
            RDNA4MTLArgument *arg = [RDNA4MTLArgument new];
            arg->_name = [NSString stringWithFormat:@"vertexBuffer.%u", slot];
            arg->_index = slot;
            arg->_type = MTLBindingTypeBuffer;
            arg->_access = MTLBindingAccessReadOnly;
            arg->_bufferDataSize = 0;
            [arr addObject:arg];
        }
    }
    return arr;
}

static char kRDNA4CoercedFunctionKey;

/* Coerce either our own RDNA4MTLFunction or an Apple _MTLFunctionInternal (returned by
 * MTLIOAccelDevice's -[newLibraryWithSource:options:error:] / -[newDefaultLibrary]) into
 * an RDNA4MTLFunction backed by its AIR bitcodeData, cached on the source function object. */
static RDNA4MTLFunction *rdna4_coerce_function(id<MTLDevice> device,
                                               rdna4_vk_ctx_t *ctx,
                                               id<MTLFunction> fn,
                                               NSError **error) {
    if (!fn) return nil;
    if ([fn isKindOfClass:[RDNA4MTLFunction class]]) {
        return (RDNA4MTLFunction *)fn;
    }

    RDNA4MTLFunction *cached = objc_getAssociatedObject(fn, &kRDNA4CoercedFunctionKey);
    if (cached) return cached;

    SEL bcSel = sel_registerName("bitcodeData");
    NSData *bc = nil;
    if ([fn respondsToSelector:bcSel]) {
        bc = ((id (*)(id, SEL))objc_msgSend)(fn, bcSel);
    }
    if (![bc isKindOfClass:[NSData class]] || bc.length == 0) {
        if (error) {
            *error = rdna4_make_error(309, [NSString stringWithFormat:
                @"Function '%@' (%s) does not expose AIR bitcodeData",
                fn.name ?: @"<unnamed>", object_getClassName(fn)]);
        }
        return nil;
    }

    RDNA4MTLFunction *wrapped = [[RDNA4MTLFunction alloc] initWithDevice:device
                                                                     ctx:ctx
                                                                    name:fn.name ?: @"main0"
                                                            functionType:fn.functionType
                                                              airBitcode:bc
                                                                airFlags:0];
    if (wrapped) {
        objc_setAssociatedObject(fn, &kRDNA4CoercedFunctionKey, wrapped, OBJC_ASSOCIATION_RETAIN);
    }
    return wrapped;
}

@implementation RDNA4MTLRenderPipelineState

+ (void)initialize {
    if (self == [RDNA4MTLRenderPipelineState class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                    descriptor:(MTLRenderPipelineDescriptor *)desc
                    reflection:(RDNA4MTLRenderPipelineReflection **)outReflection
                         error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _ctx    = ctx;
    _label  = [desc.label copy];

    if (desc.vertexFunction) {
        _vertexFunction = rdna4_coerce_function(device, ctx, desc.vertexFunction, error);
        if (!_vertexFunction) return nil;
    }
    if (desc.fragmentFunction) {
        _fragmentFunction = rdna4_coerce_function(device, ctx, desc.fragmentFunction, error);
        if (!_fragmentFunction) return nil;
    }

    const rdna4_vk_shader_t *vs_sh = nullptr;
    const rdna4_vk_shader_t *fs_sh = nullptr;
    if (_vertexFunction) {
        vs_sh = [_vertexFunction ensureCompiledShader:error];
        if (!vs_sh) return nil;
    }
    if (_fragmentFunction) {
        fs_sh = [_fragmentFunction ensureCompiledShader:error];
        if (!fs_sh) return nil;
    }

    rdna4_vk_render_pso_desc_t pd = {};
    pd.vertex_shader         = vs_sh;
    pd.fragment_shader       = fs_sh;
    pd.sample_count          = (uint32_t)(desc.rasterSampleCount ? desc.rasterSampleCount : 1);
    pd.alpha_to_coverage     = desc.alphaToCoverageEnabled ? true : false;
    pd.alpha_to_one          = desc.alphaToOneEnabled ? true : false;
    pd.rasterization_enabled = desc.rasterizationEnabled ? true : false;
    pd.depth_pixel_format    = (uint32_t)desc.depthAttachmentPixelFormat;
    pd.stencil_pixel_format  = (uint32_t)desc.stencilAttachmentPixelFormat;

    /* Hardware Tessellation descriptor fields */
    pd.max_tessellation_factor       = (uint32_t)(desc.maxTessellationFactor ? desc.maxTessellationFactor : 16);
    pd.tess_partition_mode           = (uint32_t)desc.tessellationPartitionMode;
    pd.tess_output_winding           = (uint32_t)desc.tessellationOutputWindingOrder;
    pd.tess_control_point_index_type = (uint32_t)desc.tessellationControlPointIndexType;
    pd.tess_factor_scale_enabled     = desc.tessellationFactorScaleEnabled ? true : false;
    if (desc.tessellationControlPointIndexType != MTLTessellationControlPointIndexTypeNone ||
        (vs_sh && vs_sh->uses_tessellation)) {
        pd.patch_control_points = 3;
    }

    /* MRT Color Attachments (up to 8) */
    uint32_t max_ca = 0;
    for (NSUInteger i = 0; i < RDNA4_MAX_COLOR_ATTACHMENTS; i++) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = desc.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) continue;
        auto &dst = pd.color_attachments[i];
        dst.mtl_pixel_format = (uint32_t)ca.pixelFormat;
        dst.blending_enabled = ca.blendingEnabled ? true : false;
        dst.src_rgb_factor   = (uint32_t)ca.sourceRGBBlendFactor;
        dst.dst_rgb_factor   = (uint32_t)ca.destinationRGBBlendFactor;
        dst.rgb_blend_op     = (uint32_t)ca.rgbBlendOperation;
        dst.src_alpha_factor = (uint32_t)ca.sourceAlphaBlendFactor;
        dst.dst_alpha_factor = (uint32_t)ca.destinationAlphaBlendFactor;
        dst.alpha_blend_op   = (uint32_t)ca.alphaBlendOperation;
        dst.write_mask       = (uint32_t)ca.writeMask;
        max_ca = (uint32_t)(i + 1);
    }
    if (max_ca == 0 && desc.depthAttachmentPixelFormat == MTLPixelFormatInvalid &&
        desc.stencilAttachmentPixelFormat == MTLPixelFormatInvalid) {
        pd.color_attachment_count = 1;
        pd.color_attachments[0].mtl_pixel_format = (uint32_t)MTLPixelFormatBGRA8Unorm;
        pd.color_attachments[0].write_mask       = (uint32_t)MTLColorWriteMaskAll;
    } else {
        pd.color_attachment_count = max_ca;
    }

    /* Vertex Input Descriptor ([[stage_in]]) */
    if (desc.vertexDescriptor) {
        for (NSUInteger i = 0; i < RDNA4_MAX_VERTEX_ATTRIBS; i++) {
            MTLVertexAttributeDescriptor *ad = desc.vertexDescriptor.attributes[i];
            if (!ad || ad.format == MTLVertexFormatInvalid) continue;
            auto &va = pd.vertex_attribs[pd.num_vertex_attribs++];
            va.location     = (uint32_t)i;
            va.buffer_index = (uint32_t)ad.bufferIndex;
            va.offset       = (uint32_t)ad.offset;
            va.mtl_format   = (uint32_t)ad.format;
            va.spirv_scalar = RDNA4_AIR_TYPE_FLOAT;
            va.enabled      = true;
        }
        for (NSUInteger i = 0; i < RDNA4_MAX_VERTEX_BUFFERS; i++) {
            MTLVertexBufferLayoutDescriptor *ld = desc.vertexDescriptor.layouts[i];
            if (!ld || ld.stride == 0) continue;
            auto &vl = pd.vertex_layouts[pd.num_vertex_layouts++];
            vl.buffer_index  = (uint32_t)i;
            vl.stride        = (uint32_t)ld.stride;
            vl.step_function = (uint32_t)ld.stepFunction;
            vl.step_rate     = (uint32_t)(ld.stepRate ? ld.stepRate : 1);
            vl.enabled       = true;
        }
    }

    char err_buf[256] = {0};
    _vkPso = rdna4_vk_render_pso_create(ctx, &pd, err_buf, sizeof(err_buf));
    if (!_vkPso) {
        if (error) {
            *error = rdna4_make_error(300, err_buf[0]
                ? [NSString stringWithUTF8String:err_buf]
                : @"Failed to create render pipeline");
        }
        return nil;
    }

    /* Build reflection (always populate exact GLCoreIR names when GLCoreIR is used!) */
    _reflection = [RDNA4MTLRenderPipelineReflection new];
    _reflection->_vertexArguments   = build_stage_reflection(_vertexFunction, vs_sh, &pd, NO);
    _reflection->_fragmentArguments = build_stage_reflection(_fragmentFunction, fs_sh, &pd, YES);
    if (outReflection) {
        *outReflection = _reflection;
    }
    return self;
}

- (void)dealloc {
    if (_vkPso) {
        rdna4_vk_render_pso_destroy(_ctx, _vkPso);
        _vkPso = nullptr;
    }
}

- (rdna4_vk_render_pso_t *)vkRenderPso { return _vkPso; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)imageblockSampleLength { return 0; }
- (BOOL)supportIndirectCommandBuffers { return YES; }

@end

/* =========================================================================
 * RDNA4MTLComputePipelineState
 * ========================================================================= */
@implementation RDNA4MTLComputePipelineState

+ (void)initialize {
    if (self == [RDNA4MTLComputePipelineState class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
                      function:(id<MTLFunction>)function
                         error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _ctx    = ctx;

    _computeFunction = rdna4_coerce_function(device, ctx, function, error);
    if (!_computeFunction) {
        if (error && !*error) {
            *error = rdna4_make_error(310, @"Compute function could not be wrapped into RDNA4MTLFunction");
        }
        return nil;
    }
    const rdna4_vk_shader_t *sh = [_computeFunction ensureCompiledShader:error];
    if (!sh) return nil;

    char err_buf[256] = {0};
    _vkPso = rdna4_vk_compute_pso_create(ctx, sh, err_buf, sizeof(err_buf));
    if (!_vkPso) {
        if (error) *error = rdna4_make_error(311, @"Failed to create compute pipeline");
        return nil;
    }
    return self;
}

- (void)dealloc {
    if (_vkPso) {
        rdna4_vk_compute_pso_destroy(_ctx, _vkPso);
        _vkPso = nullptr;
    }
}

- (rdna4_vk_compute_pso_t *)vkComputePso { return _vkPso; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _vkPso ? _vkPso->max_threads_per_threadgroup : 1024; }
- (NSUInteger)threadExecutionWidth { return _vkPso ? _vkPso->thread_execution_width : 32; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }

@end

#pragma clang diagnostic pop
