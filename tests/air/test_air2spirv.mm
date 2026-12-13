/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * End-to-end verification test for librdna4_air2spirv.dylib:
 * Compiles real Metal Shading Language (MSL) shaders using macOS's live
 * Metal.framework, extracts real AIR bitcode / .metallib containers,
 * translates them via dlopen("build/Release/librdna4_air2spirv.dylib"),
 * verifies reflection metadata (stage_in scalar types, bindings, tessellation,
 * GLCoreIR naming), and validates EVERY output SPIR-V binary with spirv-val.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "rdna4_air.h"

static rdna4_air_abi_version_fn g_abi_version = nullptr;
static rdna4_air_translate_fn   g_translate   = nullptr;
static rdna4_air_free_fn        g_free        = nullptr;

static const char *g_spirv_val = ".toolchain/bin/spirv-val";

static const char *scalar_type_name(uint32_t t) {
    switch (t) {
        case RDNA4_AIR_TYPE_FLOAT: return "FLOAT";
        case RDNA4_AIR_TYPE_UINT:  return "UINT";
        case RDNA4_AIR_TYPE_SINT:  return "SINT";
        case RDNA4_AIR_TYPE_HALF:  return "HALF";
        default: return "UNKNOWN";
    }
}

static const char *bind_kind_name(uint32_t k) {
    switch (k) {
        case RDNA4_AIR_BIND_BUFFER:  return "BUFFER";
        case RDNA4_AIR_BIND_TEXTURE: return "TEXTURE";
        case RDNA4_AIR_BIND_SAMPLER: return "SAMPLER";
        case RDNA4_AIR_BIND_PUSH:    return "PUSH";
        default: return "UNKNOWN";
    }
}

static const char *stage_name(uint32_t s) {
    switch (s) {
        case RDNA4_AIR_STAGE_COMPUTE:  return "COMPUTE";
        case RDNA4_AIR_STAGE_VERTEX:   return "VERTEX";
        case RDNA4_AIR_STAGE_FRAGMENT: return "FRAGMENT";
        case RDNA4_AIR_STAGE_TESS_CTL: return "TESS_CTL";
        case RDNA4_AIR_STAGE_TESS_EVL: return "TESS_EVL";
        default: return "UNKNOWN";
    }
}

static int validate_spirv_file(const char *tag, const uint32_t *words, size_t word_count) {
    if (!words || word_count < 5) {
        fprintf(stderr, "FAIL [%s]: empty or truncated SPIR-V (%zu words)\n", tag, word_count);
        return 1;
    }
    if (words[0] != 0x07230203u) {
        fprintf(stderr, "FAIL [%s]: bad SPIR-V magic 0x%08x\n", tag, words[0]);
        return 1;
    }
    char path[256];
    snprintf(path, sizeof(path), "/tmp/rdna4_air_test_%d_%s.spv", (int)getpid(), tag);
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "FAIL [%s]: could not open %s\n", tag, path);
        return 1;
    }
    size_t written = fwrite(words, sizeof(uint32_t), word_count, fp);
    fclose(fp);
    if (written != word_count) {
        unlink(path);
        fprintf(stderr, "FAIL [%s]: short write to %s\n", tag, path);
        return 1;
    }

    char cmd[512];
    snprintf(cmd, sizeof(cmd), "%s --target-env vulkan1.2 %s", g_spirv_val, path);
    int st = system(cmd);
    unlink(path);
    int rc = (st == -1) ? -1 : (WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    if (rc != 0) {
        fprintf(stderr, "FAIL [%s]: spirv-val exited with %d\n", tag, rc);
        return 1;
    }
    printf("  [spirv-val] %s: PASS (%zu words / %zu bytes, exit 0)\n",
           tag, word_count, word_count * 4);
    return 0;
}

static void print_reflection(const char *tag, const struct rdna4_air_result *r) {
    printf("  [reflect] %s: entry='%s' stage=%s local_size=[%u,%u,%u] push=%u tess=%u int64=%u atomics=%u\n",
           tag, r->entry_name, stage_name(r->stage),
           r->local_size[0], r->local_size[1], r->local_size[2],
           r->push_const_size, r->uses_tessellation, r->uses_int64, r->uses_atomics);
    for (uint32_t i = 0; i < r->num_bindings; i++) {
        const struct rdna4_air_binding *b = &r->bindings[i];
        printf("    binding[%u]: kind=%-7s metal_idx=%2u set=%u vk_bind=%3u size=%u rw=%u name='%s'\n",
               i, bind_kind_name(b->kind), b->metal_index,
               b->vk_set, b->vk_binding, b->size_bytes, b->read_write, b->name);
    }
    for (uint32_t i = 0; i < r->num_inputs; i++) {
        const struct rdna4_air_vertex_input *in = &r->inputs[i];
        printf("    input[%u]:   loc=%u type=%s components=%u\n",
               i, in->location, scalar_type_name(in->scalar_type), in->components);
    }
}

static NSData *compile_metallib_from_msl(id<MTLDevice> dev, NSString *msl) {
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
        return nil;
    }
    char path[256];
    snprintf(path, sizeof(path), "/tmp/rdna4_test_lib_%d.metallib", (int)getpid());
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    BOOL (*serialize_fn)(id, SEL, NSURL *, NSError **) =
        (BOOL (*)(id, SEL, NSURL *, NSError **))objc_msgSend;
    BOOL ok = serialize_fn(lib, NSSelectorFromString(@"serializeToURL:error:"), url, &err);
    if (!ok) {
        fprintf(stderr, "MTLLibrary serializeToURL failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    NSData *data = [NSData dataWithContentsOfURL:url];
    unlink(path);
    return data;
}

static NSData *compile_raw_bitcode_from_msl(id<MTLDevice> dev, NSString *msl, NSString *fnName) {
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
        fprintf(stderr, "Function '%s' not found in MTLLibrary\n", [fnName UTF8String]);
        return nil;
    }
    id (*get_bc)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
    NSData *bc = get_bc(fn, NSSelectorFromString(@"bitcodeData"));
    if (!bc || [bc length] == 0) {
        fprintf(stderr, "Empty bitcodeData for '%s'\n", [fnName UTF8String]);
        return nil;
    }
    return [NSData dataWithData:bc];
}

static bool has_binding(const struct rdna4_air_result *r, uint32_t kind, uint32_t metal_idx, const char *expect_name) {
    for (uint32_t i = 0; i < r->num_bindings; i++) {
        const struct rdna4_air_binding *b = &r->bindings[i];
        if (b->kind == kind && b->metal_index == metal_idx) {
            if (!expect_name || strcmp(b->name, expect_name) == 0) {
                return true;
            }
        }
    }
    return false;
}

static bool has_vertex_input(const struct rdna4_air_result *r, uint32_t loc, uint32_t scalar_type, uint32_t comps) {
    for (uint32_t i = 0; i < r->num_inputs; i++) {
        if (r->inputs[i].location == loc &&
            r->inputs[i].scalar_type == scalar_type &&
            r->inputs[i].components == comps) {
            return true;
        }
    }
    return false;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *dylib_path = (argc > 1) ? argv[1] : "build/Release/librdna4_air2spirv.dylib";
        if (argc > 2) g_spirv_val = argv[2];

        printf("=== RDNA4intosh AIR->SPIR-V Live Metal Test ===\n");
        printf("Loading translator dylib via dlopen: %s\n", dylib_path);

        void *handle = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            fprintf(stderr, "FAIL: dlopen(%s) failed: %s\n", dylib_path, dlerror());
            return 1;
        }
        g_abi_version = (rdna4_air_abi_version_fn)dlsym(handle, "rdna4_air_abi_version");
        g_translate   = (rdna4_air_translate_fn)dlsym(handle, "rdna4_air_translate");
        g_free        = (rdna4_air_free_fn)dlsym(handle, "rdna4_air_free");
        if (!g_abi_version || !g_translate || !g_free) {
            fprintf(stderr, "FAIL: missing required C ABI symbols in %s\n", dylib_path);
            return 1;
        }
        uint32_t abi = g_abi_version();
        printf("ABI version: %u (expected %u)\n", abi, RDNA4_AIR_ABI_VERSION);
        if (abi != RDNA4_AIR_ABI_VERSION) {
            fprintf(stderr, "FAIL: ABI version mismatch\n");
            return 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "FAIL: MTLCreateSystemDefaultDevice() returned nil\n");
            return 1;
        }
        printf("Live Metal compiler device: %s\n\n", [dev.name UTF8String]);

        int failures = 0;

        /* ---------------------------------------------------------------
         * Test 1: Compute shader (SAXPY) — both raw bitcode & .metallib
         * --------------------------------------------------------------- */
        {
            printf("[Test 1] Compute shader (saxpy: device float* + constant float&)\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void saxpy(device float *out [[buffer(0)]],\n"
                 "                  constant float &a [[buffer(1)]],\n"
                 "                  uint gid [[thread_position_in_grid]]) {\n"
                 "    out[gid] = out[gid] * a + 1.0f;\n"
                 "}\n";

            NSData *raw_bc = compile_raw_bitcode_from_msl(dev, msl, @"saxpy");
            NSData *mlib   = compile_metallib_from_msl(dev, msl);
            if (!raw_bc || !mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[raw_bc bytes], [raw_bc length],
                                 "saxpy", RDNA4_AIR_STAGE_COMPUTE, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [compute_raw_bc]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("compute_raw_bc", &res);
                if (res.stage != RDNA4_AIR_STAGE_COMPUTE) {
                    fprintf(stderr, "FAIL [compute_raw_bc]: wrong stage %u\n", res.stage);
                    failures++;
                }
                if (!has_binding(&res, RDNA4_AIR_BIND_BUFFER, 0, nullptr) ||
                    !has_binding(&res, RDNA4_AIR_BIND_BUFFER, 1, nullptr)) {
                    fprintf(stderr, "FAIL [compute_raw_bc]: missing buffer(0) or buffer(1)\n");
                    failures++;
                }
                failures += validate_spirv_file("compute_raw_bc", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }

            rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                             "saxpy", RDNA4_AIR_STAGE_COMPUTE, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [compute_metallib]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                failures += validate_spirv_file("compute_metallib", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 2: Vertex shader with [[stage_in]] (FLOAT + UINT + SINT)
         * --------------------------------------------------------------- */
        {
            printf("[Test 2] Vertex shader with [[stage_in]] (float3 pos, float2 uv, uint4 color_idx, int2 bone_id)\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "struct VSIn {\n"
                 "    float3 pos       [[attribute(0)]];\n"
                 "    float2 uv        [[attribute(1)]];\n"
                 "    uint4  color_idx [[attribute(2)]];\n"
                 "    int2   bone_id   [[attribute(3)]];\n"
                 "};\n"
                 "struct VSOut {\n"
                 "    float4 pos [[position]];\n"
                 "    float2 uv;\n"
                 "    uint4  color_idx [[flat]];\n"
                 "    int2   bone_id   [[flat]];\n"
                 "};\n"
                 "struct Uniforms {\n"
                 "    float4x4 mvp;\n"
                 "};\n"
                 "vertex VSOut vs_stage_in(VSIn in [[stage_in]],\n"
                 "                         constant Uniforms &u [[buffer(0)]]) {\n"
                 "    VSOut o;\n"
                 "    o.pos = u.mvp * float4(in.pos, 1.0f);\n"
                 "    o.uv = in.uv;\n"
                 "    o.color_idx = in.color_idx;\n"
                 "    o.bone_id = in.bone_id;\n"
                 "    return o;\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "vs_stage_in", RDNA4_AIR_STAGE_VERTEX, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [vertex_stage_in]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("vertex_stage_in", &res);
                if (res.stage != RDNA4_AIR_STAGE_VERTEX) {
                    fprintf(stderr, "FAIL [vertex_stage_in]: wrong stage %u\n", res.stage);
                    failures++;
                }
                if (!has_vertex_input(&res, 0, RDNA4_AIR_TYPE_FLOAT, 3) ||
                    !has_vertex_input(&res, 1, RDNA4_AIR_TYPE_FLOAT, 2) ||
                    !has_vertex_input(&res, 2, RDNA4_AIR_TYPE_UINT, 4) ||
                    !has_vertex_input(&res, 3, RDNA4_AIR_TYPE_SINT, 2)) {
                    fprintf(stderr, "FAIL [vertex_stage_in]: vertex attribute scalar type reflection mismatch!\n");
                    failures++;
                } else {
                    printf("  [assert] vertex stage_in scalar types verified: attr0=FLOAT3, attr1=FLOAT2, attr2=UINT4, attr3=SINT2\n");
                }
                failures += validate_spirv_file("vertex_stage_in", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 3: Fragment shader with MRT + texture2d + sampler + lighting + depth
         * --------------------------------------------------------------- */
        {
            printf("[Test 3] Fragment shader (MRT color(0)+color(1), texture2d(0), sampler(0), lighting, depth(any))\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "struct FSIn {\n"
                 "    float4 pos [[position]];\n"
                 "    float2 uv;\n"
                 "    float3 normal;\n"
                 "};\n"
                 "struct LightUBO {\n"
                 "    float4 light_dir;\n"
                 "    float4 light_color;\n"
                 "};\n"
                 "struct MRTOut {\n"
                 "    float4 albedo [[color(0)]];\n"
                 "    float4 normal_out [[color(1)]];\n"
                 "    float  depth [[depth(any)]];\n"
                 "};\n"
                 "fragment MRTOut fs_mrt_lit(FSIn in [[stage_in]],\n"
                 "                           texture2d<float> tex [[texture(0)]],\n"
                 "                           sampler smp [[sampler(0)]],\n"
                 "                           constant LightUBO &light [[buffer(0)]]) {\n"
                 "    float4 c = tex.sample(smp, in.uv);\n"
                 "    float3 n = normalize(in.normal);\n"
                 "    float ndl = max(dot(n, normalize(light.light_dir.xyz)), 0.05f);\n"
                 "    MRTOut o;\n"
                 "    o.albedo = float4(c.rgb * light.light_color.rgb * ndl, c.a);\n"
                 "    o.normal_out = float4(n * 0.5f + 0.5f, 1.0f);\n"
                 "    o.depth = clamp(in.pos.z * 0.99f, 0.0f, 1.0f);\n"
                 "    return o;\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "fs_mrt_lit", RDNA4_AIR_STAGE_FRAGMENT, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [fragment_mrt]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("fragment_mrt", &res);
                if (res.stage != RDNA4_AIR_STAGE_FRAGMENT) {
                    fprintf(stderr, "FAIL [fragment_mrt]: wrong stage %u\n", res.stage);
                    failures++;
                }
                if (!has_binding(&res, RDNA4_AIR_BIND_BUFFER, 0, nullptr) ||
                    !has_binding(&res, RDNA4_AIR_BIND_TEXTURE, 0, nullptr) ||
                    !has_binding(&res, RDNA4_AIR_BIND_SAMPLER, 0, nullptr)) {
                    fprintf(stderr, "FAIL [fragment_mrt]: missing expected buffer(0)/texture(0)/sampler(0)\n");
                    failures++;
                }
                for (uint32_t bi = 0; bi < res.num_bindings; bi++) {
                    if (res.bindings[bi].vk_set != 1) {
                        fprintf(stderr, "FAIL [fragment_mrt]: binding[%u] has vk_set=%u (expected 1)\n",
                                bi, res.bindings[bi].vk_set);
                        failures++;
                    }
                }
                failures += validate_spirv_file("fragment_mrt", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 4: Post-tessellation vertex shader ([[patch(triangle, 3)]])
         * --------------------------------------------------------------- */
        {
            printf("[Test 4] Post-tessellation vertex shader ([[patch(triangle, 3)]], [[position_in_patch]])\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "struct ControlPoint {\n"
                 "    float3 pos [[attribute(0)]];\n"
                 "    float2 uv  [[attribute(1)]];\n"
                 "};\n"
                 "struct PatchIn {\n"
                 "    patch_control_point<ControlPoint> cp;\n"
                 "};\n"
                 "struct TessOut {\n"
                 "    float4 pos [[position]];\n"
                 "    float2 uv;\n"
                 "};\n"
                 "[[patch(triangle, 3)]]\n"
                 "vertex TessOut tess_eval_tri(PatchIn in [[stage_in]],\n"
                 "                             float3 bary [[position_in_patch]],\n"
                 "                             constant float4x4 &mvp [[buffer(0)]]) {\n"
                 "    float3 p = in.cp[0].pos * bary.x + in.cp[1].pos * bary.y + in.cp[2].pos * bary.z;\n"
                 "    float2 t = in.cp[0].uv  * bary.x + in.cp[1].uv  * bary.y + in.cp[2].uv  * bary.z;\n"
                 "    TessOut o;\n"
                 "    o.pos = mvp * float4(p, 1.0f);\n"
                 "    o.uv  = t;\n"
                 "    return o;\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "tess_eval_tri", RDNA4_AIR_STAGE_TESS_EVL, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [tess_eval_tri]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("tess_eval_tri", &res);
                if (res.uses_tessellation != 1 || res.stage != RDNA4_AIR_STAGE_TESS_EVL) {
                    fprintf(stderr, "FAIL [tess_eval_tri]: expected uses_tessellation=1 and stage=TESS_EVL (got tess=%u stage=%u)\n",
                            res.uses_tessellation, res.stage);
                    failures++;
                } else {
                    printf("  [assert] tessellation evaluation stage detected (uses_tessellation=1, stage=TESS_EVL)\n");
                }
                failures += validate_spirv_file("tess_eval_tri", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 5: GLCoreIR reflection mode (RDNA4_AIR_FLAG_GLCORE_IR)
         * --------------------------------------------------------------- */
        {
            printf("[Test 5] GLCoreIR reflection mode (vs_/fs_ tex_N, smp_N, uniform_buffer, ubo_k for buffer 18+k)\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "struct GLVSIn { float3 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; };\n"
                 "struct GLVSOut { float4 pos [[position]]; float2 uv; float4 tint; };\n"
                 "struct GLUniforms { float4x4 mvp; };\n"
                 "struct GLUBO0 { float4 tint; };\n"
                 "struct GLUBO1 { float4 bias; };\n"
                 "vertex GLVSOut glcore_vs(GLVSIn in [[stage_in]],\n"
                 "                         constant GLUniforms &u [[buffer(0)]],\n"
                 "                         constant GLUBO0 &u0 [[buffer(18)]],\n"
                 "                         texture2d<float> disp [[texture(0)]],\n"
                 "                         sampler disp_smp [[sampler(0)]]) {\n"
                 "    float4 d = disp.sample(disp_smp, in.uv, level(0.0f));\n"
                 "    GLVSOut o;\n"
                 "    o.pos = u.mvp * float4(in.pos + d.xyz * 0.1f, 1.0f);\n"
                 "    o.uv = in.uv;\n"
                 "    o.tint = u0.tint;\n"
                 "    return o;\n"
                 "}\n"
                 "fragment float4 glcore_fs(GLVSOut in [[stage_in]],\n"
                 "                          constant GLUniforms &u [[buffer(0)]],\n"
                 "                          constant GLUBO0 &u0 [[buffer(18)]],\n"
                 "                          constant GLUBO1 &u1 [[buffer(19)]],\n"
                 "                          texture2d<float> diffuse [[texture(0)]],\n"
                 "                          sampler diffuse_smp [[sampler(0)]]) {\n"
                 "    float4 c = diffuse.sample(diffuse_smp, in.uv);\n"
                 "    return c * in.tint * u0.tint + u1.bias + u.mvp[0];\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result vs_res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "glcore_vs", RDNA4_AIR_STAGE_VERTEX, RDNA4_AIR_FLAG_GLCORE_IR, &vs_res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [glcore_vs]: rc=%d err='%s'\n", rc, vs_res.error_msg);
                failures++;
            } else {
                print_reflection("glcore_vs", &vs_res);
                if (!has_binding(&vs_res, RDNA4_AIR_BIND_BUFFER, 0, "uniform_buffer") ||
                    !has_binding(&vs_res, RDNA4_AIR_BIND_BUFFER, 18, "ubo_0") ||
                    !has_binding(&vs_res, RDNA4_AIR_BIND_TEXTURE, 0, "vs_tex_0") ||
                    !has_binding(&vs_res, RDNA4_AIR_BIND_SAMPLER, 0, "vs_smp_0")) {
                    fprintf(stderr, "FAIL [glcore_vs]: missing expected GLCoreIR names (uniform_buffer, ubo_0, vs_tex_0, vs_smp_0)\n");
                    failures++;
                } else {
                    printf("  [assert] GLCoreIR VS names verified: uniform_buffer, ubo_0, vs_tex_0, vs_smp_0\n");
                }
                failures += validate_spirv_file("glcore_vs", vs_res.spirv_words, vs_res.spirv_word_count);
                g_free(&vs_res);
            }

            struct rdna4_air_result fs_res;
            rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                             "glcore_fs", RDNA4_AIR_STAGE_FRAGMENT, RDNA4_AIR_FLAG_GLCORE_IR, &fs_res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [glcore_fs]: rc=%d err='%s'\n", rc, fs_res.error_msg);
                failures++;
            } else {
                print_reflection("glcore_fs", &fs_res);
                if (!has_binding(&fs_res, RDNA4_AIR_BIND_BUFFER, 0, "uniform_buffer") ||
                    !has_binding(&fs_res, RDNA4_AIR_BIND_BUFFER, 18, "ubo_0") ||
                    !has_binding(&fs_res, RDNA4_AIR_BIND_BUFFER, 19, "ubo_1") ||
                    !has_binding(&fs_res, RDNA4_AIR_BIND_TEXTURE, 0, "fs_tex_0") ||
                    !has_binding(&fs_res, RDNA4_AIR_BIND_SAMPLER, 0, "fs_smp_0")) {
                    fprintf(stderr, "FAIL [glcore_fs]: missing expected GLCoreIR names (uniform_buffer, ubo_0, ubo_1, fs_tex_0, fs_smp_0)\n");
                    failures++;
                } else {
                    printf("  [assert] GLCoreIR FS names verified: uniform_buffer, ubo_0, ubo_1, fs_tex_0, fs_smp_0\n");
                }
                for (uint32_t bi = 0; bi < fs_res.num_bindings; bi++) {
                    if (fs_res.bindings[bi].vk_set != 1) {
                        fprintf(stderr, "FAIL [glcore_fs]: binding[%u] has vk_set=%u (expected 1)\n",
                                bi, fs_res.bindings[bi].vk_set);
                        failures++;
                    }
                }
                failures += validate_spirv_file("glcore_fs", fs_res.spirv_words, fs_res.spirv_word_count);
                g_free(&fs_res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 6: Loop + half/fp16 + threadgroup memory (must NOT set uses_atomics!)
         * --------------------------------------------------------------- */
        {
            printf("[Test 6] Loop + half/fp16 + threadgroup memory (verifying OpPhi/OpLoopMerge != atomics)\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void loop_tg_half(device half *out [[buffer(0)]],\n"
                 "                         constant uint &count [[buffer(1)]],\n"
                 "                         uint tid [[thread_index_in_threadgroup]],\n"
                 "                         uint gid [[thread_position_in_grid]]) {\n"
                 "    threadgroup float scratch[64];\n"
                 "    float acc = 0.0f;\n"
                 "    for (uint i = 0; i < count; ++i) {\n"
                 "        acc += float(i) * 0.25f;\n"
                 "    }\n"
                 "    scratch[tid & 63u] = acc;\n"
                 "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                 "    out[gid] = half(scratch[(tid + 1u) & 63u]);\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "loop_tg_half", RDNA4_AIR_STAGE_COMPUTE, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [loop_tg_half]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("loop_tg_half", &res);
                if (res.uses_atomics != 0) {
                    fprintf(stderr, "FAIL [loop_tg_half]: false-positive uses_atomics=%u on loop shader!\n",
                            res.uses_atomics);
                    failures++;
                } else {
                    printf("  [assert] loop shader cleanly reports uses_atomics=0\n");
                }
                failures += validate_spirv_file("loop_tg_half", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 7: Atomic compute shader (must set uses_atomics == 1)
         * --------------------------------------------------------------- */
        {
            printf("[Test 7] Atomic compute shader (atomic_fetch_add_explicit -> uses_atomics=1)\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void atomic_inc(device atomic_uint *counter [[buffer(0)]],\n"
                 "                       device uint *out [[buffer(1)]],\n"
                 "                       uint gid [[thread_position_in_grid]]) {\n"
                 "    uint prev = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);\n"
                 "    out[gid] = prev;\n"
                 "}\n";

            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                 "atomic_inc", RDNA4_AIR_STAGE_COMPUTE, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [atomic_inc]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                print_reflection("atomic_inc", &res);
                if (res.uses_atomics != 1) {
                    fprintf(stderr, "FAIL [atomic_inc]: expected uses_atomics=1, got %u\n", res.uses_atomics);
                    failures++;
                } else {
                    printf("  [assert] atomic shader accurately reports uses_atomics=1\n");
                }
                failures += validate_spirv_file("atomic_inc", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 8: Concurrent multi-threaded translation + error handling
         * --------------------------------------------------------------- */
        {
            printf("[Test 8] Concurrent 4-thread translation stress + corrupt input safety\n");
            NSString *msl =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void mt_add(device float *a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
                 "    a[gid] = a[gid] + 2.0f;\n"
                 "}\n";
            NSData *mlib = compile_metallib_from_msl(dev, msl);
            if (!mlib) return 1;

            struct MtArg {
                const uint8_t *bytes;
                size_t len;
                int errors;
            };
            auto worker = [](void *p) -> void * {
                MtArg *a = (MtArg *)p;
                for (int i = 0; i < 4; ++i) {
                    struct rdna4_air_result r;
                    int rc = g_translate(a->bytes, a->len, "mt_add", RDNA4_AIR_STAGE_COMPUTE, 0, &r);
                    if (rc != 0 || !r.spirv_words || r.spirv_word_count < 5 || r.spirv_words[0] != 0x07230203u) {
                        a->errors++;
                    }
                    g_free(&r);
                }
                return nullptr;
            };
            pthread_t th[4];
            MtArg args[4];
            for (int t = 0; t < 4; ++t) {
                args[t] = { (const uint8_t *)[mlib bytes], [mlib length], 0 };
                pthread_create(&th[t], nullptr, worker, &args[t]);
            }
            int mt_errs = 0;
            for (int t = 0; t < 4; ++t) {
                pthread_join(th[t], nullptr);
                mt_errs += args[t].errors;
            }
            if (mt_errs != 0) {
                fprintf(stderr, "FAIL [mt_stress]: %d thread translation error(s)\n", mt_errs);
                failures++;
            } else {
                printf("  [assert] 4 threads x 4 concurrent translations (16 total) passed cleanly\n");
            }

            /* Corrupt / truncated input & invalid UTF-8 entry_name must fail cleanly without crashing */
            const uint8_t garbage[] = { 'M', 'T', 'L', 'B', 0xFF, 0xFF, 0x00, 0x01 };
            struct rdna4_air_result bad_res;
            int bad_rc = g_translate(garbage, sizeof(garbage), "x", RDNA4_AIR_STAGE_COMPUTE, 0, &bad_res);
            if (bad_rc == 0 || bad_res.error_msg[0] == '\0') {
                fprintf(stderr, "FAIL [corrupt_input]: expected error on corrupt MTLB (rc=%d)\n", bad_rc);
                failures++;
            } else {
                printf("  [assert] corrupt MTLB cleanly rejected (rc=%d, err='%s')\n", bad_rc, bad_res.error_msg);
            }
            g_free(&bad_res);

            const char bad_utf8[] = { (char)0xFF, (char)0xFE, 0 };
            int utf_rc = g_translate((const uint8_t *)[mlib bytes], [mlib length],
                                     bad_utf8, RDNA4_AIR_STAGE_COMPUTE, 0, &bad_res);
            if (utf_rc == 0) {
                fprintf(stderr, "FAIL [bad_utf8]: expected error on invalid UTF-8 entry_name\n");
                failures++;
            } else {
                printf("  [assert] invalid UTF-8 entry_name cleanly rejected (rc=%d, err='%s')\n",
                       utf_rc, bad_res.error_msg);
            }
            g_free(&bad_res);
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 9: RDNA4 WGP L0 Coherency (barrier -> Coherent on written SSBO)
         *         & Zero-NonUniform Direct Texture Sampling (no ACO waterfall)
         * --------------------------------------------------------------- */
        {
            printf("[Test 9] RDNA4 WGP L0 Coherency + Zero-NonUniform Direct Texture Sampling\n");
            NSString *msl_barrier =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void wgp_barrier_copy(device const float *src [[buffer(0)]],\n"
                 "                             device float *dst [[buffer(1)]],\n"
                 "                             uint tid [[thread_position_in_threadgroup]],\n"
                 "                             uint gid [[thread_position_in_grid]]) {\n"
                 "    dst[gid] = src[gid] * 2.0f;\n"
                 "    threadgroup_barrier(mem_flags::mem_device);\n"
                 "    if (tid == 0) { dst[gid] += dst[gid + 1]; }\n"
                 "}\n";
            NSData *mlib_bar = compile_metallib_from_msl(dev, msl_barrier);
            if (!mlib_bar) return 1;

            struct rdna4_air_result res;
            int rc = g_translate((const uint8_t *)[mlib_bar bytes], [mlib_bar length],
                                 "wgp_barrier_copy", RDNA4_AIR_STAGE_COMPUTE, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [wgp_barrier_copy]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                uint32_t coherent_count = 0;
                size_t p = 5;
                while (p < res.spirv_word_count) {
                    uint32_t w = res.spirv_words[p];
                    uint32_t op = w & 0xffffu;
                    uint32_t wc = w >> 16;
                    if (wc == 0 || p + wc > res.spirv_word_count) break;
                    if (op == 71u /* OpDecorate */ && wc >= 3 && res.spirv_words[p + 2] == 23u /* Coherent */) {
                        coherent_count++;
                    }
                    p += wc;
                }
                if (coherent_count == 0) {
                    fprintf(stderr, "FAIL [wgp_barrier_copy]: expected Coherent decoration on written SSBO\n");
                    failures++;
                } else {
                    printf("  [assert] WGP barrier kernel emitted %u Coherent decoration(s) on written SSBO\n",
                           coherent_count);
                }
                failures += validate_spirv_file("wgp_barrier_copy", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }

            /* Direct texture2d sample must emit 0 NonUniform decorations (no ACO waterfall loop) */
            NSString *msl_tex =
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "struct Fin { float4 pos [[position]]; float2 uv; };\n"
                 "fragment float4 fs_direct_tex(Fin in [[stage_in]],\n"
                 "                              texture2d<float> t [[texture(0)]],\n"
                 "                              sampler s [[sampler(0)]]) {\n"
                 "    return t.sample(s, in.uv);\n"
                 "}\n";
            NSData *mlib_tex = compile_metallib_from_msl(dev, msl_tex);
            if (!mlib_tex) return 1;
            rc = g_translate((const uint8_t *)[mlib_tex bytes], [mlib_tex length],
                             "fs_direct_tex", RDNA4_AIR_STAGE_FRAGMENT, 0, &res);
            if (rc != 0) {
                fprintf(stderr, "FAIL [fs_direct_tex]: rc=%d err='%s'\n", rc, res.error_msg);
                failures++;
            } else {
                uint32_t nonuniform_count = 0;
                size_t p = 5;
                while (p < res.spirv_word_count) {
                    uint32_t w = res.spirv_words[p];
                    uint32_t op = w & 0xffffu;
                    uint32_t wc = w >> 16;
                    if (wc == 0 || p + wc > res.spirv_word_count) break;
                    if (op == 71u /* OpDecorate */ && wc >= 3 && res.spirv_words[p + 2] == 4900u /* NonUniform */) {
                        nonuniform_count++;
                    }
                    p += wc;
                }
                if (nonuniform_count != 0) {
                    fprintf(stderr, "FAIL [fs_direct_tex]: expected 0 NonUniform decorations, got %u\n",
                            nonuniform_count);
                    failures++;
                } else {
                    printf("  [assert] direct [[texture(0)]] fragment shader has 0 NonUniform decorations (no ACO waterfall)\n");
                }
                failures += validate_spirv_file("fs_direct_tex", res.spirv_words, res.spirv_word_count);
                g_free(&res);
            }
            printf("\n");
        }

        /* ---------------------------------------------------------------
         * Test 10: v1.0.7 C ABI extensions (raster_sample_count + translate_linked)
         * --------------------------------------------------------------- */
        {
            printf("[Test 10] v1.0.7 C ABI (rdna4_air_set_raster_sample_count + rdna4_air_translate_linked)\n");
            auto fn_set_rsc = (rdna4_air_set_raster_sample_count_fn)dlsym(handle, "rdna4_air_set_raster_sample_count");
            auto fn_linked  = (rdna4_air_translate_linked_fn)dlsym(handle, "rdna4_air_translate_linked");
            if (!fn_set_rsc || !fn_linked) {
                fprintf(stderr, "FAIL [v107_abi]: missing rdna4_air_set_raster_sample_count or rdna4_air_translate_linked\n");
                failures++;
            } else {
                NSString *msl_msaa =
                    @"#include <metal_stdlib>\n"
                     "using namespace metal;\n"
                     "fragment float4 fs_num_samples(uint n [[num_samples]]) {\n"
                     "    return float4(float(n) / 8.0f, 0.5f, 0.25f, 1.0f);\n"
                     "}\n";
                NSData *mlib_msaa = compile_metallib_from_msl(dev, msl_msaa);
                if (!mlib_msaa) return 1;
                fn_set_rsc(8);
                struct rdna4_air_result res;
                int rc = fn_linked((const uint8_t *)[mlib_msaa bytes], [mlib_msaa length],
                                   "fs_num_samples", RDNA4_AIR_STAGE_FRAGMENT, 0,
                                   nullptr, 0, &res);
                fn_set_rsc(0);
                if (rc != 0) {
                    fprintf(stderr, "FAIL [fs_num_samples]: rc=%d err='%s'\n", rc, res.error_msg);
                    failures++;
                } else {
                    printf("  [assert] rdna4_air_set_raster_sample_count(8) + rdna4_air_translate_linked succeeded (%zu words)\n",
                           res.spirv_word_count);
                    failures += validate_spirv_file("fs_num_samples", res.spirv_words, res.spirv_word_count);
                    g_free(&res);
                }
                /* Reject null deps pointer when num_deps > 0 */
                int bad_rc = fn_linked((const uint8_t *)[mlib_msaa bytes], [mlib_msaa length],
                                       "fs_num_samples", RDNA4_AIR_STAGE_FRAGMENT, 0,
                                       nullptr, 1, &res);
                if (bad_rc == 0) {
                    fprintf(stderr, "FAIL [linked_bad_deps]: expected error for null deps with num_deps=1\n");
                    failures++;
                } else {
                    printf("  [assert] invalid linked deps cleanly rejected (rc=%d, err='%s')\n",
                           bad_rc, res.error_msg);
                }
                g_free(&res);
            }
            printf("\n");
        }

        dlclose(handle);

        if (failures == 0) {
            printf("=== ALL SPIR-V TRANSLATION, REFLECTION, MT & ERROR-HANDLING CHECKS PASSED (0 failures) ===\n");
            return 0;
        } else {
            fprintf(stderr, "=== FAILED WITH %d ERROR(S) ===\n", failures);
            return 1;
        }
    }
}
