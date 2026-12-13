/*
 * Copyright (c) 2026 RDNA4intosh Contributors
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Native macOS Metal benchmark suite targeting the live AMD Radeon RX 6600 eGPU.
 * Measures:
 *   (a) PCIe / Thunderbolt 3 H2D & D2H transfer bandwidth (64 MiB & 256 MiB)
 *   (b) Command buffer & draw-call submission rate (5,000 draws & 5,000 CB submits)
 *   (c) 1600x900 8x MSAA offscreen 3D PBR rasterization + depth + MSAA resolve
 *   (d) 2,000,000-triangle/frame geometry rasterization throughput (1600x900)
 *   (e) VRAM GDDR6 bandwidth (256 MiB copy) + Infinity Cache probe + FP32 FMA TFLOPS
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double now_sec() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static NSString* const kMetalShaderSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Benchmark (b): Tiny draw-call submission shader
// ---------------------------------------------------------------------------
struct TinyUniforms {
    float4 offset_scale;
    float4 color;
};

struct TinyOut {
    float4 position [[position]];
    float4 color;
};

vertex TinyOut tiny_vs(uint vid [[vertex_id]],
                       constant TinyUniforms& u [[buffer(0)]]) {
    const float2 tri[3] = {
        float2(-0.02f, -0.02f),
        float2( 0.02f, -0.02f),
        float2( 0.00f,  0.02f)
    };
    TinyOut o;
    float2 p = tri[vid % 3] * u.offset_scale.z + u.offset_scale.xy;
    o.position = float4(p, 0.5f, 1.0f);
    o.color = u.color;
    return o;
}

fragment float4 tiny_fs(TinyOut in [[stage_in]]) {
    return in.color;
}

// ---------------------------------------------------------------------------
// Benchmark (c): 1600x900 8x MSAA PBR Heaven-like 3D Rasterization Shader
// ---------------------------------------------------------------------------
struct PbrVertex {
    float3 pos;
    float3 norm;
    float2 uv;
};

struct PbrUniforms {
    float4x4 mvp;
    float4x4 model;
    float4 camPos;
    float4 lightDir0;
    float4 lightCol0;
    float4 lightPos1;
    float4 lightCol1;
    float4 lightPos2;
    float4 lightCol2;
    float4 params; // x = time, y = metallic, z = roughness, w = fogDensity
};

struct PbrVOut {
    float4 position [[position]];
    float3 worldPos;
    float3 worldNorm;
    float2 uv;
};

vertex PbrVOut pbr_vs(device const PbrVertex* verts [[buffer(0)]],
                      constant PbrUniforms& u [[buffer(1)]],
                      uint vid [[vertex_id]]) {
    PbrVertex v = verts[vid];
    float wave = 0.06f * sin(v.pos.x * 2.5f + u.params.x) * cos(v.pos.z * 2.5f + u.params.x * 0.7f);
    float3 p = v.pos + float3(0.0f, wave, 0.0f);

    PbrVOut o;
    float4 wp = u.model * float4(p, 1.0f);
    o.worldPos = wp.xyz;
    o.worldNorm = normalize((u.model * float4(v.norm, 0.0f)).xyz);
    o.uv = v.uv;
    o.position = u.mvp * float4(p, 1.0f);
    return o;
}

static inline float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * d * d, 1e-5f);
}

static inline float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) * 0.125f;
    return ndotv / max(ndotv * (1.0f - k) + k, 1e-5f);
}

static inline float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

static inline float3 fresnel_schlick(float cosTheta, float3 F0) {
    float t = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float t2 = t * t;
    return F0 + (1.0f - F0) * (t2 * t2 * t);
}

static inline float3 eval_pbr_light(float3 N, float3 V, float3 L, float3 radiance,
                                    float3 albedo, float metallic, float roughness, float3 F0) {
    float3 H = normalize(V + L);
    float ndotl = max(dot(N, L), 0.0f);
    float ndotv = max(dot(N, V), 1e-4f);
    float ndoth = max(dot(N, H), 0.0f);
    float hdotv = max(dot(H, V), 0.0f);

    float D = distribution_ggx(ndoth, roughness);
    float G = geometry_smith(ndotv, ndotl, roughness);
    float3 F = fresnel_schlick(hdotv, F0);

    float3 spec = (D * G * F) / max(4.0f * ndotv * ndotl, 1e-4f);
    float3 kD = (1.0f - F) * (1.0f - metallic);
    return (kD * albedo / 3.14159265f + spec) * radiance * ndotl;
}

fragment float4 pbr_fs(PbrVOut in [[stage_in]],
                       constant PbrUniforms& u [[buffer(1)]],
                       texture2d<float> detailTex [[texture(0)]],
                       sampler detailSamp [[sampler(0)]]) {
    float4 texA = detailTex.sample(detailSamp, in.uv * 4.0f);
    float4 texB = detailTex.sample(detailSamp, in.uv * 11.0f + float2(u.params.x * 0.02f, -u.params.x * 0.015f));

    // Perturb surface normal from procedural detail texture
    float3 nPerturb = float3((texB.r - 0.5f) * 0.35f, (texB.g - 0.5f) * 0.35f, 1.0f);
    float3 N = normalize(in.worldNorm + nPerturb * 0.25f);
    float3 V = normalize(u.camPos.xyz - in.worldPos);

    float3 albedo = mix(texA.rgb, float3(0.45f, 0.52f, 0.62f), 0.25f);
    float metallic = clamp(u.params.y + (texA.a - 0.5f) * 0.3f, 0.05f, 0.95f);
    float roughness = clamp(u.params.z + (texB.b - 0.5f) * 0.25f, 0.08f, 0.92f);
    float3 F0 = mix(float3(0.04f), albedo, metallic);

    float3 Lo = float3(0.0f);

    // Light 0: directional sun
    Lo += eval_pbr_light(N, V, normalize(u.lightDir0.xyz), u.lightCol0.rgb,
                         albedo, metallic, roughness, F0);

    // Light 1: warm point light
    float3 d1 = u.lightPos1.xyz - in.worldPos;
    float dist1 = length(d1);
    float atten1 = 1.0f / (1.0f + 0.14f * dist1 + 0.07f * dist1 * dist1);
    Lo += eval_pbr_light(N, V, d1 / max(dist1, 1e-4f), u.lightCol1.rgb * atten1,
                         albedo, metallic, roughness, F0);

    // Light 2: cool point light
    float3 d2 = u.lightPos2.xyz - in.worldPos;
    float dist2 = length(d2);
    float atten2 = 1.0f / (1.0f + 0.14f * dist2 + 0.07f * dist2 * dist2);
    Lo += eval_pbr_light(N, V, d2 / max(dist2, 1e-4f), u.lightCol2.rgb * atten2,
                         albedo, metallic, roughness, F0);

    // Ambient + height AO
    float ao = clamp(0.65f + 0.35f * N.y, 0.2f, 1.0f);
    float3 color = albedo * float3(0.09f, 0.11f, 0.15f) * ao + Lo;

    // Distance fog
    float camDist = length(u.camPos.xyz - in.worldPos);
    float fog = 1.0f - exp(-camDist * u.params.w);
    color = mix(color, float3(0.14f, 0.19f, 0.27f), clamp(fog, 0.0f, 0.75f));

    // ACES filmic tone map + gamma
    color = (color * (2.51f * color + 0.03f)) / (color * (2.43f * color + 0.59f) + 0.14f);
    color = pow(clamp(color, 0.0f, 1.0f), float3(1.0f / 2.2f));
    return float4(color, 1.0f);
}

// ---------------------------------------------------------------------------
// Benchmark (d): High-Triangle-Count Geometry Raster Shader (2M tris/frame)
// ---------------------------------------------------------------------------
struct GeoVertex {
    float3 pos;
    float3 norm;
};

struct GeoUniforms {
    float4x4 mvp;
    float4 lightDir;
};

struct GeoVOut {
    float4 position [[position]];
    float ndotl;
};

vertex GeoVOut geo_vs(device const GeoVertex* verts [[buffer(0)]],
                      constant GeoUniforms& u [[buffer(1)]],
                      uint vid [[vertex_id]]) {
    GeoVertex v = verts[vid];
    GeoVOut o;
    o.position = u.mvp * float4(v.pos, 1.0f);
    o.ndotl = max(dot(v.norm, u.lightDir.xyz), 0.12f);
    return o;
}

fragment float4 geo_fs(GeoVOut in [[stage_in]]) {
    return float4(in.ndotl * 0.7f, in.ndotl * 0.85f, in.ndotl, 1.0f);
}

// ---------------------------------------------------------------------------
// Benchmark (e): VRAM Bandwidth & FP32 FMA Compute Shaders
// ---------------------------------------------------------------------------
kernel void vram_init(device float4* dst [[buffer(0)]],
                      constant uint& count [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid < count) {
        float f = float(tid & 1023u) * 0.001f + 0.125f;
        dst[tid] = float4(f, f * 1.1f, f * 1.2f, f * 1.3f);
    }
}

kernel void vram_copy_vec4(device const float4* src [[buffer(0)]],
                           device float4* dst [[buffer(1)]],
                           constant uint& vec4Count [[buffer(2)]],
                           uint tid [[thread_position_in_grid]],
                           uint gridSize [[threads_per_grid]]) {
    uint base = tid * 4u;
    uint stride = gridSize * 4u;
    for (uint i = base; i + 3u < vec4Count; i += stride) {
        float4 v0 = src[i + 0u];
        float4 v1 = src[i + 1u];
        float4 v2 = src[i + 2u];
        float4 v3 = src[i + 3u];
        dst[i + 0u] = v0;
        dst[i + 1u] = v1;
        dst[i + 2u] = v2;
        dst[i + 3u] = v3;
    }
}

struct FmaParams {
    float4 mul;
    float4 add;
    uint iters;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void fp32_fma_bench(device float4* out [[buffer(0)]],
                           constant FmaParams& p [[buffer(1)]],
                           uint tid [[thread_position_in_grid]]) {
    float t = float(tid & 4095u) * 1e-4f + 0.25f;
    float4 a0 = float4(t, t + 0.1f, t + 0.2f, t + 0.3f);
    float4 a1 = float4(t + 0.4f, t + 0.5f, t + 0.6f, t + 0.7f);
    float4 a2 = float4(t + 0.8f, t + 0.9f, t + 1.0f, t + 1.1f);
    float4 a3 = float4(t + 1.2f, t + 1.3f, t + 1.4f, t + 1.5f);
    float4 a4 = float4(t + 1.6f, t + 1.7f, t + 1.8f, t + 1.9f);
    float4 a5 = float4(t + 2.0f, t + 2.1f, t + 2.2f, t + 2.3f);
    float4 a6 = float4(t + 2.4f, t + 2.5f, t + 2.6f, t + 2.7f);
    float4 a7 = float4(t + 2.8f, t + 2.9f, t + 3.0f, t + 3.1f);

    float4 m = p.mul;
    float4 k = p.add;
    uint n = p.iters;

    for (uint i = 0; i < n; ++i) {
        a0 = fma(a0, m, k);
        a1 = fma(a1, m, k);
        a2 = fma(a2, m, k);
        a3 = fma(a3, m, k);
        a4 = fma(a4, m, k);
        a5 = fma(a5, m, k);
        a6 = fma(a6, m, k);
        a7 = fma(a7, m, k);
    }

    out[tid] = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
}
)MSL";

// ---------------------------------------------------------------------------
// Minimal CPU math helpers (column-major 4x4 matrices matching Metal float4x4)
// ---------------------------------------------------------------------------
struct Mat4 {
    float m[16];
};

static Mat4 mat4_identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

static Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + row] * b.m[col * 4 + k];
            }
            r.m[col * 4 + row] = sum;
        }
    }
    return r;
}

static Mat4 mat4_perspective(float fovYRad, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovYRad * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = zf / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (zn * zf) / (zn - zf);
    return r;
}

static Mat4 mat4_lookat(const float eye[3], const float center[3], const float up[3]) {
    float f[3] = { center[0] - eye[0], center[1] - eye[1], center[2] - eye[2] };
    float fl = std::sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    f[0] /= fl; f[1] /= fl; f[2] /= fl;

    float s[3] = {
        f[1]*up[2] - f[2]*up[1],
        f[2]*up[0] - f[0]*up[2],
        f[0]*up[1] - f[1]*up[0]
    };
    float sl = std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    s[0] /= sl; s[1] /= sl; s[2] /= sl;

    float u[3] = {
        s[1]*f[2] - s[2]*f[1],
        s[2]*f[0] - s[0]*f[2],
        s[0]*f[1] - s[1]*f[0]
    };

    Mat4 r = mat4_identity();
    r.m[0] = s[0];  r.m[4] = s[1];  r.m[8]  = s[2];
    r.m[1] = u[0];  r.m[5] = u[1];  r.m[9]  = u[2];
    r.m[2] = -f[0]; r.m[6] = -f[1]; r.m[10] = -f[2];
    r.m[12] = -(s[0]*eye[0] + s[1]*eye[1] + s[2]*eye[2]);
    r.m[13] = -(u[0]*eye[0] + u[1]*eye[1] + u[2]*eye[2]);
    r.m[14] =  (f[0]*eye[0] + f[1]*eye[1] + f[2]*eye[2]);
    return r;
}

static Mat4 mat4_rot_y(float rad) {
    Mat4 r = mat4_identity();
    float c = std::cos(rad), s = std::sin(rad);
    r.m[0] = c;  r.m[8] = s;
    r.m[2] = -s; r.m[10] = c;
    return r;
}

struct PbrVertexCPU {
    float pos[3];
    float pad0;
    float norm[3];
    float pad1;
    float uv[2];
    float pad2[2];
};

// Note: Metal float3 has 16-byte alignment in struct layout!
static_assert(sizeof(PbrVertexCPU) == 48, "Must match Metal PbrVertex alignment");

struct PbrUniformsCPU {
    Mat4 mvp;
    Mat4 model;
    float camPos[4];
    float lightDir0[4];
    float lightCol0[4];
    float lightPos1[4];
    float lightCol1[4];
    float lightPos2[4];
    float lightCol2[4];
    float params[4];
};

struct GeoVertexCPU {
    float pos[3];
    float pad0;
    float norm[3];
    float pad1;
};
static_assert(sizeof(GeoVertexCPU) == 32, "Must match Metal GeoVertex alignment");

struct GeoUniformsCPU {
    Mat4 mvp;
    float lightDir[4];
};

struct TinyUniformsCPU {
    float offset_scale[4];
    float color[4];
};

struct FmaParamsCPU {
    float mul[4];
    float add[4];
    uint32_t iters;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct BenchResults {
    std::string deviceName;
    uint64_t registryID = 0;
    uint64_t recommendedMaxWorkingSetSize = 0;
    bool hasUnifiedMemory = false;
    bool isLowPower = false;
    bool isRemovable = false;
    bool isHeadless = false;
    bool supports8xMSAA = false;

    // (a) PCIe TB3 H2D / D2H
    double h2d64MB_GBs = 0.0;
    double d2h64MB_GBs = 0.0;
    double h2d256MB_GBs = 0.0;
    double d2h256MB_GBs = 0.0;
    double h2d64MB_ms = 0.0;
    double d2h64MB_ms = 0.0;
    double h2d256MB_ms = 0.0;
    double d2h256MB_ms = 0.0;
    bool pcieIntegrityOK = false;

    // (b) Command Buffer & Draw Call Submission
    uint32_t drawCallCount = 5000;
    double singleCbDrawEncodeUs = 0.0;
    double singleCbDrawsPerSec = 0.0;
    double singleCbTotalMs = 0.0;

    uint32_t cbSubmitCount = 5000;
    double cbEncodeCommitUs = 0.0;
    double cbSubmitsPerSec = 0.0;
    double cbSubmitTotalMs = 0.0;

    double syncRoundtripLatencyUs = 0.0;

    // (c) 1600x900 8x MSAA Heaven-like PBR
    uint32_t pbrTriangles = 0;
    double pbrFps = 0.0;
    double pbrAvgMs = 0.0;
    double pbrMinMs = 0.0;
    double pbrMaxMs = 0.0;
    double pbrP99Ms = 0.0;
    double pbrGpuAvgMs = 0.0;
    uint64_t pbrPixelChecksum = 0;

    // (d) 2M-Triangle Geometry Raster
    uint32_t geoTriangles = 2000000;
    double geoFps = 0.0;
    double geoAvgMs = 0.0;
    double geoMtrisPerSec = 0.0;
    double geoGpuAvgMs = 0.0;
    uint64_t geoPixelChecksum = 0;

    // (e) VRAM Bandwidth & FP32 Compute
    double vram256MB_GBs = 0.0;
    double vram256MB_gpuGBs = 0.0;
    double infinityCache8MB_GBs = 0.0;
    double fp32Tflops = 0.0;
    double fp32GpuTflops = 0.0;
    double fp32CheckValue = 0.0;
};

static id<MTLDevice> select_rx6600_device() {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    std::printf("Discovered %lu Metal device(s):\n", (unsigned long)devices.count);

    id<MTLDevice> chosen = nil;
    id<MTLDevice> fallbackAmd = nil;
    id<MTLDevice> fallbackDiscrete = nil;

    for (id<MTLDevice> dev in devices) {
        NSString* name = dev.name;
        std::printf("  - [%016llx] %s (lowPower=%s, unified=%s, removable=%s, headless=%s, maxWS=%.1f MiB)\n",
                    (unsigned long long)dev.registryID,
                    name.UTF8String,
                    dev.isLowPower ? "yes" : "no",
                    dev.hasUnifiedMemory ? "yes" : "no",
                    dev.isRemovable ? "yes" : "no",
                    dev.isHeadless ? "yes" : "no",
                    (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0));

        if (!dev.isLowPower) {
            if (!fallbackDiscrete) fallbackDiscrete = dev;
            if ([name localizedCaseInsensitiveContainsString:@"6600"]) {
                chosen = dev;
            } else if ([name localizedCaseInsensitiveContainsString:@"AMD"] ||
                       [name localizedCaseInsensitiveContainsString:@"Radeon"]) {
                if (!fallbackAmd) fallbackAmd = dev;
            }
        }
    }

    if (!chosen) chosen = fallbackAmd ? fallbackAmd : fallbackDiscrete;
    return chosen;
}

static bool check_cb(id<MTLCommandBuffer> cb, const char* label) {
    if (cb.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "ERROR: Command buffer '%s' failed (status=%lu, error=%s)\n",
                     label, (unsigned long)cb.status,
                     cb.error ? cb.error.localizedDescription.UTF8String : "none");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// (a) PCIe Thunderbolt 3 H2D / D2H Bandwidth
// ---------------------------------------------------------------------------
static bool run_pcie_bench(id<MTLDevice> device, id<MTLCommandQueue> queue, BenchResults& res) {
    std::printf("\n=== (a) PCIe / Thunderbolt 3 H2D & D2H Transfer Bandwidth ===\n");
    const size_t sizes[2] = { 64ULL * 1024 * 1024, 256ULL * 1024 * 1024 };
    const int iters[2] = { 20, 10 };
    const int warmups = 3;
    bool allIntegrityOK = true;

    for (int s = 0; s < 2; ++s) {
        size_t bytes = sizes[s];
        int nIter = iters[s];

        id<MTLBuffer> hostSrc = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> hostDst = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> vramBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!hostSrc || !hostDst || !vramBuf) {
            std::fprintf(stderr, "Failed to allocate %zu MiB buffers\n", bytes / (1024 * 1024));
            return false;
        }

        // Fault and populate host buffers
        uint32_t* pSrc = static_cast<uint32_t*>(hostSrc.contents);
        uint32_t* pDst = static_cast<uint32_t*>(hostDst.contents);
        size_t words = bytes / sizeof(uint32_t);
        for (size_t i = 0; i < words; i += 1024) {
            pSrc[i] = static_cast<uint32_t>(0xA5000000u ^ (i * 2654435761u));
            pDst[i] = 0u;
        }
        pSrc[words - 1] = 0xDEADBEEFu;
        pDst[words - 1] = 0u;

        // Warmup H2D + D2H
        for (int w = 0; w < warmups; ++w) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:hostSrc sourceOffset:0 toBuffer:vramBuf destinationOffset:0 size:bytes];
                [blit copyFromBuffer:vramBuf sourceOffset:0 toBuffer:hostDst destinationOffset:0 size:bytes];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (!check_cb(cb, "pcie_warmup")) return false;
            }
        }

        // Timed H2D (pipelined sequential copies in one CB for sustained TB3 link saturation)
        double t0 = now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < nIter; ++i) {
                [blit copyFromBuffer:hostSrc sourceOffset:0 toBuffer:vramBuf destinationOffset:0 size:bytes];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "pcie_h2d")) return false;
        }
        double h2dSec = now_sec() - t0;
        double h2dGBs = (static_cast<double>(bytes) * nIter) / (h2dSec * 1e9);
        double h2dAvgMs = (h2dSec * 1000.0) / nIter;

        // Clear destination sentinels before D2H
        pDst[0] = 0;
        pDst[words / 2 & ~1023ULL] = 0;
        pDst[words - 1] = 0;

        // Timed D2H
        double t1 = now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (int i = 0; i < nIter; ++i) {
                [blit copyFromBuffer:vramBuf sourceOffset:0 toBuffer:hostDst destinationOffset:0 size:bytes];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "pcie_d2h")) return false;
        }
        double d2hSec = now_sec() - t1;
        double d2hGBs = (static_cast<double>(bytes) * nIter) / (d2hSec * 1e9);
        double d2hAvgMs = (d2hSec * 1000.0) / nIter;

        // Verify integrity
        bool ok = (pDst[0] == pSrc[0]) &&
                  (pDst[words / 2 & ~1023ULL] == pSrc[words / 2 & ~1023ULL]) &&
                  (pDst[words - 1] == 0xDEADBEEFu);
        allIntegrityOK = allIntegrityOK && ok;

        std::printf("  %3zu MiB H2D: %6.3f GB/s (%.2f ms/copy, %d copies)\n",
                    bytes / (1024 * 1024), h2dGBs, h2dAvgMs, nIter);
        std::printf("  %3zu MiB D2H: %6.3f GB/s (%.2f ms/copy, %d copies) [integrity=%s]\n",
                    bytes / (1024 * 1024), d2hGBs, d2hAvgMs, nIter, ok ? "PASS" : "FAIL");

        if (s == 0) {
            res.h2d64MB_GBs = h2dGBs;
            res.d2h64MB_GBs = d2hGBs;
            res.h2d64MB_ms = h2dAvgMs;
            res.d2h64MB_ms = d2hAvgMs;
        } else {
            res.h2d256MB_GBs = h2dGBs;
            res.d2h256MB_GBs = d2hGBs;
            res.h2d256MB_ms = h2dAvgMs;
            res.d2h256MB_ms = d2hAvgMs;
        }
    }

    res.pcieIntegrityOK = allIntegrityOK;
    return allIntegrityOK;
}

// ---------------------------------------------------------------------------
// (b) Command Buffer & Draw Call Submission Rate
// ---------------------------------------------------------------------------
static bool run_submit_bench(id<MTLDevice> device, id<MTLCommandQueue> queue,
                             id<MTLLibrary> lib, BenchResults& res) {
    std::printf("\n=== (b) Command Buffer & Draw Call Submission Rate ===\n");

    NSError* err = nil;
    id<MTLFunction> vs = [lib newFunctionWithName:@"tiny_vs"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"tiny_fs"];
    MTLRenderPipelineDescriptor* pDesc = [[MTLRenderPipelineDescriptor alloc] init];
    pDesc.vertexFunction = vs;
    pDesc.fragmentFunction = fs;
    pDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pDesc error:&err];
    if (!pso) {
        std::fprintf(stderr, "Failed to create tiny PSO: %s\n", err.localizedDescription.UTF8String);
        return false;
    }

    MTLTextureDescriptor* tDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:256
                                                                                    height:256
                                                                                 mipmapped:NO];
    tDesc.storageMode = MTLStorageModePrivate;
    tDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> rt = [device newTextureWithDescriptor:tDesc];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.05, 0.08, 1.0);

    // Warmup
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        TinyUniformsCPU u{{0.0f, 0.0f, 1.0f, 0.0f}, {1.0f, 0.5f, 0.2f, 1.0f}};
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // 1) 5,000 draw calls inside 1 command buffer (averaged over 5 runs)
    const uint32_t kDraws = 5000;
    const int kRuns = 5;
    double sumEncodeSec = 0.0;
    double sumTotalSec = 0.0;
    for (int r = 0; r < kRuns; ++r) {
        @autoreleasepool {
            double t0 = now_sec();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pso];
            for (uint32_t i = 0; i < kDraws; ++i) {
                float gx = -0.9f + 1.8f * (float)(i % 100) / 99.0f;
                float gy = -0.9f + 1.8f * (float)(i / 100) / 49.0f;
                TinyUniformsCPU u{{gx, gy, 1.0f, 0.0f}, {0.2f + 0.0001f * i, 0.6f, 0.9f, 1.0f}};
                [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [enc endEncoding];
            [cb commit];
            double tEnc = now_sec();
            [cb waitUntilCompleted];
            double tEnd = now_sec();
            if (!check_cb(cb, "5000_draws")) return false;
            sumEncodeSec += (tEnc - t0);
            sumTotalSec += (tEnd - t0);
        }
    }
    double avgEncodeSec = sumEncodeSec / kRuns;
    double avgTotalSec = sumTotalSec / kRuns;
    res.drawCallCount = kDraws;
    res.singleCbDrawEncodeUs = (avgEncodeSec * 1e6) / kDraws;
    res.singleCbDrawsPerSec = kDraws / avgEncodeSec;
    res.singleCbTotalMs = avgTotalSec * 1000.0;

    std::printf("  5,000 draws in 1 CB: CPU encode %.2f us/draw (%.0f draws/s), total %.2f ms\n",
                res.singleCbDrawEncodeUs, res.singleCbDrawsPerSec, res.singleCbTotalMs);

    // 2) 5,000 separate command buffer encodes + commits (pipelined)
    const uint32_t kSubmits = 5000;
    MTLRenderPassDescriptor* rpLoad = [MTLRenderPassDescriptor renderPassDescriptor];
    rpLoad.colorAttachments[0].texture = rt;
    rpLoad.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpLoad.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLCommandBuffer> lastCb = nil;
    double tSub0 = now_sec();
    for (uint32_t i = 0; i < kSubmits; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpLoad];
            [enc setRenderPipelineState:pso];
            TinyUniformsCPU u{{0.0f, 0.0f, 1.0f, 0.0f}, {0.3f, 0.7f, 0.4f, 1.0f}};
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cb commit];
            if (i == kSubmits - 1) lastCb = cb;
        }
    }
    double tSubEncode = now_sec();
    [lastCb waitUntilCompleted];
    double tSubEnd = now_sec();
    if (!check_cb(lastCb, "5000_submits")) return false;

    double subEncodeSec = tSubEncode - tSub0;
    double subTotalSec = tSubEnd - tSub0;
    res.cbSubmitCount = kSubmits;
    res.cbEncodeCommitUs = (subEncodeSec * 1e6) / kSubmits;
    res.cbSubmitsPerSec = kSubmits / subTotalSec;
    res.cbSubmitTotalMs = subTotalSec * 1000.0;

    std::printf("  5,000 CB submits:    CPU encode+commit %.2f us/CB, sustained %.0f submits/s (total %.2f ms)\n",
                res.cbEncodeCommitUs, res.cbSubmitsPerSec, res.cbSubmitTotalMs);

    // 3) Synchronous single-CB roundtrip latency (200 iterations)
    const int kSyncIters = 200;
    double tSync0 = now_sec();
    for (int i = 0; i < kSyncIters; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpLoad];
            [enc setRenderPipelineState:pso];
            TinyUniformsCPU u{{0.0f, 0.0f, 1.0f, 0.0f}, {0.8f, 0.2f, 0.5f, 1.0f}};
            [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "sync_roundtrip")) return false;
        }
    }
    double tSync1 = now_sec();
    res.syncRoundtripLatencyUs = ((tSync1 - tSync0) * 1e6) / kSyncIters;
    std::printf("  Sync CB roundtrip:   %.2f us avg (%d iterations, CPU->TB3->eGPU->CPU)\n",
                res.syncRoundtripLatencyUs, kSyncIters);

    return true;
}

// ---------------------------------------------------------------------------
// (c) 1600x900 8x MSAA Offscreen PBR 3D Rasterization + Depth + MSAA Resolve
// ---------------------------------------------------------------------------
static bool run_pbr_msaa_bench(id<MTLDevice> device, id<MTLCommandQueue> queue,
                               id<MTLLibrary> lib, BenchResults& res) {
    std::printf("\n=== (c) 1600x900 8x MSAA Offscreen 3D PBR Rasterization + Resolve ===\n");
    const uint32_t W = 1600, H = 900, SAMPLES = 8;
    if (![device supportsTextureSampleCount:SAMPLES]) {
        std::fprintf(stderr, "Device does not support 8x MSAA!\n");
        return false;
    }

    // Build 4 overlapping 128x128 undulating terrain/arch layers -> 131,072 triangles
    const uint32_t kLayers = 4;
    const uint32_t kGrid = 128;
    const uint32_t kVertsPerLayer = (kGrid + 1) * (kGrid + 1);
    const uint32_t kIndicesPerLayer = kGrid * kGrid * 6;
    std::vector<PbrVertexCPU> verts;
    std::vector<uint32_t> indices;
    verts.reserve(kLayers * kVertsPerLayer);
    indices.reserve(kLayers * kIndicesPerLayer);

    for (uint32_t layer = 0; layer < kLayers; ++layer) {
        // Draw back-to-front so depth updates & fragment shading exercise realistic overdraw
        float zBase = -4.6f + 0.75f * static_cast<float>(layer);
        float yShift = -0.35f + 0.18f * static_cast<float>(layer);
        float spanX = 5.2f + 0.4f * static_cast<float>(layer);
        float spanY = 3.0f + 0.25f * static_cast<float>(layer);
        uint32_t baseVert = static_cast<uint32_t>(verts.size());

        for (uint32_t gy = 0; gy <= kGrid; ++gy) {
            float v = static_cast<float>(gy) / kGrid;
            for (uint32_t gx = 0; gx <= kGrid; ++gx) {
                float u = static_cast<float>(gx) / kGrid;
                float x = (u - 0.5f) * spanX;
                float y = (v - 0.5f) * spanY + yShift;
                float z = zBase + 0.28f * std::sin(x * 1.9f + layer * 1.3f) * std::cos(y * 2.1f - layer * 0.7f);

                float dzdx = 0.28f * 1.9f * std::cos(x * 1.9f + layer * 1.3f) * std::cos(y * 2.1f - layer * 0.7f);
                float dzdy = -0.28f * 2.1f * std::sin(x * 1.9f + layer * 1.3f) * std::sin(y * 2.1f - layer * 0.7f);
                float nx = -dzdx, ny = -dzdy, nz = 1.0f;
                float nl = std::sqrt(nx*nx + ny*ny + nz*nz);

                PbrVertexCPU vert{};
                vert.pos[0] = x; vert.pos[1] = y; vert.pos[2] = z;
                vert.norm[0] = nx / nl; vert.norm[1] = ny / nl; vert.norm[2] = nz / nl;
                vert.uv[0] = u; vert.uv[1] = v;
                verts.push_back(vert);
            }
        }

        for (uint32_t gy = 0; gy < kGrid; ++gy) {
            for (uint32_t gx = 0; gx < kGrid; ++gx) {
                uint32_t i0 = baseVert + gy * (kGrid + 1) + gx;
                uint32_t i1 = i0 + 1;
                uint32_t i2 = i0 + (kGrid + 1);
                uint32_t i3 = i2 + 1;
                indices.push_back(i0); indices.push_back(i1); indices.push_back(i2);
                indices.push_back(i1); indices.push_back(i3); indices.push_back(i2);
            }
        }
    }
    res.pbrTriangles = static_cast<uint32_t>(indices.size() / 3);

    // Upload VB & IB to VRAM (MTLStorageModePrivate)
    size_t vbBytes = verts.size() * sizeof(PbrVertexCPU);
    size_t ibBytes = indices.size() * sizeof(uint32_t);
    id<MTLBuffer> vbStaging = [device newBufferWithBytes:verts.data() length:vbBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> ibStaging = [device newBufferWithBytes:indices.data() length:ibBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> vbPrivate = [device newBufferWithLength:vbBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ibPrivate = [device newBufferWithLength:ibBytes options:MTLResourceStorageModePrivate];

    // Procedural 1024x1024 RGBA8 detail texture in VRAM with mipmaps
    const uint32_t texDim = 1024;
    std::vector<uint8_t> texData(texDim * texDim * 4);
    for (uint32_t y = 0; y < texDim; ++y) {
        for (uint32_t x = 0; x < texDim; ++x) {
            float fx = static_cast<float>(x) / texDim;
            float fy = static_cast<float>(y) / texDim;
            float pat = 0.5f + 0.25f * std::sin(fx * 37.699f) * std::cos(fy * 37.699f)
                             + 0.25f * std::sin((fx + fy) * 62.8318f);
            uint32_t idx = (y * texDim + x) * 4;
            texData[idx + 0] = static_cast<uint8_t>(std::clamp((0.35f + 0.55f * pat) * 255.0f, 0.0f, 255.0f));
            texData[idx + 1] = static_cast<uint8_t>(std::clamp((0.40f + 0.45f * (1.0f - pat)) * 255.0f, 0.0f, 255.0f));
            texData[idx + 2] = static_cast<uint8_t>(std::clamp((0.30f + 0.60f * std::fabs(std::sin(fx * 25.13f))) * 255.0f, 0.0f, 255.0f));
            texData[idx + 3] = static_cast<uint8_t>(std::clamp((0.20f + 0.70f * pat) * 255.0f, 0.0f, 255.0f));
        }
    }

    id<MTLBuffer> texStaging = [device newBufferWithBytes:texData.data() length:texData.size() options:MTLResourceStorageModeShared];
    MTLTextureDescriptor* detailDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                          width:texDim
                                                                                         height:texDim
                                                                                      mipmapped:YES];
    detailDesc.storageMode = MTLStorageModePrivate;
    detailDesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> detailTex = [device newTextureWithDescriptor:detailDesc];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:vbStaging sourceOffset:0 toBuffer:vbPrivate destinationOffset:0 size:vbBytes];
        [blit copyFromBuffer:ibStaging sourceOffset:0 toBuffer:ibPrivate destinationOffset:0 size:ibBytes];
        [blit copyFromBuffer:texStaging
                sourceOffset:0
           sourceBytesPerRow:texDim * 4
         sourceBytesPerImage:texDim * texDim * 4
                  sourceSize:MTLSizeMake(texDim, texDim, 1)
                   toTexture:detailTex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit generateMipmapsForTexture:detailTex];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!check_cb(cb, "pbr_upload")) return false;
    }

    MTLSamplerDescriptor* sDesc = [[MTLSamplerDescriptor alloc] init];
    sDesc.minFilter = MTLSamplerMinMagFilterLinear;
    sDesc.magFilter = MTLSamplerMinMagFilterLinear;
    sDesc.mipFilter = MTLSamplerMipFilterLinear;
    sDesc.sAddressMode = MTLSamplerAddressModeRepeat;
    sDesc.tAddressMode = MTLSamplerAddressModeRepeat;
    sDesc.maxAnisotropy = 8;
    id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sDesc];

    // Render targets (all VRAM-resident MTLStorageModePrivate)
    MTLTextureDescriptor* msaaColorDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                             width:W
                                                                                            height:H
                                                                                         mipmapped:NO];
    msaaColorDesc.textureType = MTLTextureType2DMultisample;
    msaaColorDesc.sampleCount = SAMPLES;
    msaaColorDesc.storageMode = MTLStorageModePrivate;
    msaaColorDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> msaaColor = [device newTextureWithDescriptor:msaaColorDesc];

    MTLTextureDescriptor* resolveDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:W
                                                                                          height:H
                                                                                       mipmapped:NO];
    resolveDesc.storageMode = MTLStorageModePrivate;
    resolveDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> resolveColor = [device newTextureWithDescriptor:resolveDesc];

    MTLTextureDescriptor* msaaDepthDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                             width:W
                                                                                            height:H
                                                                                         mipmapped:NO];
    msaaDepthDesc.textureType = MTLTextureType2DMultisample;
    msaaDepthDesc.sampleCount = SAMPLES;
    msaaDepthDesc.storageMode = MTLStorageModePrivate;
    msaaDepthDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> msaaDepth = [device newTextureWithDescriptor:msaaDepthDesc];

    // Pipeline + depth stencil state
    NSError* err = nil;
    MTLRenderPipelineDescriptor* pDesc = [[MTLRenderPipelineDescriptor alloc] init];
    pDesc.vertexFunction = [lib newFunctionWithName:@"pbr_vs"];
    pDesc.fragmentFunction = [lib newFunctionWithName:@"pbr_fs"];
    pDesc.rasterSampleCount = SAMPLES;
    pDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pDesc error:&err];
    if (!pso) {
        std::fprintf(stderr, "Failed to create PBR MSAA PSO: %s\n", err.localizedDescription.UTF8String);
        return false;
    }

    MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
    dsDesc.depthCompareFunction = MTLCompareFunctionLess;
    dsDesc.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [device newDepthStencilStateWithDescriptor:dsDesc];

    // Triple-buffered uniforms
    const int kInFlight = 3;
    id<MTLBuffer> uBufs[kInFlight];
    for (int i = 0; i < kInFlight; ++i) {
        uBufs[i] = [device newBufferWithLength:sizeof(PbrUniformsCPU) options:MTLResourceStorageModeShared];
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = msaaColor;
    rp.colorAttachments[0].resolveTexture = resolveColor;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.08, 0.11, 0.16, 1.0);
    rp.depthAttachment.texture = msaaDepth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    const float eye[3] = { 0.0f, 0.15f, 0.8f };
    const float ctr[3] = { 0.0f, 0.0f, -3.5f };
    const float up[3]  = { 0.0f, 1.0f, 0.0f };
    Mat4 proj = mat4_perspective(55.0f * 3.14159265f / 180.0f, (float)W / (float)H, 0.1f, 50.0f);
    Mat4 view = mat4_lookat(eye, ctr, up);
    Mat4 vp = mat4_mul(proj, view);

    dispatch_semaphore_t sem = dispatch_semaphore_create(kInFlight);
    const int kWarmup = 25;
    const int kFrames = 250;

    std::vector<double> gpuMs(kFrames, 0.0);
    std::vector<double> frameSubmitTs(kFrames + 1, 0.0);

    auto encodeFrame = [&](int frameIdx, bool recordTiming, int slotIdx) -> id<MTLCommandBuffer> {
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        int ring = frameIdx % kInFlight;

        float t = static_cast<float>(frameIdx) * 0.03f;
        Mat4 model = mat4_rot_y(0.12f * std::sin(t * 0.5f));
        PbrUniformsCPU* u = static_cast<PbrUniformsCPU*>(uBufs[ring].contents);
        u->mvp = mat4_mul(vp, model);
        u->model = model;
        u->camPos[0] = eye[0]; u->camPos[1] = eye[1]; u->camPos[2] = eye[2]; u->camPos[3] = 1.0f;
        u->lightDir0[0] = 0.5f; u->lightDir0[1] = 0.8f; u->lightDir0[2] = 0.35f; u->lightDir0[3] = 0.0f;
        u->lightCol0[0] = 2.6f; u->lightCol0[1] = 2.4f; u->lightCol0[2] = 2.1f; u->lightCol0[3] = 1.0f;
        u->lightPos1[0] = 2.2f * std::cos(t); u->lightPos1[1] = 1.1f; u->lightPos1[2] = -2.2f + 0.8f * std::sin(t); u->lightPos1[3] = 1.0f;
        u->lightCol1[0] = 3.2f; u->lightCol1[1] = 1.4f; u->lightCol1[2] = 0.6f; u->lightCol1[3] = 1.0f;
        u->lightPos2[0] = -2.0f * std::sin(t * 0.8f); u->lightPos2[1] = -0.8f; u->lightPos2[2] = -2.8f; u->lightPos2[3] = 1.0f;
        u->lightCol2[0] = 0.7f; u->lightCol2[1] = 1.6f; u->lightCol2[2] = 3.4f; u->lightCol2[3] = 1.0f;
        u->params[0] = t; u->params[1] = 0.35f; u->params[2] = 0.32f; u->params[3] = 0.12f;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:dss];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBuffer:vbPrivate offset:0 atIndex:0];
        [enc setVertexBuffer:uBufs[ring] offset:0 atIndex:1];
        [enc setFragmentBuffer:uBufs[ring] offset:0 atIndex:1];
        [enc setFragmentTexture:detailTex atIndex:0];
        [enc setFragmentSamplerState:sampler atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:indices.size()
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ibPrivate
                 indexBufferOffset:0];
        [enc endEncoding];

        __block double* gpuSlot = recordTiming ? &gpuMs[slotIdx] : nullptr;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if (gpuSlot && completed.GPUEndTime > completed.GPUStartTime) {
                *gpuSlot = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
            }
            dispatch_semaphore_signal(sem);
        }];
        [cb commit];
        return cb;
    };

    // Warmup
    id<MTLCommandBuffer> lastWarmup = nil;
    for (int f = 0; f < kWarmup; ++f) {
        @autoreleasepool {
            lastWarmup = encodeFrame(f, false, 0);
        }
    }
    [lastWarmup waitUntilCompleted];
    if (!check_cb(lastWarmup, "pbr_warmup")) return false;

    // Timed loop
    double tStart = now_sec();
    id<MTLCommandBuffer> lastTimed = nil;
    for (int f = 0; f < kFrames; ++f) {
        @autoreleasepool {
            frameSubmitTs[f] = now_sec();
            lastTimed = encodeFrame(kWarmup + f, true, f);
        }
    }
    [lastTimed waitUntilCompleted];
    double tEnd = now_sec();
    frameSubmitTs[kFrames] = tEnd;
    if (!check_cb(lastTimed, "pbr_timed")) return false;

    // Drain semaphore
    for (int i = 0; i < kInFlight; ++i) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    for (int i = 0; i < kInFlight; ++i) dispatch_semaphore_signal(sem);

    double totalSec = tEnd - tStart;
    res.pbrFps = kFrames / totalSec;
    res.pbrAvgMs = (totalSec * 1000.0) / kFrames;

    std::vector<double> validGpu;
    validGpu.reserve(kFrames);
    for (double g : gpuMs) if (g > 0.0) validGpu.push_back(g);
    if (!validGpu.empty()) {
        std::sort(validGpu.begin(), validGpu.end());
        res.pbrGpuAvgMs = std::accumulate(validGpu.begin(), validGpu.end(), 0.0) / validGpu.size();
        res.pbrMinMs = validGpu.front();
        res.pbrMaxMs = validGpu.back();
        res.pbrP99Ms = validGpu[std::min(validGpu.size() - 1, (size_t)(validGpu.size() * 0.99))];
    } else {
        std::vector<double> wallDeltas;
        for (int f = 0; f < kFrames; ++f) wallDeltas.push_back((frameSubmitTs[f + 1] - frameSubmitTs[f]) * 1000.0);
        std::sort(wallDeltas.begin(), wallDeltas.end());
        res.pbrMinMs = wallDeltas.front();
        res.pbrMaxMs = wallDeltas.back();
        res.pbrP99Ms = wallDeltas[std::min(wallDeltas.size() - 1, (size_t)(wallDeltas.size() * 0.99))];
    }

    // Single verification readback AFTER timing completes (zero per-frame readback!)
    const uint32_t patchW = 64, patchH = 64;
    id<MTLBuffer> readback = [device newBufferWithLength:patchW * patchH * 4 options:MTLResourceStorageModeShared];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:resolveColor
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(W / 2 - patchW / 2, H / 2 - patchH / 2, 0)
                   sourceSize:MTLSizeMake(patchW, patchH, 1)
                     toBuffer:readback
            destinationOffset:0
       destinationBytesPerRow:patchW * 4
     destinationBytesPerImage:patchW * patchH * 4];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    const uint8_t* px = static_cast<const uint8_t*>(readback.contents);
    uint64_t sum = 0;
    for (uint32_t i = 0; i < patchW * patchH * 4; ++i) sum += px[i];
    res.pbrPixelChecksum = sum;

    std::printf("  1600x900 8x MSAA PBR (%u tris/frame, %d frames):\n", res.pbrTriangles, kFrames);
    std::printf("    Wall FPS: %.2f FPS (avg %.3f ms/frame)\n", res.pbrFps, res.pbrAvgMs);
    std::printf("    GPU time: avg %.3f ms, min %.3f ms, p99 %.3f ms, max %.3f ms\n",
                res.pbrGpuAvgMs, res.pbrMinMs, res.pbrP99Ms, res.pbrMaxMs);
    std::printf("    Resolve checksum (64x64 center patch): %llu (%s)\n",
                (unsigned long long)res.pbrPixelChecksum,
                res.pbrPixelChecksum > 0 ? "NON-ZERO OK" : "ZERO FAIL");

    return res.pbrPixelChecksum > 0;
}

// ---------------------------------------------------------------------------
// (d) 2,000,000-Triangle Geometry Rasterization Throughput (1600x900)
// ---------------------------------------------------------------------------
static bool run_geo_bench(id<MTLDevice> device, id<MTLCommandQueue> queue,
                          id<MTLLibrary> lib, BenchResults& res) {
    std::printf("\n=== (d) High-Triangle-Count Geometry Raster Throughput (2M tris/frame) ===\n");
    const uint32_t W = 1600, H = 900;
    const uint32_t kGrid = 1000; // 1000x1000 quads = 2,000,000 triangles
    const uint32_t kVerts = (kGrid + 1) * (kGrid + 1);
    const uint32_t kIndices = kGrid * kGrid * 6;

    std::vector<GeoVertexCPU> verts(kVerts);
    std::vector<uint32_t> indices(kIndices);

    for (uint32_t y = 0; y <= kGrid; ++y) {
        float fy = static_cast<float>(y) / kGrid;
        for (uint32_t x = 0; x <= kGrid; ++x) {
            float fx = static_cast<float>(x) / kGrid;
            uint32_t idx = y * (kGrid + 1) + x;
            float px = (fx - 0.5f) * 3.2f;
            float py = (fy - 0.5f) * 1.8f;
            float pz = -2.5f + 0.12f * std::sin(fx * 25.0f) * std::cos(fy * 25.0f);
            verts[idx].pos[0] = px;
            verts[idx].pos[1] = py;
            verts[idx].pos[2] = pz;
            verts[idx].norm[0] = 0.0f;
            verts[idx].norm[1] = 0.15f;
            verts[idx].norm[2] = 0.9887f;
        }
    }

    size_t ptr = 0;
    for (uint32_t y = 0; y < kGrid; ++y) {
        for (uint32_t x = 0; x < kGrid; ++x) {
            uint32_t i0 = y * (kGrid + 1) + x;
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + (kGrid + 1);
            uint32_t i3 = i2 + 1;
            indices[ptr++] = i0; indices[ptr++] = i1; indices[ptr++] = i2;
            indices[ptr++] = i1; indices[ptr++] = i3; indices[ptr++] = i2;
        }
    }

    size_t vbBytes = verts.size() * sizeof(GeoVertexCPU);
    size_t ibBytes = indices.size() * sizeof(uint32_t);
    id<MTLBuffer> vbStage = [device newBufferWithBytes:verts.data() length:vbBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> ibStage = [device newBufferWithBytes:indices.data() length:ibBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> vbPriv = [device newBufferWithLength:vbBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ibPriv = [device newBufferWithLength:ibBytes options:MTLResourceStorageModePrivate];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:vbStage sourceOffset:0 toBuffer:vbPriv destinationOffset:0 size:vbBytes];
        [blit copyFromBuffer:ibStage sourceOffset:0 toBuffer:ibPriv destinationOffset:0 size:ibBytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!check_cb(cb, "geo_upload")) return false;
    }

    MTLTextureDescriptor* cDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:W height:H mipmapped:NO];
    cDesc.storageMode = MTLStorageModePrivate;
    cDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> colorTex = [device newTextureWithDescriptor:cDesc];

    MTLTextureDescriptor* dDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                     width:W height:H mipmapped:NO];
    dDesc.storageMode = MTLStorageModePrivate;
    dDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> depthTex = [device newTextureWithDescriptor:dDesc];

    NSError* err = nil;
    MTLRenderPipelineDescriptor* pDesc = [[MTLRenderPipelineDescriptor alloc] init];
    pDesc.vertexFunction = [lib newFunctionWithName:@"geo_vs"];
    pDesc.fragmentFunction = [lib newFunctionWithName:@"geo_fs"];
    pDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pDesc error:&err];
    if (!pso) {
        std::fprintf(stderr, "Failed to create geo PSO: %s\n", err.localizedDescription.UTF8String);
        return false;
    }

    MTLDepthStencilDescriptor* dsDesc = [[MTLDepthStencilDescriptor alloc] init];
    dsDesc.depthCompareFunction = MTLCompareFunctionLess;
    dsDesc.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [device newDepthStencilStateWithDescriptor:dsDesc];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = colorTex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.02, 0.02, 0.04, 1.0);
    rp.depthAttachment.texture = depthTex;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;

    const float eye[3] = { 0.0f, 0.0f, 0.2f };
    const float ctr[3] = { 0.0f, 0.0f, -2.5f };
    const float up[3]  = { 0.0f, 1.0f, 0.0f };
    Mat4 mvp = mat4_mul(mat4_perspective(50.0f * 3.14159265f / 180.0f, (float)W / (float)H, 0.1f, 20.0f),
                        mat4_lookat(eye, ctr, up));

    GeoUniformsCPU uHost{};
    uHost.mvp = mvp;
    uHost.lightDir[0] = 0.3f; uHost.lightDir[1] = 0.6f; uHost.lightDir[2] = 0.74f; uHost.lightDir[3] = 0.0f;
    id<MTLBuffer> uBuf = [device newBufferWithBytes:&uHost length:sizeof(uHost) options:MTLResourceStorageModeShared];

    const int kInFlight = 3;
    dispatch_semaphore_t sem = dispatch_semaphore_create(kInFlight);
    const int kWarmup = 15;
    const int kFrames = 150;
    std::vector<double> gpuMs(kFrames, 0.0);

    auto submitGeo = [&](bool record, int idx) -> id<MTLCommandBuffer> {
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:dss];
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBuffer:vbPriv offset:0 atIndex:0];
        [enc setVertexBuffer:uBuf offset:0 atIndex:1];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:kIndices
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:ibPriv
                 indexBufferOffset:0];
        [enc endEncoding];
        __block double* slot = record ? &gpuMs[idx] : nullptr;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if (slot && completed.GPUEndTime > completed.GPUStartTime) {
                *slot = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
            }
            dispatch_semaphore_signal(sem);
        }];
        [cb commit];
        return cb;
    };

    id<MTLCommandBuffer> lastW = nil;
    for (int f = 0; f < kWarmup; ++f) {
        @autoreleasepool { lastW = submitGeo(false, 0); }
    }
    [lastW waitUntilCompleted];

    double t0 = now_sec();
    id<MTLCommandBuffer> lastT = nil;
    for (int f = 0; f < kFrames; ++f) {
        @autoreleasepool { lastT = submitGeo(true, f); }
    }
    [lastT waitUntilCompleted];
    double t1 = now_sec();
    if (!check_cb(lastT, "geo_timed")) return false;

    for (int i = 0; i < kInFlight; ++i) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    for (int i = 0; i < kInFlight; ++i) dispatch_semaphore_signal(sem);

    double totalSec = t1 - t0;
    res.geoTriangles = kIndices / 3;
    res.geoFps = kFrames / totalSec;
    res.geoAvgMs = (totalSec * 1000.0) / kFrames;
    res.geoMtrisPerSec = (static_cast<double>(res.geoTriangles) * res.geoFps) / 1e6;

    double gSum = 0.0;
    int gCnt = 0;
    for (double g : gpuMs) if (g > 0.0) { gSum += g; gCnt++; }
    if (gCnt > 0) res.geoGpuAvgMs = gSum / gCnt;

    // Verify center patch non-zero
    const uint32_t patch = 32;
    id<MTLBuffer> rb = [device newBufferWithLength:patch * patch * 4 options:MTLResourceStorageModeShared];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromTexture:colorTex sourceSlice:0 sourceLevel:0
                 sourceOrigin:MTLOriginMake(W / 2 - patch / 2, H / 2 - patch / 2, 0)
                   sourceSize:MTLSizeMake(patch, patch, 1)
                     toBuffer:rb destinationOffset:0
       destinationBytesPerRow:patch * 4 destinationBytesPerImage:patch * patch * 4];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    const uint8_t* px = static_cast<const uint8_t*>(rb.contents);
    uint64_t sum = 0;
    for (uint32_t i = 0; i < patch * patch * 4; ++i) sum += px[i];
    res.geoPixelChecksum = sum;

    std::printf("  2,000,000 tris/frame (1600x900 D32F+BGRA8, %d frames):\n", kFrames);
    std::printf("    FPS: %.2f FPS (%.3f ms/frame, GPU %.3f ms), Throughput: %.2f Mtris/s [checksum=%llu]\n",
                res.geoFps, res.geoAvgMs, res.geoGpuAvgMs, res.geoMtrisPerSec,
                (unsigned long long)res.geoPixelChecksum);
    return res.geoPixelChecksum > 0;
}

// ---------------------------------------------------------------------------
// (e) VRAM Bandwidth & FP32 Compute Throughput
// ---------------------------------------------------------------------------
static bool run_compute_bench(id<MTLDevice> device, id<MTLCommandQueue> queue,
                              id<MTLLibrary> lib, BenchResults& res) {
    std::printf("\n=== (e) VRAM Bandwidth & FP32 Compute Throughput ===\n");
    NSError* err = nil;
    id<MTLComputePipelineState> initPso = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vram_init"] error:&err];
    id<MTLComputePipelineState> copyPso = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vram_copy_vec4"] error:&err];
    id<MTLComputePipelineState> fmaPso  = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fp32_fma_bench"] error:&err];
    if (!initPso || !copyPso || !fmaPso) {
        std::fprintf(stderr, "Failed to create compute pipelines: %s\n", err.localizedDescription.UTF8String);
        return false;
    }

    auto measureCopyBW = [&](size_t bufBytes, int dispatches, double& outWallGBs, double& outGpuGBs) -> bool {
        uint32_t vec4Count = static_cast<uint32_t>(bufBytes / 16);
        id<MTLBuffer> src = [device newBufferWithLength:bufBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> dst = [device newBufferWithLength:bufBytes options:MTLResourceStorageModePrivate];
        if (!src || !dst) return false;

        // Init src
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:initPso];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBytes:&vec4Count length:sizeof(vec4Count) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(vec4Count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "vram_init")) return false;
        }

        const uint32_t threads = std::min<uint32_t>(vec4Count / 4, 4u * 1024u * 1024u);

        // Warmup
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:copyPso];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&vec4Count length:sizeof(vec4Count) atIndex:2];
            for (int w = 0; w < 4; ++w) {
                [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Timed batch
        double t0 = now_sec();
        double gpuSec = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:copyPso];
            [enc setBytes:&vec4Count length:sizeof(vec4Count) atIndex:2];
            for (int i = 0; i < dispatches; ++i) {
                // Ping-pong src/dst so hardware cannot elide writes
                [enc setBuffer:(i & 1) ? dst : src offset:0 atIndex:0];
                [enc setBuffer:(i & 1) ? src : dst offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "vram_copy")) return false;
            if (cb.GPUEndTime > cb.GPUStartTime) gpuSec = cb.GPUEndTime - cb.GPUStartTime;
        }
        double wallSec = now_sec() - t0;
        double totalBytes = static_cast<double>(bufBytes) * 2.0 * dispatches; // R + W
        outWallGBs = totalBytes / (wallSec * 1e9);
        outGpuGBs = (gpuSec > 0.0) ? (totalBytes / (gpuSec * 1e9)) : outWallGBs;
        return true;
    };

    // 1) True GDDR6 VRAM bandwidth: 256 MiB src + 256 MiB dst (512 MiB working set >> 32 MiB Infinity Cache)
    if (!measureCopyBW(256ULL * 1024 * 1024, 30, res.vram256MB_GBs, res.vram256MB_gpuGBs)) return false;
    std::printf("  VRAM GDDR6 Copy (256 MiB R + 256 MiB W): %.2f GB/s wall (%.2f GB/s GPU)\n",
                res.vram256MB_GBs, res.vram256MB_gpuGBs);

    // 2) Infinity Cache L3 probe: 8 MiB src + 8 MiB dst (16 MiB working set < 32 MiB Infinity Cache)
    double icGpu = 0.0;
    if (!measureCopyBW(8ULL * 1024 * 1024, 200, res.infinityCache8MB_GBs, icGpu)) return false;
    std::printf("  Infinity Cache Probe (8 MiB R + 8 MiB W): %.2f GB/s wall (%.2f GB/s GPU)\n",
                res.infinityCache8MB_GBs, icGpu);

    // 3) FP32 FMA Compute Throughput
    const uint32_t kThreads = 262144; // 1024 threadgroups x 256 threads
    const uint32_t kIters = 4096;
    const uint32_t kDispatches = 24;
    // FLOPs/thread = kIters * 8 vec4 * 4 lanes * 2 (mul+add) = 262,144 FLOPs/thread
    const double flopsPerDispatch = static_cast<double>(kThreads) * static_cast<double>(kIters) * 8.0 * 4.0 * 2.0;

    id<MTLBuffer> outBuf = [device newBufferWithLength:kThreads * 16 options:MTLResourceStorageModeShared];
    FmaParamsCPU params{};
    params.mul[0] = 0.99991f; params.mul[1] = 0.99993f; params.mul[2] = 0.99995f; params.mul[3] = 0.99997f;
    params.add[0] = 0.00013f; params.add[1] = 0.00017f; params.add[2] = 0.00019f; params.add[3] = 0.00023f;
    params.iters = kIters;
    id<MTLBuffer> paramBuf = [device newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];

    // Warmup
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:fmaPso];
        [enc setBuffer:outBuf offset:0 atIndex:0];
        [enc setBuffer:paramBuf offset:0 atIndex:1];
        for (int w = 0; w < 3; ++w) {
            [enc dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!check_cb(cb, "fma_warmup")) return false;
    }

    // Timed
    double t0 = now_sec();
    double gpuSec = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:fmaPso];
        [enc setBuffer:outBuf offset:0 atIndex:0];
        [enc setBuffer:paramBuf offset:0 atIndex:1];
        for (uint32_t d = 0; d < kDispatches; ++d) {
            [enc dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!check_cb(cb, "fma_timed")) return false;
        if (cb.GPUEndTime > cb.GPUStartTime) gpuSec = cb.GPUEndTime - cb.GPUStartTime;
    }
    double wallSec = now_sec() - t0;
    double totalFlops = flopsPerDispatch * kDispatches;
    res.fp32Tflops = totalFlops / (wallSec * 1e12);
    res.fp32GpuTflops = (gpuSec > 0.0) ? (totalFlops / (gpuSec * 1e12)) : res.fp32Tflops;

    const float* outF = static_cast<const float*>(outBuf.contents);
    res.fp32CheckValue = static_cast<double>(outF[0]) + static_cast<double>(outF[1234]);

    std::printf("  FP32 FMA Compute (%.1f GFLOPs total): %.3f TFLOPS wall (%.3f TFLOPS GPU) [check=%.4f]\n",
                totalFlops / 1e9, res.fp32Tflops, res.fp32GpuTflops, res.fp32CheckValue);
    return std::isfinite(res.fp32CheckValue) && res.fp32CheckValue != 0.0;
}

static bool write_json_report(const std::string& path, const BenchResults& r) {
    std::ofstream f(path);
    if (!f) return false;
    f << "{\n";
    f << "  \"device\": {\n";
    f << "    \"name\": \"" << json_escape(r.deviceName) << "\",\n";
    f << "    \"registry_id\": " << r.registryID << ",\n";
    f << "    \"recommended_max_working_set_bytes\": " << r.recommendedMaxWorkingSetSize << ",\n";
    f << "    \"has_unified_memory\": " << (r.hasUnifiedMemory ? "true" : "false") << ",\n";
    f << "    \"is_low_power\": " << (r.isLowPower ? "true" : "false") << ",\n";
    f << "    \"is_removable\": " << (r.isRemovable ? "true" : "false") << ",\n";
    f << "    \"is_headless\": " << (r.isHeadless ? "true" : "false") << ",\n";
    f << "    \"supports_8x_msaa\": " << (r.supports8xMSAA ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"pcie_tb3_transfer\": {\n";
    f << "    \"h2d_64mib_gb_s\": " << r.h2d64MB_GBs << ",\n";
    f << "    \"d2h_64mib_gb_s\": " << r.d2h64MB_GBs << ",\n";
    f << "    \"h2d_64mib_ms\": " << r.h2d64MB_ms << ",\n";
    f << "    \"d2h_64mib_ms\": " << r.d2h64MB_ms << ",\n";
    f << "    \"h2d_256mib_gb_s\": " << r.h2d256MB_GBs << ",\n";
    f << "    \"d2h_256mib_gb_s\": " << r.d2h256MB_GBs << ",\n";
    f << "    \"h2d_256mib_ms\": " << r.h2d256MB_ms << ",\n";
    f << "    \"d2h_256mib_ms\": " << r.d2h256MB_ms << ",\n";
    f << "    \"integrity_ok\": " << (r.pcieIntegrityOK ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"submission_rate\": {\n";
    f << "    \"single_cb_draw_count\": " << r.drawCallCount << ",\n";
    f << "    \"single_cb_encode_us_per_draw\": " << r.singleCbDrawEncodeUs << ",\n";
    f << "    \"single_cb_draws_per_sec\": " << r.singleCbDrawsPerSec << ",\n";
    f << "    \"single_cb_total_ms\": " << r.singleCbTotalMs << ",\n";
    f << "    \"cb_submit_count\": " << r.cbSubmitCount << ",\n";
    f << "    \"cb_encode_commit_us\": " << r.cbEncodeCommitUs << ",\n";
    f << "    \"cb_submits_per_sec\": " << r.cbSubmitsPerSec << ",\n";
    f << "    \"cb_submit_total_ms\": " << r.cbSubmitTotalMs << ",\n";
    f << "    \"sync_roundtrip_latency_us\": " << r.syncRoundtripLatencyUs << "\n";
    f << "  },\n";
    f << "  \"msaa8x_pbr_1600x900\": {\n";
    f << "    \"triangles_per_frame\": " << r.pbrTriangles << ",\n";
    f << "    \"fps\": " << r.pbrFps << ",\n";
    f << "    \"avg_frame_ms\": " << r.pbrAvgMs << ",\n";
    f << "    \"gpu_avg_ms\": " << r.pbrGpuAvgMs << ",\n";
    f << "    \"min_ms\": " << r.pbrMinMs << ",\n";
    f << "    \"p99_ms\": " << r.pbrP99Ms << ",\n";
    f << "    \"max_ms\": " << r.pbrMaxMs << ",\n";
    f << "    \"resolve_checksum\": " << r.pbrPixelChecksum << "\n";
    f << "  },\n";
    f << "  \"geometry_2m_tris_1600x900\": {\n";
    f << "    \"triangles_per_frame\": " << r.geoTriangles << ",\n";
    f << "    \"fps\": " << r.geoFps << ",\n";
    f << "    \"avg_frame_ms\": " << r.geoAvgMs << ",\n";
    f << "    \"gpu_avg_ms\": " << r.geoGpuAvgMs << ",\n";
    f << "    \"mtris_per_sec\": " << r.geoMtrisPerSec << ",\n";
    f << "    \"checksum\": " << r.geoPixelChecksum << "\n";
    f << "  },\n";
    f << "  \"vram_and_compute\": {\n";
    f << "    \"vram_256mib_copy_wall_gb_s\": " << r.vram256MB_GBs << ",\n";
    f << "    \"vram_256mib_copy_gpu_gb_s\": " << r.vram256MB_gpuGBs << ",\n";
    f << "    \"infinity_cache_8mib_copy_wall_gb_s\": " << r.infinityCache8MB_GBs << ",\n";
    f << "    \"fp32_fma_wall_tflops\": " << r.fp32Tflops << ",\n";
    f << "    \"fp32_fma_gpu_tflops\": " << r.fp32GpuTflops << ",\n";
    f << "    \"fp32_check_value\": " << r.fp32CheckValue << "\n";
    f << "  }\n";
    f << "}\n";
    return true;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string jsonOutPath;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
                jsonOutPath = argv[++i];
            }
        }

        std::printf("===================================================================\n");
        std::printf(" RDNA4intosh RX 6600 eGPU Native Metal Benchmark Suite\n");
        std::printf("===================================================================\n");

        id<MTLDevice> device = select_rx6600_device();
        if (!device) {
            std::fprintf(stderr, "ERROR: No discrete/AMD Metal device found!\n");
            return 1;
        }

        BenchResults res{};
        res.deviceName = device.name.UTF8String;
        res.registryID = device.registryID;
        res.recommendedMaxWorkingSetSize = device.recommendedMaxWorkingSetSize;
        res.hasUnifiedMemory = device.hasUnifiedMemory;
        res.isLowPower = device.isLowPower;
        res.isRemovable = device.isRemovable;
        res.isHeadless = device.isHeadless;
        res.supports8xMSAA = [device supportsTextureSampleCount:8];

        std::printf("\nSelected Metal Device:\n");
        std::printf("  Name:                         %s\n", res.deviceName.c_str());
        std::printf("  Registry ID:                  0x%016llx (%llu)\n",
                    (unsigned long long)res.registryID, (unsigned long long)res.registryID);
        std::printf("  RecommendedMaxWorkingSetSize: %llu bytes (%.2f GiB)\n",
                    (unsigned long long)res.recommendedMaxWorkingSetSize,
                    (double)res.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));
        std::printf("  hasUnifiedMemory:             %s\n", res.hasUnifiedMemory ? "YES" : "NO");
        std::printf("  isLowPower:                   %s\n", res.isLowPower ? "YES" : "NO");
        std::printf("  isRemovable:                  %s\n", res.isRemovable ? "YES" : "NO");
        std::printf("  isHeadless:                   %s\n", res.isHeadless ? "YES" : "NO");
        std::printf("  supports 8x MSAA:             %s\n", res.supports8xMSAA ? "YES" : "NO");

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        id<MTLLibrary> lib = [device newLibraryWithSource:kMetalShaderSource options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: Shader compilation failed: %s\n",
                         err.localizedDescription.UTF8String);
            return 1;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "ERROR: Failed to create MTLCommandQueue\n");
            return 1;
        }

        if (!run_pcie_bench(device, queue, res)) return 2;
        if (!run_submit_bench(device, queue, lib, res)) return 3;
        if (!run_pbr_msaa_bench(device, queue, lib, res)) return 4;
        if (!run_geo_bench(device, queue, lib, res)) return 5;
        if (!run_compute_bench(device, queue, lib, res)) return 6;

        if (!jsonOutPath.empty()) {
            if (!write_json_report(jsonOutPath, res)) {
                std::fprintf(stderr, "ERROR: Failed to write JSON to %s\n", jsonOutPath.c_str());
                return 7;
            }
            std::printf("\nWrote Metal benchmark JSON to %s\n", jsonOutPath.c_str());
        }

        std::printf("\nAll Metal benchmarks completed successfully on %s.\n", res.deviceName.c_str());
        return 0;
    }
}
