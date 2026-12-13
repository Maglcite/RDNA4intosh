/*
 * Copyright (c) 2026 RDNA4intosh Contributors
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Native macOS OpenGL 4.1 Core offscreen benchmark targeting the live
 * AMD Radeon RX 6600 eGPU (AMDRadeonX6000GLDriver) via CGL offline renderer
 * selection.
 *
 * Measures:
 *   (f1) 1600x900 8x MSAA Offscreen 3D PBR Rasterization + Depth + Blit Resolve
 *        (matching the Metal PBR scene: 131,072 tris, 3 lights, 1024x1024 mip texture)
 *   (f2) OpenGL 4.1 Draw-Call Submission Rate (5,000 small draw calls)
 */

#import <Foundation/Foundation.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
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

static bool contains_ci(const std::string& hay, const std::string& needle) {
    std::string h = hay, n = needle;
    std::transform(h.begin(), h.end(), h.begin(), ::tolower);
    std::transform(n.begin(), n.end(), n.begin(), ::tolower);
    return h.find(n) != std::string::npos;
}

static const char* kPbrVertGLSL = R"GLSL(
#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aUV;

layout(std140) uniform PbrUniforms {
    mat4 uMVP;
    mat4 uModel;
    vec4 uCamPos;
    vec4 uLightDir0;
    vec4 uLightCol0;
    vec4 uLightPos1;
    vec4 uLightCol1;
    vec4 uLightPos2;
    vec4 uLightCol2;
    vec4 uParams;
};

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec2 vUV;

void main() {
    float wave = 0.06 * sin(aPos.x * 2.5 + uParams.x) * cos(aPos.z * 2.5 + uParams.x * 0.7);
    vec3 p = aPos + vec3(0.0, wave, 0.0);
    vec4 wp = uModel * vec4(p, 1.0);
    vWorldPos = wp.xyz;
    vWorldNorm = normalize((uModel * vec4(aNorm, 0.0)).xyz);
    vUV = aUV;
    gl_Position = uMVP * vec4(p, 1.0);
}
)GLSL";

static const char* kPbrFragGLSL = R"GLSL(
#version 410 core
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec2 vUV;

layout(std140) uniform PbrUniforms {
    mat4 uMVP;
    mat4 uModel;
    vec4 uCamPos;
    vec4 uLightDir0;
    vec4 uLightCol0;
    vec4 uLightPos1;
    vec4 uLightCol1;
    vec4 uLightPos2;
    vec4 uLightCol2;
    vec4 uParams;
};

uniform sampler2D uDetailTex;

out vec4 FragColor;

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-5);
}

float geometry_schlick_ggx(float ndotv, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

vec3 fresnel_schlick(float cosTheta, vec3 F0) {
    float t = clamp(1.0 - cosTheta, 0.0, 1.0);
    float t2 = t * t;
    return F0 + (1.0 - F0) * (t2 * t2 * t);
}

vec3 eval_pbr_light(vec3 N, vec3 V, vec3 L, vec3 radiance,
                    vec3 albedo, float metallic, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 1e-4);
    float ndoth = max(dot(N, H), 0.0);
    float hdotv = max(dot(H, V), 0.0);

    float D = distribution_ggx(ndoth, roughness);
    float G = geometry_smith(ndotv, ndotl, roughness);
    vec3 F = fresnel_schlick(hdotv, F0);

    vec3 spec = (D * G * F) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    return (kD * albedo / 3.14159265 + spec) * radiance * ndotl;
}

void main() {
    vec4 texA = texture(uDetailTex, vUV * 4.0);
    vec4 texB = texture(uDetailTex, vUV * 11.0 + vec2(uParams.x * 0.02, -uParams.x * 0.015));

    vec3 nPerturb = vec3((texB.r - 0.5) * 0.35, (texB.g - 0.5) * 0.35, 1.0);
    vec3 N = normalize(vWorldNorm + nPerturb * 0.25);
    vec3 V = normalize(uCamPos.xyz - vWorldPos);

    vec3 albedo = mix(texA.rgb, vec3(0.45, 0.52, 0.62), 0.25);
    float metallic = clamp(uParams.y + (texA.a - 0.5) * 0.3, 0.05, 0.95);
    float roughness = clamp(uParams.z + (texB.b - 0.5) * 0.25, 0.08, 0.92);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 Lo = vec3(0.0);
    Lo += eval_pbr_light(N, V, normalize(uLightDir0.xyz), uLightCol0.rgb,
                         albedo, metallic, roughness, F0);

    vec3 d1 = uLightPos1.xyz - vWorldPos;
    float dist1 = length(d1);
    float atten1 = 1.0 / (1.0 + 0.14 * dist1 + 0.07 * dist1 * dist1);
    Lo += eval_pbr_light(N, V, d1 / max(dist1, 1e-4), uLightCol1.rgb * atten1,
                         albedo, metallic, roughness, F0);

    vec3 d2 = uLightPos2.xyz - vWorldPos;
    float dist2 = length(d2);
    float atten2 = 1.0 / (1.0 + 0.14 * dist2 + 0.07 * dist2 * dist2);
    Lo += eval_pbr_light(N, V, d2 / max(dist2, 1e-4), uLightCol2.rgb * atten2,
                         albedo, metallic, roughness, F0);

    float ao = clamp(0.65 + 0.35 * N.y, 0.2, 1.0);
    vec3 color = albedo * vec3(0.09, 0.11, 0.15) * ao + Lo;

    float camDist = length(uCamPos.xyz - vWorldPos);
    float fog = 1.0 - exp(-camDist * uParams.w);
    color = mix(color, vec3(0.14, 0.19, 0.27), clamp(fog, 0.0, 0.75));

    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    FragColor = vec4(color, 1.0);
}
)GLSL";

static const char* kTinyVertGLSL = R"GLSL(
#version 410 core
layout(location = 0) in vec2 aPos;
uniform vec4 uOffsetScale;
uniform vec4 uColor;
out vec4 vColor;
void main() {
    vec2 p = aPos * uOffsetScale.z + uOffsetScale.xy;
    gl_Position = vec4(p, 0.5, 1.0);
    vColor = uColor;
}
)GLSL";

static const char* kTinyFragGLSL = R"GLSL(
#version 410 core
in vec4 vColor;
out vec4 FragColor;
void main() {
    FragColor = vColor;
}
)GLSL";

// Minimal math (column-major OpenGL clip space Z in [-1, 1])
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
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

static Mat4 mat4_perspective_gl(float fovYRad, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fovYRad * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (zf + zn) / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (2.0f * zf * zn) / (zn - zf);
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

struct PbrVertexGL {
    float pos[3];
    float norm[3];
    float uv[2];
};

struct PbrUniformsGL {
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

static GLuint compile_shader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "GLSL compile error: %s\n", log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static GLuint link_program(const char* vsSrc, const char* fsSrc) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vsSrc);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return 0;
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::fprintf(stderr, "GLSL link error: %s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

struct GlBenchResults {
    std::string glVendor;
    std::string glRenderer;
    std::string glVersion;
    std::string glslVersion;
    GLint cglRendererID = 0;
    GLint vramMB = 0;

    uint32_t pbrTriangles = 0;
    double pbrFps = 0.0;
    double pbrAvgMs = 0.0;
    double pbrMinMs = 0.0;
    double pbrMaxMs = 0.0;
    double pbrP99Ms = 0.0;
    uint64_t pbrPixelChecksum = 0;

    uint32_t drawCallCount = 5000;
    double drawCpuUsPerDraw = 0.0;
    double drawCpuDrawsPerSec = 0.0;
    double drawTotalMs = 0.0;
    double drawSustainedDrawsPerSec = 0.0;
};

static CGLContextObj create_rx6600_gl_context(GlBenchResults& res) {
    CGLRendererInfoObj rendInfo = nullptr;
    GLint nRend = 0;
    CGLError err = CGLQueryRendererInfo(0xFFFFFFFFu, &rendInfo, &nRend);
    if (err != kCGLNoError || nRend <= 0) {
        std::fprintf(stderr, "CGLQueryRendererInfo failed (%d)\n", err);
        return nullptr;
    }

    std::printf("Discovered %d CGL renderer(s):\n", nRend);
    GLint chosenRendID = 0;
    GLint chosenVram = 0;
    GLint fallbackAmdID = 0;
    GLint fallbackAmdVram = 0;

    for (GLint i = 0; i < nRend; ++i) {
        GLint rid = 0, accel = 0, online = 0, vram = 0;
        CGLDescribeRenderer(rendInfo, i, kCGLRPRendererID, &rid);
        CGLDescribeRenderer(rendInfo, i, kCGLRPAccelerated, &accel);
        CGLDescribeRenderer(rendInfo, i, kCGLRPOnline, &online);
        CGLDescribeRenderer(rendInfo, i, kCGLRPVideoMemoryMegabytes, &vram);
        GLint offline = online ? 0 : 1;

        if (!accel) {
            std::printf("  [%d] id=0x%08x (software, skipped)\n", i, rid);
            continue;
        }

        CGLPixelFormatAttribute attrs[] = {
            kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
            kCGLPFAAccelerated,
            kCGLPFAAllowOfflineRenderers,
            kCGLPFARendererID, (CGLPixelFormatAttribute)rid,
            (CGLPixelFormatAttribute)0
        };
        CGLPixelFormatObj pf = nullptr;
        GLint npix = 0;
        CGLContextObj ctx = nullptr;
        std::string rName = "<probe-failed>";
        std::string rVer = "";
        if (CGLChoosePixelFormat(attrs, &pf, &npix) == kCGLNoError && pf && npix > 0) {
            if (CGLCreateContext(pf, nullptr, &ctx) == kCGLNoError && ctx) {
                CGLSetCurrentContext(ctx);
                const char* sR = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
                const char* sV = reinterpret_cast<const char*>(glGetString(GL_VERSION));
                if (sR) rName = sR;
                if (sV) rVer = sV;
                CGLSetCurrentContext(nullptr);
                CGLDestroyContext(ctx);
            }
            CGLDestroyPixelFormat(pf);
        }

        std::printf("  [%d] id=0x%08x vram=%d MiB offline=%d -> %s (%s)\n",
                    i, rid, vram, offline, rName.c_str(), rVer.c_str());

        if (contains_ci(rName, "6600")) {
            chosenRendID = rid;
            chosenVram = vram;
        } else if (contains_ci(rName, "AMD") || contains_ci(rName, "Radeon")) {
            if (fallbackAmdID == 0) {
                fallbackAmdID = rid;
                fallbackAmdVram = vram;
            }
        }
    }
    CGLDestroyRendererInfo(rendInfo);

    if (chosenRendID == 0) {
        chosenRendID = fallbackAmdID;
        chosenVram = fallbackAmdVram;
    }
    if (chosenRendID == 0) {
        std::fprintf(stderr, "ERROR: Could not locate AMD Radeon RX 6600 CGL renderer!\n");
        return nullptr;
    }

    CGLPixelFormatAttribute attrs[] = {
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
        kCGLPFAAccelerated,
        kCGLPFAAllowOfflineRenderers,
        kCGLPFARendererID, (CGLPixelFormatAttribute)chosenRendID,
        (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatObj pf = nullptr;
    GLint npix = 0;
    if (CGLChoosePixelFormat(attrs, &pf, &npix) != kCGLNoError || !pf) {
        std::fprintf(stderr, "ERROR: CGLChoosePixelFormat failed for renderer 0x%08x\n", chosenRendID);
        return nullptr;
    }
    CGLContextObj ctx = nullptr;
    if (CGLCreateContext(pf, nullptr, &ctx) != kCGLNoError || !ctx) {
        CGLDestroyPixelFormat(pf);
        std::fprintf(stderr, "ERROR: CGLCreateContext failed for renderer 0x%08x\n", chosenRendID);
        return nullptr;
    }
    CGLDestroyPixelFormat(pf);
    CGLSetCurrentContext(ctx);

    res.cglRendererID = chosenRendID;
    res.vramMB = chosenVram;
    const char* sVendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* sRenderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* sVersion = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    const char* sGlsl = reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION));
    res.glVendor = sVendor ? sVendor : "";
    res.glRenderer = sRenderer ? sRenderer : "";
    res.glVersion = sVersion ? sVersion : "";
    res.glslVersion = sGlsl ? sGlsl : "";

    return ctx;
}

static bool run_gl_pbr_msaa_bench(GlBenchResults& res) {
    std::printf("\n=== (f1) OpenGL 4.1 Core 1600x900 8x MSAA Offscreen PBR + Blit Resolve ===\n");
    const int W = 1600, H = 900, SAMPLES = 8;

    GLint maxSamples = 0;
    glGetIntegerv(GL_MAX_SAMPLES, &maxSamples);
    if (maxSamples < SAMPLES) {
        std::fprintf(stderr, "GL_MAX_SAMPLES=%d < 8\n", maxSamples);
        return false;
    }

    GLuint prog = link_program(kPbrVertGLSL, kPbrFragGLSL);
    if (!prog) return false;
    GLuint uboBlockIdx = glGetUniformBlockIndex(prog, "PbrUniforms");
    glUniformBlockBinding(prog, uboBlockIdx, 0);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "uDetailTex"), 0);

    // Build identical 4-layer 128x128 mesh (131,072 tris)
    const uint32_t kLayers = 4;
    const uint32_t kGrid = 128;
    std::vector<PbrVertexGL> verts;
    std::vector<uint32_t> indices;
    verts.reserve(kLayers * (kGrid + 1) * (kGrid + 1));
    indices.reserve(kLayers * kGrid * kGrid * 6);

    for (uint32_t layer = 0; layer < kLayers; ++layer) {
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

                PbrVertexGL vert{};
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

    GLuint vao = 0, vbo = 0, ibo = 0, ubo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ibo);
    glGenBuffers(1, &ubo);

    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(PbrVertexGL), verts.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(uint32_t), indices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PbrVertexGL), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PbrVertexGL), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(PbrVertexGL), (void*)(6 * sizeof(float)));

    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(PbrUniformsGL), nullptr, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    // 1024x1024 procedural detail texture with mipmaps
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
    GLuint detailTex = 0;
    glGenTextures(1, &detailTex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, detailTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, texDim, texDim, 0, GL_RGBA, GL_UNSIGNED_BYTE, texData.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

    // 8x MSAA FBO + Resolve FBO
    GLuint msaaFBO = 0, msaaColorRB = 0, msaaDepthRB = 0;
    glGenFramebuffers(1, &msaaFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, msaaFBO);

    glGenRenderbuffers(1, &msaaColorRB);
    glBindRenderbuffer(GL_RENDERBUFFER, msaaColorRB);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, SAMPLES, GL_RGBA8, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, msaaColorRB);

    glGenRenderbuffers(1, &msaaDepthRB);
    glBindRenderbuffer(GL_RENDERBUFFER, msaaDepthRB);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, SAMPLES, GL_DEPTH_COMPONENT32F, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, msaaDepthRB);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "MSAA FBO incomplete: 0x%x\n", glCheckFramebufferStatus(GL_FRAMEBUFFER));
        return false;
    }

    GLuint resolveFBO = 0, resolveColorRB = 0;
    glGenFramebuffers(1, &resolveFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, resolveFBO);
    glGenRenderbuffers(1, &resolveColorRB);
    glBindRenderbuffer(GL_RENDERBUFFER, resolveColorRB);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, resolveColorRB);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "Resolve FBO incomplete: 0x%x\n", glCheckFramebufferStatus(GL_FRAMEBUFFER));
        return false;
    }

    glViewport(0, 0, W, H);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glEnable(GL_MULTISAMPLE);
    glClearColor(0.08f, 0.11f, 0.16f, 1.0f);

    const float eye[3] = { 0.0f, 0.15f, 0.8f };
    const float ctr[3] = { 0.0f, 0.0f, -3.5f };
    const float up[3]  = { 0.0f, 1.0f, 0.0f };
    Mat4 proj = mat4_perspective_gl(55.0f * 3.14159265f / 180.0f, (float)W / (float)H, 0.1f, 50.0f);
    Mat4 view = mat4_lookat(eye, ctr, up);
    Mat4 vp = mat4_mul(proj, view);

    auto drawFrame = [&](int frameIdx) {
        float t = static_cast<float>(frameIdx) * 0.03f;
        Mat4 model = mat4_rot_y(0.12f * std::sin(t * 0.5f));
        PbrUniformsGL u{};
        u.mvp = mat4_mul(vp, model);
        u.model = model;
        u.camPos[0] = eye[0]; u.camPos[1] = eye[1]; u.camPos[2] = eye[2]; u.camPos[3] = 1.0f;
        u.lightDir0[0] = 0.5f; u.lightDir0[1] = 0.8f; u.lightDir0[2] = 0.35f; u.lightDir0[3] = 0.0f;
        u.lightCol0[0] = 2.6f; u.lightCol0[1] = 2.4f; u.lightCol0[2] = 2.1f; u.lightCol0[3] = 1.0f;
        u.lightPos1[0] = 2.2f * std::cos(t); u.lightPos1[1] = 1.1f; u.lightPos1[2] = -2.2f + 0.8f * std::sin(t); u.lightPos1[3] = 1.0f;
        u.lightCol1[0] = 3.2f; u.lightCol1[1] = 1.4f; u.lightCol1[2] = 0.6f; u.lightCol1[3] = 1.0f;
        u.lightPos2[0] = -2.0f * std::sin(t * 0.8f); u.lightPos2[1] = -0.8f; u.lightPos2[2] = -2.8f; u.lightPos2[3] = 1.0f;
        u.lightCol2[0] = 0.7f; u.lightCol2[1] = 1.6f; u.lightCol2[2] = 3.4f; u.lightCol2[3] = 1.0f;
        u.params[0] = t; u.params[1] = 0.35f; u.params[2] = 0.32f; u.params[3] = 0.12f;

        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(u), &u);

        glBindFramebuffer(GL_FRAMEBUFFER, msaaFBO);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indices.size()), GL_UNSIGNED_INT, nullptr);

        // MSAA resolve blit
        glBindFramebuffer(GL_READ_FRAMEBUFFER, msaaFBO);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolveFBO);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    };

    // Warmup
    const int kWarmup = 25;
    for (int f = 0; f < kWarmup; ++f) {
        drawFrame(f);
        glFlush();
    }
    glFinish();

    // Timed frames with 3-in-flight GLsync ring + GPU timer queries for per-frame min/p99/max
    const int kFrames = 250;
    const int kInFlight = 3;
    GLsync ringSync[kInFlight] = { nullptr, nullptr, nullptr };
    std::vector<GLuint> queries(kFrames, 0);
    glGenQueries(kFrames, queries.data());

    double tStart = now_sec();
    for (int f = 0; f < kFrames; ++f) {
        int slot = f % kInFlight;
        if (ringSync[slot]) {
            glClientWaitSync(ringSync[slot], GL_SYNC_FLUSH_COMMANDS_BIT, 5000000000ULL);
            glDeleteSync(ringSync[slot]);
            ringSync[slot] = nullptr;
        }
        glBeginQuery(GL_TIME_ELAPSED, queries[f]);
        drawFrame(kWarmup + f);
        glEndQuery(GL_TIME_ELAPSED);
        ringSync[slot] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
    }
    glFinish();
    double tEnd = now_sec();

    for (int i = 0; i < kInFlight; ++i) {
        if (ringSync[i]) glDeleteSync(ringSync[i]);
    }

    std::vector<double> gpuMs;
    gpuMs.reserve(kFrames);
    for (int f = 0; f < kFrames; ++f) {
        GLuint64 ns = 0;
        glGetQueryObjectui64v(queries[f], GL_QUERY_RESULT, &ns);
        if (ns > 0) gpuMs.push_back(static_cast<double>(ns) / 1e6);
    }
    glDeleteQueries(kFrames, queries.data());

    double totalSec = tEnd - tStart;
    res.pbrFps = kFrames / totalSec;
    res.pbrAvgMs = (totalSec * 1000.0) / kFrames;
    if (!gpuMs.empty()) {
        std::sort(gpuMs.begin(), gpuMs.end());
        res.pbrMinMs = gpuMs.front();
        res.pbrMaxMs = gpuMs.back();
        res.pbrP99Ms = gpuMs[std::min(gpuMs.size() - 1, (size_t)(gpuMs.size() * 0.99))];
    }

    // Verify rendered pixels once AFTER timing ends
    const int patch = 64;
    std::vector<uint8_t> pixels(patch * patch * 4, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, resolveFBO);
    glReadPixels(W / 2 - patch / 2, H / 2 - patch / 2, patch, patch, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    uint64_t sum = 0;
    for (uint8_t b : pixels) sum += b;
    res.pbrPixelChecksum = sum;

    GLenum glErr = glGetError();
    std::printf("  1600x900 8x MSAA PBR (%u tris/frame, %d frames, glErr=0x%x):\n",
                res.pbrTriangles, kFrames, glErr);
    std::printf("    Wall FPS: %.2f FPS (avg %.3f ms/frame)\n", res.pbrFps, res.pbrAvgMs);
    std::printf("    GPU time: min %.3f ms, p99 %.3f ms, max %.3f ms\n",
                res.pbrMinMs, res.pbrP99Ms, res.pbrMaxMs);
    std::printf("    Resolve checksum (64x64 center patch): %llu (%s)\n",
                (unsigned long long)res.pbrPixelChecksum,
                res.pbrPixelChecksum > 0 ? "NON-ZERO OK" : "ZERO FAIL");

    glDeleteFramebuffers(1, &msaaFBO);
    glDeleteFramebuffers(1, &resolveFBO);
    glDeleteRenderbuffers(1, &msaaColorRB);
    glDeleteRenderbuffers(1, &msaaDepthRB);
    glDeleteRenderbuffers(1, &resolveColorRB);
    glDeleteTextures(1, &detailTex);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);

    return res.pbrPixelChecksum > 0 && glErr == GL_NO_ERROR;
}

static bool run_gl_drawcall_bench(GlBenchResults& res) {
    std::printf("\n=== (f2) OpenGL 4.1 Draw-Call Submission Rate (5,000 draws) ===\n");
    GLuint prog = link_program(kTinyVertGLSL, kTinyFragGLSL);
    if (!prog) return false;

    const float triVerts[6] = { -0.02f, -0.02f,  0.02f, -0.02f,  0.00f, 0.02f };
    GLuint vao = 0, vbo = 0;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(triVerts), triVerts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);

    GLuint fbo = 0, rb = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 256, 256);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);

    glViewport(0, 0, 256, 256);
    glDisable(GL_DEPTH_TEST);
    glUseProgram(prog);
    GLint locOff = glGetUniformLocation(prog, "uOffsetScale");
    GLint locCol = glGetUniformLocation(prog, "uColor");

    // Warmup
    glClear(GL_COLOR_BUFFER_BIT);
    glUniform4f(locOff, 0.0f, 0.0f, 1.0f, 0.0f);
    glUniform4f(locCol, 0.2f, 0.8f, 0.4f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();

    const uint32_t kDraws = 5000;
    const int kRuns = 5;
    double sumCpuSec = 0.0;
    double sumTotalSec = 0.0;

    for (int r = 0; r < kRuns; ++r) {
        double t0 = now_sec();
        glClear(GL_COLOR_BUFFER_BIT);
        for (uint32_t i = 0; i < kDraws; ++i) {
            float gx = -0.9f + 1.8f * (float)(i % 100) / 99.0f;
            float gy = -0.9f + 1.8f * (float)(i / 100) / 49.0f;
            glUniform4f(locOff, gx, gy, 1.0f, 0.0f);
            glUniform4f(locCol, 0.2f + 0.0001f * i, 0.6f, 0.9f, 1.0f);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        glFlush();
        double tCpu = now_sec();
        glFinish();
        double tEnd = now_sec();
        sumCpuSec += (tCpu - t0);
        sumTotalSec += (tEnd - t0);
    }

    double avgCpu = sumCpuSec / kRuns;
    double avgTot = sumTotalSec / kRuns;
    res.drawCallCount = kDraws;
    res.drawCpuUsPerDraw = (avgCpu * 1e6) / kDraws;
    res.drawCpuDrawsPerSec = kDraws / avgCpu;
    res.drawTotalMs = avgTot * 1000.0;
    res.drawSustainedDrawsPerSec = kDraws / avgTot;

    std::printf("  5,000 draws: CPU submit %.2f us/draw (%.0f draws/s), total w/ glFinish %.2f ms (%.0f draws/s)\n",
                res.drawCpuUsPerDraw, res.drawCpuDrawsPerSec,
                res.drawTotalMs, res.drawSustainedDrawsPerSec);

    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    return glGetError() == GL_NO_ERROR;
}

static bool write_json_report(const std::string& path, const GlBenchResults& r) {
    std::ofstream f(path);
    if (!f) return false;
    f << "{\n";
    f << "  \"gl_context\": {\n";
    f << "    \"vendor\": \"" << json_escape(r.glVendor) << "\",\n";
    f << "    \"renderer\": \"" << json_escape(r.glRenderer) << "\",\n";
    f << "    \"version\": \"" << json_escape(r.glVersion) << "\",\n";
    f << "    \"glsl_version\": \"" << json_escape(r.glslVersion) << "\",\n";
    f << "    \"cgl_renderer_id\": " << r.cglRendererID << ",\n";
    f << "    \"vram_mb\": " << r.vramMB << "\n";
    f << "  },\n";
    f << "  \"msaa8x_pbr_1600x900\": {\n";
    f << "    \"triangles_per_frame\": " << r.pbrTriangles << ",\n";
    f << "    \"fps\": " << r.pbrFps << ",\n";
    f << "    \"avg_frame_ms\": " << r.pbrAvgMs << ",\n";
    f << "    \"min_ms\": " << r.pbrMinMs << ",\n";
    f << "    \"p99_ms\": " << r.pbrP99Ms << ",\n";
    f << "    \"max_ms\": " << r.pbrMaxMs << ",\n";
    f << "    \"resolve_checksum\": " << r.pbrPixelChecksum << "\n";
    f << "  },\n";
    f << "  \"draw_call_rate\": {\n";
    f << "    \"draw_count\": " << r.drawCallCount << ",\n";
    f << "    \"cpu_us_per_draw\": " << r.drawCpuUsPerDraw << ",\n";
    f << "    \"cpu_draws_per_sec\": " << r.drawCpuDrawsPerSec << ",\n";
    f << "    \"total_ms\": " << r.drawTotalMs << ",\n";
    f << "    \"sustained_draws_per_sec\": " << r.drawSustainedDrawsPerSec << "\n";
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
        std::printf(" RDNA4intosh RX 6600 eGPU Native OpenGL 4.1 Core Benchmark Suite\n");
        std::printf("===================================================================\n");

        GlBenchResults res{};
        CGLContextObj ctx = create_rx6600_gl_context(res);
        if (!ctx) return 1;

        std::printf("\nSelected OpenGL Context:\n");
        std::printf("  GL_VENDOR:    %s\n", res.glVendor.c_str());
        std::printf("  GL_RENDERER:  %s\n", res.glRenderer.c_str());
        std::printf("  GL_VERSION:   %s\n", res.glVersion.c_str());
        std::printf("  GLSL_VERSION: %s\n", res.glslVersion.c_str());
        std::printf("  CGL RendID:   0x%08x (VRAM reported: %d MiB)\n", res.cglRendererID, res.vramMB);

        if (!contains_ci(res.glRenderer, "AMD") && !contains_ci(res.glRenderer, "Radeon")) {
            std::fprintf(stderr, "ERROR: OpenGL context did not select AMD GPU (got: %s)\n",
                         res.glRenderer.c_str());
            CGLSetCurrentContext(nullptr);
            CGLDestroyContext(ctx);
            return 2;
        }

        bool ok1 = run_gl_pbr_msaa_bench(res);
        bool ok2 = ok1 && run_gl_drawcall_bench(res);

        CGLSetCurrentContext(nullptr);
        CGLDestroyContext(ctx);

        if (!ok1 || !ok2) return 3;

        if (!jsonOutPath.empty()) {
            if (!write_json_report(jsonOutPath, res)) {
                std::fprintf(stderr, "ERROR: Failed to write JSON to %s\n", jsonOutPath.c_str());
                return 4;
            }
            std::printf("\nWrote OpenGL benchmark JSON to %s\n", jsonOutPath.c_str());
        }

        std::printf("\nAll OpenGL benchmarks completed successfully on %s.\n", res.glRenderer.c_str());
        return 0;
    }
}
