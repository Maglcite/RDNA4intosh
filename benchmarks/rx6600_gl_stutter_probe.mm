/*
 * Copyright (c) 2026 RDNA4intosh Contributors
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Headless OpenGL stutter probe for the RDNA4intosh Zink/RADV stack.
 *
 * Measures the per-draw CPU wall-time distribution across a large number of
 * DISTINCT shader programs (the Heaven 4.0 workload shape: a long tail of
 * unique pipelines hit for the first time mid-run). First-touch draws include
 * zink GLSL->SPIR-V + RADV pipeline compile; the steady-state pass shows the
 * cached path. The tail (p99/max) of the first-touch pass is exactly the
 * "random stutters midway" signature.
 *
 * STRICTLY OFFSCREEN: FBO-only rendering. No NSWindow, no CGLFlushDrawable,
 * no swap, no present/display of any kind (WindowServer crash risk).
 *
 * Env:
 *   STUTTER_PROG_COUNT   number of distinct programs (default 256)
 *   STUTTER_SEED         shader variation seed (default 1)
 */

#import <Foundation/Foundation.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

static const char* kVertGLSL = R"GLSL(
#version 410 core
layout(location = 0) in vec2 aPos;
out vec2 vUV;
void main() {
    vUV = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)GLSL";

/* Unique-per-index fragment shader: the index appears as a literal constant in
 * several places so no two programs can be deduplicated by any cache layer. */
static std::string frag_src(int idx, int seed) {
    char buf[2048];
    const float k = 0.017453292f * static_cast<float>((idx * 37 + seed * 101) % 360);
    std::snprintf(buf, sizeof(buf), R"GLSL(
#version 410 core
in vec2 vUV;
out vec4 FragColor;
uniform float uT;
void main() {
    float acc = 0.0;
    vec2 p = vUV - vec2(%.6f, %.6f);
    for (int i = 0; i < %d; ++i) {
        float fi = float(i) + %.4f;
        acc += sin(p.x * fi + uT) * cos(p.y * fi - uT) * %.7f;
        p = vec2(p.x * p.x - p.y * p.y, 2.0 * p.x * p.y) + vec2(%.7f, %.7f);
        if (dot(p, p) > 8.0) break;
    }
    FragColor = vec4(fract(acc + %.6f), fract(acc * %.5f + %.6f), fract(acc + %.5f), 1.0);
}
)GLSL",
                  std::cos(k), std::sin(k),
                  24 + (idx % 40),
                  k,
                  0.5f + 0.001f * static_cast<float>((idx * 13) % 997),
                  0.7f * std::cos(k), 0.7f * std::sin(k),
                  0.1f + 0.001f * static_cast<float>(idx % 877),
                  1.6180339887f, 0.001f * static_cast<float>(idx % 613),
                  0.3333333f * (1.0f + 0.001f * static_cast<float>(idx % 211)));
    return std::string(buf);
}

static GLuint compile_shader(GLenum type, const char* src, const char* tag) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = GL_FALSE;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei len = 0;
        glGetShaderInfoLog(s, sizeof(log), &len, log);
        std::fprintf(stderr, "ERROR: %s shader compile failed: %.*s\n", tag, (int)len, log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static GLuint link_program(GLuint vs, GLuint fs, const char* tag) {
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = GL_FALSE;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei len = 0;
        glGetProgramInfoLog(p, sizeof(log), &len, log);
        std::fprintf(stderr, "ERROR: %s program link failed: %.*s\n", tag, (int)len, log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static void percentiles(std::vector<double>& v, double* p50, double* p90, double* p99, double* mx) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * (double)v.size()))]; };
    *p50 = at(0.50); *p90 = at(0.90); *p99 = at(0.99); *mx = v.back();
}

int main(int argc, char** argv) {
    @autoreleasepool {
        int prog_count = 256;
        int seed = 1;
        if (const char* e = std::getenv("STUTTER_PROG_COUNT")) prog_count = std::atoi(e);
        if (const char* e = std::getenv("STUTTER_SEED")) seed = std::atoi(e);
        if (argc > 1) prog_count = std::atoi(argv[1]);
        prog_count = std::max(4, std::min(prog_count, 4096));

        /* ---- CGL renderer discovery (AMD eGPU) ---- */
        CGLRendererInfoObj rendInfo = nullptr;
        GLint nrend = 0;
        if (CGLQueryRendererInfo(0, &rendInfo, &nrend) != kCGLNoError || !rendInfo) {
            std::fprintf(stderr, "ERROR: CGLQueryRendererInfo failed\n");
            return 1;
        }
        GLint chosenRendID = 0, fallbackAmdID = 0;
        for (GLint i = 0; i < nrend; i++) {
            GLint rid = 0, accel = 0;
            CGLDescribeRenderer(rendInfo, i, kCGLRPRendererID, &rid);
            CGLDescribeRenderer(rendInfo, i, kCGLRPAccelerated, &accel);
            CGLPixelFormatObj pf = nullptr;
            GLint npix = 0;
            CGLPixelFormatAttribute attrs[] = {
                kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
                kCGLPFAAccelerated,
                kCGLPFAAllowOfflineRenderers,
                kCGLPFARendererID, (CGLPixelFormatAttribute)rid,
                (CGLPixelFormatAttribute)0
            };
            std::string rName;
            if (CGLChoosePixelFormat(attrs, &pf, &npix) == kCGLNoError && pf && npix > 0) {
                CGLContextObj tctx = nullptr;
                if (CGLCreateContext(pf, nullptr, &tctx) == kCGLNoError && tctx) {
                    CGLSetCurrentContext(tctx);
                    const char* sR = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
                    if (sR) rName = sR;
                    CGLSetCurrentContext(nullptr);
                    CGLDestroyContext(tctx);
                }
                CGLDestroyPixelFormat(pf);
            }
            if (rName.find("6600") != std::string::npos || rName.find("9060") != std::string::npos) {
                chosenRendID = rid;
            } else if (fallbackAmdID == 0 && (rName.find("AMD") != std::string::npos ||
                                              rName.find("Radeon") != std::string::npos)) {
                fallbackAmdID = rid;
            }
        }
        CGLDestroyRendererInfo(rendInfo);
        if (chosenRendID == 0) chosenRendID = fallbackAmdID;
        if (chosenRendID == 0) {
            std::fprintf(stderr, "ERROR: no AMD CGL renderer found\n");
            return 1;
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
        CGLContextObj ctx = nullptr;
        if (CGLChoosePixelFormat(attrs, &pf, &npix) != kCGLNoError || !pf) {
            std::fprintf(stderr, "ERROR: CGLChoosePixelFormat failed (renderer 0x%08x)\n", chosenRendID);
            return 1;
        }
        if (CGLCreateContext(pf, nullptr, &ctx) != kCGLNoError || !ctx) {
            std::fprintf(stderr, "ERROR: CGLCreateContext failed\n");
            CGLDestroyPixelFormat(pf);
            return 1;
        }
        CGLSetCurrentContext(ctx);
        CGLDestroyPixelFormat(pf);

        std::printf("===================================================================\n");
        std::printf(" RDNA4intosh OpenGL Stutter Probe (headless, FBO-only, no present)\n");
        std::printf("===================================================================\n");
        std::printf("GL_VENDOR:   %s\n", (const char*)glGetString(GL_VENDOR));
        std::printf("GL_RENDERER: %s\n", (const char*)glGetString(GL_RENDERER));
        std::printf("GL_VERSION:  %s\n", (const char*)glGetString(GL_VERSION));
        std::printf("Programs: %d distinct (seed=%d)\n", prog_count, seed);
        if (const char* e = std::getenv("MESA_SHADER_CACHE_DISABLE"))
            std::printf("MESA_SHADER_CACHE_DISABLE=%s\n", e);
        if (const char* e = std::getenv("ZINK_DEBUG"))
            std::printf("ZINK_DEBUG=%s\n", e);
        std::printf("\n");

        /* ---- FBO render target (offscreen; never presented) ---- */
        const int W = 256, H = 256;
        GLuint fbo = 0, color = 0;
        glGenFramebuffers(1, &fbo);
        glGenTextures(1, &color);
        glBindTexture(GL_TEXTURE_2D, color);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            std::fprintf(stderr, "ERROR: FBO incomplete\n");
            return 1;
        }
        glViewport(0, 0, W, H);

        /* ---- Fullscreen triangle ---- */
        GLuint vao = 0, vbo = 0;
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        const float tri[6] = { -1.f, -1.f, 3.f, -1.f, -1.f, 3.f };
        glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);

        /* ---- Compile + link phase (glShaderSource/glCompileShader costs are
         *      zink-front-end costs; the RADV pipeline compile is deferred to
         *      first draw and captured in phase A) ---- */
        GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertGLSL, "vert");
        if (!vs) return 1;

        std::vector<GLuint> progs;
        progs.reserve(prog_count);
        std::vector<double> build_ms;
        build_ms.reserve(prog_count);
        for (int i = 0; i < prog_count; i++) {
            double t0 = now_ms();
            std::string src = frag_src(i, seed);
            GLuint fs = compile_shader(GL_FRAGMENT_SHADER, src.c_str(), "frag");
            if (!fs) return 1;
            char tag[64];
            std::snprintf(tag, sizeof(tag), "prog%d", i);
            GLuint p = link_program(vs, fs, tag);
            glDeleteShader(fs);
            if (!p) return 1;
            build_ms.push_back(now_ms() - t0);
            progs.push_back(p);
        }

        double bmin = *std::min_element(build_ms.begin(), build_ms.end());
        double bmax = *std::max_element(build_ms.begin(), build_ms.end());
        double bsum = 0;
        for (double v : build_ms) bsum += v;
        std::printf("(s0) GLSL compile+link (%d programs): total %.1f ms, avg %.2f ms, min %.2f, max %.2f\n\n",
                    prog_count, bsum, bsum / prog_count, bmin, bmax);

        GLint locT = -1;

        /* ---- Phase A: first-touch draws (pipeline compile stalls land here) ---- */
        std::vector<double> first_ms;
        first_ms.reserve(prog_count);
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        for (int i = 0; i < prog_count; i++) {
            glUseProgram(progs[i]);
            locT = glGetUniformLocation(progs[i], "uT");
            glUniform1f(locT, 0.013f * (float)i);
            double t0 = now_ms();
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish(); /* isolate per-draw CPU+GPU round trip = visible stall */
            first_ms.push_back(now_ms() - t0);
        }
        double p50, p90, p99, mx;
        percentiles(first_ms, &p50, &p90, &p99, &mx);
        double fsum = 0;
        for (double v : first_ms) fsum += v;
        std::printf("(s1) FIRST-TOUCH draws (pipeline compile stalls; per-draw glFinish):\n");
        std::printf("  total %.1f ms, avg %.3f ms/draw, p50 %.3f, p90 %.3f, p99 %.3f, max %.3f\n",
                    fsum, fsum / prog_count, p50, p90, p99, mx);

        /* worst offenders = the stutter signature */
        std::vector<std::pair<double, int>> worst;
        for (int i = 0; i < prog_count; i++) worst.push_back({ first_ms[i], i });
        std::sort(worst.begin(), worst.end());
        std::reverse(worst.begin(), worst.end());
        std::printf("  worst 5 first-touch stalls:");
        for (int i = 0; i < 5 && i < (int)worst.size(); i++)
            std::printf(" [prog%d %.2fms]", worst[i].second, worst[i].first);
        std::printf("\n\n");

        /* ---- Phase B: steady-state draws (all cached) ---- */
        std::vector<double> steady_ms;
        steady_ms.reserve(prog_count);
        for (int i = 0; i < prog_count; i++) {
            glUseProgram(progs[i]);
            locT = glGetUniformLocation(progs[i], "uT");
            glUniform1f(locT, 0.017f * (float)i);
            double t0 = now_ms();
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish();
            steady_ms.push_back(now_ms() - t0);
        }
        percentiles(steady_ms, &p50, &p90, &p99, &mx);
        double ssum = 0;
        for (double v : steady_ms) ssum += v;
        std::printf("(s2) STEADY-STATE draws (warm pipelines; per-draw glFinish):\n");
        std::printf("  total %.1f ms, avg %.3f ms/draw, p50 %.3f, p90 %.3f, p99 %.3f, max %.3f\n\n",
                    ssum, ssum / prog_count, p50, p90, p99, mx);

        double stall_overhead = fsum - ssum;
        std::printf("Derived: first-touch compile overhead = %.1f ms total (%.2f ms/program amortized).\n",
                    stall_overhead, stall_overhead / prog_count);

        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            std::fprintf(stderr, "ERROR: GL error 0x%04x during probe\n", err);
            return 2;
        }

        for (GLuint p : progs) glDeleteProgram(p);
        glDeleteShader(vs);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
        glDeleteTextures(1, &color);
        glDeleteFramebuffers(1, &fbo);

        CGLSetCurrentContext(nullptr);
        CGLDestroyContext(ctx);
        std::printf("Stutter probe completed successfully.\n");
    }
    return 0;
}
