/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Verification test suite for RDNA4intosh OpenGL 4.6 -> Mesa Zink -> Vulkan RADV stack:
 *  1. libRDNA4GL.dylib loading & Mesa 27.0 Zink library discovery (libEGL.1.dylib + libgallium_dri.dylib)
 *  2. Zink/RADV environment configuration (mesa_glthread=true, ZINK_DESCRIPTORS=auto, shader cache, ICD)
 *  3. OpenGL 4.6 core & DSA/SPIR-V entry point resolution from Mesa Zink glapi
 *  4. Offscreen context + zero-copy IOSurface / CAMetalLayer presentation
 *  5. GLSL 4.60 -> SPIR-V shader pipeline validation (+ live Zink shader compile if ICD is active)
 *  6. Live macOS DYLD_INSERT_LIBRARIES CGL + OpenGL 4.6 interposition verification
 */

#ifndef GL_SILENCE_DEPRECATION
#define GL_SILENCE_DEPRECATION 1
#endif

#include "../../userspace/opengl-zink/rdna4_gl.h"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>
#import <QuartzCore/CAMetalLayer.h>

#include <dlfcn.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_passed;                                                         \
            printf("  [PASS] " fmt "\n", ##__VA_ARGS__);                        \
        } else {                                                                \
            ++g_failed;                                                         \
            fprintf(stderr, "  [FAIL] " fmt "\n", ##__VA_ARGS__);               \
        }                                                                       \
    } while (0)

static const char *kVertexShaderGLSL460 =
    "#version 460 core\n"
    "layout(location = 0) in vec3 a_pos;\n"
    "layout(location = 1) in vec3 a_nrm;\n"
    "layout(std140, binding = 0) uniform CameraUBO {\n"
    "    mat4 u_mvp;\n"
    "};\n"
    "layout(location = 0) out vec3 v_nrm;\n"
    "void main() {\n"
    "    v_nrm = a_nrm;\n"
    "    gl_Position = u_mvp * vec4(a_pos, 1.0);\n"
    "}\n";

static const char *kFragmentShaderGLSL460 =
    "#version 460 core\n"
    "layout(location = 0) in vec3 v_nrm;\n"
    "layout(location = 0) out vec4 o_color;\n"
    "void main() {\n"
    "    vec3 l = normalize(vec3(0.4, 0.8, 0.5));\n"
    "    float ndl = max(dot(normalize(v_nrm), l), 0.15);\n"
    "    o_color = vec4(vec3(0.85, 0.35, 0.20) * ndl, 1.0);\n"
    "}\n";

static bool run_glsl_to_spirv_check(void) {
    const char *vs_path = "/tmp/rdna4_test_gl46.vert";
    const char *fs_path = "/tmp/rdna4_test_gl46.frag";
    const char *vs_spv  = "/tmp/rdna4_test_gl46.vert.spv";
    const char *fs_spv  = "/tmp/rdna4_test_gl46.frag.spv";

    FILE *f = fopen(vs_path, "wb");
    if (!f) return false;
    fwrite(kVertexShaderGLSL460, 1, strlen(kVertexShaderGLSL460), f);
    fclose(f);

    f = fopen(fs_path, "wb");
    if (!f) return false;
    fwrite(kFragmentShaderGLSL460, 1, strlen(kFragmentShaderGLSL460), f);
    fclose(f);

    const char *glslang = "/Users/mag/Documents/RDNA4intosh/.toolchain/bin/glslangValidator";
    const char *spirv_val = "/Users/mag/Documents/RDNA4intosh/.toolchain/bin/spirv-val";

    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "\"%s\" -G --target-env opengl -o \"%s\" \"%s\" >/dev/null 2>&1 && "
             "\"%s\" -G --target-env opengl -o \"%s\" \"%s\" >/dev/null 2>&1 && "
             "\"%s\" \"%s\" >/dev/null 2>&1 && "
             "\"%s\" \"%s\" >/dev/null 2>&1",
             glslang, vs_spv, vs_path,
             glslang, fs_spv, fs_path,
             spirv_val, vs_spv,
             spirv_val, fs_spv);
    int rc = system(cmd);
    if (rc != 0) {
        return false;
    }

    uint32_t magic_vs = 0, magic_fs = 0;
    struct stat st_vs = {}, st_fs = {};
    if (stat(vs_spv, &st_vs) == 0 && stat(fs_spv, &st_fs) == 0) {
        FILE *sv = fopen(vs_spv, "rb");
        if (sv) { fread(&magic_vs, 4, 1, sv); fclose(sv); }
        FILE *sf = fopen(fs_spv, "rb");
        if (sf) { fread(&magic_fs, 4, 1, sf); fclose(sf); }
    }

    unlink(vs_path);
    unlink(fs_path);
    unlink(vs_spv);
    unlink(fs_spv);

    printf("    GLSL 4.60 -> SPIR-V validated: VS=%lld bytes (magic=0x%08x), FS=%lld bytes (magic=0x%08x)\n",
           (long long)st_vs.st_size, magic_vs, (long long)st_fs.st_size, magic_fs);
    return (magic_vs == 0x07230203u && magic_fs == 0x07230203u);
}

static int run_interpose_child_check(void) {
    printf("\n[Phase 6] Running inside DYLD_INSERT_LIBRARIES + RDNA4_GL_ZINK=1 process\n");

    CGLRendererInfoObj rend = nullptr;
    GLint nrend = 0;
    CGLError err = CGLQueryRendererInfo(0xFFFFFFFFu, &rend, &nrend);
    CHECK(err == kCGLNoError && rend != nullptr && nrend == 1,
          "CGLQueryRendererInfo intercepted cleanly (err=%d, nrend=%d)", (int)err, (int)nrend);

    GLint rid = 0, vram = 0, accel = 0, max_samples = 0;
    if (rend) {
        CGLDescribeRenderer(rend, 0, kCGLRPRendererID, &rid);
        CGLDescribeRenderer(rend, 0, kCGLRPVideoMemoryMegabytes, &vram);
        CGLDescribeRenderer(rend, 0, kCGLRPAccelerated, &accel);
        CGLDescribeRenderer(rend, 0, kCGLRPMaxSamples, &max_samples);
        CGLDestroyRendererInfo(rend);
    }
    CHECK(rid == RDNA4_GL_RENDERER_ID && vram == 16384 && accel == 1 && max_samples == 8,
          "CGLDescribeRenderer advertises RDNA4 RX 9060 XT (id=0x%08x, vram=%dMB, accel=%d, max_samples=%d)",
          (unsigned)rid, (int)vram, (int)accel, (int)max_samples);

    CGLPixelFormatAttribute attribs[] = {
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
        kCGLPFAColorSize, (CGLPixelFormatAttribute)32,
        kCGLPFADepthSize, (CGLPixelFormatAttribute)24,
        kCGLPFAStencilSize, (CGLPixelFormatAttribute)8,
        kCGLPFASampleBuffers, (CGLPixelFormatAttribute)1,
        kCGLPFASamples, (CGLPixelFormatAttribute)8,
        kCGLPFADoubleBuffer,
        (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatObj pix = nullptr;
    GLint npix = 0;
    err = CGLChoosePixelFormat(attribs, &pix, &npix);
    CHECK(err == kCGLNoError && pix != nullptr && npix == 1,
          "CGLChoosePixelFormat (8x MSAA Core) intercepted cleanly (err=%d, npix=%d)", (int)err, (int)npix);

    CGLContextObj cgl_ctx = nullptr;
    err = CGLCreateContext(pix, nullptr, &cgl_ctx);
    CHECK(err == kCGLNoError && cgl_ctx != nullptr,
          "CGLCreateContext routed to Mesa Zink context (err=%d)", (int)err);

    /* Destroy pixel format immediately (standard CGL pattern) and verify context retains it */
    CGLDestroyPixelFormat(pix);
    pix = nullptr;
    CGLPixelFormatObj ctx_pf = CGLGetPixelFormat(cgl_ctx);
    GLint pf_samples = 0;
    CHECK(ctx_pf != nullptr &&
          CGLDescribePixelFormat(ctx_pf, 0, kCGLPFASamples, &pf_samples) == kCGLNoError &&
          pf_samples == 8,
          "CGLGetPixelFormat survives CGLDestroyPixelFormat (retained, samples=%d)", (int)pf_samples);

    /* Resize backing surface via CGLSetParameter(kCGLCPSurfaceBackingSize) */
    GLint new_size[2] = { 1280, 720 };
    CHECK(CGLSetParameter(cgl_ctx, kCGLCPSurfaceBackingSize, new_size) == kCGLNoError,
          "CGLSetParameter(kCGLCPSurfaceBackingSize, 1280x720) succeeded");

    err = CGLSetCurrentContext(cgl_ctx);
    CHECK(err == kCGLNoError && CGLGetCurrentContext() == cgl_ctx,
          "CGLSetCurrentContext / CGLGetCurrentContext bound Zink context");

    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *vendor   = (const char *)glGetString(GL_VENDOR);
    const char *version  = (const char *)glGetString(GL_VERSION);
    const char *glsl     = (const char *)glGetString(GL_SHADING_LANGUAGE_VERSION);
    const char *exts_raw = (const char *)glGetString(GL_EXTENSIONS);
    CHECK(renderer && strcmp(renderer, RDNA4_GL_RENDERER_NAME) == 0,
          "glGetString(GL_RENDERER) == \"%s\"", renderer ? renderer : "(null)");
    CHECK(vendor && strstr(vendor, "Zink") != nullptr,
          "glGetString(GL_VENDOR) == \"%s\"", vendor ? vendor : "(null)");
    CHECK(version && strstr(version, "4.6") != nullptr,
          "glGetString(GL_VERSION) == \"%s\"", version ? version : "(null)");
    CHECK(glsl && strstr(glsl, "4.60") != nullptr,
          "glGetString(GL_SHADING_LANGUAGE_VERSION) == \"%s\"", glsl ? glsl : "(null)");
    CHECK(exts_raw == nullptr,
          "glGetString(GL_EXTENSIONS) returns NULL in Core Profile (no fake empty string)");
    while (glGetError() != GL_NO_ERROR) {}

    GLint major = 0, minor = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    CHECK(major == 4 && minor == 6,
          "glGetIntegerv(GL_MAJOR/MINOR_VERSION) == %d.%d", (int)major, (int)minor);

    /* Bind a Core Profile VAO + minimal GLSL 4.60 program so real Mesa Zink OpenGL 4.6
     * Core Profile compiles GLSL -> NIR -> SPIR-V -> RADV/ACO GFX1200 and draws cleanly! */
    typedef void (*PFN_glGenVertexArrays)(GLsizei, GLuint *);
    typedef void (*PFN_glBindVertexArray)(GLuint);
    typedef void (*PFN_glDeleteVertexArrays)(GLsizei, const GLuint *);
    typedef GLuint (*PFN_glCreateShader)(GLenum);
    typedef void (*PFN_glShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
    typedef void (*PFN_glCompileShader)(GLuint);
    typedef GLuint (*PFN_glCreateProgram)(void);
    typedef void (*PFN_glAttachShader)(GLuint, GLuint);
    typedef void (*PFN_glLinkProgram)(GLuint);
    typedef void (*PFN_glUseProgram)(GLuint);
    typedef void (*PFN_glDeleteProgram)(GLuint);
    typedef void (*PFN_glDeleteShader)(GLuint);

    auto pGenVAOs   = (PFN_glGenVertexArrays)rdna4_gl_get_proc_address("glGenVertexArrays");
    auto pBindVAO   = (PFN_glBindVertexArray)rdna4_gl_get_proc_address("glBindVertexArray");
    auto pDelVAOs   = (PFN_glDeleteVertexArrays)rdna4_gl_get_proc_address("glDeleteVertexArrays");
    auto pCreateSh  = (PFN_glCreateShader)rdna4_gl_get_proc_address("glCreateShader");
    auto pShSrc     = (PFN_glShaderSource)rdna4_gl_get_proc_address("glShaderSource");
    auto pCompSh    = (PFN_glCompileShader)rdna4_gl_get_proc_address("glCompileShader");
    auto pCreatePrg = (PFN_glCreateProgram)rdna4_gl_get_proc_address("glCreateProgram");
    auto pAttachSh  = (PFN_glAttachShader)rdna4_gl_get_proc_address("glAttachShader");
    auto pLinkPrg   = (PFN_glLinkProgram)rdna4_gl_get_proc_address("glLinkProgram");
    auto pUsePrg    = (PFN_glUseProgram)rdna4_gl_get_proc_address("glUseProgram");
    auto pDelPrg    = (PFN_glDeleteProgram)rdna4_gl_get_proc_address("glDeleteProgram");
    auto pDelSh     = (PFN_glDeleteShader)rdna4_gl_get_proc_address("glDeleteShader");

    GLuint vao = 0, prog = 0, vs = 0, fs = 0;
    if (pGenVAOs && pBindVAO) {
        pGenVAOs(1, &vao);
        pBindVAO(vao);
    }
    if (pCreateSh && pShSrc && pCompSh && pCreatePrg && pAttachSh && pLinkPrg && pUsePrg) {
        const char *vs_src =
            "#version 460 core\n"
            "void main() {\n"
            "  vec2 p[3] = vec2[](vec2(-0.5,-0.5), vec2(0.5,-0.5), vec2(0.0,0.5));\n"
            "  gl_Position = vec4(p[gl_VertexID], 0.0, 1.0);\n"
            "}\n";
        const char *fs_src =
            "#version 460 core\n"
            "layout(location=0) out vec4 o;\n"
            "void main() { o = vec4(1.0, 0.4, 0.1, 1.0); }\n";
        vs = pCreateSh(GL_VERTEX_SHADER);
        pShSrc(vs, 1, &vs_src, nullptr);
        pCompSh(vs);
        fs = pCreateSh(GL_FRAGMENT_SHADER);
        pShSrc(fs, 1, &fs_src, nullptr);
        pCompSh(fs);
        prog = pCreatePrg();
        pAttachSh(prog, vs);
        pAttachSh(prog, fs);
        pLinkPrg(prog);
        pUsePrg(prog);
    }

    /* Drain any prior state query errors before measuring the draw */
    while (glGetError() != GL_NO_ERROR) {}
    glViewport(0, 0, 1600, 900);
    glClearColor(0.1f, 0.2f, 0.3f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    err = CGLFlushDrawable(cgl_ctx);
    GLenum gl_err = glGetError();
    CHECK(err == kCGLNoError && gl_err == GL_NO_ERROR,
          "GL draw + CGLFlushDrawable completed with GL_NO_ERROR (cgl=%d, gl=0x%x)",
          (int)err, (unsigned)gl_err);

    if (pDelPrg && prog) pDelPrg(prog);
    if (pDelSh && vs) pDelSh(vs);
    if (pDelSh && fs) pDelSh(fs);
    if (pDelVAOs && vao) pDelVAOs(1, &vao);

    CGLSetCurrentContext(nullptr);
    CGLDestroyContext(cgl_ctx);
    if (pix) CGLDestroyPixelFormat(pix);

    printf("  Interpose child checks: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "--interpose-check") == 0) {
            return run_interpose_child_check();
        }

        printf("=== RDNA4intosh OpenGL 4.6 (Mesa Zink -> Vulkan RADV/ACO) Test Suite ===\n");

        /* Phase 1: Configure environment & locate Mesa Zink libraries */
        printf("\n[Phase 1] Environment & Mesa Zink discovery\n");
        int rc = rdna4_gl_configure_env(nullptr, nullptr);
        CHECK(rc == 0, "rdna4_gl_configure_env() located built Mesa Zink libraries");

        const char *env_drv  = getenv("MESA_LOADER_DRIVER_OVERRIDE");
        const char *env_gal  = getenv("GALLIUM_DRIVER");
        const char *env_glt  = getenv("mesa_glthread");
        const char *env_desc = getenv("ZINK_DESCRIPTORS");
        const char *env_gpl  = getenv("RADV_PERFTEST");
        const char *env_cache = getenv("MESA_SHADER_CACHE_DIR");
        CHECK(env_drv && strcmp(env_drv, "zink") == 0, "MESA_LOADER_DRIVER_OVERRIDE=%s", env_drv ? env_drv : "(null)");
        CHECK(env_gal && strcmp(env_gal, "zink") == 0, "GALLIUM_DRIVER=%s", env_gal ? env_gal : "(null)");
        CHECK(env_glt && strcmp(env_glt, "true") == 0, "mesa_glthread=%s", env_glt ? env_glt : "(null)");
        CHECK(env_desc && strcmp(env_desc, "auto") == 0, "ZINK_DESCRIPTORS=%s", env_desc ? env_desc : "(null)");
        CHECK(env_gpl && strstr(env_gpl, "gpl") != nullptr, "RADV_PERFTEST=%s", env_gpl ? env_gpl : "(null)");

        struct stat cache_st = {};
        CHECK(env_cache && stat(env_cache, &cache_st) == 0 && S_ISDIR(cache_st.st_mode),
              "MESA_SHADER_CACHE_DIR exists (%s)", env_cache ? env_cache : "(null)");

        /* Phase 2: Create offscreen context & inspect Mesa Zink + IOSurface */
        printf("\n[Phase 2] Offscreen context & Mesa Zink library loading\n");
        rdna4_gl_context_t *ctx = rdna4_gl_create_offscreen_context(1600, 900, 8);
        CHECK(ctx != nullptr, "rdna4_gl_create_offscreen_context(1600, 900, 8x MSAA) succeeded");

        rdna4_gl_info_t info = {};
        rc = rdna4_gl_get_info(ctx, &info);
        CHECK(rc == 0, "rdna4_gl_get_info() succeeded");
        CHECK(info.zink_libs_loaded, "Mesa Zink shared libraries loaded cleanly:\n"
              "    libEGL:     %s\n"
              "    libgallium: %s",
              info.egl_lib_path, info.gallium_lib_path);
        CHECK(strcmp(info.renderer_name, RDNA4_GL_RENDERER_NAME) == 0,
              "Renderer advertisement == \"%s\"", info.renderer_name);
        CHECK(info.vram_mb == 16384 && info.max_gl_major == 4 && info.max_gl_minor == 6,
              "Capabilities: %u MB VRAM, OpenGL %u.%u, glthread=%s, descriptors=%s",
              info.vram_mb, info.max_gl_major, info.max_gl_minor,
              info.glthread_enabled ? "true" : "false", info.descriptor_mode);
        CHECK(info.iosurface_attached, "Zero-copy 64-byte aligned IOSurface backing created");
        printf("    Live Zink-on-Vulkan active: %s (ICD=%s)\n",
               info.live_zink_active ? "YES" : "NO (awaiting rdna4_icd.json in Wave 3)",
               info.vulkan_icd_path[0] ? info.vulkan_icd_path : "(none yet)");

        /* Phase 3: OpenGL 4.6 core & DSA/SPIR-V entry point resolution via Mesa glapi */
        printf("\n[Phase 3] OpenGL 4.6 dispatch table resolution from Mesa Zink glapi\n");
        const char *gl46_procs[] = {
            "glGetString",
            "glCreateShader",
            "glShaderSource",
            "glCompileShader",
            "glCreateProgram",
            "glLinkProgram",
            "glDrawArrays",
            "glDrawElementsInstanced",
            "glMultiDrawArraysIndirect",
            "glDispatchCompute",
            "glCreateBuffers",
            "glNamedBufferStorage",
            "glSpecializeShader",
        };
        size_t resolved = 0;
        for (const char *sym : gl46_procs) {
            void *fn = rdna4_gl_get_proc_address(sym);
            if (fn != nullptr) {
                ++resolved;
            } else {
                fprintf(stderr, "    missing symbol: %s\n", sym);
            }
        }
        CHECK(resolved == sizeof(gl46_procs) / sizeof(gl46_procs[0]),
              "Resolved %zu/%zu OpenGL 4.6 core/DSA/SPIR-V entry points from Mesa Zink",
              resolved, sizeof(gl46_procs) / sizeof(gl46_procs[0]));

        /* Phase 4: Zero-copy double-buffered IOSurface + async PBO CAMetalLayer presentation flush */
        printf("\n[Phase 4] IOSurface & CAMetalLayer presentation path (multi-frame + pack state)\n");
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.bounds = CGRectMake(0, 0, 1600, 900);
        CHECK(rdna4_gl_attach_metal_layer(ctx, (__bridge void *)layer) == 0,
              "rdna4_gl_attach_metal_layer() succeeded");
        CHECK(rdna4_gl_make_current(ctx) == 0, "rdna4_gl_make_current() succeeded");

        /* Dirty GL_PACK_SKIP_ROWS/PIXELS before flush to verify save/restore safety */
        typedef void (*pfn_PixelStorei)(GLenum, GLint);
        typedef void (*pfn_GetIntegerv)(GLenum, GLint *);
        auto pPixelStore = (pfn_PixelStorei)rdna4_gl_get_proc_address("glPixelStorei");
        auto pGetInt = (pfn_GetIntegerv)rdna4_gl_get_proc_address("glGetIntegerv");
        if (info.live_zink_active && pPixelStore) {
            pPixelStore(GL_PACK_SKIP_ROWS, 17);
            pPixelStore(GL_PACK_SKIP_PIXELS, 23);
        }

        CHECK(rdna4_gl_flush_present(ctx) == 0, "rdna4_gl_flush_present() frame 1 succeeded");
        id first_contents = layer.contents;
        CHECK(rdna4_gl_flush_present(ctx) == 0, "rdna4_gl_flush_present() frame 2 (async 3-PBO) succeeded");
        CHECK(rdna4_gl_flush_present(ctx) == 0, "rdna4_gl_flush_present() frame 3 (async 3-PBO) succeeded");
        /* Allow async GPU fence + background copy queue to complete and rotate triple-buffered IOSurface */
        id rotated_contents = layer.contents;
        uint64_t expected_frames = 3;
        for (int poll = 0; poll < 20 && (rotated_contents == nil || rotated_contents == first_contents); ++poll) {
            usleep(5000);
            if (rdna4_gl_flush_present(ctx) == 0) {
                ++expected_frames;
            }
            rotated_contents = layer.contents;
        }
        /* Drain main CFRunLoop / dispatch_get_main_queue() so async copy_queue commit
         * blocks actually execute (guards against ObjC++ block-capture UAF regressions). */
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, false);
        rotated_contents = layer.contents;
        CHECK(rotated_contents != nil,
              "Main-queue CFRunLoop commit drain completed cleanly (contents=%p)",
              (__bridge void *)rotated_contents);

        if (info.live_zink_active && pGetInt && pPixelStore) {
            GLint skip_r = -1, skip_p = -1;
            pGetInt(GL_PACK_SKIP_ROWS, &skip_r);
            pGetInt(GL_PACK_SKIP_PIXELS, &skip_p);
            CHECK(skip_r == 17 && skip_p == 23,
                  "GL_PACK_SKIP_ROWS/PIXELS preserved across present readback (%d, %d)",
                  (int)skip_r, (int)skip_p);
            pPixelStore(GL_PACK_SKIP_ROWS, 0);
            pPixelStore(GL_PACK_SKIP_PIXELS, 0);
        }

        rdna4_gl_get_info(ctx, &info);
        CHECK(info.frames_presented == expected_frames && first_contents != nil &&
              rotated_contents != nil && first_contents != rotated_contents,
              "Triple-buffered IOSurface + async 3-PBO rotated cleanly (frames=%llu)",
              (unsigned long long)info.frames_presented);

        /* Phase 5: GLSL 4.60 -> SPIR-V compilation & validation (+ live Zink compile if active) */
        printf("\n[Phase 5] GLSL 4.60 -> SPIR-V pipeline verification\n");
        CHECK(run_glsl_to_spirv_check(),
              "GLSL 4.60 vertex+fragment shaders compiled & validated as legal SPIR-V");

        if (info.live_zink_active) {
            typedef GLuint (*pfn_CreateShader)(GLenum);
            typedef void (*pfn_ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
            typedef void (*pfn_CompileShader)(GLuint);
            typedef void (*pfn_GetShaderiv)(GLuint, GLenum, GLint *);
            typedef void (*pfn_DeleteShader)(GLuint);
            auto cs = (pfn_CreateShader)rdna4_gl_get_proc_address("glCreateShader");
            auto ss = (pfn_ShaderSource)rdna4_gl_get_proc_address("glShaderSource");
            auto cp = (pfn_CompileShader)rdna4_gl_get_proc_address("glCompileShader");
            auto gs = (pfn_GetShaderiv)rdna4_gl_get_proc_address("glGetShaderiv");
            auto ds = (pfn_DeleteShader)rdna4_gl_get_proc_address("glDeleteShader");
            GLuint vs = cs(GL_VERTEX_SHADER);
            ss(vs, 1, &kVertexShaderGLSL460, nullptr);
            cp(vs);
            GLint ok = 0;
            gs(vs, GL_COMPILE_STATUS, &ok);
            ds(vs);
            CHECK(ok == GL_TRUE, "Live Mesa Zink GLSL 4.60 -> NIR -> SPIR-V shader compilation succeeded!");
        }

        /* Queue one more async frame and destroy context before draining main queue
         * to verify queued main-queue commit blocks safely survive presenter teardown. */
        (void)rdna4_gl_flush_present(ctx);
        rdna4_gl_destroy_context(ctx);
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, false);

        /* Phase 6: Spawn child with DYLD_INSERT_LIBRARIES=libRDNA4GL.dylib RDNA4_GL_ZINK=1 */
        const char *dylib_path = "/Users/mag/Documents/RDNA4intosh/build/Release/libRDNA4GL.dylib";
        setenv("DYLD_INSERT_LIBRARIES", dylib_path, 1);
        setenv("RDNA4_GL_ZINK", "1", 1);

        char *child_argv[] = { argv[0], (char *)"--interpose-check", nullptr };
        pid_t pid = 0;
        int sp_rc = posix_spawn(&pid, argv[0], nullptr, nullptr, child_argv, environ);
        int status = 0;
        if (sp_rc == 0) {
            waitpid(pid, &status, 0);
        }
        CHECK(sp_rc == 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "Subprocess DYLD_INSERT_LIBRARIES CGL+GL4.6 interposition passed (exit=%d)",
              WIFEXITED(status) ? WEXITSTATUS(status) : -1);

        printf("\n=== Summary: %d passed, %d failed ===\n", g_passed, g_failed);
        return (g_failed == 0) ? 0 : 1;
    }
}
