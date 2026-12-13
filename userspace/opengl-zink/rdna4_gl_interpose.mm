/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * macOS CGL + OpenGL 4.1/4.6 dyld interposer routing OpenGL applications
 * directly to Mesa Zink -> Vulkan RADV/ACO (GFX1200) when RDNA4_GL_ZINK=1.
 */

#ifndef GL_SILENCE_DEPRECATION
#define GL_SILENCE_DEPRECATION 1
#endif

#include "rdna4_gl_internal.h"

#include <IOSurface/IOSurface.h>
#include <OpenGL/CGLIOSurface.h>
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <atomic>
#include <cmath>
#include <mutex>
#include <stdlib.h>
#include <string.h>
#include <unordered_set>

namespace {

struct rdna4_pixel_format {
    uint32_t magic;
    std::atomic<uint32_t> refcount;
    uint32_t color_bits;
    uint32_t depth_bits;
    uint32_t stencil_bits;
    uint32_t samples;
    bool double_buffer;
    bool core_profile;
};

struct rdna4_renderer_info {
    uint32_t magic;
    GLint renderer_id;
    GLint vram_mb;
    GLint max_samples;
};

constexpr uint32_t kPixFmtMagic   = 0x52345046u; /* 'R4PF' */
constexpr uint32_t kRendInfoMagic = 0x52345249u; /* 'R4RI' */

std::mutex g_registry_mutex;
std::unordered_set<void *> g_zink_contexts;
std::unordered_set<void *> g_zink_pixfmts;
std::unordered_set<void *> g_zink_rendinfos;
std::unordered_set<void *> g_apple_gl_handles;
std::atomic<size_t> g_apple_gl_handle_count{0};
thread_local bool tls_in_rdna4_dlsym = false;

bool is_apple_gl_handle(void *handle) {
    if (!handle || g_apple_gl_handle_count.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    return g_apple_gl_handles.find(handle) != g_apple_gl_handles.end();
}

bool is_gl_symbol_name(const char *sym) {
    return sym && sym[0] == 'g' && sym[1] == 'l' && sym[2] >= 'A' && sym[2] <= 'Z';
}

bool is_zink_enabled() {
    const char *env = getenv("RDNA4_GL_ZINK");
    return env && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0 || strcmp(env, "yes") == 0);
}

bool is_our_context(CGLContextObj ctx) {
    if (!ctx) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    return g_zink_contexts.find(static_cast<void *>(ctx)) != g_zink_contexts.end();
}

static inline bool is_our_context_fast(CGLContextObj ctx) {
    if (!ctx) {
        return false;
    }
    if (reinterpret_cast<void *>(ctx) == static_cast<void *>(rdna4_gl_fast_thread_context())) {
        return true;
    }
    return is_our_context(ctx);
}

bool is_our_pixfmt(CGLPixelFormatObj pix) {
    if (!pix) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    return g_zink_pixfmts.find(static_cast<void *>(pix)) != g_zink_pixfmts.end();
}

bool is_our_rendinfo(CGLRendererInfoObj rend) {
    if (!rend) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    return g_zink_rendinfos.find(static_cast<void *>(rend)) != g_zink_rendinfos.end();
}

/* Lock-free lazily populated Mesa Zink GL 4.6 dispatch table */
struct gl_dispatch_table {
    std::atomic<bool> initialized;
    const GLubyte *(*GetString)(GLenum);
    const GLubyte *(*GetStringi)(GLenum, GLuint);
    void (*GetIntegerv)(GLenum, GLint *);
    GLenum (*GetError)(void);
    void (*Viewport)(GLint, GLint, GLsizei, GLsizei);
    void (*Scissor)(GLint, GLint, GLsizei, GLsizei);
    void (*ClearColor)(GLfloat, GLfloat, GLfloat, GLfloat);
    void (*ClearDepth)(GLdouble);
    void (*Clear)(GLbitfield);
    void (*Flush)(void);
    void (*Finish)(void);
    void (*Enable)(GLenum);
    void (*Disable)(GLenum);
    void (*BlendFunc)(GLenum, GLenum);
    void (*DepthFunc)(GLenum);
    void (*CullFace)(GLenum);
    void (*GenBuffers)(GLsizei, GLuint *);
    void (*DeleteBuffers)(GLsizei, const GLuint *);
    void (*BindBuffer)(GLenum, GLuint);
    void (*BufferData)(GLenum, GLsizeiptr, const void *, GLenum);
    void (*BufferSubData)(GLenum, GLintptr, GLsizeiptr, const void *);
    void (*GenVertexArrays)(GLsizei, GLuint *);
    void (*DeleteVertexArrays)(GLsizei, const GLuint *);
    void (*BindVertexArray)(GLuint);
    void (*EnableVertexAttribArray)(GLuint);
    void (*VertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void *);
    GLuint (*CreateShader)(GLenum);
    void (*ShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *);
    void (*CompileShader)(GLuint);
    void (*GetShaderiv)(GLuint, GLenum, GLint *);
    void (*GetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
    void (*DeleteShader)(GLuint);
    GLuint (*CreateProgram)(void);
    void (*AttachShader)(GLuint, GLuint);
    void (*LinkProgram)(GLuint);
    void (*GetProgramiv)(GLuint, GLenum, GLint *);
    void (*GetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *);
    void (*UseProgram)(GLuint);
    void (*DeleteProgram)(GLuint);
    GLint (*GetUniformLocation)(GLuint, const GLchar *);
    void (*Uniform1i)(GLint, GLint);
    void (*Uniform1f)(GLint, GLfloat);
    void (*UniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat *);
    void (*GenTextures)(GLsizei, GLuint *);
    void (*DeleteTextures)(GLsizei, const GLuint *);
    void (*BindTexture)(GLenum, GLuint);
    void (*TexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
    void (*TexParameteri)(GLenum, GLenum, GLint);
    void (*ActiveTexture)(GLenum);
    void (*GenFramebuffers)(GLsizei, GLuint *);
    void (*DeleteFramebuffers)(GLsizei, const GLuint *);
    void (*BindFramebuffer)(GLenum, GLuint);
    void (*FramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint);
    GLenum (*CheckFramebufferStatus)(GLenum);
    void (*BlitFramebuffer)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
    void (*DrawArrays)(GLenum, GLint, GLsizei);
    void (*DrawElements)(GLenum, GLsizei, GLenum, const void *);
    void (*DrawArraysInstanced)(GLenum, GLint, GLsizei, GLsizei);
    void (*DrawElementsInstanced)(GLenum, GLsizei, GLenum, const void *, GLsizei);

    /* Expanded OpenGL 3.3 - 4.6 Core Dispatch */
    void (*Uniform2i)(GLint, GLint, GLint);
    void (*Uniform3i)(GLint, GLint, GLint, GLint);
    void (*Uniform4i)(GLint, GLint, GLint, GLint, GLint);
    void (*Uniform2f)(GLint, GLfloat, GLfloat);
    void (*Uniform3f)(GLint, GLfloat, GLfloat, GLfloat);
    void (*Uniform4f)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
    void (*Uniform1fv)(GLint, GLsizei, const GLfloat *);
    void (*Uniform2fv)(GLint, GLsizei, const GLfloat *);
    void (*Uniform3fv)(GLint, GLsizei, const GLfloat *);
    void (*Uniform4fv)(GLint, GLsizei, const GLfloat *);
    void (*Uniform1iv)(GLint, GLsizei, const GLint *);
    void (*Uniform2iv)(GLint, GLsizei, const GLint *);
    void (*Uniform3iv)(GLint, GLsizei, const GLint *);
    void (*Uniform4iv)(GLint, GLsizei, const GLint *);
    void (*Uniform1ui)(GLint, GLuint);
    void (*Uniform1uiv)(GLint, GLsizei, const GLuint *);
    void (*UniformMatrix2fv)(GLint, GLsizei, GLboolean, const GLfloat *);
    void (*UniformMatrix3fv)(GLint, GLsizei, GLboolean, const GLfloat *);
    void (*TexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *);
    void (*TexStorage2D)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    void (*TexStorage3D)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei);
    void (*GenerateMipmap)(GLenum);
    void (*PixelStorei)(GLenum, GLint);
    void (*PixelStoref)(GLenum, GLfloat);
    void (*PopClientAttrib)(void);
    void (*PopAttrib)(void);
    void *(*MapBufferRange)(GLenum, GLintptr, GLsizeiptr, GLbitfield);
    void *(*MapBuffer)(GLenum, GLenum);
    GLboolean (*UnmapBuffer)(GLenum);
    void (*CopyBufferSubData)(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
    void (*BufferStorage)(GLenum, GLsizeiptr, const void *, GLbitfield);
    void (*VertexAttribIPointer)(GLuint, GLint, GLenum, GLsizei, const void *);
    void (*VertexAttribDivisor)(GLuint, GLuint);
    void (*DisableVertexAttribArray)(GLuint);
    GLint (*GetAttribLocation)(GLuint, const GLchar *);
    void (*BindAttribLocation)(GLuint, GLuint, const GLchar *);
    GLuint (*GetUniformBlockIndex)(GLuint, const GLchar *);
    void (*UniformBlockBinding)(GLuint, GLuint, GLuint);
    void (*GenRenderbuffers)(GLsizei, GLuint *);
    void (*DeleteRenderbuffers)(GLsizei, const GLuint *);
    void (*BindRenderbuffer)(GLenum, GLuint);
    void (*RenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei);
    void (*RenderbufferStorageMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
    void (*FramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint);
    void (*DrawBuffers)(GLsizei, const GLenum *);
    void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
    void (*ReadBuffer)(GLenum);
    void (*DrawBuffer)(GLenum);
    void (*DepthMask)(GLboolean);
    void (*ColorMask)(GLboolean, GLboolean, GLboolean, GLboolean);
    void (*BlendFuncSeparate)(GLenum, GLenum, GLenum, GLenum);
    void (*BlendEquation)(GLenum);
    void (*BlendEquationSeparate)(GLenum, GLenum);
    void (*PolygonMode)(GLenum, GLenum);
    void (*FrontFace)(GLenum);
    void (*LineWidth)(GLfloat);
    void (*StencilFunc)(GLenum, GLint, GLuint);
    void (*StencilOp)(GLenum, GLenum, GLenum);
    void (*StencilMask)(GLuint);
    void (*ClearStencil)(GLint);
    void (*GetFloatv)(GLenum, GLfloat *);
    void (*GetBooleanv)(GLenum, GLboolean *);
    GLboolean (*IsEnabled)(GLenum);
    void (*BindBufferBase)(GLenum, GLuint, GLuint);
    void (*BindBufferRange)(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);
    GLsync (*FenceSync)(GLenum, GLbitfield);
    GLenum (*ClientWaitSync)(GLsync, GLbitfield, GLuint64);
    void (*WaitSync)(GLsync, GLbitfield, GLuint64);
    void (*DeleteSync)(GLsync);
    void (*DispatchCompute)(GLuint, GLuint, GLuint);
    void (*DispatchComputeIndirect)(GLintptr);
    void (*MemoryBarrier)(GLbitfield);
    void (*TexParameterf)(GLenum, GLenum, GLfloat);
    void (*TexParameterfv)(GLenum, GLenum, const GLfloat *);
    void (*TexImage3D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
    void (*TexSubImage3D)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *);
    void (*TexImage2DMultisample)(GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean);
    void (*CompressedTexImage2D)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *);
    void (*CopyTexSubImage2D)(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei);
    void (*GenSamplers)(GLsizei, GLuint *);
    void (*DeleteSamplers)(GLsizei, const GLuint *);
    void (*BindSampler)(GLuint, GLuint);
    void (*SamplerParameteri)(GLuint, GLenum, GLint);
    void (*GenQueries)(GLsizei, GLuint *);
    void (*DeleteQueries)(GLsizei, const GLuint *);
    void (*BeginQuery)(GLenum, GLuint);
    void (*EndQuery)(GLenum);
    void (*QueryCounter)(GLuint, GLenum);
    void (*GetQueryiv)(GLenum, GLenum, GLint *);
    void (*GetQueryObjectiv)(GLuint, GLenum, GLint *);
    void (*GetQueryObjectuiv)(GLuint, GLenum, GLuint *);
    void (*GetQueryObjecti64v)(GLuint, GLenum, GLint64 *);
    void (*GetQueryObjectui64v)(GLuint, GLenum, GLuint64 *);
    void (*BlendColor)(GLfloat, GLfloat, GLfloat, GLfloat);
    void (*BindFragDataLocation)(GLuint, GLuint, const GLchar *);
    void (*ClearBufferfv)(GLenum, GLint, const GLfloat *);
    void (*ClearBufferiv)(GLenum, GLint, const GLint *);
    void (*ClearBufferuiv)(GLenum, GLint, const GLuint *);
    void (*ClearBufferfi)(GLenum, GLint, GLfloat, GLint);
    void (*ColorMaski)(GLuint, GLboolean, GLboolean, GLboolean, GLboolean);
    void (*Enablei)(GLenum, GLuint);
    void (*Disablei)(GLenum, GLuint);
    GLboolean (*IsEnabledi)(GLenum, GLuint);
    void (*BlendFunci)(GLuint, GLenum, GLenum);
    void (*BlendEquationi)(GLuint, GLenum);
    void (*BlendFuncSeparatei)(GLuint, GLenum, GLenum, GLenum, GLenum);
    void (*BlendEquationSeparatei)(GLuint, GLenum, GLenum);
    void (*ClampColor)(GLenum, GLenum);
    void (*CompressedTexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLsizei, const void *);
    void (*CompressedTexImage3D)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void *);
    void (*CompressedTexSubImage3D)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLsizei, const void *);
    void (*PatchParameteri)(GLenum, GLint);
    void (*PatchParameterfv)(GLenum, const GLfloat *);
    void (*TexBuffer)(GLenum, GLenum, GLuint);
    void (*GetTexImage)(GLenum, GLint, GLenum, GLenum, void *);
    void (*GetTexLevelParameteriv)(GLenum, GLint, GLenum, GLint *);
    void (*GetIntegeri_v)(GLenum, GLuint, GLint *);
    void (*GetInteger64v)(GLenum, GLint64 *);
    void (*GetInteger64i_v)(GLenum, GLuint, GLint64 *);
    void (*FramebufferTexture)(GLenum, GLenum, GLuint, GLint);
    void (*FramebufferTextureLayer)(GLenum, GLenum, GLuint, GLint, GLint);
    void (*SamplerParameterf)(GLuint, GLenum, GLfloat);
    void (*SamplerParameterfv)(GLuint, GLenum, const GLfloat *);
    void (*SamplerParameteriv)(GLuint, GLenum, const GLint *);
    void (*DrawElementsBaseVertex)(GLenum, GLsizei, GLenum, const void *, GLint);
    void (*DrawRangeElements)(GLenum, GLuint, GLuint, GLsizei, GLenum, const void *);
    void (*MultiDrawArrays)(GLenum, const GLint *, const GLsizei *, GLsizei);
    void (*MultiDrawElements)(GLenum, const GLsizei *, GLenum, const void *const *, GLsizei);
    void (*DetachShader)(GLuint, GLuint);
    void (*ValidateProgram)(GLuint);
    void (*GetActiveUniform)(GLuint, GLuint, GLsizei, GLsizei *, GLint *, GLenum *, GLchar *);
    void (*GetActiveAttrib)(GLuint, GLuint, GLsizei, GLsizei *, GLint *, GLenum *, GLchar *);
};

gl_dispatch_table g_gl = {};
std::mutex g_gl_init_mutex;

template <typename Fn>
void resolve_gl(Fn &slot, const char *name) {
    slot = reinterpret_cast<Fn>(rdna4_gl_get_raw_proc_address(name));
}

__attribute__((noinline, cold))
const gl_dispatch_table *ensure_gl_dispatch_slow() {
    std::lock_guard<std::mutex> lock(g_gl_init_mutex);
    if (!g_gl.initialized.load(std::memory_order_relaxed)) {
        const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
        if (!egl || !egl->loaded) {
            return &g_gl;
        }
            resolve_gl(g_gl.GetString, "glGetString");
            resolve_gl(g_gl.GetStringi, "glGetStringi");
            resolve_gl(g_gl.GetIntegerv, "glGetIntegerv");
            resolve_gl(g_gl.GetError, "glGetError");
            resolve_gl(g_gl.Viewport, "glViewport");
            resolve_gl(g_gl.Scissor, "glScissor");
            resolve_gl(g_gl.ClearColor, "glClearColor");
            resolve_gl(g_gl.ClearDepth, "glClearDepth");
            resolve_gl(g_gl.Clear, "glClear");
            resolve_gl(g_gl.Flush, "glFlush");
            resolve_gl(g_gl.Finish, "glFinish");
            resolve_gl(g_gl.Enable, "glEnable");
            resolve_gl(g_gl.Disable, "glDisable");
            resolve_gl(g_gl.BlendFunc, "glBlendFunc");
            resolve_gl(g_gl.DepthFunc, "glDepthFunc");
            resolve_gl(g_gl.CullFace, "glCullFace");
            resolve_gl(g_gl.GenBuffers, "glGenBuffers");
            resolve_gl(g_gl.DeleteBuffers, "glDeleteBuffers");
            resolve_gl(g_gl.BindBuffer, "glBindBuffer");
            resolve_gl(g_gl.BufferData, "glBufferData");
            resolve_gl(g_gl.BufferSubData, "glBufferSubData");
            resolve_gl(g_gl.GenVertexArrays, "glGenVertexArrays");
            resolve_gl(g_gl.DeleteVertexArrays, "glDeleteVertexArrays");
            resolve_gl(g_gl.BindVertexArray, "glBindVertexArray");
            resolve_gl(g_gl.EnableVertexAttribArray, "glEnableVertexAttribArray");
            resolve_gl(g_gl.VertexAttribPointer, "glVertexAttribPointer");
            resolve_gl(g_gl.CreateShader, "glCreateShader");
            resolve_gl(g_gl.ShaderSource, "glShaderSource");
            resolve_gl(g_gl.CompileShader, "glCompileShader");
            resolve_gl(g_gl.GetShaderiv, "glGetShaderiv");
            resolve_gl(g_gl.GetShaderInfoLog, "glGetShaderInfoLog");
            resolve_gl(g_gl.DeleteShader, "glDeleteShader");
            resolve_gl(g_gl.CreateProgram, "glCreateProgram");
            resolve_gl(g_gl.AttachShader, "glAttachShader");
            resolve_gl(g_gl.LinkProgram, "glLinkProgram");
            resolve_gl(g_gl.GetProgramiv, "glGetProgramiv");
            resolve_gl(g_gl.GetProgramInfoLog, "glGetProgramInfoLog");
            resolve_gl(g_gl.UseProgram, "glUseProgram");
            resolve_gl(g_gl.DeleteProgram, "glDeleteProgram");
            resolve_gl(g_gl.GetUniformLocation, "glGetUniformLocation");
            resolve_gl(g_gl.Uniform1i, "glUniform1i");
            resolve_gl(g_gl.Uniform1f, "glUniform1f");
            resolve_gl(g_gl.UniformMatrix4fv, "glUniformMatrix4fv");
            resolve_gl(g_gl.GenTextures, "glGenTextures");
            resolve_gl(g_gl.DeleteTextures, "glDeleteTextures");
            resolve_gl(g_gl.BindTexture, "glBindTexture");
            resolve_gl(g_gl.TexImage2D, "glTexImage2D");
            resolve_gl(g_gl.TexParameteri, "glTexParameteri");
            resolve_gl(g_gl.ActiveTexture, "glActiveTexture");
            resolve_gl(g_gl.GenFramebuffers, "glGenFramebuffers");
            resolve_gl(g_gl.DeleteFramebuffers, "glDeleteFramebuffers");
            resolve_gl(g_gl.BindFramebuffer, "glBindFramebuffer");
            resolve_gl(g_gl.FramebufferTexture2D, "glFramebufferTexture2D");
            resolve_gl(g_gl.CheckFramebufferStatus, "glCheckFramebufferStatus");
            resolve_gl(g_gl.BlitFramebuffer, "glBlitFramebuffer");
            resolve_gl(g_gl.DrawArrays, "glDrawArrays");
            resolve_gl(g_gl.DrawElements, "glDrawElements");
            resolve_gl(g_gl.DrawArraysInstanced, "glDrawArraysInstanced");
            resolve_gl(g_gl.DrawElementsInstanced, "glDrawElementsInstanced");
            resolve_gl(g_gl.Uniform2i, "glUniform2i");
            resolve_gl(g_gl.Uniform3i, "glUniform3i");
            resolve_gl(g_gl.Uniform4i, "glUniform4i");
            resolve_gl(g_gl.Uniform2f, "glUniform2f");
            resolve_gl(g_gl.Uniform3f, "glUniform3f");
            resolve_gl(g_gl.Uniform4f, "glUniform4f");
            resolve_gl(g_gl.Uniform1fv, "glUniform1fv");
            resolve_gl(g_gl.Uniform2fv, "glUniform2fv");
            resolve_gl(g_gl.Uniform3fv, "glUniform3fv");
            resolve_gl(g_gl.Uniform4fv, "glUniform4fv");
            resolve_gl(g_gl.Uniform1iv, "glUniform1iv");
            resolve_gl(g_gl.Uniform2iv, "glUniform2iv");
            resolve_gl(g_gl.Uniform3iv, "glUniform3iv");
            resolve_gl(g_gl.Uniform4iv, "glUniform4iv");
            resolve_gl(g_gl.Uniform1ui, "glUniform1ui");
            resolve_gl(g_gl.Uniform1uiv, "glUniform1uiv");
            resolve_gl(g_gl.UniformMatrix2fv, "glUniformMatrix2fv");
            resolve_gl(g_gl.UniformMatrix3fv, "glUniformMatrix3fv");
            resolve_gl(g_gl.TexSubImage2D, "glTexSubImage2D");
            resolve_gl(g_gl.TexStorage2D, "glTexStorage2D");
            resolve_gl(g_gl.TexStorage3D, "glTexStorage3D");
            resolve_gl(g_gl.GenerateMipmap, "glGenerateMipmap");
            resolve_gl(g_gl.PixelStorei, "glPixelStorei");
            resolve_gl(g_gl.PixelStoref, "glPixelStoref");
            resolve_gl(g_gl.PopClientAttrib, "glPopClientAttrib");
            resolve_gl(g_gl.PopAttrib, "glPopAttrib");
            resolve_gl(g_gl.MapBufferRange, "glMapBufferRange");
            resolve_gl(g_gl.MapBuffer, "glMapBuffer");
            resolve_gl(g_gl.UnmapBuffer, "glUnmapBuffer");
            resolve_gl(g_gl.CopyBufferSubData, "glCopyBufferSubData");
            resolve_gl(g_gl.BufferStorage, "glBufferStorage");
            resolve_gl(g_gl.VertexAttribIPointer, "glVertexAttribIPointer");
            resolve_gl(g_gl.VertexAttribDivisor, "glVertexAttribDivisor");
            resolve_gl(g_gl.DisableVertexAttribArray, "glDisableVertexAttribArray");
            resolve_gl(g_gl.GetAttribLocation, "glGetAttribLocation");
            resolve_gl(g_gl.BindAttribLocation, "glBindAttribLocation");
            resolve_gl(g_gl.GetUniformBlockIndex, "glGetUniformBlockIndex");
            resolve_gl(g_gl.UniformBlockBinding, "glUniformBlockBinding");
            resolve_gl(g_gl.GenRenderbuffers, "glGenRenderbuffers");
            resolve_gl(g_gl.DeleteRenderbuffers, "glDeleteRenderbuffers");
            resolve_gl(g_gl.BindRenderbuffer, "glBindRenderbuffer");
            resolve_gl(g_gl.RenderbufferStorage, "glRenderbufferStorage");
            resolve_gl(g_gl.RenderbufferStorageMultisample, "glRenderbufferStorageMultisample");
            resolve_gl(g_gl.FramebufferRenderbuffer, "glFramebufferRenderbuffer");
            resolve_gl(g_gl.DrawBuffers, "glDrawBuffers");
            resolve_gl(g_gl.ReadPixels, "glReadPixels");
            resolve_gl(g_gl.ReadBuffer, "glReadBuffer");
            resolve_gl(g_gl.DrawBuffer, "glDrawBuffer");
            resolve_gl(g_gl.DepthMask, "glDepthMask");
            resolve_gl(g_gl.ColorMask, "glColorMask");
            resolve_gl(g_gl.BlendFuncSeparate, "glBlendFuncSeparate");
            resolve_gl(g_gl.BlendEquation, "glBlendEquation");
            resolve_gl(g_gl.BlendEquationSeparate, "glBlendEquationSeparate");
            resolve_gl(g_gl.PolygonMode, "glPolygonMode");
            resolve_gl(g_gl.FrontFace, "glFrontFace");
            resolve_gl(g_gl.LineWidth, "glLineWidth");
            resolve_gl(g_gl.StencilFunc, "glStencilFunc");
            resolve_gl(g_gl.StencilOp, "glStencilOp");
            resolve_gl(g_gl.StencilMask, "glStencilMask");
            resolve_gl(g_gl.ClearStencil, "glClearStencil");
            resolve_gl(g_gl.GetFloatv, "glGetFloatv");
            resolve_gl(g_gl.GetBooleanv, "glGetBooleanv");
            resolve_gl(g_gl.IsEnabled, "glIsEnabled");
            resolve_gl(g_gl.BindBufferBase, "glBindBufferBase");
            resolve_gl(g_gl.BindBufferRange, "glBindBufferRange");
            resolve_gl(g_gl.FenceSync, "glFenceSync");
            resolve_gl(g_gl.ClientWaitSync, "glClientWaitSync");
            resolve_gl(g_gl.WaitSync, "glWaitSync");
            resolve_gl(g_gl.DeleteSync, "glDeleteSync");
            resolve_gl(g_gl.DispatchCompute, "glDispatchCompute");
            resolve_gl(g_gl.DispatchComputeIndirect, "glDispatchComputeIndirect");
            resolve_gl(g_gl.MemoryBarrier, "glMemoryBarrier");
            resolve_gl(g_gl.TexParameterf, "glTexParameterf");
            resolve_gl(g_gl.TexParameterfv, "glTexParameterfv");
            resolve_gl(g_gl.TexImage3D, "glTexImage3D");
            resolve_gl(g_gl.TexSubImage3D, "glTexSubImage3D");
            resolve_gl(g_gl.TexImage2DMultisample, "glTexImage2DMultisample");
            resolve_gl(g_gl.CompressedTexImage2D, "glCompressedTexImage2D");
            resolve_gl(g_gl.CopyTexSubImage2D, "glCopyTexSubImage2D");
            resolve_gl(g_gl.GenSamplers, "glGenSamplers");
            resolve_gl(g_gl.DeleteSamplers, "glDeleteSamplers");
            resolve_gl(g_gl.BindSampler, "glBindSampler");
            resolve_gl(g_gl.SamplerParameteri, "glSamplerParameteri");
            resolve_gl(g_gl.GenQueries, "glGenQueries");
            resolve_gl(g_gl.DeleteQueries, "glDeleteQueries");
            resolve_gl(g_gl.BeginQuery, "glBeginQuery");
            resolve_gl(g_gl.EndQuery, "glEndQuery");
            resolve_gl(g_gl.QueryCounter, "glQueryCounter");
            resolve_gl(g_gl.GetQueryiv, "glGetQueryiv");
            resolve_gl(g_gl.GetQueryObjectiv, "glGetQueryObjectiv");
            resolve_gl(g_gl.GetQueryObjectuiv, "glGetQueryObjectuiv");
            resolve_gl(g_gl.GetQueryObjecti64v, "glGetQueryObjecti64v");
            resolve_gl(g_gl.GetQueryObjectui64v, "glGetQueryObjectui64v");
            resolve_gl(g_gl.BlendColor, "glBlendColor");
            resolve_gl(g_gl.BindFragDataLocation, "glBindFragDataLocation");
            resolve_gl(g_gl.ClearBufferfv, "glClearBufferfv");
            resolve_gl(g_gl.ClearBufferiv, "glClearBufferiv");
            resolve_gl(g_gl.ClearBufferuiv, "glClearBufferuiv");
            resolve_gl(g_gl.ClearBufferfi, "glClearBufferfi");
            resolve_gl(g_gl.ColorMaski, "glColorMaski");
            resolve_gl(g_gl.Enablei, "glEnablei");
            resolve_gl(g_gl.Disablei, "glDisablei");
            resolve_gl(g_gl.IsEnabledi, "glIsEnabledi");
            resolve_gl(g_gl.BlendFunci, "glBlendFunci");
            resolve_gl(g_gl.BlendEquationi, "glBlendEquationi");
            resolve_gl(g_gl.BlendFuncSeparatei, "glBlendFuncSeparatei");
            resolve_gl(g_gl.BlendEquationSeparatei, "glBlendEquationSeparatei");
            resolve_gl(g_gl.ClampColor, "glClampColor");
            resolve_gl(g_gl.CompressedTexSubImage2D, "glCompressedTexSubImage2D");
            resolve_gl(g_gl.CompressedTexImage3D, "glCompressedTexImage3D");
            resolve_gl(g_gl.CompressedTexSubImage3D, "glCompressedTexSubImage3D");
            resolve_gl(g_gl.PatchParameteri, "glPatchParameteri");
            resolve_gl(g_gl.PatchParameterfv, "glPatchParameterfv");
            resolve_gl(g_gl.TexBuffer, "glTexBuffer");
            resolve_gl(g_gl.GetTexImage, "glGetTexImage");
            resolve_gl(g_gl.GetTexLevelParameteriv, "glGetTexLevelParameteriv");
            resolve_gl(g_gl.GetIntegeri_v, "glGetIntegeri_v");
            resolve_gl(g_gl.GetInteger64v, "glGetInteger64v");
            resolve_gl(g_gl.GetInteger64i_v, "glGetInteger64i_v");
            resolve_gl(g_gl.FramebufferTexture, "glFramebufferTexture");
            resolve_gl(g_gl.FramebufferTextureLayer, "glFramebufferTextureLayer");
            resolve_gl(g_gl.SamplerParameterf, "glSamplerParameterf");
            resolve_gl(g_gl.SamplerParameterfv, "glSamplerParameterfv");
            resolve_gl(g_gl.SamplerParameteriv, "glSamplerParameteriv");
            resolve_gl(g_gl.DrawElementsBaseVertex, "glDrawElementsBaseVertex");
            resolve_gl(g_gl.DrawRangeElements, "glDrawRangeElements");
            resolve_gl(g_gl.MultiDrawArrays, "glMultiDrawArrays");
            resolve_gl(g_gl.MultiDrawElements, "glMultiDrawElements");
            resolve_gl(g_gl.DetachShader, "glDetachShader");
            resolve_gl(g_gl.ValidateProgram, "glValidateProgram");
            resolve_gl(g_gl.GetActiveUniform, "glGetActiveUniform");
            resolve_gl(g_gl.GetActiveAttrib, "glGetActiveAttrib");
        if (g_gl.GetString != nullptr) {
            g_gl.initialized.store(true, std::memory_order_release);
        }
    }
    return &g_gl;
}

__attribute__((always_inline))
inline const gl_dispatch_table *ensure_gl_dispatch() {
    if (__builtin_expect(!g_gl.initialized.load(std::memory_order_acquire), 0)) {
        return ensure_gl_dispatch_slow();
    }
    return &g_gl;
}

/* --------------------------------------------------------------------------
 * Zero-AppKit-dependency NSOpenGLContext runtime bridge
 *
 * Cocoa OpenGL apps (Unigine Heaven 4.0, SDL2, GLFW, Blender) bind their
 * NSOpenGLContext to an NSView via -[NSOpenGLContext setView:] and notify
 * window resizes via -[NSOpenGLContext update]. Swizzling those selectors at
 * runtime via libobjc (without linking AppKit) attaches view.layer to our
 * IOSurface/PBO presenter and resizes the EGL pbuffer to match the view's
 * backing pixel dimensions (including Retina scale).
 * -------------------------------------------------------------------------- */

std::mutex g_nsgl_swizzle_mutex;
std::atomic<bool> g_nsgl_swizzled{false};
IMP g_orig_nsgl_setView = nullptr;
IMP g_orig_nsgl_update = nullptr;
IMP g_orig_nsgl_clearDrawable = nullptr;

void sync_zink_ctx_to_view(rdna4_gl_context_t *zctx, id view) {
    if (!zctx) {
        return;
    }
    if (!view) {
        if (zctx->present) {
            rdna4_gl_present_clear_drawable(zctx->present);
        }
        return;
    }
    auto set_wants_layer = reinterpret_cast<void (*)(id, SEL, BOOL)>(objc_msgSend);
    auto get_layer = reinterpret_cast<CALayer *(*)(id, SEL)>(objc_msgSend);
    if ([view respondsToSelector:@selector(setWantsLayer:)]) {
        set_wants_layer(view, @selector(setWantsLayer:), YES);
    }
    CALayer *layer = [view respondsToSelector:@selector(layer)] ? get_layer(view, @selector(layer)) : nil;
    if (layer != nil) {
        CGRect bounds = layer.bounds;
        /* Respect Apple's OpenGL HiDPI contract: legacy apps (e.g. Unigine Heaven 4.0)
         * leave wantsBestResolutionOpenGLSurface=NO and render at 1x point resolution;
         * only scale by layer.contentsScale when the NSView explicitly opted into Retina. */
        BOOL wants_hidpi = NO;
        SEL best_res_sel = sel_registerName("wantsBestResolutionOpenGLSurface");
        if ([view respondsToSelector:best_res_sel]) {
            auto get_best_res = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend);
            wants_hidpi = get_best_res(view, best_res_sel);
        }
        CGFloat scale = wants_hidpi ? layer.contentsScale : 1.0;
        if (scale <= 0.0) {
            scale = 1.0;
        }
        double pw = std::round(bounds.size.width * scale);
        double ph = std::round(bounds.size.height * scale);
        if (pw >= 1.0 && ph >= 1.0 && pw <= 16384.0 && ph <= 16384.0) {
            (void)rdna4_gl_resize_surface(zctx, static_cast<uint32_t>(pw), static_cast<uint32_t>(ph));
        }
        (void)rdna4_gl_attach_metal_layer(zctx, (__bridge void *)layer);
    }
}

void rdna4_nsgl_setView(id self, SEL _cmd, id view) {
    if (g_orig_nsgl_setView) {
        reinterpret_cast<void (*)(id, SEL, id)>(g_orig_nsgl_setView)(self, _cmd, view);
    }
    auto get_cgl = reinterpret_cast<CGLContextObj (*)(id, SEL)>(objc_msgSend);
    CGLContextObj cgl = [self respondsToSelector:@selector(CGLContextObj)]
                        ? get_cgl(self, @selector(CGLContextObj))
                        : nullptr;
    if (is_our_context(cgl)) {
        sync_zink_ctx_to_view(reinterpret_cast<rdna4_gl_context_t *>(cgl), view);
    }
}

void rdna4_nsgl_update(id self, SEL _cmd) {
    if (g_orig_nsgl_update) {
        reinterpret_cast<void (*)(id, SEL)>(g_orig_nsgl_update)(self, _cmd);
    }
    auto get_cgl = reinterpret_cast<CGLContextObj (*)(id, SEL)>(objc_msgSend);
    CGLContextObj cgl = [self respondsToSelector:@selector(CGLContextObj)]
                        ? get_cgl(self, @selector(CGLContextObj))
                        : nullptr;
    if (is_our_context(cgl)) {
        auto get_view = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend);
        id view = [self respondsToSelector:@selector(view)] ? get_view(self, @selector(view)) : nil;
        if (view != nil) {
            sync_zink_ctx_to_view(reinterpret_cast<rdna4_gl_context_t *>(cgl), view);
        }
    }
}

void rdna4_nsgl_clearDrawable(id self, SEL _cmd) {
    if (g_orig_nsgl_clearDrawable) {
        reinterpret_cast<void (*)(id, SEL)>(g_orig_nsgl_clearDrawable)(self, _cmd);
    }
    auto get_cgl = reinterpret_cast<CGLContextObj (*)(id, SEL)>(objc_msgSend);
    CGLContextObj cgl = [self respondsToSelector:@selector(CGLContextObj)]
                        ? get_cgl(self, @selector(CGLContextObj))
                        : nullptr;
    if (is_our_context(cgl)) {
        auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(cgl);
        if (zctx->present) {
            rdna4_gl_present_clear_drawable(zctx->present);
        }
    }
}

void ensure_nsgl_bridge_installed() {
    if (g_nsgl_swizzled.load(std::memory_order_acquire)) {
        return;
    }
    Class cls = objc_getClass("NSOpenGLContext");
    if (!cls) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_nsgl_swizzle_mutex);
    if (g_nsgl_swizzled.load(std::memory_order_relaxed)) {
        return;
    }
    if (Method m = class_getInstanceMethod(cls, @selector(setView:))) {
        g_orig_nsgl_setView = method_setImplementation(m, reinterpret_cast<IMP>(rdna4_nsgl_setView));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(update))) {
        g_orig_nsgl_update = method_setImplementation(m, reinterpret_cast<IMP>(rdna4_nsgl_update));
    }
    if (Method m = class_getInstanceMethod(cls, @selector(clearDrawable))) {
        g_orig_nsgl_clearDrawable = method_setImplementation(m, reinterpret_cast<IMP>(rdna4_nsgl_clearDrawable));
    }
    g_nsgl_swizzled.store(true, std::memory_order_release);
}

/* Atomic release helpers (avoid TOCTOU double-lookup between Destroy and Release) */
bool try_release_our_pixfmt(CGLPixelFormatObj pix) {
    rdna4_pixel_format *to_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        auto it = g_zink_pixfmts.find(static_cast<void *>(pix));
        if (it == g_zink_pixfmts.end()) {
            return false;
        }
        auto *pf = reinterpret_cast<rdna4_pixel_format *>(pix);
        if (pf->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            g_zink_pixfmts.erase(it);
            to_destroy = pf;
        }
    }
    if (to_destroy) {
        to_destroy->magic = 0;
        delete to_destroy;
    }
    return true;
}

void release_our_pixfmt_cb(void *pix) {
    if (pix) {
        (void)try_release_our_pixfmt(reinterpret_cast<CGLPixelFormatObj>(pix));
    }
}

bool try_release_our_context(CGLContextObj ctx) {
    rdna4_gl_context_t *to_destroy = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        auto it = g_zink_contexts.find(static_cast<void *>(ctx));
        if (it == g_zink_contexts.end()) {
            return false;
        }
        auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
        if (zctx->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            g_zink_contexts.erase(it);
            to_destroy = zctx;
        }
    }
    if (to_destroy) {
        rdna4_gl_destroy_context(to_destroy);
    }
    return true;
}

} /* anonymous namespace */

/* --------------------------------------------------------------------------
 * Interposed CGL Entry Points
 * -------------------------------------------------------------------------- */

static CGLError rdna4_CGLChoosePixelFormat(const CGLPixelFormatAttribute *attribs,
                                           CGLPixelFormatObj *pix,
                                           GLint *npix) {
    if (!is_zink_enabled()) {
        return CGLChoosePixelFormat(attribs, pix, npix);
    }
    if (!pix || !npix) {
        return kCGLBadAttribute;
    }

    auto *pf = new rdna4_pixel_format();
    pf->magic = kPixFmtMagic;
    pf->refcount.store(1, std::memory_order_relaxed);
    pf->color_bits = 32;
    pf->depth_bits = 24;
    pf->stencil_bits = 8;
    pf->samples = 1;
    pf->double_buffer = false;
    pf->core_profile = true;

    if (attribs) {
        for (size_t i = 0; attribs[i] != static_cast<CGLPixelFormatAttribute>(0); ++i) {
            switch (attribs[i]) {
                case kCGLPFAColorSize:
                    pf->color_bits = static_cast<uint32_t>(attribs[++i]);
                    break;
                case kCGLPFADepthSize:
                    pf->depth_bits = static_cast<uint32_t>(attribs[++i]);
                    break;
                case kCGLPFAStencilSize:
                    pf->stencil_bits = static_cast<uint32_t>(attribs[++i]);
                    break;
                case kCGLPFASamples:
                    pf->samples = static_cast<uint32_t>(attribs[++i]);
                    break;
                case kCGLPFADoubleBuffer:
                    pf->double_buffer = true;
                    break;
                case kCGLPFAOpenGLProfile:
                    pf->core_profile = (static_cast<uint32_t>(attribs[++i]) !=
                                        static_cast<uint32_t>(kCGLOGLPVersion_Legacy));
                    break;
                case kCGLPFAAccumSize:
                case kCGLPFAAuxBuffers:
                case kCGLPFAAlphaSize:
                case kCGLPFASampleBuffers:
                case kCGLPFARendererID:
                case kCGLPFADisplayMask:
                case kCGLPFAVirtualScreenCount:
                    ++i; /* skip argument value */
                    break;
                default:
                    break;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_zink_pixfmts.insert(pf);
    }

    *pix = reinterpret_cast<CGLPixelFormatObj>(pf);
    *npix = 1;
    return kCGLNoError;
}

static CGLPixelFormatObj rdna4_CGLRetainPixelFormat(CGLPixelFormatObj pix) {
    if (!pix) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (g_zink_pixfmts.find(static_cast<void *>(pix)) != g_zink_pixfmts.end()) {
            auto *pf = reinterpret_cast<rdna4_pixel_format *>(pix);
            pf->refcount.fetch_add(1, std::memory_order_relaxed);
            return pix;
        }
    }
    return CGLRetainPixelFormat(pix);
}

static void rdna4_CGLReleasePixelFormat(CGLPixelFormatObj pix) {
    if (!pix) {
        return;
    }
    if (try_release_our_pixfmt(pix)) {
        return;
    }
    CGLReleasePixelFormat(pix);
}

static GLuint rdna4_CGLGetPixelFormatRetainCount(CGLPixelFormatObj pix) {
    if (!pix) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (g_zink_pixfmts.find(static_cast<void *>(pix)) != g_zink_pixfmts.end()) {
            const auto *pf = reinterpret_cast<const rdna4_pixel_format *>(pix);
            return pf->refcount.load(std::memory_order_acquire);
        }
    }
    return CGLGetPixelFormatRetainCount(pix);
}

static CGLError rdna4_CGLDestroyPixelFormat(CGLPixelFormatObj pix) {
    if (!pix) {
        return kCGLBadPixelFormat;
    }
    if (try_release_our_pixfmt(pix)) {
        return kCGLNoError;
    }
    return CGLDestroyPixelFormat(pix);
}

static CGLError rdna4_CGLDescribePixelFormat(CGLPixelFormatObj pix,
                                             GLint pix_num,
                                             CGLPixelFormatAttribute attrib,
                                             GLint *value) {
    if (!is_our_pixfmt(pix)) {
        return CGLDescribePixelFormat(pix, pix_num, attrib, value);
    }
    if (!value) {
        return kCGLBadAttribute;
    }
    const auto *pf = reinterpret_cast<const rdna4_pixel_format *>(pix);
    switch (attrib) {
        case kCGLPFAColorSize:       *value = static_cast<GLint>(pf->color_bits); break;
        case kCGLPFADepthSize:       *value = static_cast<GLint>(pf->depth_bits); break;
        case kCGLPFAStencilSize:     *value = static_cast<GLint>(pf->stencil_bits); break;
        case kCGLPFASamples:         *value = static_cast<GLint>(pf->samples); break;
        case kCGLPFASampleBuffers:   *value = (pf->samples > 1) ? 1 : 0; break;
        case kCGLPFADoubleBuffer:    *value = pf->double_buffer ? 1 : 0; break;
        case kCGLPFAAccelerated:     *value = 1; break;
        case kCGLPFACompliant:       *value = 1; break;
        case kCGLPFARendererID:      *value = RDNA4_GL_RENDERER_ID; break;
        case kCGLPFAVirtualScreenCount: *value = 1; break;
        default:                     *value = 0; break;
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLCreateContext(CGLPixelFormatObj pix,
                                       CGLContextObj share,
                                       CGLContextObj *ctx) {
    if (!is_zink_enabled() && !is_our_pixfmt(pix)) {
        return CGLCreateContext(pix, share, ctx);
    }
    if (!ctx) {
        return kCGLBadContext;
    }

    ensure_nsgl_bridge_installed();

    uint32_t samples = 1;
    uint32_t depth_bits = 24;
    uint32_t stencil_bits = 8;
    bool core_profile = true;
    void *stored_pixfmt = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (pix && g_zink_pixfmts.find(static_cast<void *>(pix)) != g_zink_pixfmts.end()) {
            auto *pf = reinterpret_cast<rdna4_pixel_format *>(pix);
            samples = pf->samples;
            depth_bits = pf->depth_bits;
            stencil_bits = pf->stencil_bits;
            core_profile = pf->core_profile;
            pf->refcount.fetch_add(1, std::memory_order_relaxed);
            stored_pixfmt = static_cast<void *>(pix);
        }
    }

    rdna4_gl_context_t *share_zctx = nullptr;
    if (share && is_our_context(share)) {
        share_zctx = reinterpret_cast<rdna4_gl_context_t *>(share);
    }

    rdna4_gl_context_t *zctx = rdna4_gl_create_offscreen_context_ex(
        1600, 900, samples, depth_bits, stencil_bits, core_profile, share_zctx);
    if (!zctx) {
        if (stored_pixfmt) {
            release_our_pixfmt_cb(stored_pixfmt);
        }
        return kCGLBadAlloc;
    }
    zctx->cgl_pixel_format = stored_pixfmt;
    zctx->cgl_pixfmt_release = stored_pixfmt ? &release_our_pixfmt_cb : nullptr;

    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_zink_contexts.insert(zctx);
    }

    *ctx = reinterpret_cast<CGLContextObj>(zctx);
    return kCGLNoError;
}

static CGLContextObj rdna4_CGLRetainContext(CGLContextObj ctx) {
    if (!ctx) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (g_zink_contexts.find(static_cast<void *>(ctx)) != g_zink_contexts.end()) {
            auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
            zctx->refcount.fetch_add(1, std::memory_order_relaxed);
            return ctx;
        }
    }
    return CGLRetainContext(ctx);
}

static void rdna4_CGLReleaseContext(CGLContextObj ctx) {
    if (!ctx) {
        return;
    }
    if (try_release_our_context(ctx)) {
        return;
    }
    CGLReleaseContext(ctx);
}

static GLuint rdna4_CGLGetContextRetainCount(CGLContextObj ctx) {
    if (!ctx) {
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (g_zink_contexts.find(static_cast<void *>(ctx)) != g_zink_contexts.end()) {
            const auto *zctx = reinterpret_cast<const rdna4_gl_context_t *>(ctx);
            return zctx->refcount.load(std::memory_order_acquire);
        }
    }
    return CGLGetContextRetainCount(ctx);
}

static CGLError rdna4_CGLEnable(CGLContextObj ctx, CGLContextEnable pname) {
    if (!is_our_context(ctx)) {
        return CGLEnable(ctx, pname);
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLDisable(CGLContextObj ctx, CGLContextEnable pname) {
    if (!is_our_context(ctx)) {
        return CGLDisable(ctx, pname);
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLIsEnabled(CGLContextObj ctx, CGLContextEnable pname, GLint *enable) {
    if (!is_our_context(ctx)) {
        return CGLIsEnabled(ctx, pname, enable);
    }
    if (!enable) {
        return kCGLBadAttribute;
    }
    *enable = (pname == kCGLCEMPEngine) ? 1 : 0;
    return kCGLNoError;
}

static CGLError rdna4_CGLSetFullScreen(CGLContextObj ctx) {
    if (!is_our_context(ctx)) {
        return CGLSetFullScreen(ctx);
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLSetFullScreenOnDisplay(CGLContextObj ctx, GLuint display_mask) {
    if (!is_our_context(ctx)) {
        return CGLSetFullScreenOnDisplay(ctx, display_mask);
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLDestroyContext(CGLContextObj ctx) {
    if (!ctx) {
        return kCGLBadContext;
    }
    /* Per Apple CGL semantics, CGLDestroyContext decrements retain count via CGLReleaseContext */
    if (try_release_our_context(ctx)) {
        return kCGLNoError;
    }
    return CGLDestroyContext(ctx);
}

static CGLError rdna4_CGLSetParameter(CGLContextObj ctx, CGLContextParameter pname, const GLint *params) {
    if (!is_our_context_fast(ctx)) {
        return CGLSetParameter(ctx, pname, params);
    }
    if (!params) {
        return kCGLBadAttribute;
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    std::lock_guard<std::recursive_mutex> lock(zctx->cgl_lock);
    switch (pname) {
        case kCGLCPSwapInterval:
            zctx->swap_interval.store(params[0], std::memory_order_relaxed);
            break;
        case kCGLCPSurfaceOpacity:
            zctx->surface_opacity = params[0];
            break;
        case kCGLCPSurfaceOrder:
            zctx->surface_order = params[0];
            break;
        case kCGLCPSurfaceBackingSize:
            zctx->backing_size[0] = params[0];
            zctx->backing_size[1] = params[1];
            if (params[0] > 0 && params[1] > 0) {
                (void)rdna4_gl_resize_surface(zctx,
                                              static_cast<uint32_t>(params[0]),
                                              static_cast<uint32_t>(params[1]));
            }
            break;
        case kCGLCPSwapRectangle:
            zctx->swap_rect[0] = params[0];
            zctx->swap_rect[1] = params[1];
            zctx->swap_rect[2] = params[2];
            zctx->swap_rect[3] = params[3];
            break;
        default:
            break;
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLGetParameter(CGLContextObj ctx, CGLContextParameter pname, GLint *params) {
    if (!is_our_context_fast(ctx)) {
        return CGLGetParameter(ctx, pname, params);
    }
    if (!params) {
        return kCGLBadAttribute;
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    std::lock_guard<std::recursive_mutex> lock(zctx->cgl_lock);
    switch (pname) {
        case kCGLCPSwapInterval:
            params[0] = zctx->swap_interval.load(std::memory_order_relaxed);
            break;
        case kCGLCPSurfaceOpacity:
            params[0] = zctx->surface_opacity;
            break;
        case kCGLCPSurfaceOrder:
            params[0] = zctx->surface_order;
            break;
        case kCGLCPSurfaceBackingSize:
            params[0] = zctx->backing_size[0];
            params[1] = zctx->backing_size[1];
            break;
        case kCGLCPSwapRectangle:
            params[0] = zctx->swap_rect[0];
            params[1] = zctx->swap_rect[1];
            params[2] = zctx->swap_rect[2];
            params[3] = zctx->swap_rect[3];
            break;
        case kCGLCPCurrentRendererID:
            params[0] = RDNA4_GL_RENDERER_ID;
            break;
        case kCGLCPGPUVertexProcessing:
        case kCGLCPGPUFragmentProcessing:
            params[0] = 1;
            break;
        default:
            params[0] = 0;
            break;
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLLockContext(CGLContextObj ctx) {
    if (!is_our_context_fast(ctx)) {
        return CGLLockContext(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    zctx->cgl_lock.lock();
    return kCGLNoError;
}

static CGLError rdna4_CGLUnlockContext(CGLContextObj ctx) {
    if (!is_our_context_fast(ctx)) {
        return CGLUnlockContext(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    zctx->cgl_lock.unlock();
    return kCGLNoError;
}

static CGLError rdna4_CGLUpdateContext(CGLContextObj ctx) {
    if (!is_our_context(ctx)) {
        return CGLUpdateContext(ctx);
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLSetVirtualScreen(CGLContextObj ctx, GLint screen) {
    if (!is_our_context(ctx)) {
        return CGLSetVirtualScreen(ctx, screen);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    std::lock_guard<std::recursive_mutex> lock(zctx->cgl_lock);
    zctx->virtual_screen = screen;
    return kCGLNoError;
}

static CGLError rdna4_CGLGetVirtualScreen(CGLContextObj ctx, GLint *screen) {
    if (!is_our_context(ctx)) {
        return CGLGetVirtualScreen(ctx, screen);
    }
    if (!screen) {
        return kCGLBadAttribute;
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    std::lock_guard<std::recursive_mutex> lock(zctx->cgl_lock);
    *screen = zctx->virtual_screen;
    return kCGLNoError;
}

static CGLError rdna4_CGLClearDrawable(CGLContextObj ctx) {
    if (!is_our_context(ctx)) {
        return CGLClearDrawable(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    if (zctx->present) {
        rdna4_gl_present_clear_drawable(zctx->present);
    }
    return kCGLNoError;
}

static CGLPixelFormatObj rdna4_CGLGetPixelFormat(CGLContextObj ctx) {
    if (!is_our_context(ctx)) {
        return CGLGetPixelFormat(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    return reinterpret_cast<CGLPixelFormatObj>(zctx->cgl_pixel_format);
}

static CGLError rdna4_CGLTexImageIOSurface2D(CGLContextObj ctx, GLenum target,
                                             GLenum internal_format, GLsizei width, GLsizei height,
                                             GLenum format, GLenum type,
                                             IOSurfaceRef ioSurface, GLuint plane) {
    if (!is_our_context(ctx)) {
        return CGLTexImageIOSurface2D(ctx, target, internal_format, width, height,
                                      format, type, ioSurface, plane);
    }
    if (!ioSurface || width <= 0 || height <= 0) {
        return kCGLBadValue;
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    if (zctx->live_zink_active) {
        rdna4_gl_context_t *prev_ctx = rdna4_gl_get_thread_context();
        bool switched = false;
        if (prev_ctx != zctx) {
            if (rdna4_gl_make_current(zctx) != 0) {
                return kCGLBadContext;
            }
            switched = true;
        }
        const auto *gl = ensure_gl_dispatch();
        if (gl->TexImage2D && IOSurfaceLock(ioSurface, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
            void *base = IOSurfaceGetBaseAddressOfPlane(ioSurface, plane);
            size_t bpr = IOSurfaceGetBytesPerRowOfPlane(ioSurface, plane);
            size_t bpe = IOSurfaceGetBytesPerElementOfPlane(ioSurface, plane);
            if (!base) {
                base = IOSurfaceGetBaseAddress(ioSurface);
                bpr = IOSurfaceGetBytesPerRow(ioSurface);
                bpe = IOSurfaceGetBytesPerElement(ioSurface);
            }
            if (base) {
                GLint saved_pbo = 0, saved_row = 0, saved_skip_r = 0, saved_skip_p = 0, saved_align = 4;
                if (gl->GetIntegerv) {
                    gl->GetIntegerv(GL_PIXEL_UNPACK_BUFFER_BINDING, &saved_pbo);
                    gl->GetIntegerv(GL_UNPACK_ROW_LENGTH, &saved_row);
                    gl->GetIntegerv(GL_UNPACK_SKIP_ROWS, &saved_skip_r);
                    gl->GetIntegerv(GL_UNPACK_SKIP_PIXELS, &saved_skip_p);
                    gl->GetIntegerv(GL_UNPACK_ALIGNMENT, &saved_align);
                }
                if (gl->BindBuffer && saved_pbo != 0) {
                    gl->BindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
                }
                if (gl->PixelStorei) {
                    GLint row_pixels = (bpe > 0 && bpr >= static_cast<size_t>(width) * bpe && (bpr % bpe) == 0)
                                       ? static_cast<GLint>(bpr / bpe)
                                       : 0;
                    gl->PixelStorei(GL_UNPACK_ROW_LENGTH, row_pixels);
                    gl->PixelStorei(GL_UNPACK_SKIP_ROWS, 0);
                    gl->PixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
                    gl->PixelStorei(GL_UNPACK_ALIGNMENT, 1);
                }

                GLenum tex_target = (target == GL_TEXTURE_RECTANGLE) ? GL_TEXTURE_2D : target;
                gl->TexImage2D(tex_target, 0, static_cast<GLint>(internal_format),
                               width, height, 0, format, type, base);

                if (gl->PixelStorei) {
                    gl->PixelStorei(GL_UNPACK_ROW_LENGTH, saved_row);
                    gl->PixelStorei(GL_UNPACK_SKIP_ROWS, saved_skip_r);
                    gl->PixelStorei(GL_UNPACK_SKIP_PIXELS, saved_skip_p);
                    gl->PixelStorei(GL_UNPACK_ALIGNMENT, saved_align);
                }
                if (gl->BindBuffer && saved_pbo != 0) {
                    gl->BindBuffer(GL_PIXEL_UNPACK_BUFFER, static_cast<GLuint>(saved_pbo));
                }
            }
            IOSurfaceUnlock(ioSurface, kIOSurfaceLockReadOnly, nullptr);
        }
        if (switched) {
            (void)rdna4_gl_make_current(prev_ctx);
        }
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLSetCurrentContext(CGLContextObj ctx) {
    if (ctx == nullptr) {
        if (rdna4_gl_get_thread_context() != nullptr) {
            rdna4_gl_make_current(nullptr);
            return kCGLNoError;
        }
        return CGLSetCurrentContext(nullptr);
    }
    if (!is_our_context(ctx)) {
        if (rdna4_gl_get_thread_context() != nullptr) {
            rdna4_gl_make_current(nullptr);
        }
        return CGLSetCurrentContext(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    return (rdna4_gl_make_current(zctx) == 0) ? kCGLNoError : kCGLBadContext;
}

static CGLContextObj rdna4_CGLGetCurrentContext(void) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (zctx) {
        return reinterpret_cast<CGLContextObj>(zctx);
    }
    return CGLGetCurrentContext();
}

static CGLError rdna4_CGLFlushDrawable(CGLContextObj ctx) {
    if (!is_our_context_fast(ctx)) {
        return CGLFlushDrawable(ctx);
    }
    auto *zctx = reinterpret_cast<rdna4_gl_context_t *>(ctx);
    return (rdna4_gl_flush_present(zctx) == 0) ? kCGLNoError : kCGLBadDrawable;
}

static CGLError rdna4_CGLQueryRendererInfo(GLuint display_mask,
                                           CGLRendererInfoObj *rend,
                                           GLint *nrend) {
    if (!is_zink_enabled()) {
        return CGLQueryRendererInfo(display_mask, rend, nrend);
    }
    if (!rend || !nrend) {
        return kCGLBadAttribute;
    }

    auto *ri = new rdna4_renderer_info();
    ri->magic = kRendInfoMagic;
    ri->renderer_id = RDNA4_GL_RENDERER_ID;
    ri->vram_mb = static_cast<GLint>(RDNA4_GL_VRAM_MB);
    ri->max_samples = 8;

    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_zink_rendinfos.insert(ri);
    }

    *rend = reinterpret_cast<CGLRendererInfoObj>(ri);
    *nrend = 1;
    return kCGLNoError;
}

static CGLError rdna4_CGLDescribeRenderer(CGLRendererInfoObj rend,
                                          GLint rend_num,
                                          CGLRendererProperty prop,
                                          GLint *value) {
    if (!is_our_rendinfo(rend)) {
        return CGLDescribeRenderer(rend, rend_num, prop, value);
    }
    if (!value || rend_num != 0) {
        return kCGLBadProperty;
    }
    const auto *ri = reinterpret_cast<const rdna4_renderer_info *>(rend);
    switch (prop) {
        case kCGLRPRendererID:             *value = ri->renderer_id; break;
        case kCGLRPAccelerated:            *value = 1; break;
        case kCGLRPOnline:                 *value = 1; break;
        case kCGLRPCompliant:              *value = 1; break;
        case kCGLRPRendererCount:          *value = 1; break;
        case kCGLRPVideoMemoryMegabytes:   *value = ri->vram_mb; break;
        case kCGLRPTextureMemoryMegabytes: *value = ri->vram_mb; break;
        case kCGLRPSampleModes:            *value = kCGLMultisampleBit; break;
        case kCGLRPSampleAlpha:            *value = 1; break;
        case kCGLRPMaxSampleBuffers:       *value = 1; break;
        case kCGLRPMaxSamples:             *value = ri->max_samples; break;
        case kCGLRPDepthModes:             *value = kCGL24Bit | kCGL32Bit; break;
        case kCGLRPStencilModes:           *value = kCGL8Bit; break;
        case kCGLRPBufferModes:            *value = kCGLSingleBufferBit | kCGLDoubleBufferBit; break;
        default:                           *value = 0; break;
    }
    return kCGLNoError;
}

static CGLError rdna4_CGLDestroyRendererInfo(CGLRendererInfoObj rend) {
    if (!is_our_rendinfo(rend)) {
        return CGLDestroyRendererInfo(rend);
    }
    auto *ri = reinterpret_cast<rdna4_renderer_info *>(rend);
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_zink_rendinfos.erase(ri);
    }
    ri->magic = 0;
    delete ri;
    return kCGLNoError;
}

/* --------------------------------------------------------------------------
 * Interposed Core OpenGL 4.1 / 4.6 Entry Points
 * -------------------------------------------------------------------------- */

static const GLubyte *rdna4_glGetString(GLenum name) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (!zctx) {
        return glGetString(name);
    }
    if (name == GL_RENDERER) {
        return reinterpret_cast<const GLubyte *>(RDNA4_GL_RENDERER_NAME);
    }
    if (name == GL_VENDOR) {
        return reinterpret_cast<const GLubyte *>(RDNA4_GL_VENDOR_NAME);
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->GetString) {
            const GLubyte *s = gl->GetString(name);
            if (s || (name != GL_VERSION && name != GL_SHADING_LANGUAGE_VERSION)) {
                return s;
            }
        }
    }
    if (name == GL_VERSION) {
        return reinterpret_cast<const GLubyte *>(zctx->live_version);
    }
    if (name == GL_SHADING_LANGUAGE_VERSION) {
        return reinterpret_cast<const GLubyte *>(zctx->live_glsl_version);
    }
    return nullptr;
}

static const GLubyte *rdna4_glGetStringi(GLenum name, GLuint index) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (!zctx) {
        return glGetStringi(name, index);
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->GetStringi) {
            return gl->GetStringi(name, index);
        }
    }
    return nullptr;
}

static void rdna4_glGetIntegerv(GLenum pname, GLint *params) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (!zctx) {
        glGetIntegerv(pname, params);
        return;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->GetIntegerv) {
            gl->GetIntegerv(pname, params);
            return;
        }
    }
    if (!params) {
        return;
    }
    switch (pname) {
        case GL_MAJOR_VERSION: *params = static_cast<GLint>(zctx->gl_major); break;
        case GL_MINOR_VERSION: *params = static_cast<GLint>(zctx->gl_minor); break;
        case GL_MAX_SAMPLES:   *params = 8; break;
        case GL_MAX_TEXTURE_SIZE: *params = 16384; break;
        case GL_NUM_EXTENSIONS: *params = 0; break;
        default: *params = 0; break;
    }
}

static GLenum rdna4_glGetError(void) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (!zctx) {
        return glGetError();
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->GetError) {
            return gl->GetError();
        }
    }
    GLenum err = zctx->last_gl_error;
    zctx->last_gl_error = GL_NO_ERROR;
    return err;
}

#define RDNA4_GL_VOID_FWD(fn_name, field, params_decl, args_pass)       \
    static void rdna4_##fn_name params_decl {                           \
        rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();      \
        if (!zctx) {                                                    \
            fn_name args_pass;                                          \
            return;                                                     \
        }                                                               \
        if (zctx->live_zink_active) {                                   \
            const auto *gl = ensure_gl_dispatch();                      \
            if (gl->field) {                                            \
                gl->field args_pass;                                    \
            }                                                           \
        }                                                               \
    }

#define RDNA4_GL_RET_FWD(ret_ty, fn_name, field, params_decl, args_pass, fallback_val) \
    static ret_ty rdna4_##fn_name params_decl {                                        \
        rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();                     \
        if (!zctx) {                                                                   \
            return fn_name args_pass;                                                  \
        }                                                                              \
        if (zctx->live_zink_active) {                                                  \
            const auto *gl = ensure_gl_dispatch();                                     \
            if (gl->field) {                                                           \
                return gl->field args_pass;                                            \
            }                                                                          \
        }                                                                              \
        return (fallback_val);                                                         \
    }

RDNA4_GL_VOID_FWD(glViewport, Viewport, (GLint x, GLint y, GLsizei w, GLsizei h), (x, y, w, h))
RDNA4_GL_VOID_FWD(glScissor, Scissor, (GLint x, GLint y, GLsizei w, GLsizei h), (x, y, w, h))
RDNA4_GL_VOID_FWD(glClearColor, ClearColor, (GLfloat r, GLfloat g, GLfloat b, GLfloat a), (r, g, b, a))
RDNA4_GL_VOID_FWD(glClearDepth, ClearDepth, (GLdouble d), (d))
RDNA4_GL_VOID_FWD(glClear, Clear, (GLbitfield mask), (mask))
RDNA4_GL_VOID_FWD(glFlush, Flush, (void), ())
RDNA4_GL_VOID_FWD(glFinish, Finish, (void), ())
static void rdna4_glEnable(GLenum cap) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glEnable(cap);
        return;
    }
    if (cap == GL_SCISSOR_TEST) {
        zctx->shadow_scissor_enabled = true;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->Enable) {
            gl->Enable(cap);
        }
    }
}

static void rdna4_glDisable(GLenum cap) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDisable(cap);
        return;
    }
    if (cap == GL_SCISSOR_TEST) {
        zctx->shadow_scissor_enabled = false;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->Disable) {
            gl->Disable(cap);
        }
    }
}
RDNA4_GL_VOID_FWD(glBlendFunc, BlendFunc, (GLenum s, GLenum d), (s, d))
RDNA4_GL_VOID_FWD(glDepthFunc, DepthFunc, (GLenum f), (f))
RDNA4_GL_VOID_FWD(glCullFace, CullFace, (GLenum m), (m))

RDNA4_GL_VOID_FWD(glGenBuffers, GenBuffers, (GLsizei n, GLuint *b), (n, b))

static void rdna4_glDeleteBuffers(GLsizei n, const GLuint *buffers) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDeleteBuffers(n, buffers);
        return;
    }
    if (n > 0 && buffers && zctx->shadow_pack_pbo != 0) {
        const uint32_t bound = zctx->shadow_pack_pbo;
        for (GLsizei i = 0; i < n; ++i) {
            if (buffers[i] == bound) {
                zctx->shadow_pack_pbo = 0;
                break;
            }
        }
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DeleteBuffers) {
            gl->DeleteBuffers(n, buffers);
        }
    }
}

static void rdna4_glBindBuffer(GLenum target, GLuint buffer) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glBindBuffer(target, buffer);
        return;
    }
    if (target == GL_PIXEL_PACK_BUFFER) {
        zctx->shadow_pack_pbo = buffer;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->BindBuffer) {
            gl->BindBuffer(target, buffer);
        }
    }
}
RDNA4_GL_VOID_FWD(glBufferData, BufferData, (GLenum t, GLsizeiptr s, const void *d, GLenum u), (t, s, d, u))
RDNA4_GL_VOID_FWD(glBufferSubData, BufferSubData, (GLenum t, GLintptr o, GLsizeiptr s, const void *d), (t, o, s, d))

RDNA4_GL_VOID_FWD(glGenVertexArrays, GenVertexArrays, (GLsizei n, GLuint *a), (n, a))
RDNA4_GL_VOID_FWD(glDeleteVertexArrays, DeleteVertexArrays, (GLsizei n, const GLuint *a), (n, a))
RDNA4_GL_VOID_FWD(glBindVertexArray, BindVertexArray, (GLuint a), (a))
RDNA4_GL_VOID_FWD(glEnableVertexAttribArray, EnableVertexAttribArray, (GLuint i), (i))
RDNA4_GL_VOID_FWD(glVertexAttribPointer, VertexAttribPointer,
                  (GLuint i, GLint s, GLenum t, GLboolean n, GLsizei st, const void *p),
                  (i, s, t, n, st, p))

RDNA4_GL_RET_FWD(GLuint, glCreateShader, CreateShader, (GLenum t), (t), 0u)
RDNA4_GL_VOID_FWD(glShaderSource, ShaderSource,
                  (GLuint s, GLsizei c, const GLchar *const *str, const GLint *len),
                  (s, c, str, len))
RDNA4_GL_VOID_FWD(glCompileShader, CompileShader, (GLuint s), (s))
RDNA4_GL_VOID_FWD(glGetShaderiv, GetShaderiv, (GLuint s, GLenum p, GLint *v), (s, p, v))
RDNA4_GL_VOID_FWD(glGetShaderInfoLog, GetShaderInfoLog,
                  (GLuint s, GLsizei max_len, GLsizei *len, GLchar *log),
                  (s, max_len, len, log))
RDNA4_GL_VOID_FWD(glDeleteShader, DeleteShader, (GLuint s), (s))

RDNA4_GL_RET_FWD(GLuint, glCreateProgram, CreateProgram, (void), (), 0u)
RDNA4_GL_VOID_FWD(glAttachShader, AttachShader, (GLuint p, GLuint s), (p, s))
RDNA4_GL_VOID_FWD(glLinkProgram, LinkProgram, (GLuint p), (p))
RDNA4_GL_VOID_FWD(glGetProgramiv, GetProgramiv, (GLuint p, GLenum pn, GLint *v), (p, pn, v))
RDNA4_GL_VOID_FWD(glGetProgramInfoLog, GetProgramInfoLog,
                  (GLuint p, GLsizei max_len, GLsizei *len, GLchar *log),
                  (p, max_len, len, log))
RDNA4_GL_VOID_FWD(glUseProgram, UseProgram, (GLuint p), (p))
RDNA4_GL_VOID_FWD(glDeleteProgram, DeleteProgram, (GLuint p), (p))
RDNA4_GL_RET_FWD(GLint, glGetUniformLocation, GetUniformLocation, (GLuint p, const GLchar *n), (p, n), -1)
RDNA4_GL_VOID_FWD(glUniform1i, Uniform1i, (GLint l, GLint v), (l, v))
RDNA4_GL_VOID_FWD(glUniform1f, Uniform1f, (GLint l, GLfloat v), (l, v))
RDNA4_GL_VOID_FWD(glUniformMatrix4fv, UniformMatrix4fv,
                  (GLint l, GLsizei c, GLboolean tr, const GLfloat *v),
                  (l, c, tr, v))

RDNA4_GL_VOID_FWD(glGenTextures, GenTextures, (GLsizei n, GLuint *t), (n, t))
RDNA4_GL_VOID_FWD(glDeleteTextures, DeleteTextures, (GLsizei n, const GLuint *t), (n, t))
RDNA4_GL_VOID_FWD(glBindTexture, BindTexture, (GLenum tgt, GLuint t), (tgt, t))
RDNA4_GL_VOID_FWD(glTexImage2D, TexImage2D,
                  (GLenum tgt, GLint lvl, GLint ifmt, GLsizei w, GLsizei h, GLint b, GLenum fmt, GLenum ty, const void *d),
                  (tgt, lvl, ifmt, w, h, b, fmt, ty, d))
RDNA4_GL_VOID_FWD(glTexParameteri, TexParameteri, (GLenum tgt, GLenum pn, GLint p), (tgt, pn, p))
RDNA4_GL_VOID_FWD(glActiveTexture, ActiveTexture, (GLenum u), (u))

RDNA4_GL_VOID_FWD(glGenFramebuffers, GenFramebuffers, (GLsizei n, GLuint *f), (n, f))

static void rdna4_glDeleteFramebuffers(GLsizei n, const GLuint *framebuffers) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDeleteFramebuffers(n, framebuffers);
        return;
    }
    if (n > 0 && framebuffers && (zctx->shadow_read_fbo != 0 || zctx->shadow_draw_fbo != 0)) {
        for (GLsizei i = 0; i < n; ++i) {
            const GLuint id = framebuffers[i];
            if (id != 0) {
                if (zctx->shadow_read_fbo == id) {
                    zctx->shadow_read_fbo = 0;
                }
                if (zctx->shadow_draw_fbo == id) {
                    zctx->shadow_draw_fbo = 0;
                }
            }
        }
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DeleteFramebuffers) {
            gl->DeleteFramebuffers(n, framebuffers);
        }
    }
}

static void rdna4_glBindFramebuffer(GLenum target, GLuint framebuffer) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glBindFramebuffer(target, framebuffer);
        return;
    }
    if (target == GL_FRAMEBUFFER) {
        zctx->shadow_read_fbo = framebuffer;
        zctx->shadow_draw_fbo = framebuffer;
    } else if (target == GL_READ_FRAMEBUFFER) {
        zctx->shadow_read_fbo = framebuffer;
    } else if (target == GL_DRAW_FRAMEBUFFER) {
        zctx->shadow_draw_fbo = framebuffer;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->BindFramebuffer) {
            gl->BindFramebuffer(target, framebuffer);
        }
    }
}
RDNA4_GL_VOID_FWD(glFramebufferTexture2D, FramebufferTexture2D,
                  (GLenum tgt, GLenum att, GLenum textgt, GLuint tex, GLint lvl),
                  (tgt, att, textgt, tex, lvl))
RDNA4_GL_RET_FWD(GLenum, glCheckFramebufferStatus, CheckFramebufferStatus,
                 (GLenum tgt), (tgt), GL_FRAMEBUFFER_COMPLETE)
RDNA4_GL_VOID_FWD(glBlitFramebuffer, BlitFramebuffer,
                  (GLint sx0, GLint sy0, GLint sx1, GLint sy1, GLint dx0, GLint dy0, GLint dx1, GLint dy1, GLbitfield m, GLenum f),
                  (sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, m, f))

static inline void record_draw_call(rdna4_gl_context_t *zctx) {
    /* A GL context is bound to at most one thread at a time; plain relaxed load+store
     * avoids x86_64 LOCK XADD bus-lock overhead on hot draw loops while staying data-race free. */
    uint64_t n = zctx->draw_calls.load(std::memory_order_relaxed);
    zctx->draw_calls.store(n + 1u, std::memory_order_relaxed);
}

static void rdna4_glDrawArrays(GLenum mode, GLint first, GLsizei count) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDrawArrays(mode, first, count);
        return;
    }
    record_draw_call(zctx);
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DrawArrays) {
            gl->DrawArrays(mode, first, count);
        }
    }
}

static void rdna4_glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDrawElements(mode, count, type, indices);
        return;
    }
    record_draw_call(zctx);
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DrawElements) {
            gl->DrawElements(mode, count, type, indices);
        }
    }
}

static void rdna4_glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei instancecount) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDrawArraysInstanced(mode, first, count, instancecount);
        return;
    }
    record_draw_call(zctx);
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DrawArraysInstanced) {
            gl->DrawArraysInstanced(mode, first, count, instancecount);
        }
    }
}

static void rdna4_glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type,
                                          const void *indices, GLsizei instancecount) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDrawElementsInstanced(mode, count, type, indices, instancecount);
        return;
    }
    record_draw_call(zctx);
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->DrawElementsInstanced) {
            gl->DrawElementsInstanced(mode, count, type, indices, instancecount);
        }
    }
}

/* Expanded OpenGL 3.3 - 4.1 Core Interposed Wrappers */
RDNA4_GL_VOID_FWD(glUniform2i, Uniform2i, (GLint l, GLint v0, GLint v1), (l, v0, v1))
RDNA4_GL_VOID_FWD(glUniform3i, Uniform3i, (GLint l, GLint v0, GLint v1, GLint v2), (l, v0, v1, v2))
RDNA4_GL_VOID_FWD(glUniform4i, Uniform4i, (GLint l, GLint v0, GLint v1, GLint v2, GLint v3), (l, v0, v1, v2, v3))
RDNA4_GL_VOID_FWD(glUniform2f, Uniform2f, (GLint l, GLfloat v0, GLfloat v1), (l, v0, v1))
RDNA4_GL_VOID_FWD(glUniform3f, Uniform3f, (GLint l, GLfloat v0, GLfloat v1, GLfloat v2), (l, v0, v1, v2))
RDNA4_GL_VOID_FWD(glUniform4f, Uniform4f, (GLint l, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3), (l, v0, v1, v2, v3))
RDNA4_GL_VOID_FWD(glUniform1fv, Uniform1fv, (GLint l, GLsizei c, const GLfloat *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform2fv, Uniform2fv, (GLint l, GLsizei c, const GLfloat *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform3fv, Uniform3fv, (GLint l, GLsizei c, const GLfloat *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform4fv, Uniform4fv, (GLint l, GLsizei c, const GLfloat *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform1iv, Uniform1iv, (GLint l, GLsizei c, const GLint *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform2iv, Uniform2iv, (GLint l, GLsizei c, const GLint *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform3iv, Uniform3iv, (GLint l, GLsizei c, const GLint *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform4iv, Uniform4iv, (GLint l, GLsizei c, const GLint *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniform1ui, Uniform1ui, (GLint l, GLuint v), (l, v))
RDNA4_GL_VOID_FWD(glUniform1uiv, Uniform1uiv, (GLint l, GLsizei c, const GLuint *v), (l, c, v))
RDNA4_GL_VOID_FWD(glUniformMatrix2fv, UniformMatrix2fv, (GLint l, GLsizei c, GLboolean tr, const GLfloat *v), (l, c, tr, v))
RDNA4_GL_VOID_FWD(glUniformMatrix3fv, UniformMatrix3fv, (GLint l, GLsizei c, GLboolean tr, const GLfloat *v), (l, c, tr, v))

RDNA4_GL_VOID_FWD(glTexSubImage2D, TexSubImage2D,
                  (GLenum tgt, GLint lvl, GLint xo, GLint yo, GLsizei w, GLsizei h, GLenum fmt, GLenum ty, const void *d),
                  (tgt, lvl, xo, yo, w, h, fmt, ty, d))
RDNA4_GL_VOID_FWD(glGenerateMipmap, GenerateMipmap, (GLenum tgt), (tgt))
static inline void shadow_update_pack_store(rdna4_gl_context_t *zctx, GLenum pname, int32_t param) {
    switch (pname) {
        case GL_PACK_ROW_LENGTH:
            if (param >= 0) {
                zctx->shadow_pack_row_length = param;
            }
            break;
        case GL_PACK_SKIP_ROWS:
            if (param >= 0) {
                zctx->shadow_pack_skip_rows = param;
            }
            break;
        case GL_PACK_SKIP_PIXELS:
            if (param >= 0) {
                zctx->shadow_pack_skip_pixels = param;
            }
            break;
        case GL_PACK_ALIGNMENT:
            if (param == 1 || param == 2 || param == 4 || param == 8) {
                zctx->shadow_pack_alignment = param;
            }
            break;
        default:
            break;
    }
}

static void rdna4_glPixelStorei(GLenum pname, GLint param) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glPixelStorei(pname, param);
        return;
    }
    shadow_update_pack_store(zctx, pname, param);
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->PixelStorei) {
            gl->PixelStorei(pname, param);
        }
    }
}

static void rdna4_glPixelStoref(GLenum pname, GLfloat param) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glPixelStoref(pname, param);
        return;
    }
    shadow_update_pack_store(zctx, pname, static_cast<int32_t>(std::lround(param)));
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->PixelStoref) {
            gl->PixelStoref(pname, param);
        }
    }
}

static void rdna4_glPopClientAttrib(void) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (zctx) {
        zctx->shadow_pack_dirty = true;
        if (zctx->live_zink_active) {
            const auto *gl = ensure_gl_dispatch();
            if (gl->PopClientAttrib) {
                gl->PopClientAttrib();
            }
        }
    }
}

static void rdna4_glPopAttrib(void) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (zctx) {
        zctx->shadow_pack_dirty = true;
        if (zctx->live_zink_active) {
            const auto *gl = ensure_gl_dispatch();
            if (gl->PopAttrib) {
                gl->PopAttrib();
            }
        }
    }
}
RDNA4_GL_RET_FWD(void *, glMapBufferRange, MapBufferRange,
                 (GLenum tgt, GLintptr off, GLsizeiptr len, GLbitfield acc),
                 (tgt, off, len, acc), nullptr)
RDNA4_GL_RET_FWD(void *, glMapBuffer, MapBuffer, (GLenum tgt, GLenum acc), (tgt, acc), nullptr)
RDNA4_GL_RET_FWD(GLboolean, glUnmapBuffer, UnmapBuffer, (GLenum tgt), (tgt), GL_FALSE)
RDNA4_GL_VOID_FWD(glCopyBufferSubData, CopyBufferSubData,
                  (GLenum rt, GLenum wt, GLintptr ro, GLintptr wo, GLsizeiptr sz),
                  (rt, wt, ro, wo, sz))

RDNA4_GL_VOID_FWD(glVertexAttribIPointer, VertexAttribIPointer,
                  (GLuint i, GLint s, GLenum t, GLsizei st, const void *p),
                  (i, s, t, st, p))
RDNA4_GL_VOID_FWD(glVertexAttribDivisor, VertexAttribDivisor, (GLuint i, GLuint d), (i, d))
RDNA4_GL_VOID_FWD(glDisableVertexAttribArray, DisableVertexAttribArray, (GLuint i), (i))
RDNA4_GL_RET_FWD(GLint, glGetAttribLocation, GetAttribLocation, (GLuint p, const GLchar *n), (p, n), -1)
RDNA4_GL_VOID_FWD(glBindAttribLocation, BindAttribLocation, (GLuint p, GLuint i, const GLchar *n), (p, i, n))
RDNA4_GL_RET_FWD(GLuint, glGetUniformBlockIndex, GetUniformBlockIndex,
                 (GLuint p, const GLchar *n), (p, n), GL_INVALID_INDEX)
RDNA4_GL_VOID_FWD(glUniformBlockBinding, UniformBlockBinding, (GLuint p, GLuint bi, GLuint bp), (p, bi, bp))

RDNA4_GL_VOID_FWD(glGenRenderbuffers, GenRenderbuffers, (GLsizei n, GLuint *r), (n, r))
RDNA4_GL_VOID_FWD(glDeleteRenderbuffers, DeleteRenderbuffers, (GLsizei n, const GLuint *r), (n, r))
RDNA4_GL_VOID_FWD(glBindRenderbuffer, BindRenderbuffer, (GLenum tgt, GLuint r), (tgt, r))
RDNA4_GL_VOID_FWD(glRenderbufferStorage, RenderbufferStorage,
                  (GLenum tgt, GLenum ifmt, GLsizei w, GLsizei h), (tgt, ifmt, w, h))
RDNA4_GL_VOID_FWD(glRenderbufferStorageMultisample, RenderbufferStorageMultisample,
                  (GLenum tgt, GLsizei s, GLenum ifmt, GLsizei w, GLsizei h), (tgt, s, ifmt, w, h))
RDNA4_GL_VOID_FWD(glFramebufferRenderbuffer, FramebufferRenderbuffer,
                  (GLenum tgt, GLenum att, GLenum rbtgt, GLuint rb), (tgt, att, rbtgt, rb))
RDNA4_GL_VOID_FWD(glDrawBuffers, DrawBuffers, (GLsizei n, const GLenum *b), (n, b))
RDNA4_GL_VOID_FWD(glReadPixels, ReadPixels,
                  (GLint x, GLint y, GLsizei w, GLsizei h, GLenum fmt, GLenum ty, void *p),
                  (x, y, w, h, fmt, ty, p))
RDNA4_GL_VOID_FWD(glReadBuffer, ReadBuffer, (GLenum m), (m))
RDNA4_GL_VOID_FWD(glDrawBuffer, DrawBuffer, (GLenum m), (m))

RDNA4_GL_VOID_FWD(glDepthMask, DepthMask, (GLboolean f), (f))
RDNA4_GL_VOID_FWD(glColorMask, ColorMask, (GLboolean r, GLboolean g, GLboolean b, GLboolean a), (r, g, b, a))
RDNA4_GL_VOID_FWD(glBlendFuncSeparate, BlendFuncSeparate,
                  (GLenum sr, GLenum dr, GLenum sa, GLenum da), (sr, dr, sa, da))
RDNA4_GL_VOID_FWD(glBlendEquation, BlendEquation, (GLenum m), (m))
RDNA4_GL_VOID_FWD(glBlendEquationSeparate, BlendEquationSeparate, (GLenum mr, GLenum ma), (mr, ma))
RDNA4_GL_VOID_FWD(glPolygonMode, PolygonMode, (GLenum f, GLenum m), (f, m))
RDNA4_GL_VOID_FWD(glFrontFace, FrontFace, (GLenum m), (m))
RDNA4_GL_VOID_FWD(glLineWidth, LineWidth, (GLfloat w), (w))
RDNA4_GL_VOID_FWD(glStencilFunc, StencilFunc, (GLenum f, GLint r, GLuint m), (f, r, m))
RDNA4_GL_VOID_FWD(glStencilOp, StencilOp, (GLenum s, GLenum dp, GLenum dpp), (s, dp, dpp))
RDNA4_GL_VOID_FWD(glStencilMask, StencilMask, (GLuint m), (m))
RDNA4_GL_VOID_FWD(glClearStencil, ClearStencil, (GLint s), (s))
RDNA4_GL_VOID_FWD(glGetFloatv, GetFloatv, (GLenum pn, GLfloat *d), (pn, d))
RDNA4_GL_VOID_FWD(glGetBooleanv, GetBooleanv, (GLenum pn, GLboolean *d), (pn, d))
RDNA4_GL_RET_FWD(GLboolean, glIsEnabled, IsEnabled, (GLenum cap), (cap), GL_FALSE)

RDNA4_GL_VOID_FWD(glBindBufferBase, BindBufferBase, (GLenum tgt, GLuint idx, GLuint buf), (tgt, idx, buf))
RDNA4_GL_VOID_FWD(glBindBufferRange, BindBufferRange,
                  (GLenum tgt, GLuint idx, GLuint buf, GLintptr off, GLsizeiptr sz),
                  (tgt, idx, buf, off, sz))
RDNA4_GL_RET_FWD(GLsync, glFenceSync, FenceSync, (GLenum cond, GLbitfield fl), (cond, fl), nullptr)
RDNA4_GL_RET_FWD(GLenum, glClientWaitSync, ClientWaitSync,
                 (GLsync s, GLbitfield fl, GLuint64 to), (s, fl, to), GL_WAIT_FAILED)
RDNA4_GL_VOID_FWD(glWaitSync, WaitSync, (GLsync s, GLbitfield fl, GLuint64 to), (s, fl, to))
RDNA4_GL_VOID_FWD(glDeleteSync, DeleteSync, (GLsync s), (s))

RDNA4_GL_VOID_FWD(glTexParameterf, TexParameterf, (GLenum tgt, GLenum pn, GLfloat p), (tgt, pn, p))
RDNA4_GL_VOID_FWD(glTexParameterfv, TexParameterfv, (GLenum tgt, GLenum pn, const GLfloat *p), (tgt, pn, p))
RDNA4_GL_VOID_FWD(glTexImage3D, TexImage3D,
                  (GLenum tgt, GLint lvl, GLint ifmt, GLsizei w, GLsizei h, GLsizei d, GLint b, GLenum fmt, GLenum ty, const void *p),
                  (tgt, lvl, ifmt, w, h, d, b, fmt, ty, p))
RDNA4_GL_VOID_FWD(glTexSubImage3D, TexSubImage3D,
                  (GLenum tgt, GLint lvl, GLint xo, GLint yo, GLint zo, GLsizei w, GLsizei h, GLsizei d, GLenum fmt, GLenum ty, const void *p),
                  (tgt, lvl, xo, yo, zo, w, h, d, fmt, ty, p))
RDNA4_GL_VOID_FWD(glTexImage2DMultisample, TexImage2DMultisample,
                  (GLenum tgt, GLsizei s, GLenum ifmt, GLsizei w, GLsizei h, GLboolean fl),
                  (tgt, s, ifmt, w, h, fl))
RDNA4_GL_VOID_FWD(glCompressedTexImage2D, CompressedTexImage2D,
                  (GLenum tgt, GLint lvl, GLenum ifmt, GLsizei w, GLsizei h, GLint b, GLsizei sz, const void *d),
                  (tgt, lvl, ifmt, w, h, b, sz, d))
RDNA4_GL_VOID_FWD(glCopyTexSubImage2D, CopyTexSubImage2D,
                  (GLenum tgt, GLint lvl, GLint xo, GLint yo, GLint x, GLint y, GLsizei w, GLsizei h),
                  (tgt, lvl, xo, yo, x, y, w, h))

RDNA4_GL_VOID_FWD(glGenSamplers, GenSamplers, (GLsizei n, GLuint *s), (n, s))
RDNA4_GL_VOID_FWD(glDeleteSamplers, DeleteSamplers, (GLsizei n, const GLuint *s), (n, s))
RDNA4_GL_VOID_FWD(glBindSampler, BindSampler, (GLuint u, GLuint s), (u, s))
RDNA4_GL_VOID_FWD(glSamplerParameteri, SamplerParameteri, (GLuint s, GLenum pn, GLint p), (s, pn, p))

RDNA4_GL_VOID_FWD(glGenQueries, GenQueries, (GLsizei n, GLuint *q), (n, q))
RDNA4_GL_VOID_FWD(glDeleteQueries, DeleteQueries, (GLsizei n, const GLuint *q), (n, q))
RDNA4_GL_VOID_FWD(glBeginQuery, BeginQuery, (GLenum tgt, GLuint q), (tgt, q))
RDNA4_GL_VOID_FWD(glEndQuery, EndQuery, (GLenum tgt), (tgt))
RDNA4_GL_VOID_FWD(glQueryCounter, QueryCounter, (GLuint id, GLenum tgt), (id, tgt))
RDNA4_GL_VOID_FWD(glGetQueryiv, GetQueryiv, (GLenum tgt, GLenum pn, GLint *p), (tgt, pn, p))
RDNA4_GL_VOID_FWD(glGetQueryObjectiv, GetQueryObjectiv, (GLuint q, GLenum pn, GLint *p), (q, pn, p))
RDNA4_GL_VOID_FWD(glGetQueryObjectuiv, GetQueryObjectuiv, (GLuint q, GLenum pn, GLuint *p), (q, pn, p))
RDNA4_GL_VOID_FWD(glGetQueryObjecti64v, GetQueryObjecti64v, (GLuint q, GLenum pn, GLint64 *p), (q, pn, p))
RDNA4_GL_VOID_FWD(glGetQueryObjectui64v, GetQueryObjectui64v, (GLuint q, GLenum pn, GLuint64 *p), (q, pn, p))

RDNA4_GL_VOID_FWD(glBlendColor, BlendColor, (GLfloat r, GLfloat g, GLfloat b, GLfloat a), (r, g, b, a))
RDNA4_GL_VOID_FWD(glBindFragDataLocation, BindFragDataLocation, (GLuint p, GLuint c, const GLchar *n), (p, c, n))
RDNA4_GL_VOID_FWD(glClearBufferfv, ClearBufferfv, (GLenum buf, GLint db, const GLfloat *v), (buf, db, v))
RDNA4_GL_VOID_FWD(glClearBufferiv, ClearBufferiv, (GLenum buf, GLint db, const GLint *v), (buf, db, v))
RDNA4_GL_VOID_FWD(glClearBufferuiv, ClearBufferuiv, (GLenum buf, GLint db, const GLuint *v), (buf, db, v))
RDNA4_GL_VOID_FWD(glClearBufferfi, ClearBufferfi, (GLenum buf, GLint db, GLfloat d, GLint s), (buf, db, d, s))
RDNA4_GL_VOID_FWD(glColorMaski, ColorMaski, (GLuint idx, GLboolean r, GLboolean g, GLboolean b, GLboolean a), (idx, r, g, b, a))
static void rdna4_glEnablei(GLenum tgt, GLuint idx) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glEnablei(tgt, idx);
        return;
    }
    if (tgt == GL_SCISSOR_TEST && idx == 0) {
        zctx->shadow_scissor_enabled = true;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->Enablei) {
            gl->Enablei(tgt, idx);
        }
    }
}

static void rdna4_glDisablei(GLenum tgt, GLuint idx) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (!zctx) {
        glDisablei(tgt, idx);
        return;
    }
    if (tgt == GL_SCISSOR_TEST && idx == 0) {
        zctx->shadow_scissor_enabled = false;
    }
    if (zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->Disablei) {
            gl->Disablei(tgt, idx);
        }
    }
}
RDNA4_GL_RET_FWD(GLboolean, glIsEnabledi, IsEnabledi, (GLenum tgt, GLuint idx), (tgt, idx), GL_FALSE)
RDNA4_GL_VOID_FWD(glBlendFunci, BlendFunci, (GLuint buf, GLenum s, GLenum d), (buf, s, d))
RDNA4_GL_VOID_FWD(glBlendEquationi, BlendEquationi, (GLuint buf, GLenum m), (buf, m))
RDNA4_GL_VOID_FWD(glBlendFuncSeparatei, BlendFuncSeparatei,
                  (GLuint buf, GLenum sr, GLenum dr, GLenum sa, GLenum da), (buf, sr, dr, sa, da))
RDNA4_GL_VOID_FWD(glBlendEquationSeparatei, BlendEquationSeparatei,
                  (GLuint buf, GLenum mr, GLenum ma), (buf, mr, ma))
RDNA4_GL_VOID_FWD(glClampColor, ClampColor, (GLenum tgt, GLenum cl), (tgt, cl))
RDNA4_GL_VOID_FWD(glCompressedTexSubImage2D, CompressedTexSubImage2D,
                  (GLenum tgt, GLint lvl, GLint xo, GLint yo, GLsizei w, GLsizei h, GLenum fmt, GLsizei sz, const void *d),
                  (tgt, lvl, xo, yo, w, h, fmt, sz, d))
RDNA4_GL_VOID_FWD(glCompressedTexImage3D, CompressedTexImage3D,
                  (GLenum tgt, GLint lvl, GLenum ifmt, GLsizei w, GLsizei h, GLsizei d, GLint b, GLsizei sz, const void *p),
                  (tgt, lvl, ifmt, w, h, d, b, sz, p))
RDNA4_GL_VOID_FWD(glCompressedTexSubImage3D, CompressedTexSubImage3D,
                  (GLenum tgt, GLint lvl, GLint xo, GLint yo, GLint zo, GLsizei w, GLsizei h, GLsizei d, GLenum fmt, GLsizei sz, const void *p),
                  (tgt, lvl, xo, yo, zo, w, h, d, fmt, sz, p))
RDNA4_GL_VOID_FWD(glPatchParameteri, PatchParameteri, (GLenum pn, GLint v), (pn, v))
RDNA4_GL_VOID_FWD(glPatchParameterfv, PatchParameterfv, (GLenum pn, const GLfloat *v), (pn, v))
RDNA4_GL_VOID_FWD(glTexBuffer, TexBuffer, (GLenum tgt, GLenum ifmt, GLuint buf), (tgt, ifmt, buf))
RDNA4_GL_VOID_FWD(glGetTexImage, GetTexImage,
                  (GLenum tgt, GLint lvl, GLenum fmt, GLenum ty, void *px), (tgt, lvl, fmt, ty, px))
RDNA4_GL_VOID_FWD(glGetTexLevelParameteriv, GetTexLevelParameteriv,
                  (GLenum tgt, GLint lvl, GLenum pn, GLint *p), (tgt, lvl, pn, p))
RDNA4_GL_VOID_FWD(glGetIntegeri_v, GetIntegeri_v, (GLenum tgt, GLuint idx, GLint *d), (tgt, idx, d))
RDNA4_GL_VOID_FWD(glGetInteger64v, GetInteger64v, (GLenum pn, GLint64 *d), (pn, d))
RDNA4_GL_VOID_FWD(glGetInteger64i_v, GetInteger64i_v, (GLenum tgt, GLuint idx, GLint64 *d), (tgt, idx, d))
RDNA4_GL_VOID_FWD(glFramebufferTexture, FramebufferTexture,
                  (GLenum tgt, GLenum att, GLuint tex, GLint lvl), (tgt, att, tex, lvl))
RDNA4_GL_VOID_FWD(glFramebufferTextureLayer, FramebufferTextureLayer,
                  (GLenum tgt, GLenum att, GLuint tex, GLint lvl, GLint layer), (tgt, att, tex, lvl, layer))
RDNA4_GL_VOID_FWD(glSamplerParameterf, SamplerParameterf, (GLuint s, GLenum pn, GLfloat p), (s, pn, p))
RDNA4_GL_VOID_FWD(glSamplerParameterfv, SamplerParameterfv, (GLuint s, GLenum pn, const GLfloat *p), (s, pn, p))
RDNA4_GL_VOID_FWD(glSamplerParameteriv, SamplerParameteriv, (GLuint s, GLenum pn, const GLint *p), (s, pn, p))

/* --------------------------------------------------------------------------
 * Interposed dlopen / dlsym for dynamic GL loaders (Unigine Heaven, SDL2, GLFW)
 * -------------------------------------------------------------------------- */

static void *rdna4_dlopen(const char *path, int mode) {
    void *h = dlopen(path, mode);
    if (h && path && !strstr(path, "zink") &&
        (strstr(path, "OpenGL.framework") || strstr(path, "/libGL.dylib") ||
         strcmp(path, "libGL.dylib") == 0)) {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        g_apple_gl_handles.insert(h);
        g_apple_gl_handle_count.store(g_apple_gl_handles.size(), std::memory_order_release);
    }
    return h;
}

extern "C" void *rdna4_gl_lookup_state_wrapper(const char *sym) {
    if (!sym || sym[0] != 'g' || sym[1] != 'l') {
        return nullptr;
    }
    switch (sym[2]) {
        case 'B':
            if (strcmp(sym, "glBindBuffer") == 0 || strcmp(sym, "glBindBufferARB") == 0) {
                return (void *)&rdna4_glBindBuffer;
            }
            if (strcmp(sym, "glBindFramebuffer") == 0 || strcmp(sym, "glBindFramebufferEXT") == 0) {
                return (void *)&rdna4_glBindFramebuffer;
            }
            break;
        case 'D':
            if (strcmp(sym, "glDeleteBuffers") == 0 || strcmp(sym, "glDeleteBuffersARB") == 0) {
                return (void *)&rdna4_glDeleteBuffers;
            }
            if (strcmp(sym, "glDeleteFramebuffers") == 0 || strcmp(sym, "glDeleteFramebuffersEXT") == 0) {
                return (void *)&rdna4_glDeleteFramebuffers;
            }
            if (strcmp(sym, "glDisable") == 0) {
                return (void *)&rdna4_glDisable;
            }
            if (strcmp(sym, "glDisablei") == 0) {
                return (void *)&rdna4_glDisablei;
            }
            break;
        case 'E':
            if (strcmp(sym, "glEnable") == 0) {
                return (void *)&rdna4_glEnable;
            }
            if (strcmp(sym, "glEnablei") == 0) {
                return (void *)&rdna4_glEnablei;
            }
            break;
        case 'P':
            if (strcmp(sym, "glPixelStorei") == 0) {
                return (void *)&rdna4_glPixelStorei;
            }
            if (strcmp(sym, "glPixelStoref") == 0) {
                return (void *)&rdna4_glPixelStoref;
            }
            if (strcmp(sym, "glPopClientAttrib") == 0) {
                return (void *)&rdna4_glPopClientAttrib;
            }
            if (strcmp(sym, "glPopAttrib") == 0) {
                return (void *)&rdna4_glPopAttrib;
            }
            break;
        default:
            break;
    }
    return nullptr;
}

static void *lookup_rdna4_override_symbol(const char *sym) {
    if (sym[0] == 'g' && sym[1] == 'l') {
        if (void *sw = rdna4_gl_lookup_state_wrapper(sym)) {
            return sw;
        }
        if (strcmp(sym, "glGetString") == 0)              return (void *)&rdna4_glGetString;
        if (strcmp(sym, "glGetStringi") == 0)             return (void *)&rdna4_glGetStringi;
        if (strcmp(sym, "glGetIntegerv") == 0)            return (void *)&rdna4_glGetIntegerv;
        if (strcmp(sym, "glGetError") == 0)               return (void *)&rdna4_glGetError;
        if (strcmp(sym, "glDrawArrays") == 0)             return (void *)&rdna4_glDrawArrays;
        if (strcmp(sym, "glDrawElements") == 0)           return (void *)&rdna4_glDrawElements;
        if (strcmp(sym, "glDrawArraysInstanced") == 0)    return (void *)&rdna4_glDrawArraysInstanced;
        if (strcmp(sym, "glDrawElementsInstanced") == 0)  return (void *)&rdna4_glDrawElementsInstanced;
        return nullptr;
    }
    if (sym[0] == 'C' && sym[1] == 'G' && sym[2] == 'L') {
        if (strcmp(sym, "CGLChoosePixelFormat") == 0)         return (void *)&rdna4_CGLChoosePixelFormat;
        if (strcmp(sym, "CGLRetainPixelFormat") == 0)         return (void *)&rdna4_CGLRetainPixelFormat;
        if (strcmp(sym, "CGLReleasePixelFormat") == 0)        return (void *)&rdna4_CGLReleasePixelFormat;
        if (strcmp(sym, "CGLGetPixelFormatRetainCount") == 0) return (void *)&rdna4_CGLGetPixelFormatRetainCount;
        if (strcmp(sym, "CGLDestroyPixelFormat") == 0)        return (void *)&rdna4_CGLDestroyPixelFormat;
        if (strcmp(sym, "CGLDescribePixelFormat") == 0)       return (void *)&rdna4_CGLDescribePixelFormat;
        if (strcmp(sym, "CGLCreateContext") == 0)             return (void *)&rdna4_CGLCreateContext;
        if (strcmp(sym, "CGLRetainContext") == 0)             return (void *)&rdna4_CGLRetainContext;
        if (strcmp(sym, "CGLReleaseContext") == 0)            return (void *)&rdna4_CGLReleaseContext;
        if (strcmp(sym, "CGLGetContextRetainCount") == 0)     return (void *)&rdna4_CGLGetContextRetainCount;
        if (strcmp(sym, "CGLDestroyContext") == 0)            return (void *)&rdna4_CGLDestroyContext;
        if (strcmp(sym, "CGLSetCurrentContext") == 0)         return (void *)&rdna4_CGLSetCurrentContext;
        if (strcmp(sym, "CGLGetCurrentContext") == 0)         return (void *)&rdna4_CGLGetCurrentContext;
        if (strcmp(sym, "CGLFlushDrawable") == 0)             return (void *)&rdna4_CGLFlushDrawable;
        if (strcmp(sym, "CGLQueryRendererInfo") == 0)         return (void *)&rdna4_CGLQueryRendererInfo;
        if (strcmp(sym, "CGLDescribeRenderer") == 0)          return (void *)&rdna4_CGLDescribeRenderer;
        if (strcmp(sym, "CGLDestroyRendererInfo") == 0)       return (void *)&rdna4_CGLDestroyRendererInfo;
        if (strcmp(sym, "CGLSetParameter") == 0)              return (void *)&rdna4_CGLSetParameter;
        if (strcmp(sym, "CGLGetParameter") == 0)              return (void *)&rdna4_CGLGetParameter;
        if (strcmp(sym, "CGLEnable") == 0)                    return (void *)&rdna4_CGLEnable;
        if (strcmp(sym, "CGLDisable") == 0)                   return (void *)&rdna4_CGLDisable;
        if (strcmp(sym, "CGLIsEnabled") == 0)                 return (void *)&rdna4_CGLIsEnabled;
        if (strcmp(sym, "CGLLockContext") == 0)               return (void *)&rdna4_CGLLockContext;
        if (strcmp(sym, "CGLUnlockContext") == 0)             return (void *)&rdna4_CGLUnlockContext;
        if (strcmp(sym, "CGLUpdateContext") == 0)             return (void *)&rdna4_CGLUpdateContext;
        if (strcmp(sym, "CGLSetVirtualScreen") == 0)          return (void *)&rdna4_CGLSetVirtualScreen;
        if (strcmp(sym, "CGLGetVirtualScreen") == 0)          return (void *)&rdna4_CGLGetVirtualScreen;
        if (strcmp(sym, "CGLClearDrawable") == 0)             return (void *)&rdna4_CGLClearDrawable;
        if (strcmp(sym, "CGLGetPixelFormat") == 0)            return (void *)&rdna4_CGLGetPixelFormat;
        if (strcmp(sym, "CGLSetFullScreen") == 0)             return (void *)&rdna4_CGLSetFullScreen;
        if (strcmp(sym, "CGLSetFullScreenOnDisplay") == 0)    return (void *)&rdna4_CGLSetFullScreenOnDisplay;
        if (strcmp(sym, "CGLTexImageIOSurface2D") == 0)       return (void *)&rdna4_CGLTexImageIOSurface2D;
    }
    return nullptr;
}

static void *rdna4_dlsym(void *handle, const char *symbol) {
    /* Fast-path reject non-GL/CGL symbols before touching getenv() or locks */
    if (!tls_in_rdna4_dlsym && symbol && (symbol[0] == 'g' || symbol[0] == 'C') && is_zink_enabled()) {
        const bool is_gl = is_gl_symbol_name(symbol);
        const bool is_cgl = (symbol[0] == 'C' && symbol[1] == 'G' && symbol[2] == 'L');
        if (is_gl || is_cgl) {
            const bool from_apple_gl = is_apple_gl_handle(handle);
            const bool from_default_gl = (handle == RTLD_DEFAULT && is_gl &&
                                          rdna4_gl_get_thread_context() != nullptr);
            if (from_apple_gl || from_default_gl) {
                tls_in_rdna4_dlsym = true;
                void *ov = lookup_rdna4_override_symbol(symbol);
                if (ov) {
                    tls_in_rdna4_dlsym = false;
                    return ov;
                }
                if (is_gl) {
                    void *zink_fn = rdna4_gl_get_proc_address(symbol);
                    if (zink_fn) {
                        tls_in_rdna4_dlsym = false;
                        return zink_fn;
                    }
                    /* Never leak Apple OpenGL.framework entry points into a live Zink context */
                    const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
                    if (egl && egl->loaded) {
                        tls_in_rdna4_dlsym = false;
                        return nullptr;
                    }
                }
                tls_in_rdna4_dlsym = false;
            }
        }
    }
    return dlsym(handle, symbol);
}

RDNA4_GL_VOID_FWD(glDrawElementsBaseVertex, DrawElementsBaseVertex,
                  (GLenum m, GLsizei c, GLenum ty, const void *ind, GLint bv),
                  (m, c, ty, ind, bv))
RDNA4_GL_VOID_FWD(glDrawRangeElements, DrawRangeElements,
                  (GLenum m, GLuint st, GLuint en, GLsizei c, GLenum ty, const void *ind),
                  (m, st, en, c, ty, ind))
RDNA4_GL_VOID_FWD(glMultiDrawArrays, MultiDrawArrays,
                  (GLenum m, const GLint *f, const GLsizei *c, GLsizei dc),
                  (m, f, c, dc))
RDNA4_GL_VOID_FWD(glMultiDrawElements, MultiDrawElements,
                  (GLenum m, const GLsizei *c, GLenum ty, const void *const *ind, GLsizei dc),
                  (m, c, ty, ind, dc))

RDNA4_GL_VOID_FWD(glDetachShader, DetachShader, (GLuint p, GLuint s), (p, s))
RDNA4_GL_VOID_FWD(glValidateProgram, ValidateProgram, (GLuint p), (p))
RDNA4_GL_VOID_FWD(glGetActiveUniform, GetActiveUniform,
                  (GLuint p, GLuint idx, GLsizei bs, GLsizei *len, GLint *sz, GLenum *ty, GLchar *n),
                  (p, idx, bs, len, sz, ty, n))
RDNA4_GL_VOID_FWD(glGetActiveAttrib, GetActiveAttrib,
                  (GLuint p, GLuint idx, GLsizei bs, GLsizei *len, GLint *sz, GLenum *ty, GLchar *n),
                  (p, idx, bs, len, sz, ty, n))

/* OpenGL 4.2 - 4.6 Core Entry Points (not present in Apple's GL 4.1 OpenGL.framework;
 * exported directly by libRDNA4GL.dylib for dlsym/GLAD/SDL2 resolution). */
extern "C" {

void glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat,
                    GLsizei width, GLsizei height) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (zctx && zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->TexStorage2D) {
            gl->TexStorage2D(target, levels, internalformat, width, height);
        }
    }
}

void glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat,
                    GLsizei width, GLsizei height, GLsizei depth) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (zctx && zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->TexStorage3D) {
            gl->TexStorage3D(target, levels, internalformat, width, height, depth);
        }
    }
}

void glBufferStorage(GLenum target, GLsizeiptr size, const void *data, GLbitfield flags) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (zctx && zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->BufferStorage) {
            gl->BufferStorage(target, size, data, flags);
        }
    }
}

void glDispatchCompute(GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (zctx && zctx->live_zink_active) {
        record_draw_call(zctx);
        const auto *gl = ensure_gl_dispatch();
        if (gl->DispatchCompute) {
            gl->DispatchCompute(num_groups_x, num_groups_y, num_groups_z);
        }
    }
}

void glDispatchComputeIndirect(GLintptr indirect) {
    rdna4_gl_context_t *zctx = rdna4_gl_fast_thread_context();
    if (zctx && zctx->live_zink_active) {
        record_draw_call(zctx);
        const auto *gl = ensure_gl_dispatch();
        if (gl->DispatchComputeIndirect) {
            gl->DispatchComputeIndirect(indirect);
        }
    }
}

void glMemoryBarrier(GLbitfield barriers) {
    rdna4_gl_context_t *zctx = rdna4_gl_get_thread_context();
    if (zctx && zctx->live_zink_active) {
        const auto *gl = ensure_gl_dispatch();
        if (gl->MemoryBarrier) {
            gl->MemoryBarrier(barriers);
        }
    }
}

} /* extern "C" */

/* --------------------------------------------------------------------------
 * macOS dyld __DATA,__interpose table (active when loaded via DYLD_INSERT_LIBRARIES)
 * -------------------------------------------------------------------------- */

struct rdna4_dyld_interpose_entry {
    const void *replacement;
    const void *replacee;
};

#define RDNA4_INTERPOSE(fn) { (const void *)&rdna4_##fn, (const void *)&fn }

__attribute__((used, section("__DATA,__interpose")))
static const rdna4_dyld_interpose_entry kRDNA4InterposeTable[] = {
    /* Dynamic GL loader interception (Unigine Heaven, SDL2, GLFW) */
    RDNA4_INTERPOSE(dlopen),
    RDNA4_INTERPOSE(dlsym),

    /* CGL lifecycle & presentation */
    RDNA4_INTERPOSE(CGLChoosePixelFormat),
    RDNA4_INTERPOSE(CGLRetainPixelFormat),
    RDNA4_INTERPOSE(CGLReleasePixelFormat),
    RDNA4_INTERPOSE(CGLGetPixelFormatRetainCount),
    RDNA4_INTERPOSE(CGLDestroyPixelFormat),
    RDNA4_INTERPOSE(CGLDescribePixelFormat),
    RDNA4_INTERPOSE(CGLCreateContext),
    RDNA4_INTERPOSE(CGLRetainContext),
    RDNA4_INTERPOSE(CGLReleaseContext),
    RDNA4_INTERPOSE(CGLGetContextRetainCount),
    RDNA4_INTERPOSE(CGLDestroyContext),
    RDNA4_INTERPOSE(CGLSetCurrentContext),
    RDNA4_INTERPOSE(CGLGetCurrentContext),
    RDNA4_INTERPOSE(CGLFlushDrawable),
    RDNA4_INTERPOSE(CGLQueryRendererInfo),
    RDNA4_INTERPOSE(CGLDescribeRenderer),
    RDNA4_INTERPOSE(CGLDestroyRendererInfo),
    RDNA4_INTERPOSE(CGLSetParameter),
    RDNA4_INTERPOSE(CGLGetParameter),
    RDNA4_INTERPOSE(CGLEnable),
    RDNA4_INTERPOSE(CGLDisable),
    RDNA4_INTERPOSE(CGLIsEnabled),
    RDNA4_INTERPOSE(CGLLockContext),
    RDNA4_INTERPOSE(CGLUnlockContext),
    RDNA4_INTERPOSE(CGLUpdateContext),
    RDNA4_INTERPOSE(CGLSetVirtualScreen),
    RDNA4_INTERPOSE(CGLGetVirtualScreen),
    RDNA4_INTERPOSE(CGLClearDrawable),
    RDNA4_INTERPOSE(CGLGetPixelFormat),
    RDNA4_INTERPOSE(CGLSetFullScreen),
    RDNA4_INTERPOSE(CGLSetFullScreenOnDisplay),
    RDNA4_INTERPOSE(CGLTexImageIOSurface2D),

    /* Core OpenGL 4.1 / 4.6 dispatch */
    RDNA4_INTERPOSE(glGetString),
    RDNA4_INTERPOSE(glGetStringi),
    RDNA4_INTERPOSE(glGetIntegerv),
    RDNA4_INTERPOSE(glGetError),
    RDNA4_INTERPOSE(glViewport),
    RDNA4_INTERPOSE(glScissor),
    RDNA4_INTERPOSE(glClearColor),
    RDNA4_INTERPOSE(glClearDepth),
    RDNA4_INTERPOSE(glClear),
    RDNA4_INTERPOSE(glFlush),
    RDNA4_INTERPOSE(glFinish),
    RDNA4_INTERPOSE(glEnable),
    RDNA4_INTERPOSE(glDisable),
    RDNA4_INTERPOSE(glBlendFunc),
    RDNA4_INTERPOSE(glDepthFunc),
    RDNA4_INTERPOSE(glCullFace),
    RDNA4_INTERPOSE(glGenBuffers),
    RDNA4_INTERPOSE(glDeleteBuffers),
    RDNA4_INTERPOSE(glBindBuffer),
    RDNA4_INTERPOSE(glBufferData),
    RDNA4_INTERPOSE(glBufferSubData),
    RDNA4_INTERPOSE(glGenVertexArrays),
    RDNA4_INTERPOSE(glDeleteVertexArrays),
    RDNA4_INTERPOSE(glBindVertexArray),
    RDNA4_INTERPOSE(glEnableVertexAttribArray),
    RDNA4_INTERPOSE(glVertexAttribPointer),
    RDNA4_INTERPOSE(glCreateShader),
    RDNA4_INTERPOSE(glShaderSource),
    RDNA4_INTERPOSE(glCompileShader),
    RDNA4_INTERPOSE(glGetShaderiv),
    RDNA4_INTERPOSE(glGetShaderInfoLog),
    RDNA4_INTERPOSE(glDeleteShader),
    RDNA4_INTERPOSE(glCreateProgram),
    RDNA4_INTERPOSE(glAttachShader),
    RDNA4_INTERPOSE(glLinkProgram),
    RDNA4_INTERPOSE(glGetProgramiv),
    RDNA4_INTERPOSE(glGetProgramInfoLog),
    RDNA4_INTERPOSE(glUseProgram),
    RDNA4_INTERPOSE(glDeleteProgram),
    RDNA4_INTERPOSE(glGetUniformLocation),
    RDNA4_INTERPOSE(glUniform1i),
    RDNA4_INTERPOSE(glUniform1f),
    RDNA4_INTERPOSE(glUniformMatrix4fv),
    RDNA4_INTERPOSE(glGenTextures),
    RDNA4_INTERPOSE(glDeleteTextures),
    RDNA4_INTERPOSE(glBindTexture),
    RDNA4_INTERPOSE(glTexImage2D),
    RDNA4_INTERPOSE(glTexParameteri),
    RDNA4_INTERPOSE(glActiveTexture),
    RDNA4_INTERPOSE(glGenFramebuffers),
    RDNA4_INTERPOSE(glDeleteFramebuffers),
    RDNA4_INTERPOSE(glBindFramebuffer),
    RDNA4_INTERPOSE(glFramebufferTexture2D),
    RDNA4_INTERPOSE(glCheckFramebufferStatus),
    RDNA4_INTERPOSE(glBlitFramebuffer),
    RDNA4_INTERPOSE(glDrawArrays),
    RDNA4_INTERPOSE(glDrawElements),
    RDNA4_INTERPOSE(glDrawArraysInstanced),
    RDNA4_INTERPOSE(glDrawElementsInstanced),
    RDNA4_INTERPOSE(glUniform2i),
    RDNA4_INTERPOSE(glUniform3i),
    RDNA4_INTERPOSE(glUniform4i),
    RDNA4_INTERPOSE(glUniform2f),
    RDNA4_INTERPOSE(glUniform3f),
    RDNA4_INTERPOSE(glUniform4f),
    RDNA4_INTERPOSE(glUniform1fv),
    RDNA4_INTERPOSE(glUniform2fv),
    RDNA4_INTERPOSE(glUniform3fv),
    RDNA4_INTERPOSE(glUniform4fv),
    RDNA4_INTERPOSE(glUniform1iv),
    RDNA4_INTERPOSE(glUniform2iv),
    RDNA4_INTERPOSE(glUniform3iv),
    RDNA4_INTERPOSE(glUniform4iv),
    RDNA4_INTERPOSE(glUniform1ui),
    RDNA4_INTERPOSE(glUniform1uiv),
    RDNA4_INTERPOSE(glUniformMatrix2fv),
    RDNA4_INTERPOSE(glUniformMatrix3fv),
    RDNA4_INTERPOSE(glTexSubImage2D),
    RDNA4_INTERPOSE(glGenerateMipmap),
    RDNA4_INTERPOSE(glPixelStorei),
    RDNA4_INTERPOSE(glPixelStoref),
    RDNA4_INTERPOSE(glMapBufferRange),
    RDNA4_INTERPOSE(glMapBuffer),
    RDNA4_INTERPOSE(glUnmapBuffer),
    RDNA4_INTERPOSE(glCopyBufferSubData),
    RDNA4_INTERPOSE(glVertexAttribIPointer),
    RDNA4_INTERPOSE(glVertexAttribDivisor),
    RDNA4_INTERPOSE(glDisableVertexAttribArray),
    RDNA4_INTERPOSE(glGetAttribLocation),
    RDNA4_INTERPOSE(glBindAttribLocation),
    RDNA4_INTERPOSE(glGetUniformBlockIndex),
    RDNA4_INTERPOSE(glUniformBlockBinding),
    RDNA4_INTERPOSE(glGenRenderbuffers),
    RDNA4_INTERPOSE(glDeleteRenderbuffers),
    RDNA4_INTERPOSE(glBindRenderbuffer),
    RDNA4_INTERPOSE(glRenderbufferStorage),
    RDNA4_INTERPOSE(glRenderbufferStorageMultisample),
    RDNA4_INTERPOSE(glFramebufferRenderbuffer),
    RDNA4_INTERPOSE(glDrawBuffers),
    RDNA4_INTERPOSE(glReadPixels),
    RDNA4_INTERPOSE(glReadBuffer),
    RDNA4_INTERPOSE(glDrawBuffer),
    RDNA4_INTERPOSE(glDepthMask),
    RDNA4_INTERPOSE(glColorMask),
    RDNA4_INTERPOSE(glBlendFuncSeparate),
    RDNA4_INTERPOSE(glBlendEquation),
    RDNA4_INTERPOSE(glBlendEquationSeparate),
    RDNA4_INTERPOSE(glPolygonMode),
    RDNA4_INTERPOSE(glFrontFace),
    RDNA4_INTERPOSE(glLineWidth),
    RDNA4_INTERPOSE(glStencilFunc),
    RDNA4_INTERPOSE(glStencilOp),
    RDNA4_INTERPOSE(glStencilMask),
    RDNA4_INTERPOSE(glClearStencil),
    RDNA4_INTERPOSE(glGetFloatv),
    RDNA4_INTERPOSE(glGetBooleanv),
    RDNA4_INTERPOSE(glIsEnabled),
    RDNA4_INTERPOSE(glBindBufferBase),
    RDNA4_INTERPOSE(glBindBufferRange),
    RDNA4_INTERPOSE(glFenceSync),
    RDNA4_INTERPOSE(glClientWaitSync),
    RDNA4_INTERPOSE(glWaitSync),
    RDNA4_INTERPOSE(glDeleteSync),
    RDNA4_INTERPOSE(glTexParameterf),
    RDNA4_INTERPOSE(glTexParameterfv),
    RDNA4_INTERPOSE(glTexImage3D),
    RDNA4_INTERPOSE(glTexSubImage3D),
    RDNA4_INTERPOSE(glTexImage2DMultisample),
    RDNA4_INTERPOSE(glCompressedTexImage2D),
    RDNA4_INTERPOSE(glCopyTexSubImage2D),
    RDNA4_INTERPOSE(glGenSamplers),
    RDNA4_INTERPOSE(glDeleteSamplers),
    RDNA4_INTERPOSE(glBindSampler),
    RDNA4_INTERPOSE(glSamplerParameteri),
    RDNA4_INTERPOSE(glGenQueries),
    RDNA4_INTERPOSE(glDeleteQueries),
    RDNA4_INTERPOSE(glBeginQuery),
    RDNA4_INTERPOSE(glEndQuery),
    RDNA4_INTERPOSE(glQueryCounter),
    RDNA4_INTERPOSE(glGetQueryiv),
    RDNA4_INTERPOSE(glGetQueryObjectiv),
    RDNA4_INTERPOSE(glGetQueryObjectuiv),
    RDNA4_INTERPOSE(glGetQueryObjecti64v),
    RDNA4_INTERPOSE(glGetQueryObjectui64v),
    RDNA4_INTERPOSE(glBlendColor),
    RDNA4_INTERPOSE(glBindFragDataLocation),
    RDNA4_INTERPOSE(glClearBufferfv),
    RDNA4_INTERPOSE(glClearBufferiv),
    RDNA4_INTERPOSE(glClearBufferuiv),
    RDNA4_INTERPOSE(glClearBufferfi),
    RDNA4_INTERPOSE(glColorMaski),
    RDNA4_INTERPOSE(glEnablei),
    RDNA4_INTERPOSE(glDisablei),
    RDNA4_INTERPOSE(glIsEnabledi),
    RDNA4_INTERPOSE(glBlendFunci),
    RDNA4_INTERPOSE(glBlendEquationi),
    RDNA4_INTERPOSE(glBlendFuncSeparatei),
    RDNA4_INTERPOSE(glBlendEquationSeparatei),
    RDNA4_INTERPOSE(glClampColor),
    RDNA4_INTERPOSE(glCompressedTexSubImage2D),
    RDNA4_INTERPOSE(glCompressedTexImage3D),
    RDNA4_INTERPOSE(glCompressedTexSubImage3D),
    RDNA4_INTERPOSE(glPatchParameteri),
    RDNA4_INTERPOSE(glPatchParameterfv),
    RDNA4_INTERPOSE(glTexBuffer),
    RDNA4_INTERPOSE(glGetTexImage),
    RDNA4_INTERPOSE(glGetTexLevelParameteriv),
    RDNA4_INTERPOSE(glGetIntegeri_v),
    RDNA4_INTERPOSE(glGetInteger64v),
    RDNA4_INTERPOSE(glGetInteger64i_v),
    RDNA4_INTERPOSE(glFramebufferTexture),
    RDNA4_INTERPOSE(glFramebufferTextureLayer),
    RDNA4_INTERPOSE(glSamplerParameterf),
    RDNA4_INTERPOSE(glSamplerParameterfv),
    RDNA4_INTERPOSE(glSamplerParameteriv),
    RDNA4_INTERPOSE(glDrawElementsBaseVertex),
    RDNA4_INTERPOSE(glDrawRangeElements),
    RDNA4_INTERPOSE(glMultiDrawArrays),
    RDNA4_INTERPOSE(glMultiDrawElements),
    RDNA4_INTERPOSE(glDetachShader),
    RDNA4_INTERPOSE(glValidateProgram),
    RDNA4_INTERPOSE(glGetActiveUniform),
    RDNA4_INTERPOSE(glGetActiveAttrib),
};
