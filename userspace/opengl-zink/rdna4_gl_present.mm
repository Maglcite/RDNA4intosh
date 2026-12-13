/*
 * Copyright (c) 2026 RDNA4intosh Contributors.
 * All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Zero-stall triple-buffered IOSurface / CALayer presentation bridge
 * for macOS CGLFlushDrawable -> Mesa Zink -> Vulkan RADV/ACO.
 *
 * Architecture:
 *  - Zero per-frame glGetIntegerv() stalls (uses GL-thread shadow state).
 *  - Bounded GPU-to-CPU frame pacing via per-frame GLsync ring
 *    (RDNA4_GL_MAX_INFLIGHT, default 2, clamped [1, 4], 0 = legacy unpaced)
 *    that waits on Frame N - max_inflight BEFORE polling PBOs so completed
 *    readbacks are harvested immediately with zero GPU bubble.
 *  - Quad-buffered (4) GL_STREAM_READ (HOST_CACHED GTT) PBO ring + glFenceSync +
 *    per-frame non-blocking glClientWaitSync(0) with stale-slot coalescing +
 *    glMapBufferRange(GL_MAP_READ_BIT).
 *  - Dedicated serial GCD copy queue running src-forward Y-flip into a
 *    5-surface (kNumSurfaces > kNumPbos) 64-byte-aligned IOSurface pool with
 *    IOSurfaceIsInUse() avoidance and coalesced main-thread [CATransaction flush].
 *  - Lazy single-sample resolve FBO when ctx->samples > 1 so MSAA default
 *    framebuffers stay on Mesa's async GPU->PBO path.
 *  - Phase-drift-free 60 Hz display-cadence readback scheduling
 *    (RDNA4_GL_READBACK_HZ, default 60, 0 = every frame) when swap_interval == 0
 *    while still rendering & flushing 100% of frames on the GPU. When
 *    swap_interval >= 1, readback decimation is disabled (every frame is read
 *    back and presented) and max_inflight bounds GPU queue depth without
 *    hardcoding a 60 Hz sleep on higher-refresh displays.
 */

#include "rdna4_gl_internal.h"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <atomic>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach_time.h>
#include <memory>
#include <mutex>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

namespace {

constexpr uint32_t kNumSurfaces        = 5u; /* strictly > kNumPbos so front buffer is never overwritten */
constexpr uint32_t kNumPbos            = 4u; /* >= max_inflight + 2 so a FREE slot is always available */
constexpr uint32_t kMaxInflightCap     = 4u;
constexpr uint64_t kFrameFenceTimeoutNs = 200000000ULL; /* 200 ms bounded GPU wait */

enum PboSlotState : uint32_t {
    SLOT_FREE        = 0u, /* Unmapped, no fence; available for glReadPixels */
    SLOT_GPU_BUSY    = 1u, /* glReadPixels + glFenceSync queued; waiting on GPU */
    SLOT_CPU_COPYING = 2u, /* Mapped; copy_queue is copying PBO -> IOSurface */
    SLOT_NEEDS_UNMAP = 3u, /* copy_queue done; GL thread must glUnmapBuffer -> SLOT_FREE */
};

/* Ref-counted commit guard so main-queue presentation blocks never dereference
 * a destroyed rdna4_gl_present_state, never commit out-of-order frames, and
 * coalesce to at most ONE pending main-queue dispatch block at a time. */
struct present_commit_token {
    std::atomic<bool> alive{true};
    std::atomic<uint64_t> published_gen{0};
    std::atomic<uint64_t> committed_gen{0};
    std::atomic<bool> main_dispatch_pending{false};
    std::mutex pending_lock;
    IOSurfaceRef pending_surf{nullptr};
    uint64_t pending_gen{0};
    IOSurfaceRef committed_surf{nullptr};

    ~present_commit_token() {
        if (pending_surf) {
            CFRelease(pending_surf);
            pending_surf = nullptr;
        }
        if (committed_surf) {
            CFRelease(committed_surf);
            committed_surf = nullptr;
        }
    }
};

} /* anonymous namespace */

struct rdna4_gl_present_state {
    std::mutex lock;
    uint32_t width;
    uint32_t height;
    uint32_t bytes_per_row;
    IOSurfaceRef surfaces[kNumSurfaces];
    uint32_t surf_idx;
    bool owns_surface;
    __weak CALayer *metal_layer; /* zeroing-weak ARC ref; promoted to strong before use */
    uint64_t last_flush_mach_time;

    /* Monotonic completed-frame counter & coalesced main-thread commit token */
    std::atomic<uint64_t> latest_ready_gen;
    std::shared_ptr<present_commit_token> commit_token;

    /* Serial background queue for PBO -> IOSurface CPU copy */
    dispatch_queue_t copy_queue;

    /* Owning EGLContext handle (for safe GLsync cleanup during drain/destroy) */
    std::atomic<void *> owner_egl_ctx;

    /* GL-thread-only bounded in-flight frame fence ring */
    void *frame_fences[kMaxInflightCap];
    uint64_t frame_fence_seq[kMaxInflightCap];
    uint32_t frame_fence_cursor;
    uint64_t next_frame_seq;
    uint64_t last_completed_frame_seq;

    /* GL-thread-only quad-buffered async PBO readback ring */
    unsigned int pbos[kNumPbos];
    void *slot_fences[kNumPbos]; /* GLsync handles (used only when max_inflight == 0) */
    uint64_t slot_frame_seq[kNumPbos]; /* pacing frame_seq covering this PBO ReadPixels */
    uint64_t slot_seq[kNumPbos]; /* monotonic enqueue order for stale-slot coalescing */
    bool slot_inverted[kNumPbos]; /* true when PBO was packed top-down via GL_PACK_INVERT_MESA */
    uint64_t next_pbo_seq;
    std::atomic<uint32_t> slot_state[kNumPbos];
    size_t pbo_alloc_bytes;
    uint32_t pbo_cursor;
    bool pbo_primed;
    bool pack_invert_probed;
    bool pack_invert_supported;
    uint64_t next_readback_ns;
    uint64_t prev_flush_ns;
    uint64_t ema_frame_ns;
    std::atomic<bool> pbo_dirty;

    /* GL-thread-only lazy single-sample resolve FBO for ctx->samples > 1 */
    unsigned int resolve_fbo;
    unsigned int resolve_tex;
    uint32_t resolve_w;
    uint32_t resolve_h;

    std::vector<uint8_t> flip_row_buf;

    /* Opt-in RDNA4_GL_PRESENT_STATS=1 telemetry (GL-thread-only) */
    uint64_t stats_frames;
    uint64_t stats_readbacks;
    uint64_t stats_copies;
    uint64_t stats_busy_skips;
    uint64_t stats_fence_timeouts;
    uint64_t stats_total_ns;
    uint64_t stats_max_ns;
};

namespace {

constexpr unsigned int kGL_BGRA                      = 0x80E1;
constexpr unsigned int kGL_RGBA                      = 0x1908;
constexpr unsigned int kGL_RGBA8                     = 0x8058;
constexpr unsigned int kGL_UNSIGNED_BYTE             = 0x1401;
constexpr unsigned int kGL_UNSIGNED_INT_8_8_8_8_REV  = 0x8367;
constexpr unsigned int kGL_TEXTURE_2D                = 0x0DE1;
constexpr unsigned int kGL_TEXTURE_BINDING_2D        = 0x8069;
constexpr unsigned int kGL_TEXTURE_MIN_FILTER        = 0x2801;
constexpr unsigned int kGL_TEXTURE_MAG_FILTER        = 0x2800;
constexpr unsigned int kGL_NEAREST                   = 0x2600;
constexpr unsigned int kGL_COLOR_ATTACHMENT0         = 0x8CE0;
constexpr unsigned int kGL_COLOR_BUFFER_BIT          = 0x00004000;
constexpr unsigned int kGL_SCISSOR_TEST              = 0x0C11;
constexpr unsigned int kGL_PACK_ROW_LENGTH           = 0x0D02;
constexpr unsigned int kGL_PACK_SKIP_ROWS            = 0x0D03;
constexpr unsigned int kGL_PACK_SKIP_PIXELS          = 0x0D04;
constexpr unsigned int kGL_PACK_ALIGNMENT            = 0x0D05;
constexpr unsigned int kGL_PACK_INVERT_MESA          = 0x8758;
constexpr unsigned int kGL_EXTENSIONS                = 0x1F03;
constexpr unsigned int kGL_NUM_EXTENSIONS            = 0x821D;
constexpr unsigned int kGL_PIXEL_PACK_BUFFER         = 0x88EB;
constexpr unsigned int kGL_PIXEL_UNPACK_BUFFER       = 0x88EC;
constexpr unsigned int kGL_PIXEL_PACK_BUFFER_BINDING = 0x88ED;
constexpr unsigned int kGL_PIXEL_UNPACK_BUFFER_BINDING = 0x88EF;
constexpr unsigned int kGL_STREAM_READ               = 0x88E1;
constexpr unsigned int kGL_MAP_READ_BIT              = 0x0001;
constexpr unsigned int kGL_READ_FRAMEBUFFER          = 0x8CA8;
constexpr unsigned int kGL_DRAW_FRAMEBUFFER          = 0x8CA9;
constexpr unsigned int kGL_READ_FRAMEBUFFER_BINDING  = 0x8CAA;
constexpr unsigned int kGL_DRAW_FRAMEBUFFER_BINDING  = 0x8CA6;
constexpr unsigned int kGL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117;
constexpr unsigned int kGL_SYNC_FLUSH_COMMANDS_BIT    = 0x00000001;
constexpr unsigned int kGL_ALREADY_SIGNALED           = 0x911A;
constexpr unsigned int kGL_TIMEOUT_EXPIRED            = 0x911B;
constexpr unsigned int kGL_CONDITION_SATISFIED        = 0x911C;
constexpr unsigned int kGL_WAIT_FAILED                = 0x911D;

typedef void (*pfn_glFlush)(void);
typedef void (*pfn_glGetIntegerv)(unsigned int, int *);
typedef const unsigned char *(*pfn_glGetString)(unsigned int);
typedef const unsigned char *(*pfn_glGetStringi)(unsigned int, unsigned int);
typedef void (*pfn_glPixelStorei)(unsigned int, int);
typedef void (*pfn_glGenBuffers)(int, unsigned int *);
typedef void (*pfn_glDeleteBuffers)(int, const unsigned int *);
typedef void (*pfn_glBindBuffer)(unsigned int, unsigned int);
typedef void (*pfn_glBufferData)(unsigned int, ptrdiff_t, const void *, unsigned int);
typedef void *(*pfn_glMapBufferRange)(unsigned int, ptrdiff_t, ptrdiff_t, unsigned int);
typedef unsigned char (*pfn_glUnmapBuffer)(unsigned int);
typedef void (*pfn_glBindFramebuffer)(unsigned int, unsigned int);
typedef void (*pfn_glGenFramebuffers)(int, unsigned int *);
typedef void (*pfn_glDeleteFramebuffers)(int, const unsigned int *);
typedef void (*pfn_glFramebufferTexture2D)(unsigned int, unsigned int, unsigned int, unsigned int, int);
typedef void (*pfn_glBlitFramebuffer)(int, int, int, int, int, int, int, int, unsigned int, unsigned int);
typedef void (*pfn_glGenTextures)(int, unsigned int *);
typedef void (*pfn_glDeleteTextures)(int, const unsigned int *);
typedef void (*pfn_glBindTexture)(unsigned int, unsigned int);
typedef void (*pfn_glTexImage2D)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void *);
typedef void (*pfn_glTexParameteri)(unsigned int, unsigned int, int);
typedef void (*pfn_glEnable)(unsigned int);
typedef void (*pfn_glDisable)(unsigned int);
typedef unsigned char (*pfn_glIsEnabled)(unsigned int);
typedef void (*pfn_glReadPixels)(int, int, int, int, unsigned int, unsigned int, void *);
typedef void *(*pfn_glFenceSync)(unsigned int, unsigned int);
typedef unsigned int (*pfn_glClientWaitSync)(void *, unsigned int, uint64_t);
typedef void (*pfn_glDeleteSync)(void *);

struct present_gl_vtbl {
    std::atomic<bool> ready{false};
    pfn_glFlush                Flush;
    pfn_glGetIntegerv          GetIntegerv;
    pfn_glGetString            GetString;
    pfn_glGetStringi           GetStringi;
    pfn_glPixelStorei          PixelStorei;
    pfn_glGenBuffers           GenBuffers;
    pfn_glDeleteBuffers        DeleteBuffers;
    pfn_glBindBuffer           BindBuffer;
    pfn_glBufferData           BufferData;
    pfn_glMapBufferRange       MapBufferRange;
    pfn_glUnmapBuffer          UnmapBuffer;
    pfn_glBindFramebuffer      BindFramebuffer;
    pfn_glGenFramebuffers      GenFramebuffers;
    pfn_glDeleteFramebuffers   DeleteFramebuffers;
    pfn_glFramebufferTexture2D FramebufferTexture2D;
    pfn_glBlitFramebuffer      BlitFramebuffer;
    pfn_glGenTextures          GenTextures;
    pfn_glDeleteTextures       DeleteTextures;
    pfn_glBindTexture          BindTexture;
    pfn_glTexImage2D           TexImage2D;
    pfn_glTexParameteri        TexParameteri;
    pfn_glEnable               Enable;
    pfn_glDisable              Disable;
    pfn_glIsEnabled            IsEnabled;
    pfn_glReadPixels           ReadPixels;
    pfn_glFenceSync            FenceSync;
    pfn_glClientWaitSync       ClientWaitSync;
    pfn_glDeleteSync           DeleteSync;
};

present_gl_vtbl g_pgl;
std::mutex g_pgl_mutex;

uint64_t now_monotonic_ns() {
    static mach_timebase_info_data_t tb = {0, 0};
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        mach_timebase_info(&tb);
        if (tb.denom == 0) {
            tb.numer = 1;
            tb.denom = 1;
        }
    });
    const uint64_t ticks = mach_absolute_time();
    if (tb.numer == tb.denom) {
        return ticks;
    }
    return static_cast<uint64_t>((static_cast<__uint128_t>(ticks) * tb.numer) / tb.denom);
}

uint64_t get_readback_interval_ns() {
    static uint64_t cached_ns = 16000000ULL; /* default 60 Hz (16.0 ms) */
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("RDNA4_GL_READBACK_HZ");
        if (env && env[0]) {
            char *end = nullptr;
            long hz = strtol(env, &end, 10);
            if (end != env) {
                if (hz <= 0) {
                    cached_ns = 0ULL; /* every frame */
                } else {
                    if (hz > 240) {
                        hz = 240;
                    }
                    /* Slightly nudge down (-4% at 60 Hz -> 16.0 ms) so 60 Hz display never drops a VBlank */
                    cached_ns = (hz == 60) ? 16000000ULL
                                           : (1000000000ULL / static_cast<uint64_t>(hz));
                }
            }
        }
    });
    return cached_ns;
}

bool is_present_stats_enabled() {
    static bool enabled = false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("RDNA4_GL_PRESENT_STATS");
        enabled = (env && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0));
    });
    return enabled;
}

uint32_t get_max_inflight() {
    static uint32_t cached = 2u; /* default: max 2 GPU frames in flight */
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *env = getenv("RDNA4_GL_MAX_INFLIGHT");
        if (env && env[0]) {
            char *end = nullptr;
            long val = strtol(env, &end, 10);
            if (end != env) {
                if (val <= 0) {
                    cached = 0u; /* legacy unpaced for A/B testing */
                } else if (val > static_cast<long>(kMaxInflightCap)) {
                    cached = kMaxInflightCap;
                } else {
                    cached = static_cast<uint32_t>(val);
                }
            }
        }
    });
    return cached;
}

const present_gl_vtbl *ensure_present_gl() {
    if (g_pgl.ready.load(std::memory_order_acquire)) {
        return &g_pgl;
    }
    std::lock_guard<std::mutex> lock(g_pgl_mutex);
    if (!g_pgl.ready.load(std::memory_order_relaxed)) {
        const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
        if (!egl || !egl->loaded) {
            return &g_pgl;
        }
        /* Always resolve RAW Mesa glapi pointers so presentation never mutates app shadow state */
        g_pgl.Flush                = reinterpret_cast<pfn_glFlush>(rdna4_gl_get_raw_proc_address("glFlush"));
        g_pgl.GetIntegerv          = reinterpret_cast<pfn_glGetIntegerv>(rdna4_gl_get_raw_proc_address("glGetIntegerv"));
        g_pgl.GetString            = reinterpret_cast<pfn_glGetString>(rdna4_gl_get_raw_proc_address("glGetString"));
        g_pgl.GetStringi           = reinterpret_cast<pfn_glGetStringi>(rdna4_gl_get_raw_proc_address("glGetStringi"));
        g_pgl.PixelStorei          = reinterpret_cast<pfn_glPixelStorei>(rdna4_gl_get_raw_proc_address("glPixelStorei"));
        g_pgl.GenBuffers           = reinterpret_cast<pfn_glGenBuffers>(rdna4_gl_get_raw_proc_address("glGenBuffers"));
        g_pgl.DeleteBuffers        = reinterpret_cast<pfn_glDeleteBuffers>(rdna4_gl_get_raw_proc_address("glDeleteBuffers"));
        g_pgl.BindBuffer           = reinterpret_cast<pfn_glBindBuffer>(rdna4_gl_get_raw_proc_address("glBindBuffer"));
        g_pgl.BufferData           = reinterpret_cast<pfn_glBufferData>(rdna4_gl_get_raw_proc_address("glBufferData"));
        g_pgl.MapBufferRange       = reinterpret_cast<pfn_glMapBufferRange>(rdna4_gl_get_raw_proc_address("glMapBufferRange"));
        g_pgl.UnmapBuffer          = reinterpret_cast<pfn_glUnmapBuffer>(rdna4_gl_get_raw_proc_address("glUnmapBuffer"));
        g_pgl.BindFramebuffer      = reinterpret_cast<pfn_glBindFramebuffer>(rdna4_gl_get_raw_proc_address("glBindFramebuffer"));
        g_pgl.GenFramebuffers      = reinterpret_cast<pfn_glGenFramebuffers>(rdna4_gl_get_raw_proc_address("glGenFramebuffers"));
        g_pgl.DeleteFramebuffers   = reinterpret_cast<pfn_glDeleteFramebuffers>(rdna4_gl_get_raw_proc_address("glDeleteFramebuffers"));
        g_pgl.FramebufferTexture2D = reinterpret_cast<pfn_glFramebufferTexture2D>(rdna4_gl_get_raw_proc_address("glFramebufferTexture2D"));
        g_pgl.BlitFramebuffer      = reinterpret_cast<pfn_glBlitFramebuffer>(rdna4_gl_get_raw_proc_address("glBlitFramebuffer"));
        g_pgl.GenTextures          = reinterpret_cast<pfn_glGenTextures>(rdna4_gl_get_raw_proc_address("glGenTextures"));
        g_pgl.DeleteTextures       = reinterpret_cast<pfn_glDeleteTextures>(rdna4_gl_get_raw_proc_address("glDeleteTextures"));
        g_pgl.BindTexture          = reinterpret_cast<pfn_glBindTexture>(rdna4_gl_get_raw_proc_address("glBindTexture"));
        g_pgl.TexImage2D           = reinterpret_cast<pfn_glTexImage2D>(rdna4_gl_get_raw_proc_address("glTexImage2D"));
        g_pgl.TexParameteri        = reinterpret_cast<pfn_glTexParameteri>(rdna4_gl_get_raw_proc_address("glTexParameteri"));
        g_pgl.Enable               = reinterpret_cast<pfn_glEnable>(rdna4_gl_get_raw_proc_address("glEnable"));
        g_pgl.Disable              = reinterpret_cast<pfn_glDisable>(rdna4_gl_get_raw_proc_address("glDisable"));
        g_pgl.IsEnabled            = reinterpret_cast<pfn_glIsEnabled>(rdna4_gl_get_raw_proc_address("glIsEnabled"));
        g_pgl.ReadPixels           = reinterpret_cast<pfn_glReadPixels>(rdna4_gl_get_raw_proc_address("glReadPixels"));
        g_pgl.FenceSync            = reinterpret_cast<pfn_glFenceSync>(rdna4_gl_get_raw_proc_address("glFenceSync"));
        g_pgl.ClientWaitSync       = reinterpret_cast<pfn_glClientWaitSync>(rdna4_gl_get_raw_proc_address("glClientWaitSync"));
        g_pgl.DeleteSync           = reinterpret_cast<pfn_glDeleteSync>(rdna4_gl_get_raw_proc_address("glDeleteSync"));
        if (g_pgl.Flush || g_pgl.ReadPixels) {
            g_pgl.ready.store(true, std::memory_order_release);
        }
    }
    return &g_pgl;
}

void flip_rows_in_place(uint8_t *base, uint32_t height, uint32_t bytes_per_row,
                        std::vector<uint8_t> &scratch) {
    if (!base || height <= 1 || bytes_per_row == 0) {
        return;
    }
    if (scratch.size() < bytes_per_row) {
        scratch.resize(bytes_per_row);
    }
    uint32_t half = height / 2u;
    for (uint32_t y = 0; y < half; ++y) {
        uint8_t *top = base + static_cast<size_t>(y) * bytes_per_row;
        uint8_t *bot = base + static_cast<size_t>(height - 1u - y) * bytes_per_row;
        memcpy(scratch.data(), top, bytes_per_row);
        memcpy(top, bot, bytes_per_row);
        memcpy(bot, scratch.data(), bytes_per_row);
    }
}

/* Reads PBO GTT memory linearly forward (x86 hardware stream prefetcher friendly)
 * while writing top-down into the destination IOSurface. */
void copy_rows_src_forward(uint8_t *dst, const uint8_t *src,
                           uint32_t height, uint32_t bytes_per_row) {
    if (!dst || !src || height == 0 || bytes_per_row == 0) {
        return;
    }
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t *srow = src + static_cast<size_t>(y) * bytes_per_row;
        uint8_t *drow = dst + static_cast<size_t>(height - 1u - y) * bytes_per_row;
        memcpy(drow, srow, bytes_per_row);
    }
}

/* Probe once per presenter whether the active GL context supports GL_MESA_pack_invert,
 * allowing Mesa's GPU PBO download shader to emit top-down rows directly (replacing
 * 900 backward row copies with a single linear memcpy on copy_queue). */
bool probe_pack_invert_supported(const rdna4_gl_context_t *ctx,
                                 rdna4_gl_present_state *st,
                                 const present_gl_vtbl *pgl) {
    if (st->pack_invert_probed) {
        return st->pack_invert_supported;
    }
    st->pack_invert_probed = true;
    st->pack_invert_supported = false;

    const char *env = getenv("RDNA4_GL_PACK_INVERT");
    if (env && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0)) {
        return false;
    }
    if (!pgl || !pgl->PixelStorei) {
        return false;
    }

    if (ctx && !ctx->core_profile && pgl->GetString) {
        const unsigned char *exts_u = pgl->GetString(kGL_EXTENSIONS);
        const char *exts = reinterpret_cast<const char *>(exts_u);
        if (exts) {
            const char *needle = "GL_MESA_pack_invert";
            const size_t nlen = strlen(needle);
            const char *p = exts;
            while ((p = strstr(p, needle)) != nullptr) {
                const bool left_ok = (p == exts || p[-1] == ' ');
                const bool right_ok = (p[nlen] == '\0' || p[nlen] == ' ');
                if (left_ok && right_ok) {
                    st->pack_invert_supported = true;
                    return true;
                }
                p += nlen;
            }
        }
    } else if (pgl->GetIntegerv && pgl->GetStringi) {
        int num_ext = 0;
        pgl->GetIntegerv(kGL_NUM_EXTENSIONS, &num_ext);
        for (int i = 0; i < num_ext; ++i) {
            const unsigned char *ext = pgl->GetStringi(kGL_EXTENSIONS, static_cast<unsigned int>(i));
            if (ext && strcmp(reinterpret_cast<const char *>(ext), "GL_MESA_pack_invert") == 0) {
                st->pack_invert_supported = true;
                return true;
            }
        }
    }
    return st->pack_invert_supported;
}

IOSurfaceRef create_aligned_iosurface(uint32_t width, uint32_t height, uint32_t *out_bpr) {
    if (width == 0 || height == 0 || width > 16384u || height > 16384u) {
        return nullptr;
    }
    /* 64-byte row alignment matches RDNA 4 DCN 4.01 linear scanout pitch requirements */
    const size_t bpp = 4u;
    const size_t bpr = ((static_cast<size_t>(width) * bpp) + 63u) & ~static_cast<size_t>(63u);
    const size_t alloc_size = bpr * static_cast<size_t>(height);
    if (bpr > UINT32_MAX || alloc_size > UINT32_MAX) {
        return nullptr;
    }
    if (out_bpr) {
        *out_bpr = static_cast<uint32_t>(bpr);
    }

    NSDictionary *props = @{
        (__bridge NSString *)kIOSurfaceWidth : @(width),
        (__bridge NSString *)kIOSurfaceHeight : @(height),
        (__bridge NSString *)kIOSurfaceBytesPerElement : @(static_cast<uint32_t>(bpp)),
        (__bridge NSString *)kIOSurfaceBytesPerRow : @(static_cast<uint32_t>(bpr)),
        (__bridge NSString *)kIOSurfaceAllocSize : @(static_cast<uint32_t>(alloc_size)),
        (__bridge NSString *)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

void release_surfaces_locked(rdna4_gl_present_state *state) {
    for (uint32_t i = 0; i < kNumSurfaces; ++i) {
        if (state->surfaces[i]) {
            CFRelease(state->surfaces[i]);
            state->surfaces[i] = nullptr;
        }
    }
}

void create_owned_surfaces_locked(rdna4_gl_present_state *state, uint32_t width, uint32_t height,
                                  bool alloc_pool) {
    uint32_t bpr = 0;
    IOSurfaceRef s[kNumSurfaces] = {};
    s[0] = create_aligned_iosurface(width, height, &bpr);
    if (alloc_pool && s[0] != nullptr) {
        for (uint32_t i = 1; i < kNumSurfaces; ++i) {
            s[i] = create_aligned_iosurface(width, height, nullptr);
        }
    }
    release_surfaces_locked(state);
    for (uint32_t i = 0; i < kNumSurfaces; ++i) {
        state->surfaces[i] = s[i];
    }
    state->surf_idx = 0;
    state->owns_surface = (s[0] != nullptr);
    state->width = width;
    state->height = height;
    state->bytes_per_row = bpr;
}

void get_avoid_surfaces(const std::shared_ptr<present_commit_token> &tok,
                        IOSurfaceRef *out_committed,
                        IOSurfaceRef *out_pending) {
    if (out_committed) *out_committed = nullptr;
    if (out_pending)   *out_pending   = nullptr;
    if (!tok) {
        return;
    }
    std::lock_guard<std::mutex> guard(tok->pending_lock);
    if (out_committed) *out_committed = tok->committed_surf;
    if (out_pending)   *out_pending   = tok->pending_surf;
}

IOSurfaceRef acquire_next_owned_surface_locked(rdna4_gl_present_state *st, bool windowed,
                                               IOSurfaceRef avoid_committed,
                                               IOSurfaceRef avoid_pending) {
    if (st->owns_surface && windowed) {
        /* Lazily populate quad-buffered IOSurface pool for windowed presentation */
        for (uint32_t i = 1; i < kNumSurfaces; ++i) {
            if (st->surfaces[i] == nullptr) {
                st->surfaces[i] = create_aligned_iosurface(st->width, st->height, nullptr);
            }
        }
        uint32_t pool_count = 0;
        for (uint32_t i = 0; i < kNumSurfaces; ++i) {
            if (st->surfaces[i] != nullptr) {
                ++pool_count;
            }
        }
        if (pool_count > 1) {
            /* Pass 1: prefer a surface neither in use by WindowServer nor currently committed/pending */
            for (uint32_t step = 1; step <= kNumSurfaces; ++step) {
                const uint32_t cand_idx = (st->surf_idx + step) % kNumSurfaces;
                IOSurfaceRef s = st->surfaces[cand_idx];
                if (s != nullptr && s != avoid_committed && s != avoid_pending && !IOSurfaceIsInUse(s)) {
                    st->surf_idx = cand_idx;
                    CFRetain(s);
                    return s;
                }
            }
            /* Pass 2: avoid front-buffer / pending pointer collision even if WindowServer holds use-count */
            for (uint32_t step = 1; step <= kNumSurfaces; ++step) {
                const uint32_t cand_idx = (st->surf_idx + step) % kNumSurfaces;
                IOSurfaceRef s = st->surfaces[cand_idx];
                if (s != nullptr && s != avoid_committed && s != avoid_pending) {
                    st->surf_idx = cand_idx;
                    CFRetain(s);
                    return s;
                }
            }
            /* Pass 3: avoid at least the currently displayed layer.contents surface */
            for (uint32_t step = 1; step <= kNumSurfaces; ++step) {
                const uint32_t cand_idx = (st->surf_idx + step) % kNumSurfaces;
                IOSurfaceRef s = st->surfaces[cand_idx];
                if (s != nullptr && s != avoid_committed) {
                    st->surf_idx = cand_idx;
                    CFRetain(s);
                    return s;
                }
            }
        }
    }
    IOSurfaceRef s = st->surfaces[0];
    if (s) {
        CFRetain(s);
    }
    return s;
}

void commit_surface_on_main_thread(CALayer *layer, IOSurfaceRef surf,
                                   uint64_t gen,
                                   const std::shared_ptr<present_commit_token> &tok) {
    if (!layer || !surf || !tok || !tok->alive.load(std::memory_order_acquire)) {
        return;
    }
    uint64_t prev = tok->committed_gen.load(std::memory_order_acquire);
    while (gen > prev &&
           !tok->committed_gen.compare_exchange_weak(prev, gen,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    }
    if (gen <= prev) {
        return;
    }
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    if (layer.contents == (__bridge id)surf) {
        /* Guard against CoreAnimation treating same-pointer contents assignment as a no-op */
        layer.contents = nil;
    }
    layer.contents = (__bridge id)surf;
    [CATransaction commit];
    /* Explicit flush pushes the update to WindowServer immediately even inside
     * tight main-thread game loops polling nextEventMatchingMask:untilDate:nil. */
    [CATransaction flush];

    if (tok->alive.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> guard(tok->pending_lock);
        if (tok->alive.load(std::memory_order_relaxed)) {
            if (tok->committed_surf != surf) {
                if (tok->committed_surf) {
                    CFRelease(tok->committed_surf);
                }
                CFRetain(surf);
                tok->committed_surf = surf;
            }
        }
    }
}

/* NOTE: tok MUST be passed by value (not const std::shared_ptr<T> &) because
 * Clang ObjC++ blocks capture C++ reference variables as raw pointers with no
 * copy/dispose helper, which would dangle once copy_queue destroys its block. */
void publish_and_schedule_commit(CALayer *layer_ref, IOSurfaceRef surf_owned, uint64_t gen,
                                 std::shared_ptr<present_commit_token> tok) {
    if (!tok || !tok->alive.load(std::memory_order_acquire)) {
        if (surf_owned) {
            CFRelease(surf_owned);
        }
        return;
    }
    if (!surf_owned) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(tok->pending_lock);
        if (tok->pending_surf) {
            CFRelease(tok->pending_surf);
        }
        tok->pending_surf = surf_owned; /* transfers caller's retain */
        tok->pending_gen = gen;
    }
    /* Publish monotonic gen AFTER pending_surf is installed so lock-free main-thread
     * checks in rdna4_gl_present_flush never observe a gen before its surface is ready. */
    uint64_t prev_pub = tok->published_gen.load(std::memory_order_acquire);
    while (gen > prev_pub &&
           !tok->published_gen.compare_exchange_weak(prev_pub, gen,
                                                     std::memory_order_release,
                                                     std::memory_order_acquire)) {
    }
    /* Coalesce main-queue dispatches: keep at most ONE pending block on main_queue
     * (prevents queue buildup on tight main-thread render loops while preserving
     * immediate delivery for background-thread GL apps and final idle frames). */
    if (!tok->main_dispatch_pending.exchange(true, std::memory_order_seq_cst)) {
        dispatch_async(dispatch_get_main_queue(), ^{
            @autoreleasepool {
                tok->main_dispatch_pending.store(false, std::memory_order_seq_cst);
                if (!tok->alive.load(std::memory_order_acquire)) {
                    return;
                }
                IOSurfaceRef ready_surf = nullptr;
                uint64_t ready_gen = 0;
                {
                    std::lock_guard<std::mutex> guard(tok->pending_lock);
                    ready_surf = tok->pending_surf;
                    ready_gen = tok->pending_gen;
                    tok->pending_surf = nullptr;
                }
                if (ready_surf) {
                    commit_surface_on_main_thread(layer_ref, ready_surf, ready_gen, tok);
                    CFRelease(ready_surf);
                }
            }
        });
    }
}

void sync_shadow_from_gl_if_dirty(rdna4_gl_context_t *ctx, const present_gl_vtbl *pgl) {
    if (!ctx->shadow_pack_dirty || !pgl->GetIntegerv) {
        return;
    }
    int v = 0;
    pgl->GetIntegerv(kGL_PIXEL_PACK_BUFFER_BINDING, &v);
    ctx->shadow_pack_pbo = static_cast<uint32_t>(v);
    v = 0;
    pgl->GetIntegerv(kGL_READ_FRAMEBUFFER_BINDING, &v);
    ctx->shadow_read_fbo = static_cast<uint32_t>(v);
    v = 0;
    pgl->GetIntegerv(kGL_DRAW_FRAMEBUFFER_BINDING, &v);
    ctx->shadow_draw_fbo = static_cast<uint32_t>(v);
    v = 0;
    pgl->GetIntegerv(kGL_PACK_ROW_LENGTH, &v);
    ctx->shadow_pack_row_length = v;
    v = 0;
    pgl->GetIntegerv(kGL_PACK_SKIP_ROWS, &v);
    ctx->shadow_pack_skip_rows = v;
    v = 0;
    pgl->GetIntegerv(kGL_PACK_SKIP_PIXELS, &v);
    ctx->shadow_pack_skip_pixels = v;
    v = 4;
    pgl->GetIntegerv(kGL_PACK_ALIGNMENT, &v);
    ctx->shadow_pack_alignment = v;
    if (pgl->IsEnabled) {
        ctx->shadow_scissor_enabled = (pgl->IsEnabled(kGL_SCISSOR_TEST) != 0);
    }
    ctx->shadow_pack_dirty = false;
}

void destroy_resolve_fbo_gl(rdna4_gl_present_state *st, const present_gl_vtbl *pgl) {
    if (st->resolve_fbo != 0 && pgl->DeleteFramebuffers) {
        pgl->DeleteFramebuffers(1, &st->resolve_fbo);
    }
    if (st->resolve_tex != 0 && pgl->DeleteTextures) {
        pgl->DeleteTextures(1, &st->resolve_tex);
    }
    st->resolve_fbo = 0;
    st->resolve_tex = 0;
    st->resolve_w = 0;
    st->resolve_h = 0;
}

bool ensure_resolve_fbo_gl(rdna4_gl_present_state *st, const present_gl_vtbl *pgl,
                           uint32_t w, uint32_t h, uint32_t saved_draw_fbo) {
    if (st->resolve_fbo != 0 && st->resolve_w == w && st->resolve_h == h) {
        return true;
    }
    if (!pgl->GenFramebuffers || !pgl->GenTextures || !pgl->BindTexture ||
        !pgl->TexImage2D || !pgl->BindFramebuffer || !pgl->FramebufferTexture2D ||
        !pgl->BlitFramebuffer) {
        return false;
    }
    destroy_resolve_fbo_gl(st, pgl);

    int saved_tex = 0;
    int saved_unpack_pbo = 0;
    if (pgl->GetIntegerv) {
        pgl->GetIntegerv(kGL_TEXTURE_BINDING_2D, &saved_tex);
        pgl->GetIntegerv(kGL_PIXEL_UNPACK_BUFFER_BINDING, &saved_unpack_pbo);
    }
    if (saved_unpack_pbo != 0 && pgl->BindBuffer) {
        pgl->BindBuffer(kGL_PIXEL_UNPACK_BUFFER, 0);
    }

    pgl->GenTextures(1, &st->resolve_tex);
    pgl->BindTexture(kGL_TEXTURE_2D, st->resolve_tex);
    if (pgl->TexParameteri) {
        pgl->TexParameteri(kGL_TEXTURE_2D, kGL_TEXTURE_MIN_FILTER, static_cast<int>(kGL_NEAREST));
        pgl->TexParameteri(kGL_TEXTURE_2D, kGL_TEXTURE_MAG_FILTER, static_cast<int>(kGL_NEAREST));
    }
    pgl->TexImage2D(kGL_TEXTURE_2D, 0, static_cast<int>(kGL_RGBA8),
                    static_cast<int>(w), static_cast<int>(h), 0,
                    kGL_RGBA, kGL_UNSIGNED_BYTE, nullptr);
    pgl->BindTexture(kGL_TEXTURE_2D, static_cast<unsigned int>(saved_tex));
    if (saved_unpack_pbo != 0 && pgl->BindBuffer) {
        pgl->BindBuffer(kGL_PIXEL_UNPACK_BUFFER, static_cast<unsigned int>(saved_unpack_pbo));
    }

    pgl->GenFramebuffers(1, &st->resolve_fbo);
    pgl->BindFramebuffer(kGL_DRAW_FRAMEBUFFER, st->resolve_fbo);
    pgl->FramebufferTexture2D(kGL_DRAW_FRAMEBUFFER, kGL_COLOR_ATTACHMENT0,
                              kGL_TEXTURE_2D, st->resolve_tex, 0);
    pgl->BindFramebuffer(kGL_DRAW_FRAMEBUFFER, saved_draw_fbo);

    st->resolve_w = w;
    st->resolve_h = h;
    return st->resolve_fbo != 0;
}

void teardown_pbo_ring_gl(rdna4_gl_present_state *st, const present_gl_vtbl *pgl,
                          bool &pbo_binding_touched) {
    /* Wait for any background copy_queue memcpy before unmapping/deleting PBOs */
    if (st->copy_queue) {
        dispatch_sync(st->copy_queue, ^{});
    }
    for (uint32_t i = 0; i < kMaxInflightCap; ++i) {
        if (st->frame_fences[i] != nullptr && pgl->DeleteSync) {
            pgl->DeleteSync(st->frame_fences[i]);
            st->frame_fences[i] = nullptr;
        }
        st->frame_fence_seq[i] = 0ULL;
    }
    st->frame_fence_cursor = 0;
    st->next_frame_seq = 0ULL;
    st->last_completed_frame_seq = 0ULL;
    for (uint32_t i = 0; i < kNumPbos; ++i) {
        uint32_t cur = st->slot_state[i].load(std::memory_order_acquire);
        if (cur == SLOT_NEEDS_UNMAP && st->pbos[i] != 0 && pgl->BindBuffer && pgl->UnmapBuffer) {
            pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, st->pbos[i]);
            pgl->UnmapBuffer(kGL_PIXEL_PACK_BUFFER);
            pbo_binding_touched = true;
        }
        if (st->slot_fences[i] != nullptr && pgl->DeleteSync) {
            pgl->DeleteSync(st->slot_fences[i]);
            st->slot_fences[i] = nullptr;
        }
        st->slot_frame_seq[i] = 0ULL;
        st->slot_seq[i] = 0;
        st->slot_inverted[i] = false;
        st->slot_state[i].store(SLOT_FREE, std::memory_order_relaxed);
    }
    st->next_pbo_seq = 0;
    bool any_pbo = false;
    for (uint32_t i = 0; i < kNumPbos; ++i) {
        if (st->pbos[i] != 0) {
            any_pbo = true;
        }
    }
    if (any_pbo && pgl->DeleteBuffers) {
        pgl->DeleteBuffers(static_cast<int>(kNumPbos), st->pbos);
    }
    for (uint32_t i = 0; i < kNumPbos; ++i) {
        st->pbos[i] = 0;
    }
    st->pbo_alloc_bytes = 0;
    st->pbo_cursor = 0;
    st->pbo_primed = false;
    st->next_readback_ns = 0;
    st->prev_flush_ns = 0;
    st->ema_frame_ns = 0;
}

} /* anonymous namespace */

extern "C" {

struct rdna4_gl_present_state *rdna4_gl_present_create(uint32_t width, uint32_t height) {
    @autoreleasepool {
        auto *state = new rdna4_gl_present_state();
        uint32_t w = (width > 0 && width <= 16384u) ? width : 64u;
        uint32_t h = (height > 0 && height <= 16384u) ? height : 64u;
        for (uint32_t i = 0; i < kNumSurfaces; ++i) {
            state->surfaces[i] = nullptr;
        }
        state->surf_idx = 0;
        state->owns_surface = false;
        state->metal_layer = nil;
        state->last_flush_mach_time = 0;
        state->latest_ready_gen.store(0, std::memory_order_relaxed);
        state->commit_token = std::make_shared<present_commit_token>();

        dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        state->copy_queue = dispatch_queue_create("com.rdna4intosh.gl.present", qattr);

        state->owner_egl_ctx.store(nullptr, std::memory_order_relaxed);
        for (uint32_t i = 0; i < kMaxInflightCap; ++i) {
            state->frame_fences[i] = nullptr;
            state->frame_fence_seq[i] = 0ULL;
        }
        state->frame_fence_cursor = 0;
        state->next_frame_seq = 0ULL;
        state->last_completed_frame_seq = 0ULL;

        for (uint32_t i = 0; i < kNumPbos; ++i) {
            state->pbos[i] = 0;
            state->slot_fences[i] = nullptr;
            state->slot_frame_seq[i] = 0ULL;
            state->slot_seq[i] = 0;
            state->slot_inverted[i] = false;
            state->slot_state[i].store(SLOT_FREE, std::memory_order_relaxed);
        }
        state->next_pbo_seq = 0;
        state->pbo_alloc_bytes = 0;
        state->pbo_cursor = 0;
        state->pbo_primed = false;
        state->pack_invert_probed = false;
        state->pack_invert_supported = false;
        state->next_readback_ns = 0;
        state->prev_flush_ns = 0;
        state->ema_frame_ns = 0;
        state->pbo_dirty.store(false, std::memory_order_relaxed);

        state->resolve_fbo = 0;
        state->resolve_tex = 0;
        state->resolve_w = 0;
        state->resolve_h = 0;

        state->stats_frames = 0;
        state->stats_readbacks = 0;
        state->stats_copies = 0;
        state->stats_busy_skips = 0;
        state->stats_fence_timeouts = 0;
        state->stats_total_ns = 0;
        state->stats_max_ns = 0;

        create_owned_surfaces_locked(state, w, h, false);
        return state;
    }
}

void rdna4_gl_present_drain(struct rdna4_gl_present_state *state) {
    if (!state) {
        return;
    }
    if (state->copy_queue) {
        dispatch_sync(state->copy_queue, ^{});
    }
    /* If called on the thread where this presenter's EGLContext is currently bound
     * (e.g. rdna4_gl_destroy_context before eglDestroyContext), cleanly delete all
     * live per-frame pacing fences and PBO fences. */
    void *owner_ctx = state->owner_egl_ctx.load(std::memory_order_acquire);
    if (owner_ctx != nullptr) {
        const rdna4_egl_vtbl *egl = rdna4_gl_ensure_zink_loaded();
        if (egl && egl->loaded && egl->eglGetCurrentContext &&
            egl->eglGetCurrentContext() == owner_ctx) {
            const present_gl_vtbl *pgl = ensure_present_gl();
            if (pgl && pgl->DeleteSync) {
                for (uint32_t i = 0; i < kMaxInflightCap; ++i) {
                    if (state->frame_fences[i] != nullptr) {
                        pgl->DeleteSync(state->frame_fences[i]);
                        state->frame_fences[i] = nullptr;
                    }
                    state->frame_fence_seq[i] = 0ULL;
                }
                state->frame_fence_cursor = 0;
                state->next_frame_seq = 0ULL;
                state->last_completed_frame_seq = 0ULL;
                for (uint32_t i = 0; i < kNumPbos; ++i) {
                    if (state->slot_fences[i] != nullptr) {
                        pgl->DeleteSync(state->slot_fences[i]);
                        state->slot_fences[i] = nullptr;
                    }
                    state->slot_frame_seq[i] = 0ULL;
                    if (state->slot_state[i].load(std::memory_order_acquire) == SLOT_GPU_BUSY) {
                        state->slot_state[i].store(SLOT_FREE, std::memory_order_release);
                    }
                }
            }
        }
    }
}

void rdna4_gl_present_destroy(struct rdna4_gl_present_state *state) {
    if (!state) {
        return;
    }
    if (state->commit_token) {
        state->commit_token->alive.store(false, std::memory_order_release);
    }
    rdna4_gl_present_drain(state);
    if (state->commit_token) {
        std::lock_guard<std::mutex> pguard(state->commit_token->pending_lock);
        if (state->commit_token->pending_surf) {
            CFRelease(state->commit_token->pending_surf);
            state->commit_token->pending_surf = nullptr;
        }
        if (state->commit_token->committed_surf) {
            CFRelease(state->commit_token->committed_surf);
            state->commit_token->committed_surf = nullptr;
        }
    }
    for (uint32_t i = 0; i < kMaxInflightCap; ++i) {
        state->frame_fences[i] = nullptr;
        state->frame_fence_seq[i] = 0ULL;
    }
    for (uint32_t i = 0; i < kNumPbos; ++i) {
        state->slot_fences[i] = nullptr;
        state->slot_frame_seq[i] = 0ULL;
    }
    {
        std::lock_guard<std::mutex> guard(state->lock);
        release_surfaces_locked(state);
        state->metal_layer = nil;
    }
    delete state;
}

int rdna4_gl_present_resize(struct rdna4_gl_present_state *state, uint32_t width, uint32_t height) {
    if (!state || width == 0 || height == 0 || width > 16384u || height > 16384u) {
        return -EINVAL;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> guard(state->lock);
        if (!state->owns_surface) {
            return 0;
        }
        if (state->width == width && state->height == height && state->surfaces[0] != nullptr) {
            return 0;
        }
        create_owned_surfaces_locked(state, width, height, state->metal_layer != nil);
        state->pbo_dirty.store(true, std::memory_order_release);
        return state->surfaces[0] ? 0 : -ENOMEM;
    }
}

int rdna4_gl_present_attach_iosurface(struct rdna4_gl_present_state *state, void *iosurface_ref) {
    if (!state || !iosurface_ref) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    IOSurfaceRef new_surf = static_cast<IOSurfaceRef>(iosurface_ref);
    CFRetain(new_surf);
    release_surfaces_locked(state);
    state->surfaces[0] = new_surf;
    state->surf_idx = 0;
    state->owns_surface = false;
    state->width = static_cast<uint32_t>(IOSurfaceGetWidth(new_surf));
    state->height = static_cast<uint32_t>(IOSurfaceGetHeight(new_surf));
    state->bytes_per_row = static_cast<uint32_t>(IOSurfaceGetBytesPerRow(new_surf));
    state->pbo_dirty.store(true, std::memory_order_release);
    return 0;
}

int rdna4_gl_present_attach_metal_layer(struct rdna4_gl_present_state *state, void *metal_layer) {
    if (!state) {
        return -EINVAL;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    state->metal_layer = metal_layer ? (__bridge CALayer *)metal_layer : nil;
    return 0;
}

void rdna4_gl_present_clear_drawable(struct rdna4_gl_present_state *state) {
    if (!state) {
        return;
    }
    std::lock_guard<std::mutex> guard(state->lock);
    state->metal_layer = nil;
}

bool rdna4_gl_present_has_iosurface(const struct rdna4_gl_present_state *state) {
    if (!state) {
        return false;
    }
    auto *mut = const_cast<rdna4_gl_present_state *>(state);
    std::lock_guard<std::mutex> guard(mut->lock);
    return state->surfaces[0] != nullptr;
}

int rdna4_gl_present_flush(rdna4_gl_context_t *ctx) {
    if (!ctx || !ctx->present) {
        return -EINVAL;
    }
    const bool stats_on = is_present_stats_enabled();
    const uint64_t t_start_ns = stats_on ? now_monotonic_ns() : 0ULL;

    @autoreleasepool {
        rdna4_gl_present_state *st = ctx->present;

        CALayer *strong_layer = nil;
        uint32_t w = 0, h = 0, bpr = 0;
        bool owns_surface = false;
        bool has_surface = false;
        IOSurfaceRef ext_surf = nullptr;
        {
            std::lock_guard<std::mutex> guard(st->lock);
            strong_layer = st->metal_layer;
            owns_surface = st->owns_surface;
            has_surface = (st->surfaces[0] != nullptr);
            w = st->width;
            h = st->height;
            bpr = st->bytes_per_row;
            if (!owns_surface && st->surfaces[0] != nullptr) {
                ext_surf = st->surfaces[0];
                CFRetain(ext_surf);
            }
        }

        const bool need_readback = has_surface && (!owns_surface || strong_layer != nil);
        const bool use_async_pbo = need_readback && owns_surface && (strong_layer != nil);
        IOSurfaceRef immediate_commit_surf = nullptr;
        uint64_t immediate_commit_gen = 0;

        if (ctx->live_zink_active) {
            /* Ensure ctx is current on this thread before issuing GL commands */
            rdna4_gl_context_t *prev_ctx = rdna4_gl_fast_thread_context();
            bool switched_ctx = false;
            if (prev_ctx != ctx) {
                if (rdna4_gl_make_current(ctx) != 0) {
                    if (ext_surf) {
                        CFRelease(ext_surf);
                    }
                    return -EIO;
                }
                switched_ctx = true;
            }
            st->owner_egl_ctx.store(ctx->egl_ctx, std::memory_order_release);

            const present_gl_vtbl *pgl = ensure_present_gl();

            if (!need_readback || w == 0 || h == 0 || !pgl->ReadPixels) {
                if (pgl->Flush) {
                    pgl->Flush();
                }
            } else {
                const uint32_t effective_bpr = (bpr >= w * 4u) ? bpr : (w * 4u);
                const size_t total_bytes = static_cast<size_t>(effective_bpr) * static_cast<size_t>(h);
                const int row_pixels = ((effective_bpr % 4u) == 0u)
                                       ? static_cast<int>(effective_bpr / 4u)
                                       : static_cast<int>(w);

                /* Refresh shadow state ONLY if compat glPopClientAttrib dirtied it (0 calls in Core Profile) */
                sync_shadow_from_gl_if_dirty(ctx, pgl);
                const uint32_t saved_pbo         = ctx->shadow_pack_pbo;
                const uint32_t saved_read_fbo    = ctx->shadow_read_fbo;
                const uint32_t saved_draw_fbo    = ctx->shadow_draw_fbo;
                const int32_t  saved_row_len     = ctx->shadow_pack_row_length;
                const int32_t  saved_skip_rows   = ctx->shadow_pack_skip_rows;
                const int32_t  saved_skip_pixels = ctx->shadow_pack_skip_pixels;
                const int32_t  saved_align       = ctx->shadow_pack_alignment;
                const bool     saved_scissor     = ctx->shadow_scissor_enabled;

                bool pbo_binding_touched = false;
                bool did_flush = false;
                const int32_t swap_interval = ctx->swap_interval.load(std::memory_order_relaxed);

                const bool pbo_capable = use_async_pbo && pgl->GenBuffers && pgl->DeleteBuffers &&
                                         pgl->BindBuffer && pgl->BufferData &&
                                         pgl->MapBufferRange && pgl->UnmapBuffer &&
                                         pgl->FenceSync && pgl->ClientWaitSync && pgl->DeleteSync;

                if (pbo_capable) {
                    /* Rebuild PBO ring on initial creation or resize */
                    if (st->pbo_dirty.exchange(false, std::memory_order_acq_rel) ||
                        st->pbo_alloc_bytes != total_bytes || st->pbos[0] == 0) {
                        teardown_pbo_ring_gl(st, pgl, pbo_binding_touched);
                        destroy_resolve_fbo_gl(st, pgl);

                        pgl->GenBuffers(static_cast<int>(kNumPbos), st->pbos);
                        for (uint32_t i = 0; i < kNumPbos; ++i) {
                            if (st->pbos[i] != 0) {
                                pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, st->pbos[i]);
                                pgl->BufferData(kGL_PIXEL_PACK_BUFFER,
                                                static_cast<ptrdiff_t>(total_bytes),
                                                nullptr, kGL_STREAM_READ);
                                pbo_binding_touched = true;
                            }
                        }
                        st->pbo_alloc_bytes = total_bytes;
                        st->pbo_cursor = 0;
                        st->pbo_primed = false;
                        st->next_readback_ns = 0;
                        st->prev_flush_ns = 0;
                        st->ema_frame_ns = 0;
                    }

                    /* Step 0: Bounded GPU-to-CPU frame pacing pre-wait (default max 2 frames
                     * in flight). Waiting on Frame N - max_inflight BEFORE Step 2 guarantees
                     * that its PBO readback is already complete when Step 2 polls SLOT_GPU_BUSY
                     * (cutting 1 frame of latency and driving busy_skip to 0 while Frame N - 1
                     * keeps the GPU 100% fed with zero bubble). */
                    const uint32_t max_inflight = get_max_inflight();
                    uint32_t pacing_slot = 0u;
                    if (st->pbo_primed && max_inflight > 0u) {
                        pacing_slot = st->frame_fence_cursor % max_inflight;
                        void *old_fence = st->frame_fences[pacing_slot];
                        const uint64_t old_seq = st->frame_fence_seq[pacing_slot];
                        if (old_fence) {
                            const unsigned int wrc = pgl->ClientWaitSync(
                                old_fence, kGL_SYNC_FLUSH_COMMANDS_BIT, kFrameFenceTimeoutNs);
                            if (wrc == kGL_ALREADY_SIGNALED || wrc == kGL_CONDITION_SATISFIED) {
                                if (old_seq > st->last_completed_frame_seq) {
                                    st->last_completed_frame_seq = old_seq;
                                }
                            } else if (wrc == kGL_TIMEOUT_EXPIRED || wrc == kGL_WAIT_FAILED) {
                                st->stats_fence_timeouts++;
                                if (wrc == kGL_WAIT_FAILED && old_seq > 0ULL) {
                                    /* Never wedge a paced PBO slot permanently on GL_WAIT_FAILED */
                                    for (uint32_t i = 0; i < kNumPbos; ++i) {
                                        if (st->slot_state[i].load(std::memory_order_acquire) == SLOT_GPU_BUSY &&
                                            st->slot_fences[i] == nullptr &&
                                            st->slot_frame_seq[i] == old_seq) {
                                            st->slot_frame_seq[i] = 0ULL;
                                            st->slot_state[i].store(SLOT_FREE, std::memory_order_release);
                                        }
                                    }
                                }
                            }
                            pgl->DeleteSync(old_fence);
                            st->frame_fences[pacing_slot] = nullptr;
                            st->frame_fence_seq[pacing_slot] = 0ULL;
                        }
                    }

                    /* Phase-drift-free 60 Hz display-cadence readback scheduling when
                     * swap_interval == 0 (sampled AFTER Step 0 pacing wait so timestamps and
                     * ema_frame_ns reflect true GPU-paced frame cadence): uses a next_readback_ns
                     * accumulator + half-frame EMA slack so ~90 FPS (11 ms) frames hit ~60 Hz
                     * (3:2 nearest-frame) instead of locking into a 45 Hz every-2nd-frame beat.
                     * When swap_interval >= 1, decimation is off (every frame reads back)
                     * and max_inflight bounds GPU queue depth without hardcoding a 60 Hz sleep. */
                    const uint64_t interval_ns = get_readback_interval_ns();
                    const bool decimate_active = (swap_interval == 0 && interval_ns > 0ULL && st->pbo_primed);
                    const uint64_t now_ns = decimate_active ? now_monotonic_ns() : 0ULL;
                    if (decimate_active) {
                        if (st->prev_flush_ns != 0ULL && now_ns > st->prev_flush_ns) {
                            uint64_t dt = now_ns - st->prev_flush_ns;
                            if (dt > 50000000ULL) {
                                dt = 50000000ULL; /* clamp stall spikes */
                            }
                            st->ema_frame_ns = (st->ema_frame_ns == 0ULL)
                                               ? dt
                                               : ((st->ema_frame_ns * 3ULL + dt) / 4ULL);
                        }
                        st->prev_flush_ns = now_ns;
                    }
                    const uint64_t slack_ns = decimate_active
                        ? ((st->ema_frame_ns > 0ULL)
                           ? std::min(st->ema_frame_ns / 2ULL, interval_ns / 2ULL)
                           : (interval_ns / 4ULL))
                        : 0ULL;
                    const bool want_readback_now =
                        (!st->pbo_primed) ||
                        (!decimate_active) ||
                        (now_ns + slack_ns >= st->next_readback_ns);

                    /* Step 1: Unmap any PBOs whose background copy_queue memcpy has finished */
                    for (uint32_t i = 0; i < kNumPbos; ++i) {
                        if (st->slot_state[i].load(std::memory_order_acquire) == SLOT_NEEDS_UNMAP) {
                            if (st->pbos[i] != 0) {
                                pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, st->pbos[i]);
                                pgl->UnmapBuffer(kGL_PIXEL_PACK_BUFFER);
                                pbo_binding_touched = true;
                            }
                            st->slot_state[i].store(SLOT_FREE, std::memory_order_release);
                        }
                    }

                    /* Step 2: ALWAYS poll in-flight SLOT_GPU_BUSY fences on every flush
                     * (decoupled from want_readback_now). Coalesce superseded completed
                     * slots straight to SLOT_FREE and copy ONLY the newest ready frame. */
                    int newest_ready_slot = -1;
                    uint64_t newest_ready_seq = 0;
                    int ready_slots[kNumPbos];
                    uint32_t ready_count = 0;

                    for (uint32_t step = 0; step < kNumPbos; ++step) {
                        const uint32_t idx = (st->pbo_cursor + step) % kNumPbos;
                        if (st->slot_state[idx].load(std::memory_order_acquire) != SLOT_GPU_BUSY) {
                            continue;
                        }
                        const uint64_t fseq = st->slot_frame_seq[idx];
                        void *fence = st->slot_fences[idx];
                        if (fseq > 0ULL && fence == nullptr) {
                            /* Paced frame-fence retirement: Step 0 already waited on Frame N - max_inflight,
                             * so completed PBOs retire here with ZERO glClientWaitSync(0) calls! */
                            if (fseq <= st->last_completed_frame_seq) {
                                st->slot_frame_seq[idx] = 0ULL;
                                ready_slots[ready_count++] = static_cast<int>(idx);
                                if (newest_ready_slot < 0 || st->slot_seq[idx] > newest_ready_seq) {
                                    newest_ready_slot = static_cast<int>(idx);
                                    newest_ready_seq = st->slot_seq[idx];
                                }
                            }
                            continue;
                        }
                        if (!fence) {
                            st->slot_frame_seq[idx] = 0ULL;
                            st->slot_state[idx].store(SLOT_FREE, std::memory_order_relaxed);
                            continue;
                        }
                        /* Legacy unpaced mode (max_inflight == 0): poll per-PBO GLsync */
                        const unsigned int wait_rc = pgl->ClientWaitSync(fence, 0u, 0ULL);
                        if (wait_rc == kGL_ALREADY_SIGNALED || wait_rc == kGL_CONDITION_SATISFIED) {
                            pgl->DeleteSync(fence);
                            st->slot_fences[idx] = nullptr;
                            st->slot_frame_seq[idx] = 0ULL;
                            ready_slots[ready_count++] = static_cast<int>(idx);
                            if (newest_ready_slot < 0 || st->slot_seq[idx] > newest_ready_seq) {
                                newest_ready_slot = static_cast<int>(idx);
                                newest_ready_seq = st->slot_seq[idx];
                            }
                        } else if (wait_rc == kGL_WAIT_FAILED) {
                            /* Never wedge a PBO slot permanently on GL_WAIT_FAILED */
                            pgl->DeleteSync(fence);
                            st->slot_fences[idx] = nullptr;
                            st->slot_frame_seq[idx] = 0ULL;
                            st->slot_state[idx].store(SLOT_FREE, std::memory_order_release);
                        }
                    }

                    for (uint32_t r = 0; r < ready_count; ++r) {
                        const int idx = ready_slots[r];
                        if (idx != newest_ready_slot) {
                            st->slot_state[idx].store(SLOT_FREE, std::memory_order_release);
                        }
                    }

                    if (newest_ready_slot >= 0) {
                        const uint32_t idx = static_cast<uint32_t>(newest_ready_slot);
                        pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, st->pbos[idx]);
                        pbo_binding_touched = true;
                        /* Plain GL_MAP_READ_BIT (OpenGL 4.6 forbids UNSYNCHRONIZED with READ_BIT);
                         * non-blocking because the GPU fence has already signaled. */
                        const void *mapped = pgl->MapBufferRange(
                            kGL_PIXEL_PACK_BUFFER, 0, static_cast<ptrdiff_t>(total_bytes),
                            kGL_MAP_READ_BIT);
                        if (mapped) {
                            IOSurfaceRef avoid_committed = nullptr;
                            IOSurfaceRef avoid_pending = nullptr;
                            get_avoid_surfaces(st->commit_token, &avoid_committed, &avoid_pending);
                            IOSurfaceRef dst_surf = nullptr;
                            {
                                std::lock_guard<std::mutex> guard(st->lock);
                                if (st->owns_surface && st->width == w && st->height == h &&
                                    st->bytes_per_row == bpr) {
                                    dst_surf = acquire_next_owned_surface_locked(
                                        st, true, avoid_committed, avoid_pending);
                                }
                            }
                            if (dst_surf) {
                                st->slot_state[idx].store(SLOT_CPU_COPYING, std::memory_order_release);
                                st->stats_copies++;
                                std::shared_ptr<present_commit_token> tok = st->commit_token;
                                CALayer *layer_ref = strong_layer;
                                const uint32_t copy_h = h;
                                const uint32_t copy_bpr = effective_bpr;
                                const bool copy_inverted = st->slot_inverted[idx];
                                dispatch_async(st->copy_queue, ^{
                                    if (IOSurfaceLock(dst_surf, 0, nullptr) == kIOReturnSuccess) {
                                        void *base = IOSurfaceGetBaseAddress(dst_surf);
                                        if (base) {
                                            if (copy_inverted) {
                                                memcpy(base, mapped,
                                                       static_cast<size_t>(copy_h) * copy_bpr);
                                            } else {
                                                copy_rows_src_forward(static_cast<uint8_t *>(base),
                                                                      static_cast<const uint8_t *>(mapped),
                                                                      copy_h, copy_bpr);
                                            }
                                        }
                                        IOSurfaceUnlock(dst_surf, 0, nullptr);
                                    }
                                    /* Mark PBO ready for GL-thread glUnmapBuffer before committing */
                                    st->slot_state[idx].store(SLOT_NEEDS_UNMAP, std::memory_order_release);

                                    const uint64_t gen =
                                        st->latest_ready_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
                                    publish_and_schedule_commit(layer_ref, dst_surf, gen, tok);
                                });
                            } else {
                                pgl->UnmapBuffer(kGL_PIXEL_PACK_BUFFER);
                                st->slot_state[idx].store(SLOT_FREE, std::memory_order_relaxed);
                            }
                        } else {
                            st->slot_state[idx].store(SLOT_FREE, std::memory_order_relaxed);
                        }
                    }

                    /* Step 3: Enqueue a new readback if due */
                    const uint64_t cur_frame_seq = (max_inflight > 0u) ? (st->next_frame_seq + 1ULL) : 0ULL;
                    int queued_paced_wslot = -1;
                    if (want_readback_now) {
                        /* Pick a free PBO slot (never block if all 3 are busy) */
                        int free_slot = -1;
                        for (uint32_t step = 0; step < kNumPbos; ++step) {
                            const uint32_t idx = (st->pbo_cursor + step) % kNumPbos;
                            if (st->pbos[idx] != 0 &&
                                st->slot_state[idx].load(std::memory_order_acquire) == SLOT_FREE) {
                                free_slot = static_cast<int>(idx);
                                break;
                            }
                        }

                        if (free_slot >= 0) {
                            const uint32_t wslot = static_cast<uint32_t>(free_slot);
                            bool changed_read_fbo = false;
                            bool changed_draw_fbo = false;
                            bool changed_scissor  = false;
                            bool changed_row_len  = false;
                            bool changed_skip_r   = false;
                            bool changed_skip_p   = false;
                            bool changed_align    = false;
                            const bool use_pack_invert = ((effective_bpr % 4u) == 0u) &&
                                                         probe_pack_invert_supported(ctx, st, pgl);

                            /* If default pbuffer is MSAA (samples > 1), resolve on GPU into a
                             * single-sample FBO so Mesa takes try_pbo_readpixels() async DMA path. */
                            unsigned int read_fbo_target = 0;
                            if (ctx->samples > 1 && ensure_resolve_fbo_gl(st, pgl, w, h, saved_draw_fbo)) {
                                if (saved_scissor && pgl->Disable) {
                                    pgl->Disable(kGL_SCISSOR_TEST);
                                    changed_scissor = true;
                                }
                                if (saved_read_fbo != 0 && pgl->BindFramebuffer) {
                                    pgl->BindFramebuffer(kGL_READ_FRAMEBUFFER, 0);
                                    changed_read_fbo = true;
                                }
                                pgl->BindFramebuffer(kGL_DRAW_FRAMEBUFFER, st->resolve_fbo);
                                changed_draw_fbo = true;
                                pgl->BlitFramebuffer(0, 0, static_cast<int>(w), static_cast<int>(h),
                                                     0, 0, static_cast<int>(w), static_cast<int>(h),
                                                     kGL_COLOR_BUFFER_BIT, kGL_NEAREST);
                                read_fbo_target = st->resolve_fbo;
                            }

                            if (pgl->BindFramebuffer &&
                                ((read_fbo_target == 0 && saved_read_fbo != 0 && !changed_read_fbo) ||
                                 (read_fbo_target != 0))) {
                                pgl->BindFramebuffer(kGL_READ_FRAMEBUFFER, read_fbo_target);
                                changed_read_fbo = true;
                            }
                            if (pgl->PixelStorei) {
                                if (saved_row_len != row_pixels) {
                                    pgl->PixelStorei(kGL_PACK_ROW_LENGTH, row_pixels);
                                    changed_row_len = true;
                                }
                                if (saved_skip_rows != 0) {
                                    pgl->PixelStorei(kGL_PACK_SKIP_ROWS, 0);
                                    changed_skip_r = true;
                                }
                                if (saved_skip_pixels != 0) {
                                    pgl->PixelStorei(kGL_PACK_SKIP_PIXELS, 0);
                                    changed_skip_p = true;
                                }
                                if (saved_align != 4) {
                                    pgl->PixelStorei(kGL_PACK_ALIGNMENT, 4);
                                    changed_align = true;
                                }
                                if (use_pack_invert) {
                                    pgl->PixelStorei(kGL_PACK_INVERT_MESA, 1);
                                }
                            }

                            pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, st->pbos[wslot]);
                            pbo_binding_touched = true;
                            st->slot_inverted[wslot] = use_pack_invert;
                            pgl->ReadPixels(0, 0, static_cast<int>(w), static_cast<int>(h),
                                            kGL_BGRA, kGL_UNSIGNED_INT_8_8_8_8_REV, nullptr);
                            st->stats_readbacks++;

                            if (!st->pbo_primed) {
                                /* Frame 0 bootstrap: flush + copy synchronously once so initial frame
                                 * is immediately visible without a 1-frame blank flash. */
                                if (pgl->Flush) {
                                    pgl->Flush();
                                    did_flush = true;
                                }
                                const void *mapped = pgl->MapBufferRange(
                                    kGL_PIXEL_PACK_BUFFER, 0, static_cast<ptrdiff_t>(total_bytes),
                                    kGL_MAP_READ_BIT);
                                if (mapped) {
                                    IOSurfaceRef avoid_committed = nullptr;
                                    IOSurfaceRef avoid_pending = nullptr;
                                    get_avoid_surfaces(st->commit_token, &avoid_committed, &avoid_pending);
                                    IOSurfaceRef boot_surf = nullptr;
                                    {
                                        std::lock_guard<std::mutex> guard(st->lock);
                                        if (st->owns_surface && st->width == w && st->height == h &&
                                            st->bytes_per_row == bpr) {
                                            boot_surf = acquire_next_owned_surface_locked(
                                                st, true, avoid_committed, avoid_pending);
                                        }
                                    }
                                    if (boot_surf) {
                                        if (IOSurfaceLock(boot_surf, 0, nullptr) == kIOReturnSuccess) {
                                            void *base = IOSurfaceGetBaseAddress(boot_surf);
                                            if (base) {
                                                if (use_pack_invert) {
                                                    memcpy(base, mapped,
                                                           static_cast<size_t>(h) * effective_bpr);
                                                } else {
                                                    copy_rows_src_forward(static_cast<uint8_t *>(base),
                                                                          static_cast<const uint8_t *>(mapped),
                                                                          h, effective_bpr);
                                                }
                                            }
                                            IOSurfaceUnlock(boot_surf, 0, nullptr);
                                        }
                                        immediate_commit_gen =
                                            st->latest_ready_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
                                        immediate_commit_surf = boot_surf; /* transfers retain */
                                        st->stats_copies++;
                                    }
                                    pgl->UnmapBuffer(kGL_PIXEL_PACK_BUFFER);
                                }
                                st->pbo_primed = true;
                                const uint64_t boot_now = now_monotonic_ns();
                                st->prev_flush_ns = boot_now;
                                st->next_readback_ns = boot_now + interval_ns;
                                st->ema_frame_ns = 0ULL;
                                st->pbo_cursor = (wslot + 1u) % kNumPbos;
                            } else {
                                /* Async Frame >= 1: when paced (max_inflight > 0), reuse Step 4's
                                 * single per-frame pacing fence (eliminating the duplicate glFenceSync
                                 * and Step 2 glClientWaitSync(0) calls); keep per-PBO GLsync only for
                                 * legacy max_inflight == 0 mode. */
                                if (max_inflight > 0u) {
                                    st->slot_fences[wslot] = nullptr;
                                    st->slot_frame_seq[wslot] = cur_frame_seq;
                                    queued_paced_wslot = static_cast<int>(wslot);
                                } else {
                                    st->slot_fences[wslot] = pgl->FenceSync(kGL_SYNC_GPU_COMMANDS_COMPLETE, 0u);
                                    st->slot_frame_seq[wslot] = 0ULL;
                                }
                                st->slot_seq[wslot] = ++st->next_pbo_seq;
                                st->slot_state[wslot].store(SLOT_GPU_BUSY, std::memory_order_release);
                                st->pbo_cursor = (wslot + 1u) % kNumPbos;
                                if (decimate_active) {
                                    st->next_readback_ns += interval_ns;
                                    if (st->next_readback_ns < now_ns + (interval_ns / 4ULL)) {
                                        /* Clamp after slow frames/stalls so we never burst back-to-back */
                                        st->next_readback_ns = now_ns + interval_ns;
                                    }
                                }
                            }

                            /* Restore ONLY GL state that actually differed from app shadow state */
                            if (pgl->PixelStorei) {
                                if (use_pack_invert) pgl->PixelStorei(kGL_PACK_INVERT_MESA, 0);
                                if (changed_row_len) pgl->PixelStorei(kGL_PACK_ROW_LENGTH, saved_row_len);
                                if (changed_skip_r)  pgl->PixelStorei(kGL_PACK_SKIP_ROWS, saved_skip_rows);
                                if (changed_skip_p)  pgl->PixelStorei(kGL_PACK_SKIP_PIXELS, saved_skip_pixels);
                                if (changed_align)   pgl->PixelStorei(kGL_PACK_ALIGNMENT, saved_align);
                            }
                            if (changed_read_fbo && pgl->BindFramebuffer) {
                                pgl->BindFramebuffer(kGL_READ_FRAMEBUFFER, saved_read_fbo);
                            }
                            if (changed_draw_fbo && pgl->BindFramebuffer) {
                                pgl->BindFramebuffer(kGL_DRAW_FRAMEBUFFER, saved_draw_fbo);
                            }
                            if (changed_scissor && pgl->Enable) {
                                pgl->Enable(kGL_SCISSOR_TEST);
                            }
                        } else {
                            /* Do NOT advance next_readback_ns on busy_skip: retry immediately
                             * as soon as a PBO slot frees up (eliminates 16 ms blackout). */
                            st->stats_busy_skips++;
                        }
                    }

                    if (pbo_binding_touched && pgl->BindBuffer) {
                        pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, saved_pbo);
                    }

                    /* Step 4: Record Frame N's single pacing fence right before Flush() so
                     * Frame N + max_inflight can pre-wait on it in Step 0 and retire both
                     * Frame N rendering and its PBO ReadPixels without a second glFenceSync. */
                    if (!did_flush) {
                        if (max_inflight > 0u) {
                            void *new_fence = pgl->FenceSync(kGL_SYNC_GPU_COMMANDS_COMPLETE, 0u);
                            if (pgl->Flush) {
                                pgl->Flush();
                                did_flush = true;
                            }
                            if (new_fence != nullptr) {
                                if (st->frame_fences[pacing_slot] != nullptr) {
                                    pgl->DeleteSync(st->frame_fences[pacing_slot]);
                                }
                                st->frame_fences[pacing_slot] = new_fence;
                                st->frame_fence_seq[pacing_slot] = cur_frame_seq;
                                st->next_frame_seq = cur_frame_seq;
                                st->frame_fence_cursor = (pacing_slot + 1u) % max_inflight;
                            } else if (queued_paced_wslot >= 0) {
                                /* FenceSync failed: release PBO slot so it can never wedge */
                                st->slot_frame_seq[queued_paced_wslot] = 0ULL;
                                st->slot_state[queued_paced_wslot].store(SLOT_FREE, std::memory_order_release);
                            }
                        } else if (pgl->Flush) {
                            pgl->Flush();
                            did_flush = true;
                        }
                    }
                } else {
                    /* External IOSurface or PBO-incapable fallback: synchronous readback
                     * (still zero-glGetIntegerv via shadow state). */
                    IOSurfaceRef target_surf = ext_surf;
                    if (!target_surf) {
                        IOSurfaceRef avoid_committed = nullptr;
                        IOSurfaceRef avoid_pending = nullptr;
                        get_avoid_surfaces(st->commit_token, &avoid_committed, &avoid_pending);
                        std::lock_guard<std::mutex> guard(st->lock);
                        target_surf = acquire_next_owned_surface_locked(
                            st, strong_layer != nil, avoid_committed, avoid_pending);
                    } else {
                        CFRetain(target_surf);
                    }

                    if (target_surf) {
                        bool changed_read_fbo = false;
                        bool changed_row_len  = false;
                        bool changed_skip_r   = false;
                        bool changed_skip_p   = false;
                        bool changed_align    = false;
                        const bool use_pack_invert = ((effective_bpr % 4u) == 0u) &&
                                                     probe_pack_invert_supported(ctx, st, pgl);

                        if (pgl->BindFramebuffer && saved_read_fbo != 0) {
                            pgl->BindFramebuffer(kGL_READ_FRAMEBUFFER, 0);
                            changed_read_fbo = true;
                        }
                        if (pgl->BindBuffer && saved_pbo != 0) {
                            pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, 0);
                            pbo_binding_touched = true;
                        }
                        if (pgl->PixelStorei) {
                            if (saved_row_len != row_pixels) {
                                pgl->PixelStorei(kGL_PACK_ROW_LENGTH, row_pixels);
                                changed_row_len = true;
                            }
                            if (saved_skip_rows != 0) {
                                pgl->PixelStorei(kGL_PACK_SKIP_ROWS, 0);
                                changed_skip_r = true;
                            }
                            if (saved_skip_pixels != 0) {
                                pgl->PixelStorei(kGL_PACK_SKIP_PIXELS, 0);
                                changed_skip_p = true;
                            }
                            if (saved_align != 4) {
                                pgl->PixelStorei(kGL_PACK_ALIGNMENT, 4);
                                changed_align = true;
                            }
                            if (use_pack_invert) {
                                pgl->PixelStorei(kGL_PACK_INVERT_MESA, 1);
                            }
                        }

                        if (IOSurfaceLock(target_surf, 0, nullptr) == kIOReturnSuccess) {
                            void *base = IOSurfaceGetBaseAddress(target_surf);
                            if (base) {
                                pgl->ReadPixels(0, 0, static_cast<int>(w), static_cast<int>(h),
                                                kGL_BGRA, kGL_UNSIGNED_INT_8_8_8_8_REV, base);
                                if (!use_pack_invert) {
                                    flip_rows_in_place(static_cast<uint8_t *>(base), h, effective_bpr,
                                                       st->flip_row_buf);
                                }
                            }
                            IOSurfaceUnlock(target_surf, 0, nullptr);
                        }

                        if (pgl->PixelStorei) {
                            if (use_pack_invert) pgl->PixelStorei(kGL_PACK_INVERT_MESA, 0);
                            if (changed_row_len) pgl->PixelStorei(kGL_PACK_ROW_LENGTH, saved_row_len);
                            if (changed_skip_r)  pgl->PixelStorei(kGL_PACK_SKIP_ROWS, saved_skip_rows);
                            if (changed_skip_p)  pgl->PixelStorei(kGL_PACK_SKIP_PIXELS, saved_skip_pixels);
                            if (changed_align)   pgl->PixelStorei(kGL_PACK_ALIGNMENT, saved_align);
                        }
                        if (changed_read_fbo && pgl->BindFramebuffer) {
                            pgl->BindFramebuffer(kGL_READ_FRAMEBUFFER, saved_read_fbo);
                        }
                        if (pbo_binding_touched && pgl->BindBuffer) {
                            pgl->BindBuffer(kGL_PIXEL_PACK_BUFFER, saved_pbo);
                        }
                        if (pgl->Flush) {
                            pgl->Flush();
                        }

                        if (strong_layer != nil) {
                            std::lock_guard<std::mutex> guard(st->lock);
                            immediate_commit_gen = st->latest_ready_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
                            immediate_commit_surf = target_surf; /* transfers retain */
                        } else {
                            CFRelease(target_surf);
                        }
                    }
                }
            }

            /* Note: eglSwapBuffers on Mesa surfaceless pbuffers is a mutex-locked no-op
             * (eglapi.c:1441 returns EGL_TRUE for non-window surfaces), so skip it. */

            /* Apply any cross-thread deferred resize AFTER presenting Frame N so Frame N
             * never flashes blank and Frame N+1 renders into the newly resized pbuffer. */
            rdna4_gl_apply_pending_resize(ctx);

            if (switched_ctx) {
                (void)rdna4_gl_make_current(prev_ctx);
            }
        } else {
            /* Non-live fallback (e.g. unit test without Vulkan ICD): still rotate owned surface */
            if (strong_layer != nil && has_surface) {
                IOSurfaceRef avoid_committed = nullptr;
                IOSurfaceRef avoid_pending = nullptr;
                get_avoid_surfaces(st->commit_token, &avoid_committed, &avoid_pending);
                std::lock_guard<std::mutex> guard(st->lock);
                immediate_commit_surf = acquire_next_owned_surface_locked(
                    st, true, avoid_committed, avoid_pending);
                if (immediate_commit_surf) {
                    immediate_commit_gen = st->latest_ready_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
                }
            }
            rdna4_gl_apply_pending_resize(ctx);
        }

        /* Commit Frame 0 bootstrap or any newly completed copy_queue surface on main thread */
        if (strong_layer != nil) {
            if (immediate_commit_surf != nullptr) {
                std::shared_ptr<present_commit_token> tok = st->commit_token;
                if ([NSThread isMainThread]) {
                    commit_surface_on_main_thread(strong_layer, immediate_commit_surf,
                                                  immediate_commit_gen, tok);
                    CFRelease(immediate_commit_surf);
                } else {
                    publish_and_schedule_commit(strong_layer, immediate_commit_surf,
                                                immediate_commit_gen, tok);
                }
                immediate_commit_surf = nullptr;
            } else if ([NSThread isMainThread]) {
                /* Lock-free check: only lock & commit when copy_queue published a newer IOSurface */
                std::shared_ptr<present_commit_token> tok = st->commit_token;
                const uint64_t committed = tok->committed_gen.load(std::memory_order_acquire);
                if (tok->published_gen.load(std::memory_order_acquire) > committed) {
                    IOSurfaceRef ready_surf = nullptr;
                    uint64_t ready_gen = 0;
                    {
                        std::lock_guard<std::mutex> guard(tok->pending_lock);
                        if (tok->pending_surf && tok->pending_gen > committed) {
                            ready_surf = tok->pending_surf;
                            ready_gen = tok->pending_gen;
                            tok->pending_surf = nullptr;
                        }
                    }
                    if (ready_surf) {
                        commit_surface_on_main_thread(strong_layer, ready_surf, ready_gen, tok);
                        CFRelease(ready_surf);
                    }
                }
            }
        } else if (immediate_commit_surf != nullptr) {
            CFRelease(immediate_commit_surf);
        }

        if (ext_surf) {
            CFRelease(ext_surf);
        }

        ctx->frames_presented.fetch_add(1, std::memory_order_relaxed);

        if (stats_on) {
            const uint64_t dt_ns = now_monotonic_ns() - t_start_ns;
            st->stats_frames++;
            st->stats_total_ns += dt_ns;
            if (dt_ns > st->stats_max_ns) {
                st->stats_max_ns = dt_ns;
            }
            if ((st->stats_frames % 120ULL) == 0ULL) {
                const double avg_ms = static_cast<double>(st->stats_total_ns) /
                                      static_cast<double>(st->stats_frames) / 1e6;
                const double max_ms = static_cast<double>(st->stats_max_ns) / 1e6;
                const uint64_t iv = get_readback_interval_ns();
                fprintf(stderr,
                        "[rdna4-gl-present] frames=%llu readbacks=%llu copies=%llu busy_skip=%llu "
                        "fence_to=%llu gl_avg=%.3fms max=%.3fms (interval_ms=%.1f swap_interval=%d max_inflight=%u)\n",
                        static_cast<unsigned long long>(st->stats_frames),
                        static_cast<unsigned long long>(st->stats_readbacks),
                        static_cast<unsigned long long>(st->stats_copies),
                        static_cast<unsigned long long>(st->stats_busy_skips),
                        static_cast<unsigned long long>(st->stats_fence_timeouts),
                        avg_ms, max_ms, static_cast<double>(iv) / 1e6,
                        static_cast<int>(ctx->swap_interval.load(std::memory_order_relaxed)),
                        static_cast<unsigned int>(get_max_inflight()));
                st->stats_frames = 0;
                st->stats_readbacks = 0;
                st->stats_copies = 0;
                st->stats_busy_skips = 0;
                st->stats_fence_timeouts = 0;
                st->stats_total_ns = 0;
                st->stats_max_ns = 0;
            }
        }
        return 0;
    }
}

} /* extern "C" */
