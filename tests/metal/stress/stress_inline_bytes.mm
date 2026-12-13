/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * stress_inline_bytes.mm — LANE B1 memory-safety stress for the command-buffer
 * inline arenas (RDNA4MTLCommandBuffer.mm):
 *   -appendInlineBytes:length:  inline cap (512) -> overflow vector transition,
 *      offset continuity, NULL/0 handling, and adversarial lengths
 *      (SIZE_MAX, SIZE_MAX/2, ...) via FORKED probe processes so an abort in a
 *      probe cannot mask later findings.
 *   - appendRenderPass: overflow past kInlineRPCap=4.
 *   - appendPacket: cb_grow_packets arena growth (inline -> heap, 4x realloc).
 *   - setVertexBytes/setFragmentBytes end-to-end through commit + wait.
 *
 * Run under ASan+UBSan with RDNA4_SIM=1.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <objc/message.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "RDNA4MTLInternal.h"
#include "rdna4_vk_backend.h"

static int g_findings = 0;

static void finding(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
static void finding(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FINDING: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    g_findings++;
}

static id<MTLDevice> make_device(NSString *cacheDir) {
    Class devCls = objc_getClass("RDNA4MTLDevice");
    if (!devCls) return nil;
    return ((id (*)(id, SEL, id))objc_msgSend)(
        devCls, sel_registerName("newStandaloneDeviceWithCacheDir:"), cacheDir);
}

/* Fresh command buffer for arena tests */
static RDNA4MTLCommandBuffer *fresh_cb(id<MTLCommandQueue> q) {
    return (RDNA4MTLCommandBuffer *)[q commandBuffer];
}

static void expect_off(uint64_t got, uint64_t want, const char *what) {
    if (got != want)
        finding("%s: appendInlineBytes returned offset %llu, expected %llu",
                what, (unsigned long long)got, (unsigned long long)want);
}

/* =====================================================================
 * 1. NULL / zero / small appends + offset continuity
 * ===================================================================== */
static void case_small_appends(id<MTLCommandQueue> q) {
    uint8_t data[600];
    memset(data, 0xC3, sizeof(data));

    RDNA4MTLCommandBuffer *cb = fresh_cb(q);
    expect_off([cb appendInlineBytes:NULL length:0], 0, "NULL/0");
    expect_off([cb appendInlineBytes:data length:0], 0, "ptr/0");
    expect_off([cb appendInlineBytes:NULL length:100], 0, "NULL/100");

    /* offset continuity: each append lands at 16-byte aligned offset */
    uint64_t o0 = [cb appendInlineBytes:data length:1];      /* @0   */
    uint64_t o1 = [cb appendInlineBytes:data length:15];     /* @16  */
    uint64_t o2 = [cb appendInlineBytes:data length:16];     /* @32  */
    uint64_t o3 = [cb appendInlineBytes:data length:1];      /* @48  */
    uint64_t o4 = [cb appendInlineBytes:data length:300];    /* @64  */
    uint64_t o5 = [cb appendInlineBytes:data length:10];     /* @368 */
    expect_off(o0, 0, "small[0]");
    expect_off(o1, 16, "small[1]");
    expect_off(o2, 32, "small[2]");
    expect_off(o3, 48, "small[3]");
    expect_off(o4, 64, "small[4]");
    expect_off(o5, 368, "small[5]");
    if ((o5 + 10) > 512) finding("small appends exceeded inline cap unexpectedly");
}

/* =====================================================================
 * 2. Exact-cap boundary and inline -> overflow transition
 * ===================================================================== */
static void case_cap_boundary(id<MTLCommandQueue> q) {
    uint8_t data[1024];
    memset(data, 0x5A, sizeof(data));

    /* exact 512 fill */
    RDNA4MTLCommandBuffer *cb = fresh_cb(q);
    expect_off([cb appendInlineBytes:data length:512], 0, "exact-512");
    uint64_t o = [cb appendInlineBytes:data length:1]; /* forces overflow path */
    if (o != 512) finding("cap-boundary: overflow append offset %llu != 512",
                          (unsigned long long)o);

    /* first append already overflows */
    RDNA4MTLCommandBuffer *cb2 = fresh_cb(q);
    expect_off([cb2 appendInlineBytes:data length:513], 0, "first-513");
    uint64_t o2 = [cb2 appendInlineBytes:data length:700];
    if (o2 < 513) finding("cap-boundary: post-overflow offset %llu regressed",
                          (unsigned long long)o2);

    /* 511 + 1 == exactly full, then 1 more byte overflows */
    RDNA4MTLCommandBuffer *cb3 = fresh_cb(q);
    [cb3 appendInlineBytes:data length:511]; /* @0 */
    uint64_t o3 = [cb3 appendInlineBytes:data length:1]; /* @512 */
    expect_off(o3, 512, "511+1");
    [cb3 appendInlineBytes:data length:1]; /* overflow */
}

/* =====================================================================
 * 3. Overflow growth + commit through the batch path
 * ===================================================================== */
static void case_overflow_commit(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    std::vector<uint8_t> big(70000);
    memset(big.data(), 0x77, big.size());
    RDNA4MTLCommandBuffer *cb = fresh_cb(q);
    /* keep the buffer alive across commit via resource retention */
    id<MTLBuffer> keep = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    (void)keep;
    uint64_t off = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t o = [cb appendInlineBytes:big.data() + i * 8000 length:8000];
        if (o < off) finding("overflow-commit: offset regressed %llu -> %llu",
                             (unsigned long long)off, (unsigned long long)o);
        off = o;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError)
        finding("overflow-commit: CB error: %s",
                cb.error ? cb.error.localizedDescription.UTF8String : "?");
}

/* =====================================================================
 * 4. appendRenderPass overflow past kInlineRPCap=4
 * ===================================================================== */
static void case_renderpass_overflow(id<MTLCommandQueue> q) {
    RDNA4MTLCommandBuffer *cb = fresh_cb(q);
    rdna4_cmd_render_pass_t rp;
    memset(&rp, 0, sizeof(rp));
    rp.color_count = 1;
    rp.render_width = 16;
    rp.render_height = 16;
    rp.sample_count = 1;
    for (uint32_t i = 0; i < 10; i++) {
        uint32_t idx = [cb appendRenderPass:&rp];
        if (idx != i) finding("rp-overflow: index %u returned, expected %u", idx, i);
    }
    uint32_t z = [cb appendRenderPass:NULL];
    if (z != 0) finding("rp-overflow: NULL rp returned %u", z);
    [cb commit];
    [cb waitUntilCompleted];
}

/* =====================================================================
 * 5. appendPacket arena growth (cb_grow_packets)
 * ===================================================================== */
static void case_packet_growth(id<MTLCommandQueue> q) {
    RDNA4MTLCommandBuffer *cb = fresh_cb(q);
    rdna4_cmd_packet_t pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.opcode = RDNA4_CMD_NOP;
    for (int i = 0; i < 100000; i++)
        [cb appendPacket:&pkt];
    [cb appendPacket:NULL]; /* must be a no-op */
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError)
        finding("packet-growth: CB error after 100k appendPacket");
}

/* =====================================================================
 * 6. setVertexBytes / setFragmentBytes end-to-end
 * ===================================================================== */
static void case_set_bytes(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    MTLTextureDescriptor *desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:16 height:16 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    if (!tex) { finding("set-bytes: newTextureWithDescriptor failed"); return; }

    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = tex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);

    std::vector<uint8_t> bytes(8192, 0x3C);
    static const NSUInteger lens[] = {0, 1, 4, 256, 1024, 4096, 8192};
    for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
        RDNA4MTLCommandBuffer *cb = fresh_cb(q);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc setVertexBytes:bytes.data() length:lens[i] atIndex:0];
        [enc setFragmentBytes:bytes.data() length:lens[i] atIndex:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError)
            finding("set-bytes: CB error for length %lu",
                    (unsigned long)lens[i]);
    }
}

/* =====================================================================
 * 7. Adversarial-length probes in forked children
 * ===================================================================== */
typedef uint64_t (*append_fn)(RDNA4MTLCommandBuffer *, const void *, NSUInteger);

static void probe_length(id<MTLCommandQueue> q, NSUInteger length, const char *name,
                         bool expect_graceful) {
    printf("PROBE-BEGIN %s length=%llu\n", name, (unsigned long long)length);
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        /* child: perform the probe and report via exit code.
         * _exit avoids ARC teardown of the copied ObjC graph. */
        uint8_t small[64];
        memset(small, 0xEE, sizeof(small));
        RDNA4MTLCommandBuffer *cb = (RDNA4MTLCommandBuffer *)[q commandBuffer];
        uint64_t off = [cb appendInlineBytes:small length:length];
        if (off == 0) _exit(0);        /* graceful (guard returned 0) */
        _exit(3);                      /* accepted the length */
    }
    int status = 0;
    if (pid > 0) waitpid(pid, &status, 0);
    if (pid < 0) { finding("probe %s: fork failed", name); return; }

    if (WIFSIGNALED(status)) {
        if (expect_graceful) {
            finding("PROBE-CRASH %s length=%llu: child killed by signal %d — "
                    "appendInlineBytes aborts on adversarial length (likely "
                    "uncaught std::bad_alloc/length_error from overflow resize)",
                    name, (unsigned long long)length, WTERMSIG(status));
        } else {
            printf("PROBE-END %s: crashed as suspected (signal %d)\n",
                   name, WTERMSIG(status));
        }
    } else if (WIFEXITED(status)) {
        int rc = WEXITSTATUS(status);
        if (rc == 0) {
            printf("PROBE-END %s: rc=0 (graceful guard)\n", name);
        } else if (rc == 3) {
            finding("PROBE %s length=%llu: accepted without guard (returned "
                    "nonzero offset) — verify no wrap in ov_off+length",
                    name, (unsigned long long)length);
        } else {
            /* rc==1 is ASan's Die() after allocation-size-too-big etc.; any
             * nonzero non-3 exit means the probe process died abnormally. */
            finding("PROBE-CRASH %s length=%llu: child died with exit code %d — "
                    "appendInlineBytes attempts an enormous overflow resize "
                    "(RDNA4MTLCommandBuffer.mm:363) and aborts instead of "
                    "returning 0 like the SIZE_MAX/2 guard does",
                    name, (unsigned long long)length, rc);
        }
    }
    fflush(stdout);
}

static void case_adversarial_lengths(id<MTLCommandQueue> q) {
    /* Guard contract: length > SIZE_MAX/2 must return 0 gracefully */
    probe_length(q, (NSUInteger)(SIZE_MAX / 2 + 1), "max2+1", true);
    probe_length(q, (NSUInteger)SIZE_MAX, "max", true);
    /* Boundary where the guard passes but resize() must allocate ~8 EiB:
     * if this aborts (uncaught C++ exception) it is a robustness bug. */
    probe_length(q, (NSUInteger)(SIZE_MAX / 2), "max2-exact", true);
    probe_length(q, (NSUInteger)(SIZE_MAX / 2 - 1), "max2-1", true);
}

/* ===================================================================== */

int main(int argc, const char **argv) {
    int scale = (argc > 1) ? atoi(argv[1]) : 1;
    printf("stress_inline_bytes: starting (scale=%d)\n", scale);
    fflush(stdout);

    NSString *cacheDir = [NSString stringWithFormat:@"/tmp/rdna4_stress_ib_%d",
                                                     (int)getpid()];
    [[NSFileManager defaultManager] createDirectoryAtPath:cacheDir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];

    @autoreleasepool {
        id<MTLDevice> dev = make_device(cacheDir);
        if (!dev) {
            fprintf(stderr, "FINDING: no RDNA4MTLDevice\n");
            return 2;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "FINDING: newCommandQueue failed\n");
            return 2;
        }

        printf("stress_inline_bytes: [1] NULL/zero/small appends\n");
        case_small_appends(q);

        printf("stress_inline_bytes: [2] cap boundary + overflow transition\n");
        case_cap_boundary(q);

        printf("stress_inline_bytes: [3] overflow growth + commit\n");
        for (int i = 0; i < 3 * scale; i++)
            case_overflow_commit(dev, q);

        printf("stress_inline_bytes: [4] render-pass overflow\n");
        case_renderpass_overflow(q);

        printf("stress_inline_bytes: [5] packet arena growth (100k)\n");
        case_packet_growth(q);

        printf("stress_inline_bytes: [6] setVertexBytes/setFragmentBytes\n");
        case_set_bytes(dev, q);

        printf("stress_inline_bytes: [7] adversarial-length probes (forked)\n");
        case_adversarial_lengths(q);
    }

    [[NSFileManager defaultManager] removeItemAtPath:cacheDir error:nil];
    printf("stress_inline_bytes: DONE — %d findings\n", g_findings);
    return g_findings ? 1 : 0;
}
