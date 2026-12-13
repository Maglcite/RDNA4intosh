/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Ultra-low-overhead Metal 3 Command Queue, Command Buffer, and
 * Render / Compute / Blit Command Encoders.
 *
 * Designed specifically to crush Apple's legacy IOAccelerator overhead
 * (92.33 us/CB on RX 6600) via inline flat packet arenas (zero heap alloc
 * for typical CBs) and non-blocking async 3-frame pipelined submission.
 */

#import "RDNA4MTLInternal.h"

#include <atomic>
#include <cstring>
#include <time.h>
#include <vector>

static inline double rdna4_now_sec(void) {
    return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
}

static NSError *rdna4_cb_make_error(rdna4_vk_ctx_t *ctx, int32_t code) {
    const char *msg = ctx ? rdna4_vk_get_last_error(ctx) : nullptr;
    NSString *desc = (msg && msg[0])
        ? [NSString stringWithUTF8String:msg]
        : [NSString stringWithFormat:@"RDNA4 GPU command buffer execution failed (code=%d)", (int)code];
    return [NSError errorWithDomain:@"org.rdna4intosh.metal"
                               code:(NSInteger)code
                           userInfo:@{NSLocalizedDescriptionKey: desc}];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wobjc-protocol-property-synthesis"

static constexpr uint32_t kInlinePacketCap = 64u;
static constexpr uint32_t kInlineRPCap     = 4u;
static constexpr size_t   kInlineBytesCap  = 512u;

/*
 * Domain of the error recorded when the packet arena cannot grow. It marks the command buffer as
 * incomplete so -commit refuses to submit it. It is deliberately kept out of a dedicated ivar: an
 * ivar would change RDNA4MTLCommandBuffer's instance layout, and a host that has an older copy of
 * this bundle loaded from /Library/GPUBundles at the same time (as the Metal test suite does) would
 * then have two class implementations that disagree on field offsets.
 */
static NSString *const kRDNA4EncodingErrorDomain = @"org.rdna4intosh.metal.encode";

static inline uint32_t mtl_prim_type_to_rdna4(MTLPrimitiveType p) {
    switch (p) {
    case MTLPrimitiveTypePoint:         return RDNA4_PRIM_POINT;
    case MTLPrimitiveTypeLine:          return RDNA4_PRIM_LINE;
    case MTLPrimitiveTypeLineStrip:     return RDNA4_PRIM_LINE_STRIP;
    case MTLPrimitiveTypeTriangle:      return RDNA4_PRIM_TRIANGLE;
    case MTLPrimitiveTypeTriangleStrip: return RDNA4_PRIM_TRIANGLE_STRIP;
    default:                            return RDNA4_PRIM_TRIANGLE;
    }
}

/* =========================================================================
 * RDNA4MTLCommandQueue
 * ========================================================================= */
@implementation RDNA4MTLCommandQueue

+ (void)initialize {
    if (self == [RDNA4MTLCommandQueue class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithDevice:(id<MTLDevice>)device
                           ctx:(rdna4_vk_ctx_t *)ctx
       maxCommandBufferCount:(NSUInteger)maxCount {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _ctx    = ctx;
    _maxCommandBufferCount = maxCount ? maxCount : 64;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (id<MTLCommandBuffer>)commandBuffer {
    return [[RDNA4MTLCommandBuffer alloc] initWithQueue:self ctx:_ctx retainedReferences:YES];
}

- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    return [[RDNA4MTLCommandBuffer alloc] initWithQueue:self ctx:_ctx retainedReferences:NO];
}

- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    BOOL retain = descriptor ? descriptor.retainedReferences : YES;
    return [[RDNA4MTLCommandBuffer alloc] initWithQueue:self ctx:_ctx retainedReferences:retain];
}

- (void)insertDebugCaptureBoundary {}

@end

/* =========================================================================
 * RDNA4MTLCommandBuffer (Inline Flat Command Arena + Async Pipelined Commit)
 * ========================================================================= */
struct RDNA4CBHandlers {
    RDNA4MTLCommandBuffer __strong *cb_keepalive = nil;
    std::vector<MTLCommandBufferHandler> scheduled_handlers;
    std::vector<MTLCommandBufferHandler> completed_handlers;
    std::vector<id<MTLDrawable>>         drawables;
    std::vector<std::pair<RDNA4MTLSharedEvent *, uint64_t>> signal_events;
    std::vector<id>                      retained_objects;
};

static char kRDNA4CompletionQueueKey;
static dispatch_queue_t rdna4_completion_queue(void) {
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("org.rdna4intosh.metal.completion", DISPATCH_QUEUE_SERIAL);
        dispatch_queue_set_specific(q, &kRDNA4CompletionQueueKey, (void *)1, nullptr);
    });
    return q;
}

@interface RDNA4MTLCommandBuffer () {
@public
    RDNA4MTLCommandQueue *_queue;
    rdna4_vk_ctx_t       *_ctx;
    NSString             *_label;
    BOOL                  _retainedReferences;
    BOOL                  _hasAsyncHandlers;
    BOOL                  _hasTextureBinds;
    std::atomic<uint32_t> _status;
    uint64_t              _ticket;
    NSError              *_error;
    double                _kernelStartTime;
    double                _kernelEndTime;
    double                _gpuStartTime;
    double                _gpuEndTime;

    /* Flat packet buffer: inline for <= 64 packets, dynamically grown raw array if > 64 */
    rdna4_cmd_packet_t  _inlinePackets[kInlinePacketCap];
    rdna4_cmd_packet_t *_pktData;
    uint32_t            _packetCount;
    uint32_t            _packetCap;

    /* Inline render pass descriptor storage */
    rdna4_cmd_render_pass_t               _inlineRPs[kInlineRPCap];
    uint32_t                              _rpCount;
    std::vector<rdna4_cmd_render_pass_t> *_overflowRPs;

    /* Inline setVertexBytes/setFragmentBytes/blit-region storage */
    uint8_t               _inlineBytes[kInlineBytesCap];
    size_t                _inlineBytesUsed;
    std::vector<uint8_t> *_overflowBytes;

    /* Lazily allocated ONLY if handlers/drawables/retained refs/events are attached! */
    RDNA4CBHandlers      *_handlers;
    NSMutableDictionary  *_userDictionary;
}
- (void)markEncodingFailure;
@end

static void rdna4_cb_on_scheduled(uint64_t ticket, int status, void *user_ctx) {
    (void)ticket; (void)status;
    auto *h = static_cast<RDNA4CBHandlers *>(user_ctx);
    if (!h) return;
    h->cb_keepalive->_status.store((uint32_t)MTLCommandBufferStatusScheduled, std::memory_order_release);
    for (auto &blk : h->scheduled_handlers) {
        if (blk) blk(h->cb_keepalive);
    }
}

static void rdna4_cb_on_completed(uint64_t ticket, int status, void *user_ctx) {
    auto *h = static_cast<RDNA4CBHandlers *>(user_ctx);
    if (!h) return;
    const double end_t = rdna4_now_sec();
    h->cb_keepalive->_kernelEndTime = end_t;
    h->cb_keepalive->_gpuEndTime    = end_t;
    const uint64_t gpu_ns = rdna4_vk_get_ticket_gpu_duration_ns(h->cb_keepalive->_ctx, ticket);
    if (gpu_ns > 0) {
        h->cb_keepalive->_gpuStartTime = end_t - static_cast<double>(gpu_ns) * 1e-9;
    }
    if (status != 0) {
        if (!h->cb_keepalive->_error) {
            h->cb_keepalive->_error = rdna4_cb_make_error(h->cb_keepalive->_ctx, status);
        }
        h->cb_keepalive->_status.store((uint32_t)MTLCommandBufferStatusError, std::memory_order_release);
    } else {
        h->cb_keepalive->_status.store((uint32_t)MTLCommandBufferStatusCompleted, std::memory_order_release);
    }
    /* Always dispatch presentation, event signaling, user completion handlers, and
     * `delete h` asynchronously onto a GCD queue so releasing cb_keepalive/retained
     * resources can NEVER trigger -[RDNA4MTLDevice dealloc] on watcher_thread! */
    dispatch_async(rdna4_completion_queue(), ^{
        for (id<MTLDrawable> d : h->drawables) {
            [d present];
        }
        for (auto &ev : h->signal_events) {
            if (ev.first) {
                [ev.first setSignaledValue:ev.second];
            }
        }
        for (auto &blk : h->completed_handlers) {
            if (blk) blk(h->cb_keepalive);
        }
        delete h;
    });
}

@implementation RDNA4MTLCommandBuffer

+ (void)initialize {
    if (self == [RDNA4MTLCommandBuffer class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithQueue:(RDNA4MTLCommandQueue *)queue
                          ctx:(rdna4_vk_ctx_t *)ctx
             retainedReferences:(BOOL)retained {
    self = [super init];
    if (!self) return nil;
    _queue              = queue;
    _ctx                = ctx;
    _retainedReferences = retained;
    _hasTextureBinds    = NO;
    _status.store((uint32_t)MTLCommandBufferStatusNotEnqueued, std::memory_order_relaxed);
    _ticket             = 0;
    _pktData            = _inlinePackets;
    _packetCount        = 0;
    _packetCap          = kInlinePacketCap;
    _rpCount            = 0;
    _overflowRPs        = nullptr;
    _inlineBytesUsed    = 0;
    _overflowBytes      = nullptr;
    _handlers           = nullptr;
    return self;
}

- (void)dealloc {
    if (_pktData && _pktData != _inlinePackets) {
        free(_pktData);
        _pktData = nullptr;
    }
    delete _overflowRPs;
    delete _overflowBytes;
    delete _handlers;
}

- (id<MTLDevice>)device { return _queue ? _queue->_device : nil; }
- (id<MTLCommandQueue>)commandQueue { return _queue; }
- (BOOL)retainedReferences { return _retainedReferences; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSError *)error { return _error; }
- (NSMutableDictionary *)userDictionary {
    if (!_userDictionary) {
        _userDictionary = [NSMutableDictionary new];
    }
    return _userDictionary;
}

- (MTLCommandBufferStatus)status {
    uint32_t s = _status.load(std::memory_order_acquire);
    if ((s == (uint32_t)MTLCommandBufferStatusCommitted ||
         s == (uint32_t)MTLCommandBufferStatusScheduled) &&
        _ticket != 0 && _ctx) {
        if (rdna4_vk_is_ticket_complete(_ctx, _ticket)) {
            int32_t err_code = rdna4_vk_get_ticket_status(_ctx, _ticket);
            if (err_code != 0) {
                if (!_error) _error = rdna4_cb_make_error(_ctx, err_code);
                _status.store((uint32_t)MTLCommandBufferStatusError, std::memory_order_release);
                return MTLCommandBufferStatusError;
            }
            if (_gpuEndTime == 0.0) {
                const double end_t = rdna4_now_sec();
                _kernelEndTime = end_t;
                _gpuEndTime    = end_t;
                const uint64_t gpu_ns = rdna4_vk_get_ticket_gpu_duration_ns(_ctx, _ticket);
                if (gpu_ns > 0) {
                    _gpuStartTime = end_t - static_cast<double>(gpu_ns) * 1e-9;
                }
            }
            _status.store((uint32_t)MTLCommandBufferStatusCompleted, std::memory_order_release);
            return MTLCommandBufferStatusCompleted;
        }
    }
    return (MTLCommandBufferStatus)s;
}

- (CFTimeInterval)kernelStartTime { return _kernelStartTime; }
- (CFTimeInterval)kernelEndTime { return _kernelEndTime; }
- (CFTimeInterval)GPUStartTime { return _gpuStartTime; }
- (CFTimeInterval)GPUEndTime { return _gpuEndTime; }

/* Returns false (leaving the arena untouched) when the new buffer cannot be allocated. */
static bool cb_grow_packets(RDNA4MTLCommandBuffer *cb) {
    uint32_t newCap = cb->_packetCap * 4u;
    if (newCap < 1024u) newCap = 1024u;
    rdna4_cmd_packet_t *buf = nullptr;
    if (cb->_pktData == cb->_inlinePackets) {
        buf = (rdna4_cmd_packet_t *)malloc((size_t)newCap * sizeof(rdna4_cmd_packet_t));
        if (!buf) return false;
        memcpy(buf, cb->_inlinePackets, cb->_packetCount * sizeof(rdna4_cmd_packet_t));
    } else {
        buf = (rdna4_cmd_packet_t *)realloc(cb->_pktData, (size_t)newCap * sizeof(rdna4_cmd_packet_t));
        if (!buf) return false;
    }
    cb->_pktData   = buf;
    cb->_packetCap = newCap;
    return true;
}

/* Returns nullptr when the arena is full and cannot grow; the caller MUST NOT write through a null slot. */
static inline rdna4_cmd_packet_t *cb_alloc_pkt(RDNA4MTLCommandBuffer *cb) {
    if (__builtin_expect(cb->_packetCount >= cb->_packetCap, 0)) {
        if (!cb_grow_packets(cb)) return nullptr;
    }
    return &cb->_pktData[cb->_packetCount++];
}

/* Records the first encoding failure; -commit refuses to submit a command buffer carrying it. */
- (void)markEncodingFailure {
    if (_error) return;
    _error = [NSError errorWithDomain:kRDNA4EncodingErrorDomain
                                 code:-1
                             userInfo:@{NSLocalizedDescriptionKey:
                                            @"Out of memory while encoding the command buffer"}];
}

- (void)appendPacket:(const rdna4_cmd_packet_t *)pkt {
    if (!pkt) return;
    if (pkt->opcode == RDNA4_CMD_BIND_VERTEX_TEXTURE ||
        pkt->opcode == RDNA4_CMD_BIND_FRAGMENT_TEXTURE) {
        _hasTextureBinds = YES;
    }
    rdna4_cmd_packet_t *slot = cb_alloc_pkt(self);
    if (!slot) {
        [self markEncodingFailure];
        return;
    }
    *slot = *pkt;
}

- (uint32_t)appendRenderPass:(const rdna4_cmd_render_pass_t *)rp {
    if (!rp) return 0;
    if (!_overflowRPs && _rpCount < kInlineRPCap) {
        uint32_t idx = _rpCount++;
        _inlineRPs[idx] = *rp;
        return idx;
    }
    if (!_overflowRPs) {
        _overflowRPs = new std::vector<rdna4_cmd_render_pass_t>();
        _overflowRPs->reserve(16);
        _overflowRPs->assign(_inlineRPs, _inlineRPs + _rpCount);
    }
    uint32_t idx = (uint32_t)_overflowRPs->size();
    _overflowRPs->push_back(*rp);
    _rpCount = (uint32_t)_overflowRPs->size();
    return idx;
}

- (uint64_t)appendInlineBytes:(const void *)bytes length:(NSUInteger)length {
    if (!bytes || length == 0) return 0;
    /* Wrap-safe caps: aligned + length and ov_off + length must never overflow */
    if (length > (NSUInteger)(SIZE_MAX / 2)) return 0;
    size_t aligned = (_inlineBytesUsed + 15u) & ~15u;
    if (!_overflowBytes && aligned <= kInlineBytesCap &&
        length <= (NSUInteger)(kInlineBytesCap - aligned)) {
        memcpy(_inlineBytes + aligned, bytes, length);
        _inlineBytesUsed = aligned + length;
        return aligned;
    }
    if (!_overflowBytes) {
        _overflowBytes = new std::vector<uint8_t>();
        _overflowBytes->reserve(4096);
        _overflowBytes->assign(_inlineBytes, _inlineBytes + _inlineBytesUsed);
    }
    size_t ov_off = (_overflowBytes->size() + 15u) & ~15u;
    if (ov_off > SIZE_MAX - (size_t)length) return 0;
    _overflowBytes->resize(ov_off + length);
    memcpy(_overflowBytes->data() + ov_off, bytes, length);
    _inlineBytesUsed = _overflowBytes->size();
    return ov_off;
}

- (RDNA4CBHandlers *)ensureHandlers {
    if (!_handlers) _handlers = new RDNA4CBHandlers();
    return _handlers;
}

- (void)retainResourceIfNeeded:(id)obj {
    if (_retainedReferences && obj) {
        [self ensureHandlers]->retained_objects.push_back(obj);
    }
}

- (void)enqueue {
    uint32_t expected = (uint32_t)MTLCommandBufferStatusNotEnqueued;
    _status.compare_exchange_strong(expected, (uint32_t)MTLCommandBufferStatusEnqueued, std::memory_order_acq_rel);
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    [self ensureHandlers]->scheduled_handlers.push_back([block copy]);
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!block) return;
    [self ensureHandlers]->completed_handlers.push_back([block copy]);
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    [self ensureHandlers]->drawables.push_back(drawable);
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    (void)presentationTime;
    [self presentDrawable:drawable];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    (void)duration;
    [self presentDrawable:drawable];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self retainResourceIfNeeded:event];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_WAIT_EVENT;
    pkt.p0     = (uint64_t)(uintptr_t)(__bridge void *)event;
    pkt.p1     = value;
    [self appendPacket:&pkt];
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self retainResourceIfNeeded:event];
    if ([event isKindOfClass:[RDNA4MTLSharedEvent class]]) {
        [self ensureHandlers]->signal_events.push_back({(RDNA4MTLSharedEvent *)event, value});
    }
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SIGNAL_EVENT;
    pkt.p0     = (uint64_t)(uintptr_t)(__bridge void *)event;
    pkt.p1     = value;
    [self appendPacket:&pkt];
}

- (void)commit {
    _kernelStartTime = rdna4_now_sec();
    _gpuStartTime    = _kernelStartTime;

    if ([_error.domain isEqualToString:kRDNA4EncodingErrorDomain]) {
        /* The packet stream is incomplete (arena growth failed): never submit a partial command buffer.
         * Run the scheduled/completed handlers with the error set, but present nothing and signal no
         * events, because no GPU work was ever queued. */
        _status.store((uint32_t)MTLCommandBufferStatusError, std::memory_order_release);
        RDNA4CBHandlers *failed = _handlers;
        _handlers = nullptr;
        if (failed) {
            failed->cb_keepalive = self;
            _hasAsyncHandlers = YES;
            dispatch_async(rdna4_completion_queue(), ^{
                for (auto &blk : failed->scheduled_handlers) {
                    if (blk) blk(failed->cb_keepalive);
                }
                for (auto &blk : failed->completed_handlers) {
                    if (blk) blk(failed->cb_keepalive);
                }
                delete failed;
            });
        }
        return;
    }

    _status.store((uint32_t)MTLCommandBufferStatusCommitted, std::memory_order_release);

    rdna4_submit_batch_t batch = {};
    batch.packets           = _pktData;
    batch.packet_count      = _packetCount;
    batch.render_passes     = _overflowRPs ? _overflowRPs->data() : _inlineRPs;
    batch.render_pass_count = _rpCount;
    batch.inline_data       = _overflowBytes ? _overflowBytes->data() : _inlineBytes;
    batch.inline_data_size  = _inlineBytesUsed;
    batch.no_texture_binds  = !_hasTextureBinds;

    RDNA4CBHandlers *h = nullptr;
    if (_handlers) {
        h = _handlers;
        _handlers = nullptr;
        h->cb_keepalive = self;
        _hasAsyncHandlers = YES;
        batch.scheduled_cb = rdna4_cb_on_scheduled;
        batch.completed_cb = rdna4_cb_on_completed;
        batch.user_ctx     = h;
    }

    if (_ctx) {
        if (__builtin_expect(rdna4_perf_stats_enabled(), 0)) {
            const uint64_t perf_t0 = static_cast<uint64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
            _ticket = rdna4_vk_submit_async(_ctx, &batch);
            rdna4_perf_note_metal_commit(
                static_cast<uint64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) - perf_t0, _packetCount);
        } else {
            _ticket = rdna4_vk_submit_async(_ctx, &batch);
        }
    } else {
        if (h) {
            rdna4_cb_on_scheduled(0, 0, h);
            rdna4_cb_on_completed(0, 0, h);
        } else {
            _status.store((uint32_t)MTLCommandBufferStatusCompleted, std::memory_order_release);
        }
    }
}

- (void)waitUntilScheduled {
    if (!_ctx || _ticket == 0) return;
    /* Flush any coalesced plain CB batch immediately so work is on the GPU! */
    rdna4_vk_flush_pending(_ctx);
    if (_status.load(std::memory_order_acquire) == (uint32_t)MTLCommandBufferStatusCommitted) {
        _status.store((uint32_t)MTLCommandBufferStatusScheduled, std::memory_order_release);
    }
}

- (void)waitUntilCompleted {
    bool wait_ok = true;
    if (_ctx && _ticket != 0) {
        wait_ok = rdna4_vk_wait_ticket(_ctx, _ticket, UINT64_MAX);
    }
    if (_hasAsyncHandlers && !dispatch_get_specific(&kRDNA4CompletionQueueKey)) {
        dispatch_sync(rdna4_completion_queue(), ^{});
    }
    if (_gpuEndTime == 0.0) {
        const double end_t = rdna4_now_sec();
        _kernelEndTime = end_t;
        _gpuEndTime    = end_t;
        const uint64_t gpu_ns = (_ctx && _ticket != 0) ? rdna4_vk_get_ticket_gpu_duration_ns(_ctx, _ticket) : 0;
        if (gpu_ns > 0) {
            _gpuStartTime = end_t - static_cast<double>(gpu_ns) * 1e-9;
        }
    }
    uint32_t cur = _status.load(std::memory_order_acquire);
    int32_t err_code = (_ctx && _ticket != 0) ? rdna4_vk_get_ticket_status(_ctx, _ticket) : 0;
    if (!wait_ok || cur == (uint32_t)MTLCommandBufferStatusError || err_code != 0) {
        if (!_error) _error = rdna4_cb_make_error(_ctx, err_code ? err_code : -4 /* VK_ERROR_DEVICE_LOST */);
        _status.store((uint32_t)MTLCommandBufferStatusError, std::memory_order_release);
    } else {
        _status.store((uint32_t)MTLCommandBufferStatusCompleted, std::memory_order_release);
    }
}

- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    return [[RDNA4MTLRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [[RDNA4MTLComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    (void)dispatchType;
    return [[RDNA4MTLComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)computePassDescriptor {
    (void)computePassDescriptor;
    return [[RDNA4MTLComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    return [[RDNA4MTLBlitCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    (void)blitPassDescriptor;
    return [[RDNA4MTLBlitCommandEncoder alloc] initWithCommandBuffer:self];
}

- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

@end

/* =========================================================================
 * RDNA4MTLRenderCommandEncoder (Full Metal 3 + MSAA + MRT + Tessellation)
 * ========================================================================= */
@interface RDNA4MTLRenderCommandEncoder () {
    RDNA4MTLCommandBuffer *_cb;
    NSString              *_label;
    uint32_t               _rpIndex;
    BOOL                   _ended;
}
@end

static inline void encoder_emit(RDNA4MTLCommandBuffer *cb, const rdna4_cmd_packet_t &pkt) {
    rdna4_cmd_packet_t *slot = cb_alloc_pkt(cb);
    if (!slot) {
        [cb markEncodingFailure];
        return;
    }
    *slot = pkt;
}

@implementation RDNA4MTLRenderCommandEncoder

+ (void)initialize {
    if (self == [RDNA4MTLRenderCommandEncoder class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb
                           descriptor:(MTLRenderPassDescriptor *)desc {
    self = [super init];
    if (!self) return nil;
    _cb = cb;

    rdna4_cmd_render_pass_t rp = {};
    uint32_t max_w = 0, max_h = 0, max_samples = 1;
    uint32_t ca_cnt = 0;

    if (desc) {
        for (NSUInteger i = 0; i < RDNA4_MAX_COLOR_ATTACHMENTS; i++) {
            MTLRenderPassColorAttachmentDescriptor *ca = desc.colorAttachments[i];
            if (!ca || !ca.texture) continue;
            auto &dst = rp.colors[i];
            if ([ca.texture isKindOfClass:[RDNA4MTLTexture class]]) {
                [_cb retainResourceIfNeeded:ca.texture];
                dst.texture = [(RDNA4MTLTexture *)ca.texture vkTexture];
                if (dst.texture) {
                    uint32_t mip_w = dst.texture->desc.width >> ca.level;
                    uint32_t mip_h = dst.texture->desc.height >> ca.level;
                    if (mip_w == 0) mip_w = 1;
                    if (mip_h == 0) mip_h = 1;
                    if (mip_w > max_w) max_w = mip_w;
                    if (mip_h > max_h) max_h = mip_h;
                    if (dst.texture->desc.sample_count > max_samples) max_samples = dst.texture->desc.sample_count;
                }
            }
            if ([ca.resolveTexture isKindOfClass:[RDNA4MTLTexture class]]) {
                [_cb retainResourceIfNeeded:ca.resolveTexture];
                dst.resolve_texture = [(RDNA4MTLTexture *)ca.resolveTexture vkTexture];
            }
            dst.level          = (uint32_t)ca.level;
            dst.slice          = (uint32_t)ca.slice;
            dst.load_action    = (uint32_t)ca.loadAction;
            dst.store_action   = (uint32_t)ca.storeAction;
            dst.clear_color[0] = ca.clearColor.red;
            dst.clear_color[1] = ca.clearColor.green;
            dst.clear_color[2] = ca.clearColor.blue;
            dst.clear_color[3] = ca.clearColor.alpha;
            ca_cnt = (uint32_t)(i + 1);
        }

        if (desc.depthAttachment && desc.depthAttachment.texture) {
            if ([desc.depthAttachment.texture isKindOfClass:[RDNA4MTLTexture class]]) {
                [_cb retainResourceIfNeeded:desc.depthAttachment.texture];
                rp.depth.texture = [(RDNA4MTLTexture *)desc.depthAttachment.texture vkTexture];
                if (rp.depth.texture) {
                    uint32_t mip_w = rp.depth.texture->desc.width >> desc.depthAttachment.level;
                    uint32_t mip_h = rp.depth.texture->desc.height >> desc.depthAttachment.level;
                    if (mip_w == 0) mip_w = 1;
                    if (mip_h == 0) mip_h = 1;
                    if (mip_w > max_w) max_w = mip_w;
                    if (mip_h > max_h) max_h = mip_h;
                    if (rp.depth.texture->desc.sample_count > max_samples) max_samples = rp.depth.texture->desc.sample_count;
                }
            }
            if ([desc.depthAttachment.resolveTexture isKindOfClass:[RDNA4MTLTexture class]]) {
                [_cb retainResourceIfNeeded:desc.depthAttachment.resolveTexture];
                rp.depth.resolve_texture = [(RDNA4MTLTexture *)desc.depthAttachment.resolveTexture vkTexture];
            }
            rp.depth.level        = (uint32_t)desc.depthAttachment.level;
            rp.depth.slice        = (uint32_t)desc.depthAttachment.slice;
            rp.depth.load_action  = (uint32_t)desc.depthAttachment.loadAction;
            rp.depth.store_action = (uint32_t)desc.depthAttachment.storeAction;
            rp.depth.clear_depth  = desc.depthAttachment.clearDepth;
        }

        if (desc.stencilAttachment && desc.stencilAttachment.texture) {
            if ([desc.stencilAttachment.texture isKindOfClass:[RDNA4MTLTexture class]]) {
                [_cb retainResourceIfNeeded:desc.stencilAttachment.texture];
                rp.stencil.texture = [(RDNA4MTLTexture *)desc.stencilAttachment.texture vkTexture];
                if (rp.stencil.texture) {
                    uint32_t mip_w = rp.stencil.texture->desc.width >> desc.stencilAttachment.level;
                    uint32_t mip_h = rp.stencil.texture->desc.height >> desc.stencilAttachment.level;
                    if (mip_w == 0) mip_w = 1;
                    if (mip_h == 0) mip_h = 1;
                    if (mip_w > max_w) max_w = mip_w;
                    if (mip_h > max_h) max_h = mip_h;
                    if (rp.stencil.texture->desc.sample_count > max_samples) max_samples = rp.stencil.texture->desc.sample_count;
                }
            }
            rp.stencil.level         = (uint32_t)desc.stencilAttachment.level;
            rp.stencil.slice         = (uint32_t)desc.stencilAttachment.slice;
            rp.stencil.load_action   = (uint32_t)desc.stencilAttachment.loadAction;
            rp.stencil.store_action  = (uint32_t)desc.stencilAttachment.storeAction;
            rp.stencil.clear_stencil = desc.stencilAttachment.clearStencil;
        }
    }

    rp.color_count   = ca_cnt;
    rp.render_width  = max_w ? max_w : 1;
    rp.render_height = max_h ? max_h : 1;
    rp.sample_count  = max_samples;

    _rpIndex = [_cb appendRenderPass:&rp];

    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BEGIN_RENDER_PASS;
    pkt.u0     = _rpIndex;
    encoder_emit(_cb, pkt);

    /* Emit default full-target viewport & scissor matching Metal spec */
    MTLViewport vp = {0.0, 0.0, (double)rp.render_width, (double)rp.render_height, 0.0, 1.0};
    [self setViewport:vp];
    MTLScissorRect sc = {0, 0, rp.render_width, rp.render_height};
    [self setScissorRect:sc];

    return self;
}

- (id<MTLDevice>)device { return [_cb device]; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (![pipelineState isKindOfClass:[RDNA4MTLRenderPipelineState class]]) return;
    [_cb retainResourceIfNeeded:pipelineState];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_RENDER_PSO;
    pkt.p0     = (uint64_t)(uintptr_t)[(RDNA4MTLRenderPipelineState *)pipelineState vkRenderPso];
    encoder_emit(_cb, pkt);
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    if (![depthStencilState isKindOfClass:[RDNA4MTLDepthStencilState class]]) return;
    [_cb retainResourceIfNeeded:depthStencilState];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_DEPTH_STENCIL;
    pkt.p0     = (uint64_t)(uintptr_t)[(RDNA4MTLDepthStencilState *)depthStencilState vkDepthStencilDesc];
    encoder_emit(_cb, pkt);
}

- (void)setViewport:(MTLViewport)viewport {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_VIEWPORT;
    pkt.f0     = (float)viewport.originX;
    pkt.f1     = (float)viewport.originY;
    pkt.f2     = (float)viewport.width;
    pkt.f3     = (float)viewport.height;
    float zn = (float)viewport.znear;
    float zf = (float)viewport.zfar;
    uint32_t zn_bits = 0, zf_bits = 0;
    memcpy(&zn_bits, &zn, sizeof(uint32_t));
    memcpy(&zf_bits, &zf, sizeof(uint32_t));
    pkt.p0     = (uint64_t)zn_bits;
    pkt.p1     = (uint64_t)zf_bits;
    encoder_emit(_cb, pkt);
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (viewports && count > 0) [self setViewport:viewports[0]];
}

- (void)setScissorRect:(MTLScissorRect)rect {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_SCISSOR;
    pkt.u0     = (uint32_t)rect.x;
    pkt.u1     = (uint32_t)rect.y;
    pkt.p0     = (uint64_t)rect.width;
    pkt.p1     = (uint64_t)rect.height;
    encoder_emit(_cb, pkt);
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (scissorRects && count > 0) [self setScissorRect:scissorRects[0]];
}

- (void)setCullMode:(MTLCullMode)cullMode {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_CULL_MODE;
    pkt.u0     = (uint32_t)cullMode;
    encoder_emit(_cb, pkt);
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_FRONT_FACING;
    pkt.u0     = (uint32_t)frontFacingWinding;
    encoder_emit(_cb, pkt);
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_DEPTH_BIAS;
    pkt.f0     = depthBias;
    pkt.f1     = slopeScale;
    pkt.f2     = clamp;
    encoder_emit(_cb, pkt);
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_DEPTH_CLIP;
    pkt.u0     = (uint32_t)depthClipMode;
    encoder_emit(_cb, pkt);
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_BLEND_COLOR;
    pkt.f0 = red; pkt.f1 = green; pkt.f2 = blue; pkt.f3 = alpha;
    encoder_emit(_cb, pkt);
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    [self setStencilFrontReferenceValue:referenceValue backReferenceValue:referenceValue];
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_STENCIL_REF;
    pkt.u0     = frontReferenceValue;
    pkt.u1     = backReferenceValue;
    encoder_emit(_cb, pkt);
}

/* AppleMetalOpenGLRenderer SPIs! */
- (void)setProvokingVertexMode:(NSUInteger)mode {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_PROVOKING_VERTEX;
    pkt.u0     = (uint32_t)mode;
    encoder_emit(_cb, pkt);
}

- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(uint32_t)index {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_PRIMITIVE_RESTART;
    pkt.u0     = enabled ? 1u : 0u;
    pkt.u1     = index;
    encoder_emit(_cb, pkt);
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (colorAttachmentIndex >= RDNA4_MAX_COLOR_ATTACHMENTS) return;
    rdna4_cmd_render_pass_t *rp = _cb->_overflowRPs
        ? &(*_cb->_overflowRPs)[_rpIndex]
        : &_cb->_inlineRPs[_rpIndex];
    rp->colors[colorAttachmentIndex].store_action = (uint32_t)storeAction;
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    rdna4_cmd_render_pass_t *rp = _cb->_overflowRPs
        ? &(*_cb->_overflowRPs)[_rpIndex]
        : &_cb->_inlineRPs[_rpIndex];
    rp->depth.store_action = (uint32_t)storeAction;
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    rdna4_cmd_render_pass_t *rp = _cb->_overflowRPs
        ? &(*_cb->_overflowRPs)[_rpIndex]
        : &_cb->_inlineRPs[_rpIndex];
    rp->stencil.store_action = (uint32_t)storeAction;
}

/* Vertex / Fragment Buffer, Bytes, Texture & Sampler Bindings */
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:buffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_VERTEX_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [buffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)buffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setVertexBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers offsets:(const NSUInteger [__nonnull])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        [self setVertexBuffer:buffers ? buffers[i] : nil
                       offset:offsets ? offsets[i] : 0
                      atIndex:range.location + i];
    }
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_VERTEX_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 1u; /* offset-only update */
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    uint64_t off = [_cb appendInlineBytes:bytes length:length];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_VERTEX_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 2u; /* inline UBO ring slice */
    pkt.p1     = off;
    pkt.p2     = (uint64_t)length;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:buffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_FRAGMENT_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [buffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)buffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_FRAGMENT_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 1u; /* offset-only update */
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers offsets:(const NSUInteger [__nonnull])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        [self setFragmentBuffer:buffers ? buffers[i] : nil
                         offset:offsets ? offsets[i] : 0
                        atIndex:range.location + i];
    }
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    uint64_t off = [_cb appendInlineBytes:bytes length:length];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_FRAGMENT_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 2u;
    pkt.p1     = off;
    pkt.p2     = (uint64_t)length;
    encoder_emit(_cb, pkt);
}

- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:texture];
    _cb->_hasTextureBinds = YES;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_VERTEX_TEXTURE;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [texture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)texture vkTexture] : 0;
    encoder_emit(_cb, pkt);
}

- (void)setVertexTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        [self setVertexTexture:textures ? textures[i] : nil atIndex:range.location + i];
    }
}

- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:texture];
    _cb->_hasTextureBinds = YES;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_FRAGMENT_TEXTURE;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [texture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)texture vkTexture] : 0;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        [self setFragmentTexture:textures ? textures[i] : nil atIndex:range.location + i];
    }
}

- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:sampler];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_VERTEX_SAMPLER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [sampler isKindOfClass:[RDNA4MTLSamplerState class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLSamplerState *)sampler vkSampler] : 0;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:sampler];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_FRAGMENT_SAMPLER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [sampler isKindOfClass:[RDNA4MTLSamplerState class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLSamplerState *)sampler vkSampler] : 0;
    encoder_emit(_cb, pkt);
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; i++) {
        [self setFragmentSamplerState:samplers ? samplers[i] : nil atIndex:range.location + i];
    }
}

/* Hardware Tessellation Controls (Unigine Heaven 4.0 Extreme!) */
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride {
    [_cb retainResourceIfNeeded:buffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_TESS_FACTOR_BUF;
    pkt.p0     = [buffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)buffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)offset;
    pkt.p2     = (uint64_t)instanceStride;
    encoder_emit(_cb, pkt);
}

- (void)setTessellationFactorScale:(float)scale {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_TESS_FACTOR_SCALE;
    pkt.f0     = scale;
    encoder_emit(_cb, pkt);
}

/* Draw Calls: Direct, Indexed, Instanced, Indirect, and Tessellation Patches! */
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    rdna4_cmd_packet_t *pkt = cb_alloc_pkt(_cb);
    if (!pkt) {
        [_cb markEncodingFailure];
        return;
    }
    pkt->opcode = RDNA4_CMD_DRAW;
    pkt->u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt->p0     = (uint64_t)vertexCount;
    pkt->p1     = 1u;
    pkt->p2     = (uint64_t)vertexStart;
    pkt->p3     = 0u;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW;
    pkt.u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt.p0     = (uint64_t)vertexCount;
    pkt.p1     = (uint64_t)instanceCount;
    pkt.p2     = (uint64_t)vertexStart;
    pkt.p3     = 0u;
    encoder_emit(_cb, pkt);
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW;
    pkt.u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt.p0     = (uint64_t)vertexCount;
    pkt.p1     = (uint64_t)instanceCount;
    pkt.p2     = (uint64_t)vertexStart;
    pkt.p3     = (uint64_t)baseInstance;
    encoder_emit(_cb, pkt);
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [_cb retainResourceIfNeeded:indirectBuffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW_INDIRECT;
    pkt.u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt.p0     = [indirectBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)indirectBuffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)indirectBufferOffset;
    encoder_emit(_cb, pkt);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType
                    indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset
                  instanceCount:1 baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount {
    [self drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType
                    indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset
                  instanceCount:instanceCount baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    [_cb retainResourceIfNeeded:indexBuffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW_INDEXED;
    pkt.u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt.u1     = (indexType == MTLIndexTypeUInt32) ? 1u : 0u;
    pkt.u2     = (uint32_t)baseVertex;
    pkt.p0     = (uint64_t)indexCount;
    pkt.p1     = (uint64_t)instanceCount;
    pkt.p2     = (uint64_t)indexBufferOffset;
    pkt.p3     = [indexBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)indexBuffer vkBuffer] : 0;
    pkt.f0     = static_cast<float>(baseInstance);
    encoder_emit(_cb, pkt);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [_cb retainResourceIfNeeded:indexBuffer];
    [_cb retainResourceIfNeeded:indirectBuffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW_INDEXED_INDIRECT;
    pkt.u0     = mtl_prim_type_to_rdna4(primitiveType);
    pkt.u1     = (indexType == MTLIndexTypeUInt32) ? 1u : 0u;
    pkt.p0     = [indirectBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)indirectBuffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)indirectBufferOffset;
    pkt.p2     = (uint64_t)indexBufferOffset;
    pkt.p3     = [indexBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)indexBuffer vkBuffer] : 0;
    encoder_emit(_cb, pkt);
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
         patchStart:(NSUInteger)patchStart
         patchCount:(NSUInteger)patchCount
   patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      instanceCount:(NSUInteger)instanceCount
       baseInstance:(NSUInteger)baseInstance {
    [_cb retainResourceIfNeeded:patchIndexBuffer];
    (void)patchIndexBufferOffset;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW_PATCHES;
    pkt.u0     = RDNA4_PRIM_PATCH_LIST;
    pkt.u1     = (uint32_t)numberOfPatchControlPoints;
    pkt.p0     = (uint64_t)(patchCount * numberOfPatchControlPoints);
    pkt.p1     = (uint64_t)(instanceCount ? instanceCount : 1);
    pkt.p2     = (uint64_t)(patchStart * numberOfPatchControlPoints);
    pkt.p3     = (uint64_t)baseInstance;
    encoder_emit(_cb, pkt);
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance {
    [_cb retainResourceIfNeeded:patchIndexBuffer];
    [_cb retainResourceIfNeeded:controlPointIndexBuffer];
    (void)patchStart; (void)patchIndexBufferOffset; (void)baseInstance;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DRAW_INDEXED_PATCHES;
    pkt.u0     = RDNA4_PRIM_PATCH_LIST;
    pkt.u1     = 1u; /* UInt32 */
    pkt.p0     = (uint64_t)(patchCount * numberOfPatchControlPoints);
    pkt.p1     = (uint64_t)(instanceCount ? instanceCount : 1);
    pkt.p2     = (uint64_t)controlPointIndexBufferOffset;
    pkt.p3     = [controlPointIndexBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)controlPointIndexBuffer vkBuffer] : 0;
    encoder_emit(_cb, pkt);
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_END_RENDER_PASS;
    encoder_emit(_cb, pkt);
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

@end

/* =========================================================================
 * RDNA4MTLComputeCommandEncoder
 * ========================================================================= */
@interface RDNA4MTLComputeCommandEncoder () {
    RDNA4MTLCommandBuffer *_cb;
    NSString              *_label;
    BOOL                   _ended;
}
@end

@implementation RDNA4MTLComputeCommandEncoder

+ (void)initialize {
    if (self == [RDNA4MTLComputeCommandEncoder class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb {
    self = [super init];
    if (!self) return nil;
    _cb = cb;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BEGIN_COMPUTE;
    encoder_emit(_cb, pkt);
    return self;
}

- (id<MTLDevice>)device { return [_cb device]; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (![state isKindOfClass:[RDNA4MTLComputePipelineState class]]) return;
    [_cb retainResourceIfNeeded:state];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_SET_COMPUTE_PSO;
    pkt.p0     = (uint64_t)(uintptr_t)[(RDNA4MTLComputePipelineState *)state vkComputePso];
    encoder_emit(_cb, pkt);
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:buffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_COMPUTE_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [buffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)buffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_COMPUTE_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 1u;
    pkt.p1     = (uint64_t)offset;
    encoder_emit(_cb, pkt);
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    uint64_t off = [_cb appendInlineBytes:bytes length:length];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_COMPUTE_BUFFER;
    pkt.u0     = (uint32_t)index;
    pkt.u1     = 2u;
    pkt.p1     = off;
    pkt.p2     = (uint64_t)length;
    encoder_emit(_cb, pkt);
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:texture];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_COMPUTE_TEXTURE;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [texture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)texture vkTexture] : 0;
    encoder_emit(_cb, pkt);
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [_cb retainResourceIfNeeded:sampler];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BIND_COMPUTE_SAMPLER;
    pkt.u0     = (uint32_t)index;
    pkt.p0     = [sampler isKindOfClass:[RDNA4MTLSamplerState class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLSamplerState *)sampler vkSampler] : 0;
    encoder_emit(_cb, pkt);
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DISPATCH_THREADGROUPS;
    pkt.u0     = (uint32_t)threadgroupsPerGrid.width;
    pkt.u1     = (uint32_t)threadgroupsPerGrid.height;
    pkt.u2     = (uint32_t)threadgroupsPerGrid.depth;
    pkt.p0     = (uint64_t)threadsPerThreadgroup.width;
    pkt.p1     = (uint64_t)threadsPerThreadgroup.height;
    pkt.p2     = (uint64_t)threadsPerThreadgroup.depth;
    encoder_emit(_cb, pkt);
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid
  threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_DISPATCH_THREADS;
    pkt.u0     = (uint32_t)(threadsPerThreadgroup.width ?: 1);
    pkt.u1     = (uint32_t)(threadsPerThreadgroup.height ?: 1);
    pkt.u2     = (uint32_t)(threadsPerThreadgroup.depth ?: 1);
    pkt.p0     = (uint64_t)threadsPerGrid.width;
    pkt.p1     = (uint64_t)threadsPerGrid.height;
    pkt.p2     = (uint64_t)threadsPerGrid.depth;
    encoder_emit(_cb, pkt);
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_END_COMPUTE;
    encoder_emit(_cb, pkt);
}

@end

/* =========================================================================
 * RDNA4MTLBlitCommandEncoder (Dedicated Transfer/SDMA Queue Operations)
 * ========================================================================= */
@interface RDNA4MTLBlitCommandEncoder () {
    RDNA4MTLCommandBuffer *_cb;
    NSString              *_label;
    BOOL                   _ended;
}
@end

@implementation RDNA4MTLBlitCommandEncoder

+ (void)initialize {
    if (self == [RDNA4MTLBlitCommandEncoder class]) {
        rdna4_install_safe_resolver(self);
    }
}

- (instancetype)initWithCommandBuffer:(RDNA4MTLCommandBuffer *)cb {
    self = [super init];
    if (!self) return nil;
    _cb = cb;
    return self;
}

- (id<MTLDevice>)device { return [_cb device]; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    [_cb retainResourceIfNeeded:sourceBuffer];
    [_cb retainResourceIfNeeded:destinationBuffer];
    uint64_t src_ptr = [sourceBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                       ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)sourceBuffer vkBuffer] : 0;
    uint64_t dst_ptr = [destinationBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                       ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)destinationBuffer vkBuffer] : 0;
    NSUInteger rem = size;
    uint64_t s_off = (uint64_t)sourceOffset;
    uint64_t d_off = (uint64_t)destinationOffset;
    while (rem > 0) {
        uint32_t chunk = (rem > 0x40000000ull) ? 0x40000000u : (uint32_t)rem;
        rdna4_cmd_packet_t pkt = {};
        pkt.opcode = RDNA4_CMD_BLIT_COPY_BUF_TO_BUF;
        pkt.u0     = chunk;
        pkt.p0     = src_ptr;
        pkt.p1     = dst_ptr;
        pkt.p2     = s_off;
        pkt.p3     = d_off;
        encoder_emit(_cb, pkt);
        s_off += chunk;
        d_off += chunk;
        rem   -= chunk;
    }
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    [_cb retainResourceIfNeeded:buffer];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_FILL_BUFFER;
    pkt.u0     = (uint32_t)value;
    pkt.p0     = [buffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)buffer vkBuffer] : 0;
    pkt.p1     = (uint64_t)range.location;
    pkt.p2     = (uint64_t)range.length;
    encoder_emit(_cb, pkt);
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    [_cb retainResourceIfNeeded:texture];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_GEN_MIPMAPS;
    pkt.p0     = [texture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)texture vkTexture] : 0;
    encoder_emit(_cb, pkt);
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [_cb retainResourceIfNeeded:sourceBuffer];
    [_cb retainResourceIfNeeded:destinationTexture];
    rdna4_cmd_blit_region_t reg = {};
    reg.buffer_offset   = (uint64_t)sourceOffset;
    reg.bytes_per_row   = (uint32_t)sourceBytesPerRow;
    reg.bytes_per_image = (uint32_t)sourceBytesPerImage;
    reg.dst_slice       = (uint32_t)destinationSlice;
    reg.dst_level       = (uint32_t)destinationLevel;
    reg.dst_x           = (uint32_t)destinationOrigin.x;
    reg.dst_y           = (uint32_t)destinationOrigin.y;
    reg.dst_z           = (uint32_t)destinationOrigin.z;
    reg.width           = (uint32_t)sourceSize.width;
    reg.height          = (uint32_t)sourceSize.height;
    reg.depth           = (uint32_t)(sourceSize.depth ? sourceSize.depth : 1);
    uint64_t reg_off    = [_cb appendInlineBytes:&reg length:sizeof(reg)];

    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_COPY_BUF_TO_TEX;
    pkt.u0     = (uint32_t)sizeof(reg);
    pkt.p0     = [sourceBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)sourceBuffer vkBuffer] : 0;
    pkt.p1     = [destinationTexture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)destinationTexture vkTexture] : 0;
    pkt.p2     = reg_off;
    encoder_emit(_cb, pkt);
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [_cb retainResourceIfNeeded:sourceTexture];
    [_cb retainResourceIfNeeded:destinationBuffer];
    rdna4_cmd_blit_region_t reg = {};
    reg.buffer_offset   = (uint64_t)destinationOffset;
    reg.bytes_per_row   = (uint32_t)destinationBytesPerRow;
    reg.bytes_per_image = (uint32_t)destinationBytesPerImage;
    reg.src_slice       = (uint32_t)sourceSlice;
    reg.src_level       = (uint32_t)sourceLevel;
    reg.src_x           = (uint32_t)sourceOrigin.x;
    reg.src_y           = (uint32_t)sourceOrigin.y;
    reg.src_z           = (uint32_t)sourceOrigin.z;
    reg.width           = (uint32_t)sourceSize.width;
    reg.height          = (uint32_t)sourceSize.height;
    reg.depth           = (uint32_t)(sourceSize.depth ? sourceSize.depth : 1);
    uint64_t reg_off    = [_cb appendInlineBytes:&reg length:sizeof(reg)];

    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_COPY_TEX_TO_BUF;
    pkt.u0     = (uint32_t)sizeof(reg);
    pkt.p0     = [sourceTexture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)sourceTexture vkTexture] : 0;
    pkt.p1     = [destinationBuffer isKindOfClass:[RDNA4MTLBuffer class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)destinationBuffer vkBuffer] : 0;
    pkt.p2     = reg_off;
    encoder_emit(_cb, pkt);
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [_cb retainResourceIfNeeded:sourceTexture];
    [_cb retainResourceIfNeeded:destinationTexture];
    rdna4_cmd_blit_region_t reg = {};
    reg.src_slice = (uint32_t)sourceSlice;
    reg.src_level = (uint32_t)sourceLevel;
    reg.src_x     = (uint32_t)sourceOrigin.x;
    reg.src_y     = (uint32_t)sourceOrigin.y;
    reg.src_z     = (uint32_t)sourceOrigin.z;
    reg.dst_slice = (uint32_t)destinationSlice;
    reg.dst_level = (uint32_t)destinationLevel;
    reg.dst_x     = (uint32_t)destinationOrigin.x;
    reg.dst_y     = (uint32_t)destinationOrigin.y;
    reg.dst_z     = (uint32_t)destinationOrigin.z;
    reg.width     = (uint32_t)sourceSize.width;
    reg.height    = (uint32_t)sourceSize.height;
    reg.depth     = (uint32_t)(sourceSize.depth ? sourceSize.depth : 1);
    uint64_t reg_off = [_cb appendInlineBytes:&reg length:sizeof(reg)];

    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_COPY_TEX_TO_TEX;
    pkt.u0     = (uint32_t)sizeof(reg);
    pkt.p0     = [sourceTexture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)sourceTexture vkTexture] : 0;
    pkt.p1     = [destinationTexture isKindOfClass:[RDNA4MTLTexture class]]
                 ? (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)destinationTexture vkTexture] : 0;
    pkt.p2     = reg_off;
    encoder_emit(_cb, pkt);
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    (void)options;
    [self copyFromBuffer:sourceBuffer
            sourceOffset:sourceOffset
       sourceBytesPerRow:sourceBytesPerRow
     sourceBytesPerImage:sourceBytesPerImage
              sourceSize:sourceSize
               toTexture:destinationTexture
        destinationSlice:destinationSlice
        destinationLevel:destinationLevel
       destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture
              sourceSlice:sourceSlice
              sourceLevel:sourceLevel
             sourceOrigin:sourceOrigin
               sourceSize:sourceSize
                 toBuffer:destinationBuffer
        destinationOffset:destinationOffset
   destinationBytesPerRow:destinationBytesPerRow
 destinationBytesPerImage:destinationBytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
              toTexture:(id<MTLTexture>)destinationTexture {
    if (!sourceTexture || !destinationTexture) return;
    NSUInteger mips = MIN(sourceTexture.mipmapLevelCount, destinationTexture.mipmapLevelCount);
    NSUInteger slices = MIN(sourceTexture.arrayLength, destinationTexture.arrayLength);
    if (mips == 0) mips = 1;
    if (slices == 0) slices = 1;
    for (NSUInteger sl = 0; sl < slices; sl++) {
        for (NSUInteger lvl = 0; lvl < mips; lvl++) {
            NSUInteger w = MAX((NSUInteger)1, sourceTexture.width >> lvl);
            NSUInteger h = MAX((NSUInteger)1, sourceTexture.height >> lvl);
            NSUInteger d = MAX((NSUInteger)1, sourceTexture.depth >> lvl);
            [self copyFromTexture:sourceTexture
                      sourceSlice:sl
                      sourceLevel:lvl
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, d)
                        toTexture:destinationTexture
                 destinationSlice:sl
                 destinationLevel:lvl
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}

- (void)synchronizeResource:(id<MTLResource>)resource {
    if (!resource) return;
    [_cb retainResourceIfNeeded:resource];
    rdna4_cmd_packet_t pkt = {};
    pkt.opcode = RDNA4_CMD_BLIT_SYNC_RESOURCE;
    if ([resource isKindOfClass:[RDNA4MTLBuffer class]]) {
        pkt.u0 = 0; /* buffer */
        pkt.p0 = (uint64_t)(uintptr_t)[(RDNA4MTLBuffer *)resource vkBuffer];
        encoder_emit(_cb, pkt);
    } else if ([resource isKindOfClass:[RDNA4MTLTexture class]]) {
        pkt.u0 = 1; /* texture */
        pkt.p0 = (uint64_t)(uintptr_t)[(RDNA4MTLTexture *)resource vkTexture];
        encoder_emit(_cb, pkt);
    }
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)slice; (void)level;
    [self synchronizeResource:texture];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture { (void)texture; }

- (void)endEncoding {
    _ended = YES;
}

@end

#pragma clang diagnostic pop
