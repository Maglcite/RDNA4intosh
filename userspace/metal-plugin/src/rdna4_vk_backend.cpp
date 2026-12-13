/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * High-performance Vulkan 1.4 backend for RDNA4MTLDriver.bundle targeting
 * AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / RDNA 4) via RADV + ACO.
 */

#include "rdna4_vk_backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <IOSurface/IOSurface.h>
#include <dispatch/dispatch.h>

namespace {

static constexpr uint32_t kShaderDiskMagic   = 0x53344452u; /* "RD4S" */
static constexpr uint32_t kShaderDiskVersion = 3u;
static constexpr uint32_t kMaxInflightQueue  = 256u;

static std::atomic<uint64_t> g_tmp_file_seq{1};

static inline std::string make_unique_tmp_path(const std::string &base) {
    uint64_t seq = g_tmp_file_seq.fetch_add(1, std::memory_order_relaxed);
    return base + ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);
}

static inline VkColorComponentFlags mtl_color_write_mask_to_vk(uint32_t m) {
    VkColorComponentFlags flags = 0;
    /* Metal: Red=8, Green=4, Blue=2, Alpha=1 -> Vulkan: R=1, G=2, B=4, A=8 */
    if (m & 8u) flags |= VK_COLOR_COMPONENT_R_BIT;
    if (m & 4u) flags |= VK_COLOR_COMPONENT_G_BIT;
    if (m & 2u) flags |= VK_COLOR_COMPONENT_B_BIT;
    if (m & 1u) flags |= VK_COLOR_COMPONENT_A_BIT;
    return flags;
}

static inline uint64_t fnv1a_mix(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static inline size_t align_up(size_t val, size_t align) {
    if (align <= 1) return val;
    return (val + align - 1) & ~(align - 1);
}

/* =========================================================================
 * CPU-encode-path instrumentation (enable with RDNA4_PERF_STATS=1).
 * Disabled cost: one relaxed atomic load per hook (never on the inner
 * per-packet loop except the draw counter). Printed once at ctx destroy
 * (or process exit as a backstop).
 * ========================================================================= */
struct Rdna4PerfStats {
    std::atomic<bool>     on{false};
    std::atomic<bool>     dumped{false};
    /* record_vk_batch (Vulkan command-stream encode) */
    std::atomic<uint64_t> record_ns{0}, record_calls{0}, packets{0}, draws{0};
    /* Per-opcode-class packet processing: 0=draw 1=bind 2=set-state 3=renderpass 4=blit 5=dispatch 6=other */
    std::atomic<uint64_t> cls_ns[7];
    std::atomic<uint64_t> cls_cnt[7];
    /* descriptor signature cache + binding */
    std::atomic<uint64_t> desc_calls{0}, desc_hits{0}, desc_ns{0}, desc_miss_ns{0};
    std::atomic<uint64_t> desc_allocs{0}, desc_alloc_ns{0}, ubo_allocs{0};
    std::atomic<uint64_t> desc_write_ns{0};
    /* submission path */
    std::atomic<uint64_t> submit_total_ns{0}, queue_submit_ns{0}, frame_begin_ns{0};
    /* coalescing */
    std::atomic<uint64_t> coalesce_cb{0}, coalesce_flush{0};
    std::atomic<uint64_t> coal_hist[6]; /* 1, 2-4, 5-8, 9-16, 17-31, 32+ */
    /* Metal-side encode (RDNA4MTLCommandBuffer -commit) */
    std::atomic<uint64_t> metal_commit_ns{0}, metal_commit_calls{0}, metal_packets{0};
};
static Rdna4PerfStats g_perf;

/* Precompute __buffer_address_table binding bits (bit i = bindings[i] is the
 * stage address table). Computed once per shader at create / disk-cache load so
 * the per-draw descriptor signature loop avoids strcmp in the hot path. */
static uint64_t rdna4_shader_build_table_mask(const rdna4_vk_shader_t *sh) {
    uint64_t mask = 0;
    if (!sh) return 0;
    for (uint32_t i = 0; i < sh->num_bindings && i < 64u; i++) {
        const struct rdna4_air_binding &b = sh->bindings[i];
        if (b.vk_binding == 640u || strcmp(b.name, "__buffer_address_table") == 0) {
            mask |= (1ull << i);
        }
    }
    return mask;
}

static inline bool perf_on(void) {
    return g_perf.on.load(std::memory_order_relaxed);
}

static inline uint64_t perf_now_ns(void) {
    return static_cast<uint64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
}

static inline void perf_hist_add(uint32_t batch_size) {
    uint32_t b = (batch_size <= 1u) ? 0u : (batch_size <= 4u) ? 1u : (batch_size <= 8u) ? 2u
               : (batch_size <= 16u) ? 3u : (batch_size < 32u) ? 4u : 5u;
    g_perf.coal_hist[b].fetch_add(1, std::memory_order_relaxed);
}

static void rdna4_perf_dump(void) {
    if (!g_perf.on.load(std::memory_order_relaxed)) return;
    /* Cumulative snapshot: printed at each ctx destroy and at process exit. */
    auto l = [](const char *n, std::atomic<uint64_t> &a) -> uint64_t {
        (void)n; return a.load(std::memory_order_relaxed);
    };
    const uint64_t rec_ns  = l("record_ns", g_perf.record_ns);
    const uint64_t draws   = l("draws", g_perf.draws);
    const uint64_t pkts    = l("packets", g_perf.packets);
    const uint64_t desc_n  = l("desc_calls", g_perf.desc_calls);
    fprintf(stderr,
            "\n[RDNA4_PERF_STATS] CPU encode-path breakdown (all times are CPU wall ns)\n"
            "  record_vk_batch : %llu calls, %llu packets, %llu draws, %.3f ms total"
            " (%.1f ns/packet, %.1f ns/draw)\n",
            (unsigned long long)l("record_calls", g_perf.record_calls),
            (unsigned long long)pkts, (unsigned long long)draws,
            (double)rec_ns / 1e6,
            pkts ? (double)rec_ns / (double)pkts : 0.0,
            draws ? (double)rec_ns / (double)draws : 0.0);
    fprintf(stderr,
            "  descriptors     : %llu sig-checks, %llu hits (%.1f%%), %llu misses; "
            "%llu allocs (%.3f ms alloc, %.3f ms total bind_stage)\n",
            (unsigned long long)desc_n,
            (unsigned long long)l("desc_hits", g_perf.desc_hits),
            desc_n ? 100.0 * (double)l("desc_hits", g_perf.desc_hits) / (double)desc_n : 0.0,
            (unsigned long long)(desc_n - l("desc_hits", g_perf.desc_hits)),
            (unsigned long long)l("desc_allocs", g_perf.desc_allocs),
            (double)l("desc_alloc_ns", g_perf.desc_alloc_ns) / 1e6,
            (double)l("desc_ns", g_perf.desc_ns) / 1e6);
    fprintf(stderr,
            "  packet classes  : draw %llu pkts %.3f ms | bind %llu pkts %.3f ms |"
            " set %llu pkts %.3f ms | rp %llu pkts %.3f ms\n"
            "                    blit %llu pkts %.3f ms | cs %llu pkts %.3f ms |"
            " other %llu pkts %.3f ms\n",
            (unsigned long long)g_perf.cls_cnt[0].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[0].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[1].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[1].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[2].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[2].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[3].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[3].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[4].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[4].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[5].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[5].load(std::memory_order_relaxed) / 1e6,
            (unsigned long long)g_perf.cls_cnt[6].load(std::memory_order_relaxed),
            (double)g_perf.cls_ns[6].load(std::memory_order_relaxed) / 1e6);
    fprintf(stderr,
            "  ring allocs     : %llu ubo allocs, desc-miss bind work %.3f ms"
            " (write+bind %.3f ms)\n",
            (unsigned long long)l("ubo_allocs", g_perf.ubo_allocs),
            (double)l("desc_miss_ns", g_perf.desc_miss_ns) / 1e6,
            (double)l("desc_write_ns", g_perf.desc_write_ns) / 1e6);
    fprintf(stderr,
            "  submit          : %.3f ms total (%.3f ms frame_begin/fence-wait, %.3f ms queueSubmit)\n",
            (double)l("submit_total_ns", g_perf.submit_total_ns) / 1e6,
            (double)l("frame_begin_ns", g_perf.frame_begin_ns) / 1e6,
            (double)l("queue_submit_ns", g_perf.queue_submit_ns) / 1e6);
    fprintf(stderr,
            "  coalescing      : %llu CBs coalesced, %llu flushes (avg %.2f CB/flush)"
            " hist[1]=%llu [2-4]=%llu [5-8]=%llu [9-16]=%llu [17-31]=%llu [32]=%llu\n",
            (unsigned long long)l("coalesce_cb", g_perf.coalesce_cb),
            (unsigned long long)l("coalesce_flush", g_perf.coalesce_flush),
            l("coalesce_flush", g_perf.coalesce_flush)
                ? (double)l("coalesce_cb", g_perf.coalesce_cb) / (double)l("coalesce_flush", g_perf.coalesce_flush) : 0.0,
            (unsigned long long)g_perf.coal_hist[0].load(std::memory_order_relaxed),
            (unsigned long long)g_perf.coal_hist[1].load(std::memory_order_relaxed),
            (unsigned long long)g_perf.coal_hist[2].load(std::memory_order_relaxed),
            (unsigned long long)g_perf.coal_hist[3].load(std::memory_order_relaxed),
            (unsigned long long)g_perf.coal_hist[4].load(std::memory_order_relaxed),
            (unsigned long long)g_perf.coal_hist[5].load(std::memory_order_relaxed));
    fprintf(stderr,
            "  Metal -commit   : %llu commits, %llu packets appended, %.3f ms in submit_async"
            " (%.1f ns/packet, %.1f ns/commit)\n",
            (unsigned long long)l("metal_commit_calls", g_perf.metal_commit_calls),
            (unsigned long long)l("metal_packets", g_perf.metal_packets),
            (double)l("metal_commit_ns", g_perf.metal_commit_ns) / 1e6,
            l("metal_packets", g_perf.metal_packets)
                ? (double)l("metal_commit_ns", g_perf.metal_commit_ns) / (double)l("metal_packets", g_perf.metal_packets) : 0.0,
            l("metal_commit_calls", g_perf.metal_commit_calls)
                ? (double)l("metal_commit_ns", g_perf.metal_commit_ns) / (double)l("metal_commit_calls", g_perf.metal_commit_calls) : 0.0);
}

/* Called by RDNA4MTLCommandBuffer -commit (Metal-side packet arena -> backend). */
extern "C" bool rdna4_perf_stats_enabled(void) {
    return perf_on();
}

extern "C" void rdna4_perf_note_metal_commit(uint64_t ns, uint32_t packets) {
    if (!perf_on()) return;
    g_perf.metal_commit_ns.fetch_add(ns, std::memory_order_relaxed);
    g_perf.metal_commit_calls.fetch_add(1, std::memory_order_relaxed);
    g_perf.metal_packets.fetch_add(packets, std::memory_order_relaxed);
}

static void mkdir_p(const std::string &dir) {
    if (dir.empty()) return;
    std::string cur;
    size_t pos = 0;
    if (dir[0] == '/') {
        cur = "/";
        pos = 1;
    }
    while (pos < dir.size()) {
        size_t slash = dir.find('/', pos);
        std::string part = (slash == std::string::npos) ? dir.substr(pos) : dir.substr(pos, slash - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur += part;
            mkdir(cur.c_str(), 0755);
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
}

static std::string resolve_bundle_dir() {
    Dl_info info;
    if (dladdr(reinterpret_cast<const void *>(&resolve_bundle_dir), &info) && info.dli_fname) {
        std::string path(info.dli_fname);
        /* .../build/Release/RDNA4MTLDriver.bundle/Contents/MacOS/RDNA4MTLDriver */
        for (int i = 0; i < 4; i++) {
            size_t s = path.rfind('/');
            if (s == std::string::npos) break;
            path.resize(s);
        }
        return path;
    }
    return "";
}

static VkCompareOp mtl_compare_to_vk(uint32_t cmp) {
    switch (cmp) {
    case 0: return VK_COMPARE_OP_NEVER;
    case 1: return VK_COMPARE_OP_LESS;
    case 2: return VK_COMPARE_OP_EQUAL;
    case 3: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case 4: return VK_COMPARE_OP_GREATER;
    case 5: return VK_COMPARE_OP_NOT_EQUAL;
    case 6: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case 7: return VK_COMPARE_OP_ALWAYS;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

static VkStencilOp mtl_stencil_op_to_vk(uint32_t op) {
    switch (op) {
    case 0: return VK_STENCIL_OP_KEEP;
    case 1: return VK_STENCIL_OP_ZERO;
    case 2: return VK_STENCIL_OP_REPLACE;
    case 3: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 4: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 5: return VK_STENCIL_OP_INVERT;
    case 6: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 7: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default: return VK_STENCIL_OP_KEEP;
    }
}

static VkBlendFactor mtl_blend_factor_to_vk(uint32_t f) {
    switch (f) {
    case 0:  return VK_BLEND_FACTOR_ZERO;
    case 1:  return VK_BLEND_FACTOR_ONE;
    case 2:  return VK_BLEND_FACTOR_SRC_COLOR;
    case 3:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 4:  return VK_BLEND_FACTOR_SRC_ALPHA;
    case 5:  return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 6:  return VK_BLEND_FACTOR_DST_COLOR;
    case 7:  return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 8:  return VK_BLEND_FACTOR_DST_ALPHA;
    case 9:  return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 10: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 11: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 12: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 13: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 14: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case 15: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 16: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 17: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 18: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}

static VkBlendOp mtl_blend_op_to_vk(uint32_t op) {
    switch (op) {
    case 0: return VK_BLEND_OP_ADD;
    case 1: return VK_BLEND_OP_SUBTRACT;
    case 2: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 3: return VK_BLEND_OP_MIN;
    case 4: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

static VkSamplerAddressMode mtl_addr_to_vk(uint32_t mode) {
    switch (mode) {
    case 0: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case 1: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    case 2: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 3: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

static VkComponentSwizzle mtl_swizzle_to_vk(uint8_t s, VkComponentSwizzle identity) {
    switch (s) {
    case 0: return VK_COMPONENT_SWIZZLE_ZERO;
    case 1: return VK_COMPONENT_SWIZZLE_ONE;
    case 2: return VK_COMPONENT_SWIZZLE_R;
    case 3: return VK_COMPONENT_SWIZZLE_G;
    case 4: return VK_COMPONENT_SWIZZLE_B;
    case 5: return VK_COMPONENT_SWIZZLE_A;
    default: return identity;
    }
}

static VkPrimitiveTopology mtl_prim_to_vk(uint32_t p) {
    switch (p) {
    case RDNA4_PRIM_POINT:          return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case RDNA4_PRIM_LINE:           return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case RDNA4_PRIM_LINE_STRIP:     return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case RDNA4_PRIM_TRIANGLE:       return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case RDNA4_PRIM_TRIANGLE_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case RDNA4_PRIM_PATCH_LIST:     return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    default:                        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

static VkSampleCountFlagBits sample_count_to_vk(uint32_t s) {
    switch (s) {
    case 2: return VK_SAMPLE_COUNT_2_BIT;
    case 4: return VK_SAMPLE_COUNT_4_BIT;
    case 8: return VK_SAMPLE_COUNT_8_BIT;
    default: return VK_SAMPLE_COUNT_1_BIT;
    }
}

static VkAttachmentLoadOp load_action_to_vk(uint32_t a) {
    switch (a) {
    case RDNA4_LOAD_LOAD:      return VK_ATTACHMENT_LOAD_OP_LOAD;
    case RDNA4_LOAD_CLEAR:     return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case RDNA4_LOAD_DONT_CARE:
    default:                   return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
}

static VkAttachmentStoreOp store_action_to_vk(uint32_t a) {
    switch (a) {
    case RDNA4_STORE_STORE:
    case RDNA4_STORE_STORE_AND_MULTISAMPLE_RESOLVE:
        return VK_ATTACHMENT_STORE_OP_STORE;
    case RDNA4_STORE_MULTISAMPLE_RESOLVE:
    case RDNA4_STORE_DONT_CARE:
    default:
        /* For MultisampleResolve, MSAA attachment itself is DONT_CARE -> saves GFX12 bandwidth! */
        return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
}

/* Dynamically resolved Vulkan 1.4 function table */
struct VkFnTable {
    PFN_vkGetInstanceProcAddr               getInstanceProcAddr = nullptr;
    PFN_vkCreateInstance                    createInstance = nullptr;
    PFN_vkDestroyInstance                   destroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices          enumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties       getPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures         getPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceProperties2      getPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties getPhysicalDeviceFormatProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties getPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice                      createDevice = nullptr;
    PFN_vkDestroyDevice                     destroyDevice = nullptr;
    PFN_vkGetDeviceProcAddr                 getDeviceProcAddr = nullptr;
    PFN_vkGetDeviceQueue                    getDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle                    deviceWaitIdle = nullptr;

    PFN_vkCreateCommandPool                 createCommandPool = nullptr;
    PFN_vkDestroyCommandPool                destroyCommandPool = nullptr;
    PFN_vkResetCommandPool                  resetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers            allocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer                beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer                  endCommandBuffer = nullptr;

    PFN_vkCreateBuffer                      createBuffer = nullptr;
    PFN_vkDestroyBuffer                     destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements       getBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory                  bindBufferMemory = nullptr;
    PFN_vkGetBufferDeviceAddress            getBufferDeviceAddress = nullptr;

    PFN_vkCreateImage                       createImage = nullptr;
    PFN_vkDestroyImage                      destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements        getImageMemoryRequirements = nullptr;
    PFN_vkGetImageSubresourceLayout         getImageSubresourceLayout = nullptr;
    PFN_vkBindImageMemory                   bindImageMemory = nullptr;
    PFN_vkCreateImageView                   createImageView = nullptr;
    PFN_vkDestroyImageView                  destroyImageView = nullptr;
    PFN_vkCreateSampler                     createSampler = nullptr;
    PFN_vkDestroySampler                    destroySampler = nullptr;

    PFN_vkAllocateMemory                    allocateMemory = nullptr;
    PFN_vkFreeMemory                        freeMemory = nullptr;
    PFN_vkMapMemory                         mapMemory = nullptr;
    PFN_vkUnmapMemory                       unmapMemory = nullptr;
    PFN_vkGetMemoryHostPointerPropertiesEXT getMemoryHostPointerPropertiesEXT = nullptr;

    PFN_vkCreateShaderModule                createShaderModule = nullptr;
    PFN_vkDestroyShaderModule               destroyShaderModule = nullptr;
    PFN_vkCreatePipelineCache               createPipelineCache = nullptr;
    PFN_vkDestroyPipelineCache              destroyPipelineCache = nullptr;
    PFN_vkGetPipelineCacheData              getPipelineCacheData = nullptr;
    PFN_vkCreateDescriptorSetLayout         createDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout        destroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool              createDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool             destroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool               resetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets            allocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets              updateDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout              createPipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout             destroyPipelineLayout = nullptr;
    PFN_vkCreateRenderPass                  createRenderPass = nullptr;
    PFN_vkDestroyRenderPass                 destroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer                 createFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer                destroyFramebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines           createGraphicsPipelines = nullptr;
    PFN_vkCreateComputePipelines            createComputePipelines = nullptr;
    PFN_vkDestroyPipeline                   destroyPipeline = nullptr;

    PFN_vkCreateFence                       createFence = nullptr;
    PFN_vkDestroyFence                      destroyFence = nullptr;
    PFN_vkResetFences                       resetFences = nullptr;
    PFN_vkWaitForFences                     waitForFences = nullptr;
    PFN_vkGetFenceStatus                    getFenceStatus = nullptr;
    PFN_vkCreateSemaphore                   createSemaphore = nullptr;
    PFN_vkDestroySemaphore                  destroySemaphore = nullptr;
    PFN_vkWaitSemaphores                    waitSemaphores = nullptr;
    PFN_vkGetSemaphoreCounterValue          getSemaphoreCounterValue = nullptr;
    PFN_vkQueueSubmit                       queueSubmit = nullptr;

    PFN_vkCmdBeginRenderPass                cmdBeginRenderPass = nullptr;
    PFN_vkCmdEndRenderPass                  cmdEndRenderPass = nullptr;
    PFN_vkCmdClearAttachments               cmdClearAttachments = nullptr;
    PFN_vkCmdBindPipeline                   cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets             cmdBindDescriptorSets = nullptr;
    PFN_vkCmdBindVertexBuffers              cmdBindVertexBuffers = nullptr;
    PFN_vkCmdBindIndexBuffer                cmdBindIndexBuffer = nullptr;
    PFN_vkCmdSetViewport                    cmdSetViewport = nullptr;
    PFN_vkCmdSetScissor                     cmdSetScissor = nullptr;
    PFN_vkCmdSetDepthBias                   cmdSetDepthBias = nullptr;
    PFN_vkCmdSetBlendConstants              cmdSetBlendConstants = nullptr;
    PFN_vkCmdSetStencilReference            cmdSetStencilReference = nullptr;
    PFN_vkCmdDraw                           cmdDraw = nullptr;
    PFN_vkCmdDrawIndexed                    cmdDrawIndexed = nullptr;
    PFN_vkCmdDrawIndirect                   cmdDrawIndirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect            cmdDrawIndexedIndirect = nullptr;
    PFN_vkCmdDispatch                       cmdDispatch = nullptr;
    PFN_vkCmdPushConstants                  cmdPushConstants = nullptr;
    PFN_vkCmdPipelineBarrier                cmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer                     cmdCopyBuffer = nullptr;
    PFN_vkCmdCopyBufferToImage              cmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer              cmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyImage                      cmdCopyImage = nullptr;
    PFN_vkCmdBlitImage                      cmdBlitImage = nullptr;
    PFN_vkCmdFillBuffer                     cmdFillBuffer = nullptr;
    PFN_vkCreateQueryPool                   createQueryPool = nullptr;
    PFN_vkDestroyQueryPool                  destroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults               getQueryPoolResults = nullptr;
    PFN_vkCmdResetQueryPool                 cmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp                 cmdWriteTimestamp = nullptr;
};

/* Per-frame pipelined ring slot (3 frames in flight, O(1) reset on wrap) */
struct FrameRingSlot {
    VkCommandPool     gfx_cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer   gfx_cmd_buf  = VK_NULL_HANDLE;
    VkCommandPool     xfer_cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer   xfer_cmd_buf  = VK_NULL_HANDLE;
    VkFence           fence = VK_NULL_HANDLE;
    std::mutex        fence_mu;
    bool              fence_in_flight = false;

    /* Zero-alloc Dynamic Descriptor Ring Pool */
    VkDescriptorPool  desc_pool = VK_NULL_HANDLE;
    uint32_t          desc_alloc_cursor = 0;

    /* Lazily allocated 8 MiB Dynamic UBO/Inline-Bytes Ring Buffer (GTT-first) */
    std::mutex        ubo_mu;
    std::atomic<bool> ubo_ready{false};
    VkBuffer          ubo_buffer = VK_NULL_HANDLE;
    VkDeviceMemory    ubo_memory = VK_NULL_HANDLE;
    uint64_t          ubo_device_address = 0;
    uint8_t          *ubo_mapped = nullptr;
    uint8_t          *ubo_offline_buf = nullptr;
    size_t            ubo_capacity = RDNA4_UBO_RING_SIZE_BYTES;
    size_t            ubo_cursor = 0;

    /* Lazily allocated 64 KiB BAR0-first fast VRAM ring for __buffer_address_table
     * (3 x 64 KiB = 192 KiB total BAR0; avoids TB3 PCIe roundtrips on shader wave start) */
    std::mutex        addr_mu;
    std::atomic<bool> addr_ready{false};
    VkBuffer          addr_buffer = VK_NULL_HANDLE;
    VkDeviceMemory    addr_memory = VK_NULL_HANDLE;
    uint8_t          *addr_mapped = nullptr;
    size_t            addr_capacity = 64u * 1024u;
    size_t            addr_cursor = 0;

    /* Transient per-frame objects destroyed automatically when slot recycles */
    std::vector<VkFramebuffer> transient_framebuffers;
    std::vector<VkImageView>   transient_views;

    /* Hardware GPU timestamp query pool (2 slots: TOP_OF_PIPE / BOTTOM_OF_PIPE) */
    VkQueryPool       ts_query_pool = VK_NULL_HANDLE;
    bool              ts_written = false;

    uint64_t          last_ticket = 0;
};

/* Pre-allocated completion watcher queue entry (zero heap alloc on submit!) */
struct CompletionEntry {
    uint64_t            ticket = 0;
    uint64_t            timeline_value = 0;
    uint32_t            frame_slot = 0;
    VkFence             fence = VK_NULL_HANDLE;
    rdna4_completion_cb completed_cb = nullptr;
    void               *user_ctx = nullptr;
    int                 status = 0;
    bool                has_vk_work = false;
};

struct PipelineVariantKey {
    uint32_t prim_type;
    uint32_t cull_mode;
    uint32_t winding;
    uint32_t provoking_vertex;
    bool     prim_restart;
    bool     depth_clamp;
    bool     depth_bias_enable;
    uint64_t depth_stencil_hash;
    uint64_t render_pass_hash;

    bool operator==(const PipelineVariantKey &o) const {
        return prim_type == o.prim_type &&
               cull_mode == o.cull_mode &&
               winding == o.winding &&
               provoking_vertex == o.provoking_vertex &&
               prim_restart == o.prim_restart &&
               depth_clamp == o.depth_clamp &&
               depth_bias_enable == o.depth_bias_enable &&
               depth_stencil_hash == o.depth_stencil_hash &&
               render_pass_hash == o.render_pass_hash;
    }
};

struct PipelineVariantKeyHash {
    size_t operator()(const PipelineVariantKey &k) const {
        uint64_t h = 14695981039346656037ull;
        h = fnv1a_mix(h, &k, sizeof(k));
        return static_cast<size_t>(h);
    }
};

struct RenderPsoVariants {
    std::mutex mu;
    std::unordered_map<PipelineVariantKey, VkPipeline, PipelineVariantKeyHash> map;
};

/* Disk shader cache binary header */
struct ShaderDiskHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t stage;
    uint32_t flags;
    uint32_t local_size[3];
    uint32_t push_const_size;
    uint32_t num_bindings;
    uint32_t num_inputs;
    uint32_t uses_tessellation;
    uint32_t spirv_word_count;
    char     entry_name[128];
};

} /* anonymous namespace */

struct rdna4_vk_ctx {
    void *vk_lib_handle = nullptr;
    void *air_lib_handle = nullptr;

    rdna4_air_translate_fn   air_translate = nullptr;
    rdna4_air_free_fn        air_free = nullptr;
    rdna4_air_abi_version_fn air_abi_version = nullptr;

    VkFnTable        vk;
    VkInstance       instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    VkDevice         device = VK_NULL_HANDLE;
    VkQueue          gfx_queue = VK_NULL_HANDLE;
    VkQueue          xfer_queue = VK_NULL_HANDLE;
    uint32_t         gfx_queue_family = UINT32_MAX;
    uint32_t         xfer_queue_family = UINT32_MAX;
    VkSemaphore      timeline_sem = VK_NULL_HANDLE;
    VkPipelineCache  pipeline_cache = VK_NULL_HANDLE;
    VkDescriptorSetLayout empty_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool      bindless_desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet       bindless_desc_set = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props = {};

    rdna4_vk_device_info_t info = {};
    std::string            cache_dir;
    bool                   cache_dir_writable = true;
    bool                   has_bda = false;
    bool                   has_external_memory_host = false;
    uint64_t               min_host_import_align = 4096;
    uint32_t               max_dynamic_ssbos = 8;
    float                  timestamp_period_ns = 0.0f;
    uint32_t               gfx_timestamp_valid_bits = 0;
    bool                   has_timestamps = false;
    bool                   require_live_vk = false;
    std::atomic<bool>      logged_live_vk_err{false};
    std::atomic<bool>      gpu_hung{false};
    std::atomic<bool>      managed_twin_active{false};
    int                    managed_twin_policy = 1; /* 0=off, 1=auto on didModifyRange, 2=always */
    std::mutex             err_mu;
    char                   last_error[256] = {};
    std::atomic<uint64_t>  ticket_status_id[kMaxInflightQueue] = {};
    std::atomic<int32_t>   ticket_status_code[kMaxInflightQueue] = {};
    std::atomic<uint64_t>  ticket_gpu_dur_id[kMaxInflightQueue] = {};
    std::atomic<uint64_t>  ticket_gpu_dur_ns[kMaxInflightQueue] = {};

    /* Slab sub-allocator (<= 256 KiB buffers) + fence-gated whole-BO recycler (N48P) */
    struct SlabBlock { uint64_t off; uint64_t size; };
    struct MemSlab {
        uint32_t       id = 0;
        uint32_t       mt = 0;
        bool           bda = false;
        bool           mapped = false;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t       *map_ptr = nullptr;
        uint64_t       size = 0;
        std::vector<SlabBlock> free_list;
    };
    struct DeferredSubFree {
        uint32_t slab_id;
        uint64_t off;
        uint64_t size;
        uint64_t retire_ticket;
    };
    struct RecycledWholeBO {
        uint32_t       mt;
        bool           bda;
        bool           mapped;
        VkDeviceMemory mem;
        void          *map_ptr;
        uint64_t       size;
        uint64_t       retire_ticket;
    };
    struct DeferredWholeFree {
        VkDeviceMemory mem;
        bool           unmap;
        uint64_t       retire_ticket;
    };
    std::mutex mem_pool_mu;
    uint32_t next_slab_id = 1;
    std::vector<MemSlab> slabs;
    std::vector<DeferredSubFree> deferred_sub_frees;
    std::vector<RecycledWholeBO> recycled_whole_bos;
    uint64_t recycled_whole_bytes = 0;
    std::vector<DeferredWholeFree> deferred_whole_frees;

    /* P4 IOSurface shared import cache & >= 4 MiB VRAM shadow opt-out stats */
    struct IosImpEntry {
        uint32_t       sid;
        void          *base;
        uint64_t       ialloc;
        VkDeviceMemory mem;
        IOSurfaceRef   owner;
        uint32_t       refs;
        bool           proven;
        uint64_t       rel_ns;
        uint64_t       rel_ticket;
    };
    struct IosShadowStat {
        uint32_t sid;
        uint64_t alloc;
        uint64_t win_ns;
        uint32_t touches;
        uint32_t uploads;
        uint64_t opt_out_until_ns;
    };
    std::mutex ios_imp_mu;
    std::vector<IosImpEntry> ios_imp_entries;
    std::vector<IosShadowStat> ios_shadow_stats;

    /* Plain CB coalescing queue (up to 32 plain CBs -> 1 vkQueueSubmit + 1 fence;
     * guarded by submit_mu for strict monotonic ticket & timeline semaphore order!) */
    std::atomic<uint32_t> coalesce_count{0};
    uint64_t coalesce_gen = 0;
    uint64_t coalesce_first_ticket = 0;
    uint64_t coalesce_last_ticket = 0;
    std::vector<rdna4_cmd_packet_t> coalesce_packets;
    std::vector<rdna4_cmd_render_pass_t> coalesce_rps;
    std::vector<uint8_t> coalesce_inline;
    std::deque<rdna4_vk_depth_stencil_desc_t> coalesce_ds_storage;
    dispatch_queue_t  coalesce_timer_queue = nullptr;
    dispatch_source_t coalesce_timer = nullptr;
    std::atomic<uint64_t> coalesce_timer_armed_gen{0};
    std::atomic<uint64_t> coalesce_last_cb_ns{0};
    uint64_t coalesce_first_cb_ns = 0;
    bool coalesce_has_texture_binds = false;
    bool coalesce_enabled = true;
    bool coalesce_stopping = false;

    /* 3-Frame-In-Flight Pipelined Ring */
    FrameRingSlot frames[RDNA4_FRAMES_IN_FLIGHT];
    std::atomic<uint32_t> current_frame{0};
    std::atomic<uint64_t> total_frame_wraps{0};
    std::atomic<uint64_t> total_desc_allocs{0};
    std::atomic<uint64_t> total_desc_resets{0};
    std::atomic<uint64_t> total_ubo_allocs{0};
    std::atomic<uint64_t> total_ubo_bytes{0};
    std::atomic<uint64_t> hot_path_heap_allocs{0};

    /* Shader RAM cache (SHA256+stage+flags -> shared cached shader) */
    std::mutex shader_cache_mu;
    std::unordered_map<std::string, rdna4_vk_shader_t *> shader_ram_cache;
    std::atomic<uint64_t> shader_ram_hits{0};
    std::atomic<uint64_t> shader_disk_hits{0};
    std::atomic<uint64_t> shader_misses{0};
    std::atomic<uint64_t> pso_variant_hits{0};
    std::atomic<uint64_t> pso_variant_misses{0};
    std::atomic<uint64_t> vk_pipeline_cache_bytes{0};

    /* Render pass & persistent framebuffer caches */
    std::mutex rp_cache_mu;
    std::unordered_map<uint64_t, VkRenderPass> rp_cache;

    struct FbCacheEntry {
        VkRenderPass rp;
        uint32_t     width;
        uint32_t     height;
        uint32_t     view_count;
        VkImageView  views[RDNA4_MAX_COLOR_ATTACHMENTS * 2 + 1];
        VkFramebuffer fb;
    };
    std::mutex fb_cache_mu;
    std::vector<FbCacheEntry> fb_cache;

    /* Resource ID generator */
    std::atomic<uint64_t> next_resource_id{1};

    /* Async completion watcher thread & pre-allocated circular ring */
    std::atomic<uint64_t> next_ticket{1};
    std::atomic<uint64_t> completed_ticket{0};
    std::atomic<uint64_t> last_vk_timeline_ticket{0};
    std::atomic<uint64_t> gpu_completed_timeline{0};
    std::atomic<uint32_t> pending_cb_handlers{0};
    std::mutex            submit_mu;
    std::mutex            watcher_mu;
    std::condition_variable watcher_cv;
    std::condition_variable wait_cv;
    CompletionEntry       watcher_ring[kMaxInflightQueue];
    uint32_t              watcher_head = 0;
    uint32_t              watcher_tail = 0;
    bool                  watcher_stop = false;
    std::thread           watcher_thread;
};

/* =========================================================================
 * Helper: Memory type selection (VRAM-first for Private, WC/Host for Shared)
 * ========================================================================= */
static void set_ctx_error(rdna4_vk_ctx_t *ctx, const char *msg) {
    if (!ctx || !msg) return;
    std::lock_guard<std::mutex> lk(ctx->err_mu);
    strlcpy(ctx->last_error, msg, sizeof(ctx->last_error));
}

static void record_ticket_status(rdna4_vk_ctx_t *ctx, uint64_t ticket, int32_t status) {
    if (!ctx || ticket == 0) return;
    uint32_t slot = static_cast<uint32_t>(ticket % kMaxInflightQueue);
    ctx->ticket_status_code[slot].store(status, std::memory_order_relaxed);
    ctx->ticket_status_id[slot].store(ticket, std::memory_order_release);
}

static uint32_t find_memory_type_ex(const VkPhysicalDeviceMemoryProperties &props,
                                    uint32_t type_bits,
                                    VkMemoryPropertyFlags required,
                                    VkMemoryPropertyFlags preferred,
                                    VkMemoryPropertyFlags excluded) {
    /* Pass 1: required + preferred, without excluded */
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) &&
            (f & (required | preferred)) == (required | preferred) &&
            (f & excluded) == 0) {
            return i;
        }
    }
    /* Pass 2: required only, without excluded */
    for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = props.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) &&
            (f & required) == required &&
            (f & excluded) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties &props,
                                 uint32_t type_bits,
                                 VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred) {
    uint32_t mt = find_memory_type_ex(props, type_bits, required, preferred, 0);
    return mt;
}

/* =========================================================================
 * Pixel & Vertex Format Mapping Tables (Complete Metal 3 + BC1-BC7 + D/S)
 * ========================================================================= */
extern "C" VkFormat rdna4_mtl_pixel_format_to_vk(uint32_t fmt) {
    switch (fmt) {
    /* 8-bit */
    case 1:   return VK_FORMAT_A8_UNORM_KHR;
    case 10:  return VK_FORMAT_R8_UNORM;
    case 11:  return VK_FORMAT_R8_SRGB;
    case 12:  return VK_FORMAT_R8_SNORM;
    case 13:  return VK_FORMAT_R8_UINT;
    case 14:  return VK_FORMAT_R8_SINT;
    /* 16-bit */
    case 20:  return VK_FORMAT_R16_UNORM;
    case 22:  return VK_FORMAT_R16_SNORM;
    case 23:  return VK_FORMAT_R16_UINT;
    case 24:  return VK_FORMAT_R16_SINT;
    case 25:  return VK_FORMAT_R16_SFLOAT;
    case 30:  return VK_FORMAT_R8G8_UNORM;
    case 31:  return VK_FORMAT_R8G8_SRGB;
    case 32:  return VK_FORMAT_R8G8_SNORM;
    case 33:  return VK_FORMAT_R8G8_UINT;
    case 34:  return VK_FORMAT_R8G8_SINT;
    case 40:  return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case 41:  return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    case 42:  return VK_FORMAT_R4G4B4A4_UNORM_PACK16;
    case 43:  return VK_FORMAT_B5G5R5A1_UNORM_PACK16;
    /* 32-bit */
    case 53:  return VK_FORMAT_R32_UINT;
    case 54:  return VK_FORMAT_R32_SINT;
    case 55:  return VK_FORMAT_R32_SFLOAT;
    case 60:  return VK_FORMAT_R16G16_UNORM;
    case 62:  return VK_FORMAT_R16G16_SNORM;
    case 63:  return VK_FORMAT_R16G16_UINT;
    case 64:  return VK_FORMAT_R16G16_SINT;
    case 65:  return VK_FORMAT_R16G16_SFLOAT;
    case 70:  return VK_FORMAT_R8G8B8A8_UNORM;
    case 71:  return VK_FORMAT_R8G8B8A8_SRGB;
    case 72:  return VK_FORMAT_R8G8B8A8_SNORM;
    case 73:  return VK_FORMAT_R8G8B8A8_UINT;
    case 74:  return VK_FORMAT_R8G8B8A8_SINT;
    case 80:  return VK_FORMAT_B8G8R8A8_UNORM;
    case 81:  return VK_FORMAT_B8G8R8A8_SRGB;
    case 90:  return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 91:  return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case 92:  return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 93:  return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case 94:  return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    /* 64-bit */
    case 103: return VK_FORMAT_R32G32_UINT;
    case 104: return VK_FORMAT_R32G32_SINT;
    case 105: return VK_FORMAT_R32G32_SFLOAT;
    case 110: return VK_FORMAT_R16G16B16A16_UNORM;
    case 112: return VK_FORMAT_R16G16B16A16_SNORM;
    case 113: return VK_FORMAT_R16G16B16A16_UINT;
    case 114: return VK_FORMAT_R16G16B16A16_SINT;
    case 115: return VK_FORMAT_R16G16B16A16_SFLOAT;
    /* 128-bit */
    case 123: return VK_FORMAT_R32G32B32A32_UINT;
    case 124: return VK_FORMAT_R32G32B32A32_SINT;
    case 125: return VK_FORMAT_R32G32B32A32_SFLOAT;
    /* BC1 - BC7 Compressed Textures (Unigine Heaven & Metal 3!) */
    case 130: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case 131: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case 132: return VK_FORMAT_BC2_UNORM_BLOCK;
    case 133: return VK_FORMAT_BC2_SRGB_BLOCK;
    case 134: return VK_FORMAT_BC3_UNORM_BLOCK;
    case 135: return VK_FORMAT_BC3_SRGB_BLOCK;
    case 140: return VK_FORMAT_BC4_UNORM_BLOCK;
    case 141: return VK_FORMAT_BC4_SNORM_BLOCK;
    case 142: return VK_FORMAT_BC5_UNORM_BLOCK;
    case 143: return VK_FORMAT_BC5_SNORM_BLOCK;
    case 150: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case 151: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case 152: return VK_FORMAT_BC7_UNORM_BLOCK;
    case 153: return VK_FORMAT_BC7_SRGB_BLOCK;
    /* Depth & Stencil */
    case 250: return VK_FORMAT_D16_UNORM;
    case 252: return VK_FORMAT_D32_SFLOAT;
    case 253: return VK_FORMAT_S8_UINT;
    case 255: return VK_FORMAT_D24_UNORM_S8_UINT;
    case 260: return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case 261: return VK_FORMAT_D32_SFLOAT_S8_UINT; /* X32_Stencil8 */
    case 262: return VK_FORMAT_D24_UNORM_S8_UINT;  /* X24_Stencil8 */
    default:  return VK_FORMAT_UNDEFINED;
    }
}

extern "C" uint32_t rdna4_mtl_pixel_format_bpp(uint32_t fmt) {
    switch (fmt) {
    case 1: case 10: case 11: case 12: case 13: case 14: case 253:
        return 1;
    case 20: case 22: case 23: case 24: case 25:
    case 30: case 31: case 32: case 33: case 34:
    case 40: case 41: case 42: case 43: case 250:
        return 2;
    case 53: case 54: case 55:
    case 60: case 62: case 63: case 64: case 65:
    case 70: case 71: case 72: case 73: case 74:
    case 80: case 81: case 90: case 91: case 92: case 93: case 94:
    case 252: case 255: case 262:
        return 4;
    case 103: case 104: case 105:
    case 110: case 112: case 113: case 114: case 115:
    case 260: case 261:
        return 8;
    case 123: case 124: case 125:
        return 16;
    /* Block-compressed bytes per 4x4 block */
    case 130: case 131: case 140: case 141:
        return 8;
    case 132: case 133: case 134: case 135:
    case 142: case 143: case 150: case 151: case 152: case 153:
        return 16;
    default:
        return 4;
    }
}

extern "C" bool rdna4_mtl_pixel_format_is_bc(uint32_t fmt) {
    return (fmt >= 130 && fmt <= 135) ||
           (fmt >= 140 && fmt <= 143) ||
           (fmt >= 150 && fmt <= 153);
}

extern "C" bool rdna4_mtl_pixel_format_is_depth(uint32_t fmt) {
    return fmt == 250 || fmt == 252 || fmt == 255 || fmt == 260;
}

extern "C" bool rdna4_mtl_pixel_format_is_stencil(uint32_t fmt) {
    return fmt == 253 || fmt == 255 || fmt == 260 || fmt == 261 || fmt == 262;
}

/*
 * Vertex format mapping with SPIR-V scalar type matching:
 * Metal converts vertex attributes to the shader's declared input type;
 * Vulkan takes integer vs float strictly from VkFormat!
 */
extern "C" VkFormat rdna4_mtl_vertex_format_to_vk(uint32_t fmt, uint32_t spirv_scalar_type) {
    const bool want_uint = (spirv_scalar_type == RDNA4_AIR_TYPE_UINT);
    const bool want_sint = (spirv_scalar_type == RDNA4_AIR_TYPE_SINT);
    switch (fmt) {
    /* UChar (MTLVertexFormatUChar=45, UChar2=1, UChar3=2, UChar4=3) */
    case 45: return want_sint ? VK_FORMAT_R8_SINT : (want_uint ? VK_FORMAT_R8_UINT : VK_FORMAT_R8_USCALED);
    case 1:  return want_sint ? VK_FORMAT_R8G8_SINT : (want_uint ? VK_FORMAT_R8G8_UINT : VK_FORMAT_R8G8_USCALED);
    case 2:  return want_sint ? VK_FORMAT_R8G8B8_SINT : (want_uint ? VK_FORMAT_R8G8B8_UINT : VK_FORMAT_R8G8B8_USCALED);
    case 3:  return want_sint ? VK_FORMAT_R8G8B8A8_SINT : (want_uint ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_USCALED);
    /* Char (Char=46, Char2=4, Char3=5, Char4=6) */
    case 46: return want_uint ? VK_FORMAT_R8_UINT : (want_sint ? VK_FORMAT_R8_SINT : VK_FORMAT_R8_SSCALED);
    case 4:  return want_uint ? VK_FORMAT_R8G8_UINT : (want_sint ? VK_FORMAT_R8G8_SINT : VK_FORMAT_R8G8_SSCALED);
    case 5:  return want_uint ? VK_FORMAT_R8G8B8_UINT : (want_sint ? VK_FORMAT_R8G8B8_SINT : VK_FORMAT_R8G8B8_SSCALED);
    case 6:  return want_uint ? VK_FORMAT_R8G8B8A8_UINT : (want_sint ? VK_FORMAT_R8G8B8A8_SINT : VK_FORMAT_R8G8B8A8_SSCALED);
    /* UCharNormalized (47, 7, 8, 9) */
    case 47: return VK_FORMAT_R8_UNORM;
    case 7:  return VK_FORMAT_R8G8_UNORM;
    case 8:  return VK_FORMAT_R8G8B8_UNORM;
    case 9:  return VK_FORMAT_R8G8B8A8_UNORM;
    /* CharNormalized (48, 10, 11, 12) */
    case 48: return VK_FORMAT_R8_SNORM;
    case 10: return VK_FORMAT_R8G8_SNORM;
    case 11: return VK_FORMAT_R8G8B8_SNORM;
    case 12: return VK_FORMAT_R8G8B8A8_SNORM;
    /* UShort (49, 13, 14, 15) */
    case 49: return want_sint ? VK_FORMAT_R16_SINT : (want_uint ? VK_FORMAT_R16_UINT : VK_FORMAT_R16_USCALED);
    case 13: return want_sint ? VK_FORMAT_R16G16_SINT : (want_uint ? VK_FORMAT_R16G16_UINT : VK_FORMAT_R16G16_USCALED);
    case 14: return want_sint ? VK_FORMAT_R16G16B16_SINT : (want_uint ? VK_FORMAT_R16G16B16_UINT : VK_FORMAT_R16G16B16_USCALED);
    case 15: return want_sint ? VK_FORMAT_R16G16B16A16_SINT : (want_uint ? VK_FORMAT_R16G16B16A16_UINT : VK_FORMAT_R16G16B16A16_USCALED);
    /* Short (50, 16, 17, 18) */
    case 50: return want_uint ? VK_FORMAT_R16_UINT : (want_sint ? VK_FORMAT_R16_SINT : VK_FORMAT_R16_SSCALED);
    case 16: return want_uint ? VK_FORMAT_R16G16_UINT : (want_sint ? VK_FORMAT_R16G16_SINT : VK_FORMAT_R16G16_SSCALED);
    case 17: return want_uint ? VK_FORMAT_R16G16B16_UINT : (want_sint ? VK_FORMAT_R16G16B16_SINT : VK_FORMAT_R16G16B16_SSCALED);
    case 18: return want_uint ? VK_FORMAT_R16G16B16A16_UINT : (want_sint ? VK_FORMAT_R16G16B16A16_SINT : VK_FORMAT_R16G16B16A16_SSCALED);
    /* UShortNormalized (51, 19, 20, 21) */
    case 51: return VK_FORMAT_R16_UNORM;
    case 19: return VK_FORMAT_R16G16_UNORM;
    case 20: return VK_FORMAT_R16G16B16_UNORM;
    case 21: return VK_FORMAT_R16G16B16A16_UNORM;
    /* ShortNormalized (52, 22, 23, 24) */
    case 52: return VK_FORMAT_R16_SNORM;
    case 22: return VK_FORMAT_R16G16_SNORM;
    case 23: return VK_FORMAT_R16G16B16_SNORM;
    case 24: return VK_FORMAT_R16G16B16A16_SNORM;
    /* Half (53, 25, 26, 27) */
    case 53: return VK_FORMAT_R16_SFLOAT;
    case 25: return VK_FORMAT_R16G16_SFLOAT;
    case 26: return VK_FORMAT_R16G16B16_SFLOAT;
    case 27: return VK_FORMAT_R16G16B16A16_SFLOAT;
    /* Float (28, 29, 30, 31) */
    case 28: return VK_FORMAT_R32_SFLOAT;
    case 29: return VK_FORMAT_R32G32_SFLOAT;
    case 30: return VK_FORMAT_R32G32B32_SFLOAT;
    case 31: return VK_FORMAT_R32G32B32A32_SFLOAT;
    /* Int (32, 33, 34, 35) */
    case 32: return want_uint ? VK_FORMAT_R32_UINT : VK_FORMAT_R32_SINT;
    case 33: return want_uint ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32_SINT;
    case 34: return want_uint ? VK_FORMAT_R32G32B32_UINT : VK_FORMAT_R32G32B32_SINT;
    case 35: return want_uint ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SINT;
    /* UInt (36, 37, 38, 39) */
    case 36: return want_sint ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
    case 37: return want_sint ? VK_FORMAT_R32G32_SINT : VK_FORMAT_R32G32_UINT;
    case 38: return want_sint ? VK_FORMAT_R32G32B32_SINT : VK_FORMAT_R32G32B32_UINT;
    case 39: return want_sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT;
    /* Packed 10-10-10-2 & BGRA8 */
    case 40: return VK_FORMAT_A2B10G10R10_SNORM_PACK32;
    case 41: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 42: return VK_FORMAT_B8G8R8A8_UNORM;
    default: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}

/* =========================================================================
 * Dynamic Library Loading (Vulkan 1.4 Loader / RADV ICD + librdna4_air2spirv)
 * ========================================================================= */
static void load_air2spirv(rdna4_vk_ctx_t *ctx) {
    std::string bdir = resolve_bundle_dir();
    std::vector<std::string> candidates;
    if (const char *env = getenv("RDNA4_AIR2SPIRV_LIB")) {
        candidates.push_back(env);
    }
    if (!bdir.empty()) {
        candidates.push_back(bdir + "/librdna4_air2spirv.dylib");
        candidates.push_back(bdir + "/lib/librdna4_air2spirv.dylib");
    }
    candidates.push_back("/Library/Application Support/RDNA4intosh/lib/librdna4_air2spirv.dylib");
    candidates.push_back("librdna4_air2spirv.dylib");

    for (const auto &path : candidates) {
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto ver_fn = reinterpret_cast<rdna4_air_abi_version_fn>(dlsym(h, "rdna4_air_abi_version"));
        auto tr_fn  = reinterpret_cast<rdna4_air_translate_fn>(dlsym(h, "rdna4_air_translate"));
        auto fr_fn  = reinterpret_cast<rdna4_air_free_fn>(dlsym(h, "rdna4_air_free"));
        if (ver_fn && tr_fn && fr_fn && ver_fn() == RDNA4_AIR_ABI_VERSION) {
            ctx->air_lib_handle  = h;
            ctx->air_abi_version = ver_fn;
            ctx->air_translate   = tr_fn;
            ctx->air_free        = fr_fn;
            ctx->info.air2spirv_loaded = true;
            return;
        }
        dlclose(h);
    }
}

static bool load_vulkan_and_init_device(rdna4_vk_ctx_t *ctx) {
    std::string bdir = resolve_bundle_dir();

    /* Configure ICD manifest path if not already provided */
    if (!getenv("VK_DRIVER_FILES") && !getenv("VK_ICD_FILENAMES")) {
        std::vector<std::string> icd_candidates;
        if (const char *env = getenv("RDNA4_VK_ICD")) icd_candidates.push_back(env);
        if (!bdir.empty()) {
            icd_candidates.push_back(bdir + "/rdna4_icd.json");
            icd_candidates.push_back(bdir + "/vulkan/icd.d/rdna4_icd.json");
        }
        icd_candidates.push_back("/Library/Application Support/RDNA4intosh/vulkan/icd.d/rdna4_icd.json");
        icd_candidates.push_back("/Library/Application Support/RDNA4intosh/rdna4_icd.json");
        icd_candidates.push_back("/usr/local/share/vulkan/icd.d/rdna4_icd.json");
        for (const auto &icd : icd_candidates) {
            if (access(icd.c_str(), R_OK) == 0) {
                setenv("VK_DRIVER_FILES", icd.c_str(), 0);
                setenv("VK_ICD_FILENAMES", icd.c_str(), 0);
                break;
            }
        }
    }

    /* Try Vulkan loader first, then direct RADV ICD (no hardcoded user paths!).
     * Acceptance criterion is SUCCESSFUL vkCreateInstance, not merely a
     * vkGetInstanceProcAddr export: a loader that finds no ICD manifest still
     * exports the symbol but every createInstance fails with
     * VK_ERROR_INCOMPATIBLE_DRIVER (-9). Keep the loader-first preference
     * (spec-correct), but treat instance-creation failure as non-terminal and
     * fall back through the remaining direct-ICD candidates before giving up. */
    std::vector<std::string> vk_candidates;
    if (const char *env = getenv("RDNA4_VK_LIB")) vk_candidates.push_back(env);
    if (!bdir.empty()) {
        vk_candidates.push_back(bdir + "/libvulkan.1.dylib");
        vk_candidates.push_back(bdir + "/lib/libvulkan.1.dylib");
        vk_candidates.push_back(bdir + "/../../.toolchain/lib/libvulkan.1.dylib");
    }
    vk_candidates.push_back("/Library/Application Support/RDNA4intosh/lib/libvulkan.1.dylib");
    vk_candidates.push_back("@rpath/libvulkan.1.dylib");
    if (!bdir.empty()) {
        vk_candidates.push_back(bdir + "/libvulkan_radeon.dylib");
        vk_candidates.push_back(bdir + "/lib/libvulkan_radeon.dylib");
    }
    vk_candidates.push_back("/Library/Application Support/RDNA4intosh/lib/libvulkan_radeon.dylib");

    VkApplicationInfo app_info = {};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "RDNA4MTLDriver";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName        = "RDNA4intosh";
    app_info.engineVersion      = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion         = VK_API_VERSION_1_4;

    VkInstanceCreateInfo ici = {};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;

    bool any_gipa = false;
    VkResult last_create_vr = VK_ERROR_INITIALIZATION_FAILED;
    for (const auto &path : vk_candidates) {
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vkGetInstanceProcAddr"));
        if (!gipa) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(h, "vk_icdGetInstanceProcAddr"));
        if (!gipa) {
            dlclose(h);
            continue;
        }
        any_gipa = true;
        auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(
            gipa(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!create_instance) {
            dlclose(h);
            continue;
        }
        app_info.apiVersion = VK_API_VERSION_1_4;
        VkResult vr = create_instance(&ici, nullptr, &ctx->instance);
        if (vr != VK_SUCCESS) {
            /* Fallback to Vulkan 1.2 if ICD reports 1.2/1.3 */
            app_info.apiVersion = VK_API_VERSION_1_2;
            vr = create_instance(&ici, nullptr, &ctx->instance);
        }
        if (vr == VK_SUCCESS) {
            ctx->vk_lib_handle = h;
            ctx->vk.getInstanceProcAddr = gipa;
            ctx->vk.createInstance = create_instance;
            ctx->info.vulkan_loaded = true;
            break;
        }
        last_create_vr = vr;
        ctx->instance = VK_NULL_HANDLE;
        dlclose(h); /* candidate cannot create an instance (e.g. loader with no ICD) */
    }

    if (!ctx->vk.getInstanceProcAddr || ctx->instance == VK_NULL_HANDLE) {
        if (!any_gipa) {
            ctx->info.init_vk_result = VK_ERROR_INITIALIZATION_FAILED;
            strlcpy(ctx->info.init_error,
                    "Failed to load libvulkan.1.dylib / libvulkan_radeon.dylib",
                    sizeof(ctx->info.init_error));
        } else {
            ctx->info.init_vk_result = static_cast<int32_t>(last_create_vr);
            snprintf(ctx->info.init_error, sizeof(ctx->info.init_error),
                     "vkCreateInstance failed (VkResult %d)", static_cast<int>(last_create_vr));
        }
        set_ctx_error(ctx, ctx->info.init_error);
        return false;
    }

#define LOAD_INST(field, name) \
    ctx->vk.field = reinterpret_cast<decltype(ctx->vk.field)>(ctx->vk.getInstanceProcAddr(ctx->instance, name))
    LOAD_INST(destroyInstance, "vkDestroyInstance");
    LOAD_INST(enumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
    LOAD_INST(getPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
    LOAD_INST(getPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2");
    LOAD_INST(getPhysicalDeviceFeatures, "vkGetPhysicalDeviceFeatures");
    LOAD_INST(getPhysicalDeviceFormatProperties, "vkGetPhysicalDeviceFormatProperties");
    LOAD_INST(getPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
    LOAD_INST(getPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
    LOAD_INST(enumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties");
    LOAD_INST(createDevice, "vkCreateDevice");
    LOAD_INST(getDeviceProcAddr, "vkGetDeviceProcAddr");
#undef LOAD_INST

    if (!ctx->vk.enumeratePhysicalDevices || !ctx->vk.createDevice) return false;

    uint32_t phys_count = 0;
    VkResult enum_vr = ctx->vk.enumeratePhysicalDevices(ctx->instance, &phys_count, nullptr);
    if (enum_vr != VK_SUCCESS || phys_count == 0) {
        ctx->info.init_vk_result = (enum_vr != VK_SUCCESS)
                                       ? static_cast<int32_t>(enum_vr)
                                       : static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        snprintf(ctx->info.init_error, sizeof(ctx->info.init_error),
                 "RADV physical device unavailable (vkEnumeratePhysicalDevices returned VkResult %d, count=%u) — "
                 "kernel GPU queues may not be online yet (check 'rdna4ctl info')",
                 static_cast<int>(enum_vr), phys_count);
        set_ctx_error(ctx, ctx->info.init_error);
        return false;
    }
    std::vector<VkPhysicalDevice> phys_list(phys_count);
    ctx->vk.enumeratePhysicalDevices(ctx->instance, &phys_count, phys_list.data());

    /* Prefer AMD (0x1002) Navi 44 (0x7590), else first discrete/available device */
    ctx->phys_dev = phys_list[0];
    for (VkPhysicalDevice pd : phys_list) {
        VkPhysicalDeviceProperties p = {};
        ctx->vk.getPhysicalDeviceProperties(pd, &p);
        if (p.vendorID == 0x1002u) {
            ctx->phys_dev = pd;
            if (p.deviceID == 0x7590u) break;
        }
    }

    VkPhysicalDeviceProperties props = {};
    VkPhysicalDeviceFeatures feats = {};
    ctx->vk.getPhysicalDeviceProperties(ctx->phys_dev, &props);
    ctx->vk.getPhysicalDeviceFeatures(ctx->phys_dev, &feats);
    ctx->vk.getPhysicalDeviceMemoryProperties(ctx->phys_dev, &ctx->mem_props);

    ctx->info.api_version = props.apiVersion;
    ctx->info.vendor_id   = props.vendorID;
    ctx->info.device_id   = props.deviceID;
    strlcpy(ctx->info.device_name, props.deviceName, sizeof(ctx->info.device_name));
    ctx->info.has_tessellation   = feats.tessellationShader == VK_TRUE;
    ctx->info.has_anisotropy_16x = feats.samplerAnisotropy == VK_TRUE && props.limits.maxSamplerAnisotropy >= 16.0f;
    ctx->info.has_bc_compression = feats.textureCompressionBC == VK_TRUE;
    ctx->max_dynamic_ssbos       = props.limits.maxDescriptorSetStorageBuffersDynamic;
    if (ctx->max_dynamic_ssbos > 8u) ctx->max_dynamic_ssbos = 8u;
    ctx->timestamp_period_ns     = props.limits.timestampPeriod;

    uint64_t total_vram = 0;
    for (uint32_t i = 0; i < ctx->mem_props.memoryHeapCount; i++) {
        if (ctx->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total_vram += ctx->mem_props.memoryHeaps[i].size;
        }
    }
    if (total_vram > 0) ctx->info.vram_bytes = total_vram;

    /* Find GFX+Compute queue family AND dedicated Transfer/SDMA queue family */
    uint32_t qf_count = 0;
    ctx->vk.getPhysicalDeviceQueueFamilyProperties(ctx->phys_dev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    ctx->vk.getPhysicalDeviceQueueFamilyProperties(ctx->phys_dev, &qf_count, qfs.data());

    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            ctx->gfx_queue_family = i;
            ctx->gfx_timestamp_valid_bits = qfs[i].timestampValidBits;
            break;
        }
    }
    if (ctx->gfx_queue_family == UINT32_MAX) {
        ctx->info.init_vk_result = static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        strlcpy(ctx->info.init_error, "RADV reported no GFX+Compute queue family",
                sizeof(ctx->info.init_error));
        set_ctx_error(ctx, ctx->info.init_error);
        return false;
    }

    for (uint32_t i = 0; i < qf_count; i++) {
        if (i != ctx->gfx_queue_family &&
            (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            ctx->xfer_queue_family = i;
            ctx->info.has_transfer_queue = true;
            break;
        }
    }
    if (ctx->xfer_queue_family == UINT32_MAX) {
        ctx->xfer_queue_family = ctx->gfx_queue_family;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qcis[2] = {};
    uint32_t qci_count = 1;
    qcis[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qcis[0].queueFamilyIndex = ctx->gfx_queue_family;
    qcis[0].queueCount = 1;
    qcis[0].pQueuePriorities = &prio;

    if (ctx->xfer_queue_family != ctx->gfx_queue_family) {
        qcis[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[1].queueFamilyIndex = ctx->xfer_queue_family;
        qcis[1].queueCount = 1;
        qcis[1].pQueuePriorities = &prio;
        qci_count = 2;
    }

    VkPhysicalDeviceFeatures enable_feats = {};
    enable_feats.independentBlend         = feats.independentBlend;
    enable_feats.tessellationShader       = feats.tessellationShader;
    enable_feats.samplerAnisotropy        = feats.samplerAnisotropy;
    enable_feats.textureCompressionBC     = feats.textureCompressionBC;
    enable_feats.depthClamp               = feats.depthClamp;
    enable_feats.depthBiasClamp           = feats.depthBiasClamp;
    enable_feats.fillModeNonSolid         = feats.fillModeNonSolid;
    enable_feats.shaderInt64              = feats.shaderInt64;
    enable_feats.shaderStorageImageWriteWithoutFormat = feats.shaderStorageImageWriteWithoutFormat;
    enable_feats.fragmentStoresAndAtomics = feats.fragmentStoresAndAtomics;
    enable_feats.vertexPipelineStoresAndAtomics = feats.vertexPipelineStoresAndAtomics;
    enable_feats.sampleRateShading        = feats.sampleRateShading;
    enable_feats.multiDrawIndirect        = feats.multiDrawIndirect;

    VkPhysicalDeviceVulkan12Features vk12 = {};
    vk12.sType                                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.timelineSemaphore                          = VK_TRUE;
    vk12.descriptorIndexing                         = VK_TRUE;
    vk12.runtimeDescriptorArray                     = VK_TRUE;
    vk12.descriptorBindingPartiallyBound            = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing  = VK_TRUE;
    vk12.shaderStorageImageArrayNonUniformIndexing  = VK_TRUE;
    vk12.bufferDeviceAddress                        = VK_TRUE;
    vk12.scalarBlockLayout                          = VK_TRUE;

    /* Probe optional VK_EXT_external_memory_host (for zero-copy IOSurface & NoCopy buffers).
     * Gracefully disabled when running on v1.0.6 kernel/RADV without BO_IMPORT_HOST. */
    std::vector<const char *> dev_exts;
    bool ext_host_mem_avail = false;
    if (ctx->vk.enumerateDeviceExtensionProperties) {
        uint32_t ext_cnt = 0;
        if (ctx->vk.enumerateDeviceExtensionProperties(ctx->phys_dev, nullptr, &ext_cnt, nullptr) == VK_SUCCESS &&
            ext_cnt > 0) {
            std::vector<VkExtensionProperties> exts(ext_cnt);
            if (ctx->vk.enumerateDeviceExtensionProperties(ctx->phys_dev, nullptr, &ext_cnt, exts.data()) == VK_SUCCESS) {
                for (const auto &ep : exts) {
                    if (strcmp(ep.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                        ext_host_mem_avail = true;
                        break;
                    }
                }
            }
        }
    }
    if (ext_host_mem_avail) {
        dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (ctx->vk.getPhysicalDeviceProperties2) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {};
            hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2 = {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &hp;
            ctx->vk.getPhysicalDeviceProperties2(ctx->phys_dev, &p2);
            if (hp.minImportedHostPointerAlignment >= 4096) {
                ctx->min_host_import_align = hp.minImportedHostPointerAlignment;
            }
        }
    }

    VkDeviceCreateInfo dci = {};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = (props.apiVersion >= VK_API_VERSION_1_2) ? &vk12 : nullptr;
    dci.queueCreateInfoCount    = qci_count;
    dci.pQueueCreateInfos       = qcis;
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    dci.pEnabledFeatures        = &enable_feats;

    VkResult dev_vr = ctx->vk.createDevice(ctx->phys_dev, &dci, nullptr, &ctx->device);
    if (dev_vr != VK_SUCCESS && !dev_exts.empty()) {
        /* Retry without optional extensions */
        ext_host_mem_avail = false;
        dci.enabledExtensionCount   = 0;
        dci.ppEnabledExtensionNames = nullptr;
        dev_vr = ctx->vk.createDevice(ctx->phys_dev, &dci, nullptr, &ctx->device);
    }
    if (dev_vr != VK_SUCCESS) {
        /* Fallback: minimal Vulkan 1.2 timelineSemaphore only */
        VkPhysicalDeviceVulkan12Features vk12_min = {};
        vk12_min.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_min.timelineSemaphore = VK_TRUE;
        dci.pNext = (props.apiVersion >= VK_API_VERSION_1_2) ? &vk12_min : nullptr;
        dev_vr = ctx->vk.createDevice(ctx->phys_dev, &dci, nullptr, &ctx->device);
        if (dev_vr != VK_SUCCESS) {
            dci.pNext = nullptr;
            dev_vr = ctx->vk.createDevice(ctx->phys_dev, &dci, nullptr, &ctx->device);
            if (dev_vr != VK_SUCCESS) {
                ctx->info.init_vk_result = static_cast<int32_t>(dev_vr);
                snprintf(ctx->info.init_error, sizeof(ctx->info.init_error),
                         "vkCreateDevice failed (VkResult %d)", static_cast<int>(dev_vr));
                set_ctx_error(ctx, ctx->info.init_error);
                return false;
            }
        } else if (props.apiVersion >= VK_API_VERSION_1_2) {
            ctx->info.has_timeline_semaphore = true;
        }
    } else if (props.apiVersion >= VK_API_VERSION_1_2) {
        ctx->info.has_timeline_semaphore = true;
        ctx->has_bda = true;
    }

#define LOAD_DEV(field, name) \
    ctx->vk.field = reinterpret_cast<decltype(ctx->vk.field)>(ctx->vk.getDeviceProcAddr(ctx->device, name))
    LOAD_DEV(destroyDevice, "vkDestroyDevice");
    LOAD_DEV(getDeviceQueue, "vkGetDeviceQueue");
    LOAD_DEV(deviceWaitIdle, "vkDeviceWaitIdle");
    LOAD_DEV(createCommandPool, "vkCreateCommandPool");
    LOAD_DEV(destroyCommandPool, "vkDestroyCommandPool");
    LOAD_DEV(resetCommandPool, "vkResetCommandPool");
    LOAD_DEV(allocateCommandBuffers, "vkAllocateCommandBuffers");
    LOAD_DEV(beginCommandBuffer, "vkBeginCommandBuffer");
    LOAD_DEV(endCommandBuffer, "vkEndCommandBuffer");
    LOAD_DEV(createBuffer, "vkCreateBuffer");
    LOAD_DEV(destroyBuffer, "vkDestroyBuffer");
    LOAD_DEV(getBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    LOAD_DEV(bindBufferMemory, "vkBindBufferMemory");
    LOAD_DEV(getBufferDeviceAddress, "vkGetBufferDeviceAddress");
    LOAD_DEV(createImage, "vkCreateImage");
    LOAD_DEV(destroyImage, "vkDestroyImage");
    LOAD_DEV(getImageMemoryRequirements, "vkGetImageMemoryRequirements");
    LOAD_DEV(getImageSubresourceLayout, "vkGetImageSubresourceLayout");
    LOAD_DEV(bindImageMemory, "vkBindImageMemory");
    LOAD_DEV(createImageView, "vkCreateImageView");
    LOAD_DEV(destroyImageView, "vkDestroyImageView");
    LOAD_DEV(createSampler, "vkCreateSampler");
    LOAD_DEV(destroySampler, "vkDestroySampler");
    LOAD_DEV(allocateMemory, "vkAllocateMemory");
    LOAD_DEV(freeMemory, "vkFreeMemory");
    LOAD_DEV(mapMemory, "vkMapMemory");
    LOAD_DEV(unmapMemory, "vkUnmapMemory");
    if (ext_host_mem_avail) {
        LOAD_DEV(getMemoryHostPointerPropertiesEXT, "vkGetMemoryHostPointerPropertiesEXT");
        if (ctx->vk.getMemoryHostPointerPropertiesEXT) {
            ctx->has_external_memory_host      = true;
            ctx->info.has_external_memory_host = true;
            ctx->info.min_host_import_align    = ctx->min_host_import_align;
        }
    }
    LOAD_DEV(createShaderModule, "vkCreateShaderModule");
    LOAD_DEV(destroyShaderModule, "vkDestroyShaderModule");
    LOAD_DEV(createPipelineCache, "vkCreatePipelineCache");
    LOAD_DEV(destroyPipelineCache, "vkDestroyPipelineCache");
    LOAD_DEV(getPipelineCacheData, "vkGetPipelineCacheData");
    LOAD_DEV(createDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    LOAD_DEV(destroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    LOAD_DEV(createDescriptorPool, "vkCreateDescriptorPool");
    LOAD_DEV(destroyDescriptorPool, "vkDestroyDescriptorPool");
    LOAD_DEV(resetDescriptorPool, "vkResetDescriptorPool");
    LOAD_DEV(allocateDescriptorSets, "vkAllocateDescriptorSets");
    LOAD_DEV(updateDescriptorSets, "vkUpdateDescriptorSets");
    LOAD_DEV(createPipelineLayout, "vkCreatePipelineLayout");
    LOAD_DEV(destroyPipelineLayout, "vkDestroyPipelineLayout");
    LOAD_DEV(createRenderPass, "vkCreateRenderPass");
    LOAD_DEV(destroyRenderPass, "vkDestroyRenderPass");
    LOAD_DEV(createFramebuffer, "vkCreateFramebuffer");
    LOAD_DEV(destroyFramebuffer, "vkDestroyFramebuffer");
    LOAD_DEV(createGraphicsPipelines, "vkCreateGraphicsPipelines");
    LOAD_DEV(createComputePipelines, "vkCreateComputePipelines");
    LOAD_DEV(destroyPipeline, "vkDestroyPipeline");
    LOAD_DEV(createFence, "vkCreateFence");
    LOAD_DEV(destroyFence, "vkDestroyFence");
    LOAD_DEV(resetFences, "vkResetFences");
    LOAD_DEV(waitForFences, "vkWaitForFences");
    LOAD_DEV(getFenceStatus, "vkGetFenceStatus");
    LOAD_DEV(createSemaphore, "vkCreateSemaphore");
    LOAD_DEV(destroySemaphore, "vkDestroySemaphore");
    LOAD_DEV(waitSemaphores, "vkWaitSemaphores");
    LOAD_DEV(getSemaphoreCounterValue, "vkGetSemaphoreCounterValue");
    LOAD_DEV(queueSubmit, "vkQueueSubmit");
    LOAD_DEV(cmdBeginRenderPass, "vkCmdBeginRenderPass");
    LOAD_DEV(cmdEndRenderPass, "vkCmdEndRenderPass");
    LOAD_DEV(cmdClearAttachments, "vkCmdClearAttachments");
    LOAD_DEV(cmdBindPipeline, "vkCmdBindPipeline");
    LOAD_DEV(cmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    LOAD_DEV(cmdBindVertexBuffers, "vkCmdBindVertexBuffers");
    LOAD_DEV(cmdBindIndexBuffer, "vkCmdBindIndexBuffer");
    LOAD_DEV(cmdSetViewport, "vkCmdSetViewport");
    LOAD_DEV(cmdSetScissor, "vkCmdSetScissor");
    LOAD_DEV(cmdSetDepthBias, "vkCmdSetDepthBias");
    LOAD_DEV(cmdSetBlendConstants, "vkCmdSetBlendConstants");
    LOAD_DEV(cmdSetStencilReference, "vkCmdSetStencilReference");
    LOAD_DEV(cmdDraw, "vkCmdDraw");
    LOAD_DEV(cmdDrawIndexed, "vkCmdDrawIndexed");
    LOAD_DEV(cmdDrawIndirect, "vkCmdDrawIndirect");
    LOAD_DEV(cmdDrawIndexedIndirect, "vkCmdDrawIndexedIndirect");
    LOAD_DEV(cmdDispatch, "vkCmdDispatch");
    LOAD_DEV(cmdPushConstants, "vkCmdPushConstants");
    LOAD_DEV(cmdPipelineBarrier, "vkCmdPipelineBarrier");
    LOAD_DEV(cmdCopyBuffer, "vkCmdCopyBuffer");
    LOAD_DEV(cmdCopyBufferToImage, "vkCmdCopyBufferToImage");
    LOAD_DEV(cmdCopyImageToBuffer, "vkCmdCopyImageToBuffer");
    LOAD_DEV(cmdCopyImage, "vkCmdCopyImage");
    LOAD_DEV(cmdBlitImage, "vkCmdBlitImage");
    LOAD_DEV(cmdFillBuffer, "vkCmdFillBuffer");
    LOAD_DEV(createQueryPool, "vkCreateQueryPool");
    LOAD_DEV(destroyQueryPool, "vkDestroyQueryPool");
    LOAD_DEV(getQueryPoolResults, "vkGetQueryPoolResults");
    LOAD_DEV(cmdResetQueryPool, "vkCmdResetQueryPool");
    LOAD_DEV(cmdWriteTimestamp, "vkCmdWriteTimestamp");
#undef LOAD_DEV

    ctx->has_timestamps = (ctx->timestamp_period_ns > 0.0f &&
                           ctx->gfx_timestamp_valid_bits > 0 &&
                           ctx->vk.createQueryPool &&
                           ctx->vk.destroyQueryPool &&
                           ctx->vk.getQueryPoolResults &&
                           ctx->vk.cmdResetQueryPool &&
                           ctx->vk.cmdWriteTimestamp);

    ctx->vk.getDeviceQueue(ctx->device, ctx->gfx_queue_family, 0, &ctx->gfx_queue);
    ctx->vk.getDeviceQueue(ctx->device, ctx->xfer_queue_family, 0, &ctx->xfer_queue);

    /* Create timeline semaphore for async GPU/CPU sync */
    if (ctx->info.has_timeline_semaphore && ctx->vk.createSemaphore) {
        VkSemaphoreTypeCreateInfo tci = {};
        tci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tci.initialValue  = 0;
        VkSemaphoreCreateInfo sci = {};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &tci;
        ctx->vk.createSemaphore(ctx->device, &sci, nullptr, &ctx->timeline_sem);
    }

    /* Load persistent VkPipelineCache (ACO GFX1200 ISA binaries) with .loading crash-marker
     * guard: if a prior load crashed inside RADV/ACO, discard the corrupt cache file and start clean! */
    std::vector<uint8_t> pcache_data;
    std::string pcache_path   = ctx->cache_dir + "/pipeline_cache_gfx1200.bin";
    std::string pcache_marker = pcache_path + ".loading";
    struct stat mst = {};
    if (ctx->cache_dir_writable && lstat(pcache_marker.c_str(), &mst) == 0 &&
        S_ISREG(mst.st_mode) && (mst.st_uid == geteuid() || mst.st_uid == 0)) {
        unlink(pcache_path.c_str());
        unlink(pcache_marker.c_str());
    }
    if (!ctx->cache_dir.empty()) {
        if (FILE *fp = fopen(pcache_path.c_str(), "rb")) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            if (sz > 0 && sz < (256L * 1024L * 1024L)) {
                fseek(fp, 0, SEEK_SET);
                pcache_data.resize(static_cast<size_t>(sz));
                if (fread(pcache_data.data(), 1, pcache_data.size(), fp) != pcache_data.size()) {
                    pcache_data.clear();
                }
            }
            fclose(fp);
        }
    }
    int mk_fd = -1;
    if (!pcache_data.empty() && ctx->cache_dir_writable) {
        mk_fd = open(pcache_marker.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    }
    VkPipelineCacheCreateInfo pcci = {};
    pcci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    pcci.initialDataSize = pcache_data.size();
    pcci.pInitialData    = pcache_data.empty() ? nullptr : pcache_data.data();
    VkResult pc_vr = ctx->vk.createPipelineCache(ctx->device, &pcci, nullptr, &ctx->pipeline_cache);
    if (mk_fd >= 0) {
        close(mk_fd);
        unlink(pcache_marker.c_str());
    }
    if (pc_vr != VK_SUCCESS && !pcache_data.empty()) {
        /* RADV rejected stale/corrupt initial data: retry clean empty cache */
        pcache_data.clear();
        pcci.initialDataSize = 0;
        pcci.pInitialData    = nullptr;
        ctx->vk.createPipelineCache(ctx->device, &pcci, nullptr, &ctx->pipeline_cache);
    }
    ctx->vk_pipeline_cache_bytes.store(pcache_data.size(), std::memory_order_relaxed);

    /* Create empty descriptor set layout (filler for set 1 on compute) and
     * Set 2 bindless descriptor heap layout matching metal2vulkan BINDLESS_HEAP_SET = 2:
     *   binding 0: SAMPLED_IMAGE[], binding 1: SAMPLER[], binding 2: STORAGE_IMAGE[],
     *   binding 3: UNIFORM_TEXEL_BUFFER[], binding 4: STORAGE_TEXEL_BUFFER[] */
    {
        VkDescriptorSetLayoutCreateInfo eci = {};
        eci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ctx->vk.createDescriptorSetLayout(ctx->device, &eci, nullptr, &ctx->empty_set_layout);

        VkDescriptorSetLayoutBinding b_binds[5] = {};
        b_binds[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,        256, VK_SHADER_STAGE_ALL, nullptr};
        b_binds[1] = {1, VK_DESCRIPTOR_TYPE_SAMPLER,              256, VK_SHADER_STAGE_ALL, nullptr};
        b_binds[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,        256, VK_SHADER_STAGE_ALL, nullptr};
        b_binds[3] = {3, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 64,  VK_SHADER_STAGE_ALL, nullptr};
        b_binds[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 64,  VK_SHADER_STAGE_ALL, nullptr};
        VkDescriptorBindingFlags b_flags[5] = {
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        };
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {};
        bfci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bfci.bindingCount  = 5;
        bfci.pBindingFlags = b_flags;

        VkDescriptorSetLayoutCreateInfo bci = {};
        bci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        bci.pNext        = &bfci;
        bci.bindingCount = 5;
        bci.pBindings    = b_binds;
        if (ctx->vk.createDescriptorSetLayout(ctx->device, &bci, nullptr, &ctx->bindless_set_layout) != VK_SUCCESS) {
            bci.pNext = nullptr;
            ctx->vk.createDescriptorSetLayout(ctx->device, &bci, nullptr, &ctx->bindless_set_layout);
        }

        if (ctx->bindless_set_layout != VK_NULL_HANDLE) {
            VkDescriptorPoolSize bps[5] = {
                {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,        256},
                {VK_DESCRIPTOR_TYPE_SAMPLER,              256},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,        256},
                {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 64},
                {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 64},
            };
            VkDescriptorPoolCreateInfo bpci = {};
            bpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            bpci.maxSets       = 1;
            bpci.poolSizeCount = 5;
            bpci.pPoolSizes    = bps;
            if (ctx->vk.createDescriptorPool(ctx->device, &bpci, nullptr, &ctx->bindless_desc_pool) == VK_SUCCESS) {
                VkDescriptorSetAllocateInfo bsai = {};
                bsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                bsai.descriptorPool     = ctx->bindless_desc_pool;
                bsai.descriptorSetCount = 1;
                bsai.pSetLayouts        = &ctx->bindless_set_layout;
                ctx->vk.allocateDescriptorSets(ctx->device, &bsai, &ctx->bindless_desc_set);
            }
        }
    }

    /* Initialize 3-Frame-In-Flight Pipelined Ring Pools */
    VkDescriptorPoolSize pool_sizes[6] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         RDNA4_DESC_RING_MAX_SETS * 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         RDNA4_DESC_RING_MAX_SETS * 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, RDNA4_DESC_RING_MAX_SETS * 8},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          RDNA4_DESC_RING_MAX_SETS * 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          RDNA4_DESC_RING_MAX_SETS * 4},
        {VK_DESCRIPTOR_TYPE_SAMPLER,                RDNA4_DESC_RING_MAX_SETS * 4},
    };
    for (uint32_t i = 0; i < RDNA4_FRAMES_IN_FLIGHT; i++) {
        FrameRingSlot &slot = ctx->frames[i];
        VkCommandPoolCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = ctx->gfx_queue_family;
        ctx->vk.createCommandPool(ctx->device, &cpci, nullptr, &slot.gfx_cmd_pool);

        VkCommandBufferAllocateInfo cbai = {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = slot.gfx_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        ctx->vk.allocateCommandBuffers(ctx->device, &cbai, &slot.gfx_cmd_buf);

        cpci.queueFamilyIndex = ctx->xfer_queue_family;
        ctx->vk.createCommandPool(ctx->device, &cpci, nullptr, &slot.xfer_cmd_pool);
        cbai.commandPool = slot.xfer_cmd_pool;
        ctx->vk.allocateCommandBuffers(ctx->device, &cbai, &slot.xfer_cmd_buf);

        VkFenceCreateInfo fci = {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        ctx->vk.createFence(ctx->device, &fci, nullptr, &slot.fence);

        VkDescriptorPoolCreateInfo dpci = {};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = RDNA4_DESC_RING_MAX_SETS;
        dpci.poolSizeCount = 6;
        dpci.pPoolSizes    = pool_sizes;
        ctx->vk.createDescriptorPool(ctx->device, &dpci, nullptr, &slot.desc_pool);
        if (ctx->has_timestamps) {
            VkQueryPoolCreateInfo qpci = {};
            qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            ctx->vk.createQueryPool(ctx->device, &qpci, nullptr, &slot.ts_query_pool);
        }
        /* Note: slot.ubo_buffer is allocated lazily on first UBO use in ensure_slot_ubo()
         * preferring cached GTT host RAM so idle/blit-only clients consume 0 MiB of BAR0. */
    }

    ctx->info.vulkan_device_ready = true;
    return true;
}

static bool ensure_slot_ubo(rdna4_vk_ctx_t *ctx, uint32_t frame_idx) {
    if (!ctx || frame_idx >= RDNA4_FRAMES_IN_FLIGHT) return false;
    FrameRingSlot &slot = ctx->frames[frame_idx];
    if (slot.ubo_ready.load(std::memory_order_acquire)) {
        return slot.ubo_mapped != nullptr;
    }
    std::lock_guard<std::mutex> lk(slot.ubo_mu);
    if (slot.ubo_ready.load(std::memory_order_relaxed)) {
        return slot.ubo_mapped != nullptr;
    }
    if (ctx->info.vulkan_device_ready) {
        /* Lazily allocate 8 MiB host-visible UBO / inline-bytes ring buffer.
         * Prefer GTT (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, non-DEVICE_LOCAL)
         * FIRST so active Metal apps consume 0 MiB of the 256 MiB BAR0 visible VRAM
         * window and get fast cached host writes, with BAR0 fallback if needed. */
        VkBufferCreateInfo bci = {};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = slot.ubo_capacity;
        bci.usage       = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          (ctx->has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (ctx->vk.createBuffer(ctx->device, &bci, nullptr, &slot.ubo_buffer) == VK_SUCCESS) {
            VkMemoryRequirements req = {};
            ctx->vk.getBufferMemoryRequirements(ctx->device, slot.ubo_buffer, &req);
            const VkMemoryPropertyFlags host_req =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t cand_mts[3] = {
                find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                    host_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                    host_req, 0,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                find_memory_type(ctx->mem_props, req.memoryTypeBits,
                                 host_req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            };
            for (int c = 0; c < 3 && slot.ubo_memory == VK_NULL_HANDLE; c++) {
                uint32_t mt = cand_mts[c];
                if (mt == UINT32_MAX) continue;
                bool dup = false;
                for (int p = 0; p < c; p++) {
                    if (cand_mts[p] == mt) { dup = true; break; }
                }
                if (dup) continue;
                VkMemoryAllocateFlagsInfo mafi = {};
                mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo mai = {};
                mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.pNext           = ctx->has_bda ? &mafi : nullptr;
                mai.allocationSize  = req.size;
                mai.memoryTypeIndex = mt;
                if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &slot.ubo_memory) == VK_SUCCESS) {
                    ctx->vk.bindBufferMemory(ctx->device, slot.ubo_buffer, slot.ubo_memory, 0);
                    void *p = nullptr;
                    if (ctx->vk.mapMemory(ctx->device, slot.ubo_memory, 0, slot.ubo_capacity, 0, &p) == VK_SUCCESS) {
                        slot.ubo_mapped = static_cast<uint8_t *>(p);
                    }
                    if (ctx->has_bda && ctx->vk.getBufferDeviceAddress) {
                        VkBufferDeviceAddressInfo bdai = {};
                        bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                        bdai.buffer = slot.ubo_buffer;
                        slot.ubo_device_address = ctx->vk.getBufferDeviceAddress(ctx->device, &bdai);
                    }
                }
            }
            if (slot.ubo_memory == VK_NULL_HANDLE || slot.ubo_mapped == nullptr) {
                if (slot.ubo_memory != VK_NULL_HANDLE) {
                    ctx->vk.freeMemory(ctx->device, slot.ubo_memory, nullptr);
                    slot.ubo_memory = VK_NULL_HANDLE;
                }
                ctx->vk.destroyBuffer(ctx->device, slot.ubo_buffer, nullptr);
                slot.ubo_buffer = VK_NULL_HANDLE;
                slot.ubo_device_address = 0;
            }
        }
        if (slot.ubo_mapped != nullptr) {
            slot.ubo_ready.store(true, std::memory_order_release);
            return true;
        }
        return false;
    }

    /* Offline / software-only fallback ring buffer (allocated lazily) */
    slot.ubo_offline_buf = static_cast<uint8_t *>(aligned_alloc(64, slot.ubo_capacity));
    slot.ubo_mapped = slot.ubo_offline_buf;
    if (slot.ubo_mapped != nullptr) {
        slot.ubo_ready.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

static bool ensure_slot_addr_buf(rdna4_vk_ctx_t *ctx, uint32_t frame_idx) {
    if (!ctx || frame_idx >= RDNA4_FRAMES_IN_FLIGHT || !ctx->info.vulkan_device_ready) return false;
    FrameRingSlot &slot = ctx->frames[frame_idx];
    if (slot.addr_ready.load(std::memory_order_acquire)) {
        return slot.addr_mapped != nullptr;
    }
    std::lock_guard<std::mutex> lk(slot.addr_mu);
    if (slot.addr_ready.load(std::memory_order_relaxed)) {
        return slot.addr_mapped != nullptr;
    }
    VkBufferCreateInfo bci = {};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = slot.addr_capacity;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->vk.createBuffer(ctx->device, &bci, nullptr, &slot.addr_buffer) == VK_SUCCESS) {
        VkMemoryRequirements req = {};
        ctx->vk.getBufferMemoryRequirements(ctx->device, slot.addr_buffer, &req);
        const VkMemoryPropertyFlags host_req =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        /* Prefer WC BAR0 visible VRAM (64 KiB/slot = 192 KiB total) so shaders fetch
         * __buffer_address_table from 320 GB/s GDDR6 VRAM instead of crossing TB3;
         * gracefully fall back to GTT if BAR0 is full. */
        uint32_t cand_mts[3] = {
            find_memory_type(ctx->mem_props, req.memoryTypeBits,
                             host_req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                host_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                host_req, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        };
        for (int c = 0; c < 3 && slot.addr_memory == VK_NULL_HANDLE; c++) {
            uint32_t mt = cand_mts[c];
            if (mt == UINT32_MAX) continue;
            bool dup = false;
            for (int p = 0; p < c; p++) if (cand_mts[p] == mt) { dup = true; break; }
            if (dup) continue;
            VkMemoryAllocateInfo mai = {};
            mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize  = req.size;
            mai.memoryTypeIndex = mt;
            if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &slot.addr_memory) == VK_SUCCESS) {
                ctx->vk.bindBufferMemory(ctx->device, slot.addr_buffer, slot.addr_memory, 0);
                void *p = nullptr;
                if (ctx->vk.mapMemory(ctx->device, slot.addr_memory, 0, slot.addr_capacity, 0, &p) == VK_SUCCESS) {
                    slot.addr_mapped = static_cast<uint8_t *>(p);
                }
            }
        }
        if (slot.addr_memory == VK_NULL_HANDLE || slot.addr_mapped == nullptr) {
            if (slot.addr_memory != VK_NULL_HANDLE) {
                ctx->vk.freeMemory(ctx->device, slot.addr_memory, nullptr);
                slot.addr_memory = VK_NULL_HANDLE;
            }
            ctx->vk.destroyBuffer(ctx->device, slot.addr_buffer, nullptr);
            slot.addr_buffer = VK_NULL_HANDLE;
        }
    }
    if (slot.addr_mapped != nullptr) {
        slot.addr_ready.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

/* Upper-bound per-CB GPU fence/timeline wait timeout (default 10s; override via
 * RDNA4_GPU_WAIT_TIMEOUT_MS). Prevents indefinite hangs if a hardware ring stalls. */
static uint64_t rdna4_gpu_wait_timeout_ns(void) {
    static std::atomic<uint64_t> cached_ns{0};
    uint64_t v = cached_ns.load(std::memory_order_acquire);
    if (v != 0) return v;
    uint64_t ms = 10000ULL;
    if (const char *env = getenv("RDNA4_GPU_WAIT_TIMEOUT_MS")) {
        unsigned long long parsed = strtoull(env, nullptr, 10);
        if (parsed >= 100ULL && parsed <= 600000ULL) {
            ms = static_cast<uint64_t>(parsed);
        }
    }
    v = ms * 1000000ULL;
    cached_ns.store(v, std::memory_order_release);
    return v;
}

static uint64_t rdna4_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static void advance_atomic_max(std::atomic<uint64_t> &target, uint64_t val) {
    uint64_t cur = target.load(std::memory_order_acquire);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_release)) {
    }
}

/* Read hardware TOP/BOTTOM_OF_PIPE timestamp delta for a completed ring slot (called under slot.fence_mu). */
static void read_slot_gpu_timestamp_locked(rdna4_vk_ctx_t *ctx, FrameRingSlot &slot, uint64_t ticket) {
    if (!ctx->has_timestamps || !slot.ts_written || slot.ts_query_pool == VK_NULL_HANDLE || ticket == 0) {
        slot.ts_written = false;
        return;
    }
    uint64_t ts[2] = {0, 0};
    VkResult qr = ctx->vk.getQueryPoolResults(
        ctx->device, slot.ts_query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);
    slot.ts_written = false;
    if (qr == VK_SUCCESS && ts[1] != ts[0]) {
        const uint64_t mask = (ctx->gfx_timestamp_valid_bits >= 64u)
                                  ? UINT64_MAX
                                  : ((1ULL << ctx->gfx_timestamp_valid_bits) - 1ULL);
        const uint64_t delta_ticks = (ts[1] - ts[0]) & mask;
        if (delta_ticks > 0 && delta_ticks < (mask >> 1)) {
            const uint64_t dur_ns = static_cast<uint64_t>(
                static_cast<double>(delta_ticks) * static_cast<double>(ctx->timestamp_period_ns));
            if (dur_ns > 0) {
                uint32_t s = static_cast<uint32_t>(ticket % kMaxInflightQueue);
                ctx->ticket_gpu_dur_ns[s].store(dur_ns, std::memory_order_relaxed);
                ctx->ticket_gpu_dur_id[s].store(ticket, std::memory_order_release);
            }
        }
    }
}

static bool rdna4_dir_is_writable(const std::string &dir) {
    if (dir.empty()) return false;
    std::string probe = make_unique_tmp_path(dir + "/.rdna4_probe");
    int fd = open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    close(fd);
    unlink(probe.c_str());
    return true;
}

/* Forward declarations for pool/impcache/coalesce teardown helpers */
static void rdna4_mem_pool_destroy_all(rdna4_vk_ctx_t *ctx);
static void rdna4_ios_imp_destroy_all(rdna4_vk_ctx_t *ctx);

/* =========================================================================
 * Completion Watcher Thread (Dedicated off-main-thread fence/timeline waiter)
 * ========================================================================= */
static void completion_watcher_main(rdna4_vk_ctx_t *ctx) {
    for (;;) {
        CompletionEntry entry;
        {
            std::unique_lock<std::mutex> lk(ctx->watcher_mu);
            ctx->watcher_cv.wait(lk, [&] {
                return ctx->watcher_stop || (ctx->watcher_head != ctx->watcher_tail);
            });
            if (ctx->watcher_stop && ctx->watcher_head == ctx->watcher_tail) {
                break;
            }
            entry = ctx->watcher_ring[ctx->watcher_head];
            ctx->watcher_head = (ctx->watcher_head + 1u) % kMaxInflightQueue;
        }

        if (entry.has_vk_work && ctx->info.vulkan_device_ready) {
            const uint64_t wait_ns = ctx->gpu_hung.load(std::memory_order_acquire)
                                         ? 250000000ULL /* 250 ms fast drain after ring hang */
                                         : rdna4_gpu_wait_timeout_ns();
            VkResult wr = VK_SUCCESS;
            if (ctx->timeline_sem != VK_NULL_HANDLE && ctx->vk.waitSemaphores && entry.timeline_value > 0) {
                /* Skip wait if direct caller-thread rdna4_vk_wait_ticket already waited past this value! */
                if (ctx->gpu_completed_timeline.load(std::memory_order_acquire) < entry.timeline_value) {
                    VkSemaphoreWaitInfo swi = {};
                    swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                    swi.semaphoreCount = 1;
                    swi.pSemaphores    = &ctx->timeline_sem;
                    swi.pValues        = &entry.timeline_value;
                    wr = ctx->vk.waitSemaphores(ctx->device, &swi, wait_ns);
                    if (wr == VK_SUCCESS) {
                        advance_atomic_max(ctx->gpu_completed_timeline, entry.timeline_value);
                    }
                }
                if (wr == VK_SUCCESS && entry.frame_slot < RDNA4_FRAMES_IN_FLIGHT) {
                    FrameRingSlot &slot = ctx->frames[entry.frame_slot];
                    std::lock_guard<std::mutex> flk(slot.fence_mu);
                    if (slot.fence_in_flight && slot.last_ticket == entry.ticket) {
                        read_slot_gpu_timestamp_locked(ctx, slot, entry.ticket);
                        slot.fence_in_flight = false;
                    }
                }
            } else if (entry.fence != VK_NULL_HANDLE && entry.frame_slot < RDNA4_FRAMES_IN_FLIGHT) {
                FrameRingSlot &slot = ctx->frames[entry.frame_slot];
                std::lock_guard<std::mutex> flk(slot.fence_mu);
                if (slot.fence_in_flight && slot.last_ticket == entry.ticket) {
                    wr = ctx->vk.waitForFences(ctx->device, 1, &entry.fence, VK_TRUE, wait_ns);
                    if (wr == VK_SUCCESS) {
                        read_slot_gpu_timestamp_locked(ctx, slot, entry.ticket);
                        slot.fence_in_flight = false;
                    }
                }
            }
            if (wr == VK_SUCCESS) {
                ctx->gpu_hung.store(false, std::memory_order_release);
            } else {
                ctx->gpu_hung.store(true, std::memory_order_release);
                entry.status = (wr == VK_TIMEOUT) ? static_cast<int>(VK_ERROR_DEVICE_LOST)
                                                  : static_cast<int>(wr);
                char msg[160];
                if (wr == VK_TIMEOUT) {
                    snprintf(msg, sizeof(msg),
                             "RDNA4 GPU command buffer timed out after %.2f s (hardware ring stall/reset)",
                             static_cast<double>(wait_ns) * 1e-9);
                } else {
                    snprintf(msg, sizeof(msg),
                             "RDNA4 GPU wait failed (VkResult %d; device reset or lost)",
                             static_cast<int>(wr));
                }
                set_ctx_error(ctx, msg);
            }
        }

        record_ticket_status(ctx, entry.ticket, static_cast<int32_t>(entry.status));

        /* Invoke completed_cb (which enqueues GCD completion work) BEFORE publishing
         * completed_ticket and notifying wait_cv so waitUntilCompleted sees it queued! */
        if (entry.completed_cb) {
            entry.completed_cb(entry.ticket, entry.status, entry.user_ctx);
            ctx->pending_cb_handlers.fetch_sub(1, std::memory_order_release);
        }

        /* Advance completed ticket monotonically */
        advance_atomic_max(ctx->completed_ticket, entry.ticket);

        {
            std::lock_guard<std::mutex> lk(ctx->watcher_mu);
        }
        ctx->wait_cv.notify_all();
    }
}

/* =========================================================================
 * Backend Create / Destroy / Queries
 * ========================================================================= */
extern "C" rdna4_vk_ctx_t *rdna4_vk_create(const char *cache_dir_override) {
    auto *ctx = new rdna4_vk_ctx_t();

    /* Default RX 9060 XT 16GB (Navi 44 / GFX1200) specs (overridden if live VkPhysicalDevice reports) */
    ctx->info.vendor_id          = 0x1002u;
    ctx->info.device_id          = 0x7590u;
    ctx->info.vram_bytes         = 16ULL << 30;
    ctx->info.max_sample_count   = 8u;
    ctx->info.has_tessellation   = true;
    ctx->info.has_anisotropy_16x = true;
    ctx->info.has_bc_compression = true;
    ctx->info.has_provoking_vertex = true;
    strlcpy(ctx->info.device_name, "AMD Radeon RX 9060 XT 16GB (RADV GFX1200)", sizeof(ctx->info.device_name));
    strlcpy(ctx->info.driver_info, "RDNA4intosh Metal 3 -> Vulkan 1.4 (RADV + ACO GFX1200)", sizeof(ctx->info.driver_info));

    /* Persistent cache directory with sandbox-safe fallback chain:
     * override/env -> ~/Library/Caches/RDNA4intosh -> _CS_DARWIN_USER_CACHE_DIR ->
     * _CS_DARWIN_USER_TEMP_DIR/TemporaryItems/RDNA4intosh -> in-memory only. */
    std::vector<std::string> cache_cands;
    if (cache_dir_override && cache_dir_override[0]) {
        cache_cands.push_back(cache_dir_override);
    } else if (const char *env = getenv("RDNA4_CACHE_DIR")) {
        if (env[0]) cache_cands.push_back(env);
    }
    if (const char *home = getenv("HOME")) {
        if (home[0]) cache_cands.push_back(std::string(home) + "/Library/Caches/RDNA4intosh");
    }
    {
        char ucd[1024] = {};
        size_t n = confstr(_CS_DARWIN_USER_CACHE_DIR, ucd, sizeof(ucd));
        if (n > 0 && n < sizeof(ucd) && ucd[0]) {
            cache_cands.push_back(std::string(ucd) + "/RDNA4intosh");
        }
        char utd[1024] = {};
        n = confstr(_CS_DARWIN_USER_TEMP_DIR, utd, sizeof(utd));
        if (n > 0 && n < sizeof(utd) && utd[0]) {
            cache_cands.push_back(std::string(utd) + "/TemporaryItems/RDNA4intosh");
        }
    }
    cache_cands.push_back("/tmp/rdna4_shader_cache");

    ctx->cache_dir_writable = false;
    for (const auto &cand : cache_cands) {
        mkdir_p(cand + "/shaders");
        if (rdna4_dir_is_writable(cand)) {
            ctx->cache_dir          = cand;
            ctx->cache_dir_writable = true;
            break;
        }
    }
    if (!ctx->cache_dir_writable && !cache_cands.empty()) {
        /* Sandboxed process with no writable disk path: read-only/in-memory cache mode */
        ctx->cache_dir = cache_cands[0];
    }

    if (const char *tw = getenv("RDNA4_MANAGED_TWINS")) {
        if (strcmp(tw, "0") == 0) {
            ctx->managed_twin_policy = 0;
        } else if (strcmp(tw, "1") == 0 || strcmp(tw, "2") == 0) {
            ctx->managed_twin_policy = 2;
            ctx->managed_twin_active.store(true, std::memory_order_relaxed);
        }
    }
    if (const char *cb = getenv("RDNA4_CB_COALESCE")) {
        if (strcmp(cb, "0") == 0) ctx->coalesce_enabled = false;
    }
    if (const char *ps = getenv("RDNA4_PERF_STATS")) {
        if (ps[0] && strcmp(ps, "0") != 0) {
            g_perf.on.store(true, std::memory_order_relaxed);
            atexit(rdna4_perf_dump); /* backstop when ctx is never destroyed */
        }
    }

    /* Load AIR->SPIR-V translator via dlopen (LGPL boundary) */
    load_air2spirv(ctx);

    /* Load Vulkan 1.4 loader / RADV ICD */
    load_vulkan_and_init_device(ctx);

    ctx->watcher_thread = std::thread(completion_watcher_main, ctx);
    return ctx;
}

extern "C" void rdna4_vk_destroy(rdna4_vk_ctx_t *ctx) {
    if (!ctx) return;

    /* Stop any coalescing timer synchronously (zero UAF) and flush pending plain CBs */
    {
        std::lock_guard<std::mutex> slk(ctx->submit_mu);
        ctx->coalesce_stopping = true;
        ctx->coalesce_gen++;
    }
    if (ctx->coalesce_timer_queue) {
        dispatch_sync(ctx->coalesce_timer_queue, ^{
            if (ctx->coalesce_timer) {
                dispatch_source_cancel(ctx->coalesce_timer);
                dispatch_release(ctx->coalesce_timer);
                ctx->coalesce_timer = nullptr;
            }
        });
        dispatch_release(ctx->coalesce_timer_queue);
        ctx->coalesce_timer_queue = nullptr;
    }
    rdna4_vk_flush_pending(ctx);

    /* Flush persistent VkPipelineCache before teardown */
    rdna4_vk_pipeline_cache_flush(ctx);

    {
        std::lock_guard<std::mutex> lk(ctx->watcher_mu);
        ctx->watcher_stop = true;
    }
    ctx->watcher_cv.notify_all();
    ctx->wait_cv.notify_all();
    if (ctx->watcher_thread.joinable()) {
        if (ctx->watcher_thread.get_id() == std::this_thread::get_id()) {
            ctx->watcher_thread.detach();
        } else {
            ctx->watcher_thread.join();
        }
    }

    if (ctx->info.vulkan_device_ready && ctx->vk.deviceWaitIdle &&
        !ctx->gpu_hung.load(std::memory_order_acquire)) {
        ctx->vk.deviceWaitIdle(ctx->device);
    }

    /* Drain slab sub-allocator, recycled whole BOs, deferred frees, and P4 IOSurface imports */
    rdna4_mem_pool_destroy_all(ctx);
    rdna4_ios_imp_destroy_all(ctx);

    /* Release cached shaders */
    {
        std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
        for (auto &kv : ctx->shader_ram_cache) {
            rdna4_vk_shader_t *sh = kv.second;
            if (ctx->info.vulkan_device_ready && sh->vk_module != VK_NULL_HANDLE) {
                ctx->vk.destroyShaderModule(ctx->device, sh->vk_module, nullptr);
            }
            free(sh->spirv_words);
            delete sh;
        }
        ctx->shader_ram_cache.clear();
    }

    /* Release cached framebuffers & render passes */
    {
        std::lock_guard<std::mutex> lk(ctx->fb_cache_mu);
        for (const auto &e : ctx->fb_cache) {
            if (ctx->info.vulkan_device_ready && e.fb != VK_NULL_HANDLE) {
                ctx->vk.destroyFramebuffer(ctx->device, e.fb, nullptr);
            }
        }
        ctx->fb_cache.clear();
    }
    {
        std::lock_guard<std::mutex> lk(ctx->rp_cache_mu);
        for (auto &kv : ctx->rp_cache) {
            if (ctx->info.vulkan_device_ready && kv.second != VK_NULL_HANDLE) {
                ctx->vk.destroyRenderPass(ctx->device, kv.second, nullptr);
            }
        }
        ctx->rp_cache.clear();
    }

    for (uint32_t i = 0; i < RDNA4_FRAMES_IN_FLIGHT; i++) {
        FrameRingSlot &s = ctx->frames[i];
        if (ctx->info.vulkan_device_ready) {
            for (VkFramebuffer fb : s.transient_framebuffers) {
                if (fb != VK_NULL_HANDLE) ctx->vk.destroyFramebuffer(ctx->device, fb, nullptr);
            }
            s.transient_framebuffers.clear();
            for (VkImageView iv : s.transient_views) {
                if (iv != VK_NULL_HANDLE) ctx->vk.destroyImageView(ctx->device, iv, nullptr);
            }
            s.transient_views.clear();
            if (s.addr_memory != VK_NULL_HANDLE) {
                if (s.addr_mapped != nullptr) ctx->vk.unmapMemory(ctx->device, s.addr_memory);
                ctx->vk.freeMemory(ctx->device, s.addr_memory, nullptr);
            }
            if (s.addr_buffer != VK_NULL_HANDLE) ctx->vk.destroyBuffer(ctx->device, s.addr_buffer, nullptr);
            if (s.ubo_memory != VK_NULL_HANDLE) {
                if (s.ubo_mapped != nullptr && s.ubo_mapped != s.ubo_offline_buf) {
                    ctx->vk.unmapMemory(ctx->device, s.ubo_memory);
                }
                ctx->vk.freeMemory(ctx->device, s.ubo_memory, nullptr);
            }
            if (s.ubo_buffer != VK_NULL_HANDLE) ctx->vk.destroyBuffer(ctx->device, s.ubo_buffer, nullptr);
            if (s.ts_query_pool != VK_NULL_HANDLE && ctx->vk.destroyQueryPool) {
                ctx->vk.destroyQueryPool(ctx->device, s.ts_query_pool, nullptr);
            }
            if (s.desc_pool != VK_NULL_HANDLE) ctx->vk.destroyDescriptorPool(ctx->device, s.desc_pool, nullptr);
            if (s.fence != VK_NULL_HANDLE) ctx->vk.destroyFence(ctx->device, s.fence, nullptr);
            if (s.gfx_cmd_pool != VK_NULL_HANDLE) ctx->vk.destroyCommandPool(ctx->device, s.gfx_cmd_pool, nullptr);
            if (s.xfer_cmd_pool != VK_NULL_HANDLE) ctx->vk.destroyCommandPool(ctx->device, s.xfer_cmd_pool, nullptr);
        }
        free(s.ubo_offline_buf);
    }

    if (ctx->info.vulkan_device_ready) {
        if (ctx->bindless_desc_pool != VK_NULL_HANDLE) ctx->vk.destroyDescriptorPool(ctx->device, ctx->bindless_desc_pool, nullptr);
        if (ctx->bindless_set_layout != VK_NULL_HANDLE) ctx->vk.destroyDescriptorSetLayout(ctx->device, ctx->bindless_set_layout, nullptr);
        if (ctx->empty_set_layout != VK_NULL_HANDLE) ctx->vk.destroyDescriptorSetLayout(ctx->device, ctx->empty_set_layout, nullptr);
        if (ctx->pipeline_cache != VK_NULL_HANDLE) ctx->vk.destroyPipelineCache(ctx->device, ctx->pipeline_cache, nullptr);
        if (ctx->timeline_sem != VK_NULL_HANDLE) ctx->vk.destroySemaphore(ctx->device, ctx->timeline_sem, nullptr);
        if (ctx->device != VK_NULL_HANDLE) ctx->vk.destroyDevice(ctx->device, nullptr);
    }
    if (ctx->instance != VK_NULL_HANDLE && ctx->vk.destroyInstance) {
        ctx->vk.destroyInstance(ctx->instance, nullptr);
    }
    if (ctx->air_lib_handle) dlclose(ctx->air_lib_handle);
    if (ctx->vk_lib_handle) dlclose(ctx->vk_lib_handle);

    rdna4_perf_dump(); /* RDNA4_PERF_STATS=1: print CPU encode-path breakdown */
    delete ctx;
}

extern "C" void rdna4_vk_set_require_live_vulkan(rdna4_vk_ctx_t *ctx, bool require_live) {
    if (!ctx) return;
    ctx->require_live_vk = require_live;
    if (require_live && !ctx->info.vulkan_device_ready &&
        !ctx->logged_live_vk_err.exchange(true, std::memory_order_acq_rel)) {
        fprintf(stderr, "RDNA4MTLDriver: %s\n",
                ctx->info.init_error[0] ? ctx->info.init_error
                                        : "Vulkan/RADV device not ready (hardware GPU queues unavailable)");
    }
}

extern "C" const char *rdna4_vk_get_last_error(rdna4_vk_ctx_t *ctx) {
    if (!ctx) return "";
    std::lock_guard<std::mutex> lk(ctx->err_mu);
    if (ctx->last_error[0]) return ctx->last_error;
    return ctx->info.init_error;
}

extern "C" void rdna4_vk_get_device_info(rdna4_vk_ctx_t *ctx, rdna4_vk_device_info_t *out) {
    if (!ctx || !out) return;
    *out = ctx->info;
}

extern "C" void rdna4_vk_get_ring_stats(rdna4_vk_ctx_t *ctx, rdna4_vk_ring_stats_t *out) {
    if (!ctx || !out) return;
    out->frames_in_flight             = RDNA4_FRAMES_IN_FLIGHT;
    out->current_frame_index          = ctx->current_frame.load(std::memory_order_relaxed);
    out->total_frame_wraps            = ctx->total_frame_wraps.load(std::memory_order_relaxed);
    out->total_desc_allocs            = ctx->total_desc_allocs.load(std::memory_order_relaxed);
    out->total_desc_resets            = ctx->total_desc_resets.load(std::memory_order_relaxed);
    out->total_ubo_allocs             = ctx->total_ubo_allocs.load(std::memory_order_relaxed);
    out->total_ubo_bytes              = ctx->total_ubo_bytes.load(std::memory_order_relaxed);
    out->dynamic_heap_allocs_on_hot_path = ctx->hot_path_heap_allocs.load(std::memory_order_relaxed);
}

extern "C" void rdna4_vk_get_cache_stats(rdna4_vk_ctx_t *ctx, rdna4_vk_cache_stats_t *out) {
    if (!ctx || !out) return;
    out->shader_ram_hits         = ctx->shader_ram_hits.load(std::memory_order_relaxed);
    out->shader_disk_hits        = ctx->shader_disk_hits.load(std::memory_order_relaxed);
    out->shader_misses           = ctx->shader_misses.load(std::memory_order_relaxed);
    out->pso_variant_hits        = ctx->pso_variant_hits.load(std::memory_order_relaxed);
    out->pso_variant_misses      = ctx->pso_variant_misses.load(std::memory_order_relaxed);
    out->vk_pipeline_cache_bytes = ctx->vk_pipeline_cache_bytes.load(std::memory_order_relaxed);
    strlcpy(out->cache_dir, ctx->cache_dir.c_str(), sizeof(out->cache_dir));
}

/* =========================================================================
 * Slab Sub-Allocator (<= 256 KiB buffers) + Fence-Gated Whole-BO Recycler
 * & P4 IOSurface Shared Import Cache (VK_EXT_external_memory_host)
 * ========================================================================= */
static constexpr uint64_t kSlabSizeBytes        = 8ULL << 20;  /* 8 MiB slabs */
static constexpr uint64_t kSlabMaxAllocBytes    = 256ULL << 10; /* <= 256 KiB in slabs */
static constexpr uint64_t kRecycleMaxBOBytes    = 16ULL << 20;  /* <= 16 MiB whole-BO recycle */
static constexpr uint64_t kRecycleCapBytes      = 64ULL << 20;  /* 64 MiB total recycle bin */
static constexpr size_t   kRecycleMaxEntries    = 32u;
static constexpr uint64_t kManagedTwinMinBytes  = 1ULL << 20;   /* >= 1 MiB Managed VRAM twin */
static constexpr uint64_t kIosImpIdleNs         = 2000000000ULL; /* 2 s unused import hold */
static constexpr uint64_t kIosImpLowIdleNs      = 1000000000ULL; /* 1 s unproven hold */
static constexpr uint64_t kIosImpCapBytes       = 128ULL << 20; /* 128 MiB unused cap */
static constexpr uint64_t kIosShadowMinBytes    = 4ULL << 20;   /* >= 4 MiB VRAM shadow */
static constexpr uint64_t kIosHostImportMaxBO   = 64ULL << 20;  /* Matches RDNA4_HOST_IMPORT_MAX_BO */

static void rdna4_slab_return_block_locked(rdna4_vk_ctx_t::MemSlab &slab, uint64_t off, uint64_t sz) {
    auto &fl = slab.free_list;
    size_t pos = 0;
    while (pos < fl.size() && fl[pos].off < off) pos++;
    fl.insert(fl.begin() + static_cast<ptrdiff_t>(pos), {off, sz});
    /* Coalesce with next and previous blocks */
    if (pos + 1 < fl.size() && fl[pos].off + fl[pos].size == fl[pos + 1].off) {
        fl[pos].size += fl[pos + 1].size;
        fl.erase(fl.begin() + static_cast<ptrdiff_t>(pos + 1));
    }
    if (pos > 0 && fl[pos - 1].off + fl[pos - 1].size == fl[pos].off) {
        fl[pos - 1].size += fl[pos].size;
        fl.erase(fl.begin() + static_cast<ptrdiff_t>(pos));
    }
}

static void rdna4_mem_pool_drain_locked(rdna4_vk_ctx_t *ctx,
                                        std::vector<std::pair<VkDeviceMemory, bool>> &to_free) {
    const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);
    /* Return completed deferred sub-allocations back to their slabs */
    for (size_t i = 0; i < ctx->deferred_sub_frees.size(); ) {
        const auto &df = ctx->deferred_sub_frees[i];
        if (df.retire_ticket <= done) {
            for (auto &slab : ctx->slabs) {
                if (slab.id == df.slab_id) {
                    rdna4_slab_return_block_locked(slab, df.off, df.size);
                    break;
                }
            }
            ctx->deferred_sub_frees[i] = ctx->deferred_sub_frees.back();
            ctx->deferred_sub_frees.pop_back();
        } else {
            i++;
        }
    }
    /* Collect completed deferred whole-BO frees (vkFreeMemory runs outside lock!) */
    for (size_t i = 0; i < ctx->deferred_whole_frees.size(); ) {
        if (ctx->deferred_whole_frees[i].retire_ticket <= done) {
            to_free.push_back({ctx->deferred_whole_frees[i].mem, ctx->deferred_whole_frees[i].unmap});
            ctx->deferred_whole_frees[i] = ctx->deferred_whole_frees.back();
            ctx->deferred_whole_frees.pop_back();
        } else {
            i++;
        }
    }
}

static void rdna4_mem_pool_flush_free_list(rdna4_vk_ctx_t *ctx,
                                           const std::vector<std::pair<VkDeviceMemory, bool>> &to_free) {
    if (!ctx->info.vulkan_device_ready) return;
    for (const auto &p : to_free) {
        if (p.first == VK_NULL_HANDLE) continue;
        if (p.second && ctx->vk.unmapMemory) ctx->vk.unmapMemory(ctx->device, p.first);
        ctx->vk.freeMemory(ctx->device, p.first, nullptr);
    }
}

static bool rdna4_mem_pool_alloc(rdna4_vk_ctx_t *ctx, uint32_t mt, uint64_t size, uint64_t align,
                                 bool bda, bool map, VkDeviceMemory *out_mem, uint64_t *out_off,
                                 uint64_t *out_alloc_sz, void **out_map,
                                 uint32_t *out_kind, uint32_t *out_slab_id) {
    *out_mem = VK_NULL_HANDLE;
    *out_off = 0;
    *out_alloc_sz = size;
    *out_map = nullptr;
    *out_kind = 0;
    *out_slab_id = 0;
    if (!ctx || !ctx->info.vulkan_device_ready || size == 0) return false;

    const uint64_t eff_align = (align > 256ULL) ? align : 256ULL;
    const uint64_t aligned_sz = align_up(static_cast<size_t>(size), static_cast<size_t>(eff_align));

    std::vector<std::pair<VkDeviceMemory, bool>> to_free;

    /* 1. Slab sub-allocation fast path for small buffers (<= 256 KiB) */
    if (aligned_sz <= kSlabMaxAllocBytes) {
        {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, to_free);
            for (auto &slab : ctx->slabs) {
                if (slab.mt != mt || slab.bda != bda || slab.mapped != map) continue;
                for (size_t i = 0; i < slab.free_list.size(); i++) {
                    auto blk = slab.free_list[i];
                    uint64_t aoff = align_up(static_cast<size_t>(blk.off), static_cast<size_t>(eff_align));
                    uint64_t pad  = aoff - blk.off;
                    if (pad + aligned_sz <= blk.size) {
                        uint64_t tail_off = aoff + aligned_sz;
                        uint64_t tail_sz  = (blk.off + blk.size) - tail_off;
                        slab.free_list.erase(slab.free_list.begin() + static_cast<ptrdiff_t>(i));
                        if (pad > 0) rdna4_slab_return_block_locked(slab, blk.off, pad);
                        if (tail_sz > 0) rdna4_slab_return_block_locked(slab, tail_off, tail_sz);
                        *out_mem      = slab.mem;
                        *out_off      = aoff;
                        *out_alloc_sz = aligned_sz;
                        *out_map      = slab.map_ptr ? (slab.map_ptr + aoff) : nullptr;
                        *out_kind     = 1;
                        *out_slab_id  = slab.id;
                        break;
                    }
                }
                if (*out_mem != VK_NULL_HANDLE) break;
            }
        }
        rdna4_mem_pool_flush_free_list(ctx, to_free);
        if (*out_mem != VK_NULL_HANDLE) return true;

        /* Allocate a new 8 MiB slab (outside mem_pool_mu!) */
        VkMemoryAllocateFlagsInfo mafi = {};
        mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo mai = {};
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext           = bda ? &mafi : nullptr;
        mai.allocationSize  = kSlabSizeBytes;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &smem) == VK_SUCCESS && smem != VK_NULL_HANDLE) {
            uint8_t *smap = nullptr;
            bool map_ok = true;
            if (map) {
                void *p = nullptr;
                if (ctx->vk.mapMemory(ctx->device, smem, 0, kSlabSizeBytes, 0, &p) == VK_SUCCESS && p) {
                    smap = static_cast<uint8_t *>(p);
                } else {
                    map_ok = false;
                }
            }
            if (map_ok) {
                std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
                rdna4_vk_ctx_t::MemSlab ns;
                ns.id      = ctx->next_slab_id++;
                ns.mt      = mt;
                ns.bda     = bda;
                ns.mapped  = map;
                ns.mem     = smem;
                ns.map_ptr = smap;
                ns.size    = kSlabSizeBytes;
                if (kSlabSizeBytes > aligned_sz) {
                    ns.free_list.push_back({aligned_sz, kSlabSizeBytes - aligned_sz});
                }
                *out_mem      = smem;
                *out_off      = 0;
                *out_alloc_sz = aligned_sz;
                *out_map      = smap;
                *out_kind     = 1;
                *out_slab_id  = ns.id;
                ctx->slabs.push_back(std::move(ns));
                return true;
            }
            ctx->vk.freeMemory(ctx->device, smem, nullptr);
        }
        /* Fall through to direct allocation if slab alloc failed (e.g. tight BAR0) */
    }

    /* 2. Fence-gated whole-BO recycle bin for medium buffers (<= 16 MiB) */
    if (size <= kRecycleMaxBOBytes) {
        const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);
        {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, to_free);
            for (size_t i = 0; i < ctx->recycled_whole_bos.size(); i++) {
                const auto &rb = ctx->recycled_whole_bos[i];
                if (rb.mt == mt && rb.bda == bda && rb.mapped == map &&
                    rb.size >= size && rb.size <= size + (size >> 2) + 4096ULL &&
                    rb.retire_ticket <= done) {
                    *out_mem      = rb.mem;
                    *out_off      = 0;
                    *out_alloc_sz = rb.size;
                    *out_map      = rb.map_ptr;
                    *out_kind     = 2;
                    ctx->recycled_whole_bytes -= rb.size;
                    ctx->recycled_whole_bos[i] = ctx->recycled_whole_bos.back();
                    ctx->recycled_whole_bos.pop_back();
                    break;
                }
            }
        }
        rdna4_mem_pool_flush_free_list(ctx, to_free);
        if (*out_mem != VK_NULL_HANDLE) return true;
    }

    /* 3. Fresh VkDeviceMemory allocation (retry once after draining recycle bin on OOM) */
    VkMemoryAllocateFlagsInfo mafi = {};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai = {};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = bda ? &mafi : nullptr;
    mai.allocationSize  = size;
    mai.memoryTypeIndex = mt;
    VkResult vr = ctx->vk.allocateMemory(ctx->device, &mai, nullptr, out_mem);
    if (vr != VK_SUCCESS) {
        std::vector<std::pair<VkDeviceMemory, bool>> evict;
        {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, evict);
            const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);
            for (size_t i = 0; i < ctx->recycled_whole_bos.size(); ) {
                if (ctx->recycled_whole_bos[i].retire_ticket <= done) {
                    evict.push_back({ctx->recycled_whole_bos[i].mem, ctx->recycled_whole_bos[i].mapped});
                    ctx->recycled_whole_bytes -= ctx->recycled_whole_bos[i].size;
                    ctx->recycled_whole_bos[i] = ctx->recycled_whole_bos.back();
                    ctx->recycled_whole_bos.pop_back();
                } else {
                    i++;
                }
            }
        }
        rdna4_mem_pool_flush_free_list(ctx, evict);
        vr = ctx->vk.allocateMemory(ctx->device, &mai, nullptr, out_mem);
    }
    if (vr != VK_SUCCESS || *out_mem == VK_NULL_HANDLE) return false;

    if (map) {
        void *p = nullptr;
        if (ctx->vk.mapMemory(ctx->device, *out_mem, 0, size, 0, &p) != VK_SUCCESS || !p) {
            ctx->vk.freeMemory(ctx->device, *out_mem, nullptr);
            *out_mem = VK_NULL_HANDLE;
            return false;
        }
        *out_map = p;
    }
    *out_off      = 0;
    *out_alloc_sz = size;
    *out_kind     = (size <= kRecycleMaxBOBytes) ? 2u : 0u;
    return true;
}

static void rdna4_mem_pool_free(rdna4_vk_ctx_t *ctx, VkDeviceMemory mem, uint64_t off,
                                uint64_t alloc_sz, uint32_t mt, bool bda, bool mapped,
                                void *map_ptr, uint32_t kind, uint32_t slab_id,
                                uint64_t retire_ticket) {
    if (!ctx || !ctx->info.vulkan_device_ready || mem == VK_NULL_HANDLE) return;
    const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);
    std::vector<std::pair<VkDeviceMemory, bool>> to_free;

    if (kind == 1u && slab_id != 0) {
        std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
        rdna4_mem_pool_drain_locked(ctx, to_free);
        if (retire_ticket <= done) {
            for (auto &slab : ctx->slabs) {
                if (slab.id == slab_id) {
                    rdna4_slab_return_block_locked(slab, off, alloc_sz);
                    break;
                }
            }
        } else {
            ctx->deferred_sub_frees.push_back({slab_id, off, alloc_sz, retire_ticket});
        }
    } else if (kind == 2u && alloc_sz <= kRecycleMaxBOBytes) {
        bool keep = false;
        {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, to_free);
            if (ctx->recycled_whole_bos.size() < kRecycleMaxEntries &&
                ctx->recycled_whole_bytes + alloc_sz <= kRecycleCapBytes) {
                ctx->recycled_whole_bos.push_back({mt, bda, mapped, mem, map_ptr, alloc_sz, retire_ticket});
                ctx->recycled_whole_bytes += alloc_sz;
                keep = true;
            } else if (retire_ticket > done) {
                ctx->deferred_whole_frees.push_back({mem, mapped, retire_ticket});
                keep = true;
            }
        }
        if (!keep) to_free.push_back({mem, mapped});
    } else if (kind == 3u) {
        /* Host-imported external memory: never vkUnmapMemory, defer free until fence clears */
        if (retire_ticket > done) {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, to_free);
            ctx->deferred_whole_frees.push_back({mem, false, retire_ticket});
        } else {
            to_free.push_back({mem, false});
        }
    } else {
        if (retire_ticket > done) {
            std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
            rdna4_mem_pool_drain_locked(ctx, to_free);
            ctx->deferred_whole_frees.push_back({mem, mapped, retire_ticket});
        } else {
            to_free.push_back({mem, mapped});
        }
    }
    rdna4_mem_pool_flush_free_list(ctx, to_free);
}

static void rdna4_mem_pool_destroy_all(rdna4_vk_ctx_t *ctx) {
    if (!ctx) return;
    std::vector<std::pair<VkDeviceMemory, bool>> to_free;
    {
        std::lock_guard<std::mutex> lk(ctx->mem_pool_mu);
        ctx->deferred_sub_frees.clear();
        for (const auto &df : ctx->deferred_whole_frees) to_free.push_back({df.mem, df.unmap});
        ctx->deferred_whole_frees.clear();
        for (const auto &rb : ctx->recycled_whole_bos) to_free.push_back({rb.mem, rb.mapped});
        ctx->recycled_whole_bos.clear();
        ctx->recycled_whole_bytes = 0;
        for (const auto &slab : ctx->slabs) to_free.push_back({slab.mem, slab.mapped});
        ctx->slabs.clear();
    }
    rdna4_mem_pool_flush_free_list(ctx, to_free);
}

/* P4 IOSurface shared VkDeviceMemory import cache (fence-gated eviction) */
static VkDeviceMemory rdna4_ios_imp_acquire(rdna4_vk_ctx_t *ctx, IOSurfaceRef surf,
                                            void *base, uint64_t ialloc, uint32_t hmt) {
    if (!ctx || !surf || !base || ialloc == 0) return VK_NULL_HANDLE;
    const uint32_t sid = IOSurfaceGetID(surf);
    const uint64_t now = rdna4_now_ns();
    const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);

    std::vector<std::pair<VkDeviceMemory, IOSurfaceRef>> to_free;
    {
        std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
        for (auto &e : ctx->ios_imp_entries) {
            if (e.sid == sid && e.base == base && e.ialloc == ialloc) {
                if (e.refs == 0) e.proven = true;
                e.refs++;
                return e.mem;
            }
        }
        /* Trim expired unused imports */
        uint64_t unused_bytes = 0;
        for (size_t i = 0; i < ctx->ios_imp_entries.size(); ) {
            auto &e = ctx->ios_imp_entries[i];
            const uint64_t ttl = e.proven ? kIosImpIdleNs : kIosImpLowIdleNs;
            if (e.refs == 0 && e.rel_ticket <= done &&
                (now - e.rel_ns >= ttl || unused_bytes + e.ialloc > kIosImpCapBytes)) {
                to_free.push_back({e.mem, e.owner});
                ctx->ios_imp_entries[i] = ctx->ios_imp_entries.back();
                ctx->ios_imp_entries.pop_back();
            } else {
                if (e.refs == 0) unused_bytes += e.ialloc;
                i++;
            }
        }
    }
    for (const auto &p : to_free) {
        if (ctx->info.vulkan_device_ready && p.first != VK_NULL_HANDLE) {
            ctx->vk.freeMemory(ctx->device, p.first, nullptr);
        }
        if (p.second) CFRelease(p.second);
    }

    VkImportMemoryHostPointerInfoEXT imp = {};
    imp.sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType   = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = base;
    VkMemoryAllocateInfo mai = {};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &imp;
    mai.allocationSize  = ialloc;
    mai.memoryTypeIndex = hmt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &mem) != VK_SUCCESS || mem == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }

    {
        std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
        ctx->ios_imp_entries.push_back({
            sid, base, ialloc, mem, (IOSurfaceRef)CFRetain(surf), 1u, false, 0u, 0u
        });
    }
    return mem;
}

static void rdna4_ios_imp_release(rdna4_vk_ctx_t *ctx, VkDeviceMemory mem, uint64_t retire_ticket) {
    if (!ctx || mem == VK_NULL_HANDLE) return;
    const uint64_t now  = rdna4_now_ns();
    const uint64_t done = ctx->completed_ticket.load(std::memory_order_acquire);
    std::vector<std::pair<VkDeviceMemory, IOSurfaceRef>> to_free;
    {
        std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
        uint64_t unused_bytes = 0;
        for (size_t i = 0; i < ctx->ios_imp_entries.size(); ) {
            auto &e = ctx->ios_imp_entries[i];
            if (e.mem == mem && e.refs > 0) {
                e.refs--;
                if (e.refs == 0) {
                    e.rel_ns     = now;
                    e.rel_ticket = retire_ticket;
                }
            }
            const uint64_t ttl = e.proven ? kIosImpIdleNs : kIosImpLowIdleNs;
            if (e.refs == 0 && e.rel_ticket <= done &&
                (now - e.rel_ns >= ttl || unused_bytes + e.ialloc > kIosImpCapBytes)) {
                to_free.push_back({e.mem, e.owner});
                ctx->ios_imp_entries[i] = ctx->ios_imp_entries.back();
                ctx->ios_imp_entries.pop_back();
            } else {
                if (e.refs == 0) unused_bytes += e.ialloc;
                i++;
            }
        }
    }
    for (const auto &p : to_free) {
        if (ctx->info.vulkan_device_ready && p.first != VK_NULL_HANDLE) {
            ctx->vk.freeMemory(ctx->device, p.first, nullptr);
        }
        if (p.second) CFRelease(p.second);
    }
}

static void rdna4_ios_imp_destroy_all(rdna4_vk_ctx_t *ctx) {
    if (!ctx) return;
    std::vector<std::pair<VkDeviceMemory, IOSurfaceRef>> to_free;
    {
        std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
        for (const auto &e : ctx->ios_imp_entries) {
            to_free.push_back({e.mem, e.owner});
        }
        ctx->ios_imp_entries.clear();
        ctx->ios_shadow_stats.clear();
    }
    for (const auto &p : to_free) {
        if (ctx->info.vulkan_device_ready && p.first != VK_NULL_HANDLE) {
            ctx->vk.freeMemory(ctx->device, p.first, nullptr);
        }
        if (p.second) CFRelease(p.second);
    }
}

static bool rdna4_ios_shadow_is_opted_out(rdna4_vk_ctx_t *ctx, uint32_t sid, uint64_t alloc) {
    const uint64_t now = rdna4_now_ns();
    std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
    for (const auto &s : ctx->ios_shadow_stats) {
        if (s.sid == sid && s.alloc == alloc) {
            return s.opt_out_until_ns > now;
        }
    }
    return false;
}

static void rdna4_ios_shadow_note_touch(rdna4_vk_ctx_t *ctx, uint32_t sid, uint64_t alloc, bool uploaded) {
    const uint64_t now = rdna4_now_ns();
    std::lock_guard<std::mutex> lk(ctx->ios_imp_mu);
    rdna4_vk_ctx_t::IosShadowStat *st = nullptr;
    for (auto &s : ctx->ios_shadow_stats) {
        if (s.sid == sid && s.alloc == alloc) { st = &s; break; }
    }
    if (!st) {
        if (ctx->ios_shadow_stats.size() >= 64u) ctx->ios_shadow_stats.erase(ctx->ios_shadow_stats.begin());
        ctx->ios_shadow_stats.push_back({sid, alloc, now, 0u, 0u, 0u});
        st = &ctx->ios_shadow_stats.back();
    }
    if (now - st->win_ns > 10000000000ULL) {
        st->win_ns  = now;
        st->touches = 0;
        st->uploads = 0;
    }
    st->touches++;
    if (uploaded) st->uploads++;
    /* 3+ CPU-written seed refreshes in 10s -> opt out of VRAM shadow for 30s */
    if (st->uploads >= 3u && st->uploads * 2u > st->touches) {
        st->opt_out_until_ns = now + 30000000000ULL;
        st->touches = 0;
        st->uploads = 0;
        st->win_ns  = now;
    }
}

/* =========================================================================
 * Buffers (Private = 100% VRAM; Managed >= 1 MiB = VRAM Twin; Shared = Slab/GTT)
 * ========================================================================= */
extern "C" rdna4_vk_buffer_t *rdna4_vk_buffer_create(rdna4_vk_ctx_t *ctx, size_t size,
                                                     uint32_t storage_mode,
                                                     const void *initial_data) {
    if (!ctx || size == 0) return nullptr;
    auto *buf = new rdna4_vk_buffer_t();
    memset(buf, 0, sizeof(*buf));
    buf->id           = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    buf->size         = size;
    buf->storage_mode = storage_mode;
    buf->is_device_local = (storage_mode == RDNA4_STORAGE_PRIVATE);

    if (ctx->info.vulkan_device_ready) {
        const bool want_managed_twin =
            (storage_mode == RDNA4_STORAGE_MANAGED &&
             size >= kManagedTwinMinBytes &&
             ctx->managed_twin_policy != 0 &&
             (ctx->managed_twin_policy == 2 || ctx->managed_twin_active.load(std::memory_order_acquire)));

        VkBufferCreateInfo bci = {};
        bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size        = size;
        bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                          (ctx->has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (ctx->vk.createBuffer(ctx->device, &bci, nullptr, &buf->vk_buffer) == VK_SUCCESS) {
            VkMemoryRequirements req = {};
            ctx->vk.getBufferMemoryRequirements(ctx->device, buf->vk_buffer, &req);

            /* Build ordered candidate memory types so BAR0 (256 MiB visible VRAM) is never
             * exhausted by Private/Twin VRAM allocations or large (>2 MiB) Shared buffers. */
            const bool alloc_vram_only = (storage_mode == RDNA4_STORAGE_PRIVATE || want_managed_twin);
            uint32_t cand_mts[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
            if (alloc_vram_only) {
                cand_mts[0] = find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                cand_mts[1] = find_memory_type(ctx->mem_props, req.memoryTypeBits,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            } else {
                const VkMemoryPropertyFlags host_req =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                if (size > (2ULL << 20)) {
                    cand_mts[0] = find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                                      host_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    cand_mts[1] = find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                                      host_req, 0,
                                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    cand_mts[2] = find_memory_type(ctx->mem_props, req.memoryTypeBits, host_req, 0);
                } else {
                    cand_mts[0] = find_memory_type(ctx->mem_props, req.memoryTypeBits,
                                                   host_req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    cand_mts[1] = find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                                      host_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    cand_mts[2] = find_memory_type(ctx->mem_props, req.memoryTypeBits, host_req, 0);
                }
            }

            uint32_t chosen_mt = UINT32_MAX;
            const bool map_primary = !alloc_vram_only;
            for (int c = 0; c < 3 && buf->vk_memory == VK_NULL_HANDLE; c++) {
                uint32_t mt = cand_mts[c];
                if (mt == UINT32_MAX) continue;
                bool dup = false;
                for (int p = 0; p < c; p++) if (cand_mts[p] == mt) { dup = true; break; }
                if (dup) continue;

                if (rdna4_mem_pool_alloc(ctx, mt, req.size, req.alignment, ctx->has_bda, map_primary,
                                         &buf->vk_memory, &buf->mem_offset, &buf->mem_alloc_size,
                                         &buf->mapped_ptr, &buf->mem_pool_kind, &buf->mem_slab_id)) {
                    chosen_mt = mt;
                    buf->mem_type_index = mt;
                    break;
                }
            }

            if (buf->vk_memory != VK_NULL_HANDLE) {
                ctx->vk.bindBufferMemory(ctx->device, buf->vk_buffer, buf->vk_memory, buf->mem_offset);
                buf->is_device_local = (ctx->mem_props.memoryTypes[chosen_mt].propertyFlags &
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
                if (ctx->has_bda && ctx->vk.getBufferDeviceAddress) {
                    VkBufferDeviceAddressInfo bdai = {};
                    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                    bdai.buffer = buf->vk_buffer;
                    buf->device_address = ctx->vk.getBufferDeviceAddress(ctx->device, &bdai);
                }

                if (want_managed_twin) {
                    /* Allocate HOST_CACHED GTT staging twin for CPU .contents & dirty-range DMA */
                    VkBufferCreateInfo sbci = {};
                    sbci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                    sbci.size        = size;
                    sbci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    sbci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    if (ctx->vk.createBuffer(ctx->device, &sbci, nullptr, &buf->vk_staging_buffer) == VK_SUCCESS) {
                        VkMemoryRequirements sreq = {};
                        ctx->vk.getBufferMemoryRequirements(ctx->device, buf->vk_staging_buffer, &sreq);
                        const VkMemoryPropertyFlags host_req =
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                        uint32_t smts[2] = {
                            find_memory_type_ex(ctx->mem_props, sreq.memoryTypeBits,
                                                host_req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                            find_memory_type(ctx->mem_props, sreq.memoryTypeBits, host_req, 0)
                        };
                        for (int sc = 0; sc < 2 && buf->vk_staging_memory == VK_NULL_HANDLE; sc++) {
                            if (smts[sc] == UINT32_MAX) continue;
                            if (sc == 1 && smts[1] == smts[0]) continue;
                            if (rdna4_mem_pool_alloc(ctx, smts[sc], sreq.size, sreq.alignment, false, true,
                                                     &buf->vk_staging_memory, &buf->staging_mem_offset,
                                                     &buf->staging_alloc_size, &buf->mapped_ptr,
                                                     &buf->staging_pool_kind, &buf->staging_slab_id)) {
                                buf->staging_mt = smts[sc];
                                break;
                            }
                        }
                        if (buf->vk_staging_memory != VK_NULL_HANDLE && buf->mapped_ptr) {
                            ctx->vk.bindBufferMemory(ctx->device, buf->vk_staging_buffer,
                                                     buf->vk_staging_memory, buf->staging_mem_offset);
                            buf->has_vram_twin = true;
                            if (initial_data) {
                                memcpy(buf->mapped_ptr, initial_data, size);
                                rdna4_vk_buffer_mark_dirty(buf, 0, size);
                            } else {
                                memset(buf->mapped_ptr, 0, size);
                            }
                        } else {
                            ctx->vk.destroyBuffer(ctx->device, buf->vk_staging_buffer, nullptr);
                            buf->vk_staging_buffer = VK_NULL_HANDLE;
                        }
                    }
                    if (!buf->has_vram_twin) {
                        /* Twin staging failed: release VRAM buffer and fall back cleanly */
                        rdna4_vk_buffer_destroy(ctx, buf);
                        int prev_pol = ctx->managed_twin_policy;
                        ctx->managed_twin_policy = 0;
                        rdna4_vk_buffer_t *fb = rdna4_vk_buffer_create(ctx, size, storage_mode, initial_data);
                        ctx->managed_twin_policy = prev_pol;
                        return fb;
                    }
                } else if (buf->mapped_ptr && initial_data) {
                    memcpy(buf->mapped_ptr, initial_data, size);
                }
            } else {
                ctx->vk.destroyBuffer(ctx->device, buf->vk_buffer, nullptr);
                buf->vk_buffer = VK_NULL_HANDLE;
                delete buf;
                return nullptr;
            }
        } else {
            delete buf;
            return nullptr;
        }
    }

    /* Offline / Shared fallback CPU backing (NEVER allocated for Private VRAM when live!) */
    if (!buf->mapped_ptr && storage_mode != RDNA4_STORAGE_PRIVATE) {
        size_t alloc_sz = align_up(size, 64);
        buf->fallback_mem = aligned_alloc(64, alloc_sz);
        if (buf->fallback_mem) {
            if (initial_data) memcpy(buf->fallback_mem, initial_data, size);
            else memset(buf->fallback_mem, 0, size);
            buf->mapped_ptr = buf->fallback_mem;
        }
    }

    return buf;
}

/* Zero-copy newBufferWithBytesNoCopy via VK_EXT_external_memory_host (when available & aligned) */
extern "C" rdna4_vk_buffer_t *rdna4_vk_buffer_create_nocopy(rdna4_vk_ctx_t *ctx, void *host_ptr,
                                                            size_t size, uint32_t storage_mode) {
    if (!ctx || size == 0) return nullptr;
    const uint64_t align = ctx->min_host_import_align ? ctx->min_host_import_align : 4096ULL;
    if (ctx->info.vulkan_device_ready && ctx->has_external_memory_host &&
        ctx->vk.getMemoryHostPointerPropertiesEXT && host_ptr != nullptr &&
        storage_mode != RDNA4_STORAGE_PRIVATE &&
        (reinterpret_cast<uintptr_t>(host_ptr) & (align - 1u)) == 0 &&
        (size & (align - 1u)) == 0 && size <= kIosHostImportMaxBO) {
        VkMemoryHostPointerPropertiesEXT hp = {};
        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (ctx->vk.getMemoryHostPointerPropertiesEXT(
                ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &hp) == VK_SUCCESS &&
            hp.memoryTypeBits != 0) {
            uint32_t hmt = find_memory_type(ctx->mem_props, hp.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                            0);
            if (hmt != UINT32_MAX) {
                VkExternalMemoryBufferCreateInfo embci = {};
                embci.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
                embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                VkBufferCreateInfo bci = {};
                bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bci.pNext       = &embci;
                bci.size        = size;
                bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                  (ctx->has_bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
                bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                VkBuffer vk_buf = VK_NULL_HANDLE;
                if (ctx->vk.createBuffer(ctx->device, &bci, nullptr, &vk_buf) == VK_SUCCESS) {
                    VkMemoryRequirements req = {};
                    ctx->vk.getBufferMemoryRequirements(ctx->device, vk_buf, &req);
                    if ((req.memoryTypeBits & (1u << hmt)) && req.size <= size) {
                        VkMemoryAllocateFlagsInfo mafi = {};
                        mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                        mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                        VkImportMemoryHostPointerInfoEXT imp = {};
                        imp.sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
                        imp.pNext        = ctx->has_bda ? &mafi : nullptr;
                        imp.handleType   = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                        imp.pHostPointer = host_ptr;
                        VkMemoryAllocateInfo mai = {};
                        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                        mai.pNext           = &imp;
                        mai.allocationSize  = size;
                        mai.memoryTypeIndex = hmt;
                        VkDeviceMemory vk_mem = VK_NULL_HANDLE;
                        if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &vk_mem) == VK_SUCCESS &&
                            ctx->vk.bindBufferMemory(ctx->device, vk_buf, vk_mem, 0) == VK_SUCCESS) {
                            auto *buf = new rdna4_vk_buffer_t();
                            memset(buf, 0, sizeof(*buf));
                            buf->id               = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
                            buf->size             = size;
                            buf->storage_mode     = storage_mode;
                            buf->vk_buffer        = vk_buf;
                            buf->vk_memory        = vk_mem;
                            buf->mem_alloc_size   = size;
                            buf->mem_type_index   = hmt;
                            buf->mem_pool_kind    = 3u; /* host-import */
                            buf->mapped_ptr       = host_ptr;
                            buf->is_host_imported = true;
                            if (ctx->has_bda && ctx->vk.getBufferDeviceAddress) {
                                VkBufferDeviceAddressInfo bdai = {};
                                bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                                bdai.buffer = vk_buf;
                                buf->device_address = ctx->vk.getBufferDeviceAddress(ctx->device, &bdai);
                            }
                            return buf;
                        }
                        if (vk_mem != VK_NULL_HANDLE) ctx->vk.freeMemory(ctx->device, vk_mem, nullptr);
                    }
                    ctx->vk.destroyBuffer(ctx->device, vk_buf, nullptr);
                }
            }
        }
    }
    return rdna4_vk_buffer_create(ctx, size, storage_mode, host_ptr);
}

extern "C" void rdna4_vk_buffer_mark_dirty(rdna4_vk_buffer_t *buf, uint64_t offset, uint64_t length) {
    if (!buf || length == 0) return;
    if (offset >= buf->size) return;   /* clamp before end math: offset+length can wrap */
    if (length > buf->size - offset) length = buf->size - offset;
    uint64_t end = offset + length;
    if (end > buf->size) end = buf->size;
    if (!buf->needs_staging_sync) {
        buf->dirty_start = offset;
        buf->dirty_end   = end;
        buf->needs_staging_sync = true;
    } else {
        if (offset < buf->dirty_start) buf->dirty_start = offset;
        if (end > buf->dirty_end) buf->dirty_end = end;
    }
}

extern "C" void rdna4_vk_note_did_modify_range(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *buf,
                                               uint64_t offset, uint64_t length) {
    if (ctx && ctx->managed_twin_policy == 1 && buf && buf->storage_mode == RDNA4_STORAGE_MANAGED) {
        ctx->managed_twin_active.store(true, std::memory_order_release);
    }
    rdna4_vk_buffer_mark_dirty(buf, offset, length);
}

extern "C" void rdna4_vk_buffer_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_buffer_t *buf) {
    if (!buf) return;
    if (ctx && ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
    }
    if (ctx && ctx->info.vulkan_device_ready) {
        const uint64_t retire = buf->last_submit_ticket;
        if (buf->vk_staging_buffer != VK_NULL_HANDLE) {
            ctx->vk.destroyBuffer(ctx->device, buf->vk_staging_buffer, nullptr);
        }
        if (buf->vk_staging_memory != VK_NULL_HANDLE) {
            rdna4_mem_pool_free(ctx, buf->vk_staging_memory, buf->staging_mem_offset,
                                buf->staging_alloc_size, buf->staging_mt, false, true,
                                buf->mapped_ptr, buf->staging_pool_kind, buf->staging_slab_id, retire);
        }
        if (buf->vk_buffer != VK_NULL_HANDLE) {
            ctx->vk.destroyBuffer(ctx->device, buf->vk_buffer, nullptr);
        }
        if (buf->vk_memory != VK_NULL_HANDLE) {
            const bool mapped = (!buf->has_vram_twin && !buf->is_host_imported &&
                                 buf->mapped_ptr != nullptr && buf->fallback_mem == nullptr);
            rdna4_mem_pool_free(ctx, buf->vk_memory, buf->mem_offset, buf->mem_alloc_size,
                                buf->mem_type_index, ctx->has_bda, mapped, buf->mapped_ptr,
                                buf->mem_pool_kind, buf->mem_slab_id, retire);
        }
    }
    free(buf->fallback_mem);
    delete buf;
}

/* =========================================================================
 * Textures & Views (1D/2D/3D/Cube/Arrays/2DMS/Buffer + BC1-BC7 + Swizzle)
 * ========================================================================= */
static void mtl_tex_type_to_vk(uint32_t mtl_type, VkImageType *img_type,
                               VkImageViewType *view_type, VkImageCreateFlags *flags) {
    *flags = 0;
    switch (mtl_type) {
    case 0: /* 1D */
        *img_type = VK_IMAGE_TYPE_1D; *view_type = VK_IMAGE_VIEW_TYPE_1D; break;
    case 1: /* 1DArray */
        *img_type = VK_IMAGE_TYPE_1D; *view_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY; break;
    case 2: /* 2D */
    case 4: /* 2DMultisample */
        *img_type = VK_IMAGE_TYPE_2D; *view_type = VK_IMAGE_VIEW_TYPE_2D; break;
    case 3: /* 2DArray */
    case 8: /* 2DMultisampleArray */
        *img_type = VK_IMAGE_TYPE_2D; *view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; break;
    case 5: /* Cube */
        *img_type = VK_IMAGE_TYPE_2D; *view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        *flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT; break;
    case 6: /* CubeArray */
        *img_type = VK_IMAGE_TYPE_2D; *view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        *flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT; break;
    case 7: /* 3D */
        *img_type = VK_IMAGE_TYPE_3D; *view_type = VK_IMAGE_VIEW_TYPE_3D;
        *flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; break;
    case 9: /* TextureBuffer */
    default:
        *img_type = VK_IMAGE_TYPE_1D; *view_type = VK_IMAGE_VIEW_TYPE_1D; break;
    }
}

static VkImageAspectFlags format_aspect_flags(uint32_t mtl_fmt) {
    VkImageAspectFlags a = 0;
    if (rdna4_mtl_pixel_format_is_depth(mtl_fmt)) a |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (rdna4_mtl_pixel_format_is_stencil(mtl_fmt)) a |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (a == 0) a = VK_IMAGE_ASPECT_COLOR_BIT;
    return a;
}

extern "C" rdna4_vk_texture_t *rdna4_vk_texture_create(rdna4_vk_ctx_t *ctx,
                                                       const rdna4_vk_texture_desc_t *desc) {
    if (!ctx || !desc) return nullptr;
    auto *tex = new rdna4_vk_texture_t();
    memset(tex, 0, sizeof(*tex));
    tex->id              = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    tex->desc            = *desc;
    tex->vk_format       = rdna4_mtl_pixel_format_to_vk(desc->mtl_pixel_format);
    tex->vk_aspect       = format_aspect_flags(desc->mtl_pixel_format);
    tex->vk_samples      = sample_count_to_vk(desc->sample_count);
    tex->current_layout  = VK_IMAGE_LAYOUT_UNDEFINED;
    tex->owns_image      = true;
    tex->is_device_local = (desc->storage_mode == RDNA4_STORAGE_PRIVATE ||
                            desc->storage_mode == RDNA4_STORAGE_MEMORYLESS ||
                            desc->sample_count > 1);

    VkImageCreateFlags img_flags = 0;
    mtl_tex_type_to_vk(desc->mtl_texture_type, &tex->vk_image_type, &tex->vk_view_type, &img_flags);
    /* Avoid VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT on pure MSAA render targets unless
     * MTLTextureUsagePixelFormatView (0x10) or unknown usage (0) is requested. */
    if (desc->sample_count <= 1 || desc->usage == 0 || (desc->usage & 0x10u)) {
        img_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    }

    uint32_t layers = desc->array_length ? desc->array_length : 1;
    if (desc->mtl_texture_type == 5) layers = 6;
    else if (desc->mtl_texture_type == 6) layers *= 6;

    if (ctx->info.vulkan_device_ready && tex->vk_format != VK_FORMAT_UNDEFINED) {
        const bool is_ds = (tex->vk_aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
        const bool pure_msaa_rt = (desc->sample_count > 1 && desc->usage != 0 && (desc->usage & 0x01u /* ShaderRead */) == 0);
        /* Always keep TRANSFER_SRC_BIT & TRANSFER_DST_BIT (Metal allows blit copies
         * from any texture regardless of MTLTextureUsage); omit SAMPLED_BIT on pure
         * MSAA render targets so RADV keeps RADEON_SURF_NO_TEXTURE clean. */
        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!pure_msaa_rt) {
            usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        }
        if (!rdna4_mtl_pixel_format_is_bc(desc->mtl_pixel_format)) {
            if (is_ds) {
                usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            } else {
                usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
                if (desc->sample_count <= 1 && (desc->usage & 0x02u /* ShaderWrite */)) {
                    /* Strip ShaderWrite on sRGB / formats lacking STORAGE_IMAGE support on RADV
                     * (AppleMetalOpenGLRenderer & OBS pass ShaderRead|ShaderWrite|RenderTarget on sRGB!). */
                    bool storage_ok = true;
                    if (ctx->vk.getPhysicalDeviceFormatProperties) {
                        VkFormatProperties fp = {};
                        ctx->vk.getPhysicalDeviceFormatProperties(ctx->phys_dev, tex->vk_format, &fp);
                        storage_ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
                    }
                    if (storage_ok) {
                        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
                    } else {
                        tex->desc.usage &= ~0x02u;
                    }
                }
            }
        }

        /* Zero-copy IOSurface import via VK_EXT_external_memory_host + P4 impcache
         * + >= 4 MiB VRAM shadow (gracefully skipped when extension unavailable on v1.0.6). */
        if (desc->iosurface_ref != nullptr && !is_ds && desc->sample_count <= 1 &&
            ctx->has_external_memory_host && ctx->vk.getMemoryHostPointerPropertiesEXT) {
            IOSurfaceRef surf = static_cast<IOSurfaceRef>(desc->iosurface_ref);
            void *ios_base = IOSurfaceGetBaseAddress(surf);
            size_t ios_alloc = IOSurfaceGetAllocSize(surf);
            size_t ios_bpr   = IOSurfaceGetBytesPerRow(surf);
            const uint64_t halign = ctx->min_host_import_align ? ctx->min_host_import_align : 4096ULL;
            const uint64_t ialloc = align_up(ios_alloc, static_cast<size_t>(halign));
            if (ios_base != nullptr && ialloc > 0 && ialloc <= kIosHostImportMaxBO &&
                (reinterpret_cast<uintptr_t>(ios_base) & (halign - 1u)) == 0) {
                VkMemoryHostPointerPropertiesEXT hp = {};
                hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                if (ctx->vk.getMemoryHostPointerPropertiesEXT(
                        ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ios_base, &hp) == VK_SUCCESS &&
                    hp.memoryTypeBits != 0) {
                    uint32_t hmt = find_memory_type(ctx->mem_props, hp.memoryTypeBits,
                                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                                    0);
                    if (hmt != UINT32_MAX) {
                        VkDeviceMemory imem = rdna4_ios_imp_acquire(ctx, surf, ios_base, ialloc, hmt);
                        if (imem != VK_NULL_HANDLE) {
                            tex->ios_import_mem    = imem;
                            tex->ios_import_size   = ialloc;
                            tex->ios_shared_import = true;
                            tex->ios_bpr           = static_cast<uint32_t>(ios_bpr);
                            tex->ios_last_seed     = IOSurfaceGetSeed(surf);

                            /* Try Path (a): direct VK_IMAGE_TILING_LINEAR bound to IOSurface or VRAM shadow */
                            bool linear_ok = false;
                            if (ctx->vk.getPhysicalDeviceFormatProperties && ctx->vk.getImageSubresourceLayout &&
                                desc->mtl_texture_type == 2u /* 2D */ &&
                                (desc->mipmap_level_count <= 1u) && layers == 1u) {
                                VkFormatProperties lfp = {};
                                ctx->vk.getPhysicalDeviceFormatProperties(ctx->phys_dev, tex->vk_format, &lfp);
                                VkFormatFeatureFlags lneed = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                             VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                                             VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
                                                             ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                                                                  ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT : 0u) |
                                                             ((usage & VK_IMAGE_USAGE_STORAGE_BIT)
                                                                  ? VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT : 0u);
                                if ((lfp.linearTilingFeatures & lneed) == lneed) {
                                    VkExternalMemoryImageCreateInfo emi = {};
                                    emi.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
                                    emi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                                    VkImageCreateInfo lci = {};
                                    lci.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                                    lci.pNext         = &emi;
                                    lci.flags         = img_flags;
                                    lci.imageType     = VK_IMAGE_TYPE_2D;
                                    lci.format        = tex->vk_format;
                                    lci.extent        = {desc->width ? desc->width : 1,
                                                         desc->height ? desc->height : 1, 1};
                                    lci.mipLevels     = 1;
                                    lci.arrayLayers   = 1;
                                    lci.samples       = VK_SAMPLE_COUNT_1_BIT;
                                    lci.tiling        = VK_IMAGE_TILING_LINEAR;
                                    lci.usage         = usage;
                                    lci.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
                                    lci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                                    VkImage li = VK_NULL_HANDLE;
                                    if (ctx->vk.createImage(ctx->device, &lci, nullptr, &li) == VK_SUCCESS) {
                                        VkImageSubresource sr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                                        VkSubresourceLayout sl = {};
                                        ctx->vk.getImageSubresourceLayout(ctx->device, li, &sr, &sl);
                                        VkMemoryRequirements lmr = {};
                                        ctx->vk.getImageMemoryRequirements(ctx->device, li, &lmr);
                                        const bool pitch_ok = (sl.rowPitch == ios_bpr && sl.offset == 0 && lmr.size <= ialloc);
                                        const bool want_shadow =
                                            pitch_ok && (ialloc >= kIosShadowMinBytes) &&
                                            !rdna4_ios_shadow_is_opted_out(ctx, desc->iosurface_id, ialloc);
                                        if (pitch_ok && !want_shadow &&
                                            (lmr.memoryTypeBits & (1u << hmt)) &&
                                            (lmr.alignment == 0 || (reinterpret_cast<uintptr_t>(ios_base) % lmr.alignment) == 0) &&
                                            ctx->vk.bindImageMemory(ctx->device, li, imem, 0) == VK_SUCCESS) {
                                            tex->vk_image             = li;
                                            tex->ios_zero_copy_linear = true;
                                            tex->is_device_local      = false;
                                            linear_ok                 = true;
                                        } else {
                                            ctx->vk.destroyImage(ctx->device, li, nullptr);
                                        }
                                    }
                                }
                            }

                            /* Create imported VkBuffer over IOSurface pages for Path (b) / >= 4 MiB VRAM shadow */
                            if (!linear_ok) {
                                VkExternalMemoryBufferCreateInfo embci = {};
                                embci.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
                                embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                                VkBufferCreateInfo hbci = {};
                                hbci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                                hbci.pNext       = &embci;
                                hbci.size        = ialloc;
                                hbci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                                hbci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                                VkBuffer ibuf = VK_NULL_HANDLE;
                                if (ctx->vk.createBuffer(ctx->device, &hbci, nullptr, &ibuf) == VK_SUCCESS &&
                                    ctx->vk.bindBufferMemory(ctx->device, ibuf, imem, 0) == VK_SUCCESS) {
                                    tex->ios_import_buf = ibuf;
                                    if (ialloc >= kIosShadowMinBytes &&
                                        !rdna4_ios_shadow_is_opted_out(ctx, desc->iosurface_id, ialloc)) {
                                        tex->ios_has_vram_shadow = true;
                                    }
                                } else {
                                    if (ibuf != VK_NULL_HANDLE) ctx->vk.destroyBuffer(ctx->device, ibuf, nullptr);
                                    rdna4_ios_imp_release(ctx, imem, 0);
                                    tex->ios_import_mem    = VK_NULL_HANDLE;
                                    tex->ios_shared_import = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (tex->ios_zero_copy_linear && tex->vk_image != VK_NULL_HANDLE) {
            VkImageViewCreateInfo ivci = {};
            ivci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image    = tex->vk_image;
            ivci.viewType = tex->vk_view_type;
            ivci.format   = tex->vk_format;
            ivci.components = {
                mtl_swizzle_to_vk(desc->swizzle[0], VK_COMPONENT_SWIZZLE_IDENTITY),
                mtl_swizzle_to_vk(desc->swizzle[1], VK_COMPONENT_SWIZZLE_IDENTITY),
                mtl_swizzle_to_vk(desc->swizzle[2], VK_COMPONENT_SWIZZLE_IDENTITY),
                mtl_swizzle_to_vk(desc->swizzle[3], VK_COMPONENT_SWIZZLE_IDENTITY)
            };
            ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx->vk.createImageView(ctx->device, &ivci, nullptr, &tex->vk_view);
            tex->vk_attachment_view = tex->vk_view;
            return tex;
        }

        VkImageCreateInfo ici = {};
        ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags         = img_flags;
        ici.imageType     = tex->vk_image_type;
        ici.format        = tex->vk_format;
        ici.extent        = {desc->width ? desc->width : 1,
                             desc->height ? desc->height : 1,
                             desc->depth ? desc->depth : 1};
        ici.mipLevels     = desc->mipmap_level_count ? desc->mipmap_level_count : 1;
        ici.arrayLayers   = layers;
        ici.samples       = tex->vk_samples;
        ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ici.usage         = usage;
        ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (ctx->vk.createImage(ctx->device, &ici, nullptr, &tex->vk_image) == VK_SUCCESS) {
            VkMemoryRequirements req = {};
            ctx->vk.getImageMemoryRequirements(ctx->device, tex->vk_image, &req);
            /* Always allocate optimal tiled images (especially 8x MSAA & Private RTs) in 16 GiB VRAM
             * with VkMemoryDedicatedAllocateInfo so RADV attaches full GFX12 DCC metadata
             * (dcc_write_compress_disable=false, 256B compressed blocks). */
            uint32_t tex_mts[2] = {
                find_memory_type_ex(ctx->mem_props, req.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
                find_memory_type(ctx->mem_props, req.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            };
            VkMemoryDedicatedAllocateInfo mdai = {};
            mdai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            mdai.image = tex->vk_image;
            for (int c = 0; c < 2 && tex->vk_memory == VK_NULL_HANDLE; c++) {
                uint32_t mt = tex_mts[c];
                if (mt == UINT32_MAX) continue;
                if (c == 1 && tex_mts[1] == tex_mts[0]) continue;
                VkMemoryAllocateInfo mai = {};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.pNext = &mdai;
                mai.allocationSize = req.size;
                mai.memoryTypeIndex = mt;
                if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &tex->vk_memory) == VK_SUCCESS) {
                    break;
                }
            }
            if (tex->vk_memory != VK_NULL_HANDLE) {
                ctx->vk.bindImageMemory(ctx->device, tex->vk_image, tex->vk_memory, 0);
                tex->is_device_local = true;

                VkImageViewCreateInfo ivci = {};
                ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                ivci.image = tex->vk_image;
                ivci.viewType = tex->vk_view_type;
                ivci.format = tex->vk_format;
                ivci.components = {
                    mtl_swizzle_to_vk(desc->swizzle[0], VK_COMPONENT_SWIZZLE_IDENTITY),
                    mtl_swizzle_to_vk(desc->swizzle[1], VK_COMPONENT_SWIZZLE_IDENTITY),
                    mtl_swizzle_to_vk(desc->swizzle[2], VK_COMPONENT_SWIZZLE_IDENTITY),
                    mtl_swizzle_to_vk(desc->swizzle[3], VK_COMPONENT_SWIZZLE_IDENTITY)
                };
                ivci.subresourceRange.aspectMask =
                    (tex->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : tex->vk_aspect;
                ivci.subresourceRange.baseMipLevel   = 0;
                ivci.subresourceRange.levelCount     = ici.mipLevels;
                ivci.subresourceRange.baseArrayLayer = 0;
                ivci.subresourceRange.layerCount     = layers;
                ctx->vk.createImageView(ctx->device, &ivci, nullptr, &tex->vk_view);

                /* Keep full DEPTH|STENCIL aspect view for framebuffers (VUID 02633) */
                if ((tex->vk_aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
                    (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
                    VkImageViewCreateInfo att_ivci = ivci;
                    att_ivci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
                    att_ivci.subresourceRange.aspectMask = tex->vk_aspect;
                    ctx->vk.createImageView(ctx->device, &att_ivci, nullptr, &tex->vk_attachment_view);
                } else {
                    tex->vk_attachment_view = tex->vk_view;
                }
            } else {
                ctx->vk.destroyImage(ctx->device, tex->vk_image, nullptr);
                tex->vk_image = VK_NULL_HANDLE;
                delete tex;
                return nullptr;
            }
        } else {
            delete tex;
            return nullptr;
        }
    }

    /*
     * STRICT VRAM DISCIPLINE:
     * NEVER allocate a host shadow copy for MTLStorageModePrivate or MSAA render targets!
     * Only Shared/Managed non-IOSurface textures in offline mode allocate a CPU shadow for replaceRegion/getBytes.
     */
    if (!ctx->info.vulkan_device_ready &&
        !tex->is_device_local &&
        desc->iosurface_ref == nullptr &&
        desc->width > 0 && desc->height > 0) {
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(desc->mtl_pixel_format);
        size_t sz = 0;
        if (rdna4_mtl_pixel_format_is_bc(desc->mtl_pixel_format)) {
            size_t bx = (desc->width + 3u) / 4u;
            size_t by = (desc->height + 3u) / 4u;
            sz = bx * by * bpp * (desc->depth ? desc->depth : 1) * layers;
        } else {
            sz = static_cast<size_t>(desc->width) * desc->height * bpp *
                 (desc->depth ? desc->depth : 1) * layers;
        }
        if (sz > 0 && sz <= (64u * 1024u * 1024u)) {
            tex->host_shadow = static_cast<uint8_t *>(calloc(1, sz));
            tex->host_shadow_size = sz;
        }
    }

    return tex;
}

extern "C" rdna4_vk_texture_t *rdna4_vk_texture_create_view(rdna4_vk_ctx_t *ctx,
                                                            rdna4_vk_texture_t *parent,
                                                            uint32_t mtl_pixel_format,
                                                            uint32_t mtl_texture_type,
                                                            uint32_t base_mip, uint32_t mip_count,
                                                            uint32_t base_slice, uint32_t slice_count,
                                                            const uint8_t swizzle[4]) {
    if (!ctx || !parent) return nullptr;
    auto *view = new rdna4_vk_texture_t();
    memset(view, 0, sizeof(*view));
    view->id              = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    view->desc            = parent->desc;
    view->desc.mtl_pixel_format   = mtl_pixel_format;
    view->desc.mtl_texture_type   = mtl_texture_type;
    view->desc.mipmap_level_count = mip_count ? mip_count : 1;
    view->desc.array_length       = slice_count ? slice_count : 1;
    if (swizzle) memcpy(view->desc.swizzle, swizzle, 4);
    view->vk_format       = rdna4_mtl_pixel_format_to_vk(mtl_pixel_format);
    view->vk_aspect       = format_aspect_flags(mtl_pixel_format);
    view->vk_samples      = parent->vk_samples;
    view->vk_image        = parent->vk_image;
    view->base_mip        = base_mip;
    view->base_slice      = base_slice;
    view->is_view         = true;
    view->owns_image      = false;
    view->is_device_local = parent->is_device_local;
    view->parent          = parent;

    VkImageCreateFlags unused_flags = 0;
    mtl_tex_type_to_vk(mtl_texture_type, &view->vk_image_type, &view->vk_view_type, &unused_flags);

    if (ctx->info.vulkan_device_ready && parent->vk_image != VK_NULL_HANDLE &&
        view->vk_format != VK_FORMAT_UNDEFINED) {
        VkImageViewCreateInfo ivci = {};
        ivci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image    = parent->vk_image;
        ivci.viewType = view->vk_view_type;
        ivci.format   = view->vk_format;
        ivci.components = {
            mtl_swizzle_to_vk(view->desc.swizzle[0], VK_COMPONENT_SWIZZLE_IDENTITY),
            mtl_swizzle_to_vk(view->desc.swizzle[1], VK_COMPONENT_SWIZZLE_IDENTITY),
            mtl_swizzle_to_vk(view->desc.swizzle[2], VK_COMPONENT_SWIZZLE_IDENTITY),
            mtl_swizzle_to_vk(view->desc.swizzle[3], VK_COMPONENT_SWIZZLE_IDENTITY)
        };
        ivci.subresourceRange.aspectMask =
            (view->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : view->vk_aspect;
        ivci.subresourceRange.baseMipLevel   = base_mip;
        ivci.subresourceRange.levelCount     = view->desc.mipmap_level_count;
        ivci.subresourceRange.baseArrayLayer = base_slice;
        ivci.subresourceRange.layerCount     = view->desc.array_length;
        ctx->vk.createImageView(ctx->device, &ivci, nullptr, &view->vk_view);

        if ((view->vk_aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
            (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
            VkImageViewCreateInfo att_ivci = ivci;
            att_ivci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                   VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            att_ivci.subresourceRange.aspectMask = view->vk_aspect;
            ctx->vk.createImageView(ctx->device, &att_ivci, nullptr, &view->vk_attachment_view);
        } else {
            view->vk_attachment_view = view->vk_view;
        }
    }

    return view;
}

static void emit_image_layout_transition(rdna4_vk_ctx_t *ctx, VkCommandBuffer cmd,
                                         VkImage image, VkImageAspectFlags aspect,
                                         uint32_t base_mip, uint32_t mip_count,
                                         uint32_t base_layer, uint32_t layer_count,
                                         VkImageLayout old_layout, VkImageLayout new_layout) {
    if (old_layout == new_layout || image == VK_NULL_HANDLE) return;
    VkImageMemoryBarrier b = {};
    b.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout                       = old_layout;
    b.newLayout                       = new_layout;
    b.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    b.image                           = image;
    b.subresourceRange.aspectMask     = aspect;
    b.subresourceRange.baseMipLevel   = base_mip;
    b.subresourceRange.levelCount     = mip_count;
    b.subresourceRange.baseArrayLayer = base_layer;
    b.subresourceRange.layerCount     = layer_count;

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

    switch (old_layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        b.srcAccessMask = 0;
        src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        break;
    default:
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        break;
    }

    switch (new_layout) {
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        break;
    default:
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        break;
    }

    ctx->vk.cmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

static int vk_texture_stage_transfer(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex, bool is_upload,
                                     uint32_t mip, uint32_t slice,
                                     uint32_t x, uint32_t y, uint32_t z,
                                     uint32_t w, uint32_t h, uint32_t d,
                                     void *host_bytes, size_t bytes_per_row, size_t bytes_per_image) {
    if (!ctx || !ctx->info.vulkan_device_ready || !tex || tex->vk_image == VK_NULL_HANDLE) return -1;
    uint32_t depth_cnt = d ? d : 1u;
    uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
    const bool bc = rdna4_mtl_pixel_format_is_bc(tex->desc.mtl_pixel_format);
    size_t row_bytes = bc ? (((w + 3u) / 4u) * bpp) : (static_cast<size_t>(w) * bpp);
    size_t rows = bc ? ((h + 3u) / 4u) : h;
    size_t tight_img_bytes = row_bytes * rows;
    size_t total_bytes = tight_img_bytes * depth_cnt;
    if (total_bytes == 0) return 0;

    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci = {};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = total_bytes;
    bci.usage       = is_upload ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->vk.createBuffer(ctx->device, &bci, nullptr, &staging_buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req = {};
    ctx->vk.getBufferMemoryRequirements(ctx->device, staging_buf, &req);
    uint32_t mt = find_memory_type(ctx->mem_props, req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   0);
    if (mt == UINT32_MAX) {
        ctx->vk.destroyBuffer(ctx->device, staging_buf, nullptr);
        return -1;
    }
    VkMemoryAllocateInfo mai = {};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = req.size;
    mai.memoryTypeIndex = mt;
    if (ctx->vk.allocateMemory(ctx->device, &mai, nullptr, &staging_mem) != VK_SUCCESS) {
        ctx->vk.destroyBuffer(ctx->device, staging_buf, nullptr);
        return -1;
    }
    ctx->vk.bindBufferMemory(ctx->device, staging_buf, staging_mem, 0);

    void *mapped = nullptr;
    if (ctx->vk.mapMemory(ctx->device, staging_mem, 0, total_bytes, 0, &mapped) != VK_SUCCESS || !mapped) {
        ctx->vk.freeMemory(ctx->device, staging_mem, nullptr);
        ctx->vk.destroyBuffer(ctx->device, staging_buf, nullptr);
        return -1;
    }

    size_t host_pitch = bytes_per_row ? bytes_per_row : row_bytes;
    size_t host_img_pitch = bytes_per_image ? bytes_per_image : (host_pitch * rows);

    if (is_upload) {
        const uint8_t *src = static_cast<const uint8_t *>(host_bytes);
        uint8_t *dst = static_cast<uint8_t *>(mapped);
        for (uint32_t zi = 0; zi < depth_cnt; zi++) {
            for (size_t r = 0; r < rows; r++) {
                memcpy(dst + zi * tight_img_bytes + r * row_bytes,
                       src + zi * host_img_pitch + r * host_pitch,
                       row_bytes);
            }
        }
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    int rc = -1;
    {
        std::lock_guard<std::mutex> slk(ctx->submit_mu);
        VkCommandPoolCreateInfo cpci = {};
        cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = ctx->gfx_queue_family;
        if (ctx->vk.createCommandPool(ctx->device, &cpci, nullptr, &pool) == VK_SUCCESS) {
            VkCommandBufferAllocateInfo cbai = {};
            cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool        = pool;
            cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            if (ctx->vk.allocateCommandBuffers(ctx->device, &cbai, &cmd) == VK_SUCCESS) {
                VkFenceCreateInfo fci = {};
                fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                if (ctx->vk.createFence(ctx->device, &fci, nullptr, &fence) == VK_SUCCESS) {
                    VkCommandBufferBeginInfo bi = {};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    ctx->vk.beginCommandBuffer(cmd, &bi);

                    VkImageAspectFlags copy_aspect =
                        (tex->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : tex->vk_aspect;
                    uint32_t eff_mip   = tex->base_mip + mip;
                    uint32_t eff_layer = tex->base_slice + slice;
                    VkImageLayout target_layout = is_upload ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                                            : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    VkImageLayout prev_layout = tex->current_layout;

                    emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                                 eff_mip, 1, eff_layer, 1,
                                                 is_upload ? prev_layout : (prev_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : prev_layout),
                                                 target_layout);

                    VkBufferImageCopy region = {};
                    region.bufferOffset                    = 0;
                    region.bufferRowLength                 = 0; /* tightly packed in staging_buf */
                    region.bufferImageHeight               = 0;
                    region.imageSubresource.aspectMask     = copy_aspect;
                    region.imageSubresource.mipLevel       = eff_mip;
                    region.imageSubresource.baseArrayLayer = eff_layer;
                    region.imageSubresource.layerCount     = 1;
                    region.imageOffset                     = {static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z)};
                    region.imageExtent                     = {w, h, depth_cnt};

                    if (is_upload) {
                        ctx->vk.cmdCopyBufferToImage(cmd, staging_buf, tex->vk_image,
                                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                    } else {
                        ctx->vk.cmdCopyImageToBuffer(cmd, tex->vk_image,
                                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging_buf, 1, &region);
                        VkMemoryBarrier mb = {};
                        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                        ctx->vk.cmdPipelineBarrier(cmd,
                                                   VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   VK_PIPELINE_STAGE_HOST_BIT,
                                                   0, 1, &mb, 0, nullptr, 0, nullptr);
                    }

                    VkImageLayout post_layout = (prev_layout != VK_IMAGE_LAYOUT_UNDEFINED)
                                                    ? prev_layout
                                                    : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                                 eff_mip, 1, eff_layer, 1,
                                                 target_layout, post_layout);
                    tex->current_layout = post_layout;

                    ctx->vk.endCommandBuffer(cmd);
                    VkSubmitInfo si = {};
                    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1;
                    si.pCommandBuffers    = &cmd;
                    if (ctx->vk.queueSubmit(ctx->gfx_queue, 1, &si, fence) == VK_SUCCESS) {
                        VkResult wr = ctx->vk.waitForFences(ctx->device, 1, &fence, VK_TRUE,
                                                            rdna4_gpu_wait_timeout_ns());
                        if (wr == VK_SUCCESS) {
                            rc = 0;
                        } else {
                            ctx->gpu_hung.store(true, std::memory_order_release);
                            char msg[160];
                            snprintf(msg, sizeof(msg),
                                     "RDNA4 texture staging wait failed (VkResult %d)",
                                     static_cast<int>(wr));
                            set_ctx_error(ctx, msg);
                        }
                    }
                    ctx->vk.destroyFence(ctx->device, fence, nullptr);
                }
            }
            ctx->vk.destroyCommandPool(ctx->device, pool, nullptr);
        }
    }

    if (rc == 0 && !is_upload) {
        const uint8_t *src = static_cast<const uint8_t *>(mapped);
        uint8_t *dst = static_cast<uint8_t *>(host_bytes);
        for (uint32_t zi = 0; zi < depth_cnt; zi++) {
            for (size_t r = 0; r < rows; r++) {
                memcpy(dst + zi * host_img_pitch + r * host_pitch,
                       src + zi * tight_img_bytes + r * row_bytes,
                       row_bytes);
            }
        }
    }

    ctx->vk.unmapMemory(ctx->device, staging_mem);
    ctx->vk.freeMemory(ctx->device, staging_mem, nullptr);
    ctx->vk.destroyBuffer(ctx->device, staging_buf, nullptr);
    return rc;
}

extern "C" int rdna4_vk_texture_upload_region(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex,
                                              uint32_t mip, uint32_t slice,
                                              uint32_t x, uint32_t y, uint32_t z,
                                              uint32_t w, uint32_t h, uint32_t d,
                                              const void *src_bytes, size_t bytes_per_row,
                                              size_t bytes_per_image) {
    if (!tex || !src_bytes || w == 0 || h == 0) return -1;

    if (tex->desc.iosurface_ref) {
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(tex->desc.iosurface_ref);
        IOSurfaceLock(surf, 0, nullptr);
        uint8_t *dst = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(surf));
        size_t dst_pitch = IOSurfaceGetBytesPerRow(surf);
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        size_t row_bytes = static_cast<size_t>(w) * bpp;
        const uint8_t *src = static_cast<const uint8_t *>(src_bytes);
        for (uint32_t row = 0; row < h; row++) {
            memcpy(dst + (y + row) * dst_pitch + x * bpp, src + row * bytes_per_row, row_bytes);
        }
        IOSurfaceUnlock(surf, 0, nullptr);
        if (ctx && ctx->info.vulkan_device_ready && tex->vk_image != VK_NULL_HANDLE) {
            return vk_texture_stage_transfer(ctx, tex, true, mip, slice, x, y, z, w, h, d,
                                             const_cast<void *>(src_bytes), bytes_per_row, bytes_per_image);
        }
        return 0;
    }

    if (ctx && ctx->info.vulkan_device_ready && tex->vk_image != VK_NULL_HANDLE) {
        return vk_texture_stage_transfer(ctx, tex, true, mip, slice, x, y, z, w, h, d,
                                         const_cast<void *>(src_bytes), bytes_per_row, bytes_per_image);
    }

    if (tex->host_shadow) {
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        const bool bc = rdna4_mtl_pixel_format_is_bc(tex->desc.mtl_pixel_format);
        size_t rows = bc ? ((h + 3u) / 4u) : h;
        size_t dst_pitch = bc ? (((tex->desc.width + 3u) / 4u) * bpp) : (tex->desc.width * bpp);
        size_t copy_w = bc ? (((w + 3u) / 4u) * bpp) : (static_cast<size_t>(w) * bpp);
        size_t src_pitch = bytes_per_row ? bytes_per_row : copy_w;
        const uint8_t *src = static_cast<const uint8_t *>(src_bytes);
        for (size_t r = 0; r < rows; r++) {
            size_t dst_off = ((bc ? y / 4u : y) + r) * dst_pitch + (bc ? (x / 4u) * bpp : x * bpp);
            if (dst_off + copy_w <= tex->host_shadow_size) {
                memcpy(tex->host_shadow + dst_off, src + r * src_pitch, copy_w);
            }
        }
        return 0;
    }
    return 0;
}

extern "C" int rdna4_vk_texture_download_region(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex,
                                                uint32_t mip, uint32_t slice,
                                                uint32_t x, uint32_t y, uint32_t z,
                                                uint32_t w, uint32_t h, uint32_t d,
                                                void *dst_bytes, size_t bytes_per_row,
                                                size_t bytes_per_image) {
    if (!tex || !dst_bytes || w == 0 || h == 0) return -1;

    if (tex->desc.iosurface_ref) {
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(tex->desc.iosurface_ref);
        IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr);
        const uint8_t *src = static_cast<const uint8_t *>(IOSurfaceGetBaseAddress(surf));
        size_t src_pitch = IOSurfaceGetBytesPerRow(surf);
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        size_t row_bytes = static_cast<size_t>(w) * bpp;
        uint8_t *dst = static_cast<uint8_t *>(dst_bytes);
        for (uint32_t row = 0; row < h; row++) {
            memcpy(dst + row * bytes_per_row, src + (y + row) * src_pitch + x * bpp, row_bytes);
        }
        IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
        return 0;
    }

    if (ctx && ctx->info.vulkan_device_ready && tex->vk_image != VK_NULL_HANDLE) {
        return vk_texture_stage_transfer(ctx, tex, false, mip, slice, x, y, z, w, h, d,
                                         dst_bytes, bytes_per_row, bytes_per_image);
    }

    if (tex->host_shadow) {
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        const bool bc = rdna4_mtl_pixel_format_is_bc(tex->desc.mtl_pixel_format);
        size_t rows = bc ? ((h + 3u) / 4u) : h;
        size_t src_pitch = bc ? (((tex->desc.width + 3u) / 4u) * bpp) : (tex->desc.width * bpp);
        size_t copy_w = bc ? (((w + 3u) / 4u) * bpp) : (static_cast<size_t>(w) * bpp);
        size_t dst_pitch = bytes_per_row ? bytes_per_row : copy_w;
        uint8_t *dst = static_cast<uint8_t *>(dst_bytes);
        for (size_t r = 0; r < rows; r++) {
            size_t src_off = ((bc ? y / 4u : y) + r) * src_pitch + (bc ? (x / 4u) * bpp : x * bpp);
            if (src_off + copy_w <= tex->host_shadow_size) {
                memcpy(dst + r * dst_pitch, tex->host_shadow + src_off, copy_w);
            }
        }
        return 0;
    }
    return 0;
}

extern "C" void rdna4_vk_texture_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_texture_t *tex) {
    if (!tex) return;
    if (ctx && ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
    }
    if (ctx && ctx->info.vulkan_device_ready) {
        /* Evict any cached VkFramebuffers referencing this texture's image views */
        if (tex->vk_view != VK_NULL_HANDLE || tex->vk_attachment_view != VK_NULL_HANDLE) {
            std::lock_guard<std::mutex> lk(ctx->fb_cache_mu);
            for (size_t idx = 0; idx < ctx->fb_cache.size(); ) {
                bool match = false;
                const auto &e = ctx->fb_cache[idx];
                for (uint32_t v = 0; v < e.view_count; v++) {
                    if ((tex->vk_view != VK_NULL_HANDLE && e.views[v] == tex->vk_view) ||
                        (tex->vk_attachment_view != VK_NULL_HANDLE && e.views[v] == tex->vk_attachment_view)) {
                        match = true;
                        break;
                    }
                }
                if (match) {
                    if (e.fb != VK_NULL_HANDLE) {
                        ctx->vk.destroyFramebuffer(ctx->device, e.fb, nullptr);
                    }
                    ctx->fb_cache[idx] = ctx->fb_cache.back();
                    ctx->fb_cache.pop_back();
                } else {
                    idx++;
                }
            }
        }
        if (tex->vk_attachment_view != VK_NULL_HANDLE && tex->vk_attachment_view != tex->vk_view) {
            ctx->vk.destroyImageView(ctx->device, tex->vk_attachment_view, nullptr);
        }
        if (tex->vk_view != VK_NULL_HANDLE) ctx->vk.destroyImageView(ctx->device, tex->vk_view, nullptr);
        if (tex->owns_image) {
            if (tex->vk_image != VK_NULL_HANDLE) ctx->vk.destroyImage(ctx->device, tex->vk_image, nullptr);
            if (tex->vk_memory != VK_NULL_HANDLE) ctx->vk.freeMemory(ctx->device, tex->vk_memory, nullptr);
        }
        if (tex->ios_import_buf != VK_NULL_HANDLE) {
            ctx->vk.destroyBuffer(ctx->device, tex->ios_import_buf, nullptr);
        }
        if (tex->ios_import_mem != VK_NULL_HANDLE) {
            if (tex->ios_shared_import) {
                rdna4_ios_imp_release(ctx, tex->ios_import_mem, tex->last_submit_ticket);
            } else {
                ctx->vk.freeMemory(ctx->device, tex->ios_import_mem, nullptr);
            }
        }
    }
    free(tex->host_shadow);
    delete tex;
}

/* =========================================================================
 * Samplers (Up to 16x Anisotropic Filtering + Shadow Compare!)
 * ========================================================================= */
extern "C" rdna4_vk_sampler_t *rdna4_vk_sampler_create(rdna4_vk_ctx_t *ctx,
                                                       const rdna4_vk_sampler_desc_t *desc) {
    if (!ctx || !desc) return nullptr;
    auto *smp = new rdna4_vk_sampler_t();
    memset(smp, 0, sizeof(*smp));
    smp->id   = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    smp->desc = *desc;
    if (smp->desc.max_anisotropy < 1) smp->desc.max_anisotropy = 1;
    if (smp->desc.max_anisotropy > 16) smp->desc.max_anisotropy = 16;

    if (ctx->info.vulkan_device_ready) {
        VkSamplerCreateInfo sci = {};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = desc->mag_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sci.minFilter    = desc->min_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sci.mipmapMode   = (desc->mip_filter == 2) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = mtl_addr_to_vk(desc->s_address_mode);
        sci.addressModeV = mtl_addr_to_vk(desc->t_address_mode);
        sci.addressModeW = mtl_addr_to_vk(desc->r_address_mode);
        sci.anisotropyEnable = (smp->desc.max_anisotropy > 1 && ctx->info.has_anisotropy_16x) ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy    = static_cast<float>(smp->desc.max_anisotropy);
        sci.compareEnable    = desc->compare_enable ? VK_TRUE : VK_FALSE;
        sci.compareOp        = mtl_compare_to_vk(desc->compare_function);
        sci.minLod           = desc->lod_min_clamp;
        sci.maxLod           = (desc->mip_filter == 0) ? 0.0f : desc->lod_max_clamp;
        sci.unnormalizedCoordinates = desc->normalized_coords ? VK_FALSE : VK_TRUE;
        switch (desc->border_color) {
        case 1: sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK; break;
        case 2: sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE; break;
        default: sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK; break;
        }
        ctx->vk.createSampler(ctx->device, &sci, nullptr, &smp->vk_sampler);
    }
    return smp;
}

extern "C" void rdna4_vk_sampler_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_sampler_t *smp) {
    if (!smp) return;
    if (ctx && ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
    }
    if (ctx && ctx->info.vulkan_device_ready && smp->vk_sampler != VK_NULL_HANDLE) {
        ctx->vk.destroySampler(ctx->device, smp->vk_sampler, nullptr);
    }
    delete smp;
}

/* =========================================================================
 * Persistent Disk + RAM SHA-256 AIR->SPIR-V Shader Cache
 * ========================================================================= */
static std::string make_shader_cache_key(const uint8_t sha256[RDNA4_SHA256_BYTES],
                                         uint32_t stage, uint32_t flags,
                                         const char *entry_name) {
    static const char kHex[] = "0123456789abcdef";
    char key[128];
    for (size_t i = 0; i < RDNA4_SHA256_BYTES; i++) {
        key[i * 2]     = kHex[(sha256[i] >> 4) & 0xFu];
        key[i * 2 + 1] = kHex[sha256[i] & 0xFu];
    }
    uint64_t eh = fnv1a_mix(14695981039346656037ull, entry_name ? entry_name : "",
                            entry_name ? strlen(entry_name) : 0);
    snprintf(key + 64, sizeof(key) - 64, "_s%u_f%u_%08llx",
             stage, flags, static_cast<unsigned long long>(eh & 0xFFFFFFFFull));
    return std::string(key);
}

static bool save_shader_to_disk(const std::string &path, const rdna4_vk_shader_t *sh) {
    std::string tmp = make_unique_tmp_path(path);
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) return false;

    ShaderDiskHeader hdr = {};
    hdr.magic             = kShaderDiskMagic;
    hdr.version           = kShaderDiskVersion;
    hdr.stage             = sh->stage;
    hdr.flags             = sh->flags;
    hdr.local_size[0]     = sh->local_size[0];
    hdr.local_size[1]     = sh->local_size[1];
    hdr.local_size[2]     = sh->local_size[2];
    hdr.push_const_size   = sh->push_const_size;
    hdr.num_bindings      = sh->num_bindings;
    hdr.num_inputs        = sh->num_inputs;
    hdr.uses_tessellation = sh->uses_tessellation ? 1u : 0u;
    hdr.spirv_word_count  = static_cast<uint32_t>(sh->spirv_word_count);
    strlcpy(hdr.entry_name, sh->entry_name, sizeof(hdr.entry_name));

    bool ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && hdr.num_bindings > 0) {
        ok = (fwrite(sh->bindings, sizeof(struct rdna4_air_binding), hdr.num_bindings, fp) == hdr.num_bindings);
    }
    if (ok && hdr.num_inputs > 0) {
        ok = (fwrite(sh->inputs, sizeof(struct rdna4_air_vertex_input), hdr.num_inputs, fp) == hdr.num_inputs);
    }
    if (ok && hdr.spirv_word_count > 0 && sh->spirv_words) {
        ok = (fwrite(sh->spirv_words, sizeof(uint32_t), hdr.spirv_word_count, fp) == hdr.spirv_word_count);
    }
    fclose(fp);
    if (!ok) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

static rdna4_vk_shader_t *load_shader_from_disk(const std::string &path,
                                                const uint8_t sha256[RDNA4_SHA256_BYTES]) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return nullptr;

    ShaderDiskHeader hdr = {};
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
        hdr.magic != kShaderDiskMagic ||
        hdr.version != kShaderDiskVersion ||
        hdr.num_bindings > RDNA4_AIR_MAX_BINDINGS ||
        hdr.num_inputs > RDNA4_AIR_MAX_INPUTS ||
        hdr.spirv_word_count == 0 ||
        hdr.spirv_word_count > (16u * 1024u * 1024u)) {
        fclose(fp);
        return nullptr;
    }

    auto *sh = new rdna4_vk_shader_t();
    memset(sh, 0, sizeof(*sh));
    memcpy(sh->sha256, sha256, RDNA4_SHA256_BYTES);
    rdna4_sha256(sha256, RDNA4_SHA256_BYTES, nullptr, sh->sha256_hex);
    sh->stage             = hdr.stage;
    sh->flags             = hdr.flags;
    sh->local_size[0]     = hdr.local_size[0];
    sh->local_size[1]     = hdr.local_size[1];
    sh->local_size[2]     = hdr.local_size[2];
    sh->push_const_size   = hdr.push_const_size;
    sh->num_bindings      = hdr.num_bindings;
    sh->num_inputs        = hdr.num_inputs;
    sh->uses_tessellation = hdr.uses_tessellation != 0;
    sh->spirv_word_count  = hdr.spirv_word_count;
    strlcpy(sh->entry_name, hdr.entry_name, sizeof(sh->entry_name));

    bool ok = true;
    if (hdr.num_bindings > 0) {
        ok = (fread(sh->bindings, sizeof(struct rdna4_air_binding), hdr.num_bindings, fp) == hdr.num_bindings);
    }
    if (ok && hdr.num_inputs > 0) {
        ok = (fread(sh->inputs, sizeof(struct rdna4_air_vertex_input), hdr.num_inputs, fp) == hdr.num_inputs);
    }
    if (ok) {
        sh->spirv_words = static_cast<uint32_t *>(malloc(hdr.spirv_word_count * sizeof(uint32_t)));
        ok = (sh->spirv_words != nullptr) &&
             (fread(sh->spirv_words, sizeof(uint32_t), hdr.spirv_word_count, fp) == hdr.spirv_word_count);
    }
    fclose(fp);

    if (!ok) {
        free(sh->spirv_words);
        delete sh;
        return nullptr;
    }
    sh->table_bind_mask = rdna4_shader_build_table_mask(sh);
    sh->from_disk_cache = true;
    return sh;
}

static void create_vk_shader_module_if_ready(rdna4_vk_ctx_t *ctx, rdna4_vk_shader_t *sh) {
    if (!ctx->info.vulkan_device_ready || !sh || !sh->spirv_words || sh->spirv_word_count < 5) return;
    if (sh->spirv_words[0] != 0x07230203u) return; /* SPIR-V magic */
    VkShaderModuleCreateInfo smci = {};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sh->spirv_word_count * sizeof(uint32_t);
    smci.pCode    = sh->spirv_words;
    ctx->vk.createShaderModule(ctx->device, &smci, nullptr, &sh->vk_module);
}

extern "C" rdna4_vk_shader_t *rdna4_vk_shader_create_from_air(rdna4_vk_ctx_t *ctx,
                                                              const uint8_t *air_data, size_t air_size,
                                                              const char *entry_name, uint32_t stage,
                                                              uint32_t flags,
                                                              char *err_buf, size_t err_buf_len) {
    if (!ctx || !air_data || air_size == 0) {
        if (err_buf && err_buf_len) strlcpy(err_buf, "invalid AIR input", err_buf_len);
        return nullptr;
    }

    uint8_t digest[RDNA4_SHA256_BYTES];
    char hex[RDNA4_SHA256_HEX_LEN];
    rdna4_sha256(air_data, air_size, digest, hex);
    std::string key = make_shader_cache_key(digest, stage, flags, entry_name);

    /* 1. RAM Cache lookup */
    {
        std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
        auto it = ctx->shader_ram_cache.find(key);
        if (it != ctx->shader_ram_cache.end()) {
            ctx->shader_ram_hits.fetch_add(1, std::memory_order_relaxed);
            it->second->from_ram_cache = true;
            return it->second;
        }
    }

    /* 2. Persistent Disk Cache lookup */
    std::string disk_path = ctx->cache_dir + "/shaders/" + key + ".spvbin";
    if (rdna4_vk_shader_t *disk_sh = load_shader_from_disk(disk_path, digest)) {
        strlcpy(disk_sh->sha256_hex, hex, sizeof(disk_sh->sha256_hex));
        create_vk_shader_module_if_ready(ctx, disk_sh);
        ctx->shader_disk_hits.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
        auto it = ctx->shader_ram_cache.find(key);
        if (it != ctx->shader_ram_cache.end()) {
            if (ctx->info.vulkan_device_ready && disk_sh->vk_module) {
                ctx->vk.destroyShaderModule(ctx->device, disk_sh->vk_module, nullptr);
            }
            free(disk_sh->spirv_words);
            delete disk_sh;
            return it->second;
        }
        ctx->shader_ram_cache[key] = disk_sh;
        return disk_sh;
    }

    /* 3. Cache miss -> invoke dynamically loaded librdna4_air2spirv.dylib */
    ctx->shader_misses.fetch_add(1, std::memory_order_relaxed);
    if (!ctx->air_translate) {
        if (err_buf && err_buf_len) {
            strlcpy(err_buf, "librdna4_air2spirv.dylib not loaded", err_buf_len);
        }
        return nullptr;
    }

    struct rdna4_air_result res = {};
    int rc = ctx->air_translate(air_data, air_size, entry_name, stage, flags, &res);
    if (rc != 0 || !res.spirv_words || res.spirv_word_count == 0) {
        if (err_buf && err_buf_len) {
            strlcpy(err_buf, res.error_msg[0] ? res.error_msg : "AIR translation failed", err_buf_len);
        }
        if (ctx->air_free) ctx->air_free(&res);
        return nullptr;
    }

    auto *sh = new rdna4_vk_shader_t();
    memset(sh, 0, sizeof(*sh));
    memcpy(sh->sha256, digest, RDNA4_SHA256_BYTES);
    strlcpy(sh->sha256_hex, hex, sizeof(sh->sha256_hex));
    sh->stage             = res.stage;
    sh->flags             = flags;
    sh->local_size[0]     = res.local_size[0];
    sh->local_size[1]     = res.local_size[1];
    sh->local_size[2]     = res.local_size[2];
    sh->push_const_size   = res.push_const_size;
    sh->num_bindings      = (res.num_bindings <= RDNA4_AIR_MAX_BINDINGS) ? res.num_bindings : RDNA4_AIR_MAX_BINDINGS;
    memcpy(sh->bindings, res.bindings, sh->num_bindings * sizeof(struct rdna4_air_binding));
    sh->num_inputs        = (res.num_inputs <= RDNA4_AIR_MAX_INPUTS) ? res.num_inputs : RDNA4_AIR_MAX_INPUTS;
    memcpy(sh->inputs, res.inputs, sh->num_inputs * sizeof(struct rdna4_air_vertex_input));
    sh->uses_tessellation = res.uses_tessellation != 0;
    strlcpy(sh->entry_name, res.entry_name[0] ? res.entry_name : (entry_name ? entry_name : "main"),
            sizeof(sh->entry_name));

    sh->spirv_word_count = res.spirv_word_count;
    sh->spirv_words = static_cast<uint32_t *>(malloc(res.spirv_word_count * sizeof(uint32_t)));
    if (sh->spirv_words) {
        memcpy(sh->spirv_words, res.spirv_words, res.spirv_word_count * sizeof(uint32_t));
    }
    if (ctx->air_free) ctx->air_free(&res);

    create_vk_shader_module_if_ready(ctx, sh);
    if (ctx->cache_dir_writable) save_shader_to_disk(disk_path, sh);

    std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
    auto it = ctx->shader_ram_cache.find(key);
    if (it != ctx->shader_ram_cache.end()) {
        if (ctx->info.vulkan_device_ready && sh->vk_module != VK_NULL_HANDLE) {
            ctx->vk.destroyShaderModule(ctx->device, sh->vk_module, nullptr);
        }
        free(sh->spirv_words);
        delete sh;
        return it->second;
    }
    ctx->shader_ram_cache[key] = sh;
    return sh;
}

extern "C" rdna4_vk_shader_t *rdna4_vk_shader_create_from_spirv(
    rdna4_vk_ctx_t *ctx,
    const uint8_t air_sha256[RDNA4_SHA256_BYTES],
    const uint32_t *spirv_words, size_t word_count,
    const char *entry_name, uint32_t stage, uint32_t flags,
    const struct rdna4_air_binding *bindings, uint32_t num_bindings,
    const struct rdna4_air_vertex_input *inputs, uint32_t num_inputs) {
    if (!ctx || !air_sha256 || !spirv_words || word_count == 0) return nullptr;

    std::string key = make_shader_cache_key(air_sha256, stage, flags, entry_name);
    {
        std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
        auto it = ctx->shader_ram_cache.find(key);
        if (it != ctx->shader_ram_cache.end()) {
            ctx->shader_ram_hits.fetch_add(1, std::memory_order_relaxed);
            it->second->from_ram_cache = true;
            return it->second;
        }
    }

    auto *sh = new rdna4_vk_shader_t();
    memset(sh, 0, sizeof(*sh));
    memcpy(sh->sha256, air_sha256, RDNA4_SHA256_BYTES);
    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < RDNA4_SHA256_BYTES; i++) {
        sh->sha256_hex[i * 2]     = kHex[(air_sha256[i] >> 4) & 0xFu];
        sh->sha256_hex[i * 2 + 1] = kHex[air_sha256[i] & 0xFu];
    }
    sh->sha256_hex[64] = '\0';
    sh->stage = stage;
    sh->flags = flags;
    strlcpy(sh->entry_name, entry_name ? entry_name : "main", sizeof(sh->entry_name));
    sh->num_bindings = (num_bindings <= RDNA4_AIR_MAX_BINDINGS) ? num_bindings : RDNA4_AIR_MAX_BINDINGS;
    if (bindings && sh->num_bindings > 0) {
        memcpy(sh->bindings, bindings, sh->num_bindings * sizeof(struct rdna4_air_binding));
    }
    sh->table_bind_mask = rdna4_shader_build_table_mask(sh);
    sh->num_inputs = (num_inputs <= RDNA4_AIR_MAX_INPUTS) ? num_inputs : RDNA4_AIR_MAX_INPUTS;
    if (inputs && sh->num_inputs > 0) {
        memcpy(sh->inputs, inputs, sh->num_inputs * sizeof(struct rdna4_air_vertex_input));
    }
    sh->spirv_word_count = word_count;
    sh->spirv_words = static_cast<uint32_t *>(malloc(word_count * sizeof(uint32_t)));
    if (sh->spirv_words) memcpy(sh->spirv_words, spirv_words, word_count * sizeof(uint32_t));

    create_vk_shader_module_if_ready(ctx, sh);
    std::string disk_path = ctx->cache_dir + "/shaders/" + key + ".spvbin";
    if (ctx->cache_dir_writable) save_shader_to_disk(disk_path, sh);

    std::lock_guard<std::mutex> lk(ctx->shader_cache_mu);
    auto it = ctx->shader_ram_cache.find(key);
    if (it != ctx->shader_ram_cache.end()) {
        if (ctx->info.vulkan_device_ready && sh->vk_module != VK_NULL_HANDLE) {
            ctx->vk.destroyShaderModule(ctx->device, sh->vk_module, nullptr);
        }
        free(sh->spirv_words);
        delete sh;
        return it->second;
    }
    ctx->shader_ram_cache[key] = sh;
    return sh;
}

extern "C" void rdna4_vk_shader_release(rdna4_vk_ctx_t *ctx, rdna4_vk_shader_t *shader) {
    /* Shaders live in ctx->shader_ram_cache until context teardown for maximum hit rate. */
    (void)ctx;
    (void)shader;
}

/* =========================================================================
 * Pipeline States & Persistent VkPipelineCache Flush
 * ========================================================================= */
static uint32_t count_stage_dyn_candidates(const rdna4_vk_shader_t *sh) {
    if (!sh) return 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < sh->num_bindings && i < 64u; i++) {
        const auto &b = sh->bindings[i];
        if (b.kind == RDNA4_AIR_BIND_BUFFER &&
            !((sh->table_bind_mask & (1ull << i)) || b.vk_binding == 640u)) {
            n++;
        }
    }
    return n;
}

static VkDescriptorSetLayout build_stage_set_layout(rdna4_vk_ctx_t *ctx,
                                                    const rdna4_vk_shader_t *sh,
                                                    VkShaderStageFlags stage_flags,
                                                    uint32_t dyn_budget,
                                                    uint64_t *out_dyn_mask,
                                                    uint32_t *out_dyn_count,
                                                    uint8_t out_dyn_idx[16],
                                                    uint32_t *out_static_buf_mask) {
    if (out_dyn_mask)        *out_dyn_mask        = 0;
    if (out_dyn_count)       *out_dyn_count       = 0;
    if (out_static_buf_mask) *out_static_buf_mask = 0;
    if (!ctx->info.vulkan_device_ready) return VK_NULL_HANDLE;
    if (dyn_budget > 16u) dyn_budget = 16u;

    struct DynPair { uint32_t vk_binding; uint8_t sh_idx; };
    DynPair dyn_pairs[16] = {};
    uint32_t dyn_used = 0;
    uint64_t dyn_mask = 0;
    uint32_t static_buf_mask = 0;

    std::vector<VkDescriptorSetLayoutBinding> bindings;
    if (sh) {
        bindings.reserve(sh->num_bindings);
        for (uint32_t i = 0; i < sh->num_bindings; i++) {
            const auto &b = sh->bindings[i];
            if (b.kind == RDNA4_AIR_BIND_PUSH) continue;
            VkDescriptorSetLayoutBinding dlb = {};
            dlb.binding         = b.vk_binding;
            dlb.descriptorCount = 1;
            dlb.stageFlags      = stage_flags;
            switch (b.kind) {
            case RDNA4_AIR_BIND_BUFFER: {
                const bool is_table = (i < 64u && (sh->table_bind_mask & (1ull << i))) || b.vk_binding == 640u;
                if (!is_table && i < 64u && dyn_used < dyn_budget) {
                    dlb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    dyn_mask |= (1ull << i);
                    dyn_pairs[dyn_used++] = {b.vk_binding, static_cast<uint8_t>(i)};
                } else {
                    dlb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    if (!is_table && b.metal_index < RDNA4_MAX_STAGE_BUFFERS) {
                        static_buf_mask |= (1u << b.metal_index);
                    }
                }
                break;
            }
            case RDNA4_AIR_BIND_TEXTURE: dlb.descriptorType = b.read_write ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; break;
            case RDNA4_AIR_BIND_SAMPLER: dlb.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER; break;
            default:                     dlb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; break;
            }
            bindings.push_back(dlb);
        }
    }
    /* Vulkan requires pDynamicOffsets ordered by ascending VkDescriptorSetLayoutBinding::binding */
    for (uint32_t a = 1; a < dyn_used; a++) {
        DynPair key = dyn_pairs[a];
        uint32_t b = a;
        while (b > 0 && dyn_pairs[b - 1].vk_binding > key.vk_binding) {
            dyn_pairs[b] = dyn_pairs[b - 1];
            b--;
        }
        dyn_pairs[b] = key;
    }
    if (out_dyn_mask)        *out_dyn_mask        = dyn_mask;
    if (out_dyn_count)       *out_dyn_count       = dyn_used;
    if (out_static_buf_mask) *out_static_buf_mask = static_buf_mask;
    if (out_dyn_idx) {
        for (uint32_t k = 0; k < dyn_used; k++) out_dyn_idx[k] = dyn_pairs[k].sh_idx;
    }

    VkDescriptorSetLayoutCreateInfo ci = {};
    ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings    = bindings.empty() ? nullptr : bindings.data();
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    ctx->vk.createDescriptorSetLayout(ctx->device, &ci, nullptr, &layout);
    return layout;
}

extern "C" rdna4_vk_render_pso_t *rdna4_vk_render_pso_create(rdna4_vk_ctx_t *ctx,
                                                             const rdna4_vk_render_pso_desc_t *desc,
                                                             char *err_buf, size_t err_buf_len) {
    if (!ctx || !desc) {
        if (err_buf && err_buf_len) strlcpy(err_buf, "invalid PSO descriptor", err_buf_len);
        return nullptr;
    }

    auto *pso = new rdna4_vk_render_pso_t();
    memset(pso, 0, sizeof(*pso));
    pso->id            = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    pso->desc          = *desc;
    pso->variants_impl = new RenderPsoVariants();

    if (pso->desc.sample_count == 0) pso->desc.sample_count = 1;

    for (uint32_t i = 0; i < pso->desc.color_attachment_count && i < RDNA4_MAX_COLOR_ATTACHMENTS; i++) {
        if (pso->desc.color_attachments[i].blending_enabled) {
            pso->has_blending = true;
            break;
        }
    }

    pso->has_tessellation = (desc->tess_ctl_shader != nullptr ||
                             desc->tess_evl_shader != nullptr ||
                             (desc->vertex_shader && desc->vertex_shader->uses_tessellation));

    /* Compute deterministic PSO hash */
    uint64_t h = 14695981039346656037ull;
    if (desc->vertex_shader) h = fnv1a_mix(h, desc->vertex_shader->sha256, RDNA4_SHA256_BYTES);
    if (desc->fragment_shader) h = fnv1a_mix(h, desc->fragment_shader->sha256, RDNA4_SHA256_BYTES);
    h = fnv1a_mix(h, &desc->sample_count, sizeof(desc->sample_count));
    h = fnv1a_mix(h, desc->color_attachments, sizeof(desc->color_attachments));
    h = fnv1a_mix(h, &desc->depth_pixel_format, sizeof(desc->depth_pixel_format));
    h = fnv1a_mix(h, desc->vertex_attribs, sizeof(desc->vertex_attribs));
    h = fnv1a_mix(h, desc->vertex_layouts, sizeof(desc->vertex_layouts));
    pso->state_hash = h;

    /* Match SPIR-V vertex input scalar types into vertex attributes */
    if (desc->vertex_shader && desc->vertex_shader->num_inputs > 0) {
        for (uint32_t a = 0; a < pso->desc.num_vertex_attribs; a++) {
            auto &va = pso->desc.vertex_attribs[a];
            for (uint32_t s = 0; s < desc->vertex_shader->num_inputs; s++) {
                if (desc->vertex_shader->inputs[s].location == va.location) {
                    va.spirv_scalar = desc->vertex_shader->inputs[s].scalar_type;
                    break;
                }
            }
        }
    }

    if (ctx->info.vulkan_device_ready) {
        VkShaderStageFlags vs_stages = VK_SHADER_STAGE_VERTEX_BIT;
        if (pso->has_tessellation) {
            vs_stages |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        }
        const uint32_t total_dyn = ctx->max_dynamic_ssbos;
        const uint32_t vs_need   = count_stage_dyn_candidates(desc->vertex_shader);
        const uint32_t fs_need   = count_stage_dyn_candidates(desc->fragment_shader);
        uint32_t vs_budget = 0, fs_budget = 0;
        if (vs_need + fs_need <= total_dyn) {
            vs_budget = vs_need;
            fs_budget = fs_need;
        } else {
            uint32_t half = total_dyn / 2u;
            vs_budget = (vs_need < half) ? vs_need : half;
            fs_budget = (fs_need < (total_dyn - vs_budget)) ? fs_need : (total_dyn - vs_budget);
            if (vs_budget + fs_budget < total_dyn && vs_budget < vs_need) {
                uint32_t rem = total_dyn - (vs_budget + fs_budget);
                vs_budget += (vs_need - vs_budget < rem) ? (vs_need - vs_budget) : rem;
            }
        }
        pso->vs_set_layout = build_stage_set_layout(ctx, desc->vertex_shader, vs_stages,
                                                    vs_budget, &pso->vs_dynamic_mask,
                                                    &pso->vs_dyn_count, pso->vs_dyn_idx,
                                                    &pso->vs_static_buf_mask);
        pso->fs_set_layout = build_stage_set_layout(ctx, desc->fragment_shader, VK_SHADER_STAGE_FRAGMENT_BIT,
                                                    fs_budget, &pso->fs_dynamic_mask,
                                                    &pso->fs_dyn_count, pso->fs_dyn_idx,
                                                    &pso->fs_static_buf_mask);

        VkDescriptorSetLayout set_layouts[3] = {
            pso->vs_set_layout,
            pso->fs_set_layout,
            ctx->bindless_set_layout ? ctx->bindless_set_layout : ctx->empty_set_layout
        };
        uint32_t layout_cnt = (set_layouts[2] != VK_NULL_HANDLE) ? 3u : 2u;
        VkPushConstantRange pcr = {};
        pcr.stageFlags = vs_stages | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset     = 0;
        pcr.size       = 128;

        VkPipelineLayoutCreateInfo plci = {};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = layout_cnt;
        plci.pSetLayouts            = set_layouts;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        ctx->vk.createPipelineLayout(ctx->device, &plci, nullptr, &pso->pipeline_layout);
    }

    return pso;
}

extern "C" void rdna4_vk_render_pso_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_render_pso_t *pso) {
    if (!pso) return;
    if (ctx && ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
    }
    auto *vars = static_cast<RenderPsoVariants *>(pso->variants_impl);
    if (vars) {
        if (ctx && ctx->info.vulkan_device_ready) {
            for (auto &kv : vars->map) {
                if (kv.second != VK_NULL_HANDLE) {
                    ctx->vk.destroyPipeline(ctx->device, kv.second, nullptr);
                }
            }
        }
        delete vars;
    }
    if (ctx && ctx->info.vulkan_device_ready) {
        if (pso->pipeline_layout) ctx->vk.destroyPipelineLayout(ctx->device, pso->pipeline_layout, nullptr);
        if (pso->vs_set_layout) ctx->vk.destroyDescriptorSetLayout(ctx->device, pso->vs_set_layout, nullptr);
        if (pso->fs_set_layout) ctx->vk.destroyDescriptorSetLayout(ctx->device, pso->fs_set_layout, nullptr);
    }
    delete pso;
}

extern "C" rdna4_vk_compute_pso_t *rdna4_vk_compute_pso_create(rdna4_vk_ctx_t *ctx,
                                                               const rdna4_vk_shader_t *shader,
                                                               char *err_buf, size_t err_buf_len) {
    if (!ctx || !shader) {
        if (err_buf && err_buf_len) strlcpy(err_buf, "invalid compute shader", err_buf_len);
        return nullptr;
    }
    auto *pso = new rdna4_vk_compute_pso_t();
    memset(pso, 0, sizeof(*pso));
    pso->id     = ctx->next_resource_id.fetch_add(1, std::memory_order_relaxed);
    pso->shader = shader;
    pso->max_threads_per_threadgroup = 1024u;
    pso->thread_execution_width      = 32u; /* RDNA 4 Wave32 native! */

    if (ctx->info.vulkan_device_ready && shader->vk_module != VK_NULL_HANDLE) {
        pso->set_layout = build_stage_set_layout(ctx, shader, VK_SHADER_STAGE_COMPUTE_BIT,
                                                 ctx->max_dynamic_ssbos, &pso->dynamic_mask,
                                                 &pso->dyn_count, pso->dyn_idx,
                                                 &pso->static_buf_mask);
        VkDescriptorSetLayout cs_layouts[3] = {
            pso->set_layout,
            ctx->empty_set_layout,
            ctx->bindless_set_layout
        };
        uint32_t cs_layout_cnt = (ctx->empty_set_layout && ctx->bindless_set_layout) ? 3u : 1u;
        VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo plci = {};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = cs_layout_cnt;
        plci.pSetLayouts            = cs_layouts;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcr;
        ctx->vk.createPipelineLayout(ctx->device, &plci, nullptr, &pso->pipeline_layout);

        VkComputePipelineCreateInfo cpci = {};
        cpci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = shader->vk_module;
        cpci.stage.pName  = shader->entry_name[0] ? shader->entry_name : "main";
        cpci.layout       = pso->pipeline_layout;
        ctx->vk.createComputePipelines(ctx->device, ctx->pipeline_cache, 1, &cpci, nullptr, &pso->pipeline);
    }
    return pso;
}

extern "C" void rdna4_vk_compute_pso_destroy(rdna4_vk_ctx_t *ctx, rdna4_vk_compute_pso_t *pso) {
    if (!pso) return;
    if (ctx && ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
    }
    if (ctx && ctx->info.vulkan_device_ready) {
        if (pso->pipeline) ctx->vk.destroyPipeline(ctx->device, pso->pipeline, nullptr);
        if (pso->pipeline_layout) ctx->vk.destroyPipelineLayout(ctx->device, pso->pipeline_layout, nullptr);
        if (pso->set_layout) ctx->vk.destroyDescriptorSetLayout(ctx->device, pso->set_layout, nullptr);
    }
    delete pso;
}

extern "C" void rdna4_vk_pipeline_cache_flush(rdna4_vk_ctx_t *ctx) {
    if (!ctx || !ctx->info.vulkan_device_ready || !ctx->cache_dir_writable ||
        ctx->pipeline_cache == VK_NULL_HANDLE) return;
    size_t sz = 0;
    if (ctx->vk.getPipelineCacheData(ctx->device, ctx->pipeline_cache, &sz, nullptr) != VK_SUCCESS || sz == 0) {
        return;
    }
    std::vector<uint8_t> data(sz);
    if (ctx->vk.getPipelineCacheData(ctx->device, ctx->pipeline_cache, &sz, data.data()) != VK_SUCCESS) {
        return;
    }
    std::string path = ctx->cache_dir + "/pipeline_cache_gfx1200.bin";
    std::string tmp  = make_unique_tmp_path(path);
    if (FILE *fp = fopen(tmp.c_str(), "wb")) {
        size_t w = fwrite(data.data(), 1, sz, fp);
        fclose(fp);
        if (w == sz) {
            rename(tmp.c_str(), path.c_str());
            ctx->vk_pipeline_cache_bytes.store(sz, std::memory_order_relaxed);
        } else {
            unlink(tmp.c_str());
        }
    }
}

/* =========================================================================
 * Zero-Alloc Dynamic Descriptor & UBO Ring Allocator (O(1) per-frame reset)
 * ========================================================================= */
static void destroy_slot_transients(rdna4_vk_ctx_t *ctx, FrameRingSlot &slot) {
    if (!ctx->info.vulkan_device_ready) return;
    for (VkFramebuffer fb : slot.transient_framebuffers) {
        if (fb != VK_NULL_HANDLE) ctx->vk.destroyFramebuffer(ctx->device, fb, nullptr);
    }
    slot.transient_framebuffers.clear();
    for (VkImageView iv : slot.transient_views) {
        if (iv != VK_NULL_HANDLE) ctx->vk.destroyImageView(ctx->device, iv, nullptr);
    }
    slot.transient_views.clear();
}

static bool ring_begin_frame_locked(rdna4_vk_ctx_t *ctx, uint32_t *out_frame_idx) {
    if (!ctx) return false;
    uint32_t prev = ctx->current_frame.fetch_add(1, std::memory_order_acq_rel);
    uint32_t slot_idx = prev % RDNA4_FRAMES_IN_FLIGHT;
    if (prev >= RDNA4_FRAMES_IN_FLIGHT) {
        ctx->total_frame_wraps.fetch_add(1, std::memory_order_relaxed);
    }

    FrameRingSlot &slot = ctx->frames[slot_idx];
    if (ctx->info.vulkan_device_ready) {
        {
            std::lock_guard<std::mutex> flk(slot.fence_mu);
            if (slot.fence_in_flight && slot.fence != VK_NULL_HANDLE) {
                const uint64_t wait_ns = ctx->gpu_hung.load(std::memory_order_acquire)
                                             ? 250000000ULL
                                             : rdna4_gpu_wait_timeout_ns();
                VkResult wr = ctx->vk.waitForFences(ctx->device, 1, &slot.fence, VK_TRUE, wait_ns);
                if (wr != VK_SUCCESS) {
                    ctx->gpu_hung.store(true, std::memory_order_release);
                    char msg[160];
                    snprintf(msg, sizeof(msg),
                             "RDNA4 frame ring slot %u fence wait failed (VkResult %d; GPU stalled/reset)",
                             slot_idx, static_cast<int>(wr));
                    set_ctx_error(ctx, msg);
                    return false;
                }
                read_slot_gpu_timestamp_locked(ctx, slot, slot.last_ticket);
                slot.fence_in_flight = false;
            }
        }
        /* Destroy transient framebuffers & single-mip/slice attachment views from prior use */
        destroy_slot_transients(ctx, slot);

        if (slot.desc_pool != VK_NULL_HANDLE) {
            /* O(1) descriptor pool reset — zero per-draw vkFreeDescriptorSets! */
            ctx->vk.resetDescriptorPool(ctx->device, slot.desc_pool, 0);
        }
        if (slot.gfx_cmd_pool != VK_NULL_HANDLE) {
            ctx->vk.resetCommandPool(ctx->device, slot.gfx_cmd_pool, 0);
        }
    }
    slot.desc_alloc_cursor = 0;
    slot.ubo_cursor        = 0;
    slot.addr_cursor       = 0;
    ctx->total_desc_resets.fetch_add(1, std::memory_order_relaxed);

    if (out_frame_idx) *out_frame_idx = slot_idx;
    return true;
}

extern "C" bool rdna4_vk_ring_begin_frame(rdna4_vk_ctx_t *ctx, uint32_t *out_frame_idx) {
    if (!ctx) return false;
    std::lock_guard<std::mutex> slk(ctx->submit_mu);
    return ring_begin_frame_locked(ctx, out_frame_idx);
}

extern "C" bool rdna4_vk_ring_alloc_ubo(rdna4_vk_ctx_t *ctx, uint32_t frame_idx,
                                        size_t size, size_t alignment,
                                        uint64_t *out_offset, void **out_cpu_ptr) {
    if (!ctx || frame_idx >= RDNA4_FRAMES_IN_FLIGHT || size == 0) return false;
    if (!ensure_slot_ubo(ctx, frame_idx)) return false;
    FrameRingSlot &slot = ctx->frames[frame_idx];
    size_t align = alignment < 16 ? 16 : alignment;
    size_t aligned_off = align_up(slot.ubo_cursor, align);
    if (aligned_off + size > slot.ubo_capacity) {
        return false;
    }
    slot.ubo_cursor = aligned_off + size;
    ctx->total_ubo_allocs.fetch_add(1, std::memory_order_relaxed);
    if (perf_on()) g_perf.ubo_allocs.fetch_add(1, std::memory_order_relaxed);
    ctx->total_ubo_bytes.fetch_add(size, std::memory_order_relaxed);
    if (out_offset) *out_offset = aligned_off;
    if (out_cpu_ptr) *out_cpu_ptr = slot.ubo_mapped ? (slot.ubo_mapped + aligned_off) : nullptr;
    return true;
}

extern "C" bool rdna4_vk_ring_alloc_descriptor_slot(rdna4_vk_ctx_t *ctx, uint32_t frame_idx,
                                                    VkDescriptorSetLayout layout,
                                                    VkDescriptorSet *out_set,
                                                    uint32_t *out_slot_index) {
    if (!ctx || frame_idx >= RDNA4_FRAMES_IN_FLIGHT) return false;
    FrameRingSlot &slot = ctx->frames[frame_idx];
    if (slot.desc_alloc_cursor >= RDNA4_DESC_RING_MAX_SETS) {
        return false;
    }
    uint32_t idx = slot.desc_alloc_cursor++;
    ctx->total_desc_allocs.fetch_add(1, std::memory_order_relaxed);

    if (out_slot_index) *out_slot_index = idx;

    if (ctx->info.vulkan_device_ready && slot.desc_pool != VK_NULL_HANDLE && layout != VK_NULL_HANDLE) {
        VkDescriptorSetAllocateInfo ai = {};
        ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool     = slot.desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts        = &layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t t0 = perf_on() ? perf_now_ns() : 0;
        VkResult ar = ctx->vk.allocateDescriptorSets(ctx->device, &ai, &set);
        if (perf_on()) {
            g_perf.desc_allocs.fetch_add(1, std::memory_order_relaxed);
            g_perf.desc_alloc_ns.fetch_add(perf_now_ns() - t0, std::memory_order_relaxed);
        }
        if (ar != VK_SUCCESS) {
            return false;
        }
        if (out_set) *out_set = set;
    } else {
        if (out_set) *out_set = VK_NULL_HANDLE;
    }
    return true;
}

/* =========================================================================
 * Render Pass & Graphics/Tessellation Pipeline Variant Creation (Vulkan live)
 * ========================================================================= */
static VkRenderPass get_or_create_render_pass(rdna4_vk_ctx_t *ctx,
                                              const rdna4_cmd_render_pass_t *rp,
                                              uint64_t *out_hash) {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_mix(h, &rp->color_count, sizeof(rp->color_count));
    h = fnv1a_mix(h, &rp->sample_count, sizeof(rp->sample_count));
    for (uint32_t i = 0; i < rp->color_count && i < RDNA4_MAX_COLOR_ATTACHMENTS; i++) {
        uint32_t fmt = rp->colors[i].texture ? rp->colors[i].texture->desc.mtl_pixel_format : 0;
        uint32_t has_res = (rp->colors[i].resolve_texture && rp->colors[i].texture &&
                            rp->colors[i].texture->desc.sample_count > 1) ? 1u : 0u;
        uint32_t rfmt = has_res ? rp->colors[i].resolve_texture->desc.mtl_pixel_format : 0;
        h = fnv1a_mix(h, &fmt, sizeof(fmt));
        h = fnv1a_mix(h, &rp->colors[i].load_action, sizeof(uint32_t));
        h = fnv1a_mix(h, &rp->colors[i].store_action, sizeof(uint32_t));
        h = fnv1a_mix(h, &has_res, sizeof(has_res));
        h = fnv1a_mix(h, &rfmt, sizeof(rfmt));
    }
    rdna4_vk_texture_t *ds_tex = rp->depth.texture ? rp->depth.texture : rp->stencil.texture;
    uint32_t dfmt = ds_tex ? ds_tex->desc.mtl_pixel_format : 0;
    uint32_t ds_samples = ds_tex ? ds_tex->desc.sample_count : 0;
    h = fnv1a_mix(h, &dfmt, sizeof(dfmt));
    h = fnv1a_mix(h, &ds_samples, sizeof(ds_samples));
    h = fnv1a_mix(h, &rp->depth.load_action, sizeof(uint32_t));
    h = fnv1a_mix(h, &rp->depth.store_action, sizeof(uint32_t));
    h = fnv1a_mix(h, &rp->stencil.load_action, sizeof(uint32_t));
    h = fnv1a_mix(h, &rp->stencil.store_action, sizeof(uint32_t));
    if (out_hash) *out_hash = h;

    if (!ctx->info.vulkan_device_ready) return VK_NULL_HANDLE;

    {
        std::lock_guard<std::mutex> lk(ctx->rp_cache_mu);
        auto it = ctx->rp_cache.find(h);
        if (it != ctx->rp_cache.end()) return it->second;
    }

    VkAttachmentDescription descs[RDNA4_MAX_COLOR_ATTACHMENTS * 2 + 1] = {};
    VkAttachmentReference   color_refs[RDNA4_MAX_COLOR_ATTACHMENTS] = {};
    VkAttachmentReference   resolve_refs[RDNA4_MAX_COLOR_ATTACHMENTS] = {};
    uint32_t attach_cnt = 0;
    bool any_resolve = false;

    for (uint32_t i = 0; i < rp->color_count && i < RDNA4_MAX_COLOR_ATTACHMENTS; i++) {
        const auto &c = rp->colors[i];
        if (!c.texture) {
            color_refs[i]   = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED};
            resolve_refs[i] = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED};
            continue;
        }
        uint32_t idx = attach_cnt++;
        descs[idx].format         = c.texture->vk_format;
        descs[idx].samples        = c.texture->vk_samples;
        descs[idx].loadOp         = load_action_to_vk(c.load_action);
        descs[idx].storeOp        = store_action_to_vk(c.store_action);
        descs[idx].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        descs[idx].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        descs[idx].initialLayout  = (c.load_action == RDNA4_LOAD_LOAD)
                                        ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                        : VK_IMAGE_LAYOUT_UNDEFINED;
        descs[idx].finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_refs[i] = {idx, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

        if (c.resolve_texture && c.texture->desc.sample_count > 1) {
            any_resolve = true;
            uint32_t ridx = attach_cnt++;
            descs[ridx].format         = c.resolve_texture->vk_format;
            descs[ridx].samples        = VK_SAMPLE_COUNT_1_BIT;
            descs[ridx].loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            descs[ridx].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
            descs[ridx].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            descs[ridx].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            descs[ridx].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
            descs[ridx].finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            resolve_refs[i] = {ridx, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        } else {
            resolve_refs[i] = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED};
        }
    }

    VkAttachmentReference ds_ref = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    bool has_ds = (ds_tex != nullptr);
    if (has_ds) {
        uint32_t didx = attach_cnt++;
        bool ds_loads = (rp->depth.texture && rp->depth.load_action == RDNA4_LOAD_LOAD) ||
                        (rp->stencil.texture && rp->stencil.load_action == RDNA4_LOAD_LOAD);
        descs[didx].format         = ds_tex->vk_format;
        descs[didx].samples        = ds_tex->vk_samples;
        descs[didx].loadOp         = rp->depth.texture ? load_action_to_vk(rp->depth.load_action) : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        descs[didx].storeOp        = rp->depth.texture ? store_action_to_vk(rp->depth.store_action) : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        descs[didx].stencilLoadOp  = rp->stencil.texture ? load_action_to_vk(rp->stencil.load_action) : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        descs[didx].stencilStoreOp = rp->stencil.texture ? store_action_to_vk(rp->stencil.store_action) : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        descs[didx].initialLayout  = ds_loads ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        descs[didx].finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ds_ref.attachment = didx;
    }

    VkSubpassDescription subpass = {};
    subpass.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount    = rp->color_count;
    subpass.pColorAttachments       = color_refs;
    subpass.pResolveAttachments     = any_resolve ? resolve_refs : nullptr;
    subpass.pDepthStencilAttachment = has_ds ? &ds_ref : nullptr;

    /* Fixed-function ROP blending executes strictly in rasterization order under
     * Vulkan Section 7.1 without any subpass self-dependency or in-pass CB barrier. */
    VkRenderPassCreateInfo rpci = {};
    rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = attach_cnt;
    rpci.pAttachments    = descs;
    rpci.subpassCount    = 1;
    rpci.pSubpasses      = &subpass;
    rpci.dependencyCount = 0;
    rpci.pDependencies   = nullptr;

    VkRenderPass vk_rp = VK_NULL_HANDLE;
    if (ctx->vk.createRenderPass(ctx->device, &rpci, nullptr, &vk_rp) == VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(ctx->rp_cache_mu);
        auto it = ctx->rp_cache.find(h);
        if (it != ctx->rp_cache.end()) {
            ctx->vk.destroyRenderPass(ctx->device, vk_rp, nullptr);
            return it->second;
        }
        ctx->rp_cache[h] = vk_rp;
    }
    return vk_rp;
}

static VkPipeline get_or_create_graphics_variant(rdna4_vk_ctx_t *ctx,
                                                 rdna4_vk_render_pso_t *pso,
                                                 VkRenderPass vk_rp,
                                                 const rdna4_vk_depth_stencil_desc_t *ds,
                                                 const PipelineVariantKey &vkey) {
    if (!ctx->info.vulkan_device_ready || !pso || !vk_rp) return VK_NULL_HANDLE;
    auto *vars = static_cast<RenderPsoVariants *>(pso->variants_impl);
    {
        std::lock_guard<std::mutex> lk(vars->mu);
        auto it = vars->map.find(vkey);
        if (it != vars->map.end()) {
            ctx->pso_variant_hits.fetch_add(1, std::memory_order_relaxed);
            return it->second;
        }
    }
    ctx->pso_variant_misses.fetch_add(1, std::memory_order_relaxed);

    VkPipelineShaderStageCreateInfo stages[4] = {};
    uint32_t stage_cnt = 0;
    bool has_tcs = false;
    bool has_tes = false;
    if (pso->desc.vertex_shader && pso->desc.vertex_shader->vk_module) {
        stages[stage_cnt].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[stage_cnt].module = pso->desc.vertex_shader->vk_module;
        stages[stage_cnt].pName  = pso->desc.vertex_shader->entry_name[0] ? pso->desc.vertex_shader->entry_name : "main";
        stage_cnt++;
    }
    if (pso->desc.tess_ctl_shader && pso->desc.tess_ctl_shader->vk_module) {
        stages[stage_cnt].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage  = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        stages[stage_cnt].module = pso->desc.tess_ctl_shader->vk_module;
        stages[stage_cnt].pName  = pso->desc.tess_ctl_shader->entry_name[0] ? pso->desc.tess_ctl_shader->entry_name : "main";
        stage_cnt++;
        has_tcs = true;
    }
    if (pso->desc.tess_evl_shader && pso->desc.tess_evl_shader->vk_module) {
        stages[stage_cnt].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage  = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        stages[stage_cnt].module = pso->desc.tess_evl_shader->vk_module;
        stages[stage_cnt].pName  = pso->desc.tess_evl_shader->entry_name[0] ? pso->desc.tess_evl_shader->entry_name : "main";
        stage_cnt++;
        has_tes = true;
    }
    const bool has_tess_stages = (has_tcs && has_tes);
    if (pso->desc.fragment_shader && pso->desc.fragment_shader->vk_module) {
        stages[stage_cnt].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[stage_cnt].module = pso->desc.fragment_shader->vk_module;
        stages[stage_cnt].pName  = pso->desc.fragment_shader->entry_name[0] ? pso->desc.fragment_shader->entry_name : "main";
        stage_cnt++;
    }
    if (stage_cnt == 0) return VK_NULL_HANDLE;

    /* Vertex Input State matching SPIR-V scalar types (UINT/SINT/FLOAT) */
    VkVertexInputBindingDescription vbinds[RDNA4_MAX_VERTEX_BUFFERS];
    uint32_t vbind_cnt = 0;
    for (uint32_t i = 0; i < pso->desc.num_vertex_layouts && i < RDNA4_MAX_VERTEX_BUFFERS; i++) {
        const auto &l = pso->desc.vertex_layouts[i];
        if (!l.enabled) continue;
        vbinds[vbind_cnt].binding   = l.buffer_index;
        vbinds[vbind_cnt].stride    = l.stride;
        vbinds[vbind_cnt].inputRate = (l.step_function == 2) ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
        vbind_cnt++;
    }

    VkVertexInputAttributeDescription vattrs[RDNA4_MAX_VERTEX_ATTRIBS];
    uint32_t vattr_cnt = 0;
    for (uint32_t i = 0; i < pso->desc.num_vertex_attribs && i < RDNA4_MAX_VERTEX_ATTRIBS; i++) {
        const auto &a = pso->desc.vertex_attribs[i];
        if (!a.enabled) continue;
        vattrs[vattr_cnt].location = a.location;
        vattrs[vattr_cnt].binding  = a.buffer_index;
        vattrs[vattr_cnt].format   = rdna4_mtl_vertex_format_to_vk(a.mtl_format, a.spirv_scalar);
        vattrs[vattr_cnt].offset   = a.offset;
        vattr_cnt++;
    }

    VkPipelineVertexInputStateCreateInfo vi = {};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = vbind_cnt;
    vi.pVertexBindingDescriptions      = vbinds;
    vi.vertexAttributeDescriptionCount = vattr_cnt;
    vi.pVertexAttributeDescriptions    = vattrs;

    VkPipelineInputAssemblyStateCreateInfo ia = {};
    ia.sType                  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology               = (vkey.prim_type == RDNA4_PRIM_PATCH_LIST && !has_tess_stages)
                                    ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
                                    : mtl_prim_to_vk(vkey.prim_type);
    ia.primitiveRestartEnable = vkey.prim_restart ? VK_TRUE : VK_FALSE;

    VkPipelineTessellationStateCreateInfo ts = {};
    ts.sType              = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
    ts.patchControlPoints = pso->desc.patch_control_points ? pso->desc.patch_control_points : 3u;

    VkPipelineViewportStateCreateInfo vp = {};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rs = {};
    rs.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.depthClampEnable        = vkey.depth_clamp ? VK_TRUE : VK_FALSE;
    rs.rasterizerDiscardEnable = pso->desc.rasterization_enabled ? VK_FALSE : VK_TRUE;
    rs.polygonMode             = VK_POLYGON_MODE_FILL;
    rs.cullMode                = (vkey.cull_mode == RDNA4_CULL_FRONT) ? VK_CULL_MODE_FRONT_BIT :
                                 (vkey.cull_mode == RDNA4_CULL_BACK)  ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    /* With negative-height viewport flip, Metal CW matches Vulkan CW */
    rs.frontFace               = (vkey.winding == RDNA4_WINDING_CCW) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable         = vkey.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs.lineWidth               = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms = {};
    ms.sType                 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples  = sample_count_to_vk(pso->desc.sample_count);
    ms.alphaToCoverageEnable = pso->desc.alpha_to_coverage ? VK_TRUE : VK_FALSE;
    ms.alphaToOneEnable      = pso->desc.alpha_to_one ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo dss = {};
    dss.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (ds) {
        dss.depthTestEnable   = (ds->depth_compare_fn != 7 || ds->depth_write_enabled) ? VK_TRUE : VK_FALSE;
        dss.depthWriteEnable  = ds->depth_write_enabled ? VK_TRUE : VK_FALSE;
        dss.depthCompareOp    = mtl_compare_to_vk(ds->depth_compare_fn);
        dss.stencilTestEnable = ds->stencil_enabled ? VK_TRUE : VK_FALSE;
        dss.front = {
            mtl_stencil_op_to_vk(ds->front_face.stencil_fail_op),
            mtl_stencil_op_to_vk(ds->front_face.depth_stencil_pass_op),
            mtl_stencil_op_to_vk(ds->front_face.depth_fail_op),
            mtl_compare_to_vk(ds->front_face.stencil_compare_fn),
            ds->front_face.read_mask, ds->front_face.write_mask, 0
        };
        dss.back = {
            mtl_stencil_op_to_vk(ds->back_face.stencil_fail_op),
            mtl_stencil_op_to_vk(ds->back_face.depth_stencil_pass_op),
            mtl_stencil_op_to_vk(ds->back_face.depth_fail_op),
            mtl_compare_to_vk(ds->back_face.stencil_compare_fn),
            ds->back_face.read_mask, ds->back_face.write_mask, 0
        };
    }

    VkPipelineColorBlendAttachmentState cb_att[RDNA4_MAX_COLOR_ATTACHMENTS] = {};
    uint32_t ca_cnt = pso->desc.color_attachment_count;
    if (ca_cnt > RDNA4_MAX_COLOR_ATTACHMENTS) ca_cnt = RDNA4_MAX_COLOR_ATTACHMENTS;
    for (uint32_t i = 0; i < ca_cnt; i++) {
        const auto &c = pso->desc.color_attachments[i];
        cb_att[i].blendEnable         = c.blending_enabled ? VK_TRUE : VK_FALSE;
        cb_att[i].srcColorBlendFactor = mtl_blend_factor_to_vk(c.src_rgb_factor);
        cb_att[i].dstColorBlendFactor = mtl_blend_factor_to_vk(c.dst_rgb_factor);
        cb_att[i].colorBlendOp        = mtl_blend_op_to_vk(c.rgb_blend_op);
        cb_att[i].srcAlphaBlendFactor = mtl_blend_factor_to_vk(c.src_alpha_factor);
        cb_att[i].dstAlphaBlendFactor = mtl_blend_factor_to_vk(c.dst_alpha_factor);
        cb_att[i].alphaBlendOp        = mtl_blend_op_to_vk(c.alpha_blend_op);
        cb_att[i].colorWriteMask      = (c.mtl_pixel_format != 0)
                                            ? mtl_color_write_mask_to_vk(c.write_mask)
                                            : (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
    }

    VkPipelineColorBlendStateCreateInfo cb = {};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = ca_cnt;
    cb.pAttachments    = cb_att;

    VkDynamicState dyn_states[5] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE
    };
    VkPipelineDynamicStateCreateInfo dyn = {};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 5;
    dyn.pDynamicStates    = dyn_states;

    VkGraphicsPipelineCreateInfo gpci = {};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount          = stage_cnt;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pTessellationState  = has_tess_stages ? &ts : nullptr;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &dss;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = pso->pipeline_layout;
    gpci.renderPass          = vk_rp;
    gpci.subpass             = 0;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (ctx->vk.createGraphicsPipelines(ctx->device, ctx->pipeline_cache, 1, &gpci, nullptr, &pipe) == VK_SUCCESS) {
        std::lock_guard<std::mutex> lk(vars->mu);
        auto it = vars->map.find(vkey);
        if (it != vars->map.end()) {
            ctx->vk.destroyPipeline(ctx->device, pipe, nullptr);
            return it->second;
        }
        vars->map[vkey] = pipe;
    }
    return pipe;
}

/* =========================================================================
 * Live Vulkan Command Stream Recording (GFX + Blit/Transfer + Tessellation)
 * ========================================================================= */
struct StageBufferBinding {
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range  = VK_WHOLE_SIZE;
    VkDeviceSize buf_size = 0;
    uint64_t     device_address = 0;
};

struct StageBindings {
    StageBufferBinding  buffers[RDNA4_MAX_STAGE_BUFFERS]   = {};
    rdna4_vk_texture_t *textures[RDNA4_MAX_STAGE_TEXTURES] = {};
    rdna4_vk_sampler_t *samplers[RDNA4_MAX_STAGE_SAMPLERS] = {};
    bool                dirty = true;
    bool                full_dirty = true;
    uint32_t            offset_dirty_mask = 0;
};

static VkImageView get_render_attachment_view(rdna4_vk_ctx_t *ctx, FrameRingSlot &slot,
                                              rdna4_vk_texture_t *tex,
                                              uint32_t level, uint32_t slice) {
    if (!tex || tex->vk_image == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (level == 0 && slice == 0 &&
        tex->desc.mipmap_level_count <= 1 &&
        tex->desc.array_length <= 1 &&
        tex->desc.mtl_texture_type != 5 && /* Cube */
        tex->desc.mtl_texture_type != 6 && /* CubeArray */
        tex->desc.mtl_texture_type != 7) { /* 3D */
        return (tex->vk_attachment_view != VK_NULL_HANDLE) ? tex->vk_attachment_view : tex->vk_view;
    }

    VkImageViewCreateInfo ivci = {};
    ivci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image                           = tex->vk_image;
    ivci.viewType                        = (tex->vk_image_type == VK_IMAGE_TYPE_1D)
                                               ? VK_IMAGE_VIEW_TYPE_1D
                                               : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format                          = tex->vk_format;
    ivci.components                      = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                            VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    ivci.subresourceRange.aspectMask     = tex->vk_aspect;
    ivci.subresourceRange.baseMipLevel   = tex->base_mip + level;
    ivci.subresourceRange.levelCount     = 1;
    ivci.subresourceRange.baseArrayLayer = tex->base_slice + slice;
    ivci.subresourceRange.layerCount     = 1;

    VkImageView iv = VK_NULL_HANDLE;
    if (ctx->vk.createImageView(ctx->device, &ivci, nullptr, &iv) == VK_SUCCESS && iv != VK_NULL_HANDLE) {
        slot.transient_views.push_back(iv);
        return iv;
    }
    return (tex->vk_attachment_view != VK_NULL_HANDLE) ? tex->vk_attachment_view : tex->vk_view;
}

/* Double-buffered 64-bit descriptor-set signature cache (n48_drawcache pattern):
 * skips vkAllocateDescriptorSets + vkUpdateDescriptorSets + vkCmdBindDescriptorSets
 * when consecutive draws/dispatches have byte-identical resource bindings! */
struct DrawStageSigCache {
    static constexpr uint32_t kMaxWords = 256u;
    bool                  valid = false;
    uint32_t              cur = 0;
    uint32_t              len = 0;
    uint64_t              wb[2][kMaxWords];
    VkPipelineLayout      last_pipe_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout last_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet       last_set = VK_NULL_HANDLE;
    uint32_t              last_dyn_count = 0;
    uint32_t              last_dyn_offsets[16] = {};

    void reset() {
        valid            = false;
        len              = 0;
        last_pipe_layout = VK_NULL_HANDLE;
        last_set_layout  = VK_NULL_HANDLE;
        last_set         = VK_NULL_HANDLE;
        last_dyn_count   = 0;
    }
};

static void bind_stage_descriptors(rdna4_vk_ctx_t *ctx, uint32_t frame_idx, VkCommandBuffer cmd,
                                   VkPipelineBindPoint bind_point, VkPipelineLayout pipe_layout,
                                   uint32_t set_index, VkDescriptorSetLayout set_layout,
                                   const rdna4_vk_shader_t *sh, uint64_t dyn_mask,
                                   uint32_t dyn_count, const uint8_t *dyn_idx,
                                   uint32_t static_buf_mask,
                                   const StageBindings &sb,
                                   FrameRingSlot &slot, DrawStageSigCache *sig_cache) {
    const bool perf = perf_on();
    uint64_t t0 = 0;
    if (perf) {
        t0 = perf_now_ns();
        g_perf.desc_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (!sh || sh->num_bindings == 0 || set_layout == VK_NULL_HANDLE || pipe_layout == VK_NULL_HANDLE) {
        return;
    }

    uint32_t dyn_offsets[16] = {};
    for (uint32_t k = 0; k < dyn_count && k < 16u; k++) {
        const auto &b = sh->bindings[dyn_idx[k]];
        if (b.metal_index < RDNA4_MAX_STAGE_BUFFERS && sb.buffers[b.metal_index].buffer != VK_NULL_HANDLE) {
            uint64_t off  = sb.buffers[b.metal_index].offset;
            uint64_t base = off & ~0xFFFFFFFFULL;
            dyn_offsets[k] = static_cast<uint32_t>(off - base);
        } else {
            dyn_offsets[k] = 0u;
        }
    }

    /* Dynamic-offset-only fast path: when only low-32-bit offsets of explicit-range
     * dynamic SSBOs (e.g., setVertexBytes/setFragmentBytes) changed and no static SSBO
     * or __buffer_address_table is affected, skip sig_w[] construction + memcmp! */
    if (!sb.full_dirty && sig_cache && sig_cache->valid &&
        sig_cache->last_set != VK_NULL_HANDLE &&
        sig_cache->last_pipe_layout == pipe_layout &&
        sig_cache->last_set_layout == set_layout &&
        sh->table_bind_mask == 0 &&
        (sb.offset_dirty_mask & static_buf_mask) == 0) {
        const bool dyn_same = (dyn_count == 0) ||
                              (sig_cache->last_dyn_count == dyn_count &&
                               memcmp(sig_cache->last_dyn_offsets, dyn_offsets,
                                      dyn_count * sizeof(uint32_t)) == 0);
        if (!dyn_same) {
            const uint64_t wt0 = perf ? perf_now_ns() : 0;
            ctx->vk.cmdBindDescriptorSets(cmd, bind_point, pipe_layout, set_index, 1,
                                          &sig_cache->last_set, dyn_count, dyn_offsets);
            sig_cache->last_dyn_count = dyn_count;
            memcpy(sig_cache->last_dyn_offsets, dyn_offsets, dyn_count * sizeof(uint32_t));
            if (perf) g_perf.desc_write_ns.fetch_add(perf_now_ns() - wt0, std::memory_order_relaxed);
        }
        if (perf) {
            g_perf.desc_hits.fetch_add(1, std::memory_order_relaxed);
            g_perf.desc_ns.fetch_add(perf_now_ns() - t0, std::memory_order_relaxed);
        }
        return;
    }

    /* Build exact 64-bit binding signature into spare buffer (zero memcpy on miss!).
     * For VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC bindings, the low 32-bit offset is
     * passed via pDynamicOffsets so offset-only updates (setVertexBytes/setBufferOffset)
     * hit the cached VkDescriptorSet with zero allocate/update/pool-reset overhead! */
    bool sig_overflow = false;
    uint32_t sig_n = 0;
    uint64_t *sig_w = nullptr;
    if (sig_cache) {
        sig_w = sig_cache->wb[sig_cache->cur ^ 1u];
        sig_w[sig_n++] = reinterpret_cast<uintptr_t>(pipe_layout);
        sig_w[sig_n++] = reinterpret_cast<uintptr_t>(set_layout);
        for (uint32_t i = 0; i < sh->num_bindings && !sig_overflow; i++) {
            const auto &b = sh->bindings[i];
            if (b.kind == RDNA4_AIR_BIND_PUSH) continue;
            if (b.kind == RDNA4_AIR_BIND_BUFFER) {
                if ((i < 64u && (sh->table_bind_mask & (1ull << i))) || b.vk_binding == 640u) {
                    if (sig_n + 1u + RDNA4_MAX_STAGE_BUFFERS >= DrawStageSigCache::kMaxWords) {
                        sig_overflow = true;
                        break;
                    }
                    sig_w[sig_n++] = 0xA000000000000280ull;
                    for (uint32_t s = 0; s < RDNA4_MAX_STAGE_BUFFERS; s++) {
                        sig_w[sig_n++] = sb.buffers[s].device_address
                                             ? (sb.buffers[s].device_address + sb.buffers[s].offset)
                                             : 0ull;
                    }
                } else {
                    const bool is_dyn = (i < 64u && (dyn_mask & (1ull << i)) != 0);
                    if (sig_n + 4u >= DrawStageSigCache::kMaxWords) { sig_overflow = true; break; }
                    sig_w[sig_n++] = (1ull << 56) | (is_dyn ? (1ull << 48) : 0ull) | b.vk_binding;
                    if (b.metal_index < RDNA4_MAX_STAGE_BUFFERS && sb.buffers[b.metal_index].buffer != VK_NULL_HANDLE) {
                        const auto &sbb = sb.buffers[b.metal_index];
                        const uint64_t eff_len = (is_dyn && sbb.range == VK_WHOLE_SIZE && sbb.offset > 0 && sbb.buf_size > sbb.offset)
                                                     ? (sbb.buf_size - sbb.offset)
                                                     : sbb.range;
                        sig_w[sig_n++] = reinterpret_cast<uintptr_t>(sbb.buffer);
                        sig_w[sig_n++] = is_dyn ? (sbb.offset & ~0xFFFFFFFFULL) : sbb.offset;
                        sig_w[sig_n++] = eff_len;
                    } else {
                        sig_w[sig_n++] = 0ull;
                        sig_w[sig_n++] = 0ull;
                        sig_w[sig_n++] = 0ull;
                    }
                }
            } else if (b.kind == RDNA4_AIR_BIND_TEXTURE) {
                if (sig_n + 2u >= DrawStageSigCache::kMaxWords) { sig_overflow = true; break; }
                sig_w[sig_n++] = (2ull << 56) | (static_cast<uint64_t>(b.read_write ? 1u : 0u) << 32) | b.vk_binding;
                rdna4_vk_texture_t *t = (b.metal_index < RDNA4_MAX_STAGE_TEXTURES) ? sb.textures[b.metal_index] : nullptr;
                sig_w[sig_n++] = t ? reinterpret_cast<uintptr_t>(t->vk_view) : 0ull;
            } else if (b.kind == RDNA4_AIR_BIND_SAMPLER) {
                if (sig_n + 2u >= DrawStageSigCache::kMaxWords) { sig_overflow = true; break; }
                sig_w[sig_n++] = (3ull << 56) | b.vk_binding;
                rdna4_vk_sampler_t *s = (b.metal_index < RDNA4_MAX_STAGE_SAMPLERS) ? sb.samplers[b.metal_index] : nullptr;
                sig_w[sig_n++] = s ? reinterpret_cast<uintptr_t>(s->vk_sampler) : 0ull;
            }
        }
        if (!sig_overflow && sig_cache->valid && sig_cache->len == sig_n &&
            sig_cache->last_set != VK_NULL_HANDLE &&
            memcmp(sig_cache->wb[sig_cache->cur], sig_w, sig_n * sizeof(uint64_t)) == 0) {
            /* Descriptor set matches: only rebind if dynamic buffer offsets changed! */
            const bool dyn_same = (dyn_count == 0) ||
                                  (sig_cache->last_dyn_count == dyn_count &&
                                   memcmp(sig_cache->last_dyn_offsets, dyn_offsets,
                                          dyn_count * sizeof(uint32_t)) == 0);
            if (!dyn_same) {
                const uint64_t wt0 = perf ? perf_now_ns() : 0;
                ctx->vk.cmdBindDescriptorSets(cmd, bind_point, pipe_layout, set_index, 1,
                                              &sig_cache->last_set, dyn_count, dyn_offsets);
                sig_cache->last_dyn_count = dyn_count;
                memcpy(sig_cache->last_dyn_offsets, dyn_offsets, dyn_count * sizeof(uint32_t));
                if (perf) g_perf.desc_write_ns.fetch_add(perf_now_ns() - wt0, std::memory_order_relaxed);
            }
            if (perf) {
                g_perf.desc_hits.fetch_add(1, std::memory_order_relaxed);
                g_perf.desc_ns.fetch_add(perf_now_ns() - t0, std::memory_order_relaxed);
            }
            return;
        }
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (!rdna4_vk_ring_alloc_descriptor_slot(ctx, frame_idx, set_layout, &dset, nullptr) ||
        dset == VK_NULL_HANDLE) {
        if (sig_cache) sig_cache->reset();
        if (perf) g_perf.desc_ns.fetch_add(perf_now_ns() - t0, std::memory_order_relaxed);
        return;
    }

    VkWriteDescriptorSet   writes[RDNA4_AIR_MAX_BINDINGS];
    VkDescriptorBufferInfo buf_infos[RDNA4_AIR_MAX_BINDINGS];
    VkDescriptorImageInfo  img_infos[RDNA4_AIR_MAX_BINDINGS];
    uint32_t write_cnt = 0;

    for (uint32_t i = 0; i < sh->num_bindings && write_cnt < RDNA4_AIR_MAX_BINDINGS; i++) {
        const auto &b = sh->bindings[i];
        if (b.kind == RDNA4_AIR_BIND_PUSH) continue;

        VkWriteDescriptorSet &w = writes[write_cnt];
        memset(&w, 0, sizeof(w));
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = dset;
        w.dstBinding      = b.vk_binding;
        w.descriptorCount = 1;

        if (b.kind == RDNA4_AIR_BIND_BUFFER) {
            const bool is_dyn = (i < 64u && (dyn_mask & (1ull << i)) != 0);
            VkBuffer vbuf = VK_NULL_HANDLE;
            VkDeviceSize voff = 0;
            VkDeviceSize vlen = VK_WHOLE_SIZE;
            if ((i < 64u && (sh->table_bind_mask & (1ull << i))) || b.vk_binding == 640u) {
                constexpr size_t kAddrTableBytes = 64u * sizeof(uint64_t);
                uint64_t tbl_off = 0;
                void *tbl_ptr = nullptr;
                VkBuffer tbl_buf = VK_NULL_HANDLE;
                if (ensure_slot_addr_buf(ctx, frame_idx) && slot.addr_buffer != VK_NULL_HANDLE) {
                    size_t off = align_up(slot.addr_cursor, 256u);
                    if (off + kAddrTableBytes <= slot.addr_capacity) {
                        slot.addr_cursor = off + kAddrTableBytes;
                        tbl_off = off;
                        tbl_ptr = slot.addr_mapped + off;
                        tbl_buf = slot.addr_buffer;
                    }
                }
                if (tbl_buf == VK_NULL_HANDLE &&
                    ensure_slot_ubo(ctx, frame_idx) &&
                    slot.ubo_buffer != VK_NULL_HANDLE &&
                    rdna4_vk_ring_alloc_ubo(ctx, frame_idx, kAddrTableBytes, 256, &tbl_off, &tbl_ptr) &&
                    tbl_ptr) {
                    tbl_buf = slot.ubo_buffer;
                }
                if (tbl_buf != VK_NULL_HANDLE && tbl_ptr) {
                    uint64_t *addrs = static_cast<uint64_t *>(tbl_ptr);
                    memset(addrs, 0, kAddrTableBytes);
                    for (uint32_t s = 0; s < RDNA4_MAX_STAGE_BUFFERS; s++) {
                        if (sb.buffers[s].device_address != 0) {
                            addrs[s] = sb.buffers[s].device_address + sb.buffers[s].offset;
                        }
                    }
                    vbuf = tbl_buf;
                    voff = tbl_off;
                    vlen = kAddrTableBytes;
                }
            } else if (b.metal_index < RDNA4_MAX_STAGE_BUFFERS && sb.buffers[b.metal_index].buffer != VK_NULL_HANDLE) {
                const auto &sbb = sb.buffers[b.metal_index];
                vbuf = sbb.buffer;
                voff = is_dyn ? (sbb.offset & ~0xFFFFFFFFULL) : sbb.offset;
                vlen = (is_dyn && sbb.range == VK_WHOLE_SIZE && sbb.offset > 0 && sbb.buf_size > sbb.offset)
                           ? (sbb.buf_size - sbb.offset)
                           : sbb.range;
            } else if (ensure_slot_ubo(ctx, frame_idx) && slot.ubo_buffer != VK_NULL_HANDLE) {
                vbuf = slot.ubo_buffer;
                voff = 0;
                vlen = 256;
            }
            if (vbuf == VK_NULL_HANDLE) continue;
            buf_infos[write_cnt] = {vbuf, voff, vlen};
            w.descriptorType     = is_dyn ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                                          : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo        = &buf_infos[write_cnt];
            write_cnt++;
        } else if (b.kind == RDNA4_AIR_BIND_TEXTURE) {
            if (b.metal_index >= RDNA4_MAX_STAGE_TEXTURES) continue;
            rdna4_vk_texture_t *tex = sb.textures[b.metal_index];
            if (!tex || tex->vk_view == VK_NULL_HANDLE) continue;
            img_infos[write_cnt].sampler     = VK_NULL_HANDLE;
            img_infos[write_cnt].imageView   = tex->vk_view;
            img_infos[write_cnt].imageLayout = b.read_write ? VK_IMAGE_LAYOUT_GENERAL
                                                            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            w.descriptorType = b.read_write ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                            : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            w.pImageInfo     = &img_infos[write_cnt];
            write_cnt++;
        } else if (b.kind == RDNA4_AIR_BIND_SAMPLER) {
            if (b.metal_index >= RDNA4_MAX_STAGE_SAMPLERS) continue;
            rdna4_vk_sampler_t *smp = sb.samplers[b.metal_index];
            if (!smp || smp->vk_sampler == VK_NULL_HANDLE) continue;
            img_infos[write_cnt].sampler     = smp->vk_sampler;
            img_infos[write_cnt].imageView   = VK_NULL_HANDLE;
            img_infos[write_cnt].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w.pImageInfo     = &img_infos[write_cnt];
            write_cnt++;
        }
    }

    {
        const uint64_t wt0 = perf ? perf_now_ns() : 0;
        if (write_cnt > 0) {
            ctx->vk.updateDescriptorSets(ctx->device, write_cnt, writes, 0, nullptr);
        }
        ctx->vk.cmdBindDescriptorSets(cmd, bind_point, pipe_layout, set_index, 1, &dset,
                                      dyn_count, dyn_count ? dyn_offsets : nullptr);
        if (perf) g_perf.desc_write_ns.fetch_add(perf_now_ns() - wt0, std::memory_order_relaxed);
    }

    if (sig_cache) {
        if (!sig_overflow) {
            sig_cache->cur ^= 1u;
            sig_cache->len              = sig_n;
            sig_cache->last_pipe_layout = pipe_layout;
            sig_cache->last_set_layout  = set_layout;
            sig_cache->last_set         = dset;
            sig_cache->last_dyn_count   = dyn_count;
            if (dyn_count > 0) {
                memcpy(sig_cache->last_dyn_offsets, dyn_offsets, dyn_count * sizeof(uint32_t));
            }
            sig_cache->valid            = true;
        } else {
            sig_cache->reset();
        }
    }
    if (perf) {
        const uint64_t dt = perf_now_ns() - t0;
        g_perf.desc_ns.fetch_add(dt, std::memory_order_relaxed);
        g_perf.desc_miss_ns.fetch_add(dt, std::memory_order_relaxed);
    }
}

static bool is_rp_attachment_tex(const rdna4_cmd_render_pass_t &rp, const rdna4_vk_texture_t *tex) {
    if (!tex) return false;
    for (uint32_t c = 0; c < rp.color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
        if (rp.colors[c].texture == tex || rp.colors[c].resolve_texture == tex) return true;
    }
    if (rp.depth.texture == tex || rp.depth.resolve_texture == tex || rp.stencil.texture == tex) return true;
    return false;
}

static bool can_coalesce_render_passes(const rdna4_vk_ctx_t *ctx,
                                       const rdna4_submit_batch_t *batch, uint32_t next_begin_idx,
                                       const rdna4_cmd_render_pass_t &cur_rp,
                                       const rdna4_cmd_render_pass_t &next_rp) {
    if (cur_rp.render_width != next_rp.render_width ||
        cur_rp.render_height != next_rp.render_height ||
        cur_rp.sample_count != next_rp.sample_count ||
        cur_rp.color_count != next_rp.color_count) {
        return false;
    }
    const bool can_clear_in_pass = (ctx && ctx->vk.cmdClearAttachments != nullptr);
    for (uint32_t c = 0; c < cur_rp.color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
        const auto &a = cur_rp.colors[c];
        const auto &b = next_rp.colors[c];
        if (a.texture != b.texture || a.level != b.level || a.slice != b.slice) return false;
        if (a.resolve_texture != nullptr || b.resolve_texture != nullptr) return false;
        if (a.store_action == RDNA4_STORE_MULTISAMPLE_RESOLVE || a.store_action != b.store_action) return false;
        if (b.texture && b.load_action == RDNA4_LOAD_CLEAR && !can_clear_in_pass) return false;
        if (a.texture && a.texture->desc.iosurface_ref && !a.texture->ios_zero_copy_linear) return false;
    }
    if (cur_rp.depth.texture != next_rp.depth.texture ||
        cur_rp.depth.level != next_rp.depth.level ||
        cur_rp.depth.slice != next_rp.depth.slice ||
        cur_rp.depth.resolve_texture != nullptr || next_rp.depth.resolve_texture != nullptr ||
        cur_rp.depth.store_action != next_rp.depth.store_action ||
        (next_rp.depth.texture && next_rp.depth.load_action == RDNA4_LOAD_CLEAR && !can_clear_in_pass)) {
        return false;
    }
    if (cur_rp.stencil.texture != next_rp.stencil.texture ||
        cur_rp.stencil.level != next_rp.stencil.level ||
        cur_rp.stencil.slice != next_rp.stencil.slice ||
        cur_rp.stencil.resolve_texture != nullptr || next_rp.stencil.resolve_texture != nullptr ||
        cur_rp.stencil.store_action != next_rp.stencil.store_action ||
        (next_rp.stencil.texture && next_rp.stencil.load_action == RDNA4_LOAD_CLEAR && !can_clear_in_pass)) {
        return false;
    }
    /* Ensure no sampled texture inside the merged pass requires a pre-pass layout transition
     * or IOSurface upload (which must execute outside VkRenderPass). */
    if (!batch->no_texture_binds) {
        for (uint32_t j = next_begin_idx + 1; j < batch->packet_count; j++) {
            uint32_t op = batch->packets[j].opcode;
            if (op == RDNA4_CMD_END_RENDER_PASS) break;
            if (op == RDNA4_CMD_BIND_VERTEX_TEXTURE || op == RDNA4_CMD_BIND_FRAGMENT_TEXTURE) {
                auto *stex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(batch->packets[j].p0));
                if (stex && stex->vk_image != VK_NULL_HANDLE) {
                    if (is_rp_attachment_tex(cur_rp, stex)) return false;
                    if (stex->desc.iosurface_ref && !stex->ios_zero_copy_linear) return false;
                    if (stex->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) return false;
                }
            }
        }
    }
    return true;
}

/* Emit in-pass vkCmdClearAttachments for a coalesced LOAD_CLEAR render pass.
 * Per Vulkan 18.2, vkCmdClearAttachments executes in rasterization order against prior
 * draws in the subpass and ignores dynamic scissor/depth/blend state. */
static void emit_coalesced_rp_clears(rdna4_vk_ctx_t *ctx, VkCommandBuffer cmd,
                                     const rdna4_cmd_render_pass_t &next_rp) {
    if (!ctx || !ctx->vk.cmdClearAttachments) return;
    VkClearAttachment clear_atts[RDNA4_MAX_COLOR_ATTACHMENTS + 1] = {};
    uint32_t clear_cnt = 0;

    for (uint32_t c = 0; c < next_rp.color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
        if (next_rp.colors[c].texture && next_rp.colors[c].load_action == RDNA4_LOAD_CLEAR) {
            VkClearAttachment &ca = clear_atts[clear_cnt++];
            ca.aspectMask                = VK_IMAGE_ASPECT_COLOR_BIT;
            ca.colorAttachment           = c;
            ca.clearValue.color.float32[0] = static_cast<float>(next_rp.colors[c].clear_color[0]);
            ca.clearValue.color.float32[1] = static_cast<float>(next_rp.colors[c].clear_color[1]);
            ca.clearValue.color.float32[2] = static_cast<float>(next_rp.colors[c].clear_color[2]);
            ca.clearValue.color.float32[3] = static_cast<float>(next_rp.colors[c].clear_color[3]);
        }
    }

    rdna4_vk_texture_t *ds_tex = next_rp.depth.texture ? next_rp.depth.texture : next_rp.stencil.texture;
    if (ds_tex) {
        VkImageAspectFlags ds_mask = 0;
        if (next_rp.depth.texture && next_rp.depth.load_action == RDNA4_LOAD_CLEAR) {
            ds_mask |= (ds_tex->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT);
        }
        if (next_rp.stencil.texture && next_rp.stencil.load_action == RDNA4_LOAD_CLEAR) {
            ds_mask |= (ds_tex->vk_aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
        }
        if (ds_mask != 0) {
            VkClearAttachment &da = clear_atts[clear_cnt++];
            da.aspectMask                  = ds_mask;
            da.colorAttachment             = 0;
            da.clearValue.depthStencil.depth   = static_cast<float>(next_rp.depth.clear_depth);
            da.clearValue.depthStencil.stencil = next_rp.stencil.clear_stencil;
        }
    }

    if (clear_cnt > 0) {
        VkClearRect rect = {};
        rect.rect.offset      = {0, 0};
        rect.rect.extent      = {next_rp.render_width ? next_rp.render_width : 1u,
                                 next_rp.render_height ? next_rp.render_height : 1u};
        rect.baseArrayLayer   = 0;
        rect.layerCount       = 1;
        ctx->vk.cmdClearAttachments(cmd, clear_cnt, clear_atts, 1, &rect);
    }
}

static void record_vk_batch(rdna4_vk_ctx_t *ctx, uint32_t frame_idx,
                            const rdna4_submit_batch_t *batch,
                            uint64_t ubo_base_offset,
                            uint64_t submit_ticket) {
    const bool perf = perf_on();
    uint64_t perf_t0 = 0;
    if (perf) {
        perf_t0 = perf_now_ns();
        g_perf.record_calls.fetch_add(1, std::memory_order_relaxed);
        g_perf.packets.fetch_add(batch->packet_count, std::memory_order_relaxed);
    }
    FrameRingSlot &slot = ctx->frames[frame_idx];
    VkCommandBuffer cmd = slot.gfx_cmd_buf;

    VkCommandBufferBeginInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ctx->vk.beginCommandBuffer(cmd, &bi);

    slot.ts_written = false;
    if (ctx->has_timestamps && slot.ts_query_pool != VK_NULL_HANDLE) {
        ctx->vk.cmdResetQueryPool(cmd, slot.ts_query_pool, 0, 2);
        ctx->vk.cmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.ts_query_pool, 0);
        slot.ts_written = true;
    }

    rdna4_vk_render_pso_t *cur_rpso = nullptr;
    rdna4_vk_compute_pso_t *cur_cpso = nullptr;
    rdna4_vk_depth_stencil_desc_t cur_ds = {};
    bool has_cur_ds = false;
    uint32_t cur_cull = RDNA4_CULL_NONE;
    uint32_t cur_winding = RDNA4_WINDING_CW;
    uint32_t cur_provoking = RDNA4_PROVOKING_FIRST;
    bool cur_prim_restart = false;
    bool cur_depth_clamp = false;
    bool cur_depth_bias = false;
    VkRenderPass cur_vk_rp = VK_NULL_HANDLE;
    uint64_t cur_rp_hash = 0;
    uint64_t prev_rp_hash = 0;
    const rdna4_cmd_render_pass_t *active_rp = nullptr;
    VkFramebuffer cur_fb = VK_NULL_HANDLE;
    bool in_render_pass = false;
    VkPipeline bound_gfx_pipe = VK_NULL_HANDLE;
    VkPipelineLayout bound_gfx_layout = VK_NULL_HANDLE;
    uint32_t last_draw_prim = UINT32_MAX;
    bool pipe_state_dirty = true;
    bool bindless_gfx_bound = false;
    bool bindless_cs_bound = false;

    /* Per-draw redundancy cache (n48_drawcache pattern: descriptor sig + dynamic state + VB/IB + PSO variant) */
    DrawStageSigCache vs_sig, fs_sig, cs_sig;
    bool vp_valid = false, sc_valid = false, bias_valid = false, blend_valid = false, sref_valid = false;
    VkViewport last_vp = {};
    VkRect2D   last_sc = {};
    float      last_bias[3] = {};
    float      last_blend[4] = {};
    uint32_t   last_sref[2] = {};
    uint32_t   vb_valid_mask = 0;
    VkBuffer   last_vb[RDNA4_MAX_STAGE_BUFFERS] = {};
    VkDeviceSize last_voff[RDNA4_MAX_STAGE_BUFFERS] = {};
    bool       ib_valid = false;
    VkBuffer   last_ib = VK_NULL_HANDLE;
    VkDeviceSize last_ioff = 0;
    VkIndexType  last_itype = VK_INDEX_TYPE_UINT16;
    rdna4_vk_render_pso_t *pc_pso = nullptr;
    PipelineVariantKey pc_key = {};
    VkPipeline pc_pipe = VK_NULL_HANDLE;

    StageBindings vs_bind;
    StageBindings fs_bind;
    StageBindings cs_bind;
    bool pending_transfer_write = false;
    bool pending_compute_write  = false;

    /* Hoist inline-UBO slot check once per batch instead of per set*Bytes packet */
    if (batch->inline_data_size > 0) {
        (void)ensure_slot_ubo(ctx, frame_idx);
    }

    auto emit_pending_mem_barrier = [&](VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
        if (!pending_transfer_write && !pending_compute_write) return;
        VkPipelineStageFlags src_stage = 0;
        VkAccessFlags src_access = 0;
        if (pending_transfer_write) {
            src_stage  |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            src_access |= VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        if (pending_compute_write) {
            src_stage  |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            src_access |= VK_ACCESS_SHADER_WRITE_BIT;
        }
        VkMemoryBarrier mb = {};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src_access;
        mb.dstAccessMask = dst_access;
        ctx->vk.cmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        pending_transfer_write = false;
        pending_compute_write  = false;
    };

    /* Pre-pass helper: DMA-upload any dirty Managed VRAM twin buffers referenced in upcoming packets */
    auto sync_dirty_twin_buf = [&](rdna4_vk_buffer_t *vb) {
        if (!vb) return;
        if (submit_ticket > vb->last_submit_ticket) vb->last_submit_ticket = submit_ticket;
        if (!in_render_pass && vb->has_vram_twin && vb->needs_staging_sync &&
            vb->vk_staging_buffer != VK_NULL_HANDLE && vb->vk_buffer != VK_NULL_HANDLE &&
            vb->dirty_end > vb->dirty_start) {
            VkBufferCopy bc = {vb->dirty_start, vb->dirty_start, vb->dirty_end - vb->dirty_start};
            ctx->vk.cmdCopyBuffer(cmd, vb->vk_staging_buffer, vb->vk_buffer, 1, &bc);
            vb->needs_staging_sync = false;
            vb->dirty_start = 0;
            vb->dirty_end   = 0;
            pending_transfer_write = true;
        }
    };

    /* Pre-pass helper: GPU-copy Path (b) / >= 4 MiB VRAM shadow IOSurface if CPU seed changed */
    auto sync_iosurface_upload_if_needed = [&](rdna4_vk_texture_t *tex) {
        if (!tex) return;
        if (submit_ticket > tex->last_submit_ticket) tex->last_submit_ticket = submit_ticket;
        if (in_render_pass || !tex->desc.iosurface_ref || tex->ios_zero_copy_linear ||
            tex->ios_import_buf == VK_NULL_HANDLE || tex->vk_image == VK_NULL_HANDLE) return;
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(tex->desc.iosurface_ref);
        uint32_t cur_seed = IOSurfaceGetSeed(surf);
        bool need_up = (cur_seed != tex->ios_last_seed) || (tex->current_layout == VK_IMAGE_LAYOUT_UNDEFINED);
        if (tex->ios_has_vram_shadow) {
            rdna4_ios_shadow_note_touch(ctx, tex->desc.iosurface_id, tex->ios_import_size,
                                        cur_seed != tex->ios_last_seed);
        }
        if (!need_up) return;
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        uint32_t row_len = (tex->ios_bpr > 0 && bpp > 0) ? (tex->ios_bpr / bpp) : 0u;
        emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect, 0, 1, 0, 1,
                                     tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy bic = {};
        bic.bufferOffset                = 0;
        bic.bufferRowLength             = row_len;
        bic.bufferImageHeight           = 0;
        bic.imageSubresource            = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent                 = {tex->desc.width ? tex->desc.width : 1,
                                           tex->desc.height ? tex->desc.height : 1, 1};
        ctx->vk.cmdCopyBufferToImage(cmd, tex->ios_import_buf, tex->vk_image,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        tex->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        tex->ios_last_seed  = cur_seed;
        pending_transfer_write = true;
    };

    /* Post-pass helper: GPU-copy rendered VRAM texture back into host-imported IOSurface buffer */
    auto sync_iosurface_writeback = [&](rdna4_vk_texture_t *tex) {
        if (!tex || in_render_pass || !tex->desc.iosurface_ref || tex->ios_zero_copy_linear ||
            tex->ios_import_buf == VK_NULL_HANDLE || tex->vk_image == VK_NULL_HANDLE) return;
        uint32_t bpp = rdna4_mtl_pixel_format_bpp(tex->desc.mtl_pixel_format);
        uint32_t row_len = (tex->ios_bpr > 0 && bpp > 0) ? (tex->ios_bpr / bpp) : 0u;
        emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect, 0, 1, 0, 1,
                                     tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy bic = {};
        bic.bufferOffset                = 0;
        bic.bufferRowLength             = row_len;
        bic.bufferImageHeight           = 0;
        bic.imageSubresource            = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent                 = {tex->desc.width ? tex->desc.width : 1,
                                           tex->desc.height ? tex->desc.height : 1, 1};
        ctx->vk.cmdCopyImageToBuffer(cmd, tex->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     tex->ios_import_buf, 1, &bic);
        tex->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pending_transfer_write = true;
    };

    /* Pre-scan batch for dirty Managed VRAM twin buffers BEFORE any render pass begins
     * (vkCmdCopyBuffer is illegal inside VkRenderPass!). Guarded on managed_twin_active
     * so non-Managed workloads skip the full O(N) pre-scan with zero overhead. */
    if (ctx->managed_twin_active.load(std::memory_order_acquire)) {
        for (uint32_t i = 0; i < batch->packet_count; i++) {
            const rdna4_cmd_packet_t &p = batch->packets[i];
            if ((p.opcode == RDNA4_CMD_BIND_VERTEX_BUFFER ||
                 p.opcode == RDNA4_CMD_BIND_FRAGMENT_BUFFER ||
                 p.opcode == RDNA4_CMD_BIND_COMPUTE_BUFFER) && p.u1 == 0u && p.p0 != 0) {
                sync_dirty_twin_buf(reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(p.p0)));
            } else if ((p.opcode == RDNA4_CMD_DRAW_INDEXED || p.opcode == RDNA4_CMD_DRAW_INDEXED_PATCHES ||
                        p.opcode == RDNA4_CMD_DRAW_INDEXED_INDIRECT) && p.p3 != 0) {
                sync_dirty_twin_buf(reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(p.p3)));
            } else if (p.opcode == RDNA4_CMD_DRAW_INDIRECT && p.p0 != 0) {
                sync_dirty_twin_buf(reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(p.p0)));
            } else if ((p.opcode == RDNA4_CMD_BLIT_COPY_BUF_TO_BUF || p.opcode == RDNA4_CMD_BLIT_COPY_BUF_TO_TEX) && p.p0 != 0) {
                sync_dirty_twin_buf(reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(p.p0)));
            }
        }
    }

    auto apply_stage_buf_pkt = [&](StageBindings &sb, const rdna4_cmd_packet_t &pkt) {
        if (pkt.u0 >= RDNA4_MAX_STAGE_BUFFERS) return;
        StageBufferBinding &b = sb.buffers[pkt.u0];
        const StageBufferBinding prev = b;
        if (pkt.u1 == 1u) {
            /* offset-only update: keep existing range (VK_WHOLE_SIZE or inline slice size) */
            b.offset = pkt.p1;
        } else if (pkt.u1 == 2u) {
            /* inline set*Bytes UBO ring slice */
            if (__builtin_expect(slot.ubo_buffer == VK_NULL_HANDLE, 0)) {
                (void)ensure_slot_ubo(ctx, frame_idx);
            }
            b.buffer         = slot.ubo_buffer;
            b.offset         = ubo_base_offset + pkt.p1;
            b.range          = pkt.p2 ? pkt.p2 : 256u;
            b.buf_size       = slot.ubo_capacity;
            b.device_address = slot.ubo_device_address;
        } else {
            auto *vb = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
            if (vb && submit_ticket > vb->last_submit_ticket) vb->last_submit_ticket = submit_ticket;
            b.buffer         = (vb && vb->vk_buffer != VK_NULL_HANDLE) ? vb->vk_buffer : VK_NULL_HANDLE;
            b.offset         = pkt.p1;
            b.range          = VK_WHOLE_SIZE;
            b.buf_size       = vb ? vb->size : 0;
            b.device_address = (vb && vb->vk_buffer != VK_NULL_HANDLE) ? vb->device_address : 0;
        }
        if (b.buffer == prev.buffer && b.offset == prev.offset && b.range == prev.range &&
            b.buf_size == prev.buf_size && b.device_address == prev.device_address) {
            return;
        }
        sb.dirty = true;
        /* Only take offset-only fast path when range is explicit (not VK_WHOLE_SIZE, which
         * clamps effective descriptor length to buf_size - offset) and high 32 bits match. */
        if (b.buffer == prev.buffer && b.range == prev.range && b.range != VK_WHOLE_SIZE &&
            b.buf_size == prev.buf_size && b.device_address == prev.device_address &&
            (b.offset & ~0xFFFFFFFFULL) == (prev.offset & ~0xFFFFFFFFULL)) {
            sb.offset_dirty_mask |= (1u << pkt.u0);
        } else {
            sb.full_dirty = true;
        }
    };

    for (uint32_t i = 0; i < batch->packet_count; i++) {
        const rdna4_cmd_packet_t &pkt = batch->packets[i];
        const uint64_t pkt_t0 = perf ? perf_now_ns() : 0;
        switch (pkt.opcode) {
        case RDNA4_CMD_BEGIN_RENDER_PASS: {
            if (pkt.u0 >= batch->render_pass_count) break;
            emit_pending_mem_barrier(
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            const rdna4_cmd_render_pass_t &rp = batch->render_passes[pkt.u0];
            cur_vk_rp = get_or_create_render_pass(ctx, &rp, &cur_rp_hash);
            if (!cur_vk_rp) break;

            /* Pre-pass image layout transitions (must happen OUTSIDE VkRenderPass):
             * 1. Attachments with LOAD action -> attachment optimal
             * 2. Textures bound for sampling inside this render pass -> SHADER_READ_ONLY_OPTIMAL */
            for (uint32_t c = 0; c < rp.color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
                rdna4_vk_texture_t *ct = rp.colors[c].texture;
                if (ct && ct->vk_image != VK_NULL_HANDLE &&
                    rp.colors[c].load_action == RDNA4_LOAD_LOAD &&
                    ct->current_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    emit_image_layout_transition(ctx, cmd, ct->vk_image, ct->vk_aspect,
                                                 0, ct->desc.mipmap_level_count ? ct->desc.mipmap_level_count : 1,
                                                 0, ct->desc.array_length ? ct->desc.array_length : 1,
                                                 ct->current_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                    ct->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
            }
            rdna4_vk_texture_t *ds_tex = rp.depth.texture ? rp.depth.texture : rp.stencil.texture;
            if (ds_tex && ds_tex->vk_image != VK_NULL_HANDLE) {
                bool ds_loads = (rp.depth.texture && rp.depth.load_action == RDNA4_LOAD_LOAD) ||
                                (rp.stencil.texture && rp.stencil.load_action == RDNA4_LOAD_LOAD);
                if (ds_loads && ds_tex->current_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    emit_image_layout_transition(ctx, cmd, ds_tex->vk_image, ds_tex->vk_aspect,
                                                 0, ds_tex->desc.mipmap_level_count ? ds_tex->desc.mipmap_level_count : 1,
                                                 0, ds_tex->desc.array_length ? ds_tex->desc.array_length : 1,
                                                 ds_tex->current_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                    ds_tex->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                }
            }
            if (!batch->no_texture_binds) {
                for (uint32_t j = i + 1; j < batch->packet_count; j++) {
                    uint32_t op = batch->packets[j].opcode;
                    if (op == RDNA4_CMD_END_RENDER_PASS) break;
                    if (op == RDNA4_CMD_BIND_VERTEX_TEXTURE || op == RDNA4_CMD_BIND_FRAGMENT_TEXTURE) {
                        auto *stex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(batch->packets[j].p0));
                        if (stex && stex->vk_image != VK_NULL_HANDLE && !is_rp_attachment_tex(rp, stex)) {
                            sync_iosurface_upload_if_needed(stex);
                            if (stex->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                                uint32_t layers = stex->desc.array_length ? stex->desc.array_length : 1;
                                if (stex->desc.mtl_texture_type == 5) layers = 6;
                                else if (stex->desc.mtl_texture_type == 6) layers *= 6;
                                emit_image_layout_transition(ctx, cmd, stex->vk_image, stex->vk_aspect,
                                                             0, stex->desc.mipmap_level_count ? stex->desc.mipmap_level_count : 1,
                                                             0, layers,
                                                             stex->current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                                stex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            }
                        }
                    }
                }
            }

            const size_t transient_views_before = slot.transient_views.size();
            VkImageView views[RDNA4_MAX_COLOR_ATTACHMENTS * 2 + 1] = {};
            VkClearValue clears[RDNA4_MAX_COLOR_ATTACHMENTS * 2 + 1] = {};
            uint32_t vcnt = 0;
            for (uint32_t c = 0; c < rp.color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
                if (rp.colors[c].texture) {
                    VkImageView cv = get_render_attachment_view(ctx, slot, rp.colors[c].texture,
                                                                rp.colors[c].level, rp.colors[c].slice);
                    if (cv == VK_NULL_HANDLE) continue;
                    clears[vcnt].color.float32[0] = static_cast<float>(rp.colors[c].clear_color[0]);
                    clears[vcnt].color.float32[1] = static_cast<float>(rp.colors[c].clear_color[1]);
                    clears[vcnt].color.float32[2] = static_cast<float>(rp.colors[c].clear_color[2]);
                    clears[vcnt].color.float32[3] = static_cast<float>(rp.colors[c].clear_color[3]);
                    views[vcnt++] = cv;
                    if (rp.colors[c].resolve_texture && rp.colors[c].texture->desc.sample_count > 1) {
                        VkImageView rv = get_render_attachment_view(ctx, slot, rp.colors[c].resolve_texture, 0, 0);
                        if (rv != VK_NULL_HANDLE) {
                            views[vcnt++] = rv;
                        }
                    }
                }
            }
            if (ds_tex) {
                uint32_t ds_level = rp.depth.texture ? rp.depth.level : rp.stencil.level;
                uint32_t ds_slice = rp.depth.texture ? rp.depth.slice : rp.stencil.slice;
                VkImageView dv = get_render_attachment_view(ctx, slot, ds_tex, ds_level, ds_slice);
                if (dv != VK_NULL_HANDLE) {
                    clears[vcnt].depthStencil.depth   = static_cast<float>(rp.depth.clear_depth);
                    clears[vcnt].depthStencil.stencil = rp.stencil.clear_stencil;
                    views[vcnt++] = dv;
                }
            }
            if (vcnt == 0) break;

            const uint32_t fb_w = rp.render_width ? rp.render_width : 1;
            const uint32_t fb_h = rp.render_height ? rp.render_height : 1;
            const bool cacheable_fb = (slot.transient_views.size() == transient_views_before);
            cur_fb = VK_NULL_HANDLE;
            if (cacheable_fb) {
                std::lock_guard<std::mutex> lk(ctx->fb_cache_mu);
                for (const auto &e : ctx->fb_cache) {
                    if (e.rp == cur_vk_rp && e.width == fb_w && e.height == fb_h &&
                        e.view_count == vcnt &&
                        memcmp(e.views, views, vcnt * sizeof(VkImageView)) == 0) {
                        cur_fb = e.fb;
                        break;
                    }
                }
            }
            if (cur_fb == VK_NULL_HANDLE) {
                VkFramebufferCreateInfo fbci = {};
                fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                fbci.renderPass      = cur_vk_rp;
                fbci.attachmentCount = vcnt;
                fbci.pAttachments    = views;
                fbci.width           = fb_w;
                fbci.height          = fb_h;
                fbci.layers          = 1;
                if (ctx->vk.createFramebuffer(ctx->device, &fbci, nullptr, &cur_fb) == VK_SUCCESS) {
                    if (cacheable_fb) {
                        std::lock_guard<std::mutex> lk(ctx->fb_cache_mu);
                        if (ctx->fb_cache.size() >= 64u) {
                            if (ctx->fb_cache[0].fb != VK_NULL_HANDLE) {
                                /* Defer destroy until current slot's fence retires (zero GPU-in-flight UAF!) */
                                slot.transient_framebuffers.push_back(ctx->fb_cache[0].fb);
                            }
                            ctx->fb_cache.erase(ctx->fb_cache.begin());
                        }
                        rdna4_vk_ctx_t::FbCacheEntry entry = {};
                        entry.rp         = cur_vk_rp;
                        entry.width      = fb_w;
                        entry.height     = fb_h;
                        entry.view_count = vcnt;
                        memcpy(entry.views, views, vcnt * sizeof(VkImageView));
                        entry.fb         = cur_fb;
                        ctx->fb_cache.push_back(entry);
                    } else {
                        slot.transient_framebuffers.push_back(cur_fb);
                    }
                }
            }
            if (cur_fb != VK_NULL_HANDLE) {
                VkRenderPassBeginInfo rpbi = {};
                rpbi.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
                rpbi.renderPass      = cur_vk_rp;
                rpbi.framebuffer     = cur_fb;
                rpbi.renderArea      = {{0, 0}, {fb_w, fb_h}};
                rpbi.clearValueCount = vcnt;
                rpbi.pClearValues    = clears;
                ctx->vk.cmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
                in_render_pass = true;
                active_rp = &rp;
                /* Vulkan primary CB state (pipeline, descriptor sets, dynamic state, VB/IB)
                 * persists across render pass boundaries; only mark pipeline variant dirty
                 * when the VkRenderPass compatibility hash changed! */
                if (cur_rp_hash != prev_rp_hash) {
                    pipe_state_dirty = true;
                    prev_rp_hash = cur_rp_hash;
                }
            }
            break;
        }
        case RDNA4_CMD_END_RENDER_PASS: {
            if (in_render_pass) {
                /* Render-pass coalescing across batched CBs: keep VkRenderPass open when the
                 * very next packet opens a compatible render pass on the same attachments
                 * (using in-pass vkCmdClearAttachments for LOAD_CLEAR passes!). */
                if (active_rp && !pending_transfer_write && !pending_compute_write &&
                    (i + 1u) < batch->packet_count &&
                    batch->packets[i + 1u].opcode == RDNA4_CMD_BEGIN_RENDER_PASS &&
                    batch->packets[i + 1u].u0 < batch->render_pass_count &&
                    can_coalesce_render_passes(ctx, batch, i + 1u, *active_rp,
                                               batch->render_passes[batch->packets[i + 1u].u0])) {
                    const rdna4_cmd_render_pass_t &next_rp = batch->render_passes[batch->packets[i + 1u].u0];
                    emit_coalesced_rp_clears(ctx, cmd, next_rp);
                    active_rp = &next_rp;
                    i++; /* skip the immediately following RDNA4_CMD_BEGIN_RENDER_PASS */
                    break;
                }
                ctx->vk.cmdEndRenderPass(cmd);
                in_render_pass = false;
                if (active_rp) {
                    for (uint32_t c = 0; c < active_rp->color_count && c < RDNA4_MAX_COLOR_ATTACHMENTS; c++) {
                        if (active_rp->colors[c].texture) {
                            auto *ct = active_rp->colors[c].texture;
                            if (submit_ticket > ct->last_submit_ticket) ct->last_submit_ticket = submit_ticket;
                            ct->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            sync_iosurface_writeback(ct);
                        }
                        if (active_rp->colors[c].resolve_texture && active_rp->colors[c].texture &&
                            active_rp->colors[c].texture->desc.sample_count > 1) {
                            auto *rt = active_rp->colors[c].resolve_texture;
                            if (submit_ticket > rt->last_submit_ticket) rt->last_submit_ticket = submit_ticket;
                            rt->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            sync_iosurface_writeback(rt);
                        }
                    }
                    rdna4_vk_texture_t *ds_tex = active_rp->depth.texture ? active_rp->depth.texture : active_rp->stencil.texture;
                    if (ds_tex) {
                        if (submit_ticket > ds_tex->last_submit_ticket) ds_tex->last_submit_ticket = submit_ticket;
                        ds_tex->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    }
                }
                active_rp = nullptr;
            }
            break;
        }
        case RDNA4_CMD_SET_RENDER_PSO: {
            auto *next_pso = reinterpret_cast<rdna4_vk_render_pso_t *>(static_cast<uintptr_t>(pkt.p0));
            if (next_pso != cur_rpso) {
                cur_rpso = next_pso;
                pipe_state_dirty = true;
            }
            break;
        }
        case RDNA4_CMD_SET_DEPTH_STENCIL:
            if (pkt.p0) {
                const auto *next_ds = reinterpret_cast<const rdna4_vk_depth_stencil_desc_t *>(static_cast<uintptr_t>(pkt.p0));
                if (!has_cur_ds || memcmp(&cur_ds, next_ds, sizeof(cur_ds)) != 0) {
                    cur_ds = *next_ds;
                    has_cur_ds = true;
                    pipe_state_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_SET_VIEWPORT: {
            /* Vulkan 1.1 negative-height viewport flip matching Metal Y-down clip space! */
            VkViewport vp = {};
            vp.x        = pkt.f0;
            vp.y        = pkt.f1 + pkt.f3;
            vp.width    = pkt.f2;
            vp.height   = -pkt.f3;
            uint32_t zn_bits = static_cast<uint32_t>(pkt.p0 & 0xFFFFFFFFull);
            uint32_t zf_bits = static_cast<uint32_t>(pkt.p1 & 0xFFFFFFFFull);
            memcpy(&vp.minDepth, &zn_bits, sizeof(float));
            memcpy(&vp.maxDepth, &zf_bits, sizeof(float));
            if (vp.minDepth == vp.maxDepth) { vp.minDepth = 0.0f; vp.maxDepth = 1.0f; }
            if (!vp_valid || memcmp(&last_vp, &vp, sizeof(vp)) != 0) {
                ctx->vk.cmdSetViewport(cmd, 0, 1, &vp);
                last_vp = vp;
                vp_valid = true;
            }
            break;
        }
        case RDNA4_CMD_SET_SCISSOR: {
            VkRect2D sc = {{static_cast<int32_t>(pkt.u0), static_cast<int32_t>(pkt.u1)},
                           {static_cast<uint32_t>(pkt.p0), static_cast<uint32_t>(pkt.p1)}};
            if (!sc_valid || memcmp(&last_sc, &sc, sizeof(sc)) != 0) {
                ctx->vk.cmdSetScissor(cmd, 0, 1, &sc);
                last_sc = sc;
                sc_valid = true;
            }
            break;
        }
        case RDNA4_CMD_SET_CULL_MODE:        if (cur_cull != pkt.u0) { cur_cull = pkt.u0; pipe_state_dirty = true; } break;
        case RDNA4_CMD_SET_FRONT_FACING:     if (cur_winding != pkt.u0) { cur_winding = pkt.u0; pipe_state_dirty = true; } break;
        case RDNA4_CMD_SET_PROVOKING_VERTEX: if (cur_provoking != pkt.u0) { cur_provoking = pkt.u0; pipe_state_dirty = true; } break;
        case RDNA4_CMD_SET_PRIMITIVE_RESTART: { bool pr = (pkt.u0 != 0); if (cur_prim_restart != pr) { cur_prim_restart = pr; pipe_state_dirty = true; } break; }
        case RDNA4_CMD_SET_DEPTH_CLIP:       { bool dc = (pkt.u0 != 0); if (cur_depth_clamp != dc) { cur_depth_clamp = dc; pipe_state_dirty = true; } break; }
        case RDNA4_CMD_SET_DEPTH_BIAS: {
            bool db = (pkt.f0 != 0.0f || pkt.f1 != 0.0f);
            if (cur_depth_bias != db) { cur_depth_bias = db; pipe_state_dirty = true; }
            float bv[3] = {pkt.f0, pkt.f2, pkt.f1};
            if (!bias_valid || memcmp(last_bias, bv, sizeof(bv)) != 0) {
                ctx->vk.cmdSetDepthBias(cmd, bv[0], bv[1], bv[2]);
                memcpy(last_bias, bv, sizeof(bv));
                bias_valid = true;
            }
            break;
        }
        case RDNA4_CMD_SET_BLEND_COLOR: {
            float bc[4] = {pkt.f0, pkt.f1, pkt.f2, pkt.f3};
            if (!blend_valid || memcmp(last_blend, bc, sizeof(bc)) != 0) {
                ctx->vk.cmdSetBlendConstants(cmd, bc);
                memcpy(last_blend, bc, sizeof(bc));
                blend_valid = true;
            }
            break;
        }
        case RDNA4_CMD_SET_STENCIL_REF: {
            uint32_t sr[2] = {pkt.u0, pkt.u1};
            if (!sref_valid || last_sref[0] != sr[0] || last_sref[1] != sr[1]) {
                ctx->vk.cmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, sr[0]);
                ctx->vk.cmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, sr[1]);
                last_sref[0] = sr[0];
                last_sref[1] = sr[1];
                sref_valid = true;
            }
            break;
        }
        case RDNA4_CMD_BIND_VERTEX_BUFFER:
            apply_stage_buf_pkt(vs_bind, pkt);
            break;
        case RDNA4_CMD_BIND_FRAGMENT_BUFFER:
            apply_stage_buf_pkt(fs_bind, pkt);
            break;
        case RDNA4_CMD_BIND_VERTEX_TEXTURE:
            if (pkt.u0 < RDNA4_MAX_STAGE_TEXTURES) {
                auto *stex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
                if (stex && submit_ticket > stex->last_submit_ticket) stex->last_submit_ticket = submit_ticket;
                if (vs_bind.textures[pkt.u0] != stex) {
                    vs_bind.textures[pkt.u0] = stex;
                    vs_bind.dirty = true;
                    vs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_BIND_FRAGMENT_TEXTURE:
            if (pkt.u0 < RDNA4_MAX_STAGE_TEXTURES) {
                auto *stex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
                if (stex && submit_ticket > stex->last_submit_ticket) stex->last_submit_ticket = submit_ticket;
                if (fs_bind.textures[pkt.u0] != stex) {
                    fs_bind.textures[pkt.u0] = stex;
                    fs_bind.dirty = true;
                    fs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_BIND_VERTEX_SAMPLER:
            if (pkt.u0 < RDNA4_MAX_STAGE_SAMPLERS) {
                auto *smp = reinterpret_cast<rdna4_vk_sampler_t *>(static_cast<uintptr_t>(pkt.p0));
                if (vs_bind.samplers[pkt.u0] != smp) {
                    vs_bind.samplers[pkt.u0] = smp;
                    vs_bind.dirty = true;
                    vs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_BIND_FRAGMENT_SAMPLER:
            if (pkt.u0 < RDNA4_MAX_STAGE_SAMPLERS) {
                auto *smp = reinterpret_cast<rdna4_vk_sampler_t *>(static_cast<uintptr_t>(pkt.p0));
                if (fs_bind.samplers[pkt.u0] != smp) {
                    fs_bind.samplers[pkt.u0] = smp;
                    fs_bind.dirty = true;
                    fs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_DRAW:
        case RDNA4_CMD_DRAW_INDEXED:
        case RDNA4_CMD_DRAW_INDIRECT:
        case RDNA4_CMD_DRAW_INDEXED_INDIRECT:
        case RDNA4_CMD_DRAW_PATCHES:
        case RDNA4_CMD_DRAW_INDEXED_PATCHES: {
            if (perf) g_perf.draws.fetch_add(1, std::memory_order_relaxed);
            if (!in_render_pass || !cur_rpso) break;
            uint32_t prim = (pkt.opcode == RDNA4_CMD_DRAW_PATCHES ||
                             pkt.opcode == RDNA4_CMD_DRAW_INDEXED_PATCHES)
                                ? RDNA4_PRIM_PATCH_LIST
                                : pkt.u0;
            if (pipe_state_dirty || prim != last_draw_prim || bound_gfx_pipe == VK_NULL_HANDLE) {
                PipelineVariantKey vkey = {};
                vkey.prim_type         = prim;
                vkey.cull_mode         = cur_cull;
                vkey.winding           = cur_winding;
                vkey.provoking_vertex  = cur_provoking;
                vkey.prim_restart      = cur_prim_restart;
                vkey.depth_clamp       = cur_depth_clamp;
                vkey.depth_bias_enable = cur_depth_bias;
                vkey.depth_stencil_hash = has_cur_ds ? fnv1a_mix(14695981039346656037ull, &cur_ds, sizeof(cur_ds)) : 0;
                vkey.render_pass_hash  = cur_rp_hash;

                VkPipeline pipe = VK_NULL_HANDLE;
                if (pc_pso == cur_rpso && pc_pipe != VK_NULL_HANDLE && pc_key == vkey) {
                    pipe = pc_pipe;
                } else {
                    pipe = get_or_create_graphics_variant(ctx, cur_rpso, cur_vk_rp,
                                                          has_cur_ds ? &cur_ds : nullptr, vkey);
                    if (pipe != VK_NULL_HANDLE) {
                        pc_pso  = cur_rpso;
                        pc_key  = vkey;
                        pc_pipe = pipe;
                    }
                }
                if (!pipe) break;
                if (pipe != bound_gfx_pipe) {
                    ctx->vk.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                    bound_gfx_pipe = pipe;
                    bias_valid = false;
                    sref_valid = false;
                }
                last_draw_prim = prim;
                pipe_state_dirty = false;
            }

            if (cur_rpso->desc.num_vertex_layouts > 0) {
                for (uint32_t li = 0; li < cur_rpso->desc.num_vertex_layouts && li < RDNA4_MAX_VERTEX_BUFFERS; li++) {
                    uint32_t bidx = cur_rpso->desc.vertex_layouts[li].buffer_index;
                    if (bidx >= RDNA4_MAX_STAGE_BUFFERS) continue;
                    const StageBufferBinding &vb = vs_bind.buffers[bidx];
                    if (vb.buffer == VK_NULL_HANDLE) continue;
                    const uint32_t bit = 1u << bidx;
                    if (!(vb_valid_mask & bit) || last_vb[bidx] != vb.buffer || last_voff[bidx] != vb.offset) {
                        VkDeviceSize off = vb.offset;
                        ctx->vk.cmdBindVertexBuffers(cmd, bidx, 1, &vb.buffer, &off);
                        last_vb[bidx]   = vb.buffer;
                        last_voff[bidx] = vb.offset;
                        vb_valid_mask  |= bit;
                    }
                }
            }
            /* Vulkan 14.2.2: invalidate bound graphics descriptor sets only when switching
             * to an incompatible VkPipelineLayout (persists across compatible passes/draws!). */
            if (cur_rpso->pipeline_layout != bound_gfx_layout) {
                vs_sig.reset();
                fs_sig.reset();
                bindless_gfx_bound = false;
                vs_bind.dirty = true;
                vs_bind.full_dirty = true;
                fs_bind.dirty = true;
                fs_bind.full_dirty = true;
                bound_gfx_layout = cur_rpso->pipeline_layout;
            }
            if (vs_bind.dirty) {
                bind_stage_descriptors(ctx, frame_idx, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                       cur_rpso->pipeline_layout, 0, cur_rpso->vs_set_layout,
                                       cur_rpso->desc.vertex_shader, cur_rpso->vs_dynamic_mask,
                                       cur_rpso->vs_dyn_count, cur_rpso->vs_dyn_idx,
                                       cur_rpso->vs_static_buf_mask,
                                       vs_bind, slot, &vs_sig);
                vs_bind.dirty = false;
                vs_bind.full_dirty = false;
                vs_bind.offset_dirty_mask = 0;
            }
            if (fs_bind.dirty) {
                bind_stage_descriptors(ctx, frame_idx, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                       cur_rpso->pipeline_layout, 1, cur_rpso->fs_set_layout,
                                       cur_rpso->desc.fragment_shader, cur_rpso->fs_dynamic_mask,
                                       cur_rpso->fs_dyn_count, cur_rpso->fs_dyn_idx,
                                       cur_rpso->fs_static_buf_mask,
                                       fs_bind, slot, &fs_sig);
                fs_bind.dirty = false;
                fs_bind.full_dirty = false;
                fs_bind.offset_dirty_mask = 0;
            }
            if (!bindless_gfx_bound && ctx->bindless_desc_set != VK_NULL_HANDLE &&
                cur_rpso->pipeline_layout != VK_NULL_HANDLE) {
                ctx->vk.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                              cur_rpso->pipeline_layout, 2, 1,
                                              &ctx->bindless_desc_set, 0, nullptr);
                bindless_gfx_bound = true;
            }

            if (pkt.opcode == RDNA4_CMD_DRAW || pkt.opcode == RDNA4_CMD_DRAW_PATCHES) {
                ctx->vk.cmdDraw(cmd, static_cast<uint32_t>(pkt.p0), static_cast<uint32_t>(pkt.p1),
                                static_cast<uint32_t>(pkt.p2), static_cast<uint32_t>(pkt.p3));
            } else if (pkt.opcode == RDNA4_CMD_DRAW_INDEXED || pkt.opcode == RDNA4_CMD_DRAW_INDEXED_PATCHES) {
                auto *ib = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p3));
                if (ib && ib->vk_buffer) {
                    if (submit_ticket > ib->last_submit_ticket) ib->last_submit_ticket = submit_ticket;
                    VkIndexType it = (pkt.u1 == 1) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                    if (!ib_valid || last_ib != ib->vk_buffer || last_ioff != pkt.p2 || last_itype != it) {
                        ctx->vk.cmdBindIndexBuffer(cmd, ib->vk_buffer, pkt.p2, it);
                        last_ib    = ib->vk_buffer;
                        last_ioff  = pkt.p2;
                        last_itype = it;
                        ib_valid   = true;
                    }
                    ctx->vk.cmdDrawIndexed(cmd, static_cast<uint32_t>(pkt.p0), static_cast<uint32_t>(pkt.p1),
                                           0, static_cast<int32_t>(pkt.u2), static_cast<uint32_t>(pkt.f0));
                }
            } else if (pkt.opcode == RDNA4_CMD_DRAW_INDIRECT) {
                auto *ib = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
                if (ib && ib->vk_buffer) {
                    if (submit_ticket > ib->last_submit_ticket) ib->last_submit_ticket = submit_ticket;
                    ctx->vk.cmdDrawIndirect(cmd, ib->vk_buffer, pkt.p1, 1, 16);
                }
            } else if (pkt.opcode == RDNA4_CMD_DRAW_INDEXED_INDIRECT) {
                auto *ind = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
                auto *ib  = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p3));
                if (ind && ind->vk_buffer && ib && ib->vk_buffer) {
                    if (submit_ticket > ind->last_submit_ticket) ind->last_submit_ticket = submit_ticket;
                    if (submit_ticket > ib->last_submit_ticket) ib->last_submit_ticket = submit_ticket;
                    VkIndexType it = (pkt.u1 == 1) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                    if (!ib_valid || last_ib != ib->vk_buffer || last_ioff != pkt.p2 || last_itype != it) {
                        ctx->vk.cmdBindIndexBuffer(cmd, ib->vk_buffer, pkt.p2, it);
                        last_ib    = ib->vk_buffer;
                        last_ioff  = pkt.p2;
                        last_itype = it;
                        ib_valid   = true;
                    }
                    ctx->vk.cmdDrawIndexedIndirect(cmd, ind->vk_buffer, pkt.p1, 1, 20);
                }
            }
            break;
        }
        case RDNA4_CMD_SET_COMPUTE_PSO: {
            auto *next_cpso = reinterpret_cast<rdna4_vk_compute_pso_t *>(static_cast<uintptr_t>(pkt.p0));
            if (next_cpso != cur_cpso) {
                cur_cpso = next_cpso;
                cs_bind.dirty = true;
                cs_bind.full_dirty = true;
                bindless_cs_bound = false;
                if (cur_cpso && cur_cpso->pipeline) {
                    ctx->vk.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cur_cpso->pipeline);
                }
            }
            break;
        }
        case RDNA4_CMD_BIND_COMPUTE_BUFFER:
            apply_stage_buf_pkt(cs_bind, pkt);
            break;
        case RDNA4_CMD_BIND_COMPUTE_TEXTURE:
            if (pkt.u0 < RDNA4_MAX_STAGE_TEXTURES) {
                auto *stex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
                if (stex && submit_ticket > stex->last_submit_ticket) stex->last_submit_ticket = submit_ticket;
                if (cs_bind.textures[pkt.u0] != stex) {
                    cs_bind.textures[pkt.u0] = stex;
                    cs_bind.dirty = true;
                    cs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_BIND_COMPUTE_SAMPLER:
            if (pkt.u0 < RDNA4_MAX_STAGE_SAMPLERS) {
                auto *smp = reinterpret_cast<rdna4_vk_sampler_t *>(static_cast<uintptr_t>(pkt.p0));
                if (cs_bind.samplers[pkt.u0] != smp) {
                    cs_bind.samplers[pkt.u0] = smp;
                    cs_bind.dirty = true;
                    cs_bind.full_dirty = true;
                }
            }
            break;
        case RDNA4_CMD_DISPATCH_THREADGROUPS:
        case RDNA4_CMD_DISPATCH_THREADS:
            if (cur_cpso && cur_cpso->pipeline) {
                emit_pending_mem_barrier(
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);
                if (cur_cpso->shader) {
                    for (uint32_t bi = 0; bi < cur_cpso->shader->num_bindings; bi++) {
                        const auto &b = cur_cpso->shader->bindings[bi];
                        if (b.kind == RDNA4_AIR_BIND_TEXTURE && b.metal_index < RDNA4_MAX_STAGE_TEXTURES) {
                            rdna4_vk_texture_t *ct = cs_bind.textures[b.metal_index];
                            if (ct && ct->vk_image != VK_NULL_HANDLE) {
                                VkImageLayout want = b.read_write ? VK_IMAGE_LAYOUT_GENERAL
                                                                  : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                if (ct->current_layout != want) {
                                    emit_image_layout_transition(ctx, cmd, ct->vk_image, ct->vk_aspect,
                                                                 0, ct->desc.mipmap_level_count ? ct->desc.mipmap_level_count : 1,
                                                                 0, ct->desc.array_length ? ct->desc.array_length : 1,
                                                                 ct->current_layout, want);
                                    ct->current_layout = want;
                                }
                            }
                        }
                    }
                }
                if (cs_bind.dirty) {
                    bind_stage_descriptors(ctx, frame_idx, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           cur_cpso->pipeline_layout, 0, cur_cpso->set_layout,
                                           cur_cpso->shader, cur_cpso->dynamic_mask,
                                           cur_cpso->dyn_count, cur_cpso->dyn_idx,
                                           cur_cpso->static_buf_mask,
                                           cs_bind, slot, &cs_sig);
                    cs_bind.dirty = false;
                    cs_bind.full_dirty = false;
                    cs_bind.offset_dirty_mask = 0;
                }
                if (!bindless_cs_bound && ctx->bindless_desc_set != VK_NULL_HANDLE &&
                    cur_cpso->pipeline_layout != VK_NULL_HANDLE) {
                    ctx->vk.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                  cur_cpso->pipeline_layout, 2, 1,
                                                  &ctx->bindless_desc_set, 0, nullptr);
                    bindless_cs_bound = true;
                }

                /* Match compiled SPIR-V LocalSize and populate metal2vulkan KernelDispatchPlan
                 * 48-byte push constants (threads_per_grid, thread_base, threadgroup_base, threadgroups_per_grid). */
                uint32_t ls_x = (cur_cpso->shader && cur_cpso->shader->local_size[0]) ? cur_cpso->shader->local_size[0] : 64u;
                uint32_t ls_y = (cur_cpso->shader && cur_cpso->shader->local_size[1]) ? cur_cpso->shader->local_size[1] : 1u;
                uint32_t ls_z = (cur_cpso->shader && cur_cpso->shader->local_size[2]) ? cur_cpso->shader->local_size[2] : 1u;

                uint32_t tpg_x = 1u, tpg_y = 1u, tpg_z = 1u;
                uint32_t gx = 1u, gy = 1u, gz = 1u;
                if (pkt.opcode == RDNA4_CMD_DISPATCH_THREADS) {
                    tpg_x = pkt.p0 ? static_cast<uint32_t>(pkt.p0) : 1u;
                    tpg_y = pkt.p1 ? static_cast<uint32_t>(pkt.p1) : 1u;
                    tpg_z = pkt.p2 ? static_cast<uint32_t>(pkt.p2) : 1u;
                    gx = (tpg_x + ls_x - 1u) / ls_x;
                    gy = (tpg_y + ls_y - 1u) / ls_y;
                    gz = (tpg_z + ls_z - 1u) / ls_z;
                } else {
                    uint32_t req_gx = pkt.u0 ? pkt.u0 : 1u;
                    uint32_t req_gy = pkt.u1 ? pkt.u1 : 1u;
                    uint32_t req_gz = pkt.u2 ? pkt.u2 : 1u;
                    uint32_t req_tx = pkt.p0 ? static_cast<uint32_t>(pkt.p0) : ls_x;
                    uint32_t req_ty = pkt.p1 ? static_cast<uint32_t>(pkt.p1) : ls_y;
                    uint32_t req_tz = pkt.p2 ? static_cast<uint32_t>(pkt.p2) : ls_z;
                    tpg_x = req_gx * req_tx;
                    tpg_y = req_gy * req_ty;
                    tpg_z = req_gz * req_tz;
                    gx = (tpg_x + ls_x - 1u) / ls_x;
                    gy = (tpg_y + ls_y - 1u) / ls_y;
                    gz = (tpg_z + ls_z - 1u) / ls_z;
                }
                if (gx == 0) gx = 1u;
                if (gy == 0) gy = 1u;
                if (gz == 0) gz = 1u;

                if (cur_cpso->shader && cur_cpso->shader->push_const_size > 0 &&
                    ctx->vk.cmdPushConstants && cur_cpso->pipeline_layout != VK_NULL_HANDLE) {
                    uint32_t pc_words[12] = {
                        tpg_x, tpg_y, tpg_z,
                        0u,    0u,    0u,
                        0u,    0u,    0u,
                        gx,    gy,    gz
                    };
                    uint32_t pc_size = cur_cpso->shader->push_const_size;
                    if (pc_size < 48u) pc_size = 48u;
                    if (pc_size > 48u) pc_size = 48u;
                    ctx->vk.cmdPushConstants(cmd, cur_cpso->pipeline_layout,
                                             VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_words);
                }

                ctx->vk.cmdDispatch(cmd, gx, gy, gz);
                pending_compute_write = true;
            }
            break;
        case RDNA4_CMD_BLIT_COPY_BUF_TO_BUF: {
            auto *src = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
            auto *dst = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p1));
            if (src && dst && src->vk_buffer && dst->vk_buffer) {
                if (submit_ticket > src->last_submit_ticket) src->last_submit_ticket = submit_ticket;
                if (submit_ticket > dst->last_submit_ticket) dst->last_submit_ticket = submit_ticket;
                emit_pending_mem_barrier(
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                VkBufferCopy region = {pkt.p2, pkt.p3, pkt.u0};
                ctx->vk.cmdCopyBuffer(cmd, src->vk_buffer, dst->vk_buffer, 1, &region);
                pending_transfer_write = true;
            }
            break;
        }
        case RDNA4_CMD_BLIT_COPY_BUF_TO_TEX: {
            auto *src = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
            auto *dst = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p1));
            if (src && dst && src->vk_buffer && dst->vk_image &&
                batch->inline_data && pkt.p2 + sizeof(rdna4_cmd_blit_region_t) <= batch->inline_data_size) {
                if (submit_ticket > src->last_submit_ticket) src->last_submit_ticket = submit_ticket;
                if (submit_ticket > dst->last_submit_ticket) dst->last_submit_ticket = submit_ticket;
                rdna4_cmd_blit_region_t reg = {};
                memcpy(&reg, batch->inline_data + pkt.p2, sizeof(reg));
                uint32_t bpp = rdna4_mtl_pixel_format_bpp(dst->desc.mtl_pixel_format);
                bool bc = rdna4_mtl_pixel_format_is_bc(dst->desc.mtl_pixel_format);
                uint32_t row_len = 0;
                if (reg.bytes_per_row > 0 && bpp > 0) {
                    row_len = bc ? ((reg.bytes_per_row / bpp) * 4u) : (reg.bytes_per_row / bpp);
                }
                uint32_t img_h = 0;
                if (reg.bytes_per_image > 0 && reg.bytes_per_row > 0) {
                    img_h = bc ? ((reg.bytes_per_image / reg.bytes_per_row) * 4u) : (reg.bytes_per_image / reg.bytes_per_row);
                }
                uint32_t eff_mip   = dst->base_mip + reg.dst_level;
                uint32_t eff_layer = dst->base_slice + reg.dst_slice;
                emit_image_layout_transition(ctx, cmd, dst->vk_image, dst->vk_aspect,
                                             eff_mip, 1, eff_layer, 1,
                                             dst->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy bic = {};
                bic.bufferOffset                    = reg.buffer_offset;
                bic.bufferRowLength                 = row_len;
                bic.bufferImageHeight               = img_h;
                bic.imageSubresource.aspectMask     = (dst->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : dst->vk_aspect;
                bic.imageSubresource.mipLevel       = eff_mip;
                bic.imageSubresource.baseArrayLayer = eff_layer;
                bic.imageSubresource.layerCount     = 1;
                bic.imageOffset                     = {static_cast<int32_t>(reg.dst_x), static_cast<int32_t>(reg.dst_y), static_cast<int32_t>(reg.dst_z)};
                bic.imageExtent                     = {reg.width ? reg.width : 1, reg.height ? reg.height : 1, reg.depth ? reg.depth : 1};
                ctx->vk.cmdCopyBufferToImage(cmd, src->vk_buffer, dst->vk_image,
                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
                dst->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            }
            break;
        }
        case RDNA4_CMD_BLIT_COPY_TEX_TO_BUF: {
            auto *src = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
            auto *dst = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p1));
            if (src && dst && src->vk_image && dst->vk_buffer &&
                batch->inline_data && pkt.p2 + sizeof(rdna4_cmd_blit_region_t) <= batch->inline_data_size) {
                if (submit_ticket > src->last_submit_ticket) src->last_submit_ticket = submit_ticket;
                if (submit_ticket > dst->last_submit_ticket) dst->last_submit_ticket = submit_ticket;
                rdna4_cmd_blit_region_t reg = {};
                memcpy(&reg, batch->inline_data + pkt.p2, sizeof(reg));
                uint32_t bpp = rdna4_mtl_pixel_format_bpp(src->desc.mtl_pixel_format);
                bool bc = rdna4_mtl_pixel_format_is_bc(src->desc.mtl_pixel_format);
                uint32_t row_len = 0;
                if (reg.bytes_per_row > 0 && bpp > 0) {
                    row_len = bc ? ((reg.bytes_per_row / bpp) * 4u) : (reg.bytes_per_row / bpp);
                }
                uint32_t img_h = 0;
                if (reg.bytes_per_image > 0 && reg.bytes_per_row > 0) {
                    img_h = bc ? ((reg.bytes_per_image / reg.bytes_per_row) * 4u) : (reg.bytes_per_image / reg.bytes_per_row);
                }
                uint32_t eff_mip   = src->base_mip + reg.src_level;
                uint32_t eff_layer = src->base_slice + reg.src_slice;
                emit_image_layout_transition(ctx, cmd, src->vk_image, src->vk_aspect,
                                             eff_mip, 1, eff_layer, 1,
                                             src->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                VkBufferImageCopy bic = {};
                bic.bufferOffset                    = reg.buffer_offset;
                bic.bufferRowLength                 = row_len;
                bic.bufferImageHeight               = img_h;
                bic.imageSubresource.aspectMask     = (src->vk_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : src->vk_aspect;
                bic.imageSubresource.mipLevel       = eff_mip;
                bic.imageSubresource.baseArrayLayer = eff_layer;
                bic.imageSubresource.layerCount     = 1;
                bic.imageOffset                     = {static_cast<int32_t>(reg.src_x), static_cast<int32_t>(reg.src_y), static_cast<int32_t>(reg.src_z)};
                bic.imageExtent                     = {reg.width ? reg.width : 1, reg.height ? reg.height : 1, reg.depth ? reg.depth : 1};
                ctx->vk.cmdCopyImageToBuffer(cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                             dst->vk_buffer, 1, &bic);
                src->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                pending_transfer_write = true;
            }
            break;
        }
        case RDNA4_CMD_BLIT_COPY_TEX_TO_TEX: {
            auto *src = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
            auto *dst = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p1));
            if (src && dst && src->vk_image && dst->vk_image &&
                batch->inline_data && pkt.p2 + sizeof(rdna4_cmd_blit_region_t) <= batch->inline_data_size) {
                if (submit_ticket > src->last_submit_ticket) src->last_submit_ticket = submit_ticket;
                if (submit_ticket > dst->last_submit_ticket) dst->last_submit_ticket = submit_ticket;
                rdna4_cmd_blit_region_t reg = {};
                memcpy(&reg, batch->inline_data + pkt.p2, sizeof(reg));
                uint32_t smip = src->base_mip + reg.src_level, slay = src->base_slice + reg.src_slice;
                uint32_t dmip = dst->base_mip + reg.dst_level, dlay = dst->base_slice + reg.dst_slice;
                emit_image_layout_transition(ctx, cmd, src->vk_image, src->vk_aspect,
                                             smip, 1, slay, 1,
                                             src->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                emit_image_layout_transition(ctx, cmd, dst->vk_image, dst->vk_aspect,
                                             dmip, 1, dlay, 1,
                                             dst->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkImageCopy ic = {};
                ic.srcSubresource = {src->vk_aspect, smip, slay, 1};
                ic.srcOffset      = {static_cast<int32_t>(reg.src_x), static_cast<int32_t>(reg.src_y), static_cast<int32_t>(reg.src_z)};
                ic.dstSubresource = {dst->vk_aspect, dmip, dlay, 1};
                ic.dstOffset      = {static_cast<int32_t>(reg.dst_x), static_cast<int32_t>(reg.dst_y), static_cast<int32_t>(reg.dst_z)};
                ic.extent         = {reg.width ? reg.width : 1, reg.height ? reg.height : 1, reg.depth ? reg.depth : 1};
                ctx->vk.cmdCopyImage(cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                src->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                dst->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            }
            break;
        }
        case RDNA4_CMD_BLIT_FILL_BUFFER: {
            auto *dst = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
            if (dst && dst->vk_buffer) {
                emit_pending_mem_barrier(
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                uint32_t v = pkt.u0 & 0xFFu;
                uint32_t word = v | (v << 8) | (v << 16) | (v << 24);
                ctx->vk.cmdFillBuffer(cmd, dst->vk_buffer, pkt.p1, pkt.p2, word);
                pending_transfer_write = true;
            }
            break;
        }
        case RDNA4_CMD_BLIT_GEN_MIPMAPS: {
            auto *tex = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
            if (tex && tex->vk_image && tex->desc.mipmap_level_count > 1 &&
                !rdna4_mtl_pixel_format_is_bc(tex->desc.mtl_pixel_format)) {
                uint32_t mips = tex->desc.mipmap_level_count;
                uint32_t layers = tex->desc.array_length ? tex->desc.array_length : 1;
                int32_t mw = static_cast<int32_t>(tex->desc.width);
                int32_t mh = static_cast<int32_t>(tex->desc.height);

                /* Transition mip 0 to TRANSFER_SRC_OPTIMAL */
                emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                             0, 1, 0, layers,
                                             tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

                for (uint32_t lvl = 1; lvl < mips; lvl++) {
                    int32_t nw = mw > 1 ? mw / 2 : 1;
                    int32_t nh = mh > 1 ? mh / 2 : 1;
                    emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                                 lvl, 1, 0, layers,
                                                 VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                    VkImageBlit blit = {};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1, 0, layers};
                    blit.srcOffsets[1]  = {mw, mh, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lvl, 0, layers};
                    blit.dstOffsets[1]  = {nw, nh, 1};
                    ctx->vk.cmdBlitImage(cmd, tex->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         tex->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         1, &blit, VK_FILTER_LINEAR);
                    /* Transition newly generated mip to TRANSFER_SRC for next level */
                    emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                                 lvl, 1, 0, layers,
                                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    mw = nw;
                    mh = nh;
                }
                /* Transition all mip levels to SHADER_READ_ONLY_OPTIMAL */
                emit_image_layout_transition(ctx, cmd, tex->vk_image, tex->vk_aspect,
                                             0, mips, 0, layers,
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            break;
        }
        case RDNA4_CMD_BLIT_SYNC_RESOURCE: {
            if (pkt.u0 == 0u) {
                /* Synchronize Managed VRAM twin buffer -> host staging buffer for CPU reads */
                auto *b = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
                if (b && b->has_vram_twin && b->vk_buffer && b->vk_staging_buffer && b->size > 0) {
                    if (submit_ticket > b->last_submit_ticket) b->last_submit_ticket = submit_ticket;
                    emit_pending_mem_barrier(
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                    VkBufferCopy region = {0, 0, b->size};
                    ctx->vk.cmdCopyBuffer(cmd, b->vk_buffer, b->vk_staging_buffer, 1, &region);
                    pending_transfer_write = true;
                }
            } else if (pkt.u0 == 1u) {
                /* Synchronize VRAM shadow / Path (b) IOSurface texture -> host-imported buffer */
                auto *t = reinterpret_cast<rdna4_vk_texture_t *>(static_cast<uintptr_t>(pkt.p0));
                if (t) {
                    if (submit_ticket > t->last_submit_ticket) t->last_submit_ticket = submit_ticket;
                    sync_iosurface_writeback(t);
                }
            }
            break;
        }
        default:
            break;
        }
        if (perf) {
            /* Classify packet processing cost: 0=draw 1=bind 2=set-state 3=renderpass 4=blit 5=dispatch 6=other */
            uint32_t cls;
            switch (pkt.opcode) {
            case RDNA4_CMD_DRAW: case RDNA4_CMD_DRAW_INDEXED: case RDNA4_CMD_DRAW_INDIRECT:
            case RDNA4_CMD_DRAW_INDEXED_INDIRECT: case RDNA4_CMD_DRAW_PATCHES:
            case RDNA4_CMD_DRAW_INDEXED_PATCHES:                          cls = 0; break;
            case RDNA4_CMD_BIND_VERTEX_BUFFER: case RDNA4_CMD_BIND_FRAGMENT_BUFFER:
            case RDNA4_CMD_BIND_COMPUTE_BUFFER: case RDNA4_CMD_BIND_VERTEX_TEXTURE:
            case RDNA4_CMD_BIND_FRAGMENT_TEXTURE: case RDNA4_CMD_BIND_COMPUTE_TEXTURE:
            case RDNA4_CMD_BIND_VERTEX_SAMPLER: case RDNA4_CMD_BIND_FRAGMENT_SAMPLER:
            case RDNA4_CMD_BIND_COMPUTE_SAMPLER:                          cls = 1; break;
            case RDNA4_CMD_BEGIN_RENDER_PASS: case RDNA4_CMD_END_RENDER_PASS: cls = 3; break;
            case RDNA4_CMD_BLIT_COPY_BUF_TO_BUF: case RDNA4_CMD_BLIT_COPY_BUF_TO_TEX:
            case RDNA4_CMD_BLIT_COPY_TEX_TO_BUF: case RDNA4_CMD_BLIT_COPY_TEX_TO_TEX:
            case RDNA4_CMD_BLIT_FILL_BUFFER: case RDNA4_CMD_BLIT_GEN_MIPMAPS:
            case RDNA4_CMD_BLIT_SYNC_RESOURCE:                           cls = 4; break;
            case RDNA4_CMD_DISPATCH_THREADGROUPS:
            case RDNA4_CMD_DISPATCH_THREADS:                             cls = 5; break;
            default:                                                     cls = 2; break;
            }
            g_perf.cls_ns[cls].fetch_add(perf_now_ns() - pkt_t0, std::memory_order_relaxed);
            g_perf.cls_cnt[cls].fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (in_render_pass) ctx->vk.cmdEndRenderPass(cmd);
    /* Flush GFX12 GL2 caches to host memory for any blit/compute writes read by CPU after wait */
    emit_pending_mem_barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    if (slot.ts_written && slot.ts_query_pool != VK_NULL_HANDLE) {
        ctx->vk.cmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.ts_query_pool, 1);
    }
    ctx->vk.endCommandBuffer(cmd);
    if (perf) g_perf.record_ns.fetch_add(perf_now_ns() - perf_t0, std::memory_order_relaxed);
}

/* =========================================================================
 * Async 3-Frame-In-Flight Pipelined Command Submission + Plain CB Coalescing
 * (Up to 32 plain CBs -> 1 vkQueueSubmit + 1 fence; immediate flush on wait!)
 * ========================================================================= */
static constexpr uint32_t kMaxCoalesceCBs       = 32u;
static constexpr uint32_t kMaxCoalescePackets   = 4096u;
static constexpr size_t   kMaxCoalesceInline    = 512u * 1024u;
static constexpr uint64_t kCoalesceDelayNs      = 150000ULL; /* 150 us initial coalesce window */
static constexpr uint64_t kCoalesceActiveIdleNs = 50000ULL;  /* defer flush if CB burst active (<50 us idle) */
static constexpr uint64_t kCoalesceMaxDelayNs   = 500000ULL; /* 500 us hard cap on deferral */

static bool submit_batch_locked(rdna4_vk_ctx_t *ctx, const rdna4_submit_batch_t *batch,
                                uint64_t first_ticket, uint64_t last_ticket,
                                bool *out_notify_watcher) {
    const bool perf = perf_on();
    uint64_t perf_t0 = perf ? perf_now_ns() : 0;
    uint32_t frame_idx = 0;
    bool submitted_vk = false;
    int32_t submit_status = 0;
    VkFence submitted_fence = VK_NULL_HANDLE;

    /* Increment pending_cb_handlers BEFORE vkQueueSubmit / last_vk_timeline_ticket
     * so a concurrent rdna4_vk_wait_ticket() (which loads last_vk_timeline_ticket
     * before pending_cb_handlers) can never bypass watcher_thread's completed_cb.
     * Batches with completed_cb != nullptr always enqueue to watcher_ring below. */
    if (batch->completed_cb) {
        ctx->pending_cb_handlers.fetch_add(1, std::memory_order_acq_rel);
    }

    bool slot_ready = false;
    {
        uint64_t fb_t0 = perf ? perf_now_ns() : 0;
        slot_ready = ring_begin_frame_locked(ctx, &frame_idx);
        if (perf) g_perf.frame_begin_ns.fetch_add(perf_now_ns() - fb_t0, std::memory_order_relaxed);
    }
    if (!slot_ready) {
        submit_status = static_cast<int32_t>(VK_ERROR_DEVICE_LOST);
    } else {
        FrameRingSlot &slot = ctx->frames[frame_idx];

        uint64_t ubo_base_offset = 0;
        if (batch->inline_data && batch->inline_data_size > 0) {
            void *ubo_ptr = nullptr;
            if (rdna4_vk_ring_alloc_ubo(ctx, frame_idx, batch->inline_data_size, 256, &ubo_base_offset, &ubo_ptr) && ubo_ptr) {
                memcpy(ubo_ptr, batch->inline_data, batch->inline_data_size);
            }
        }

        if (ctx->info.vulkan_device_ready && batch->packet_count > 0) {
            record_vk_batch(ctx, frame_idx, batch, ubo_base_offset, last_ticket);

            VkSubmitInfo si = {};
            si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers    = &slot.gfx_cmd_buf;

            VkTimelineSemaphoreSubmitInfo tsi = {};
            if (ctx->timeline_sem != VK_NULL_HANDLE) {
                tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                tsi.signalSemaphoreValueCount = 1;
                tsi.pSignalSemaphoreValues    = &last_ticket;
                si.pNext                      = &tsi;
                si.signalSemaphoreCount       = 1;
                si.pSignalSemaphores          = &ctx->timeline_sem;
            }

            {
                std::lock_guard<std::mutex> flk(slot.fence_mu);
                if (slot.fence != VK_NULL_HANDLE) {
                    ctx->vk.resetFences(ctx->device, 1, &slot.fence);
                }
                uint64_t qs_t0 = perf ? perf_now_ns() : 0;
                VkResult sr = ctx->vk.queueSubmit(ctx->gfx_queue, 1, &si, slot.fence);
                if (perf) g_perf.queue_submit_ns.fetch_add(perf_now_ns() - qs_t0, std::memory_order_relaxed);
                if (sr == VK_SUCCESS) {
                    slot.last_ticket = last_ticket;
                    slot.fence_in_flight = true;
                    submitted_vk = true;
                    submitted_fence = slot.fence;
                    if (ctx->timeline_sem != VK_NULL_HANDLE) {
                        advance_atomic_max(ctx->last_vk_timeline_ticket, last_ticket);
                    }
                } else {
                    if (sr == VK_ERROR_DEVICE_LOST) {
                        ctx->gpu_hung.store(true, std::memory_order_release);
                    }
                    submit_status = static_cast<int32_t>(sr);
                    char msg[128];
                    snprintf(msg, sizeof(msg), "vkQueueSubmit failed (VkResult %d)", static_cast<int>(sr));
                    set_ctx_error(ctx, msg);
                }
            }
        } else if (!ctx->info.vulkan_device_ready && batch->packet_count > 0) {
            if (ctx->require_live_vk) {
                submit_status = ctx->info.init_vk_result ? ctx->info.init_vk_result
                                                         : static_cast<int32_t>(VK_ERROR_INITIALIZATION_FAILED);
                set_ctx_error(ctx, ctx->info.init_error[0]
                                       ? ctx->info.init_error
                                       : "RDNA4 Vulkan/RADV device not ready (kernel GPU queues unavailable)");
            } else {
                for (uint32_t i = 0; i < batch->packet_count; i++) {
                    const rdna4_cmd_packet_t &pkt = batch->packets[i];
                    if (pkt.opcode == RDNA4_CMD_BLIT_COPY_BUF_TO_BUF) {
                        auto *src = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
                        auto *dst = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p1));
                        if (src && dst && src->mapped_ptr && dst->mapped_ptr &&
                            pkt.p2 + pkt.u0 <= src->size && pkt.p3 + pkt.u0 <= dst->size) {
                            memcpy(static_cast<uint8_t *>(dst->mapped_ptr) + pkt.p3,
                                   static_cast<const uint8_t *>(src->mapped_ptr) + pkt.p2, pkt.u0);
                        }
                    } else if (pkt.opcode == RDNA4_CMD_BLIT_FILL_BUFFER) {
                        auto *dst = reinterpret_cast<rdna4_vk_buffer_t *>(static_cast<uintptr_t>(pkt.p0));
                        if (dst && dst->mapped_ptr && pkt.p1 + pkt.p2 <= dst->size) {
                            memset(static_cast<uint8_t *>(dst->mapped_ptr) + pkt.p1,
                                   static_cast<int>(pkt.u0 & 0xFFu), static_cast<size_t>(pkt.p2));
                        }
                    }
                }
            }
        }
    }

    if (submit_status != 0) {
        for (uint64_t t = first_ticket; t <= last_ticket; t++) {
            record_ticket_status(ctx, t, submit_status);
        }
    }

    if (!submitted_vk && !batch->completed_cb &&
        ctx->completed_ticket.load(std::memory_order_acquire) + 1u >= first_ticket) {
        record_ticket_status(ctx, last_ticket, submit_status);
        uint64_t cur = ctx->completed_ticket.load(std::memory_order_acquire);
        while (last_ticket > cur &&
               !ctx->completed_ticket.compare_exchange_weak(cur, last_ticket, std::memory_order_release)) {
        }
        /* Wake waitUntilCompleted waiters (same pattern as the watcher thread):
         * the lock bracket prevents a lost wakeup between predicate check and wait. */
        {
            std::lock_guard<std::mutex> lk(ctx->watcher_mu);
        }
        ctx->wait_cv.notify_all();
        if (perf) g_perf.submit_total_ns.fetch_add(perf_now_ns() - perf_t0, std::memory_order_relaxed);
        return true;
    }

    {
        std::unique_lock<std::mutex> lk(ctx->watcher_mu);
        uint32_t next_tail = (ctx->watcher_tail + 1u) % kMaxInflightQueue;
        if (next_tail == ctx->watcher_head) {
            ctx->wait_cv.wait(lk, [&] {
                return ((ctx->watcher_tail + 1u) % kMaxInflightQueue) != ctx->watcher_head;
            });
            next_tail = (ctx->watcher_tail + 1u) % kMaxInflightQueue;
        }
        CompletionEntry &e = ctx->watcher_ring[ctx->watcher_tail];
        e.ticket         = last_ticket;
        e.timeline_value = submitted_vk ? last_ticket : 0;
        e.frame_slot     = frame_idx;
        e.fence          = submitted_vk ? submitted_fence : VK_NULL_HANDLE;
        e.completed_cb   = batch->completed_cb;
        e.user_ctx       = batch->user_ctx;
        e.status         = submit_status;
        e.has_vk_work    = submitted_vk;
        ctx->watcher_tail = next_tail;
    }
    if (out_notify_watcher) *out_notify_watcher = true;
    if (perf) g_perf.submit_total_ns.fetch_add(perf_now_ns() - perf_t0, std::memory_order_relaxed);
    return true;
}

static bool flush_coalesced_locked(rdna4_vk_ctx_t *ctx, bool *out_notify_watcher) {
    uint32_t cnt = ctx->coalesce_count.load(std::memory_order_relaxed);
    if (cnt == 0) return false;
    if (perf_on()) {
        g_perf.coalesce_flush.fetch_add(1, std::memory_order_relaxed);
        perf_hist_add(cnt);
    }
    uint64_t first_t = ctx->coalesce_first_ticket;
    uint64_t last_t  = ctx->coalesce_last_ticket;
    ctx->coalesce_gen++;
    ctx->coalesce_first_ticket = 0;
    ctx->coalesce_last_ticket  = 0;

    rdna4_submit_batch_t combined = {};
    combined.packets           = ctx->coalesce_packets.data();
    combined.packet_count      = static_cast<uint32_t>(ctx->coalesce_packets.size());
    combined.render_passes     = ctx->coalesce_rps.empty() ? nullptr : ctx->coalesce_rps.data();
    combined.render_pass_count = static_cast<uint32_t>(ctx->coalesce_rps.size());
    combined.inline_data       = ctx->coalesce_inline.empty() ? nullptr : ctx->coalesce_inline.data();
    combined.inline_data_size  = ctx->coalesce_inline.size();
    combined.no_texture_binds  = !ctx->coalesce_has_texture_binds;

    submit_batch_locked(ctx, &combined, first_t, last_t, out_notify_watcher);

    ctx->coalesce_packets.clear();
    ctx->coalesce_rps.clear();
    ctx->coalesce_inline.clear();
    ctx->coalesce_ds_storage.clear();
    ctx->coalesce_has_texture_binds = false;
    ctx->coalesce_count.store(0, std::memory_order_release);
    return true;
}

static void arm_coalesce_timer_locked(rdna4_vk_ctx_t *ctx, uint64_t gen, uint64_t delay_ns) {
    if (ctx->coalesce_stopping) return;
    if (!ctx->coalesce_timer_queue) {
        ctx->coalesce_timer_queue = dispatch_queue_create("org.rdna4intosh.metal.coalesce", DISPATCH_QUEUE_SERIAL);
    }
    if (!ctx->coalesce_timer_queue) return;
    if (!ctx->coalesce_timer) {
        dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0,
                                                     DISPATCH_TIMER_STRICT, ctx->coalesce_timer_queue);
        if (!t) return;
        dispatch_source_set_timer(t, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
        dispatch_source_set_event_handler(t, ^{
            if (ctx->coalesce_count.load(std::memory_order_acquire) == 0) return;
            bool notify = false;
            {
                std::lock_guard<std::mutex> slk(ctx->submit_mu);
                const uint64_t armed = ctx->coalesce_timer_armed_gen.load(std::memory_order_acquire);
                if (!ctx->coalesce_stopping && ctx->coalesce_gen == armed &&
                    ctx->coalesce_count.load(std::memory_order_relaxed) > 0) {
                    const uint64_t now_ns  = perf_now_ns();
                    const uint64_t last_ns = ctx->coalesce_last_cb_ns.load(std::memory_order_relaxed);
                    const uint64_t idle_ns = (now_ns > last_ns) ? (now_ns - last_ns) : 0ULL;
                    const uint64_t age_ns  = (now_ns > ctx->coalesce_first_cb_ns)
                                                 ? (now_ns - ctx->coalesce_first_cb_ns) : 0ULL;
                    if (idle_ns < kCoalesceActiveIdleNs && age_ns < kCoalesceMaxDelayNs) {
                        /* Active CB burst still arriving: defer flush briefly so caller hits
                         * full 32-CB coalescing without cross-thread submit_mu contention! */
                        dispatch_source_set_timer(
                            ctx->coalesce_timer,
                            dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(kCoalesceActiveIdleNs)),
                            DISPATCH_TIME_FOREVER, 0);
                        return;
                    }
                    flush_coalesced_locked(ctx, &notify);
                }
            }
            if (notify) ctx->watcher_cv.notify_one();
        });
        ctx->coalesce_timer = t;
        dispatch_resume(t);
    }
    ctx->coalesce_timer_armed_gen.store(gen, std::memory_order_release);
    dispatch_source_set_timer(ctx->coalesce_timer,
                              dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(delay_ns)),
                              DISPATCH_TIME_FOREVER, 0);
}

static bool batch_is_coalesceable(const rdna4_vk_ctx_t *ctx, const rdna4_submit_batch_t *batch) {
    if (!ctx->coalesce_enabled || ctx->coalesce_stopping || !ctx->info.vulkan_device_ready) return false;
    if (!batch || batch->packet_count == 0 || batch->packet_count > 2048u) return false;
    if (batch->completed_cb != nullptr) return false;
    if (batch->inline_data_size > (256u * 1024u)) return false;
    for (uint32_t i = 0; i < batch->packet_count; i++) {
        uint32_t op = batch->packets[i].opcode;
        if (op == RDNA4_CMD_WAIT_EVENT || op == RDNA4_CMD_SIGNAL_EVENT || op == RDNA4_CMD_PRESENT_IOSURFACE) {
            return false;
        }
    }
    return true;
}

extern "C" void rdna4_vk_flush_pending(rdna4_vk_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->coalesce_count.load(std::memory_order_acquire) == 0) return;
    bool notify = false;
    {
        std::lock_guard<std::mutex> slk(ctx->submit_mu);
        flush_coalesced_locked(ctx, &notify);
    }
    if (notify) ctx->watcher_cv.notify_one();
}

extern "C" uint64_t rdna4_vk_submit_async(rdna4_vk_ctx_t *ctx, const rdna4_submit_batch_t *batch) {
    if (!ctx || !batch) return 0;

    /* Fast CPU-side scheduled notification BEFORE taking submit_mu so user
     * addScheduledHandler: blocks that commit another CB never self-deadlock. */
    if (batch->scheduled_cb) {
        batch->scheduled_cb(0, 0, batch->user_ctx);
    }

    uint64_t ticket = 0;
    bool notify_watcher = false;

    {
        std::lock_guard<std::mutex> slk(ctx->submit_mu);
        ticket = ctx->next_ticket.fetch_add(1, std::memory_order_acq_rel);

        if (batch_is_coalesceable(ctx, batch)) {
            if (perf_on()) g_perf.coalesce_cb.fetch_add(1, std::memory_order_relaxed);
            uint32_t cur_cnt = ctx->coalesce_count.load(std::memory_order_relaxed);
            size_t next_inline = align_up(ctx->coalesce_inline.size(), 256u) + batch->inline_data_size;
            if (cur_cnt > 0 &&
                (cur_cnt >= kMaxCoalesceCBs ||
                 ctx->coalesce_packets.size() + batch->packet_count > kMaxCoalescePackets ||
                 next_inline > kMaxCoalesceInline)) {
                flush_coalesced_locked(ctx, &notify_watcher);
                cur_cnt = 0;
            }

            const uint32_t rp_base = static_cast<uint32_t>(ctx->coalesce_rps.size());
            const size_t inline_base = align_up(ctx->coalesce_inline.size(), 256u);
            if (batch->inline_data && batch->inline_data_size > 0) {
                ctx->coalesce_inline.resize(inline_base + batch->inline_data_size, 0);
                memcpy(ctx->coalesce_inline.data() + inline_base, batch->inline_data, batch->inline_data_size);
            }
            if (batch->render_passes && batch->render_pass_count > 0) {
                ctx->coalesce_rps.insert(ctx->coalesce_rps.end(),
                                         batch->render_passes,
                                         batch->render_passes + batch->render_pass_count);
            }
            const size_t pkt_start = ctx->coalesce_packets.size();
            ctx->coalesce_packets.insert(ctx->coalesce_packets.end(),
                                         batch->packets,
                                         batch->packets + batch->packet_count);
            for (size_t i = pkt_start; i < ctx->coalesce_packets.size(); i++) {
                rdna4_cmd_packet_t &p = ctx->coalesce_packets[i];
                if (p.opcode == RDNA4_CMD_BEGIN_RENDER_PASS) {
                    p.u0 += rp_base;
                } else if ((p.opcode == RDNA4_CMD_BIND_VERTEX_BUFFER ||
                            p.opcode == RDNA4_CMD_BIND_FRAGMENT_BUFFER ||
                            p.opcode == RDNA4_CMD_BIND_COMPUTE_BUFFER) && p.u1 == 2u) {
                    p.p1 += inline_base;
                } else if (p.opcode == RDNA4_CMD_BLIT_COPY_BUF_TO_TEX ||
                           p.opcode == RDNA4_CMD_BLIT_COPY_TEX_TO_BUF ||
                           p.opcode == RDNA4_CMD_BLIT_COPY_TEX_TO_TEX) {
                    p.p2 += inline_base;
                } else if (p.opcode == RDNA4_CMD_SET_DEPTH_STENCIL && p.p0 != 0) {
                    const auto *ds = reinterpret_cast<const rdna4_vk_depth_stencil_desc_t *>(static_cast<uintptr_t>(p.p0));
                    ctx->coalesce_ds_storage.push_back(*ds);
                    p.p0 = reinterpret_cast<uintptr_t>(&ctx->coalesce_ds_storage.back());
                }
            }

            ctx->coalesce_has_texture_binds |= !batch->no_texture_binds;

            const uint64_t now_ns = perf_now_ns();
            ctx->coalesce_last_cb_ns.store(now_ns, std::memory_order_relaxed);
            if (cur_cnt == 0) {
                ctx->coalesce_first_ticket = ticket;
                ctx->coalesce_first_cb_ns  = now_ns;
                ctx->coalesce_gen++;
                arm_coalesce_timer_locked(ctx, ctx->coalesce_gen, kCoalesceDelayNs);
            }
            ctx->coalesce_last_ticket = ticket;
            uint32_t new_cnt = cur_cnt + 1u;
            ctx->coalesce_count.store(new_cnt, std::memory_order_release);
            if (new_cnt >= kMaxCoalesceCBs) {
                flush_coalesced_locked(ctx, &notify_watcher);
            }
        } else {
            /* Non-coalesceable CB: flush any earlier coalesced CBs first (strict commit order!) */
            if (ctx->coalesce_count.load(std::memory_order_relaxed) > 0) {
                flush_coalesced_locked(ctx, &notify_watcher);
            }
            submit_batch_locked(ctx, batch, ticket, ticket, &notify_watcher);
        }
    }

    if (notify_watcher) {
        ctx->watcher_cv.notify_one();
    }

    return ticket;
}

extern "C" int32_t rdna4_vk_get_ticket_status(rdna4_vk_ctx_t *ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return 0;
    uint32_t slot = static_cast<uint32_t>(ticket % kMaxInflightQueue);
    if (ctx->ticket_status_id[slot].load(std::memory_order_acquire) == ticket) {
        return ctx->ticket_status_code[slot].load(std::memory_order_relaxed);
    }
    return 0;
}

extern "C" uint64_t rdna4_vk_get_ticket_gpu_duration_ns(rdna4_vk_ctx_t *ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return 0;
    uint32_t slot = static_cast<uint32_t>(ticket % kMaxInflightQueue);
    if (ctx->ticket_gpu_dur_id[slot].load(std::memory_order_acquire) == ticket) {
        return ctx->ticket_gpu_dur_ns[slot].load(std::memory_order_relaxed);
    }
    return 0;
}

extern "C" bool rdna4_vk_is_ticket_complete(rdna4_vk_ctx_t *ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return true;
    return ctx->completed_ticket.load(std::memory_order_acquire) >= ticket;
}

extern "C" bool rdna4_vk_wait_ticket(rdna4_vk_ctx_t *ctx, uint64_t ticket, uint64_t timeout_ns) {
    if (!ctx || ticket == 0) return true;
    if (ctx->completed_ticket.load(std::memory_order_acquire) >= ticket) return true;

    /* Immediate waiter flush (n48Waited214 pattern): never wait for the 150 us coalesce timer! */
    if (ctx->coalesce_count.load(std::memory_order_acquire) > 0) {
        rdna4_vk_flush_pending(ctx);
        if (ctx->completed_ticket.load(std::memory_order_acquire) >= ticket) return true;
    }

    /* Direct caller-thread wait fast-path: eliminates the double cross-thread condvar hop
     * (main -> watcher_cv -> watcher -> wait_cv -> main, ~30-50 us) when no async completion
     * handlers need to be dispatched prior to returning and the ticket is backed by a live
     * vkQueueSubmit timeline semaphore signal. Load last_vk_timeline_ticket (acquire) BEFORE
     * pending_cb_handlers (acquire), pairing with submit_batch_locked's store order. */
    const uint64_t max_vk_ticket = ctx->last_vk_timeline_ticket.load(std::memory_order_acquire);
    if (ctx->info.vulkan_device_ready &&
        ctx->timeline_sem != VK_NULL_HANDLE &&
        ctx->vk.waitSemaphores &&
        !ctx->gpu_hung.load(std::memory_order_acquire) &&
        ticket <= max_vk_ticket &&
        ctx->pending_cb_handlers.load(std::memory_order_acquire) == 0) {
        const uint64_t wait_ns = (timeout_ns == UINT64_MAX) ? rdna4_gpu_wait_timeout_ns() : timeout_ns;
        VkResult wr = VK_SUCCESS;
        if (ctx->gpu_completed_timeline.load(std::memory_order_acquire) < ticket) {
            VkSemaphoreWaitInfo swi = {};
            swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.semaphoreCount = 1;
            swi.pSemaphores    = &ctx->timeline_sem;
            swi.pValues        = &ticket;
            wr = ctx->vk.waitSemaphores(ctx->device, &swi, wait_ns);
        }
        if (wr == VK_SUCCESS) {
            advance_atomic_max(ctx->gpu_completed_timeline, ticket);
            for (uint32_t s = 0; s < RDNA4_FRAMES_IN_FLIGHT; s++) {
                FrameRingSlot &slot = ctx->frames[s];
                std::lock_guard<std::mutex> flk(slot.fence_mu);
                if (slot.fence_in_flight && slot.last_ticket > 0 && slot.last_ticket <= ticket) {
                    read_slot_gpu_timestamp_locked(ctx, slot, slot.last_ticket);
                    slot.fence_in_flight = false;
                }
            }
            if (ctx->pending_cb_handlers.load(std::memory_order_acquire) == 0) {
                advance_atomic_max(ctx->completed_ticket, ticket);
                return true;
            }
            /* A concurrent submit attached an async completion handler; fall through to wait_cv
             * so watcher_thread invokes it before waitUntilCompleted returns. */
        } else if (wr == VK_TIMEOUT && timeout_ns != UINT64_MAX) {
            return false;
        }
    }

    std::unique_lock<std::mutex> lk(ctx->watcher_mu);
    if (timeout_ns == UINT64_MAX) {
        ctx->wait_cv.wait(lk, [&] {
            return ctx->watcher_stop ||
                   ctx->completed_ticket.load(std::memory_order_acquire) >= ticket;
        });
        return ctx->completed_ticket.load(std::memory_order_acquire) >= ticket;
    }
    return ctx->wait_cv.wait_for(lk, std::chrono::nanoseconds(timeout_ns), [&] {
        return ctx->watcher_stop ||
               ctx->completed_ticket.load(std::memory_order_acquire) >= ticket;
    }) && (ctx->completed_ticket.load(std::memory_order_acquire) >= ticket);
}

extern "C" bool rdna4_vk_resource_is_complete(rdna4_vk_ctx_t *ctx, uint64_t last_ticket) {
    if (!ctx || last_ticket == 0) return true;
    return rdna4_vk_is_ticket_complete(ctx, last_ticket);
}

extern "C" void rdna4_vk_resource_wait_complete(rdna4_vk_ctx_t *ctx, uint64_t last_ticket) {
    if (!ctx || last_ticket == 0) return;
    if (rdna4_vk_is_ticket_complete(ctx, last_ticket)) return;
    rdna4_vk_wait_ticket(ctx, last_ticket, 2000000000ULL /* 2 s bounded wait */);
}
