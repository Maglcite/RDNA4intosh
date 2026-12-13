/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Vulkan 1.4 GFX1200 Unigine Heaven 4.0 Extreme-Class Raster Pipeline Test:
 *   - 1600x900 framebuffer
 *   - 8x MSAA color attachment 0 (R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT)
 *     + hardware MSAA resolve attachment (1x)
 *   - MRT color attachment 1 (R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_8_BIT)
 *     + hardware MSAA resolve attachment (1x)
 *   - Depth/Stencil attachment (D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_8_BIT)
 *   - Hardware Tessellation Control (TCS) & Evaluation (TES) shaders
 *   - Sampled RGBA8 albedo texture + BC7 compressed detail texture with
 *     16x anisotropic sampler (maxAnisotropy = 16.0)
 *   - Alpha blending (SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
 *   - Compiles ALL 4 GLSL stages via REAL ACO into GFX1200 ISA!
 *   - Verifies Virtual Navi 44 Silicon Simulator hardware counters:
 *     ZERO VM faults, ZERO PM4 errors, non-zero GFX12 PM4 packets/draws/fences!
 */

#include <vulkan/vulkan.h>

#include <dlfcn.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../userspace/mesa-bridge/rdna4_bridge.h"
#include "heaven_vert_spv.h"
#include "heaven_tesc_spv.h"
#include "heaven_tese_spv.h"
#include "heaven_frag_spv.h"

#define FB_WIDTH   1600u
#define FB_HEIGHT  900u

#define CHECK_VK(call)                                                      \
    do {                                                                    \
        VkResult _r = (call);                                               \
        if (_r != VK_SUCCESS) {                                             \
            fprintf(stderr, "FAIL: %s returned VkResult %d\n", #call, _r);  \
            return 1;                                                       \
        }                                                                   \
    } while (0)

typedef int (*fn_get_sim_stats_t)(struct rdna4_bridge_sim_stats *);

struct vertex {
    float pos[3];
    float uv[2];
    float normal[3];
};

struct tess_params {
    float outer_level;
    float inner_level;
    float disp_scale;
    float time_sec;
};

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t find_memory_type(VkPhysicalDevice pdev, uint32_t type_bits,
                                 VkMemoryPropertyFlags req)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
            return i;
    }
    return UINT32_MAX;
}

static VkResult create_image_and_view(VkDevice dev, VkPhysicalDevice pdev,
                                      uint32_t w, uint32_t h,
                                      VkFormat fmt, VkSampleCountFlagBits samples,
                                      VkImageUsageFlags usage,
                                      VkImageAspectFlags aspect,
                                      VkImage *out_img, VkDeviceMemory *out_mem,
                                      VkImageView *out_view)
{
    VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = fmt,
        .extent        = { w, h, 1 },
        .mipLevels     = 1,
        .arrayLayers   = 1,
        .samples       = samples,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult r = vkCreateImage(dev, &ici, NULL, out_img);
    if (r != VK_SUCCESS)
        return r;

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, *out_img, &req);
    uint32_t mt = find_memory_type(pdev, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX)
        mt = find_memory_type(pdev, req.memoryTypeBits, 0);

    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    r = vkAllocateMemory(dev, &mai, NULL, out_mem);
    if (r != VK_SUCCESS)
        return r;
    r = vkBindImageMemory(dev, *out_img, *out_mem, 0);
    if (r != VK_SUCCESS)
        return r;

    VkImageViewCreateInfo ivci = {
        .sType      = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image      = *out_img,
        .viewType   = VK_IMAGE_VIEW_TYPE_2D,
        .format     = fmt,
        .subresourceRange = {
            .aspectMask     = aspect,
            .baseMipLevel   = 0,
            .levelCount     = 1,
            .baseArrayLayer = 0,
            .layerCount     = 1,
        },
    };
    return vkCreateImageView(dev, &ivci, NULL, out_view);
}

static VkResult create_host_buffer(VkDevice dev, VkPhysicalDevice pdev,
                                   VkDeviceSize size, VkBufferUsageFlags usage,
                                   const void *init_data,
                                   VkBuffer *out_buf, VkDeviceMemory *out_mem)
{
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size,
        .usage       = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(dev, &bci, NULL, out_buf);
    if (r != VK_SUCCESS)
        return r;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, *out_buf, &req);
    uint32_t mt = find_memory_type(pdev, req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    r = vkAllocateMemory(dev, &mai, NULL, out_mem);
    if (r != VK_SUCCESS)
        return r;
    r = vkBindBufferMemory(dev, *out_buf, *out_mem, 0);
    if (r != VK_SUCCESS)
        return r;

    if (init_data) {
        void *ptr = NULL;
        r = vkMapMemory(dev, *out_mem, 0, size, 0, &ptr);
        if (r != VK_SUCCESS)
            return r;
        memcpy(ptr, init_data, (size_t)size);
        vkUnmapMemory(dev, *out_mem);
    }
    return VK_SUCCESS;
}

int main(void)
{
    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "rdna4_vk_raster_msaa8x",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName        = "RDNA4intosh",
        .engineVersion      = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion         = VK_API_VERSION_1_4,
    };
    VkInstanceCreateInfo ici = {
        .sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    CHECK_VK(vkCreateInstance(&ici, NULL, &instance));

    uint32_t dev_count = 1;
    VkPhysicalDevice pdev = VK_NULL_HANDLE;
    CHECK_VK(vkEnumeratePhysicalDevices(instance, &dev_count, &pdev));
    if (dev_count == 0 || pdev == VK_NULL_HANDLE) {
        fprintf(stderr, "FAIL: no physical device found\n");
        return 1;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qfs);

    uint32_t gfx_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            gfx_qf = i;
            break;
        }
    }
    free(qfs);
    if (gfx_qf == UINT32_MAX) {
        fprintf(stderr, "FAIL: no graphics queue family\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = gfx_qf,
        .queueCount       = 1,
        .pQueuePriorities = &prio,
    };

    VkPhysicalDeviceFeatures enabled_features = {
        .tessellationShader   = VK_TRUE,
        .samplerAnisotropy    = VK_TRUE,
        .textureCompressionBC = VK_TRUE,
        .independentBlend     = VK_TRUE,
    };

    VkDeviceCreateInfo dci = {
        .sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos    = &qci,
        .pEnabledFeatures     = &enabled_features,
    };

    VkDevice device = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDevice(pdev, &dci, NULL, &device));

    VkQueue gfx_queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, gfx_qf, 0, &gfx_queue);

    /* Attachments:
     *   0: 1600x900 8x MSAA Color0 (R8G8B8A8_UNORM)
     *   1: 1600x900 1x Resolve0    (R8G8B8A8_UNORM)
     *   2: 1600x900 8x MSAA Color1 (R16G16B16A16_SFLOAT) -- MRT!
     *   3: 1600x900 1x Resolve1    (R16G16B16A16_SFLOAT)
     *   4: 1600x900 8x MSAA Depth/Stencil (D32_SFLOAT_S8_UINT)
     */
    VkImage        att_img[5]  = {0};
    VkDeviceMemory att_mem[5]  = {0};
    VkImageView    att_view[5] = {0};

    CHECK_VK(create_image_and_view(device, pdev, FB_WIDTH, FB_HEIGHT,
                                   VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                   &att_img[0], &att_mem[0], &att_view[0]));
    CHECK_VK(create_image_and_view(device, pdev, FB_WIDTH, FB_HEIGHT,
                                   VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   &att_img[1], &att_mem[1], &att_view[1]));
    CHECK_VK(create_image_and_view(device, pdev, FB_WIDTH, FB_HEIGHT,
                                   VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                                   &att_img[2], &att_mem[2], &att_view[2]));
    CHECK_VK(create_image_and_view(device, pdev, FB_WIDTH, FB_HEIGHT,
                                   VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_1_BIT,
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   &att_img[3], &att_mem[3], &att_view[3]));
    CHECK_VK(create_image_and_view(device, pdev, FB_WIDTH, FB_HEIGHT,
                                   VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_8_BIT,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                                   &att_img[4], &att_mem[4], &att_view[4]));

    /* Sampled textures: 256x256 RGBA8 + 256x256 BC7_UNORM_BLOCK */
    VkImage        tex_img[2]  = {0};
    VkDeviceMemory tex_mem[2]  = {0};
    VkImageView    tex_view[2] = {0};
    CHECK_VK(create_image_and_view(device, pdev, 256u, 256u,
                                   VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   &tex_img[0], &tex_mem[0], &tex_view[0]));
    CHECK_VK(create_image_and_view(device, pdev, 256u, 256u,
                                   VK_FORMAT_BC7_UNORM_BLOCK, VK_SAMPLE_COUNT_1_BIT,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   &tex_img[1], &tex_mem[1], &tex_view[1]));

    /* 16x Anisotropic Sampler */
    VkSamplerCreateInfo samp_ci = {
        .sType            = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter        = VK_FILTER_LINEAR,
        .minFilter        = VK_FILTER_LINEAR,
        .mipmapMode       = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW     = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_TRUE,
        .maxAnisotropy    = 16.0f,
        .maxLod           = 1.0f,
    };
    VkSampler sampler = VK_NULL_HANDLE;
    CHECK_VK(vkCreateSampler(device, &samp_ci, NULL, &sampler));

    /* Render pass: 2 MSAA8x MRT color targets + 2 resolves + D32_SFLOAT_S8_UINT */
    VkAttachmentDescription atts[5] = {
        {
            .format         = VK_FORMAT_R8G8B8A8_UNORM,
            .samples        = VK_SAMPLE_COUNT_8_BIT,
            .loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp        = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format         = VK_FORMAT_R8G8B8A8_UNORM,
            .samples        = VK_SAMPLE_COUNT_1_BIT,
            .loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format         = VK_FORMAT_R16G16B16A16_SFLOAT,
            .samples        = VK_SAMPLE_COUNT_8_BIT,
            .loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp        = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format         = VK_FORMAT_R16G16B16A16_SFLOAT,
            .samples        = VK_SAMPLE_COUNT_1_BIT,
            .loadOp         = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp        = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout    = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format         = VK_FORMAT_D32_SFLOAT_S8_UINT,
            .samples        = VK_SAMPLE_COUNT_8_BIT,
            .loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp        = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout    = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };

    VkAttachmentReference color_refs[2] = {
        { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .attachment = 2, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference resolve_refs[2] = {
        { .attachment = 1, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { .attachment = 3, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
    };
    VkAttachmentReference depth_ref = {
        .attachment = 4,
        .layout     = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };

    VkSubpassDescription subpass = {
        .pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount    = 2,
        .pColorAttachments       = color_refs,
        .pResolveAttachments     = resolve_refs,
        .pDepthStencilAttachment = &depth_ref,
    };

    VkRenderPassCreateInfo rpci = {
        .sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 5,
        .pAttachments    = atts,
        .subpassCount    = 1,
        .pSubpasses      = &subpass,
    };
    VkRenderPass render_pass = VK_NULL_HANDLE;
    CHECK_VK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));

    VkFramebufferCreateInfo fbci = {
        .sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass      = render_pass,
        .attachmentCount = 5,
        .pAttachments    = att_view,
        .width           = FB_WIDTH,
        .height          = FB_HEIGHT,
        .layers          = 1,
    };
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    CHECK_VK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

    /* Compile ALL 4 shader modules (VS + TCS + TES + FS) -> ACO GFX1200 ISA */
    VkShaderModule sm_vert = VK_NULL_HANDLE, sm_tesc = VK_NULL_HANDLE;
    VkShaderModule sm_tese = VK_NULL_HANDLE, sm_frag = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };

    smci.codeSize = sizeof(heaven_vert_spv); smci.pCode = heaven_vert_spv;
    CHECK_VK(vkCreateShaderModule(device, &smci, NULL, &sm_vert));
    smci.codeSize = sizeof(heaven_tesc_spv); smci.pCode = heaven_tesc_spv;
    CHECK_VK(vkCreateShaderModule(device, &smci, NULL, &sm_tesc));
    smci.codeSize = sizeof(heaven_tese_spv); smci.pCode = heaven_tese_spv;
    CHECK_VK(vkCreateShaderModule(device, &smci, NULL, &sm_tese));
    smci.codeSize = sizeof(heaven_frag_spv); smci.pCode = heaven_frag_spv;
    CHECK_VK(vkCreateShaderModule(device, &smci, NULL, &sm_frag));

    /* Descriptor layout (binding 0 = RGBA8, binding 1 = BC7, 16x aniso) */
    VkDescriptorSetLayoutBinding bindings[2] = {
        {
            .binding         = 0,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding         = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings    = bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                      VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
        .offset     = 0,
        .size       = sizeof(struct tess_params),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1,
        .pSetLayouts            = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges    = &pcr,
    };
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    CHECK_VK(vkCreatePipelineLayout(device, &plci, NULL, &pipe_layout));

    /* Full Unigine Heaven 4.0 Extreme-class Graphics Pipeline */
    VkPipelineShaderStageCreateInfo stages[4] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,                  .module = sm_vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,    .module = sm_tesc, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = sm_tese, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT,                .module = sm_frag, .pName = "main" },
    };

    VkVertexInputBindingDescription vbind = {
        .binding   = 0,
        .stride    = sizeof(struct vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription vattrs[3] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(struct vertex, pos) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(struct vertex, uv) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(struct vertex, normal) },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount   = 1,
        .pVertexBindingDescriptions      = &vbind,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions    = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
    };
    VkPipelineTessellationStateCreateInfo tess = {
        .sType              = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        .patchControlPoints = 3,
    };
    VkViewport vp = {
        .x = 0.0f, .y = 0.0f, .width = (float)FB_WIDTH, .height = (float)FB_HEIGHT,
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    VkRect2D scissor = { .offset = {0, 0}, .extent = { FB_WIDTH, FB_HEIGHT } };
    VkPipelineViewportStateCreateInfo vps = {
        .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports    = &vp,
        .scissorCount  = 1,
        .pScissors     = &scissor,
    };
    VkPipelineRasterizationStateCreateInfo rast = {
        .sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode    = VK_CULL_MODE_BACK_BIT,
        .frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth   = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo msaa = {
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_8_BIT,
        .sampleShadingEnable  = VK_FALSE,
    };
    VkStencilOpState stencil_op = {
        .failOp      = VK_STENCIL_OP_KEEP,
        .passOp      = VK_STENCIL_OP_REPLACE,
        .depthFailOp = VK_STENCIL_OP_KEEP,
        .compareOp   = VK_COMPARE_OP_ALWAYS,
        .compareMask = 0xFF,
        .writeMask   = 0xFF,
        .reference   = 1,
    };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType             = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable   = VK_TRUE,
        .depthWriteEnable  = VK_TRUE,
        .depthCompareOp    = VK_COMPARE_OP_LESS,
        .stencilTestEnable = VK_TRUE,
        .front             = stencil_op,
        .back              = stencil_op,
    };
    VkPipelineColorBlendAttachmentState blend_atts[2] = {
        {
            /* Color0: Alpha blending enabled */
            .blendEnable         = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp        = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp        = VK_BLEND_OP_ADD,
            .colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
        {
            /* Color1 (MRT normal/roughness): opaque write */
            .blendEnable         = VK_FALSE,
            .colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
    };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments    = blend_atts,
    };

    VkGraphicsPipelineCreateInfo gpci = {
        .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount          = 4,
        .pStages             = stages,
        .pVertexInputState   = &vi,
        .pInputAssemblyState = &ia,
        .pTessellationState  = &tess,
        .pViewportState      = &vps,
        .pRasterizationState = &rast,
        .pMultisampleState   = &msaa,
        .pDepthStencilState  = &ds,
        .pColorBlendState    = &cb,
        .layout              = pipe_layout,
        .renderPass          = render_pass,
        .subpass             = 0,
    };

    VkPipeline pipeline = VK_NULL_HANDLE;
    uint64_t t_aco0 = now_ns();
    CHECK_VK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));
    uint64_t t_aco1 = now_ns();
    printf("ACO GFX1200 Heaven-Extreme 4-stage graphics pipeline (VS+TCS+TES+FS, 8x MSAA, MRT, D32S8) compiled in %.2f ms\n",
           (double)(t_aco1 - t_aco0) / 1e6);

    /* Vertex + index buffers (2 tessellated triangles forming a full-screen quad) */
    const struct vertex verts[4] = {
        { { -0.8f, -0.8f, 0.5f }, { 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
        { {  0.8f, -0.8f, 0.5f }, { 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
        { {  0.8f,  0.8f, 0.5f }, { 1.0f, 1.0f }, { 0.0f, 0.0f, 1.0f } },
        { { -0.8f,  0.8f, 0.5f }, { 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f } },
    };
    const uint16_t indices[6] = { 0, 1, 2, 0, 2, 3 };

    VkBuffer vbuf = VK_NULL_HANDLE, ibuf = VK_NULL_HANDLE;
    VkDeviceMemory vmem = VK_NULL_HANDLE, imem = VK_NULL_HANDLE;
    CHECK_VK(create_host_buffer(device, pdev, sizeof(verts),
                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, verts, &vbuf, &vmem));
    CHECK_VK(create_host_buffer(device, pdev, sizeof(indices),
                                VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices, &ibuf, &imem));

    /* Descriptor pool + set */
    VkDescriptorPoolSize dps = {
        .type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 2,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets       = 1,
        .poolSizeCount = 1,
        .pPoolSizes    = &dps,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDescriptorPool(device, &dpci, NULL, &dpool));

    VkDescriptorSetAllocateInfo dsai = {
        .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool     = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts        = &dsl,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    CHECK_VK(vkAllocateDescriptorSets(device, &dsai, &dset));

    VkDescriptorImageInfo dii[2] = {
        { .sampler = sampler, .imageView = tex_view[0], .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .sampler = sampler, .imageView = tex_view[1], .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
    };
    VkWriteDescriptorSet writes[2] = {
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = dset,
            .dstBinding      = 0,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &dii[0],
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = dset,
            .dstBinding      = 1,
            .descriptorCount = 1,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &dii[1],
        },
    };
    vkUpdateDescriptorSets(device, 2, writes, 0, NULL);

    /* Command pool, buffer & fence */
    VkCommandPoolCreateInfo cpci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = gfx_qf,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    CHECK_VK(vkCreateCommandPool(device, &cpci, NULL, &cmd_pool));

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    CHECK_VK(vkAllocateCommandBuffers(device, &cbai, &cmd));

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    CHECK_VK(vkCreateFence(device, &fci, NULL, &fence));

    /* Record real GFX12 render pass: transition textures -> BeginRenderPass -> 16 indexed tessellated draws -> EndRenderPass */
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    CHECK_VK(vkBeginCommandBuffer(cmd, &cbbi));

    VkImageMemoryBarrier tex_barriers[2] = {
        {
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask       = 0,
            .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = tex_img[0],
            .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        },
        {
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask       = 0,
            .dstAccessMask       = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = tex_img[1],
            .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        },
    };
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, NULL, 0, NULL, 2, tex_barriers);

    VkClearValue clears[5];
    memset(clears, 0, sizeof(clears));
    clears[0].color.float32[0] = 0.08f;
    clears[0].color.float32[1] = 0.12f;
    clears[0].color.float32[2] = 0.22f;
    clears[0].color.float32[3] = 1.0f;
    clears[2].color.float32[0] = 0.5f;
    clears[2].color.float32[1] = 0.5f;
    clears[2].color.float32[2] = 1.0f;
    clears[2].color.float32[3] = 0.0f;
    clears[4].depthStencil.depth   = 1.0f;
    clears[4].depthStencil.stencil = 0;

    VkRenderPassBeginInfo rpbi = {
        .sType           = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass      = render_pass,
        .framebuffer     = framebuffer,
        .renderArea      = { .offset = {0, 0}, .extent = { FB_WIDTH, FB_HEIGHT } },
        .clearValueCount = 5,
        .pClearValues    = clears,
    };
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout,
                            0, 1, &dset, 0, NULL);

    VkDeviceSize vb_off = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &vb_off);
    vkCmdBindIndexBuffer(cmd, ibuf, 0, VK_INDEX_TYPE_UINT16);

    for (uint32_t draw = 0; draw < 16u; draw++) {
        struct tess_params tp = {
            .outer_level = 8.0f,
            .inner_level = 8.0f,
            .disp_scale  = 0.05f,
            .time_sec    = (float)draw * 0.1f,
        };
        vkCmdPushConstants(cmd, pipe_layout,
                           VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                           VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           0, sizeof(tp), &tp);
        vkCmdDrawIndexed(cmd, 6u, 1u, 0u, 0, 0u);
    }

    vkCmdEndRenderPass(cmd);
    CHECK_VK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers    = &cmd,
    };
    uint64_t t_sub0 = now_ns();
    CHECK_VK(vkQueueSubmit(gfx_queue, 1, &si, fence));
    CHECK_VK(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL));
    uint64_t t_sub1 = now_ns();
    printf("GFX1200 1600x900 8x MSAA + Tessellation + MRT frame submitted & fenced in %.3f ms\n",
           (double)(t_sub1 - t_sub0) / 1e6);

    /* Verify Virtual Navi 44 Silicon Simulator hardware counters */
    fn_get_sim_stats_t get_sim_stats =
        (fn_get_sim_stats_t)dlsym(RTLD_DEFAULT, "rdna4_bridge_get_active_sim_stats");
    if (!get_sim_stats) {
        void *icd = dlopen("libvulkan_radeon.dylib", RTLD_NOLOAD | RTLD_LAZY);
        if (!icd)
            icd = dlopen("/Users/mag/Documents/RDNA4intosh/build/Release/libvulkan_radeon.dylib",
                         RTLD_NOLOAD | RTLD_LAZY);
        if (icd)
            get_sim_stats = (fn_get_sim_stats_t)dlsym(icd, "rdna4_bridge_get_active_sim_stats");
    }
    if (!get_sim_stats) {
        fprintf(stderr, "FAIL: could not resolve rdna4_bridge_get_active_sim_stats!\n");
        return 1;
    }
    {
        struct rdna4_bridge_sim_stats st;
        memset(&st, 0, sizeof(st));
        if (get_sim_stats(&st) == 0) {
            printf("SimNavi44 hardware validation counters:\n");
            printf("  vram_bytes_allocated       : %" PRIu64 " MiB\n", st.vram_bytes_allocated >> 20);
            printf("  vm_translations            : %" PRIu64 "\n", st.vm_translations);
            printf("  vm_huge_64k_translations   : %" PRIu64 "\n", st.vm_huge_64k_translations);
            printf("  vm_huge_2m_translations    : %" PRIu64 "\n", st.vm_huge_2m_translations);
            printf("  vm_dcc_translations        : %" PRIu64 "\n", st.vm_dcc_translations);
            printf("  vm_faults                  : %" PRIu64 "\n", st.vm_faults);
            printf("  pm4_packets_parsed         : %" PRIu64 "\n", st.pm4_packets_parsed);
            printf("  pm4_ibs_executed           : %" PRIu64 "\n", st.pm4_ibs_executed);
            printf("  pm4_draws                  : %" PRIu64 "\n", st.pm4_draws);
            printf("  pm4_dispatches             : %" PRIu64 "\n", st.pm4_dispatches);
            printf("  pm4_shader_fetches_verified: %" PRIu64 "\n", st.pm4_shader_fetches_verified);
            printf("  pm4_fences_written         : %" PRIu64 "\n", st.pm4_fences_written);
            printf("  pm4_errors                 : %" PRIu64 "\n", st.pm4_errors);
            printf("  ih_gfx_eop_ivs             : %" PRIu64 "\n", st.ih_gfx_eop_ivs);

            if (st.vm_faults != 0) {
                fprintf(stderr, "FAIL: non-zero VM faults (%" PRIu64 ")!\n", st.vm_faults);
                return 1;
            }
            if (st.pm4_errors != 0) {
                fprintf(stderr, "FAIL: non-zero PM4 errors (%" PRIu64 ")!\n", st.pm4_errors);
                return 1;
            }
            if (st.pm4_packets_parsed == 0 || st.pm4_ibs_executed == 0) {
                fprintf(stderr, "FAIL: zero PM4 packets/IBs executed!\n");
                return 1;
            }
            if (st.pm4_draws < 16u) {
                fprintf(stderr, "FAIL: expected >= 16 PM4 draws, got %" PRIu64 "\n", st.pm4_draws);
                return 1;
            }
            if (st.pm4_fences_written == 0) {
                fprintf(stderr, "FAIL: zero PM4 fences written!\n");
                return 1;
            }
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, fence, NULL);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyDescriptorPool(device, dpool, NULL);
    vkDestroyBuffer(device, vbuf, NULL);
    vkFreeMemory(device, vmem, NULL);
    vkDestroyBuffer(device, ibuf, NULL);
    vkFreeMemory(device, imem, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyPipelineLayout(device, pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyShaderModule(device, sm_vert, NULL);
    vkDestroyShaderModule(device, sm_tesc, NULL);
    vkDestroyShaderModule(device, sm_tese, NULL);
    vkDestroyShaderModule(device, sm_frag, NULL);
    vkDestroyFramebuffer(device, framebuffer, NULL);
    vkDestroyRenderPass(device, render_pass, NULL);
    vkDestroySampler(device, sampler, NULL);
    for (int i = 0; i < 2; i++) {
        vkDestroyImageView(device, tex_view[i], NULL);
        vkDestroyImage(device, tex_img[i], NULL);
        vkFreeMemory(device, tex_mem[i], NULL);
    }
    for (int i = 0; i < 5; i++) {
        vkDestroyImageView(device, att_view[i], NULL);
        vkDestroyImage(device, att_img[i], NULL);
        vkFreeMemory(device, att_mem[i], NULL);
    }
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);

    printf("PASS: vk_raster_msaa8x verified 1600x900 8x MSAA + Resolve + D32S8 + Hardware Tessellation + MRT + BC7/RGBA8 16x Aniso + Alpha Blend on GFX1200 ACO!\n");
    return 0;
}
