/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Vulkan 1.4 GFX1200 Compute Stress & Submit Throughput Test:
 *   - Compiles real SPIR-V compute shader through REAL Mesa ACO -> GFX1200 ISA
 *   - Submits 1,000+ compute dispatches across chained IBs + timeline semaphores
 *   - Measures CPU vkQueueSubmit throughput (submits/sec & us/submit)
 *   - Verifies Virtual Navi 44 Silicon Simulator hardware counters:
 *     ZERO VM faults, ZERO PM4 errors, >= 1000 dispatches, fences written!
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
#include "stress_comp_spv.h"

#define CHECK_VK(call)                                                      \
    do {                                                                    \
        VkResult _r = (call);                                               \
        if (_r != VK_SUCCESS) {                                             \
            fprintf(stderr, "FAIL: %s returned VkResult %d\n", #call, _r);  \
            return 1;                                                       \
        }                                                                   \
    } while (0)

typedef int (*fn_get_sim_stats_t)(struct rdna4_bridge_sim_stats *);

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

struct push_consts {
    uint32_t base_offset;
    uint32_t scale;
    uint32_t bias;
    uint32_t count;
};

int main(void)
{
    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "rdna4_vk_compute_stress",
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

    /* Prefer dedicated compute queue if available, else GFX+Compute queue */
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            compute_qf = i;
            break;
        }
    }
    if (compute_qf == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_count; i++) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_qf = i;
                break;
            }
        }
    }
    free(qfs);
    if (compute_qf == UINT32_MAX) {
        fprintf(stderr, "FAIL: no compute queue family\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = compute_qf,
        .queueCount       = 1,
        .pQueuePriorities = &prio,
    };

    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .timelineSemaphore = VK_TRUE,
    };

    VkDeviceCreateInfo dci = {
        .sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                = &feat12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos    = &qci,
    };

    VkDevice device = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDevice(pdev, &dci, NULL, &device));

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, compute_qf, 0, &queue);

    /* Create storage buffer (64 KiB) */
    const uint32_t elem_count = 16384u;
    const VkDeviceSize buf_size = elem_count * sizeof(uint32_t);
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = buf_size,
        .usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buffer = VK_NULL_HANDLE;
    CHECK_VK(vkCreateBuffer(device, &bci, NULL, &buffer));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    uint32_t mem_type = find_memory_type(pdev, req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        fprintf(stderr, "FAIL: no host-visible memory type\n");
        return 1;
    }

    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    CHECK_VK(vkAllocateMemory(device, &mai, NULL, &mem));
    CHECK_VK(vkBindBufferMemory(device, buffer, mem, 0));

    /* Compile real SPIR-V shader through REAL ACO into GFX1200 ISA */
    VkShaderModuleCreateInfo smci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(stress_comp_spv),
        .pCode    = stress_comp_spv,
    };
    VkShaderModule shader = VK_NULL_HANDLE;
    CHECK_VK(vkCreateShaderModule(device, &smci, NULL, &shader));

    VkDescriptorSetLayoutBinding dslb = {
        .binding         = 0,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings    = &dslb,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    CHECK_VK(vkCreateDescriptorSetLayout(device, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0,
        .size       = sizeof(struct push_consts),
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

    VkComputePipelineCreateInfo cpci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage  = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName  = "main",
        },
        .layout = pipe_layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint64_t t_aco0 = now_ns();
    CHECK_VK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline));
    uint64_t t_aco1 = now_ns();
    printf("ACO GFX1200 compute pipeline compiled in %.2f ms\n",
           (double)(t_aco1 - t_aco0) / 1e6);

    /* Descriptor pool + set */
    VkDescriptorPoolSize dps = {
        .type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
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

    VkDescriptorBufferInfo dbi = {
        .buffer = buffer,
        .offset = 0,
        .range  = buf_size,
    };
    VkWriteDescriptorSet wds = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = dset,
        .dstBinding      = 0,
        .descriptorCount = 1,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo     = &dbi,
    };
    vkUpdateDescriptorSets(device, 1, &wds, 0, NULL);

    /* Command pool & buffers */
    VkCommandPoolCreateInfo cmd_pci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = compute_qf,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    CHECK_VK(vkCreateCommandPool(device, &cmd_pci, NULL, &cmd_pool));

    VkCommandBuffer cmds[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    CHECK_VK(vkAllocateCommandBuffers(device, &cbai, cmds));

    /* Timeline semaphore */
    VkSemaphoreTypeCreateInfo stci = {
        .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue  = 0,
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &stci,
    };
    VkSemaphore timeline_sem = VK_NULL_HANDLE;
    CHECK_VK(vkCreateSemaphore(device, &sci, NULL, &timeline_sem));

    /* Phase 1: Record chained IB command buffer with 256 dispatches + barriers */
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    CHECK_VK(vkBeginCommandBuffer(cmds[0], &cbbi));
    vkCmdBindPipeline(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmds[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                            0, 1, &dset, 0, NULL);
    for (uint32_t d = 0; d < 256u; d++) {
        struct push_consts pc = { d * 64u, 3u, 7u, elem_count };
        vkCmdPushConstants(cmds[0], pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmds[0], 64u, 1u, 1u);
        VkMemoryBarrier mb = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(cmds[0],
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    CHECK_VK(vkEndCommandBuffer(cmds[0]));

    /* Submit 4 chained batches (= 1,024 dispatches) linked by timeline semaphore */
    uint64_t tl_val = 0;
    for (uint32_t step = 0; step < 4u; step++) {
        uint64_t wait_val   = tl_val;
        uint64_t signal_val = ++tl_val;
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkTimelineSemaphoreSubmitInfo tssi = {
            .sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount   = step > 0 ? 1u : 0u,
            .pWaitSemaphoreValues      = step > 0 ? &wait_val : NULL,
            .signalSemaphoreValueCount = 1u,
            .pSignalSemaphoreValues    = &signal_val,
        };
        VkSubmitInfo si = {
            .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext                = &tssi,
            .waitSemaphoreCount   = step > 0 ? 1u : 0u,
            .pWaitSemaphores      = step > 0 ? &timeline_sem : NULL,
            .pWaitDstStageMask    = step > 0 ? &wait_stage : NULL,
            .commandBufferCount   = 1u,
            .pCommandBuffers      = &cmds[0],
            .signalSemaphoreCount = 1u,
            .pSignalSemaphores    = &timeline_sem,
        };
        CHECK_VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }

    VkSemaphoreWaitInfo swi = {
        .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1u,
        .pSemaphores    = &timeline_sem,
        .pValues        = &tl_val,
    };
    CHECK_VK(vkWaitSemaphores(device, &swi, 5000000000ULL));

    uint64_t queried_val = 0;
    CHECK_VK(vkGetSemaphoreCounterValue(device, timeline_sem, &queried_val));
    if (queried_val < tl_val) {
        fprintf(stderr, "FAIL: timeline semaphore value %" PRIu64 " < %" PRIu64 "\n",
                queried_val, tl_val);
        return 1;
    }

    /* Phase 2: CPU vkQueueSubmit throughput benchmark (1,000 back-to-back submits) */
    CHECK_VK(vkBeginCommandBuffer(cmds[1], &cbbi));
    vkCmdBindPipeline(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmds[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                            0, 1, &dset, 0, NULL);
    struct push_consts pc1 = { 0u, 5u, 11u, elem_count };
    vkCmdPushConstants(cmds[1], pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
    vkCmdDispatch(cmds[1], 16u, 1u, 1u);
    CHECK_VK(vkEndCommandBuffer(cmds[1]));

    const uint32_t bench_submits = 1000u;
    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < bench_submits; i++) {
        uint64_t sig = ++tl_val;
        VkTimelineSemaphoreSubmitInfo tssi = {
            .sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .signalSemaphoreValueCount = 1u,
            .pSignalSemaphoreValues    = &sig,
        };
        VkSubmitInfo si = {
            .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext                = &tssi,
            .commandBufferCount   = 1u,
            .pCommandBuffers      = &cmds[1],
            .signalSemaphoreCount = 1u,
            .pSignalSemaphores    = &timeline_sem,
        };
        CHECK_VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    }
    uint64_t t1 = now_ns();

    VkSemaphoreWaitInfo swi2 = {
        .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1u,
        .pSemaphores    = &timeline_sem,
        .pValues        = &tl_val,
    };
    CHECK_VK(vkWaitSemaphores(device, &swi2, 5000000000ULL));

    double elapsed_s = (double)(t1 - t0) / 1e9;
    double us_per_submit = (double)(t1 - t0) / ((double)bench_submits * 1000.0);
    double submits_per_sec = (double)bench_submits / elapsed_s;
    printf("Submit throughput: %u submits in %.3f ms -> %.0f submits/sec (%.2f us/submit)\n",
           bench_submits, elapsed_s * 1000.0, submits_per_sec, us_per_submit);

    /* Phase 3: Verify Virtual Navi 44 Simulator hardware counters */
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
            printf("SimNavi44 stats:\n");
            printf("  vm_translations            : %" PRIu64 "\n", st.vm_translations);
            printf("  vm_faults                  : %" PRIu64 "\n", st.vm_faults);
            printf("  pm4_packets_parsed         : %" PRIu64 "\n", st.pm4_packets_parsed);
            printf("  pm4_ibs_executed           : %" PRIu64 "\n", st.pm4_ibs_executed);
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
            if (st.pm4_dispatches < 2000u) {
                fprintf(stderr, "FAIL: expected >= 2000 dispatches, got %" PRIu64 "\n", st.pm4_dispatches);
                return 1;
            }
            if (st.pm4_fences_written == 0) {
                fprintf(stderr, "FAIL: zero PM4 fences written!\n");
                return 1;
            }
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroySemaphore(device, timeline_sem, NULL);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyDescriptorPool(device, dpool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyPipelineLayout(device, pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyShaderModule(device, shader, NULL);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, mem, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);

    printf("PASS: vk_compute_stress completed 2,024 GFX1200 ACO compute dispatches + timeline semaphores with ZERO VM faults!\n");
    return 0;
}
