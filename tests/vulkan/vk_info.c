/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Vulkan 1.4 GFX1200 Physical Device Discovery & Capabilities Verification.
 * Runs against Mesa RADV+ACO (libvulkan_radeon.dylib) via rdna4_icd.json.
 */

#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_VK(call)                                                      \
    do {                                                                    \
        VkResult _r = (call);                                               \
        if (_r != VK_SUCCESS) {                                             \
            fprintf(stderr, "FAIL: %s returned VkResult %d\n", #call, _r);  \
            return 1;                                                       \
        }                                                                   \
    } while (0)

int main(void)
{
    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "rdna4_vk_info",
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

    uint32_t dev_count = 0;
    CHECK_VK(vkEnumeratePhysicalDevices(instance, &dev_count, NULL));
    if (dev_count == 0) {
        fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices returned 0 devices\n");
        vkDestroyInstance(instance, NULL);
        return 1;
    }

    VkPhysicalDevice *devs = (VkPhysicalDevice *)calloc(dev_count, sizeof(*devs));
    CHECK_VK(vkEnumeratePhysicalDevices(instance, &dev_count, devs));

    bool found_navi44 = false;
    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDeviceDriverProperties drv = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &drv,
        };
        vkGetPhysicalDeviceProperties2(devs[i], &props2);

        const VkPhysicalDeviceProperties *p = &props2.properties;
        uint32_t api_maj = VK_API_VERSION_MAJOR(p->apiVersion);
        uint32_t api_min = VK_API_VERSION_MINOR(p->apiVersion);
        uint32_t api_pat = VK_API_VERSION_PATCH(p->apiVersion);

        printf("=== Physical Device %u ===\n", i);
        printf("  deviceName : %s\n", p->deviceName);
        printf("  vendorID   : 0x%04x\n", p->vendorID);
        printf("  deviceID   : 0x%04x\n", p->deviceID);
        printf("  deviceType : %u (%s)\n", p->deviceType,
               p->deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "DISCRETE_GPU" : "OTHER");
        printf("  apiVersion : %u.%u.%u\n", api_maj, api_min, api_pat);
        printf("  driverID   : %u (%s %s)\n", drv.driverID, drv.driverName, drv.driverInfo);
        printf("  maxAniso   : %.1f\n", p->limits.maxSamplerAnisotropy);
        printf("  MSAA color : 0x%x (8x=%s)\n",
               p->limits.framebufferColorSampleCounts,
               (p->limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_8_BIT) ? "YES" : "NO");
        printf("  MSAA depth : 0x%x (8x=%s)\n",
               p->limits.framebufferDepthSampleCounts,
               (p->limits.framebufferDepthSampleCounts & VK_SAMPLE_COUNT_8_BIT) ? "YES" : "NO");

        /* Check features */
        VkPhysicalDeviceVulkan12Features feat12 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        };
        VkPhysicalDeviceFeatures2 feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &feat12,
        };
        vkGetPhysicalDeviceFeatures2(devs[i], &feat2);
        printf("  features   : tessellation=%u, aniso=%u, BC=%u, timelineSem=%u\n",
               feat2.features.tessellationShader,
               feat2.features.samplerAnisotropy,
               feat2.features.textureCompressionBC,
               feat12.timelineSemaphore);

        /* Check memory heaps */
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(devs[i], &mem);
        uint64_t max_dev_local = 0;
        for (uint32_t h = 0; h < mem.memoryHeapCount; h++) {
            printf("  heap[%u]    : %" PRIu64 " MiB (flags=0x%x%s)\n",
                   h,
                   (uint64_t)(mem.memoryHeaps[h].size >> 20),
                   mem.memoryHeaps[h].flags,
                   (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "");
            if ((mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                mem.memoryHeaps[h].size > max_dev_local) {
                max_dev_local = mem.memoryHeaps[h].size;
            }
        }

        /* Check queue families */
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, NULL);
        VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(*qfs));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, qfs);

        bool has_gfx = false, has_compute = false, has_transfer = false;
        for (uint32_t q = 0; q < qf_count; q++) {
            printf("  queue[%u]   : count=%u flags=0x%x (%s%s%s)\n",
                   q, qfs[q].queueCount, qfs[q].queueFlags,
                   (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? "GFX " : "",
                   (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)  ? "COMPUTE " : "",
                   (qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) ? "TRANSFER " : "");
            if (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) has_gfx = true;
            if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)  has_compute = true;
            if (qfs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) has_transfer = true;
        }
        free(qfs);

        if (p->vendorID == 0x1002 &&
            p->deviceID == 0x7590 &&
            p->deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            drv.driverID == VK_DRIVER_ID_MESA_RADV &&
            p->apiVersion >= VK_API_VERSION_1_4 &&
            max_dev_local >= (15ULL << 30) &&
            has_gfx && has_compute && has_transfer &&
            feat2.features.tessellationShader &&
            feat2.features.samplerAnisotropy &&
            feat2.features.textureCompressionBC &&
            feat12.timelineSemaphore &&
            (p->limits.framebufferColorSampleCounts & VK_SAMPLE_COUNT_8_BIT) &&
            (p->limits.framebufferDepthSampleCounts & VK_SAMPLE_COUNT_8_BIT)) {
            found_navi44 = true;
        }
    }

    free(devs);
    vkDestroyInstance(instance, NULL);

    if (!found_navi44) {
        fprintf(stderr, "FAIL: did not find compliant AMD Radeon RX 9060 XT 16GB (GFX1200) Vulkan 1.4 device!\n");
        return 1;
    }

    printf("PASS: vk_info verified AMD Radeon RX 9060 XT 16GB (RADV GFX1200, Vulkan 1.4, 16 GiB VRAM, 8x MSAA, Tessellation, Timeline Semaphores)\n");
    return 0;
}
