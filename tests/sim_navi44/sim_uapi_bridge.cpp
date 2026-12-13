/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * C ABI UAPI Bridge implementation connecting userspace clients (e.g. Mesa RADV
 * + ACO under RDNA4_SIM=1, rdna4ctl, and host tests) to the real RDNA4Core
 * kernel driver backed by Virtual Navi 44 (SimNavi44).
 */

#include "sim_uapi_bridge.h"
#include "rdna4_device.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

extern "C" {

/* Exported by kernel/compat/src/compat_host.cpp */
void rdna4_host_set_dma_hooks(
    void *ctx,
    void (*register_cb)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size),
    void (*unregister_cb)(void *ctx, uint64_t phys_addr));

/* Exported by kernel/core/rdna4_userclient.cpp */
struct rdna4_client_state;
struct rdna4_client_state *rdna4_client_open(struct rdna4_device *adev);
void rdna4_client_close(struct rdna4_client_state *c);
int  rdna4_client_dispatch(struct rdna4_client_state *c,
                           uint32_t selector,
                           const void *in_buf, size_t in_size,
                           void *out_buf, size_t *out_size);
int  rdna4_client_get_mmap_backing(struct rdna4_client_state *c,
                                   uint64_t mmap_token,
                                   uint32_t *out_domain,
                                   uint32_t *out_flags,
                                   uint64_t *out_vram_offset,
                                   uint64_t *out_size,
                                   void **out_cpu_addr);

} /* extern "C" */

namespace {

struct SharedSimInstance {
    std::mutex                        mtx;
    uint32_t                          refcount = 0u;
    std::unique_ptr<rdna4::SimNavi44> sim;
    std::unique_ptr<struct rdna4_device> adev;
};

SharedSimInstance &get_shared_sim() {
    static SharedSimInstance inst;
    return inst;
}

void sim_bridge_irq_trampoline(void *ctx) {
    auto *adev = static_cast<struct rdna4_device *>(ctx);
    if (adev != nullptr && adev->ih.initialized && !adev->device_lost) {
        (void)rdna4_ih7_process_irqs(adev);
    }
}

int boot_shared_sim_locked(SharedSimInstance &inst, const char *fw_dir) {
    rdna4::SimNavi44Config sim_cfg{};
    inst.sim  = std::make_unique<rdna4::SimNavi44>(sim_cfg);
    inst.adev = std::make_unique<struct rdna4_device>();
    std::memset(inst.adev.get(), 0, sizeof(struct rdna4_device));

    struct rdna4_device *adev = inst.adev.get();
    adev->bus          = inst.sim->get_bus_ops();
    adev->is_simulated = true;
    adev->bar0_size    = sim_cfg.bar0_size;
    adev->bar2_size    = sim_cfg.bar2_size;
    adev->bar5_size    = sim_cfg.bar5_size;

    adev->cfg.enable_hw_init  = true;
    adev->cfg.safe_mode       = false;
    adev->cfg.enable_fb       = true;
    adev->cfg.enable_accel    = true;
    adev->cfg.disable_gfxoff  = true;
    adev->cfg.dpm_profile     = 1u; /* FULL_SCREEN_3D */
    adev->cfg.hang_timeout_ms = 500u;
    adev->cfg.force_headless  = false;
    adev->cfg.allow_scanout_export = true;

    /* Hook host DMA allocations so every rdna4_dma_alloc is visible to SimNavi44 */
    rdna4_host_set_dma_hooks(adev->bus.ctx,
                             adev->bus.sim_register_dma,
                             adev->bus.sim_unregister_dma);

    /* Wire Virtual Navi 44 IH 7.0 interrupts directly into kernel rdna4_ih7_process_irqs */
    inst.sim->set_irq_callback(&sim_bridge_irq_trampoline, adev);

    /* Stage real AMD firmware blobs before cold boot */
    const char *dir = fw_dir;
    if (dir == nullptr || dir[0] == '\0') {
        dir = std::getenv("RDNA4_FW_DIR");
    }
    if (dir == nullptr || dir[0] == '\0') {
        dir = "firmware/navi44";
    }
    (void)rdna4_fw_load_from_dir(adev, dir);

    int rc = rdna4_device_cold_boot(adev);
    if (rc != RDNA4_OK) {
        rdna4_device_teardown(adev);
        rdna4_host_set_dma_hooks(nullptr, nullptr, nullptr);
        inst.adev.reset();
        inst.sim.reset();
        return rc;
    }

    return RDNA4_OK;
}

void teardown_shared_sim_locked(SharedSimInstance &inst) {
    if (inst.sim) {
        inst.sim->set_irq_callback(nullptr, nullptr);
    }

    if (inst.adev) {
        rdna4_device_teardown(inst.adev.get());
        inst.adev.reset();
    }
    rdna4_host_set_dma_hooks(nullptr, nullptr, nullptr);
    inst.sim.reset();
}

} /* namespace */

struct rdna4_sim_client_handle {
    struct rdna4_client_state *client;
};

extern "C" {

rdna4_sim_handle_t rdna4_sim_open(const char *fw_dir) {
    auto &inst = get_shared_sim();
    std::lock_guard<std::mutex> lk(inst.mtx);

    if (inst.refcount == 0u) {
        if (boot_shared_sim_locked(inst, fw_dir) != RDNA4_OK) {
            return nullptr;
        }
    }

    struct rdna4_client_state *client = rdna4_client_open(inst.adev.get());
    if (client == nullptr) {
        if (inst.refcount == 0u) {
            teardown_shared_sim_locked(inst);
        }
        return nullptr;
    }

    auto *handle = new (std::nothrow) rdna4_sim_client_handle{};
    if (handle == nullptr) {
        rdna4_client_close(client);
        if (inst.refcount == 0u) {
            teardown_shared_sim_locked(inst);
        }
        return nullptr;
    }

    handle->client = client;
    inst.refcount++;
    return handle;
}

void rdna4_sim_close(rdna4_sim_handle_t handle) {
    if (handle == nullptr) {
        return;
    }

    auto &inst = get_shared_sim();
    std::lock_guard<std::mutex> lk(inst.mtx);

    if (handle->client != nullptr) {
        rdna4_client_close(handle->client);
        handle->client = nullptr;
    }
    delete handle;

    if (inst.refcount > 0u) {
        inst.refcount--;
    }
    if (inst.refcount == 0u) {
        teardown_shared_sim_locked(inst);
    }
}

int rdna4_sim_call(rdna4_sim_handle_t handle,
                   uint32_t selector,
                   const void *in_buf, size_t in_size,
                   void *out_buf, size_t *out_size) {
    if (handle == nullptr || handle->client == nullptr) {
        return RDNA4_ERR_INVAL;
    }
    return rdna4_client_dispatch(handle->client, selector,
                                 in_buf, in_size, out_buf, out_size);
}

int rdna4_sim_mmap(rdna4_sim_handle_t handle,
                   uint64_t mmap_token,
                   void **out_cpu_ptr,
                   uint64_t *out_size) {
    if (handle == nullptr || handle->client == nullptr || out_cpu_ptr == nullptr) {
        return RDNA4_ERR_INVAL;
    }

    uint32_t domain = 0u;
    uint32_t flags  = 0u;
    uint64_t vram_off = 0ULL;
    uint64_t bo_size  = 0ULL;
    void *gtt_cpu = nullptr;

    int rc = rdna4_client_get_mmap_backing(handle->client, mmap_token,
                                           &domain, &flags, &vram_off, &bo_size, &gtt_cpu);
    if (rc != RDNA4_OK) {
        return rc;
    }

    if (domain == RDNA4_DOMAIN_GTT) {
        if (gtt_cpu == nullptr) {
            return RDNA4_ERR_IO;
        }
        *out_cpu_ptr = gtt_cpu;
        if (out_size != nullptr) {
            *out_size = bo_size;
        }
        return RDNA4_OK;
    }

    if (domain == RDNA4_DOMAIN_VRAM) {
        auto &inst = get_shared_sim();
        std::lock_guard<std::mutex> lk(inst.mtx);
        if (!inst.sim) {
            return RDNA4_ERR_NODEV;
        }

        /* Contiguous demand-paged 16 GiB mmap VRAM provides zero-copy CPU pointers for any size */
        void *direct = inst.sim->vram_cpu_ptr(vram_off, bo_size);
        if (direct == nullptr) {
            return RDNA4_ERR_IO;
        }
        *out_cpu_ptr = direct;
        if (out_size != nullptr) {
            *out_size = bo_size;
        }
        return RDNA4_OK;
    }

    return RDNA4_ERR_INVAL;
}

int rdna4_sim_munmap(rdna4_sim_handle_t handle, void *cpu_ptr, uint64_t size) {
    (void)size;
    if (handle == nullptr || cpu_ptr == nullptr) {
        return RDNA4_ERR_INVAL;
    }
    /* Direct GTT or contiguous mmap VRAM pointer: no unmap action required */
    return RDNA4_OK;
}

int rdna4_sim_get_stats(rdna4_sim_handle_t handle, struct rdna4_sim_stats *out_stats) {
    if (handle == nullptr || out_stats == nullptr) {
        return RDNA4_ERR_INVAL;
    }
    auto &inst = get_shared_sim();
    std::lock_guard<std::mutex> lk(inst.mtx);
    if (!inst.sim) {
        return RDNA4_ERR_NODEV;
    }
    *out_stats = inst.sim->get_stats();
    return RDNA4_OK;
}

int rdna4_sim_get_display_mode(rdna4_sim_handle_t handle,
                               uint32_t *out_width,
                               uint32_t *out_height,
                               uint32_t *out_stride) {
    if (handle == nullptr) {
        return RDNA4_ERR_INVAL;
    }
    auto &inst = get_shared_sim();
    std::lock_guard<std::mutex> lk(inst.mtx);
    if (!inst.adev || !inst.adev->display.active || inst.adev->display.num_modes == 0u) {
        return RDNA4_ERR_NODEV;
    }
    const uint32_t idx = (inst.adev->display.active_mode_idx < inst.adev->display.num_modes)
                             ? inst.adev->display.active_mode_idx
                             : 0u;
    const auto &mode = inst.adev->display.modes[idx];
    if (out_width)  *out_width  = mode.width;
    if (out_height) *out_height = mode.height;
    if (out_stride) *out_stride = inst.adev->display.scanout_stride;
    return RDNA4_OK;
}

} /* extern "C" */
