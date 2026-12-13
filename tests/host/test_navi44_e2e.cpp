/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Comprehensive Host End-to-End Verification Suite for RDNA4Core +
 * Virtual Navi 44 (AMD Radeon RX 9060 XT 16GB) Silicon Simulator.
 *
 * Exercises the ENTIRE cold-boot -> runtime -> recovery -> hot-unplug lifecycle:
 *   1. PCIe / NBIF / Binary IP Discovery v4 + DMU 4.1.0->4.0.1 remap + 32 CU / 32MB MALL
 *   2. 16 GiB VRAM Buddy/TLSF stress + 2 MiB / 64 KiB alignment
 *   3. PSP 14.0.2 loading all real firmware/navi44/ blobs
 *   4. SMU 14.0.2 DPM boost to 3130 MHz GFXCLK / 2500 MHz UCLK + metrics table
 *   5. GMC 12.0 4-level GPUVM (4KB + 64KB + 2MB superpages + DCC + TLB flush + VM fault)
 *   6. IH 7.0.0 32-byte IV MSI-X IRQ delivery
 *   7. MES 12.0 queue mapping + 0xFFFF1000 NOP padding enforcement (0x0 rejection)
 *   8. SDMA 7.0.0 real byte-for-byte DMA copy & const-fill
 *   9. GFX 12.0.0 multi-IB PM4 submission + shader EXECUTABLE verification + fence IRQ
 *  10. Queue hang injection & MES soft recovery
 *  11. DCN 4.0.1 DP AUX EDID (2560x1440@144Hz), OTG/HUBP modeset & tear-free flip
 *  12. C ABI UAPI Bridge (rdna4_sim_open/call/mmap/munmap/get_stats/close)
 *  13. Hot-unplug 0xFFFFFFFF detection & safe teardown
 */

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "rdna4_uapi.h"
#include "hw/gc_12_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/ih_7_0_0_regs.h"
#include "hw/mes_v12_api.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/pm4_gfx12.h"
#include "hw/sdma_7_0_0_regs.h"
#include "sim_navi44.h"
#include "sim_uapi_bridge.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void rdna4_host_set_dma_hooks(
    void *ctx,
    void (*register_cb)(void *ctx, uint64_t phys_addr, void *cpu_ptr, uint64_t size),
    void (*unregister_cb)(void *ctx, uint64_t phys_addr));
struct rdna4_client_state;
struct rdna4_client_state *rdna4_client_open(struct rdna4_device *adev);
void rdna4_client_close(struct rdna4_client_state *c);
int rdna4_client_dispatch(struct rdna4_client_state *c,
                          uint32_t selector,
                          const void *in_buf, size_t in_size,
                          void *out_buf, size_t *out_size);
}

namespace {

int g_tests_passed = 0;
int g_tests_failed = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n",                    \
                         __FILE__, __LINE__, ##__VA_ARGS__);                     \
            g_tests_failed++;                                                    \
            return false;                                                        \
        }                                                                        \
    } while (0)

#define RUN_TEST(fn, ...)                                                        \
    do {                                                                         \
        std::printf("[TEST] %s ...\n", #fn);                                     \
        if (fn(__VA_ARGS__)) {                                                   \
            std::printf("  [PASS] %s\n", #fn);                                   \
            g_tests_passed++;                                                    \
        } else {                                                                 \
            std::printf("  [FAIL] %s\n", #fn);                                   \
        }                                                                        \
    } while (0)

void e2e_irq_callback(void *ctx) {
    auto *adev = static_cast<struct rdna4_device *>(ctx);
    if (adev != nullptr && adev->ih.initialized && !adev->device_lost) {
        (void)rdna4_ih7_process_irqs(adev);
    }
}

/* =========================================================================
 * Test 1: IP Discovery v4, DMU 4.1.0->4.0.1 Remap, Navi 44 Geometry
 * ========================================================================= */
bool test_ip_discovery(struct rdna4_device *adev) {
    CHECK(adev->discovery_valid, "IP Discovery not valid");
    CHECK(adev->vendor_id == 0x1002u, "Unexpected vendor_id 0x%04x", adev->vendor_id);
    CHECK(adev->device_id == 0x7590u, "Unexpected device_id 0x%04x", adev->device_id);

    CHECK(rdna4_ip_version(adev, RDNA4_GC_HWIP, 0u) == RDNA4_NAVI44_GC_VER,
          "GC version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_GC_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_SDMA0_HWIP, 0u) == RDNA4_NAVI44_SDMA_VER,
          "SDMA version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_SDMA0_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_MP0_HWIP, 0u) == RDNA4_NAVI44_PSP_VER,
          "MP0/PSP version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_MP0_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_MP1_HWIP, 0u) == RDNA4_NAVI44_SMU_VER,
          "MP1/SMU version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_MP1_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_DCE_HWIP, 0u) == RDNA4_DCN_VER,
          "DCE/DCN 4.1.0->4.0.1 remap failed: got 0x%08x",
          rdna4_ip_version(adev, RDNA4_DCE_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_MMHUB_HWIP, 0u) == RDNA4_MMHUB_VER,
          "MMHUB version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_MMHUB_HWIP, 0u));
    CHECK(rdna4_ip_version(adev, RDNA4_OSSSYS_HWIP, 0u) == RDNA4_OSSSYS_IH_VER,
          "OSSSYS/IH version mismatch: 0x%08x", rdna4_ip_version(adev, RDNA4_OSSSYS_HWIP, 0u));

    CHECK(adev->hw_info.num_se == 2u, "Expected 2 SE, got %u", adev->hw_info.num_se);
    CHECK(adev->hw_info.num_sh_per_se == 2u, "Expected 2 SH/SE, got %u", adev->hw_info.num_sh_per_se);
    CHECK(adev->hw_info.num_cu_per_sh == 8u, "Expected 8 CU/SH, got %u", adev->hw_info.num_cu_per_sh);
    CHECK(adev->hw_info.num_active_cu == 32u, "Expected 32 CUs, got %u", adev->hw_info.num_active_cu);
    CHECK(adev->hw_info.num_rb_pipes == 8u, "Expected 8 RB pipes, got %u", adev->hw_info.num_rb_pipes);
    CHECK(adev->hw_info.mall_size_bytes == 32u * 1024u * 1024u,
          "Expected 32 MiB MALL, got %u", adev->hw_info.mall_size_bytes);
    return true;
}

/* =========================================================================
 * Test 2: 16 GiB VRAM Allocator Stress + 2 MiB / 64 KiB Alignment
 * ========================================================================= */
bool test_vram_stress(struct rdna4_device *adev) {
    uint64_t base_used = 0ULL, base_vis = 0ULL;
    rdna4_vram_get_usage(adev, &base_used, &base_vis);

    std::vector<struct rdna4_vram_region> allocs;
    const uint64_t sizes[]  = { 4096ULL, 65536ULL, 2ULL << 20, 16ULL << 20, 64ULL << 20 };
    const uint64_t aligns[] = { 4096ULL, 65536ULL, 2ULL << 20, 2ULL << 20,  2ULL << 20  };

    for (int i = 0; i < 40; ++i) {
        const size_t k = static_cast<size_t>(i) % RDNA4_ARRAY_SIZE(sizes);
        struct rdna4_vram_region reg{};
        const bool vis = ((i & 1) == 0);
        int rc = rdna4_vram_alloc(adev, sizes[k], aligns[k], vis, &reg);
        CHECK(rc == RDNA4_OK, "vram_alloc #%d (size=%llu, align=%llu) failed: %d",
              i, (unsigned long long)sizes[k], (unsigned long long)aligns[k], rc);
        CHECK((reg.offset & (aligns[k] - 1ULL)) == 0ULL,
              "vram_alloc #%d misaligned: off=0x%llx align=0x%llx",
              i, (unsigned long long)reg.offset, (unsigned long long)aligns[k]);
        CHECK(reg.offset + reg.size <= adev->gmc.vram_size,
              "vram_alloc #%d out of 16GB bounds", i);

        /* Verify zero overlap with all existing allocations */
        for (const auto &prev : allocs) {
            const bool overlap =
                (reg.offset < prev.offset + prev.size) && (prev.offset < reg.offset + reg.size);
            CHECK(!overlap, "vram_alloc overlap between [0x%llx..0x%llx) and [0x%llx..0x%llx)",
                  (unsigned long long)reg.offset, (unsigned long long)(reg.offset + reg.size),
                  (unsigned long long)prev.offset, (unsigned long long)(prev.offset + prev.size));
        }
        allocs.push_back(reg);
    }

    /* Free half, re-allocate, then free all and confirm zero leak */
    for (size_t i = 0; i < allocs.size(); i += 2u) {
        rdna4_vram_free(adev, &allocs[i]);
        allocs[i].size = 0ULL;
    }
    struct rdna4_vram_region big{};
    CHECK(rdna4_vram_alloc(adev, 256ULL << 20, 2ULL << 20, false, &big) == RDNA4_OK,
          "256 MiB 2MB-aligned allocation failed");
    CHECK((big.offset & ((2ULL << 20) - 1ULL)) == 0ULL, "256 MiB alloc not 2MB-aligned");
    rdna4_vram_free(adev, &big);

    for (const auto &r : allocs) {
        if (r.size > 0ULL) {
            rdna4_vram_free(adev, &r);
        }
    }

    uint64_t end_used = 0ULL, end_vis = 0ULL;
    rdna4_vram_get_usage(adev, &end_used, &end_vis);
    CHECK(end_used == base_used, "VRAM leak detected: start=%llu end=%llu",
          (unsigned long long)base_used, (unsigned long long)end_used);
    return true;
}

/* =========================================================================
 * Test 3: PSP 14.0.2 Real Firmware Loading
 * ========================================================================= */
bool test_psp14_firmware(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    CHECK(adev->psp.initialized, "PSP 14.0.2 not initialized");
    CHECK(adev->psp.tmr_ready, "PSP TMR not ready");

    const auto st = sim.get_stats();
    CHECK(st.psp_cmds_processed > 0u, "PSP processed 0 commands");
    CHECK(st.psp_fw_loaded_count >= 5u,
          "Expected >= 5 real Navi 44 firmware blobs loaded via PSP, got %u",
          st.psp_fw_loaded_count);
    std::printf("    PSP loaded %u real Navi 44 firmware blobs (%u total PSP cmds)\n",
                st.psp_fw_loaded_count, st.psp_cmds_processed);
    return true;
}

/* =========================================================================
 * Test 4: SMU 14.0.2 Clock Boost (500 MHz -> 3130 MHz GFXCLK / 2500 MHz UCLK)
 * ========================================================================= */
bool test_smu14_boost(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    CHECK(adev->smu.initialized, "SMU 14.0.2 not initialized");

    int rc = rdna4_smu14_set_perf_profile(adev, 1u /* FULL_SCREEN_3D */);
    CHECK(rc == RDNA4_OK, "rdna4_smu14_set_perf_profile(3D) failed: %d", rc);

    struct rdna4_uapi_smu_out telem{};
    rc = rdna4_smu14_get_telemetry(adev, &telem);
    CHECK(rc == RDNA4_OK, "rdna4_smu14_get_telemetry failed: %d", rc);
    CHECK(telem.gfxclk_mhz == 3130u, "Expected 3130 MHz GFXCLK, got %u MHz", telem.gfxclk_mhz);
    CHECK(telem.uclk_mhz == 2500u, "Expected 2500 MHz UCLK, got %u MHz", telem.uclk_mhz);

    const auto st = sim.get_stats();
    CHECK(st.smu_metrics_transfers > 0u, "SMU metrics table never transferred to DRAM");
    std::printf("    SMU 14.0.2 boosted: GFXCLK=%u MHz, UCLK=%u MHz, Temp=%uC, Power=%u mW\n",
                telem.gfxclk_mhz, telem.uclk_mhz, telem.temp_edge_c, telem.power_mw);
    return true;
}

/* =========================================================================
 * Test 5: GMC 12.0 4-Level GPUVM (4KB + 64KB + 2MB Superpages + DCC + Fault)
 * ========================================================================= */
bool test_gmc12_gpuvm(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    struct rdna4_vm_context *vm = rdna4_vm_create(adev);
    CHECK(vm != nullptr, "rdna4_vm_create failed");

    const uint32_t vmid    = rdna4_vm_get_vmid(vm);
    const uint64_t pd_addr = rdna4_vm_get_pd_addr(vm);
    CHECK(vmid >= 1u && vmid < 16u, "Invalid VMID %u", vmid);
    CHECK(pd_addr != 0ULL, "Root PD address is 0");

    /* Allocate 4KB, 64KB (with DCC), and 2MB superpage VRAM regions */
    struct rdna4_vram_region r4k{}, r64k{}, r2m{};
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &r4k) == RDNA4_OK, "4KB VRAM alloc");
    CHECK(rdna4_vram_alloc(adev, 65536ULL, 65536ULL, true, &r64k) == RDNA4_OK, "64KB VRAM alloc");
    CHECK(rdna4_vram_alloc(adev, 2ULL << 20, 2ULL << 20, false, &r2m) == RDNA4_OK, "2MB VRAM alloc");

    const uint64_t va_4k  = 0x0000000100000000ULL;
    const uint64_t va_64k = 0x0000000100100000ULL;
    const uint64_t va_2m  = 0x0000000100400000ULL;

    CHECK(rdna4_vm_map_vram(vm, va_4k, r4k.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE) == RDNA4_OK,
          "4KB VM map failed");
    CHECK(rdna4_vm_map_vram(vm, va_64k, r64k.offset, 65536ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE | RDNA4_VM_PAGE_DCC) == RDNA4_OK,
          "64KB DCC VM map failed");
    CHECK(rdna4_vm_map_vram(vm, va_2m, r2m.offset, 2ULL << 20,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE) == RDNA4_OK,
          "2MB superpage VM map failed");

    rdna4_gmc12_flush_tlb(adev, vmid, 0u);

    /* Ensure VMID root is bound in simulator GMC */
    sim.gmc_bind_vmid_root(vmid, pd_addr, 3u);

    /* Walk all three mappings via the real 4-level GFX12 hardware page-table walker! */
    rdna4::GmcTranslation tr{};
    CHECK(sim.gmc_translate(vmid, va_4k + 0x123ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "4KB 4-level GPUVM walk failed");
    CHECK((tr.phys_addr & 0xFFFULL) == 0x123ULL, "4KB offset mismatch");

    CHECK(sim.gmc_translate(vmid, va_64k + 0x4560ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "64KB DCC 4-level GPUVM walk failed");
    CHECK(tr.dcc_enabled, "Expected AMDGPU_PTE_DCC (bit 58) set on 64KB DCC mapping");

    CHECK(sim.gmc_translate(vmid, va_2m + 0x123456ULL, rdna4::SIM_VM_ACCESS_WRITE, &tr),
          "2MB superpage 4-level GPUVM walk failed");
    CHECK((tr.phys_addr & 0x1FFFFFULL) == 0x123456ULL, "2MB superpage offset mismatch");

    /* Partial 4 KiB unmap inside 64 KiB FRAG=4 block: verify FRAG broken on sibling & unmapped page faults */
    CHECK(rdna4_vm_unmap(vm, va_64k, 4096ULL) == RDNA4_OK, "Partial 4KB unmap inside 64KB block failed");
    rdna4_gmc12_flush_tlb(adev, vmid, 0u);
    CHECK(!sim.gmc_translate(vmid, va_64k + 0x100ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "Unmapped first 4KB of 64KB block should fault");
    CHECK(sim.gmc_translate(vmid, va_64k + 4096ULL + 0x100ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "Remaining sibling page after partial 64KB unmap should still translate");
    CHECK(tr.frag == 0u, "Expected FRAG=0 on sibling after breaking 64KB fragment, got %u", tr.frag);

    /* Partial 4 KiB unmap inside 2 MiB superpage: verify superpage split & sibling still translates */
    CHECK(rdna4_vm_unmap(vm, va_2m + 4096ULL, 4096ULL) == RDNA4_OK,
          "Partial 4KB unmap inside 2MB superpage failed");
    rdna4_gmc12_flush_tlb(adev, vmid, 0u);
    CHECK(!sim.gmc_translate(vmid, va_2m + 4096ULL + 0x200ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "Unmapped 4KB hole inside split 2MB superpage should fault");
    CHECK(sim.gmc_translate(vmid, va_2m + 0x123456ULL, rdna4::SIM_VM_ACCESS_WRITE, &tr),
          "Remaining page of split 2MB superpage should still translate");
    CHECK((tr.phys_addr & 0x1FFFFFULL) == 0x123456ULL, "Split 2MB superpage offset mismatch");

    /* Deliberately access an unmapped VA -> verify VM fault + IH 7.0 VMC IRQ! */
    const uint64_t faults_before = sim.get_stats().vm_faults;
    const uint64_t vmc_irqs_before = adev->ih.vm_fault_irqs;
    CHECK(!sim.gmc_translate(vmid, 0x00000002DEAD0000ULL, rdna4::SIM_VM_ACCESS_READ, &tr),
          "Unmapped VA should have faulted");
    CHECK(sim.get_stats().vm_faults == faults_before + 1ULL, "VM fault not recorded");
    for (int i = 0; i < 100 && adev->ih.vm_fault_irqs < vmc_irqs_before + 1ULL; ++i) {
        (void)rdna4_ih7_process_irqs(adev);
        rdna4_udelay(100u);
    }
    CHECK(adev->ih.vm_fault_irqs >= vmc_irqs_before + 1ULL,
          "IH 7.0 VMC fault IRQ not delivered to kernel");

    (void)rdna4_vm_unmap(vm, va_4k, 4096ULL);
    (void)rdna4_vm_unmap(vm, va_64k, 65536ULL);
    (void)rdna4_vm_unmap(vm, va_2m, 2ULL << 20);
    rdna4_vram_free(adev, &r4k);
    rdna4_vram_free(adev, &r64k);
    rdna4_vram_free(adev, &r2m);
    rdna4_vm_destroy(vm);
    return true;
}

/* =========================================================================
 * Test 6: MES 12.0 Queue Mapping + 0xFFFF1000 NOP Padding Enforcement
 * ========================================================================= */
bool test_mes12_validation(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    CHECK(adev->mes.initialized, "MES 12.0 not initialized");
    const auto st_before = sim.get_stats();
    CHECK(st_before.mes_cmds_processed > 0u, "MES processed 0 commands");
    CHECK(st_before.mes_queues_added > 0u, "MES added 0 queues");
    CHECK(st_before.mes_zero_dword_rejections == 0u,
          "Kernel driver emitted forbidden 0x00000000 padding on MES ring!");

    /* Negative test: verify Virtual Navi 44 strictly rejects 0x00000000 on a test MES ring */
    struct rdna4_dma_buf bad_ring{};
    CHECK(rdna4_dma_alloc(&bad_ring, 4096ULL, 4096ULL, RDNA4_DMA_ZERO) == RDNA4_OK, "dma_alloc");
    auto *dw = static_cast<uint32_t *>(bad_ring.cpu_addr);
    dw[0] = 0x00000000u; /* Illegal zero dword! */

    rdna4::SimQueueState test_mes{};
    test_mes.kind            = rdna4::SimQueueKind::kMes;
    test_mes.active          = true;
    test_mes.doorbell_qword  = RDNA4_DOORBELL_MES_RING1;
    test_mes.ring_base_addr  = bad_ring.dma_addr;
    test_mes.ring_size_bytes = 4096u;
    sim.register_queue(test_mes);

    sim.doorbell_write64(RDNA4_DOORBELL_MES_RING1, 1u);
    CHECK(sim.get_stats().mes_zero_dword_rejections == 1u,
          "SimNavi44 failed to reject illegal 0x00000000 padding on MES ring");

    sim.unregister_queue(RDNA4_DOORBELL_MES_RING1);
    rdna4_dma_free(&bad_ring);
    return true;
}

/* =========================================================================
 * Test 7: SDMA 7.0.0 Real Byte-for-Byte DMA Copy & Const-Fill
 * ========================================================================= */
bool test_sdma7_dma_and_fill(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    const uint64_t copy_bytes = 64ULL * 1024ULL; /* 64 KiB */

    struct rdna4_dma_buf src_host{}, dst_host{};
    CHECK(rdna4_dma_alloc(&src_host, copy_bytes, 4096ULL, RDNA4_DMA_COHERENT) == RDNA4_OK,
          "src_host alloc");
    CHECK(rdna4_dma_alloc(&dst_host, copy_bytes, 4096ULL, RDNA4_DMA_ZERO) == RDNA4_OK,
          "dst_host alloc");

    auto *src_bytes = static_cast<uint8_t *>(src_host.cpu_addr);
    for (uint64_t i = 0; i < copy_bytes; ++i) {
        src_bytes[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }

    CHECK(rdna4_gmc12_gart_map(adev, &src_host,
                               AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_SYSTEM) == RDNA4_OK,
          "gart_map src");
    CHECK(rdna4_gmc12_gart_map(adev, &dst_host,
                               AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | AMDGPU_PTE_SYSTEM) == RDNA4_OK,
          "gart_map dst");

    struct rdna4_vram_region vram_mid{};
    CHECK(rdna4_vram_alloc(adev, copy_bytes, 65536ULL, true, &vram_mid) == RDNA4_OK,
          "vram_mid alloc");
    const uint64_t vram_gpu_addr = adev->gmc.vram_start + vram_mid.offset;

    /* Copy 1: Host GART -> VRAM */
    uint64_t seq1 = 0ULL;
    CHECK(rdna4_sdma7_copy_buffer(adev, 0u, src_host.gpu_addr, vram_gpu_addr,
                                  copy_bytes, &seq1) == RDNA4_OK,
          "sdma7 copy host->vram failed");
    CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, 0u, seq1, 1000u) == RDNA4_OK,
          "sdma7 copy 1 fence timeout");

    /* Copy 2: VRAM -> Host GART */
    uint64_t seq2 = 0ULL;
    CHECK(rdna4_sdma7_copy_buffer(adev, 0u, vram_gpu_addr, dst_host.gpu_addr,
                                  copy_bytes, &seq2) == RDNA4_OK,
          "sdma7 copy vram->host failed");
    CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, 0u, seq2, 1000u) == RDNA4_OK,
          "sdma7 copy 2 fence timeout");

    CHECK(std::memcmp(src_host.cpu_addr, dst_host.cpu_addr, static_cast<size_t>(copy_bytes)) == 0,
          "SDMA 7.0.0 round-trip host->VRAM->host byte-for-byte mismatch!");

    /* Const-Fill: Fill VRAM with 0xCAFEBABE and read back */
    uint64_t seq3 = 0ULL;
    CHECK(rdna4_sdma7_const_fill(adev, 0u, vram_gpu_addr, 4096ULL, 0xCAFEBABEu, &seq3) == RDNA4_OK,
          "sdma7 const_fill failed");
    CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, 0u, seq3, 1000u) == RDNA4_OK,
          "sdma7 const_fill fence timeout");

    uint32_t verify_dw[1024]{};
    CHECK(adev->bus.vram_read(adev->bus.ctx, vram_mid.offset, verify_dw, sizeof(verify_dw)) == RDNA4_OK,
          "vram_read verify");
    for (size_t i = 0; i < 1024u; ++i) {
        CHECK(verify_dw[i] == 0xCAFEBABEu,
              "SDMA const_fill mismatch at dw[%zu]: got 0x%08x", i, verify_dw[i]);
    }

    const auto st = sim.get_stats();
    CHECK(st.sdma_copies >= 2ULL && st.sdma_const_fills >= 1ULL && st.sdma_traps >= 3ULL,
          "SDMA stats unexpected: copies=%llu fills=%llu traps=%llu",
          (unsigned long long)st.sdma_copies,
          (unsigned long long)st.sdma_const_fills,
          (unsigned long long)st.sdma_traps);

    rdna4_vram_free(adev, &vram_mid);
    rdna4_gmc12_gart_unmap(adev, &dst_host);
    rdna4_gmc12_gart_unmap(adev, &src_host);
    rdna4_dma_free(&dst_host);
    rdna4_dma_free(&src_host);
    return true;
}

/* =========================================================================
 * Test 7b: GFX12 Hardware DCC 64 KiB Alignment & SDMA7 COMPRESS Zero-Clear
 * ========================================================================= */
bool test_gfx12_dcc_bo_clear_and_align(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    constexpr uint64_t kDccAlign = 65536ULL; /* 64 KiB on 16-TCC Navi 44 */

    /* Pre-fill a 64 KiB VRAM block with 0xDEADBEEF, then release it so BO_CREATE reuses it */
    struct rdna4_vram_region dirty_reg{};
    CHECK(rdna4_vram_alloc(adev, kDccAlign, kDccAlign, false, &dirty_reg) == RDNA4_OK,
          "pre-fill vram_alloc failed");
    CHECK((dirty_reg.offset & (kDccAlign - 1ULL)) == 0ULL,
          "pre-fill region not 64 KiB aligned: 0x%llx", (unsigned long long)dirty_reg.offset);

    std::vector<uint32_t> poison(kDccAlign / sizeof(uint32_t), 0xDEADBEEFu);
    CHECK(adev->bus.vram_write(adev->bus.ctx, dirty_reg.offset, poison.data(), kDccAlign) == RDNA4_OK,
          "poison vram_write failed");

    std::vector<uint32_t> check_buf(kDccAlign / sizeof(uint32_t), 0u);
    CHECK(adev->bus.vram_read(adev->bus.ctx, dirty_reg.offset, check_buf.data(), kDccAlign) == RDNA4_OK,
          "poison vram_read verify failed");
    CHECK(check_buf.front() == 0xDEADBEEFu && check_buf.back() == 0xDEADBEEFu,
          "poison pattern not persisted in VRAM");

    const uint64_t expected_off = dirty_reg.offset;
    rdna4_vram_free(adev, &dirty_reg);

    struct rdna4_client_state *client = rdna4_client_open(adev);
    CHECK(client != nullptr, "rdna4_client_open failed");

    const auto st_before = sim.get_stats();

    /* Request a small 4 KiB NO_CPU_ACCESS | GFX12_DCC BO: must promote to 64 KiB align + SDMA clear */
    struct rdna4_uapi_bo_create_in bo_in{};
    bo_in.size      = 4096ULL;
    bo_in.alignment = 4096ULL;
    bo_in.domains   = RDNA4_DOMAIN_VRAM;
    bo_in.flags     = RDNA4_BO_NO_CPU_ACCESS | RDNA4_BO_GFX12_DCC;

    struct rdna4_uapi_bo_create_out bo_out{};
    size_t out_sz = sizeof(bo_out);
    int rc = rdna4_client_dispatch(client, RDNA4_UC_BO_CREATE,
                                   &bo_in, sizeof(bo_in), &bo_out, &out_sz);
    CHECK(rc == RDNA4_OK, "GFX12_DCC BO_CREATE failed (%d)", rc);
    CHECK(bo_out.actual_domain == RDNA4_DOMAIN_VRAM,
          "GFX12_DCC BO placed in wrong domain %u", bo_out.actual_domain);
    CHECK((bo_out.vram_offset & (kDccAlign - 1ULL)) == 0ULL,
          "GFX12_DCC BO offset 0x%llx not 64 KiB aligned",
          (unsigned long long)bo_out.vram_offset);
    CHECK(bo_out.allocated_size == kDccAlign,
          "GFX12_DCC BO size %llu != 64 KiB",
          (unsigned long long)bo_out.allocated_size);
    CHECK(bo_out.vram_offset == expected_off,
          "Expected VRAM reuse at 0x%llx, got 0x%llx",
          (unsigned long long)expected_off, (unsigned long long)bo_out.vram_offset);

    const auto st_after = sim.get_stats();
    CHECK(st_after.sdma_const_fills > st_before.sdma_const_fills,
          "GFX12_DCC BO_CREATE did not issue SDMA7 CONST_FILL");
    CHECK(st_after.sdma_const_fill_bytes >= st_before.sdma_const_fill_bytes + kDccAlign,
          "SDMA7 CONST_FILL cleared too few bytes (%llu < %llu)",
          (unsigned long long)(st_after.sdma_const_fill_bytes - st_before.sdma_const_fill_bytes),
          (unsigned long long)kDccAlign);
    CHECK(st_after.vm_faults == st_before.vm_faults,
          "Unexpected VM faults during SDMA7 DCC clear (%llu -> %llu)",
          (unsigned long long)st_before.vm_faults, (unsigned long long)st_after.vm_faults);

    /* Read back every dword of the allocated DCC VRAM range: must be 0x00000000 */
    std::fill(check_buf.begin(), check_buf.end(), 0x55555555u);
    CHECK(adev->bus.vram_read(adev->bus.ctx, bo_out.vram_offset, check_buf.data(), kDccAlign) == RDNA4_OK,
          "post-clear vram_read failed");
    for (size_t i = 0; i < check_buf.size(); ++i) {
        CHECK(check_buf[i] == 0x00000000u,
              "GFX12_DCC BO not zeroed at dw[%zu]: got 0x%08x (stale 0xDEADBEEF?)",
              i, check_buf[i]);
    }

    /* Map into GPUVM (attaching AMDGPU_PTE_DCC), then destroy while still mapped to test safe drain */
    struct rdna4_uapi_va_op_in va_in{};
    va_in.bo_handle  = bo_out.handle;
    va_in.opcode     = RDNA4_VA_OP_MAP;
    va_in.flags      = RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE;
    va_in.va_address = 0x0000000240000000ULL;
    va_in.map_size   = bo_out.allocated_size;
    CHECK(rdna4_client_dispatch(client, RDNA4_UC_VA_OP, &va_in, sizeof(va_in),
                                nullptr, nullptr) == RDNA4_OK,
          "GFX12_DCC VA_OP_MAP failed");
    CHECK(sim.get_stats().vm_faults == st_before.vm_faults,
          "Unexpected VM fault after GFX12_DCC VA_OP_MAP");

    CHECK(rdna4_client_dispatch(client, RDNA4_UC_BO_DESTROY, &bo_out.handle, sizeof(bo_out.handle),
                                nullptr, nullptr) == RDNA4_OK,
          "GFX12_DCC BO_DESTROY failed");

    rdna4_client_close(client);
    return true;
}

/* =========================================================================
 * Test 8: GFX 12.0.0 Multi-IB PM4 Submission + Shader EXEC Check + Hang Recovery
 * ========================================================================= */
bool test_gfx12_pm4_and_hang_recovery(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    struct rdna4_vm_context *vm = rdna4_vm_create(adev);
    CHECK(vm != nullptr, "vm_create failed");
    const uint32_t vmid = rdna4_vm_get_vmid(vm);
    sim.gmc_bind_vmid_root(vmid, rdna4_vm_get_pd_addr(vm), 3u);

    /* Allocate shader BO (EXECUTABLE), IB1 BO, and IB0 BO (chains into IB1!) */
    struct rdna4_vram_region shader_reg{}, ib0_reg{}, ib1_reg{};
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &shader_reg) == RDNA4_OK, "shader alloc");
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &ib0_reg) == RDNA4_OK, "ib0 alloc");
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &ib1_reg) == RDNA4_OK, "ib1 alloc");

    const uint64_t shader_va = 0x0000000101000000ULL;
    const uint64_t ib0_va    = 0x0000000101010000ULL;
    const uint64_t ib1_va    = 0x0000000101020000ULL;

    CHECK(rdna4_vm_map_vram(vm, shader_va, shader_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map shader VA");
    CHECK(rdna4_vm_map_vram(vm, ib0_va, ib0_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map ib0 VA");
    CHECK(rdna4_vm_map_vram(vm, ib1_va, ib1_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map ib1 VA");
    rdna4_gmc12_flush_tlb(adev, vmid, 0u);

    /* Populate shader BO with GFX12 s_endpgm (0xBF810000) */
    uint32_t shader_code[4] = { 0xBF810000u, 0xBF810000u, 0xBF810000u, 0xBF810000u };
    CHECK(adev->bus.vram_write(adev->bus.ctx, shader_reg.offset, shader_code, sizeof(shader_code)) == RDNA4_OK,
          "write shader");

    /* Build IB1: set PS shader PGM addr, emit DRAW_INDEX_AUTO */
    const uint64_t shader_va_shifted = shader_va >> 8;
    uint32_t ib1_dws[16]{};
    uint32_t n1 = 0u;
    ib1_dws[n1++] = RDNA4_PACKET3(PACKET3_SET_SH_REG, 2u);
    ib1_dws[n1++] = 0x08u; /* SPI_SHADER_PGM_LO_PS */
    ib1_dws[n1++] = static_cast<uint32_t>(shader_va_shifted & 0xFFFFFFFFULL);
    ib1_dws[n1++] = static_cast<uint32_t>(shader_va_shifted >> 32);
    ib1_dws[n1++] = RDNA4_PACKET3(PACKET3_DRAW_INDEX_AUTO, 1u);
    ib1_dws[n1++] = 3u; /* 1 triangle */
    ib1_dws[n1++] = 0u;
    ib1_dws[n1++] = RDNA4_PM4_NOP_DWORD;
    CHECK(adev->bus.vram_write(adev->bus.ctx, ib1_reg.offset, ib1_dws, n1 * 4u) == RDNA4_OK,
          "write ib1");

    /* Build IB0: ACQUIRE_MEM + chained INDIRECT_BUFFER -> IB1 */
    uint32_t ib0_dws[16]{};
    uint32_t n0 = 0u;
    ib0_dws[n0++] = RDNA4_PACKET3(PACKET3_HDP_FLUSH, 0u);
    ib0_dws[n0++] = 0u;
    ib0_dws[n0++] = RDNA4_PACKET3(PACKET3_INDIRECT_BUFFER, 2u);
    ib0_dws[n0++] = static_cast<uint32_t>(ib1_va & 0xFFFFFFFFULL);
    ib0_dws[n0++] = static_cast<uint32_t>(ib1_va >> 32);
    ib0_dws[n0++] = n1 | PACKET3_INDIRECT_BUFFER_VALID | PACKET3_INDIRECT_BUFFER_VMID(vmid);
    CHECK(adev->bus.vram_write(adev->bus.ctx, ib0_reg.offset, ib0_dws, n0 * 4u) == RDNA4_OK,
          "write ib0");

    const auto st_before = sim.get_stats();

    struct rdna4_uapi_cs_submit_in cs{};
    cs.ip_type     = RDNA4_HW_IP_GFX;
    cs.ip_instance = 0u;
    cs.num_ibs     = 1u;
    cs.ibs[0].gpu_addr = ib0_va;
    cs.ibs[0].dw_count = n0;

    struct rdna4_uapi_cs_submit_out cs_out{};
    CHECK(rdna4_sched_submit(adev, vm, &cs, &cs_out) == RDNA4_OK, "GFX CS submit failed");
    CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_GFX, 0u, cs_out.seqno, 1000u) == RDNA4_OK,
          "GFX CS fence wait timed out");

    const auto st_after = sim.get_stats();
    CHECK(st_after.pm4_ibs_executed >= st_before.pm4_ibs_executed + 2ULL,
          "Expected >= 2 chained IBs executed, delta=%llu",
          (unsigned long long)(st_after.pm4_ibs_executed - st_before.pm4_ibs_executed));
    CHECK(st_after.pm4_draws >= st_before.pm4_draws + 1ULL, "Expected >= 1 draw call parsed");
    CHECK(st_after.pm4_shader_fetches_verified >= st_before.pm4_shader_fetches_verified + 1ULL,
          "Expected EXECUTABLE shader fetch verification");
    CHECK(st_after.ih_gfx_eop_ivs >= st_before.ih_gfx_eop_ivs + 1ULL,
          "Expected GFX EOP IH 7.0 IRQ");

    /* Now inject a deterministic GFX queue hang -> verify timeout -> MES soft reset -> recovery! */
    sim.inject_gfx_hang(true);

    struct rdna4_uapi_cs_submit_out hung_out{};
    CHECK(rdna4_sched_submit(adev, vm, &cs, &hung_out) == RDNA4_OK, "Hung GFX CS submit");
    int wait_rc = rdna4_sched_wait_fence(adev, RDNA4_HW_IP_GFX, 0u, hung_out.seqno, 50u);
    CHECK(wait_rc == RDNA4_ERR_TIMEOUT, "Expected RDNA4_ERR_TIMEOUT on hung queue, got %d", wait_rc);

    CHECK(rdna4_sched_reset_ring(adev, RDNA4_HW_IP_GFX, 0u) == RDNA4_OK,
          "MES soft reset of hung GFX ring failed");
    CHECK(sim.get_stats().mes_resets >= 1u, "MES reset counter did not increment");

    /* Submit fresh work after recovery and verify it succeeds cleanly! */
    struct rdna4_uapi_cs_submit_out rec_out{};
    CHECK(rdna4_sched_submit(adev, vm, &cs, &rec_out) == RDNA4_OK, "Post-reset GFX CS submit");
    CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_GFX, 0u, rec_out.seqno, 1000u) == RDNA4_OK,
          "Post-reset GFX CS fence failed to complete!");

    (void)rdna4_vm_unmap(vm, shader_va, 4096ULL);
    (void)rdna4_vm_unmap(vm, ib0_va, 4096ULL);
    (void)rdna4_vm_unmap(vm, ib1_va, 4096ULL);
    rdna4_vram_free(adev, &shader_reg);
    rdna4_vram_free(adev, &ib0_reg);
    rdna4_vram_free(adev, &ib1_reg);
    rdna4_vm_destroy(vm);
    return true;
}

/* =========================================================================
 * Test 8b: Ring Wraparound (>2 Revolutions) & Multi-IB Stress (GFX/Compute/SDMA)
 * ========================================================================= */
bool test_ring_wraparound_and_multi_ib(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    struct rdna4_vm_context *vm = rdna4_vm_create(adev);
    CHECK(vm != nullptr, "vm_create failed");
    const uint32_t vmid = rdna4_vm_get_vmid(vm);
    sim.gmc_bind_vmid_root(vmid, rdna4_vm_get_pd_addr(vm), 3u);

    /* Allocate shader BO, 4 PM4 IB BOs, 4 SDMA IB BOs, and a scratch BO */
    struct rdna4_vram_region shader_reg{}, pm4_ib_reg{}, sdma_ib_reg{}, scratch_reg{};
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &shader_reg) == RDNA4_OK, "shader alloc");
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &pm4_ib_reg) == RDNA4_OK, "pm4 ib alloc");
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &sdma_ib_reg) == RDNA4_OK, "sdma ib alloc");
    CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &scratch_reg) == RDNA4_OK, "scratch alloc");

    const uint64_t shader_va  = 0x0000000102000000ULL;
    const uint64_t pm4_ib_va  = 0x0000000102010000ULL;
    const uint64_t sdma_ib_va = 0x0000000102020000ULL;
    const uint64_t scratch_va = 0x0000000102030000ULL;

    CHECK(rdna4_vm_map_vram(vm, shader_va, shader_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map shader VA");
    CHECK(rdna4_vm_map_vram(vm, pm4_ib_va, pm4_ib_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map pm4 ib VA");
    CHECK(rdna4_vm_map_vram(vm, sdma_ib_va, sdma_ib_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
          "map sdma ib VA");
    CHECK(rdna4_vm_map_vram(vm, scratch_va, scratch_reg.offset, 4096ULL,
                            RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE) == RDNA4_OK,
          "map scratch VA");
    rdna4_gmc12_flush_tlb(adev, vmid, 0u);

    /* Populate executable shader (GFX12 s_endpgm) */
    uint32_t shader_code[4] = { 0xBF810000u, 0xBF810000u, 0xBF810000u, 0xBF810000u };
    CHECK(adev->bus.vram_write(adev->bus.ctx, shader_reg.offset, shader_code, sizeof(shader_code)) == RDNA4_OK,
          "write shader");

    /* Build 4 distinct 256-byte PM4 IBs inside pm4_ib_reg:
     *   IB 0..3: set CS PGM addr + DISPATCH_DIRECT (works on both GFX and Compute) */
    const uint64_t shader_va_shifted = shader_va >> 8;
    uint32_t pm4_page[1024]{};
    uint32_t pm4_ib_dws = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t *dst = &pm4_page[i * 64u];
        uint32_t n = 0u;
        dst[n++] = RDNA4_PACKET3(PACKET3_SET_SH_REG, 2u);
        dst[n++] = 0x20Cu; /* COMPUTE_PGM_LO */
        dst[n++] = static_cast<uint32_t>(shader_va_shifted & 0xFFFFFFFFULL);
        dst[n++] = static_cast<uint32_t>(shader_va_shifted >> 32);
        dst[n++] = RDNA4_PACKET3(PACKET3_DISPATCH_DIRECT, 3u);
        dst[n++] = 1u;
        dst[n++] = 1u;
        dst[n++] = 1u;
        dst[n++] = 0u;
        dst[n++] = RDNA4_PM4_NOP_DWORD;
        pm4_ib_dws = n;
    }
    CHECK(adev->bus.vram_write(adev->bus.ctx, pm4_ib_reg.offset, pm4_page, sizeof(pm4_page)) == RDNA4_OK,
          "write pm4 IBs");

    /* Build 4 distinct 256-byte SDMA IBs inside sdma_ib_reg:
     *   Each IB issues an SDMA_OP_WRITE writing (0xA5000000 | i) to scratch_va + i*4. */
    uint32_t sdma_page[1024]{};
    uint32_t sdma_ib_dws = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t *dst = &sdma_page[i * 64u];
        uint32_t n = 0u;
        const uint64_t out_va = scratch_va + static_cast<uint64_t>(i) * 4ULL;
        dst[n++] = SDMA_PKT_HEADER(SDMA_OP_WRITE, 0u);
        dst[n++] = static_cast<uint32_t>(out_va & 0xFFFFFFFFULL);
        dst[n++] = static_cast<uint32_t>(out_va >> 32);
        dst[n++] = 0u; /* count - 1 => 1 dword */
        dst[n++] = 0xA5000000u | i;
        dst[n++] = SDMA_PKT_HEADER(SDMA_OP_NOP, 0u);
        sdma_ib_dws = n;
    }
    CHECK(adev->bus.vram_write(adev->bus.ctx, sdma_ib_reg.offset, sdma_page, sizeof(sdma_page)) == RDNA4_OK,
          "write sdma IBs");

    /* Negative validation: gpu_addr == 0 MUST be rejected with RDNA4_ERR_INVAL */
    {
        struct rdna4_uapi_cs_submit_in bad{};
        bad.ip_type         = RDNA4_HW_IP_GFX;
        bad.ip_instance     = 0u;
        bad.num_ibs         = 1u;
        bad.ibs[0].gpu_addr = 0ULL;
        bad.ibs[0].dw_count = 4u;
        struct rdna4_uapi_cs_submit_out bad_out{};
        CHECK(rdna4_sched_submit(adev, vm, &bad, &bad_out) == RDNA4_ERR_INVAL,
              "Expected RDNA4_ERR_INVAL for gpu_addr == 0");
    }

    const auto st0 = sim.get_stats();
    const uint64_t gfx_wptr0  = adev->gfx_ring.wptr;
    const uint64_t comp_wptr0 = adev->compute_rings[0].wptr;
    const uint64_t sdma_wptr0 = adev->sdma_rings[0].wptr;

    /* 1) GFX ring wraparound: 160 submits * 4 IBs = 640 IBs (>2.5 revolutions of 16,384-dw ring) */
    struct rdna4_uapi_cs_submit_in gfx_cs{};
    gfx_cs.ip_type     = RDNA4_HW_IP_GFX;
    gfx_cs.ip_instance = 0u;
    gfx_cs.num_ibs     = 4u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        gfx_cs.ibs[i].gpu_addr = pm4_ib_va + static_cast<uint64_t>(i) * 256ULL;
        gfx_cs.ibs[i].dw_count = pm4_ib_dws;
    }
    uint64_t last_gfx_seq = 0ULL;
    for (uint32_t s = 0u; s < 160u; ++s) {
        struct rdna4_uapi_cs_submit_out out{};
        CHECK(rdna4_sched_submit(adev, vm, &gfx_cs, &out) == RDNA4_OK,
              "GFX wraparound submit %u failed", s);
        last_gfx_seq = out.seqno;
        /* Drain every 8 pipelined submits to exercise both pipelining and wraparound */
        if (((s + 1u) & 7u) == 0u) {
            CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_GFX, 0u, last_gfx_seq, 1000u) == RDNA4_OK,
                  "GFX wraparound fence wait failed at submit %u", s);
        }
    }
    CHECK(adev->gfx_ring.wptr >= gfx_wptr0 + 2ULL * adev->gfx_ring.ring_size_dw,
          "GFX ring did not wrap >= 2 revolutions: delta_dw=%llu ring_dw=%u",
          (unsigned long long)(adev->gfx_ring.wptr - gfx_wptr0),
          adev->gfx_ring.ring_size_dw);

    /* 2) Compute ring wraparound: 80 submits * 4 IBs = 320 IBs (>2.5 revolutions of 8,192-dw ring) */
    struct rdna4_uapi_cs_submit_in comp_cs = gfx_cs;
    comp_cs.ip_type     = RDNA4_HW_IP_COMPUTE;
    comp_cs.ip_instance = 0u;
    uint64_t last_comp_seq = 0ULL;
    for (uint32_t s = 0u; s < 80u; ++s) {
        struct rdna4_uapi_cs_submit_out out{};
        CHECK(rdna4_sched_submit(adev, vm, &comp_cs, &out) == RDNA4_OK,
              "Compute wraparound submit %u failed", s);
        last_comp_seq = out.seqno;
        if (((s + 1u) & 7u) == 0u) {
            CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_COMPUTE, 0u, last_comp_seq, 1000u) == RDNA4_OK,
                  "Compute wraparound fence wait failed at submit %u", s);
        }
    }
    CHECK(adev->compute_rings[0].wptr >= comp_wptr0 + 2ULL * adev->compute_rings[0].ring_size_dw,
          "Compute ring did not wrap >= 2 revolutions: delta_dw=%llu ring_dw=%u",
          (unsigned long long)(adev->compute_rings[0].wptr - comp_wptr0),
          adev->compute_rings[0].ring_size_dw);

    /* 3) SDMA ring wraparound: 384 submits * 4 IBs = 1536 IBs (>2 revolutions of 8,192-dw ring) */
    struct rdna4_uapi_cs_submit_in sdma_cs{};
    sdma_cs.ip_type     = RDNA4_HW_IP_DMA;
    sdma_cs.ip_instance = 0u;
    sdma_cs.num_ibs     = 4u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        sdma_cs.ibs[i].gpu_addr = sdma_ib_va + static_cast<uint64_t>(i) * 256ULL;
        sdma_cs.ibs[i].dw_count = sdma_ib_dws;
    }
    uint64_t last_sdma_seq = 0ULL;
    for (uint32_t s = 0u; s < 384u; ++s) {
        struct rdna4_uapi_cs_submit_out out{};
        CHECK(rdna4_sched_submit(adev, vm, &sdma_cs, &out) == RDNA4_OK,
              "SDMA wraparound submit %u failed", s);
        last_sdma_seq = out.seqno;
        if (((s + 1u) & 15u) == 0u) {
            CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, 0u, last_sdma_seq, 1000u) == RDNA4_OK,
                  "SDMA wraparound fence wait failed at submit %u", s);
        }
    }
    CHECK(adev->sdma_rings[0].wptr >= sdma_wptr0 + 2ULL * adev->sdma_rings[0].ring_size_dw,
          "SDMA ring did not wrap >= 2 revolutions: delta_dw=%llu ring_dw=%u",
          (unsigned long long)(adev->sdma_rings[0].wptr - sdma_wptr0),
          adev->sdma_rings[0].ring_size_dw);

    /* Verify every multi-IB executed cleanly with zero errors or VM faults */
    const auto st1 = sim.get_stats();
    CHECK(st1.pm4_errors == st0.pm4_errors,
          "Unexpected PM4 errors during wraparound stress: %llu -> %llu",
          (unsigned long long)st0.pm4_errors, (unsigned long long)st1.pm4_errors);
    CHECK(st1.vm_faults == st0.vm_faults,
          "Unexpected VM faults during wraparound stress: %llu -> %llu",
          (unsigned long long)st0.vm_faults, (unsigned long long)st1.vm_faults);
    CHECK(st1.pm4_ibs_executed >= st0.pm4_ibs_executed + (160ULL + 80ULL) * 4ULL,
          "Expected >= 960 PM4 IBs executed, got delta=%llu",
          (unsigned long long)(st1.pm4_ibs_executed - st0.pm4_ibs_executed));
    CHECK(st1.pm4_dispatches >= st0.pm4_dispatches + (160ULL + 80ULL) * 4ULL,
          "Expected >= 960 dispatches executed, got delta=%llu",
          (unsigned long long)(st1.pm4_dispatches - st0.pm4_dispatches));

    /* Verify SDMA multi-IB writes actually landed in scratch VRAM */
    uint32_t scratch_vals[4]{};
    CHECK(adev->bus.vram_read(adev->bus.ctx, scratch_reg.offset, scratch_vals, sizeof(scratch_vals)) == RDNA4_OK,
          "read scratch VRAM");
    for (uint32_t i = 0u; i < 4u; ++i) {
        CHECK(scratch_vals[i] == (0xA5000000u | i),
              "SDMA multi-IB write mismatch at slot %u: got 0x%08x", i, scratch_vals[i]);
    }

    (void)rdna4_vm_unmap(vm, shader_va, 4096ULL);
    (void)rdna4_vm_unmap(vm, pm4_ib_va, 4096ULL);
    (void)rdna4_vm_unmap(vm, sdma_ib_va, 4096ULL);
    (void)rdna4_vm_unmap(vm, scratch_va, 4096ULL);
    rdna4_vram_free(adev, &shader_reg);
    rdna4_vram_free(adev, &pm4_ib_reg);
    rdna4_vram_free(adev, &sdma_ib_reg);
    rdna4_vram_free(adev, &scratch_reg);
    rdna4_vm_destroy(vm);
    return true;
}

/* =========================================================================
 * Test 8c: Dynamic VMID Multiplexing Across 12 Concurrent Clients (>7 HW VMIDs)
 * ========================================================================= */
bool test_dynamic_vmid_multiplexing(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    constexpr uint32_t kNumClients = 12u; /* Exceeds 7 HW VMIDs (1..7) */
    const uint64_t kSharedPm4IbVa  = 0x0000000200000000ULL;
    const uint64_t kSharedSdmaIbVa = 0x0000000200010000ULL;
    const uint64_t kSharedOutVa    = 0x0000000200020000ULL;

    struct ClientCtx {
        struct rdna4_vm_context *vm = nullptr;
        struct rdna4_vram_region pm4_ib{};
        struct rdna4_vram_region sdma_ib{};
        struct rdna4_vram_region out_buf{};
    };
    std::vector<ClientCtx> clients(kNumClients);

    const auto st0 = sim.get_stats();

    /* Create 12 concurrent VMs and map distinct physical VRAM to IDENTICAL GPUVAs */
    for (uint32_t c = 0u; c < kNumClients; ++c) {
        auto &cl = clients[c];
        cl.vm = rdna4_vm_create(adev);
        CHECK(cl.vm != nullptr, "rdna4_vm_create failed for concurrent client %u", c);
        CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &cl.pm4_ib) == RDNA4_OK, "pm4_ib alloc");
        CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &cl.sdma_ib) == RDNA4_OK, "sdma_ib alloc");
        CHECK(rdna4_vram_alloc(adev, 4096ULL, 4096ULL, true, &cl.out_buf) == RDNA4_OK, "out_buf alloc");

        uint32_t zeros[4] = { 0u, 0u, 0u, 0u };
        CHECK(adev->bus.vram_write(adev->bus.ctx, cl.out_buf.offset, zeros, sizeof(zeros)) == RDNA4_OK,
              "zero out_buf");

        CHECK(rdna4_vm_map_vram(cl.vm, kSharedPm4IbVa, cl.pm4_ib.offset, 4096ULL,
                                RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
              "map pm4_ib client %u", c);
        CHECK(rdna4_vm_map_vram(cl.vm, kSharedSdmaIbVa, cl.sdma_ib.offset, 4096ULL,
                                RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE) == RDNA4_OK,
              "map sdma_ib client %u", c);
        CHECK(rdna4_vm_map_vram(cl.vm, kSharedOutVa, cl.out_buf.offset, 4096ULL,
                                RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE) == RDNA4_OK,
              "map out_buf client %u", c);

        /* PM4 IB: WRITE_DATA unique tag (0xD00D0000 | c) to kSharedOutVa */
        uint32_t pm4[8]{};
        pm4[0] = RDNA4_PACKET3(PACKET3_WRITE_DATA, 3u);
        pm4[1] = WRITE_DATA_DST_SEL(WRITE_DATA_DST_MEMORY) | WRITE_DATA_WR_CONFIRM;
        pm4[2] = static_cast<uint32_t>(kSharedOutVa & 0xFFFFFFFCULL);
        pm4[3] = static_cast<uint32_t>(kSharedOutVa >> 32);
        pm4[4] = 0xD00D0000u | c;
        pm4[5] = RDNA4_PM4_NOP_DWORD;
        CHECK(adev->bus.vram_write(adev->bus.ctx, cl.pm4_ib.offset, pm4, 6u * 4u) == RDNA4_OK,
              "write pm4_ib client %u", c);

        /* SDMA IB: SDMA_OP_WRITE unique tag (0x5D0A0000 | c) to kSharedOutVa + 4 */
        const uint64_t sdma_dst = kSharedOutVa + 4ULL;
        uint32_t sdma[8]{};
        sdma[0] = SDMA_PKT_HEADER(SDMA_OP_WRITE, 0u);
        sdma[1] = static_cast<uint32_t>(sdma_dst & 0xFFFFFFFFULL);
        sdma[2] = static_cast<uint32_t>(sdma_dst >> 32);
        sdma[3] = 0u; /* 1 dword */
        sdma[4] = 0x5D0A0000u | c;
        sdma[5] = SDMA_PKT_HEADER(SDMA_OP_NOP, 0u);
        CHECK(adev->bus.vram_write(adev->bus.ctx, cl.sdma_ib.offset, sdma, 6u * 4u) == RDNA4_OK,
              "write sdma_ib client %u", c);
    }

    /* Submit GFX + Compute + SDMA across all 12 clients without manual gmc_bind_vmid_root */
    for (uint32_t round = 0u; round < 2u; ++round) {
        for (uint32_t c = 0u; c < kNumClients; ++c) {
            struct rdna4_uapi_cs_submit_in cs{};
            cs.ip_type         = (round == 0u) ? RDNA4_HW_IP_GFX : RDNA4_HW_IP_COMPUTE;
            cs.ip_instance     = 0u;
            cs.num_ibs         = 1u;
            cs.ibs[0].gpu_addr = kSharedPm4IbVa;
            cs.ibs[0].dw_count = 6u;
            struct rdna4_uapi_cs_submit_out out{};
            CHECK(rdna4_sched_submit(adev, clients[c].vm, &cs, &out) == RDNA4_OK,
                  "PM4 dynamic VMID submit failed (round=%u client=%u)", round, c);
            CHECK(rdna4_sched_wait_fence(adev, (enum rdna4_ip_type)cs.ip_type, 0u, out.seqno, 1000u) == RDNA4_OK,
                  "PM4 dynamic VMID fence timeout (round=%u client=%u)", round, c);
        }
    }

    for (uint32_t c = 0u; c < kNumClients; ++c) {
        struct rdna4_uapi_cs_submit_in cs{};
        cs.ip_type         = RDNA4_HW_IP_DMA;
        cs.ip_instance     = 0u;
        cs.num_ibs         = 1u;
        cs.ibs[0].gpu_addr = kSharedSdmaIbVa;
        cs.ibs[0].dw_count = 6u;
        struct rdna4_uapi_cs_submit_out out{};
        CHECK(rdna4_sched_submit(adev, clients[c].vm, &cs, &out) == RDNA4_OK,
              "SDMA dynamic VMID submit failed (client=%u)", c);
        CHECK(rdna4_sched_wait_fence(adev, RDNA4_HW_IP_DMA, 0u, out.seqno, 1000u) == RDNA4_OK,
              "SDMA dynamic VMID fence timeout (client=%u)", c);
    }

    /* Verify strict isolation: every client got its own exact tokens, zero cross-client leaks */
    for (uint32_t c = 0u; c < kNumClients; ++c) {
        uint32_t vals[2]{};
        CHECK(adev->bus.vram_read(adev->bus.ctx, clients[c].out_buf.offset, vals, sizeof(vals)) == RDNA4_OK,
              "read out_buf client %u", c);
        CHECK(vals[0] == (0xD00D0000u | c),
              "GFX/Compute VMID isolation mismatch client %u: got 0x%08x expected 0x%08x",
              c, vals[0], 0xD00D0000u | c);
        CHECK(vals[1] == (0x5D0A0000u | c),
              "SDMA VMID isolation mismatch client %u: got 0x%08x expected 0x%08x",
              c, vals[1], 0x5D0A0000u | c);
    }

    const auto st1 = sim.get_stats();
    CHECK(st1.vm_faults == st0.vm_faults,
          "Unexpected VM faults during 12-client dynamic VMID multiplexing: %llu -> %llu",
          (unsigned long long)st0.vm_faults, (unsigned long long)st1.vm_faults);
    CHECK(st1.pm4_errors == st0.pm4_errors,
          "Unexpected PM4 errors during 12-client dynamic VMID multiplexing: %llu -> %llu",
          (unsigned long long)st0.pm4_errors, (unsigned long long)st1.pm4_errors);

    for (uint32_t c = 0u; c < kNumClients; ++c) {
        (void)rdna4_vm_unmap(clients[c].vm, kSharedPm4IbVa, 4096ULL);
        (void)rdna4_vm_unmap(clients[c].vm, kSharedSdmaIbVa, 4096ULL);
        (void)rdna4_vm_unmap(clients[c].vm, kSharedOutVa, 4096ULL);
        rdna4_vram_free(adev, &clients[c].pm4_ib);
        rdna4_vram_free(adev, &clients[c].sdma_ib);
        rdna4_vram_free(adev, &clients[c].out_buf);
        rdna4_vm_destroy(clients[c].vm);
    }
    return true;
}

/* =========================================================================
 * Test 9: DCN 4.0.1 EDID Modeset & Tear-Free Flip + VBLANK IRQ
 * ========================================================================= */
bool test_dcn401_display(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    CHECK(adev->display.active, "DCN 4.0.1 display not active");
    CHECK(adev->display.num_modes >= 2u, "Expected >= 2 EDID modes, got %u", adev->display.num_modes);
    CHECK(adev->display.modes[0].width == 2560u && adev->display.modes[0].height == 1440u,
          "Expected preferred 2560x1440 mode, got %ux%u",
          adev->display.modes[0].width, adev->display.modes[0].height);
    CHECK(adev->display.modes[0].refresh_hz >= 143u && adev->display.modes[0].refresh_hz <= 145u,
          "Expected 144Hz preferred mode, got %uHz", adev->display.modes[0].refresh_hz);

    CHECK(rdna4_dcn401_modeset(adev, 0u) == RDNA4_OK, "DCN modeset failed");

    struct rdna4_vram_region fb_reg{};
    const uint64_t fb_size = 2560ULL * 1440ULL * 4ULL;
    CHECK(rdna4_vram_alloc(adev, fb_size, 65536ULL, true, &fb_reg) == RDNA4_OK, "FB alloc");

    struct rdna4_uapi_display_flip_in flip{};
    flip.pipe_index   = 0u;
    flip.width        = 2560u;
    flip.height       = 1440u;
    flip.stride_bytes = 2560u * 4u;
    flip.format       = 0u; /* BGRA8888 */
    flip.flags        = 1u; /* VSYNC */

    const uint64_t vblanks_before = adev->ih.dcn_vblank_irqs;
    CHECK(rdna4_dcn401_flip(adev, &flip, fb_reg.offset) == RDNA4_OK, "DCN flip failed");

    const auto st = sim.get_stats();
    CHECK(st.dcn_modesets >= 1u && st.dcn_flips >= 1u,
          "DCN stats unexpected: modesets=%u flips=%u", st.dcn_modesets, st.dcn_flips);
    CHECK(adev->ih.dcn_vblank_irqs >= vblanks_before + 1ULL || st.dcn_vblanks >= 1u,
          "DCN VBLANK IRQ not fired");

    rdna4_vram_free(adev, &fb_reg);
    return true;
}

/* =========================================================================
 * Test 10: Multi-In-Flight Timeline Syncobj Queue (Zink screen->sem Repro)
 * ========================================================================= */
bool test_timeline_syncobj_multi_inflight(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    struct rdna4_client_state *c = rdna4_client_open(adev);
    CHECK(c != nullptr, "rdna4_client_open failed");

    /* Verify RDNA4_CAP_CS_COMPLETED_SEQNO is advertised in GET_INFO */
    struct rdna4_uapi_hw_info hw_info{};
    size_t hw_info_sz = sizeof(hw_info);
    CHECK(rdna4_client_dispatch(c, RDNA4_UC_GET_INFO, nullptr, 0u,
                                &hw_info, &hw_info_sz) == RDNA4_OK,
          "GET_INFO failed in timeline syncobj test");
    CHECK((hw_info.marketing_flags & RDNA4_CAP_CS_COMPLETED_SEQNO) != 0u,
          "RDNA4_CAP_CS_COMPLETED_SEQNO not advertised in marketing_flags=0x%x",
          hw_info.marketing_flags);

    auto syncobj_op = [&](struct rdna4_uapi_syncobj_in &in, struct rdna4_uapi_syncobj_out &out) -> int {
        size_t out_sz = sizeof(out);
        std::memset(&out, 0, sizeof(out));
        return rdna4_client_dispatch(c, RDNA4_UC_SYNCOBJ_OP, &in, sizeof(in), &out, &out_sz);
    };

    /* Create timeline syncobj (so_tl) and binary transfer destination (so_dst) */
    struct rdna4_uapi_syncobj_in  sin{};
    struct rdna4_uapi_syncobj_out sout{};
    sin.opcode = RDNA4_SYNCOBJ_CREATE;
    CHECK(syncobj_op(sin, sout) == RDNA4_OK && sout.handle != 0u, "create so_tl");
    const uint32_t so_tl = sout.handle;
    CHECK(syncobj_op(sin, sout) == RDNA4_OK && sout.handle != 0u, "create so_dst");
    const uint32_t so_dst = sout.handle;

    /* Create a 4 KiB VRAM IB filled with PM4 NOPs and map it into the client VM */
    struct rdna4_uapi_bo_create_in bo_in{};
    struct rdna4_uapi_bo_create_out bo_out{};
    size_t bo_out_sz = sizeof(bo_out);
    bo_in.size    = 4096ULL;
    bo_in.domains = RDNA4_DOMAIN_VRAM;
    bo_in.flags   = RDNA4_BO_CPU_ACCESS_REQUIRED;
    CHECK(rdna4_client_dispatch(c, RDNA4_UC_BO_CREATE, &bo_in, sizeof(bo_in),
                                &bo_out, &bo_out_sz) == RDNA4_OK,
          "create IB BO for timeline syncobj test");
    uint32_t nops[4] = {
        RDNA4_PM4_NOP_DWORD, RDNA4_PM4_NOP_DWORD, RDNA4_PM4_NOP_DWORD, RDNA4_PM4_NOP_DWORD
    };
    CHECK(adev->bus.vram_write(adev->bus.ctx, bo_out.vram_offset, nops, sizeof(nops)) == RDNA4_OK,
          "write PM4 NOPs to IB BO");

    const uint64_t ib_va = 0x0000000190000000ULL;
    struct rdna4_uapi_va_op_in va_in{};
    va_in.bo_handle  = bo_out.handle;
    va_in.opcode     = RDNA4_VA_OP_MAP;
    va_in.flags      = RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE;
    va_in.va_address = ib_va;
    va_in.map_size   = 4096ULL;
    CHECK(rdna4_client_dispatch(c, RDNA4_UC_VA_OP, &va_in, sizeof(va_in),
                                nullptr, nullptr) == RDNA4_OK,
          "map IB BO for timeline syncobj test");

    /* Pause GFX ring execution so multiple timeline points stay in flight simultaneously */
    struct rdna4_ring *ring = &adev->gfx_ring;
    CHECK(ring->wb_buf.cpu_addr != nullptr, "GFX ring wb_buf not mapped");
    volatile uint32_t *wb_rptr32 =
        reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(ring->wb_buf.cpu_addr));
    volatile uint64_t *wb_fence =
        reinterpret_cast<volatile uint64_t *>(static_cast<uint8_t *>(ring->wb_buf.cpu_addr) + 0x80u);

    sim.inject_gfx_hang(true);

    auto submit_tl = [&](uint64_t point, uint64_t &out_seq) -> bool {
        struct rdna4_uapi_cs_submit_in cs{};
        struct rdna4_uapi_cs_submit_out cs_out{};
        size_t cs_out_sz = sizeof(cs_out);
        cs.ip_type                    = RDNA4_HW_IP_GFX;
        cs.ip_instance                = 0u;
        cs.num_ibs                    = 1u;
        cs.ibs[0].gpu_addr            = ib_va;
        cs.ibs[0].dw_count            = 4u;
        cs.num_signal_syncobjs        = 1u;
        cs.signal_syncobjs[0].handle  = so_tl;
        cs.signal_syncobjs[0].point   = point;
        int rc = rdna4_client_dispatch(c, RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs), &cs_out, &cs_out_sz);
        if (rc != RDNA4_OK)
            return false;
        /* Advance prefetched rptr while keeping wb_fence frozen so >64 submits fit in flight */
        *wb_rptr32 = static_cast<uint32_t>(ring->wptr & ring->buf_mask);
        out_seq = cs_out.seqno;
        return true;
    };

    uint64_t seq1 = 0, seq2 = 0, seq3 = 0;
    CHECK(submit_tl(10ULL, seq1), "submit pt=10");
    CHECK(submit_tl(11ULL, seq2), "submit pt=11");
    CHECK(submit_tl(12ULL, seq3), "submit pt=12");
    CHECK(seq1 < seq2 && seq2 < seq3, "seqnos not strictly monotonic: %llu %llu %llu",
          (unsigned long long)seq1, (unsigned long long)seq2, (unsigned long long)seq3);

    /* Transfer explicit timeline point 11 -> binary so_dst while 10/11/12 are all in flight */
    std::memset(&sin, 0, sizeof(sin));
    sin.opcode           = RDNA4_SYNCOBJ_TRANSFER;
    sin.count            = 2u;
    sin.points[0].handle = so_tl;
    sin.points[0].point  = 11ULL;
    sin.points[1].handle = so_dst;
    sin.points[1].point  = 0ULL;
    CHECK(syncobj_op(sin, sout) == RDNA4_OK, "transfer pt=11 -> so_dst");

    auto query_so = [&](uint32_t h, uint64_t &val) -> bool {
        struct rdna4_uapi_syncobj_in qin{};
        struct rdna4_uapi_syncobj_out qout{};
        qin.opcode           = RDNA4_SYNCOBJ_QUERY;
        qin.count            = 1u;
        qin.points[0].handle = h;
        if (syncobj_op(qin, qout) != RDNA4_OK)
            return false;
        val = qout.value;
        return true;
    };
    auto poll_wait_flags = [&](uint32_t h, uint64_t pt, uint32_t extra_flags) -> int {
        struct rdna4_uapi_syncobj_in win{};
        struct rdna4_uapi_syncobj_out wout{};
        win.opcode           = RDNA4_SYNCOBJ_WAIT;
        win.count            = 1u;
        win.flags            = RDNA4_SYNCOBJ_FLAG_WAIT_ALL | extra_flags;
        win.timeout_ns       = 0ULL;
        win.points[0].handle = h;
        win.points[0].point  = pt;
        return syncobj_op(win, wout);
    };
    auto poll_wait = [&](uint32_t h, uint64_t pt) -> int {
        return poll_wait_flags(h, pt, 0u);
    };

    /* Before any seqno retires: QUERY == 0, completion WAIT == TIMEOUT,
     * WAIT_AVAILABLE == OK for submitted points and TIMEOUT for unsubmitted future points */
    uint64_t val = 999ULL;
    CHECK(query_so(so_tl, val) && val == 0ULL, "expected QUERY=0 before retire, got %llu",
          (unsigned long long)val);
    CHECK(poll_wait(so_tl, 10ULL) == RDNA4_ERR_TIMEOUT, "pt=10 should still be pending");
    CHECK(poll_wait(so_dst, 0ULL) == RDNA4_ERR_TIMEOUT, "so_dst should still be pending");
    CHECK(poll_wait_flags(so_tl, 10ULL, RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE) == RDNA4_OK,
          "WAIT_AVAILABLE must succeed immediately for submitted pending pt=10");
    CHECK(poll_wait_flags(so_dst, 0ULL, RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE) == RDNA4_OK,
          "WAIT_AVAILABLE must succeed immediately for transferred pending so_dst");
    CHECK(poll_wait_flags(so_tl, 999ULL, RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE) == RDNA4_ERR_TIMEOUT,
          "WAIT_AVAILABLE must timeout for unsubmitted future pt=999");

    /* Retire ONLY Frame 1 (seq1): pt=10 MUST signal immediately while pt=11/12 remain pending */
    *wb_fence = seq1;
    CHECK(query_so(so_tl, val) && val == 10ULL, "expected QUERY=10 after seq1, got %llu",
          (unsigned long long)val);
    CHECK(poll_wait(so_tl, 10ULL) == RDNA4_OK, "pt=10 must signal immediately when seq1 retires");
    CHECK(poll_wait(so_tl, 11ULL) == RDNA4_ERR_TIMEOUT, "pt=11 must remain pending after seq1");
    CHECK(poll_wait(so_dst, 0ULL) == RDNA4_ERR_TIMEOUT, "so_dst must remain pending after seq1");

    /* Retire Frame 2 (seq2): pt=11 AND transferred so_dst MUST signal while pt=12 stays pending */
    *wb_fence = seq2;
    CHECK(query_so(so_tl, val) && val == 11ULL, "expected QUERY=11 after seq2, got %llu",
          (unsigned long long)val);
    CHECK(poll_wait(so_tl, 11ULL) == RDNA4_OK, "pt=11 must signal immediately when seq2 retires");
    CHECK(poll_wait(so_dst, 0ULL) == RDNA4_OK,
          "so_dst must signal on seq2 (transfer must bind seq2, not latest seq3)");
    CHECK(poll_wait(so_tl, 12ULL) == RDNA4_ERR_TIMEOUT, "pt=12 must remain pending after seq2");

    /* Retire Frame 3 (seq3) so queue starts clean before 70-submit & >128 overflow tests */
    *wb_fence = seq3;
    CHECK(query_so(so_tl, val) && val == 12ULL, "expected QUERY=12 after seq3, got %llu",
          (unsigned long long)val);

    /* Verify RDNA4_CS_FLAG_RET_COMPLETED_SEQNO piggybacks exact retired watermark on CS_SUBMIT */
    {
        struct rdna4_uapi_cs_submit_in cs{};
        struct rdna4_uapi_cs_submit_out cs_out{};
        size_t cs_out_sz = sizeof(cs_out);
        cs.ip_type                   = RDNA4_HW_IP_GFX;
        cs.ip_instance               = 0u;
        cs.num_ibs                   = 1u;
        cs.flags                     = RDNA4_CS_FLAG_RET_COMPLETED_SEQNO;
        cs.ibs[0].gpu_addr           = ib_va;
        cs.ibs[0].dw_count           = 4u;
        cs.num_signal_syncobjs       = 1u;
        cs.signal_syncobjs[0].handle = so_tl;
        cs.signal_syncobjs[0].point  = 13ULL;
        CHECK(rdna4_client_dispatch(c, RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs),
                                    &cs_out, &cs_out_sz) == RDNA4_OK,
              "CS_SUBMIT with RET_COMPLETED_SEQNO failed");
        *wb_rptr32 = static_cast<uint32_t>(ring->wptr & ring->buf_mask);
        CHECK(cs_out.seqno == seq3 + 1ULL,
              "expected seqno=%llu, got %llu",
              (unsigned long long)(seq3 + 1ULL), (unsigned long long)cs_out.seqno);
        CHECK(cs_out.completed_seqno == seq3,
              "RET_COMPLETED_SEQNO expected %llu, got %llu",
              (unsigned long long)seq3, (unsigned long long)cs_out.completed_seqno);

        /* Advance wb_fence to cs_out.seqno and confirm next submit sees it without prior QUERY/WAIT */
        const uint64_t seq4 = cs_out.seqno;
        *wb_fence = seq4;
        cs.signal_syncobjs[0].point = 14ULL;
        cs_out_sz = sizeof(cs_out);
        CHECK(rdna4_client_dispatch(c, RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs),
                                    &cs_out, &cs_out_sz) == RDNA4_OK,
              "second CS_SUBMIT with RET_COMPLETED_SEQNO failed");
        *wb_rptr32 = static_cast<uint32_t>(ring->wptr & ring->buf_mask);
        CHECK(cs_out.completed_seqno == seq4,
              "RET_COMPLETED_SEQNO did not observe live wb_fence=%llu (got %llu)",
              (unsigned long long)seq4, (unsigned long long)cs_out.completed_seqno);
        *wb_fence = cs_out.seqno;
        CHECK(query_so(so_tl, val) && val == 14ULL,
              "expected QUERY=14 after piggyback test, got %llu", (unsigned long long)val);
    }

    /* 70 concurrent in-flight submits (>63 GFX ring capacity, <=128 pending slots):
     * every single timeline point must retire 1-by-1 with ZERO sawtooth stalls! */
    constexpr uint32_t kExactCount = 70u;
    uint64_t exact_seqs[kExactCount] = {};
    for (uint32_t i = 0u; i < kExactCount; ++i) {
        CHECK(submit_tl(20ULL + i, exact_seqs[i]), "submit exact pt=%u", 20u + i);
    }
    for (uint32_t i = 0u; i < kExactCount; ++i) {
        *wb_fence = exact_seqs[i];
        const uint64_t expect_pt = 20ULL + i;
        CHECK(query_so(so_tl, val) && val == expect_pt,
              "sawtooth/coalescing regression at 70-inflight idx=%u: expected %llu, got %llu",
              i, (unsigned long long)expect_pt, (unsigned long long)val);
        CHECK(poll_wait(so_tl, expect_pt) == RDNA4_OK, "pt=%llu must signal on its own seqno",
              (unsigned long long)expect_pt);
        if (i + 1u < kExactCount) {
            CHECK(poll_wait(so_tl, expect_pt + 1ULL) == RDNA4_ERR_TIMEOUT,
                  "pt=%llu must not signal prematurely", (unsigned long long)(expect_pt + 1ULL));
        }
    }

    /* Overflow safety (>128 concurrent pending points): submit 160 points (pt=100..259).
     * Earliest point MUST stay exact and balanced min-span coalescing MUST bound max stall <= 2
     * (never rolling into a single 32+ submit super-bucket). */
    constexpr uint32_t kOverCount = 160u;
    uint64_t over_seqs[kOverCount] = {};
    for (uint32_t i = 0u; i < kOverCount; ++i) {
        CHECK(submit_tl(100ULL + i, over_seqs[i]), "submit overflow pt=%u", 100u + i);
    }
    *wb_fence = over_seqs[0];
    CHECK(query_so(so_tl, val) && val == 100ULL,
          "expected exact QUERY=100 after over_seqs[0] despite >128 overflow, got %llu",
          (unsigned long long)val);
    CHECK(poll_wait(so_tl, 100ULL) == RDNA4_OK, "earliest overflow pt=100 must remain exact");

    uint64_t prev_val  = val;
    uint32_t cur_stall = 0u;
    uint32_t max_stall = 0u;
    for (uint32_t i = 1u; i < kOverCount; ++i) {
        *wb_fence = over_seqs[i];
        CHECK(query_so(so_tl, val), "query during >128 overflow drain failed at idx=%u", i);
        if (val > prev_val) {
            prev_val  = val;
            cur_stall = 0u;
        } else {
            cur_stall++;
            if (cur_stall > max_stall)
                max_stall = cur_stall;
        }
    }
    CHECK(max_stall <= 2u,
          "overflow coalescing created super-bucket stall of %u submits (expected <= 2)", max_stall);
    CHECK(val == 259ULL, "expected QUERY=259 after final overflow seqno, got %llu",
          (unsigned long long)val);
    CHECK(poll_wait(so_tl, 259ULL) == RDNA4_OK, "pt=259 must signal on final seqno");

    /* Restore GFX ring cleanly */
    sim.inject_gfx_hang(false);
    CHECK(rdna4_sched_reset_ring(adev, RDNA4_HW_IP_GFX, 0u) == RDNA4_OK,
          "GFX ring reset after timeline syncobj test failed");
    rdna4_client_close(c);
    return true;
}

/* =========================================================================
 * Test 11: Hot-Unplug (0xFFFFFFFF) Detection & Safe Teardown
 * ========================================================================= */
bool test_hot_unplug_teardown(struct rdna4_device *adev, rdna4::SimNavi44 &sim) {
    sim.inject_hot_unplug(true);
    CHECK(sim.mmio_read32(RDNA4_MM_RCC_CONFIG_MEMSIZE) == 0xFFFFFFFFu,
          "Hot-unplugged MMIO did not return 0xFFFFFFFF");
    CHECK(!rdna4_pci_check_alive(adev), "rdna4_pci_check_alive returned true after hot-unplug");
    CHECK(adev->device_lost, "adev->device_lost not set after hot-unplug");

    rdna4_device_teardown(adev);
    return true;
}

/* =========================================================================
 * Test 11: C ABI UAPI Bridge (Mesa RADV / RDNA4_SIM=1 entry points)
 * ========================================================================= */
bool test_uapi_bridge(const char *fw_dir) {
    rdna4_sim_handle_t h = rdna4_sim_open(fw_dir);
    CHECK(h != nullptr, "rdna4_sim_open failed");

    struct rdna4_uapi_hw_info info{};
    size_t out_sz = sizeof(info);
    CHECK(rdna4_sim_call(h, RDNA4_UC_GET_INFO, nullptr, 0u, &info, &out_sz) == RDNA4_OK,
          "UAPI GET_INFO failed");
    CHECK(info.device_id == 0x7590u && info.num_active_cu == 32u && info.is_simulated == 1u,
          "UAPI GET_INFO mismatch: dev=0x%x cu=%u sim=%u",
          info.device_id, info.num_active_cu, info.is_simulated);

    /* Create GTT BO, mmap it, write test pattern, map to GPUVA, destroy */
    struct rdna4_uapi_bo_create_in bo_in{};
    bo_in.size    = 65536ULL;
    bo_in.domains = RDNA4_DOMAIN_GTT;
    bo_in.flags   = RDNA4_BO_CPU_ACCESS_REQUIRED;
    struct rdna4_uapi_bo_create_out bo_out{};
    out_sz = sizeof(bo_out);
    CHECK(rdna4_sim_call(h, RDNA4_UC_BO_CREATE, &bo_in, sizeof(bo_in), &bo_out, &out_sz) == RDNA4_OK,
          "UAPI BO_CREATE failed");

    void *cpu_ptr = nullptr;
    uint64_t map_sz = 0ULL;
    CHECK(rdna4_sim_mmap(h, bo_out.mmap_token, &cpu_ptr, &map_sz) == RDNA4_OK,
          "rdna4_sim_mmap failed");
    CHECK(cpu_ptr != nullptr && map_sz >= 65536ULL, "Invalid mmap ptr/size");
    std::memset(cpu_ptr, 0x5Au, 4096u);

    struct rdna4_uapi_va_op_in va_in{};
    va_in.bo_handle  = bo_out.handle;
    va_in.opcode     = RDNA4_VA_OP_MAP;
    va_in.flags      = RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_WRITEABLE;
    va_in.va_address = 0x0000000180000000ULL;
    va_in.map_size   = 65536ULL;
    CHECK(rdna4_sim_call(h, RDNA4_UC_VA_OP, &va_in, sizeof(va_in), nullptr, nullptr) == RDNA4_OK,
          "UAPI VA_OP MAP failed");

    struct rdna4_sim_stats sim_st{};
    CHECK(rdna4_sim_get_stats(h, &sim_st) == RDNA4_OK, "rdna4_sim_get_stats failed");
    CHECK(sim_st.psp_fw_loaded_count >= 5u, "UAPI bridge PSP fw count too low");

    CHECK(rdna4_sim_munmap(h, cpu_ptr, map_sz) == RDNA4_OK, "rdna4_sim_munmap failed");
    CHECK(rdna4_sim_call(h, RDNA4_UC_BO_DESTROY, &bo_out.handle, sizeof(bo_out.handle),
                         nullptr, nullptr) == RDNA4_OK,
          "UAPI BO_DESTROY failed");

    rdna4_sim_close(h);
    return true;
}

} /* namespace */

int main(int argc, char **argv) {
    const char *fw_dir = (argc > 1 && argv[1] != nullptr) ? argv[1] : "firmware/navi44";

    std::printf("=================================================================\n");
    std::printf(" RDNA4intosh End-to-End Silicon Simulator Suite (Navi 44 / 9060XT)\n");
    std::printf("=================================================================\n");

    rdna4::SimNavi44Config cfg{};
    rdna4::SimNavi44 sim(cfg);

    auto *adev = static_cast<struct rdna4_device *>(std::calloc(1u, sizeof(struct rdna4_device)));
    if (adev == nullptr) {
        std::fprintf(stderr, "OOM allocating rdna4_device\n");
        return 1;
    }

    adev->bus          = sim.get_bus_ops();
    adev->is_simulated = true;
    adev->bar0_size    = cfg.bar0_size;
    adev->bar2_size    = cfg.bar2_size;
    adev->bar5_size    = cfg.bar5_size;

    adev->cfg.enable_hw_init  = true;
    adev->cfg.safe_mode       = false;
    adev->cfg.enable_fb       = true;
    adev->cfg.enable_accel    = true;
    adev->cfg.disable_gfxoff  = true;
    adev->cfg.dpm_profile     = 1u;
    adev->cfg.hang_timeout_ms = 500u;

    rdna4_host_set_dma_hooks(adev->bus.ctx,
                             adev->bus.sim_register_dma,
                             adev->bus.sim_unregister_dma);
    sim.set_irq_callback(&e2e_irq_callback, adev);

    int fw_rc = rdna4_fw_load_from_dir(adev, fw_dir);
    std::printf("[BOOT] rdna4_fw_load_from_dir(\"%s\") -> %d\n", fw_dir, fw_rc);

    int boot_rc = rdna4_device_cold_boot(adev);
    std::printf("[BOOT] rdna4_device_cold_boot() -> %d\n", boot_rc);
    if (boot_rc != RDNA4_OK) {
        std::fprintf(stderr, "FATAL: cold boot failed (%d)\n", boot_rc);
        rdna4_device_teardown(adev);
        std::free(adev);
        return 1;
    }

    RUN_TEST(test_ip_discovery, adev);
    RUN_TEST(test_vram_stress, adev);
    RUN_TEST(test_psp14_firmware, adev, sim);
    RUN_TEST(test_smu14_boost, adev, sim);
    RUN_TEST(test_gmc12_gpuvm, adev, sim);
    RUN_TEST(test_mes12_validation, adev, sim);
    RUN_TEST(test_sdma7_dma_and_fill, adev, sim);
    RUN_TEST(test_gfx12_dcc_bo_clear_and_align, adev, sim);
    RUN_TEST(test_gfx12_pm4_and_hang_recovery, adev, sim);
    RUN_TEST(test_ring_wraparound_and_multi_ib, adev, sim);
    RUN_TEST(test_dynamic_vmid_multiplexing, adev, sim);
    RUN_TEST(test_dcn401_display, adev, sim);
    RUN_TEST(test_timeline_syncobj_multi_inflight, adev, sim);
    RUN_TEST(test_hot_unplug_teardown, adev, sim);

    sim.set_irq_callback(nullptr, nullptr);
    rdna4_host_set_dma_hooks(nullptr, nullptr, nullptr);
    std::free(adev);

    /* Independent UAPI bridge lifecycle test */
    RUN_TEST(test_uapi_bridge, fw_dir);

    std::printf("=================================================================\n");
    std::printf(" RESULTS: %d PASSED, %d FAILED\n", g_tests_passed, g_tests_failed);
    std::printf("=================================================================\n");
    return (g_tests_failed == 0) ? 0 : 1;
}
