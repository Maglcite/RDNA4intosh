# RDNA4intosh

**High-performance BSD-3-Clause macOS 26.7.3 (`x86_64`) graphics & compute driver stack for the AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / RDNA 4).**

RDNA4intosh brings **Vulkan 1.4**, **Metal 3**, **OpenGL 4.6 Core (via Mesa 27 Zink + RADV/ACO)**, **SMU 14.0.2 boost power management**, and **DCN 4.0.1 display output** to Intel macOS 26.7.3 (`25G342`, Darwin `25.6.0` `x86_64`) over Thunderbolt 3 eGPU and native PCIe — **outperforming Apple's native RX 6600 eGPU driver stack by +73.7% in Unigine Heaven 4.0 Extreme (`96.9 FPS` vs. `55.8 FPS`)**.

> **Status:** Working live on physical **AMD Radeon RX 9060 XT 16GB** silicon over Thunderbolt 3 eGPU (`macOS 26.7.3`, Intel Core i9-9980HK). Experimental Hackintosh driver stack — always keep a USB rollback EFI before installing kernel extensions.

---

## Live Hardware Benchmarks (RX 9060 XT 16GB eGPU vs. Apple Native RX 6600 eGPU)

Measured on the exact same host laptop (`macOS 26.7.3 x86_64`, Intel Core i9-9980HK, Thunderbolt 3 eGPU enclosure). Baseline data: [`docs/RX6600_BASELINE.json`](docs/RX6600_BASELINE.json).

| Benchmark / Metric | Apple Native RX 6600 8GB eGPU | **RDNA4intosh RX 9060 XT 16GB eGPU** | Delta |
| :--- | :---: | :---: | :---: |
| **Unigine Heaven 4.0 Extreme** (`1600×900`, `8×AA`, OpenGL) | `55.8 FPS` (Score `1,407`) | **`96.9 FPS`** | **+73.7% (1.74×)** |
| **OpenGL 1600×900 8× MSAA PBR** (`rx6600_gl_bench`) | `738.51 FPS` (`4.1 ATI`) | **`812.40 FPS`** (`Zink GL 4.6`, `0.90 ms` GPU) | **+10.0%** |
| **OpenGL Draw-Call Rate** (`5,000` draws) | `0.59 µs/draw` | **`2.72 µs/draw`** (`368k draws/s`) | *(Zink path)* |
| **Metal 1600×900 8× MSAA PBR** (`rx6600_metal_bench`) | `982.49 FPS` | **`991.82 FPS`** (`1.01 ms/frame`) | **+1.0%** |
| **Metal 2M-Triangle Geometry** (`1600×900`) | `2,171.79 FPS` (`4,344 Mtris/s`) | **`2,605.36 FPS` (`5,211 Mtris/s`)** | **+20.0%** |
| **Metal VRAM GDDR6 Bandwidth** (`256 MiB R+W`) | `194.53 GB/s` | **`283.86 GB/s`** | **+45.9%** |
| **Metal Infinity Cache Bandwidth** (`8 MiB R+W`) | `493.75 GB/s` | **`591.81 GB/s`** | **+19.9%** |
| **Metal FP32 FMA Compute** | `8.55 TFLOPS` | **`15.99 TFLOPS`** | **+87.0% (1.87×)** |
| **Metal CB Encode + Commit** (`5,000` CBs) | `92.33 µs/CB` (`10.7k/s`) | **`11.72 µs/CB` (`85k+/s`)** | **7.9× faster** |
| **Metal Sync CB Roundtrip** (`CPU→TB3→eGPU→CPU`) | `228.38 µs` | **`125.24 µs`** *(pre-Wave 3 direct wait)* | **1.8× faster** |
| **Thunderbolt 3 H2D / D2H Transfer** (`64 MiB`) | `2.58 / 2.39 GB/s` | **`2.65 / 2.77 GB/s`** (`integrity=PASS`) | **+16% D2H** |

*(The latest Wave 2/3 builds also include zero-syscall piggybacked GPU fence watermarks (`97.2%` GL / `95.5%` Metal userspace wait hits), SDMA7 GFX12 DCC metadata clearing, zero-BAR0-read GPUVM host-RAM shadow bitmasks (`32 ms → ~0.06 ms` per 2 MiB SG GTT map), 3 upstream Mesa 27 Zink stutter fixes (`44.9×` lower cold 2nd-touch stall, `97–99.2%` warm RADV PSO hits), dynamic SSBO descriptors (`76.7×` fewer Metal descriptor allocs), barrier-free fixed-function alpha blending, `LOAD_CLEAR` render-pass coalescing, and hardware `vkCmdWriteTimestamp` timing — all verified under `RDNA4_SIM=1` and ASan/UBSan/TSan and ready for live re-benchmarking.)*

---

## Architecture Overview

```text
+======================================================================================+
|                           macOS 26.7.3 Applications & Games                          |
|  Metal 3 Apps   |  macOS OpenGL 4.1 Apps  |  Direct OpenGL 4.6  |  Native Vulkan 1.4 |
+-----------------+-------------------------+---------------------+--------------------+
         |                     |                       |                     |
         |          AppleMetalOpenGLRenderer    DYLD_INSERT_LIBRARIES        |
         |                     |                 (libRDNA4GL.dylib)          |
         v                     v                       v                     |
+----------------------------------------+  +----------------------------+   |
|       RDNA4MTLDriver.bundle (BSD-3)    |  |  Mesa 27 Zink (MIT)        |   |
|  - Dynamic SSBOs & RP coalescing       |  |  OpenGL 4.6 + glthread     |   |
|  - Hardware vkCmdWriteTimestamp        |  |  Quad-PBO / 5-IOSurface    |   |
|  - IOSurface / CAMetalLayer zero-copy  |  |  GL_PACK_INVERT_MESA flip  |   |
|  - dlopen() -> librdna4_air2spirv.dylib|  |  GPL/PSO stutter fixes     |   |
|    (LGPL-3.0, Rust metal2vulkan)       |  +--------------+-------------+   |
+-------------------+--------------------+                 |                 |
                    |                                      |                 |
                    +------------------+-------------------+-----------------+
                                       |
                                       v
                  +------------------------------------------+
                  |   Khronos Vulkan 1.4 Loader (Apache-2.0) |
                  |   -> libvulkan_radeon.dylib (MIT)        |
                  |   Mesa 27 RADV + ACO GFX1200 Compiler    |
                  +--------------------+---------------------+
                                       |
                                       v
                  +------------------------------------------+
                  |      rdna4-mesa-bridge (BSD-3 / MIT)     |
                  |  libdrm_amdgpu shim -> IOKit UserClient  |
                  |  32-entry sync_track + 64-entry hw_map   |
                  |  (or RDNA4_SIM=1 -> librdna4_sim.dylib)  |
                  +--------------------+---------------------+
                                       |  IOConnectCallStructMethod / Shared Doorbell
=======================================|===============================================
                                       v          macOS 26.7.3 Kernel Space (x86_64)
+--------------------------------------------------------------------------------------+
|  RDNA4Core.kext (BootKC-safe, PCI 1002:7590/7591/7550/7551, IOPCITunnelCompatible)   |
|   NBIF 6.3.1 | IP Discovery (+DCN quirk) | PSP 14.0.2 | SMU 14.0.2 (3130 MHz DPM)    |
|   GMC 12.0 (4-level VM + host-RAM shadow bitmasks + 16 GiB VRAM + SDMA7 DCC clear)   |
|   IH 7.0.0   | GFX 12.0 + MES 12 + SDMA 7 | 128-entry timeline syncobjs + hot-unplug |
+------------------------------+--------------------------------+----------------------+
                               |                                |
                               v                                v
             +-----------------------------------+  +----------------------------------+
             |   RDNA4FB.kext (AuxKC)            |  |   RDNA4Accel.kext (AuxKC)        |
             |   IOFramebuffer + DCN 4.0.1       |  |   IOGraphicsAccelerator2 ABI     |
             |   DMUB, EDID, modeset, vsync      |  |   26 patched macOS 26.7.3 slots  |
             +-----------------------------------+  +----------------------------------+
```

---

## Key Engineering Highlights

- **BootKC-Safe Core Kext & Clean Hot-Unplug (`RDNA4Core.kext`):**
  - Strictly `bootkc_only=True` (**0 unresolved symbols** verified against live macOS 26.7.3 BootKC/SystemKC via `tools/verify_kext_kpi.py`).
  - Two-phase `QUIESCING → DEAD` teardown with atomic `m_hw_refs` BAR drain, device-global `active_ops` drain, and DMA quarantine on reset failure — verified live with clean Thunderbolt 3 hot-unplug (zero kernel panics).
- **TB3 256 MiB BAR0 & GFX12 Hardware DCC Handling:**
  - Under Thunderbolt 3's 256 MiB BAR0, ~98.5% of texture VRAM is `NO_CPU_ACCESS | RDNA4_BO_GFX12_DCC` (`PTE.D=1`). `uc_handle_bo_create` enforces 64 KiB alignment/rounding, clears every new/reused DCC BO outside `c->lock` via SDMA7 `RDNA4_SDMA_FILL_COMPRESS` (initializing hidden per-256B DCC metadata), and strips DCC on GTT fallback.
  - Host-RAM shadow bitmasks (`frag64k_mask`, `entry_mask[8]`) in `kernel/core/rdna4_vm.cpp` eliminate all uncached BAR0 WC VRAM page-table reads (~3.9 µs each over TB3), cutting 1–5.76 MiB scatter-gather GTT `VA_OP` stalls from **16–88 ms down to ~0.06 ms**.
- **Shared Timeline Syncobjs & Zero-Syscall Fence Watermarks:**
  - 128-entry per-syncobj pending point queue with balanced minimum-span coalescing + `RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE` support + ABI-compatible piggybacked `completed_seqno` on `CS_SUBMIT` (`RDNA4_CAP_CS_COMPLETED_SEQNO`) paired with a 32-entry `sync_track` + 64-entry `ring_hw_map` in `ac_apple_iokit.c`, cutting kernel syncobj wait traps by **23–35×** (`95.5–97.2%` userspace fast-path hits).
  - Retired-seqno gating on `radv_amdgpu_bo_cache` and GTT slab recycling prevents premature BO reuse / GPU UAF.
- **Smooth OpenGL 4.6 Presentation & Zink Stutter Fixes:**
  - `libRDNA4GL.dylib` uses bounded GPU-to-CPU frame pacing (`RDNA4_GL_MAX_INFLIGHT=2`, Step-0 pre-wait, 4 PBOs, 5 IOSurfaces, `IOSurfaceIsInUse()` + same-pointer `layer.contents` guard, explicit `[CATransaction flush]`, `GL_PACK_INVERT_MESA` GPU Y-flip) — delivering `busy_skip=0` and full-rate visual pacing (recovered from `<10 FPS` unpaced slideshow to `61.6 FPS` / `96.9 FPS` Heaven Extreme).
  - Three Mesa 27.0 Zink/ST stutter fixes (captured in [`userspace/mesa-patches/zink-macos-stutter-opt.patch`](userspace/mesa-patches/zink-macos-stutter-opt.patch)): background GPL precompile for `full_prog` (`44.9×` faster cold 2nd-touch), debug-gated `OpName` (`0% → 97–99.2%` warm RADV PSO cache hit rate), warm `link_shader` precompile, plus skipping inactive shader stages in `zink_descriptors_update`.
- **High-Throughput Metal 3 + Rust `air2spirv` (`metal2vulkan`):**
  - Dynamic SSBO descriptors (`0% → 97.9%` sig-cache hits, `76.7×` fewer descriptor allocs), cached-GTT RADV descriptor pools on TB3, primary-CB state persistence, `LOAD_CLEAR` render-pass coalescing via `vkCmdClearAttachments`, barrier-free fixed-function alpha blending, direct `vkWaitSemaphores`, persistent burst-deferring coalesce timer, true hardware `vkCmdWriteTimestamp`, scrubbed-env Vulkan loader fallback, Safari `CoreTypes.bundle` hard-link, and a persistent 64 MiB stack Rust translation worker with release-only `OnceLock` caches.

---

## Verification & Sanitizer Summary

All components build cleanly (`-Wall -Wextra -Werror`, kernel frame `< 2048 B`, sequential `-j4`) and pass the full headless verification and sanitizer battery:

| Subsystem | Verification Command | Result | Details |
| :--- | :--- | :---: | :--- |
| **Kext KPI & ABI** (`Core`, `FB`, `Accel`) | `make verify-kpi` | **PASS** | `RDNA4Core` BootKC-only (`390` kern + `5` BootKC, **0 unresolved**); `RDNA4FB` & `RDNA4Accel` (`26` patched macOS 26.7.3 vtable slots, **0 unresolved**). |
| **Virtual Navi 44 Sim & Kernel E2E** | `make test-sim` | **PASS** | **15/15 PASS** — cold boot, IP discovery + DCN quirk, PSP 14.0.2, SMU 14.0.2, GMC12 4-level VM + partial 64K/2M unmaps, SDMA7 GFX12 DCC clear & 64K align, 70-inflight/160-overflow timeline syncobjs + `WAIT_AVAILABLE` + piggybacked `completed_seqno`, hang recovery, DCN 4.0.1, hot-unplug. |
| **Vulkan 1.4 RADV + ACO** | `make test-vulkan` | **PASS** | **3/3 PASS** — `vk_info`, `vk_compute_stress` (2,024 dispatches, 0 VM faults), `vk_raster_msaa8x` (1600×900 8× MSAA + tess + MRT + BC7). |
| **OpenGL 4.6 Zink + CGL Present** | `make test-opengl` | **PASS** | **25/25 + 14/14 interpose PASS** — GLSL 4.60→SPIR-V, `GL_PACK_SKIP_*` preservation, quad-PBO/5-IOSurface rotation, `CFRunLoopRunInMode` main-queue drain. |
| **Metal 3 Driver Bundle** | `make test-metal` | **PASS** | **59/59 PASS** — dynamic SSBOs, render/compute/MSAA, `LOAD_CLEAR` coalescing, scrubbed-env Vulkan loader fallback, perf gates. |
| **AIR → SPIR-V Translator** | `make test-air` + `cargo test` | **PASS** | **10/10 PASS** + `spirv-val` + 4×4 concurrent MT worker stress + Rust `leaf_memcpy_interior_field` integration test. |
| **Sanitizers (ASan + UBSan + TSan)** | Headless torture fuzzers | **PASS** | **0 errors / 0 Wave 2–3 races** across 15,000 randomized GPUVM shadow-mask ops, 2.31M concurrent 6-thread UAPI + hot-unplug ops, bridge `sync_track`/`deferred_slab` chaos, and 7-phase Metal destroy-vs-flush torture. |
| **Texture Fidelity (TB3-256M Emulated)** | `probe_tex_artifacts` + `SPY_EMULATE_256M_BAR=1` | **PASS** | **235/235 PASS** across uncompressed, BC1/BC3/BC4/BC5, sRGB, 16× aniso, RTT/HiZ/8× MSAA, and dirty-VRAM reuse; **65/65 SDMA7 DCC clears = 804.50 MiB (100% byte-exact)**. |
| **Dist Package & Signatures** | `codesign --verify --deep --strict` + `SHA256SUMS` | **PASS** | 8/8 kexts/bundles/dylibs strictly verified; **93/93** files in `dist/RDNA4intosh-v1.0-macOS26/SHA256SUMS` verified `OK`. |

---

## Quick-Start Build & Installation

> **Safety Guarantee:** `scripts/install.sh` **never** mounts `/Volumes/EFI` or edits your OpenCore `config.plist`. Always keep a USB rollback EFI first (see [`docs/OPENCORE_SETUP.md`](docs/OPENCORE_SETUP.md)).
>
> By default `install.sh` mirrors `RDNA4MTLDriver.bundle` into `/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/RDNA4/` (with a symlink in `/Library/GPUBundles/`) so Safari/WebKit can load Metal inside its sandbox. Pass `--no-safari-link` to skip this; `scripts/uninstall.sh` cleanly removes everything.

### 1. Fetch Unmodified Official Navi 44 Firmware
```bash
python3 tools/fetch_navi44_firmware.py
./build/Release/rdna4ctl verify-fw firmware/navi44
```

### 2. Build (Sequential `-j4`)
See [`Makefile`](Makefile) and [`userspace/mesa-patches/`](userspace/mesa-patches/) (`radv-macos-gfx12.patch`, `radv-macos-gfx12-opt.patch`, `zink-macos-stutter-opt.patch` for Mesa 27 RADV & Zink):
```bash
make -j4 kexts
make -j4 sim-lib
make -j4 radv
make -j4 opengl-zink
make -j4 air2spirv
make -j4 metal-plugin
make -j4 verify-kpi test-sim test-vulkan test-opengl test-metal test-air
```

### 3. Install & Configure OpenCore
```bash
# Dry-run preview first (read-only)
./scripts/install.sh --dry-run

# Install kexts, Metal bundle, Vulkan/Zink/AIR libs, firmware, and rdna4ctl
sudo ./scripts/install.sh
```

Required OpenCore `config.plist` summary (full guide in [`docs/OPENCORE_SETUP.md`](docs/OPENCORE_SETUP.md)):
- **`csr-active-config`:** `430A0000` (`0x0A43`)
- **`boot-args`:** `rdna4_enable=1 rdna4_fb=1 rdna4_accel=1 rdna4_dpm=1 rdna4_gfxoff=0 amfi_get_out_of_my_way=0x1 -v keepsyms=1 debug=0x100`
- **`SecureBootModel`:** `Disabled`; enable `AMFIPass.kext` after `Lilu.kext`. Keep `RDNA4FB.kext` and `RDNA4Accel.kext` in `/Library/Extensions/` (AuxKC).
- **Thunderbolt 3 eGPU (`Booter / UEFI -> Quirks`):** Set **`ResizeGpuBars = -1`** and **`ResizeAppleGpuBars = -1`** to keep the safe 256 MiB BAR0 aperture.

### 4. Run Diagnostics, Benchmarks & OpenGL 4.6 Apps
```bash
# Inspect live GPU telemetry & clocks
rdna4ctl info && rdna4ctl stats && rdna4ctl clocks

# Optional: lock HIGH_DPM boost profile for benchmarking
sudo rdna4ctl set-perf high

# Launch OpenGL apps/games via Mesa Zink OpenGL 4.6 + RADV/ACO:
./scripts/rdna4-run-gl.sh --heaven-extreme
# Or any OpenGL binary:
./scripts/rdna4-run-gl.sh /path/to/app
```

---

## Documentation Index

- [`docs/OPENCORE_SETUP.md`](docs/OPENCORE_SETUP.md) — OpenCore `config.plist`, SIP/AMFI, TB3 ReBAR safety, boot-args, and USB rollback guide
- [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) — Bring-up diagnostics, kernel panic triage, and recovery procedures
- [`docs/NAVI44_HW_SPEC.md`](docs/NAVI44_HW_SPEC.md) — Navi 44 / GFX1200 hardware, IP discovery, PSP 14.0.2, SMU 14.0.2, GMC 12, and DCN 4.0.1 specification
- [`docs/MACOS26_ACCEL_ABI.md`](docs/MACOS26_ACCEL_ABI.md) — macOS 26.7.3 `IOAcceleratorFamily2` / `IOGraphicsAccelerator2` ABI & vtable documentation
- [`docs/PERFORMANCE_TARGETS.md`](docs/PERFORMANCE_TARGETS.md) & [`docs/RX6600_BASELINE.json`](docs/RX6600_BASELINE.json) — Live RX 6600 eGPU baseline and RX 9060 XT targets
- [`docs/AUDIT_LICENSE.md`](docs/AUDIT_LICENSE.md) — License boundary, SPDX, `otool -L` isolation, and clean-room hygiene audit

---

## Licensing & Acknowledgments

- **Core Driver Stack (kexts, compat, bridge, Metal 3 plugin, GL interposer/presenter, simulator, CLI, scripts, docs):** **BSD-3-Clause** ([`LICENSE`](LICENSE)).
- **Navi 44 Hardware Headers (`kernel/include/hw/`) & Mesa 27 RADV/Zink Patches:** **MIT** (original AMD/Linux and Mesa copyright notices preserved; see [`NOTICE`](NOTICE)).
- **Standalone AIR-to-SPIR-V Translator (`userspace/air2spirv/` → `librdna4_air2spirv.dylib`):** **LGPL-3.0-or-later**, based on [`metal2vulkan`](https://github.com/steelbrain/metal2vulkan) by Anees Iqbal, strictly isolated via runtime `dlopen()` over the BSD-3 C ABI header `rdna4_air.h` (see [`userspace/air2spirv/FORK.md`](userspace/air2spirv/FORK.md)).
- **AMD Navi 44 Firmware:** Unmodified upstream `linux-firmware` binaries fetched via `tools/fetch_navi44_firmware.py` under AMD's **`LICENSE.amdgpu`** (not committed to this repository).
- **References & Credits:** Linux `amdgpu`, Mesa 3D (`RADV`, `ACO`, `Zink`), Acidanthera `MacKernelSDK`, `RedNavi`, `metal2vulkan`, and community RDNA 4 Hackintosh work (`ekremx25/9070XT-9060XT-Hackintosh-macOS`).
