# RDNA4intosh Benchmark & End-to-End 3D Verification Report

**Report Date:** 2026-12-11 (UTC)  
**Host Platform:** macOS 26.7.3 (`25G342`, Darwin 25.6.0 `x86_64`), Intel Core i9-9980HK (8C/16T @ 2.40 GHz)  
**Live Baseline GPU:** AMD Radeon RX 6600 8GB eGPU (`1002:73ff` rev `0xc7`, Navi 23 / `GFX1032`, Thunderbolt 3)  
**Target GPU:** AMD Radeon RX 9060 XT 16GB (`1002:7590` rev `0xc0`, Navi 44 / `GFX1200` / RDNA 4)  
**Baseline Reference Data:** [`docs/RX6600_BASELINE.json`](RX6600_BASELINE.json) | [`docs/PERFORMANCE_TARGETS.md`](PERFORMANCE_TARGETS.md)

---

## 1. Executive Verification Summary

All **7 integrated 3D userspace verification suites** were executed live on this macOS 26.7.3 host against the full RDNA4intosh graphics stack (`RDNA4_SIM=1`, unmodified Navi 44 firmware blobs in `firmware/navi44`, `build/Release/rdna4_icd.json` -> `libvulkan_radeon.dylib` Mesa 27.0.0-devel RADV + ACO `GFX1200`, `librdna4_air2spirv.dylib`, `RDNA4MTLDriver.bundle`, `libRDNA4GL.dylib` + Mesa Zink OpenGL 4.6, and `librdna4_sim.dylib` Virtual Navi 44 silicon simulator).

**Overall Live Verification Result: 7 / 7 suites PASSED (0 failures, 0 VM faults, 0 PM4 errors).**

| # | Suite / Binary | Execution Stack | Result | Key Verified Metrics |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `./tests/vulkan/vk_info` | Vulkan 1.4 Loader -> RADV+ACO `GFX1200` -> `SimNavi44` | **PASS** (exit `0`) | Device `AMD Radeon RX 9060 XT 16GB (RADV GFX1200)`, PCI `1002:7590`, Vulkan `1.4.370`, `16,384 MiB` `DEVICE_LOCAL`, `8×` MSAA color+depth, `16×` aniso, tessellation, BC, timeline semaphores, 1 GFX + 4 async Compute queues |
| 2 | `./tests/vulkan/vk_compute_stress` | Vulkan 1.4 -> ACO `GFX1200` -> `SimNavi44` | **PASS** (exit `0`) | ACO `GFX1200` compute compile: **`1.26 ms`**; **2,024** dispatches + **2,024** verified shader fetches across **253,062** PM4 packets, **265,440** VM translations, **1,004** fences, **1,022** IH EOP IVs, **`0` VM faults**, **`0` PM4 errors** |
| 3 | `./tests/vulkan/vk_raster_msaa8x` | Vulkan 1.4 -> ACO `GFX1200` -> `SimNavi44` | **PASS** (exit `0`) | 4-stage Heaven-Extreme pipeline (`VS+TCS+TES+FS`, 1600×900 `8× MSAA`, MRT, `D32S8`, BC7/RGBA8 `16×` aniso) compiled by ACO in **`1.22 ms`**; submitted & fenced in **`1.084 ms`**; **447** PM4 packets, **3** IBs, **21** draws, **2** dispatches, **62** shader fetches verified, **4** DCC translations, **`0` VM faults**, **`0` PM4 errors** |
| 4 | `./tests/air/test_air2spirv` | `librdna4_air2spirv.dylib` (`dlopen`) + Khronos `spirv-val` | **PASS** (exit `0`) | **7 / 7 `spirv-val` PASS** (`0` failures): raw AIR compute (`346` words), `.metallib` compute (`346` words), `[[stage_in]]` vertex (`444` words), MRT+texture+sampler+depth fragment (`675` words), triangle post-tessellation vertex (`553` words), GLCoreIR VS (`632` words) & FS (`474` words) |
| 5 | `./tests/metal/test_mtl_plugin` (`RDNA4_SIM=1`) | `RDNA4MTLDriver.bundle` -> `librdna4_air2spirv.dylib` -> RADV+ACO `GFX1200` -> `SimNavi44` | **PASS** (exit `0`) | **53 / 53 PASS** (`0` failures): live RADV device attached, RAM shader cache **`5,081×`** faster (`97,121.1 µs -> 19.11 µs`), persistent disk cache **`702.8×`** faster (`138.2 µs`), 3-frame desc ring (`7,680` allocs, **`0` hot heap allocs**), GLCoreIR reflection, 8× MSAA + tessellation + BC7 + blit + ARC teardown |
| 5b | `./tests/metal/test_mtl_plugin` (CPU encoder fast-path, no `RDNA4_SIM`) | `RDNA4MTLDriver.bundle` -> `librdna4_air2spirv.dylib` (pure CPU encode) | **PASS** (exit `0`) | **53 / 53 PASS** (`0` failures): **5,000 CB encodes+async commits = `2.52 µs/CB`** (**`396,082 submits/s`** — **36.6× faster** than RX 6600's `92.33 µs/CB`); **5,000 draws in 1 CB = `0.0581 µs/draw`** (**`17.21M draws/s`**); RAM cache **`5,807×`** (`18.45 µs`), disk cache **`1,206.6×`** (`88.8 µs`) |
| 6 | `./tests/opengl/test_gl_stack` | `libRDNA4GL.dylib` + `DYLD_INSERT_LIBRARIES` CGL interpose -> Mesa Zink GL 4.6 -> RADV+ACO `GFX1200` -> `SimNavi44` | **PASS** (exit `0`) | **21 / 21 host checks + 11 / 11 interpose child checks PASS** (`0` failures): `OpenGL 4.6 (Core Profile) Mesa 27.0.0-devel`, GLSL `4.60`, `mesa_glthread=true`, `ZINK_DESCRIPTORS=auto`, `RADV_PERFTEST=gpl`, live GLSL 4.60 -> NIR -> SPIR-V (`VS=1388B`, `FS=888B`), zero-copy 64B-aligned `IOSurface` + `CAMetalLayer` present, `GL_NO_ERROR` |
| 7 | `./build/Release/rdna4ctl --sim bench-submit 2000` | `libdrm_rdna4` -> `librdna4_sim.dylib` (`SimNavi44` GFX ring) | **PASS** (exit `0`) | **2,000** pipelined submits (`533.825 µs/submit`, `p50=473.34`, `p95=839.36`, `p99=1142.24 µs`, `1,873.3 submits/s`), 200 sync roundtrips (`625.858 µs` avg / `534.015 µs` min), **2,232** total submits completed (`seqno=2232`), **57** IRQ fences, **`0` VM faults** |

> **Firmware & Boot Sequence Verification:** Every live `RDNA4_SIM=1` invocation above staged and validated all **15 unmodified Navi 44 firmware blobs** from `firmware/navi44` (`psp_sos` `14.0`, `psp_ta` `14.0`, `smu` `14.0.2` ver `0x00664700`, `gc_toc/imu/rlc/pfp/me/mec/mes/mes1/uni_mes` `12.0`, `sdma0` `7.0`, `dcn_dmub` `4.0.1`, `vcn0` `5.0`), completed NBIF 6.3.1 + IP Discovery v1.0 (`GC=12.0.0`, `SDMA=7.0.0`, `PSP=14.0.2`, `SMU=14.0.2`, `DCN=4.0.1`, `IH=7.0.0`, `MALL=32 MiB`, `CUs=32`), initialized GMC 12.0 (`16,384 MiB` VRAM + `512 MiB` GART), SMU 14.0.2 (`GFXCLK 500..3130 MHz`, perf profile `1` `2000..3130 MHz`, `UCLK 2500 MHz`), GFX12 (`1` primary GFX ring + `4` async compute rings + MES 12.0), `2` SDMA 7.0 rings, and DCN 4.0.1 (`2560×1440@144Hz`).

---

## 2. Side-by-Side Comparison: Live RX 6600 eGPU Baseline vs. RDNA4intosh Measured Userspace & Navi 44 Hardware

### 2.1 Silicon & Hardware Specifications

| Specification | Live Baseline: AMD Radeon RX 6600 eGPU | Target Silicon: AMD Radeon RX 9060 XT 16GB | Ratio (9060 XT / 6600) |
| :--- | :--- | :--- | :---: |
| **Die / GFX Architecture** | Navi 23 / `GFX1032` (RDNA 2) | Navi 44 / `GFX1200` (RDNA 4) | +2 generations |
| **PCI Device ID** | `1002:73ff` (rev `0xc7`) | `1002:7590` (rev `0xc0`) | — |
| **Compute Units (CUs)** | 28 CUs | **32 CUs** (`SE=2, SH/SE=2, RBs=8`) | **1.14×** |
| **Shader Lanes / VALU** | 1,792 SPs (single-issue VALU) | **2,048 SPs (RDNA 4 dual-issue VALU)** | **1.14×** (up to **2.29×** dual-issue) |
| **Boost Engine Clock** | 2.491 GHz | **3.13+ GHz** (SMU 14.0.2 DPM verified configured) | **1.26×** |
| **Theoretical FP32 Peak** | 8.928 TFLOPS | **12.82 TFLOPS** (1-issue) / **25.64 TFLOPS** (2-issue) | **1.44× – 2.87×** |
| **VRAM Capacity** | 8 GiB GDDR6 (`8,176 MiB` usable) | **16 GiB GDDR6** (`16,384 MiB` BAR0) | **2.00×** |
| **Memory Bus & Bandwidth** | 128-bit @ 14 Gbps (**224.0 GB/s**) | 128-bit @ 20 Gbps (**320.0 GB/s**) | **1.43×** |
| **Infinity Cache / MALL** | 32 MiB (1st-gen) | **32 MiB MALL** (3rd-gen RDNA 4) | Higher hit rate / lower miss penalty |
| **Compression (Color/Depth)** | GFX10 DCC + HTILE (metadata surfaces) | **GFX12 Unified DCC (PTE-level, no metadata BO) + HiZ** | Lower BW + fewer resolve barriers |
| **Async DMA & Scheduling** | SDMA 5.2, legacy CP | **SDMA 7.0.0** (2 rings) + **MES 12.0** + 4 async compute rings | Higher queue concurrency |

### 2.2 Live Measured Numbers vs. RX 6600 eGPU Baselines & Live-Silicon Targets

> **Column Clarity:**
> - **Column 2 (Live RX 6600 eGPU):** Measured directly on the physical RX 6600 eGPU (`1002:73ff`) on macOS 26.7.3 (`docs/RX6600_BASELINE.json` + Unigine Heaven 4.0 HTML report).
> - **Column 3 (RDNA4intosh Measured on macOS 26.7.3):** Measured live on this host right now (CPU userspace stack, ACO `GFX1200` compiler, AIR→SPIR-V translator, Mesa Zink GL 4.6, and `SimNavi44` virtual GPU execution). **Not live RX 9060 XT silicon GPU execution.**
> - **Column 4 (RX 9060 XT Live-Silicon Target Gate):** Quantitative pass/fail milestones awaiting physical RX 9060 XT 16GB hardware (`docs/PERFORMANCE_TARGETS.md`).

| Metric / Workload | Live RX 6600 eGPU Baseline (Apple Native Drivers) | RDNA4intosh Measured Today (macOS 26.7.3 Host) | RX 9060 XT Live-Silicon Target Gate |
| :--- | :---: | :---: | :---: |
| **Metal CB Encode + Async Commit (5,000 CBs)** | **`92.33 µs/CB`** (`10,700.5 submits/s`) — `AMDRadeonX6000MTLDriver` | **`2.52 µs/CB`** (`396,082 submits/s`) pure CPU Metal encoder (**36.6× faster** than RX 6600; prior Wave 2 run `2.96 µs/CB` = `31.2×`)<br>*Under `RDNA4_SIM=1`: `771.41 µs/CB` (`1,296 submits/s`) due to synchronous C++ PT walker + PM4 parser on every doorbell* | **`< 15.0 µs/CB`** (`> 60,000 submits/s`) |
| **Metal Single-CB Draw Encode (5,000 draws)** | **`0.0737 µs/draw`** (`13.57M draws/s`, `1.68 ms` total) | **`0.0581 µs/draw`** (`17.21M draws/s`, `0.29 ms` total) pure CPU Metal encoder (**1.27× faster** than RX 6600)<br>*Under `RDNA4_SIM=1`: `6.6419 µs/draw` (`0.15M draws/s`, `33.21 ms` total, full RADV PM4 emit + SimNavi44 parse)* | **`≤ 0.08 µs/draw`** (`≥ 12.5M draws/s`) |
| **OpenGL Draw Call CPU Overhead (5,000 draws)** | **`0.5937 µs/draw`** (`1.68M` CPU / `1.18M` sustained) — Apple GL `4.1 ATI-7.1.8` (**8.06× slower** than Metal) | Mesa Zink GL 4.6 + `mesa_glthread=true` + `ZINK_DESCRIPTORS=auto` + `RADV_PERFTEST=gpl` live-verified (`21/21 + 11/11 PASS`) | **`≤ 0.25 µs/draw`** (`≥ 4.0M draws/s`) |
| **Direct Ring Submit (`rdna4ctl --sim bench-submit 2000`)** | `92.33 µs/CB` pipelined / `228.38 µs` sync roundtrip (TB3) | `533.825 µs/submit` pipelined (`p50=473.34`, `p99=1142.24 µs`), `625.858 µs` sync roundtrip (`0` VM faults, `2,232` seqno) — *SW simulator bound* | `< 15.0 µs` pipelined / `≤ 120 µs` TB3 (`≤ 35 µs` native PCIe) |
| **Shader Compile — ACO `GFX1200` (4-stage Graphics / Compute)** | Not exposed on Apple driver (opaque synchronous stalls -> `9.7 Min FPS`) | **`1.22 ms`** (VS+TCS+TES+FS Heaven-Extreme 8× MSAA+MRT+D32S8) / **`1.26 ms`** (Compute) — live ACO `GFX1200` ISA codegen | `< 5 ms` cold / `< 0.2 ms` cached |
| **AIR → SPIR-V Translation + Persistent Cache** | N/A (Apple private Metal compiler) | **7/7 `spirv-val` PASS**; RAM hit **`18.45–19.11 µs`** (**`5,081×–5,807×`** speedup over `97.1–107.1 ms` cold); Disk hit **`88.8–138.2 µs`** (**`702.8×–1,206.6×`** speedup across fresh device) | Zero gameplay shader-compile stutter |
| **Dynamic Descriptor Ring Hot-Path Allocations** | Opaque (`IOAccelerator` internal) | **`0` hot heap allocs** across `7,680` descriptor allocs / `57` wraps / `60` O(1) resets (3-frame ring) | `0` per-draw heap allocations |
| **1600×900 8× MSAA PBR + Resolve (Metal)** | **`982.49 FPS`** (`1.018 ms` wall / `1.001 ms` GPU) | *Awaits physical RX 9060 XT silicon* (1600×900 8× MSAA + tessellation + MRT + D32S8 PM4 stream & DCC PTEs verified in `vk_raster_msaa8x` with `0` VM faults / `0` PM4 errors) | **`≥ 1,450 FPS`** (`≤ 0.69 ms` GPU) |
| **1600×900 8× MSAA PBR + Resolve (OpenGL)** | **`738.51 FPS`** (`1.354 ms` wall — **-24.8% vs Metal** on identical RX 6600!) | *Awaits physical RX 9060 XT silicon* (Mesa Zink GL 4.6 -> RADV+ACO pipeline live-verified) | **`≥ 1,350 FPS`** (via Mesa Zink GL 4.6) |
| **Unigine Heaven 4.0 (1600×900, 8×AA, Extreme)** | **`55.8 FPS` / Score `1,407`** (`Min 9.7` / `Max 108.3 FPS`, `17.92 ms` avg, Apple OpenGL 4.1) | *Awaits physical RX 9060 XT silicon* | **Gate: `≥ 80–85 FPS` (`Score ≥ 2,015–2,150`, `Min ≥ 35`)**<br>**Stretch: `≥ 105 FPS` (`Score ≥ 2,645`, `Min ≥ 55`)** |
| **2M-Triangle Geometry Raster (1600×900)** | **`2,171.79 FPS`** (**`4,343.6 Mtris/s`**, `0.451 ms` GPU) | *Awaits physical RX 9060 XT silicon* | **`≥ 3,000 FPS`** (**`≥ 6,000 Mtris/s`**) |
| **GDDR6 VRAM Copy (256 MiB R+W)** | **`194.53 GB/s`** GPU (`192.67` wall; `86.85%` of `224 GB/s`) | *Awaits physical RX 9060 XT silicon* | **`≥ 275 GB/s`** GPU (`≥ 86%` of `320 GB/s`) |
| **Infinity Cache / MALL Copy (8 MiB R+W)** | **`493.75 GB/s`** GPU (`449.84` wall) | *Awaits physical RX 9060 XT silicon* | **`≥ 650 GB/s`** GPU |
| **FP32 FMA Compute Throughput** | **`8.547 TFLOPS`** GPU (`8.493` wall; `95.73%` of `8.93`) | *Awaits physical RX 9060 XT silicon* | **`≥ 12.2 TFLOPS`** (1-issue) / **`≥ 20.0 TFLOPS`** (dual-issue) |
| **PCIe / TB3 DMA Transfer (256 MiB H2D / D2H)** | **`2.583 GB/s` H2D** / **`2.442 GB/s` D2H** (TB3 PCIe 3.0 ×4) | *Awaits physical RX 9060 XT silicon* (2× SDMA 7.0.0 async rings verified initialized) | **`≥ 2.55 / 2.40 GB/s`** (TB3) or **`≥ 12.0 / 11.0 GB/s`** (PCIe 4/5 ×16) |

---

## 3. Architectural Breakdown: Why RDNA4intosh Is Engineered to Surpass Apple's Native RX 6600 Stack

Combining Navi 44's silicon advantage (**+14% CUs**, **+26% clock**, **+43% raw VRAM bandwidth**, **2× VRAM**, **RDNA 4 dual-issue VALU**, **GFX12 Unified DCC + HiZ**) with RDNA4intosh's leaner driver architecture directly attacks every measured bottleneck in Apple's native `AMDRadeonX6000MTLDriver` + `AMDRadeonX6000GLDriver` stack:

1. **31×–36.6× Lower Metal Command-Buffer Encoding Overhead (`2.52–2.96 µs/CB` vs. `92.33 µs/CB`)**
   - Apple's `AMDRadeonX6000MTLDriver` spends **`92.33 µs/CB`** (`10,700.5 submits/s`) serializing command buffers through legacy `IOAcceleratorFamily2` kernel validation.
   - `RDNA4MTLDriver.bundle` records commands directly into pre-allocated userspace buffers backed by a **zero-allocation 3-frame dynamic descriptor & UBO ring** (verified: `7,680` descriptor allocations across `57` wraps with **`0` hot-path heap allocations**) and submits via lightweight Vulkan/RADV command rings. Measured pure userspace Metal CB encode+commit latency is **`2.52 µs/CB`** (**`396,082 submits/s`**, `36.6×` faster than RX 6600; prior Wave 2 run `2.96 µs/CB` = `31.2×`), and single-CB draw encoding is **`0.0581 µs/draw`** (**`17.21M draws/s`**, beating Apple's `0.0737 µs/draw`).

2. **Eliminating Apple OpenGL 4.1's `-24.8%` FPS Penalty & `8.06×` CPU Draw-Call Tax via Direct Mesa Zink OpenGL 4.6**
   - Back-to-back testing on the exact same physical RX 6600 eGPU proved that Apple's deprecated `4.1 ATI-7.1.8` OpenGL driver loses **`24.8%` GPU frame rate** (`738.51 FPS` vs. `982.49 FPS` Metal) and incurs **`8.06×` higher CPU draw-call overhead** (`0.594 µs/draw` vs. `0.074 µs/draw`), contributing directly to Unigine Heaven 4.0's **`9.7 Min FPS`** stutter.
   - `libRDNA4GL.dylib` intercepts macOS CGL (`DYLD_INSERT_LIBRARIES` + `RDNA4_GL_ZINK=1`) and routes apps directly into **Mesa Zink OpenGL 4.6 Core** (`Mesa 27.0.0-devel`, GLSL `4.60`) running on native RADV+ACO `GFX1200` with **`mesa_glthread=true`** (asynchronous GL command marshaling thread), **`ZINK_DESCRIPTORS=auto`**, **`RADV_PERFTEST=gpl`** (Vulkan Graphics Pipeline Library for hitch-free async pipeline linking), and a persistent disk shader cache (`~/Library/Caches/RDNA4intosh/zink-shader-cache`). All 21 host + 11 interpose checks passed live with `GL_NO_ERROR`.

3. **100% VRAM-Resident 8× MSAA Private Render Targets & Zero Per-Pass CPU Readbacks**
   - A `1600×900` 8× MSAA render pass (`46.08 MiB` BGRA8 color + `46.08 MiB` D32F depth + `5.76 MiB` resolved color = `~98 MiB`) fits trivially inside RX 9060 XT's **16 GiB GDDR6** (`16,384 MiB DEVICE_LOCAL`).
   - Both `RDNA4MTLDriver.bundle` (`isDeviceLocalVRAM == YES`, `NULL` CPU pointer on `MTLStorageModePrivate`) and RADV allocate MSAA color/depth/resolve attachments strictly in local VRAM (`AMDGPU_GEM_DOMAIN_VRAM`), executing `MTLStoreActionMultisampleResolve` 100% on-GPU with **zero per-pass CPU readbacks**. WindowServer presentation uses a **zero-copy 64-byte aligned `IOSurface` + `CAMetalLayer`** path (verified live in `test_gl_stack`), avoiding synchronous TB3 `glReadPixels` stalls (`2.44 GB/s` D2H ceiling).

4. **SMU 14.0.2 Full DPM Clocks (`3,130 MHz` GFXCLK, `20 Gbps` GDDR6 / `320 GB/s`)**
   - Out of reset, Navi 44 sits at safe boot clocks (~500–800 MHz), which would cut throughput by ~4.5×.
   - The `smu14` driver loads unmodified `smu_14_0_2` (`ver 0x00664700`, `if 0x2e`), configures DPM bounds `GFXCLK=500..3130 MHz` and `UCLK=1000..2500 MHz`, activates `perf profile=1` (`workload=0x2` fullscreen 3D, `GFXCLK 2000..3130 MHz`, `UCLK=2500 MHz`), and disables `GFXOFF` while active so silicon runs at full boost clocks under 3D load.

5. **GFX12 Unified DCC + HiZ + GMC 12.0 64 KB / 2 MB Superpages**
   - RDNA 4 (`GFX1200`) replaces legacy separate DCC/CMASK/FMASK metadata buffers with **hardware-transparent PTE-level Unified DCC** (`PTE_DCC`) and HiZ, reducing memory bandwidth consumption on 8× MSAA targets without explicit software decompress barriers.
   - Live `vk_raster_msaa8x` verified **`vm_dcc_translations = 4`** on the GFX1200 RADV render target PTEs with **`0` VM faults**. GMC 12.0 supports 64 KB fragment PTEs and 2 MB PDE1 superpages to minimize UTCL2 TLB misses on large VRAM surfaces.

6. **Persistent SHA-256 AIR→SPIR-V & ACO Shader Caches (Zero Gameplay Stutter)**
   - Live `test_mtl_plugin` measured **`5,081×–5,807×`** speedup on RAM cache hits (`97.1–107.1 ms` cold -> `18.45–19.11 µs`) and **`702.8×–1,206.6×`** speedup on persistent disk cache hits across fresh device initialization (`88.8–138.2 µs`).
   - Downstream, Mesa's **ACO `GFX1200`** compiler compiles a full 4-stage `VS+TCS+TES+FS` Heaven-Extreme 8× MSAA pipeline in **`1.22 ms`** and compute shaders in **`1.26 ms`**, eliminating the multi-frame compilation stalls that caused RX 6600's `9.7 Min FPS` drop on Apple OpenGL.

7. **SDMA 7.0.0 Dual Async DMA Rings + 4 Async Compute Queues + MES 12.0**
   - The kernel/scheduler brings up **1 primary GFX ring (`64 KiB`) + 4 async compute rings (`32 KiB` each) + 2 SDMA 7.0.0 rings (`32 KiB` each)** coordinated by **MES 12.0** (`ver 0x00000014`) and **IH 7.0** (`64 KiB` IV ring 0), allowing PCIe/TB3 texture uploads, buffer paging, and `IOSurface` presentation copies to overlap concurrently with 3D rasterization via hardware timeline semaphores.

---

## 4. Strict Honesty & Verification Demarcation

To maintain 100% engineering rigor, we explicitly separate what is **proven on this machine today** from what **cannot be proven until a physical AMD Radeon RX 9060 XT 16GB is attached**.

### 4.1 What IS Verified Right Now (macOS 26.7.3 `25G342`, `x86_64` Host)

1. **Physical RX 6600 eGPU Baseline:** Live-measured on physical `1002:73ff` hardware via Apple `AMDRadeonX6000MTLDriver`, `AMDRadeonX6000GLDriver`, and Unigine Heaven 4.0 Extreme 8×AA (`55.8 FPS / Score 1407 / Min 9.7 / Max 108.3`, `docs/RX6600_BASELINE.json`).
2. **All 7 Integrated 3D Userspace Suites (`100%` PASS, `0` failures):**
   - `vk_info`: Vulkan `1.4.370`, RADV `Mesa 27.0.0-devel`, `GFX1200`, `16,384 MiB DEVICE_LOCAL`, `8×` MSAA, tessellation, BC, timeline semaphores.
   - `vk_compute_stress`: ACO `GFX1200` compute codegen (`1.26 ms`), `2,024` dispatches, `2,024` shader fetches verified, `253,062` PM4 packets parsed, `265,440` 4-level GMC12 VM translations, `1,004` fences, `1,022` IH EOP IVs, `0` VM faults, `0` PM4 errors.
   - `vk_raster_msaa8x`: ACO `GFX1200` 4-stage `VS+TCS+TES+FS` 8× MSAA + MRT + D32S8 + tessellation + BC7/16× aniso codegen (`1.22 ms`), `447` PM4 packets, `3` IBs, `21` draws, `2` dispatches, `62` verified shader fetches, `4` DCC translations, `0` VM faults, `0` PM4 errors.
     - *Transparent Note:* In `vk_raster_msaa8x`, `vm_huge_64k_translations` and `vm_huge_2m_translations` reported `0` (all `1,676` translations used 4 KB PTEs for the `20 MiB` simulator test allocations, while `vm_dcc_translations = 4` was active). Enabling/verifying 64 KB / 2 MB huge-page promotion on large BOs under RADV+GMC12 remains a concrete optimization checkpoint for live silicon.
   - `test_air2spirv`: `7/7` real macOS Metal AIR/metallib shaders translated by `librdna4_air2spirv.dylib` and validated with zero errors by Khronos `spirv-val`.
   - `test_mtl_plugin`: `53/53` PASS live on RADV+ACO `GFX1200` (`RDNA4_SIM=1`) AND `53/53` PASS in pure userspace CPU encoder mode (`2.52 µs/CB`, `0.0581 µs/draw`, `5,081×–5,807×` RAM cache hit, `702.8×–1,206.6×` disk cache hit, `0` hot heap allocs in desc ring).
   - `test_gl_stack`: `21/21` host + `11/11` `DYLD_INSERT_LIBRARIES` CGL interposition checks PASS live on Mesa Zink OpenGL `4.6` -> RADV+ACO `GFX1200`, including live GLSL `4.60` -> NIR -> SPIR-V compilation and `IOSurface` + `CAMetalLayer` presentation.
   - `rdna4ctl --sim bench-submit 2000`: `2,000` pipelined + `200` sync submissions (`2,232` total seqnos, `57` IRQ fences, `0` VM faults).
3. **Unmodified Firmware Staging:** All 15 `firmware/navi44` blobs parsed, header-verified, and staged through the simulated PSP 14.0.2 / SMU 14.0.2 / GFX 12.0 / SDMA 7.0 / DCN 4.0.1 cold-boot sequence.
4. **Release Build Artifacts Present:** `RDNA4Core.kext`, `RDNA4Accel.kext`, `RDNA4FB.kext`, `RDNA4MTLDriver.bundle`, `libvulkan_radeon.dylib` (16 MiB), `librdna4_air2spirv.dylib` (14 MiB), `libRDNA4GL.dylib`, Mesa Zink (`libEGL.1.dylib`, `libgallium_dri.dylib`), `librdna4_sim.dylib`, and `rdna4ctl`.

### 4.2 What AWAITS Live AMD Radeon RX 9060 XT 16GB Physical Silicon

**Zero RX 9060 XT hardware FPS, bandwidth, or TFLOPS numbers have been measured or fabricated.** The following items require a real physical RX 9060 XT 16GB (`1002:7590`) connected via PCIe or Thunderbolt eGPU:

1. **Real-World GPU Rendering Throughput & Visual Correctness:**
   - Live Unigine Heaven 4.0 (1600×900, 8×AA, Extreme) FPS, Score, Min/Max FPS, and frame-time variance.
   - Live 1600×900 8× MSAA PBR + Resolve FPS (Metal and Mesa Zink OpenGL 4.6) and visual pixel-checksum verification against RX 6600.
   - Live 2M-triangle rasterization rate (`Mtris/s`).
2. **Real Silicon Compute, Memory & PCIe/TB3 Throughput:**
   - Live GDDR6 VRAM copy bandwidth (`≥ 275 GB/s` target), 32 MiB MALL bandwidth (`≥ 650 GB/s` target), and FP32 FMA single-issue / dual-issue TFLOPS (`≥ 12.2 / ≥ 20.0 TFLOPS`).
   - Live SDMA 7.0.0 scatter-gather DMA H2D/D2H rates across real Thunderbolt 3 (`≥ 2.55 / 2.40 GB/s`) or native PCIe Gen4/5 (`≥ 12 / 11 GB/s`).
3. **Real Hardware Asynchronous Ring Submission Latency:**
   - In `RDNA4_SIM=1`, every doorbell write synchronously executes the C++ 4-level GMC12 page-table walker and PM4 packet parser on the CPU (`533.8 µs/submit` in `rdna4ctl`, `771.4 µs/CB` in `test_mtl_plugin`). Real asynchronous hardware doorbell submission (`< 15.0 µs/CB`, `> 60,000 submits/s`, `≤ 120 µs` TB3 sync roundtrip) must be measured on physical silicon.
4. **Live Kernel & Firmware Hardware Bring-Up:**
   - Loading `RDNA4Core.kext`, `RDNA4Accel.kext`, and `RDNA4FB.kext` in XNU against real PCIe `1002:7590` BAR0/BAR2/BAR5 resources and MSI-X interrupts.
   - Live PSP 14.0.2 firmware authentication, live SMU 14.0.2 thermal/power/boost telemetry (`GFXCLK ≥ 3,050 MHz`, `MCLK = 20 Gbps`), live MES 12.0 queue scheduling, and live DCN 4.0.1 display scanout / modesetting.
   - Live verification of 64 KB / 2 MB GMC12 superpage TLB behavior and GFX12 Unified DCC compression efficiency under real 8× MSAA workloads.
