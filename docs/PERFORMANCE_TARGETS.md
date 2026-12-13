# RDNA4intosh Performance Targets & RX 6600 eGPU Baseline Analysis

**Document Status:** Wave 0 Hardware Baseline & Architectural Target Specification  
**Baseline Measurement Host:** macOS 26.7.3 (`25G342`, Darwin 25.6.0 `x86_64`), Intel Core i9-9980HK (8C/16T), Intel UHD Graphics 630 + live **AMD Radeon RX 6600 eGPU (8 GB, `1002:73ff`, Thunderbolt 3)**  
**Machine-Readable Baseline Data:** [`docs/RX6600_BASELINE.json`](RX6600_BASELINE.json)  
**Benchmark Suite:** [`benchmarks/rx6600_metal_bench.mm`](../benchmarks/rx6600_metal_bench.mm), [`benchmarks/rx6600_gl_bench.mm`](../benchmarks/rx6600_gl_bench.mm)

---

## 1. Executive Summary

To ensure the **RDNA4intosh** macOS 26.7.3 driver stack for the **AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / RDNA 4)** delivers true hardware-class graphics performance — not merely "bring-up" rendering — we established an exact, live hardware baseline on the host machine's **AMD Radeon RX 6600 eGPU** using Apple's native `AMDRadeonX6000MTLDriver` (Metal 3) and `AMDRadeonX6000GLDriver` (OpenGL `4.1 ATI-7.1.8`), alongside the recorded **Unigine Heaven 4.0** benchmark.

Our primary end-to-end milestone is to **decisively beat the RX 6600 eGPU's Unigine Heaven 4.0 baseline (55.8 FPS / Score 1407 at 1600×900, 8xAA, Extreme)** on the RX 9060 XT 16GB, targeting **85–110+ FPS (Score 2,150–2,750+, Min FPS ≥ 35)** — a **1.5×–2.0× real-world frame-rate advantage** driven by both Navi 44's silicon superiority and a leaner, lower-overhead kernel/userspace submission architecture than Apple's legacy `IOAccelerator` + OpenGL 4.1 stack.

---

## 2. Silicon Architecture Comparison: RX 6600 (RDNA 2) vs. RX 9060 XT 16GB (RDNA 4)

| Hardware Specification | Baseline: AMD Radeon RX 6600 (Live eGPU) | Target: AMD Radeon RX 9060 XT 16GB | Ratio (9060 XT / 6600) |
| :--- | :--- | :--- | :--- |
| **Die / GFX IP** | Navi 23 / `GFX1032` (RDNA 2) | Navi 44 / `GFX1200` (RDNA 4) | +2 generations |
| **PCI ID** | `1002:73ff` (rev `0x00c7`) | `1002:7590` (Navi 44 XT) | — |
| **Compute Units (CUs)** | 28 CUs | 32 CUs | **1.14×** |
| **Stream Processors (FP32 Lanes)** | 1,792 SPs (single-issue VALU) | 2,048 SPs (RDNA 4 dual-issue VALU) | **1.14×** (up to **2.29×** dual-issue) |
| **Boost Engine Clock** | 2.491 GHz | 3.13+ GHz (SMU 14.0.2 DPM) | **1.26×** |
| **Theoretical FP32 FMA Peak** | 8.93 TFLOPS | 12.82 TFLOPS (1-issue) / 25.64 TFLOPS (2-issue) | **1.44× – 2.87×** |
| **VRAM Capacity** | 8 GB GDDR6 | 16 GB GDDR6 | **2.00×** |
| **Memory Interface & Speed** | 128-bit @ 14 Gbps | 128-bit @ 20 Gbps | **1.43×** |
| **Raw GDDR6 Bandwidth** | 224.0 GB/s | 320.0 GB/s | **1.43×** |
| **Infinity Cache (L3)** | 32 MB (1st-gen) | 32 MB (3rd-gen, higher hit rate) | ~1.2×–1.3× effective |
| **Color / Depth Compression** | GFX10 DCC + HTILE | **GFX12 Unified DCC (no metadata surface!) + HiZ** | Lower BW + simpler driver |
| **Geometry / Primitive Engines** | 2 Shader Engines (~4.98 Gtris/s peak) | Enhanced GFX12 Primitive/NGG + Out-of-Order raster | **~1.35×+** |
| **DMA Engine** | SDMA 5.2 | **SDMA 7.0.0** (async copy + paging) | Higher queue concurrency |
| **Power Management** | SMU 11.0 | **SMU 14.0.2** | Full 3.13 GHz DPM required |

> **Key Architectural Insight:** Pure raw shader + memory hardware scaling alone gives the RX 9060 XT **1.43× raw VRAM bandwidth** and **1.44× single-issue / 2.87× dual-issue FP32 throughput** over the RX 6600. On GFX12, unified DCC eliminates separate CMASK/FMASK/DCC metadata allocations and improves 8× MSAA compression efficiency further. However, **software overhead can easily erase that 1.5×–2× hardware lead** if DPM clocks stay at boot frequencies, if command submission stalls on kernel transitions, or if 8× MSAA targets spill across PCIe/Thunderbolt 3.

---

## 3. Live Measured RX 6600 eGPU Baseline vs. RX 9060 XT Quantitative Targets

All baseline numbers below were measured directly on the live **AMD Radeon RX 6600 eGPU (`0x000000010000058f`)** on macOS 26.7.3 (`25G342`) with verified non-zero output checksums and memory integrity checks.

### 3.1 Real-World Benchmark: Unigine Heaven 4.0 (1600×900, 8×AA, Extreme)

| Metric | Live RX 6600 eGPU (Apple OpenGL 4.1) | RX 9060 XT Minimum Gate | RX 9060 XT Stretch Target |
| :--- | :---: | :---: | :---: |
| **Average FPS** | **55.8 FPS** (`17.92 ms`) | **≥ 80.0 FPS** (`≤ 12.50 ms`) | **≥ 105.0 FPS** (`≤ 9.52 ms`) |
| **Score** | **1,407** | **≥ 2,015** | **≥ 2,645** |
| **Minimum FPS** | **9.7 FPS** (severe stutter!) | **≥ 35.0 FPS** | **≥ 55.0 FPS** |
| **Maximum FPS** | **108.3 FPS** | **≥ 155.0 FPS** | **≥ 200.0 FPS** |

> **Why did RX 6600 drop to 9.7 Min FPS on Apple OpenGL?** Apple's deprecated `4.1 ATI-7.1.8` OpenGL driver suffers from high CPU state-validation overhead, synchronous shader recompiles/pipeline stalls, and occasional TB3-induced frame-pacing hitches. Our Metal vs. OpenGL microbenchmark below confirms a **24.8% rasterization penalty** and **8.06× higher per-draw CPU overhead** in Apple's OpenGL driver on the exact same GPU.

### 3.2 Native Metal & OpenGL Microbenchmark Comparison

| Benchmark Workload | Live RX 6600 eGPU (Measured) | Efficiency / Note | RX 9060 XT 16GB Target |
| :--- | :---: | :--- | :---: |
| **PCIe TB3 H2D (64 MiB / 256 MiB)** | **2.581 / 2.583 GB/s** (`26.0 / 103.9 ms`) | Saturates TB3 PCIe 3.0 ×4 (~22 Gbps payload) | **≥ 2.55 GB/s** (TB3 eGPU) / **≥ 12.0 GB/s** (PCIe 4/5 ×16) |
| **PCIe TB3 D2H (64 MiB / 256 MiB)** | **2.386 / 2.442 GB/s** (`28.1 / 109.9 ms`) | Data integrity verified (`PASS`) | **≥ 2.40 GB/s** (TB3 eGPU) / **≥ 11.0 GB/s** (PCIe 4/5 ×16) |
| **5,000 Draws in 1 CB (Metal CPU)** | **0.074 µs/draw** (`13.57M draws/s`, `1.68 ms` tot) | Userspace PM4 packet ring | **≤ 0.08 µs/draw** (`≥ 12.5M draws/s`) |
| **5,000 CB Submits (Metal `commit`)** | **92.33 µs/CB** (**10,700 submits/s**) | Apple `IOAccelerator` kernel overhead | **< 15.0 µs/CB** (**> 60,000 submits/s**) |
| **Sync Single-CB Roundtrip (TB3)** | **228.38 µs** avg | CPU → TB3 → eGPU → MSI → CPU | **≤ 120 µs** (TB3) / **≤ 35 µs** (native PCIe) |
| **1600×900 8× MSAA PBR + Resolve (Metal)** | **982.49 FPS** (`1.018 ms` wall / `1.001 ms` GPU) | 131,072 tris, 3-light GGX, 1024² mip tex | **≥ 1,450 FPS** (`≤ 0.69 ms` GPU) |
| **1600×900 8× MSAA PBR + Resolve (OpenGL)** | **738.51 FPS** (`1.354 ms` wall) | **24.8% slower** than Metal on same GPU! | **≥ 1,350 FPS** (via Mesa Zink direct GL 4.6) |
| **OpenGL 4.1 5,000 Draw Calls** | **0.594 µs/draw** (`1.68M CPU`, `1.18M` sustained) | **8.06× slower** CPU draw encode than Metal | **≤ 0.25 µs/draw** (`≥ 4.0M draws/s` via Zink) |
| **2M-Triangle Geometry Raster (1600×900)** | **2,171.79 FPS** (**4,343.6 Mtris/s**, `0.451 ms` GPU) | **87.2%** of Navi 23 theoretical prim peak | **≥ 3,000 FPS** (**≥ 6,000 Mtris/s**) |
| **GDDR6 VRAM Copy (256 MiB R + 256 MiB W)** | **192.67 GB/s** wall (**194.53 GB/s** GPU) | **86.8%** of 224 GB/s raw bus | **≥ 275 GB/s** GPU (≥ 86% of 320 GB/s) |
| **Infinity Cache L3 Copy (8 MiB R + 8 MiB W)** | **449.84 GB/s** wall (**493.75 GB/s** GPU) | **2.54×** raw GDDR6 bandwidth | **≥ 650 GB/s** GPU |
| **FP32 FMA Compute Throughput** | **8.493 TFLOPS** wall (**8.547 TFLOPS** GPU) | **95.7%** of 8.93 TFLOPS peak | **≥ 12.2 TFLOPS** (1-issue) / **≥ 20.0 TFLOPS** (dual-issue) |

---

## 4. Mandatory Architectural Requirements to Crush the Baseline

Each requirement below directly targets a measured bottleneck from the RX 6600 eGPU baseline:

### 4.1 Ultra-Low-Latency Command Submission (`< 15 µs`, `> 60,000 submits/s`)
- **Baseline bottleneck:** Apple's `AMDRadeonX6000MTLDriver` measured **92.33 µs per command buffer submit** (**10,700 submits/s**), because each commit traverses heavy `IOAcceleratorFamily2` Mach/IOKit serialization and kernel command-buffer validation.
- **RDNA4intosh architecture:**
  - Allocate per-context **user-mapped PM4 indirect buffer (IB) ring pools** in write-combined (WC) host memory and/or BAR-mapped VRAM.
  - Use a single lightweight `IOConnectCallStructMethod` fast-path (or shared-memory ring + doorbell MMIO kick via `CP_RB_WPTR` / GFX12 MES user-mode queue doorbell) requiring **zero dynamic heap allocations (`IOMalloc`) per submit**.
  - Support **IB2 chaining** so multiple render/compute passes pack into a single ring kick whenever no cross-queue barrier is required.
  - **Verification Gate:** Automated submission microbenchmark must sustain **< 15 µs encode+commit latency** and **> 60,000 submits/s**.

### 4.2 Zero Per-Pass CPU Readbacks & Async Presentation
- **Baseline bottleneck:** Thunderbolt 3 D2H bandwidth is capped at **2.44 GB/s** (`109.9 ms` for 256 MiB) and a single synchronous GPU wait incurs **228.38 µs** roundtrip latency. A naive software present path doing per-frame `glReadPixels` / staging CPU copies of a `1600×900` BGRA8 frame (`5.76 MB`) adds `~2.4 ms` pure PCIe stall + `~0.23 ms` sync wait + CPU blit overhead (~3–4 ms wasted every frame), slashing a 110 FPS workload down to < 75 FPS and causing severe frame-time spikes.
- **RDNA4intosh architecture:**
  - **Zero CPU readbacks** between render passes or during MSAA resolves (`MTLStoreActionMultisampleResolve` runs 100% on-GPU in VRAM).
  - For headless/eGPU window presentation to the iGPU-driven macOS WindowServer (`IOSurface`), use **triple-buffered asynchronous SDMA 7.0.0 DMA transfers** directly into pinned `IOSurface` backing pages — completely decoupled from the GFX 12.0.0 render ring via hardware timeline semaphores (`FENCE64` / `WAIT_REG_MEM64`) so the CPU never calls `waitUntilCompleted` mid-frame.
  - When a display is attached directly to RX 9060 XT (DCN 4.0.1), present via **zero-copy page flip** directly from VRAM scanout buffers (0 bytes over PCIe!).

### 4.3 100% VRAM-Resident 8× MSAA Render Targets & Depth Buffers
- **Memory budget for 1600×900 8× MSAA:**
  - Color 8× MSAA (`BGRA8Unorm`): `1600 × 900 × 4 B × 8 = 46.08 MB`
  - Depth 8× MSAA (`Depth32Float`): `1600 × 900 × 4 B × 8 = 46.08 MB`
  - Resolved Color (`BGRA8Unorm`, 1×): `1600 × 900 × 4 B = 5.76 MB`
  - Total per-frame render-target footprint: **~98 MB** (or **~145 MB** with triple-buffered resolve targets).
- **RDNA4intosh architecture:**
  - All `MTLStorageModePrivate` textures, MSAA attachments, depth buffers, static VBOs/IBOs, and mipmapped textures MUST be placed exclusively in RX 9060 XT's **16 GB local GDDR6 VRAM** (`AMDGPU_GEM_DOMAIN_VRAM`) — never evicted or allocated in host GTT unless VRAM utilization exceeds 90%.
  - Never clear/resolve through CPU-visible mappings; use GFX12 hardware fast-clear + hardware MSAA resolve shaders/CB operations strictly inside VRAM.

### 4.4 SMU 14.0.2 Full DPM Clocks (`3.13+ GHz` GFXCLK, `20 Gbps` MCLK)
- **Why this is non-negotiable:** Out of reset / VBIOS POST, Navi 44 boots at safe-mode clocks (~500–800 MHz GFXCLK, minimal UCLK/MCLK). At 700 MHz instead of 3,130 MHz, FP32 and raster throughput drop by **4.5×** (~24 FPS in Heaven instead of ~105 FPS!).
- **RDNA4intosh architecture:**
  - Load unmodified `psp_14_0_3` / `smu_14_0_2` firmware from `linux-firmware` (`LICENSE.amdgpu`) and bring up the **SMU 14.0.2** mailbox protocol (`MP1_SMN_C2PMSG_*`).
  - Enable full **Dynamic Power Management (DPM)** (`FEATURE_DPM_GFXCLK_BIT`, `FEATURE_DPM_UCLK_BIT`, `FEATURE_DPM_FCLK_BIT`, `FEATURE_DPM_SOCCLK_BIT`, `FEATURE_FAN_CONTROL_BIT`, `FEATURE_THERMAL_BIT`) and set `PP_POWER_PROFILE_FULLSCREEN3D` under active 3D load so GFXCLK boosts reliably to **3.13+ GHz** and GDDR6 runs at **1000 MHz (20 Gbps effective)** = **320 GB/s**.
  - **Verification Gate:** Read back live SMU 14.0.2 telemetry metrics during `rx6600_metal_bench` equivalent confirming `GFXCLK ≥ 3050 MHz`, `MCLK = 20 Gbps`, and VRAM copy `≥ 275 GB/s`.

### 4.5 GFX12 Unified DCC + HiZ + 64 KB / 2 MB Huge Pages
- **RDNA 4 (`GFX1200`) advantage:** Unlike RDNA 2/3, GFX12 introduces **hardware-transparent unified Delta Color Compression (DCC)** managed directly by the GPU memory controller / VM PTE flags (`AMDGPU_PTE_DCC` + swizzle mode `SW_256KB_2D` / `SW_64KB_2D`) without requiring separate software-managed DCC metadata surfaces or explicit decompress passes for most shader reads!
- **RDNA4intosh architecture:**
  - Enable **GFX12 VM page-table huge pages (`2 MB` PDE1 / `64 KB` fragment PTEs)** in `GMC 12.0.0` for all VRAM allocations `≥ 64 KB` (especially 46 MB 8× MSAA surfaces and large vertex/texture buffers) to eliminate GART/VRAM UTCL2 TLB thrashing.
  - Enable **GFX12 Unified DCC** (`PTE_DCC` + proper `max_compressed_block_size` in surface state) on 8× MSAA color targets and render textures, plus **HiZ (Hierarchical Z)** on `Depth32Float` targets, delivering an effective **1.3×–1.6× bandwidth multiplier** on 8× MSAA scenes like Unigine Heaven.

### 4.6 SDMA 7.0.0 Asynchronous Upload & Paging Engine
- **Baseline observation:** Our TB3 transfer benchmark achieved **2.583 GB/s H2D** and **2.442 GB/s D2H** using dedicated blit copies.
- **RDNA4intosh architecture:**
  - Bring up **SDMA 7.0.0** (`sdma_7_0_0` firmware) with dedicated kernel paging ring (for VRAM migration/clear) and user-accessible async copy queues (for `MTLBlitCommandEncoder` / Vulkan `TRANSFER` queues).
  - Overlap texture/buffer streaming on SDMA 7.0.0 concurrently with 3D rendering on GFX 12.0.0, using hardware semaphores so asset uploads never stall the graphics pipeline.
  - Support **scatter-gather DMA (`IOMemoryDescriptor` → physical page list)** with 4 KB–2 MB contiguous coalescing so staging buffers transfer at full PCIe/TB3 wire speed (`≥ 2.55 GB/s` on TB3, `≥ 12+ GB/s` on PCIe Gen4/5).

### 4.7 Direct OpenGL 4.6 via Mesa Zink (Eliminating Apple's Legacy OpenGL 4.1 Tax)
- **Live empirical proof from RX 6600 eGPU:**
  - Identical 1600×900 8× MSAA PBR scene: **982.49 FPS (Metal)** vs. **738.51 FPS (Apple OpenGL `4.1 ATI-7.1.8`)** — Apple's OpenGL stack loses **24.8% of GPU throughput**!
  - 5,000 small draw calls: **0.074 µs/draw (Metal)** vs. **0.594 µs/draw (Apple OpenGL)** — Apple's OpenGL stack incurs **8.06× higher CPU overhead**!
- **RDNA4intosh architecture:**
  - In addition to our native Metal driver plugin (`AIR → SPIR-V → GFX12 ISA` via ACO/LLVM), provide a **Mesa Zink (OpenGL 4.6 Core/Compat) → native GFX12 Vulkan ICD** path!
  - Benefits for Unigine Heaven 4.0 and legacy macOS OpenGL apps:
    - Upgrades macOS from frozen **OpenGL 4.1** to modern **OpenGL 4.6** with persistent mapped buffers, multi-draw indirect, and SPIR-V/ACO shader optimization.
    - Eliminates Apple's `4.1 ATI-7.1.8` single-threaded state-tracker bottleneck, reclaiming the **~25–33% rasterization gap** and eliminating the **9.7 Min FPS** shader-compile stutter via asynchronous pipeline compilation + disk shader cache.

---

## 5. Performance Verification Roadmap (Wave-by-Wave Gates)

| Project Milestone | Benchmark Gate (Must Pass on Real RX 9060 XT 16GB) |
| :--- | :--- |
| **Milestone 1: Kext + GMC 12.0 + SDMA 7.0** | PCIe/TB3 H2D ≥ 2.55 GB/s (TB3) or ≥ 12 GB/s (PCIe), D2H integrity 100% PASS, 2 MB / 64 KB PTEs active |
| **Milestone 2: SMU 14.0.2 + Compute (GFX 12.0)** | GFXCLK boosts to ≥ 3.05 GHz; VRAM 256 MiB copy ≥ 275 GB/s; Infinity Cache ≥ 650 GB/s; FP32 FMA ≥ 12.2 TFLOPS (≥ 20 TFLOPS dual-issue) |
| **Milestone 3: Fast Ring Submission** | 5,000 CB submits: **< 15 µs/CB**, **> 60,000 submits/s** (beating Apple's 92.3 µs / 10.7k submits/s by >6×) |
| **Milestone 4: 3D Raster + GFX12 DCC/HiZ** | 1600×900 8× MSAA PBR ≥ 1,450 FPS (Metal); 2M-tri geometry ≥ 6,000 Mtris/s; zero per-frame CPU readbacks |
| **Milestone 5: Unigine Heaven 4.0 Crown** | **1600×900, 8×AA, Extreme: ≥ 85 FPS (stretch ≥ 105 FPS), Score ≥ 2,150, Min FPS ≥ 35** — decisively crushing the RX 6600 eGPU's **55.8 FPS / Score 1407 / Min 9.7 FPS**! |
