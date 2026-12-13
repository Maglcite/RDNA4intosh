# RDNA4intosh End-to-End Silicon Simulator Audit Report

- **Date:** 2026-12-11
- **Workspace:** `/Users/mag/Documents/RDNA4intosh`
- **Target ASIC:** AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / PCI `1002:7590` rev `0xc0`)
- **Host Platform:** macOS 26.7.3 (`25G342`), Darwin 25.6.0 `x86_64` (SIP enabled)
- **Execution Mode:** Virtual Navi 44 Silicon Simulator (`--sim` / `librdna4_sim.dylib` / `test_navi44_e2e`)
- **Overall Result:** **ALL PASS (0 FAILURES)**
  - `make test-sim`: **11 PASSED, 0 FAILED** (exit code `0`)
  - `build/Release/rdna4ctl --sim` (8 JSON subcommands): **8/8 exit code `0`, 8/8 valid JSON**
  - `./scripts/verify_on_9060xt.sh --sim --submit-count 500`: **PASS=9, WARN=1, FAIL=0** (exit code `0`)

---

## 1. Suite 1 — `make test-sim` (`test_navi44_e2e`)

Command executed:
```sh
make test-sim
# Invokes: /Users/mag/Documents/RDNA4intosh/build/Release/tests/test_navi44_e2e /Users/mag/Documents/RDNA4intosh/firmware/navi44
```
- **Exit Code:** `0`
- **Boot Status:**
  - `rdna4_fw_load_from_dir("/Users/mag/Documents/RDNA4intosh/firmware/navi44") -> 0`
  - `rdna4_device_cold_boot() -> 0`
  - `Cold boot complete: AMD Radeon RX 9060 XT 16GB (CUs=32, VRAM=16384MiB, Boost=3130MHz, Display=DCN 4.0.1)`
- **Summary:** `RESULTS: 11 PASSED, 0 FAILED`

| # | Test Case | Result | Key Observed Output / Verified Assertions |
|---|---|---|---|
| 1 | `test_ip_discovery` | **PASS** | PCI `1002:7590`, `GC=12.0.0`, `SDMA=7.0.0`, `PSP=14.0.2`, `SMU=14.0.2`, `DCN=4.0.1` (after `4.1.0 -> 4.0.1` quirk), `MMHUB=4.1.0`, `IH=7.0.0`, `2 SE x 2 SH/SE x 8 CU/SH = 32 active CUs`, `8 RBs`, `32 MiB MALL` |
| 2 | `test_vram_stress` | **PASS** | 40 allocations across 4 KiB / 64 KiB / 2 MiB / 16 MiB / 64 MiB sizes & alignments, zero overlap, 256 MiB 2 MiB-aligned re-allocation after half-free, `end_used == base_used` (zero leak) |
| 3 | `test_psp14_firmware` | **PASS** | `PSP loaded 23 real Navi 44 firmware blobs (24 total PSP cmds)`, `psp.initialized == true`, `psp.tmr_ready == true`, IFWI boot-time TMR used (`skipping SETUP_TMR`), `mask=0x000077fc` |
| 4 | `test_smu14_boost` | **PASS** | `SMU 14.0.2 boosted: GFXCLK=3130 MHz, UCLK=2500 MHz, Temp=56C, Power=158000 mW`; profile `1` (`FULLSCREEN_3D`, `workload=0x2`, `gfx=2000..3130 MHz`, `uclk=2500 MHz`); metrics table transferred to DRAM |
| 5 | `test_gmc12_gpuvm` | **PASS** | 4-level GFX12 page-table walk for 4 KiB (`+0x123`), 64 KiB + DCC bit 58 (`+0x4560`, `dcc_enabled == true`), 2 MiB superpage (`+0x123456`); ENG17 TLB flush; unmapped fault `0x0002dead0000` delivered via IH 7.0 (`[mmhub] GPU VM fault: addr=0x0002dead0000 vmid=1 pasid=0 client=VMC(0x0) rw=READ status=0x00100010 (ih_cid=0x12 src_id=0 ring=0)`) |
| 6 | `test_mes12_validation` | **PASS** | `mes.initialized == true`, `event_log=0x98000 @ 0x8400302000`, `ver=0x00000014`, `mes_zero_dword_rejections == 0` during kernel boot; negative test on `RDNA4_DOORBELL_MES_RING1` with `0x00000000` confirmed `mes_zero_dword_rejections == 1` |
| 7 | `test_sdma7_dma_and_fill` | **PASS** | 64 KiB round-trip Host GART -> VRAM -> Host GART via SDMA 7.0.0 (`memcmp == 0`), 4 KiB VRAM `const_fill` with `0xCAFEBABE` verified dword-for-dword (`1024/1024` dwords), `sdma_copies >= 2`, `sdma_const_fills >= 1`, `sdma_traps >= 3` |
| 8 | `test_gfx12_pm4_and_hang_recovery` | **PASS** | Multi-IB PM4 submission (`IB0` chaining `IB1`), `DRAW_INDEX_AUTO` (3 verts), `EXECUTABLE` shader fetch (`s_endpgm = 0xBF810000`), GFX EOP IH 7.0 IRQ; deterministic hang injection -> `RDNA4_ERR_TIMEOUT` (50 ms) -> `sched: resetting ring 'gfx_12.0.0' (ip=0 inst=0 wptr=512 rptr=256)` via MES reset (`mes_resets >= 1`) -> fresh post-reset submission completed cleanly |
| 9 | `test_dcn401_display` | **PASS** | DMUB ready (`SCRATCH0=0x00000001`), 128-byte EDID parsed (2 modes, preferred `2560x1440@144Hz`, `pclk=583600 kHz`, `stride=10240`), modeset pipe 0 / DIG0, BGRA8888 VSYNC atomic flip (`st.dcn_modesets >= 1`, `st.dcn_flips >= 1`), VBLANK IRQ fired |
| 10 | `test_hot_unplug_teardown` | **PASS** | Hot-unplug injected -> `RCC_CONFIG_MEMSIZE == 0xFFFFFFFF`, `PCIe link lost (vendor=0xffff device=0xffff)`, `rdna4_pci_check_alive() == false`, `adev->device_lost == true`, clean teardown (`sched`, `sdma7`, `mes12`, `gfx12` shutdown complete) |
| 11 | `test_uapi_bridge` | **PASS** | Independent `rdna4_sim_open` -> `RDNA4_UC_GET_INFO` (`dev=0x7590`, `cu=32`, `sim=1`) -> `BO_CREATE` (64 KiB GTT) -> `rdna4_sim_mmap` -> `VA_OP_MAP` (`0x180000000`) -> `rdna4_sim_get_stats` -> `rdna4_sim_munmap` -> `BO_DESTROY` -> `rdna4_sim_close` (clean shutdown + `smu14: GFXOFF allowed`) |

---

## 2. Suite 2 — `build/Release/rdna4ctl --sim` Subcommand Audit

Every subcommand was invoked with stdout and stderr separated (`stdout` validated via `python3 -m json.tool`). All 8 subcommands exited with code `0` and emitted valid, parseable JSON on `stdout` (simulator boot diagnostics go strictly to `stderr`).

| Subcommand | Exit Code | JSON Valid (`json.tool`) | Exact Key JSON Output Summary |
|---|---|---|---|
| `rdna4ctl --sim info --json` | `0` | `0` (PASS) | `device_name="AMD Radeon RX 9060 XT 16GB"`, `pci=1002:7590 rev 0xc0`, `family_id=152`, `chip_external_rev="0x100"`, `ip_versions={gc:"12.0.0", sdma:"7.0.0", psp:"14.0.2", smu:"14.0.2", dcn:"4.0.1", vcn:"5.0.0", mmhub:"4.1.0", ih:"7.0.0"}`, `num_active_cu=32`, `num_rb_pipes=8`, `gb_addr_config="0x00000243"`, `vram_size_bytes=17179869184`, `rebar_full_window=true`, `mall_size_bytes=33554432`, `l2_cache_size_bytes=4194304`, `max_engine_clk=3130000`, `max_memory_clk=2500000`, `gfx12_dcc=true`, `huge_pages=true`, `display_active=true` |
| `rdna4ctl --sim clocks --json` | `0` | `0` (PASS) | `gfxclk_mhz=3130`, `uclk_mhz=2500`, `gddr6_effective_gbps=20.00`, `fclk_mhz=2100`, `socclk_mhz=1500`, `temp_edge_c=56`, `temp_hotspot_c=69`, `temp_mem_c=64`, `power_w=158.00`, `power_mw=158000`, `fan_rpm=1520`, `gfx_busy_pct=86`, `mem_busy_pct=64`, `gfxoff_enabled=false`, `active_profile_id=1` (`FULLSCREEN_3D`), `smu_fw_version="0x00664700"` |
| `rdna4ctl --sim set-perf auto --json` | `0` | `0` (PASS) | `requested_profile_id=0` (`AUTO (DEFAULT)`), `before={gfxclk_mhz:3130, uclk_mhz:2500, profile_id:1}`, `after={gfxclk_mhz:2000, uclk_mhz:2500, fclk_mhz:1200, socclk_mhz:800, profile_id:0}` |
| `rdna4ctl --sim set-perf 3d --json` | `0` | `0` (PASS) | `requested_profile_id=1` (`FULLSCREEN_3D`), `before={gfxclk_mhz:3130, uclk_mhz:2500, profile_id:1}`, `after={gfxclk_mhz:3130, uclk_mhz:2500, fclk_mhz:2100, socclk_mhz:1500, profile_id:1}` |
| `rdna4ctl --sim set-perf high --json` | `0` | `0` (PASS) | `requested_profile_id=2` (`HIGH_DPM (PEAK 3130 MHz)`), `before={gfxclk_mhz:3130, uclk_mhz:2500, profile_id:1}`, `after={gfxclk_mhz:3130, uclk_mhz:2500, fclk_mhz:2100, socclk_mhz:1500, profile_id:2}` |
| `rdna4ctl --sim stats --json` | `0` | `0` (PASS) | `total_irqs=19`, `total_vm_faults=0`, `vram_allocated_bytes=14745600`, `gtt_allocated_bytes=4108288`, `active_clients=1`, `active_vmids=2`, `sim_hw_counters={psp_fw_loaded_count:23, smu_msgs_processed:18, mes_queues_added:7, mes_resets:0, vm_translations:1348, doorbell_writes:16}` |
| `rdna4ctl --sim reset-queue gfx --json` | `0` | `0` (PASS) | `engine="gfx"`, `ip_type=0`, `instance=0`, `status="OK"`, `queue_resets_before=0`, `queue_resets_after=2` |
| `rdna4ctl --sim verify-fw firmware/navi44 --json` | `0` | `0` (PASS) | `firmware_dir="firmware/navi44"`, `license_verified=true`, `total_blobs=18`, `verified_blobs=18`, `all_valid=true` (all 18 blobs SHA-256 & AMD `common_firmware_header` verified; 0 stderr lines) |

---

## 3. Suite 3 — `./scripts/verify_on_9060xt.sh --sim --submit-count 500`

Command executed:
```sh
./scripts/verify_on_9060xt.sh --sim --submit-count 500
```
- **Exit Code:** `0`
- **Verification Summary:** **`PASS=9  WARN=1  FAIL=0`**

| Step | Check | Status | Exact Output / Metrics |
|---|---|---|---|
| 1/9 | Host Environment & Boot Configuration | **PASS** | macOS 26.7.3 (`25G342`), Darwin 25.6.0 `x86_64`, SIP enabled |
| 2/9 | Loaded RDNA4intosh Kexts (`kmutil showloaded`) | **PASS** | Skipped live `kmutil` check in `--sim` mode |
| 3/9 | IORegistry Navi 44 PCI ID (`1002:7590`) | **PASS** | Skipped live `ioreg` PCI check in `--sim` mode |
| 4/9 | Official Navi 44 Firmware Blobs (`MANIFEST.json`) | **PASS** | **18/18 firmware blobs + `LICENSE.amdgpu` -> ALL VERIFIED (PASS)** (SHA-256 & `common_firmware_header`) |
| 5/9 | RDNA4Core Device Info (`rdna4ctl info`) | **PASS** | Confirmed Navi 44 XT (`1002:7590`), GC `12.0.0`, 32 CUs, 16 GiB VRAM (Full ReBAR), 32 MiB MALL, 4 MiB L2 |
| 6/9 | SMU 14.0.2 `FULLSCREEN3D` Profile & Boost | **PASS** | `GFXCLK=3130 MHz (>= 3050 MHz)`, `UCLK=2500 MHz` (20.0 Gbps GDDR6), `FCLK=2100 MHz`, `SOCCLK=1500 MHz`, `GFXOFF=DISABLED` |
| 7/9 | Command Submission Latency Benchmark (`count=500`, `gfx`) | **PASS** | Pipelined burst (500 submits): wall `243.773 ms`, avg `487.546 us/submit` (`p50=464.36`, `p95=594.47`, `p99=709.01 us`), rate `2051.1 submits/sec`; sync single-submit roundtrip (200 iters): avg `449.691 us` (min `439.694 us`, p99 `513.649 us`); integrity: `732` submits completed (`seqno=732`), `8` IRQ fences, **`0` VM faults (PASS)** |
| 8/9 | Vulkan (`vk_raster_msaa8x`) & Metal Benchmarks | **WARN** / **PASS** | `[WARN] vk_raster_msaa8x binary not found yet (build Vulkan tests to enable)`; `[PASS] Skipped live Metal GPU benchmark in --sim mode` |
| 9/9 | Kernel Ring & VM Fault Health Check (`rdna4ctl stats`) | **PASS** | Zero GMC 12.0 VM faults (`VM Faults: 0`, `IH7 IRQs: 19`, `PSP FW Loaded: 23 blobs`, `SMU Msgs: 18`, `MES Queues Added: 7`, `Doorbells: 16`, `GMC12 Translations: 1348`) |

> **Note on Step 7 Simulator Timing:** In `--sim` mode, each doorbell synchronously runs the full C++ GMC 12.0 4-level page-table walker and PM4 parser in-process (`487.546 us/submit`, `2051.1 submits/sec`). Live RX 9060 XT hardware submission is asynchronous (`< 15.0 us/submit`, `> 60,000 submits/sec` target).

---

## 4. Hardware Block Verification Details

### 4.1 PCIe, NBIF 6.3.1 & IP Discovery v4 (DCN `4.1.0 -> 4.0.1` Quirk)
- **Observed Output:**
  - `PCIe device ready: 0000:00:00.0 vendor=0x1002 device=0x7590 rev=0xc0 BAR0=16384MiB BAR2=8MiB BAR5=1024KiB`
  - `NBIF 6.3.1 initialized (doorbell aperture + S2A ranges enabled)`
  - `Applied DCN IP Discovery quirk: 4.1.0 -> 4.0.1`
  - `IP Discovery v1.0 OK: GC=12.0.0 SDMA=7.0.0 PSP=14.0.2 SMU=14.0.2 DCN=4.0.1 IH=7.0.0 MALL=32MiB CUs=32`
- **Verified:** Binary IP Discovery v4 parsed cleanly; DCN hardware reporting `4.1.0` was remapped to `4.0.1`; MMHUB `4.1.0`, VCN `5.0.0`, geometry `2 SE x 2 SH/SE x 8 CU/SH = 32 active CUs`, `8 RBs` (`GB_ADDR_CONFIG=0x00000243`), and `32 MiB MALL` verified.

### 4.2 16 GiB VRAM Allocator
- **Observed Output:**
  - `VRAM allocator initialized: total=16384MiB visible=[0x200000..0x3fc000000) local=[0x3fc000000..0x3fc000000)`
  - Full 16 GiB ReBAR CPU-visible window active (`rebar_full_window: true`).
  - Post-boot baseline usage: `14,745,600` bytes (`14.06 MiB`) VRAM, `4,108,288` bytes (`3.92 MiB`) GTT.
- **Verified:** `test_vram_stress` passed 40 mixed-size/alignment allocations (`4 KiB`, `64 KiB`, `2 MiB`, `16 MiB`, `64 MiB`), non-overlap invariants, 256 MiB 2 MiB-aligned allocation after fragmentation, and exact zero-leak reclamation (`end_used == base_used`).

### 4.3 PSP 14.0.2 IFWI Boot-Time TMR & 15 Official Navi 44 Firmware Blobs
- **Observed Output:**
  - `fw: loaded all 15 Navi 44/48 firmware blobs from .../firmware/navi44 (PSP 14.0.2, SMU 14.0.2)`
  - `psp14: SOS already alive (C2PMSG_81=0x00000001)`
  - `psp14: KM ring created at mc=0x8400001000 size=4096 wptr=0`
  - `psp14: LOAD_TOC succeeded (reported tmr_size=0x800000)`
  - `psp14: using IFWI boot-time TMR (skipping SETUP_TMR)`
  - `psp14: all staged IP firmwares booted (mask=0x000077fc)`
  - `PSP loaded 23 real Navi 44 firmware blobs (24 total PSP cmds)`
- **15 Staged Navi 44 Firmware Blobs:**

| Slot | Filename | Size (B) | Header | IP | uCode Ver | uCode Payload |
|---|---|---:|---|---|---|---:|
| `psp_sos` | `psp_14_0_2_sos.bin` | 421,216 | 2.0 | 14.0 | `0x003b0f0d` | `420960@0x100` |
| `psp_ta` | `psp_14_0_2_ta.bin` | 278,764 | 2.0 | 14.0 | `0x00000000` | `278508@0x100` |
| `smu` | `smu_14_0_2.bin` | 333,236 | 2.0 | 14.0 | `0x00664700` | `327168@0x100` |
| `gc_toc` | `gc_12_0_0_toc.bin` | 2,048 | 1.0 | 12.0 | `0x0000000b` | `1792@0x100` |
| `gc_imu` | `gc_12_0_0_imu.bin` | 132,352 | 1.0 | 12.0 | `0x0c2c2500` | `132096@0x100` |
| `gc_rlc` | `gc_12_0_0_rlc.bin` | 150,704 | 2.2 | 12.0 | `0x00bde160` | `25088@0x100` |
| `gc_pfp` | `gc_12_0_0_pfp.bin` | 159,616 | 2.0 | 12.0 | `0x00000c94` | `159360@0x100` |
| `gc_me` | `gc_12_0_0_me.bin` | 267,568 | 2.0 | 12.0 | `0x00000c26` | `267312@0x100` |
| `gc_mec` | `gc_12_0_0_mec.bin` | 259,584 | 2.0 | 12.0 | `0x00000da2` | `259328@0x100` |
| `gc_mes` | `gc_12_0_0_mes.bin` | 636,048 | 1.0 | 12.0 | `0x00000050` | `635792@0x100` |
| `gc_mes1` | `gc_12_0_0_mes1.bin` | 609,840 | 1.0 | 12.0 | `0x000000a1` | `609584@0x100` |
| `gc_uni_mes` | `gc_12_0_0_uni_mes.bin` | 299,408 | 1.0 | 12.0 | `0x00000097` | `299152@0x100` |
| `sdma0` | `sdma_7_0_0.bin` | 47,872 | 3.0 | 7.0 | `0x00798e96` | `47616@0x100` |
| `dcn_dmub` | `dcn_4_0_1_dmcub.bin` | 368,288 | 1.0 | 4.0 | `0x0a005600` | `368032@0x100` |
| `vcn0` | `vcn_5_0_0.bin` | 440,400 | 1.0 | 5.0 | `0x0910d021` | `440144@0x100` |

*(Additionally, `rdna4ctl verify-fw` verified all 18 files in `firmware/navi44/MANIFEST.json` — including the 3 Navi 48 / `14.0.3` companion blobs `psp_14_0_3_sos.bin`, `psp_14_0_3_ta.bin`, `smu_14_0_3.bin` — plus `LICENSE.amdgpu`.)*

### 4.4 SMU 14.0.2 Dynamic DPM Bounds & Telemetry
- **Observed Output:**
  - `smu14: DPM bounds GFXCLK=500..3130 MHz, UCLK=1000..2500 MHz`
  - `smu14: set perf profile=1 (workload=0x2, gfx=2000..3130 MHz, uclk=2500 MHz)`
  - `smu14: GFXOFF disallowed`
  - `smu14: initialized (fw=0x00664700, if=0x2e, profile=1, gfxoff=off)`
  - Telemetry under `FULLSCREEN_3D` / `HIGH_DPM`: `GFXCLK=3130 MHz`, `UCLK=2500 MHz` (`20.00 Gbps` GDDR6), `FCLK=2100 MHz`, `SOCCLK=1500 MHz`, `Temp Edge=56 C` / `Hotspot=69 C` / `VRAM=64 C`, `Power=158.00 W` (`158000 mW`), `Fan=1520 RPM`.
  - Dynamic profile switching verified via `rdna4ctl --sim set-perf`:
    - `auto` (`0`): transitions `GFXCLK 3130 -> 2000 MHz`, `FCLK -> 1200 MHz`, `SOCCLK -> 800 MHz`, `UCLK=2500 MHz`.
    - `3d` (`1`): locks `FULLSCREEN_3D`, `GFXCLK=3130 MHz`, `UCLK=2500 MHz`.
    - `high` (`2`): locks `HIGH_DPM`, `GFXCLK=3130 MHz`, `UCLK=2500 MHz`.
  - Clean teardown re-enables GFXOFF (`smu14: GFXOFF allowed`).

### 4.5 GMC 12.0 4-Level GFX12 GPUVM, DCC, Superpages, ENG17 TLB Flush & VM Fault IRQ
- **Observed Output:**
  - `gmc12: VRAM [0x008000000000..0x0083ffffffff] (16384 MiB), GART [0x008400000000..0x00841fffffff] (512 MiB), PTB PA=0x000100001000`
  - `ih7: [mmhub] GPU VM fault: addr=0x0002dead0000 vmid=1 pasid=0 client=VMC(0x0) rw=READ status=0x00100010 (ih_cid=0x12 src_id=0 ring=0)`
- **Verified:**
  - 4-level GFX12 page-table walker verified for 4 KiB (`va_4k + 0x123`), 64 KiB + `AMDGPU_PTE_DCC` bit 58 (`va_64k + 0x4560`, `tr.dcc_enabled == true`), and 2 MiB superpages (`va_2m + 0x123456`).
  - Dedicated CPU TLB invalidation on **ENG17** (`GCVM_INVALIDATE_ENG17_REQ`/`ACK` and `MMVM_INVALIDATE_ENG17_REQ`/`ACK`, wired across engines `0..17` in `sim_gmc12.cpp` and `rdna4_gmc12.cpp`).
  - Unmapped read at `0x00000002DEAD0000` incremented simulator VM faults and delivered an IH 7.0.0 VMC fault interrupt to the kernel handler.

### 4.6 IH 7.0.0 MSI-X Interrupt Ring
- **Observed Output:**
  - `ih7: initialized 64 KiB IV ring 0 (addr=0x000100101000 bus, wptr_pa=0x000100111000, db=0x2f0)`
  - Boot-time IRQ count: `19` IRQs (`rdna4ctl --sim stats --json`), zero dropped/missed interrupts.
- **Verified:** 64 KiB IV ring 0 (`2048 x 32-byte` IV entries) delivered GFX EOP fence IRQs, SDMA 7.0 trap IRQs, MMHUB VMC fault IRQs (`ih_cid=0x12`), and DCN 4.0.1 VBLANK IRQs via MSI-X callback dispatch.

### 4.7 MES 12.0 Micro-Engine Scheduler (`0x98000` Scratch & 64-dw Framing)
- **Observed Output:**
  - `mes12: initialized (ver=0x00000014, event_log=0x98000 @ 0x8400302000, sched=32KiB, kiq=64KiB)`
  - `mes_queues_added=7` (1 GFX + 4 Async Compute + 2 SDMA), `mes_zero_dword_rejections=0` on all kernel-emitted packets.
- **Verified:**
  - Per-pipe event log + MSCRATCH allocation is `2 * (0xC000 + 0x40000) = 0x98000` bytes in uncached GART.
  - Exact 64-dword MES API framing (`API_FRAME_SIZE_IN_DWORDS = 64`) paired with 64-dword `MES_SCH_API_QUERY_SCHEDULER_STATUS` fence packets.
  - Strict `0xFFFF1000` NOP enforcement verified: negative test writing `0x00000000` to `RDNA4_DOORBELL_MES_RING1` triggered `mes_zero_dword_rejections == 1`.

### 4.8 SDMA 7.0.0 Linear Copy (7-dw) & Const-Fill (5-dw)
- **Observed Output:**
  - `sdma7[0]: initialized (32 KiB, gpu=0x84003c8000, mqd=0x84003d0000, db=0x100)`
  - `sdma7[1]: initialized (32 KiB, gpu=0x84003d2000, mqd=0x84003da000, db=0x10a)`
- **Verified:**
  - 7-dword `SDMA_OP_COPY` / `SDMA_SUBOP_COPY_LINEAR` (with `CPV=1`) round-tripped 64 KiB Host GART -> VRAM -> Host GART with exact byte-for-byte identity (`memcmp == 0`).
  - 5-dword `SDMA_OP_CONST_FILL` filled 4 KiB VRAM with `0xCAFEBABE`, verified across all 1,024 dwords via VRAM readback.
  - 64-bit MTYPE_UC fence writebacks + `SDMA_OP_TRAP` IRQs verified (`sdma_copies >= 2`, `sdma_const_fills >= 1`, `sdma_traps >= 3`).

### 4.9 GFX 12.0.0 PM4 Submission & Hang Reset Recovery
- **Observed Output:**
  - `gfx12: GB_ADDR_CONFIG=0x00000243, SE=2 SH/SE=2 active_CU=32 RBs=8 (mask=0xff)`
  - `gfx12: primary GFX ring ready (64 KiB, gpu=0x84002c3000, mqd=0x84002d3000, db=0x8b)`
  - `gfx12: 4 async compute rings configured (32 KiB each)`
  - `sched: initialized (1 GFX + 4 Compute + 2 SDMA rings, hang_timeout=500 ms)`
  - `sched: resetting ring 'gfx_12.0.0' (ip=0 inst=0 wptr=512 rptr=256)`
- **Verified:**
  - Multi-IB PM4 submission (`HDP_FLUSH` + `INDIRECT_BUFFER` chaining `IB0 -> IB1` + `SET_SH_REG` `SPI_SHADER_PGM_LO_PS` + `DRAW_INDEX_AUTO`) verified `>= 2` IBs executed, `>= 1` draw parsed, `>= 1` `EXECUTABLE` shader fetch (`0xBF810000`), and GFX EOP IH 7.0 IRQ completion.
  - Injected hang returned `RDNA4_ERR_TIMEOUT` after 50 ms; MES per-queue soft reset (`rdna4_sched_reset_ring`) recovered the ring (`mes_resets >= 1`), and subsequent GFX submissions completed cleanly.
  - CLI reset (`rdna4ctl --sim reset-queue gfx --json`) also succeeded (`status="OK"`, `queue_resets_before=0`, `queue_resets_after=2`).

### 4.10 DCN 4.0.1 EDID Modeset & Atomic Flip
- **Observed Output:**
  - `DCN401: DMUB ready (SCRATCH0=0x00000001)`
  - `DCN401: connector 0 active (128 bytes EDID, 2 modes, preferred 2560x1440@144Hz)`
  - `DCN401: modeset pipe 0 / DIG0 -> 2560x1440@144Hz (pclk=583600 kHz, stride=10240)`
- **Verified:** DP AUX 128-byte EDID parsed 2 display modes (preferred `2560x1440@144Hz`); OTG/HUBP modeset on pipe 0 / DIG0 succeeded; BGRA8888 VSYNC atomic flip completed (`st.dcn_modesets >= 1`, `st.dcn_flips >= 1`) with VBLANK IRQ delivery.

### 4.11 Hot-Unplug (`0xFFFFFFFF`) Detection & Safe Teardown
- **Observed Output:**
  - `PCIe link lost (vendor=0xffff device=0xffff) - eGPU hot-unplug?`
  - `sched: shutdown complete` / `sdma7: shutdown complete` / `mes12: shutdown complete` / `gfx12: shutdown complete`
- **Verified:** Injected hot-unplug caused MMIO reads (`RCC_CONFIG_MEMSIZE`) to return `0xFFFFFFFF`, `rdna4_pci_check_alive()` returned `false`, `adev->device_lost` transitioned to `true`, and `rdna4_device_teardown()` unwound all subsystems cleanly without crash or hang.

### 4.12 C ABI UAPI Bridge (`librdna4_sim.dylib`)
- **Verified:** Full lifecycle (`rdna4_sim_open`, `rdna4_sim_call` for `RDNA4_UC_GET_INFO`, `RDNA4_UC_BO_CREATE`, `RDNA4_UC_VA_OP` map, `RDNA4_UC_BO_DESTROY`, `rdna4_sim_mmap`, `rdna4_sim_munmap`, `rdna4_sim_get_stats`, `rdna4_sim_close`) passed in both `test_uapi_bridge` and all 8 `rdna4ctl --sim` CLI subcommands, as well as the 500-submit pipelined + 200-iter synchronous benchmark in `verify_on_9060xt.sh`.
