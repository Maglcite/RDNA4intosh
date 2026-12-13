# RDNA4intosh Troubleshooting & Diagnostics Playbook

Systematic diagnostics and recovery procedures for **AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / PCI `1002:7590`)** on **macOS 26.7.3 (`25G342`, Darwin `25.6.0` `x86_64`)** over Thunderbolt 3 eGPU or native PCIe.

---

## Quick Triage Matrix

| Symptom | Most Likely Root Cause | First Diagnostic Command |
| :--- | :--- | :--- |
| **Black screen on boot or login** | DCN 4.0.1 display/EDID mismatch or `agdpmod` | Boot with `rdna4_fb=0 rdna4_headless=1` |
| **`PCI configuration begin` hang** | `ResizeGpuBars`/`ResizeAppleGpuBars` enabled on TB3 | Set both quirks to `-1` in OpenCore |
| **`rdna4ctl: No live IOKit 'RDNA4Core'`** | Kext not loaded, SIP/AuxKC blocked, or TB3 not enumerated | `kmutil showloaded \| grep RDNA4` & `ioreg` |
| **Registers read `0x00000000` / stutter** | GFXOFF enabled (`rdna4_gfxoff=1`) | `rdna4ctl clocks` -> verify `GFXOFF: DISABLED` |
| **Low FPS (~20–30 FPS Heaven), low BW** | SMU 14.0.2 stuck at boot clocks (~500–800 MHz) | `rdna4ctl set-perf 3d && rdna4ctl clocks` |
| **Rendering corruption / GPU hang** | GMC 12.0 VM fault or shader/IB error | `rdna4ctl stats` -> check `VM Faults` |
| **Frozen 3D app, system still alive** | Hung GFX/Compute/SDMA ring | `rdna4ctl reset-queue gfx` |
| **Metal/Zink app dies (`Code Signature`)** | Missing `AMFIPass.kext` or `amfi_get_out_of_my_way=0x1` | Check `nvram boot-args` & `Console.app` |

---

## 1. Black Screen / No Display Output

### Symptoms
- System boots past verbose kernel messages (`-v`), then screen goes dark when WindowServer starts, OR external monitor plugged directly into RX 9060 XT DisplayPort/HDMI shows "No Signal".

### Diagnosis & Fix
1. **Isolate compute/3D bring-up from DCN 4.0.1 display output:**
   - Plug your primary monitor into the host Intel UHD 630 output (or built-in laptop panel).
   - Boot with OpenCore `boot-args` including:
     ```text
     rdna4_enable=1 rdna4_fb=0 rdna4_headless=1 rdna4_accel=1 rdna4_dpm=1 rdna4_gfxoff=0
     ```
   - Log into macOS and verify the GPU booted cleanly via `rdna4ctl info`.
2. **Inspect DCN 4.0.1 logs when re-enabling `rdna4_fb=1`:**
   ```bash
   log show --last 10m --predicate 'eventMessage CONTAINS "DCN401" OR eventMessage CONTAINS "RDNA4FB"'
   ```
   - Confirm DMUB booted (`DMUB ready (SCRATCH0=0x00000001)`).
   - Confirm DP AUX EDID read succeeded (`128 bytes EDID`). If DP AUX fails, verify DisplayPort cable (try DP 1.4 port 0 directly, avoiding passive DP-to-HDMI adapters during bring-up).
3. **AppleGraphicsDevicePolicy (AGDP) Black Screen:**
   - Ensure `agdpmod=pikera` is in `boot-args` if using MacPro7,1 / iMacPro1,1 / MacBookPro SMBIOS.
4. **Verify firmware blob `dcn_4_0_1_dmcub.bin`:**
   ```bash
   rdna4ctl verify-fw /Library/Application\ Support/RDNA4intosh/firmware/navi44
   ```

---

## 2. eGPU Thunderbolt 3 Tunnel Enumeration Failures

### Symptoms
- `rdna4ctl info` says `No live IOKit 'RDNA4Core' service found`, or `1002:7590` is missing from IORegistry, or boot stalls at `PCI configuration begin`.

### Diagnosis & Fix
1. **Check IORegistry for Navi 44 PCI device (`1002:7590` / `1002:7591`):**
   ```bash
   ioreg -r -c IOPCIDevice -l | grep -B 4 -A 12 '"vendor-id" = <02100000>'
   ```
   - Look for `"device-id" = <90750000>` (little-endian `0x7590` for RX 9060 XT) and `"IOPCITunnelled" = Yes`.
2. **If boot hangs at `PCI configuration begin`:**
   - **Cause:** Resizable BAR (`ResizeGpuBars` / `ResizeAppleGpuBars`) attempting to allocate a 16 GiB BAR0 through a Thunderbolt 3 bridge.
   - **Fix:** Set BOTH `Booter -> Quirks -> ResizeAppleGpuBars = -1` AND `UEFI -> Quirks -> ResizeGpuBars = -1` in OpenCore `config.plist` (see [`docs/OPENCORE_SETUP.md`](OPENCORE_SETUP.md)).
3. **Cold-Boot vs. Hot-Plug Ordering:**
   - Power on the eGPU enclosure **before** pressing the Mac/Hackintosh power button so UEFI/Thunderbolt firmware allocates PCIe bus numbers and BAR0/BAR2/BAR5 resources before XNU starts.
   - Check Thunderbolt security level in BIOS (set to **No Security / SL0** or **User Authorization** pre-approved).
4. **Unexpected Cable Unplug (`0xFFFFFFFF` PCIe Reads):**
   - `RDNA4Core` checks for `0xFFFFFFFF` PCIe vendor/device reads during MMIO polling (`rdna4_pci_check_alive`) and transitions safely to `device_lost = true` instead of kernel-panicking.
   - If you see `device_lost` in logs, check your Thunderbolt 3 cable (use a certified active 40 Gbps TB3/TB4 cable ≤ 0.8 m) and PSU 8-pin power delivery (RX 9060 XT 16GB requires ≥ 160–180 W transient headroom).

---

## 3. GFXOFF `0x00000000` Register Reads & Frame-Time Stutter

### Symptoms
- MMIO status registers (`GRBM_STATUS`, `CP_RB0_RPTR`, etc.) intermittently read `0x00000000` during idle transitions, or 3D benchmarks exhibit periodic 10–30 ms micro-stutters.

### Diagnosis & Fix
1. **Check live GFXOFF state:**
   ```bash
   rdna4ctl clocks
   ```
   Look for:
   ```text
   GFXOFF State       : DISABLED
   ```
2. **If GFXOFF shows `ENABLED`:**
   - Ensure `rdna4_gfxoff=0` is present in OpenCore `boot-args` (verify via `nvram boot-args`).
   - Confirm SMU 14.0.2 initialized cleanly in kernel logs (`smu14: GFXOFF disallowed`).
   - Note: `RDNA4Core` defaults `disable_gfxoff = true` unless explicitly overridden by `rdna4_gfxoff=1`.

---

## 4. SMU 14.0.2 Low-Clock Lock (~500–800 MHz Boot Clocks)

### Symptoms
- GPU works and renders cleanly, but performance is ~4× below target (e.g., Unigine Heaven ~25 FPS instead of 85–110+ FPS, or GDDR6 bandwidth < 100 GB/s).

### Diagnosis & Fix
1. **Inspect live clocks & DPM profile:**
   ```bash
   rdna4ctl clocks
   ```
   On RX 9060 XT 16GB under 3D load, you MUST see:
   - `GFXCLK`: **≥ 3050 MHz** (target **3130 MHz** boost)
   - `UCLK`: **2500 MHz** (**20.0 Gbps** effective GDDR6)
   - `Active DPM Profile`: `1 — FULLSCREEN_3D` or `2 — HIGH_DPM`
2. **Force FULLSCREEN3D or HIGH_DPM profile live:**
   ```bash
   rdna4ctl set-perf 3d
   # Or lock peak clocks explicitly for benchmarking:
   rdna4ctl set-perf high --min-mhz 2800 --max-mhz 3130
   rdna4ctl clocks
   ```
3. **If SMU refuses profile switch or reports timeout:**
   - Verify `smu_14_0_2.bin` and `psp_14_0_2_sos.bin` checksums:
     ```bash
     rdna4ctl verify-fw /Library/Application\ Support/RDNA4intosh/firmware/navi44
     ```
   - Check kernel logs for `smu14:` mailbox errors (`PPSMC_Result_*` codes).
   - Ensure `rdna4_dpm=1` is set in `boot-args`.

---

## 5. GMC 12.0 GPUVM Page Faults

### Symptoms
- Rendering artifacts, dropped frames, or `VM Faults > 0` reported by `rdna4ctl stats`.

### Diagnosis & Fix
1. **Capture exact fault address and status:**
   ```bash
   rdna4ctl stats
   ```
   Check:
   - `VM Faults`: must be `0`
   - `last addr`: 48-bit faulting GPUVA
   - `status`: GMC 12.0 fault status register (identifies VMID, client, read/write/exec violation)
2. **Inspect IH 7.0.0 fault interrupt log:**
   ```bash
   log show --last 10m --predicate 'eventMessage CONTAINS "gmc12" OR eventMessage CONTAINS "VM fault"'
   ```
3. **Common Causes:**
   - Application unmapped a GPU buffer (`RDNA4_VA_OP_UNMAP`) while a command buffer referencing that GPUVA was still in flight (missing timeline syncobj wait).
   - Corrupt shader binary or out-of-bounds descriptor write in a custom Vulkan/Metal test.
   - Verify clean driver behavior offline against Virtual Navi 44:
     ```bash
     ./build/Release/rdna4ctl --sim bench-submit 2000
     ```
     (Must report `VM Faults : 0 (PASS)`).

---

## 6. GPU Queue Hangs & MES 12.0 Per-Queue Soft Reset

### Symptoms
- A 3D/compute workload stops advancing (`gfx_rptr` stops catching up to `gfx_wptr`), or `RDNA4_UC_SYNCOBJ_WAIT` times out.

### Diagnosis & Fix
1. **Inspect ring write/read pointers:**
   ```bash
   rdna4ctl stats
   ```
   If `gfx_wptr != gfx_rptr` and stays frozen across two successive `rdna4ctl stats` calls, the GFX queue is stalled.
2. **Trigger a live MES 12.0 per-queue soft reset (no reboot required!):**
   ```bash
   rdna4ctl reset-queue gfx
   # Or for async compute queue 0..3 / SDMA engine 0..1:
   rdna4ctl reset-queue compute 0
   rdna4ctl reset-queue sdma 0
   ```
3. **Verify recovery:**
   - Confirm `Queue Resets` incremented and test a fresh submission:
     ```bash
     rdna4ctl bench-submit 500
     ```
4. **Tuning Hang Detection Timeout:**
   - `RDNA4Core` uses smart progress-based backpressure: it ONLY declares a hang if `rptr` makes **zero progress** for `rdna4_hang_ms` (default `2000` ms). For heavy compute shaders that run > 2 seconds per dispatch, increase via `boot-args`: `rdna4_hang_ms=10000`.

---

## 7. Kext Loading, AuxKC, Metal Bundle & Mesa Zink Issues

### Kext Refuses to Load (`kmutil`)
1. Check permissions — macOS rejects kexts not owned by `root:wheel` or group-writable:
   ```bash
   sudo chown -R root:wheel /Library/Extensions/RDNA4*.kext
   sudo kmutil install --update-all
   ```
2. Inspect exact `kmutil` rejection reason:
   ```bash
   sudo kmutil load -p /Library/Extensions/RDNA4Core.kext
   ```
3. Verify SIP & `SecureBootModel = Disabled` (see [`docs/OPENCORE_SETUP.md`](OPENCORE_SETUP.md)).

### Metal Bundle (`RDNA4MTLDriver.bundle`) or `libRDNA4GL.dylib` Killed by AMFI
- Check `Console.app` -> Crash Reports for `EXC_CRASH (Code Signature Invalid)`.
- Confirm `AMFIPass.kext` is loaded (`kmutil showloaded | grep -i AMFI`) and `amfi_get_out_of_my_way=0x1` is in `nvram boot-args`.

### Mesa Zink Shader Cache or Stutter Issues
- Clear the Zink/ACO disk shader cache and re-launch:
  ```bash
  rm -rf ~/Library/Caches/RDNA4intosh/mesa_shader_cache
  ./scripts/rdna4-run-gl.sh /Applications/Heaven.app
  ```
- Verify Vulkan ICD manifest points to an existing `libvulkan_radeon.dylib`:
  ```bash
  cat /Library/Application\ Support/RDNA4intosh/rdna4_icd.json
  ```

---

## 8. Collecting a Complete Diagnostic & Crash Log Bundle

When filing an issue or debugging a bring-up failure, run the following command to collect a clean, self-contained diagnostic bundle in `~/Desktop/rdna4_diag_$(date +%Y%m%d_%H%M%S)`:

```bash
DIAG_DIR="${HOME}/Desktop/rdna4_diag_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${DIAG_DIR}"

{
  echo "=== OS & Kernel ==="
  sw_vers
  uname -a
  echo "=== SIP & NVRAM ==="
  csrutil status
  nvram boot-args 2>&1 || true
  echo "=== Loaded RDNA4 Kexts ==="
  kmutil showloaded 2>&1 | grep -iE "RDNA4|AMFI|Lilu|WhateverGreen" || true
} > "${DIAG_DIR}/system_summary.txt"

# PCIe / Thunderbolt IORegistry dump
ioreg -r -c IOPCIDevice -l > "${DIAG_DIR}/ioreg_pci.txt" 2>&1 || true

# Kernel log stream for RDNA4Core / RDNA4FB / RDNA4Accel (last 30 minutes)
log show --last 30m --predicate 'eventMessage CONTAINS "RDNA4" OR eventMessage CONTAINS "DCN401" OR eventMessage CONTAINS "smu14" OR eventMessage CONTAINS "psp14" OR eventMessage CONTAINS "gmc12"' > "${DIAG_DIR}/kernel_rdna4.log" 2>&1 || true

# Live CLI telemetry snapshots (JSON)
rdna4ctl info --json > "${DIAG_DIR}/rdna4_info.json" 2>&1 || true
rdna4ctl clocks --json > "${DIAG_DIR}/rdna4_clocks.json" 2>&1 || true
rdna4ctl stats --json > "${DIAG_DIR}/rdna4_stats.json" 2>&1 || true
rdna4ctl verify-fw --json > "${DIAG_DIR}/rdna4_fw_verify.json" 2>&1 || true

# Copy any recent kernel panic logs
ls -t /Library/Logs/DiagnosticReports/*.panic 2>/dev/null | head -n 3 | while read -r p; do
  cp "$p" "${DIAG_DIR}/"
done

echo "Diagnostic bundle saved to: ${DIAG_DIR}"
```
