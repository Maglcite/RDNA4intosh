# OpenCore Setup Guide — macOS 26.7.3 (Darwin 25.6.0) + RX 9060 XT 16GB eGPU

This guide documents the exact, verified OpenCore `config.plist` settings required to run **RDNA4intosh** on **macOS 26.7.3 (`25G342`, Darwin `25.6.0` `x86_64`)** with an **AMD Radeon RX 9060 XT 16GB (Navi 44 XT / GFX1200, PCI `1002:7590`)** connected via **Thunderbolt 3 eGPU** (or native PCIe slot).

> **Safety First:** Neither `scripts/install.sh` nor any other tool in this repository ever mounts `/Volumes/EFI` or edits your OpenCore `config.plist` automatically. Always create a verified **USB Emergency Rollback EFI** (Section 6) before making any bootloader changes.

---

## 1. Prerequisites & System Requirements

- **OS:** macOS 26.7.3 (`25G342`, Darwin 25.6.0 `x86_64`)
- **Bootloader:** OpenCore 1.0.x+
- **GPU:** AMD Radeon RX 9060 XT 16GB (`1002:7590`) or RX 9060 (`1002:7591`); companion Navi 48 (`1002:7550` / `1002:7551`) also matched by `RDNA4Core.kext`
- **iGPU / Primary Display (Recommended for Initial Bring-Up):** Working Intel UHD Graphics 630 (or other supported display adapter) so macOS WindowServer always has a fallback display while validating the RX 9060 XT eGPU
- **Firmware:** All 18 official unmodified Navi 44/48 blobs verified via:
  ```bash
  ./build/Release/rdna4ctl verify-fw firmware/navi44
  ```

---

## 2. Exact OpenCore `config.plist` Changes

### 2.1 `NVRAM` -> `Add` -> `7C436110-AB2A-4BBB-A880-FE41995C9F82`

Set **`csr-active-config`** to **`430A0000`** (little-endian hex for **`0x0A43`**) and configure **`boot-args`**:

```xml
<key>7C436110-AB2A-4BBB-A880-FE41995C9F82</key>
<dict>
    <key>csr-active-config</key>
    <data>QwoAAA==</data> <!-- Hex: 430A0000 = 0x0A43 -->
    <key>boot-args</key>
    <string>rdna4_enable=1 rdna4_fb=1 rdna4_accel=1 rdna4_dpm=1 rdna4_gfxoff=0 amfi_get_out_of_my_way=0x1 -v keepsyms=1 debug=0x100</string>
</dict>
```

> **Also ensure `NVRAM -> Delete -> 7C436110-AB2A-4BBB-A880-FE41995C9F82`** includes `csr-active-config` and `boot-args` so OpenCore applies your updated values on the next boot (instead of keeping stale NVRAM values).

#### Breakdown of `csr-active-config = 0x0A43` (`430A0000`)

| Bit | Value | Flag Name | Why Required on macOS 26.7.3 |
| :---: | :---: | :--- | :--- |
| 0 | `0x0001` | `CSR_ALLOW_UNTRUSTED_KEXTS` | Permits loading locally built unsigned `RDNA4Core/FB/Accel.kext` |
| 1 | `0x0002` | `CSR_ALLOW_UNRESTRICTED_FS` | Allows `/Library/GPUBundles` and AuxKC updates |
| 6 | `0x0040` | `CSR_ALLOW_UNAPPROVED_KEXTS` | Allows AuxKC kext loading without notarization |
| 9 | `0x0200` | `CSR_ALLOW_ANY_RECOVERY_OS` | Safe recovery/debug tooling compatibility |
| 11 | `0x0800` | `CSR_ALLOW_UNAUTHENTICATED_ROOT` | Compatibility with macOS 26 AuxKC / snapshot staging |
| **Total** | **`0x0A43`** | Little-endian bytes: `43 0A 00 00` | Base64 in plist: `QwoAAA==` |

#### Complete `RDNA4Core.kext` Boot-Arg Reference

Verified directly against `RDNA4Core::parseBootArgs()` in [`kernel/core/rdna4_kext.cpp`](../kernel/core/rdna4_kext.cpp):

| Boot-Arg | Default | Description |
| :--- | :---: | :--- |
| `rdna4_enable=1` | `1` | Enable Navi 44 hardware initialization (`0` attaches stub only — safe debug fallback) |
| `-rdna4_safe` | off | Safe bring-up mode: skips heavy ring/display bring-up for kernel panic isolation |
| `rdna4_fb=1` | `1` | Enable DCN 4.0.1 framebuffer (`RDNA4FB.kext`). Set `0` for headless TB3 eGPU bring-up |
| `rdna4_accel=1` | `1` | Enable Metal/IOAccelerator bridge (`RDNA4Accel.kext`) |
| `rdna4_dpm=1` | `1` | Boot-time SMU 14.0.2 DPM profile: `0` = Auto, `1` = `FULLSCREEN_3D` (3130 MHz boost), `2` = `HIGH_DPM` |
| `rdna4_gfxoff=0` | `0` | `0` disables GFXOFF (strongly recommended: prevents `0x0` MMIO reads & frame-time stutter); `1` allows GFXOFF |
| `rdna4_hang_ms=2000` | `2000` | Hang detection timeout in ms (`100`–`30000`) when ring `rptr` makes zero progress |
| `rdna4_headless=1` | `0` | Forces headless eGPU mode (skips DCN 4.0.1 modeset even if a monitor is attached) |
| `rdna4_scanout_export=0` | `1` | `1` lets direct (non-accel-proxied) clients such as the Mesa bridge acquire the live DCN scanout BO for direct presentation; `0` restricts `BO_GET_SCANOUT` to administrator clients. Accel-proxied clients (Metal plugin / WindowServer) can never acquire it. Set `0` if you do not use the Vulkan WSI direct-scanout path and want to keep the composited desktop surface unmappable by ordinary apps |

> **Recommended First-Boot Tip:** For your very first physical swap from RX 6600 to RX 9060 XT on a Thunderbolt 3 eGPU, you can boot with `rdna4_fb=0 rdna4_headless=1` while keeping your monitor on the Intel UHD 630 iGPU, verify `rdna4ctl info/clocks/bench-submit`, and then enable `rdna4_fb=1` once confirmed!

---

### 2.2 `Misc` -> `Security`

```xml
<key>SecureBootModel</key>
<string>Disabled</string>
<key>DmgLoading</key>
<string>Any</string>
<key>Vault</key>
<string>Optional</string>
```

`SecureBootModel = Disabled` is mandatory on macOS 26.7.3 when building an Auxiliary Kernel Collection (`kmutil install --update-all`) containing third-party unsigned kexts.

---

### 2.3 `Kernel` -> `Add` (`AMFIPass.kext` & Kext Placement)

1. **Add `AMFIPass.kext` (v1.4.1+ / macOS 26 compatible)** to `EFI/OC/Kexts/` and enable it in `Kernel -> Add` (after `Lilu.kext`):
   - **Why:** On macOS 26.7.3, AMFI enforces strict TeamID/Apple-signed validation on Mach-O bundles loaded into WindowServer, Metal processes (`/Library/GPUBundles/RDNA4MTLDriver.bundle`), and `DYLD_INSERT_LIBRARIES` interposers (`libRDNA4GL.dylib`). `AMFIPass.kext` (paired with `amfi_get_out_of_my_way=0x1` for full bring-up) allows RDNA4intosh's userspace Metal, Vulkan, and Zink libraries to load cleanly without `SIGKILL (Code Signature Invalid)` crashes.
2. **Where to install `RDNA4Core.kext`, `RDNA4FB.kext`, and `RDNA4Accel.kext`:**
   - **Recommended:** Install all three into `/Library/Extensions/` via `sudo ./scripts/install.sh` (which builds the Auxiliary Kernel Collection cleanly via `kmutil install --update-all`).
   - **BootKC vs. AuxKC Architectural Note:**
     - `RDNA4Core.kext` links **only BootKC-safe KPIs** (`IOPCIFamily`, `iokit`, `libkern`, `mach`, `bsd`, `unsupported`), so it *can* also be injected via OpenCore `EFI/OC/Kexts/` if needed during early bring-up.
     - `RDNA4FB.kext` (`IOGraphicsFamily`) and `RDNA4Accel.kext` (`IOAcceleratorFamily2`) link non-BootKC graphics KPIs and **MUST** reside in `/Library/Extensions/` (AuxKC) — do **not** inject `RDNA4FB.kext` or `RDNA4Accel.kext` from OpenCore `EFI/OC/Kexts/`.
3. **Existing RX 6600 / `WhateverGreen.kext` Settings:**
   - Keep `Lilu.kext` and `WhateverGreen.kext` if your Intel UHD 630 iGPU relies on them.
   - Keep `agdpmod=pikera` if your SMBIOS uses `AppleGraphicsDevicePolicy` board-id blacklisting (harmless for RDNA4intosh and preserves RX 6600 rollback compatibility).
   - Remove any `DeviceProperties` spoofs targeting the old RX 6600 PCI path (e.g., fake `device-id` overrides on the eGPU root port) so Navi 44 reports its true `1002:7590` PCI ID.

---

### 2.4 `Booter` -> `Quirks` — Thunderbolt 3 ReBAR Safety (`ResizeGpuBars` / `ResizeAppleGpuBars`)

> **CRITICAL FOR THUNDERBOLT 3 eGPU USERS — DO NOT ENABLE 16 GiB ReBAR OVER TB3!**

```xml
<key>ResizeAppleGpuBars</key>
<integer>-1</integer>
```
And under `UEFI -> Quirks`:
```xml
<key>ResizeGpuBars</key>
<integer>-1</integer>
```

#### Why This Matters for Thunderbolt 3 vs. Native PCIe

| Topology | `ResizeGpuBars` | `ResizeAppleGpuBars` | Resulting BAR0 Window | Reason |
| :--- | :---: | :---: | :--- | :--- |
| **Thunderbolt 3 eGPU** *(Primary Target)* | **`-1` (Disabled)** | **`-1` (Disabled)** | **256 MiB** CPU-visible + 16 GiB GPU-private | TB3 controllers (Alpine/Titan Ridge) allocate a tight PCIe prefetchable MMIO window over the tunnel. Requesting a 16 GiB BAR0 causes `PCI configuration begin` boot hangs or failure to enumerate `1002:7590`. RDNA4intosh automatically uses 256 MiB BAR0 + SDMA 7.0.0 async VRAM paging + 100% VRAM-resident private render targets with zero performance loss on TB3! |
| **Native Desktop PCIe Gen4/5 ×16** *(with BIOS Above 4G Decoding)* | `0` (Max) or `10` (1 GiB) | `0` (Max) or `10` (1 GiB) | **1 GiB – 16 GiB** Full ReBAR | Direct CPU root complex MMIO space supports full 16 GiB BAR0 mapping. Verify via `rdna4ctl info` (`ReBAR Visible Win: 16.00 GiB (Full ReBAR Active)`). |

---

## 3. Swapping In the RX 9060 XT 16GB (Step-by-Step)

1. **Create your USB Emergency Rollback EFI first** (Section 6 below).
2. **Build & install RDNA4intosh while still on your working system:**
   ```bash
   cd /Users/mag/Documents/RDNA4intosh
   ./build/Release/rdna4ctl verify-fw firmware/navi44
   sudo ./scripts/install.sh --dry-run   # preview every action
   sudo ./scripts/install.sh             # installs kexts, bundles, support files, runs kmutil
   ```
3. **Update your OpenCore `config.plist`** with the exact settings from Section 2, save, and validate with `ocvalidate`.
4. **Shut down macOS completely** (`sudo shutdown -h now`) — do **not** hot-swap the GPU inside the eGPU enclosure while powered.
5. **Swap the RX 6600 out and install the AMD Radeon RX 9060 XT 16GB** into the Thunderbolt 3 eGPU enclosure, verify PCIe 8-pin power cable seating, and power on.
6. **Boot macOS 26.7.3** with verbose (`-v`) enabled. Watch for `[RDNA4 INF] Cold boot complete: AMD Radeon RX 9060 XT 16GB`.
7. **Run automated on-hardware verification:**
   ```bash
   cd /Users/mag/Documents/RDNA4intosh
   ./scripts/verify_on_9060xt.sh
   ```

---

## 4. Verifying Loaded Configuration Post-Boot

Run these read-only checks after booting macOS 26.7.3:

```bash
# Confirm SIP & boot-args took effect
csrutil status
nvram boot-args

# Confirm RDNA4Core / RDNA4FB / RDNA4Accel loaded into XNU
kmutil showloaded | grep -i RDNA4

# Confirm Navi 44 PCI device (1002:7590) enumerated over Thunderbolt
ioreg -r -c IOPCIDevice -l | grep -E '"vendor-id"|"device-id"|"IOPCITunnelled"|RDNA4'

# Confirm GPU discovery, 3130 MHz SMU boost, and submission throughput
rdna4ctl info
rdna4ctl set-perf 3d
rdna4ctl clocks
rdna4ctl bench-submit 5000
```

---

## 5. Launching OpenGL 4.6 Apps (Unigine Heaven 4.0) via Mesa Zink

To bypass Apple's deprecated OpenGL 4.1 driver and run Unigine Heaven 4.0 on Mesa Zink (OpenGL 4.6) + RADV/ACO on your RX 9060 XT 16GB:

```bash
./scripts/rdna4-run-gl.sh /Applications/Heaven.app
```

Add `--hud` to display live FPS and frame-time telemetry overlay.

---

## 6. USB Emergency EFI Rollback Procedure

**Always prepare this USB recovery drive before modifying your internal EFI partition:**

1. Insert any spare USB flash drive (≥ 1 GB) and format it as **FAT32 / MBR or GPT** labeled `OC_RESCUE`.
2. Mount your current working internal EFI partition (e.g., `diskutil mount disk0s1` — check `diskutil list` first!) and copy the **entire** `/Volumes/EFI/EFI` folder onto `/Volumes/OC_RESCUE/EFI`:
   ```bash
   cp -R /Volumes/EFI/EFI /Volumes/OC_RESCUE/EFI
   ```
3. **Test booting from `OC_RESCUE` once** via your BIOS/UEFI boot menu (F8/F11/F12/Option) to confirm it boots your current macOS 26.7.3 + RX 6600 cleanly.
4. **If an experimental RX 9060 XT boot ever fails or panics:**
   - **Fastest Recovery (No USB needed):** Disconnect the Thunderbolt 3 eGPU cable and reboot — macOS boots cleanly on Intel UHD 630 without `RDNA4Core` probing any PCI device. Once logged in, run `sudo ./scripts/uninstall.sh` or edit `boot-args` to add `rdna4_enable=0` or `-rdna4_safe`.
   - **Full EFI Rollback (Via USB):** Select `OC_RESCUE` in your UEFI boot picker, choose **Reset NVRAM** (if stale `boot-args` were saved), boot macOS, and restore `/Volumes/OC_RESCUE/EFI` back to your internal EFI partition.
