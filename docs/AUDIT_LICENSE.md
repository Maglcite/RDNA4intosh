# RDNA4intosh License & Clean-Room Hygiene Audit

**Audit Scope:** Full workspace `/Users/mag/Documents/RDNA4intosh` (excluding build-only `.toolchain/` and reference-only `third_party/`) and turnkey release package `dist/RDNA4intosh-v1.0-macOS26/`  
**Target Release:** `RDNA4intosh-v1.0-macOS26` (macOS 26.7.3 `x86_64`, AMD Radeon RX 9060 XT 16GB / Navi 44 / GFX1200)  
**Overall Verdict:** **PASS — Zero PolyForm Noncommercial code, zero license boundary violations, 100% SPDX coverage on authored source files, and verified `dlopen` isolation of LGPL-3.0 components.**

---

## 1. PolyForm Noncommercial & Clean-Room Hygiene Scan

### Verification Command
```bash
grep -rnIiE "polyform|noncommercial|non-commercial|nullmoth" \
  /Users/mag/Documents/RDNA4intosh \
  --exclude-dir=third_party --exclude-dir=.toolchain \
  --exclude-dir=build --exclude-dir=target \
  --exclude-dir=dist --exclude-dir=.git
```

### Exact Scan Findings

| Pattern | Matches Outside `userspace/air2spirv/` | Matches Inside `userspace/air2spirv/` | Audit Assessment |
| :--- | :---: | :---: | :--- |
| `polyform` | **0** | **0** | **CLEAN** — Zero PolyForm Noncommercial code or references exist anywhere in the workspace. |
| `noncommercial` / `non-commercial` | **0** | **1** (`COPYING:272`) | **CLEAN** — Single match is standard FSF GNU GPL v3.0 boilerplate text in `userspace/air2spirv/COPYING`. |
| `nullmoth` | **0** | **17** (`Cargo.toml`, `FORK.md`, `README.md`, 13 upstream `.ll` test fixtures) | **CLEAN** — Strictly confined to the standalone LGPL-3.0-or-later `metal2vulkan` fork attribution and upstream LLVM IR test fixture metadata (`!DIFile` debug paths). Zero code from any PolyForm directory (`kexts/`, `plugin/`, `build/`, `package/`) exists anywhere in RDNA4intosh. |

---

## 2. SPDX Source Header Audit

### Verification Command
```bash
grep -rn "SPDX-License-Identifier" /Users/mag/Documents/RDNA4intosh \
  --exclude-dir=third_party --exclude-dir=.toolchain \
  --exclude-dir=build --exclude-dir=target \
  --exclude-dir=dist --exclude-dir=.git \
  | awk -F'SPDX-License-Identifier:' '{print $2}' | sort | uniq -c
```

### Exact Tag Distribution

| SPDX Identifier | File Count | Scope |
| :--- | :---: | :--- |
| `BSD-3-Clause` | **89** | Core kexts (`RDNA4Core`, `RDNA4FB`, `RDNA4Accel`), `kernel/compat`, `kernel/include/*.h`, `userspace/mesa-bridge/{rdna4_bridge.*,ac_apple_iokit.*}`, `userspace/metal-plugin/`, `userspace/opengl-zink/`, `userspace/air2spirv/include/rdna4_air.h`, `tests/`, `benchmarks/`, `tools/`, `scripts/`, `Makefile` |
| `MIT` | **16** | Navi 44 hardware register & IP headers (`kernel/include/hw/*.h`, 12 files), libdrm compatibility headers (`userspace/mesa-bridge/{amdgpu.h,xf86drm.h}`), Mesa RADV macOS patch (`userspace/mesa-patches/radv-macos-gfx12.patch`) |
| `LGPL-3.0-or-later` | **5** | Standalone Rust C-ABI wrapper (`userspace/air2spirv/rdna4_capi/{build.rs,src/*.rs}`), wrapping `userspace/air2spirv/metal2vulkan/` (LGPL-3.0-or-later) |
| *(None — generated hex arrays)* | **5** | Auto-generated SPIR-V C header arrays in `tests/vulkan/{heaven_*,stress_comp}_spv.h` produced by `glslangValidator` from BSD-3 GLSL sources |

**Result:** **100% of authored source files** carry explicit, boundary-accurate `SPDX-License-Identifier` tags.

---

## 3. Component License Boundaries

| Component | Artifact(s) in Release Package | License | License File(s) in `licenses/` | Isolation / Compliance Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Kernel Extensions** (`RDNA4Core`, `RDNA4FB`, `RDNA4Accel`) | `kexts/RDNA4{Core,FB,Accel}.kext` | **BSD-3-Clause** *(with MIT HW headers)* | `LICENSE`, `NOTICE` | Authored clean-room C++17; register offsets in `kernel/include/hw/*.h` retain original AMD/Linux MIT notices. |
| **Metal 3 Driver Bundle** | `bundles/RDNA4MTLDriver.bundle` | **BSD-3-Clause** | `LICENSE`, `NOTICE` | Links only Apple system frameworks + `@rpath/libvulkan.1.dylib`. Loads `librdna4_air2spirv.dylib` strictly via runtime `dlopen()` through `rdna4_air.h`. |
| **Mesa 27 RADV + ACO (GFX1200)** | `lib/libvulkan_radeon.dylib` | **MIT** *(+ BSD-3 `rdna4-mesa-bridge`)* | `LICENSE`, `NOTICE` | Compiled from Mesa 3D (`third_party/mesa`) + `userspace/mesa-patches/radv-macos-gfx12.patch` + BSD-3 IOKit bridge. |
| **Mesa 27 Zink (OpenGL 4.6)** | `lib/zink/*` | **MIT** | `LICENSE`, `NOTICE` | Standard Mesa Gallium/EGL/GLES/Zink libraries (`libEGL.1.dylib`, `libGLESv1_CM.1.dylib`, `libGLESv2.2.dylib`, `libgallium_dri.dylib`). |
| **OpenGL CGL Interposer** | `lib/libRDNA4GL.dylib` | **BSD-3-Clause** | `LICENSE`, `NOTICE` | Authored Objective-C++/C++ interposer (`DYLD_INSERT_LIBRARIES`) bridging macOS CGL/IOSurface to Mesa Zink. |
| **Khronos Vulkan Loader 1.4.371** | `lib/libvulkan.1.dylib` | **Apache-2.0** | `NOTICE` | Unmodified Khronos `Vulkan-Loader` shared library (dereferenced Mach-O binary). |
| **AIR-to-SPIR-V Translator** | `lib/librdna4_air2spirv.dylib` | **LGPL-3.0-or-later** | `LICENSE.LGPL-3.0`, `COPYING.GPL-3.0` | Standalone user-replaceable `.dylib` loaded exclusively via `dlopen()` per LGPL-3.0 Section 4. Full Rust source (`userspace/air2spirv/`) included in repo. |
| **LLVM 19 Bitcode Disassembler** | `lib/libLLVM.19.1.dylib` | **Apache-2.0 WITH LLVM-exception** | `LICENSE.LLVM.TXT` | Loaded in-process via `dlopen()` by `librdna4_air2spirv.dylib` for AIR bitcode parsing (`LLVMParseBitcodeInContext2`). |
| **Zstandard Runtime** | `lib/libzstd.1.dylib` | **BSD-3-Clause** | `NOTICE` | Runtime compression dependency referenced by `libLLVM.19.1.dylib` via `@loader_path/libzstd.1.dylib`. |
| **CLI, Scripts & Documentation** | `bin/rdna4ctl`, `scripts/*`, `tools/fetch_navi44_firmware.py`, `docs/*` | **BSD-3-Clause** | `LICENSE`, `NOTICE` | Authored diagnostic CLI, turnkey installer/uninstaller, OpenGL launcher, hardware verification harness, and guides. |
| **AMD Navi 44 Binary Firmware** | Fetched via `tools/fetch_navi44_firmware.py` | **AMD `LICENSE.amdgpu`** | `LICENSE.amdgpu` | Unmodified upstream `linux-firmware` blobs (`18/18` verified via `rdna4ctl verify-fw`). Never disassembled, decompiled, or modified. |

---

## 4. Dynamic Linkage & LGPL-3.0 Isolation Verification (`otool -L`)

Verified directly on the release binaries via `otool -L`:

- **`RDNA4MTLDriver.bundle/Contents/MacOS/RDNA4MTLDriver` (BSD-3-Clause):**
  - Links ONLY: `Metal`, `Foundation`, `IOSurface`, `IOKit`, `CoreGraphics`, `CoreFoundation`, `@rpath/libvulkan.1.dylib`, `/usr/lib/libc++.1.dylib`, `/usr/lib/libSystem.B.dylib`, `/usr/lib/libobjc.A.dylib`.
  - **Confirmed ZERO `LC_LOAD_DYLIB` link dependency on `librdna4_air2spirv.dylib`, `libLLVM.19.1.dylib`, or `libzstd.1.dylib`.**
  - Runtime invocation occurs exclusively via `dlopen()` against the locked BSD-3 C ABI in `userspace/air2spirv/include/rdna4_air.h` (`rdna4_air_abi_version`, `rdna4_air_translate`, `rdna4_air_free`).
- **`librdna4_air2spirv.dylib` (LGPL-3.0-or-later):**
  - Links ONLY: `/usr/lib/libiconv.2.dylib`, `/usr/lib/libc++.1.dylib`, `/usr/lib/libSystem.B.dylib`.
  - Dynamically loads `libLLVM.19.1.dylib` via `dlopen()`.
- **`libLLVM.19.1.dylib` (Apache-2.0 WITH LLVM-exception):**
  - Links ONLY: `/usr/lib/libSystem.B.dylib`, `/usr/lib/libz.1.dylib`, `@loader_path/libzstd.1.dylib`, `/usr/lib/libxml2.2.dylib`, `/usr/lib/libc++.1.dylib`.
- **`libvulkan_radeon.dylib` (MIT + BSD-3 bridge):**
  - Links ONLY: `/usr/lib/libSystem.B.dylib`, `IOKit`, `CoreFoundation`, `/usr/lib/libz.1.dylib`, `/usr/lib/libexpat.1.dylib`, `/usr/lib/libc++.1.dylib`.
- **`libRDNA4GL.dylib` (BSD-3-Clause):**
  - Links ONLY: `OpenGL`, `IOSurface`, `QuartzCore`, `CoreFoundation`, `Foundation`, `/usr/lib/libc++.1.dylib`, `/usr/lib/libSystem.B.dylib`, `/usr/lib/libobjc.A.dylib`.
- **Zero build-host Homebrew or `/usr/local` absolute `LC_LOAD_DYLIB` paths** exist in any distributed binary.

---

## 5. Code Signature & Firmware Integrity Verification

- **Bundle Signature Verification (`codesign --verify --deep --strict`):**
  - `dist/RDNA4intosh-v1.0-macOS26/kexts/RDNA4Core.kext` — **PASS** (`valid on disk; satisfies its Designated Requirement`)
  - `dist/RDNA4intosh-v1.0-macOS26/kexts/RDNA4FB.kext` — **PASS** (`valid on disk; satisfies its Designated Requirement`)
  - `dist/RDNA4intosh-v1.0-macOS26/kexts/RDNA4Accel.kext` — **PASS** (`valid on disk; satisfies its Designated Requirement`)
  - `dist/RDNA4intosh-v1.0-macOS26/bundles/RDNA4MTLDriver.bundle` — **PASS** (`valid on disk; satisfies its Designated Requirement`)
- **Upstream Firmware Verification (`rdna4ctl verify-fw firmware/navi44`):**
  - All **18/18** unmodified Navi 44/48 microcode blobs (`gc_12_0_0_{pfp,me,mec,rlc,imu,toc,mes,mes1,uni_mes}.bin`, `sdma_7_0_0.bin`, `psp_14_0_{2,3}_{sos,ta}.bin`, `smu_14_0_{2,3}.bin`, `dcn_4_0_1_dmcub.bin`, `vcn_5_0_0.bin`) plus `LICENSE.amdgpu` verified against SHA-256 digests and AMD `common_firmware_header` validation (**PASS**).
- **Non-Distributed Build Dependencies:**
  - `.toolchain/` (Python, Meson, Ninja, CMake, pkgconf, SPIRV-Headers/Tools, glslang, Vulkan-Headers) and `third_party/` (MacKernelSDK, Linux `amdgpu` reference tree, Mesa source tree, RedNavi reference) are build-time/reference-only directories and are **excluded** from `dist/RDNA4intosh-v1.0-macOS26/`.
