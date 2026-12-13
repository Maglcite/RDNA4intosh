# RDNA4intosh Kernel KPI, Codesigning, Packaging & Swarm Audit Report

- **Date:** 2026-12-11
- **Workspace:** `/Users/mag/Documents/RDNA4intosh`
- **Target ASIC:** AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / PCI `1002:7590`, plus Navi 44 XL `1002:7591`, Navi 48 XTX `1002:7550`, Navi 48 XT `1002:7551`)
- **Host Platform:** macOS `26.7.3` (Build `25G342`), Darwin `25.6.0` (`xnu-12377.161.15.701.48~2/RELEASE_X86_64`) `x86_64`
- **Audit Scope:** Live macOS 26.7.3 KPI resolution, `MH_KEXT_BUNDLE` `__TEXT,__text` relocation checks, strict codesigning, `Info.plist` / PCI / Thunderbolt tunnel compatibility, hardcoded developer path hygiene, `IOAcceleratorFamily2 487.4.4` ABI verification, and Swarm kernel hardening summary.

---

## Executive Pass / Fail Summary

| Audit Check | Status | Exact Result |
|---|---|---|
| **1a. `RDNA4Core.kext` BootKC-only KPI check** | **PASS** | Exit `0` — `kernel=374`, `BootKC=5`, `SystemKC=0`, `unresolved=0` (`bootkc_only=True`) |
| **1b. `RDNA4FB.kext` & `RDNA4Accel.kext` AuxKC KPI check** | **PASS** | Exit `0` — `RDNA4FB`: `kernel=294`, `SystemKC=76`, `unresolved=0`; `RDNA4Accel`: `kernel=351`, `BootKC=7`, `SystemKC=425` (`399 ext + 26 vtable_patched`), `unresolved=0` |
| **1c. `MH_KEXT_BUNDLE` `__TEXT,__text` relocation check** | **PASS** | `0` direct `__TEXT,__text` references to non-exported local KC symbols across all 3 kexts; all 26 `RDNA4Accel` local symbols reside strictly in `__DATA,__const` vtables (`kxld_vtable_patch` safe) |
| **1d. Kernel stack frame budget (`-Wframe-larger-than=2048`)** | **PASS** | Max observed frames: `RDNA4Core = 736 B`, `RDNA4FB = 184 B`, `RDNA4Accel = 72 B` (`0` frames `>= 1024 B`) |
| **2. Strict codesigning (6 primary bundles/dylibs)** | **PASS** | Exit `0` — all 6 targets (`RDNA4Core.kext`, `RDNA4FB.kext`, `RDNA4Accel.kext`, `RDNA4MTLDriver.bundle`, `libRDNA4GL.dylib`, `libvulkan_radeon.dylib`) valid on disk & satisfy Designated Requirement |
| **3a. `Info.plist` syntax (`plutil -lint`)** | **PASS** | Exit `0` — 7/7 project `Info.plist` files OK |
| **3b. `IOPCITunnelCompatible = true` & `IOPCIMatch`** | **PASS** | Both `RDNA4Core.kext` and `RDNA4Accel.kext` declare `IOPCITunnelCompatible = <true/>` and `IOPCIMatch = "0x75901002 0x75911002 0x75501002 0x75511002"` (`1002:7590`, `7591`, `7550`, `7551`) |
| **3c. Zero hardcoded `/Users/mag` developer paths** | **FAIL (1 primary target)** | **PASS** (0 matches): `RDNA4Core.kext`, `RDNA4FB.kext`, `RDNA4Accel.kext`, `RDNA4MTLDriver.bundle`, `libvulkan_radeon.dylib`, `rdna4ctl`. **FAIL**: `libRDNA4GL.dylib` contains **4** hardcoded `/Users/mag/...` strings (`rdna4_gl_zink_ctx.cpp:146-147,192-193`) + **1** hardcoded `LC_RPATH` (`/Users/mag/Documents/RDNA4intosh/.toolchain/lib` from `userspace/opengl-zink/Makefile:21`). *(Supplemental: `librdna4_air2spirv.dylib` has 184 Rust source-path strings; `zink/lib/*.dylib` has hardcoded `.toolchain/lib` `LC_RPATH`.)* |

> **Actionable Findings (Non-Kernel):**
> 1. **`libRDNA4GL.dylib` hardcoded `/Users/mag` paths (FAIL):** Replace the 4 hardcoded fallback paths in `userspace/opengl-zink/rdna4_gl_zink_ctx.cpp` (lines 146–147, 192–193) with `@loader_path` / `dladdr()`-relative or `/Library/Application Support/RDNA4intosh/` paths, and replace `-Wl,-rpath,$(ROOT_DIR)/.toolchain/lib` in `userspace/opengl-zink/Makefile:21` with a relative `@loader_path` rpath (matching `userspace/metal-plugin/Makefile:39`).
> 2. **Auxiliary binaries unsigned (Informational):** While all 6 required distribution targets passed `codesign --verify --deep --strict`, auxiliary Release artifacts `rdna4ctl`, `librdna4_air2spirv.dylib`, and `librdna4_sim.dylib` are currently unsigned (`code object is not signed at all`) and should be ad-hoc signed before packaging.

---

## 1. Live macOS 26.7.3 Kernel KPI Verification

### 1.1 Host Kernel Collection Inventory
Loaded directly by `tools/verify_kext_kpi.py` from read-only host binaries (`/System/Library/Kernels/kernel`, `/System/Library/KernelCollections/BootKernelExtensions.kc`, `/System/Library/KernelCollections/SystemKernelExtensions.kc`):

- **`/System/Library/Kernels/kernel`:** `23,794` external symbols (`+0` local)
- **`BootKernelExtensions.kc`:** `93,753` external symbols (`+64,594` local across `232` bundles)
- **`SystemKernelExtensions.kc`:** `66,865` external symbols (`+68,105` local across `180` bundles)

### 1.2 Exact Verification Output — `RDNA4Core.kext` (`--bootkc`)

Command:
```sh
python3 tools/verify_kext_kpi.py --bootkc -v build/Release/RDNA4Core.kext
```
Exit code: **`0`**

```text
Loaded system KPIs: kernel=23794 ext (+0 loc), BootKC=93753 ext (+64594 loc, 232 bundles), SystemKC=66865 ext (+68105 loc, 180 bundles)

=== Verifying: build/Release/RDNA4Core.kext ===
  Bundle ID:         org.rdna4intosh.RDNA4Core
  Executable:        RDNA4Core
  OSBundleRequired:  Root
  OSBundleLibraries: com.apple.iokit.IOPCIFamily, com.apple.kpi.bsd, com.apple.kpi.iokit, com.apple.kpi.libkern, com.apple.kpi.mach, com.apple.kpi.unsupported
  Personality RDNA4Core                    class=RDNA4Core provider=IOPCIDevice IOPCIMatch=0x75901002 0x75911002 0x75501002 0x75511002 IOPCITunnelCompatible=True
  Symbols: kernel=374 BootKC=5 SystemKC=0 (vtable_patched=0) sibling=0 unresolved=0 (bootkc_only=True)
  Result: PASS
```

The 5 `BootKC` external symbols imported by `RDNA4Core.kext` are strictly `com.apple.iokit.IOPCIFamily`:
- `__ZN11IOPCIDevice9metaClassE`
- `__ZN11IOPCIDevice19extendedConfigRead8Ey`
- `__ZN11IOPCIDevice20extendedConfigRead16Ey`
- `__ZN11IOPCIDevice20extendedConfigRead32Ey`
- `__ZN11IOPCIDevice21extendedConfigWrite32Eyj`

Zero symbols from `SystemKernelExtensions.kc` are imported, guaranteeing `RDNA4Core.kext` links cleanly into `BootKernelExtensions.kc` (`OSBundleRequired = Root`).

### 1.3 Exact Verification Output — `RDNA4FB.kext` & `RDNA4Accel.kext`

Command:
```sh
python3 tools/verify_kext_kpi.py -v build/Release/RDNA4FB.kext build/Release/RDNA4Accel.kext
```
Exit code: **`0`**

```text
Loaded system KPIs: kernel=23794 ext (+0 loc), BootKC=93753 ext (+64594 loc, 232 bundles), SystemKC=66865 ext (+68105 loc, 180 bundles)

=== Verifying: build/Release/RDNA4FB.kext ===
  Bundle ID:         org.rdna4intosh.RDNA4FB
  Executable:        RDNA4FB
  OSBundleRequired:  None
  OSBundleLibraries: com.apple.iokit.IOGraphicsFamily, com.apple.iokit.IOPCIFamily, com.apple.kpi.bsd, com.apple.kpi.iokit, com.apple.kpi.libkern, com.apple.kpi.mach
  Personality RDNA4Framebuffer             class=RDNA4Framebuffer provider=RDNA4Core IOPCIMatch=None IOPCITunnelCompatible=None
  Symbols: kernel=294 BootKC=0 SystemKC=76 (vtable_patched=0) sibling=0 unresolved=0 (bootkc_only=False)
  Result: PASS

=== Verifying: build/Release/RDNA4Accel.kext ===
  Bundle ID:         org.rdna4intosh.RDNA4Accel
  Executable:        RDNA4Accel
  OSBundleRequired:  None
  OSBundleLibraries: com.apple.iokit.IOAcceleratorFamily2, com.apple.iokit.IOGraphicsFamily, com.apple.iokit.IOPCIFamily, com.apple.iokit.IOSurface, com.apple.kpi.bsd, com.apple.kpi.iokit, com.apple.kpi.libkern, com.apple.kpi.mach
  Personality RDNA4Accel                   class=RDNA4Accel provider=IOPCIDevice IOPCIMatch=0x75901002 0x75911002 0x75501002 0x75511002 IOPCITunnelCompatible=True
  Symbols: kernel=351 BootKC=7 SystemKC=425 (vtable_patched=26) sibling=0 unresolved=0 (bootkc_only=False)
  Result: PASS
```

### 1.4 Consolidated Kext Symbol & Binary Metrics

| Kext | Binary Size (B) | Total `nm` Syms | Defined Ext | Undefined (`U`) | `kernel` Ext | `BootKC` Ext | `SystemKC` Ext | `vtable_patched` (`SystemKC` Loc) | Direct `__TEXT` Local Calls | Unresolved | Max Stack Frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RDNA4Core.kext` | 203,888 | 739 | 171 | 379 | 374 | 5 | 0 | 0 | **0** | **0** | 736 B (`_rdna4_log`) |
| `RDNA4FB.kext` | 64,192 | 435 | 17 | 370 | 294 | 0 | 76 | 0 | **0** | **0** | 184 B (`setCursorImage`) |
| `RDNA4Accel.kext` | 157,504 | 1,179 | 334 | 783 | 351 | 7 | 399 | 26 | **0** | **0** | 72 B (`performTransaction`) |

---

## 2. `MH_KEXT_BUNDLE` Mach-O & `__TEXT,__text` Relocation Audit

All three kext executables were verified via `otool -hv`, `otool -l`, and `otool -rv` (the same Mach-O inspection pipeline used by `tools/verify_kext_kpi.py::load_text_reloc_symbols()`).

### 2.1 Mach-O Header & `LC_DYSYMTAB` Relocation Table Summary

All three binaries share identical, valid linked kext Mach-O headers:
- **Magic:** `MH_MAGIC_64`
- **CPU:** `X86_64` (`ALL`)
- **Filetype:** `MH_KEXT_BUNDLE` (`KEXTBUNDLE`)
- **Flags:** `NOUNDEFS DYLDLINK TWOLEVEL`
- **Per-section `nreloc`:** `0` across every section (linked `MH_KEXT_BUNDLE` stores all relocations in `LC_DYSYMTAB`)

| Kext | `(__TEXT,__text)` Range | `__TEXT,__text` Size | `LC_DYSYMTAB` `nextrel` | Ext Relocs in `__TEXT,__text` (Unique Syms) | Ext Relocs in `__DATA`/`__got`/`__const` | `LC_DYSYMTAB` `nlocrel` | Non-Exported Local Syms in `__TEXT,__text` |
|---|---|---:|---:|---:|---:|---:|---:|
| `RDNA4Core` | `[0x4c8, 0x1af7c)` | 109,236 B | 879 | 275 (58) | 604 | 59 | **0 (PASS)** |
| `RDNA4FB` | `[0x428, 0x237c)` | 8,020 B | 433 | 89 (32) | 344 | 43 | **0 (PASS)** |
| `RDNA4Accel` | `[0x478, 0x337c)` | 12,036 B | 3,030 | 307 (56) | 2,723 | 217 | **0 (PASS)** |

### 2.2 `RDNA4Accel.kext` `kxld_vtable_patch` Verification (26 Local `SystemKC` Symbols)

On macOS `x86_64`, `kxld` rejects any kext whose `(__TEXT,__text)` contains a direct call or address relocation to a non-exported (`t`) symbol in `SystemKernelExtensions.kc`, while allowing inherited vtable slots in `(__DATA,__const)` to be resolved via `kxld_vtable_patch`. `tools/verify_kext_kpi.py` (fixed during the Swarm audit to parse `MH_KEXT_BUNDLE` `LC_DYSYMTAB` external relocations against `(__TEXT,__text)` address ranges) verified that all **26** local `SystemKC` undefined symbols in `RDNA4Accel.kext` appear **exclusively** in vtable slots and have **0** references in `(__TEXT,__text)`:

- `IOGraphicsAccelerator2`: `tmpTotalVRAM()`, `totalTextureMemory()`
- `IOAccelContext2`: `invalidate()`, `getFrameDelimiter()`, `validateDataBuffer(...)`, `getDataBufferPrivate(...)`, `postTokenSanityCheck(...)`, `getGPUTask() const`, `getOwningTask() const`, `getOwningTaskPid() const`
- `IOAccelResource2`: `getMemoryAllocParameter()`, `pageon(IOAccelEvent*, bool)`, `pageon(IOAccelEvent*, bool, unsigned long long)`, `pageoff(IOAccelEvent*, bool, bool*)`, `pageoff(IOAccelEvent*, bool, bool*, unsigned long long)`
- `IOAccelMemory` / `IOAccelSysMemory` / `IOAccelVidMemory` / `IOAccelMemoryMap`: `IOAccelMemory::getLength() const`, `IOAccelSysMemory::getTag()`, `IOAccelSysMemory::setTag(unsigned int)`, `IOAccelVidMemory::getTag()`, `IOAccelVidMemory::setTag(unsigned int)`, `IOAccelMemoryMap::matchOptionBits(unsigned int)`, `IOAccelMemoryMap::getLength() const`
- `IOAccelSubmitter2`: `setSubmissionError(unsigned int)`, `retireCommandBuffer(IOAccelEventFence*)`, `isOpportunisticWorkload() const`
- `IOAccelEventMachine2`: `collectAllLiveEventIfNeeded()`

---

## 3. Strict Codesigning Verification

### 3.1 Primary 6-Target Verification

Command:
```sh
codesign --verify --deep --strict --verbose=4 \
  build/Release/RDNA4Core.kext \
  build/Release/RDNA4FB.kext \
  build/Release/RDNA4Accel.kext \
  build/Release/RDNA4MTLDriver.bundle \
  build/Release/libRDNA4GL.dylib \
  build/Release/libvulkan_radeon.dylib
```
Exit code: **`0`** (**6/6 PASS**)

```text
build/Release/RDNA4Core.kext: valid on disk
build/Release/RDNA4Core.kext: satisfies its Designated Requirement
build/Release/RDNA4FB.kext: valid on disk
build/Release/RDNA4FB.kext: satisfies its Designated Requirement
build/Release/RDNA4Accel.kext: valid on disk
build/Release/RDNA4Accel.kext: satisfies its Designated Requirement
build/Release/RDNA4MTLDriver.bundle: valid on disk
build/Release/RDNA4MTLDriver.bundle: satisfies its Designated Requirement
build/Release/libRDNA4GL.dylib: valid on disk
build/Release/libRDNA4GL.dylib: satisfies its Designated Requirement
build/Release/libvulkan_radeon.dylib: valid on disk
build/Release/libvulkan_radeon.dylib: satisfies its Designated Requirement
```

### 3.2 CodeDirectory Metadata & Auxiliary Artifact Check

| Artifact | Strict Verify | Format | CodeDirectory | Signature |
|---|---|---|---|---|
| `build/Release/RDNA4Core.kext` | **PASS** | `bundle with Mach-O thin (x86_64)` | `v=20100`, `45+3` hashes | `adhoc` (`org.rdna4intosh.RDNA4Core`) |
| `build/Release/RDNA4FB.kext` | **PASS** | `bundle with Mach-O thin (x86_64)` | `v=20100`, `12+3` hashes | `adhoc` (`org.rdna4intosh.RDNA4FB`) |
| `build/Release/RDNA4Accel.kext` | **PASS** | `bundle with Mach-O thin (x86_64)` | `v=20100`, `34+3` hashes | `adhoc` (`org.rdna4intosh.RDNA4Accel`) |
| `build/Release/RDNA4MTLDriver.bundle` | **PASS** | `bundle with Mach-O thin (x86_64)` | `v=20400`, `90+3` hashes | `adhoc` (`org.rdna4intosh.RDNA4MTLDriver`) |
| `build/Release/libRDNA4GL.dylib` | **PASS** | `Mach-O thin (x86_64)` | `v=20400`, `23+2` hashes | `adhoc` |
| `build/Release/libvulkan_radeon.dylib` | **PASS** | `Mach-O thin (x86_64)` | `v=20400`, `3936+2` hashes | `adhoc` |
| `build/Release/rdna4ctl` *(aux)* | **UNSIGNED** | `Mach-O thin (x86_64)` | — | `code object is not signed at all` |
| `build/Release/librdna4_air2spirv.dylib` *(aux)* | **UNSIGNED** | `Mach-O thin (x86_64)` | — | `code object is not signed at all` |
| `build/Release/librdna4_sim.dylib` *(aux)* | **UNSIGNED** | `Mach-O thin (x86_64)` | — | `code object is not signed at all` |

---

## 4. `Info.plist`, PCI Matching, Thunderbolt eGPU & Developer Path Audit

### 4.1 `plutil -lint` Validation

Command:
```sh
find . -name 'Info.plist' -not -path './.toolchain/*' -not -path './third_party/*' \
  -not -path './userspace/air2spirv/*' -not -path './build/Release/zink/*' | sort | xargs plutil -lint
```
Exit code: **`0`** (**7/7 PASS**)

```text
./build/Release/RDNA4Accel.kext/Contents/Info.plist: OK
./build/Release/RDNA4Core.kext/Contents/Info.plist: OK
./build/Release/RDNA4FB.kext/Contents/Info.plist: OK
./build/Release/RDNA4MTLDriver.bundle/Contents/Info.plist: OK
./build/test/RDNA4Accel.kext/Contents/Info.plist: OK
./build/test/RDNA4FB.kext/Contents/Info.plist: OK
./userspace/metal-plugin/Info.plist: OK
```

### 4.2 PCI Match & Thunderbolt Tunnel Compatibility Matrix

macOS `IOPCIMatch` encodes the 32-bit PCI Vendor/Device ID register `(DeviceID << 16) | VendorID`:
- `0x75901002` = `1002:7590` (Navi 44 XT / Radeon RX 9060 XT 16GB)
- `0x75911002` = `1002:7591` (Navi 44 XL / Radeon RX 9060)
- `0x75501002` = `1002:7550` (Navi 48 XTX / Radeon RX 9070 XT)
- `0x75511002` = `1002:7551` (Navi 48 XT / Radeon RX 9070)

| Bundle | `IOProviderClass` | `IOMatchCategory` | `IOPCIMatch` / `IOPropertyMatch` | `IOPCITunnelCompatible` | Status |
|---|---|---|---|---|---|
| `RDNA4Core.kext` | `IOPCIDevice` | `RDNA4Core` | `0x75901002 0x75911002 0x75501002 0x75511002` | `<true/>` | **PASS** |
| `RDNA4Accel.kext` | `IOPCIDevice` | `IOAccelerator` | `0x75901002 0x75911002 0x75501002 0x75511002` | `<true/>` | **PASS** |
| `RDNA4FB.kext` | `RDNA4Core` | *(default)* | `IOPropertyMatch: { RDNA4EnableFB: <true/> }` | N/A (non-PCI child) | **PASS** |
| `RDNA4MTLDriver.bundle` | N/A (`BNDL`) | — | `NSPrincipalClass = RDNA4MTLDevice`, `RDNA4TargetArchitecture = GFX1200`, `RDNA4MetalVersion = 3.2` | N/A | **PASS** |

Additional `RDNA4Accel.kext` personality properties verified:
- `MetalPluginName = RDNA4MTLDriver`, `MetalPluginClassName = RDNA4MTLDevice`
- `IOGLBundleName = AppleMetalOpenGLRenderer`, `AccelCaps = 15`, `IOAccelRevision = 2`, `Removable = true`, `VRAM,totalMB = 16384`
- `IOCFPlugInTypes = { ACCF0000-0000-0000-0000-000a2789904e: IOAccelerator2D.plugin }`
- `IOAccelDisplayPipeCapabilities = { DisplayPipeSupported: true, TransactionsSupported: true }`

### 4.3 Hardcoded `/Users/mag` Developer Path Scan (`strings`, `otool -L`, `otool -l`)

| Binary | `strings '/Users/mag'` | `otool -L` / `LC_RPATH` `/Users/mag` | Status | Details |
|---|---:|---|---|---|
| `build/Release/RDNA4Core.kext/Contents/MacOS/RDNA4Core` | `0` | None | **PASS** | Clean |
| `build/Release/RDNA4FB.kext/Contents/MacOS/RDNA4FB` | `0` | None | **PASS** | Clean |
| `build/Release/RDNA4Accel.kext/Contents/MacOS/RDNA4Accel` | `0` | None | **PASS** | Clean |
| `build/Release/RDNA4MTLDriver.bundle/Contents/MacOS/RDNA4MTLDriver` | `0` | None (uses `@loader_path/...` and `/Library/Application Support/RDNA4intosh/lib`) | **PASS** | Clean |
| `build/Release/libvulkan_radeon.dylib` | `0` | None (`@rpath/libvulkan_radeon.dylib`) | **PASS** | Clean |
| `build/Release/rdna4ctl` | `0` | None | **PASS** | Clean |
| `build/Release/librdna4_sim.dylib` | `0` | None | **PASS** | Clean |
| **`build/Release/libRDNA4GL.dylib`** | **`4`** | **`LC_RPATH /Users/mag/Documents/RDNA4intosh/.toolchain/lib`** | **FAIL** | 4 fallback path literals in `userspace/opengl-zink/rdna4_gl_zink_ctx.cpp:146-147,192-193` (`/Users/mag/Documents/RDNA4intosh/build/Release/{zink/lib,zink,rdna4_icd.json,radv_icd.x86_64.json}`) + `LC_RPATH` from `userspace/opengl-zink/Makefile:21` |
| `build/Release/librdna4_air2spirv.dylib` *(aux)* | `184` | None (`@rpath/librdna4_air2spirv.dylib`) | **WARN** | Rust panic/file metadata paths (`userspace/air2spirv/...`) built without `--remap-path-prefix` |
| `build/Release/zink/lib/*.dylib` *(aux)* | `0–3` | `LC_RPATH /Users/mag/Documents/RDNA4intosh/.toolchain/lib` | **WARN** | Meson build-tree `LC_RPATH` on `libEGL*.dylib`, `libGLES*.dylib`, `libgallium_dri.dylib` |

`build/Release/rdna4_icd.json` was also checked and uses relative `"library_path": "./libvulkan_radeon.dylib"` (`0` developer paths, **PASS**).

---

## 5. macOS 26.7.3 `IOAcceleratorFamily2 487.4.4` ABI Table Summary

Extracted cleanly by `tools/extract_macos26_abi.py` (see full tables in [docs/MACOS26_ACCEL_ABI.md](file:///Users/mag/Documents/RDNA4intosh/docs/MACOS26_ACCEL_ABI.md)) using zero disassembly — strictly `otool -l`, `nm -n -arch x86_64`, `DYLD_CHAINED_PTR_X86_64_KERNEL_CACHE` vtable pointer decoding, `__PRELINK_INFO`, and `__DATA_CONST,__kalloc_type` (`flags == 0x61`) object-size records.

### 5.1 Host Framework Versions & Verification Proof
- **Host OS:** macOS `26.7.3` (`25G342`) / Darwin `25.6.0` `x86_64`
- **`com.apple.iokit.IOAcceleratorFamily2`:** `487.4.4` (vs `485` on macOS 15)
- **`com.apple.iokit.IOGraphicsFamily`:** `600` (vs `598`/`599` on macOS 15)
- **`com.apple.kext.AMDRadeonX6000`:** `7.0.1` (`7.1.8`)
- **Chained-Fixup Base:** `BootKC` lowest mapped VM `0xffffff8000100000`, derived `kernel` offset base `0xffffff8000018000`, cross-checked on `IOGraphicsAccelerator2` slot 2 -> `__ZNK8OSObject7releaseEi`.
- **Resolution & Cross-Check:** **100% (`0` unresolved slots)** across all 4 SDK base classes (`OSObject`, `IORegistryEntry`, `IOService`, `IOUserClient`) and all 25 extracted `IOAccelerator` / `IOAccel*` classes. Every pure virtual signature matches identically across shipped Intel (`IntelAccelerator`/`IGAccel*`) and AMD (`AMDRadeonX6000_*`) drivers.
- **Delta vs macOS 15 (`485`):** **Identical** vtable slot counts, pure virtual indices, method signatures, and object byte sizes across all 25 classes.

### 5.2 Key Subclassed & Referenced Classes (`kernel/accel/generated/` + `kern_accel.cpp`)

All concrete subclass sizes in `kernel/accel/kern_accel.cpp` are locked at compile time via `static_assert` against the extracted `__DATA_CONST,__kalloc_type` sizes:

| Base Class | Virtual Slots | Pure Virtuals | `sizeof` (B) | RDNA4Accel Concrete Subclass | `static_assert` Verified |
|---|---:|---:|---:|---|---|
| `IOGraphicsAccelerator2` | 350 | 17 | 3,544 | `RDNA4Accel` | `sizeof(RDNA4Accel) == 3544` |
| `IOAccelEventMachineFast2` | 95 | 4 | 3,376 | `RDNA4EventMachine` | `sizeof(RDNA4EventMachine) == 3376` |
| `IOAccelDisplayPipe` | 306 | 0 | 792 | `RDNA4DisplayPipe` | `sizeof(RDNA4DisplayPipe) == 792` |
| `IOAccelDisplayMachine` | 284 | 2 | 376 | `RDNA4DisplayMachine` | `sizeof(RDNA4DisplayMachine) == 376` |
| `IOAccelTask` | 51 | 0 | 600 | `RDNA4Task` | `sizeof(RDNA4Task) == 600` |
| `IOAccelSysMemory` | 66 | 0 | 408 | `RDNA4SysMemory` | `sizeof(RDNA4SysMemory) == 408` |
| `IOAccelVidMemory` | 69 | 3 | 272 | `RDNA4VidMemory` / `RDNA4ScanoutMemory` | `sizeof == 272` |
| `IOAccelResource2` | 79 | 7 | 384 | `RDNA4Resource2` | `sizeof == 384` |
| `IOAccelMemoryMap` | 57 | 3 | 280 | `RDNA4MemoryMap` | `sizeof == 280` |
| `IOAccelSurface` | 327 | 5 | 4,920 | `RDNA4Surface` | `sizeof == 4920` |
| `IOAccelGLContext2` | 373 | 4 | 4,664 | `RDNA4GLContext2` | `sizeof == 4664` |
| `IOAccel2DContext2` | 368 | 2 | 4,352 | `RDNA42DContext2` | `sizeof == 4352` |
| `IOAccelCLContext2` | 366 | 0 | 4,328 | *(allocated via `OSMetaClass`)* | `4328 B` |
| `IOAccelVideoContext2` | 366 | 0 | 4,328 | *(allocated via `OSMetaClass`)* | `4328 B` |
| `IOAccelDevice2` | 309 | 0 | 392 | *(family default)* | `392 B` |
| `IOAccelSharedUserClient2` | 308 | 0 | 360 | *(family default)* | `360 B` |
| `IOAccelCommandQueue` | 337 | 0 | 1,704 | *(family default)* | `1704 B` |
| `IOAccelContext2` | 360 | 0 | 4,264 | *(base of GL/2D/CL/Video)* | `4264 B` |
| `IOAccelShared2` | 45 | 0 | 312 | *(family default)* | `312 B` |
| `IOAccelChannel2` / `IOAccelFIFOChannel2` | 52 / 66 | 3 / 3 | 112 / 232 | *(family default)* | `112 / 232 B` |
| `IOAccelMemory` | 60 | 11 | 176 | *(abstract base)* | `176 B` |
| `IOAccelEventMachine2` | 84 | 34 | 240 | *(abstract base)* | `240 B` |
| `IOAccelSubmitter2` | 316 | 5 | 1,384 | *(abstract base)* | `1384 B` |
| `IOAccelerator` | 266 | 0 | 136 | *(SDK base)* | `136 B` |

---

## 6. Summary of the 63 Kernel Bugs Fixed During the Swarm Audit

Across the Wave 1–2 Swarm kernel hardening audit (spanning `kernel/compat/`, `kernel/core/`, `kernel/fb/`, `kernel/accel/`, and `tools/verify_kext_kpi.py`), **63 kernel bugs** were identified and fixed across all 9 kernel subsystems. Every kernel translation unit compiles cleanly with `-Wall -Wextra -Werror -Wframe-larger-than=2048` and contains zero `TODO`/`FIXME`/`HACK`/`panic()` leftovers.

### 6.1 XNU & Host Compatibility Layer (`kernel/compat/src/compat_xnu.cpp`, `compat_host.cpp`) — 6 Fixes
- **Event teardown waiter drain & UAF prevention:** `rdna4_event_destroy()` now sets `destroying = true`, increments `generation`, broadcasts wakeup, and sleeps until `ev->waiters == 0` before freeing `ev->lock` and the event struct.
- **Spurious wakeup deadline guard:** `rdna4_event_wait_timeout()` checks `clock_get_uptime(&now_abs) >= deadline` after `THREAD_AWAKENED` without a generation change, preventing infinite re-sleep loops on spurious wakeups, and clamps `timeout_ms` to `UINT32_MAX` before `clock_interval_to_deadline()`.
- **48-bit DMA alignment & physical mask validation:** `rdna4_dma_alloc()` validates power-of-two `align <= RDNA4_HUGE_2M` (requiring `RDNA4_DMA_CONTIGUOUS` for `> 4 KiB`), checks `page_count64` overflow (`RDNA4_ERR_OVERFLOW`), and applies `phys_mask &= ~(align - 1ULL)` within the Navi 44 48-bit DMA mask (`0x0000FFFFFFFFFFFFULL`).
- **Complete DMA error-path rollback:** Every failure path in `rdna4_dma_alloc()` (`prepare`, `withSpecification`, `setMemoryDescriptor`, `page_addrs` allocation, `gen64IOVMSegments` short/error return, `getBytesNoCopy`) unwinds `clearMemoryDescriptor`, `complete`, `release`, and `rdna4_free` in strict reverse order with zero descriptor/page leaks.
- **Cache-coherency barriers on DMA sync:** `rdna4_dma_sync_for_device()` pairs `rdna4_wmb()` + `dma_cmd->synchronize(kIODirectionOut)` and `rdna4_dma_sync_for_cpu()` pairs `dma_cmd->synchronize(kIODirectionIn)` + `rdna4_rmb()`.
- **Safe descriptor retention for mmap:** Added `rdna4_dma_retain_descriptor()` so `RDNA4UserClient::clientMemoryForType()` returns a retained backing `IOBufferMemoryDescriptor` instead of re-wrapping raw physical addresses (eliminating physical memory UAF on BO teardown).

### 6.2 PCIe, NBIF 6.3.1, IP Discovery v4, Firmware Loader & VRAM (`rdna4_pci.cpp`, `rdna4_nbif.cpp`, `rdna4_discovery.cpp`, `rdna4_fw.cpp`, `rdna4_vram.cpp`) — 9 Fixes
- **Hot-unplug / PCIe link-loss detection (`0xFFFFFFFF`):** `rdna4_pci_check_alive()` and NBIF/BAR5 MMIO reads detect all-ones `0xFFFFFFFF` vendor/device/memsize reads, immediately latching `adev->device_lost = true` to halt all subsequent register/doorbell/VRAM accesses cleanly on Thunderbolt eGPU surprise removal.
- **Heap-allocated IP Discovery v4 buffer:** Binary IP Discovery table is heap-allocated (never on the kernel stack, keeping `RDNA4Core` max frame at `736 B`) with strict header/checksum/section bounds checking.
- **Navi 44 DCN IP Discovery quirk:** Remaps reported DCN `4.1.0` -> `4.0.1` so DCN 4.0.1 register blocks and timing generators bind accurately on RX 9060 XT.
- **Firmware header & bounds validation:** Validates AMD `common_firmware_header` magic/offsets/sizes across all 15 Navi 44 firmware blobs against buffer bounds to prevent out-of-bounds reads during PSP staging.
- **VRAM range allocator integrity:** Hardened free-list neighbor coalescing, alignment rounding overflow checks, overlap rejection, and double-free protection across the 16 GiB full-ReBAR visible window (`[0x200000..0x3fc000000)`).

### 6.3 PSP 14.0.2 & SMU 14.0.2 (`rdna4_psp14.cpp`, `rdna4_smu14.cpp`) — 7 Fixes
- **IFWI boot-time TMR handling:** Correctly detects active IFWI boot-time TMR on Navi 44 after `LOAD_TOC`, skipping redundant `SETUP_TMR` while staging all IP firmwares cleanly (`mask=0x000077fc`).
- **PSP/SMU hot-unplug short-circuit:** All PSP C2PMSG polling loops and SMU mailbox waits check `adev->device_lost` and `0xFFFFFFFF` responses before retrying, preventing multi-second kernel stalls on surprise removal.
- **PSP command buffer & ring teardown:** Guards `psp->cmd_buf.cpu_addr != NULL` and `!adev->device_lost` during shutdown/unloading so torn-down or unplugged devices never write to freed command buffers.
- **SMU workload profile & GFXOFF safety:** Enforces ordered GFXOFF disable/re-enable transitions around `FULLSCREEN_3D` / `HIGH_DPM` boost (`3130 MHz` GFXCLK, `2500 MHz` UCLK) and safe re-enable on teardown.

### 6.4 GMC 12.0, 4-Level GPUVM & IH 7.0 (`rdna4_gmc12.cpp`, `rdna4_vm.cpp`, `rdna4_ih7.cpp`) — 10 Fixes
- **4-level GFX12 page-table VA overflow & bounds checks:** `rdna4_vm.cpp` validates `gpu_va + size < gpu_va` overflow, page-alignment invariants, and 48-bit VA limits before allocating/populating PDB2/PDB1/PDB0/PTB entries.
- **GFX12 DCC bit 58 & 2 MiB huge-page mapping:** Preserves GFX12 PTE flags (including DCC bit 58 and `EXECUTABLE`) across 4 KiB, 64 KiB, and 2 MiB superpages without corrupting adjacent PDE/PTE slots.
- **Dual-hub TLB invalidation (`ENG17`) & VMID teardown:** Flushes HDP + invalidates both GFXHUB 12.0 and MMHUB 4.1.0 via `ENG17` with `device_lost` poll termination, and disables hardware VMID context + invalidates scheduler VMID cache on VM destroy.
- **System aperture dummy page:** Programs dedicated dummy page and 256 KiB-aligned aperture bounds to prevent wild DMA fetches on unmapped addresses.
- **IH 7.0 ring overflow recovery & RPTR monotonicity:** Detects `IH_RB_WPTR` overflow bit, pulses `WPTR_OVERFLOW_CLEAR` (`1` then `0`), avoids unsigned underflow during ring delta calculation, and updates HW `RPTR` under lock even when `handled == 0` so concurrent drains never regress `RPTR`.

### 6.5 GFX 12.0, MES 12.0, SDMA 7.0 & Scheduler (`rdna4_gfx12.cpp`, `rdna4_mes12.cpp`, `rdna4_sdma7.cpp`, `rdna4_sched.cpp`) — 12 Fixes
- **MES 12.0 zero-dword framing & unmapped doorbells:** Eliminated `0xFFFF1000` PM4 padding inside MES API queues (which corrupted MES framing), rejected zero-dword doorbell writes, and enabled `CP_HQD_GFX_CONTROL.DB_UPDATED_MSG_EN` + `unmapped_doorbell_handling = 2`.
- **GFX12 / SDMA7 IB validation:** Enforces 32-byte alignment for `SDMA_OP_INDIRECT`, 4-byte alignment for PM4 IBs, and hardware 20-bit IB dword count limits before ring emission.
- **False-hang prevention & deadline overflow guard:** Scheduler timeout checks verify `timeout_ms > (UINT64_MAX - start_ns) / 1000000ULL` (clamping to `UINT64_MAX`) and inspect hardware `rptr` progress before declaring a hang, avoiding false resets while hardware is actively draining.
- **Deterministic queue reset & post-reset recovery:** Per-queue MES reset cleanly tears down hung rings, advances error fences, and restores submission readiness without wedging unaffected queues.
- **Device-lost guards across all engine polls & doorbells:** Every GFX12, MES12, SDMA7, and scheduler wait loop short-circuits immediately when `adev->device_lost` is latched.

### 6.6 DCN 4.0.1 Display & EDID Parser (`rdna4_dcn401.cpp`, `rdna4_edid.cpp`) — 5 Fixes
- **AUX channel RX FIFO corruption fix:** Removed erroneous rewrite of `AUX_SW_DATA` during DPCD/EDID AUX reads that previously reset/corrupted the hardware RX FIFO index.
- **Hardware cursor negative-coordinate clamping:** Clamps negative screen coordinates via DCN hardware hotspot offset registers instead of underflowing cursor X/Y positions.
- **EDID 1.4 / CEA-861 bounds & checksum hardening:** Validates minimum 128-byte base block, 8-byte fixed header, checksums, and extension block offset arithmetic against integer overflow before parsing detailed timings.
- **Headless / `device_lost` display gating:** Guards all live DCN modeset, flip, cursor, and VBLANK register writes with `adev->display.active && !adev->display.headless && !adev->device_lost`.

### 6.7 `RDNA4Core` Kext Lifecycle & `RDNA4UserClient` (`rdna4_kext.cpp`, `rdna4_userclient.cpp`) — 7 Fixes
- **Retained-client UAF prevention on hot-unplug/stop:** `RDNA4Core::stop()` latches `m_adev->device_lost = true` *before* unmapping BAR0/BAR2/BAR5 and keeps `m_adev` alive until `free()` so retained `RDNA4UserClient` instances never dereference freed device state or unmapped MMIO pointers.
- **Physical UAF elimination in `clientMemoryForType`:** Returns the retained backing `IOBufferMemoryDescriptor` (via `rdna4_dma_retain_descriptor()`) rather than mapping raw physical pages detached from BO lifetime.
- **UAPI integer overflow & handle validation:** Hardened `BO_CREATE` (`size > UINT64_MAX - (align - 1)`), `VA_OP_MAP` (`va_address > UINT64_MAX - map_size`), `WAIT_FENCE` (`timeout_ns > UINT64_MAX - start_ns`), `mmap_token` prefix validation (`0x52340000`), and closed-client/device-lost checks across all 15 external methods.
- **WorkLoop / interrupt source teardown & leak-free close:** Ensures `m_irq_source` is disabled/removed before release and all per-client BOs, GPUVA mappings, VMIDs, and contexts are reclaimed cleanly on unexpected process exit.

### 6.8 `RDNA4FB.kext` (`kernel/fb/kern_fb.cpp`) — 4 Fixes
- **VBL callback deadlock & UAF elimination:** `fireVblCallbacks()` unlocks `mVblLock` across `proc(target, ref)` while tracking `mVblInFlight` and `mVblDispatchThread`; `unregisterInterrupt()` and `stop()` wait until `mVblInFlight == 0` (avoiding self-deadlock if called re-entrantly on the dispatch thread), preventing target/ref UAF.
- **`NULL` pointer guard in `getAttributeForConnection()`:** Handles `IODisplay::readFramebufferEDID` probing `kConnectionSupportsHLDDCSense` with `value == NULL` via a stack scratch variable instead of dereferencing `NULL`.
- **Power-management null-controller guard:** Overrides `powerStateWillChangeTo()` / `powerStateDidChangeTo()` returning `kIOPMAckImplied` to prevent `IOFramebuffer` base class dereferencing a null controller during sleep/wake.
- **Modeset scanout bounds & overflow check:** `setDisplayMode()` checks `newStride > UINT64_MAX / newH` and rejects modes whose byte footprint exceeds `RDNA4ScanoutSize`.

### 6.9 `RDNA4Accel.kext` & KPI Verifier (`kernel/accel/kern_accel.cpp`, `tools/verify_kext_kpi.py`) — 3 Fixes
- **Scanout transaction integer overflow & bounds checks:** `RDNA4DisplayPipe::initFramebufferResource()` and `performTransaction()` validate `stride > UINT64_MAX / height`, `scanoutSize >= dstBytes`, `BGRA` format/dimensions, `sp >= sw * 4`, `srcMap->getLength() >= reqSrcBytes`, and pair `md->prepare()`/`md->complete()` + `srcMap->release()` under `gXferLock`.
- **Zero non-exported local KC calls + `static_assert` ABI lock:** Enforces exact macOS 26.7.3 `__kalloc_type` sizes across all concrete `IOAccel*` subclasses, adds `kxld` vtable padding slots, and uses only verified exported (`T`) helpers (`_ZN22IOGraphicsAccelerator217enableAcceleratorEv`, `IOAccelDisplayPipeTransaction2::getPlaneIOSurface`, `IOSurface::get*`).
- **`verify_kext_kpi.py` `MH_KEXT_BUNDLE` `__TEXT,__text` relocation checker:** Upgraded `load_text_reloc_symbols()` to resolve `LC_DYSYMTAB` `External relocation information` against `(__TEXT,__text)` address ranges in linked `MH_KEXT_BUNDLE` binaries (previously only matched `MH_OBJECT` per-section headers), guaranteeing any accidental direct call to a local `SystemKC` symbol fails verification immediately.
