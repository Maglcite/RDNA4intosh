---
name: rdna4-build-verify-dist
description: >-
  Runbook for building RDNA4intosh components sequentially, running the full
  headless verification/sanitizer/profiling battery (including RDNA4_SIM=1 and
  TB3 256 MiB BAR0 emulation), syncing and codesigning dist/RDNA4intosh-v1.0-macOS26
  with SHA256SUMS, and diagnosing live RX 9060 XT state. Use when building,
  verifying, benchmarking, debugging, or packaging RDNA4intosh.
---

# RDNA4intosh Build, Verification & Packaging Runbook

## 1. Pre-Edit Safety Backup (No Git Repo)
Before multi-file edits, snapshot touched areas:
```bash
tar -czf /Users/mag/Documents/RDNA4intosh/backups/rdna4-src-$(date +%Y%m%d-%H%M).tar.gz \
  -C /Users/mag/Documents/RDNA4intosh \
  kernel userspace scripts tests
```

## 2. Sequential `-j4` Build Order (One Build at a Time)
Run only the targets affected (or all 7 for a full release):
```bash
cd /Users/mag/Documents/RDNA4intosh
make -j4 kexts          # RDNA4Core.kext, RDNA4FB.kext, RDNA4Accel.kext
make -j4 sim-lib        # build/Release/librdna4_sim.dylib
make -j4 radv           # syncs userspace/mesa-bridge + kernel/include/rdna4_uapi.h -> libvulkan_radeon.dylib
ninja -C build/mesa-zink -j4 && \
  cp build/mesa-zink/src/gallium/targets/dri/libgallium_dri.dylib build/Release/zink/lib/libgallium_dri.dylib && \
  codesign -f -s "-" --timestamp=none build/Release/zink/lib/libgallium_dri.dylib
make -j4 opengl-zink    # build/Release/libRDNA4GL.dylib
make -j4 air2spirv      # build/Release/librdna4_air2spirv.dylib (--release)
make -j4 metal-plugin   # build/Release/RDNA4MTLDriver.bundle
```

## 3. Full Headless Verification Battery (Rule #189 Safe)
```bash
cd /Users/mag/Documents/RDNA4intosh
make -j4 verify-kpi     # Must report 0 unresolved symbols across Core/FB/Accel
make -j4 test-sim       # Host E2E Navi 44 simulator suite (15/15)
make -j4 test-vulkan    # RADV+ACO vk_info, vk_compute_stress, vk_raster_msaa8x (3/3)
make -j4 test-opengl    # Zink + CGL interpose + CFRunLoop present suite (25/25 + 14/14)
make -j4 test-metal     # Metal plugin + loader-fallback + perf suite (59/59)
make -j4 test-air       # AIR->SPIR-V + spirv-val + MT worker suite (10/10)
```
For Rust unit/integration verification (note `OnceLock` caches are disabled in debug/test):
```bash
cargo test --manifest-path userspace/air2spirv/metal2vulkan/Cargo.toml --test leaf_memcpy_interior_field -j 2
cargo test --manifest-path userspace/air2spirv/rdna4_capi/Cargo.toml -j 2
```

## 4. Profiling, Telemetry & Live Diagnostics Cheatsheet
- **Loaded vs. built kext check:**
  ```bash
  kextstat -b org.rdna4intosh.RDNA4Core
  dwarfdump --uuid /Library/Extensions/RDNA4Core.kext/Contents/MacOS/RDNA4Core \
                   /Users/mag/Documents/RDNA4intosh/build/Release/RDNA4Core.kext/Contents/MacOS/RDNA4Core
  ```
- **Live GPU telemetry (only when eGPU is connected; check `rdna4ctl` subcommands are `stats` / `clocks` / `set-perf`):**
  ```bash
  build/Release/rdna4ctl stats
  build/Release/rdna4ctl clocks
  ```
- **Headless profiling env flags:**
  - `RDNA4_SUBMIT_PROF=1` — bridge `BO_CREATE`/`VA_OP`/`CS_SUBMIT`/`SYNCOBJ_WAIT` fast-hit & latency stats.
  - `RDNA4_PERF_STATS=1` — Metal `DrawStageSigCache`, descriptor allocs, `record_vk_batch` packet breakdown, CB coalescing histogram.
  - `RDNA4_GL_PRESENT_STATS=1` — OpenGL present FPS, `readbacks`, `copies`, `busy_skip`, `fence_to`, `max_inflight`.
  - `RADV_DEBUG=psocachestats` — verify Cold / Warm #1 / Warm #2 `gfx` & `gfx_lib` PSO cache hit rates (`benchmarks/rx6600_gl_stutter_probe`).
  - `RDNA4_SIM=1` — run full Zink/RADV/Metal/GMC12/PM4/SDMA7 simulator even when the eGPU is unplugged.
- **Heaven log location:** `/Users/mag/Library/Application Support/Heaven/log.html` (Unigine catches `SIGSEGV` internally, so check this log when no `.ips` crash report is written).

## 5. Sync & Verify `dist/RDNA4intosh-v1.0-macOS26/`
Remove old bundle/kext directories before `ditto` so stale files never linger, ensure `0755` + ad-hoc codesign on every dylib/bundle/kext, verify strict signatures and `otool -L` / `LC_RPATH`, then regenerate and check `SHA256SUMS`:
```bash
cd /Users/mag/Documents/RDNA4intosh
DIST="dist/RDNA4intosh-v1.0-macOS26"

rm -rf "$DIST/kexts/RDNA4Core.kext" "$DIST/kexts/RDNA4FB.kext" "$DIST/kexts/RDNA4Accel.kext" \
       "$DIST/bundles/RDNA4MTLDriver.bundle"

ditto build/Release/RDNA4Core.kext           "$DIST/kexts/RDNA4Core.kext"
ditto build/Release/RDNA4FB.kext             "$DIST/kexts/RDNA4FB.kext"
ditto build/Release/RDNA4Accel.kext          "$DIST/kexts/RDNA4Accel.kext"
ditto build/Release/RDNA4MTLDriver.bundle    "$DIST/bundles/RDNA4MTLDriver.bundle"
ditto build/Release/libvulkan_radeon.dylib   "$DIST/lib/libvulkan_radeon.dylib"
ditto build/Release/zink/lib/libgallium_dri.dylib "$DIST/lib/zink/lib/libgallium_dri.dylib"
ditto build/Release/libRDNA4GL.dylib         "$DIST/lib/libRDNA4GL.dylib"
ditto build/Release/librdna4_air2spirv.dylib "$DIST/lib/librdna4_air2spirv.dylib"
chmod 0755 "$DIST/lib/librdna4_air2spirv.dylib"
codesign -f -s "-" --timestamp=none "$DIST/lib/librdna4_air2spirv.dylib"

for f in \
  "$DIST/kexts/RDNA4Core.kext" "$DIST/kexts/RDNA4FB.kext" "$DIST/kexts/RDNA4Accel.kext" \
  "$DIST/bundles/RDNA4MTLDriver.bundle" "$DIST/lib/libvulkan_radeon.dylib" \
  "$DIST/lib/zink/lib/libgallium_dri.dylib" "$DIST/lib/libRDNA4GL.dylib" \
  "$DIST/lib/librdna4_air2spirv.dylib"; do
  codesign --verify --deep --strict "$f"
done

(cd "$DIST" && \
  find . -type f ! -name 'SHA256SUMS' ! -name '.DS_Store' | sed 's|^\./||' | LC_ALL=C sort | \
  xargs shasum -a 256 > SHA256SUMS && \
  shasum -a 256 -c SHA256SUMS | tail -5 && \
  echo "VERIFIED=$(shasum -a 256 -c SHA256SUMS | grep -c ': OK$')")
```

## 6. User Install & Test Handoff
Never run `sudo` or reboot yourself. Hand the user:
```bash
sudo /Users/mag/Documents/RDNA4intosh/dist/RDNA4intosh-v1.0-macOS26/scripts/install.sh
# reboot if RDNA4Core.kext / RDNA4FB.kext / RDNA4Accel.kext changed
/Users/mag/Documents/RDNA4intosh/scripts/rdna4-run-gl.sh --heaven-extreme
```
