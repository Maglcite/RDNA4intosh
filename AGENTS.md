---
description: Hard safety guardrails, build discipline, and cross-stack driver invariants for RDNA4intosh (AMD RX 9060 XT / Navi 44 on macOS 26.7.3).
---

# RDNA4intosh Workspace Rules

## 1. System & WindowServer Safety (Strict)
- **Headless / offscreen only (Rule #189):** NEVER launch GUI apps (`Heaven.app`, `NSWindow`, `NSOpenGLView`, or windowed `CALayer`s) from the agent — doing so can crash WindowServer or freeze desktop apps. Use offscreen FBOs, unattached offscreen `CALayer`/`CAMetalLayer`, and `RDNA4_SIM=1`.
- **Never escalate or reboot:** NEVER run `sudo`, install kexts, mutate `/Library/Extensions`, `/Library/GPUBundles`, `/System/Library/CoreServices/CoreTypes.bundle`, or reboot. Always sync built artifacts to `dist/RDNA4intosh-v1.0-macOS26/` and give the user the exact install + reboot commands.
- **No git repository:** This workspace is NOT under git. Before multi-file refactors or risky edits, create a timestamped backup tarball in `backups/` (`tar -czf backups/rdna4-src-YYYYMMDD-<tag>.tar.gz ...`) and never run destructive cleanup commands.

## 2. Build, Benchmark & Test Discipline
- **Sequential `-j4` builds only:** Cap builds at `-j4` and run **one build at a time** (never run concurrent `make`/`ninja`/`cargo` builds). Check `uptime` before quiet-load A/B benchmarks.
- **Never weaken tests or budgets:** Do not relax test assertions or performance thresholds to make failures pass; fix the root cause in the driver or simulator.
- **Shell quoting:** Run multi-flag compiler/sanitizer commands inside `bash -euo pipefail -c '...'` to avoid zsh word-splitting errors.
- **Loaded vs. built reload boundary:** `scripts/rdna4-run-gl.sh` loads `build/Release/libRDNA4GL.dylib`, `libvulkan_radeon.dylib`, and `libgallium_dri.dylib` immediately without reboot, whereas `RDNA4Core.kext` changes require `sudo install.sh` + reboot (and system Metal apps load `/Library/GPUBundles/RDNA4MTLDriver.bundle`). Before diagnosing live kext behavior, compare `kextstat -b org.rdna4intosh.RDNA4Core` against `dwarfdump --uuid build/Release/RDNA4Core.kext/Contents/MacOS/RDNA4Core`.

## 3. Critical Cross-Stack Invariants (Do Not Regress)
- **BootKC & UAPI ABI stability:** Every kext change must pass `make verify-kpi` with **0 unresolved symbols** (`RDNA4Core` must remain `bootkc_only=True`). Never change `sizeof(struct rdna4_uapi_*)` — extend via capability bits (`marketing_flags`), input flags, and fixed-size unions so newer userspace remains compatible with pre-reboot kexts.
- **ObjC++ block captures (`userspace/opengl-zink/`, `userspace/metal-plugin/`):** NEVER capture a C++ reference parameter (e.g., `const std::shared_ptr<T> &`) inside an ObjC block (`dispatch_async(dispatch_get_main_queue(), ^{ ... })`) — Clang captures a raw dangling pointer without a C++ copy/destroy helper (`SIGSEGV` on `CFRunLoop` drain). Always pass/copy `std::shared_ptr<T>` **by value** and verify with `CFRunLoopRunInMode`.
- **GFX12 Hardware DCC & TB3 VRAM (`kernel/core/`):**
  - Under TB3's 256 MiB BAR0, ~98.5% of device-local texture VRAM is `NO_CPU_ACCESS | RDNA4_BO_GFX12_DCC` (`PTE.D=1`). Always enforce 64 KiB alignment/rounding, clear every new/reused DCC VRAM BO outside `c->lock` via SDMA7 `RDNA4_SDMA_FILL_COMPRESS`, and strip `RDNA4_BO_GFX12_DCC` on GTT fallback.
  - Never perform per-page BAR0 WC VRAM reads in `rdna4_vm.cpp` (each TB3 BAR0 read costs ~3.9 µs); keep host-RAM shadow bitmasks (`frag64k_mask`, `entry_mask[8]`) strictly synchronized with hardware PTEs across all map/unmap/split/pool-reuse paths.
- **Shared timeline syncobjs & safe BO recycling (`kernel/core/rdna4_userclient.cpp`, `userspace/mesa-bridge/ac_apple_iokit.c`, `radv_amdgpu_bo.c`):**
  - Zink (`screen->sem`) and Metal (`timeline_sem`) multiplex all in-flight frames onto a single timeline syncobj. Never shrink `RDNA4_SYNCOBJ_MAX_PENDING` below ring capacity (`>= 128`), never use rolling tail-bucket coalescing, and preserve `RDNA4_SYNCOBJ_FLAG_WAIT_AVAILABLE` semantics.
  - Never recycle freed BOs into `radv_amdgpu_bo_cache` or the GTT slab before confirming prior GPU ring seqnos retired, and never coerce binary syncobj `point == 0` to `1` before `sync_track_invalidate_pending()`.
- **OpenGL presentation (`userspace/opengl-zink/rdna4_gl_present.mm`):** Keep bounded GPU-to-CPU frame pacing (`RDNA4_GL_MAX_INFLIGHT=2`, Step 0 pre-wait before Step 2 PBO poll), `kNumSurfaces > kNumPbos` (`5 > 4`), `IOSurfaceIsInUse()` + same-pointer `layer.contents` guard, and explicit `[CATransaction flush]` after `[CATransaction commit]`.
- **Mesa Zink / RADV / Metal / `air2spirv` invariants:**
  - Keep `OpName` gated on debug flags (`nir_to_spirv.c`) so cold and warm NIR hash identically in RADV's `source_blake3` PSO cache; skip empty `<= 36`-byte `VkPipelineCache` writes (`zink_screen.c`); check `!prog->base.uses_shobj` for background GPL precompile (`zink_program.c`).
  - Keep RADV descriptor pools on `device->ws->cs_domain(device->ws)` (cached GTT on TB3, never hardcoded BAR0 VRAM) and `radv_gfx12_hiz_wa=full` on Heaven/Valley.
  - In `rdna4_vk_backend.cpp`, clamp dynamic SSBO `VK_WHOLE_SIZE` ranges to `buf_size - offset`, defer `coalesce_count.store(0, release)` until after `submit_batch_locked`, and never re-add per-draw `vkCmdPipelineBarrier` on fixed-function alpha blending.
  - In `userspace/air2spirv/`, gate `OnceLock` env/filesystem caches on `#[cfg(all(not(test), not(debug_assertions)))]` so `cargo test` env-mutating integration tests remain unaffected.
