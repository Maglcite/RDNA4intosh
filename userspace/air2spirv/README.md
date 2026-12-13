# RDNA4intosh AIR-to-SPIR-V Standalone Translator (`librdna4_air2spirv.dylib`)

## Architecture

`librdna4_air2spirv.dylib` is a completely standalone shared library loaded at runtime via `dlopen` by the BSD-3 `RDNA4MTLDriver.bundle` through the locked C ABI in [`include/rdna4_air.h`](include/rdna4_air.h).

It combines:
1. **`metal2vulkan/`** (LGPL-3.0-or-later, fork of `steelbrain/metal2vulkan` from `nullmoth/nvidia-macos-driver/translator/translator`) — native Rust AIR/LLVM-IR to Vulkan 1.2 SPIR-V compiler and reflection engine (supporting compute, vertex, fragment, post-tessellation evaluation, MRT, textures, samplers, `[[stage_in]]`, atomics, and relooper CFG reconstruction).
2. **`rdna4_capi/`** (LGPL-3.0-or-later) — thin Rust `cdylib` implementing `rdna4_air_abi_version`, `rdna4_air_translate`, and `rdna4_air_free`:
   - Parses Apple `.metallib` (`MTLB`) containers, universal FAT Mach-O wrappers (`0xCAFEBABE`/`0xCBFEBABE`), raw LLVM bitcode (`BC\xC0\xDE` / `\xDE\xC0\x17\x0B`), and raw LLVM IR text.
   - Disassembles AIR bitcode **in-process** via `dlopen("libLLVM.19.1.dylib")` (`LLVMParseBitcodeInContext2` + `LLVMPrintModuleToString`) — zero subprocess spawning, zero temp files, thread-safe per-call `LLVMContext`.
   - Runs translation on a 64 MiB worker stack inside `std::panic::catch_unwind` so Rust panics never unwind across the C ABI.
   - Populates `struct rdna4_air_result` including `[[stage_in]]` scalar type reflection (`FLOAT`/`UINT`/`SINT`/`HALF`), Vulkan descriptor bindings, tessellation/int64/atomics flags, and `RDNA4_AIR_FLAG_GLCORE_IR` (`AppleMetalOpenGLRenderer`) reflection naming (`vs_`/`fs_` `tex_N`, `smp_N`, `uniform_buffer`, `ubo_k` for buffer `18+k`).
3. **`llvm19/lib/libLLVM.19.1.dylib`** (Apache-2.0 WITH LLVM-exception, official LLVM 19.1.7 macOS x86_64 build from conda-forge `libllvm19` + BSD-3 `libzstd.1.dylib`).

## Licensing

- `userspace/air2spirv/include/rdna4_air.h`: BSD-3-Clause (C ABI header only).
- `userspace/air2spirv/metal2vulkan/` and `userspace/air2spirv/rdna4_capi/`: **LGPL-3.0-or-later** (see [`LICENSE`](LICENSE), [`COPYING`](COPYING), and [`FORK.md`](FORK.md)).
- `librdna4_air2spirv.dylib` is dynamically loaded (`dlopen`) as a user-replaceable library per LGPL-3.0 Section 4, preserving BSD-3-Clause licensing for the rest of RDNA4intosh.

## Building

```sh
cd userspace/air2spirv/rdna4_capi
cargo build --release
cp target/release/librdna4_air2spirv.dylib ../../../build/Release/librdna4_air2spirv.dylib
```
