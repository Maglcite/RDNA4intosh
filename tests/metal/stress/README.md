# tests/metal/stress — LANE B1 sanitizer & stress harnesses

Memory-safety and race bug-hunt tooling for the RDNA4intosh userspace stack
(Metal plugin, mesa bridge, metallib C ABI). All artifacts build into the B1
scratch dir — nothing here touches `build/Release`.

## Programs

| File | Target | Sanitizers |
|------|--------|------------|
| `fuzz_metallib.c` | `metallib_parser.c` MTLB + raw-bitcode paths: directed edge cases (fn_count/entry_size/tag_len/header u64 extremes, truncation at every length, magic corruption) + deterministic mutation fuzzing with post-condition validation (NUL-terminated names, in-bounds bitcode slices) | ASan+UBSan (+leaks) |
| `stress_buffers.c` | `rdna4_vk_buffer_mark_dirty` / `rdna4_vk_note_did_modify_range` edge cases (zero length, `offset==size`, `offset+length` wrap, `UINT64_MAX` ranges) with `dirty_start<=dirty_end<=size` invariant checks; create/destroy churn across storage modes and the 256 KiB slab-recycler threshold; concurrent churn vs `rdna4_vk_submit_async`/`flush_pending`/`wait_ticket` | ASan+UBSan |
| `stress_concurrency.mm` | Metal-layer commit vs `waitUntilCompleted` (dedicated waiter threads), shared-CB concurrent waits, backend coalescing flush races (coalesceable + non-coalesceable batches), buffer destroy churn racing submits, device teardown churn with armed 150 µs coalesce timers (GCD timer/watcher UAF hunt), unretained-CB destroy-while-inflight | ASan+UBSan + TSan |
| `stress_inline_bytes.mm` | `appendInlineBytes` inline-cap (512) → overflow transition, offset continuity, NULL/0; `appendRenderPass` overflow past `kInlineRPCap`; `appendPacket` arena growth (100k); `setVertexBytes/setFragmentBytes` end-to-end; adversarial lengths (`SIZE_MAX`, `SIZE_MAX/2`, …) in **forked probe processes** so an abort cannot mask later findings | ASan+UBSan |
| `stress_bridge.c` | `userspace/mesa-bridge`: `ac_drm_bo_alloc/free` request validation + lifecycle matrix (slab threshold, heaps, alignments, GEM flags), `ac_drm_bo_cpu_map/unmap` refcount/caching, `rdna4_bridge_slab_try_acquire/release/flush` + `rdna4_bridge_mmap/munmap` churn, multithreaded | ASan+UBSan |

## Build & run

```sh
tests/metal/stress/build_san.sh [asan|tsan|all]
tests/metal/stress/run_san.sh   [quick|full]
```

Environment (set by `run_san.sh`, mirrors Makefile `SIM_ENV`):
`RDNA4_SIM=1`, `RDNA4_FW_DIR=$ROOT/firmware/navi44`,
`VK_ICD_FILENAMES=$ROOT/build/Release/rdna4_icd.json`,
`DYLD_LIBRARY_PATH=.toolchain/lib:build/Release:build/Release/zink/lib`,
`RDNA4_SIM_LIB=$ROOT/build/Release/librdna4_sim.dylib`.

The ASan harness run loads a **sanitized copy** of `RDNA4MTLDriver.bundle`
built in the scratch dir via `argv[1]` — the release bundle is never modified.

## Conventions

- Findings print as `FINDING: …` (semantic/invariant violations) or come from
  the sanitizers (`ERROR: AddressSanitizer…`, `runtime error: …`, TSan reports).
- Crash-prone adversarial probes run in forked children and report
  `PROBE-CRASH <name> …` when the child dies.
- Every program exits non-zero iff findings were recorded.

## Known analysis notes (code review, not reachable from these tests)

- `RDNA4MTLCommandBuffer.mm` `cb_grow_packets`: `newCap = _packetCap * 4u`
  wraps at `_packetCap == 2^30` and shrinks the arena — unreachable without
  first committing ~64 GiB of packet storage.
