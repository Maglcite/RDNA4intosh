#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# run_san.sh — LANE B1 sanitizer/stress run driver.
# Runs every sanitizer binary with the SIM environment and collects reports.
#
# Usage: tests/metal/stress/run_san.sh [quick|full]   (default: full)

set -uo pipefail

ROOT="${RDNA4_ROOT:-/Users/mag/Documents/RDNA4intosh}"
SCRATCH="${RDNA4_B1_SCRATCH:-/Users/mag/.gemini/antigravity/brain/87721966-0041-45f1-9671-7dc0c96145c9/scratch/b1}"
OUT="$SCRATCH/build"
LOG="$SCRATCH/logs"
mkdir -p "$LOG"

MODE="${1:-full}"

# --- SIM environment (mirrors Makefile SIM_ENV) ---
export RDNA4_SIM=1
export RDNA4_FW_DIR="$ROOT/firmware/navi44"
export VK_ICD_FILENAMES="$ROOT/build/Release/rdna4_icd.json"
export DYLD_LIBRARY_PATH="$ROOT/.toolchain/lib:$ROOT/build/Release:$ROOT/build/Release/zink/lib"
export RDNA4_SIM_LIB="$ROOT/build/Release/librdna4_sim.dylib"

# ASan/UBSan options: no leak noise for ObjC/dispatch hosts; trap on error.
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=0:abort_on_error=0:print_summary=1:detect_stack_use_after_return=1"
export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
export TSAN_OPTIONS="halt_on_error=0:second_deadlock_stack=1"

SUMMARY="$LOG/summary.txt"
: > "$SUMMARY"

run() { # $1 = label, rest = command
    local label="$1"; shift
    local log="$LOG/$label.log"
    echo "== RUN $label =="
    "$@" > "$log" 2>&1
    local rc=$?
    local hits
    hits=$(grep -cE "ERROR: (AddressSanitizer|LeakSanitizer|ThreadSanitizer)|runtime error:|FINDING:" "$log" 2>/dev/null || true)
    echo "$label rc=$rc sanitizer_or_finding_lines=$hits" | tee -a "$SUMMARY"
    if [ "$hits" != "0" ]; then
        grep -E "ERROR: (AddressSanitizer|LeakSanitizer|ThreadSanitizer)|runtime error:|FINDING:" "$log" | head -20 | tee -a "$SUMMARY"
    fi
    return $rc
}

# 1. metallib fuzzer (deterministic seeds) — leak-check on (pure C)
export ASAN_OPTIONS="detect_leaks=1:halt_on_error=0:abort_on_error=0:print_summary=1"
if [ "$MODE" = "full" ]; then
    run fuzz_metallib "$OUT/fuzz_metallib_asan" 200000 777001
    run fuzz_metallib_seed2 "$OUT/fuzz_metallib_asan" 100000 424242
else
    run fuzz_metallib "$OUT/fuzz_metallib_asan" 20000 777001
fi
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=0:abort_on_error=0:print_summary=1:detect_stack_use_after_return=1"

# 2. metal harness vs sanitized bundle (NSBundle path), 5 iterations
HARNESS_ITERS=5
[ "$MODE" = "quick" ] && HARNESS_ITERS=2
for i in $(seq 1 "$HARNESS_ITERS"); do
    run "test_mtl_plugin_asan#$i" "$OUT/test_mtl_plugin_asan" "$OUT/RDNA4MTLDriver.bundle"
done

# 3. stress programs
run stress_buffers_asan "$OUT/stress_buffers_asan"
run stress_inline_bytes_asan "$OUT/stress_inline_bytes_asan"
CC_ITERS=3
[ "$MODE" = "quick" ] && CC_ITERS=1
for i in $(seq 1 "$CC_ITERS"); do
    run "stress_concurrency_asan#$i" "$OUT/stress_concurrency_asan"
done
run stress_bridge_asan "$OUT/stress_bridge_asan" 300

# 4. TSan pass (reduced scale)
if [ -x "$OUT/stress_concurrency_tsan" ]; then
    for i in $(seq 1 3); do
        run "stress_concurrency_tsan#$i" "$OUT/stress_concurrency_tsan" 1
    done
fi

echo
echo "==================== SUMMARY ===================="
cat "$SUMMARY"
echo "Logs: $LOG"
