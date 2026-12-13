#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# build_san.sh — LANE B1 sanitizer build driver (ASan+UBSan, TSan).
#
# Builds into the B1 scratch dir (never touches build/Release):
#   $OUT/RDNA4MTLDriver.bundle        sanitized plugin bundle (NSBundles loads it)
#   $OUT/test_mtl_plugin_asan         sanitizer harness (same tests, ASan host)
#   $OUT/stress_buffers_asan          C-API buffer churn + mark_dirty edges
#   $OUT/stress_concurrency_asan      Metal-layer + backend concurrency stress
#   $OUT/stress_concurrency_tsan      same stress under ThreadSanitizer
#   $OUT/stress_inline_bytes_asan     inline arena + adversarial length probes
#   $OUT/fuzz_metallib_asan           metallib_parser mutation fuzzer
#   $OUT/stress_bridge_asan           mesa-bridge BO/slab/mmap churn
#
# Usage: tests/metal/stress/build_san.sh [asan|tsan|all]   (default: all)

set -euo pipefail

ROOT="${RDNA4_ROOT:-/Users/mag/Documents/RDNA4intosh}"
SCRATCH="${RDNA4_B1_SCRATCH:-/Users/mag/.gemini/antigravity/brain/87721966-0041-45f1-9671-7dc0c96145c9/scratch/b1}"
OUT="$SCRATCH/build"
OBJ="$OUT/obj"
TSAN_OBJ="$OUT/obj-tsan"
mkdir -p "$OUT" "$OBJ" "$TSAN_OBJ"

CC=clang
CXX=clang++

ARCH="-arch x86_64 -mmacosx-version-min=26.0"

# ASan + UBSan: trap all UB, keep frame pointers for usable stacks.
SAN="-fsanitize=address,undefined -fno-sanitize-recover=undefined \
     -fno-omit-frame-pointer -fno-optimize-sibling-calls -O1 -g"
# TSan is mutually exclusive with ASan/UBSan.
TSAN="-fsanitize=thread -fno-omit-frame-pointer -O1 -g"

INC="-I$ROOT/userspace/metal-plugin/include \
     -I$ROOT/userspace/air2spirv/include \
     -I$ROOT/kernel/include \
     -I$ROOT/.toolchain/include"

FW="-framework Foundation -framework Metal -framework IOSurface \
    -framework IOKit -framework CoreGraphics"
VK="-L$ROOT/.toolchain/lib -lvulkan"

PLUG="$ROOT/userspace/metal-plugin/src"
TESTS="$ROOT/tests/metal"

# Userspace mesa-bridge include set (mirrors build/mesa-radv compile_commands.json).
# build/mesa-radv/{src,include} carry meson-GENERATED headers (u_format_gen.h etc.).
BRIDGE_SRC="$ROOT/userspace/mesa-bridge"
BRIDGE_INC="-I$BRIDGE_SRC \
            -I$ROOT/kernel/include \
            -I$ROOT/third_party/mesa/src/amd/common \
            -I$ROOT/third_party/mesa/include \
            -I$ROOT/third_party/mesa/src/util \
            -I$ROOT/third_party/mesa/src \
            -I$ROOT/build/mesa-radv/src \
            -I$ROOT/build/mesa-radv/include \
            -I$ROOT/build/mesa-radv/src/util \
            -I$ROOT/build/mesa-radv/src/util/format"
# -include stddef.h: u_sync_provider.h uses NULL without including it (meson's
# PCH provides it there; keep the TU self-sufficient without touching mesa).
BRIDGE_DEFS="-DHAVE_MACOS_PLATFORM -DBUILDING_MESA -DMESA_SYSTEM_HAS_KMS_DRM=0 \
             -DHAVE_PTHREAD -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS \
             -D__STDC_LIMIT_MACROS -include stddef.h"

MODE="${1:-all}"

# --- plugin objects ---------------------------------------------------------
build_plugin_objs() { # $1 = objdir, $2 = sanitizer flags
    local o="$1" san="$2"
    mkdir -p "$o"
    $CC  $ARCH $san -std=c11   -fPIC $INC -c "$PLUG/metallib_parser.c"    -o "$o/metallib_parser.o"
    $CXX $ARCH $san -std=c++17 -fPIC $INC -c "$PLUG/rdna4_vk_backend.cpp" -o "$o/rdna4_vk_backend.o"
    for f in RDNA4MTLResources RDNA4MTLPipeline RDNA4MTLCommandBuffer RDNA4MTLDevice; do
        $CXX $ARCH $san -std=c++17 -fobjc-arc -fPIC $INC -c "$PLUG/$f.mm" -o "$o/$f.o"
    done
}

make_bundle() { # $1 = objdir, $2 = bundle dir, $3 = sanitizer flags (for runtime link)
    local o="$1" b="$2" san="$3"
    mkdir -p "$b/Contents/MacOS"
    $CXX $ARCH $san "$o/metallib_parser.o" "$o/rdna4_vk_backend.o" \
         "$o/RDNA4MTLResources.o" "$o/RDNA4MTLPipeline.o" \
         "$o/RDNA4MTLCommandBuffer.o" "$o/RDNA4MTLDevice.o" \
         -bundle $FW $VK \
         -Wl,-rpath,@loader_path/../../.. \
         -Wl,-rpath,@loader_path/../../../lib \
         -Wl,-rpath,@loader_path/../../../../../.toolchain/lib \
         -o "$b/Contents/MacOS/RDNA4MTLDriver"
    cp "$ROOT/userspace/metal-plugin/Info.plist" "$b/Contents/Info.plist"
    codesign --force --sign - --deep "$b" >/dev/null 2>&1 || true
}

if [ "$MODE" = "asan" ] || [ "$MODE" = "all" ]; then
    echo "== ASan+UBSan: plugin objects =="
    build_plugin_objs "$OBJ" "$SAN"

    echo "== ASan+UBSan: plugin bundle (for NSBundle harness runs) =="
    make_bundle "$OBJ" "$OUT/RDNA4MTLDriver.bundle" "$SAN"

    echo "== ASan+UBSan: harness (dlopens sanitized bundle) =="
    $CXX $ARCH $SAN -std=c++17 -fobjc-arc $INC \
         "$TESTS/test_mtl_plugin.mm" -o "$OUT/test_mtl_plugin_asan" \
         -framework Foundation -framework Metal -framework IOSurface

    echo "== ASan+UBSan: fuzz_metallib =="
    $CC $ARCH $SAN -std=c11 $INC \
        "$TESTS/stress/fuzz_metallib.c" "$OBJ/metallib_parser.o" \
        -o "$OUT/fuzz_metallib_asan"

    echo "== ASan+UBSan: stress_buffers (C API, plugin backend in-process) =="
    $CC $ARCH $SAN -std=c11 -pthread $INC -c "$TESTS/stress/stress_buffers.c" \
        -o "$OBJ/stress_buffers.o"
    $CXX $ARCH $SAN "$OBJ/stress_buffers.o" "$OBJ/metallib_parser.o" \
         "$OBJ/rdna4_vk_backend.o" -o "$OUT/stress_buffers_asan" \
         $FW $VK -lpthread

    echo "== ASan+UBSan: stress_concurrency + stress_inline_bytes (Metal layer) =="
    for t in stress_concurrency stress_inline_bytes; do
        $CXX $ARCH $SAN -std=c++17 -fobjc-arc $INC \
             "$TESTS/stress/$t.mm" "$OBJ/metallib_parser.o" "$OBJ/rdna4_vk_backend.o" \
             "$OBJ/RDNA4MTLResources.o" "$OBJ/RDNA4MTLPipeline.o" \
             "$OBJ/RDNA4MTLCommandBuffer.o" "$OBJ/RDNA4MTLDevice.o" \
             -o "$OUT/${t}_asan" $FW $VK
    done

    echo "== ASan+UBSan: stress_bridge (mesa-bridge) =="
    $CC $ARCH $SAN -std=c11 $BRIDGE_DEFS $BRIDGE_INC -c "$BRIDGE_SRC/ac_apple_iokit.c" \
        -o "$OBJ/ac_apple_iokit.o"
    $CC $ARCH $SAN -std=c11 $BRIDGE_DEFS $BRIDGE_INC -c "$BRIDGE_SRC/rdna4_bridge.c" \
        -o "$OBJ/rdna4_bridge.o"
    $CC $ARCH $SAN -std=c11 -pthread $BRIDGE_INC $INC -c "$TESTS/stress/stress_bridge.c" \
        -o "$OBJ/stress_bridge.o"
    $CC $ARCH $SAN "$OBJ/stress_bridge.o" "$OBJ/ac_apple_iokit.o" "$OBJ/rdna4_bridge.o" \
        -o "$OUT/stress_bridge_asan" \
        -framework IOKit -framework CoreFoundation -lpthread
fi

if [ "$MODE" = "tsan" ] || [ "$MODE" = "all" ]; then
    echo "== TSan: plugin objects + stress_concurrency =="
    build_plugin_objs "$TSAN_OBJ" "$TSAN"
    $CXX $ARCH $TSAN -std=c++17 -fobjc-arc $INC \
         "$TESTS/stress/stress_concurrency.mm" "$TSAN_OBJ/metallib_parser.o" \
         "$TSAN_OBJ/rdna4_vk_backend.o" "$TSAN_OBJ/RDNA4MTLResources.o" \
         "$TSAN_OBJ/RDNA4MTLPipeline.o" "$TSAN_OBJ/RDNA4MTLCommandBuffer.o" \
         "$TSAN_OBJ/RDNA4MTLDevice.o" \
         -o "$OUT/stress_concurrency_tsan" $FW $VK
fi

echo "== build_san: done =="
ls -la "$OUT"
