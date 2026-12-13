#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# Turbo OpenGL 4.6 Launcher for RDNA4intosh (Mesa Zink + RADV/ACO on RX 9060 XT).
# Eliminates Apple's legacy OpenGL 4.1 ATI-7.1.8 single-threaded bottleneck
# (which costs ~25% raster FPS and 8x draw-call CPU overhead on RX 6600).
#
# Example (Unigine Heaven 4.0):
#   ./scripts/rdna4-run-gl.sh /Applications/Heaven.app
#   ./scripts/rdna4-run-gl.sh --heaven-extreme
#   ./scripts/rdna4-run-gl.sh --hud ./benchmarks/rx6600_gl_bench

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SIM_MODE=0
SET_PERF=1
ENABLE_HUD=0
HEAVEN_EXTREME=0
RUNTIME_DIR=""

usage() {
    cat <<EOF
RDNA4intosh Turbo OpenGL Launcher (Mesa Zink + RADV/ACO)

Usage:
  $0 [options] [--] <app-or-binary> [app-args...]
  $0 [options] --heaven-extreme [extra-heaven-args...]

Options:
  --runtime-dir <dir>   Override runtime dir (default: auto-detect build/Release or
                        /Library/Application Support/RDNA4intosh)
  --sim                 Run against Virtual Navi 44 Silicon Simulator (RDNA4_SIM=1)
  --no-perf             Do not invoke 'rdna4ctl set-perf 3d' before launch
  --hud                 Enable Gallium performance HUD (FPS, frametime)
  --heaven-extreme      Launch /Applications/Heaven.app directly in Extreme preset
                        (1600x900 8xAA windowed, matching RX 6600 baseline)
  -h, --help            Show this help message

Examples:
  $0 /Applications/Heaven.app
  $0 --heaven-extreme
  $0 --hud /Applications/Heaven.app/Contents/MacOS/heaven_x64.macos
  $0 --sim ./benchmarks/rx6600_gl_bench
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --runtime-dir)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "ERROR: --runtime-dir requires a directory argument." >&2
                usage >&2
                exit 2
            fi
            RUNTIME_DIR="$2"
            shift 2
            ;;
        --sim)
            SIM_MODE=1
            shift
            ;;
        --no-perf)
            SET_PERF=0
            shift
            ;;
        --hud)
            ENABLE_HUD=1
            shift
            ;;
        --heaven-extreme)
            HEAVEN_EXTREME=1
            shift
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ "${HEAVEN_EXTREME}" -eq 1 ]]; then
    if [[ $# -gt 0 && ( -d "$1" || -x "$1" ) ]]; then
        TARGET="${1%/}"
        shift
    else
        TARGET="/Applications/Heaven.app"
    fi
    set -- \
        -project_name Heaven \
        -data_path ../ \
        -engine_config ../data/heaven_4.0.cfg \
        -system_script heaven/unigine.cpp \
        -sound_app openal \
        -video_app opengl \
        -video_mode 5 \
        -video_fullscreen 0 \
        -video_multisample 3 \
        -extern_define ",RELEASE,LANGUAGE_EN,QUALITY_ULTRA,TESSELLATION_EXTREME" \
        -extern_plugin ",GPUMonitor" \
        "$@"
else
    if [[ $# -eq 0 ]]; then
        echo "ERROR: Missing target application or executable." >&2
        usage >&2
        exit 2
    fi
    TARGET="${1%/}"
    shift
fi

# Auto-detect RDNA4intosh runtime directory
if [[ -z "${RUNTIME_DIR}" ]]; then
    if [[ -f "${REPO_ROOT}/build/Release/libRDNA4GL.dylib" || -f "${REPO_ROOT}/build/Release/libvulkan_radeon.dylib" ]]; then
        RUNTIME_DIR="${REPO_ROOT}/build/Release"
    elif [[ -f "${REPO_ROOT}/lib/libRDNA4GL.dylib" || -f "${REPO_ROOT}/lib/libvulkan_radeon.dylib" ]]; then
        RUNTIME_DIR="${REPO_ROOT}"
    elif [[ -d "/Library/Application Support/RDNA4intosh" ]]; then
        RUNTIME_DIR="/Library/Application Support/RDNA4intosh"
    else
        RUNTIME_DIR="${REPO_ROOT}/build/Release"
    fi
fi

# Resolve macOS .app bundle to its actual Mach-O binary if needed
ORIG_TARGET="${TARGET}"
TARGET_CWD=""
EXTRA_ARGS=()
if [[ -d "${TARGET}" && "${TARGET}" == *.app ]]; then
    PLIST="${TARGET}/Contents/Info.plist"
    if [[ -f "${PLIST}" ]]; then
        EXEC_NAME="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "${PLIST}" 2>/dev/null || true)"
        if [[ -n "${EXEC_NAME}" && -x "${TARGET}/Contents/MacOS/${EXEC_NAME}" ]]; then
            TARGET="${TARGET}/Contents/MacOS/${EXEC_NAME}"
        fi
    fi
fi

# Unwrap #!/bin/bash .app launchers (e.g., Unigine Heaven.app/Contents/MacOS/heaven)
# because macOS SIP strips DYLD_INSERT_LIBRARIES and DYLD_LIBRARY_PATH on /bin/bash.
if [[ -f "${TARGET}" && "$(LC_ALL=C head -c 2 "${TARGET}" 2>/dev/null || true)" == "#!" ]]; then
    TARGET_DIR="$(cd "$(dirname "${TARGET}")" && pwd)"
    if [[ $# -gt 0 && -x "${TARGET_DIR}/heaven_x64.macos" ]]; then
        TARGET_CWD="${TARGET_DIR}"
        TARGET="${TARGET_DIR}/heaven_x64.macos"
    elif [[ -x "${TARGET_DIR}/browser_x64.macos" && -f "${TARGET_DIR}/../data/launcher/launcher.xml" ]]; then
        TARGET_CWD="${TARGET_DIR}"
        TARGET="${TARGET_DIR}/browser_x64.macos"
        EXTRA_ARGS=(-config ../data/launcher/launcher.xml)
    elif [[ -x "${TARGET_DIR}/heaven_x64.macos" ]]; then
        TARGET_CWD="${TARGET_DIR}"
        TARGET="${TARGET_DIR}/heaven_x64.macos"
    fi
fi

if [[ ! -x "${TARGET}" ]]; then
    if command -v "${TARGET}" >/dev/null 2>&1; then
        TARGET="$(command -v "${TARGET}")"
    else
        echo "ERROR: Target executable not found or not executable: ${TARGET}" >&2
        exit 1
    fi
fi

# Locate rdna4_icd.json and libRDNA4GL.dylib
ICD_JSON="${RUNTIME_DIR}/vulkan/icd.d/rdna4_icd.json"
if [[ ! -f "${ICD_JSON}" && -f "${RUNTIME_DIR}/rdna4_icd.json" ]]; then
    ICD_JSON="${RUNTIME_DIR}/rdna4_icd.json"
elif [[ ! -f "${ICD_JSON}" && -f "/Library/Application Support/RDNA4intosh/vulkan/icd.d/rdna4_icd.json" ]]; then
    ICD_JSON="/Library/Application Support/RDNA4intosh/vulkan/icd.d/rdna4_icd.json"
elif [[ ! -f "${ICD_JSON}" && -f "/Library/Application Support/RDNA4intosh/rdna4_icd.json" ]]; then
    ICD_JSON="/Library/Application Support/RDNA4intosh/rdna4_icd.json"
elif [[ ! -f "${ICD_JSON}" && -f "${REPO_ROOT}/userspace/mesa-bridge/rdna4_icd.json" ]]; then
    ICD_JSON="${REPO_ROOT}/userspace/mesa-bridge/rdna4_icd.json"
fi

GL_DYLIB="${RUNTIME_DIR}/lib/libRDNA4GL.dylib"
if [[ ! -f "${GL_DYLIB}" ]]; then
    GL_DYLIB="${RUNTIME_DIR}/libRDNA4GL.dylib"
fi
ZINK_DIR="${RUNTIME_DIR}/zink"
CACHE_DIR="${MESA_SHADER_CACHE_DIR:-${HOME}/Library/Caches/RDNA4intosh/mesa_shader_cache}"
mkdir -p "${CACHE_DIR}"

# Check/configure SMU 14.0.2 DPM profile (set-perf requires root; clocks --json is unprivileged)
SMU_PROFILE_ID=""
SMU_PROFILE_NAME=""
RDNA4CTL=""
if [[ -x "${RUNTIME_DIR}/rdna4ctl" ]]; then
    RDNA4CTL="${RUNTIME_DIR}/rdna4ctl"
elif [[ -x "${RUNTIME_DIR}/bin/rdna4ctl" ]]; then
    RDNA4CTL="${RUNTIME_DIR}/bin/rdna4ctl"
elif [[ -x "/Library/Application Support/RDNA4intosh/bin/rdna4ctl" ]]; then
    RDNA4CTL="/Library/Application Support/RDNA4intosh/bin/rdna4ctl"
elif command -v rdna4ctl >/dev/null 2>&1; then
    RDNA4CTL="$(command -v rdna4ctl)"
fi
if [[ -n "${RDNA4CTL}" && "${SIM_MODE}" -eq 0 ]]; then
    if [[ "${SET_PERF}" -eq 1 && "$(id -u)" -eq 0 ]]; then
        "${RDNA4CTL}" set-perf 3d >/dev/null 2>&1 || true
    fi
    CLOCKS_JSON="$("${RDNA4CTL}" clocks --json 2>/dev/null || true)"
    if [[ -n "${CLOCKS_JSON}" ]]; then
        SMU_PROFILE_ID="$(printf '%s\n' "${CLOCKS_JSON}" | sed -n 's/.*"active_profile_id":[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n 1)"
        SMU_PROFILE_NAME="$(printf '%s\n' "${CLOCKS_JSON}" | sed -n 's/.*"active_profile":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    fi
fi

# Configure Mesa Zink + RADV/ACO high-performance OpenGL 4.6 environment
# Tuned live on RX 9060 XT (GFX1200, v1.0.6, Mesa 27.0 Zink/RADV):
#   - mesa_glthread=true + GALLIUM_THREAD=1: multi-threaded GL/Gallium dispatch (+9% draws/s)
#   - ZINK_DESCRIPTORS=db: Vulkan descriptor buffers (+24.5% sustained draws/s vs lazy)
#   - Keep RADV default image_meta_path=0 so GFX12 retains native fragment resolve AND
#     compressed Z+HiZ compute clears/copies (radv_meta_cs_blit.c:1316-1321)
#   - GPL is always enabled by default in Mesa 27.0 (no stale RADV_PERFTEST=gpl needed)
export RDNA4_GL_ZINK=1
export MESA_LOADER_DRIVER_OVERRIDE=zink
export mesa_glthread="${mesa_glthread:-true}"
export GALLIUM_THREAD="${GALLIUM_THREAD:-1}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${ICD_JSON}}"
export VK_DRIVER_FILES="${VK_DRIVER_FILES:-${ICD_JSON}}"
export MESA_SHADER_CACHE_DIR="${CACHE_DIR}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-4G}"
export MESA_SHADER_CACHE_DISABLE="${MESA_SHADER_CACHE_DISABLE:-false}"
export ZINK_DESCRIPTORS="${ZINK_DESCRIPTORS:-db}"
if [[ -n "${radv_image_meta_path:-}" ]]; then
    export radv_image_meta_path
fi
if [[ -n "${RADV_PERFTEST:-}" ]]; then
    export RADV_PERFTEST
fi

# Apply upstream Mesa 00-mesa-defaults.conf Unigine Heaven/Valley workarounds
# (upstream drirc matches heaven_x64/heaven.exe but omits macOS heaven_x64.macos):
#   - allow_glsl_extension_directive_midshader: fixes sky/fragment_volume_ambient.shader compile error
#   - dual_color_blend_by_location: fixes Unigine dual-source color blending
UNIGINE_COMPAT=0
case "${ORIG_TARGET}:${TARGET}" in
    *Heaven.app*|*Valley.app*|*heaven_x64.macos*|*valley_x64.macos*|*heaven_x86.macos*|*valley_x86.macos*)
        UNIGINE_COMPAT=1
        export allow_glsl_extension_directive_midshader="${allow_glsl_extension_directive_midshader:-true}"
        export dual_color_blend_by_location="${dual_color_blend_by_location:-true}"
        ;;
esac

if [[ "${SIM_MODE}" -eq 1 ]]; then
    export RDNA4_SIM=1
    export RDNA4_FW_DIR="${RDNA4_FW_DIR:-${REPO_ROOT}/firmware/navi44}"
fi

if [[ "${ENABLE_HUD}" -eq 1 ]]; then
    export GALLIUM_HUD="simple,fps,frametime"
fi

LIB_PATH="${RUNTIME_DIR}"
for cand in \
    "${RUNTIME_DIR}/lib" \
    "${ZINK_DIR}/lib" \
    "${RUNTIME_DIR}/lib/zink/lib" \
    "${ZINK_DIR}" \
    "${REPO_ROOT}/.toolchain/lib" \
    "/Library/Application Support/RDNA4intosh/lib" \
    "/Library/Application Support/RDNA4intosh/zink/lib" \
    "/Library/Application Support/RDNA4intosh/lib/zink/lib" \
    "/Library/Application Support/RDNA4intosh"; do
    if [[ -d "${cand}" && ":${LIB_PATH}:" != *":${cand}:"* ]]; then
        LIB_PATH="${LIB_PATH}:${cand}"
    fi
done
if [[ -n "${DYLD_LIBRARY_PATH:-}" ]]; then
    export DYLD_LIBRARY_PATH="${LIB_PATH}:${DYLD_LIBRARY_PATH}"
else
    export DYLD_LIBRARY_PATH="${LIB_PATH}"
fi

if [[ -f "${GL_DYLIB}" ]]; then
    if [[ -n "${DYLD_INSERT_LIBRARIES:-}" ]]; then
        export DYLD_INSERT_LIBRARIES="${GL_DYLIB}:${DYLD_INSERT_LIBRARIES}"
    else
        export DYLD_INSERT_LIBRARIES="${GL_DYLIB}"
    fi
else
    echo "WARNING: ${GL_DYLIB} not found; launching without DYLD_INSERT_LIBRARIES interposer." >&2
fi

echo "[rdna4-run-gl] Launching via Mesa Zink + RADV/ACO (GFX1200):"
echo "  Target             : ${TARGET}"
echo "  VK_ICD_FILENAMES   : ${VK_ICD_FILENAMES}"
echo "  DYLD_INSERT_LIBS   : ${DYLD_INSERT_LIBRARIES:-<none>}"
echo "  MESA_SHADER_CACHE  : ${MESA_SHADER_CACHE_DIR}"
echo "  Zink/RADV Tuning   : mesa_glthread=${mesa_glthread} | GALLIUM_THREAD=${GALLIUM_THREAD} | ZINK_DESCRIPTORS=${ZINK_DESCRIPTORS}"
if [[ -n "${SMU_PROFILE_NAME}" ]]; then
    echo "  SMU DPM Profile    : ${SMU_PROFILE_ID} — ${SMU_PROFILE_NAME}"
    if [[ "${SMU_PROFILE_ID}" == "0" ]]; then
        echo "  NOTE: SMU is in AUTO profile; run 'sudo rdna4ctl set-perf 3d' (or 'high' for peak benchmarks)."
    elif [[ "${UNIGINE_COMPAT}" -eq 1 && "${SMU_PROFILE_ID}" != "2" ]]; then
        echo "  Tip : For peak Unigine FPS without DPM ramp lag, run 'sudo rdna4ctl set-perf high' before launch ('set-perf 3d' after)."
    fi
fi
if [[ "${UNIGINE_COMPAT}" -eq 1 ]]; then
    echo "  Unigine Workarounds: allow_glsl_extension_directive_midshader=${allow_glsl_extension_directive_midshader} | dual_color_blend_by_location=${dual_color_blend_by_location}"
fi

if [[ -n "${TARGET_CWD}" ]]; then
    cd "${TARGET_CWD}"
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    exec "${TARGET}" "${EXTRA_ARGS[@]}" "$@"
else
    exec "${TARGET}" "$@"
fi
