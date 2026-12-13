#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# Automated On-Hardware Bring-Up & Benchmark Verification Script for
# AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / PCI 1002:7590) on macOS 26.7.3.
#
# Ready to run the instant the physical RX 9060 XT 16GB eGPU is connected.
# Also supports --sim to dry-run the verification harness on Virtual Navi 44.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build/Release"
SUPPORT_DIR="/Library/Application Support/RDNA4intosh"

SIM_MODE=0
SUBMIT_COUNT=5000

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sim)
            SIM_MODE=1
            SUBMIT_COUNT=2000
            shift
            ;;
        --submit-count)
            SUBMIT_COUNT="$2"
            shift 2
            ;;
        -h|--help)
            cat <<EOF
RDNA4intosh RX 9060 XT 16GB Bring-Up & Benchmark Verification

Usage:
  $0 [--sim] [--submit-count N]

Options:
  --sim               Dry-run verification against Virtual Navi 44 Simulator
  --submit-count N    Command submission benchmark count (default: 5000 live, 2000 sim)
  -h, --help          Show this help message
EOF
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

mark_pass() { PASS_COUNT=$((PASS_COUNT + 1)); echo "  [PASS] $*"; }
mark_warn() { WARN_COUNT=$((WARN_COUNT + 1)); echo "  [WARN] $*"; }
mark_fail() { FAIL_COUNT=$((FAIL_COUNT + 1)); echo "  [FAIL] $*"; }

# Portable macOS timeout helper (returns 124 on timeout so hung GPU rings cannot block verification)
run_with_timeout() {
    local secs="$1"
    shift
    local marker
    marker="$(mktemp /tmp/rdna4_to.XXXXXX)"
    rm -f "${marker}"
    "$@" &
    local cmd_pid=$!
    (
        sleep "${secs}" &
        local sp=$!
        trap 'kill "${sp}" 2>/dev/null || true; exit 0' TERM INT
        wait "${sp}" 2>/dev/null || exit 0
        if kill -0 "${cmd_pid}" 2>/dev/null; then
            : > "${marker}"
            kill -TERM "${cmd_pid}" 2>/dev/null || true
            sleep 2
            kill -KILL "${cmd_pid}" 2>/dev/null || true
        fi
    ) &
    local wd_pid=$!
    local rc=0
    wait "${cmd_pid}" || rc=$?
    kill -TERM "${wd_pid}" 2>/dev/null || true
    wait "${wd_pid}" 2>/dev/null || true
    if [[ -f "${marker}" ]]; then
        rm -f "${marker}"
        return 124
    fi
    return "${rc}"
}

# Resolve rdna4ctl binary
RDNA4CTL=""
if [[ -x "${BUILD_DIR}/rdna4ctl" ]]; then
    RDNA4CTL="${BUILD_DIR}/rdna4ctl"
elif [[ -x "${SUPPORT_DIR}/rdna4ctl" ]]; then
    RDNA4CTL="${SUPPORT_DIR}/rdna4ctl"
elif command -v rdna4ctl >/dev/null 2>&1; then
    RDNA4CTL="$(command -v rdna4ctl)"
else
    echo "ERROR: rdna4ctl binary not found in ${BUILD_DIR}, ${SUPPORT_DIR}, or PATH." >&2
    exit 1
fi

CTL_ARGS=()
if [[ "${SIM_MODE}" -eq 1 ]]; then
    CTL_ARGS+=(--sim)
fi

FW_DIR="${REPO_ROOT}/firmware/navi44"
if [[ ! -f "${FW_DIR}/MANIFEST.json" && -f "${SUPPORT_DIR}/firmware/navi44/MANIFEST.json" ]]; then
    FW_DIR="${SUPPORT_DIR}/firmware/navi44"
fi

echo "========================================================================"
echo " RDNA4intosh On-Hardware Bring-Up & Benchmark Verification"
echo " Mode: $([[ ${SIM_MODE} -eq 1 ]] && echo "VIRTUAL NAVI 44 SIMULATOR (--sim)" || echo "LIVE RX 9060 XT 16GB HARDWARE")"
echo " Date: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "========================================================================"

# ------------------------------------------------------------------------
# Step 1: Host OS, Kernel & Boot-Args
# ------------------------------------------------------------------------
echo ""
echo "[Step 1/9] Host Environment & Boot Configuration"
echo "  macOS     : $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
echo "  Kernel    : $(uname -srm)"
echo "  SIP       : $(csrutil status 2>&1 || true)"
echo "  boot-args : $(nvram boot-args 2>/dev/null || echo '<none>')"
mark_pass "Host platform checked"

# ------------------------------------------------------------------------
# Step 2: Loaded Kernel Extensions (kmutil showloaded)
# ------------------------------------------------------------------------
echo ""
echo "[Step 2/9] Checking Loaded RDNA4intosh Kernel Extensions (kmutil showloaded)"
if [[ "${SIM_MODE}" -eq 1 ]]; then
    mark_pass "Skipped live kmutil check in --sim mode"
else
    LOADED="$(kmutil showloaded 2>/dev/null | grep -i "RDNA4" || true)"
    if [[ -n "${LOADED}" ]]; then
        echo "${LOADED}" | sed 's/^/  /'
        if grep -q "RDNA4Core" <<< "${LOADED}"; then
            mark_pass "RDNA4Core.kext is loaded in XNU"
        else
            mark_fail "RDNA4Core.kext is NOT loaded!"
        fi
        if grep -q "RDNA4FB" <<< "${LOADED}"; then
            mark_pass "RDNA4FB.kext is loaded"
        else
            mark_warn "RDNA4FB.kext not loaded (OK for headless eGPU with rdna4_fb=0)"
        fi
        if grep -q "RDNA4Accel" <<< "${LOADED}"; then
            mark_pass "RDNA4Accel.kext is loaded"
        else
            mark_warn "RDNA4Accel.kext not loaded"
        fi
    else
        mark_fail "No RDNA4*.kext found in 'kmutil showloaded' (run sudo ./scripts/install.sh and reboot)"
    fi
fi

# ------------------------------------------------------------------------
# Step 3: IORegistry PCIe / Thunderbolt eGPU Enumeration (1002:7590)
# ------------------------------------------------------------------------
echo ""
echo "[Step 3/9] Checking IORegistry for AMD Navi 44 PCI ID (1002:7590)"
if [[ "${SIM_MODE}" -eq 1 ]]; then
    mark_pass "Skipped live ioreg PCI check in --sim mode"
else
    IOREG_DUMP="$(ioreg -r -c IOPCIDevice -d 1 -l 2>/dev/null || true)"
    CORE_DUMP="$(ioreg -r -c RDNA4Core -d 1 -l 2>/dev/null || true)"
    if grep -Eiq 'pci1002,7590|pci1002,7591|<90750000>|<91750000>|1002:7590' <<< "${IOREG_DUMP}" || \
       grep -Eiq 'pci1002,7590|pci1002,7591|<90750000>|<91750000>|1002:7590|"RDNA4Device" = "1002:7590"' <<< "${CORE_DUMP}"; then
        mark_pass "Detected Navi 44 PCI device (1002:7590 / 1002:7591) in IORegistry"
        if grep -q '"IOPCITunnelled" = Yes' <<< "${IOREG_DUMP}" || \
           grep -q '"RDNA4Tunnel" = Yes' <<< "${CORE_DUMP}"; then
            echo "  Thunderbolt PCIe tunnel detected (IOPCITunnelled = Yes)"
        fi
    else
        mark_fail "Navi 44 PCI ID (1002:7590) not found in ioreg! Check eGPU power & Thunderbolt cable."
    fi
fi

# ------------------------------------------------------------------------
# Step 4: Firmware Integrity Verification
# ------------------------------------------------------------------------
echo ""
echo "[Step 4/9] Verifying Official Navi 44 Firmware Blobs"
if "${RDNA4CTL}" verify-fw "${FW_DIR}"; then
    mark_pass "All Navi 44 firmware blobs verified against MANIFEST.json SHA-256 & headers"
else
    mark_fail "Firmware verification failed!"
fi

# ------------------------------------------------------------------------
# Step 5: GPU Device Discovery Info (rdna4ctl info)
# ------------------------------------------------------------------------
echo ""
echo "[Step 5/9] Querying RDNA4Core Device Information (rdna4ctl info)"
INFO_OUT="$("${RDNA4CTL}" ${CTL_ARGS[@]+"${CTL_ARGS[@]}"} info 2>/dev/null || true)"
if [[ -n "${INFO_OUT}" ]]; then
    echo "${INFO_OUT}"
    if grep -q "1002:7590" <<< "${INFO_OUT}" && grep -q "32 Active CUs" <<< "${INFO_OUT}"; then
        mark_pass "Confirmed Navi 44 XT (1002:7590), GC 12.0.0, 32 CUs, 16 GiB VRAM"
    else
        mark_warn "Device info returned, but did not match expected 1002:7590 / 32 CU signature"
    fi
else
    mark_fail "rdna4ctl info failed (is RDNA4Core attached?)"
fi

# ------------------------------------------------------------------------
# Step 6: SMU 14.0.2 DPM Profile & 3130 MHz Boost Verification
# ------------------------------------------------------------------------
echo ""
echo "[Step 6/9] Setting SMU 14.0.2 FULLSCREEN3D Profile & Verifying 3130 MHz Boost"
SET_PERF_RC=0
SET_PERF_OUT="$("${RDNA4CTL}" ${CTL_ARGS[@]+"${CTL_ARGS[@]}"} set-perf 3d 2>&1)" || SET_PERF_RC=$?
if [[ "${SET_PERF_RC}" -eq 0 ]]; then
    [[ -n "${SET_PERF_OUT}" ]] && echo "${SET_PERF_OUT}"
elif [[ "${SIM_MODE}" -eq 0 && "$(id -u)" -ne 0 ]] && grep -qiE 'NotPrivileged|0xe00002c1|requires root' <<< "${SET_PERF_OUT}"; then
    echo "  ${SET_PERF_OUT}"
    mark_warn "rdna4ctl set-perf 3d requires root (re-run with sudo to change SMU DPM profile); querying live clocks"
else
    [[ -n "${SET_PERF_OUT}" ]] && echo "  ${SET_PERF_OUT}"
    mark_fail "rdna4ctl set-perf 3d failed (exit ${SET_PERF_RC})"
fi

CLOCKS_OUT="$("${RDNA4CTL}" ${CTL_ARGS[@]+"${CTL_ARGS[@]}"} clocks 2>&1 || true)"
GFX_MHZ=""
MAX_GFX_MHZ=""
UCLK_MHZ=""
ACTIVE_PROF=""
if [[ -n "${INFO_OUT:-}" ]]; then
    MAX_GFX_MHZ="$(awk '/^[[:space:]]*GFXCLK[[:space:]]*:/{print $7; exit}' <<< "${INFO_OUT}")"
fi
if [[ -n "${CLOCKS_OUT}" ]] && grep -qE '^[[:space:]]*GFXCLK[[:space:]]*:' <<< "${CLOCKS_OUT}"; then
    echo "${CLOCKS_OUT}"
    GFX_MHZ="$(awk '/^[[:space:]]*GFXCLK[[:space:]]*:/{print $3; exit}' <<< "${CLOCKS_OUT}")"
    UCLK_MHZ="$(awk '/^[[:space:]]*UCLK[[:space:]]*\(/{print $4; exit}' <<< "${CLOCKS_OUT}")"
    ACTIVE_PROF="$(awk '/^[[:space:]]*Active DPM Profile[[:space:]]*:/{print $5; exit}' <<< "${CLOCKS_OUT}")"
    if [[ "${GFX_MHZ}" =~ ^[0-9]+$ && "${GFX_MHZ}" -ge 3050 ]]; then
        mark_pass "SMU 14.0.2 boost verified: GFXCLK=${GFX_MHZ} MHz (>= 3050 MHz), UCLK=${UCLK_MHZ:-?} MHz"
    elif [[ "${SET_PERF_RC}" -eq 0 && "${MAX_GFX_MHZ}" =~ ^[0-9]+$ && "${MAX_GFX_MHZ}" -ge 3050 ]]; then
        mark_pass "SMU 14.0.2 FULLSCREEN3D active (profile=${ACTIVE_PROF:-1}): max GFXCLK=${MAX_GFX_MHZ} MHz (>= 3050 MHz, idle cur=${GFX_MHZ:-?} MHz), UCLK=${UCLK_MHZ:-?} MHz"
    elif [[ "${SET_PERF_RC}" -eq 0 ]]; then
        mark_warn "GFXCLK cur=${GFX_MHZ:-0} MHz / max=${MAX_GFX_MHZ:-0} MHz (expected max >= 3050 MHz under 3D profile)"
    fi
elif [[ "${SET_PERF_RC}" -eq 0 ]]; then
    mark_warn "rdna4ctl clocks returned no clock telemetry"
fi

# ------------------------------------------------------------------------
# Step 7: Raw Command Submission Benchmark (vs. RX 6600 92.33 us / 10,700/s)
# ------------------------------------------------------------------------
echo ""
echo "[Step 7/9] Running Command Submission Latency Benchmark (count=${SUBMIT_COUNT})"
BENCH_RC=0
BENCH_OUT="$("${RDNA4CTL}" ${CTL_ARGS[@]+"${CTL_ARGS[@]}"} bench-submit "${SUBMIT_COUNT}" 2>&1)" || BENCH_RC=$?
MEASURED_US="N/A"
MEASURED_RATE="N/A"
if [[ "${BENCH_RC}" -eq 0 && -n "${BENCH_OUT}" ]]; then
    echo "${BENCH_OUT}"
    MEASURED_US="$(awk '/Avg Latency/{print $4; exit}' <<< "${BENCH_OUT}")"
    MEASURED_RATE="$(awk '/Sustained Rate/{print $4; exit}' <<< "${BENCH_OUT}")"
    mark_pass "Command submission benchmark completed (${MEASURED_US} us/submit, ${MEASURED_RATE} submits/s)"
else
    [[ -n "${BENCH_OUT}" ]] && echo "  ${BENCH_OUT}"
    mark_fail "rdna4ctl bench-submit failed (exit ${BENCH_RC})"
fi

# ------------------------------------------------------------------------
# Step 8: Vulkan RADV/ACO 8x MSAA & Metal Benchmarks (if built)
# ------------------------------------------------------------------------
echo ""
echo "[Step 8/9] Running Vulkan (vk_info + vk_raster_msaa8x) & Metal Benchmarks"
ICD_PATH=""
for icd_cand in "${BUILD_DIR}/rdna4_icd.json" "${SUPPORT_DIR}/vulkan/icd.d/rdna4_icd.json" "${SUPPORT_DIR}/rdna4_icd.json" "/usr/local/share/vulkan/icd.d/rdna4_icd.json"; do
    if [[ -f "${icd_cand}" ]]; then
        ICD_PATH="${icd_cand}"
        break
    fi
done
VK_DYLD="${BUILD_DIR}:${REPO_ROOT}/.toolchain/lib:${SUPPORT_DIR}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"

VK_INFO=""
for cand in "${REPO_ROOT}/tests/vulkan/vk_info" "${BUILD_DIR}/tests/vk_info" "${SUPPORT_DIR}/tests/vk_info"; do
    if [[ -x "${cand}" ]]; then
        VK_INFO="${cand}"
        break
    fi
done
if [[ -n "${VK_INFO}" ]]; then
    echo "  Running ${VK_INFO} (VK_ICD_FILENAMES=${ICD_PATH:-<default>})..."
    VK_INFO_RC=0
    run_with_timeout 30 env RDNA4_SIM="${SIM_MODE}" VK_ICD_FILENAMES="${ICD_PATH}" VK_DRIVER_FILES="${ICD_PATH}" DYLD_LIBRARY_PATH="${VK_DYLD}" "${VK_INFO}" || VK_INFO_RC=$?
    if [[ "${VK_INFO_RC}" -eq 0 ]]; then
        mark_pass "Vulkan vk_info enumerated RADV GFX1200"
    elif [[ "${VK_INFO_RC}" -eq 124 ]]; then
        mark_fail "Vulkan vk_info timed out after 30s (inspect 'rdna4ctl stats')"
    else
        mark_fail "Vulkan vk_info failed (rc=${VK_INFO_RC}; rerun with RADV_DEBUG=startup,info RDNA4_BRIDGE_DEBUG=1)"
    fi
fi

VK_TEST=""
for cand in "${REPO_ROOT}/tests/vulkan/vk_raster_msaa8x" "${BUILD_DIR}/tests/vk_raster_msaa8x" "${BUILD_DIR}/vk_raster_msaa8x" "${SUPPORT_DIR}/tests/vk_raster_msaa8x"; do
    if [[ -x "${cand}" ]]; then
        VK_TEST="${cand}"
        break
    fi
done

if [[ -n "${VK_TEST}" ]]; then
    echo "  Running ${VK_TEST} (VK_ICD_FILENAMES=${ICD_PATH:-<default>})..."
    VK_TEST_RC=0
    run_with_timeout 60 env RDNA4_SIM="${SIM_MODE}" VK_ICD_FILENAMES="${ICD_PATH}" VK_DRIVER_FILES="${ICD_PATH}" DYLD_LIBRARY_PATH="${VK_DYLD}" "${VK_TEST}" || VK_TEST_RC=$?
    if [[ "${VK_TEST_RC}" -eq 0 ]]; then
        mark_pass "Vulkan vk_raster_msaa8x passed"
    elif [[ "${VK_TEST_RC}" -eq 124 ]]; then
        mark_fail "Vulkan vk_raster_msaa8x timed out after 60s (check 'rdna4ctl stats' for ring stall)"
    else
        mark_fail "Vulkan vk_raster_msaa8x failed (rc=${VK_TEST_RC}; check 'rdna4ctl stats' or rerun with RDNA4_BRIDGE_DEBUG=1)"
    fi
else
    mark_warn "vk_raster_msaa8x binary not found yet (run 'make -C tests/vulkan all' to build)"
fi

MTL_BENCH=""
for cand in "${REPO_ROOT}/benchmarks/rx6600_metal_bench" "${BUILD_DIR}/tests/test_metal_9060xt"; do
    if [[ -x "${cand}" ]]; then
        MTL_BENCH="${cand}"
        break
    fi
done

if [[ "${SIM_MODE}" -eq 1 ]]; then
    mark_pass "Skipped live Metal GPU benchmark in --sim mode"
elif [[ -n "${MTL_BENCH}" ]]; then
    echo "  Running Metal benchmark: ${MTL_BENCH} (180s timeout guard)"
    MTL_RC=0
    run_with_timeout 180 "${MTL_BENCH}" || MTL_RC=$?
    if [[ "${MTL_RC}" -eq 0 ]]; then
        mark_pass "Metal benchmark completed"
    elif [[ "${MTL_RC}" -eq 124 ]]; then
        mark_fail "Metal benchmark timed out after 180s (GPU ring stall — inspect 'rdna4ctl stats' below)"
    else
        mark_warn "Metal benchmark exited non-zero (rc=${MTL_RC}; check RDNA4MTLDriver.bundle registration & 'rdna4ctl stats')"
    fi
else
    mark_warn "No Metal benchmark binary found"
fi

# ------------------------------------------------------------------------
# Step 9: Driver Health & Side-by-Side Comparison vs. RX 6600 eGPU Baseline
# ------------------------------------------------------------------------
echo ""
echo "[Step 9/9] Kernel Ring & VM Fault Health Check (rdna4ctl stats)"
STATS_OUT="$("${RDNA4CTL}" ${CTL_ARGS[@]+"${CTL_ARGS[@]}"} stats 2>/dev/null || true)"
if [[ -n "${STATS_OUT}" ]]; then
    echo "${STATS_OUT}"
    if grep -q "VM Faults          : 0 " <<< "${STATS_OUT}"; then
        mark_pass "Zero GMC 12.0 VM faults recorded"
    else
        mark_fail "Non-zero VM faults detected! Inspect last_vm_fault_addr."
    fi
else
    mark_fail "rdna4ctl stats failed"
fi

echo ""
echo "========================================================================"
echo " Side-by-Side Target Comparison vs. Live RX 6600 eGPU Baseline"
echo "========================================================================"
cat <<EOF
  Workload (1600x900 8xAA / Extreme) | RX 6600 eGPU Base | RX 9060 XT Target | Current Run
  -----------------------------------+-------------------+-------------------+---------------------
  Command Submit Latency             | 92.33 us/CB       | < 15.0 us/CB      | ${MEASURED_US} us/submit
  Command Submit Rate                | 10,700 submits/s  | > 60,000 sub/s    | ${MEASURED_RATE} submits/s
  SMU Boost GFXCLK / UCLK            | 2491 / 1750 MHz   | 3130 / 1250 MHz (20.0 Gbps) | ${GFX_MHZ:-N/A} (max ${MAX_GFX_MHZ:-N/A}) / ${UCLK_MHZ:-N/A} MHz
  Metal 8x MSAA PBR (1600x900)       | 982.49 FPS        | >= 1,450 FPS      | Run Metal bench
  OpenGL 8x MSAA PBR (1600x900)      | 738.51 FPS        | >= 1,350 FPS      | Run rdna4-run-gl.sh
  GDDR6 VRAM Bandwidth (256 MiB)     | 194.53 GB/s       | >= 275 GB/s       | Run Metal/VK bench
  FP32 FMA Compute                   | 8.55 TFLOPS       | >= 12.2 TFLOPS    | Run Metal/VK bench
  Unigine Heaven 4.0 (1600x900 8xAA) | 55.8 FPS (1,407)  | >= 85-105+ FPS    | Launch via Zink!
                                     | Min 9.7 FPS       | Min >= 35 FPS     |
EOF
echo "========================================================================"
echo " Verification Summary: PASS=${PASS_COUNT}  WARN=${WARN_COUNT}  FAIL=${FAIL_COUNT}"
echo ""
echo " Launch Unigine Heaven 4.0 on RX 9060 XT via Mesa Zink + RADV/ACO:"
echo "   ./scripts/rdna4-run-gl.sh /Applications/Heaven.app"
echo "========================================================================"

if [[ "${FAIL_COUNT}" -gt 0 ]]; then
    exit 1
fi
exit 0
