#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# Turnkey macOS 26.7.3 (x86_64) installer for RDNA4intosh
# (AMD Radeon RX 9060 XT 16GB / Navi 44 / GFX1200 / RDNA 4).
#
# SAFETY GUARANTEE:
#   This script NEVER mounts /Volumes/EFI or mutates OpenCore config.plist.
#   See docs/OPENCORE_SETUP.md for explicit, reversible OpenCore instructions.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${REPO_ROOT}/build/Release"
FW_SRC_DIR="${REPO_ROOT}/firmware/navi44"

KEXT_DST="/Library/Extensions"
GPU_BUNDLE_DST="/Library/GPUBundles"
SUPPORT_DST="/Library/Application Support/RDNA4intosh"
VULKAN_ICD_DIR="/usr/local/share/vulkan/icd.d"
BIN_DST="/usr/local/bin"

DRY_RUN=0
SKIP_KMUTIL=0
SAFARI_GPU_LINK=1
BUILD_DIR_EXPLICIT=0
FW_DIR_EXPLICIT=0

SAFARI_CORETYPES_DIR="/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/RDNA4"

usage() {
    cat <<EOF
RDNA4intosh Installer (macOS 26.7.3 x86_64)

Usage:
  sudo $0 [--build-dir <dir>] [--fw-dir <dir>] [--dry-run] [--skip-kmutil] [--no-safari-link]

Options:
  --build-dir <dir>   Source directory containing built kexts/dylibs (default: build/Release)
  --fw-dir <dir>      Source directory containing Navi 44 firmware (default: firmware/navi44)
  --dry-run           Print planned install actions without modifying the filesystem
  --skip-kmutil       Copy artifacts without rebuilding AuxiliaryKernelExtensions.kc
  --no-safari-link    Keep direct /Library/GPUBundles bundle without CoreTypes Safari hard-link
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)
            BUILD_DIR="$2"
            BUILD_DIR_EXPLICIT=1
            shift 2
            ;;
        --fw-dir)
            FW_SRC_DIR="$2"
            FW_DIR_EXPLICIT=1
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --skip-kmutil)
            SKIP_KMUTIL=1
            shift
            ;;
        --no-safari-link)
            SAFARI_GPU_LINK=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

run_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] $*"
    else
        "$@"
    fi
}

extract_macho_uuid() {
    local bin_path="$1"
    local uuid=""
    if [[ ! -f "${bin_path}" ]]; then
        return 1
    fi
    if command -v dwarfdump >/dev/null 2>&1; then
        uuid="$(dwarfdump --uuid "${bin_path}" 2>/dev/null | awk '/UUID:/ && !done {print toupper($2); done=1}' || true)"
    fi
    if [[ -z "${uuid}" ]] && command -v otool >/dev/null 2>&1; then
        uuid="$(otool -l "${bin_path}" 2>/dev/null | awk '/cmd LC_UUID/{found=1} found && !done && /uuid /{print toupper($2); done=1}' || true)"
    fi
    if [[ "${uuid}" =~ ^[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}$ ]]; then
        printf '%s\n' "${uuid}"
        return 0
    fi
    return 1
}

verify_uuid_in_auxkc() {
    local target_uuid="$1"
    local aux_kc="${2:-/Library/KernelCollections/AuxiliaryKernelExtensions.kc}"
    local inspect_out=""

    if [[ -z "${target_uuid}" || ! -f "${aux_kc}" ]]; then
        return 1
    fi

    # Primary: kmutil inspect on macOS 26.7.3 (-V release -A <auxkc> --show-kext-uuids --no-header)
    if command -v kmutil >/dev/null 2>&1; then
        inspect_out="$(kmutil inspect -V release -A "${aux_kc}" --show-kext-uuids --no-header 2>/dev/null || true)"
        if [[ -n "${inspect_out}" ]] && grep -qiF "${target_uuid}" <<< "${inspect_out}"; then
            return 0
        fi
    fi

    # Fallback: scan AuxKC binary for raw 16-byte Mach-O LC_UUID value
    if command -v python3 >/dev/null 2>&1; then
        if python3 - "${aux_kc}" "${target_uuid}" <<'PYEOF'
import sys, uuid
aux_path, target_uuid = sys.argv[1], sys.argv[2]
try:
    needle = uuid.UUID(target_uuid).bytes
except ValueError:
    sys.exit(1)
with open(aux_path, "rb") as f:
    data = f.read()
sys.exit(0 if needle in data else 1)
PYEOF
        then
            return 0
        fi
    fi

    return 1
}

bundle_code_ident() {
    local bdir="$1"
    local ver="" cdh="" exec_name="" exec_sha="" res_sha=""
    if [[ ! -f "${bdir}/Contents/Info.plist" ]]; then
        return 1
    fi
    ver="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "${bdir}/Contents/Info.plist" 2>/dev/null || true)"
    [[ -n "${ver}" ]] || ver="0"
    cdh="$(codesign -d --verbose=3 "${bdir}" 2>&1 | sed -n 's/^CDHash=//p' | head -1 || true)"
    if [[ -n "${cdh}" ]]; then
        printf '%s cd:%s\n' "${ver}" "${cdh}"
        return 0
    fi
    exec_name="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "${bdir}/Contents/Info.plist" 2>/dev/null || true)"
    if [[ -n "${exec_name}" && -f "${bdir}/Contents/MacOS/${exec_name}" ]]; then
        exec_sha="$(shasum -a 256 "${bdir}/Contents/MacOS/${exec_name}" 2>/dev/null | awk '{print $1}' || true)"
        res_sha="$(shasum -a 256 "${bdir}/Contents/_CodeSignature/CodeResources" 2>/dev/null | awk '{print $1}' || true)"
        printf '%s sha:%s:%s\n' "${ver}" "${exec_sha}" "${res_sha}"
        return 0
    fi
    return 1
}

# Safari / com.apple.WebKit.GPU sandbox allows mapping dylibs under
# /System/Library/CoreServices/CoreTypes.bundle/Contents/Library (firmlinked onto
# the writable Data volume — authenticated root seal stays intact!) while blocking
# /Library/GPUBundles. Hard-link RDNA4MTLDriver.bundle there and symlink from
# /Library/GPUBundles, preserving .RDNA4MTLDriver.bundle.real with full rollback.
setup_safari_gpu_bundle_link() {
    local bundle_name="RDNA4MTLDriver.bundle"
    local gpub_path="${GPU_BUNDLE_DST}/${bundle_name}"
    local real_path="${GPU_BUNDLE_DST}/.${bundle_name}.real"
    local ct_dir="${SAFARI_CORETYPES_DIR}"
    local ct_path="${ct_dir}/${bundle_name}"
    local ct_stage="${ct_path}.new"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] mkdir -p ${ct_dir} && hard-link ${gpub_path} -> ${ct_path}"
        echo "[dry-run] mv ${gpub_path} ${real_path} && ln -s ${ct_path} ${gpub_path}"
        return 0
    fi

    if [[ ! -d "${gpub_path}" || -L "${gpub_path}" ]]; then
        return 0
    fi

    local src_ident=""
    src_ident="$(bundle_code_ident "${gpub_path}" || true)"
    local src_signed=0
    if codesign --verify --strict --deep "${gpub_path}" >/dev/null 2>&1; then
        src_signed=1
    fi

    if ! mkdir -p "${ct_dir}" 2>/dev/null || ! chmod 755 "${ct_dir}" 2>/dev/null; then
        rm -rf "${ct_path}" 2>/dev/null || true
        echo "  NOTE: Could not create ${ct_dir} (SIP/permissions); keeping direct ${gpub_path} (Safari WebGL/WebGPU will use software)."
        return 0
    fi

    rm -rf "${ct_stage}" 2>/dev/null || true
    local src_dev="" dst_dev=""
    src_dev="$(stat -f %d "${gpub_path}" 2>/dev/null || true)"
    dst_dev="$(stat -f %d "${ct_dir}" 2>/dev/null || true)"

    if [[ -n "${src_dev}" && "${src_dev}" = "${dst_dev}" ]] && \
       mkdir "${ct_stage}" 2>/dev/null && \
       ( cd "${gpub_path}" && pax -rwl . "${ct_stage}" ) 2>/dev/null; then
        :
    else
        rm -rf "${ct_stage}" 2>/dev/null || true
        if ! ditto "${gpub_path}" "${ct_stage}" 2>/dev/null; then
            rm -rf "${ct_stage}" 2>/dev/null || true
            rm -rf "${ct_path}" 2>/dev/null || true
            echo "  NOTE: Could not mirror Metal bundle to ${ct_dir}; keeping direct ${gpub_path}."
            return 0
        fi
    fi

    chown -R root:wheel "${ct_stage}" 2>/dev/null || true
    chmod -R u+rwX,go+rX,go-w "${ct_stage}" 2>/dev/null || true

    local dst_ident=""
    dst_ident="$(bundle_code_ident "${ct_stage}" || true)"
    if [[ -n "${src_ident}" && "${dst_ident}" != "${src_ident}" ]]; then
        rm -rf "${ct_stage}" 2>/dev/null || true
        rm -rf "${ct_path}" 2>/dev/null || true
        echo "  NOTE: Safari CoreTypes mirror identity mismatch; keeping direct ${gpub_path}."
        return 0
    fi
    if [[ "${src_signed}" -eq 1 ]] && ! codesign --verify --strict --deep "${ct_stage}" >/dev/null 2>&1; then
        rm -rf "${ct_stage}" 2>/dev/null || true
        rm -rf "${ct_path}" 2>/dev/null || true
        echo "  NOTE: Safari CoreTypes mirror codesign verification failed; keeping direct ${gpub_path}."
        return 0
    fi

    rm -rf "${ct_path}" 2>/dev/null || true
    if ! mv "${ct_stage}" "${ct_path}" 2>/dev/null; then
        rm -rf "${ct_stage}" 2>/dev/null || true
        rm -rf "${ct_path}" 2>/dev/null || true
        echo "  NOTE: Could not activate ${ct_path}; keeping direct ${gpub_path}."
        return 0
    fi

    rm -rf "${real_path}" 2>/dev/null || true
    if ! mv "${gpub_path}" "${real_path}" 2>/dev/null; then
        rm -rf "${ct_path}" 2>/dev/null || true
        echo "  NOTE: Could not stage ${real_path}; keeping direct ${gpub_path}."
        return 0
    fi

    if ln -s "${ct_path}" "${gpub_path}" 2>/dev/null && \
       [[ -f "${gpub_path}/Contents/Info.plist" ]] && \
       { [[ "${src_signed}" -eq 0 ]] || codesign --verify --strict --deep "${gpub_path}" >/dev/null 2>&1; }; then
        echo "  Linked Safari/WebKit sandbox GPU bundle: ${gpub_path} -> ${ct_path}"
        return 0
    fi

    # Automatic rollback on any link/verification failure
    rm -f "${gpub_path}" 2>/dev/null || true
    if ! mv "${real_path}" "${gpub_path}" 2>/dev/null; then
        if ! ditto "${real_path}" "${gpub_path}" 2>/dev/null; then
            rm -rf "${ct_path}" 2>/dev/null || true
            echo "  ERROR: Safari CoreTypes rollback FAILED — bundle stranded at ${real_path}; run install again."
            return 1
        fi
        rm -rf "${real_path}" 2>/dev/null || true
    fi
    rm -rf "${ct_path}" 2>/dev/null || true
    echo "  NOTE: Safari CoreTypes symlink verification failed; rolled back to direct ${gpub_path}."
    return 0
}

# Auto-detect source repo layout (build/Release) vs packaged release layout (kexts/, bundles/, lib/, bin/)
PACKAGE_LAYOUT=0
LAYOUT_ROOT=""
if [[ "${BUILD_DIR_EXPLICIT}" -eq 1 ]]; then
    if [[ -d "${BUILD_DIR}/kexts" ]]; then
        PACKAGE_LAYOUT=1
        LAYOUT_ROOT="${BUILD_DIR}"
    fi
elif [[ -d "${REPO_ROOT}/kexts" && ! -d "${REPO_ROOT}/build/Release" ]]; then
    PACKAGE_LAYOUT=1
    LAYOUT_ROOT="${REPO_ROOT}"
fi

if [[ "${PACKAGE_LAYOUT}" -eq 1 ]]; then
    KEXT_SRC_DIR="${LAYOUT_ROOT}/kexts"
    BUNDLE_SRC_DIR="${LAYOUT_ROOT}/bundles"
    LIB_SRC_DIR="${LAYOUT_ROOT}/lib"
    LLVM19_LIB_DIR="${LAYOUT_ROOT}/lib"
    ZINK_SRC_DIR="${LAYOUT_ROOT}/lib/zink"
    BIN_SRC_DIR="${LAYOUT_ROOT}/bin"
    ICD_PKG_SRC="${LAYOUT_ROOT}/share/vulkan/icd.d/rdna4_icd.json"
    if [[ "${FW_DIR_EXPLICIT}" -eq 0 ]]; then
        FW_SRC_DIR="${LAYOUT_ROOT}/firmware/navi44"
    fi
    SOURCE_DESC="${LAYOUT_ROOT} (release package layout)"
else
    KEXT_SRC_DIR="${BUILD_DIR}"
    BUNDLE_SRC_DIR="${BUILD_DIR}"
    LIB_SRC_DIR="${BUILD_DIR}"
    LLVM19_LIB_DIR="${REPO_ROOT}/userspace/air2spirv/llvm19/lib"
    ZINK_SRC_DIR="${BUILD_DIR}/zink"
    BIN_SRC_DIR="${BUILD_DIR}"
    ICD_PKG_SRC=""
    SOURCE_DESC="${BUILD_DIR} (source build layout)"
fi

echo "========================================================================"
echo " RDNA4intosh Installer — AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200)"
echo "========================================================================"
echo "  Source layout    : ${SOURCE_DESC}"
echo "  Firmware dir     : ${FW_SRC_DIR}"
echo "  Dry-run mode     : $([[ ${DRY_RUN} -eq 1 ]] && echo "YES" || echo "NO")"
echo ""

# 1. Platform & architecture check
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" || "${ARCH_NAME}" != "x86_64" ]]; then
    echo "ERROR: RDNA4intosh targets macOS x86_64 (detected ${OS_NAME}/${ARCH_NAME})." >&2
    exit 1
fi
echo "[1/7] Host OS: macOS $(sw_vers -productVersion) (build $(sw_vers -buildVersion), $(uname -r) ${ARCH_NAME})"

if [[ "${DRY_RUN}" -eq 0 && "$(id -u)" -ne 0 ]]; then
    echo "ERROR: Root privileges required to install into /Library/Extensions and /Library/GPUBundles." >&2
    echo "       Re-run with: sudo $0" >&2
    exit 1
fi

# 2. Clean read-only SIP / AMFI prerequisite check (never mutates NVRAM or EFI)
echo "[2/7] Checking SIP & AMFI status (read-only)..."
SIP_STATUS="$(csrutil status 2>&1 || true)"
echo "  ${SIP_STATUS}"
if echo "${SIP_STATUS}" | grep -q "System Integrity Protection status: enabled\."; then
    echo "  WARNING: Full SIP is enabled. Unsigned third-party kexts & GPUBundles"
    echo "           require OpenCore csr-active-config 0x0A43 (or 0x0803) and AMFIPass.kext."
    echo "           See docs/OPENCORE_SETUP.md before rebooting."
fi

BOOT_ARGS="$(nvram boot-args 2>/dev/null || true)"
echo "  NVRAM boot-args: ${BOOT_ARGS:-<none>}"
if ! echo "${BOOT_ARGS}" | grep -q "rdna4_enable=1"; then
    echo "  NOTE: 'rdna4_enable=1' not currently present in NVRAM boot-args."
    echo "        Add recommended boot-args to OpenCore config.plist per docs/OPENCORE_SETUP.md."
fi

# 3. Verify Navi 44 firmware blobs before installing
echo "[3/7] Verifying Navi 44 firmware integrity..."
if [[ -x "${BIN_SRC_DIR}/rdna4ctl" && -f "${FW_SRC_DIR}/MANIFEST.json" ]]; then
    "${BIN_SRC_DIR}/rdna4ctl" verify-fw "${FW_SRC_DIR}"
elif [[ -f "${FW_SRC_DIR}/MANIFEST.json" ]]; then
    echo "  Found firmware manifest at ${FW_SRC_DIR}/MANIFEST.json (rdna4ctl not yet built)."
else
    echo "  WARNING: ${FW_SRC_DIR}/MANIFEST.json not found! Fetch firmware first via:"
    echo "           python3 tools/fetch_navi44_firmware.py"
fi

# 4. Install Kernel Extensions to /Library/Extensions
echo "[4/7] Installing RDNA4intosh kernel extensions to ${KEXT_DST}..."
KEXTS=("RDNA4Core.kext" "RDNA4FB.kext" "RDNA4Accel.kext")
INSTALLED_KEXTS=0
for kext in "${KEXTS[@]}"; do
    SRC_KEXT="${KEXT_SRC_DIR}/${kext}"
    DST_KEXT="${KEXT_DST}/${kext}"
    if [[ -d "${SRC_KEXT}" ]]; then
        echo "  Installing ${kext} -> ${DST_KEXT}"
        run_cmd rm -rf "${DST_KEXT}"
        run_cmd cp -R "${SRC_KEXT}" "${DST_KEXT}"
        run_cmd chown -R root:wheel "${DST_KEXT}"
        run_cmd find "${DST_KEXT}" -type d -exec chmod 755 {} +
        run_cmd find "${DST_KEXT}" -type f -exec chmod 644 {} +
        if [[ -d "${DST_KEXT}/Contents/MacOS" ]]; then
            run_cmd chmod 755 "${DST_KEXT}/Contents/MacOS/"*
        fi
        INSTALLED_KEXTS=$((INSTALLED_KEXTS + 1))
    else
        echo "  WARNING: Missing ${SRC_KEXT} (skipping)"
    fi
done

if [[ "${INSTALLED_KEXTS}" -eq 0 ]]; then
    echo "ERROR: No RDNA4*.kext bundles found in ${KEXT_SRC_DIR}. Build the project first (make all)." >&2
    exit 1
fi

# 5. Install Metal GPU Bundle to /Library/GPUBundles
echo "[5/7] Installing Metal driver bundle to ${GPU_BUNDLE_DST}..."
MTL_SRC="${BUNDLE_SRC_DIR}/RDNA4MTLDriver.bundle"
if [[ -d "${MTL_SRC}" ]]; then
    run_cmd mkdir -p "${GPU_BUNDLE_DST}"
    echo "  Installing RDNA4MTLDriver.bundle -> ${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle"
    run_cmd rm -rf "${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle" "${GPU_BUNDLE_DST}/.RDNA4MTLDriver.bundle.real"
    run_cmd cp -R "${MTL_SRC}" "${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle"
    run_cmd chown -R root:wheel "${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle"
    run_cmd chmod -R u+rwX,go+rX,go-w "${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle"
    if [[ "${SAFARI_GPU_LINK}" -eq 1 ]]; then
        setup_safari_gpu_bundle_link
    else
        echo "  Safari/WebKit CoreTypes hard-link disabled (--no-safari-link); keeping direct bundle."
        if [[ "${DRY_RUN}" -eq 0 ]]; then
            rm -rf "${SAFARI_CORETYPES_DIR}/RDNA4MTLDriver.bundle" 2>/dev/null || true
            rmdir "${SAFARI_CORETYPES_DIR}" 2>/dev/null || true
        fi
    fi
else
    echo "  NOTE: ${MTL_SRC} not present in ${BUNDLE_SRC_DIR} (skipping Metal bundle)"
fi

# 6. Install Userspace Stack, Vulkan ICD, Zink, CLI & Firmware to /Library/Application Support/RDNA4intosh
echo "[6/7] Installing userspace libraries, Zink, rdna4ctl, and firmware to ${SUPPORT_DST}..."
SUPPORT_LIB_DST="${SUPPORT_DST}/lib"
SUPPORT_ICD_DIR="${SUPPORT_DST}/vulkan/icd.d"
run_cmd mkdir -p "${SUPPORT_DST}" "${SUPPORT_LIB_DST}" "${SUPPORT_ICD_DIR}" "${SUPPORT_DST}/firmware/navi44"

USERSPACE_DYLIBS=(
    "libvulkan_radeon.dylib"
    "librdna4_air2spirv.dylib"
    "libRDNA4GL.dylib"
    "librdna4_sim.dylib"
)
for f in "${USERSPACE_DYLIBS[@]}"; do
    if [[ -f "${LIB_SRC_DIR}/${f}" ]]; then
        echo "  Installing ${f} -> ${SUPPORT_LIB_DST}/${f}"
        run_cmd cp -Lf "${LIB_SRC_DIR}/${f}" "${SUPPORT_LIB_DST}/${f}"
        run_cmd chown root:wheel "${SUPPORT_LIB_DST}/${f}"
        run_cmd chmod 755 "${SUPPORT_LIB_DST}/${f}"
    else
        echo "  NOTE: Optional artifact not present: ${LIB_SRC_DIR}/${f}"
    fi
done

# Vulkan loader (libvulkan.1.dylib)
VULKAN_LOADER_SRC=""
if [[ -f "${LIB_SRC_DIR}/libvulkan.1.dylib" ]]; then
    VULKAN_LOADER_SRC="${LIB_SRC_DIR}/libvulkan.1.dylib"
elif [[ -f "${REPO_ROOT}/.toolchain/lib/libvulkan.1.dylib" ]]; then
    VULKAN_LOADER_SRC="${REPO_ROOT}/.toolchain/lib/libvulkan.1.dylib"
fi
if [[ -n "${VULKAN_LOADER_SRC}" ]]; then
    echo "  Installing libvulkan.1.dylib -> ${SUPPORT_LIB_DST}/libvulkan.1.dylib"
    run_cmd cp -Lf "${VULKAN_LOADER_SRC}" "${SUPPORT_LIB_DST}/libvulkan.1.dylib"
    run_cmd chown root:wheel "${SUPPORT_LIB_DST}/libvulkan.1.dylib"
    run_cmd chmod 755 "${SUPPORT_LIB_DST}/libvulkan.1.dylib"
else
    echo "  WARNING: libvulkan.1.dylib not found in ${LIB_SRC_DIR} or .toolchain/lib"
fi

# LLVM 19 + libzstd runtime required by librdna4_air2spirv.dylib
for lf in "libLLVM.19.1.dylib" "libzstd.1.dylib"; do
    LF_SRC=""
    if [[ -f "${LLVM19_LIB_DIR}/${lf}" ]]; then
        LF_SRC="${LLVM19_LIB_DIR}/${lf}"
    elif [[ -f "${LIB_SRC_DIR}/${lf}" ]]; then
        LF_SRC="${LIB_SRC_DIR}/${lf}"
    fi
    if [[ -n "${LF_SRC}" ]]; then
        echo "  Installing ${lf} -> ${SUPPORT_LIB_DST}/${lf}"
        run_cmd cp -Lf "${LF_SRC}" "${SUPPORT_LIB_DST}/${lf}"
        run_cmd chown root:wheel "${SUPPORT_LIB_DST}/${lf}"
        run_cmd chmod 755 "${SUPPORT_LIB_DST}/${lf}"
    else
        echo "  WARNING: Missing ${LLVM19_LIB_DIR}/${lf} (AIR->SPIR-V bitcode disassembly requires it)"
    fi
done

if [[ -f "${BIN_SRC_DIR}/rdna4ctl" ]]; then
    echo "  Installing rdna4ctl -> ${SUPPORT_DST}/rdna4ctl"
    run_cmd cp -f "${BIN_SRC_DIR}/rdna4ctl" "${SUPPORT_DST}/rdna4ctl"
    run_cmd chown root:wheel "${SUPPORT_DST}/rdna4ctl"
    run_cmd chmod 755 "${SUPPORT_DST}/rdna4ctl"
else
    echo "  NOTE: Optional artifact not present: ${BIN_SRC_DIR}/rdna4ctl"
fi

if [[ -d "${ZINK_SRC_DIR}" ]]; then
    echo "  Installing zink/ -> ${SUPPORT_DST}/zink"
    run_cmd rm -rf "${SUPPORT_DST}/zink"
    run_cmd cp -R "${ZINK_SRC_DIR}" "${SUPPORT_DST}/zink"
    run_cmd chown -R root:wheel "${SUPPORT_DST}/zink"
fi

# Install Vulkan ICD manifest with absolute installed library path
ICD_SRC=""
if [[ -n "${ICD_PKG_SRC}" && -f "${ICD_PKG_SRC}" ]]; then
    ICD_SRC="${ICD_PKG_SRC}"
elif [[ -f "${BUILD_DIR}/rdna4_icd.json" ]]; then
    ICD_SRC="${BUILD_DIR}/rdna4_icd.json"
elif [[ -f "${REPO_ROOT}/userspace/mesa-bridge/rdna4_icd.json" ]]; then
    ICD_SRC="${REPO_ROOT}/userspace/mesa-bridge/rdna4_icd.json"
fi

if [[ -n "${ICD_SRC}" || -f "${LIB_SRC_DIR}/libvulkan_radeon.dylib" ]]; then
    echo "  Writing Vulkan ICD manifest -> ${SUPPORT_ICD_DIR}/rdna4_icd.json"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] write ${SUPPORT_ICD_DIR}/rdna4_icd.json (library_path=${SUPPORT_LIB_DST}/libvulkan_radeon.dylib, api_version=1.4.371)"
    else
        cat > "${SUPPORT_ICD_DIR}/rdna4_icd.json" <<EOF
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "${SUPPORT_LIB_DST}/libvulkan_radeon.dylib",
    "api_version": "1.4.371",
    "is_portability_driver": false
  }
}
EOF
        chown root:wheel "${SUPPORT_ICD_DIR}/rdna4_icd.json"
        chmod 644 "${SUPPORT_ICD_DIR}/rdna4_icd.json"
    fi
    run_cmd cp -f "${SUPPORT_ICD_DIR}/rdna4_icd.json" "${SUPPORT_DST}/rdna4_icd.json"
    run_cmd mkdir -p "${VULKAN_ICD_DIR}"
    run_cmd cp -f "${SUPPORT_ICD_DIR}/rdna4_icd.json" "${VULKAN_ICD_DIR}/rdna4_icd.json"
fi

# Install Navi 44 firmware blobs + LICENSE.amdgpu + MANIFEST.json
if [[ -d "${FW_SRC_DIR}" ]]; then
    echo "  Installing Navi 44 firmware -> ${SUPPORT_DST}/firmware/navi44/"
    if compgen -G "${FW_SRC_DIR}/*.bin" >/dev/null; then
        run_cmd cp -f "${FW_SRC_DIR}/"*.bin "${SUPPORT_DST}/firmware/navi44/"
    else
        echo "  WARNING: No *.bin firmware blobs found in ${FW_SRC_DIR}"
    fi
    if [[ -f "${FW_SRC_DIR}/MANIFEST.json" ]]; then
        run_cmd cp -f "${FW_SRC_DIR}/MANIFEST.json" "${SUPPORT_DST}/firmware/navi44/MANIFEST.json"
    fi
    if [[ -f "${FW_SRC_DIR}/LICENSE.amdgpu" ]]; then
        run_cmd cp -f "${FW_SRC_DIR}/LICENSE.amdgpu" "${SUPPORT_DST}/firmware/navi44/LICENSE.amdgpu"
    fi
    run_cmd chown -R root:wheel "${SUPPORT_DST}/firmware"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] chmod 644 ${SUPPORT_DST}/firmware/navi44/*"
    elif compgen -G "${SUPPORT_DST}/firmware/navi44/*" >/dev/null; then
        run_cmd chmod 644 "${SUPPORT_DST}/firmware/navi44/"*
    fi
fi

# Symlink rdna4ctl into /usr/local/bin
if [[ -f "${BIN_SRC_DIR}/rdna4ctl" ]]; then
    run_cmd mkdir -p "${BIN_DST}"
    run_cmd ln -sf "${SUPPORT_DST}/rdna4ctl" "${BIN_DST}/rdna4ctl"
    echo "  Symlinked ${BIN_DST}/rdna4ctl -> ${SUPPORT_DST}/rdna4ctl"
fi

# 7. Rebuild Auxiliary Kernel Collection (AuxKC)
# NOTE: On macOS 26.7.3, `kmutil rebuild` only runs `.preflightOnly` and never writes
# /Library/KernelCollections/AuxiliaryKernelExtensions.kc. `kmutil load -z` sets
# `.disallowAuth`, bypassing preflight and rebuilding AuxKC directly against the live
# BootKC + SysKC without requiring a KDK.
echo "[7/7] Rebuilding macOS Auxiliary Kernel Collection (kmutil load -z)..."
AUX_KC="/Library/KernelCollections/AuxiliaryKernelExtensions.kc"
if [[ "${SKIP_KMUTIL}" -eq 1 ]]; then
    echo "  Skipped (--skip-kmutil requested)."
else
    NVRAM_BOOT_ARGS="$(nvram boot-args 2>/dev/null || true)"
    if ! grep -qE '(-amfipassbeta|amfi_get_out_of_my_way)' <<< "${NVRAM_BOOT_ARGS}"; then
        echo "  WARNING: Neither '-amfipassbeta' nor 'amfi_get_out_of_my_way' found in nvram boot-args!"
        echo "           syspolicyd may reject ad-hoc signed RDNA4*.kext with 'Bad code signature'"
        echo "           unless booted from internal OpenCore with AMFIPass.kext + -amfipassbeta."
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] kmutil load -z -p ${KEXT_DST}/RDNA4Core.kext -p ${KEXT_DST}/RDNA4FB.kext -p ${KEXT_DST}/RDNA4Accel.kext"
        echo "[dry-run] verify RDNA4Core.kext Mach-O UUID is staged in ${AUX_KC}"
    else
        KMUTIL_RC=0
        KMUTIL_OUT="$(kmutil load -z \
            -p "${KEXT_DST}/RDNA4Core.kext" \
            -p "${KEXT_DST}/RDNA4FB.kext" \
            -p "${KEXT_DST}/RDNA4Accel.kext" 2>&1)" || KMUTIL_RC=$?
        if [[ -n "${KMUTIL_OUT}" ]]; then
            printf '%s\n' "${KMUTIL_OUT}" | sed 's/^/  /'
        fi

        KMUTIL_OK=0
        if [[ "${KMUTIL_RC}" -eq 0 ]]; then
            KMUTIL_OK=1
            echo "  AuxKC rebuild succeeded (kmutil load -z exited 0)."
        elif grep -qE 'requires a reboot|Code=28' <<< "${KMUTIL_OUT}"; then
            KMUTIL_OK=1
            echo "  AuxKC rebuild succeeded (reboot required)."
        else
            echo "  ERROR: 'kmutil load -z' failed with exit code ${KMUTIL_RC}." >&2
            if grep -qi 'Bad code signature' <<< "${KMUTIL_OUT}"; then
                echo "         syspolicyd rejected ad-hoc signed RDNA4*.kext ('Bad code signature')." >&2
                echo "         Boot from internal OpenCore with AMFIPass.kext + -amfipassbeta and re-run." >&2
            else
                echo "         Check SIP/AMFI settings or System Settings -> Privacy & Security and re-run." >&2
            fi
        fi

        CORE_BIN="${KEXT_DST}/RDNA4Core.kext/Contents/MacOS/RDNA4Core"
        CORE_UUID="$(extract_macho_uuid "${CORE_BIN}" || true)"
        if [[ -z "${CORE_UUID}" ]]; then
            echo "  [FAIL] Could not extract Mach-O UUID from ${CORE_BIN}!" >&2
            exit 1
        fi
        if verify_uuid_in_auxkc "${CORE_UUID}" "${AUX_KC}"; then
            echo "  [PASS] Verified RDNA4Core.kext UUID (${CORE_UUID}) is staged in AuxiliaryKernelExtensions.kc"
        else
            echo "  [FAIL] AuxiliaryKernelExtensions.kc does NOT contain the new RDNA4Core.kext UUID (${CORE_UUID})!" >&2
            echo "         Do NOT reboot expecting the updated kext yet. Check errors above and re-run." >&2
            exit 1
        fi
        if [[ "${KMUTIL_OK}" -ne 1 ]]; then
            echo "  [FAIL] kmutil load -z exited unexpectedly with code ${KMUTIL_RC} (see errors above)." >&2
            exit 1
        fi
    fi
fi

echo ""
echo "========================================================================"
echo " RDNA4intosh Installation Complete!"
echo "========================================================================"
echo " Next Steps (Manual — OpenCore EFI was NOT modified):"
echo "   1. Review docs/OPENCORE_SETUP.md and back up your current EFI to USB."
echo "   2. Verify OpenCore config.plist settings:"
echo "        csr-active-config = 430A0000 (0x0A43)"
echo "        SecureBootModel   = Disabled"
echo "        AMFIPass.kext     = Enabled"
echo "        boot-args         = rdna4_enable=1 rdna4_fb=1 rdna4_accel=1 gpuw=4352 \\"
echo "                            rdna4_dpm=1 rdna4_gfxoff=0 -amfipassbeta amfi_get_out_of_my_way=0x1"
echo "   3. Shut down, swap in AMD Radeon RX 9060 XT 16GB in your eGPU enclosure,"
echo "      and boot macOS 26.7.3."
echo "   4. Run on-hardware bring-up & benchmark verification:"
echo "        ./scripts/verify_on_9060xt.sh"
echo "========================================================================"
