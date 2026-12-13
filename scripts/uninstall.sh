#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# Clean uninstaller for RDNA4intosh on macOS 26.7.3 (x86_64).
# Removes RDNA4Core/RDNA4FB/RDNA4Accel kexts, RDNA4MTLDriver.bundle,
# /Library/Application Support/RDNA4intosh, CLI symlink, and rebuilds AuxKC.

set -euo pipefail

KEXT_DST="/Library/Extensions"
GPU_BUNDLE_DST="/Library/GPUBundles"
SUPPORT_DST="/Library/Application Support/RDNA4intosh"
VULKAN_ICD_FILE="/usr/local/share/vulkan/icd.d/rdna4_icd.json"
BIN_LINK="/usr/local/bin/rdna4ctl"

DRY_RUN=0
SKIP_KMUTIL=0

usage() {
    cat <<EOF
RDNA4intosh Uninstaller (macOS 26.7.3 x86_64)

Usage:
  sudo $0 [--dry-run] [--skip-kmutil]

Options:
  --dry-run       Print planned removal actions without modifying the filesystem
  --skip-kmutil   Remove files without rebuilding AuxKC via kmutil
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --skip-kmutil)
            SKIP_KMUTIL=1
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

if [[ "${DRY_RUN}" -eq 0 && "$(id -u)" -ne 0 ]]; then
    echo "ERROR: Root privileges required to uninstall kexts and rebuild AuxKC." >&2
    echo "       Re-run with: sudo $0" >&2
    exit 1
fi

echo "========================================================================"
echo " RDNA4intosh Uninstaller"
echo "========================================================================"

# 1. Attempt best-effort unload of running kexts in reverse dependency order
echo "[1/5] Attempting graceful unload of RDNA4intosh kexts (if loaded)..."
for bid in "org.rdna4intosh.RDNA4Accel" "org.rdna4intosh.RDNA4FB" "org.rdna4intosh.RDNA4Core"; do
    if kmutil showloaded 2>/dev/null | grep -q "${bid}"; then
        echo "  Unloading ${bid}..."
        run_cmd kmutil unload -b "${bid}" || echo "  NOTE: ${bid} busy; will be cleared on reboot."
    fi
done

# 2. Remove kernel extensions from /Library/Extensions
echo "[2/5] Removing kexts from ${KEXT_DST}..."
for kext in "RDNA4Accel.kext" "RDNA4FB.kext" "RDNA4Core.kext"; do
    TARGET="${KEXT_DST}/${kext}"
    if [[ -e "${TARGET}" ]]; then
        echo "  Removing ${TARGET}"
        run_cmd rm -rf "${TARGET}"
    else
        echo "  Already absent: ${TARGET}"
    fi
done

# 3. Remove Metal GPU bundle from /Library/GPUBundles
echo "[3/5] Removing Metal bundle from ${GPU_BUNDLE_DST}..."
MTL_TARGET="${GPU_BUNDLE_DST}/RDNA4MTLDriver.bundle"
# install.sh --no-safari-link is off by default: it moves the real bundle aside to
# .RDNA4MTLDriver.bundle.real, mirrors it into the Safari/WebKit CoreTypes path, and replaces
# ${MTL_TARGET} with a symlink to that mirror. Removing only the symlink would leave first-party
# GPU code behind in both places, so remove all three.
MTL_REAL="${GPU_BUNDLE_DST}/.RDNA4MTLDriver.bundle.real"
SAFARI_CORETYPES_DIR="/System/Library/CoreServices/CoreTypes.bundle/Contents/Library/RDNA4"
MTL_CORETYPES="${SAFARI_CORETYPES_DIR}/RDNA4MTLDriver.bundle"

for target in "${MTL_TARGET}" "${MTL_REAL}" "${MTL_CORETYPES}" "${SAFARI_CORETYPES_DIR}/RDNA4MTLDriver.bundle.new"; do
    if [[ -e "${target}" || -L "${target}" ]]; then
        echo "  Removing ${target}"
        run_cmd rm -rf "${target}"
    else
        echo "  Already absent: ${target}"
    fi
done

# Drop the CoreTypes subdirectory only if nothing else lives in it.
if [[ -d "${SAFARI_CORETYPES_DIR}" ]]; then
    if ! run_cmd rmdir "${SAFARI_CORETYPES_DIR}" 2>/dev/null; then
        echo "  NOTE: ${SAFARI_CORETYPES_DIR} is not empty; left in place."
    fi
fi

# 4. Remove userspace support directory, Vulkan ICD, and CLI symlink
echo "[4/5] Removing userspace support files and CLI symlink..."
if [[ -e "${SUPPORT_DST}" ]]; then
    echo "  Removing ${SUPPORT_DST}"
    run_cmd rm -rf "${SUPPORT_DST}"
else
    echo "  Already absent: ${SUPPORT_DST}"
fi

if [[ -L "${BIN_LINK}" || -f "${BIN_LINK}" ]]; then
    echo "  Removing ${BIN_LINK}"
    run_cmd rm -f "${BIN_LINK}"
fi

if [[ -f "${VULKAN_ICD_FILE}" ]]; then
    echo "  Removing ${VULKAN_ICD_FILE}"
    run_cmd rm -f "${VULKAN_ICD_FILE}"
fi

# 5. Rebuild Auxiliary Kernel Collection cleanly
echo "[5/5] Rebuilding Auxiliary Kernel Collection (kmutil)..."
if [[ "${SKIP_KMUTIL}" -eq 1 ]]; then
    echo "  Skipped (--skip-kmutil requested)."
else
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[dry-run] kmutil install --update-all"
    else
        kmutil install --update-all || echo "  WARNING: kmutil reported a non-zero status; reboot to finalize AuxKC."
    fi
fi

echo ""
echo "========================================================================"
echo " RDNA4intosh Uninstalled Cleanly"
echo "========================================================================"
echo "  1. Reboot macOS to finalize Auxiliary Kernel Collection cleanup."
echo "  2. Optionally remove RDNA4intosh boot-args (rdna4_*) from OpenCore config.plist."
echo "========================================================================"
