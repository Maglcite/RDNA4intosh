#!/usr/bin/env python3
"""
SPDX-License-Identifier: BSD-3-Clause
Copyright (c) 2026 RDNA4intosh Contributors

Downloads official unmodified AMD Navi 44 (RX 9060 XT / GFX1200) and companion
MP0/MP1 14.0.2/14.0.3 firmware binaries plus LICENSE.amdgpu from upstream
linux-firmware, verifies each common_firmware_header, and generates
firmware/navi44/MANIFEST.json with SHA-256 digests and parsed metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://git.kernel.org/pub/scm/linux/kernel/git/firmware/linux-firmware.git/plain"
FALLBACK_URL = "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main"

FIRMWARE_FILES = [
    "gc_12_0_0_pfp.bin",
    "gc_12_0_0_me.bin",
    "gc_12_0_0_mec.bin",
    "gc_12_0_0_rlc.bin",
    "gc_12_0_0_imu.bin",
    "gc_12_0_0_toc.bin",
    "gc_12_0_0_mes.bin",
    "gc_12_0_0_mes1.bin",
    "gc_12_0_0_uni_mes.bin",
    "sdma_7_0_0.bin",
    "psp_14_0_2_sos.bin",
    "psp_14_0_2_ta.bin",
    "psp_14_0_3_sos.bin",
    "psp_14_0_3_ta.bin",
    "smu_14_0_2.bin",
    "smu_14_0_3.bin",
    "dcn_4_0_1_dmcub.bin",
    "vcn_5_0_0.bin",
]

# struct common_firmware_header (32 bytes, little-endian):
#   uint32_t size_bytes
#   uint32_t header_size_bytes
#   uint16_t header_version_major
#   uint16_t header_version_minor
#   uint16_t ip_version_major
#   uint16_t ip_version_minor
#   uint32_t ucode_version
#   uint32_t ucode_size_bytes
#   uint32_t ucode_array_offset_bytes
#   uint32_t crc32
COMMON_HDR_FMT = "<IIHHHHIIII"
COMMON_HDR_SIZE = struct.calcsize(COMMON_HDR_FMT)


def download_bytes(rel_paths: list[str]) -> tuple[bytes, str]:
    last_err: Exception | None = None
    for base in (BASE_URL, FALLBACK_URL):
        for rel in rel_paths:
            url = f"{base}/{rel}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "RDNA4intosh-FirmwareFetcher/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return resp.read(), url
                except urllib.error.HTTPError as exc:
                    last_err = exc
                    if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
    raise RuntimeError(f"Failed to download {rel_paths}: {last_err}")


def parse_common_header(name: str, data: bytes) -> dict:
    if len(data) < COMMON_HDR_SIZE:
        raise ValueError(f"{name}: file too small ({len(data)} bytes)")

    (
        size_bytes,
        header_size_bytes,
        hdr_major,
        hdr_minor,
        ip_major,
        ip_minor,
        ucode_version,
        ucode_size_bytes,
        ucode_offset_bytes,
        crc32_val,
    ) = struct.unpack_from(COMMON_HDR_FMT, data, 0)

    actual_size = len(data)
    checks = []

    if size_bytes != actual_size:
        checks.append(f"size_bytes({size_bytes}) != file_size({actual_size})")
    if header_size_bytes < COMMON_HDR_SIZE or header_size_bytes > actual_size:
        checks.append(f"invalid header_size_bytes({header_size_bytes})")
    if ucode_offset_bytes > actual_size:
        checks.append(f"invalid ucode_array_offset_bytes({ucode_offset_bytes})")
    if ucode_offset_bytes + ucode_size_bytes > actual_size:
        checks.append(
            f"ucode range ({ucode_offset_bytes}+{ucode_size_bytes}) exceeds file ({actual_size})"
        )

    info = {
        "filename": name,
        "file_size_bytes": actual_size,
        "sha256": hashlib.sha256(data).hexdigest(),
        "common_header": {
            "size_bytes": size_bytes,
            "header_size_bytes": header_size_bytes,
            "header_version": f"{hdr_major}.{hdr_minor}",
            "header_version_major": hdr_major,
            "header_version_minor": hdr_minor,
            "ip_version": f"{ip_major}.{ip_minor}",
            "ip_version_major": ip_major,
            "ip_version_minor": ip_minor,
            "ucode_version": ucode_version,
            "ucode_version_hex": f"0x{ucode_version:08x}",
            "ucode_size_bytes": ucode_size_bytes,
            "ucode_array_offset_bytes": ucode_offset_bytes,
            # Recorded for reference only. It is NOT verified here: the field is the PSP-side
            # CRC of the microcode payload, not a plain zlib CRC of the file, so checking it
            # would produce false failures. Integrity is established by the SHA-256 in this
            # manifest, which `rdna4ctl verify-fw` checks.
            "crc32": f"0x{crc32_val:08x}",
        },
        "header_valid": len(checks) == 0,
        "warnings": checks,
    }

    # Parse extra fields for PSP v2.0 / TA v2.0 container headers when applicable
    if ("psp_" in name) and hdr_major == 2 and len(data) >= COMMON_HDR_SIZE + 4:
        bin_count = struct.unpack_from("<I", data, COMMON_HDR_SIZE)[0]
        if bin_count <= 32 and COMMON_HDR_SIZE + 4 + bin_count * 16 <= header_size_bytes:
            sub_bins = []
            off = COMMON_HDR_SIZE + (8 if hdr_minor == 1 else 4)
            for _ in range(bin_count):
                if off + 16 > len(data):
                    break
                ft, fv, fo, fs = struct.unpack_from("<IIII", data, off)
                sub_bins.append(
                    {
                        "fw_type": ft,
                        "fw_version": f"0x{fv:08x}",
                        "offset_bytes": fo,
                        "size_bytes": fs,
                    }
                )
                off += 16
            info["psp_sub_bins"] = sub_bins

    return info


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "firmware" / "navi44"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Target directory: {out_dir}")

    # 1. Fetch LICENSE.amdgpu (upstream linux-firmware moved licenses under LICENSES/)
    lic_data, lic_url = download_bytes(["LICENSES/LICENSE.amdgpu", "LICENSE.amdgpu"])
    lic_path = out_dir / "LICENSE.amdgpu"
    lic_path.write_bytes(lic_data)
    lic_sha256 = hashlib.sha256(lic_data).hexdigest()
    print(f"[OK] LICENSE.amdgpu ({len(lic_data)} bytes) <- {lic_url}")

    # 2. Fetch and verify each firmware blob
    entries = []
    failed = 0
    for fw_name in FIRMWARE_FILES:
        dst = out_dir / fw_name
        try:
            data, src_url = download_bytes([f"amdgpu/{fw_name}"])
            dst.write_bytes(data)
            parsed = parse_common_header(fw_name, data)
            parsed["source_url"] = src_url
            entries.append(parsed)
            hdr = parsed["common_header"]
            status = "OK" if parsed["header_valid"] else "WARN"
            print(
                f"[{status:4s}] {fw_name:24s} size={parsed['file_size_bytes']:7d} "
                f"hdr_v={hdr['header_version']:4s} ip={hdr['ip_version']:5s} "
                f"ucode_ver={hdr['ucode_version_hex']} ucode_sz={hdr['ucode_size_bytes']:7d}"
            )
            if parsed["warnings"]:
                print(f"       warnings: {parsed['warnings']}")
        except Exception as exc:
            print(f"[FAIL] {fw_name}: {exc}", file=sys.stderr)
            failed += 1

    manifest = {
        "target": "AMD Radeon RX 9060 XT 16GB (Navi 44 / GFX1200 / RDNA 4)",
        "license_file": "LICENSE.amdgpu",
        "license_sha256": lic_sha256,
        "license_source_url": lic_url,
        "firmware_count": len(entries),
        "firmware": entries,
    }

    manifest_path = out_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {manifest_path} ({len(entries)} firmware blobs, {failed} failures)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
