// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) 2026 RDNA4intosh Contributors
//
// Parser for Apple .metallib containers (MTLB and universal FAT Mach-O wrappers),
// raw AIR LLVM bitcode, and LLVM IR text.

pub enum AirPayload<'a> {
    Bitcode(&'a [u8]),
    LlvmIrText(&'a str),
}

struct MetallibFunc {
    name: String,
    func_type: u8, // 0=vertex, 1=fragment, 2=kernel
    bitcode_off: usize,
    bitcode_size: usize,
}

fn rd16_le(d: &[u8], off: usize) -> Option<u16> {
    let b: [u8; 2] = d.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(b))
}

fn rd32_le(d: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = d.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

fn rd64_le(d: &[u8], off: usize) -> Option<u64> {
    let b: [u8; 8] = d.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(b))
}

fn rd32_be(d: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = d.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(b))
}

fn rd64_be(d: &[u8], off: usize) -> Option<u64> {
    let b: [u8; 8] = d.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_be_bytes(b))
}

pub fn is_llvm_bitcode(d: &[u8]) -> bool {
    if d.len() < 4 {
        return false;
    }
    let plain = d[0] == b'B' && d[1] == b'C' && d[2] == 0xC0 && d[3] == 0xDE;
    let wrapped = d[0] == 0xDE && d[1] == 0xC0 && d[2] == 0x17 && d[3] == 0x0B;
    plain || wrapped
}

/// Unwrap an Apple universal/fat Mach-O binary (e.g. serialized MTLDynamicLibrary)
/// to locate the embedded `MTLB` slice if present.
fn unwrap_fat_metallib(d: &[u8]) -> Option<&[u8]> {
    if d.len() < 8 {
        return None;
    }
    let magic = rd32_be(d, 0)?;
    // 0xCAFEBABE = FAT_MAGIC, 0xCBFEBABE = Apple Metal fat universal binary
    if magic == 0xCAFE_BABE || magic == 0xCBFE_BABE {
        let narch = rd32_be(d, 4)? as usize;
        for i in 0..narch.min(64) {
            let base = 8 + i * 20;
            // A truncated or inconsistent arch entry must not abort the whole scan: skip it and
            // keep looking for a well-formed MTLB slice in the remaining entries.
            let Some(off) = rd32_be(d, base + 8).map(|v| v as usize) else { continue };
            let Some(sz) = rd32_be(d, base + 12).map(|v| v as usize) else { continue };
            let Some(end) = off.checked_add(sz) else { continue };
            if let Some(slice) = d.get(off..end) {
                if slice.starts_with(b"MTLB") {
                    return Some(slice);
                }
            }
        }
    } else if magic == 0xCAFE_BABF || magic == 0xCBFE_BABF {
        let narch = rd32_be(d, 4)? as usize;
        for i in 0..narch.min(64) {
            let base = 8 + i * 32;
            let Some(off) = rd64_be(d, base + 8).map(|v| v as usize) else { continue };
            let Some(sz) = rd64_be(d, base + 16).map(|v| v as usize) else { continue };
            let Some(end) = off.checked_add(sz) else { continue };
            if let Some(slice) = d.get(off..end) {
                if slice.starts_with(b"MTLB") {
                    return Some(slice);
                }
            }
        }
    }
    None
}

fn parse_mtlb_functions(d: &[u8]) -> Result<Vec<MetallibFunc>, String> {
    if d.len() < 0x58 || !d.starts_with(b"MTLB") {
        return Err("invalid MTLB header".to_string());
    }
    let fl_off = rd64_le(d, 0x18).ok_or("truncated MTLB fl_off")? as usize;
    let fl_size = rd64_le(d, 0x20).ok_or("truncated MTLB fl_size")? as usize;
    let bc_off = rd64_le(d, 0x48).ok_or("truncated MTLB bc_off")? as usize;
    let bc_size = rd64_le(d, 0x50).ok_or("truncated MTLB bc_size")? as usize;

    if fl_off > d.len()
        || fl_size > d.len().saturating_sub(fl_off)
        || bc_off > d.len()
        || bc_size > d.len().saturating_sub(bc_off)
        || fl_off.checked_add(4).map_or(true, |end| end > d.len())
    {
        return Err("MTLB section bounds exceed buffer".to_string());
    }

    let cnt = rd32_le(d, fl_off).ok_or("truncated MTLB function count")? as usize;
    let mut pos = fl_off + 4;
    let fl_end = pos.saturating_add(fl_size).min(d.len());
    let mut funcs = Vec::with_capacity(cnt.min(256));

    for _ in 0..cnt {
        if pos + 4 > fl_end {
            break;
        }
        let sz = rd32_le(d, pos).ok_or("truncated MTLB entry size")? as usize;
        let Some(rec_end) = pos.checked_add(sz) else {
            return Err("corrupt MTLB function record size".to_string());
        };
        if sz < 8 || rec_end > fl_end {
            return Err("corrupt MTLB function record size".to_string());
        }
        let mut q = pos + 4;
        let mut name = String::new();
        let mut func_type = 0u8;
        let mut offt2 = None;
        let mut mdsz = None;

        while q + 4 <= rec_end {
            let tag = &d[q..q + 4];
            if tag == b"ENDT" {
                break;
            }
            if q + 6 > rec_end {
                return Err("truncated MTLB tag header".to_string());
            }
            let len = rd16_le(d, q + 4).ok_or("truncated MTLB tag length")? as usize;
            let data_start = q + 6;
            let Some(data_end) = data_start.checked_add(len) else {
                return Err("MTLB tag payload exceeds record".to_string());
            };
            if data_end > rec_end {
                return Err("MTLB tag payload exceeds record".to_string());
            }
            let payload = &d[data_start..data_end];
            if tag == b"NAME" {
                let trimmed = payload.split(|&b| b == 0).next().unwrap_or(payload);
                name = String::from_utf8_lossy(trimmed).into_owned();
            } else if tag == b"TYPE" && !payload.is_empty() {
                func_type = payload[0];
            } else if tag == b"OFFT" && payload.len() >= 24 {
                offt2 = rd64_le(payload, 16);
            } else if tag == b"MDSZ" && payload.len() >= 8 {
                mdsz = rd64_le(payload, 0);
            }
            q = data_end;
        }

        if let (Some(rel_bc_off), Some(bc_len)) = (offt2, mdsz) {
            if let (Ok(rel_off), Ok(abs_len)) =
                (usize::try_from(rel_bc_off), usize::try_from(bc_len))
            {
                if let Some(abs_off) = bc_off.checked_add(rel_off) {
                    if let Some(abs_end) = abs_off.checked_add(abs_len) {
                        if abs_end <= d.len() && is_llvm_bitcode(&d[abs_off..abs_end]) {
                            funcs.push(MetallibFunc {
                                name,
                                func_type,
                                bitcode_off: abs_off,
                                bitcode_size: abs_len,
                            });
                        }
                    }
                }
            }
        }
        pos = rec_end;
    }

    if funcs.is_empty() {
        return Err("no valid AIR bitcode functions found in MTLB".to_string());
    }
    Ok(funcs)
}

fn expected_mtlb_type(stage: u32) -> Option<u8> {
    match stage {
        0 => Some(2),     // RDNA4_AIR_STAGE_COMPUTE -> kernel
        1 | 4 => Some(0), // RDNA4_AIR_STAGE_VERTEX / TESS_EVL -> vertex
        2 => Some(1),     // RDNA4_AIR_STAGE_FRAGMENT -> fragment
        _ => None,
    }
}

pub fn extract_air_payload<'a>(
    data: &'a [u8],
    entry_name: Option<&str>,
    stage: u32,
) -> Result<(AirPayload<'a>, Option<String>), String> {
    if data.len() < 4 {
        return Err("AIR input buffer too small".to_string());
    }

    // 1. Universal/fat Mach-O wrapping an MTLB container
    if let Some(mtlb) = unwrap_fat_metallib(data) {
        return select_from_mtlb(mtlb, entry_name, stage);
    }

    // 2. Direct MTLB container (.metallib)
    if data.starts_with(b"MTLB") {
        return select_from_mtlb(data, entry_name, stage);
    }

    // 3. Raw LLVM bitcode (plain BC\xC0\xDE or bitcode wrapper \xDE\xC0\x17\x0B)
    if is_llvm_bitcode(data) {
        return Ok((
            AirPayload::Bitcode(data),
            entry_name.filter(|s| !s.is_empty()).map(str::to_owned),
        ));
    }

    // 4. Raw LLVM IR text (.ll) — strip trailing NULs from C string buffers
    if let Ok(raw_text) = std::str::from_utf8(data) {
        let text = raw_text.trim_end_matches('\0');
        if text.contains("define ") || text.contains("target ") || text.contains("!air.") {
            return Ok((
                AirPayload::LlvmIrText(text),
                entry_name.filter(|s| !s.is_empty()).map(str::to_owned),
            ));
        }
    }

    Err("unrecognized AIR input format (expected .metallib, LLVM bitcode, or LLVM IR text)"
        .to_string())
}

fn select_from_mtlb<'a>(
    mtlb: &'a [u8],
    entry_name: Option<&str>,
    stage: u32,
) -> Result<(AirPayload<'a>, Option<String>), String> {
    let funcs = parse_mtlb_functions(mtlb)?;
    let chosen = if let Some(req) = entry_name.filter(|s| !s.is_empty()) {
        funcs
            .iter()
            .find(|f| f.name == req)
            .ok_or_else(|| format!("entry point '{req}' not found in .metallib"))?
    } else if let Some(want_type) = expected_mtlb_type(stage) {
        funcs
            .iter()
            .find(|f| f.func_type == want_type)
            .unwrap_or(&funcs[0])
    } else {
        &funcs[0]
    };

    let bc = &mtlb[chosen.bitcode_off..chosen.bitcode_off + chosen.bitcode_size];
    Ok((AirPayload::Bitcode(bc), Some(chosen.name.clone())))
}
