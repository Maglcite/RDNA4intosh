// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) 2026 RDNA4intosh Contributors
//
// Lightweight SPIR-V binary inspector to extract capabilities, atomics,
// execution model, local size, push constant size, and vertex input types
// directly from the emitted SPIR-V word stream.

use std::collections::HashMap;

pub const SCALAR_FLOAT: u32 = 0;
pub const SCALAR_UINT: u32 = 1;
pub const SCALAR_SINT: u32 = 2;
pub const SCALAR_HALF: u32 = 3;

#[derive(Clone, Copy, Debug)]
pub struct SpvVertexInput {
    pub location: u32,
    pub scalar_type: u32,
    pub components: u32,
}

#[derive(Default, Debug)]
pub struct SpvInspection {
    pub entry_name: Option<String>,
    pub exec_model: Option<u32>,
    pub local_size: [u32; 3],
    pub push_const_size: u32,
    pub uses_int64: bool,
    pub uses_atomics: bool,
    pub vertex_inputs: Vec<SpvVertexInput>,
}

#[derive(Clone, Debug)]
enum SpvType {
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { elem: u32, count: u32 },
    Matrix { col: u32, cols: u32 },
    Array { elem: u32, len_id: u32 },
    Struct { members: Vec<u32> },
    Pointer { pointee: u32 },
}

fn read_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn type_size_bytes(
    ty_id: u32,
    types: &HashMap<u32, SpvType>,
    consts: &HashMap<u32, u32>,
    member_offsets: &HashMap<(u32, u32), u32>,
    array_strides: &HashMap<u32, u32>,
    depth: u32,
) -> u32 {
    if depth > 16 {
        return 0;
    }
    match types.get(&ty_id) {
        Some(SpvType::Int { width, .. }) | Some(SpvType::Float { width }) => {
            width.saturating_add(7) / 8
        }
        Some(SpvType::Vector { elem, count }) => {
            type_size_bytes(*elem, types, consts, member_offsets, array_strides, depth + 1)
                .saturating_mul(*count)
        }
        Some(SpvType::Matrix { col, cols }) => {
            type_size_bytes(*col, types, consts, member_offsets, array_strides, depth + 1)
                .saturating_mul(*cols)
        }
        Some(SpvType::Array { elem, len_id }) => {
            let elem_sz =
                type_size_bytes(*elem, types, consts, member_offsets, array_strides, depth + 1);
            let stride = array_strides.get(&ty_id).copied().unwrap_or(elem_sz);
            let len = consts.get(len_id).copied().unwrap_or(1);
            stride.saturating_mul(len)
        }
        Some(SpvType::Struct { members }) => {
            let mut max_end = 0u32;
            let mut running = 0u32;
            for (idx, &m_ty) in members.iter().enumerate() {
                let m_sz =
                    type_size_bytes(m_ty, types, consts, member_offsets, array_strides, depth + 1);
                let off = member_offsets
                    .get(&(ty_id, idx as u32))
                    .copied()
                    .unwrap_or(running);
                let end = off.saturating_add(m_sz);
                if end > max_end {
                    max_end = end;
                }
                running = end;
            }
            // Align to 4 bytes without overflowing u32
            max_end.saturating_add(3) & !3
        }
        _ => 0,
    }
}

fn scalar_from_type(ty_id: u32, types: &HashMap<u32, SpvType>) -> Option<(u32, u32)> {
    scalar_from_type_at_depth(ty_id, types, 0)
}

/// Depth-bounded like `type_size_bytes`: a self-referential `OpTypeVector` in a malformed module
/// would otherwise recurse forever.
fn scalar_from_type_at_depth(
    ty_id: u32,
    types: &HashMap<u32, SpvType>,
    depth: u32,
) -> Option<(u32, u32)> {
    if depth > 16 {
        return None;
    }
    match types.get(&ty_id)? {
        SpvType::Float { width } => {
            let st = if *width <= 16 { SCALAR_HALF } else { SCALAR_FLOAT };
            Some((st, 1))
        }
        SpvType::Int { signed, .. } => {
            let st = if *signed { SCALAR_SINT } else { SCALAR_UINT };
            Some((st, 1))
        }
        SpvType::Vector { elem, count } => {
            let (st, _) = scalar_from_type_at_depth(*elem, types, depth + 1)?;
            Some((st, (*count).clamp(1, 4)))
        }
        _ => None,
    }
}

pub fn inspect_spirv(words: &[u32]) -> SpvInspection {
    let mut info = SpvInspection::default();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return info;
    }

    let mut types: HashMap<u32, SpvType> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut var_locations: HashMap<u32, u32> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut array_strides: HashMap<u32, u32> = HashMap::new();
    let mut local_size_ids: Option<[u32; 3]> = None;
    let mut variables: Vec<(u32, u32, u32)> = Vec::new(); // (type_id, var_id, storage_class)

    let mut idx = 5usize;
    while idx < words.len() {
        let header = words[idx];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        let ops = &words[idx + 1..idx + wc];
        match op {
            // OpCapability
            17 if !ops.is_empty() => {
                if matches!(ops[0], 11 | 12) {
                    // Capability::Int64 (11) | Capability::Int64Atomics (12)
                    info.uses_int64 = true;
                }
            }
            // OpEntryPoint
            15 if ops.len() >= 3 => {
                info.exec_model = Some(ops[0]);
                info.entry_name = Some(read_spv_string(&ops[2..]));
            }
            // OpExecutionMode
            16 if ops.len() >= 5 => {
                if ops[1] == 17 {
                    // ExecutionMode::LocalSize
                    info.local_size = [ops[2], ops[3], ops[4]];
                }
            }
            // OpExecutionModeId
            331 if ops.len() >= 5 => {
                if ops[1] == 38 {
                    // ExecutionMode::LocalSizeId
                    local_size_ids = Some([ops[2], ops[3], ops[4]]);
                }
            }
            // OpDecorate
            71 if ops.len() >= 3 => {
                if ops[1] == 30 {
                    // Decoration::Location
                    var_locations.insert(ops[0], ops[2]);
                } else if ops[1] == 6 {
                    // Decoration::ArrayStride
                    array_strides.insert(ops[0], ops[2]);
                }
            }
            // OpMemberDecorate
            72 if ops.len() >= 4 => {
                if ops[2] == 35 {
                    // Decoration::Offset
                    member_offsets.insert((ops[0], ops[1]), ops[3]);
                }
            }
            // OpTypeInt
            21 if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    SpvType::Int {
                        width: ops[1],
                        signed: ops[2] != 0,
                    },
                );
            }
            // OpTypeFloat
            22 if ops.len() >= 2 => {
                types.insert(ops[0], SpvType::Float { width: ops[1] });
            }
            // OpTypeVector
            23 if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    SpvType::Vector {
                        elem: ops[1],
                        count: ops[2],
                    },
                );
            }
            // OpTypeMatrix
            24 if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    SpvType::Matrix {
                        col: ops[1],
                        cols: ops[2],
                    },
                );
            }
            // OpTypeArray
            28 if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    SpvType::Array {
                        elem: ops[1],
                        len_id: ops[2],
                    },
                );
            }
            // OpTypeStruct
            30 if !ops.is_empty() => {
                types.insert(
                    ops[0],
                    SpvType::Struct {
                        members: ops[1..].to_vec(),
                    },
                );
            }
            // OpTypePointer
            32 if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    SpvType::Pointer {
                        pointee: ops[2],
                    },
                );
            }
            // OpConstant (scalar integer constants for array lengths / LocalSizeId)
            43 if ops.len() >= 3 => {
                if matches!(types.get(&ops[0]), Some(SpvType::Int { .. })) {
                    consts.insert(ops[1], ops[2]);
                }
            }
            // OpVariable
            59 if ops.len() >= 3 => {
                variables.push((ops[0], ops[1], ops[2]));
            }
            // Atomic instructions:
            // 227..=242 = OpAtomicLoad..OpAtomicXor (243=OpPhi, 244=OpLoopMerge are NOT atomic!)
            // 318 = OpAtomicFlagTestAndSet, 319 = OpAtomicFlagClear
            // 5614 = OpAtomicFMinEXT, 5615 = OpAtomicFMaxEXT, 6035 = OpAtomicFAddEXT
            227..=242 | 318 | 319 | 5614 | 5615 | 6035 => {
                info.uses_atomics = true;
            }
            _ => {}
        }
        idx += wc;
    }

    if info.local_size == [0, 0, 0] {
        if let Some([lx, ly, lz]) = local_size_ids {
            let x = consts.get(&lx).copied().unwrap_or(0);
            let y = consts.get(&ly).copied().unwrap_or(0);
            let z = consts.get(&lz).copied().unwrap_or(0);
            if x > 0 && y > 0 && z > 0 {
                info.local_size = [x, y, z];
            }
        }
    }

    for (ptr_ty_id, var_id, storage_class) in variables {
        let Some(SpvType::Pointer { pointee }) = types.get(&ptr_ty_id) else {
            continue;
        };
        if storage_class == 9 {
            // StorageClass::PushConstant
            let sz = type_size_bytes(
                *pointee,
                &types,
                &consts,
                &member_offsets,
                &array_strides,
                0,
            );
            if sz > info.push_const_size {
                info.push_const_size = sz;
            }
        } else if storage_class == 1 {
            // StorageClass::Input
            if let Some(&loc) = var_locations.get(&var_id) {
                if let Some((scalar_type, components)) = scalar_from_type(*pointee, &types) {
                    info.vertex_inputs.push(SpvVertexInput {
                        location: loc,
                        scalar_type,
                        components,
                    });
                }
            }
        }
    }

    info.vertex_inputs.sort_by_key(|v| v.location);
    info
}
