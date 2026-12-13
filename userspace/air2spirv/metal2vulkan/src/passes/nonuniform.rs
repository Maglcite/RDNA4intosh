//! Metal argument buffers hold texture and sampler arrays that a shader may index with a per-thread value
//! (`args.tex[gid & 3]`). Metal needs no annotation for that; Vulkan does: without `NonUniform` the driver may assume
//! the index is the same in every lane and read lane 0's descriptor for all of them (RADV/ACO does exactly that).
//! This pass marks every access chain into a UniformConstant array of images, samplers or sampled images whose
//! index is not a module-scope constant, the index, the loaded descriptor and the images made from it, and declares
//! the matching capabilities. Kill switch: N48X_NONONUNIFORM=1.

use crate::fxhash::{HashMap, HashSet};
use crate::spirv_module::{Instruction, Module, Operand};
use spirv::{Capability, Decoration, Dim, Op, StorageClass, Word};

fn is_dynamically_uniform_index(
    id: Word,
    const_defs: &HashMap<Word, &Instruction>,
    uniform_vars: &HashSet<Word>,
    fn_defs: &HashMap<Word, &Instruction>,
    depth: u32,
) -> bool {
    if depth > 8 {
        return false;
    }
    if const_defs.contains_key(&id) {
        return true;
    }
    let Some(inst) = fn_defs.get(&id) else {
        return false;
    };
    match inst.class.opcode {
        Op::BitwiseAnd
        | Op::ShiftRightLogical
        | Op::ShiftRightArithmetic
        | Op::ShiftLeftLogical
        | Op::BitwiseOr
        | Op::BitwiseXor
        | Op::IAdd
        | Op::ISub
        | Op::IMul
        | Op::Bitcast
        | Op::CopyObject
        | Op::UConvert
        | Op::SConvert
        | Op::CompositeExtract => {
            let mut saw_id = false;
            for op in &inst.operands {
                if let Operand::IdRef(ref_id) = *op {
                    saw_id = true;
                    if !is_dynamically_uniform_index(
                        ref_id,
                        const_defs,
                        uniform_vars,
                        fn_defs,
                        depth + 1,
                    ) {
                        return false;
                    }
                }
            }
            saw_id
        }
        Op::Load => {
            let Some(Operand::IdRef(ptr_id)) = inst.operands.first() else {
                return false;
            };
            let Some(ptr_inst) = fn_defs.get(ptr_id) else {
                return false;
            };
            if !matches!(
                ptr_inst.class.opcode,
                Op::AccessChain | Op::InBoundsAccessChain
            ) {
                return false;
            }
            let Some(Operand::IdRef(base)) = ptr_inst.operands.first() else {
                return false;
            };
            if !uniform_vars.contains(base) {
                return false;
            }
            ptr_inst.operands[1..]
                .iter()
                .all(|op| matches!(op, Operand::IdRef(idx) if const_defs.contains_key(idx)))
        }
        _ => false,
    }
}

/// Returns the number of ids decorated.
pub(crate) fn decorate_nonuniform_descriptor_array_indexing(module: &mut Module) -> usize {
    if std::env::var_os("N48X_NONONUNIFORM").is_some() {
        return 0;
    }
    let mut defs: HashMap<Word, &Instruction> = HashMap::default();
    for inst in &module.types_global_values {
        if let Some(id) = inst.result_id {
            defs.insert(id, inst);
        }
    }
    // Collect variables whose constant-index loads are provably dynamically uniform:
    // PushConstant, Uniform (UBO), and metal2vulkan's buffer_address_table (Binding 640).
    let mut binding_of: HashMap<Word, u32> = HashMap::default();
    for a in &module.annotations {
        if a.class.opcode == Op::Decorate {
            if let (
                Some(Operand::IdRef(id)),
                Some(Operand::Decoration(Decoration::Binding)),
                Some(Operand::LiteralBit32(b)),
            ) = (a.operands.first(), a.operands.get(1), a.operands.get(2))
            {
                binding_of.insert(*id, *b);
            }
        }
    }
    let mut uniform_vars: HashSet<Word> = HashSet::default();
    for inst in &module.types_global_values {
        if inst.class.opcode != Op::Variable {
            continue;
        }
        let Some(var) = inst.result_id else {
            continue;
        };
        let sc = inst.operands.first();
        if matches!(
            sc,
            Some(Operand::StorageClass(
                StorageClass::Uniform | StorageClass::PushConstant
            ))
        ) || binding_of.get(&var) == Some(&640)
        {
            uniform_vars.insert(var);
        }
    }
    let fn_defs: HashMap<Word, &Instruction> = module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instructions.iter())
        .filter_map(|inst| inst.result_id.map(|id| (id, inst)))
        .collect();
    // Descriptor kind of an array element type: None = not a descriptor.
    let kind_of = |elem: Word| -> Option<Capability> {
        let def = defs.get(&elem)?;
        match def.class.opcode {
            Op::TypeSampler | Op::TypeSampledImage => Some(Capability::SampledImageArrayNonUniformIndexing),
            Op::TypeImage => {
                let dim = match def.operands.get(1) {
                    Some(Operand::Dim(d)) => *d,
                    _ => return None,
                };
                let sampled = match def.operands.get(5) {
                    Some(Operand::LiteralBit32(s)) => *s,
                    _ => 1,
                };
                Some(match (dim == Dim::DimBuffer, sampled) {
                    (false, 2) => Capability::StorageImageArrayNonUniformIndexing,
                    (true, 2) => Capability::StorageTexelBufferArrayNonUniformIndexing,
                    (true, _) => Capability::UniformTexelBufferArrayNonUniformIndexing,
                    _ => Capability::SampledImageArrayNonUniformIndexing,
                })
            }
            _ => None,
        }
    };
    // Variables: UniformConstant pointers to arrays of descriptors -> capability of the element kind.
    let mut arrays: HashMap<Word, Capability> = HashMap::default();
    for inst in &module.types_global_values {
        if inst.class.opcode != Op::Variable {
            continue;
        }
        let (Some(var), Some(ptr_ty)) = (inst.result_id, inst.result_type) else {
            continue;
        };
        if inst.operands.first() != Some(&Operand::StorageClass(StorageClass::UniformConstant)) {
            continue;
        }
        let Some(ptr) = defs.get(&ptr_ty) else { continue };
        let pointee = match (ptr.class.opcode, ptr.operands.get(1)) {
            (Op::TypePointer, Some(Operand::IdRef(p))) => *p,
            _ => continue,
        };
        let Some(arr) = defs.get(&pointee) else { continue };
        let elem = match (arr.class.opcode, arr.operands.first()) {
            (Op::TypeArray | Op::TypeRuntimeArray, Some(Operand::IdRef(e))) => *e,
            _ => continue,
        };
        if let Some(cap) = kind_of(elem) {
            arrays.insert(var, cap);
        }
    }
    if arrays.is_empty() {
        return 0;
    }
    let mut chains: HashSet<Word> = HashSet::default();
    let mut marked: HashSet<Word> = HashSet::default();
    let mut caps: HashSet<Capability> = HashSet::default();
    loop {
        let before = marked.len() + chains.len();
        for function in &module.functions {
            for block in &function.blocks {
                for inst in &block.instructions {
                    let Some(result) = inst.result_id else { continue };
                    let first = match inst.operands.first() {
                        Some(Operand::IdRef(id)) => *id,
                        _ => continue,
                    };
                    match inst.class.opcode {
                        Op::AccessChain | Op::InBoundsAccessChain => {
                            let Some(cap) = arrays.get(&first) else { continue };
                            let Some(Operand::IdRef(index)) = inst.operands.get(1) else {
                                continue;
                            };
                            // Skip provably dynamically uniform indices (constants, spec constants,
                            // constant-index loads from UBO / PushConstant / buffer_address_table).
                            if is_dynamically_uniform_index(*index, &defs, &uniform_vars, &fn_defs, 0)
                            {
                                continue;
                            }
                            caps.insert(*cap);
                            chains.insert(result);
                            marked.insert(result);
                            marked.insert(*index);
                        }
                        Op::Load if chains.contains(&first) => {
                            marked.insert(result);
                        }
                        Op::SampledImage | Op::CopyObject | Op::Image if marked.contains(&first) => {
                            marked.insert(result);
                        }
                        Op::SampledImage => {
                            // The sampler half may be the non-uniform one.
                            if let Some(Operand::IdRef(s)) = inst.operands.get(1) {
                                if marked.contains(s) {
                                    marked.insert(result);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if marked.len() + chains.len() == before {
            break;
        }
    }
    if marked.is_empty() {
        return 0;
    }
    let already: HashSet<Word> = module
        .annotations
        .iter()
        .filter(|a| {
            a.class.opcode == Op::Decorate
                && a.operands.get(1) == Some(&Operand::Decoration(Decoration::NonUniform))
        })
        .filter_map(|a| match a.operands.first() {
            Some(Operand::IdRef(id)) => Some(*id),
            _ => None,
        })
        .collect();
    let mut ids: Vec<Word> = marked.into_iter().filter(|id| !already.contains(id)).collect();
    ids.sort_unstable();
    let count = ids.len();
    for id in ids {
        module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![Operand::IdRef(id), Operand::Decoration(Decoration::NonUniform)],
        ));
    }
    let present: HashSet<Capability> = module
        .capabilities
        .iter()
        .filter_map(|c| match c.operands.first() {
            Some(Operand::Capability(cap)) => Some(*cap),
            _ => None,
        })
        .collect();
    let mut caps: Vec<Capability> = caps.into_iter().collect();
    caps.sort_unstable_by_key(|c| *c as u32);
    for cap in caps {
        if !present.contains(&cap) {
            module.capabilities.push(Instruction::new(
                Op::Capability,
                None,
                None,
                vec![Operand::Capability(cap)],
            ));
        }
    }
    let ext = "SPV_EXT_descriptor_indexing".to_string();
    if !module
        .extensions
        .iter()
        .any(|i| i.operands.first() == Some(&Operand::LiteralString(ext.clone())))
    {
        module.extensions.push(Instruction::new(
            Op::Extension,
            None,
            None,
            vec![Operand::LiteralString(ext)],
        ));
    }
    count
}
