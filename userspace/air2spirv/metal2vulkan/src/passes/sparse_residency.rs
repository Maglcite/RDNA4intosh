//! Metal's `sparse_sample` / `sparse_read` / `sparse_gather` use the ordinary `air.sample_*` / `air.read_*` calls,
//! whose result is `{ color, i8 }`: bit 0 of the byte is set when the texels touched were NOT resident. The lowering
//! fills that byte with OpUndef (every texture was resident before placement sparse textures existed). This pass finds
//! the structs whose byte is actually read and turns the image op that made the color into its SPIR-V sparse form,
//! feeding the byte from OpImageSparseTexelsResident (resident -> 0, not resident -> 1). Shaders that never look at
//! the byte keep their plain image ops. Kill switch: N48X_NOSPARSE=1.

use crate::fxhash::{HashMap, HashSet};
use crate::spirv_module::{Instruction, Module, Operand};
use spirv::{Capability, Op, Word};

fn sparse_op(op: Op) -> Option<Op> {
    Some(match op {
        Op::ImageSampleImplicitLod => Op::ImageSparseSampleImplicitLod,
        Op::ImageSampleExplicitLod => Op::ImageSparseSampleExplicitLod,
        Op::ImageSampleDrefImplicitLod => Op::ImageSparseSampleDrefImplicitLod,
        Op::ImageSampleDrefExplicitLod => Op::ImageSparseSampleDrefExplicitLod,
        Op::ImageFetch => Op::ImageSparseFetch,
        Op::ImageGather => Op::ImageSparseGather,
        Op::ImageDrefGather => Op::ImageSparseDrefGather,
        Op::ImageRead => Op::ImageSparseRead,
        _ => return None,
    })
}

fn id_operand(inst: &Instruction, i: usize) -> Option<Word> {
    match inst.operands.get(i) {
        Some(Operand::IdRef(id)) => Some(*id),
        _ => None,
    }
}

struct Edit {
    block: usize,
    image_at: usize,
    construct_at: usize,
}

/// Returns the number of image ops turned into sparse ops.
pub(crate) fn lower_sparse_residency(module: &mut Module) -> usize {
    if std::env::var_os("N48X_NOSPARSE").is_some() {
        return 0;
    }
    let mut int8_types: HashSet<Word> = HashSet::default();
    let mut struct_members: HashMap<Word, Vec<Word>> = HashMap::default();
    let mut global_undef8: HashSet<Word> = HashSet::default();
    for inst in &module.types_global_values {
        let Some(id) = inst.result_id else { continue };
        match inst.class.opcode {
            Op::TypeInt if inst.operands.first() == Some(&Operand::LiteralBit32(8)) => {
                int8_types.insert(id);
            }
            Op::TypeStruct => {
                let members = inst
                    .operands
                    .iter()
                    .filter_map(|o| match o {
                        Operand::IdRef(m) => Some(*m),
                        _ => None,
                    })
                    .collect();
                struct_members.insert(id, members);
            }
            _ => {}
        }
    }
    for inst in &module.types_global_values {
        if inst.class.opcode == Op::Undef
            && inst.result_type.is_some_and(|t| int8_types.contains(&t))
        {
            if let Some(id) = inst.result_id {
                global_undef8.insert(id);
            }
        }
    }
    if int8_types.is_empty() {
        return 0;
    }

    // Find the edits first (read-only), then make the types, then rewrite.
    let mut per_function: Vec<Vec<Edit>> = Vec::new();
    let mut total = 0usize;
    for func in &module.functions {
        let mut edits = Vec::new();
        let mut where_def: HashMap<Word, (usize, usize)> = HashMap::default();
        let mut local_undef8: HashSet<Word> = HashSet::default();
        // Structs whose residency byte is read: extract index 1, or any use other than extract index 0.
        let mut byte_read: HashSet<Word> = HashSet::default();
        let mut forwards: HashMap<Word, Vec<Word>> = HashMap::default();
        for (b, block) in func.blocks.iter().enumerate() {
            for (i, inst) in block.instructions.iter().enumerate() {
                if let Some(id) = inst.result_id {
                    where_def.insert(id, (b, i));
                    if inst.class.opcode == Op::Undef
                        && inst.result_type.is_some_and(|t| int8_types.contains(&t))
                    {
                        local_undef8.insert(id);
                    }
                }
                let extract_zero = inst.class.opcode == Op::CompositeExtract
                    && inst.operands.len() == 2
                    && inst.operands[1] == Operand::LiteralBit32(0);
                if extract_zero {
                    continue;
                }
                let ids = inst.operands.iter().filter_map(|o| match o {
                    Operand::IdRef(id) => Some(*id),
                    _ => None,
                });
                // Select / Phi / CopyObject only pass the struct on: their result decides.
                match (inst.class.opcode, inst.result_id) {
                    (Op::Select | Op::Phi | Op::CopyObject, Some(r)) => {
                        forwards.entry(r).or_default().extend(ids);
                    }
                    _ => byte_read.extend(ids),
                }
            }
        }
        let mut work: Vec<Word> = byte_read.iter().copied().collect();
        while let Some(id) = work.pop() {
            if let Some(srcs) = forwards.get(&id) {
                for s in srcs {
                    if byte_read.insert(*s) {
                        work.push(*s);
                    }
                }
            }
        }
        let mut used_images: HashSet<(usize, usize)> = HashSet::default();
        for (b, block) in func.blocks.iter().enumerate() {
            for (i, inst) in block.instructions.iter().enumerate() {
                if inst.class.opcode != Op::CompositeConstruct || inst.operands.len() != 2 {
                    continue;
                }
                let (Some(res), Some(rty)) = (inst.result_id, inst.result_type) else {
                    continue;
                };
                if !byte_read.contains(&res) {
                    continue;
                }
                let Some(members) = struct_members.get(&rty) else { continue };
                if members.len() != 2 || !int8_types.contains(&members[1]) {
                    continue;
                }
                let Some(byte) = id_operand(inst, 1) else { continue };
                if !local_undef8.contains(&byte) && !global_undef8.contains(&byte) {
                    continue;
                }
                // Walk the color back to the image op that made it, inside this block.
                let mut c = match id_operand(inst, 0) {
                    Some(c) => c,
                    None => continue,
                };
                let mut found = None;
                for _ in 0..8 {
                    let Some(&(db, di)) = where_def.get(&c) else { break };
                    if db != b || di >= i {
                        break;
                    }
                    let def = &block.instructions[di];
                    if sparse_op(def.class.opcode).is_some() {
                        found = Some(di);
                        break;
                    }
                    let next = match def.class.opcode {
                        Op::FConvert | Op::Bitcast | Op::CopyObject | Op::UConvert | Op::SConvert => {
                            id_operand(def, 0)
                        }
                        Op::Select => id_operand(def, 1),
                        _ => None,
                    };
                    match next {
                        Some(n) => c = n,
                        None => break,
                    }
                }
                let Some(image_at) = found else { continue };
                if !used_images.insert((b, image_at)) {
                    continue;
                }
                edits.push(Edit { block: b, image_at, construct_at: i });
            }
        }
        total += edits.len();
        per_function.push(edits);
    }
    if total == 0 {
        return 0;
    }

    // Types and constants.
    let find_global = |m: &Module, pred: &dyn Fn(&Instruction) -> bool| -> Option<Word> {
        m.types_global_values.iter().find(|i| pred(i)).and_then(|i| i.result_id)
    };
    let int32 = match find_global(module, &|i| {
        i.class.opcode == Op::TypeInt && i.operands.first() == Some(&Operand::LiteralBit32(32))
    }) {
        Some(t) => t,
        None => {
            let t = module.fresh_id();
            module.types_global_values.push(Instruction::new(
                Op::TypeInt,
                None,
                Some(t),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
            ));
            t
        }
    };
    let boolean = match find_global(module, &|i| i.class.opcode == Op::TypeBool) {
        Some(t) => t,
        None => {
            let t = module.fresh_id();
            module.types_global_values.push(Instruction::new(Op::TypeBool, None, Some(t), vec![]));
            t
        }
    };
    let mut byte_consts: HashMap<(Word, u32), Word> = HashMap::default();
    let mut sparse_structs: HashMap<Word, Word> = HashMap::default();

    let mut converted = 0usize;
    for (f, edits) in per_function.into_iter().enumerate() {
        // Per block: instructions to put before index i, and in-place changes; rebuilt in one pass.
        let mut by_block: HashMap<usize, Vec<Edit>> = HashMap::default();
        for e in edits {
            by_block.entry(e.block).or_default().push(e);
        }
        for (b, edits) in by_block {
            let mut before: HashMap<usize, Vec<Instruction>> = HashMap::default();
            let mut after: HashMap<usize, Vec<Instruction>> = HashMap::default();
            for e in edits {
                let (texel_ty, old_id, op) = {
                    let img = &module.functions[f].blocks[b].instructions[e.image_at];
                    match (img.result_type, img.result_id, sparse_op(img.class.opcode)) {
                        (Some(t), Some(id), Some(op)) => (t, id, op),
                        _ => continue,
                    }
                };
                let rty = module.functions[f].blocks[b].instructions[e.construct_at]
                    .result_type
                    .unwrap_or(0);
                let Some(byte_ty) = module
                    .types_global_values
                    .iter()
                    .find(|i| i.result_id == Some(rty))
                    .and_then(|i| match i.operands.get(1) {
                        Some(Operand::IdRef(m)) => Some(*m),
                        _ => None,
                    })
                else {
                    continue;
                };
                let mut byte_const = |m: &mut Module, v: u32| -> Word {
                    if let Some(id) = byte_consts.get(&(byte_ty, v)) {
                        return *id;
                    }
                    let existing = m.types_global_values.iter().find(|i| {
                        i.class.opcode == Op::Constant
                            && i.result_type == Some(byte_ty)
                            && i.operands.first() == Some(&Operand::LiteralBit32(v))
                    });
                    let id = match existing.and_then(|i| i.result_id) {
                        Some(id) => id,
                        None => {
                            let id = m.fresh_id();
                            m.types_global_values.push(Instruction::new(
                                Op::Constant,
                                Some(byte_ty),
                                Some(id),
                                vec![Operand::LiteralBit32(v)],
                            ));
                            id
                        }
                    };
                    byte_consts.insert((byte_ty, v), id);
                    id
                };
                let zero = byte_const(module, 0);
                let one = byte_const(module, 1);
                let sty = match sparse_structs.get(&texel_ty) {
                    Some(s) => *s,
                    None => {
                        let s = module.fresh_id();
                        module.types_global_values.push(Instruction::new(
                            Op::TypeStruct,
                            None,
                            Some(s),
                            vec![Operand::IdRef(int32), Operand::IdRef(texel_ty)],
                        ));
                        sparse_structs.insert(texel_ty, s);
                        s
                    }
                };
                let sparse_id = module.fresh_id();
                let code = module.fresh_id();
                let resident = module.fresh_id();
                let byte = module.fresh_id();
                let block = &mut module.functions[f].blocks[b];
                block.instructions[e.construct_at].operands[1] = Operand::IdRef(byte);
                before.entry(e.construct_at).or_default().extend([
                    Instruction::new(
                        Op::CompositeExtract,
                        Some(int32),
                        Some(code),
                        vec![Operand::IdRef(sparse_id), Operand::LiteralBit32(0)],
                    ),
                    Instruction::new(
                        Op::ImageSparseTexelsResident,
                        Some(boolean),
                        Some(resident),
                        vec![Operand::IdRef(code)],
                    ),
                    Instruction::new(
                        Op::Select,
                        Some(byte_ty),
                        Some(byte),
                        vec![Operand::IdRef(resident), Operand::IdRef(zero), Operand::IdRef(one)],
                    ),
                ]);
                let img = &mut block.instructions[e.image_at];
                img.class.opcode = op;
                img.result_type = Some(sty);
                img.result_id = Some(sparse_id);
                after.entry(e.image_at).or_default().push(Instruction::new(
                    Op::CompositeExtract,
                    Some(texel_ty),
                    Some(old_id),
                    vec![Operand::IdRef(sparse_id), Operand::LiteralBit32(1)],
                ));
                converted += 1;
            }
            let block = &mut module.functions[f].blocks[b];
            let old = std::mem::take(&mut block.instructions);
            for (i, inst) in old.into_iter().enumerate() {
                if let Some(pre) = before.remove(&i) {
                    block.instructions.extend(pre);
                }
                block.instructions.push(inst);
                if let Some(post) = after.remove(&i) {
                    block.instructions.extend(post);
                }
            }
        }
    }
    if converted > 0
        && !module.capabilities.iter().any(|i| {
            i.operands.first() == Some(&Operand::Capability(Capability::SparseResidency))
        })
    {
        module.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(Capability::SparseResidency)],
        ));
    }
    converted
}
