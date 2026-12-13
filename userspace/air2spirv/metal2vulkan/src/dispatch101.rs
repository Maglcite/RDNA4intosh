//! Opt-in M101 GPU dispatch record lowering. Existing translations never call this pass.
//! The original 48-byte dispatch push range carries a little-endian u64 address in
//! its first two words. That address points at twelve GPU-written builtin words.
use crate::spirv_module::{load_bytes, Instruction};
use crate::spirv_operand::Operand;
use spirv::{Op, StorageClass, Capability, AddressingModel, MemoryAccess};
use std::collections::{HashMap, HashSet};

pub fn lower_dispatch_record(bytes: &[u8], offset: u32) -> Result<Vec<u8>, String> {
    let mut m = load_bytes(bytes).map_err(|e| format!("M101 SPIR-V: {e:?}"))?;
    if offset.checked_add(48).is_none() { return Err("M101 dispatch range overflow".into()); }
    if offset % 4 != 0 { return Err("M101 unaligned dispatch range".into()); }
    let id = |o: &Operand| if let Operand::IdRef(v)=o {Some(*v)} else {None};
    let lit = |o: &Operand| if let Operand::LiteralBit32(v)=o {Some(*v)} else {None};
    let globals = m.types_global_values.clone();
    let uint = globals.iter().find(|i|i.class.opcode==Op::TypeInt && i.operands==vec![Operand::LiteralBit32(32),Operand::LiteralBit32(0)]).and_then(|i|i.result_id).ok_or("M101 missing uint type")?;
    let mut found=None;
    for st in globals.iter().filter(|i|i.class.opcode==Op::TypeStruct && i.operands==vec![Operand::IdRef(uint);12]) {
        let sid=st.result_id.unwrap();
        if !(0..12).all(|j|m.annotations.iter().any(|a|a.class.opcode==Op::MemberDecorate && a.operands==vec![Operand::IdRef(sid),Operand::LiteralBit32(j),Operand::Decoration(spirv::Decoration::Offset),Operand::LiteralBit32(offset+j*4)])) {continue;}
        let ptr=globals.iter().find(|i|i.class.opcode==Op::TypePointer && i.operands==vec![Operand::StorageClass(StorageClass::PushConstant),Operand::IdRef(sid)]).and_then(|i|i.result_id);
        if let Some(ptr)=ptr { for v in globals.iter().filter(|i|i.class.opcode==Op::Variable && i.result_type==Some(ptr)) { if found.replace(v.result_id.unwrap()).is_some(){return Err("M101 ambiguous dispatch block".into());} } }
    }
    // No dispatch builtins: the original module already needs only its local-size specialization.
    let Some(var)=found else {return Ok(bytes.to_vec())};
    let constants: HashMap<_,_>=globals.iter().filter(|i|i.class.opcode==Op::Constant && i.result_type==Some(uint)).filter_map(|i|Some((i.result_id?,lit(i.operands.first()?)?))).collect();
    let mut members=HashMap::new();let mut values=HashSet::new();
    for i in m.all_inst_iter() {
        if i.class.opcode==Op::AccessChain && i.operands.first()==Some(&Operand::IdRef(var)) {
            if i.operands.len()!=2 {return Err("M101 non-scalar dispatch access".into());}
            let member=id(&i.operands[1]).and_then(|v|constants.get(&v)).copied().ok_or("M101 dynamic dispatch member")?;
            if member>=12{return Err("M101 invalid dispatch member".into());}
            members.insert(i.result_id.unwrap(),member);
        }
    }
    for i in m.all_inst_iter() { if i.class.opcode==Op::Load && id(&i.operands[0]).is_some_and(|p|members.contains_key(&p)) { values.insert(i.result_id.unwrap()); } }
    let mut add=|op,ty,operands| {let n=m.fresh_id();m.types_global_values.push(Instruction::new(op,ty,Some(n),operands));n};
    let u64t=globals.iter().find(|i|i.class.opcode==Op::TypeInt && i.operands==vec![Operand::LiteralBit32(64),Operand::LiteralBit32(0)]).and_then(|i|i.result_id).unwrap_or_else(||add(Op::TypeInt,None,vec![Operand::LiteralBit32(64),Operand::LiteralBit32(0)]));
    let v2=globals.iter().find(|i|i.class.opcode==Op::TypeVector && i.operands==vec![Operand::IdRef(uint),Operand::LiteralBit32(2)]).and_then(|i|i.result_id).unwrap_or_else(||add(Op::TypeVector,None,vec![Operand::IdRef(uint),Operand::LiteralBit32(2)]));
    let pcptr=globals.iter().find(|i|i.class.opcode==Op::TypePointer && i.operands==vec![Operand::StorageClass(StorageClass::PushConstant),Operand::IdRef(uint)]).and_then(|i|i.result_id).ok_or("M101 missing push pointer")?;
    let physical=globals.iter().find(|i|i.class.opcode==Op::TypePointer && i.operands==vec![Operand::StorageClass(StorageClass::PhysicalStorageBuffer),Operand::IdRef(uint)]).and_then(|i|i.result_id).unwrap_or_else(||add(Op::TypePointer,None,vec![Operand::StorageClass(StorageClass::PhysicalStorageBuffer),Operand::IdRef(uint)]));
    let mut c32=Vec::new();let mut c64=Vec::new();
    for j in 0..12 {c32.push(constants.iter().filter(|(_,v)|**v==j).map(|(k,_)|*k).min().unwrap_or_else(||add(Op::Constant,Some(uint),vec![Operand::LiteralBit32(j)])));c64.push(add(Op::Constant,Some(u64t),vec![Operand::LiteralBit64((j*4) as u64)]));}
    for cap in [Capability::Int64,Capability::PhysicalStorageBufferAddresses] { if !m.capabilities.iter().any(|i|i.operands==vec![Operand::Capability(cap)]) {m.capabilities.push(Instruction::new(Op::Capability,None,None,vec![Operand::Capability(cap)]));} }
    if !m.extensions.iter().any(|i|i.operands==vec![Operand::LiteralString("SPV_KHR_physical_storage_buffer".into())]) {m.extensions.push(Instruction::new(Op::Extension,None,None,vec![Operand::LiteralString("SPV_KHR_physical_storage_buffer".into())]));}
    m.memory_model.as_mut().ok_or("M101 missing memory model")?.operands[0]=Operand::AddressingModel(AddressingModel::PhysicalStorageBuffer64);
    let defs: HashMap<_,_>=m.all_inst_iter().filter_map(|i|Some((i.result_id?,i.clone()))).collect();
    let fallback_conditions: HashSet<_>=defs.iter().filter_map(|(key,i)| {
        if i.class.opcode!=Op::INotEqual || i.operands.len()!=2 {return None;}
        let and=defs.get(&id(&i.operands[0])?)?;
        if and.class.opcode!=Op::BitwiseAnd || and.operands.len()!=2 || !values.contains(&id(&and.operands[0])?) || constants.get(&id(&and.operands[1])?)!=Some(&0x80000000) || constants.get(&id(&i.operands[1])?)!=Some(&0) {return None;}
        Some(*key)
    }).collect();
    let mut functions=std::mem::take(&mut m.functions);
    for f in &mut functions {for b in &mut f.blocks {
        let old=std::mem::take(&mut b.instructions);
        for mut i in old {
            if i.class.opcode==Op::Select && i.operands.first().and_then(id).is_some_and(|v|fallback_conditions.contains(&v)) && i.operands.get(2).and_then(id).is_some_and(|v|values.contains(&v)) {
                // The v67 grid fallback selects NumWorkgroups on the high-bit sentinel.
                // GPU records carry literal uint32 dimensions, including that high bit.
                let value=i.operands[2].clone();i=Instruction::new(Op::CopyObject,i.result_type,i.result_id,vec![value]);
            }
            if i.class.opcode==Op::Load {if let Some(member)=id(&i.operands[0]).and_then(|p|members.get(&p)).copied() {
                let mut emit=|op,ty,ops|{let n=m.fresh_id();b.instructions.push(Instruction::new(op,Some(ty),Some(n),ops));n};
                let mut halves=Vec::new();
                for j in 0..2 {let p=emit(Op::AccessChain,pcptr,vec![Operand::IdRef(var),Operand::IdRef(c32[j])]);halves.push(emit(Op::Load,uint,vec![Operand::IdRef(p)]));}
                let pair=emit(Op::CompositeConstruct,v2,halves.into_iter().map(Operand::IdRef).collect());
                let base=emit(Op::Bitcast,u64t,vec![Operand::IdRef(pair)]);
                let addr=emit(Op::IAdd,u64t,vec![Operand::IdRef(base),Operand::IdRef(c64[member as usize])]);
                let p=emit(Op::ConvertUToPtr,physical,vec![Operand::IdRef(addr)]);
                i.operands=vec![Operand::IdRef(p),Operand::MemoryAccess(MemoryAccess::ALIGNED),Operand::LiteralBit32(4)];
            }}
            b.instructions.push(i);
        }
    }}
    m.functions=functions;
    Ok(m.assemble().into_iter().flat_map(u32::to_le_bytes).collect())
}
