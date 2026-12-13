//! A descriptor with a fixed CPU source cannot represent a selected struct element.
//! Keep ordinary member/texture-array GEPs unchanged; whole-struct pointer arithmetic
//! (constant nonzero, negative, or dynamic) routes that parameter's resources to heaps.
use super::ir::{LlFunction, LlModule, LlType, LlValue};
use crate::fxhash::{HashMap, HashSet};

pub(super) fn parameters(ir: &LlModule, f: &LlFunction) -> HashSet<String> {
    let mut roots: HashMap<String, String> = f.params.iter()
        .filter(|(_, ty)| matches!(ty, LlType::Ptr(_)))
        .map(|(name, _)| (name.clone(), name.clone())).collect();
    let mut indexed = HashSet::default();
    // Follow aliases of the entire struct, including a separate args + index GEP.
    loop {
        let old = roots.len();
        for inst in f.carrier_insts() {
            if let Some(gep) = inst.gep() {
                let LlValue::Local(base) = &gep.base.value else { continue };
                let Some(root) = roots.get(base).cloned() else { continue };
                let mut ty = &gep.source_ty;
                let mut seen = HashSet::default();
                while let LlType::Named(name) = ty {
                    if !seen.insert(name) { break; }
                    let Some(next) = ir.types.get(name) else { break };
                    ty = next;
                }
                if !matches!(ty, LlType::Struct(_)) { continue; }
                if !matches!(gep.indices.first().map(|v| &v.value), Some(LlValue::Int(0) | LlValue::SignedInt(0) | LlValue::Zero)) {
                    indexed.insert(root.clone());
                }
                if gep.indices.len() == 1 {
                    if let Some(name) = &inst.result { roots.insert(name.clone(), root); }
                }
            } else if let Some((dst, src)) = inst.identity_ptr_bitcast() {
                if let Some(root) = roots.get(src).cloned() { roots.insert(dst.to_string(), root); }
            }
        }
        if roots.len() == old { break; }
    }
    indexed
}

pub(crate) fn source_parameters(ll: &str, entry: &str) -> HashSet<u32> {
    // Supplying metadata explicitly avoids recursively invoking the stage parser.
    let Ok(ir) = LlModule::parse_with_stage_meta(ll, None, Some(entry)) else { return HashSet::default() };
    let Some(f) = ir.functions.iter().find(|f| f.name == entry) else { return HashSet::default() };
    let names = parameters(&ir, f);
    f.params.iter().enumerate().filter_map(|(i, (name, _))| names.contains(name).then_some(i as u32)).collect()
}
