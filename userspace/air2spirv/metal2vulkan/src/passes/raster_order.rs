//! Metal raster order groups (`[[raster_order_group(n)]]` on a fragment shader's texture or buffer) order the accesses of
//! overlapping fragments in primitive order. Vulkan's equivalent is the fragment shader interlock: this pass moves the
//! fragment entry into a function of its own and calls it between OpBeginInvocationInterlockEXT and
//! OpEndInvocationInterlockEXT (both must run exactly once, in uniform control flow of the entry point), with
//! PixelInterlockOrderedEXT. Coarser than Metal (the whole shader is the critical section), never wrong.
//! Imageblock fragments already get their interlock from stage input / output. Kill switch: N48X_NOROG=1.

use crate::spirv_module::{Block, Function, Instruction, Module, Operand};
use spirv::{Capability, ExecutionMode, ExecutionModel, Op};

/// Returns true when the entry was wrapped.
pub(crate) fn wrap_fragment_entry_in_pixel_interlock(module: &mut Module) -> bool {
    if std::env::var_os("N48X_NOROG").is_some() {
        return false;
    }
    let already = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.instructions.iter().any(|i| {
                matches!(i.class.opcode, Op::BeginInvocationInterlockEXT | Op::EndInvocationInterlockEXT)
            })
        })
    });
    if already {
        return false;
    }
    let fragment_entries: Vec<usize> = module
        .entry_points
        .iter()
        .enumerate()
        .filter(|(_, e)| e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Fragment)))
        .map(|(i, _)| i)
        .collect();
    let [ep_index] = fragment_entries.as_slice() else {
        return false;
    };
    let Some(Operand::IdRef(entry)) = module.entry_points[*ep_index].operands.get(1).cloned() else {
        return false;
    };
    let Some(def) = module
        .functions
        .iter()
        .find(|f| f.def.as_ref().and_then(|d| d.result_id) == Some(entry))
        .and_then(|f| f.def.clone())
    else {
        return false;
    };
    let Some(void_ty) = def.result_type else { return false };
    let wrapper = module.fresh_id();
    let label = module.fresh_id();
    let call = module.fresh_id();
    let mut wdef = def;
    wdef.result_id = Some(wrapper);
    module.functions.push(Function {
        def: Some(wdef),
        end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
        parameters: vec![],
        blocks: vec![Block {
            label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
            instructions: vec![
                Instruction::new(Op::BeginInvocationInterlockEXT, None, None, vec![]),
                Instruction::new(Op::FunctionCall, Some(void_ty), Some(call), vec![Operand::IdRef(entry)]),
                Instruction::new(Op::EndInvocationInterlockEXT, None, None, vec![]),
                Instruction::new(Op::Return, None, None, vec![]),
            ],
        }],
    });
    module.entry_points[*ep_index].operands[1] = Operand::IdRef(wrapper);
    for mode in &mut module.execution_modes {
        if mode.operands.first() == Some(&Operand::IdRef(entry)) {
            mode.operands[0] = Operand::IdRef(wrapper);
        }
    }
    module.execution_modes.push(Instruction::new(
        Op::ExecutionMode,
        None,
        None,
        vec![Operand::IdRef(wrapper), Operand::ExecutionMode(ExecutionMode::PixelInterlockOrderedEXT)],
    ));
    let cap = Capability::FragmentShaderPixelInterlockEXT;
    if !module.capabilities.iter().any(|c| c.operands.first() == Some(&Operand::Capability(cap))) {
        module.capabilities.push(Instruction::new(Op::Capability, None, None, vec![Operand::Capability(cap)]));
    }
    let ext = "SPV_EXT_fragment_shader_interlock".to_string();
    if !module.extensions.iter().any(|i| i.operands.first() == Some(&Operand::LiteralString(ext.clone()))) {
        module.extensions.push(Instruction::new(Op::Extension, None, None, vec![Operand::LiteralString(ext)]));
    }
    true
}
