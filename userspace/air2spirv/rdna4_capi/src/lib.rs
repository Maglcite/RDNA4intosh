// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) 2026 RDNA4intosh Contributors
//
// C ABI implementation of userspace/air2spirv/include/rdna4_air.h wrapping
// metal2vulkan (LGPL-3.0-or-later) + in-process LLVM 19 bitcode disassembly.

mod llvm_dis;
mod metallib;
mod spirv_inspect;

use metal2vulkan::passes::{Stage, TransformOptions};
use metal2vulkan::reflect::{
    BufferExtent, ResourceAccess, ResourceBinding, ResourceKind, RuntimeStorageImageCapabilities,
    RuntimeStorageImageFormat, RuntimeStorageImageState, ShaderReflection,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/* Global (not thread_local): rdna4_air_set_raster_sample_count is a process-wide
 * ABI setter and may be called from a different thread than rdna4_air_translate. */
static RASTER_SAMPLES: AtomicU32 = AtomicU32::new(0);

pub const RDNA4_AIR_MAX_LINKED_DEPS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rdna4AirLinkedDep {
    pub symbol: *const c_char,
    pub air_data: *const u8,
    pub air_size: usize,
}

pub const RDNA4_AIR_ABI_VERSION: u32 = 1;

pub const RDNA4_AIR_STAGE_COMPUTE: u32 = 0;
pub const RDNA4_AIR_STAGE_VERTEX: u32 = 1;
pub const RDNA4_AIR_STAGE_FRAGMENT: u32 = 2;
pub const RDNA4_AIR_STAGE_TESS_CTL: u32 = 3;
pub const RDNA4_AIR_STAGE_TESS_EVL: u32 = 4;

pub const RDNA4_AIR_BIND_BUFFER: u32 = 0;
pub const RDNA4_AIR_BIND_TEXTURE: u32 = 1;
pub const RDNA4_AIR_BIND_SAMPLER: u32 = 2;
pub const RDNA4_AIR_BIND_PUSH: u32 = 3;

pub const RDNA4_AIR_TYPE_FLOAT: u32 = 0;
pub const RDNA4_AIR_TYPE_UINT: u32 = 1;
pub const RDNA4_AIR_TYPE_SINT: u32 = 2;
pub const RDNA4_AIR_TYPE_HALF: u32 = 3;

pub const RDNA4_AIR_MAX_BINDINGS: usize = 64;
pub const RDNA4_AIR_MAX_INPUTS: usize = 32;

pub const RDNA4_AIR_FLAG_GLCORE_IR: u32 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rdna4AirBinding {
    pub kind: u32,
    pub metal_index: u32,
    pub vk_set: u32,
    pub vk_binding: u32,
    pub size_bytes: u32,
    pub read_write: u32,
    pub name: [c_char; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rdna4AirVertexInput {
    pub location: u32,
    pub scalar_type: u32,
    pub components: u32,
}

#[repr(C)]
pub struct Rdna4AirResult {
    pub spirv_words: *mut u32,
    pub spirv_word_count: usize,
    pub stage: u32,
    pub local_size: [u32; 3],
    pub push_const_size: u32,
    pub num_bindings: u32,
    pub bindings: [Rdna4AirBinding; RDNA4_AIR_MAX_BINDINGS],
    pub num_inputs: u32,
    pub inputs: [Rdna4AirVertexInput; RDNA4_AIR_MAX_INPUTS],
    pub uses_tessellation: u32,
    pub uses_int64: u32,
    pub uses_atomics: u32,
    pub entry_name: [c_char; 128],
    pub error_msg: [c_char; 256],
}

fn copy_cstr<const N: usize>(dst: &mut [c_char; N], src: &str) {
    dst.fill(0);
    let bytes = src.as_bytes();
    let n = bytes.len().min(N - 1);
    for i in 0..n {
        dst[i] = bytes[i] as c_char;
    }
}

fn set_error(out: &mut Rdna4AirResult, msg: &str) {
    copy_cstr(&mut out.error_msg, msg);
}

fn map_stage_to_m2v(stage: u32, san_ll: &str) -> Result<Stage, String> {
    match stage {
        RDNA4_AIR_STAGE_COMPUTE => Ok(Stage::Kernel),
        RDNA4_AIR_STAGE_VERTEX | RDNA4_AIR_STAGE_TESS_EVL => Ok(Stage::Vertex),
        RDNA4_AIR_STAGE_FRAGMENT => Ok(Stage::Fragment),
        RDNA4_AIR_STAGE_TESS_CTL => {
            if san_ll.contains("!air.kernel =") {
                Ok(Stage::Kernel)
            } else {
                Ok(Stage::Vertex)
            }
        }
        other => Err(format!("unsupported AIR stage enum value {other}")),
    }
}

fn stage_md_tag(m2v_stage: Stage) -> &'static str {
    match m2v_stage {
        Stage::Vertex => "!air.vertex",
        Stage::Fragment => "!air.fragment",
        Stage::Kernel => "!air.kernel",
    }
}

/// Parse metadata node references (`!14`, `!15`, ...) inside a `!... = !{...}` tuple line.
fn parse_md_refs(tuple_body: &str) -> Vec<String> {
    let mut refs = Vec::new();
    let bytes = tuple_body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'!' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            refs.push(tuple_body[start..i].to_string());
        } else {
            i += 1;
        }
    }
    refs
}

/// Check if an LLVM IR metadata line references `@entry_name` or `@"entry_name"`
/// with proper token boundaries (matching both opaque `ptr @fn` and typed pointers,
/// with or without trailing comma).
fn md_line_mentions_entry(line: &str, entry_name: &str) -> bool {
    for needle in [format!("@{entry_name}"), format!("@\"{entry_name}\"")] {
        let mut search_start = 0;
        while let Some(pos) = line[search_start..].find(&needle) {
            let abs = search_start + pos;
            let after_idx = abs + needle.len();
            let before_ok = abs == 0
                || matches!(
                    line.as_bytes()[abs - 1],
                    b' ' | b'\t' | b'{' | b',' | b'*' | b'('
                );
            let after_ok = after_idx >= line.len()
                || matches!(
                    line.as_bytes()[after_idx],
                    b',' | b'}' | b' ' | b'\t' | b')'
                );
            if before_ok && after_ok {
                return true;
            }
            search_start = abs + 1;
        }
    }
    false
}

/// If a single LLVM IR module declares multiple functions in `!air.vertex` /
/// `!air.fragment` / `!air.kernel`, filter the stage metadata list so only the
/// requested `entry_name` remains listed as the stage entry.
fn filter_entry_metadata(ll: &str, m2v_stage: Stage, entry_name: &str) -> String {
    let tag = stage_md_tag(m2v_stage);
    let prefix = format!("{tag} = !{{");

    // Collect the exact candidate metadata node IDs referenced by `{tag} = !{...}`.
    let mut candidate_ids: Vec<String> = Vec::new();
    for line in ll.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(&prefix) {
            if let Some(end) = rest.find('}') {
                candidate_ids.extend(parse_md_refs(&rest[..end]));
            }
        }
    }
    if candidate_ids.len() <= 1 {
        return ll.to_string();
    }

    // Find which candidate node ID describes `entry_name`.
    let mut matching_node: Option<String> = None;
    for line in ll.lines() {
        let t = line.trim();
        if let Some(eq) = t.find(" = ") {
            let lhs = t[..eq].trim();
            if candidate_ids.iter().any(|c| c == lhs) && md_line_mentions_entry(&t[eq + 3..], entry_name) {
                matching_node = Some(lhs.to_string());
                break;
            }
        }
    }
    let Some(node_id) = matching_node else {
        return ll.to_string();
    };

    let mut out = String::with_capacity(ll.len());
    for line in ll.lines() {
        let t = line.trim_start();
        if t.starts_with(&prefix) {
            out.push_str(&format!("{tag} = !{{{node_id}}}\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn parse_arg_name_line(line: &str, map: &mut HashMap<(u32, u32), String>) {
    let kind = if line.contains("!\"air.buffer\"") {
        RDNA4_AIR_BIND_BUFFER
    } else if line.contains("!\"air.texture\"") {
        RDNA4_AIR_BIND_TEXTURE
    } else if line.contains("!\"air.sampler\"") {
        RDNA4_AIR_BIND_SAMPLER
    } else {
        return;
    };

    let Some(loc_pos) = line.find("!\"air.location_index\", i32 ") else {
        return;
    };
    let rest_loc = &line[loc_pos + "!\"air.location_index\", i32 ".len()..];
    let idx_str: String = rest_loc.chars().take_while(|c| c.is_ascii_digit()).collect();
    let Ok(metal_idx) = idx_str.parse::<u32>() else {
        return;
    };

    let Some(name_pos) = line.find("!\"air.arg_name\", !\"") else {
        return;
    };
    let rest_name = &line[name_pos + "!\"air.arg_name\", !\"".len()..];
    if let Some(end_quote) = rest_name.find('"') {
        let arg_name = &rest_name[..end_quote];
        if !arg_name.is_empty() {
            map.entry((kind, metal_idx))
                .or_insert_with(|| arg_name.to_string());
        }
    }
}

/// Extract Metal parameter names (`!"air.arg_name", !"..."`) keyed by `(kind, metal_index)`
/// scoped strictly to the active stage entry's metadata graph so multi-entry modules
/// never collide across vertex/fragment/kernel functions.
fn extract_air_arg_names(ll: &str, m2v_stage: Stage) -> HashMap<(u32, u32), String> {
    let mut map = HashMap::new();
    let tag = stage_md_tag(m2v_stage);
    let prefix = format!("{tag} = !{{");

    let mut md_defs: HashMap<&str, &str> = HashMap::new();
    let mut root_refs: Vec<String> = Vec::new();
    for line in ll.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(&prefix) {
            if let Some(end) = rest.find('}') {
                root_refs.extend(parse_md_refs(&rest[..end]));
            }
        } else if t.starts_with('!') {
            if let Some(eq) = t.find(" = ") {
                let lhs = t[..eq].trim();
                if lhs.len() > 1 && lhs.as_bytes()[1].is_ascii_digit() {
                    md_defs.insert(lhs, t);
                }
            }
        }
    }

    // BFS from the active stage entry node(s) through referenced metadata nodes
    if !root_refs.is_empty() {
        let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut queue: std::collections::VecDeque<String> = root_refs.into_iter().collect();
        while let Some(id) = queue.pop_front() {
            if !visited.insert(id.clone()) {
                continue;
            }
            if let Some(&def_line) = md_defs.get(id.as_str()) {
                parse_arg_name_line(def_line, &mut map);
                if let Some(eq) = def_line.find(" = ") {
                    for child in parse_md_refs(&def_line[eq + 3..]) {
                        if !visited.contains(&child) {
                            queue.push_back(child);
                        }
                    }
                }
            }
        }
        if !map.is_empty() {
            return map;
        }
    }

    // Fallback scan if metadata structure differed
    for line in ll.lines() {
        parse_arg_name_line(line, &mut map);
    }
    map
}

fn parse_metal_type_name(ty: &str) -> Option<(u32, u32)> {
    let t = ty.trim();
    // Handle `vec<float, 4>` / `metal::vec<half, 3>` form
    if let Some(lt) = t.find("vec<") {
        if let Some(gt) = t[lt..].find('>') {
            let inner = &t[lt + 4..lt + gt];
            let mut parts = inner.split(',');
            let elem = parts.next()?.trim();
            let count = parts.next()?.trim().parse::<u32>().ok()?;
            let (st, _) = parse_metal_type_name(elem)?;
            return Some((st, count.clamp(1, 4)));
        }
    }

    // Strip optional address-space or namespace qualifiers
    let t = t.rsplit("::").next().unwrap_or(t);
    let t = t.trim_start_matches("packed_").trim_start_matches("simd_");

    // Check explicit scalar types (including bit-width suffixed aliases like float32/int32/uint16)
    // before stripping a trailing vector component count.
    let explicit_scalar = match t {
        "float" | "float32" | "float32_t" => Some(RDNA4_AIR_TYPE_FLOAT),
        "half" | "bfloat" | "float16" | "float16_t" | "bfloat16_t" => Some(RDNA4_AIR_TYPE_HALF),
        "uint" | "uint8" | "uint8_t" | "uint16" | "uint16_t" | "uint32" | "uint32_t"
        | "uint64" | "uint64_t" | "ushort" | "uchar" | "bool" | "ulong" => {
            Some(RDNA4_AIR_TYPE_UINT)
        }
        "int" | "int8" | "int8_t" | "int16" | "int16_t" | "int32" | "int32_t"
        | "int64" | "int64_t" | "short" | "char" | "long" => Some(RDNA4_AIR_TYPE_SINT),
        _ => None,
    };
    if let Some(st) = explicit_scalar {
        return Some((st, 1));
    }

    // Extract optional trailing component count (2..4)
    let (base, comps) = if let Some(last) = t.chars().last() {
        if matches!(last, '2' | '3' | '4') && t.len() > 1 {
            (&t[..t.len() - 1], (last as u32) - ('0' as u32))
        } else {
            (t, 1)
        }
    } else {
        return None;
    };

    let scalar = match base {
        "float" => RDNA4_AIR_TYPE_FLOAT,
        "half" | "bfloat" => RDNA4_AIR_TYPE_HALF,
        "uint" | "ushort" | "uchar" | "bool" | "ulong" => RDNA4_AIR_TYPE_UINT,
        "int" | "short" | "char" | "long" => RDNA4_AIR_TYPE_SINT,
        _ => return None,
    };
    Some((scalar, comps))
}

fn formatless_storage_options(ll: &str, stage: Stage, raster_samples: u32) -> Option<TransformOptions> {
    let mut refl_opts = TransformOptions::default();
    if stage == Stage::Fragment {
        refl_opts.descriptor_layout.set = 1;
    }
    refl_opts.raster_sample_count = Some(raster_samples);
    let refl = metal2vulkan::reflect_sanitized(ll, stage, refl_opts).ok()?;
    let mut indices: Vec<usize> = refl
        .bindings
        .iter()
        .filter(|b| {
            b.kind == ResourceKind::StorageImage
                || (matches!(
                    b.kind,
                    ResourceKind::TextureArray | ResourceKind::EmbeddedArgBufferTexture
                ) && b.access == Some(ResourceAccess::Storage))
        })
        .filter_map(|b| usize::try_from(b.metal_index).ok())
        .collect();
    indices.sort_unstable();
    indices.dedup();
    if indices.is_empty() {
        return None;
    }
    let mut opts = TransformOptions::default();
    if stage == Stage::Fragment {
        opts.descriptor_layout.set = 1;
    }
    opts.raster_sample_count = Some(raster_samples);
    let state = RuntimeStorageImageState {
        format: RuntimeStorageImageFormat::Bgra8Unorm,
        capabilities: RuntimeStorageImageCapabilities {
            storage_image: true,
            storage_image_atomic: false,
            read_without_format: true,
            write_without_format: true,
        },
    };
    for idx in indices {
        if let Some(slot) = opts.runtime_storage_image_states.get_mut(idx) {
            *slot = Some(state);
        }
    }
    Some(opts)
}

/// Detect flattened dispatcher-loop SPIR-V emitted when structured CFG lowering fails
/// (<= 1 OpLoopMerge with an OpSwitch of >= 8 targets), which can be 1000x slower on GPU.
fn is_spv_flattened(spv: &[u8]) -> bool {
    if spv.len() < 20 || (spv.len() & 3) != 0 {
        return false;
    }
    let nw = spv.len() / 4;
    let mut i = 5usize;
    let mut loops = 0u32;
    let mut big_switch = false;
    while i < nw {
        let off = i * 4;
        let w = u32::from_le_bytes([spv[off], spv[off + 1], spv[off + 2], spv[off + 3]]);
        let op = w & 0xffff;
        let wc = (w >> 16) as usize;
        if wc == 0 || wc > nw - i {
            return false;
        }
        if op == 246 {
            loops += 1;
        } else if op == 251 && wc >= 3 + 2 * 8 {
            big_switch = true;
        }
        i += wc;
    }
    big_switch && loops <= 1
}

/// RDNA4 WGP L0 Coherency Fix:
/// On RDNA 4, compute workgroups of > 4 waves (> 128 threads) span two CUs in a WGP
/// with separate per-CU L0 caches, and RADV does not invalidate L0 at a GLSL450
/// Workgroup OpControlBarrier. Decorate every written StorageBuffer variable (and
/// aliased variables sharing the same (set, binding)) with Decoration::Coherent (23)
/// when a compute shader executes a Workgroup barrier; read-only buffers stay cached.
fn patch_coherent_buffers(words: Vec<u32>) -> Vec<u32> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return words;
    }
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut ptr_sc: HashMap<u32, u32> = HashMap::new();
    let mut svars: Vec<u32> = Vec::new();
    let mut root: HashMap<u32, u32> = HashMap::new();
    let mut written: HashSet<u32> = HashSet::new();
    let mut mark_all = false;
    let mut has_wg_barrier = false;
    let mut already_coherent: HashSet<u32> = HashSet::new();
    let mut set_of: HashMap<u32, u32> = HashMap::new();
    let mut binding_of: HashMap<u32, u32> = HashMap::new();
    let mut last_annot = 0usize;

    let mut p = 5usize;
    while p < words.len() {
        let wc = (words[p] >> 16) as usize;
        let op = words[p] & 0xffff;
        if wc == 0 || p + wc > words.len() {
            return words;
        }
        let a = &words[p + 1..p + wc];
        if matches!(op, 71 | 72 | 332) {
            last_annot = p + wc;
        }
        if op == 71 && a.len() >= 2 && a[1] == 23 {
            already_coherent.insert(a[0]);
        }
        if op == 71 && a.len() >= 3 && a[1] == 34 {
            set_of.insert(a[0], a[2]);
        }
        if op == 71 && a.len() >= 3 && a[1] == 33 {
            binding_of.insert(a[0], a[2]);
        }
        match op {
            43 if a.len() >= 3 => {
                // OpConstant: type, result, value
                consts.insert(a[1], a[2]);
            }
            32 if a.len() >= 2 => {
                // OpTypePointer: result, storage_class
                ptr_sc.insert(a[0], a[1]);
            }
            59 if a.len() >= 3 && ptr_sc.get(&a[0]) == Some(&12) => {
                // OpVariable with StorageBuffer (12) pointer type
                svars.push(a[1]);
                root.insert(a[1], a[1]);
            }
            65 | 66 | 67 | 70 | 83 if a.len() >= 3 => {
                // Op*AccessChain / OpCopyObject
                if let Some(r) = root.get(&a[2]).copied() {
                    root.insert(a[1], r);
                }
            }
            245 | 169 if a.len() >= 3 => {
                // OpPhi / OpSelect over storage pointers: conservative mark_all
                if a[2..].iter().any(|x| root.contains_key(x)) {
                    mark_all = true;
                }
            }
            62 | 63 | 228 if !a.is_empty() => {
                // OpStore (62), OpCopyMemory (63), OpAtomicStore (228): pointer is operand 0
                if let Some(r) = root.get(&a[0]) {
                    written.insert(*r);
                }
            }
            227 | 229..=242 | 318 | 4606 | 5614 | 5615 | 6035 if a.len() >= 3 => {
                // OpAtomic* (non-store): result_type, result, pointer
                if let Some(r) = root.get(&a[2]) {
                    written.insert(*r);
                }
            }
            319 if !a.is_empty() => {
                // OpAtomicFlagClear: pointer, scope, memory semantics (no result type or result id)
                if let Some(r) = root.get(&a[0]) {
                    written.insert(*r);
                }
            }
            224 if !a.is_empty() => {
                // OpControlBarrier: execution scope Workgroup (2)
                if consts.get(&a[0]) == Some(&2) {
                    has_wg_barrier = true;
                }
            }
            _ => {}
        }
        p += wc;
    }

    if !has_wg_barrier || svars.is_empty() || last_annot == 0 {
        return words;
    }

    let key = |v: &u32| (set_of.get(v).copied(), binding_of.get(v).copied());
    let written_keys: HashSet<(Option<u32>, Option<u32>)> =
        written.iter().map(|v| key(v)).collect();
    let targets: Vec<u32> = svars
        .iter()
        .copied()
        .filter(|v| {
            (mark_all || written.contains(v) || written_keys.contains(&key(v)))
                && !already_coherent.contains(v)
        })
        .collect();
    if targets.is_empty() {
        return words;
    }

    let mut out: Vec<u32> = Vec::with_capacity(words.len() + targets.len() * 3);
    out.extend_from_slice(&words[..last_annot]);
    for v in targets {
        out.extend_from_slice(&[(3u32 << 16) | 71, v, 23]);
    }
    out.extend_from_slice(&words[last_annot..]);
    out
}

fn run_m2v_translation(
    san_ll: &str,
    datalayout: Option<&str>,
    m2v_stage: Stage,
    raster_samples: u32,
) -> Result<(Vec<u8>, ShaderReflection), String> {
    let tmp = PathBuf::from("");
    let mut opts = TransformOptions::default();
    if m2v_stage == Stage::Fragment {
        opts.descriptor_layout.set = 1;
    }
    opts.raster_sample_count = Some(raster_samples);

    let do_translate = |src: &str, o: TransformOptions| {
        metal2vulkan::translate_sanitized_native_reflected_unvalidated(
            src, m2v_stage, &tmp, o, datalayout,
        )
    };

    metal2vulkan::with_parse_cache(|| {
        let first_err = match do_translate(san_ll, opts) {
            Ok(res) => return Ok(res),
            Err(e) => e,
        };

        // Retry 1: storage-image format specialization
        if let Some(fl_opts) = formatless_storage_options(san_ll, m2v_stage, raster_samples) {
            if let Ok(res) = do_translate(san_ll, fl_opts) {
                return Ok(res);
            }
        }

        // Retry 2: helper inlining + object field forwarding + argument-buffer sampler handles
        let inlined = metal2vulkan::inline_and_forward_object_fields(san_ll);
        let inlined_src = inlined.as_deref().unwrap_or(san_ll);
        if let Ok(res) =
            metal2vulkan::with_argument_buffer_samplers(|| do_translate(inlined_src, opts))
        {
            return Ok(res);
        }
        if let Some(fl_opts) = formatless_storage_options(inlined_src, m2v_stage, raster_samples) {
            if let Ok(res) =
                metal2vulkan::with_argument_buffer_samplers(|| do_translate(inlined_src, fl_opts))
            {
                return Ok(res);
            }
        }

        // Retry 3: closed object field forwarding for external helper definitions
        if let Some(closed) = metal2vulkan::inline_and_forward_closed_object_fields(san_ll) {
            if let Ok(res) =
                metal2vulkan::with_argument_buffer_samplers(|| do_translate(&closed, opts))
            {
                return Ok(res);
            }
            if let Some(fl_opts) = formatless_storage_options(&closed, m2v_stage, raster_samples) {
                if let Ok(res) =
                    metal2vulkan::with_argument_buffer_samplers(|| do_translate(&closed, fl_opts))
                {
                    return Ok(res);
                }
            }
        }

        Err(first_err)
    })
}

fn build_linked_module(
    san_entry: &str,
    m2v_stage: Stage,
    linked_deps: &[(String, String)],
) -> Result<String, String> {
    use metal2vulkan::linked_functions::{
        visible_function_reference_symbols, LinkedFunctionLinkage, LinkedFunctionReference,
    };

    if linked_deps.is_empty()
        && !san_entry.contains(".MTL_VISIBLE_FN_REF")
        && !san_entry.contains("!air.visible_function_references")
    {
        return Ok(san_entry.to_string());
    }

    let mut sanitized: BTreeMap<&str, String> = BTreeMap::new();
    for (sym, raw_ll) in linked_deps {
        let (s, _) = metal2vulkan::tools::sanitize_ll_text_with_datalayout(raw_ll);
        match sanitized.get(sym.as_str()) {
            Some(prev) if *prev != s => {
                return Err(format!(
                    "linked function {sym:?} is authored twice with different modules"
                ));
            }
            _ => {
                sanitized.insert(sym.as_str(), s);
            }
        }
    }

    let mut need: Vec<String> = visible_function_reference_symbols(san_entry)?;
    let mut done: BTreeSet<String> = BTreeSet::new();
    let mut linkage = LinkedFunctionLinkage::default();
    while let Some(sym) = need.pop() {
        if !done.insert(sym.clone()) {
            continue;
        }
        let Some(module) = sanitized.get(sym.as_str()) else {
            continue; // specialize_linked_module will diagnose missing symbol
        };
        need.extend(visible_function_reference_symbols(module)?);
        linkage.visible_references.push(LinkedFunctionReference {
            symbol: sym,
            module_ll: module.clone(),
        });
    }

    if !san_entry.contains(".MTL_VISIBLE_FN_REF")
        && !san_entry.contains("!air.visible_function_references")
        && linkage.is_empty()
    {
        Ok(san_entry.to_string())
    } else {
        metal2vulkan::specialize_linked_module(san_entry, m2v_stage, &linkage)
    }
}

fn binding_kind(rb: &ResourceBinding) -> Option<u32> {
    match rb.kind {
        ResourceKind::Buffer
        | ResourceKind::EmbeddedArgBufferBuffer
        | ResourceKind::BufferAddressTable
        | ResourceKind::RayInstanceUserIdTable => Some(RDNA4_AIR_BIND_BUFFER),
        ResourceKind::Texture
        | ResourceKind::TextureArray
        | ResourceKind::StorageImage
        | ResourceKind::EmbeddedArgBufferTexture
        | ResourceKind::SynthesizedNullTexture
        | ResourceKind::ColorInput => Some(RDNA4_AIR_BIND_TEXTURE),
        ResourceKind::Sampler
        | ResourceKind::StaticSampler
        | ResourceKind::EmbeddedArgBufferSampler
        | ResourceKind::SynthesizedReadSampler => Some(RDNA4_AIR_BIND_SAMPLER),
        ResourceKind::ThreadgroupBuffer
        | ResourceKind::KernelStageInput
        | ResourceKind::AccelerationStructureShadow
        | ResourceKind::PrimitiveAccelerationStructure
        | ResourceKind::VisibleFunctionTable
        | ResourceKind::IntersectionFunctionTable => None,
    }
}

fn binding_size_bytes(rb: &ResourceBinding) -> u32 {
    if let Some(sz) = rb.declared_size {
        if sz > 0 {
            return sz;
        }
    }
    if let Some(BufferExtent::Object { bytes }) = rb.extent {
        return bytes;
    }
    0
}

fn binding_read_write(rb: &ResourceBinding) -> u32 {
    match rb.access {
        Some(ResourceAccess::WriteOnly | ResourceAccess::ReadWrite | ResourceAccess::Storage) => 1,
        _ => 0,
    }
}

fn stage_prefix(stage: u32) -> &'static str {
    match stage {
        RDNA4_AIR_STAGE_VERTEX | RDNA4_AIR_STAGE_TESS_EVL => "vs_",
        RDNA4_AIR_STAGE_FRAGMENT => "fs_",
        RDNA4_AIR_STAGE_COMPUTE => "cs_",
        RDNA4_AIR_STAGE_TESS_CTL => "tcs_",
        _ => "sh_",
    }
}

type TranslateOutput = Result<(Vec<u8>, ShaderReflection), String>;

struct TranslateJob {
    ll: String,
    dl: Option<String>,
    stage: Stage,
    raster_samples: u32,
}

struct WorkerState {
    job: Option<TranslateJob>,
    result: Option<TranslateOutput>,
}

struct WorkerSlot {
    call_lock: Mutex<()>,
    state: Mutex<WorkerState>,
    cv_job: Condvar,
    cv_done: Condvar,
}

fn translate_worker() -> Result<&'static WorkerSlot, String> {
    static WORKER: OnceLock<Result<&'static WorkerSlot, String>> = OnceLock::new();
    match WORKER.get_or_init(|| {
        let slot: &'static WorkerSlot = Box::leak(Box::new(WorkerSlot {
            call_lock: Mutex::new(()),
            state: Mutex::new(WorkerState {
                job: None,
                result: None,
            }),
            cv_job: Condvar::new(),
            cv_done: Condvar::new(),
        }));
        std::thread::Builder::new()
            .name("rdna4-air2spirv".into())
            .stack_size(64 << 20)
            .spawn(move || loop {
                let job = {
                    let mut st = slot.state.lock().unwrap_or_else(|e| e.into_inner());
                    while st.job.is_none() {
                        st = slot.cv_job.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.job.take().unwrap()
                };
                let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_m2v_translation(&job.ll, job.dl.as_deref(), job.stage, job.raster_samples)
                })) {
                    Ok(r) => r,
                    Err(panic_val) => {
                        let msg = panic_val
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_string())
                            .or_else(|| panic_val.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown translator panic".to_string());
                        Err(format!("metal2vulkan panicked: {msg}"))
                    }
                };
                let mut st = slot.state.lock().unwrap_or_else(|e| e.into_inner());
                st.result = Some(res);
                slot.cv_done.notify_one();
            })
            .map_err(|e| format!("failed to spawn translator worker thread: {e}"))?;
        Ok(slot)
    }) {
        Ok(slot) => Ok(*slot),
        Err(e) => Err(e.clone()),
    }
}

fn run_on_persistent_worker(
    ll: String,
    dl: Option<String>,
    stage: Stage,
    raster_samples: u32,
) -> TranslateOutput {
    let slot = translate_worker()?;
    // Serialize callers against the persistent 64 MiB worker thread.
    let _call_guard = slot.call_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut st = slot.state.lock().unwrap_or_else(|e| e.into_inner());
    st.result = None;
    st.job = Some(TranslateJob {
        ll,
        dl,
        stage,
        raster_samples,
    });
    slot.cv_job.notify_one();
    while st.result.is_none() {
        st = slot.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    st.result.take().unwrap()
}

fn translate_impl(
    air_bytes: &[u8],
    req_entry: Option<&str>,
    req_stage: u32,
    flags: u32,
    linked_deps: &[(String, String)],
    raster_samples: u32,
) -> Result<(Vec<u32>, Rdna4AirResult), String> {
    let (payload, resolved_entry) = metallib::extract_air_payload(air_bytes, req_entry, req_stage)?;

    let (raw_ll, bitcode_opt) = match payload {
        metallib::AirPayload::Bitcode(bc) => (llvm_dis::disassemble_bitcode_in_memory(bc)?, Some(bc)),
        metallib::AirPayload::LlvmIrText(txt) => (txt.to_string(), None),
    };

    let (mut san_ll, datalayout) = metal2vulkan::tools::sanitize_ll_text_with_datalayout(&raw_ll);
    let m2v_stage = map_stage_to_m2v(req_stage, &san_ll)?;

    if let Some(entry) = resolved_entry.as_deref() {
        san_ll = filter_entry_metadata(&san_ll, m2v_stage, entry);
    }
    if !linked_deps.is_empty() {
        san_ll = build_linked_module(&san_ll, m2v_stage, linked_deps)?;
    }

    let arg_names = extract_air_arg_names(&san_ll, m2v_stage);

    // Run translation on the persistent 64 MiB stack worker thread so complex shaders
    // cannot overflow small secondary thread stacks (512 KiB on macOS) without paying
    // per-call pthread_create + 64 MiB mmap/munmap overhead.
    let mut translated = run_on_persistent_worker(san_ll, datalayout, m2v_stage, raster_samples);

    // If translation failed OR emitted a slow flattened dispatcher loop, retry with LLVM
    // CFG-structurizing passes (level 1: loop-simplify, level 2: structurizecfg) when available.
    if let Some(bc) = bitcode_opt {
        let need_retry = match &translated {
            Err(_) => true,
            Ok((spv, _)) => is_spv_flattened(spv),
        };
        if need_retry && llvm_dis::can_run_passes() {
            for level in 1u32..=2u32 {
                if let Ok(pass_ll) = llvm_dis::disassemble_bitcode_with_passes(bc, level) {
                    let (mut p_san, p_dl) =
                        metal2vulkan::tools::sanitize_ll_text_with_datalayout(&pass_ll);
                    if let Some(entry) = resolved_entry.as_deref() {
                        p_san = filter_entry_metadata(&p_san, m2v_stage, entry);
                    }
                    if !linked_deps.is_empty() {
                        if let Ok(linked) = build_linked_module(&p_san, m2v_stage, linked_deps) {
                            p_san = linked;
                        } else {
                            continue;
                        }
                    }
                    if let Ok((spv2, refl2)) =
                        run_on_persistent_worker(p_san, p_dl, m2v_stage, raster_samples)
                    {
                        if !is_spv_flattened(&spv2) {
                            translated = Ok((spv2, refl2));
                            break;
                        }
                        if translated.is_err() {
                            translated = Ok((spv2, refl2));
                        }
                    }
                }
            }
        }
    }

    let (spv_bytes, reflection) = translated?;

    if spv_bytes.len() % 4 != 0 || spv_bytes.len() < 20 {
        return Err(format!(
            "invalid SPIR-V output byte length ({})",
            spv_bytes.len()
        ));
    }

    let mut words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if m2v_stage == Stage::Kernel {
        words = patch_coherent_buffers(words);
    }

    let spv_info = spirv_inspect::inspect_spirv(&words);

    let mut result: Rdna4AirResult = unsafe { std::mem::zeroed() };

    let is_tess = reflection.tessellation.is_some() || spv_info.exec_model == Some(2);
    result.uses_tessellation = u32::from(is_tess);
    result.stage = if is_tess {
        RDNA4_AIR_STAGE_TESS_EVL
    } else {
        match m2v_stage {
            Stage::Kernel => RDNA4_AIR_STAGE_COMPUTE,
            Stage::Vertex => RDNA4_AIR_STAGE_VERTEX,
            Stage::Fragment => RDNA4_AIR_STAGE_FRAGMENT,
        }
    };

    if let Some(ls) = reflection.local_size {
        result.local_size = ls;
    } else if spv_info.local_size != [0, 0, 0] {
        result.local_size = spv_info.local_size;
    }

    let refl_push = reflection
        .kernel_dispatch
        .and_then(|d| d.push_constant_range())
        .map(|r| r.offset + r.size)
        .unwrap_or(0);
    let frag_push = reflection
        .fragment_sample_positions
        .map(|r| r.offset + r.size)
        .unwrap_or(0);
    result.push_const_size = spv_info.push_const_size.max(refl_push).max(frag_push);

    result.uses_int64 = u32::from(spv_info.uses_int64);
    result.uses_atomics = u32::from(spv_info.uses_atomics);

    // Entry point name: MUST match the actual SPIR-V OpEntryPoint name for VkPipelineShaderStageCreateInfo.pName!
    let entry_final = spv_info
        .entry_name
        .as_deref()
        .or(reflection.entry_point.as_deref())
        .or(resolved_entry.as_deref())
        .unwrap_or("main");
    copy_cstr(&mut result.entry_name, entry_final);

    // Populate descriptor bindings
    let glcore = (flags & RDNA4_AIR_FLAG_GLCORE_IR) != 0;
    let prefix = stage_prefix(result.stage);
    let mut assigned_uniform_buffer = false;

    for rb in &reflection.bindings {
        if (result.num_bindings as usize) >= RDNA4_AIR_MAX_BINDINGS {
            break;
        }
        let Some(kind) = binding_kind(rb) else {
            continue;
        };
        let Some(desc) = rb.descriptor else {
            continue;
        };
        let rw = binding_read_write(rb);
        let size_bytes = binding_size_bytes(rb);

        let name = if rb.kind == ResourceKind::BufferAddressTable {
            "__buffer_address_table".to_string()
        } else if rb.kind == ResourceKind::RayInstanceUserIdTable {
            "__ray_instance_user_id_table".to_string()
        } else if glcore {
            match kind {
                RDNA4_AIR_BIND_TEXTURE => format!("{prefix}tex_{}", rb.metal_index),
                RDNA4_AIR_BIND_SAMPLER => format!("{prefix}smp_{}", rb.metal_index),
                RDNA4_AIR_BIND_BUFFER => {
                    if rb.metal_index >= 18 {
                        format!("ubo_{}", rb.metal_index - 18)
                    } else if rb.metal_index == 0 && rw == 0 && !assigned_uniform_buffer {
                        assigned_uniform_buffer = true;
                        "uniform_buffer".to_string()
                    } else {
                        format!("{prefix}buf_{}", rb.metal_index)
                    }
                }
                _ => format!("{prefix}push_{}", rb.metal_index),
            }
        } else if let Some(arg_name) = arg_names.get(&(kind, rb.metal_index)) {
            arg_name.clone()
        } else {
            match kind {
                RDNA4_AIR_BIND_TEXTURE => format!("tex_{}", rb.metal_index),
                RDNA4_AIR_BIND_SAMPLER => format!("smp_{}", rb.metal_index),
                RDNA4_AIR_BIND_BUFFER => format!("buf_{}", rb.metal_index),
                _ => format!("push_{}", rb.metal_index),
            }
        };

        let slot = &mut result.bindings[result.num_bindings as usize];
        slot.kind = kind;
        slot.metal_index = rb.metal_index;
        slot.vk_set = desc.set;
        slot.vk_binding = desc.binding;
        slot.size_bytes = size_bytes;
        slot.read_write = rw;
        copy_cstr(&mut slot.name, &name);
        result.num_bindings += 1;
    }

    // Populate vertex / stage_in inputs by fusing Metal reflection (which preserves
    // signedness: uint vs int vs float vs half) with SPIR-V OpType inspection.
    let mut spv_input_map: HashMap<u32, (u32, u32)> = HashMap::new();
    for vi in &spv_info.vertex_inputs {
        spv_input_map.insert(vi.location, (vi.scalar_type, vi.components));
    }

    let mut seen_locs: HashMap<u32, usize> = HashMap::new();
    for va in &reflection.vertex_attributes {
        if (result.num_inputs as usize) >= RDNA4_AIR_MAX_INPUTS {
            break;
        }
        let parsed = va.type_name.as_deref().and_then(parse_metal_type_name);
        let spv_ty = spv_input_map.get(&va.location).copied();
        let (scalar_type, components) = match (parsed, spv_ty) {
            (Some((st, c)), _) => (st, c),
            (None, Some((st, c))) => (st, c),
            (None, None) => (RDNA4_AIR_TYPE_FLOAT, 4),
        };
        let idx = result.num_inputs as usize;
        result.inputs[idx] = Rdna4AirVertexInput {
            location: va.location,
            scalar_type,
            components,
        };
        seen_locs.insert(va.location, idx);
        result.num_inputs += 1;
    }

    // Also include tessellation control-point/patch attributes or any SPIR-V vertex inputs
    // not already listed in vertex_attributes.
    if let Some(tess) = &reflection.tessellation {
        for attr in tess
            .control_point_attributes
            .iter()
            .chain(tess.patch_attributes.iter())
        {
            if seen_locs.contains_key(&attr.location)
                || (result.num_inputs as usize) >= RDNA4_AIR_MAX_INPUTS
            {
                continue;
            }
            let (scalar_type, components) = attr
                .type_name
                .as_deref()
                .and_then(parse_metal_type_name)
                .or_else(|| spv_input_map.get(&attr.location).copied())
                .unwrap_or((RDNA4_AIR_TYPE_FLOAT, 4));
            let idx = result.num_inputs as usize;
            result.inputs[idx] = Rdna4AirVertexInput {
                location: attr.location,
                scalar_type,
                components,
            };
            seen_locs.insert(attr.location, idx);
            result.num_inputs += 1;
        }
    }

    for vi in &spv_info.vertex_inputs {
        if seen_locs.contains_key(&vi.location)
            || (result.num_inputs as usize) >= RDNA4_AIR_MAX_INPUTS
        {
            continue;
        }
        if matches!(result.stage, RDNA4_AIR_STAGE_VERTEX | RDNA4_AIR_STAGE_TESS_EVL) {
            let idx = result.num_inputs as usize;
            result.inputs[idx] = Rdna4AirVertexInput {
                location: vi.location,
                scalar_type: vi.scalar_type,
                components: vi.components,
            };
            seen_locs.insert(vi.location, idx);
            result.num_inputs += 1;
        }
    }

    // Sort inputs by ascending location for deterministic reflection
    let n_in = result.num_inputs as usize;
    result.inputs[..n_in].sort_by_key(|a| a.location);

    Ok((words, result))
}

#[no_mangle]
pub extern "C" fn rdna4_air_abi_version() -> u32 {
    RDNA4_AIR_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn rdna4_air_set_raster_sample_count(samples: u32) {
    RASTER_SAMPLES.store(samples, Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn rdna4_air_translate(
    air_data: *const u8,
    air_size: usize,
    entry_name: *const c_char,
    stage: u32,
    flags: u32,
    out: *mut Rdna4AirResult,
) -> c_int {
    rdna4_air_translate_linked(
        air_data,
        air_size,
        entry_name,
        stage,
        flags,
        std::ptr::null(),
        0,
        out,
    )
}

#[no_mangle]
pub unsafe extern "C" fn rdna4_air_translate_linked(
    air_data: *const u8,
    air_size: usize,
    entry_name: *const c_char,
    stage: u32,
    flags: u32,
    deps: *const Rdna4AirLinkedDep,
    num_deps: usize,
    out: *mut Rdna4AirResult,
) -> c_int {
    if out.is_null() {
        return -1;
    }
    *out = std::mem::zeroed();
    let out_ref = &mut *out;

    if air_data.is_null() || air_size == 0 {
        set_error(out_ref, "null or empty AIR input buffer");
        return -2;
    }
    if (num_deps > 0 && deps.is_null()) || num_deps > RDNA4_AIR_MAX_LINKED_DEPS {
        set_error(out_ref, "invalid linked dependency array");
        return -2;
    }

    /*
     * Everything that can panic runs inside catch_unwind: unwinding across an `extern "C"` boundary
     * aborts the host process. The zeroed write and the null checks above it cannot panic.
     */
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rsc_raw = RASTER_SAMPLES.load(Ordering::Relaxed);
        let raster_samples = if rsc_raw > 0 { rsc_raw } else { 1 };

        let slice = std::slice::from_raw_parts(air_data, air_size);
        let req_entry = if entry_name.is_null() {
            None
        } else {
            match CStr::from_ptr(entry_name).to_str() {
                Ok(s) => Some(s),
                Err(_) => return Err("entry_name is not valid UTF-8".to_string()),
            }
        };

        let mut dep_lls: Vec<(String, String)> = Vec::with_capacity(num_deps);
        for i in 0..num_deps {
            let d = &*deps.add(i);
            if d.symbol.is_null() || d.air_data.is_null() || d.air_size == 0 {
                return Err(format!("linked dependency {i} has null symbol or empty buffer"));
            }
            let sym = match CStr::from_ptr(d.symbol).to_str() {
                Ok(s) if !s.is_empty() => s.to_string(),
                _ => return Err(format!("linked dependency {i} symbol is empty or invalid UTF-8")),
            };
            let dep_bytes = std::slice::from_raw_parts(d.air_data, d.air_size);
            let (dep_payload, _) =
                metallib::extract_air_payload(dep_bytes, Some(&sym), stage)?;
            let dep_ll = match dep_payload {
                metallib::AirPayload::Bitcode(bc) => llvm_dis::disassemble_bitcode_in_memory(bc)?,
                metallib::AirPayload::LlvmIrText(txt) => txt.to_string(),
            };
            dep_lls.push((sym, dep_ll));
        }

        translate_impl(slice, req_entry, stage, flags, &dep_lls, raster_samples)
    }));

    match res {
        Ok(Ok((words, mut populated))) => {
            let byte_len = words.len() * std::mem::size_of::<u32>();
            let buf = libc::malloc(byte_len) as *mut u32;
            if buf.is_null() {
                set_error(out_ref, "malloc failed for SPIR-V output buffer");
                return -3;
            }
            std::ptr::copy_nonoverlapping(words.as_ptr(), buf, words.len());
            populated.spirv_words = buf;
            populated.spirv_word_count = words.len();
            *out_ref = populated;
            0
        }
        Ok(Err(msg)) => {
            set_error(out_ref, &msg);
            -4
        }
        Err(panic_val) => {
            let msg = panic_val
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| panic_val.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            set_error(out_ref, &format!("translator panic: {msg}"));
            -5
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn rdna4_air_free(res: *mut Rdna4AirResult) {
    if res.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let r = &mut *res;
        if !r.spirv_words.is_null() {
            libc::free(r.spirv_words as *mut c_void);
            r.spirv_words = std::ptr::null_mut();
            r.spirv_word_count = 0;
        }
    }));
}
