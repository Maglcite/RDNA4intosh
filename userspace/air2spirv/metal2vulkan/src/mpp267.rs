//! Metal 267 (5 Dec 2026): MetalPerformancePrimitives matmul2d without Apple's GPU library.
//!
//! The front end turns `matmul2d<...>::run(A, B, C)` into a call of an "externally defined" function, e.g.
//!   call void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32(ptr desc, ptr A, i32 kindA, ptr B, i32 kindB, ptr C, i32 kindC, i32 threads)
//!   call void @__tensorops_impl_matmul2d_op_run_single_thread_dv_f16_dv_f16_th_f32(ptr desc, ptr A, i32 kindA, ptr B, i32 kindB, ptr C, i32 kindC)
//! that Apple links from MetalPerformancePrimitives.framework/Resources/libTensorOps.rtlib (AIR for Apple GPUs: agx3 intrinsics).
//! Here the call is rewritten at its site: each operand (kind 0 = tensor handle, 1 = handle + i32 offsets, 2 = inline descriptor)
//! becomes (data pointer, extent 0, extent 1, stride 0, stride 1, base element), and the call goes to our own portable function
//! __n48mpp_mm_<spaces/types> (MSL in mpp267/impl.metal, its AIR text embedded from mpp267/impl.ll.txt), linked into the module.
//! Metal 268 adds convolution2d the same way (rank-4 operands, `__n48mpp_cv_*`, see rewrite_conv).
//! Metal 270 added cooperative tensors; Metal 271 int4 / uint4 operands, uint8 cooperative tensors and a left cooperative input read
//! from the lanes without a gather (`__n48mpp_mml_*`).
use std::fmt::Write;

// Metal 270 / 271: the library text (83 MB of AIR for 1721 functions) is embedded LZFSE-compressed in chunks of about 1 MiB of text
// (mpp267/gen.py pack); a process unpacks, with the system's libcompression, only the chunks holding the functions its shaders call.
static LIB_Z: &[u8] = include_bytes!("mpp267/impl.ll.lzfse");
static LIB_IDX: &str = include_str!("mpp267/impl.ll.idx");
#[link(name = "compression")]
extern "C" {
    fn compression_decode_buffer(dst: *mut u8, dst_size: usize, src: *const u8, src_size: usize, scratch: *mut std::ffi::c_void, algorithm: i32) -> usize;
}
struct LibIndex {
    /// (offset, compressed size, text size) per chunk
    chunks: Vec<(usize, usize, usize)>,
    /// function name -> chunk
    funcs: std::collections::HashMap<String, usize>,
}
fn lib_index() -> &'static LibIndex {
    static IDX: std::sync::OnceLock<LibIndex> = std::sync::OnceLock::new();
    IDX.get_or_init(|| {
        let mut x = LibIndex { chunks: Vec::new(), funcs: std::collections::HashMap::new() };
        for l in LIB_IDX.lines() {
            let w: Vec<&str> = l.split(' ').collect();
            match (w.first(), w.len()) {
                (Some(&"C"), 4) => x.chunks.push((w[1].parse().unwrap_or(0), w[2].parse().unwrap_or(0), w[3].parse().unwrap_or(0))),
                (Some(&"F"), 3) => {
                    x.funcs.insert(w[1].to_string(), w[2].parse().unwrap_or(usize::MAX));
                }
                _ => {}
            }
        }
        x
    })
}
fn lib_chunk(i: usize) -> Option<&'static str> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, &'static str>>> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut map = cache.lock().ok()?;
    if let Some(t) = map.get(&i) {
        return Some(t);
    }
    let &(off, zlen, len) = lib_index().chunks.get(i)?;
    let src = LIB_Z.get(off..off + zlen)?;
    let mut buf = vec![0u8; len];
    // 0x801 = COMPRESSION_LZFSE
    let got = unsafe { compression_decode_buffer(buf.as_mut_ptr(), len, src.as_ptr(), src.len(), std::ptr::null_mut(), 0x801) };
    if got != len {
        return None;
    }
    // kept for the life of the process (a chunk is unpacked at most once)
    let text: &'static str = Box::leak(String::from_utf8(buf).ok()?.into_boxed_str());
    map.insert(i, text);
    Some(text)
}

fn library(name: &str) -> Option<String> {
    let lib = lib_chunk(*lib_index().funcs.get(name)?)?;
    let tag = format!(";N48MPP {name}\n");
    let at = lib.find(&tag)? + tag.len();
    let end = lib[at..].find(";N48MPP ").map_or(lib.len(), |e| at + e);
    Some(lib[at..end].to_string())
}

fn ptype(sp: &str) -> Option<(&'static str, u32)> {
    match sp {
        "dv" => Some(("ptr addrspace(1)", 1)),
        "tg" => Some(("ptr addrspace(3)", 3)),
        "th" => Some(("ptr", 0)),
        _ => None,
    }
}

/// `<sa>_<ta>_<sb>_<tb>_<sc>_<tc>` -> the three (space, type) pairs.
fn parse_variant(v: &str) -> Option<[(String, String); 3]> {
    let p: Vec<&str> = v.split('_').collect();
    if p.len() != 6 {
        return None;
    }
    let pair = |i: usize| -> Option<(String, String)> {
        ptype(p[i])?;
        if !matches!(p[i + 1], "f16" | "f32" | "b16" | "bf" | "i8" | "ui8" | "i32" | "i4" | "ui4") {
            return None;
        }
        Some((p[i].to_string(), p[i + 1].to_string()))
    };
    Some([pair(0)?, pair(2)?, pair(4)?])
}

/// An operand's alloca: (struct type, path to the handle, paths to the [2 x i32] / [4 x i32] / [1 x i32] slice offsets).
type OperandPath = (String, String, Option<String>, Option<String>, Option<String>);
/// One operand of rank `rk` (2 for matmul2d, 4 for convolution2d) -> lines computing (ptr, d0.., s0.., base); `fwd` gives an inline
/// descriptor's data operand + address space.
fn operand(o: &mut String, p: &str, x: &str, kind: u32, sp: &str, rk: usize, fwd: &dyn Fn(&str) -> Option<(String, u32)>, paths: &dyn Fn(&str) -> Option<OperandPath>) -> Option<String> {
    let (ptr, xs, ss, base) = operand_parts(o, p, x, kind, sp, rk, fwd, paths)?;
    Some(format!("{ptr}, {}, {}, {base}", xs.join(", "), ss.join(", ")))
}
/// (pointer, extents, strides, base element), each with its type.
fn operand_parts(o: &mut String, p: &str, x: &str, kind: u32, sp: &str, rk: usize, fwd: &dyn Fn(&str) -> Option<(String, u32)>, paths: &dyn Fn(&str) -> Option<OperandPath>) -> Option<(String, Vec<String>, Vec<String>, String)> {
    let (pt, asp) = ptype(sp)?;
    match kind {
        0 | 1 => {
            if asp != 1 {
                return None;
            }
            // The operand is the caller's own tensor object (an alloca of its struct type): address its members with that type.
            let (ty, hpath, o2, o4, o1) = paths(x)?;
            let opath = match rk { 4 => o4, 1 => o1, _ => o2 };
            writeln!(o, "  {p}hp = getelementptr inbounds {ty}, ptr {x}, i64 0{hpath}").ok()?;
            writeln!(o, "  {p}h = load ptr addrspace(1), ptr {p}hp, align 8").ok()?;
            if kind == 0 {
                for k in 0..rk {
                    writeln!(o, "  {p}o{k} = add i64 0, 0").ok()?;
                }
            } else {
                let opath = opath?;
                for k in 0..rk {
                    writeln!(o, "  {p}q{k}p = getelementptr inbounds {ty}, ptr {x}, i64 0{opath}, i64 {k}").ok()?;
                    writeln!(o, "  {p}q{k} = load i32, ptr {p}q{k}p, align 4").ok()?;
                    writeln!(o, "  {p}o{k} = sext i32 {p}q{k} to i64").ok()?;
                }
            }
            writeln!(o, "  {p}dp = getelementptr inbounds %n48.mrec, ptr addrspace(1) {p}h, i64 0, i32 0").ok()?;
            writeln!(o, "  {p}d = load ptr addrspace(1), ptr addrspace(1) {p}dp, align 8").ok()?;
            for k in 0..rk {
                writeln!(o, "  {p}e{k}p = getelementptr inbounds %n48.mrec, ptr addrspace(1) {p}h, i64 0, i32 4, i64 {k}").ok()?;
                writeln!(o, "  {p}e{k} = load i64, ptr addrspace(1) {p}e{k}p, align 8").ok()?;
                writeln!(o, "  {p}x{k} = sub i64 {p}e{k}, {p}o{k}").ok()?;
                writeln!(o, "  {p}s{k}p = getelementptr inbounds %n48.mrec, ptr addrspace(1) {p}h, i64 0, i32 5, i64 {k}").ok()?;
                writeln!(o, "  {p}s{k} = load i64, ptr addrspace(1) {p}s{k}p, align 8").ok()?;
                writeln!(o, "  {p}b{k} = mul i64 {p}o{k}, {p}s{k}").ok()?;
            }
            writeln!(o, "  {p}c0 = add i64 {p}b0, 0").ok()?;
            for k in 1..rk {
                writeln!(o, "  {p}c{k} = add i64 {p}c{}, {p}b{k}", k - 1).ok()?;
            }
            writeln!(o, "  {p}base = add i64 {p}c{}, 0", rk - 1).ok()?;
            let xs: Vec<String> = (0..rk).map(|k| format!("i64 {p}x{k}")).collect();
            let ss: Vec<String> = (0..rk).map(|k| format!("i64 {p}s{k}")).collect();
            Some((format!("ptr addrspace(1) {p}d"), xs, ss, format!("i64 {p}base")))
        }
        2 => {
            let data = match fwd(x) {
                Some((d, a)) if a == asp => d,
                _ if asp == 1 => {
                    writeln!(o, "  {p}dp = getelementptr inbounds %n48.pt1, ptr {x}, i64 0, i32 0").ok()?;
                    writeln!(o, "  {p}d = load ptr addrspace(1), ptr {p}dp, align 8").ok()?;
                    format!("{p}d")
                }
                _ => return None,
            };
            for (f, t) in [(3, "x"), (4, "s")] {
                for k in 0..rk {
                    writeln!(o, "  {p}{t}{k}p = getelementptr inbounds %n48.pt1, ptr {x}, i64 0, i32 {f}, i64 {k}").ok()?;
                    writeln!(o, "  {p}{t}{k} = load i64, ptr {p}{t}{k}p, align 8").ok()?;
                }
            }
            let xs: Vec<String> = (0..rk).map(|k| format!("i64 {p}x{k}")).collect();
            let ss: Vec<String> = (0..rk).map(|k| format!("i64 {p}s{k}")).collect();
            Some((format!("{pt} {data}"), xs, ss, "i64 0".to_string()))
        }
        _ => None,
    }
}


/// Named struct types of the module: name -> member type texts.
fn struct_types(ll: &str) -> std::collections::HashMap<String, Vec<String>> {
    let mut m = std::collections::HashMap::new();
    for l in ll.lines() {
        let t = l.trim_start();
        if !t.starts_with('%') { continue; }
        let Some((name, body)) = t.split_once(" = type ") else { continue };
        let body = body.trim();
        let body = body.strip_prefix('<').and_then(|b| b.strip_suffix('>')).unwrap_or(body);
        let Some(inner) = body.strip_prefix('{').and_then(|b| b.strip_suffix('}')) else { continue };
        m.insert(name.trim().to_string(), crate::tensor266::split_args_pub(inner).iter().map(|x| x.trim().to_string()).collect());
    }
    m
}
/// Index path (", i32 a, i32 b ...") from `ty` to the first member whose type satisfies `want`, depth first.
fn path_to(types: &std::collections::HashMap<String, Vec<String>>, ty: &str, want: &dyn Fn(&str) -> bool, depth: usize) -> Option<String> {
    if depth > 8 { return None; }
    let members = types.get(ty)?;
    for (i, m) in members.iter().enumerate() {
        if want(m) { return Some(format!(", i32 {i}")); }
        if m.starts_with('%') { if let Some(rest) = path_to(types, m, want, depth + 1) { return Some(format!(", i32 {i}{rest}")); } }
    }
    None
}
/// Per function: operand SSA -> (its alloca's struct type, path to the handle, paths to the [2 x i32] / [4 x i32] slice offsets).
fn operand_paths(body: &[&str], types: &std::collections::HashMap<String, Vec<String>>) -> std::collections::HashMap<String, OperandPath> {
    use std::collections::HashMap;
    let mut alloca: HashMap<String, String> = HashMap::new();
    let mut alias: HashMap<String, String> = HashMap::new();
    for l in body {
        let t = l.trim_start();
        if let Some((res, rest)) = t.split_once(" = alloca ") {
            let ty = rest.split(", align").next().unwrap_or("").trim();
            if ty.starts_with('%') { alloca.insert(res.trim().to_string(), ty.to_string()); }
        } else if let Some((res, rest)) = t.split_once(" = bitcast ptr ") {
            if let Some(src) = rest.trim_end().strip_suffix(" to ptr") { alias.insert(res.trim().to_string(), src.trim().to_string()); }
        }
    }
    let mut out = HashMap::new();
    let names: Vec<String> = alloca.keys().chain(alias.keys()).cloned().collect();
    for n in names {
        let mut r = n.clone();
        for _ in 0..16 { match alias.get(&r) { Some(x) => r = x.clone(), None => break } }
        let Some(ty) = alloca.get(&r) else { continue };
        let Some(h) = path_to(types, ty, &|m| m == "ptr addrspace(1)", 0) else { continue };
        let off2 = path_to(types, ty, &|m| m == "[2 x i32]", 0);
        let off4 = path_to(types, ty, &|m| m == "[4 x i32]", 0);
        let off1 = path_to(types, ty, &|m| m == "[1 x i32]", 0);
        out.insert(n, (ty.clone(), h, off2, off4, off1));
    }
    out
}

/// Metal 268: `__tensorops_impl_convolution2d_op_run_<sa>_<ta>_<sw>_<tw>_<sd>_<td>(desc, A, kindA, W, kindW, D, kindD, threads, ptr int2 offset)`
/// -> `__n48mpp_cv_<variant>(desc, A rank 4, W rank 4, D rank 4, threads, offset)`.
fn rewrite_conv(line: &str, serial: usize, fwd: &dyn Fn(&str) -> Option<(String, u32)>, paths: &dyn Fn(&str) -> Option<OperandPath>) -> Option<(String, String)> {
    let at = line.find("@__tensorops_impl_convolution2d_op_run_")?;
    let open = at + line[at..].find('(')?;
    let variant = line[at + 1..open].strip_prefix("__tensorops_impl_convolution2d_op_run_")?;
    let ops = parse_variant(variant)?;
    if ops.iter().any(|(sp, _)| sp == "th") {
        return None;
    }
    let close = line.rfind(')')?;
    let args = crate::tensor266::split_args_pub(&line[open + 1..close]);
    if args.len() != 9 {
        return None;
    }
    let last = |a: &str| a.trim().rsplit(' ').next().unwrap_or("").to_string();
    let p = format!("%n48c{serial}.");
    let mut o = String::new();
    let mut parts = Vec::new();
    for (i, (sp, _)) in ops.iter().enumerate() {
        let x = last(args[1 + 2 * i]);
        let kind = last(args[2 + 2 * i]).parse::<u32>().ok()?;
        parts.push(operand(&mut o, &format!("{p}{i}"), &x, kind, sp, 4, fwd, paths)?);
    }
    let callee = format!("__n48mpp_cv_{variant}");
    writeln!(o, "  call void @{callee}(ptr {}, {}, {}, {}, i32 {}, ptr {})", last(args[0]), parts[0], parts[1], parts[2], last(args[7]), last(args[8])).ok()?;
    Some((o, callee))
}

fn rewrite_call(line: &str, serial: usize, fwd: &dyn Fn(&str) -> Option<(String, u32)>, paths: &dyn Fn(&str) -> Option<OperandPath>) -> Option<(String, String)> {
    if line.contains("@__tensorops_impl_convolution2d_op_run_") {
        return rewrite_conv(line, serial, fwd, paths);
    }
    let at = line.find("@__tensorops_impl_matmul2d_op_run_")?;
    let open = at + line[at..].find('(')?;
    let name = &line[at + 1..open];
    let rest = name.strip_prefix("__tensorops_impl_matmul2d_op_run_")?;
    let (single, variant) = match rest.strip_prefix("single_thread_") {
        Some(v) => (true, v),
        None => (false, rest),
    };
    let ops = parse_variant(variant)?;
    let close = line.rfind(')')?;
    let args = crate::tensor266::split_args_pub(&line[open + 1..close]);
    if args.len() != if single { 7 } else { 8 } {
        return None;
    }
    let last = |a: &str| a.trim().rsplit(' ').next().unwrap_or("").to_string();
    let desc = last(args[0]);
    let threads = if single { "1".to_string() } else { last(args[7]) };
    let p = format!("%n48m{serial}.");
    let mut o = String::new();
    let mut parts = Vec::new();
    for (i, (sp, _)) in ops.iter().enumerate() {
        let x = last(args[1 + 2 * i]);
        let kind = last(args[2 + 2 * i]).parse::<u32>().ok()?;
        parts.push(operand(&mut o, &format!("{p}{i}"), &x, kind, sp, 2, fwd, paths)?);
    }
    let callee = format!("__n48mpp_mm_{variant}");
    writeln!(o, "  call void @{callee}(ptr {desc}, {}, {}, {}, i32 {threads}, i32 {})", parts[0], parts[1], parts[2], single as u32).ok()?;
    Some((o, callee))
}

/// Metal 268: the front end copies a constant op descriptor (`@_ZTAX...convolution2d_descriptor...`, template parameter object)
/// into the descriptor alloca with llvm.memcpy, which the translator cannot do from a constant global. The scalar values of the
/// initializer -> (global name, values); the copy then becomes one typed store per member of the alloca's own type.
fn descriptor_globals(ll: &str) -> std::collections::HashMap<String, Vec<String>> {
    let mut m = std::collections::HashMap::new();
    for l in ll.lines() {
        if !l.starts_with("@_ZTAX") || !l.contains("tensor_ops") || !l.contains(" constant ") || l.contains("zeroinitializer") {
            continue;
        }
        let Some((name, rest)) = l.split_once(" = ") else { continue };
        let Some(init) = rest.split_once(" constant ").map(|x| x.1) else { continue };
        let mut vals = Vec::new();
        let b = init.as_bytes();
        let mut i = 0;
        while i + 4 < b.len() {
            if b[i] == b'i' && (init[i..].starts_with("i32 ") || init[i..].starts_with("i8 ")) && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
                let w = if init[i..].starts_with("i32 ") { 4 } else { 3 };
                let num: String = init[i + w..].chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
                if !num.is_empty() {
                    vals.push(format!("{} {}", &init[i..i + w - 1], num));
                }
                i += w;
            } else {
                i += 1;
            }
        }
        m.insert(name.trim().to_string(), vals);
    }
    m
}
/// The store lines replacing `memcpy(dst, @G, ...)`, or None. Members: vectors take their lane count of values, scalars one,
/// padding arrays none.
fn descriptor_copy(line: &str, globals: &std::collections::HashMap<String, Vec<String>>, allocas: &std::collections::HashMap<String, String>, types: &std::collections::HashMap<String, Vec<String>>, serial: usize) -> Option<String> {
    let t = line.trim_start();
    if !t.starts_with("call void @llvm.memcpy.p0.p0.i64(") {
        return None;
    }
    let open = t.find('(')?;
    let args = crate::tensor266::split_args_pub(&t[open + 1..t.rfind(')')?]);
    let last = |a: &str| a.trim().rsplit(' ').next().unwrap_or("").to_string();
    let (dst, src) = (last(args.first()?), last(args.get(1)?));
    let vals = globals.get(&src)?;
    let ty = allocas.get(&dst)?;
    let members = types.get(ty)?;
    let mut o = String::new();
    let mut k = 0;
    for (i, m) in members.iter().enumerate() {
        if m.starts_with('[') {
            continue;
        }
        let lanes = if let Some(v) = m.strip_prefix('<') { v.split(' ').next()?.parse::<usize>().ok()? } else { 1 };
        let elem = if lanes > 1 { m.rsplit(' ').next()?.trim_end_matches('>').to_string() } else { m.clone() };
        let vs = vals.get(k..k + lanes)?;
        if vs.iter().any(|v| !v.starts_with(&format!("{elem} "))) {
            return None;
        }
        k += lanes;
        let value = if lanes > 1 { format!("<{}>", vs.join(", ")) } else { vs[0].split(' ').nth(1)?.to_string() };
        writeln!(o, "  %n48d{serial}.{i} = getelementptr inbounds {ty}, ptr {dst}, i64 0, i32 {i}").ok()?;
        writeln!(o, "  store {m} {value}, ptr %n48d{serial}.{i}, align 4").ok()?;
    }
    if k != vals.len() {
        return None;
    }
    Some(o)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Metal 270: cooperative destination tensors (`op.get_destination_cooperative_tensor<...>()`, matmul2d and convolution2d).
//
// The front end sizes the object with a call (`alloca i8, i64 %size`, %size = <cooperative_tensor>.MTL_SIZEAS() -> ..._data_size(...))
// and reaches everything else through "externally defined" functions that take the object's address. Here the object becomes a typed
// array of the element type holding this thread's part of the destination (see n48_part in mpp267/impl_head.metal), and each call
// becomes either a typed GEP (element pointer) or a call of a small library function `__n48mpp_co_*`.
// Not done: cooperative *inputs* (left / right operands), reductions, get_element_index: those calls stay and the shader is refused.
#[derive(Clone, Debug)]
struct Coop {
    dims: [i64; 4],
    elem: &'static str,
    suffix: &'static str,
    bytes: u64,
    cap: u64,
}
impl Coop {
    fn total(&self) -> i64 {
        self.dims.iter().product()
    }
}
fn datatype(code: &str) -> Option<(&'static str, &'static str, u64)> {
    match code.trim().parse::<i64>().ok()? as u32 {
        0x1000_0020 => Some(("float", "f32", 4)),
        0x1000_0010 => Some(("half", "f16", 2)),
        0x2000_0020 | 0x20 => Some(("i32", "i32", 4)),
        0x2000_0008 => Some(("i8", "i8", 1)),
        // Metal 271: uint8 is its own element type (270 read it as int8)
        0x8 => Some(("i8", "ui8", 1)),
        0x9000_0010 => Some(("bfloat", "b16", 2)),
        _ => None,
    }
}
fn last_tok(a: &str) -> String {
    a.trim().rsplit(' ').next().unwrap_or("").to_string()
}
/// (result prefix "%x = " or "", callee name, argument texts) of a call line.
fn call_parts(line: &str) -> Option<(String, String, Vec<String>)> {
    let t = line.trim_start();
    let at = t.find("@__tensorops_impl_")?;
    let open = at + t[at..].find('(')?;
    let close = t.rfind(')')?;
    let res = match t.split_once(" = ") {
        Some((r, rest)) if r.starts_with('%') && rest.contains("call ") && t.find(" = ")? < at => format!("{r} = "),
        _ => String::new(),
    };
    let args = crate::tensor266::split_args_pub(&t[open + 1..close]).iter().map(|a| a.trim().to_string()).collect();
    Some((res, t[at + 1..open].to_string(), args))
}
/// The value of an i32 operand that only depends on constants and the SIMD-group width (32 here), inside one function body.
fn static_value(body: &[&str], v: &str, depth: usize) -> Option<u64> {
    if let Ok(n) = v.parse::<u64>() {
        return Some(n);
    }
    if depth > 8 || !v.starts_with('%') {
        return None;
    }
    let def = format!("{v} = ");
    let line = body.iter().map(|l| l.trim_start()).find(|l| l.starts_with(&def))?;
    let rhs = &line[def.len()..];
    if rhs.contains("@air.get_simdgroup_size") {
        return Some(32);
    }
    let mut w = rhs.split_whitespace().filter(|x| !matches!(*x, "nuw" | "nsw" | "tail"));
    let op = w.next()?;
    if !matches!(op, "shl" | "mul") {
        return None;
    }
    let _ty = w.next()?;
    let a = static_value(body, w.next()?.trim_end_matches(','), depth + 1)?;
    let b = static_value(body, w.next()?.trim_end_matches(','), depth + 1)?;
    if op == "shl" { a.checked_shl(b as u32) } else { a.checked_mul(b) }
}
struct CoopCall {
    /// "mm" or "cv"
    op: &'static str,
    /// what the call does: data_size, init, num, valid, elem, coord, load, store, copy, destroy; matmul2d also copyin, compat,
    /// reduce0 / reduce1 (rows / columns), itcompat, mapidx
    what: &'static str,
    dims: [i64; 4],
    /// arguments after the descriptor (matmul2d) / without the descriptor pointer (convolution2d)
    rest: Vec<String>,
    /// address space + element type of a load / store tensor ("dv", "f32")
    tensor: Option<(String, String)>,
    /// matmul2d operand: 0 left input, 1 right input, 2 destination, 3 reduction destination
    operand: u8,
    /// datatype code of the object's elements, when the call names it
    elem_dt: Option<String>,
    /// copyin / compat: the source destination's dims
    src_dims: Option<[i64; 4]>,
}
/// matmul2d descriptor (m, n, k) of 7 flattened scalars.
fn mnk(a: &[String]) -> Option<(i64, i64, i64)> {
    let int = |x: &String| last_tok(x).parse::<i64>().ok();
    Some((int(a.first()?)?, int(a.get(1)?)?, int(a.get(2)?)?))
}
/// dims of matmul2d operand `idx` (dimension 0 innermost): left [K, M], right [N, K], destination [N, M].
fn mm_dims(idx: i64, m: i64, n: i64, k: i64) -> Option<[i64; 4]> {
    let d = match idx {
        0 => [k, m, 1, 1],
        1 => [n, k, 1, 1],
        2 => [n, m, 1, 1],
        _ => return None,
    };
    d.iter().all(|x| *x > 0).then_some(d)
}
/// Where the (left, right, destination) datatype triple starts in a cooperative call's `rest`.
fn triple_at(what: &str) -> Option<usize> {
    match what {
        "data_size" => Some(0),
        "init" => Some(1),
        "valid" | "elem" => Some(2),
        "coord" => Some(5),
        "load" => Some(4),
        "store" => Some(3),
        _ => None,
    }
}
/// Decodes a cooperative-tensor helper call of either API generation (macOS 26.0: `cooperative_destination_*`, no operand
/// index; 26.2: `cooperative_tensor_*` with the operand index first: 0 left input, 1 right input, 2 destination), the reduction
/// destination calls and the reductions themselves.
fn coop_call(name: &str, args: &[String], globals: &std::collections::HashMap<String, Vec<String>>, dmap: &std::collections::HashMap<String, String>) -> Option<CoopCall> {
    let int = |a: &String| last_tok(a).parse::<i64>().ok();
    let mk = |what: &'static str, dims: [i64; 4], rest: Vec<String>, tensor: Option<(String, String)>, operand: u8| {
        let elem_dt = triple_at(what).and_then(|t| rest.get(t + (operand.min(2) as usize))).map(|x| last_tok(x));
        CoopCall { op: "mm", what, dims, rest, tensor, operand, elem_dt, src_dims: None }
    };
    let ldst = |t: &str| -> Option<(&'static str, (String, String))> {
        let (w, v) = if let Some(v) = t.strip_prefix("load_") { ("load", v) } else { ("store", t.strip_prefix("store_")?) };
        let (sp, ty) = v.split_once('_')?;
        Some((w, (sp.to_string(), ty.to_string())))
    };
    if let Some(t) = name.strip_prefix("__tensorops_impl_matmul2d_op_cooperative_destination_reduce_") {
        // (desc7, src data, dst data, identity, op, dtL, dtR)
        let (dir, ty) = t.split_once('_')?;
        let (m, n, _) = mnk(args)?;
        let what = match dir { "rows" => "reduce0", "columns" => "reduce1", _ => return None };
        let mut c = mk(what, [n, m, 1, 1], args.get(7..)?.to_vec(), Some((String::new(), ty.to_string())), 2);
        c.elem_dt = None;
        return (m > 0 && n > 0).then_some(c);
    }
    if name == "__tensorops_impl_matmul2d_op_cooperative_destination_is_iterator_compatible" {
        return Some(mk("itcompat", [1, 1, 1, 1], vec![], None, 2));
    }
    if let Some(t) = name.strip_prefix("__tensorops_impl_matmul2d_op_cooperative_reduction_destination_") {
        // the reduction destination: rank 1, L = M (dim 0, rows) or N (dim 1, columns); `rest` is rebuilt in the destination layout
        let a = args;
        let dims_of = |desc: &[String], dim: &String| -> Option<[i64; 4]> {
            let (m, n, _) = mnk(desc)?;
            let l = if int(dim)? == 0 { m } else { n };
            (l > 0).then_some([l, 1, 1, 1])
        };
        let join = |head: &[String], tail: &[String]| -> Vec<String> { head.iter().chain(tail.iter()).cloned().collect() };
        let c = match t {
            "data_size" => mk("data_size", dims_of(a.get(..7)?, a.get(7)?)?, a.get(8..)?.to_vec(), None, 3),
            "tensor_init" => mk("init", dims_of(a.get(1..8)?, a.get(8)?)?, join(&a[..1], a.get(9..)?), None, 3),
            "tensor_num_elements" => mk("num", dims_of(a.get(..7)?, a.get(8)?)?, join(&a[7..8], a.get(9..)?), None, 3),
            "tensor_is_valid_element" => mk("valid", dims_of(a.get(..7)?, a.get(8)?)?, join(&a[7..8], a.get(9..)?), None, 3),
            "tensor_get_element_pointer" => mk("elem", [1, 1, 1, 1], a.get(7..)?.to_vec(), None, 3),
            "tensor_get_coordinate" => mk("coord", dims_of(a.get(..7)?, a.get(7)?)?, a.get(8..)?.to_vec(), None, 3),
            "tensor_map_index" => mk("mapidx", [1, 1, 1, 1], vec![], None, 3),
            _ => {
                // (desc7, ct, tensor, kind, dim, threads, dtL, dtR) -> [ct, tensor, kind, (rank 1,) dtL, dtR, threads]
                let (w, tensor) = ldst(t.strip_prefix("tensor_")?)?;
                let mut rest = a.get(7..10)?.to_vec();
                if w == "load" {
                    rest.push("i32 1".to_string());
                }
                rest.extend(a.get(12..14)?.iter().cloned());
                rest.push(a.get(11)?.clone());
                mk(w, dims_of(a.get(..7)?, a.get(10)?)?, rest, Some(tensor), 3)
            }
        };
        return Some(c);
    }
    if let Some(rest) = name.strip_prefix("__tensorops_impl_matmul2d_op_cooperative_") {
        let (new_api, tail) = match rest.strip_prefix("tensor_") {
            Some(t) => (true, t),
            None => (false, rest.strip_prefix("destination_tensor_").or_else(|| rest.strip_prefix("destination_"))?),
        };
        let mut a = args;
        let mut idx = 2;
        if new_api {
            idx = int(a.first()?)?;
            a = &a[1..];
        }
        if tail == "copy" || tail == "is_compatible_as_input" {
            // (descriptor dst, descriptor src, [dst,] src, 6 datatypes, threads)
            if a.len() < 15 {
                return None;
            }
            let (m, n, k) = mnk(&a[..7])?;
            let (ms, ns, _) = mnk(&a[7..14])?;
            let dims = mm_dims(idx, m, n, k)?;
            let src = mm_dims(2, ms, ns, 1)?;
            if idx == 2 {
                // a destination copy: both layouts must be the same destination
                if tail != "copy" || a[..7].iter().zip(&a[7..14]).any(|(x, y)| last_tok(x) != last_tok(y)) {
                    return None;
                }
                return Some(mk("copy", dims, a[14..].to_vec(), None, 2));
            }
            let mut c = mk(if tail == "copy" { "copyin" } else { "compat" }, dims, a[14..].to_vec(), None, idx as u8);
            // copy: rest = [dst, src, dtL, dtR, dtE (dst), dtL, dtR, dtE (src), threads]
            if tail == "copy" {
                c.elem_dt = Some(last_tok(c.rest.get(2 + idx as usize)?));
            }
            c.src_dims = Some(src);
            return Some(c);
        }
        if a.len() < 7 {
            return None;
        }
        let (m, n, k) = mnk(a)?;
        let dims = mm_dims(idx, m, n, k)?;
        let (what, tensor) = match tail {
            "data_size" => ("data_size", None),
            "init" => ("init", None),
            "num_elements" => ("num", None),
            "is_valid_element" => ("valid", None),
            "get_element_pointer" => ("elem", None),
            "get_coordinate" => ("coord", None),
            t => {
                let (w, v) = ldst(t)?;
                (w, Some(v))
            }
        };
        return Some(mk(what, dims, a[7..].to_vec(), tensor, idx as u8));
    }
    let (what, tensor, desc_at) = if let Some(t) = name.strip_prefix("__tensorops_impl_conv2d_cooperative_destination_") {
        match t {
            "data_size" => ("data_size", None, 0),
            "tensor_init" => ("init", None, 1),
            "tensor_num_elements" => ("num", None, 0),
            "tensor_is_valid_element" => ("valid", None, 0),
            "tensor_elements" => ("elem", None, usize::MAX),
            "tensor_get_coordinate" => ("coord", None, 0),
            "tensor_destory" => ("destroy", None, usize::MAX),
            "tensor_copy" | "tensor_move" => ("copy", None, 2),
            _ => return None,
        }
    } else {
        let t = name.strip_prefix("__tensorops_impl_convolution2d_op_cooperative_destination_tensor_")?;
        let (w, v) = if let Some(v) = t.strip_prefix("load_") { ("load", v) } else { ("store", t.strip_prefix("store_")?) };
        let (sp, ty) = v.split_once('_')?;
        (w, Some((sp.to_string(), if ty == "bf" { "b16".to_string() } else { ty.to_string() })), 0)
    };
    let mut rest = args.to_vec();
    let mut dims = [1i64; 4];
    if desc_at != usize::MAX {
        let d = last_tok(args.get(desc_at)?);
        let g = if d.starts_with('@') { d } else { dmap.get(&d)?.clone() };
        let vals = globals.get(&g)?;
        for (k, slot) in dims.iter_mut().enumerate() {
            *slot = vals.get(k)?.split(' ').nth(1)?.parse::<i64>().ok()?;
        }
        if dims.iter().any(|d| *d <= 0) {
            return None;
        }
        rest.remove(desc_at);
    }
    Some(CoopCall { op: "cv", what, dims, rest, tensor, operand: 2, elem_dt: None, src_dims: None })
}
/// Function name -> the cooperative tensor its `..._data_size` call describes (the MTL_SIZEAS function calls the layout's
/// thread_storage_size, which calls data_size with the scope's thread count).
fn coop_sizes(lines: &[&str], globals: &std::collections::HashMap<String, Vec<String>>) -> std::collections::HashMap<String, Coop> {
    use std::collections::HashMap;
    let mut funcs: Vec<(String, usize, usize)> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if !l.starts_with("define ") {
            continue;
        }
        let Some(at) = l.find('@') else { continue };
        let Some(open) = l[at..].find('(') else { continue };
        let end = lines[i..].iter().position(|x| x.starts_with('}')).map_or(lines.len(), |e| i + e);
        funcs.push((l[at + 1..at + open].trim_matches('"').to_string(), i, end));
    }
    let mut out: HashMap<String, Coop> = HashMap::new();
    let none = HashMap::new();
    for (name, a, b) in &funcs {
        let body = &lines[*a..*b];
        for l in body {
            if !l.contains("_data_size(") {
                continue;
            }
            let Some((_, callee, args)) = call_parts(l) else { continue };
            let Some(c) = coop_call(&callee, &args, globals, &none) else { continue };
            if c.what != "data_size" {
                continue;
            }
            // matmul2d: (dtLeft, dtRight, dtDestination, threads); convolution2d: (dtDestination, dtActivation, dtWeights, threads)
            let n = c.rest.len();
            if n < 4 {
                continue;
            }
            let pos = if c.op == "cv" { n - 4 } else { match c.operand { 0 => n - 4, 1 => n - 3, _ => n - 2 } };
            let Some((elem, suffix, bytes)) = datatype(&last_tok(&c.rest[pos])) else { continue };
            let total: i64 = c.dims.iter().product();
            let threads = static_value(body, &last_tok(&c.rest[n - 1]), 0).unwrap_or(1).max(1);
            let width = if threads <= 1 { 1 } else { (threads / 32).max(1) * 32 };
            let cap = (total as u64).div_ceil(width);
            if cap == 0 || cap > 4096 {
                continue;
            }
            out.insert(name.clone(), Coop { dims: c.dims, elem, suffix, bytes, cap });
        }
    }
    for _ in 0..3 {
        for (name, a, b) in &funcs {
            if out.contains_key(name) {
                continue;
            }
            let hit = lines[*a..*b].iter().find_map(|l| {
                let at = l.find(" @")?;
                if !l.contains("call ") {
                    return None;
                }
                let open = l[at..].find('(')?;
                out.get(l[at + 2..at + open].trim_matches('"')).cloned()
            });
            if let Some(c) = hit {
                out.insert(name.clone(), c);
            }
        }
    }
    out
}
/// Per function: the cooperative tensor objects (allocas sized by a size function, plus their pointer aliases), the descriptor
/// allocas that are copies of a constant descriptor, and the type of every alloca.
struct CoopFn {
    /// i32 values of this function that are compile-time constants (the SIMD-group width and products of it)
    statics: std::collections::HashMap<String, u64>,
    tensors: std::collections::HashMap<String, Coop>,
    descs: std::collections::HashMap<String, String>,
    allocas: std::collections::HashMap<String, String>,
}
fn coop_function(body: &[&str], sizes: &std::collections::HashMap<String, Coop>) -> CoopFn {
    use std::collections::HashMap;
    let mut size_val: HashMap<String, Coop> = HashMap::new();
    let mut f = CoopFn { statics: HashMap::new(), tensors: HashMap::new(), descs: HashMap::new(), allocas: HashMap::new() };
    for l in body {
        let t = l.trim_start();
        if let Some((res, rest)) = t.split_once(" = ") {
            if rest.contains("@air.get_simdgroup_size") || rest.starts_with("shl ") || rest.starts_with("mul ") {
                if let Some(v) = static_value(body, res.trim(), 0) {
                    f.statics.insert(res.trim().to_string(), v);
                }
            }
        }
    }
    let mut alias: Vec<(String, String)> = Vec::new();
    for l in body {
        let t = l.trim_start();
        if let Some((res, rest)) = t.split_once(" = ") {
            let res = res.trim().to_string();
            if rest.contains("call ") && rest.contains(" i64 @") {
                if let Some(at) = rest.find(" i64 @") {
                    if let Some(open) = rest[at..].find('(') {
                        if let Some(c) = sizes.get(rest[at + 6..at + open].trim_matches('"')) {
                            size_val.insert(res.clone(), c.clone());
                        }
                    }
                }
            } else if let Some(a) = rest.strip_prefix("alloca ") {
                let mut parts = a.split(", ");
                let ty = parts.next().unwrap_or("").trim().to_string();
                if ty == "i8" {
                    if let Some(c) = parts.next().and_then(|n| n.trim().strip_prefix("i64 ")).and_then(|n| size_val.get(n.trim())) {
                        f.tensors.insert(res.clone(), c.clone());
                    }
                }
                f.allocas.insert(res, ty);
            } else if let Some(src) = rest.strip_prefix("bitcast ptr ").and_then(|r| r.trim_end().strip_suffix(" to ptr")) {
                alias.push((res, src.trim().to_string()));
            }
        } else if t.starts_with("call void @llvm.memcpy.p0.p0.i64(") {
            if let (Some(open), Some(close)) = (t.find('('), t.rfind(')')) {
                let args = crate::tensor266::split_args_pub(&t[open + 1..close]);
                if args.len() >= 2 && last_tok(args[1]).starts_with("@_ZTAX") {
                    f.descs.insert(last_tok(args[0]), last_tok(args[1]));
                }
            }
        }
    }
    for _ in 0..4 {
        for (a, src) in &alias {
            if let Some(c) = f.tensors.get(src).cloned() {
                f.tensors.insert(a.clone(), c);
            }
            if let Some(t) = f.allocas.get(src).cloned() {
                f.allocas.insert(a.clone(), t);
            }
            // a descriptor copy is made through the alias; the calls use the alloca (or the other way round)
            if let Some(g) = f.descs.get(a).cloned() {
                f.descs.insert(src.clone(), g);
            } else if let Some(g) = f.descs.get(src).cloned() {
                f.descs.insert(a.clone(), g);
            }
        }
    }
    f
}
/// LLVM type, suffix and size of an element-type suffix.
fn suffix_type(t: &str) -> Option<(&'static str, &'static str, u64)> {
    match t {
        "f32" => Some(("float", "f32", 4)),
        "f16" => Some(("half", "f16", 2)),
        "i32" => Some(("i32", "i32", 4)),
        "i8" => Some(("i8", "i8", 1)),
        "ui8" => Some(("i8", "ui8", 1)),
        "b16" | "bf" => Some(("bfloat", "b16", 2)),
        _ => None,
    }
}
/// The lines replacing one cooperative helper call, the library functions they need and allocas to put in the entry block, or
/// None to leave the call (unsupported).
#[allow(clippy::too_many_arguments)]
fn rewrite_coop(line: &str, serial: usize, f: &CoopFn, globals: &std::collections::HashMap<String, Vec<String>>, fwd: &dyn Fn(&str) -> Option<(String, u32)>, paths: &dyn Fn(&str) -> Option<OperandPath>) -> Option<(String, Vec<String>, Vec<String>)> {
    let (res, name, args) = call_parts(line)?;
    let p = format!("%n48k{serial}.");
    let mut o = String::new();
    let static_threads = |a: &str| -> Option<u64> { a.parse::<u64>().ok().or_else(|| f.statics.get(a).copied()) };
    // run with a cooperative destination: (desc, L, kindL, R, kindR, storage, threads[, offset])
    for (prefix, rk, lib) in [("__tensorops_impl_matmul2d_op_run_cooperative_", 2usize, "__n48mpp_mmco_"), ("__tensorops_impl_convolution2d_op_run_cooperative_", 4, "__n48mpp_cvco_")] {
        let Some(v) = name.strip_prefix(prefix) else { continue };
        let parts: Vec<&str> = v.split('_').collect();
        if parts.len() == 5 && matches!(parts[0], "dv" | "tg") && matches!(parts[2], "dv" | "tg") {
            if args.len() != if rk == 2 { 7 } else { 8 } {
                return None;
            }
            let mut ops = Vec::new();
            for i in 0..2 {
                let kind = last_tok(&args[2 + 2 * i]).parse::<u32>().ok()?;
                ops.push(operand(&mut o, &format!("{p}{i}"), &last_tok(&args[1 + 2 * i]), kind, parts[2 * i], rk, fwd, paths)?);
            }
            let callee = format!("{lib}{v}");
            library(&callee)?;
            let tail = if rk == 4 { format!(", ptr {}", last_tok(&args[7])) } else { String::new() };
            writeln!(o, "  call void @{callee}(ptr {}, {}, {}, ptr {}, i32 {}{tail})", last_tok(&args[0]), ops[0], ops[1], last_tok(&args[5]), last_tok(&args[6])).ok()?;
            return Some((o, vec![callee], vec![]));
        }
        if rk != 2 {
            return None;
        }
        // matmul2d with cooperative inputs (one SIMD group): each cooperative input is gathered whole into every lane (a private
        // array), then the run reads it as a thread tensor; the destination is a tensor or a cooperative destination.
        let mut ops: Vec<(String, String)> = Vec::new();
        let mut i = 0;
        while i < parts.len() {
            if matches!(parts[i], "dv" | "tg" | "th") {
                ops.push((parts[i].to_string(), parts.get(i + 1)?.to_string()));
                i += 2;
            } else {
                ops.push(("co".to_string(), parts[i].to_string()));
                i += 1;
            }
        }
        if ops.len() != 3 || ops.iter().any(|(sp, _)| sp == "th") || !ops[..2].iter().any(|(sp, _)| sp == "co") {
            return None;
        }
        let want = 2 + ops.iter().map(|(sp, _)| if sp == "co" { 1 } else { 2 }).sum::<usize>();
        if args.len() != want {
            return None;
        }
        let d = last_tok(&args[0]);
        let th = last_tok(args.last()?);
        if ops[0].0 == "co" {
            // Metal 271: left input cooperative: the run reads it from the lanes (no gather); a cooperative right input is still
            // gathered whole into every lane (needs the descriptor's N and K)
            let mut texts = vec![format!("ptr {}", last_tok(&args[1]))];
            let mut at = 2;
            let mut callees = Vec::new();
            let mut hoist = Vec::new();
            for (j, (sp, ty)) in ops.iter().enumerate().skip(1) {
                if sp == "co" && j == 2 {
                    texts.push(format!("ptr {}", last_tok(&args[at])));
                    at += 1;
                } else if sp == "co" {
                    let g = if d.starts_with('@') { d.clone() } else { f.descs.get(&d)?.clone() };
                    let vals = globals.get(&g)?;
                    let num = |k: usize| -> Option<i64> { vals.get(k)?.split(' ').nth(1)?.parse::<i64>().ok() };
                    let (n, k) = (num(1)?, num(2)?);
                    if n <= 0 || k <= 0 || n * k > 4096 {
                        return None;
                    }
                    let (lt, suf, _) = suffix_type(ty)?;
                    let x = last_tok(&args[at]);
                    at += 1;
                    hoist.push(format!("  {p}f{j} = alloca [{} x {lt}], align 16\n", n * k));
                    let ga = format!("__n48mpp_co_ga_{suf}");
                    writeln!(o, "  call void @{ga}(ptr {x}, ptr {p}f{j}, i64 {}, i32 {th})", n * k).ok()?;
                    callees.push(ga);
                    texts.push(format!("ptr {p}f{j}, i64 {n}, i64 {k}, i64 1, i64 {n}, i64 0"));
                } else {
                    let kind = last_tok(&args[at + 1]).parse::<u32>().ok()?;
                    texts.push(operand(&mut o, &format!("{p}{j}"), &last_tok(&args[at]), kind, sp, 2, fwd, paths)?);
                    at += 2;
                }
            }
            let callee = format!("__n48mpp_mml_{v}");
            library(&callee)?;
            writeln!(o, "  call void @{callee}(ptr {d}, {}, {}, {}, i32 {th})", texts[0], texts[1], texts[2]).ok()?;
            callees.push(callee);
            return Some((o, callees, hoist));
        }
        let g = if d.starts_with('@') { d.clone() } else { f.descs.get(&d)?.clone() };
        let vals = globals.get(&g)?;
        let num = |k: usize| -> Option<i64> { vals.get(k)?.split(' ').nth(1)?.parse::<i64>().ok() };
        let (m, n, k) = (num(0)?, num(1)?, num(2)?);
        if m <= 0 || n <= 0 || k <= 0 || m * k > 4096 || n * k > 4096 {
            return None;
        }
        let mut callees = Vec::new();
        let mut hoist = Vec::new();
        let mut texts = Vec::new();
        let mut at = 1;
        for (j, (sp, ty)) in ops.iter().enumerate() {
            if sp == "co" {
                let x = last_tok(&args[at]);
                at += 1;
                if j == 2 {
                    texts.push(format!("ptr {x}"));
                    continue;
                }
                let (lt, suf, _) = suffix_type(ty)?;
                let (d0, d1) = if j == 0 { (k, m) } else { (n, k) };
                hoist.push(format!("  {p}f{j} = alloca [{} x {lt}], align 16\n", d0 * d1));
                let ga = format!("__n48mpp_co_ga_{suf}");
                writeln!(o, "  call void @{ga}(ptr {x}, ptr {p}f{j}, i64 {}, i32 {th})", d0 * d1).ok()?;
                callees.push(ga);
                texts.push(format!("ptr {p}f{j}, i64 {d0}, i64 {d1}, i64 1, i64 {d0}, i64 0"));
            } else {
                let kind = last_tok(&args[at + 1]).parse::<u32>().ok()?;
                texts.push(operand(&mut o, &format!("{p}{j}"), &last_tok(&args[at]), kind, sp, 2, fwd, paths)?);
                at += 2;
            }
        }
        let callee = format!("__n48mpp_mmi_{v}");
        library(&callee)?;
        writeln!(o, "  call void @{callee}(ptr {d}, {}, {}, {}, i32 {th})", texts[0], texts[1], texts[2]).ok()?;
        callees.push(callee);
        return Some((o, callees, hoist));
    }
    let c = coop_call(&name, &args, globals, &f.descs)?;
    let total: i64 = c.dims.iter().product();
    let threads = || c.rest.last().map(|a| last_tok(a));
    // what the call itself says about the object: element type, and the capacity for its thread count
    let call_info = || -> Option<Coop> {
        let (elem, suffix, bytes) = match &c.tensor {
            Some((_, t)) => suffix_type(t)?,
            None => datatype(c.elem_dt.as_deref()?)?,
        };
        let th = static_threads(&threads()?)?.max(1);
        let width = if th <= 1 { 1 } else { (th / 32).max(1) * 32 };
        Some(Coop { dims: c.dims, elem, suffix, bytes, cap: (total as u64).div_ceil(width).max(1) })
    };
    // the object's storage as a pointer to its first element: an object of this function (retyped alloca), else the pointer
    // the call was given (a parameter, or an element pointer of the object)
    let storage = |o: &mut String, tag: &str, ct: &str| -> Option<(String, Coop)> {
        if let Some(info) = f.tensors.get(ct) {
            if info.total() != total {
                return None;
            }
            writeln!(o, "  {p}{tag} = getelementptr inbounds [{} x {}], ptr {ct}, i64 0, i64 0", info.cap, info.elem).ok()?;
            return Some((format!("{p}{tag}"), info.clone()));
        }
        Some((ct.to_string(), call_info()?))
    };
    match c.what {
        "data_size" => {
            // (datatypes..., threads): the object's size in bytes; the alloca itself is retyped by the caller
            let n = c.rest.len();
            let pos = if c.op == "cv" { n.checked_sub(4)? } else { match c.operand { 0 => n.checked_sub(4)?, 1 => n.checked_sub(3)?, _ => n.checked_sub(2)? } };
            let (_, _, bytes) = datatype(&last_tok(c.rest.get(pos)?))?;
            let cap = f.tensors.values().find(|t| t.total() == total && t.bytes == bytes).map_or(total as u64, |t| t.cap);
            writeln!(o, "  {res}add i64 0, {}", cap * bytes).ok()?;
            Some((o, vec![], vec![]))
        }
        "destroy" => Some((o, vec![], vec![])),
        "itcompat" => {
            // a reduction destination keeps other elements in a lane than its source: map_iterator is never offered
            writeln!(o, "  {res}icmp eq i32 0, 1").ok()?;
            Some((o, vec![], vec![]))
        }
        "mapidx" => {
            writeln!(o, "  {res}add i16 0, -1").ok()?;
            Some((o, vec![], vec![]))
        }
        "compat" => {
            writeln!(o, "  {res}icmp eq i32 0, {}", if c.src_dims == Some(c.dims) { 0 } else { 1 }).ok()?;
            Some((o, vec![], vec![]))
        }
        "copyin" => {
            // a destination becomes an input of the same shape (left: its N is K; right: its M is K): same linear order, same
            // division among the lanes, so each lane converts its own elements; any other shape is left as initialised
            if c.src_dims != Some(c.dims) {
                return Some((o, vec![], vec![]));
            }
            let (dst, info) = storage(&mut o, "dst", &last_tok(c.rest.first()?))?;
            let src = last_tok(c.rest.get(1)?);
            let (_, ssuf, _) = datatype(&last_tok(c.rest.get(7)?))?;
            let callee = if ssuf == info.suffix { format!("__n48mpp_co_cp_{ssuf}") } else { format!("__n48mpp_co_cv_{}_{ssuf}", info.suffix) };
            writeln!(o, "  call void @{callee}(ptr {dst}, ptr {src}, i64 {total}, i32 {})", threads()?).ok()?;
            Some((o, vec![callee], vec![]))
        }
        "reduce0" | "reduce1" => {
            // (src data, dst data, identity, op, dtL, dtR)
            let (_, ty) = c.tensor.clone()?;
            let (lt, suf, _) = suffix_type(&ty)?;
            let callee = format!("__n48mpp_co_red_{suf}");
            writeln!(o, "  call void @{callee}(ptr {}, ptr {}, i64 {}, i64 {}, i32 {}, {lt} {}, i32 {})", last_tok(c.rest.first()?), last_tok(c.rest.get(1)?), c.dims[1], c.dims[0], if c.what == "reduce0" { 0 } else { 1 }, last_tok(c.rest.get(2)?), last_tok(c.rest.get(3)?)).ok()?;
            Some((o, vec![callee], vec![]))
        }
        "init" => {
            let (ct, info) = storage(&mut o, "ct", &last_tok(c.rest.first()?))?;
            let callee = format!("__n48mpp_co_init_{}", info.suffix);
            writeln!(o, "  call void @{callee}(ptr {ct}, i64 {total}, i32 {})", threads()?).ok()?;
            Some((o, vec![callee], vec![]))
        }
        "copy" => {
            let (dst, info) = storage(&mut o, "dst", &last_tok(c.rest.first()?))?;
            let (src, _) = storage(&mut o, "src", &last_tok(c.rest.get(1)?))?;
            let callee = format!("__n48mpp_co_cp_{}", info.suffix);
            writeln!(o, "  call void @{callee}(ptr {dst}, ptr {src}, i64 {total}, i32 {})", threads()?).ok()?;
            Some((o, vec![callee], vec![]))
        }
        "num" => {
            writeln!(o, "  {res}call zeroext i16 @__n48mpp_co_num(i64 {total}, i32 {})", threads()?).ok()?;
            Some((o, vec!["__n48mpp_co_num".to_string()], vec![]))
        }
        "valid" => {
            // (storage, i16 index, ..., threads)
            writeln!(o, "  {res}call zeroext i1 @__n48mpp_co_valid(i16 zeroext {}, i64 {total}, i32 {})", last_tok(c.rest.get(1)?), threads()?).ok()?;
            Some((o, vec!["__n48mpp_co_valid".to_string()], vec![]))
        }
        "elem" => {
            // (storage, i16 index, ...): index -1 = the storage itself (handed to run)
            let ct = last_tok(c.rest.first()?);
            let idx = last_tok(c.rest.get(1)?);
            let whole = idx == "-1" || idx == "65535";
            if let Some(info) = f.tensors.get(&ct) {
                if whole {
                    writeln!(o, "  {res}getelementptr inbounds [{} x {}], ptr {ct}, i64 0, i64 0", info.cap, info.elem).ok()?;
                } else {
                    writeln!(o, "  {p}i = zext i16 {idx} to i64").ok()?;
                    writeln!(o, "  {res}getelementptr inbounds [{} x {}], ptr {ct}, i64 0, i64 {p}i", info.cap, info.elem).ok()?;
                }
            } else {
                let (lt, _, _) = datatype(c.elem_dt.as_deref()?)?;
                if whole {
                    writeln!(o, "  {res}getelementptr inbounds {lt}, ptr {ct}, i64 0").ok()?;
                } else {
                    writeln!(o, "  {p}i = zext i16 {idx} to i64").ok()?;
                    writeln!(o, "  {res}getelementptr inbounds {lt}, ptr {ct}, i64 {p}i").ok()?;
                }
            }
            Some((o, vec![], vec![]))
        }
        "coord" => {
            // matmul2d: (storage, i16 index, ptr coords, coordinate type, threads, ...); convolution2d: (storage, i16 index, dt, ptr coords, coordinate type, ..., threads)
            let (coords, cty, th) = if c.op == "mm" { (last_tok(c.rest.get(2)?), last_tok(c.rest.get(3)?), last_tok(c.rest.get(4)?)) } else { (last_tok(c.rest.get(3)?), last_tok(c.rest.get(4)?), threads()?) };
            if !matches!(datatype(&cty), Some(("i32", _, _))) {
                return None;
            }
            let aty = f.allocas.get(&coords)?;
            let rank = aty.strip_prefix('[')?.strip_suffix(" x i32]")?.parse::<usize>().ok()?;
            if rank == 0 || rank > 4 {
                return None;
            }
            writeln!(o, "  {p}v = call <4 x i32> @__n48mpp_co_coord(i16 zeroext {}, i64 {}, i64 {}, i64 {}, i64 {}, i32 {th})", last_tok(c.rest.get(1)?), c.dims[0], c.dims[1], c.dims[2], c.dims[3]).ok()?;
            for k in 0..rank {
                writeln!(o, "  {p}e{k} = extractelement <4 x i32> {p}v, i64 {k}").ok()?;
                writeln!(o, "  {p}p{k} = getelementptr inbounds {aty}, ptr {coords}, i64 0, i64 {k}").ok()?;
                writeln!(o, "  store i32 {p}e{k}, ptr {p}p{k}, align 4").ok()?;
            }
            Some((o, vec!["__n48mpp_co_coord".to_string()], vec![]))
        }
        "load" | "store" => {
            // load: (storage, tensor, kind, rank, ..., threads); store: (storage, tensor, kind, ..., threads)
            let (sp, ty) = c.tensor.clone()?;
            let (ct, info) = storage(&mut o, "ct", &last_tok(c.rest.first()?))?;
            if info.suffix != ty {
                return None;
            }
            let kind = last_tok(c.rest.get(2)?).parse::<u32>().ok()?;
            let full = if c.op == "cv" { 4 } else if c.operand == 3 { 1 } else { 2 };
            let rank = if c.what == "load" { last_tok(c.rest.get(3)?).parse::<usize>().ok()? } else { full };
            if rank != 1 && rank != full {
                return None;
            }
            ptype(&sp).filter(|_| sp != "th")?;
            let (ptr, mut xs, mut ss, base) = operand_parts(&mut o, &format!("{p}t"), &last_tok(c.rest.get(1)?), kind, &sp, rank, fwd, paths)?;
            xs.resize(4, "i64 1".to_string());
            ss.resize(4, "i64 0".to_string());
            let callee = format!("__n48mpp_co_{}_{sp}_{ty}", if c.what == "load" { "ld" } else { "st" });
            let rank_arg = if c.what == "load" { format!(", i32 {rank}") } else { String::new() };
            writeln!(o, "  call void @{callee}(ptr {ct}, {ptr}, {}, {}, {base}{rank_arg}, i64 {}, i64 {}, i64 {}, i64 {}, i32 {})", xs.join(", "), ss.join(", "), c.dims[0], c.dims[1], c.dims[2], c.dims[3], threads()?).ok()?;
            Some((o, vec![callee], vec![]))
        }
        _ => None,
    }
}

fn kill_mpp267() -> bool {
    #[cfg(all(not(test), not(debug_assertions)))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| std::path::Path::new("/private/tmp/n48m-nompp267").exists())
    }
    #[cfg(any(test, debug_assertions))]
    {
        std::path::Path::new("/private/tmp/n48m-nompp267").exists()
    }
}

fn kill_coop270() -> bool {
    #[cfg(all(not(test), not(debug_assertions)))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| std::path::Path::new("/private/tmp/n48m-nocoop270").exists())
    }
    #[cfg(any(test, debug_assertions))]
    {
        std::path::Path::new("/private/tmp/n48m-nocoop270").exists()
    }
}

pub fn lower(ll: &str) -> String {
    let ops = |t: &str| t.contains("@__tensorops_impl_matmul2d_op_") || t.contains("@__tensorops_impl_convolution2d_op_") || t.contains("@__tensorops_impl_conv2d_");
    if !ops(ll) || kill_mpp267() {
        return ll.to_string();
    }
    let lines: Vec<&str> = ll.lines().collect();
    let mut out = String::with_capacity(ll.len() + 4096);
    let mut fmap = std::collections::HashMap::new();
    let types = struct_types(ll);
    let mut pmap = std::collections::HashMap::new();
    let globals = descriptor_globals(ll);
    let mut amap: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut need: Vec<String> = Vec::new();
    let mut serial = 0;
    let mut typed = false;
    // Metal 270: cooperative destination tensors (kill file: the calls stay and the shader is refused, as before 270)
    let coop_on = !kill_coop270();
    let sizes = if coop_on { coop_sizes(&lines, &globals) } else { std::collections::HashMap::new() };
    let mut cf = CoopFn { statics: std::collections::HashMap::new(), tensors: std::collections::HashMap::new(), descs: std::collections::HashMap::new(), allocas: std::collections::HashMap::new() };
    // allocas a rewrite needs (gathered cooperative inputs) go to the entry block of their function
    let mut hoist: Vec<String> = Vec::new();
    let mut entry_at = 0usize;
    let mut label_next = false;
    for (li, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if label_next {
            label_next = false;
            if !line.starts_with(' ') && t.ends_with(':') {
                out.push_str(line);
                out.push('\n');
                entry_at = out.len();
                continue;
            }
        }
        if t.starts_with('}') && !line.starts_with(' ') && !hoist.is_empty() {
            out.insert_str(entry_at, &hoist.concat());
            hoist.clear();
        }
        if !typed && (t.starts_with("define ") || t.starts_with("declare ") || t.starts_with('@')) {
            out.push_str("%n48.moff = type { [2 x i32], ptr addrspace(1) }\n%n48.mrec = type { ptr addrspace(1), i64, i32, i32, [16 x i64], [16 x i64], i64, i64 }\n");
            typed = true;
        }
        if t.starts_with("define ") {
            let end = lines[li..].iter().position(|l| l.trim_start().starts_with('}')).map_or(lines.len(), |e| li + e);
            fmap = crate::tensor266::private_inits_pub(&lines[li..end]);
            pmap = operand_paths(&lines[li..end], &types);
            cf = coop_function(&lines[li..end], &sizes);
            amap.clear();
            let mut alias: std::collections::HashMap<String, String> = std::collections::HashMap::new();
            for l in &lines[li..end] {
                let t = l.trim_start();
                if let Some((res, rest)) = t.split_once(" = alloca ") {
                    let ty = rest.split(", align").next().unwrap_or("").trim();
                    if ty.starts_with('%') { amap.insert(res.trim().to_string(), ty.to_string()); }
                } else if let Some((res, rest)) = t.split_once(" = bitcast ptr ") {
                    if let Some(src) = rest.trim_end().strip_suffix(" to ptr") { alias.insert(res.trim().to_string(), src.trim().to_string()); }
                }
            }
            for (a, src) in &alias {
                let mut r = src.clone();
                for _ in 0..16 { match alias.get(&r) { Some(x) => r = x.clone(), None => break } }
                if let Some(ty) = amap.get(&r).cloned() { amap.insert(a.clone(), ty); }
            }
        }
        if !globals.is_empty() && t.starts_with("call void @llvm.memcpy.p0.p0.i64(") {
            if let Some(stores) = descriptor_copy(line, &globals, &amap, &types, serial) {
                serial += 1;
                out.push_str(&stores);
                continue;
            }
        }
        if t.starts_with("declare ") && ops(t) {
            continue;
        }
        if !cf.tensors.is_empty() {
            // the object itself: `%x = alloca i8, i64 %size, align A` -> an array of its element type
            if let Some((res, rest)) = t.split_once(" = alloca i8, i64 ") {
                if let Some(c) = cf.tensors.get(res.trim()) {
                    let align = rest.split(", align ").nth(1).unwrap_or("4").trim();
                    out.push_str(&format!("  {} = alloca [{} x {}], align {align}\n", res.trim(), c.cap, c.elem));
                    continue;
                }
            }
            // the header's own element loops (`((thread T *)this)[i]`): index the array type
            if let Some((res, rest)) = t.split_once(" = getelementptr inbounds ") {
                let parts = crate::tensor266::split_args_pub(rest);
                if parts.len() == 3 {
                    if let Some(c) = parts[1].trim().strip_prefix("ptr ").and_then(|b| cf.tensors.get(b.trim())) {
                        if parts[0].trim() == c.elem {
                            out.push_str(&format!("  {} = getelementptr inbounds [{} x {}], {}, i64 0, {}\n", res.trim(), c.cap, c.elem, parts[1].trim(), parts[2].trim()));
                            continue;
                        }
                    }
                }
            }
        }
        if t.contains("call ") && ops(t) {
            let fwd = |d: &str| fmap.get(d).cloned();
            let paths = |x: &str| pmap.get(x).cloned();
            if coop_on && (t.contains("cooperative") || t.contains("@__tensorops_impl_conv2d_")) {
                if let Some((repl, callees, allocas)) = rewrite_coop(line, serial, &cf, &globals, &fwd, &paths) {
                    serial += 1;
                    out.push_str(&repl);
                    hoist.extend(allocas);
                    for c in callees {
                        if !need.contains(&c) {
                            need.push(c);
                        }
                    }
                    continue;
                }
            } else if let Some((repl, callee)) = rewrite_call(line, serial, &fwd, &paths) {
                serial += 1;
                out.push_str(&repl);
                if !need.contains(&callee) {
                    need.push(callee);
                }
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
        if t.starts_with("define ") {
            entry_at = out.len();
            label_next = true;
        }
    }
    let mut modules = Vec::new();
    for n in &need {
        let Some(m) = library(n) else { return ll.to_string() };
        out.push_str(&format!("declare void @{n}()\n"));
        modules.push(m);
    }
    match crate::linked_functions::link_extern_definitions(&out, &modules) {
        Ok(linked) => linked,
        Err(_) => ll.to_string(),
    }
}
