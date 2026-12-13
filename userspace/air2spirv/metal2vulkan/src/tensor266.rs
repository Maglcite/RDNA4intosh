//! Metal 266 (5 Dec 2026): Metal 4 tensors in shaders, lowered in the LLVM text before anything else reads it.
//!
//! The front end leaves a tensor as an opaque handle (`ptr addrspace(1)`, argument metadata `air.tensor`) and four intrinsics:
//!   air.get_extent_global_tensor.iN(handle, i16 rank, i16 dim)
//!   air.get_stride_global_tensor.iN(handle, i16 rank, i16 dim)
//!   air.is_null_global_tensor(handle)
//!   air.get_data_pointer_typed_global_tensor.{s|u}.iN.{global|constant}(handle, i16 rank, ptr indices, i8 element type)
//! The driver's handle is the address of the tensor's record (its gpuResourceID): { data address, data type, rank, element bytes,
//! dimensions[16], strides[16] (in elements), span, count } = 296 bytes. So a tensor argument becomes an ordinary argument buffer with
//! that struct (exactly what the front end emits for `const device N48Tensor &`), and the intrinsics become loads from it.
//! Thread-local tensors (tensor_inline, runtime slices) keep their intrinsics and are refused by name further down, as before.
use std::fmt::Write;

const RECORD_BYTES: u32 = 296;
const KILL: &str = "/private/tmp/n48m-notensor266";

fn operand(arg: &str) -> &str {
    arg.trim().rsplit(' ').next().unwrap_or("")
}

/// Top-level comma split of a call's argument text (`addrspace(1)` has parentheses of its own).
pub fn split_args_pub(s: &str) -> Vec<&str> { split_args(s) }
fn split_args(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0i32, 0usize);
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if !s[start..].trim().is_empty() {
        out.push(&s[start..]);
    }
    out
}

fn int_bits(t: &str) -> Option<u32> {
    match t {
        "i16" => Some(16),
        "i32" => Some(32),
        "i64" => Some(64),
        _ => None,
    }
}

/// One call line -> its replacement lines, or None when the line is not one of the four intrinsics (or not in the expected shape).
fn lower_call(line: &str, serial: usize) -> Option<String> {
    let at = line.find("@air.")?;
    let open = at + line[at..].find('(')?;
    let name = &line[at + 5..open];
    if !name.ends_with("_global_tensor") && !name.contains("_global_tensor.") {
        return None;
    }
    let head = &line[..at];
    let res = head.split(" = ").next().filter(|_| head.contains(" = "))?.trim();
    if !res.starts_with('%') || !(head.contains(" call ") || head.contains("= call ")) {
        return None;
    }
    let mut depth = 0i32;
    let mut close = None;
    for (i, c) in line[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let args = split_args(&line[open + 1..close?]);
    let t = operand(args.first()?);
    if !t.starts_with('%') && !t.starts_with('@') {
        return None;
    }
    let p = format!("%n48t{serial}.");
    let mut o = String::new();
    if name == "is_null_global_tensor" {
        writeln!(o, "  {res} = icmp eq ptr addrspace(1) {t}, null").ok()?;
        return Some(o);
    }
    let field = if name.starts_with("get_extent_global_tensor.") {
        Some(4)
    } else if name.starts_with("get_stride_global_tensor.") {
        Some(5)
    } else {
        None
    };
    if let Some(field) = field {
        if args.len() != 3 {
            return None;
        }
        let ty = name.rsplit('.').next()?;
        let bits = int_bits(ty)?;
        let d = operand(args[2]);
        let index = if d.starts_with('%') {
            writeln!(o, "  {p}i = zext i16 {d} to i64").ok()?;
            format!("{p}i")
        } else {
            d.parse::<u16>().ok().filter(|n| *n < 16)?.to_string()
        };
        writeln!(o, "  {p}p = getelementptr inbounds %n48.tensor266, ptr addrspace(1) {t}, i64 0, i32 {field}, i64 {index}").ok()?;
        if bits == 64 {
            writeln!(o, "  {res} = load i64, ptr addrspace(1) {p}p, align 8").ok()?;
        } else {
            writeln!(o, "  {p}v = load i64, ptr addrspace(1) {p}p, align 8").ok()?;
            writeln!(o, "  {res} = trunc i64 {p}v to {ty}").ok()?;
        }
        return Some(o);
    }
    let rest = name.strip_prefix("get_data_pointer_typed_global_tensor.")?;
    let mut parts = rest.split('.');
    let (sign, ty, space) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || args.len() != 4 {
        return None;
    }
    let bits = int_bits(ty)?;
    let ext = match sign {
        "s" => "sext",
        "u" => "zext",
        _ => return None,
    };
    let (st, asp) = match space {
        "global" => ("%n48.tensor266", 1),
        "constant" => ("%n48.tensor266c", 2),
        _ => return None,
    };
    let rank = operand(args[1]).parse::<u32>().ok().filter(|n| *n <= 16)?;
    let idx = operand(args[2]);
    if !idx.starts_with('%') && rank > 0 {
        return None;
    }
    let mut sum = String::from("0");
    for k in 0..rank {
        writeln!(o, "  {p}i{k}p = getelementptr inbounds [{rank} x {ty}], ptr {idx}, i64 0, i64 {k}").ok()?;
        writeln!(o, "  {p}i{k} = load {ty}, ptr {p}i{k}p, align {}", bits / 8).ok()?;
        let wide = if bits == 64 {
            format!("{p}i{k}")
        } else {
            writeln!(o, "  {p}x{k} = {ext} {ty} {p}i{k} to i64").ok()?;
            format!("{p}x{k}")
        };
        writeln!(o, "  {p}s{k}p = getelementptr inbounds {st}, ptr addrspace(1) {t}, i64 0, i32 5, i64 {k}").ok()?;
        writeln!(o, "  {p}s{k} = load i64, ptr addrspace(1) {p}s{k}p, align 8").ok()?;
        writeln!(o, "  {p}m{k} = mul i64 {wide}, {p}s{k}").ok()?;
        if k == 0 {
            sum = format!("{p}m0");
        } else {
            writeln!(o, "  {p}a{k} = add i64 {sum}, {p}m{k}").ok()?;
            sum = format!("{p}a{k}");
        }
    }
    writeln!(o, "  {p}bp = getelementptr inbounds {st}, ptr addrspace(1) {t}, i64 0, i32 3").ok()?;
    writeln!(o, "  {p}b = load i32, ptr addrspace(1) {p}bp, align 4").ok()?;
    writeln!(o, "  {p}bx = zext i32 {p}b to i64").ok()?;
    writeln!(o, "  {p}o = mul i64 {sum}, {p}bx").ok()?;
    writeln!(o, "  {p}dp = getelementptr inbounds {st}, ptr addrspace(1) {t}, i64 0, i32 0").ok()?;
    writeln!(o, "  {p}d = load ptr addrspace({asp}), ptr addrspace(1) {p}dp, align 8").ok()?;
    writeln!(o, "  {res} = getelementptr inbounds i8, ptr addrspace({asp}) {p}d, i64 {p}o").ok()?;
    Some(o)
}

/// `!"key", i32 N` inside a metadata node.
fn meta_i32(line: &str, key: &str) -> Option<u32> {
    let k = format!("!\"{key}\", i32 ");
    let at = line.find(&k)? + k.len();
    line[at..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

fn meta_id(line: &str) -> Option<u32> {
    let rest = line.strip_prefix('!')?;
    let end = rest.find(" = ")?;
    rest[..end].parse().ok()
}

/// The struct description of the record, as the front end writes it for the equivalent MSL struct. `asp` is the data pointer's address space.
fn struct_info(first: u32, asp: u32) -> String {
    let access = if asp == 2 { "air.read" } else { "air.read_write" };
    let mut o = String::new();
    let f = |i: u32| first + 1 + i;
    let _ = writeln!(o, "!{first} = !{{i32 0, i32 8, i32 0, !\"char\", !\"data\", !\"air.indirect_argument\", !{}, i32 8, i32 8, i32 0, !\"ulong\", !\"dtype\", !\"air.indirect_argument\", !{}, i32 16, i32 4, i32 0, !\"uint\", !\"rank\", !\"air.indirect_argument\", !{}, i32 20, i32 4, i32 0, !\"uint\", !\"bytes\", !\"air.indirect_argument\", !{}, i32 24, i32 8, i32 16, !\"ulong\", !\"dims\", !\"air.indirect_argument\", !{}, i32 152, i32 8, i32 16, !\"ulong\", !\"strides\", !\"air.indirect_argument\", !{}, i32 280, i32 8, i32 0, !\"ulong\", !\"span\", !\"air.indirect_argument\", !{}, i32 288, i32 8, i32 0, !\"ulong\", !\"count\", !\"air.indirect_argument\", !{}}}", f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7));
    let _ = writeln!(o, "!{} = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"{access}\", !\"air.address_space\", i32 {asp}, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"char\", !\"air.arg_name\", !\"data\"}}", f(0));
    for (i, (ty, name, loc)) in [("ulong", "dtype", 1), ("uint", "rank", 2), ("uint", "bytes", 3), ("ulong", "dims", 4), ("ulong", "strides", 20), ("ulong", "span", 36), ("ulong", "count", 37)].iter().enumerate() {
        let _ = writeln!(o, "!{} = !{{i32 {}, !\"air.indirect_constant\", !\"air.location_index\", i32 {loc}, i32 1, !\"air.arg_type_name\", !\"{ty}\", !\"air.arg_name\", !\"{name}\"}}", f(i as u32 + 1), i + 1);
    }
    o
}


// ---- Metal 267: thread-local tensor descriptors (tensor_inline, the operands MetalPerformancePrimitives builds) ----
// The front end sizes the descriptor with air.get_descriptor_size_tensor and allocates it as a dynamic `alloca i8`; it is filled by
// air.init_strided_private_tensor.iN.<space>(desc, i16 rank, data, ptr extents, ptr strides, i8 element type) and read by
// air.get_{extent,stride}_private_tensor.iN / air.get_data_pointer_typed_private_tensor.{s|u}.iN.<space> / air.is_null_private_tensor.
// Ours: { data pointer in its own address space, i32 rank | null << 16, i32 element bytes, i64 dims[16], i64 strides[16] } = 272 bytes.
const DESC_BYTES: u32 = 272;
fn space_of(name: &str) -> Option<u32> {
    match name {
        "private" => Some(0),
        "global" => Some(1),
        "constant" => Some(2),
        "local" => Some(3),
        _ => None,
    }
}
fn type_bytes(code: u32) -> Option<u32> {
    // 0 float, 1 half, 2 bfloat, 3 char, 4 uchar, 5 short, 6 ushort, 7 int, 8 uint
    [4u32, 2, 2, 1, 1, 2, 2, 4, 4].get(code as usize).copied()
}
fn ptype(asp: u32) -> String {
    if asp == 0 { "ptr".to_string() } else { format!("ptr addrspace({asp})") }
}
fn lower_private(line: &str, serial: usize, fwd: &dyn Fn(&str) -> Option<(String, u32)>) -> Option<String> {
    let at = line.find("@air.")?;
    let open = at + line[at..].find('(')?;
    let name = &line[at + 5..open];
    if !name.contains("private_tensor") && name != "get_descriptor_size_tensor" {
        return None;
    }
    let head = &line[..at];
    let res = if head.contains(" = ") { head.split(" = ").next()?.trim().to_string() } else { String::new() };
    let mut depth = 0i32;
    let mut close = None;
    for (i, c) in line[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let args = split_args(&line[open + 1..close?]);
    let p = format!("%n48p{serial}.");
    let mut o = String::new();
    if name == "get_descriptor_size_tensor" {
        if res.is_empty() { return None; }
        writeln!(o, "  {res} = add i16 0, {DESC_BYTES}").ok()?;
        return Some(o);
    }
    let d = operand(args.first()?);
    if name == "is_null_private_tensor" {
        if let Some((data, asp)) = fwd(d) {
            if data == "null" || asp == 0 || asp == 3 {
                writeln!(o, "  {res} = icmp eq i32 0, {}", (data != "null") as u32).ok()?;
            } else {
                writeln!(o, "  {res} = icmp eq {} {data}, null", ptype(asp)).ok()?;
            }
            return Some(o);
        }
        writeln!(o, "  {p}rp = getelementptr inbounds %n48.pt1, ptr {d}, i64 0, i32 1").ok()?;
        writeln!(o, "  {p}r = load i32, ptr {p}rp, align 4").ok()?;
        writeln!(o, "  {p}n = and i32 {p}r, 65536").ok()?;
        writeln!(o, "  {res} = icmp ne i32 {p}n, 0").ok()?;
        return Some(o);
    }
    let field = if name.starts_with("get_extent_private_tensor.") { Some(3) } else if name.starts_with("get_stride_private_tensor.") { Some(4) } else { None };
    if let Some(field) = field {
        if args.len() != 3 || res.is_empty() { return None; }
        let ty = name.rsplit('.').next()?;
        let bits = int_bits(ty)?;
        let k = operand(args[2]);
        let index = if k.starts_with('%') { writeln!(o, "  {p}i = zext i16 {k} to i64").ok()?; format!("{p}i") } else { k.parse::<u16>().ok().filter(|n| *n < 16)?.to_string() };
        writeln!(o, "  {p}p = getelementptr inbounds %n48.pt1, ptr {d}, i64 0, i32 {field}, i64 {index}").ok()?;
        if bits == 64 { writeln!(o, "  {res} = load i64, ptr {p}p, align 8").ok()?; } else { writeln!(o, "  {p}v = load i64, ptr {p}p, align 8").ok()?; writeln!(o, "  {res} = trunc i64 {p}v to {ty}").ok()?; }
        return Some(o);
    }
    if let Some(rest) = name.strip_prefix("init_strided_private_tensor.") {
        let mut parts = rest.split('.');
        let (ty, space) = (parts.next()?, parts.next()?);
        let (bits, asp) = (int_bits(ty)?, space_of(space)?);
        if args.len() != 6 { return None; }
        let rank = operand(args[1]).parse::<u32>().ok().filter(|n| *n <= 16)?;
        let data = operand(args[2]);
        let (ext, str_) = (operand(args[3]), operand(args[4]));
        let bytes = type_bytes(operand(args[5]).parse::<u32>().ok()?)?;
        let pt = ptype(asp);
        // A thread / threadgroup data pointer cannot be stored in memory (SPIR-V logical pointers): its uses take it from the
        // init directly (fwd); global / constant ones are stored as well, for descriptors the front end hands to another function.
        let forwarded = fwd(d).map(|f| f.0) == Some(data.to_string());
        if !forwarded && (asp == 1 || asp == 2) {
            writeln!(o, "  {p}dp = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 0").ok()?;
            writeln!(o, "  store {pt} {data}, ptr {p}dp, align 8").ok()?;
        } else if !forwarded {
            return None;
        }
        // A thread / threadgroup pointer is an alloca or a threadgroup variable: null only when it is the literal null.
        if data == "null" || asp == 0 || asp == 3 {
            writeln!(o, "  {p}nz = add i32 0, {}", (data == "null") as u32).ok()?;
        } else {
            writeln!(o, "  {p}nl = icmp eq {pt} {data}, null").ok()?;
            writeln!(o, "  {p}nz = zext i1 {p}nl to i32").ok()?;
        }
        writeln!(o, "  {p}ns = shl i32 {p}nz, 16").ok()?;
        writeln!(o, "  {p}rk = or i32 {p}ns, {rank}").ok()?;
        writeln!(o, "  {p}rp = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 1").ok()?;
        writeln!(o, "  store i32 {p}rk, ptr {p}rp, align 4").ok()?;
        writeln!(o, "  {p}bp = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 2").ok()?;
        writeln!(o, "  store i32 {bytes}, ptr {p}bp, align 4").ok()?;
        for k in 0..rank {
            for (src, field, ext_op, tag) in [(ext, 3, "zext", "e"), (str_, 4, "sext", "s")] {
                if !src.starts_with('%') { return None; }
                writeln!(o, "  {p}{tag}{k}p = getelementptr inbounds [{rank} x {ty}], ptr {src}, i64 0, i64 {k}").ok()?;
                writeln!(o, "  {p}{tag}{k} = load {ty}, ptr {p}{tag}{k}p, align {}", bits / 8).ok()?;
                let wide = if bits == 64 { format!("{p}{tag}{k}") } else { writeln!(o, "  {p}{tag}{k}x = {ext_op} {ty} {p}{tag}{k} to i64").ok()?; format!("{p}{tag}{k}x") };
                writeln!(o, "  {p}{tag}{k}d = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 {field}, i64 {k}").ok()?;
                writeln!(o, "  store i64 {wide}, ptr {p}{tag}{k}d, align 8").ok()?;
            }
        }
        return Some(o);
    }
    let rest = name.strip_prefix("get_data_pointer_typed_private_tensor.")?;
    let mut parts = rest.split('.');
    let (sign, ty, space) = (parts.next()?, parts.next()?, parts.next()?);
    let (bits, asp) = (int_bits(ty)?, space_of(space)?);
    let ext = match sign { "s" => "sext", "u" => "zext", _ => return None };
    if args.len() != 4 || res.is_empty() { return None; }
    let rank = operand(args[1]).parse::<u32>().ok().filter(|n| *n <= 16)?;
    let idx = operand(args[2]);
    let bytes = type_bytes(operand(args[3]).parse::<u32>().ok()?)?;
    let mut sum = String::from("0");
    for k in 0..rank {
        if !idx.starts_with('%') { return None; }
        writeln!(o, "  {p}i{k}p = getelementptr inbounds [{rank} x {ty}], ptr {idx}, i64 0, i64 {k}").ok()?;
        writeln!(o, "  {p}i{k} = load {ty}, ptr {p}i{k}p, align {}", bits / 8).ok()?;
        let wide = if bits == 64 { format!("{p}i{k}") } else { writeln!(o, "  {p}x{k} = {ext} {ty} {p}i{k} to i64").ok()?; format!("{p}x{k}") };
        writeln!(o, "  {p}s{k}p = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 4, i64 {k}").ok()?;
        writeln!(o, "  {p}s{k} = load i64, ptr {p}s{k}p, align 8").ok()?;
        writeln!(o, "  {p}m{k} = mul i64 {wide}, {p}s{k}").ok()?;
        if k == 0 { sum = format!("{p}m0"); } else { writeln!(o, "  {p}a{k} = add i64 {sum}, {p}m{k}").ok()?; sum = format!("{p}a{k}"); }
    }
    let pt = ptype(asp);
    writeln!(o, "  {p}o = mul i64 {sum}, {bytes}").ok()?;
    match fwd(d) {
        // thread / threadgroup data is a typed variable: index it in elements of its own type, not in bytes
        Some((data, a2)) if a2 == asp && (asp == 0 || asp == 3) => {
            let code = operand(args[3]).parse::<usize>().ok()?;
            let ety = ["float", "half", "i16", "i8", "i8", "i16", "i16", "i32", "i32"].get(code)?;
            writeln!(o, "  {res} = getelementptr inbounds {ety}, {pt} {data}, i64 {sum}").ok()?;
        }
        Some((data, a2)) if a2 == asp => { writeln!(o, "  {res} = getelementptr inbounds i8, {pt} {data}, i64 {p}o").ok()?; }
        _ if asp == 1 || asp == 2 => {
            writeln!(o, "  {p}dp = getelementptr inbounds %n48.pt{asp}, ptr {d}, i64 0, i32 0").ok()?;
            writeln!(o, "  {p}d = load {pt}, ptr {p}dp, align 8").ok()?;
            writeln!(o, "  {res} = getelementptr inbounds i8, {pt} {p}d, i64 {p}o").ok()?;
        }
        _ => return None,
    }
    Some(o)
}


/// Per function: descriptor aliases (bitcasts / zero GEPs) and, for a descriptor initialised exactly once, its data operand + space.
pub fn private_inits_pub(body: &[&str]) -> std::collections::HashMap<String, (String, u32)> { private_inits(body) }
fn private_inits(body: &[&str]) -> std::collections::HashMap<String, (String, u32)> {
    use std::collections::HashMap;
    let mut root: HashMap<String, String> = HashMap::new();
    let find = |root: &HashMap<String, String>, mut v: String| { for _ in 0..64 { match root.get(&v) { Some(r) => v = r.clone(), None => break } } v };
    for l in body {
        let t = l.trim_start();
        if let Some((res, rest)) = t.split_once(" = bitcast ptr ") {
            if let Some(src) = rest.split(" to ptr").next() {
                if rest.trim_end().ends_with(" to ptr") { let r = find(&root, src.trim().to_string()); root.insert(res.trim().to_string(), r); }
            }
        }
    }
    let mut inits: HashMap<String, Vec<(String, u32)>> = HashMap::new();
    for l in body {
        let t = l.trim_start();
        let Some(at) = t.find("@air.init_strided_private_tensor.") else { continue };
        let name = &t[at + 5..];
        let Some(open) = name.find('(') else { continue };
        let space = name[..open].rsplit('.').next().unwrap_or("");
        let Some(asp) = space_of(space) else { continue };
        let args = split_args(name[open + 1..].rsplit_once(')').map(|x| x.0).unwrap_or(""));
        if args.len() < 3 { continue; }
        let d = find(&root, operand(args[0]).to_string());
        inits.entry(d).or_default().push((operand(args[2]).to_string(), asp));
    }
    let mut out = HashMap::new();
    for (d, v) in inits { if v.len() == 1 { out.insert(d, v[0].clone()); } }
    // every alias answers too
    let keys: Vec<String> = root.keys().cloned().collect();
    for k in keys { let r = find(&root, k.clone()); if let Some(x) = out.get(&r).cloned() { out.insert(k, x); } }
    out
}

/// `%x = alloca i8, i64 %n, align A` (the descriptor's dynamic size) -> a fixed descriptor.
fn fixed_descriptor_alloca(line: &str) -> Option<String> {
    let t = line.trim_start();
    let (res, _) = t.split_once(" = alloca i8, i64 %")?;
    Some(format!("  {res} = alloca %n48.pt1, align 8\n"))
}

fn kill_tensor266() -> bool {
    #[cfg(all(not(test), not(debug_assertions)))]
    {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| std::path::Path::new(KILL).exists())
    }
    #[cfg(any(test, debug_assertions))]
    {
        std::path::Path::new(KILL).exists()
    }
}

pub fn lower(ll: &str) -> String {
    if !(ll.contains("_tensor") && (ll.contains("@air.") || ll.contains("!\"air.tensor\""))) || kill_tensor266() {
        return ll.to_string();
    }
    let mut next = ll.lines().filter_map(meta_id).max().map_or(0, |n| n + 1);
    let mut info: [Option<u32>; 2] = [None, None];
    let mut tail = String::new();
    let mut out = String::with_capacity(ll.len() + 4096);
    let (mut serial, mut typed) = (0usize, false);
    let types = "%n48.tensor266 = type { ptr addrspace(1), i64, i32, i32, [16 x i64], [16 x i64], i64, i64 }\n%n48.tensor266c = type { ptr addrspace(2), i64, i32, i32, [16 x i64], [16 x i64], i64, i64 }\n%n48.pt0 = type { ptr, i32, i32, [16 x i64], [16 x i64] }\n%n48.pt1 = type { ptr addrspace(1), i32, i32, [16 x i64], [16 x i64] }\n%n48.pt2 = type { ptr addrspace(2), i32, i32, [16 x i64], [16 x i64] }\n%n48.pt3 = type { ptr addrspace(3), i32, i32, [16 x i64], [16 x i64] }\n";
    let private = ll.contains("private_tensor") || ll.contains("@air.get_descriptor_size_tensor");
    let lines: Vec<&str> = ll.lines().collect();
    let mut fmap: std::collections::HashMap<String, (String, u32)> = std::collections::HashMap::new();
    for (li, line) in lines.iter().enumerate() {
        let line = *line;
        let t = line.trim_start();
        if private && t.starts_with("define ") {
            let end = lines[li..].iter().position(|l| l.trim_start().starts_with('}')).map_or(lines.len(), |e| li + e);
            fmap = private_inits(&lines[li..end]);
        }
        if !typed && (t.starts_with("define ") || t.starts_with("declare ") || t.starts_with('@') || t.starts_with('%')) {
            out.push_str(types);
            typed = true;
        }
        if t.starts_with("declare ") && t.contains("@air.") && (t.contains("_global_tensor") || t.contains("_private_tensor") || t.contains("@air.get_descriptor_size_tensor(")) {
            continue;
        }
        if private && t.contains(" = alloca i8, i64 %") {
            if let Some(repl) = fixed_descriptor_alloca(line) {
                out.push_str(&repl);
                continue;
            }
        }
        if private && t.contains("@air.") && (t.contains("_private_tensor") || t.contains("@air.get_descriptor_size_tensor(")) && t.contains("call ") {
            let fwd = |d: &str| fmap.get(d).cloned();
            if let Some(repl) = lower_private(line, serial, &fwd) {
                serial += 1;
                out.push_str(&repl);
                continue;
            }
        }
        if t.contains("@air.") && t.contains("_global_tensor") && t.contains("call ") {
            if let Some(repl) = lower_call(line, serial) {
                serial += 1;
                out.push_str(&repl);
                continue;
            }
        }
        if t.starts_with('!') && t.contains("!\"air.tensor\"") {
            if let (Some(id), Some(index), Some(loc)) = (meta_id(t), t.split("!{i32 ").nth(1).and_then(|s| s.split(',').next()).and_then(|s| s.trim().parse::<u32>().ok()), meta_i32(t, "air.location_index")) {
                let asp = if meta_i32(t, "air.address_space") == Some(2) { 2 } else { 1 };
                let slot = (asp - 1) as usize;
                let s = *info[slot].get_or_insert_with(|| {
                    let s = next;
                    next += 9;
                    tail.push_str(&struct_info(s, asp));
                    s
                });
                let nested = ll.contains(&format!("!\"air.indirect_argument\", !{id},")) || ll.contains(&format!("!\"air.indirect_argument\", !{id}}}"));
                let name = t.split("!\"air.arg_name\", !\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("tensor");
                let size = if nested { String::new() } else { format!("!\"air.buffer_size\", i32 {RECORD_BYTES}, ") };
                let unused = if t.contains("!\"air.arg_unused\"") { ", !\"air.arg_unused\"" } else { "" };
                let _ = writeln!(out, "!{id} = !{{i32 {index}, !\"air.indirect_buffer\", {size}!\"air.location_index\", i32 {loc}, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.struct_type_info\", !{s}, !\"air.arg_type_size\", i32 {RECORD_BYTES}, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"N48Tensor\", !\"air.arg_name\", !\"{name}\"{unused}}}");
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extent_and_pointer() {
        let ll = "target triple = \"x\"\ndefine void @k(ptr addrspace(1) %a.0) {\nentry:\n  %i = alloca [2 x i32], align 4\n  %0 = tail call i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) nocapture readonly %a.0, i16 2, i16 0) #3, !alias.scope !20\n  %1 = call ptr addrspace(1) @air.get_data_pointer_typed_global_tensor.s.i32.global(ptr addrspace(1) nocapture readonly %a.0, i16 2, ptr nocapture nonnull readonly %i, i8 1) #3\n  ret void\n}\ndeclare i32 @air.get_extent_global_tensor.i32(ptr addrspace(1) nocapture readonly, i16, i16) local_unnamed_addr #1\n!17 = !{i32 0, !\"air.tensor\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_name\", !\"tensor<half, dextents<int, 2>>\", !\"air.arg_name\", !\"a\"}\n";
        let o = lower(ll);
        assert!(!o.contains("_global_tensor") && !o.contains("\"air.tensor\""), "{o}");
        assert!(o.contains("%0 = trunc i64 %n48t0.v to i32") && o.contains("%1 = getelementptr inbounds i8, ptr addrspace(1) %n48t1.d, i64 %n48t1.o"), "{o}");
        assert!(o.contains("!17 = !{i32 0, !\"air.indirect_buffer\", !\"air.buffer_size\", i32 296") && o.contains("!18 = !{i32 0, i32 8, i32 0, !\"char\""), "{o}");
    }
    #[test]
    fn untouched_without_tensors() {
        let ll = "define void @k() {\n  ret void\n}\n";
        assert_eq!(lower(ll), ll);
    }
}
