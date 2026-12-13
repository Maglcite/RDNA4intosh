const ROLE: &str = ", !\"air.constant\", !\"air.location_index\", i32 ";

pub(crate) fn lower_cl_constant_args(san_ll: &str) -> std::borrow::Cow<'_, str> {
    let first = match lower_cl_constant_nodes(san_ll) {
        std::borrow::Cow::Borrowed(borrowed) => lower_cl_int24(borrowed),
        std::borrow::Cow::Owned(owned) => match lower_cl_int24(&owned) {
            std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Owned(owned),
            std::borrow::Cow::Owned(lowered) => std::borrow::Cow::Owned(lowered),
        },
    };
    match first {
        std::borrow::Cow::Borrowed(borrowed) => lower_cl_vload_vstore(borrowed),
        std::borrow::Cow::Owned(owned) => match lower_cl_vload_vstore(&owned) {
            std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Owned(owned),
            std::borrow::Cow::Owned(lowered) => std::borrow::Cow::Owned(lowered),
        },
    }
}

// Metal 219: OpenCL vloadN / vstoreN reach the driver as @air.vload.<space>.v<N><t>(i64 offset, ptr p) and
// @air.vstore.<space>.v<N><t>(<N x T> value, i64 offset, ptr p): N elements at p + offset * N, element aligned (not
// vector aligned). They had no lowering, so every kernel using them failed to translate and ran as an empty
// placeholder (Geekbench OpenCL, a float3 vload3/vstore3 test wrote nothing). Rewritten here into a GEP and N
// scalar loads / stores, which the emitter already handles for every address space.
pub(crate) fn lower_cl_vload_vstore(san_ll: &str) -> std::borrow::Cow<'_, str> {
    if !san_ll.contains("@air.vload.") && !san_ll.contains("@air.vstore.") {
        return std::borrow::Cow::Borrowed(san_ll);
    }
    let mut out = String::with_capacity(san_ll.len() + 1024);
    let mut counter = 0usize;
    let mut changed = false;
    for line in san_ll.split_inclusive('\n') {
        let t = line.trim_start();
        if t.starts_with("declare ") && (t.contains("@air.vload.") || t.contains("@air.vstore.")) {
            changed = true;
            continue;
        }
        match rewrite_vload_vstore(line, counter) {
            Some(rewritten) => {
                out.push_str(&rewritten);
                counter += 1;
                changed = true;
            }
            None => out.push_str(line),
        }
    }
    if changed {
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(san_ll)
    }
}

fn cl_scalar_type(code: &str) -> Option<(&'static str, u32)> {
    Some(match code {
        "f32" => ("float", 4),
        "f16" => ("half", 2),
        "f64" => ("double", 8),
        "i8" => ("i8", 1),
        "i16" => ("i16", 2),
        "i32" => ("i32", 4),
        "i64" => ("i64", 8),
        _ => return None,
    })
}

// "v3f32" -> (3, "float", 4)
fn cl_vector_code(code: &str) -> Option<(u32, &'static str, u32)> {
    let rest = code.strip_prefix('v')?;
    let split = rest.find(|c: char| !c.is_ascii_digit())?;
    let n: u32 = rest[..split].parse().ok()?;
    let (ty, size) = cl_scalar_type(&rest[split..])?;
    (2..=16).contains(&n).then_some((n, ty, size))
}

// Splits a call's argument list at top-level commas.
fn split_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in args.chars() {
        match c {
            '(' | '<' | '[' | '{' => depth += 1,
            ')' | '>' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

// "ptr addrspace(1) nocapture readonly %1" -> ("ptr addrspace(1)", "%1")
fn pointer_operand(arg: &str) -> Option<(String, String)> {
    let value = arg.split_whitespace().last()?.to_string();
    let ty = if let Some(start) = arg.find("addrspace(") {
        let end = arg[start..].find(')')? + start + 1;
        format!("ptr {}", &arg[start..end])
    } else {
        "ptr".to_string()
    };
    arg.starts_with("ptr").then_some((ty, value))
}

fn rewrite_vload_vstore(line: &str, counter: usize) -> Option<String> {
    let (is_load, at) = if let Some(at) = line.find("@air.vload.") {
        (true, at)
    } else if let Some(at) = line.find("@air.vstore.") {
        (false, at)
    } else {
        return None;
    };
    if !line.contains(" call ") && !line.trim_start().starts_with("call ") {
        return None;
    }
    let indent: String = line.chars().take_while(|c| c.is_whitespace()).collect();
    let name_start = at + 1;
    let open = line[name_start..].find('(')? + name_start;
    let name = &line[name_start..open];
    let code = name.rsplit('.').next()?;
    let (n, ty, size) = cl_vector_code(code)?;
    let close = line.rfind(')')?;
    let args = split_args(&line[open + 1..close]);
    let p = format!("%m2v.vls{counter}");
    let mut out = String::new();
    if is_load {
        let result = line.trim_start().split_once(" = ")?.0.trim().to_string();
        if args.len() != 2 {
            return None;
        }
        let offset = args[0].strip_prefix("i64 ")?.trim();
        let (pty, pval) = pointer_operand(&args[1])?;
        out.push_str(&format!("{indent}{p}.base = mul i64 {offset}, {n}\n"));
        let mut vec = "poison".to_string();
        for i in 0..n {
            out.push_str(&format!("{indent}{p}.p{i} = getelementptr inbounds {ty}, {pty} {pval}, i64 {p}.idx{i}\n"));
            out.push_str(&format!("{indent}{p}.e{i} = load {ty}, {pty} {p}.p{i}, align {size}\n"));
            let dst = if i + 1 == n { result.clone() } else { format!("{p}.v{i}") };
            out.push_str(&format!("{indent}{dst} = insertelement <{n} x {ty}> {vec}, {ty} {p}.e{i}, i64 {i}\n"));
            vec = dst;
        }
        // the per-element indices come first (they must dominate the GEPs)
        let mut idx = String::new();
        for i in 0..n {
            idx.push_str(&format!("{indent}{p}.idx{i} = add i64 {p}.base, {i}\n"));
        }
        let first_gep = out.find(&format!("{indent}{p}.p0 ="))?;
        out.insert_str(first_gep, &idx);
    } else {
        if args.len() != 3 {
            return None;
        }
        let value = args[0].rsplit(' ').next()?.to_string();
        let vty = format!("<{n} x {ty}>");
        let value = if args[0].starts_with(&vty) { args[0][vty.len()..].trim().to_string() } else { value };
        let offset = args[1].strip_prefix("i64 ")?.trim();
        let (pty, pval) = pointer_operand(&args[2])?;
        out.push_str(&format!("{indent}{p}.base = mul i64 {offset}, {n}\n"));
        for i in 0..n {
            out.push_str(&format!("{indent}{p}.idx{i} = add i64 {p}.base, {i}\n"));
            out.push_str(&format!("{indent}{p}.p{i} = getelementptr inbounds {ty}, {pty} {pval}, i64 {p}.idx{i}\n"));
            out.push_str(&format!("{indent}{p}.e{i} = extractelement {vty} {value}, i64 {i}\n"));
            out.push_str(&format!("{indent}store {ty} {p}.e{i}, {pty} {p}.p{i}, align {size}\n"));
        }
    }
    Some(out)
}

fn lower_cl_constant_nodes(san_ll: &str) -> std::borrow::Cow<'_, str> {
    if !san_ll.contains(ROLE) {
        return std::borrow::Cow::Borrowed(san_ll);
    }
    let mut out = String::with_capacity(san_ll.len() + 256);
    for line in san_ll.split_inclusive('\n') {
        match rewrite_node(line) {
            Some(rewritten) => out.push_str(&rewritten),
            None => out.push_str(line),
        }
    }
    std::borrow::Cow::Owned(out)
}

fn rewrite_node(line: &str) -> Option<String> {
    if !line.trim_start().starts_with('!') {
        return None;
    }
    let at = line.find(ROLE)?;
    let after = &line[at + ROLE.len()..];
    let (index, rest) = after.split_once(", ")?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let rest = rest.strip_prefix("i32 1")?;
    Some(format!(
        "{}, !\"air.buffer\", !\"air.location_index\", i32 {index}, i32 1, !\"air.read\", !\"air.address_space\", i32 2{rest}",
        &line[..at]
    ))
}

pub(crate) fn lower_cl_int24(san_ll: &str) -> std::borrow::Cow<'_, str> {
    if !san_ll.contains("@air.mul24.") && !san_ll.contains("@air.mad24.") {
        return std::borrow::Cow::Borrowed(san_ll);
    }
    let mut out = String::with_capacity(san_ll.len());
    for line in san_ll.split_inclusive('\n') {
        match rewrite_int24(line) {
            Some(rewritten) => out.push_str(&rewritten),
            None => out.push_str(line),
        }
    }
    std::borrow::Cow::Owned(out)
}

fn rewrite_int24(line: &str) -> Option<String> {
    let (mad, at) = match (line.find("@air.mul24."), line.find("@air.mad24.")) {
        (Some(at), _) => (false, at),
        (None, Some(at)) => (true, at),
        _ => return None,
    };
    let (lhs, rhs) = line.split_once(" = ")?;
    let indent: String = lhs.chars().take_while(|c| c.is_whitespace()).collect();
    let res = lhs.trim();
    let call = rhs.find("call ")?;
    let ty = rhs[call + 5..at - (line.len() - rhs.len())].trim();
    let open = line[at..].find('(')? + at;
    let close = line.rfind(')')?;
    let args: Vec<String> = line[open + 1..close]
        .split(',')
        .map(|arg| arg.split_whitespace().last().unwrap_or("").to_string())
        .collect();
    let nl = if line.ends_with('\n') { "\n" } else { "" };
    match (mad, args.as_slice()) {
        (false, [a, b]) => Some(format!("{indent}{res} = mul {ty} {a}, {b}{nl}")),
        (true, [a, b, c]) => Some(format!(
            "{indent}{res}.m24 = mul {ty} {a}, {b}\n{indent}{res} = add {ty} {res}.m24, {c}{nl}"
        )),
        _ => None,
    }
}

#[cfg(test)]
mod int24_tests {
    use super::lower_cl_int24;

    #[test]
    fn a_cl_mul24_is_a_plain_multiply() {
        let src = "  %7 = tail call i32 @air.mul24.u.i32(i32 %5, i32 noundef %6) #3\n";
        assert_eq!(lower_cl_int24(src), "  %7 = mul i32 %5, %6\n");
    }

    #[test]
    fn a_vector_mad24_is_a_multiply_then_add() {
        let src = "  %r = call <4 x i32> @air.mad24.s.v4i32(<4 x i32> %a, <4 x i32> %b, <4 x i32> %c)\n";
        assert_eq!(
            lower_cl_int24(src),
            "  %r.m24 = mul <4 x i32> %a, %b\n  %r = add <4 x i32> %r.m24, %c\n"
        );
    }

    #[test]
    fn the_declaration_is_left_alone() {
        let src = "declare i32 @air.mul24.u.i32(i32, i32)\n";
        assert_eq!(lower_cl_int24(src), src);
    }
}

#[cfg(test)]
mod tests {
    use super::lower_cl_constant_args;

    #[test]
    fn a_cl_by_value_argument_becomes_a_read_only_constant_buffer_at_its_index() {
        let src = "!20 = !{i32 3, !\"air.constant\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", !\"kernelWidth\"}\n";
        let out = lower_cl_constant_args(src);
        assert_eq!(
            out,
            "!20 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"int\", !\"air.arg_name\", !\"kernelWidth\"}\n"
        );
    }

    #[test]
    fn a_module_without_cl_arguments_is_borrowed() {
        let src = "!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\"}\n";
        assert!(matches!(lower_cl_constant_args(src), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn code_that_mentions_the_role_is_untouched() {
        let src = "  ; , !\"air.constant\", !\"air.location_index\", i32 0, i32 1\n";
        assert_eq!(lower_cl_constant_args(src), src);
    }
}

#[cfg(test)]
mod vload_vstore_tests {
    use super::*;

    #[test]
    fn vload3_becomes_three_scalar_loads() {
        let ll = "define void @k(ptr addrspace(1) %1) {\n  %3 = tail call <3 x float> @air.vload.global.v3f32(i64 %0, ptr addrspace(1) nocapture readonly %1) #10\n  ret void\n}\ndeclare <3 x float> @air.vload.global.v3f32(i64, ptr addrspace(1) nocapture readonly) local_unnamed_addr #5\n";
        let out = lower_cl_vload_vstore(ll).into_owned();
        assert!(!out.contains("@air.vload"), "{out}");
        assert!(out.contains("%m2v.vls0.base = mul i64 %0, 3"), "{out}");
        assert!(out.contains("load float, ptr addrspace(1) %m2v.vls0.p2, align 4"), "{out}");
        assert!(out.contains("%3 = insertelement <3 x float> %m2v.vls0.v1, float %m2v.vls0.e2, i64 2"), "{out}");
        let idx = out.find("%m2v.vls0.idx0 =").unwrap();
        let gep = out.find("%m2v.vls0.p0 =").unwrap();
        assert!(idx < gep, "{out}");
    }

    #[test]
    fn vstore4_becomes_four_scalar_stores() {
        let ll = "  tail call void @air.vstore.global.v4f32(<4 x float> %v, i64 %i, ptr addrspace(1) nocapture writeonly %o) #17\n";
        let out = lower_cl_vload_vstore(ll).into_owned();
        assert!(!out.contains("@air.vstore"), "{out}");
        assert!(out.contains("%m2v.vls0.e3 = extractelement <4 x float> %v, i64 3"), "{out}");
        assert!(out.contains("store float %m2v.vls0.e3, ptr addrspace(1) %m2v.vls0.p3, align 4"), "{out}");
    }
}
