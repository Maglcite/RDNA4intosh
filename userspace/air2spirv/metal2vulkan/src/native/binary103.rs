//! An opt-in validation entry exposes every callable input to the emitter.
//! No constant arguments: unsupported instructions cannot disappear by folding.
use super::{ir::LlType, parse::parse_function_header, render::render_type};
fn ty(t: &LlType) -> Result<String,String> {
    match t {
        LlType::Struct(fs) => Ok(format!("{{ {} }}",fs.iter().map(ty).collect::<Result<Vec<_>,_>>()?.join(", "))),
        LlType::Bool => Ok("i1".into()),
        LlType::Array(elem,n) => Ok(format!("[{n} x {}]",ty(elem)?)),
        _ => render_type(t).ok_or("binary103: unsupported signature type".into()),
    }
}
fn store_result(t:&LlType,v:&str,body:&mut String,word:&mut u32,serial:&mut u32)->Result<(),String>{
    let text=ty(t)?;
    let n=*serial;*serial+=1;
    let mut scalar=|converted:String| {body.push_str(&converted);body.push_str(&format!("  %n48_binary103_pout{n} = getelementptr i32, ptr addrspace(1) %n48_binary103_out, i32 {}\n  store i32 %n48_binary103_word{n}, ptr addrspace(1) %n48_binary103_pout{n}, align 4\n",*word));*word+=1;};
    match t {
        LlType::Bool|LlType::Int(1..=31)=>{scalar(format!("  %n48_binary103_word{n} = zext {text} {v} to i32\n"));},
        LlType::Int(32)=>{scalar(format!("  %n48_binary103_word{n} = add i32 {v}, 0\n"));},
        LlType::Float=>{scalar(format!("  %n48_binary103_word{n} = bitcast float {v} to i32\n"));},
        LlType::Half=>{scalar(format!("  %n48_binary103_half{n} = bitcast half {v} to i16\n  %n48_binary103_word{n} = zext i16 %n48_binary103_half{n} to i32\n"));},
        LlType::Vector(elem,n)=>{for i in 0..*n {let k=*serial;*serial+=1;let value=format!("%n48_binary103_elem{k}");body.push_str(&format!("  {value} = extractelement {text} {v}, i32 {i}\n"));store_result(elem,&value,body,word,serial)?;}},
        LlType::Array(elem,count)=>{for i in 0..*count {let k=*serial;*serial+=1;let value=format!("%n48_binary103_elem{k}");body.push_str(&format!("  {value} = extractvalue {text} {v}, {i}\n"));store_result(elem,&value,body,word,serial)?;}},
        LlType::Struct(fs)=>{for (i,elem) in fs.iter().enumerate(){let k=*serial;*serial+=1;let value=format!("%n48_binary103_elem{k}");body.push_str(&format!("  {value} = extractvalue {text} {v}, {i}\n"));store_result(elem,&value,body,word,serial)?;}},
        _=>return Err("binary103: unsupported return representation".into()),
    }Ok(())
}
// Copy byval inputs field by field. Named structs have distinct physical-buffer
// and Function storage representations; a whole-struct store is not type-safe.
fn byval_copy(t:&LlType, root:&str, path:&mut Vec<u32>, types:&std::collections::HashMap<String,LlType>, arg:usize, serial:&mut u32, body:&mut String, depth:u32)->Result<(),String> {
    if depth>32 {return Err("binary103: recursive or excessively nested byval type".into());}
    match t {
        LlType::Named(name)=>{let resolved=types.get(name.trim_start_matches('%')).ok_or("binary103: missing byval type definition")?;byval_copy(resolved,root,path,types,arg,serial,body,depth+1)?;},
        LlType::Struct(fields)=>{for(i,field)in fields.iter().enumerate(){path.push(i as u32);byval_copy(field,root,path,types,arg,serial,body,depth+1)?;path.pop();}},
        LlType::Array(elem,count)=>{if *count>4096{return Err("binary103: oversized byval array".into());}for i in 0..*count{path.push(i);byval_copy(elem,root,path,types,arg,serial,body,depth+1)?;path.pop();}},
        _=>{let k=*serial;*serial+=1;let value_type=ty(t)?;let indices=std::iter::once(0).chain(path.iter().copied()).map(|v|format!("i32 {v}")).collect::<Vec<_>>().join(", ");body.push_str(&format!("  %n48_binary103_src{k} = getelementptr {root}, ptr addrspace(1) %n48_binary103_p{arg}, {indices}\n  %n48_binary103_dst{k} = getelementptr {root}, ptr %n48_binary103_copy{arg}, {indices}\n  %n48_binary103_value{k} = load {value_type}, ptr addrspace(1) %n48_binary103_src{k}, align 1\n  store {value_type} %n48_binary103_value{k}, ptr %n48_binary103_dst{k}, align 1\n"));}
    }Ok(())
}
pub fn validation_source(ll: &str, symbol: &str) -> Result<String,String> {
    if ll.contains("n48_binary103") {return Err("binary103: reserved identifier".into());}
    let mut functions=Vec::new();
    for line in ll.lines().filter(|l| l.trim_start().starts_with("define ")) {
        functions.push(parse_function_header(line.trim())?);
    }
    let f=functions.iter().find(|f| f.name.trim_start_matches('@').trim_matches('"')==symbol).ok_or("binary103: function not found")?;
    if f.params.len()>29 {return Err("binary103: oversized signature".into());}
    let mut types=std::collections::HashMap::new();
    for line in ll.lines(){if let Some((name,value))=line.trim().split_once(" = type "){if let Some(name)=name.strip_prefix('%'){types.insert(name.to_string(),super::parse::parse_type(value)?);}}}
    let mut copy_serial=0;
    let mut params=vec!["ptr addrspace(1) %n48_binary103_out".to_string()];
    let mut loads=String::new();let mut args=Vec::new();
    for (i,(_,t)) in f.params.iter().enumerate() {
        let text=ty(t)?;
        if let Some(pointee)=f.byval_param_pointees.get(i).and_then(Option::as_ref) {
            let value_type=ty(pointee)?;
            if !matches!(t,LlType::Ptr(0)) {return Err("binary103: byval requires a private pointer".into());}
            params.push(format!("ptr addrspace(1) %n48_binary103_p{i}"));
            loads.push_str(&format!("  %n48_binary103_copy{i} = alloca {value_type}\n"));
            byval_copy(pointee,&value_type,&mut Vec::new(),&types,i,&mut copy_serial,&mut loads,0)?;
            args.push(format!("ptr byval({value_type}) %n48_binary103_copy{i}"));
            continue;
        }
        match t {
            LlType::Ptr(1) | LlType::Ptr(2) => {
                params.push(format!("{text} %n48_binary103_p{i}"));args.push(format!("{text} %n48_binary103_p{i}"));
            },
            LlType::Ptr(_) => return Err("binary103: private/threadgroup pointer signature requires a caller".into()),
            LlType::Bool|LlType::Int(1)=>{params.push(format!("ptr addrspace(1) %n48_binary103_p{i}"));loads.push_str(&format!("  %n48_binary103_b{i} = load i32, ptr addrspace(1) %n48_binary103_p{i}, align 4\n  %n48_binary103_a{i} = trunc i32 %n48_binary103_b{i} to i1\n"));args.push(format!("i1 %n48_binary103_a{i}"));},
            _ => {params.push(format!("ptr addrspace(1) %n48_binary103_p{i}"));loads.push_str(&format!("  %n48_binary103_a{i} = load {text}, ptr addrspace(1) %n48_binary103_p{i}, align 1\n"));args.push(format!("{text} %n48_binary103_a{i}"));}
        }
    }
    // Remove only stage entry metadata; keep callable attributes/type definitions.
    let mut source=ll.lines().filter(|l| !l.starts_with("!air.kernel =") && !l.starts_with("!air.vertex =") && !l.starts_with("!air.fragment =")).collect::<Vec<_>>().join("\n");
    let next=ll.lines().filter_map(|l|l.strip_prefix('!')?.split_once(" =")?.0.parse::<u32>().ok()).max().unwrap_or(0)+1;
    let ret=ty(&f.ret)?;
    source.push_str(&format!("\ndefine void @n48_binary103({}) {{\nentry:\n{loads}",params.join(", ")));
    if ret=="void" {source.push_str(&format!("  call void @{}({})\n",f.name,args.join(", ")));}
    else {source.push_str(&format!("  %n48_binary103_r = call {ret} @{}({})\n",f.name,args.join(", ")));store_result(&f.ret,"%n48_binary103_r",&mut source,&mut 0,&mut 0)?;}
    source.push_str(&format!("  ret void\n}}\n!air.kernel = !{{!{next}}}\n!{next} = !{{ptr @n48_binary103, !{}, !{}}}\n!{} = !{{}}\n!{} = !{{{}}}\n",next+1,next+2,next+1,next+2,(0..params.len()).map(|i|format!("!{}",next+3+i as u32)).collect::<Vec<_>>().join(", ")));
    for i in 0..params.len() {let space=if i>0 && matches!(f.params[i-1].1,LlType::Ptr(2)){2}else{1};source.push_str(&format!("!{} = !{{i32 {i}, !\"air.buffer\", !\"air.location_index\", i32 {i}, i32 1, !\"air.read_write\", !\"air.address_space\", i32 {space}, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"p{i}\"}}\n",next+3+i as u32));}
    Ok(source)
}
