// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) 2026 RDNA4intosh Contributors
//
// In-process LLVM bitcode disassembler via dlopen of bundled libLLVM.19.1.dylib
// or macOS's built-in GPUCompiler.framework libLLVM.dylib (sandbox-safe fallback).
// Zero subprocesses, zero temporary files, thread-safe via per-call LLVMContext.
// Supports optional LLVMRunPasses (loop-simplify / structurizecfg) for recovering
// structured SPIR-V on complex control-flow shaders.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

type ContextCreateFn = unsafe extern "C" fn() -> *mut c_void;
type ContextDisposeFn = unsafe extern "C" fn(*mut c_void);
type ContextSetDiagFn =
    unsafe extern "C" fn(*mut c_void, unsafe extern "C" fn(*mut c_void, *mut c_void), *mut c_void);
type GetDiagDescFn = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
type CreateMemBufFn = unsafe extern "C" fn(*const c_char, usize, *const c_char, c_int) -> *mut c_void;
type CreateMemBufCopyFn = unsafe extern "C" fn(*const c_char, usize, *const c_char) -> *mut c_void;
type DisposeMemBufFn = unsafe extern "C" fn(*mut c_void);
type ParseBitcode2Fn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> c_int;
type PrintModuleFn = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
type DisposeMessageFn = unsafe extern "C" fn(*mut c_char);
type DisposeModuleFn = unsafe extern "C" fn(*mut c_void);
type SetOpaquePointersFn = unsafe extern "C" fn(*mut c_void, c_int);
type RunPassesFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void, *mut c_void) -> *mut c_void;
type CreatePassOptsFn = unsafe extern "C" fn() -> *mut c_void;
type DisposePassOptsFn = unsafe extern "C" fn(*mut c_void);
type ConsumeErrorFn = unsafe extern "C" fn(*mut c_void);

struct LlvmApi {
    context_create: ContextCreateFn,
    context_dispose: ContextDisposeFn,
    context_set_diag: Option<ContextSetDiagFn>,
    get_diag_desc: Option<GetDiagDescFn>,
    create_mem_buf: Option<CreateMemBufFn>,
    create_mem_buf_copy: Option<CreateMemBufCopyFn>,
    dispose_mem_buf: DisposeMemBufFn,
    parse_bitcode2: ParseBitcode2Fn,
    print_module: PrintModuleFn,
    dispose_message: DisposeMessageFn,
    dispose_module: DisposeModuleFn,
    set_opaque_pointers: Option<SetOpaquePointersFn>,
    run_passes: Option<RunPassesFn>,
    create_pass_opts: Option<CreatePassOptsFn>,
    dispose_pass_opts: Option<DisposePassOptsFn>,
    consume_error: Option<ConsumeErrorFn>,
}

unsafe impl Send for LlvmApi {}
unsafe impl Sync for LlvmApi {}

static LLVM_API: OnceLock<Result<LlvmApi, String>> = OnceLock::new();

const GPUC_BASE: &str = "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions";

fn dylib_directory() -> Option<PathBuf> {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    let sym = crate::rdna4_air_abi_version as *const c_void;
    let rc = unsafe { libc::dladdr(sym, &mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    let cpath = unsafe { CStr::from_ptr(info.dli_fname) };
    let path = Path::new(cpath.to_str().ok()?);
    path.parent().map(Path::to_path_buf)
}

fn gpu_compiler_llvm_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    out.push(PathBuf::from(format!("{GPUC_BASE}/Current/Libraries/libLLVM.dylib")));
    if let Ok(entries) = std::fs::read_dir(GPUC_BASE) {
        let mut numeric: Vec<(u64, String)> = Vec::new();
        for entry in entries.flatten() {
            if let Ok(name) = entry.file_name().into_string() {
                if !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(val) = name.parse::<u64>() {
                        numeric.push((val, name));
                    }
                }
            }
        }
        numeric.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, name) in numeric {
            out.push(PathBuf::from(format!("{GPUC_BASE}/{name}/Libraries/libLLVM.dylib")));
        }
    }
    out
}

fn candidate_llvm_paths() -> Vec<(PathBuf, bool /* may_be_in_shared_cache */)> {
    let mut out = Vec::new();
    if let Ok(env_path) = std::env::var("RDNA4_LLVM_DYLIB") {
        if !env_path.is_empty() {
            out.push((PathBuf::from(env_path), true));
        }
    }
    if let Some(dir) = dylib_directory() {
        out.push((dir.join("libLLVM.19.1.dylib"), false));
        out.push((dir.join("libLLVM-19.dylib"), false));
        out.push((dir.join("libLLVM.dylib"), false));
        // From build/Release/librdna4_air2spirv.dylib -> ../../userspace/air2spirv/llvm19/lib/
        out.push((dir.join("../../userspace/air2spirv/llvm19/lib/libLLVM.19.1.dylib"), false));
        out.push((dir.join("../llvm19/lib/libLLVM.19.1.dylib"), false));
    }
    // Installed system location
    out.push((
        PathBuf::from("/Library/Application Support/RDNA4intosh/lib/libLLVM.19.1.dylib"),
        false,
    ));
    // Compile-time fallback relative to rdna4_capi manifest directory
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    out.push((manifest_dir.join("../llvm19/lib/libLLVM.19.1.dylib"), false));

    // Standard macOS Homebrew / MacPorts LLVM locations
    out.push((PathBuf::from("/opt/homebrew/opt/llvm@19/lib/libLLVM.dylib"), false));
    out.push((PathBuf::from("/usr/local/opt/llvm@19/lib/libLLVM.dylib"), false));
    out.push((PathBuf::from("/opt/local/libexec/llvm-19/lib/libLLVM.dylib"), false));
    out.push((PathBuf::from("/opt/homebrew/opt/llvm/lib/libLLVM.dylib"), false));
    out.push((PathBuf::from("/usr/local/opt/llvm/lib/libLLVM.dylib"), false));

    // Built-in macOS GPUCompiler.framework libLLVM.dylib (dyld shared cache, sandbox-safe!)
    for p in gpu_compiler_llvm_candidates() {
        out.push((p, true));
    }
    out
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    let ptr = libc::dlsym(handle, name.as_ptr() as *const c_char);
    if ptr.is_null() {
        let s = std::str::from_utf8(&name[..name.len() - 1]).unwrap_or("?");
        return Err(format!("missing LLVM symbol {s}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let ptr = libc::dlsym(handle, name.as_ptr() as *const c_char);
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

fn load_llvm_api() -> Result<LlvmApi, String> {
    let mut last_err = String::new();
    for (path, may_be_cached) in candidate_llvm_paths() {
        if !may_be_cached && !path.is_file() {
            continue;
        }
        let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err_ptr = unsafe { libc::dlerror() };
            if !err_ptr.is_null() {
                last_err = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
            continue;
        }
        let resolved = unsafe {
            (|| -> Result<LlvmApi, String> {
                let create_mem_buf: Option<CreateMemBufFn> =
                    load_opt_sym(handle, b"LLVMCreateMemoryBufferWithMemoryRange\0");
                let create_mem_buf_copy: Option<CreateMemBufCopyFn> =
                    load_opt_sym(handle, b"LLVMCreateMemoryBufferWithMemoryRangeCopy\0");
                if create_mem_buf.is_none() && create_mem_buf_copy.is_none() {
                    return Err("missing LLVMCreateMemoryBufferWithMemoryRange*".to_string());
                }
                Ok(LlvmApi {
                    context_create: load_sym(handle, b"LLVMContextCreate\0")?,
                    context_dispose: load_sym(handle, b"LLVMContextDispose\0")?,
                    context_set_diag: load_opt_sym(handle, b"LLVMContextSetDiagnosticHandler\0"),
                    get_diag_desc: load_opt_sym(handle, b"LLVMGetDiagInfoDescription\0"),
                    create_mem_buf,
                    create_mem_buf_copy,
                    dispose_mem_buf: load_sym(handle, b"LLVMDisposeMemoryBuffer\0")?,
                    parse_bitcode2: load_sym(handle, b"LLVMParseBitcodeInContext2\0")?,
                    print_module: load_sym(handle, b"LLVMPrintModuleToString\0")?,
                    dispose_message: load_sym(handle, b"LLVMDisposeMessage\0")?,
                    dispose_module: load_sym(handle, b"LLVMDisposeModule\0")?,
                    set_opaque_pointers: load_opt_sym(
                        handle,
                        b"_ZNK4llvm11LLVMContext17setOpaquePointersEb\0",
                    ),
                    run_passes: load_opt_sym(handle, b"LLVMRunPasses\0"),
                    create_pass_opts: load_opt_sym(handle, b"LLVMCreatePassBuilderOptions\0"),
                    dispose_pass_opts: load_opt_sym(handle, b"LLVMDisposePassBuilderOptions\0"),
                    consume_error: load_opt_sym(handle, b"LLVMConsumeError\0"),
                })
            })()
        };
        match resolved {
            Ok(api) => return Ok(api),
            Err(err) => {
                unsafe {
                    libc::dlclose(handle);
                }
                last_err = format!("{}: {err}", path.display());
                continue;
            }
        }
    }
    Err(format!(
        "failed to load libLLVM for AIR bitcode disassembly (set RDNA4_LLVM_DYLIB): {last_err}"
    ))
}

struct DiagCapture<'a> {
    api: &'a LlvmApi,
    msg: String,
}

unsafe extern "C" fn diag_callback(info: *mut c_void, opaque: *mut c_void) {
    if info.is_null() || opaque.is_null() {
        return;
    }
    let cap = &mut *(opaque as *mut DiagCapture<'_>);
    if !cap.msg.is_empty() {
        return;
    }
    if let Some(get_desc) = cap.api.get_diag_desc {
        let s = get_desc(info);
        if !s.is_null() {
            cap.msg = CStr::from_ptr(s).to_string_lossy().into_owned();
            (cap.api.dispose_message)(s);
        }
    }
}

pub fn can_run_passes() -> bool {
    LLVM_API
        .get_or_init(load_llvm_api)
        .as_ref()
        .is_ok_and(|api| {
            api.run_passes.is_some()
                && api.create_pass_opts.is_some()
                && api.dispose_pass_opts.is_some()
        })
}

pub fn disassemble_bitcode_in_memory(bc: &[u8]) -> Result<String, String> {
    disassemble_bitcode_with_passes(bc, 0)
}

/// Disassemble AIR LLVM bitcode into LLVM IR text, optionally running LLVM's
/// new pass manager passes on the parsed module before printing:
/// - `pass_level == 0`: plain disassembly
/// - `pass_level == 1`: `function(loop-simplify)`
/// - `pass_level >= 2`: `function(lowerswitch,fix-irreducible,unify-loop-exits,structurizecfg)`
pub fn disassemble_bitcode_with_passes(bc: &[u8], pass_level: u32) -> Result<String, String> {
    let api = LLVM_API.get_or_init(load_llvm_api).as_ref().map_err(|e| e.clone())?;
    if pass_level > 0
        && (api.run_passes.is_none()
            || api.create_pass_opts.is_none()
            || api.dispose_pass_opts.is_none())
    {
        return Err("loaded libLLVM does not export LLVMRunPasses".to_string());
    }

    unsafe {
        let ctx = (api.context_create)();
        if ctx.is_null() {
            return Err("LLVMContextCreate failed".to_string());
        }
        // Older Apple GPUCompiler LLVM prints typed pointers unless opaque pointers are enabled.
        if let Some(set_opaque) = api.set_opaque_pointers {
            set_opaque(ctx, 1);
        }
        let mut diag = DiagCapture {
            api,
            msg: String::new(),
        };
        if let Some(set_diag) = api.context_set_diag {
            set_diag(ctx, diag_callback, &mut diag as *mut DiagCapture<'_> as *mut c_void);
        }

        let buf_name = b"air_module\0";
        let membuf = if let Some(create_range) = api.create_mem_buf {
            create_range(
                bc.as_ptr() as *const c_char,
                bc.len(),
                buf_name.as_ptr() as *const c_char,
                0, // RequiresNullTerminator = 0
            )
        } else if let Some(create_copy) = api.create_mem_buf_copy {
            create_copy(
                bc.as_ptr() as *const c_char,
                bc.len(),
                buf_name.as_ptr() as *const c_char,
            )
        } else {
            std::ptr::null_mut()
        };
        if membuf.is_null() {
            (api.context_dispose)(ctx);
            return Err("LLVMCreateMemoryBufferWithMemoryRange failed".to_string());
        }

        let mut module: *mut c_void = std::ptr::null_mut();
        let rc = (api.parse_bitcode2)(ctx, membuf, &mut module);
        (api.dispose_mem_buf)(membuf);
        if rc != 0 || module.is_null() {
            if !module.is_null() {
                (api.dispose_module)(module);
            }
            (api.context_dispose)(ctx);
            return if !diag.msg.is_empty() {
                Err(format!("LLVMParseBitcodeInContext2 failed (rc={rc}): {}", diag.msg))
            } else {
                Err(format!("LLVMParseBitcodeInContext2 failed (rc={rc})"))
            };
        }

        if pass_level > 0 {
            let passes = if pass_level >= 2 {
                b"function(lowerswitch,fix-irreducible,unify-loop-exits,structurizecfg)\0".as_ptr()
            } else {
                b"function(loop-simplify)\0".as_ptr()
            } as *const c_char;
            let opts = (api.create_pass_opts.unwrap())();
            if opts.is_null() {
                (api.dispose_module)(module);
                (api.context_dispose)(ctx);
                return Err("LLVMCreatePassBuilderOptions failed".to_string());
            }
            let err = (api.run_passes.unwrap())(module, passes, std::ptr::null_mut(), opts);
            (api.dispose_pass_opts.unwrap())(opts);
            if !err.is_null() {
                if let Some(consume) = api.consume_error {
                    consume(err);
                }
                (api.dispose_module)(module);
                (api.context_dispose)(ctx);
                return Err(format!("LLVMRunPasses failed at pass_level={pass_level}"));
            }
        }

        let ir_ptr = (api.print_module)(module);
        let result = if ir_ptr.is_null() {
            Err("LLVMPrintModuleToString returned null".to_string())
        } else {
            let text = CStr::from_ptr(ir_ptr).to_string_lossy().into_owned();
            (api.dispose_message)(ir_ptr);
            Ok(text)
        };
        (api.dispose_module)(module);
        (api.context_dispose)(ctx);
        result
    }
}
