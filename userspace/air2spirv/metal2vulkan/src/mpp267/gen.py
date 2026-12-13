#!/usr/bin/env python3
# Metal 267 / 268 / 270 / 271: writes impl.metal (one [[visible]] extern "C" function per matmul2d / convolution2d run variant the
# headers declare, plus the cooperative-tensor helpers). 271: int4 / uint4 operands (n48q4), uint8 cooperative tensors, bfloat on the
# fast kernels, `__n48mpp_mml_*` (left input cooperative, right input a tensor: no gather).
# Then: lol-test/airdump/Resolve -src impl.metal -all <dir>  and  this script with "pack <dir>" -> impl.ll.txt
import re, sys, os
here = os.path.dirname(os.path.abspath(__file__))
H = "/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers/__impl/MPPTensorOpsMatMul2dImpl.h"
T = {"f16": "half", "f32": "float", "b16": "bfloat", "bf": "bfloat", "i8": "char", "ui8": "uchar", "i32": "int", "i4": "uchar", "ui4": "uchar"}
Q4 = {"i4": "true", "ui4": "false"}         # 4-bit operands: byte pointer in the signature, n48q4 into the kernel, element type int
def tt(code): return "int" if code in Q4 else T[code]
def arg(x, sp, code): return "n48q4<%s uchar *, %s>{%s, 0}" % (SP[sp], Q4[code], x) if code in Q4 else x
HC = H.replace("MatMul2dImpl", "Convolution2dImpl")
SP = {"dv": "device", "tg": "threadgroup", "th": "thread"}
CT = ["f16", "f32", "i32", "i8", "ui8", "b16"]      # element types of a cooperative tensor (bf = b16)
def variants():
    names = set(re.findall(r"__tensorops_impl_matmul2d_op_run_([a-z0-9_]+)\(", open(H).read()))
    out = set()
    for n in names:
        if "cooperative" in n: continue
        n = n[len("single_thread_"):] if n.startswith("single_thread_") else n
        p = n.split("_")
        if len(p) != 6 or any(p[i] not in SP for i in (0, 2, 4)) or any(p[i] not in T for i in (1, 3, 5)): continue
        out.add(n)
    return sorted(out)
def conv_variants():
    out = set()
    for n in set(re.findall(r"__tensorops_impl_convolution2d_op_run_([a-z0-9_]+)\(", open(HC).read())):
        p = n.split("_")
        if "cooperative" in n or len(p) != 6 or any(p[i] not in ("dv", "tg") for i in (0, 2, 4)) or any(p[i] not in T for i in (1, 3, 5)): continue
        out.add(n)
    return sorted(out)
def coop_variants(header, op):
    # run_cooperative_<sa>_<ta>_<sb>_<tb>_<tdest>: both inputs are tensors, the destination is a cooperative tensor
    out = set()
    for n in set(re.findall(r"__tensorops_impl_%s_op_run_cooperative_([a-z0-9_]+)\(" % op, open(header).read())):
        p = n.split("_")
        if len(p) != 5 or any(p[i] not in ("dv", "tg") for i in (0, 2)) or any(p[i] not in T for i in (1, 3, 4)): continue
        out.add(n)
    return sorted(out)
def coopin_variants():
    # run_cooperative_<...> with at least one cooperative input: operands are <space>_<type> (a tensor) or <type> (cooperative)
    out = []
    for n in sorted(set(re.findall(r"__tensorops_impl_matmul2d_op_run_cooperative_([a-z0-9_]+)\(", open(H).read()))):
        p = n.split("_"); ops = []; i = 0
        while i < len(p):
            if p[i] in SP: ops.append((p[i], p[i + 1] if i + 1 < len(p) else "")); i += 2
            else: ops.append(("co", p[i])); i += 1
        if len(ops) != 3 or not any(s == "co" for s, _ in ops[:2]): continue
        if any(s == "th" for s, _ in ops) or any(t not in T for _, t in ops) or any(s == "co" and t not in CT for s, t in ops): continue
        out.append((n, ops))
    return out
RT = ["f16", "f32", "i32", "b16"]          # reduction element types
def helper_names():
    n = ["__n48mpp_co_num", "__n48mpp_co_valid", "__n48mpp_co_coord"]
    n += ["__n48mpp_co_init_" + t for t in CT] + ["__n48mpp_co_cp_" + t for t in CT]
    n += ["__n48mpp_co_%s_%s_%s" % (k, s, t) for k in ("ld", "st") for s in ("dv", "tg") for t in CT]
    n += ["__n48mpp_co_ga_" + t for t in CT] + ["__n48mpp_co_cv_%s_%s" % (a, b) for a in CT for b in CT if a != b] + ["__n48mpp_co_red_" + t for t in RT]
    return n
def all_names():
    return (["__n48mpp_mm_" + v for v in variants()] + ["__n48mpp_cv_" + v for v in conv_variants()] +
            ["__n48mpp_mmco_" + v for v in coop_variants(H, "matmul2d")] + ["__n48mpp_cvco_" + v for v in coop_variants(HC, "convolution2d")] +
            ["__n48mpp_mmi_" + n for n, ops in coopin_variants() if ops[0][0] != "co"] +
            ["__n48mpp_mml_" + n for n, ops in coopin_variants() if ops[0][0] == "co"] + helper_names())
if len(sys.argv) > 2 and sys.argv[1] == "pack":
    # 271: modules are packed in chunks of about 1 MiB of text, each LZFSE-compressed on its own, so a process unpacks only the chunks
    # holding the functions its shaders call (impl.ll.idx: "C <offset> <compressed> <raw>" per chunk, then "F <name> <chunk>").
    d = sys.argv[2]; import subprocess, tempfile
    chunks = []; cur = []; size = 0; index = []
    for name in sorted(all_names()):
        txt = open(os.path.join(d, name + ".ll")).read()
        keep = [l for l in txt.splitlines() if not l.startswith(("; ModuleID", "source_filename", "!llvm.", "!air.")) and not re.match(r"^!\d+ = ", l)]
        txt = "\n".join(keep)
        txt = re.sub(r", !(tbaa|alias\.scope|noalias|llvm\.loop|tbaa\.struct) !\d+", "", txt)
        part = ";N48MPP %s\n%s\n" % (name, txt)
        if cur and size + len(part) > (1 << 20): chunks.append("".join(cur)); cur = []; size = 0
        cur.append(part); size += len(part); index.append((name, len(chunks)))
    if cur: chunks.append("".join(cur))
    blob = b""; lines = []; raw_total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(chunks):
            raw = c.encode(); src_p = os.path.join(tmp, "c.txt"); dst_p = os.path.join(tmp, "c.z"); open(src_p, "wb").write(raw)
            subprocess.check_call(["/usr/bin/compression_tool", "-encode", "-a", "lzfse", "-i", src_p, "-o", dst_p])
            z = open(dst_p, "rb").read(); lines.append("C %d %d %d" % (len(blob), len(z), len(raw))); blob += z; raw_total += len(raw)
    lines += ["F %s %d" % (n, c) for n, c in index]
    open(os.path.join(here, "impl.ll.lzfse"), "wb").write(blob)
    open(os.path.join(here, "impl.ll.idx"), "w").write("\n".join(lines) + "\n")
    if os.path.exists(os.path.join(here, "impl.ll.len")): os.remove(os.path.join(here, "impl.ll.len"))
    print(len(index), "modules in", len(chunks), "chunks,", raw_total, "bytes ->", len(blob)); sys.exit(0)
if len(sys.argv) > 1 and sys.argv[1] == "names":
    print("\n".join(all_names())); sys.exit(0)
src = [open(os.path.join(here, "impl_head.metal")).read()]
R2 = lambda x: "long %s0, long %s1, long %ss0, long %ss1, long %sb" % (x, x, x, x, x)
R4 = lambda x: "%s, %s, long %sb" % (", ".join("long %s%d" % (x, i) for i in range(4)), ", ".join("long %ss%d" % (x, i) for i in range(4)), x)
A4 = lambda x: "%s, %s, %s, %sb" % (x, ", ".join("%s%d" % (x, i) for i in range(4)), ", ".join("%ss%d" % (x, i) for i in range(4)), x)
def acc_of(tc): return "int" if tc == "int" else "float"
def fn(base, types): return base          # 271: bfloat takes the fast kernels too (n48l4 / n48s4)
for v in variants():
    p = v.split("_"); ta, tb, tc = T[p[1]], T[p[3]], T[p[5]]
    ops = ["%s %s *%s, %s" % (SP[s], t, x, R2(x)) for x, (s, t) in zip("abc", [(p[0], ta), (p[2], tb), (p[4], tc)])]
    src.append('extern "C" [[visible]] void __n48mpp_mm_%s(thread const N48MMDesc &d, %s, int threads, int single)\n{ %s<%s, %s, %s, %s>(d, %s, a0, a1, as0, as1, ab, %s, b0, b1, bs0, bs1, bb, c, c0, c1, cs0, cs1, cb, threads, single); }\n' % (v, ", ".join(ops), fn("n48mm", (ta, tb, tc)), acc_of(tc), tt(p[1]), tt(p[3]), tc, arg("a", p[0], p[1]), arg("b", p[2], p[3])))
for v in coop_variants(H, "matmul2d"):
    p = v.split("_"); ta, tb, tc = T[p[1]], T[p[3]], T[p[4]]
    ops = ["%s %s *%s, %s" % (SP[s], t, x, R2(x)) for x, (s, t) in zip("ab", [(p[0], ta), (p[2], tb)])]
    src.append('extern "C" [[visible]] void __n48mpp_mmco_%s(thread const N48MMDesc &d, %s, thread %s *c, int threads)\n{ %s<%s, %s, %s, %s>(d, %s, a0, a1, as0, as1, ab, %s, b0, b1, bs0, bs1, bb, c, (long)d.n, (long)d.m, 1l, (long)d.n, 0l, threads, 2); }\n' % (v, ", ".join(ops), tc, fn("n48mm", (ta, tb, tc)), acc_of(tc), tt(p[1]), tt(p[3]), tc, arg("a", p[0], p[1]), arg("b", p[2], p[3])))
for v in conv_variants():
    p = v.split("_"); ta, tb, tc = T[p[1]], T[p[3]], T[p[5]]
    ops = ["%s %s *%s, %s" % (SP[s_], t, x, R4(x)) for x, (s_, t) in zip("awo", [(p[0], ta), (p[2], tb), (p[4], tc)])]
    src.append('extern "C" [[visible]] void __n48mpp_cv_%s(thread const N48CVDesc &d, %s, int threads, thread const int2 &off)\n{ %s<%s, %s, %s, %s>(d, %s, threads, off, 0); }\n' % (v, ", ".join(ops), fn("n48cv", (ta, tb, tc)), acc_of(tc), ta, tb, tc, ", ".join(A4(x) for x in "awo")))
for v in coop_variants(HC, "convolution2d"):
    p = v.split("_"); ta, tb, tc = T[p[1]], T[p[3]], T[p[4]]
    ops = ["%s %s *%s, %s" % (SP[s_], t, x, R4(x)) for x, (s_, t) in zip("aw", [(p[0], ta), (p[2], tb)])]
    src.append('extern "C" [[visible]] void __n48mpp_cvco_%s(thread const N48CVDesc &d, %s, thread %s *o, int threads, thread const int2 &off)\n{ %s<%s, %s, %s, %s>(d, %s, o, (long)d.dst.x, (long)d.dst.y, (long)d.dst.z, (long)d.dst.w, 1l, 0l, 0l, 0l, 0l, threads, off, 2); }\n' % (v, ", ".join(ops), tc, fn("n48cv", (ta, tb, tc)), acc_of(tc), ta, tb, tc, ", ".join(A4(x) for x in "aw")))
for t in CT:
    src.append('extern "C" [[visible]] void __n48mpp_co_init_%s(thread %s *ct, long total, int threads) { n48co_init(ct, total, threads); }' % (t, T[t]))
    src.append('extern "C" [[visible]] void __n48mpp_co_cp_%s(thread %s *dst, thread %s *src, long total, int threads) { n48co_copy(dst, src, total, threads); }' % (t, T[t], T[t]))
    for s in ("dv", "tg"):
        src.append('extern "C" [[visible]] void __n48mpp_co_ld_%s_%s(thread %s *ct, %s %s *s, %s, int rank, long d0, long d1, long d2, long d3, int threads) { n48co_ld(ct, %s, rank, d0, d1, d2, d3, threads); }' % (s, t, T[t], SP[s], T[t], R4("s"), A4("s")))
        src.append('extern "C" [[visible]] void __n48mpp_co_st_%s_%s(thread %s *ct, %s %s *o, %s, long d0, long d1, long d2, long d3, int threads) { n48co_st(ct, %s, d0, d1, d2, d3, threads); }' % (s, t, T[t], SP[s], T[t], R4("o"), A4("o")))
for n, ops in coopin_variants():
    ts = [T[t] for _, t in ops]; args = []
    for x, (sp, t) in zip("ab", ops[:2]):
        args.append("%s %s *%s, %s" % ("thread" if sp == "co" else SP[sp], T[t], x, R2(x)))
    if ops[2][0] == "co": args.append("thread %s *c" % ts[2]); cpass = "c, (long)d.n, (long)d.m, 1l, (long)d.n, 0l"; flags = 2
    else: args.append("%s %s *c, %s" % (SP[ops[2][0]], ts[2], R2("c"))); cpass = "c, c0, c1, cs0, cs1, cb"; flags = 0
    bx = arg("b", ops[1][0], ops[1][1]) if ops[1][0] != "co" else "b"
    if ops[0][0] != "co": src.append('extern "C" [[visible]] void __n48mpp_mmi_%s(thread const N48MMDesc &d, %s, int threads)\n{ %s<%s, %s, %s, %s>(d, a, a0, a1, as0, as1, ab, %s, b0, b1, bs0, bs1, bb, %s, threads, %d); }\n' % (n, ", ".join(args), fn("n48mm", ts), acc_of(ts[2]), tt(ops[0][1]), tt(ops[1][1]), ts[2], bx, cpass, flags))
    if ops[0][0] == "co":
        # 271: the left input stays in the lanes (no gather): thread T *a is this lane's storage; a cooperative right input is
        # gathered by the caller into a thread tensor (as for __n48mpp_mmi_*)
        margs = ["thread %s *a" % ts[0], args[1], args[2]]
        src.append('extern "C" [[visible]] void __n48mpp_mml_%s(thread const N48MMDesc &d, %s, int threads)\n{ n48mml<%s, %s, %s, %s>(d, a, %s, b0, b1, bs0, bs1, bb, %s, threads, %d); }\n' % (n, ", ".join(margs), acc_of(ts[2]), ts[0], tt(ops[1][1]), ts[2], bx, cpass, flags))
for t in CT:
    src.append('extern "C" [[visible]] void __n48mpp_co_ga_%s(thread %s *ct, thread %s *full, long total, int threads) { n48co_gather(ct, full, total, threads); }' % (t, T[t], T[t]))
    for b in CT:
        if b != t: src.append('extern "C" [[visible]] void __n48mpp_co_cv_%s_%s(thread %s *dst, thread %s *src, long total, int threads) { n48co_convert(dst, src, total, threads); }' % (t, b, T[t], T[b]))
for t in RT:
    src.append('extern "C" [[visible]] void __n48mpp_co_red_%s(thread %s *src, thread %s *dst, long M, long N, int dim, %s identity, int op) { n48co_reduce(src, dst, M, N, dim, identity, op); }' % (t, T[t], T[t], T[t]))
open(os.path.join(here, "impl.metal"), "w").write("\n".join(src) + "\n"); print(len(src) - 1, "functions")
