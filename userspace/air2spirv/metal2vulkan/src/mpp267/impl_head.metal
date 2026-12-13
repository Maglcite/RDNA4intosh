#include <metal_stdlib>
using namespace metal;
#define N48I __attribute__((always_inline)) inline
N48I ushort n48_sgi() { return __metal_get_simdgroup_index_in_threadgroup(ushort()); }
N48I ushort n48_lane() { return __metal_get_thread_index_in_simdgroup(ushort()); }
N48I uint n48_sgsize() { return __metal_get_simdgroup_size(uint()); }
struct N48MMDesc { int m, n, k; bool tl, tr, relaxed; int mode; };
// Metal 270: how a destination of `total` elements is divided among the `threads` of the execution scope: thread `tid` owns the
// elements [tid * cap, tid * cap + cap) of the linear order (dimension 0 innermost). A cooperative tensor keeps exactly those
// elements, in that order, in its thread-private storage.
struct N48Part { long tid, cap, e0, e1; };
N48I N48Part n48_part(long total, int threads, bool single) {
    N48Part p; long T = 1; p.tid = 0;
    if (!single && threads > 1) { long sg = max((long)n48_sgsize(), 1l); long groups = max((long)threads / sg, 1l); p.tid = (long)(n48_sgi() % groups) * sg + (long)n48_lane(); T = groups * sg; }
    p.cap = (total + T - 1) / T; p.e0 = min(p.tid * p.cap, total); p.e1 = min(p.e0 + p.cap, total); return p;
}
// Four neighbouring elements: one load / store from device memory, four from threadgroup / thread memory.
template <typename T> N48I vec<T, 4> n48ld4(device T *p) { return vec<T, 4>(*(device packed_vec<T, 4> *)p); }
template <typename T> N48I vec<T, 4> n48ld4(threadgroup T *p) { return vec<T, 4>(p[0], p[1], p[2], p[3]); }
template <typename T> N48I vec<T, 4> n48ld4(thread T *p) { return vec<T, 4>(p[0], p[1], p[2], p[3]); }
template <typename T> N48I void n48st4(device T *p, vec<T, 4> v) { *(device packed_vec<T, 4> *)p = v; }
template <typename T> N48I void n48st4(threadgroup T *p, vec<T, 4> v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
template <typename T> N48I void n48st4(thread T *p, vec<T, 4> v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
// Metal 271: the kernels reach elements only through n48l4<ACC>(p) (p[0..3] as ACC) and n48s4<TC>(p, v), so element types without
// packed vectors (bfloat: one 8-byte load, widened by shifts) and packed 4-bit operands (n48q4) take the same fast kernels.
template <typename ACC, typename P> N48I vec<ACC, 4> n48l4(P p) { return vec<ACC, 4>(n48ld4(p)); }
template <typename ACC> N48I vec<ACC, 4> n48l4(device bfloat *p) { const uint4 u = uint4(ushort4(*(device packed_ushort4 *)p)) << 16; return vec<ACC, 4>(as_type<float4>(u)); }
template <typename ACC> N48I vec<ACC, 4> n48l4(threadgroup bfloat *p) { return vec<ACC, 4>(ACC(float(p[0])), ACC(float(p[1])), ACC(float(p[2])), ACC(float(p[3]))); }
template <typename ACC> N48I vec<ACC, 4> n48l4(thread bfloat *p) { return vec<ACC, 4>(ACC(float(p[0])), ACC(float(p[1])), ACC(float(p[2])), ACC(float(p[3]))); }
template <typename TC, typename ACC, typename P> N48I void n48s4(P p, vec<ACC, 4> v) { n48st4(p, vec<TC, 4>(v)); }
template <typename TC, typename ACC> N48I void n48s4(device bfloat *p, vec<ACC, 4> v) { p[0] = bfloat(float(v.x)); p[1] = bfloat(float(v.y)); p[2] = bfloat(float(v.z)); p[3] = bfloat(float(v.w)); }
template <typename TC, typename ACC> N48I void n48s4(threadgroup bfloat *p, vec<ACC, 4> v) { p[0] = bfloat(float(v.x)); p[1] = bfloat(float(v.y)); p[2] = bfloat(float(v.z)); p[3] = bfloat(float(v.w)); }
template <typename TC, typename ACC> N48I void n48s4(thread bfloat *p, vec<ACC, 4> v) { p[0] = bfloat(float(v.x)); p[1] = bfloat(float(v.y)); p[2] = bfloat(float(v.z)); p[3] = bfloat(float(v.w)); }
// A tensor of int4b_format / uint4b_format: two elements per byte, element 2i in the low 4 bits of byte i; o = element offset.
template <typename P, bool S> struct n48q4 {
    P p; long o;
    N48I int operator[](long i) const { const long e = o + i; const int v = int((uint(p[e >> 1]) >> uint((e & 1) * 4)) & 15u); return S ? ((v ^ 8) - 8) : v; }
    N48I n48q4 operator+(long i) const { return n48q4{p, o + i}; }
};
template <typename ACC, typename P, bool S> N48I vec<ACC, 4> n48l4(n48q4<P, S> q) {
    if ((q.o & 1) == 0) { const uint lo = uint(q.p[q.o >> 1]), hi = uint(q.p[(q.o >> 1) + 1]);
        int4 v = int4(int(lo & 15u), int(lo >> 4), int(hi & 15u), int(hi >> 4)); if (S) v = (v ^ 8) - 8; return vec<ACC, 4>(v); }
    return vec<ACC, 4>(ACC(q[0]), ACC(q[1]), ACC(q[2]), ACC(q[3]));
}
// acc[w] (4 results each, NW x 4 neighbouring columns) += sum over k of a[k] * b[column, k]. Unit strides: a[k] at pa + k, the columns at
// pb + column, the next k at + sk.
template <int NW, typename ACC, typename PA, typename PB>
N48I void n48dot_unit(PA pa, PB pb, long sk, long K, thread vec<ACC, 4> *acc) {
    long k = 0;
    for (; k + 4 <= K; k += 4) {
        const vec<ACC, 4> av = n48l4<ACC>(pa + k);
        for (int w = 0; w < NW; w++) { PB q = pb + (w * 4 + k * sk);
            acc[w] += av.x * n48l4<ACC>(q) + av.y * n48l4<ACC>(q + sk) + av.z * n48l4<ACC>(q + 2 * sk) + av.w * n48l4<ACC>(q + 3 * sk); }
    }
    for (; k < K; k++) { const ACC av = ACC(pa[k]); for (int w = 0; w < NW; w++) acc[w] += av * n48l4<ACC>(pb + (w * 4 + k * sk)); }
}
// The same for any strides (sa between the k of a, sn between columns of b).
template <int NW, typename ACC, typename PA, typename PB>
N48I void n48dot_any(PA pa, long sa, PB pb, long sn, long sk, long K, thread vec<ACC, 4> *acc) {
    for (long k = 0; k < K; k++) { const ACC av = ACC(pa[k * sa]);
        for (int w = 0; w < NW; w++) { PB q = pb + (w * 4 * sn + k * sk); acc[w] += av * vec<ACC, 4>(ACC(q[0]), ACC(q[sn]), ACC(q[2 * sn]), ACC(q[3 * sn])); } }
}
template <int NW, typename ACC, typename TC, typename PC> N48I void n48acc_begin(PC pc, long sc, bool add, thread vec<ACC, 4> *acc) {
    for (int w = 0; w < NW; w++) {
        if (!add) acc[w] = vec<ACC, 4>(ACC(0));
        else if (sc == 1) acc[w] = n48l4<ACC>(pc + w * 4);
        else { PC q = pc + w * 4 * sc; acc[w] = vec<ACC, 4>(ACC(q[0]), ACC(q[sc]), ACC(q[2 * sc]), ACC(q[3 * sc])); }
    }
}
template <int NW, typename ACC, typename TC, typename PC> N48I void n48acc_end(PC pc, long sc, thread vec<ACC, 4> *acc) {
    for (int w = 0; w < NW; w++) {
        if (sc == 1) n48s4<TC>(pc + w * 4, acc[w]);
        else { PC q = pc + w * 4 * sc; q[0] = TC(acc[w].x); q[sc] = TC(acc[w].y); q[2 * sc] = TC(acc[w].z); q[3 * sc] = TC(acc[w].w); }
    }
}
// matmul2d. A[k, m] (transpose_left: [m, k]), B[n, k] (transpose_right: [k, n]), C[n, m]; dimension 0 innermost.
// flags: 1 = one thread does the whole destination, 2 = cooperative destination (c = this thread's storage; c0 = N, c1 = M of the
// descriptor, cs0 = 1, cs1 = N; elements outside the operands' extents become 0 unless the mode accumulates).
template <typename ACC, typename TA, typename TB, typename TC, typename PA, typename PB, typename PC>
N48I void n48mm(thread const N48MMDesc &d, PA a, long a0, long a1, long as0, long as1, long ab,
                  PB b, long b0, long b1, long bs0, long bs1, long bb,
                  PC c, long c0, long c1, long cs0, long cs1, long cb, int threads, int flags) {
    const bool coop = (flags & 2) != 0, add = d.mode == 1;
    long M = min((long)d.m, c1), N = min((long)d.n, c0);
    const long Mv = min(M, d.tl ? a0 : a1), Nv = min(N, d.tr ? b1 : b0);
    if (!coop) { M = Mv; N = Nv; }
    long K = min(d.tl ? a1 : a0, d.tr ? b0 : b1); if (d.k >= 0) K = min(K, (long)d.k);
    const long sAk = d.tl ? as1 : as0, sAm = d.tl ? as0 : as1, sBn = d.tr ? bs1 : bs0, sBk = d.tr ? bs0 : bs1;
    if (M <= 0 || N <= 0) return;
    const N48Part p = n48_part(M * N, threads, (flags & 1) != 0);
    if (coop) cb = -p.e0;
    const bool unit = sAk == 1 && sBn == 1;
    for (long e = p.e0; e < p.e1;) {
        const long m = e / N, n = e - m * N, run = min(p.e1 - e, N - n);
        const long valid = m < Mv ? max(min(run, Nv - n), 0l) : 0;
        PA pa = a + (ab + m * sAm); PB pb = b + (bb + n * sBn); PC pc = c + (cb + n * cs0 + m * cs1);
        long j = 0;
        for (; j + 16 <= valid; j += 16) { vec<ACC, 4> acc[4]; n48acc_begin<4, ACC, TC, PC>(pc + j * cs0, cs0, add, acc);
            if (unit) n48dot_unit<4, ACC, PA, PB>(pa, pb + j, sBk, K, acc); else n48dot_any<4, ACC, PA, PB>(pa, sAk, pb + j * sBn, sBn, sBk, K, acc);
            n48acc_end<4, ACC, TC, PC>(pc + j * cs0, cs0, acc); }
        for (; j + 4 <= valid; j += 4) { vec<ACC, 4> acc[1]; n48acc_begin<1, ACC, TC, PC>(pc + j * cs0, cs0, add, acc);
            if (unit) n48dot_unit<1, ACC, PA, PB>(pa, pb + j, sBk, K, acc); else n48dot_any<1, ACC, PA, PB>(pa, sAk, pb + j * sBn, sBn, sBk, K, acc);
            n48acc_end<1, ACC, TC, PC>(pc + j * cs0, cs0, acc); }
        for (; j < valid; j++) { ACC acc = add ? ACC(pc[j * cs0]) : ACC(0); PB q = pb + j * sBn;
            for (long k = 0; k < K; k++) acc += ACC(pa[k * sAk]) * ACC(q[k * sBk]);
            pc[j * cs0] = TC(acc); }
        if (coop && !add) for (; j < run; j++) pc[j * cs0] = TC(0);
        e += run;
    }
}
// The Metal 267 loop, kept for element types without packed vectors (bfloat).
template <typename ACC, typename TA, typename TB, typename TC, typename PA, typename PB, typename PC>
N48I void n48mm_plain(thread const N48MMDesc &d, PA a, long a0, long a1, long as0, long as1, long ab,
                  PB b, long b0, long b1, long bs0, long bs1, long bb,
                  PC c, long c0, long c1, long cs0, long cs1, long cb, int threads, int flags) {
    const bool coop = (flags & 2) != 0, add = d.mode == 1;
    long M = min((long)d.m, c1), N = min((long)d.n, c0);
    const long Mv = min(M, d.tl ? a0 : a1), Nv = min(N, d.tr ? b1 : b0);
    if (!coop) { M = Mv; N = Nv; }
    long K = min(d.tl ? a1 : a0, d.tr ? b0 : b1); if (d.k >= 0) K = min(K, (long)d.k);
    if (M <= 0 || N <= 0) return;
    const N48Part p = n48_part(M * N, threads, (flags & 1) != 0);
    if (coop) cb = -p.e0;
    for (long e = p.e0; e < p.e1; e++) {
        const long m = e / N, n = e % N; const long ic = cb + n * cs0 + m * cs1;
        if (m >= Mv || n >= Nv) { if (!add) c[ic] = TC(ACC(0)); continue; }
        ACC acc = 0;
        for (long k = 0; k < K; k++) {
            long ia = ab + (d.tl ? m * as0 + k * as1 : k * as0 + m * as1);
            long ib = bb + (d.tr ? k * bs0 + n * bs1 : n * bs0 + k * bs1);
            acc += ACC(a[ia]) * ACC(b[ib]);
        }
        if (add) acc += ACC(c[ic]);
        c[ic] = TC(acc);
    }
}
// convolution2d (NHWC activation [C, W, H, N], HWIO weights [O, I, KW, KH], destination [O, W, H, N]; dim 0 innermost).
// Source position = destination * stride + offset - ((kernel - 1) * dilation + 1) / 2 + tap * dilation (vector .x = width), as Apple's
// library computes it; taps outside the activation tensor read 0. flags 2 = cooperative destination (o = this thread's storage,
// o0..o3 = the descriptor's destination, unit strides). groups > 1: output channel oc reads the input channels of its own group.
struct N48CVDesc { int4 dst; int4 src; int2 kern; int act, wl; int2 strides; int2 dil; int groups; bool relaxed; char pad0[3]; int mode; char pad1[4]; };
template <typename ACC, typename TA, typename TW, typename TD, typename PA, typename PW, typename PD>
N48I void n48cv(thread const N48CVDesc &d, PA a, long a0, long a1, long a2, long a3, long as0, long as1, long as2, long as3, long ab,
                  PW w, long w0, long w1, long w2, long w3, long ws0, long ws1, long ws2, long ws3, long wb,
                  PD o, long o0, long o1, long o2, long o3, long os0, long os1, long os2, long os3, long ob, int threads, thread const int2 &off, int flags) {
    const bool coop = (flags & 2) != 0, add = d.mode == 1;
    long O = min((long)d.dst.x, o0), OW = min((long)d.dst.y, o1), OH = min((long)d.dst.z, o2), NB = min((long)d.dst.w, o3);
    const long Ov = min(O, w0), NBv = min(NB, a3);
    if (!coop) { O = Ov; NB = NBv; }
    const long G = max((long)d.groups, 1l), Og = max(Ov / G, 1l);
    const long C = G > 1 ? min(w1, a0 / G) : min((long)d.src.x, min(a0, w1)), KW = min((long)d.kern.x, w2), KH = min((long)d.kern.y, w3);
    const long px = ((d.kern.x - 1) * d.dil.x + 1) / -2, py = ((d.kern.y - 1) * d.dil.y + 1) / -2;
    if (O <= 0 || OW <= 0 || OH <= 0 || NB <= 0) return;
    const N48Part p = n48_part(O * OW * OH * NB, threads, false);
    if (coop) { ob = -p.e0; os0 = 1; os1 = O; os2 = O * OW; os3 = O * OW * OH; }
    const bool unit = as0 == 1 && ws0 == 1 && G == 1;
    for (long e = p.e0; e < p.e1;) {
        long r = e / O; const long oc = e - r * O, run = min(p.e1 - e, O - oc);
        const long x = r % OW; r /= OW; const long y = r % OH, n = r / OH;
        const long valid = n < NBv ? max(min(run, Ov - oc), 0l) : 0;
        PD po = o + (ob + oc * os0 + x * os1 + y * os2 + n * os3);
        long j = 0;
        if (G == 1) {
            for (; j + 16 <= valid; j += 16) { vec<ACC, 4> acc[4]; n48acc_begin<4, ACC, TD, PD>(po + j * os0, os0, add, acc);
                for (long ky = 0; ky < KH; ky++) { const long sy = y * d.strides.y + off.y + py + ky * d.dil.y; if (sy < 0 || sy >= a2) continue;
                    for (long kx = 0; kx < KW; kx++) { const long sx = x * d.strides.x + off.x + px + kx * d.dil.x; if (sx < 0 || sx >= a1) continue;
                        PA pa = a + (ab + sx * as1 + sy * as2 + n * as3); PW pw = w + (wb + (oc + j) * ws0 + kx * ws2 + ky * ws3);
                        if (unit) n48dot_unit<4, ACC, PA, PW>(pa, pw, ws1, C, acc); else n48dot_any<4, ACC, PA, PW>(pa, as0, pw, ws0, ws1, C, acc); } }
                n48acc_end<4, ACC, TD, PD>(po + j * os0, os0, acc); }
            for (; j + 4 <= valid; j += 4) { vec<ACC, 4> acc[1]; n48acc_begin<1, ACC, TD, PD>(po + j * os0, os0, add, acc);
                for (long ky = 0; ky < KH; ky++) { const long sy = y * d.strides.y + off.y + py + ky * d.dil.y; if (sy < 0 || sy >= a2) continue;
                    for (long kx = 0; kx < KW; kx++) { const long sx = x * d.strides.x + off.x + px + kx * d.dil.x; if (sx < 0 || sx >= a1) continue;
                        PA pa = a + (ab + sx * as1 + sy * as2 + n * as3); PW pw = w + (wb + (oc + j) * ws0 + kx * ws2 + ky * ws3);
                        if (unit) n48dot_unit<1, ACC, PA, PW>(pa, pw, ws1, C, acc); else n48dot_any<1, ACC, PA, PW>(pa, as0, pw, ws0, ws1, C, acc); } }
                n48acc_end<1, ACC, TD, PD>(po + j * os0, os0, acc); }
        }
        for (; j < valid; j++) { ACC acc = add ? ACC(po[j * os0]) : ACC(0); const long c0 = G > 1 ? ((oc + j) / Og) * C : 0;
            for (long ky = 0; ky < KH; ky++) { const long sy = y * d.strides.y + off.y + py + ky * d.dil.y; if (sy < 0 || sy >= a2) continue;
                for (long kx = 0; kx < KW; kx++) { const long sx = x * d.strides.x + off.x + px + kx * d.dil.x; if (sx < 0 || sx >= a1) continue;
                    PA pa = a + (ab + c0 * as0 + sx * as1 + sy * as2 + n * as3); PW pw = w + (wb + (oc + j) * ws0 + kx * ws2 + ky * ws3);
                    for (long c = 0; c < C; c++) acc += ACC(pa[c * as0]) * ACC(pw[c * ws1]); } }
            po[j * os0] = TD(acc); }
        if (coop && !add) for (; j < run; j++) po[j * os0] = TD(ACC(0));
        e += run;
    }
}
template <typename ACC, typename TA, typename TW, typename TD, typename PA, typename PW, typename PD>
N48I void n48cv_plain(thread const N48CVDesc &d, PA a, long a0, long a1, long a2, long a3, long as0, long as1, long as2, long as3, long ab,
                  PW w, long w0, long w1, long w2, long w3, long ws0, long ws1, long ws2, long ws3, long wb,
                  PD o, long o0, long o1, long o2, long o3, long os0, long os1, long os2, long os3, long ob, int threads, thread const int2 &off, int flags) {
    const bool coop = (flags & 2) != 0, add = d.mode == 1;
    long O = min((long)d.dst.x, o0), OW = min((long)d.dst.y, o1), OH = min((long)d.dst.z, o2), NB = min((long)d.dst.w, o3);
    const long Ov = min(O, w0), NBv = min(NB, a3);
    if (!coop) { O = Ov; NB = NBv; }
    const long G = max((long)d.groups, 1l), Og = max(Ov / G, 1l);
    const long C = G > 1 ? min(w1, a0 / G) : min((long)d.src.x, min(a0, w1)), KW = min((long)d.kern.x, w2), KH = min((long)d.kern.y, w3);
    const long px = ((d.kern.x - 1) * d.dil.x + 1) / -2, py = ((d.kern.y - 1) * d.dil.y + 1) / -2;
    if (O <= 0 || OW <= 0 || OH <= 0 || NB <= 0) return;
    const N48Part p = n48_part(O * OW * OH * NB, threads, false);
    if (coop) { ob = -p.e0; os0 = 1; os1 = O; os2 = O * OW; os3 = O * OW * OH; }
    for (long e = p.e0; e < p.e1; e++) {
        long oc = e % O, r = e / O, x = r % OW; r /= OW; long y = r % OH, n = r / OH;
        const long io = ob + oc * os0 + x * os1 + y * os2 + n * os3;
        if (oc >= Ov || n >= NBv) { if (!add) o[io] = TD(ACC(0)); continue; }
        ACC acc = 0; const long c0 = G > 1 ? (oc / Og) * C : 0;
        for (long ky = 0; ky < KH; ky++) {
            long sy = y * d.strides.y + off.y + py + ky * d.dil.y; if (sy < 0 || sy >= a2) continue;
            for (long kx = 0; kx < KW; kx++) {
                long sx = x * d.strides.x + off.x + px + kx * d.dil.x; if (sx < 0 || sx >= a1) continue;
                for (long c = 0; c < C; c++)
                    acc += ACC(a[ab + (c0 + c) * as0 + sx * as1 + sy * as2 + n * as3]) * ACC(w[wb + oc * ws0 + c * ws1 + kx * ws2 + ky * ws3]);
            }
        }
        if (add) acc += ACC(o[io]);
        o[io] = TD(acc);
    }
}
// Metal 270: cooperative tensors. The thread-private storage of a cooperative destination holds this thread's part (n48_part) of the
// destination d0 x d1 x d2 x d3 (matmul2d: N x M x 1 x 1, convolution2d: O x W x H x N), element i = linear element e0 + i.
extern "C" [[visible]] ushort __n48mpp_co_num(long total, int threads) { const N48Part p = n48_part(total, threads, false); return (ushort)min(p.cap, 65535l); }
extern "C" [[visible]] bool __n48mpp_co_valid(ushort i, long total, int threads) { const N48Part p = n48_part(total, threads, false); return p.e0 + (long)i < p.e1; }
extern "C" [[visible]] int4 __n48mpp_co_coord(ushort i, long d0, long d1, long d2, long d3, int threads) {
    const N48Part p = n48_part(d0 * d1 * d2 * d3, threads, false); long r = p.e0 + (long)i; int4 c;
    c.x = (int)(r % d0); r /= d0; c.y = (int)(r % d1); r /= d1; c.z = (int)(r % d2); c.w = (int)(r / d2); return c;
}
template <typename T> N48I void n48co_init(thread T *ct, long total, int threads) { const N48Part p = n48_part(total, threads, false); for (long i = 0; i < p.cap; i++) ct[i] = T(0); }
template <typename T> N48I void n48co_copy(thread T *dst, thread T *src, long total, int threads) { const N48Part p = n48_part(total, threads, false); for (long i = 0; i < p.cap; i++) dst[i] = src[i]; }
// rank 1 source: one value per position of dimension 0 (a bias); else the source's own rank, elements outside it read 0.
template <typename T, typename PS> N48I void n48co_ld(thread T *ct, PS s, long s0, long s1, long s2, long s3, long ss0, long ss1, long ss2, long ss3, long sb, int rank,
                                                     long d0, long d1, long d2, long d3, int threads) {
    const N48Part p = n48_part(d0 * d1 * d2 * d3, threads, false);
    for (long e = p.e0; e < p.e1; e++) {
        long r = e / d0; const long i0 = e - r * d0, i1 = r % d1; r /= d1; const long i2 = r % d2, i3 = r / d2;
        T v = T(0);
        if (rank == 1) { if (i0 < s0) v = s[sb + i0 * ss0]; }
        else if (i0 < s0 && i1 < s1 && i2 < s2 && i3 < s3) v = s[sb + i0 * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3];
        ct[e - p.e0] = v;
    }
}
template <typename T, typename PD> N48I void n48co_st(thread T *ct, PD o, long o0, long o1, long o2, long o3, long os0, long os1, long os2, long os3, long ob,
                                                     long d0, long d1, long d2, long d3, int threads) {
    const N48Part p = n48_part(d0 * d1 * d2 * d3, threads, false);
    for (long e = p.e0; e < p.e1;) {
        long r = e / d0; const long i0 = e - r * d0, run = min(p.e1 - e, d0 - i0), i1 = r % d1; r /= d1; const long i2 = r % d2, i3 = r / d2;
        const long valid = (i1 < o1 && i2 < o2 && i3 < o3) ? max(min(run, o0 - i0), 0l) : 0;
        PD po = o + (ob + i0 * os0 + i1 * os1 + i2 * os2 + i3 * os3); thread T *pc = ct + (e - p.e0);
        long j = 0;
        if (os0 == 1) for (; j + 4 <= valid; j += 4) n48st4(po + j, n48ld4(pc + j));
        for (; j < valid; j++) po[j * os0] = pc[j];
        e += run;
    }
}
// Metal 270: cooperative inputs and reductions (one SIMD group). Values move between lanes as 32-bit shuffles.
N48I float n48shf(float v, ushort l) { return simd_shuffle(v, l); }
N48I half n48shf(half v, ushort l) { return half(simd_shuffle(float(v), l)); }
N48I int n48shf(int v, ushort l) { return simd_shuffle(v, l); }
N48I char n48shf(char v, ushort l) { return char(simd_shuffle(int(v), l)); }
N48I uchar n48shf(uchar v, ushort l) { return uchar(simd_shuffle(uint(v), l)); }
N48I bfloat n48shf(bfloat v, ushort l) { return bfloat(simd_shuffle(float(v), l)); }
// The whole operand (total elements, linear order) in every lane: lane t holds elements [t * cap, t * cap + cap).
template <typename T> N48I void n48co_gather(thread T *ct, thread T *full, long total, int threads) {
    const N48Part p = n48_part(total, threads, false); const ushort W = (ushort)n48_sgsize();
    for (long i = 0; i < p.cap; i++) { const T v = ct[i];
        for (ushort t = 0; t < W; t++) { const T w = n48shf(v, t); const long e = (long)t * p.cap + i; if (e < total) full[e] = w; } }
}
template <typename TD, typename TS> N48I void n48co_convert(thread TD *dst, thread TS *src, long total, int threads) { const N48Part p = n48_part(total, threads, false); for (long i = 0; i < p.cap; i++) dst[i] = TD(src[i]); }
template <typename T> N48I T n48red(T a, T b, int op) { return op == 0 ? T(a + b) : op == 1 ? (a > b ? a : b) : (a < b ? a : b); }
// Metal 271: reduce_rows (dim 0: one value per row m, over the N columns) / reduce_columns (dim 1: one value per column n). The source is
// a destination M x N (linear m * N + n, divided among the 32 lanes as n48_part); the result overwrites the destination, starting
// from identity. Per output value each lane folds its own elements of that row / column, then one SIMD reduction combines the lanes
// (Metal 270 moved every element through 32 shuffles).
N48I float n48sred(float v, int op) { return op == 0 ? simd_sum(v) : op == 1 ? simd_max(v) : simd_min(v); }
N48I half n48sred(half v, int op) { return half(n48sred(float(v), op)); }
N48I bfloat n48sred(bfloat v, int op) { return bfloat(n48sred(float(v), op)); }
N48I int n48sred(int v, int op) { return op == 0 ? simd_sum(v) : op == 1 ? simd_max(v) : simd_min(v); }
template <typename T> N48I void n48co_reduce(thread T *src, thread T *dst, long M64, long N64, int dim, T identity, int op) {
    const int M = int(M64), N = int(N64), L = dim == 0 ? M : N;
    const N48Part ps = n48_part(M64 * N64, 32, false), pd = n48_part(L, 32, false);
    const int e0 = int(ps.e0), e1 = int(ps.e1), d0 = int(pd.e0), d1 = int(pd.e1), c0 = e0 % N;
    const T neutral = op == 0 ? T(0) : identity;
    const int capS = int(ps.cap), mlo = e0 / N, R = e1 > e0 ? (e1 - 1) / N - mlo + 1 : 0;
    if (dim == 0 && simd_max(R) <= 8) {
        // rows: each lane folds its elements into one partial per row it touches (at most 8), then the owner of a row takes the
        // partials of the few lanes that hold parts of it (shuffles with the same partial index in every lane)
        T part[8];
        for (int r = 0; r < 8; r++) { T v = neutral; if (r < R) { const int hi = min(e1, (mlo + r + 1) * N); for (int e = max(e0, (mlo + r) * N); e < hi; e++) v = n48red(v, src[e - e0], op); } part[r] = v; }
        const int RQ = simd_max(R);
        for (int j = 0; j < int(pd.cap); j++) {
            const int l = d0 + j; const bool own = l < d1;
            const int slo = own ? (l * N) / capS : 0, shi = own ? min((l * N + N - 1) / capS, 31) : -1;
            const int Q = simd_max(shi - slo + 1);
            T acc = neutral;
            for (int q = 0; q < Q; q++) {
                const int sl = min(slo + q, 31), smlo = (sl * capS) / N;
                for (int r = 0; r < 8; r++) { if (r >= RQ) break; const T v = n48shf(part[r], (ushort)sl); if (own && slo + q <= shi && smlo + r == l) acc = n48red(acc, v, op); }
            }
            if (own) dst[j] = n48red(identity, acc, op);
        }
        return;
    }
    for (int l = 0; l < L; l++) {
        T v = neutral;
        if (dim == 0) { const int hi = min(e1, l * N + N); for (int e = max(e0, l * N); e < hi; e++) v = n48red(v, src[e - e0], op); }
        else { for (int e = e0 + (l >= c0 ? l - c0 : l - c0 + N); e < e1; e += N) v = n48red(v, src[e - e0], op); }
        const T r = n48sred(v, op);
        if (l >= d0 && l < d1) dst[l - d0] = n48red(identity, r, op);
    }
}
// Metal 271: matmul2d whose left input is a cooperative tensor [K, M] of this SIMD group (lane t holds its elements
// [t * capA, t * capA + capA)). Each lane walks its part of the destination row by row; the K values of the row's left input come
// from the lanes that hold them, one simd_shuffle per value (the source index is the same in every lane), each used at once against
// up to 16 columns of the right input. Loop counts are made uniform with simd_max, so every lane takes part in every shuffle.
template <typename ACC, typename TA, typename TB, typename TC, typename PB, typename PC>
N48I void n48mml(thread const N48MMDesc &d, thread TA *ca, PB b, long b0, long b1, long bs0, long bs1, long bb,
                 PC c, long c0, long c1, long cs0, long cs1, long cb, int threads, int flags) {
    const bool coop = (flags & 2) != 0, add = d.mode == 1;
    const long K = (long)d.k, M = min((long)d.m, c1);
    long N = min((long)d.n, c0); const long Nv = min(N, d.tr ? b1 : b0);
    if (!coop) N = Nv;
    const long sBn = d.tr ? bs1 : bs0, sBk = d.tr ? bs0 : bs1;
    if (M <= 0 || N <= 0 || K <= 0) return;
    const N48Part p = n48_part(M * N, threads, false), pa = n48_part(K * (long)d.m, threads, false);
    if (coop) cb = -p.e0;
    const int segs = p.e1 > p.e0 ? int((p.e1 - 1) / N - p.e0 / N + 1) : 0;
    const int S = simd_max(segs);
    const long chunks = (min(p.cap, N) + 15) / 16;
    for (int s = 0; s < S; s++) {
        const long es = s == 0 ? p.e0 : (p.e0 / N + s) * N;
        const bool on = s < segs;
        const long m = es / N, n = es - m * N, run = on ? min(p.e1 - es, N - n) : 0;
        const long valid = max(min(run, Nv - n), 0l);
        const long a0 = m * K, slo = a0 / pa.cap;
        const int Q = simd_max(on ? int((a0 + K - 1) / pa.cap - slo + 1) : 0);
        PB pb = b + (bb + n * sBn); PC pc = c + (cb + n * cs0 + m * cs1);
        for (long j0 = 0; j0 < chunks * 16; j0 += 16) {
            const long vc = min(max(valid - j0, 0l), 16l);
            vec<ACC, 4> acc[4];
            for (int w = 0; w < 4; w++) acc[w] = vec<ACC, 4>(ACC(0));
            if (add) for (int j = 0; j < 16; j++) if (j < vc) acc[j / 4][j % 4] = ACC(pc[(j0 + j) * cs0]);
            PB pj = pb + j0 * sBn;
            const int capA = int(pa.cap), Ki = int(K), vci = int(vc);
            for (int q = 0; q < Q; q++) {
                const ushort src = (ushort)min(slo + q, 31l);
                const int kb = int((slo + q) * pa.cap - a0);
                for (int i = 0; i < capA; i++) {
                    const ACC av = ACC(n48shf(ca[i], src));
                    const int k = kb + i;
                    if (k < 0 || k >= Ki || vci <= 0) continue;
                    PB pk = pj + (long)k * sBk;
                    if (vci == 16 && sBn == 1) { acc[0] += av * n48l4<ACC>(pk); acc[1] += av * n48l4<ACC>(pk + 4); acc[2] += av * n48l4<ACC>(pk + 8); acc[3] += av * n48l4<ACC>(pk + 12); }
                    else for (int j = 0; j < 16; j++) if (j < vc) acc[j / 4][j % 4] += av * ACC(pk[j * sBn]);
                }
            }
            for (int j = 0; j < 16; j++) if (j < vc) pc[(j0 + j) * cs0] = TC(acc[j / 4][j % 4]);
        }
        if (coop && !add) for (long j = valid; j < run; j++) pc[j * cs0] = TC(ACC(0));
    }
}
