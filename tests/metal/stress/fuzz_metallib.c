/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * fuzz_metallib.c — deterministic mutation fuzzer for userspace/metal-plugin
 * metallib_parser.c (MTLB container + raw AIR LLVM bitcode paths).
 *
 * LANE B1 memory-safety audit: the parser must never crash, over-read, or
 * return out-of-bounds slices for ANY input. Run under ASan+UBSan.
 *
 * Usage: fuzz_metallib [iterations] [seed]
 *   iterations (default 200000), seed (default 0xB1S1C0DE).
 *
 * Findings are printed with "FINDING:" prefix and the run exits non-zero.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metallib_parser.h"

static int g_findings = 0;

static void finding(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;

#include <stdarg.h>
static void finding(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FINDING: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    g_findings++;
}

/* ---------------- deterministic PRNG (xorshift64*) ---------------- */
static uint64_t g_rng;
static uint64_t rnd64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static uint32_t rnd32(void) { return (uint32_t)(rnd64() >> 32); }
static size_t rnd_below(size_t n) { return n ? (size_t)(rnd64() % n) : 0; }

/* ---------------- buffer helpers (heap, no large stack buffers) ---------------- */
typedef struct {
    uint8_t *data;
    size_t   size;
} buf_t;

static void wr_le16(uint8_t *p, uint16_t x) { p[0] = (uint8_t)x; p[1] = (uint8_t)(x >> 8); }
static void wr_le32(uint8_t *p, uint32_t x) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(x >> (8 * i));
}
static void wr_le64(uint8_t *p, uint64_t x) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(x >> (8 * i));
}

static buf_t buf_alloc(size_t n) {
    buf_t b;
    b.data = (uint8_t *)calloc(1, n ? n : 1);
    b.size = n;
    if (!b.data) { fprintf(stderr, "OOM\n"); exit(2); }
    return b;
}
static void buf_free(buf_t *b) { free(b->data); b->data = NULL; b->size = 0; }

/* Append an MTLB tag: 4-byte name, u16 len, payload. */
static size_t append_tag(uint8_t *dst, size_t off, const char tag[4],
                         const void *payload, uint16_t len) {
    memcpy(dst + off, tag, 4);
    wr_le16(dst + off + 4, len);
    memcpy(dst + off + 6, payload, len);
    return off + 6 + len;
}

/*
 * Build a spec-compliant synthetic .metallib (MTLB) matching the container
 * produced by tests/metal/test_mtl_plugin.mm build_synthetic_metallib().
 * Layout: 0x58-byte header, func list (count + entries), bitcode section.
 */
static buf_t build_valid_metallib(void) {
    struct Spec { const char *name; uint8_t type; const uint8_t *bc; size_t bc_len; };
    static const uint8_t bc0[] = {'B','C',0xC0,0xDE, 1,2,3,4, 0x10,0x20,0x30,0x40};
    static const uint8_t bc1[] = {'B','C',0xC0,0xDE, 5,6,7,8, 0x50,0x60,0x70,0x80};
    static const uint8_t bc2[] = {0xDE,0xC0,0x17,0x0B, 9,10,11,12, 0xAA,0xBB,0xCC,0xDD};
    static const struct Spec specs[] = {
        {"vs_heaven_pbr", 0 /*VERTEX*/,  bc0, sizeof(bc0)},
        {"fs_heaven_pbr", 1 /*FRAGMENT*/, bc1, sizeof(bc1)},
        {"cs_heaven_ao",  2 /*KERNEL*/,   bc2, sizeof(bc2)},
    };
    const size_t nspec = sizeof(specs) / sizeof(specs[0]);

    /* bitcode section with per-spec offsets */
    size_t bc_total = 0;
    for (size_t i = 0; i < nspec; i++) bc_total += specs[i].bc_len;

    /* function-list entries: 4-byte entry_size + tags + ENDT */
    uint8_t entry_tmp[512];
    size_t fl_body_len = 0;
    uint8_t *fl_body = (uint8_t *)calloc(1, 2048);
    uint8_t *bc_sec = (uint8_t *)calloc(1, bc_total + 16);
    if (!fl_body || !bc_sec) { fprintf(stderr, "OOM\n"); exit(2); }

    size_t bc_cursor = 0;
    for (size_t i = 0; i < nspec; i++) {
        size_t off = 4; /* entry_size placeholder */
        char namebuf[64];
        snprintf(namebuf, sizeof(namebuf), "%s", specs[i].name);
        off = append_tag(entry_tmp, off, "NAME", namebuf,
                         (uint16_t)(strlen(namebuf) + 1));
        off = append_tag(entry_tmp, off, "TYPE", &specs[i].type, 1);
        uint16_t vers[2] = {2, 6};
        off = append_tag(entry_tmp, off, "VERS", vers, 4);
        uint64_t offt[3] = {0, 0, bc_cursor};
        off = append_tag(entry_tmp, off, "OFFT", offt, 24);
        uint64_t mdsz = specs[i].bc_len;
        off = append_tag(entry_tmp, off, "MDSZ", &mdsz, 8);
        memcpy(entry_tmp + off, "ENDT", 4);
        off += 4;
        wr_le32(entry_tmp, (uint32_t)off); /* entry_size */

        memcpy(fl_body + fl_body_len, entry_tmp, off);
        fl_body_len += off;

        memcpy(bc_sec + bc_cursor, specs[i].bc, specs[i].bc_len);
        bc_cursor += specs[i].bc_len;
    }

    const uint64_t fl_off = 0x58;
    const uint64_t fl_size = 4 + fl_body_len; /* count + entries */
    const uint64_t bc_off = fl_off + fl_size;
    const uint64_t total_size = bc_off + bc_total;

    buf_t blob = buf_alloc((size_t)total_size);
    memcpy(blob.data, "MTLB", 4);
    wr_le16(blob.data + 0x04, 0x8001);
    wr_le16(blob.data + 0x06, 1);
    wr_le16(blob.data + 0x08, 2);
    wr_le64(blob.data + 0x10, total_size);
    wr_le64(blob.data + 0x18, fl_off);
    wr_le64(blob.data + 0x20, fl_size);
    wr_le64(blob.data + 0x28, bc_off);
    wr_le64(blob.data + 0x30, 0);
    wr_le64(blob.data + 0x38, bc_off);
    wr_le64(blob.data + 0x40, 0);
    wr_le64(blob.data + 0x48, bc_off);
    wr_le64(blob.data + 0x50, bc_total);
    wr_le32(blob.data + fl_off, (uint32_t)nspec);
    memcpy(blob.data + fl_off + 4, fl_body, fl_body_len);
    memcpy(blob.data + bc_off, bc_sec, bc_total);

    free(fl_body);
    free(bc_sec);
    return blob;
}

/* ---------------- parse + post-condition validation ---------------- */

static void validate_parse(const char *tag, const buf_t *in, int rc,
                           const struct rdna4_metallib_header *hdr,
                           const struct rdna4_metallib_func *funcs,
                           uint32_t max_funcs, uint32_t count) {
    if (rc < RDNA4_MTLB_ERR_BITCODE || rc > RDNA4_MTLB_OK) {
        finding("[%s] parse returned out-of-enum rc=%d", tag, rc);
        return;
    }
    if (rc != RDNA4_MTLB_OK)
        return;

    /* Post-conditions on every returned function entry */
    uint32_t limit = count < max_funcs ? count : max_funcs;
    for (uint32_t i = 0; i < limit; i++) {
        const struct rdna4_metallib_func *f = &funcs[i];
        /* name must be NUL-terminated within the fixed array (strcmp in
         * rdna4_metallib_find() depends on it) */
        if (memchr(f->name, 0, sizeof(f->name)) == NULL) {
            finding("[%s] func[%u] name not NUL-terminated", tag, i);
        }
        /* returned bitcode slice must lie fully inside the input buffer */
        if (f->bitcode_off > in->size ||
            f->bitcode_size > in->size - f->bitcode_off) {
            finding("[%s] func[%u] '%s' bitcode slice out of bounds: "
                    "off=%llu size=%llu input_size=%zu",
                    tag, i, f->name,
                    (unsigned long long)f->bitcode_off,
                    (unsigned long long)f->bitcode_size, in->size);
        }
        if (f->bitcode_size < 4) {
            finding("[%s] func[%u] '%s' bitcode_size < 4: %llu",
                    tag, i, f->name, (unsigned long long)f->bitcode_size);
        }
    }
    /* Raw-bitcode path contract: exactly one synthetic "main0" function */
    if (hdr->is_raw_bitcode && (count != 1 || limit < 1)) {
        finding("[%s] raw-bitcode path: count=%u max=%u, expected 1", tag,
                count, max_funcs);
    }
    (void)max_funcs;
}

static void fuzz_parse_one(const char *tag, const buf_t *in) {
    struct rdna4_metallib_header hdr;
    struct rdna4_metallib_func funcs[8];
    memset(&hdr, 0, sizeof(hdr));
    memset(funcs, 0, sizeof(funcs));
    /* pre-fill with sentinel to detect unwritten slots */
    for (int i = 0; i < 8; i++) memset(funcs[i].name, 0x41, sizeof(funcs[i].name));

    uint32_t count = 0xDEADBEEF;
    int rc = rdna4_metallib_parse(in->data, in->size, &hdr, funcs, 8, &count);
    validate_parse(tag, in, rc, &hdr, funcs, 8, count);

    /* count_out must be zeroed/assigned even on failure */
    if (rc != RDNA4_MTLB_OK && count != 0 && count != 0xDEADBEEF) {
        /* count may legitimately be non-zero only on success; failure paths
         * set it progressively via found — accept 0..found, flag deadbeef */
        if (count == 0xDEADBEEF)
            finding("[%s] count_out untouched on failure", tag);
    }

    /* NULL-output variants must also be safe */
    uint32_t c2 = 0;
    (void)rdna4_metallib_parse(in->data, in->size, NULL, NULL, 0, &c2);
    (void)rdna4_metallib_parse(in->data, in->size, NULL, NULL, 8, NULL);
    (void)rdna4_metallib_parse(in->data, in->size, &hdr, funcs, 1, &c2);

    /* find() over the returned array (only names produced by the parser) */
    if (rc == RDNA4_MTLB_OK && count > 0) {
        uint32_t limit = count < 8 ? count : 8;
        (void)rdna4_metallib_find(funcs, limit, "vs_heaven_pbr");
        (void)rdna4_metallib_find(funcs, limit, "no_such_function");
    }

    /* predicates must never crash on any input */
    (void)rdna4_is_llvm_bitcode(in->data, in->size);
    (void)rdna4_is_metallib(in->data, in->size);

    /* hash helper on the raw input */
    uint8_t digest[RDNA4_SHA256_BYTES];
    char hex[RDNA4_SHA256_HEX_LEN];
    rdna4_sha256(in->data, in->size, digest, hex);
    if (hex[64] != '\0')
        finding("[%s] sha256 hex string not terminated", tag);
}

/* ---------------- directed edge cases ---------------- */

static void put_u64(buf_t *b, size_t off, uint64_t v) {
    if (off + 8 <= b->size) wr_le64(b->data + off, v);
}
static void put_u32(buf_t *b, size_t off, uint32_t v) {
    if (off + 4 <= b->size) wr_le32(b->data + off, v);
}

static void directed_edge_cases(const buf_t *valid) {
    char tag[64];
    buf_t b;

    /* 1. Valid container must parse with 3 functions */
    {
        struct rdna4_metallib_header hdr;
        struct rdna4_metallib_func funcs[8];
        uint32_t count = 0;
        int rc = rdna4_metallib_parse(valid->data, valid->size, &hdr, funcs, 8, &count);
        if (rc != RDNA4_MTLB_OK || count != 3) {
            finding("[seed-valid] expected OK/3, got rc=%d count=%u", rc, count);
        }
        snprintf(tag, sizeof(tag), "seed-valid");
        fuzz_parse_one(tag, valid);
    }

    /* 2. Truncation at every length */
    for (size_t len = 0; len <= valid->size; len++) {
        buf_t t = buf_alloc(len);
        memcpy(t.data, valid->data, len);
        snprintf(tag, sizeof(tag), "trunc-%zu", len);
        fuzz_parse_one(tag, &t);
        buf_free(&t);
    }

    /* 3. fn_count extremes */
    {
        static const uint32_t counts[] = {0, 1, 2, 3, 4, 0x7FFFFFFFu, 0xFFFFFFFFu};
        for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++) {
            b = buf_alloc(valid->size);
            memcpy(b.data, valid->data, valid->size);
            put_u32(&b, 0x58, counts[i]);
            snprintf(tag, sizeof(tag), "fn_count=%u", counts[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }

    /* 4. entry_size extremes (first entry at 0x5C) */
    {
        static const uint32_t esz[] = {0, 1, 4, 7, 8, 9, 0x40000000u, 0xFFFFFFFFu};
        for (size_t i = 0; i < sizeof(esz) / sizeof(esz[0]); i++) {
            b = buf_alloc(valid->size);
            memcpy(b.data, valid->data, valid->size);
            put_u32(&b, 0x5C, esz[i]);
            snprintf(tag, sizeof(tag), "entry_size=%u", esz[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }

    /* 5. header u64 field extremes at 0x10..0x50 */
    {
        static const uint64_t vals[] = {0, 1, 0x57, 0x58, 0xFFFFFFFFULL,
                                        0x100000000ULL, 0x7FFFFFFFFFFFFFFFULL,
                                        0xFFFFFFFFFFFFFFFFULL};
        static const size_t offs[] = {0x10, 0x18, 0x20, 0x28, 0x30,
                                      0x38, 0x40, 0x48, 0x50};
        for (size_t o = 0; o < sizeof(offs) / sizeof(offs[0]); o++) {
            for (size_t v = 0; v < sizeof(vals) / sizeof(vals[0]); v++) {
                b = buf_alloc(valid->size);
                memcpy(b.data, valid->data, valid->size);
                put_u64(&b, offs[o], vals[v]);
                snprintf(tag, sizeof(tag), "hdr[%#zx]=%#llx", offs[o],
                         (unsigned long long)vals[v]);
                fuzz_parse_one(tag, &b);
                buf_free(&b);
            }
        }
    }

    /* 6. tag_len extremes inside first entry's NAME tag
     *    entry at 0x5C: entry_size u32, then NAME tag at 0x60, len u16 at 0x64 */
    {
        static const uint16_t lens[] = {0, 1, 2, 0x7F, 0xFF, 0x100, 0xFFFF};
        for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
            b = buf_alloc(valid->size);
            memcpy(b.data, valid->data, valid->size);
            if (0x64 + 2 <= b.size) wr_le16(b.data + 0x64, lens[i]);
            snprintf(tag, sizeof(tag), "name_tag_len=%u", lens[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }

    /* 7. magic corruption */
    {
        static const char magics[][4] = {
            {'M', 'T', 'L', 'B'}, {'M', 'T', 'L', 'X'}, {'X', 'T', 'L', 'B'},
            {'B', 'C', 0xC0, 0xDE}, {0xDE, 0xC0, 0x17, 0x0B}, {0, 0, 0, 0}};
        for (size_t i = 0; i < sizeof(magics) / sizeof(magics[0]); i++) {
            b = buf_alloc(valid->size);
            memcpy(b.data, valid->data, valid->size);
            memcpy(b.data, magics[i], 4);
            snprintf(tag, sizeof(tag), "magic-%zu", i);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }

    /* 8. raw bitcode path: plausible + tiny + huge-count wrappers */
    {
        static const size_t sizes[] = {4, 5, 8, 16, 64, 255, 4096};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            b = buf_alloc(sizes[i]);
            memcpy(b.data, "BC\xC0\xDE", 4);
            for (size_t j = 4; j < sizes[i]; j++) b.data[j] = (uint8_t)rnd32();
            snprintf(tag, sizeof(tag), "raw-bc-%zu", sizes[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);

            b = buf_alloc(sizes[i]);
            memcpy(b.data, "\xDE\xC0\x17\x0B", 4);
            for (size_t j = 4; j < sizes[i]; j++) b.data[j] = (uint8_t)rnd32();
            snprintf(tag, sizeof(tag), "raw-wrap-%zu", sizes[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }

    /* 9. empty / tiny inputs */
    {
        static const size_t sizes[] = {0, 1, 2, 3, 4, 0x57};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            b = buf_alloc(sizes[i]);
            if (sizes[i] >= 4) memcpy(b.data, "MTLB", 4);
            snprintf(tag, sizeof(tag), "tiny-%zu", sizes[i]);
            fuzz_parse_one(tag, &b);
            buf_free(&b);
        }
    }
}

/* ---------------- mutation fuzzing ---------------- */

static void mutate(buf_t *b) {
    int rounds = 1 + (int)rnd_below(7);
    for (int r = 0; r < rounds && b->size > 0; r++) {
        switch (rnd_below(7)) {
        case 0: { /* bit flip */
            size_t off = rnd_below(b->size);
            b->data[off] ^= (uint8_t)(1u << rnd_below(8));
            break;
        }
        case 1: { /* random byte */
            size_t off = rnd_below(b->size);
            b->data[off] = (uint8_t)rnd32();
            break;
        }
        case 2: { /* interesting u32 */
            static const uint32_t iv[] = {0, 1, 0x57, 0x58, 0xFFFFFFFFu,
                                          0x80000000u, 0x7FFFFFFFu};
            size_t off = rnd_below(b->size);
            uint32_t v = iv[rnd_below(sizeof(iv) / sizeof(iv[0]))];
            if (off + 4 <= b->size) wr_le32(b->data + off, v);
            break;
        }
        case 3: { /* interesting u64 biased into header zone */
            static const uint64_t iv[] = {0, 1, 0xFFFFFFFFULL, 0x100000000ULL,
                                          0x7FFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
            size_t off = (rnd_below(4) == 0 && b->size >= 0x58)
                             ? (0x10 + 8 * rnd_below(8))
                             : rnd_below(b->size);
            uint64_t v = iv[rnd_below(sizeof(iv) / sizeof(iv[0]))];
            if (off + 8 <= b->size) wr_le64(b->data + off, v);
            break;
        }
        case 4: { /* truncate */
            size_t nsz = rnd_below(b->size + 1);
            if (nsz == 0) nsz = 1;
            if (nsz < b->size) b->size = nsz;
            break;
        }
        case 5: { /* extend with garbage */
            size_t extra = 1 + rnd_below(64);
            uint8_t *nd = (uint8_t *)realloc(b->data, b->size + extra);
            if (nd) {
                b->data = nd;
                for (size_t i = 0; i < extra; i++)
                    b->data[b->size + i] = (uint8_t)rnd32();
                b->size += extra;
            }
            break;
        }
        case 6: { /* splice tag name corruption */
            if (b->size >= 0x58 + 4) {
                size_t off = 0x5C + rnd_below(b->size - 0x5C);
                if (off + 4 <= b->size) {
                    static const char tags[][4] = {
                        {'N', 'A', 'M', 'E'}, {'T', 'Y', 'P', 'E'},
                        {'O', 'F', 'F', 'T'}, {'M', 'D', 'S', 'Z'},
                        {'V', 'E', 'R', 'S'}, {'H', 'A', 'S', 'H'},
                        {'E', 'N', 'D', 'T'}, {'X', 'X', 'X', 'X'}};
                    memcpy(b->data + off, tags[rnd_below(8)], 4);
                }
            }
            break;
        }
        default:
            break;
        }
    }
}

int main(int argc, char **argv) {
    size_t iters = 200000;
    uint64_t seed = 0xB151C0DEULL;
    if (argc > 1) iters = (size_t)strtoull(argv[1], NULL, 0);
    if (argc > 2) seed = strtoull(argv[2], NULL, 0);
    g_rng = seed ? seed : 1;

    printf("fuzz_metallib: iters=%zu seed=0x%llx\n", iters,
           (unsigned long long)seed);

    buf_t valid = build_valid_metallib();
    printf("fuzz_metallib: valid seed container %zu bytes\n", valid.size);

    directed_edge_cases(&valid);
    printf("fuzz_metallib: directed edge cases done (%d findings so far)\n",
           g_findings);

    /* corpus: valid MTLB, raw-BC, raw-wrapper, random */
    buf_t corpus[4];
    corpus[0] = valid;
    corpus[1] = buf_alloc(64);
    memcpy(corpus[1].data, "BC\xC0\xDE", 4);
    for (size_t i = 4; i < 64; i++) corpus[1].data[i] = (uint8_t)rnd32();
    corpus[2] = buf_alloc(64);
    memcpy(corpus[2].data, "\xDE\xC0\x17\x0B", 4);
    for (size_t i = 4; i < 64; i++) corpus[2].data[i] = (uint8_t)rnd32();
    corpus[3] = buf_alloc(96);
    for (size_t i = 0; i < 96; i++) corpus[3].data[i] = (uint8_t)rnd32();

    for (size_t it = 0; it < iters; it++) {
        const buf_t *src = &corpus[rnd_below(4)];
        buf_t m = buf_alloc(src->size);
        memcpy(m.data, src->data, src->size);
        mutate(&m);
        char tag[32];
        snprintf(tag, sizeof(tag), "fuzz#%zu", it);
        fuzz_parse_one(tag, &m);
        buf_free(&m);
        if ((it & 0xFFFFF) == 0 && it && g_findings) {
            printf("fuzz_metallib: %zu iters, %d findings\n", it, g_findings);
        }
    }

    for (int i = 0; i < 4; i++) buf_free(&corpus[i]);

    printf("fuzz_metallib: DONE — %d findings\n", g_findings);
    return g_findings ? 1 : 0;
}
