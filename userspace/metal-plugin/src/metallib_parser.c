/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Full .metallib (MTLB) and raw AIR LLVM bitcode container parser.
 */

#include "metallib_parser.h"
#include "rdna4_air.h"

#include <CommonCrypto/CommonDigest.h>
#include <string.h>

static inline uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

int rdna4_is_llvm_bitcode(const uint8_t *data, size_t size) {
    if (!data || size < 4) return 0;
    /* Plain LLVM bitcode: 'B', 'C', 0xC0, 0xDE */
    if (data[0] == 'B' && data[1] == 'C' && data[2] == 0xC0 && data[3] == 0xDE) {
        return 1;
    }
    /* Wrapped LLVM bitcode (0x0B17C0DE little-endian) */
    if (data[0] == 0xDE && data[1] == 0xC0 && data[2] == 0x17 && data[3] == 0x0B) {
        return 1;
    }
    return 0;
}

int rdna4_is_metallib(const uint8_t *data, size_t size) {
    if (!data || size < 0x58) return 0;
    return memcmp(data, "MTLB", 4) == 0;
}

void rdna4_sha256(const void *data, size_t size,
                  uint8_t digest_out[RDNA4_SHA256_BYTES],
                  char hex_out[RDNA4_SHA256_HEX_LEN]) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t *ptr = (const uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        CC_LONG chunk = (rem > 0x40000000u) ? 0x40000000u : (CC_LONG)rem;
        CC_SHA256_Update(&ctx, ptr, chunk);
        ptr += chunk;
        rem -= chunk;
    }
    CC_SHA256_Final(digest, &ctx);

    if (digest_out) {
        memcpy(digest_out, digest, RDNA4_SHA256_BYTES);
    }
    if (hex_out) {
        static const char kHex[] = "0123456789abcdef";
        for (size_t i = 0; i < RDNA4_SHA256_BYTES; i++) {
            hex_out[i * 2]     = kHex[(digest[i] >> 4) & 0xFu];
            hex_out[i * 2 + 1] = kHex[digest[i] & 0xFu];
        }
        hex_out[RDNA4_SHA256_BYTES * 2] = '\0';
    }
}

uint32_t rdna4_metallib_type_to_air_stage(uint8_t mtlb_type) {
    switch (mtlb_type) {
    case RDNA4_MTLB_TYPE_VERTEX:   return RDNA4_AIR_STAGE_VERTEX;
    case RDNA4_MTLB_TYPE_FRAGMENT: return RDNA4_AIR_STAGE_FRAGMENT;
    case RDNA4_MTLB_TYPE_KERNEL:   return RDNA4_AIR_STAGE_COMPUTE;
    default:                       return RDNA4_AIR_STAGE_COMPUTE;
    }
}

int rdna4_metallib_parse(const uint8_t *data, size_t size,
                         struct rdna4_metallib_header *hdr_out,
                         struct rdna4_metallib_func *funcs_out,
                         uint32_t max_funcs,
                         uint32_t *count_out) {
    if (count_out) *count_out = 0;
    if (hdr_out) memset(hdr_out, 0, sizeof(*hdr_out));
    if (!data || size < 4) return RDNA4_MTLB_ERR_ARGS;

    /* Raw AIR LLVM bitcode fast path (e.g., GLCoreIR or standalone compiled AIR) */
    if (!rdna4_is_metallib(data, size)) {
        if (!rdna4_is_llvm_bitcode(data, size)) {
            return RDNA4_MTLB_ERR_MAGIC;
        }
        if (hdr_out) {
            hdr_out->file_size      = size;
            hdr_out->bitcode_off    = 0;
            hdr_out->bitcode_size   = size;
            hdr_out->func_count     = 1;
            hdr_out->is_raw_bitcode = 1;
        }
        if (funcs_out && max_funcs > 0) {
            struct rdna4_metallib_func fn;
            memset(&fn, 0, sizeof(fn));
            strlcpy(fn.name, "main0", sizeof(fn.name));
            fn.type         = RDNA4_MTLB_TYPE_UNKNOWN;
            fn.bitcode_off  = 0;
            fn.bitcode_size = size;
            rdna4_sha256(data, size, fn.sha256, NULL);
            funcs_out[0] = fn;
        }
        if (count_out) *count_out = 1;
        return RDNA4_MTLB_OK;
    }

    /* MTLB container header (minimum 0x58 bytes) */
    if (size < 0x58) return RDNA4_MTLB_ERR_BOUNDS;

    struct rdna4_metallib_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.platform       = rd_le16(data + 0x04);
    hdr.format_major   = rd_le16(data + 0x06);
    hdr.format_minor   = rd_le16(data + 0x08);
    hdr.container_type = rd_le16(data + 0x0A);
    hdr.file_size      = rd_le64(data + 0x10);
    hdr.func_list_off  = rd_le64(data + 0x18);
    hdr.func_list_size = rd_le64(data + 0x20);
    hdr.pub_meta_off   = rd_le64(data + 0x28);
    hdr.pub_meta_size  = rd_le64(data + 0x30);
    hdr.priv_meta_off  = rd_le64(data + 0x38);
    hdr.priv_meta_size = rd_le64(data + 0x40);
    hdr.bitcode_off    = rd_le64(data + 0x48);
    hdr.bitcode_size   = rd_le64(data + 0x50);
    hdr.is_raw_bitcode = 0;

    /* Bounds-check all sections safely against integer overflow */
    if (hdr.func_list_off > size || size - hdr.func_list_off < 4) {
        return RDNA4_MTLB_ERR_BOUNDS;
    }
    if (hdr.func_list_size > size - hdr.func_list_off - 4) {
        return RDNA4_MTLB_ERR_BOUNDS;
    }
    if (hdr.bitcode_off > size || hdr.bitcode_size > size - hdr.bitcode_off) {
        return RDNA4_MTLB_ERR_BOUNDS;
    }
    if (hdr.pub_meta_off > size || hdr.pub_meta_size > size - hdr.pub_meta_off) {
        return RDNA4_MTLB_ERR_BOUNDS;
    }
    if (hdr.priv_meta_off > size || hdr.priv_meta_size > size - hdr.priv_meta_off) {
        return RDNA4_MTLB_ERR_BOUNDS;
    }

    const uint32_t fn_count = rd_le32(data + hdr.func_list_off);
    hdr.func_count = fn_count;

    const uint8_t *cursor = data + hdr.func_list_off + 4;
    const uint8_t *fl_end = cursor + hdr.func_list_size;

    uint32_t found = 0;
    for (uint32_t idx = 0; idx < fn_count; idx++) {
        if ((size_t)(fl_end - cursor) < 4) {
            return RDNA4_MTLB_ERR_TAG;
        }
        const uint32_t entry_size = rd_le32(cursor);
        if (entry_size < 8 || (size_t)(fl_end - cursor) < entry_size) {
            return RDNA4_MTLB_ERR_TAG;
        }

        const uint8_t *tag_p   = cursor + 4;
        const uint8_t *tag_end = cursor + entry_size;

        struct rdna4_metallib_func fn;
        memset(&fn, 0, sizeof(fn));

        uint64_t offt[3] = {0, 0, 0};
        int have_name = 0;
        int have_offt = 0;
        int have_mdsz = 0;

        while ((size_t)(tag_end - tag_p) >= 4) {
            if (memcmp(tag_p, "ENDT", 4) == 0) {
                break;
            }
            if ((size_t)(tag_end - tag_p) < 6) {
                return RDNA4_MTLB_ERR_TAG;
            }
            const uint16_t tag_len = rd_le16(tag_p + 4);
            const uint8_t *payload = tag_p + 6;
            if ((size_t)(tag_end - payload) < tag_len) {
                return RDNA4_MTLB_ERR_TAG;
            }

            if (memcmp(tag_p, "NAME", 4) == 0 && tag_len > 0) {
                size_t copy_len = tag_len;
                if (copy_len >= sizeof(fn.name)) copy_len = sizeof(fn.name) - 1;
                memcpy(fn.name, payload, copy_len);
                fn.name[copy_len] = '\0';
                have_name = 1;
            } else if (memcmp(tag_p, "TYPE", 4) == 0 && tag_len >= 1) {
                fn.type = payload[0];
            } else if (memcmp(tag_p, "HASH", 4) == 0 && tag_len >= RDNA4_SHA256_BYTES) {
                memcpy(fn.sha256, payload, RDNA4_SHA256_BYTES);
                fn.has_hash = 1;
            } else if (memcmp(tag_p, "VERS", 4) == 0 && tag_len >= 4) {
                fn.air_major = (uint8_t)rd_le16(payload);
                fn.air_minor = (uint8_t)rd_le16(payload + 2);
            } else if (memcmp(tag_p, "OFFT", 4) == 0 && tag_len >= 24) {
                offt[0] = rd_le64(payload);
                offt[1] = rd_le64(payload + 8);
                offt[2] = rd_le64(payload + 16);
                have_offt = 1;
            } else if (memcmp(tag_p, "MDSZ", 4) == 0 && tag_len >= 8) {
                fn.bitcode_size = rd_le64(payload);
                have_mdsz = 1;
            }

            tag_p = payload + tag_len;
        }

        if (!have_name || !have_offt || !have_mdsz) {
            return RDNA4_MTLB_ERR_INCOMPLETE;
        }
        if (offt[2] > hdr.bitcode_size || fn.bitcode_size > hdr.bitcode_size - offt[2]) {
            return RDNA4_MTLB_ERR_BOUNDS;
        }

        fn.pub_meta_off  = hdr.pub_meta_off + offt[0];
        fn.priv_meta_off = hdr.priv_meta_off + offt[1];
        fn.bitcode_off   = hdr.bitcode_off + offt[2];

        if (fn.bitcode_off > size || fn.bitcode_size > size - fn.bitcode_off || fn.bitcode_size < 4) {
            return RDNA4_MTLB_ERR_BOUNDS;
        }

        const uint8_t *bc = data + fn.bitcode_off;
        if (!rdna4_is_llvm_bitcode(bc, (size_t)fn.bitcode_size)) {
            return RDNA4_MTLB_ERR_BITCODE;
        }

        if (!fn.has_hash) {
            rdna4_sha256(bc, (size_t)fn.bitcode_size, fn.sha256, NULL);
        }

        if (funcs_out && found < max_funcs) {
            funcs_out[found] = fn;
        }
        found++;
        cursor += entry_size;
    }

    if (hdr_out) *hdr_out = hdr;
    if (count_out) *count_out = found;
    return RDNA4_MTLB_OK;
}

const struct rdna4_metallib_func *
rdna4_metallib_find(const struct rdna4_metallib_func *funcs,
                    uint32_t count, const char *name) {
    if (!funcs || !name) return NULL;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(funcs[i].name, name) == 0) {
            return &funcs[i];
        }
    }
    return NULL;
}
