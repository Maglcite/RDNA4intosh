/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Bounds-checked EDID 1.4 / CEA-861 (CTA-861) parser and CVT Reduced Blanking
 * timing generator for DCN 4.0.1.
 *
 * Timing coordinates follow the AMD DCN OTG hardware coordinate frame:
 *   h_sync_start  = 0
 *   h_sync_end    = hsync_width
 *   h_blank_end   = hsync_width + h_back_porch
 *   h_blank_start = h_total - h_front_porch  (== h_blank_end + width)
 *   v_sync_start  = 0
 *   v_sync_end    = vsync_width
 *   v_blank_end   = vsync_width + v_back_porch
 *   v_blank_start = v_total - v_front_porch  (== v_blank_end + height)
 */

#include "rdna4_device.h"

#include <string.h>

namespace {

struct cea_vic_timing {
    uint8_t  vic;
    uint32_t pixel_clock_khz;
    uint16_t hactive;
    uint16_t hfp;
    uint16_t hsync;
    uint16_t hbp;
    uint16_t vactive;
    uint16_t vfp;
    uint16_t vsync;
    uint16_t vbp;
    bool     hsync_pos;
    bool     vsync_pos;
};

/* Common progressive CEA-861 / CTA-861 VIC timings */
static const cea_vic_timing kCeaVics[] = {
    {  1,  25200,  640,   16,  96,  48,  480, 10,  2, 33, false, false }, /* 640x480@60 */
    {  2,  27000,  720,   16,  62,  60,  480,  9,  6, 30, false, false }, /* 720x480@60 */
    {  3,  27000,  720,   16,  62,  60,  480,  9,  6, 30, false, false }, /* 720x480@60 16:9 */
    {  4,  74250, 1280,  110,  40, 220,  720,  5,  5, 20, true,  true  }, /* 1280x720@60 */
    { 16, 148500, 1920,   88,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@60 */
    { 17,  27000,  720,   12,  64,  68,  576,  5,  5, 39, false, false }, /* 720x576@50 */
    { 18,  27000,  720,   12,  64,  68,  576,  5,  5, 39, false, false }, /* 720x576@50 16:9 */
    { 19,  74250, 1280,  440,  40, 220,  720,  5,  5, 20, true,  true  }, /* 1280x720@50 */
    { 31, 148500, 1920,  528,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@50 */
    { 32,  74250, 1920,  638,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@24 */
    { 33,  74250, 1920,  528,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@25 */
    { 34,  74250, 1920,   88,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@30 */
    { 63, 297000, 1920,   88,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@120 */
    { 64, 297000, 1920,  528,  44, 148, 1080,  4,  5, 36, true,  true  }, /* 1920x1080@100 */
    { 93, 297000, 3840, 1276,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@24 */
    { 94, 297000, 3840, 1056,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@25 */
    { 95, 297000, 3840,  176,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@30 */
    { 96, 594000, 3840, 1056,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@50 */
    { 97, 594000, 3840,  176,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@60 */
    {117,1188000, 3840, 1056,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@100 */
    {118,1188000, 3840,  176,  88, 296, 2160,  8, 10, 72, true,  true  }, /* 3840x2160@120 */
};

/* Established timings (VESA DMT) */
static const cea_vic_timing kEstDmt[] = {
    { 0,  25175,  640, 16,  96,  48,  480, 10, 2, 33, false, false }, /* 640x480@60 */
    { 0,  40000,  800, 40, 128,  88,  600,  1, 4, 23, true,  true  }, /* 800x600@60 */
    { 0,  65000, 1024, 24, 136, 160,  768,  3, 6, 29, false, false }, /* 1024x768@60 */
    { 0, 135000, 1280, 16, 144, 248, 1024,  1, 3, 38, true,  true  }, /* 1280x1024@75 */
};

static uint32_t compute_refresh_hz(uint32_t pclk_khz, uint32_t h_total, uint32_t v_total) {
    uint64_t total_px = (uint64_t)h_total * (uint64_t)v_total;
    if (total_px == 0)
        return 0;
    return (uint32_t)(((uint64_t)pclk_khz * 1000ULL + total_px / 2ULL) / total_px);
}

static void fill_mode_timings(struct rdna4_display_mode *m,
                              uint32_t pclk_khz,
                              uint32_t hactive, uint32_t hfp, uint32_t hsync, uint32_t hbp,
                              uint32_t vactive, uint32_t vfp, uint32_t vsync, uint32_t vbp,
                              bool hsync_pos, bool vsync_pos, bool preferred) {
    memset(m, 0, sizeof(*m));
    m->width           = hactive;
    m->height          = vactive;
    m->pixel_clock_khz = pclk_khz;
    m->h_total         = hactive + hfp + hsync + hbp;
    m->h_sync_start    = 0;
    m->h_sync_end      = hsync;
    m->h_blank_end     = hsync + hbp;
    m->h_blank_start   = m->h_total - hfp;
    m->v_total         = vactive + vfp + vsync + vbp;
    m->v_sync_start    = 0;
    m->v_sync_end      = vsync;
    m->v_blank_end     = vsync + vbp;
    m->v_blank_start   = m->v_total - vfp;
    m->h_sync_pos      = hsync_pos;
    m->v_sync_pos      = vsync_pos;
    m->preferred       = preferred;
    m->refresh_hz      = compute_refresh_hz(pclk_khz, m->h_total, m->v_total);
}

static bool edid_block_checksum_valid(const uint8_t *block) {
    uint8_t sum = 0;
    for (uint32_t i = 0; i < 128u; i++) {
        sum = (uint8_t)(sum + block[i]);
    }
    return sum == 0;
}

static bool build_cvt_rb_mode(uint32_t hactive, uint32_t vactive, uint32_t refresh_hz,
                              bool preferred, struct rdna4_display_mode *out) {
    if (hactive < 320u || hactive > 16384u ||
        vactive < 200u || vactive > 16384u ||
        refresh_hz < 24u || refresh_hz > 360u)
        return false;

    /* VESA CVT Reduced Blanking v1 parameters */
    uint32_t vsync;
    if (vactive * 4u == hactive * 3u)
        vsync = 4u;
    else if (vactive * 16u == hactive * 9u)
        vsync = 5u;
    else if (vactive * 16u == hactive * 10u)
        vsync = 6u;
    else if (vactive * 5u == hactive * 4u || vactive * 15u == hactive * 9u)
        vsync = 7u;
    else
        vsync = 10u;

    const uint32_t rb_hblank = 160u;
    const uint32_t rb_hfp    = 48u;
    const uint32_t rb_hsync  = 32u;
    const uint32_t rb_hbp    = rb_hblank - rb_hfp - rb_hsync; /* 80 */
    const uint32_t rb_vfp    = 3u;
    const uint32_t min_vbp   = 6u;
    const uint32_t min_vblank_us = 460u;

    uint64_t frame_us_1000 = 1000000000ULL / (uint64_t)refresh_hz;
    if (frame_us_1000 <= (uint64_t)min_vblank_us * 1000ULL)
        return false;

    uint64_t h_period_1000 = (frame_us_1000 - (uint64_t)min_vblank_us * 1000ULL) / (uint64_t)vactive;
    if (h_period_1000 == 0)
        return false;

    uint32_t vbi = (uint32_t)(((uint64_t)min_vblank_us * 1000ULL) / h_period_1000) + 1u;
    uint32_t min_vbi = rb_vfp + vsync + min_vbp;
    if (vbi < min_vbi)
        vbi = min_vbi;

    uint32_t vbp    = vbi - rb_vfp - vsync;
    uint32_t htotal = hactive + rb_hblank;
    uint32_t vtotal = vactive + vbi;

    /* Pixel clock in kHz, rounded to 250 kHz steps (VESA CVT-RB granularity) */
    uint64_t pclk_khz = ((uint64_t)refresh_hz * (uint64_t)htotal * (uint64_t)vtotal) / 1000ULL;
    pclk_khz = (pclk_khz / 250ULL) * 250ULL;
    if (pclk_khz == 0 || pclk_khz > 0xFFFFFFFFULL)
        return false;

    fill_mode_timings(out, (uint32_t)pclk_khz,
                      hactive, rb_hfp, rb_hsync, rb_hbp,
                      vactive, rb_vfp, vsync, vbp,
                      true, false, preferred);
    return out->refresh_hz > 0;
}

static bool parse_dtd(const uint8_t *d, bool preferred, struct rdna4_display_mode *out) {
    /* Bytes 0..1: pixel clock in 10 kHz units; 0 means monitor descriptor (not a DTD) */
    uint32_t pclk_10khz = (uint32_t)d[0] | ((uint32_t)d[1] << 8);
    if (pclk_10khz == 0)
        return false;

    /* Skip interlaced modes (bit 7 of byte 17) */
    if (d[17] & 0x80u)
        return false;

    uint32_t hactive = (uint32_t)d[2] | (((uint32_t)d[4] & 0xF0u) << 4);
    uint32_t hblank  = (uint32_t)d[3] | (((uint32_t)d[4] & 0x0Fu) << 8);
    uint32_t vactive = (uint32_t)d[5] | (((uint32_t)d[7] & 0xF0u) << 4);
    uint32_t vblank  = (uint32_t)d[6] | (((uint32_t)d[7] & 0x0Fu) << 8);

    uint32_t hfp   = (uint32_t)d[8]  | (((uint32_t)d[11] & 0xC0u) << 2);
    uint32_t hsync = (uint32_t)d[9]  | (((uint32_t)d[11] & 0x30u) << 4);
    uint32_t vfp   = ((uint32_t)d[10] >> 4) | (((uint32_t)d[11] & 0x0Cu) << 2);
    uint32_t vsync = ((uint32_t)d[10] & 0x0Fu) | (((uint32_t)d[11] & 0x03u) << 4);

    if (hactive < 320u || vactive < 200u || hsync == 0 || vsync == 0)
        return false;
    if (hblank < hfp + hsync || vblank < vfp + vsync)
        return false;

    uint32_t hbp = hblank - hfp - hsync;
    uint32_t vbp = vblank - vfp - vsync;

    /* Byte 17 bits [4:3] == 11b for digital separate sync: bit 1 = hsync pos, bit 2 = vsync pos */
    bool hsync_pos = ((d[17] >> 1) & 1u) != 0;
    bool vsync_pos = ((d[17] >> 2) & 1u) != 0;

    fill_mode_timings(out, pclk_10khz * 10u,
                      hactive, hfp, hsync, hbp,
                      vactive, vfp, vsync, vbp,
                      hsync_pos, vsync_pos, preferred);

    return (out->refresh_hz >= 20u && out->refresh_hz <= 480u);
}

static void add_mode_unique(struct rdna4_display_mode *modes, uint32_t max_modes,
                            uint32_t *count, const struct rdna4_display_mode *cand) {
    if (cand->width == 0 || cand->height == 0 || cand->pixel_clock_khz == 0 ||
        cand->h_total <= cand->width || cand->v_total <= cand->height) {
        return;
    }

    for (uint32_t i = 0; i < *count; i++) {
        if (modes[i].width == cand->width &&
            modes[i].height == cand->height &&
            modes[i].refresh_hz == cand->refresh_hz) {
            if (cand->preferred && !modes[i].preferred) {
                modes[i].preferred = true;
            }
            return;
        }
    }

    if (*count < max_modes) {
        modes[*count] = *cand;
        (*count)++;
    }
}

static void parse_cea861_block(const uint8_t *block,
                               struct rdna4_display_mode *modes,
                               uint32_t max_modes,
                               uint32_t *count) {
    /* Tag 0x02 = CEA-861 / CTA-861 extension */
    if (block[0] != 0x02u)
        return;

    uint8_t dtd_offset = block[2];
    if (dtd_offset < 4u || dtd_offset > 127u)
        return;

    /* Parse Data Block Collection (bytes 4 .. dtd_offset - 1) */
    uint32_t off = 4u;
    while (off < dtd_offset) {
        uint8_t hdr = block[off];
        uint8_t tag = (hdr >> 5) & 0x07u;
        uint8_t len = hdr & 0x1Fu;
        if (off + 1u + len > dtd_offset)
            break;

        if (tag == 2u) {
            /* Video Data Block: Short Video Descriptors (SVDs) */
            for (uint32_t i = 0; i < len; i++) {
                uint8_t svd = block[off + 1u + i];
                uint8_t vic = (svd >= 129u && svd <= 192u) ? (uint8_t)(svd & 0x7Fu) : svd;
                for (uint32_t k = 0; k < RDNA4_ARRAY_SIZE(kCeaVics); k++) {
                    if (kCeaVics[k].vic == vic) {
                        struct rdna4_display_mode m;
                        fill_mode_timings(&m, kCeaVics[k].pixel_clock_khz,
                                          kCeaVics[k].hactive, kCeaVics[k].hfp,
                                          kCeaVics[k].hsync, kCeaVics[k].hbp,
                                          kCeaVics[k].vactive, kCeaVics[k].vfp,
                                          kCeaVics[k].vsync, kCeaVics[k].vbp,
                                          kCeaVics[k].hsync_pos, kCeaVics[k].vsync_pos,
                                          false);
                        add_mode_unique(modes, max_modes, count, &m);
                        break;
                    }
                }
            }
        }
        off += 1u + len;
    }

    /* Parse CEA-861 Detailed Timing Descriptors (dtd_offset .. 126) */
    for (uint32_t pos = dtd_offset; pos + 18u <= 127u; pos += 18u) {
        struct rdna4_display_mode m;
        if (parse_dtd(block + pos, false, &m)) {
            add_mode_unique(modes, max_modes, count, &m);
        }
    }
}

static bool mode_comes_before(const struct rdna4_display_mode *a,
                              const struct rdna4_display_mode *b) {
    if (a->preferred != b->preferred)
        return a->preferred;
    uint64_t area_a = (uint64_t)a->width * (uint64_t)a->height;
    uint64_t area_b = (uint64_t)b->width * (uint64_t)b->height;
    if (area_a != area_b)
        return area_a > area_b;
    if (a->refresh_hz != b->refresh_hz)
        return a->refresh_hz > b->refresh_hz;
    return a->pixel_clock_khz > b->pixel_clock_khz;
}

static void sort_modes(struct rdna4_display_mode *modes, uint32_t count) {
    /* Insertion sort: small array (<= 32), zero stack overhead, stable */
    for (uint32_t i = 1u; i < count; i++) {
        struct rdna4_display_mode key = modes[i];
        uint32_t j = i;
        while (j > 0u && mode_comes_before(&key, &modes[j - 1u])) {
            modes[j] = modes[j - 1u];
            j--;
        }
        modes[j] = key;
    }
}

static void populate_cvt_fallback_modes(struct rdna4_display_mode *modes,
                                        uint32_t max_modes,
                                        uint32_t *count) {
    struct rdna4_display_mode m;
    if (build_cvt_rb_mode(1920u, 1080u, 60u, true, &m)) {
        add_mode_unique(modes, max_modes, count, &m);
    }
    if (build_cvt_rb_mode(2560u, 1440u, 60u, false, &m)) {
        add_mode_unique(modes, max_modes, count, &m);
    }
    sort_modes(modes, *count);
}

} /* anonymous namespace */

extern "C" int rdna4_edid_parse(const uint8_t *edid, uint32_t len,
                                struct rdna4_display_mode *modes, uint32_t max_modes,
                                uint32_t *out_count) {
    static const uint8_t kEdidHeader[8] = {
        0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u
    };

    if (!modes || max_modes == 0u)
        return RDNA4_ERR_INVAL;

    uint32_t count = 0u;
    if (out_count)
        *out_count = 0u;

    /* Absent EDID (e.g., headless eGPU or disconnected monitor): safe CVT fallback */
    if (!edid || len == 0u) {
        populate_cvt_fallback_modes(modes, max_modes, &count);
        if (out_count)
            *out_count = count;
        return RDNA4_OK;
    }

    /* Validate minimum base block size, 8-byte fixed header, and 128-byte checksum */
    if (len < 128u || memcmp(edid, kEdidHeader, sizeof(kEdidHeader)) != 0 ||
        !edid_block_checksum_valid(edid)) {
        populate_cvt_fallback_modes(modes, max_modes, &count);
        if (out_count)
            *out_count = count;
        return RDNA4_ERR_INVAL;
    }

    uint8_t edid_ver = edid[18];
    uint8_t edid_rev = edid[19];

    /* 1. Base block Detailed Timing Descriptors (4 slots at bytes 54, 72, 90, 108) */
    bool have_preferred = false;
    for (uint32_t i = 0u; i < 4u; i++) {
        const uint8_t *dtd = edid + 54u + i * 18u;
        struct rdna4_display_mode m;
        if (parse_dtd(dtd, !have_preferred, &m)) {
            if (!have_preferred)
                have_preferred = true;
            add_mode_unique(modes, max_modes, &count, &m);
        }
    }

    /* 2. CEA-861 extension blocks (128 bytes each, count in byte 126) */
    uint32_t ext_blocks = edid[126];
    for (uint32_t b = 1u; b <= ext_blocks; b++) {
        /* Bounds check preventing integer overflow */
        if (b > (len / 128u) - 1u)
            break;
        const uint8_t *ext = edid + b * 128u;
        if (edid_block_checksum_valid(ext)) {
            parse_cea861_block(ext, modes, max_modes, &count);
        }
    }

    /* 3. Standard Timings (8 x 2-byte entries at bytes 38..53) */
    for (uint32_t i = 0u; i < 8u; i++) {
        uint8_t a = edid[38u + i * 2u];
        uint8_t b = edid[39u + i * 2u];
        if ((a == 0x01u && b == 0x01u) || (a == 0x00u && b == 0x00u))
            continue;

        uint32_t hactive = ((uint32_t)a + 31u) * 8u;
        uint32_t refresh = ((uint32_t)b & 0x3Fu) + 60u;
        uint32_t vactive = 0u;
        switch ((b >> 6) & 0x03u) {
        case 0u:
            /* EDID 1.3+ defines 00b as 16:10; older EDID 1.0-1.2 used 1:1 */
            vactive = (edid_ver > 1u || (edid_ver == 1u && edid_rev >= 3u))
                          ? (hactive * 10u) / 16u
                          : hactive;
            break;
        case 1u:
            vactive = (hactive * 3u) / 4u;
            break;
        case 2u:
            vactive = (hactive * 4u) / 5u;
            break;
        case 3u:
            vactive = (hactive * 9u) / 16u;
            break;
        }

        struct rdna4_display_mode m;
        if (build_cvt_rb_mode(hactive, vactive, refresh, false, &m)) {
            add_mode_unique(modes, max_modes, &count, &m);
        }
    }

    /* 4. Established Timings (bytes 35..36) */
    uint8_t est0 = edid[35];
    uint8_t est1 = edid[36];
    if (est0 & 0x20u) {
        struct rdna4_display_mode m;
        fill_mode_timings(&m, kEstDmt[0].pixel_clock_khz,
                          kEstDmt[0].hactive, kEstDmt[0].hfp, kEstDmt[0].hsync, kEstDmt[0].hbp,
                          kEstDmt[0].vactive, kEstDmt[0].vfp, kEstDmt[0].vsync, kEstDmt[0].vbp,
                          kEstDmt[0].hsync_pos, kEstDmt[0].vsync_pos, false);
        add_mode_unique(modes, max_modes, &count, &m);
    }
    if (est0 & 0x01u) {
        struct rdna4_display_mode m;
        fill_mode_timings(&m, kEstDmt[1].pixel_clock_khz,
                          kEstDmt[1].hactive, kEstDmt[1].hfp, kEstDmt[1].hsync, kEstDmt[1].hbp,
                          kEstDmt[1].vactive, kEstDmt[1].vfp, kEstDmt[1].vsync, kEstDmt[1].vbp,
                          kEstDmt[1].hsync_pos, kEstDmt[1].vsync_pos, false);
        add_mode_unique(modes, max_modes, &count, &m);
    }
    if (est1 & 0x08u) {
        struct rdna4_display_mode m;
        fill_mode_timings(&m, kEstDmt[2].pixel_clock_khz,
                          kEstDmt[2].hactive, kEstDmt[2].hfp, kEstDmt[2].hsync, kEstDmt[2].hbp,
                          kEstDmt[2].vactive, kEstDmt[2].vfp, kEstDmt[2].vsync, kEstDmt[2].vbp,
                          kEstDmt[2].hsync_pos, kEstDmt[2].vsync_pos, false);
        add_mode_unique(modes, max_modes, &count, &m);
    }
    if (est1 & 0x01u) {
        struct rdna4_display_mode m;
        fill_mode_timings(&m, kEstDmt[3].pixel_clock_khz,
                          kEstDmt[3].hactive, kEstDmt[3].hfp, kEstDmt[3].hsync, kEstDmt[3].hbp,
                          kEstDmt[3].vactive, kEstDmt[3].vfp, kEstDmt[3].vsync, kEstDmt[3].vbp,
                          kEstDmt[3].hsync_pos, kEstDmt[3].vsync_pos, false);
        add_mode_unique(modes, max_modes, &count, &m);
    }

    /* If EDID contained no parseable progressive modes, fall back to safe CVT modes */
    if (count == 0u) {
        populate_cvt_fallback_modes(modes, max_modes, &count);
    } else {
        /* Sort first so that if no base DTD was preferred, the highest mode becomes preferred */
        sort_modes(modes, count);
        if (!have_preferred) {
            modes[0].preferred = true;
        }
    }

    if (out_count)
        *out_count = count;
    return RDNA4_OK;
}
