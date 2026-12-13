/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * DCN 4.0.1 Display Engine Validator for Virtual Navi 44 (RX 9060 XT 16GB).
 * Emulates DMCUB ready/inbox, HPD sense, DP AUX 0x50 128-byte EDID v1.4
 * (2560x1440@144Hz + 1920x1080@144Hz), OTG/HUBP modeset, atomic scanout
 * surface flips, and VBLANK IH 7.0.0 IRQ delivery.
 */

#include "sim_navi44.h"

#include "hw/dcn_4_0_1_regs.h"
#include "hw/ih_7_0_0_regs.h"

#include <algorithm>
#include <cstring>

namespace rdna4 {

namespace {

void write_dtd(uint8_t *dst,
               uint16_t pclk_10khz,
               uint16_t h_active,
               uint16_t h_blank,
               uint16_t h_sync_off,
               uint16_t h_sync_w,
               uint16_t v_active,
               uint16_t v_blank,
               uint16_t v_sync_off,
               uint16_t v_sync_w) {
    dst[0]  = static_cast<uint8_t>(pclk_10khz & 0xFFu);
    dst[1]  = static_cast<uint8_t>((pclk_10khz >> 8) & 0xFFu);
    dst[2]  = static_cast<uint8_t>(h_active & 0xFFu);
    dst[3]  = static_cast<uint8_t>(h_blank & 0xFFu);
    dst[4]  = static_cast<uint8_t>((((h_active >> 8) & 0xFu) << 4) | ((h_blank >> 8) & 0xFu));
    dst[5]  = static_cast<uint8_t>(v_active & 0xFFu);
    dst[6]  = static_cast<uint8_t>(v_blank & 0xFFu);
    dst[7]  = static_cast<uint8_t>((((v_active >> 8) & 0xFu) << 4) | ((v_blank >> 8) & 0xFu));
    dst[8]  = static_cast<uint8_t>(h_sync_off & 0xFFu);
    dst[9]  = static_cast<uint8_t>(h_sync_w & 0xFFu);
    dst[10] = static_cast<uint8_t>(((v_sync_off & 0xFu) << 4) | (v_sync_w & 0xFu));
    dst[11] = static_cast<uint8_t>((((h_sync_off >> 8) & 0x3u) << 6) |
                                   (((h_sync_w >> 8) & 0x3u) << 4) |
                                   (((v_sync_off >> 4) & 0x3u) << 2) |
                                   ((v_sync_w >> 4) & 0x3u));
    /* Physical size 597mm x 336mm (27" 16:9) */
    dst[12] = 0x55u;
    dst[13] = 0x50u;
    dst[14] = 0x21u;
    dst[15] = 0x00u;
    dst[16] = 0x00u;
    /* Non-interlaced, Digital separate sync, +HSync, +VSync */
    dst[17] = 0x1Eu;
}

void execute_dp_aux0(SimNavi44 &sim, uint32_t sw_ctrl) {
    auto &dcn   = sim.dcn();
    auto &stats = sim.stats_mut();

    const uint32_t wr_bytes =
        RDNA4_REG_GET_FIELD(sw_ctrl, DP_AUX0_AUX_SW_CONTROL, AUX_SW_WR_BYTES);
    stats.dcn_aux_transactions++;

    if (!dcn.display_connected) {
        dcn.aux_rx_len = 0u;
        dcn.aux_sw_status = DP_AUX0_AUX_SW_STATUS__AUX_SW_DONE_MASK |
                            DP_AUX0_AUX_SW_STATUS__AUX_SW_RX_TIMEOUT_MASK;
        return;
    }

    const uint8_t b0   = dcn.aux_tx_buf[0];
    const uint8_t b1   = dcn.aux_tx_buf[1];
    const uint8_t b2   = dcn.aux_tx_buf[2];
    const uint8_t cmd  = (b0 >> 4) & 0xFu;
    const uint32_t addr = (static_cast<uint32_t>(b0 & 0xFu) << 16) |
                          (static_cast<uint32_t>(b1) << 8) | b2;

    std::memset(dcn.aux_rx_buf, 0, sizeof(dcn.aux_rx_buf));
    dcn.aux_rx_idx = 0u;

    const bool is_native = (cmd & 0x8u) != 0u;
    const bool is_read   = (cmd & 0x1u) != 0u;

    if (!is_native) {
        /* I2C-over-AUX transaction (EDID DDC at I2C address 0x50) */
        const uint8_t i2c_addr = static_cast<uint8_t>(addr & 0x7Fu);
        if (i2c_addr == 0x50u) {
            if (!is_read) {
                /* Write EDID byte offset pointer (if payload present) */
                if (wr_bytes >= 5u) {
                    dcn.edid_offset = static_cast<uint8_t>(dcn.aux_tx_buf[4] & 0x7Fu);
                }
                dcn.aux_rx_buf[0] = 0x00u; /* I2C_ACK | AUX_ACK */
                dcn.aux_rx_len    = 1u;
            } else {
                /* Read len bytes from EDID starting at edid_offset */
                uint32_t req_len = (wr_bytes >= 4u) ? (static_cast<uint32_t>(dcn.aux_tx_buf[3]) + 1u) : 0u;
                req_len = std::min<uint32_t>(req_len, 16u);
                dcn.aux_rx_buf[0] = 0x00u; /* AUX_ACK */
                for (uint32_t i = 0u; i < req_len; ++i) {
                    const uint32_t pos = (static_cast<uint32_t>(dcn.edid_offset) + i) & 0x7Fu;
                    dcn.aux_rx_buf[1u + i] = dcn.edid[pos];
                }
                dcn.edid_offset = static_cast<uint8_t>((dcn.edid_offset + req_len) & 0x7Fu);
                dcn.aux_rx_len  = 1u + req_len;
            }
        } else {
            /* Address-only or other I2C device: NACK cleanly */
            dcn.aux_rx_buf[0] = 0x40u; /* I2C_NACK */
            dcn.aux_rx_len    = 1u;
        }
    } else {
        /* Native DPCD register access */
        if (is_read) {
            uint32_t req_len = (wr_bytes >= 4u) ? (static_cast<uint32_t>(dcn.aux_tx_buf[3]) + 1u) : 1u;
            req_len = std::min<uint32_t>(req_len, 16u);
            dcn.aux_rx_buf[0] = 0x00u; /* AUX_ACK */
            /* Minimal DP 1.4 Receiver Caps at 0x00000..0x0000F */
            static const uint8_t kDpcdCaps[16] = {
                0x14u, /* DPCD rev 1.4 */
                0x1Eu, /* MAX_LINK_RATE = HBR3 (8.1 Gbps) */
                0x84u, /* MAX_LANE_COUNT = 4 + TPS3 */
                0x01u, /* MAX_DOWNSPREAD */
                0x01u, /* NORP */
                0x00u, 0x01u, 0x00u,
                0x02u, 0x00u, 0x00u, 0x00u,
                0x00u, 0x00u, 0x00u, 0x00u
            };
            for (uint32_t i = 0u; i < req_len; ++i) {
                const uint32_t dpcd_addr = addr + i;
                dcn.aux_rx_buf[1u + i] = (dpcd_addr < sizeof(kDpcdCaps)) ? kDpcdCaps[dpcd_addr] : 0u;
            }
            dcn.aux_rx_len = 1u + req_len;
        } else {
            dcn.aux_rx_buf[0] = 0x00u; /* AUX_ACK */
            dcn.aux_rx_len    = 1u;
        }
    }

    uint32_t st = DP_AUX0_AUX_SW_STATUS__AUX_SW_DONE_MASK;
    st = RDNA4_REG_SET_FIELD(st, DP_AUX0_AUX_SW_STATUS, AUX_SW_REPLY_BYTE_COUNT, dcn.aux_rx_len);
    dcn.aux_sw_status = st;
    dcn.aux_tx_idx    = 0u;
}

void commit_dcn_flip(SimNavi44 &sim) {
    auto &dcn   = sim.dcn();
    auto &stats = sim.stats_mut();

    dcn.hubp_inuse_lo = dcn.hubp_addr_lo;
    dcn.hubp_inuse_hi = dcn.hubp_addr_hi;
    dcn.flip_pending  = false;
    dcn.hubp_flip_ctrl &= ~HUBPREQ0_DCSURF_FLIP_CONTROL__SURFACE_FLIP_PENDING_MASK;

    const uint64_t scanout_addr =
        (static_cast<uint64_t>(dcn.hubp_inuse_hi) << 32) | dcn.hubp_inuse_lo;
    stats.dcn_active_scanout_addr = scanout_addr;
    stats.dcn_flips++;

    /* Fire simulated VBLANK IRQ on flip completion (increments otg_frame_count once) */
    sim.trigger_vblank(0u);
}

} /* namespace */

void SimNavi44::dcn_init_edid() {
    auto &edid = dcn_.edid;
    std::memset(edid, 0, sizeof(edid));

    /* Fixed VESA EDID 1.4 header */
    static const uint8_t kHeader[8] = { 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u };
    std::memcpy(edid, kHeader, sizeof(kHeader));

    /* Manufacturer ID: "RDI" (R=18, D=4, I=9 -> big-endian packed 15-bit) */
    const uint16_t mfg = static_cast<uint16_t>(((18u & 0x1Fu) << 10) | ((4u & 0x1Fu) << 5) | (9u & 0x1Fu));
    edid[8]  = static_cast<uint8_t>((mfg >> 8) & 0xFFu);
    edid[9]  = static_cast<uint8_t>(mfg & 0xFFu);
    /* Product code 0x9060 (LE) */
    edid[10] = 0x60u;
    edid[11] = 0x90u;
    /* Serial number */
    edid[12] = 0x01u;
    /* Week 12, Year 2026 (2026 - 1990 = 36) */
    edid[16] = 12u;
    edid[17] = 36u;
    /* EDID version 1.4 */
    edid[18] = 1u;
    edid[19] = 4u;
    /* Digital input, 10-bit per primary color, DisplayPort */
    edid[20] = 0xB5u;
    /* Screen size: 60cm x 34cm */
    edid[21] = 60u;
    edid[22] = 34u;
    /* Gamma 2.2 (120) */
    edid[23] = 120u;
    /* Feature support: sRGB + Preferred Timing Mode in DTD #1 */
    edid[24] = 0x06u;

    /* Descriptor #1 (bytes 54..71): Preferred 2560x1440 @ 144Hz (583.60 MHz) */
    write_dtd(&edid[54], 58360u, 2560u, 160u, 48u, 32u, 1440u, 50u, 3u, 5u);

    /* Descriptor #2 (bytes 72..89): 1920x1080 @ 144Hz (342.65 MHz) */
    write_dtd(&edid[72], 34265u, 1920u, 160u, 48u, 32u, 1080u, 64u, 3u, 5u);

    /* Descriptor #3 (bytes 90..107): Monitor Name ("RDNA4 27QHD\n ") */
    edid[90] = 0x00u; edid[91] = 0x00u; edid[92] = 0x00u; edid[93] = 0xFCu; edid[94] = 0x00u;
    static const char kName[13] = { 'R','D','N','A','4',' ','2','7','Q','H','D','\n',' ' };
    std::memcpy(&edid[95], kName, sizeof(kName));

    /* Descriptor #4 (bytes 108..125): Display Range Limits (48..144 Hz, 30..250 kHz, 600 MHz) */
    edid[108] = 0x00u; edid[109] = 0x00u; edid[110] = 0x00u; edid[111] = 0xFDu; edid[112] = 0x00u;
    edid[113] = 48u;  /* Min V rate Hz */
    edid[114] = 144u; /* Max V rate Hz */
    edid[115] = 30u;  /* Min H rate kHz */
    edid[116] = 250u; /* Max H rate kHz */
    edid[117] = 60u;  /* Max pixel clock (600 MHz / 10) */
    edid[118] = 0x00u;
    edid[119] = 0x0Au;
    std::memset(&edid[120], 0x20u, 6u);

    /* Extension block count = 0 */
    edid[126] = 0u;

    /* Byte 127: Exact EDID checksum so sum(edid[0..127]) == 0 mod 256 */
    uint8_t sum = 0u;
    for (size_t i = 0u; i < 127u; ++i) {
        sum = static_cast<uint8_t>(sum + edid[i]);
    }
    edid[127] = static_cast<uint8_t>((256u - sum) & 0xFFu);

    dcn_.display_connected = cfg_.display_connected;
}

void SimNavi44::trigger_vblank(uint32_t pipe) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    dcn_.otg_frame_count++;
    stats_.dcn_vblanks++;

    const uint8_t src_id =
        (pipe == 0u) ? DCN_1_0__SRCID__OTG1_VERTICAL_INTERRUPT0_CONTROL :
        (pipe == 1u) ? DCN_1_0__SRCID__OTG2_VERTICAL_INTERRUPT0_CONTROL :
        (pipe == 2u) ? DCN_1_0__SRCID__OTG3_VERTICAL_INTERRUPT0_CONTROL :
                       DCN_1_0__SRCID__OTG4_VERTICAL_INTERRUPT0_CONTROL;

    inject_ih_iv(SOC21_IH_CLIENTID_DCN,
                 src_id,
                 static_cast<uint8_t>(pipe & 0xFFu),
                 0u, 0u,
                 dcn_.otg_frame_count, 0u, 0u, 0u);
}

bool SimNavi44::dcn_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out) {
    if (seg != 2u) {
        return false;
    }

    switch (reg_off) {
        /* DMCUB */
        case regDMCUB_CNTL:        *out = dcn_.dmub_cntl; return true;
        case regDMCUB_CNTL2:       *out = dcn_.dmub_cntl2; return true;
        case regDMCUB_SCRATCH0:    *out = dcn_.dmub_scratch0; return true;
        case regDMCUB_SCRATCH15:   *out = dcn_.dmub_scratch15; return true;
        case regDMCUB_INBOX1_WPTR: *out = dcn_.dmub_inbox1_wptr; return true;
        case regDMCUB_INBOX1_RPTR: *out = dcn_.dmub_inbox1_rptr; return true;

        /* HPD 0..3 */
        case regHPD0_DC_HPD_INT_STATUS:
            *out = dcn_.display_connected
                       ? (HPD0_DC_HPD_INT_STATUS__DC_HPD_SENSE_MASK |
                          HPD0_DC_HPD_INT_STATUS__DC_HPD_SENSE_DELAYED_MASK)
                       : 0u;
            return true;
        case regHPD1_DC_HPD_INT_STATUS:
        case regHPD2_DC_HPD_INT_STATUS:
        case regHPD3_DC_HPD_INT_STATUS:
            *out = 0u;
            return true;

        /* DP AUX0 */
        case regDP_AUX0_AUX_CONTROL:
            *out = dcn_.aux_control | DP_AUX0_AUX_CONTROL__AUX_RESET_DONE_MASK;
            return true;
        case regDP_AUX0_AUX_ARB_CONTROL:
            *out = dcn_.aux_arb_control | DP_AUX0_AUX_ARB_CONTROL__AUX_NO_QUEUED_SW_GO_MASK;
            return true;
        case regDP_AUX0_AUX_SW_STATUS:
            *out = dcn_.aux_sw_status;
            return true;
        case regDP_AUX0_AUX_SW_DATA: {
            uint8_t byte_val = 0u;
            if (dcn_.aux_rx_idx < dcn_.aux_rx_len && dcn_.aux_rx_idx < sizeof(dcn_.aux_rx_buf)) {
                byte_val = dcn_.aux_rx_buf[dcn_.aux_rx_idx++];
            }
            uint32_t r = DP_AUX0_AUX_SW_DATA__AUX_SW_DATA_RW_MASK;
            r = RDNA4_REG_SET_FIELD(r, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA, byte_val);
            *out = r;
            return true;
        }

        /* OTG0 */
        case regOTG0_OTG_CONTROL:
            *out = dcn_.otg_control;
            return true;
        case regOTG0_OTG_H_TOTAL:
            *out = dcn_.otg_h_total;
            return true;
        case regOTG0_OTG_V_TOTAL:
            *out = dcn_.otg_v_total;
            return true;
        case regOTG0_OTG_MASTER_UPDATE_LOCK:
            *out = dcn_.otg_update_lock;
            return true;
        case regOTG0_OTG_STATUS:
            *out = ((dcn_.otg_control & OTG0_OTG_CONTROL__OTG_MASTER_EN_MASK) != 0u)
                       ? OTG0_OTG_STATUS__OTG_V_ACTIVE_DISP_MASK
                       : OTG0_OTG_STATUS__OTG_V_BLANK_MASK;
            return true;
        case regOTG0_OTG_STATUS_FRAME_COUNT:
            *out = dcn_.otg_frame_count;
            return true;
        case regOTG0_OTG_VERTICAL_INTERRUPT0_CONTROL:
            *out = dcn_.otg_vint0_ctrl;
            return true;

        /* HUBP0 / HUBPREQ0 */
        case regHUBP0_DCSURF_SURFACE_CONFIG:
            *out = dcn_.hubp_surf_cfg;
            return true;
        case regHUBP0_DCSURF_PRI_VIEWPORT_DIMENSION:
            *out = dcn_.hubp_viewport_dim;
            return true;
        case regHUBPREQ0_DCSURF_SURFACE_PITCH:
            *out = dcn_.hubp_pitch;
            return true;
        case regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS:
            *out = dcn_.hubp_addr_lo;
            return true;
        case regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH:
            *out = dcn_.hubp_addr_hi;
            return true;
        case regHUBPREQ0_DCSURF_SURFACE_INUSE:
            *out = dcn_.hubp_inuse_lo;
            return true;
        case regHUBPREQ0_DCSURF_SURFACE_INUSE_HIGH:
            *out = dcn_.hubp_inuse_hi;
            return true;
        case regHUBPREQ0_DCSURF_FLIP_CONTROL:
            *out = dcn_.hubp_flip_ctrl;
            return true;
        case regHUBPREQ0_CURSOR_SETTINGS:
            *out = dcn_.hubp_cursor_cfg;
            return true;

        default:
            return false;
    }
}

bool SimNavi44::dcn_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val) {
    if (seg != 2u) {
        return false;
    }

    switch (reg_off) {
        /* DMCUB */
        case regDMCUB_CNTL:
            dcn_.dmub_cntl    = val;
            dcn_.dmub_enabled = (val & DMCUB_CNTL__DMCUB_ENABLE_MASK) != 0u;
            if (dcn_.dmub_enabled) {
                dcn_.dmub_scratch0  = 0x00000001u;
                dcn_.dmub_scratch15 = 0x00000001u;
            }
            return true;
        case regDMCUB_CNTL2:
            dcn_.dmub_cntl2 = val;
            if ((val & DMCUB_CNTL2__DMCUB_SOFT_RESET_MASK) == 0u) {
                dcn_.dmub_scratch0  = 0x00000001u;
                dcn_.dmub_scratch15 = 0x00000001u;
            }
            return true;
        case regDMCUB_INBOX1_WPTR:
            dcn_.dmub_inbox1_wptr = val;
            dcn_.dmub_inbox1_rptr = val; /* Consume inbox commands immediately */
            return true;

        /* DP AUX0 */
        case regDP_AUX0_AUX_CONTROL:
            dcn_.aux_control = val;
            return true;
        case regDP_AUX0_AUX_ARB_CONTROL:
            dcn_.aux_arb_control = val;
            return true;
        case regDP_AUX0_AUX_INTERRUPT_CONTROL:
            if ((val & DP_AUX0_AUX_INTERRUPT_CONTROL__AUX_SW_DONE_ACK_MASK) != 0u) {
                dcn_.aux_sw_status &= ~DP_AUX0_AUX_SW_STATUS__AUX_SW_DONE_MASK;
            }
            return true;
        case regDP_AUX0_AUX_SW_DATA: {
            const bool is_read_setup = (val & DP_AUX0_AUX_SW_DATA__AUX_SW_DATA_RW_MASK) != 0u;
            const uint32_t idx_field = RDNA4_REG_GET_FIELD(val, DP_AUX0_AUX_SW_DATA, AUX_SW_INDEX);
            const bool load_index    =
                (val & DP_AUX0_AUX_SW_DATA__AUX_SW_AUTOINCREMENT_DISABLE_MASK) != 0u;

            if (is_read_setup) {
                /* AMD DCN AUX FIFO: AUTOINC_DISABLE=1 loads AUX_SW_INDEX;
                 * AUTOINC_DISABLE=0 switches to auto-increment from current cursor. */
                if (load_index) {
                    dcn_.aux_rx_idx = idx_field;
                }
            } else {
                const uint8_t byte_val =
                    static_cast<uint8_t>(RDNA4_REG_GET_FIELD(val, DP_AUX0_AUX_SW_DATA, AUX_SW_DATA));
                if (load_index) {
                    dcn_.aux_tx_idx = idx_field;
                }
                if (dcn_.aux_tx_idx < sizeof(dcn_.aux_tx_buf)) {
                    dcn_.aux_tx_buf[dcn_.aux_tx_idx] = byte_val;
                }
                dcn_.aux_tx_idx++;
            }
            return true;
        }
        case regDP_AUX0_AUX_SW_CONTROL:
            if ((val & DP_AUX0_AUX_SW_CONTROL__AUX_SW_GO_MASK) != 0u) {
                execute_dp_aux0(*this, val);
            }
            return true;

        /* OTG0 */
        case regOTG0_OTG_H_TOTAL:
            dcn_.otg_h_total = val;
            return true;
        case regOTG0_OTG_V_TOTAL:
            dcn_.otg_v_total = val;
            return true;
        case regOTG0_OTG_H_BLANK_START_END:
            dcn_.otg_h_blank = val;
            return true;
        case regOTG0_OTG_V_BLANK_START_END:
            dcn_.otg_v_blank = val;
            return true;
        case regOTG0_OTG_H_SYNC_A:
            dcn_.otg_h_sync = val;
            return true;
        case regOTG0_OTG_V_SYNC_A:
            dcn_.otg_v_sync = val;
            return true;
        case regOTG0_OTG_CONTROL: {
            const bool en = (val & OTG0_OTG_CONTROL__OTG_MASTER_EN_MASK) != 0u;
            dcn_.otg_control = RDNA4_REG_SET_FIELD(
                val, OTG0_OTG_CONTROL, OTG_CURRENT_MASTER_EN_STATE, en ? 1u : 0u);
            if (en && dcn_.otg_h_total != 0u && dcn_.otg_v_total != 0u) {
                stats_.dcn_modesets++;
            }
            return true;
        }
        case regOTG0_OTG_MASTER_UPDATE_LOCK: {
            const bool locked = (val & OTG0_OTG_MASTER_UPDATE_LOCK__OTG_MASTER_UPDATE_LOCK_MASK) != 0u;
            dcn_.otg_update_lock = RDNA4_REG_SET_FIELD(
                val, OTG0_OTG_MASTER_UPDATE_LOCK, UPDATE_LOCK_STATUS, locked ? 1u : 0u);
            if (!locked && dcn_.flip_pending) {
                commit_dcn_flip(*this);
            }
            return true;
        }
        case regOTG0_OTG_VERTICAL_INTERRUPT0_CONTROL:
            dcn_.otg_vint0_ctrl = val;
            return true;

        /* HUBP0 / HUBPREQ0 */
        case regHUBP0_DCSURF_SURFACE_CONFIG:
            dcn_.hubp_surf_cfg = val;
            return true;
        case regHUBP0_DCSURF_PRI_VIEWPORT_DIMENSION:
            dcn_.hubp_viewport_dim = val;
            return true;
        case regHUBPREQ0_DCSURF_SURFACE_PITCH:
            dcn_.hubp_pitch = val;
            return true;
        case regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS_HIGH:
            dcn_.hubp_addr_hi = val;
            return true;
        case regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS:
            dcn_.hubp_addr_lo = val;
            dcn_.flip_pending = true;
            dcn_.hubp_flip_ctrl |= HUBPREQ0_DCSURF_FLIP_CONTROL__SURFACE_FLIP_PENDING_MASK;
            if ((dcn_.otg_update_lock & OTG0_OTG_MASTER_UPDATE_LOCK__OTG_MASTER_UPDATE_LOCK_MASK) == 0u &&
                (dcn_.hubp_flip_ctrl & HUBPREQ0_DCSURF_FLIP_CONTROL__SURFACE_UPDATE_LOCK_MASK) == 0u) {
                commit_dcn_flip(*this);
            }
            return true;
        case regHUBPREQ0_DCSURF_FLIP_CONTROL:
            dcn_.hubp_flip_ctrl = val;
            if ((val & HUBPREQ0_DCSURF_FLIP_CONTROL__SURFACE_UPDATE_LOCK_MASK) == 0u &&
                dcn_.flip_pending &&
                (dcn_.otg_update_lock & OTG0_OTG_MASTER_UPDATE_LOCK__OTG_MASTER_UPDATE_LOCK_MASK) == 0u) {
                commit_dcn_flip(*this);
            }
            return true;
        case regHUBPREQ0_CURSOR_SETTINGS:
            dcn_.hubp_cursor_cfg = val;
            return true;

        default:
            return false;
    }
}

} /* namespace rdna4 */
