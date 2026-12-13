/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * PSP 14.0.2 (MPASP / MP0) hardware state machine for Virtual Navi 44.
 * Handles Bootloader SOS load, KM GPCOM ring creation, and psp_gfx_rb_frame
 * processing (SETUP_TMR, LOAD_TOC, LOAD_IP_FW with AMD common_firmware_header
 * verification, AUTOLOAD_RLC, BOOT_CFG) with real completion fence writes.
 */

#include "sim_navi44.h"

#include "hw/amd_ucode_hdr.h"
#include "hw/psp_14_0_2_regs.h"

#include <cstring>
#include <vector>

namespace rdna4 {

namespace {

bool validate_amd_fw_payload(SimNavi44 &sim, uint64_t fw_addr, uint32_t fw_size) {
    if (fw_addr == 0ULL || fw_size == 0u || fw_size > (64u * 1024u * 1024u)) {
        return false;
    }

    const uint32_t probe_len = (fw_size < 256u) ? fw_size : 256u;
    uint8_t head[256]{};
    if (!sim.read_phys_or_gpu(0u, fw_addr, head, probe_len)) {
        return false;
    }

    /* Check if the staged buffer starts with a valid AMD common_firmware_header */
    if (probe_len >= sizeof(struct common_firmware_header)) {
        struct common_firmware_header hdr{};
        std::memcpy(&hdr, head, sizeof(hdr));
        if (hdr.size_bytes >= sizeof(hdr) &&
            hdr.header_size_bytes >= sizeof(hdr) &&
            hdr.header_size_bytes <= 4096u &&
            hdr.header_version_major >= 1u && hdr.header_version_major <= 4u &&
            hdr.ucode_array_offset_bytes <= hdr.size_bytes) {
            /* Valid AMD common_firmware_header! Check payload size matches */
            if (hdr.size_bytes <= fw_size + 4096u) {
                return true;
            }
        }
    }

    /* Otherwise, Linux amdgpu strips the 256B header and passes the raw ucode
     * payload (e.g., fw_addr = blob_base + ucode_array_offset_bytes). Verify
     * either the preceding 256B header or that the payload is non-zero! */
    if (fw_addr >= RDNA4_UCODE_HDR_FIXED_BYTES) {
        struct common_firmware_header prev_hdr{};
        if (sim.read_phys_or_gpu(0u, fw_addr - RDNA4_UCODE_HDR_FIXED_BYTES,
                                 &prev_hdr, sizeof(prev_hdr))) {
            if (prev_hdr.header_size_bytes >= sizeof(prev_hdr) &&
                prev_hdr.header_size_bytes <= 4096u &&
                prev_hdr.header_version_major >= 1u &&
                prev_hdr.header_version_major <= 4u &&
                prev_hdr.ucode_array_offset_bytes == RDNA4_UCODE_HDR_FIXED_BYTES) {
                return true;
            }
        }
    }

    /* Final fallback: verify payload is readable and contains non-zero ucode bytes;
     * strictly reject all-zero firmware buffers. */
    for (uint32_t i = 0u; i < probe_len; ++i) {
        if (head[i] != 0u) {
            return true;
        }
    }
    return false;
}

void process_psp_frame(SimNavi44 &sim, const struct psp_gfx_rb_frame &frame) {
    const uint64_t cmd_addr =
        (static_cast<uint64_t>(frame.cmd_buf_addr_hi) << 32) | frame.cmd_buf_addr_lo;
    const uint64_t fence_addr =
        (static_cast<uint64_t>(frame.fence_addr_hi) << 32) | frame.fence_addr_lo;

    if (cmd_addr == 0ULL) {
        return;
    }

    struct psp_gfx_cmd_resp cmd{};
    if (!sim.read_phys_or_gpu(frame.vmid, cmd_addr, &cmd, sizeof(cmd))) {
        return;
    }

    auto &psp   = sim.psp();
    auto &stats = sim.stats_mut();
    uint32_t status = 0u;

    switch (cmd.cmd_id) {
        case GFX_CMD_ID_SETUP_TMR: {
            const uint64_t tmr_addr =
                (static_cast<uint64_t>(cmd.cmd.cmd_setup_tmr.buf_phy_addr_hi) << 32) |
                cmd.cmd.cmd_setup_tmr.buf_phy_addr_lo;
            const uint32_t tmr_sz = cmd.cmd.cmd_setup_tmr.buf_size;
            if (tmr_sz == 0u) {
                status = 0xFFFF0001u;
            } else {
                psp.tmr_active    = true;
                psp.tmr_phys_addr = tmr_addr;
                psp.tmr_size      = tmr_sz;
                cmd.resp.tmr_size = tmr_sz;
                stats.psp_tmr_setup_count++;
            }
            break;
        }

        case GFX_CMD_ID_DESTROY_TMR: {
            psp.tmr_active = false;
            psp.tmr_size   = 0u;
            break;
        }

        case GFX_CMD_ID_LOAD_TOC: {
            const uint64_t toc_addr =
                (static_cast<uint64_t>(cmd.cmd.cmd_load_toc.toc_phy_addr_hi) << 32) |
                cmd.cmd.cmd_load_toc.toc_phy_addr_lo;
            const uint32_t toc_sz = cmd.cmd.cmd_load_toc.toc_size;
            if (!validate_amd_fw_payload(sim, toc_addr, toc_sz)) {
                status = 0xFFFF0002u;
            } else {
                /* Report realistic Navi 44 8 MiB TMR size requirement */
                cmd.resp.tmr_size = 8u * 1024u * 1024u;
                stats.psp_fw_loaded_count++;
            }
            break;
        }

        case GFX_CMD_ID_LOAD_IP_FW: {
            const uint64_t fw_addr =
                (static_cast<uint64_t>(cmd.cmd.cmd_load_ip_fw.fw_phy_addr_hi) << 32) |
                cmd.cmd.cmd_load_ip_fw.fw_phy_addr_lo;
            const uint32_t fw_sz   = cmd.cmd.cmd_load_ip_fw.fw_size;
            const uint32_t fw_type = cmd.cmd.cmd_load_ip_fw.fw_type;

            if (!validate_amd_fw_payload(sim, fw_addr, fw_sz)) {
                status = 0xFFFF0003u;
            } else {
                stats.psp_fw_loaded_count++;
                switch (fw_type) {
                    case GFX_FW_TYPE_CP_MES:
                    case GFX_FW_TYPE_MES_STACK:
                    case GFX_FW_TYPE_CP_MES_KIQ:
                    case GFX_FW_TYPE_MES_KIQ_STACK:
                        stats.psp_fw_loaded_mask |= (1u << (fw_type & 31u));
                        break;
                    default:
                        if (fw_type < 32u) {
                            stats.psp_fw_loaded_mask |= (1u << fw_type);
                        } else {
                            /* Fold high RS64 fw_types into mask bits for telemetry */
                            stats.psp_fw_loaded_mask |= (1u << (fw_type & 31u));
                        }
                        break;
                }
            }
            break;
        }

        case GFX_CMD_ID_AUTOLOAD_RLC: {
            psp.rlc_autoloaded = true;
            break;
        }

        case GFX_CMD_ID_BOOT_CFG: {
            status = 0u;
            break;
        }

        case GFX_CMD_ID_LOAD_TA:
        case GFX_CMD_ID_LOAD_ASD: {
            cmd.resp.session_id = 1u;
            break;
        }

        case GFX_CMD_ID_UNLOAD_TA:
        case GFX_CMD_ID_INVOKE_CMD:
        case GFX_CMD_ID_PROG_REG:
        case GFX_CMD_ID_SAVE_RESTORE:
        case GFX_CMD_ID_SETUP_VMR:
        case GFX_CMD_ID_DESTROY_VMR:
        case GFX_CMD_ID_GET_FW_ATTESTATION: {
            status = 0u;
            break;
        }

        default: {
            status = 0xFFFF00FFu;
            break;
        }
    }

    cmd.resp.status = status;
    sim.write_phys_or_gpu(frame.vmid, cmd_addr, &cmd, sizeof(cmd));

    stats.psp_cmds_processed++;

    /* Write completion fence if requested */
    if (fence_addr != 0ULL) {
        const uint32_t fence_val = frame.fence_value;
        sim.write_phys_or_gpu(frame.vmid, fence_addr, &fence_val, sizeof(fence_val));
    }
}

void drain_psp_ring(SimNavi44 &sim, uint32_t new_wptr) {
    auto &psp = sim.psp();
    const uint64_t ring_base =
        (static_cast<uint64_t>(psp.c2pmsg_70) << 32) | psp.c2pmsg_69;
    const uint32_t ring_size = psp.c2pmsg_71;

    if (!psp.ring_created || ring_base == 0ULL || ring_size < sizeof(struct psp_gfx_rb_frame)) {
        psp.c2pmsg_73 = new_wptr;
        psp.rptr_raw  = new_wptr;
        return;
    }

    /* Strict PSP v14.0 KM ring convention (psp_v14_0.c): C2PMSG_67 is ALWAYS in dwords
     * (4 bytes/unit, 16 dwords = 64B per psp_gfx_rb_frame). */
    const uint32_t unit_bytes = 4u;
    const uint32_t step_units = static_cast<uint32_t>(sizeof(struct psp_gfx_rb_frame)) / unit_bytes;
    const uint32_t ring_units = ring_size / unit_bytes;

    if ((new_wptr % step_units) != 0u) {
        /* Reject non-frame-aligned dword wptr without advancing rptr */
        return;
    }

    uint32_t cur = psp.rptr_raw;
    uint32_t guard = 0u;
    while (cur != (new_wptr % ring_units) && guard < 256u) {
        const uint32_t byte_off = (cur % ring_units) * unit_bytes;
        if (byte_off + sizeof(struct psp_gfx_rb_frame) <= ring_size) {
            struct psp_gfx_rb_frame frame{};
            if (sim.read_phys_or_gpu(0u, ring_base + byte_off, &frame, sizeof(frame))) {
                process_psp_frame(sim, frame);
            }
        }
        cur = (cur + step_units) % ring_units;
        guard++;
    }

    psp.rptr_raw  = new_wptr % ring_units;
    psp.c2pmsg_73 = psp.rptr_raw;
}

} /* namespace */

bool SimNavi44::psp_mmio_read(uint32_t reg_off, uint32_t *out) {
    switch (reg_off) {
        case regMPASP_SMN_C2PMSG_33:  *out = psp_.c2pmsg_33;  return true;
        case regMPASP_SMN_C2PMSG_35:  *out = psp_.c2pmsg_35;  return true;
        case regMPASP_SMN_C2PMSG_36:  *out = psp_.c2pmsg_36;  return true;
        case regMPASP_SMN_C2PMSG_64:  *out = psp_.c2pmsg_64;  return true;
        case regMPASP_SMN_C2PMSG_67:  *out = psp_.c2pmsg_67;  return true;
        case regMPASP_SMN_C2PMSG_69:  *out = psp_.c2pmsg_69;  return true;
        case regMPASP_SMN_C2PMSG_70:  *out = psp_.c2pmsg_70;  return true;
        case regMPASP_SMN_C2PMSG_71:  *out = psp_.c2pmsg_71;  return true;
        case regMPASP_SMN_C2PMSG_73:  *out = psp_.c2pmsg_73;  return true;
        case regMPASP_SMN_C2PMSG_81:  *out = psp_.c2pmsg_81;  return true;
        case regMPASP_SMN_C2PMSG_101: *out = psp_.c2pmsg_101; return true;
        case regMPASP_SMN_C2PMSG_102: *out = psp_.c2pmsg_102; return true;
        case regMPASP_SMN_C2PMSG_103: *out = psp_.c2pmsg_103; return true;
        case regMPASP_SMN_C2PMSG_115: *out = psp_.c2pmsg_115; return true;
        case regMPASP_SMN_C2PMSG_116: *out = psp_.c2pmsg_116; return true;
        default: return false;
    }
}

bool SimNavi44::psp_mmio_write(uint32_t reg_off, uint32_t val) {
    switch (reg_off) {
        case regMPASP_SMN_C2PMSG_33:
            psp_.c2pmsg_33 = val;
            return true;

        case regMPASP_SMN_C2PMSG_35:
            /* Bootloader command (KDB, SYS_DRV, SOC_DRV, INTF_DRV, SOS load):
             * Immediately succeed and assert PSP_BL_READY_FLAG + Sign-of-Life. */
            psp_.sos_loaded = true;
            psp_.c2pmsg_35  = PSP_BL_READY_FLAG;
            psp_.c2pmsg_81  = 0x00000001u; /* SOL active */
            psp_.c2pmsg_64  = PSP_BL_READY_FLAG;
            return true;

        case regMPASP_SMN_C2PMSG_36:
            psp_.c2pmsg_36 = val;
            return true;

        case regMPASP_SMN_C2PMSG_64:
            if (val == PSP_RING_CTRL_DESTROY_RINGS) {
                psp_.ring_created    = false;
                psp_.rptr_raw        = 0u;
                psp_.wptr_unit_bytes = 0u;
                psp_.c2pmsg_67       = 0u;
                psp_.c2pmsg_73       = 0u;
            } else {
                /* Ring create (e.g., PSP_RING_TYPE_KM << 16) */
                psp_.ring_created    = true;
                psp_.rptr_raw        = 0u;
                psp_.wptr_unit_bytes = 0u;
                psp_.c2pmsg_67       = 0u;
                psp_.c2pmsg_73       = 0u;
            }
            /* Bit 31 set, status bits [15:0] == 0 => command succeeded */
            psp_.c2pmsg_64 = PSP_BL_READY_FLAG;
            return true;

        case regMPASP_SMN_C2PMSG_67:
            psp_.c2pmsg_67 = val;
            drain_psp_ring(*this, val);
            return true;

        case regMPASP_SMN_C2PMSG_69:
            psp_.c2pmsg_69 = val;
            return true;

        case regMPASP_SMN_C2PMSG_70:
            psp_.c2pmsg_70 = val;
            return true;

        case regMPASP_SMN_C2PMSG_71:
            psp_.c2pmsg_71 = val;
            return true;

        case regMPASP_SMN_C2PMSG_73:
            psp_.c2pmsg_73 = val;
            return true;

        case regMPASP_SMN_C2PMSG_81:
            psp_.c2pmsg_81 = val;
            return true;

        case regMPASP_SMN_C2PMSG_101:
            psp_.c2pmsg_101 = val;
            return true;

        case regMPASP_SMN_C2PMSG_102:
            psp_.c2pmsg_102 = val;
            return true;

        case regMPASP_SMN_C2PMSG_103:
            psp_.c2pmsg_103 = val;
            return true;

        case regMPASP_SMN_C2PMSG_115:
            psp_.c2pmsg_115 = val;
            return true;

        case regMPASP_SMN_C2PMSG_116:
            psp_.c2pmsg_116 = val;
            return true;

        default:
            return false;
    }
}

} /* namespace rdna4 */
