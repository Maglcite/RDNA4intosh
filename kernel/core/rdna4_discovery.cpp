/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * AMD IP Discovery TMR parser for Navi 44 / Navi 48 (RDNA 4 / SOC24).
 * Reads the 10 KiB IP Discovery table from VRAM_SIZE - 64 KiB via indirect
 * VRAM access (heap-allocated, never on the kernel stack), validates binary
 * signatures and checksums, populates ip_versions[][] and reg_offset[][][],
 * applies the DCN 4.1.0 -> 4.0.1 quirk, and extracts GC, MALL, and HARVEST info.
 */

#include "rdna4_device.h"
#include "hw/ip_discovery.h"

#include <string.h>

namespace {

#pragma pack(push, 1)
struct gc_info_v1_0_local {
    struct rdna4_gpu_info_header header;
    uint32_t gc_num_se;
    uint32_t gc_num_wgp0_per_sa;
    uint32_t gc_num_wgp1_per_sa;
    uint32_t gc_num_rb_per_se;
    uint32_t gc_num_gl2c;
    uint32_t gc_num_gprs;
    uint32_t gc_num_max_gs_thds;
    uint32_t gc_gs_table_depth;
    uint32_t gc_gsprim_buff_depth;
    uint32_t gc_parameter_cache_depth;
    uint32_t gc_double_offchip_lds_buffer;
    uint32_t gc_wave_size;
    uint32_t gc_max_waves_per_simd;
    uint32_t gc_max_scratch_slots_per_cu;
    uint32_t gc_lds_size;
    uint32_t gc_num_sc_per_se;
    uint32_t gc_num_sa_per_se;
    uint32_t gc_num_packer_per_sc;
    uint32_t gc_num_gl2a;
};

struct gc_info_v1_4_local {
    struct gc_info_v1_0_local v1_0;
    uint32_t gc_num_tcp_per_sa;
    uint32_t gc_num_sdp_interface;
    uint32_t gc_num_tcps;
    uint32_t gc_num_tcp_per_wpg;
    uint32_t gc_tcp_l1_size;
    uint32_t gc_num_sqc_per_wgp;
    uint32_t gc_l1_instruction_cache_size_per_sqc;
    uint32_t gc_l1_data_cache_size_per_sqc;
    uint32_t gc_gl1c_per_sa;
    uint32_t gc_gl1c_size_per_instance;
    uint32_t gc_gl2c_per_gpu;
    uint32_t gc_num_rwgp0_per_sa;
    uint32_t gc_num_rwgp0_per_sa1;
    uint32_t gc_num_rwgp1_per_sa;
    uint32_t gc_num_rwgp1_per_sa1;
    uint32_t gc_num_twgp0_per_sa;
    uint32_t gc_num_twgp0_per_sa1;
    uint32_t gc_num_twgp1_per_sa;
    uint32_t gc_num_twgp1_per_sa1;
};

struct gc_info_v1_5_local {
    struct rdna4_gc_info_v1_3 v1_3;
    uint32_t gc_num_wgp0_per_sa1;
    uint32_t gc_num_wgp1_per_sa1;
    uint32_t gc_max_num_residency_ways;
    uint32_t gc_cache_ways_size_in_bytes;
    uint32_t gc_reserved;
};

struct gc_info_v2_0_local {
    struct rdna4_gpu_info_header header;
    uint32_t gc_num_se;
    uint32_t gc_num_cu_per_sh;
    uint32_t gc_num_sh_per_se;
    uint32_t gc_num_rb_per_se;
    uint32_t gc_num_tccs;
    uint32_t gc_num_gprs;
    uint32_t gc_num_max_gs_thds;
    uint32_t gc_gs_table_depth;
    uint32_t gc_gsprim_buff_depth;
    uint32_t gc_parameter_cache_depth;
    uint32_t gc_double_offchip_lds_buffer;
    uint32_t gc_wave_size;
    uint32_t gc_max_waves_per_simd;
    uint32_t gc_max_scratch_slots_per_cu;
    uint32_t gc_lds_size;
    uint32_t gc_num_sc_per_se;
    uint32_t gc_num_packer_per_sc;
};
#pragma pack(pop)

static uint16_t discovery_calc_checksum(const uint8_t *data, uint32_t size)
{
    uint16_t sum = 0;
    for (uint32_t i = 0; i < size; ++i) {
        sum = static_cast<uint16_t>(sum + data[i]);
    }
    return sum;
}

static enum rdna4_hwip discovery_hwid_to_hwip(uint16_t hw_id)
{
    switch (hw_id) {
    case RDNA4_HWID_GC:       return RDNA4_GC_HWIP;
    case RDNA4_HWID_HDP:      return RDNA4_HDP_HWIP;
    case RDNA4_HWID_SDMA0:    return RDNA4_SDMA0_HWIP;
    case RDNA4_HWID_SDMA1:    return RDNA4_SDMA1_HWIP;
    case RDNA4_HWID_SDMA2:    return RDNA4_SDMA2_HWIP;
    case RDNA4_HWID_SDMA3:    return RDNA4_SDMA3_HWIP;
    case RDNA4_HWID_LSDMA:    return RDNA4_LSDMA_HWIP;
    case RDNA4_HWID_MMHUB:    return RDNA4_MMHUB_HWIP;
    case RDNA4_HWID_ATHUB:    return RDNA4_ATHUB_HWIP;
    case RDNA4_HWID_NBIF:     return RDNA4_NBIO_HWIP;
    case RDNA4_HWID_MP0:      return RDNA4_MP0_HWIP;
    case RDNA4_HWID_MP1:      return RDNA4_MP1_HWIP;
    case RDNA4_HWID_VCN:      return RDNA4_VCN_HWIP;
    case RDNA4_HWID_VCE:      return RDNA4_VCE_HWIP;
    case RDNA4_HWID_DF:       return RDNA4_DF_HWIP;
    case RDNA4_HWID_DMU:      return RDNA4_DCE_HWIP;
    case RDNA4_HWID_OSSSYS:   return RDNA4_OSSSYS_HWIP;
    case RDNA4_HWID_SMUIO:    return RDNA4_SMUIO_HWIP;
    case RDNA4_HWID_PWR:      return RDNA4_PWR_HWIP;
    case RDNA4_HWID_THM:      return RDNA4_THM_HWIP;
    case RDNA4_HWID_CLKA:     return RDNA4_CLK_HWIP;
    case RDNA4_HWID_UMC:      return RDNA4_UMC_HWIP;
    case RDNA4_HWID_XGMI:     return RDNA4_XGMI_HWIP;
    case RDNA4_HWID_DCI:      return RDNA4_DCI_HWIP;
    case RDNA4_HWID_PCIE:     return RDNA4_PCIE_HWIP;
    case RDNA4_HWID_VPE:      return RDNA4_VPE_HWIP;
    case RDNA4_HWID_UMSCH:    return RDNA4_UMSCH_HWIP;
    case RDNA4_HWID_ISP:      return RDNA4_ISP_HWIP;
    case RDNA4_HWID_ATU:      return RDNA4_ATU_HWIP;
    default:                  return static_cast<enum rdna4_hwip>(0);
    }
}

static bool discovery_get_table(const uint8_t *base,
                                uint32_t avail_size,
                                uint16_t ver_major,
                                enum rdna4_discovery_table_idx idx,
                                struct rdna4_table_info *out)
{
    if (ver_major == 2u) {
        if (avail_size < sizeof(struct rdna4_binary_header_v2)) {
            return false;
        }
        struct rdna4_binary_header_v2 hdr2;
        memcpy(&hdr2, base, sizeof(hdr2));
        if (static_cast<uint32_t>(idx) >= hdr2.num_tables) {
            return false;
        }
        uint32_t entry_off = static_cast<uint32_t>(sizeof(struct rdna4_binary_header_v2)) +
                             static_cast<uint32_t>(idx) * static_cast<uint32_t>(sizeof(struct rdna4_table_info));
        if (entry_off + sizeof(struct rdna4_table_info) > avail_size) {
            return false;
        }
        memcpy(out, base + entry_off, sizeof(*out));
        return true;
    }

    if (avail_size < sizeof(struct rdna4_binary_header)) {
        return false;
    }
    if (static_cast<uint32_t>(idx) >= RDNA4_TOTAL_TABLES) {
        return false;
    }
    struct rdna4_binary_header hdr1;
    memcpy(&hdr1, base, sizeof(hdr1));
    *out = hdr1.table_list[idx];
    return true;
}

static bool discovery_validate_table_bytes(const uint8_t *base,
                                           uint32_t avail_size,
                                           uint32_t offset,
                                           uint32_t check_size,
                                           uint16_t expected_checksum,
                                           bool verify_checksum,
                                           const char *name)
{
    if (offset == 0u || check_size == 0u) {
        return false;
    }
    if (offset > avail_size || check_size > (avail_size - offset)) {
        RDNA4_WARN("IP Discovery table %s out of bounds (off=%u size=%u avail=%u)",
                   name, offset, check_size, avail_size);
        return false;
    }
    if (verify_checksum) {
        uint16_t sum = discovery_calc_checksum(base + offset, check_size);
        if (sum != expected_checksum) {
            RDNA4_WARN("IP Discovery table %s checksum mismatch (got=0x%04x expected=0x%04x size=%u)",
                       name, sum, expected_checksum, check_size);
            return false;
        }
    }
    return true;
}

static int parse_ip_table(struct rdna4_device *adev,
                          const uint8_t *base,
                          uint32_t avail_size,
                          const struct rdna4_table_info *ti)
{
    if (ti->offset == 0u ||
        static_cast<uint32_t>(ti->offset) + sizeof(struct rdna4_ip_discovery_header) > avail_size) {
        RDNA4_ERR("IP Discovery header out of bounds (off=%u avail=%u)", ti->offset, avail_size);
        return RDNA4_ERR_IO;
    }

    struct rdna4_ip_discovery_header ihdr;
    memcpy(&ihdr, base + ti->offset, sizeof(ihdr));

    if (ihdr.signature != RDNA4_DISCOVERY_TABLE_SIGNATURE) {
        RDNA4_ERR("Invalid IP Discovery table signature: 0x%08x (expected 0x%08x)",
                  ihdr.signature, RDNA4_DISCOVERY_TABLE_SIGNATURE);
        return RDNA4_ERR_IO;
    }

    /* Per amdgpu_discovery.c:660, IP_DISCOVERY checksum covers ihdr.size bytes */
    const uint32_t tbl_size = (ihdr.size != 0u) ? static_cast<uint32_t>(ihdr.size)
                                                : static_cast<uint32_t>(ti->size);
    if (!discovery_validate_table_bytes(base, avail_size, ti->offset, tbl_size,
                                        ti->checksum, true, "IP_DISCOVERY")) {
        return RDNA4_ERR_IO;
    }

    if (ihdr.version < 2u || ihdr.version > 4u) {
        RDNA4_ERR("Unsupported IP Discovery version: %u", ihdr.version);
        return RDNA4_ERR_NOSYS;
    }

    const uint16_t num_dies = RDNA4_MIN(ihdr.num_dies, static_cast<uint16_t>(16u));
    const bool is_64bit_base = (ihdr.version == 4u) && (ihdr.flags.v4.base_addr_64_bit != 0u);
    const uint32_t base_elem_bytes = is_64bit_base ? 8u : 4u;

    for (uint16_t d = 0; d < num_dies; ++d) {
        uint32_t die_off = ihdr.die_info[d].die_offset;
        if (die_off + sizeof(struct rdna4_die_header) > avail_size) {
            RDNA4_WARN("IP Discovery die %u offset %u out of bounds", d, die_off);
            continue;
        }

        struct rdna4_die_header dhdr;
        memcpy(&dhdr, base + die_off, sizeof(dhdr));

        uint32_t cursor = die_off + static_cast<uint32_t>(sizeof(struct rdna4_die_header));
        for (uint16_t i = 0; i < dhdr.num_ips; ++i) {
            if (cursor + sizeof(struct rdna4_ip_v4_hdr) > avail_size) {
                RDNA4_ERR("IP Discovery entry %u truncated at offset %u", i, cursor);
                return RDNA4_ERR_IO;
            }

            /* v2, v3, v4 IP headers share identical byte positions for hw_id..revision */
            struct rdna4_ip_v4_hdr ip;
            memcpy(&ip, base + cursor, sizeof(ip));
            cursor += static_cast<uint32_t>(sizeof(ip));

            uint32_t bases_bytes = static_cast<uint32_t>(ip.num_base_address) * base_elem_bytes;
            if (cursor + bases_bytes > avail_size) {
                RDNA4_ERR("IP Discovery base array truncated for HWID %u", ip.hw_id);
                return RDNA4_ERR_IO;
            }

            enum rdna4_hwip hwip = discovery_hwid_to_hwip(ip.hw_id);
            uint32_t inst = ip.instance_number;
            uint8_t rev = ip.revision;
            if (ip.hw_id == RDNA4_HWID_VCN) {
                /* Per amdgpu_discovery.c:1910-1932: bits [7:6] encode VCN harvest capability */
                rev &= static_cast<uint8_t>(~0xC0u);
            }
            uint32_t ver = RDNA4_IP_VERSION(ip.major, ip.minor, rev);

            /* Verified Linux amdgpu_discovery.c quirk: DCN 4.1.0 -> DCN 4.0.1 */
            if (hwip == RDNA4_DCE_HWIP && ver == RDNA4_DCN_DISCOVERY_VER) {
                ver = RDNA4_DCN_VER;
                RDNA4_INFO("Applied DCN IP Discovery quirk: 4.1.0 -> 4.0.1");
            }

            if (hwip != static_cast<enum rdna4_hwip>(0) &&
                hwip < RDNA4_MAX_HWIP &&
                inst < RDNA4_MAX_INSTANCES) {
                adev->ip_versions[hwip][inst] = ver;

                uint32_t seg_count = RDNA4_MIN(static_cast<uint32_t>(ip.num_base_address),
                                               RDNA4_MAX_SEGMENTS);
                for (uint32_t s = 0; s < seg_count; ++s) {
                    uint32_t base_dw = 0;
                    if (is_64bit_base) {
                        uint64_t b64 = 0;
                        memcpy(&b64, base + cursor + s * 8u, sizeof(b64));
                        /* Per amdgpu_discovery.c:1995-2006: clear upper 2 flag bits [31:30] */
                        base_dw = static_cast<uint32_t>(b64) & 0x3FFFFFFFu;
                    } else {
                        memcpy(&base_dw, base + cursor + s * 4u, sizeof(base_dw));
                    }
                    adev->reg_offset[hwip][inst][s] = base_dw;
                }

                /* Mirror NBIF (HWID 108) into both RDNA4_NBIO_HWIP and RDNA4_NBIF_HWIP */
                if (hwip == RDNA4_NBIO_HWIP) {
                    adev->ip_versions[RDNA4_NBIF_HWIP][inst] = ver;
                    for (uint32_t s = 0; s < seg_count; ++s) {
                        adev->reg_offset[RDNA4_NBIF_HWIP][inst][s] =
                            adev->reg_offset[RDNA4_NBIO_HWIP][inst][s];
                    }
                }
            }

            cursor += bases_bytes;
        }
    }

    return RDNA4_OK;
}

static void parse_gc_table(struct rdna4_device *adev,
                           const uint8_t *base,
                           uint32_t avail_size,
                           const struct rdna4_table_info *ti)
{
    if (ti->offset == 0u ||
        static_cast<uint32_t>(ti->offset) + sizeof(struct rdna4_gpu_info_header) > avail_size) {
        return;
    }

    struct rdna4_gpu_info_header ghdr;
    memcpy(&ghdr, base + ti->offset, sizeof(ghdr));
    if (ghdr.table_id != RDNA4_GC_TABLE_ID) {
        RDNA4_WARN("Unexpected GC table_id 0x%08x", ghdr.table_id);
        return;
    }

    /* Per amdgpu_discovery.c:669, GC table checksum covers ghdr.size bytes */
    const uint32_t tbl_size = (ghdr.size != 0u) ? ghdr.size : static_cast<uint32_t>(ti->size);
    if (!discovery_validate_table_bytes(base, avail_size, ti->offset, tbl_size,
                                        ti->checksum, true, "GC")) {
        return;
    }

    uint32_t num_se = 0;
    uint32_t num_sh_per_se = 0;
    uint32_t num_cu_per_sh = 0;
    uint32_t num_rb_per_se = 0;
    uint32_t max_waves = 0;
    uint32_t num_gprs = 0;
    uint32_t l2_bytes = 0;

    if (ghdr.version_major == 2u) {
        if (tbl_size < sizeof(struct gc_info_v2_0_local)) {
            RDNA4_WARN("GC table v2.%u too small (%u bytes)", ghdr.version_minor, tbl_size);
            return;
        }
        struct gc_info_v2_0_local gc20;
        memcpy(&gc20, base + ti->offset, sizeof(gc20));
        num_se        = gc20.gc_num_se;
        num_sh_per_se = gc20.gc_num_sh_per_se;
        num_cu_per_sh = gc20.gc_num_cu_per_sh;
        num_rb_per_se = gc20.gc_num_rb_per_se;
        max_waves     = gc20.gc_max_waves_per_simd;
        num_gprs      = gc20.gc_num_gprs;

        if (ghdr.version_minor >= 1u && tbl_size >= sizeof(struct rdna4_gc_info_v2_1)) {
            struct rdna4_gc_info_v2_1 gc21;
            memcpy(&gc21, base + ti->offset, sizeof(gc21));
            if (gc21.gc_tcc_size > 0u && gc21.gc_num_tccs > 0u) {
                uint32_t per_tcc_bytes = (gc21.gc_tcc_size < 65536u)
                                             ? (gc21.gc_tcc_size * 1024u)
                                             : gc21.gc_tcc_size;
                l2_bytes = per_tcc_bytes * gc21.gc_num_tccs;
            }
        }
    } else if (ghdr.version_major == 1u) {
        if (tbl_size < sizeof(struct gc_info_v1_0_local)) {
            RDNA4_WARN("GC table v1.%u too small (%u bytes)", ghdr.version_minor, tbl_size);
            return;
        }
        struct gc_info_v1_0_local gc10;
        memcpy(&gc10, base + ti->offset, sizeof(gc10));
        num_se        = gc10.gc_num_se;
        num_sh_per_se = gc10.gc_num_sa_per_se;
        num_cu_per_sh = (gc10.gc_num_wgp0_per_sa + gc10.gc_num_wgp1_per_sa) * 2u;
        num_rb_per_se = gc10.gc_num_rb_per_se;
        max_waves     = gc10.gc_max_waves_per_simd;
        num_gprs      = gc10.gc_num_gprs;

        if (ghdr.version_minor == 4u && tbl_size >= sizeof(struct gc_info_v1_4_local)) {
            struct gc_info_v1_4_local gc14;
            memcpy(&gc14, base + ti->offset, sizeof(gc14));
            uint32_t wgps_sa = gc14.gc_num_rwgp0_per_sa + gc14.gc_num_rwgp1_per_sa +
                               gc14.gc_num_twgp0_per_sa + gc14.gc_num_twgp1_per_sa;
            uint32_t wgps_sa1 = gc14.gc_num_rwgp0_per_sa1 + gc14.gc_num_rwgp1_per_sa1 +
                                gc14.gc_num_twgp0_per_sa1 + gc14.gc_num_twgp1_per_sa1;
            num_cu_per_sh = 2u * RDNA4_MAX(wgps_sa, wgps_sa1);
        } else if (ghdr.version_minor >= 3u && tbl_size >= sizeof(struct rdna4_gc_info_v1_3)) {
            struct rdna4_gc_info_v1_3 gc13;
            memcpy(&gc13, base + ti->offset, sizeof(gc13));
            /*
             * Per upstream Linux kfd_crat.c:1503-1515, gc_gl2c_per_gpu is ALREADY
             * the total GPU L2 cache size in KiB (4096 KiB = 4 MiB on Navi 44).
             * Do NOT multiply by gc_num_gl2c (which inflated 4 MiB -> 16 MiB).
             * Fall back to gc_tcc_size (also total KiB per kfd_crat.c:1572-1573)
             * only if gc_gl2c_per_gpu is 0.
             */
            uint32_t raw_l2 = (gc13.gc_gl2c_per_gpu > 0u) ? gc13.gc_gl2c_per_gpu
                                                          : gc13.gc_tcc_size;
            if (raw_l2 > 0u) {
                l2_bytes = (raw_l2 < 65536u) ? (raw_l2 * 1024u) : raw_l2;
            }
            RDNA4_INFO("GC table v%u.%u: SE=%u SA/SE=%u CU/SH=%u gl2c=%u gl2c_per_gpu=%u tcc_size=%u -> L2=%u KiB",
                       ghdr.version_major, ghdr.version_minor,
                       num_se, num_sh_per_se, num_cu_per_sh,
                       gc13.gc_num_gl2c, gc13.gc_gl2c_per_gpu, gc13.gc_tcc_size,
                       l2_bytes / 1024u);
            if (ghdr.version_minor == 5u && tbl_size >= sizeof(struct gc_info_v1_5_local)) {
                struct gc_info_v1_5_local gc15;
                memcpy(&gc15, base + ti->offset, sizeof(gc15));
                uint32_t wgps_sa  = gc10.gc_num_wgp0_per_sa + gc10.gc_num_wgp1_per_sa;
                uint32_t wgps_sa1 = gc15.gc_num_wgp0_per_sa1 + gc15.gc_num_wgp1_per_sa1;
                num_cu_per_sh = RDNA4_MAX(wgps_sa, wgps_sa1);
            }
        }
    } else {
        RDNA4_WARN("Unsupported GC table version %u.%u (size=%u)",
                   ghdr.version_major, ghdr.version_minor, tbl_size);
        return;
    }

    if (num_se > 0) {
        adev->hw_info.num_se = num_se;
    }
    if (num_sh_per_se > 0) {
        adev->hw_info.num_sh_per_se = num_sh_per_se;
    }
    if (num_cu_per_sh > 0) {
        adev->hw_info.num_cu_per_sh = num_cu_per_sh;
    }
    if (num_se > 0 && num_sh_per_se > 0 && num_cu_per_sh > 0) {
        adev->hw_info.num_active_cu = num_se * num_sh_per_se * num_cu_per_sh;
        uint32_t cu_mask = (num_cu_per_sh >= 32u) ? 0xFFFFFFFFu : ((1u << num_cu_per_sh) - 1u);
        uint32_t se_lim  = RDNA4_MIN(num_se, 4u);
        uint32_t sh_lim  = RDNA4_MIN(num_sh_per_se, 4u);
        for (uint32_t se = 0; se < se_lim; ++se) {
            for (uint32_t sh = 0; sh < sh_lim; ++sh) {
                adev->hw_info.cu_bitmap[se][sh] = cu_mask;
            }
        }
    }
    if (num_se > 0 && num_rb_per_se > 0) {
        uint32_t total_rb = num_se * num_rb_per_se;
        adev->hw_info.num_rb_pipes = total_rb;
        adev->hw_info.enabled_rb_pipes_mask =
            (total_rb >= 32u) ? 0xFFFFFFFFu : ((1u << total_rb) - 1u);
    }
    if (max_waves > 0) {
        adev->hw_info.max_wave64_per_simd = max_waves;
    }
    if (num_gprs > 0) {
        adev->hw_info.num_physical_wave64_vgprs_per_simd = num_gprs;
    }
    if (l2_bytes > 0) {
        adev->hw_info.l2_cache_size_bytes = l2_bytes;
    }
}

static void parse_mall_table(struct rdna4_device *adev,
                             const uint8_t *base,
                             uint32_t avail_size,
                             const struct rdna4_table_info *ti)
{
    /* Per amdgpu_discovery.c:691-699, skip checksum validation on MALL_INFO */
    if (!discovery_validate_table_bytes(base, avail_size, ti->offset,
                                        static_cast<uint32_t>(sizeof(struct rdna4_mall_info_v2_0)),
                                        ti->checksum, false, "MALL_INFO")) {
        return;
    }

    struct rdna4_mall_info_v2_0 mall;
    memcpy(&mall, base + ti->offset, sizeof(mall));
    if (mall.header.table_id != RDNA4_MALL_INFO_TABLE_ID) {
        RDNA4_WARN("Unexpected MALL table_id 0x%08x", mall.header.table_id);
        return;
    }

    uint32_t umc_count = 0;
    for (uint32_t i = 0; i < RDNA4_MAX_INSTANCES; ++i) {
        if (adev->ip_versions[RDNA4_UMC_HWIP][i] != 0) {
            umc_count++;
        }
    }

    uint32_t mall_bytes = 0;
    if (mall.mall_size_per_umc > 0) {
        if (umc_count > 0) {
            mall_bytes = mall.mall_size_per_umc * umc_count;
        } else if (mall.mall_size_per_umc >= (16u << 20)) {
            mall_bytes = mall.mall_size_per_umc;
        } else {
            /* Navi 44 has 8 UMC channels (128-bit GDDR6 -> 32 MiB Infinity Cache) */
            mall_bytes = mall.mall_size_per_umc * 8u;
        }
    }

    if (mall_bytes > 0) {
        adev->hw_info.mall_size_bytes = mall_bytes;
    }
}

static void parse_harvest_table(struct rdna4_device *adev,
                                const uint8_t *base,
                                uint32_t avail_size,
                                const struct rdna4_table_info *ti)
{
    if (ti->offset == 0u ||
        static_cast<uint32_t>(ti->offset) + sizeof(struct rdna4_harvest_info_header) > avail_size) {
        return;
    }

    /* Per amdgpu_discovery.c:678, HARVEST_INFO checksum covers sizeof(harvest_table) */
    uint32_t tbl_size = static_cast<uint32_t>(sizeof(struct rdna4_harvest_table));
    if (static_cast<uint32_t>(ti->offset) + tbl_size > avail_size) {
        tbl_size = ti->size;
    }
    if (!discovery_validate_table_bytes(base, avail_size, ti->offset, tbl_size,
                                        ti->checksum, true, "HARVEST_INFO")) {
        return;
    }
    if (tbl_size < sizeof(struct rdna4_harvest_info_header)) {
        return;
    }

    struct rdna4_harvest_info_header hhdr;
    memcpy(&hhdr, base + ti->offset, sizeof(hhdr));
    if (hhdr.signature != RDNA4_HARVEST_TABLE_SIGNATURE) {
        RDNA4_WARN("Unexpected HARVEST signature 0x%08x", hhdr.signature);
        return;
    }

    uint32_t list_bytes = tbl_size - static_cast<uint32_t>(sizeof(struct rdna4_harvest_info_header));
    uint32_t max_entries = RDNA4_MIN(list_bytes / static_cast<uint32_t>(sizeof(struct rdna4_harvest_info)), 32u);

    for (uint32_t i = 0; i < max_entries; ++i) {
        struct rdna4_harvest_info entry;
        uint32_t entry_off = static_cast<uint32_t>(ti->offset) +
                             static_cast<uint32_t>(sizeof(struct rdna4_harvest_info_header)) +
                             i * static_cast<uint32_t>(sizeof(struct rdna4_harvest_info));
        memcpy(&entry, base + entry_off, sizeof(entry));
        if (entry.hw_id == 0) {
            break;
        }
        enum rdna4_hwip hwip = discovery_hwid_to_hwip(entry.hw_id);
        if (hwip != static_cast<enum rdna4_hwip>(0) &&
            hwip < RDNA4_MAX_HWIP &&
            entry.number_instance < RDNA4_MAX_INSTANCES) {
            RDNA4_INFO("Harvested IP block: HWID=%u inst=%u",
                       entry.hw_id, entry.number_instance);
            adev->ip_versions[hwip][entry.number_instance] = 0;
        }
    }
}

} /* anonymous namespace */

extern "C" {

uint32_t rdna4_ip_version(const struct rdna4_device *adev, enum rdna4_hwip hwip, uint32_t inst)
{
    if (!adev ||
        static_cast<uint32_t>(hwip) >= static_cast<uint32_t>(RDNA4_MAX_HWIP) ||
        inst >= RDNA4_MAX_INSTANCES) {
        return 0;
    }
    return adev->ip_versions[hwip][inst];
}

int rdna4_discovery_init(struct rdna4_device *adev)
{
    if (!adev) {
        return RDNA4_ERR_INVAL;
    }
    if (!rdna4_pci_check_alive(adev)) {
        return RDNA4_ERR_NODEV;
    }

    /* Poll MP0_SMN_C2PMSG_33 bit 31 up to 2 s for IFWI TMR readiness
     * (critical on Thunderbolt / USB4 eGPU hotplug; amdgpu_discovery.c:323-328). */
    for (uint32_t i = 0; i < 2000u; ++i) {
        uint32_t msg = rdna4_rreg32(adev, RDNA4_MM_MP0_SMN_C2PMSG_33);
        if (RDNA4_UNLIKELY(msg == 0xFFFFFFFFu) && !rdna4_pci_check_alive(adev)) {
            return RDNA4_ERR_NODEV;
        }
        if ((msg & 0x80000000u) != 0u) {
            break;
        }
        /* Virtual Navi 44 simulator initializes C2PMSG_33 non-zero (0x10000001) */
        if (adev->is_simulated && msg != 0u) {
            break;
        }
        rdna4_msleep(1u);
    }

    const uint64_t vram_size = rdna4_nbif_get_vram_size(adev);
    if (vram_size < static_cast<uint64_t>(RDNA4_DISCOVERY_TMR_OFFSET) + RDNA4_DISCOVERY_TMR_SIZE) {
        RDNA4_ERR("VRAM size too small for IP Discovery TMR (0x%llx bytes)",
                  static_cast<unsigned long long>(vram_size));
        return RDNA4_ERR_IO;
    }

    const uint64_t tmr_offset = vram_size - RDNA4_DISCOVERY_TMR_OFFSET;

    /* Heap-allocate 10 KiB TMR buffer (never place on XNU's 16 KB kernel stack!) */
    auto *tmr_buf = static_cast<uint8_t *>(rdna4_zalloc(RDNA4_DISCOVERY_TMR_SIZE));
    if (!tmr_buf) {
        return RDNA4_ERR_NOMEM;
    }

    int rc = rdna4_nbif_read_vram_indirect(adev, tmr_offset, tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("Failed to read IP Discovery TMR at VRAM 0x%llx (rc=%d)",
                  static_cast<unsigned long long>(tmr_offset), rc);
        rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
        return rc;
    }

    /* Locate binary_header (offset 0 in VRAM TMR, or after 256B PSP header if present) */
    uint32_t hdr_off = 0;
    uint32_t sig0 = 0;
    memcpy(&sig0, tmr_buf, sizeof(sig0));
    if (sig0 != RDNA4_BINARY_SIGNATURE) {
        uint32_t sig_psp = 0;
        memcpy(&sig_psp, tmr_buf + RDNA4_PSP_HEADER_SIZE, sizeof(sig_psp));
        if (sig_psp == RDNA4_BINARY_SIGNATURE) {
            hdr_off = RDNA4_PSP_HEADER_SIZE;
        } else {
            RDNA4_ERR("IP Discovery binary signature invalid: 0x%08x (expected 0x%08x)",
                      sig0, RDNA4_BINARY_SIGNATURE);
            rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
            return RDNA4_ERR_IO;
        }
    }

    const uint8_t *base = tmr_buf + hdr_off;
    const uint32_t avail_size = RDNA4_DISCOVERY_TMR_SIZE - hdr_off;

    struct rdna4_binary_header_v2 bhdr_common;
    memcpy(&bhdr_common, base, sizeof(bhdr_common));

    if (bhdr_common.binary_size < sizeof(struct rdna4_binary_header_v2) ||
        bhdr_common.binary_size > avail_size) {
        RDNA4_ERR("IP Discovery binary_size invalid: %u (avail=%u)",
                  bhdr_common.binary_size, avail_size);
        rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
        return RDNA4_ERR_IO;
    }

    const uint32_t csum_start = static_cast<uint32_t>(offsetof(struct rdna4_binary_header, binary_size));
    const uint16_t calc_csum = discovery_calc_checksum(base + csum_start,
                                                       bhdr_common.binary_size - csum_start);
    if (calc_csum != bhdr_common.binary_checksum) {
        RDNA4_ERR("IP Discovery binary checksum mismatch (got=0x%04x expected=0x%04x)",
                  calc_csum, bhdr_common.binary_checksum);
        rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
        return RDNA4_ERR_IO;
    }

    memset(adev->ip_versions, 0, sizeof(adev->ip_versions));
    memset(adev->reg_offset, 0, sizeof(adev->reg_offset));
    adev->discovery_valid = false;

    /* 1. IP Discovery Table (mandatory) */
    struct rdna4_table_info t_ip;
    if (!discovery_get_table(base, avail_size, bhdr_common.version_major,
                             RDNA4_TABLE_IP_DISCOVERY, &t_ip)) {
        RDNA4_ERR("IP Discovery directory missing IP_DISCOVERY entry");
        rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
        return RDNA4_ERR_IO;
    }

    rc = parse_ip_table(adev, base, avail_size, &t_ip);
    if (rc != RDNA4_OK) {
        rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
        return rc;
    }

    /* 2. Harvest Info Table (applied before MALL/GC summaries so harvested blocks are excluded) */
    struct rdna4_table_info t_harv;
    if (discovery_get_table(base, avail_size, bhdr_common.version_major,
                            RDNA4_TABLE_HARVEST_INFO, &t_harv)) {
        parse_harvest_table(adev, base, avail_size, &t_harv);
    }

    /* 3. GC Info Table */
    struct rdna4_table_info t_gc;
    if (discovery_get_table(base, avail_size, bhdr_common.version_major,
                            RDNA4_TABLE_GC, &t_gc)) {
        parse_gc_table(adev, base, avail_size, &t_gc);
    }

    /* 4. MALL Info Table (Infinity Cache) */
    struct rdna4_table_info t_mall;
    if (discovery_get_table(base, avail_size, bhdr_common.version_major,
                            RDNA4_TABLE_MALL_INFO, &t_mall)) {
        parse_mall_table(adev, base, avail_size, &t_mall);
    }

    /* Cache discovered IP versions into hw_info */
    adev->hw_info.ip_gc_ver    = rdna4_ip_version(adev, RDNA4_GC_HWIP, 0);
    adev->hw_info.ip_sdma_ver  = rdna4_ip_version(adev, RDNA4_SDMA0_HWIP, 0);
    adev->hw_info.ip_psp_ver   = rdna4_ip_version(adev, RDNA4_MP0_HWIP, 0);
    adev->hw_info.ip_smu_ver   = rdna4_ip_version(adev, RDNA4_MP1_HWIP, 0);
    adev->hw_info.ip_dcn_ver   = rdna4_ip_version(adev, RDNA4_DCE_HWIP, 0);
    adev->hw_info.ip_vcn_ver   = rdna4_ip_version(adev, RDNA4_VCN_HWIP, 0);
    adev->hw_info.ip_mmhub_ver = rdna4_ip_version(adev, RDNA4_MMHUB_HWIP, 0);
    adev->hw_info.ip_ih_ver    = rdna4_ip_version(adev, RDNA4_OSSSYS_HWIP, 0);

    adev->discovery_valid = true;

    RDNA4_INFO("IP Discovery v%u.%u OK: GC=%u.%u.%u SDMA=%u.%u.%u PSP=%u.%u.%u SMU=%u.%u.%u DCN=%u.%u.%u IH=%u.%u.%u MALL=%uMiB CUs=%u",
               bhdr_common.version_major, bhdr_common.version_minor,
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_gc_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_gc_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_gc_ver),
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_sdma_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_sdma_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_sdma_ver),
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_psp_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_psp_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_psp_ver),
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_smu_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_smu_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_smu_ver),
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_dcn_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_dcn_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_dcn_ver),
               RDNA4_IP_VERSION_MAJ(adev->hw_info.ip_ih_ver),
               RDNA4_IP_VERSION_MIN(adev->hw_info.ip_ih_ver),
               RDNA4_IP_VERSION_REV(adev->hw_info.ip_ih_ver),
               adev->hw_info.mall_size_bytes >> 20,
               adev->hw_info.num_active_cu);

    RDNA4_INFO("IP Discovery bases (BAR5 direct limit=0x%llx dw): "
               "NBIO=[0x%x,0x%x,0x%x,0x%x] MMHUB=[0x%x,0x%x] MP0=[0x%x,0x%x] MP1=[0x%x,0x%x]",
               static_cast<unsigned long long>(adev->bar5_size / 4ULL),
               adev->reg_offset[RDNA4_NBIO_HWIP][0][0],
               adev->reg_offset[RDNA4_NBIO_HWIP][0][1],
               adev->reg_offset[RDNA4_NBIO_HWIP][0][2],
               adev->reg_offset[RDNA4_NBIO_HWIP][0][3],
               adev->reg_offset[RDNA4_MMHUB_HWIP][0][0],
               adev->reg_offset[RDNA4_MMHUB_HWIP][0][1],
               adev->reg_offset[RDNA4_MP0_HWIP][0][0],
               adev->reg_offset[RDNA4_MP0_HWIP][0][1],
               adev->reg_offset[RDNA4_MP1_HWIP][0][0],
               adev->reg_offset[RDNA4_MP1_HWIP][0][1]);
    RDNA4_INFO("IP Discovery bases (engines): "
               "GC=[0x%x,0x%x,0x%x,0x%x] SDMA0=[0x%x,0x%x] OSSSYS=[0x%x,0x%x] DCE=[0x%x,0x%x]",
               adev->reg_offset[RDNA4_GC_HWIP][0][0],
               adev->reg_offset[RDNA4_GC_HWIP][0][1],
               adev->reg_offset[RDNA4_GC_HWIP][0][2],
               adev->reg_offset[RDNA4_GC_HWIP][0][3],
               adev->reg_offset[RDNA4_SDMA0_HWIP][0][0],
               adev->reg_offset[RDNA4_SDMA0_HWIP][0][1],
               adev->reg_offset[RDNA4_OSSSYS_HWIP][0][0],
               adev->reg_offset[RDNA4_OSSSYS_HWIP][0][1],
               adev->reg_offset[RDNA4_DCE_HWIP][0][0],
               adev->reg_offset[RDNA4_DCE_HWIP][0][1]);

    rdna4_free(tmr_buf, RDNA4_DISCOVERY_TMR_SIZE);
    return RDNA4_OK;
}

} /* extern "C" */
