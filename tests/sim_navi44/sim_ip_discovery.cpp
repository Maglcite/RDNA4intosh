/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Binary IP Discovery v4 + GC v2.1 + MALL v2.0 + Harvest + MemReserved
 * table generator for Virtual Navi 44 (RX 9060 XT 16GB).
 */

#include "sim_navi44.h"

#include <cstring>
#include <vector>

namespace rdna4 {

namespace {

uint16_t compute_byte_checksum(const uint8_t *data, size_t len) {
    uint16_t sum = 0u;
    for (size_t i = 0; i < len; ++i) {
        sum = static_cast<uint16_t>(sum + data[i]);
    }
    return sum;
}

void append_bytes(std::vector<uint8_t> &buf, const void *src, size_t len) {
    const auto *p = static_cast<const uint8_t *>(src);
    buf.insert(buf.end(), p, p + len);
}

void align_buf(std::vector<uint8_t> &buf, size_t alignment) {
    while ((buf.size() % alignment) != 0u) {
        buf.push_back(0u);
    }
}

void append_ip_v4(std::vector<uint8_t> &buf,
                  uint16_t hw_id,
                  uint8_t instance,
                  uint8_t major,
                  uint8_t minor,
                  uint8_t rev,
                  std::initializer_list<uint32_t> bases) {
    struct rdna4_ip_v4_hdr hdr{};
    hdr.hw_id                = hw_id;
    hdr.instance_number      = instance;
    hdr.num_base_address     = static_cast<uint8_t>(bases.size());
    hdr.major                = major;
    hdr.minor                = minor;
    hdr.revision             = rev;
    hdr.sub_revision_variant = 0u;
    append_bytes(buf, &hdr, sizeof(hdr));
    for (uint32_t base : bases) {
        append_bytes(buf, &base, sizeof(base));
    }
}

} /* namespace */

void SimNavi44::build_ip_discovery_tmr() {
    std::vector<uint8_t> bin;
    bin.reserve(RDNA4_DISCOVERY_TMR_SIZE);

    /* Reserve space for rdna4_binary_header at offset 0 */
    struct rdna4_binary_header bhdr{};
    bhdr.binary_signature = RDNA4_BINARY_SIGNATURE;
    bhdr.version_major    = 1u;
    bhdr.version_minor    = 0u;
    append_bytes(bin, &bhdr, sizeof(bhdr));
    align_buf(bin, 16u);

    /* ---------------------------------------------------------------------
     * Table 0: IP_DISCOVERY (v4, 1 die, 11 Navi 44 IP blocks)
     * Note: die_info[0].die_offset is an offset from binary_header start
     *       (matching Linux amdgpu_discovery.c).
     * --------------------------------------------------------------------- */
    const uint16_t ip_tbl_off = static_cast<uint16_t>(bin.size());

    struct rdna4_ip_discovery_header ihdr{};
    ihdr.signature             = RDNA4_DISCOVERY_TABLE_SIGNATURE;
    ihdr.version               = 4u;
    ihdr.id                    = 0x4E415634u; /* "NAV4" */
    ihdr.num_dies              = 1u;
    ihdr.die_info[0].die_id    = 0u;
    ihdr.die_info[0].die_offset = static_cast<uint16_t>(ip_tbl_off + sizeof(ihdr));
    ihdr.flags.v4.base_addr_64_bit = 0u;
    ihdr.flags.v4.reserved     = 0u;
    ihdr.flags.v4.reserved2    = 0u;
    append_bytes(bin, &ihdr, sizeof(ihdr));

    struct rdna4_die_header dhdr{};
    dhdr.die_id  = 0u;
    dhdr.num_ips = 11u;
    append_bytes(bin, &dhdr, sizeof(dhdr));

    /* Exact Navi 44 XT IP entries with non-overlapping BAR5 bases */
    append_ip_v4(bin, RDNA4_HWID_GC, 0u, 12u, 0u, 0u, {
        bar5_base::kGcSeg0, bar5_base::kGcSeg1, bar5_base::kGcSeg2,
        bar5_base::kGcSeg3, bar5_base::kGcSeg4
    });
    append_ip_v4(bin, RDNA4_HWID_SDMA0, 0u, 7u, 0u, 0u, {
        bar5_base::kSdma0Seg0, bar5_base::kSdma0Seg1
    });
    append_ip_v4(bin, RDNA4_HWID_MP0, 0u, 14u, 0u, 2u, {
        bar5_base::kMp0Seg0
    });
    append_ip_v4(bin, RDNA4_HWID_MP1, 0u, 14u, 0u, 2u, {
        bar5_base::kMp1Seg0, bar5_base::kMp1Seg1
    });
    /* Intentionally report DMU as 4.1.0 to verify driver's 4.1.0 -> 4.0.1 remap! */
    append_ip_v4(bin, RDNA4_HWID_DMU, 0u, 4u, 1u, 0u, {
        bar5_base::kDmuSeg0, bar5_base::kDmuSeg1,
        bar5_base::kDmuSeg2, bar5_base::kDmuSeg3
    });
    append_ip_v4(bin, RDNA4_HWID_MMHUB, 0u, 4u, 1u, 0u, {
        bar5_base::kMmhubSeg0
    });
    append_ip_v4(bin, RDNA4_HWID_OSSSYS, 0u, 7u, 0u, 0u, {
        bar5_base::kOsssysSeg0
    });
    append_ip_v4(bin, RDNA4_HWID_NBIF, 0u, 6u, 3u, 1u, {
        bar5_base::kNbifSeg0, bar5_base::kNbifSeg1, bar5_base::kNbifSeg2,
        bar5_base::kNbifSeg3, bar5_base::kNbifSeg4, bar5_base::kNbifSeg5
    });
    append_ip_v4(bin, RDNA4_HWID_HDP, 0u, 7u, 0u, 0u, {
        bar5_base::kHdpSeg0
    });
    append_ip_v4(bin, RDNA4_HWID_SMUIO, 0u, 14u, 0u, 2u, {
        bar5_base::kSmuioSeg0, bar5_base::kSmuioSeg1
    });
    append_ip_v4(bin, RDNA4_HWID_VCN, 0u, 5u, 0u, 0u, {
        bar5_base::kVcnSeg0, bar5_base::kVcnSeg1
    });

    const uint16_t ip_tbl_size = static_cast<uint16_t>(bin.size() - ip_tbl_off);
    /* Patch ihdr.size inside bin */
    std::memcpy(bin.data() + ip_tbl_off + offsetof(struct rdna4_ip_discovery_header, size),
                &ip_tbl_size, sizeof(ip_tbl_size));

    bhdr.table_list[RDNA4_TABLE_IP_DISCOVERY].offset   = ip_tbl_off;
    bhdr.table_list[RDNA4_TABLE_IP_DISCOVERY].size     = ip_tbl_size;
    bhdr.table_list[RDNA4_TABLE_IP_DISCOVERY].checksum =
        compute_byte_checksum(bin.data() + ip_tbl_off, ip_tbl_size);

    align_buf(bin, 16u);

    /* ---------------------------------------------------------------------
     * Table 1: GC Info v2.1 (Navi 44 XT: 2 SE, 2 SH/SE, 8 CU/SH = 32 CUs,
     *          4 RB/SE = 8 RBs / 64 ROPs, 8 TCC * 512 KiB = 4 MiB L2)
     * --------------------------------------------------------------------- */
    const uint16_t gc_tbl_off = static_cast<uint16_t>(bin.size());

    struct rdna4_gc_info_v2_1 gc_info{};
    gc_info.header.table_id               = RDNA4_GC_TABLE_ID;
    gc_info.header.version_major          = 2u;
    gc_info.header.version_minor          = 1u;
    gc_info.header.size                   = sizeof(gc_info);
    gc_info.gc_num_se                     = 2u;
    gc_info.gc_num_cu_per_sh              = 8u;
    gc_info.gc_num_sh_per_se              = 2u;
    gc_info.gc_num_rb_per_se              = 4u;
    gc_info.gc_num_tccs                   = 8u;
    gc_info.gc_num_gprs                   = 256u;
    gc_info.gc_num_max_gs_thds            = 16u;
    gc_info.gc_gs_table_depth             = 32u;
    gc_info.gc_gsprim_buff_depth          = 1792u;
    gc_info.gc_parameter_cache_depth      = 32u;
    gc_info.gc_double_offchip_lds_buffer  = 1u;
    gc_info.gc_wave_size                  = 32u;
    gc_info.gc_max_waves_per_simd         = 16u;
    gc_info.gc_max_scratch_slots_per_cu   = 32u;
    gc_info.gc_lds_size                   = 64u;
    gc_info.gc_num_sc_per_se              = 2u;
    gc_info.gc_num_packer_per_sc          = 2u;
    gc_info.gc_num_tcp_per_sh             = 8u;
    gc_info.gc_tcp_size_per_cu            = 32u;
    gc_info.gc_num_sdp_interface          = 16u;
    gc_info.gc_num_cu_per_sqc             = 2u;
    gc_info.gc_instruction_cache_size_per_sqc = 32u;
    gc_info.gc_scalar_data_cache_size_per_sqc = 16u;
    gc_info.gc_tcc_size                   = 512u;

    append_bytes(bin, &gc_info, sizeof(gc_info));
    bhdr.table_list[RDNA4_TABLE_GC].offset   = gc_tbl_off;
    bhdr.table_list[RDNA4_TABLE_GC].size     = static_cast<uint16_t>(sizeof(gc_info));
    bhdr.table_list[RDNA4_TABLE_GC].checksum =
        compute_byte_checksum(bin.data() + gc_tbl_off, sizeof(gc_info));

    align_buf(bin, 16u);

    /* ---------------------------------------------------------------------
     * Table 2: HARVEST_INFO (0 harvested blocks on full Navi 44 XT die)
     * --------------------------------------------------------------------- */
    const uint16_t harv_tbl_off = static_cast<uint16_t>(bin.size());

    struct rdna4_harvest_table harv{};
    harv.header.signature = RDNA4_HARVEST_TABLE_SIGNATURE;
    harv.header.version   = 1u;
    append_bytes(bin, &harv, sizeof(harv));

    bhdr.table_list[RDNA4_TABLE_HARVEST_INFO].offset   = harv_tbl_off;
    bhdr.table_list[RDNA4_TABLE_HARVEST_INFO].size     = static_cast<uint16_t>(sizeof(harv));
    bhdr.table_list[RDNA4_TABLE_HARVEST_INFO].checksum =
        compute_byte_checksum(bin.data() + harv_tbl_off, sizeof(harv));

    align_buf(bin, 16u);

    /* ---------------------------------------------------------------------
     * Table 4: MALL_INFO v2.0 (32 MiB Infinity Cache: 8 UMC * 4 MiB)
     * --------------------------------------------------------------------- */
    const uint16_t mall_tbl_off = static_cast<uint16_t>(bin.size());

    struct rdna4_mall_info_v2_0 mall{};
    mall.header.table_id      = RDNA4_MALL_INFO_TABLE_ID;
    mall.header.version_major = 2u;
    mall.header.version_minor = 0u;
    mall.header.size_bytes    = sizeof(mall);
    mall.mall_size_per_umc    = 4u * 1024u * 1024u; /* 4 MiB/UMC * 8 UMC = 32 MiB */
    mall.reserved[0]          = 8u;                 /* 8 UMC channels (128-bit GDDR6) */

    append_bytes(bin, &mall, sizeof(mall));
    bhdr.table_list[RDNA4_TABLE_MALL_INFO].offset   = mall_tbl_off;
    bhdr.table_list[RDNA4_TABLE_MALL_INFO].size     = static_cast<uint16_t>(sizeof(mall));
    bhdr.table_list[RDNA4_TABLE_MALL_INFO].checksum =
        compute_byte_checksum(bin.data() + mall_tbl_off, sizeof(mall));

    align_buf(bin, 16u);

    /* ---------------------------------------------------------------------
     * Table 6: MEM_RESERVED_INFO (top 64 KiB Discovery TMR)
     * --------------------------------------------------------------------- */
    const uint16_t rsv_tbl_off = static_cast<uint16_t>(bin.size());

    struct rdna4_mem_reserved_info_table_v1_0 rsv{};
    rsv.header.signature = RDNA4_MEM_RSV_TABLE_SIGNATURE;
    rsv.header.version   = RDNA4_MEM_RSV_TABLE_VERSION;
    rsv.header.size      = sizeof(rsv);
    rsv.list_num         = 1u;
    rsv.list[0].reserved_region_id    = 0u;
    rsv.list[0].reserved_region_start = cfg_.vram_size - RDNA4_DISCOVERY_TMR_OFFSET;
    rsv.list[0].reserved_region_size  = RDNA4_DISCOVERY_TMR_OFFSET;

    append_bytes(bin, &rsv, sizeof(rsv));
    bhdr.table_list[RDNA4_TABLE_MEM_RESERVED_INFO].offset   = rsv_tbl_off;
    bhdr.table_list[RDNA4_TABLE_MEM_RESERVED_INFO].size     = static_cast<uint16_t>(sizeof(rsv));
    bhdr.table_list[RDNA4_TABLE_MEM_RESERVED_INFO].checksum =
        compute_byte_checksum(bin.data() + rsv_tbl_off, sizeof(rsv));

    /* Finalize binary header size & whole-binary checksum (after binary_checksum) */
    bhdr.binary_size = static_cast<uint16_t>(bin.size());
    std::memcpy(bin.data(), &bhdr, sizeof(bhdr));

    const size_t csum_start = offsetof(struct rdna4_binary_header, binary_checksum) +
                              sizeof(bhdr.binary_checksum);
    bhdr.binary_checksum = compute_byte_checksum(bin.data() + csum_start,
                                                 bin.size() - csum_start);
    std::memcpy(bin.data(), &bhdr, sizeof(bhdr));

    /* Write binary table into sparse VRAM at VRAM_SIZE - 64 KiB */
    const uint64_t tmr_offset = cfg_.vram_size - RDNA4_DISCOVERY_TMR_OFFSET;
    vram_write(tmr_offset, bin.data(), bin.size());
}

} /* namespace rdna4 */
