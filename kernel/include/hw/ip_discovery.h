/*
 * SPDX-License-Identifier: MIT
 *
 * AMD IP Discovery binary table definitions for Navi 44 / Navi 48 (RDNA 4 / SOC24).
 * Derived from upstream Linux drivers/gpu/drm/amd/include/discovery.h,
 * soc15_hw_ip.h, and amdgpu_discovery.h (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_IP_DISCOVERY_H
#define RDNA4_HW_IP_DISCOVERY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* IP Discovery table placement inside VRAM top-of-memory TMR */
#define RDNA4_DISCOVERY_TMR_SIZE           (10u << 10)   /* 10 KiB */
#define RDNA4_DISCOVERY_TMR_SIZE_SRIOV     (16u << 10)   /* 16 KiB */
#define RDNA4_DISCOVERY_TMR_OFFSET         (64u << 10)   /* VRAM_SIZE - 64 KiB */

/* Early bootstrap MMIO registers (dword offsets, consistent across SOCs) */
#define RDNA4_MM_MM_INDEX                  0x0000u
#define RDNA4_MM_MM_DATA                   0x0001u
#define RDNA4_MM_MM_INDEX_HI               0x0006u
#define RDNA4_MM_RCC_CONFIG_MEMSIZE        0x0DE3u
#define RDNA4_MM_MP0_SMN_C2PMSG_33         0x16061u
#define RDNA4_MM_IP_DISCOVERY_VERSION      0x16A00u

/* IP Discovery binary signatures and table IDs */
#define RDNA4_PSP_HEADER_SIZE              256u
#define RDNA4_BINARY_SIGNATURE             0x28211407u
#define RDNA4_DISCOVERY_TABLE_SIGNATURE    0x53445049u   /* "IPDS" */
#define RDNA4_GC_TABLE_ID                  0x00004347u   /* "GC"   */
#define RDNA4_HARVEST_TABLE_SIGNATURE      0x56524148u   /* "HARV" */
#define RDNA4_VCN_INFO_TABLE_ID            0x004E4356u   /* "VCN"  */
#define RDNA4_MALL_INFO_TABLE_ID           0x4C4C414Du   /* "MALL" */
#define RDNA4_NPS_INFO_TABLE_ID            0x0053504Eu   /* "NPS"  */
#define RDNA4_MEM_RSV_TABLE_SIGNATURE      0x0049524Du   /* "MRI"  */
#define RDNA4_MEM_RSV_TABLE_VERSION        0x01u
#define RDNA4_MAX_MEM_REGION_NUM           16u

/* Helper to encode/decode IP version triplets (major, minor, revision) */
#define RDNA4_IP_VERSION(maj, min, rev)    (((uint32_t)(maj) << 16) | ((uint32_t)(min) << 8) | (uint32_t)(rev))
#define RDNA4_IP_VERSION_MAJ(v)            (((uint32_t)(v) >> 16) & 0xFFu)
#define RDNA4_IP_VERSION_MIN(v)            (((uint32_t)(v) >> 8)  & 0xFFu)
#define RDNA4_IP_VERSION_REV(v)            ((uint32_t)(v) & 0xFFu)

/* Hardware IP identifiers (HW_ID) encoded in IP Discovery tables */
enum rdna4_hw_id {
    RDNA4_HWID_MP1         = 1,
    RDNA4_HWID_MP2         = 2,
    RDNA4_HWID_THM         = 3,
    RDNA4_HWID_SMUIO       = 4,
    RDNA4_HWID_FUSE        = 5,
    RDNA4_HWID_CLKA        = 6,
    RDNA4_HWID_PWR         = 10,
    RDNA4_HWID_GC          = 11,
    RDNA4_HWID_UVD         = 12,
    RDNA4_HWID_VCN         = 12,
    RDNA4_HWID_AUDIO_AZ    = 13,
    RDNA4_HWID_ACP         = 14,
    RDNA4_HWID_DCI         = 15,
    RDNA4_HWID_DCO         = 16,
    RDNA4_HWID_XDMA        = 17,
    RDNA4_HWID_DCEAZ       = 18,
    RDNA4_HWID_SDPMUX      = 19,
    RDNA4_HWID_NTB         = 20,
    RDNA4_HWID_VPE         = 21,
    RDNA4_HWID_UMSCH       = 22,
    RDNA4_HWID_IOHC        = 24,
    RDNA4_HWID_L2IMU       = 28,
    RDNA4_HWID_VCE         = 32,
    RDNA4_HWID_MMHUB       = 34,
    RDNA4_HWID_ATHUB       = 35,
    RDNA4_HWID_DBGU_NBIO   = 36,
    RDNA4_HWID_DFX         = 37,
    RDNA4_HWID_DBGU0       = 38,
    RDNA4_HWID_DBGU1       = 39,
    RDNA4_HWID_OSSSYS      = 40,
    RDNA4_HWID_HDP         = 41,
    RDNA4_HWID_SDMA0       = 42,
    RDNA4_HWID_SDMA1       = 43,
    RDNA4_HWID_ISP         = 44,
    RDNA4_HWID_DBGU_IO     = 45,
    RDNA4_HWID_DF          = 46,
    RDNA4_HWID_CLKB        = 47,
    RDNA4_HWID_FCH         = 48,
    RDNA4_HWID_DFX_DAP     = 49,
    RDNA4_HWID_SDMA2       = 68,
    RDNA4_HWID_SDMA3       = 69,
    RDNA4_HWID_PCIE        = 70,
    RDNA4_HWID_PCS         = 80,
    RDNA4_HWID_LSDMA       = 91,
    RDNA4_HWID_IOAGR       = 100,
    RDNA4_HWID_NBIF        = 108,
    RDNA4_HWID_IOAPIC      = 124,
    RDNA4_HWID_SYSTEMHUB   = 128,
    RDNA4_HWID_UMC         = 150,
    RDNA4_HWID_XGMI        = 200,
    RDNA4_HWID_MP0         = 255,
    RDNA4_HWID_DMU         = 271,
    RDNA4_HWID_DIO         = 272,
    RDNA4_HWID_DAZ         = 274,
    RDNA4_HWID_ATU         = 294,
    RDNA4_HWID_AIGC        = 295,
    RDNA4_HWID_MAX         = 300
};

/* Logical driver HWIP indices (matching Linux amd_hw_ip_block_type) */
enum rdna4_hwip {
    RDNA4_GC_HWIP = 1,
    RDNA4_HDP_HWIP,
    RDNA4_SDMA0_HWIP,
    RDNA4_SDMA1_HWIP,
    RDNA4_SDMA2_HWIP,
    RDNA4_SDMA3_HWIP,
    RDNA4_LSDMA_HWIP,
    RDNA4_MMHUB_HWIP,
    RDNA4_ATHUB_HWIP,
    RDNA4_NBIO_HWIP,
    RDNA4_MP0_HWIP,
    RDNA4_MP1_HWIP,
    RDNA4_UVD_HWIP,
    RDNA4_VCN_HWIP = RDNA4_UVD_HWIP,
    RDNA4_VCE_HWIP,
    RDNA4_DF_HWIP,
    RDNA4_DCE_HWIP,
    RDNA4_OSSSYS_HWIP,
    RDNA4_SMUIO_HWIP,
    RDNA4_PWR_HWIP,
    RDNA4_NBIF_HWIP,
    RDNA4_THM_HWIP,
    RDNA4_CLK_HWIP,
    RDNA4_UMC_HWIP,
    RDNA4_XGMI_HWIP,
    RDNA4_DCI_HWIP,
    RDNA4_PCIE_HWIP,
    RDNA4_VPE_HWIP,
    RDNA4_UMSCH_HWIP,
    RDNA4_ISP_HWIP,
    RDNA4_ATU_HWIP,
    RDNA4_MAX_HWIP
};

/* Discovery table directory indices */
enum rdna4_discovery_table_idx {
    RDNA4_TABLE_IP_DISCOVERY      = 0,
    RDNA4_TABLE_GC                = 1,
    RDNA4_TABLE_HARVEST_INFO      = 2,
    RDNA4_TABLE_VCN_INFO          = 3,
    RDNA4_TABLE_MALL_INFO         = 4,
    RDNA4_TABLE_NPS_INFO          = 5,
    RDNA4_TABLE_MEM_RESERVED_INFO = 6,
    RDNA4_TOTAL_TABLES            = 7
};

#pragma pack(push, 1)

struct rdna4_table_info {
    uint16_t offset;    /* Byte offset from binary_header start */
    uint16_t checksum;  /* Byte sum of the table */
    uint16_t size;      /* Table size in bytes */
    uint16_t padding;
};

struct rdna4_binary_header {
    uint32_t binary_signature;  /* RDNA4_BINARY_SIGNATURE (0x28211407) */
    uint16_t version_major;
    uint16_t version_minor;
    uint16_t binary_checksum;   /* Byte sum after binary_checksum */
    uint16_t binary_size;
    struct rdna4_table_info table_list[RDNA4_TOTAL_TABLES];
};

struct rdna4_binary_header_v2 {
    uint32_t binary_signature;
    uint16_t version_major;     /* 0x02 */
    uint16_t version_minor;
    uint16_t binary_checksum;
    uint16_t binary_size;
    uint16_t num_tables;
    uint16_t padding;
    /* Followed immediately by num_tables entries of struct rdna4_table_info */
};

struct rdna4_die_info {
    uint16_t die_id;
    uint16_t die_offset; /* Byte offset to rdna4_die_header */
};

struct rdna4_ip_discovery_header {
    uint32_t signature;     /* RDNA4_DISCOVERY_TABLE_SIGNATURE */
    uint16_t version;       /* 2, 3, or 4 (Navi 44 uses v4) */
    uint16_t size;
    uint32_t id;
    uint16_t num_dies;
    struct rdna4_die_info die_info[16];
    union {
        uint16_t padding[1]; /* version <= 3 */
        struct {             /* version == 4 */
            uint8_t base_addr_64_bit : 1;
            uint8_t reserved : 7;
            uint8_t reserved2;
        } v4;
    } flags;
};

struct rdna4_die_header {
    uint16_t die_id;
    uint16_t num_ips;
};

/* IP entry header (version 2): followed by num_base_address uint32_t dword bases */
struct rdna4_ip_v2_hdr {
    uint16_t hw_id;
    uint8_t  number_instance;
    uint8_t  num_base_address;
    uint8_t  major;
    uint8_t  minor;
    uint8_t  revision;
    uint8_t  harvest_and_reserved; /* bits [3:0] harvest, [7:4] reserved */
};

/* IP entry header (version 3): followed by num_base_address uint32_t dword bases */
struct rdna4_ip_v3_hdr {
    uint16_t hw_id;
    uint8_t  instance_number;
    uint8_t  num_base_address;
    uint8_t  major;
    uint8_t  minor;
    uint8_t  revision;
    uint8_t  sub_revision_variant; /* [3:0] sub_revision, [7:4] variant */
};

/* IP entry header (version 4): followed by num_base_address uint32_t or uint64_t bases */
struct rdna4_ip_v4_hdr {
    uint16_t hw_id;
    uint8_t  instance_number;
    uint8_t  num_base_address;
    uint8_t  major;
    uint8_t  minor;
    uint8_t  revision;
    uint8_t  sub_revision_variant; /* [3:0] sub_revision, [7:4] variant (little-endian) */
};

struct rdna4_gpu_info_header {
    uint32_t table_id;
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t size;
};

/* GC Info Table v2.1 (used on RDNA 3 / RDNA 4) */
struct rdna4_gc_info_v2_1 {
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
    /* Added in v2.1 */
    uint32_t gc_num_tcp_per_sh;
    uint32_t gc_tcp_size_per_cu;
    uint32_t gc_num_sdp_interface;
    uint32_t gc_num_cu_per_sqc;
    uint32_t gc_instruction_cache_size_per_sqc;
    uint32_t gc_scalar_data_cache_size_per_sqc;
    uint32_t gc_tcc_size;
};

/* GC Info Table v1.3 (RDNA 3/4 WGP-based topology table) */
struct rdna4_gc_info_v1_3 {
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
    uint32_t gc_tcp_size_per_cu;
    uint32_t gc_tcp_cache_line_size;
    uint32_t gc_instruction_cache_size_per_sqc;
    uint32_t gc_instruction_cache_line_size;
    uint32_t gc_scalar_data_cache_size_per_sqc;
    uint32_t gc_scalar_data_cache_line_size;
    uint32_t gc_tcc_size;
    uint32_t gc_tcc_cache_line_size;
};

struct rdna4_harvest_info_header {
    uint32_t signature; /* RDNA4_HARVEST_TABLE_SIGNATURE */
    uint32_t version;
};

struct rdna4_harvest_info {
    uint16_t hw_id;
    uint8_t  number_instance;
    uint8_t  reserved;
};

struct rdna4_harvest_table {
    struct rdna4_harvest_info_header header;
    struct rdna4_harvest_info list[32];
};

struct rdna4_mall_info_header {
    uint32_t table_id;
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t size_bytes;
};

struct rdna4_mall_info_v2_0 {
    struct rdna4_mall_info_header header;
    uint32_t mall_size_per_umc;
    uint32_t reserved[8];
};

struct rdna4_mem_reserved_info_header {
    uint32_t signature;
    uint32_t version;
    uint32_t size;
};

struct rdna4_mem_reserved_info {
    uint32_t reserved_region_id;
    uint64_t reserved_region_size;
    uint64_t reserved_region_start;
};

struct rdna4_mem_reserved_info_table_v1_0 {
    struct rdna4_mem_reserved_info_header header;
    uint32_t list_num;
    struct rdna4_mem_reserved_info list[RDNA4_MAX_MEM_REGION_NUM];
};

#pragma pack(pop)

/* Expected IP versions for Navi 44 (RX 9060 XT / 9060) & Navi 48 (RX 9070 XT / 9070) */
#define RDNA4_NAVI44_GC_VER        RDNA4_IP_VERSION(12, 0, 0)
#define RDNA4_NAVI48_GC_VER        RDNA4_IP_VERSION(12, 0, 1)
#define RDNA4_NAVI44_SDMA_VER      RDNA4_IP_VERSION(7, 0, 0)
#define RDNA4_NAVI48_SDMA_VER      RDNA4_IP_VERSION(7, 0, 1)
#define RDNA4_NAVI44_PSP_VER       RDNA4_IP_VERSION(14, 0, 2)
#define RDNA4_NAVI48_PSP_VER       RDNA4_IP_VERSION(14, 0, 3)
#define RDNA4_NAVI44_SMU_VER       RDNA4_IP_VERSION(14, 0, 2)
#define RDNA4_NAVI48_SMU_VER       RDNA4_IP_VERSION(14, 0, 3)
#define RDNA4_DCN_VER              RDNA4_IP_VERSION(4, 0, 1)
#define RDNA4_DCN_DISCOVERY_VER    RDNA4_IP_VERSION(4, 1, 0) /* Remapped to 4.0.1 in driver */
#define RDNA4_MMHUB_VER            RDNA4_IP_VERSION(4, 1, 0)
#define RDNA4_OSSSYS_IH_VER        RDNA4_IP_VERSION(7, 0, 0)
#define RDNA4_NBIF_VER             RDNA4_IP_VERSION(6, 3, 1)
#define RDNA4_HDP_VER              RDNA4_IP_VERSION(7, 0, 0)
#define RDNA4_SMUIO_VER            RDNA4_IP_VERSION(14, 0, 2)
#define RDNA4_VCN_VER              RDNA4_IP_VERSION(5, 0, 0)

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_IP_DISCOVERY_H */
