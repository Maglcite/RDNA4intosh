/*
 * SPDX-License-Identifier: MIT
 *
 * AMD GPU microcode binary header definitions for Navi 44 / RDNA 4 (GFX1200).
 * Derived from upstream Linux drivers/gpu/drm/amd/amdgpu/amdgpu_ucode.h
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_AMD_UCODE_HDR_H
#define RDNA4_HW_AMD_UCODE_HDR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RDNA4_RS64_FW_UC_START_ADDR_LO   0x3000u
#define RDNA4_UCODE_HDR_FIXED_BYTES      0x0100u /* 256-byte standard header slot */

#pragma pack(push, 1)

/* Common 32-byte prefix present in all AMD firmware binaries */
struct common_firmware_header {
    uint32_t size_bytes;               /* Total size of header + image(s) */
    uint32_t header_size_bytes;        /* Header size in bytes */
    uint16_t header_version_major;
    uint16_t header_version_minor;
    uint16_t ip_version_major;
    uint16_t ip_version_minor;
    uint32_t ucode_version;
    uint32_t ucode_size_bytes;         /* Size of primary ucode payload */
    uint32_t ucode_array_offset_bytes; /* Byte offset from header start */
    uint32_t crc32;                    /* CRC32 of payload */
};

/* SMC / SMU firmware headers */
struct smc_firmware_header_v1_0 {
    struct common_firmware_header header;
    uint32_t ucode_start_addr;
};

struct smc_firmware_header_v2_0 {
    struct smc_firmware_header_v1_0 v1_0;
    uint32_t ppt_offset_bytes;
    uint32_t ppt_size_bytes;
};

struct smc_soft_pptable_entry {
    uint32_t id;
    uint32_t ppt_offset_bytes;
    uint32_t ppt_size_bytes;
};

/* version_major=2, version_minor=1 */
struct smc_firmware_header_v2_1 {
    struct smc_firmware_header_v1_0 v1_0;
    uint32_t pptable_count;
    uint32_t pptable_entry_offset;
};

/* PSP firmware binary descriptor & headers */
struct psp_fw_bin_desc {
    uint32_t fw_type;
    uint32_t fw_version;
    uint32_t offset_bytes;
    uint32_t size_bytes;
};

enum psp_fw_type {
    PSP_FW_TYPE_UNKNOWN = 0,
    PSP_FW_TYPE_PSP_SOS = 1,
    PSP_FW_TYPE_PSP_SYS_DRV = 2,
    PSP_FW_TYPE_PSP_KDB = 3,
    PSP_FW_TYPE_PSP_TOC = 4,
    PSP_FW_TYPE_PSP_SPL = 5,
    PSP_FW_TYPE_PSP_RL = 6,
    PSP_FW_TYPE_PSP_SOC_DRV = 7,
    PSP_FW_TYPE_PSP_INTF_DRV = 8,
    PSP_FW_TYPE_PSP_DBG_DRV = 9,
    PSP_FW_TYPE_PSP_RAS_DRV = 10,
    PSP_FW_TYPE_PSP_IPKEYMGR_DRV = 11,
    PSP_FW_TYPE_PSP_SPDM_DRV = 12,
    PSP_FW_TYPE_MAX_INDEX
};

enum ta_fw_type {
    TA_FW_TYPE_UNKNOWN = 0,
    TA_FW_TYPE_PSP_ASD = 1,
    TA_FW_TYPE_PSP_XGMI = 2,
    TA_FW_TYPE_PSP_RAS = 3,
    TA_FW_TYPE_PSP_HDCP = 4,
    TA_FW_TYPE_PSP_DTM = 5,
    TA_FW_TYPE_PSP_RAP = 6,
    TA_FW_TYPE_PSP_SECUREDISPLAY = 7,
    TA_FW_TYPE_PSP_XGMI_AUX = 8,
    TA_FW_TYPE_MAX_INDEX
};

/* version_major=2, version_minor=0: followed by psp_fw_bin_count entries of psp_fw_bin_desc */
struct psp_firmware_header_v2_0 {
    struct common_firmware_header header;
    uint32_t psp_fw_bin_count;
    struct psp_fw_bin_desc psp_fw_bin[1];
};

/* version_major=2, version_minor=1 */
struct psp_firmware_header_v2_1 {
    struct common_firmware_header header;
    uint32_t psp_fw_bin_count;
    uint32_t psp_aux_fw_bin_index;
    struct psp_fw_bin_desc psp_fw_bin[1];
};

/* version_major=2, version_minor=0 */
struct ta_firmware_header_v2_0 {
    struct common_firmware_header header;
    uint32_t ta_fw_bin_count;
    struct psp_fw_bin_desc ta_fw_bin[1];
};

/* GFX RS64 PFP / ME / MEC firmware header (version_major=2, version_minor=0) */
struct gfx_firmware_header_v2_0 {
    struct common_firmware_header header;
    uint32_t ucode_feature_version;
    uint32_t ucode_size_bytes;
    uint32_t ucode_offset_bytes;
    uint32_t data_size_bytes;
    uint32_t data_offset_bytes;
    uint32_t ucode_start_addr_lo;
    uint32_t ucode_start_addr_hi;
};

/* MES v12 firmware header (version_major=1, version_minor=0) */
struct mes_firmware_header_v1_0 {
    struct common_firmware_header header;
    uint32_t mes_ucode_version;
    uint32_t mes_ucode_size_bytes;
    uint32_t mes_ucode_offset_bytes;
    uint32_t mes_ucode_data_version;
    uint32_t mes_ucode_data_size_bytes;
    uint32_t mes_ucode_data_offset_bytes;
    uint32_t mes_uc_start_addr_lo;
    uint32_t mes_uc_start_addr_hi;
    uint32_t mes_data_start_addr_lo;
    uint32_t mes_data_start_addr_hi;
};

/* RLC firmware headers (v2.0 -> v2.1 -> v2.2 used by gc_12_0_0_rlc.bin) */
struct rlc_firmware_header_v2_0 {
    struct common_firmware_header header;
    uint32_t ucode_feature_version;
    uint32_t jt_offset;
    uint32_t jt_size;
    uint32_t save_and_restore_offset;
    uint32_t clear_state_descriptor_offset;
    uint32_t avail_scratch_ram_locations;
    uint32_t reg_restore_list_size;
    uint32_t reg_list_format_start;
    uint32_t reg_list_format_separate_start;
    uint32_t starting_offsets_start;
    uint32_t reg_list_format_size_bytes;
    uint32_t reg_list_format_array_offset_bytes;
    uint32_t reg_list_size_bytes;
    uint32_t reg_list_array_offset_bytes;
    uint32_t reg_list_format_separate_size_bytes;
    uint32_t reg_list_format_separate_array_offset_bytes;
    uint32_t reg_list_separate_size_bytes;
    uint32_t reg_list_separate_array_offset_bytes;
};

struct rlc_firmware_header_v2_1 {
    struct rlc_firmware_header_v2_0 v2_0;
    uint32_t reg_list_format_direct_reg_list_length;
    uint32_t save_restore_list_cntl_ucode_ver;
    uint32_t save_restore_list_cntl_feature_ver;
    uint32_t save_restore_list_cntl_size_bytes;
    uint32_t save_restore_list_cntl_offset_bytes;
    uint32_t save_restore_list_gpm_ucode_ver;
    uint32_t save_restore_list_gpm_feature_ver;
    uint32_t save_restore_list_gpm_size_bytes;
    uint32_t save_restore_list_gpm_offset_bytes;
    uint32_t save_restore_list_srm_ucode_ver;
    uint32_t save_restore_list_srm_feature_ver;
    uint32_t save_restore_list_srm_size_bytes;
    uint32_t save_restore_list_srm_offset_bytes;
};

struct rlc_firmware_header_v2_2 {
    struct rlc_firmware_header_v2_1 v2_1;
    uint32_t rlc_iram_ucode_size_bytes;
    uint32_t rlc_iram_ucode_offset_bytes;
    uint32_t rlc_dram_ucode_size_bytes;
    uint32_t rlc_dram_ucode_offset_bytes;
};

/* SDMA v7.0 RS64 firmware header (version_major=3, version_minor=0) */
struct sdma_firmware_header_v3_0 {
    struct common_firmware_header header;
    uint32_t ucode_feature_version;
    uint32_t ucode_offset_bytes;
    uint32_t ucode_size_bytes;
};

/* DCN 4.0.1 DMCUB firmware header (version_major=1, version_minor=0) */
struct dmcub_firmware_header_v1_0 {
    struct common_firmware_header header;
    uint32_t inst_const_bytes;
    uint32_t bss_data_bytes;
};

/* IMU v12.0 firmware header (version_major=1, version_minor=0) */
struct imu_firmware_header_v1_0 {
    struct common_firmware_header header;
    uint32_t imu_iram_ucode_size_bytes;
    uint32_t imu_iram_ucode_offset_bytes;
    uint32_t imu_dram_ucode_size_bytes;
    uint32_t imu_dram_ucode_offset_bytes;
};

#pragma pack(pop)

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_AMD_UCODE_HDR_H */
