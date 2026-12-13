/*
 * SPDX-License-Identifier: MIT
 *
 * PSP 14.0.2 / 14.0.3 (Navi 44 / Navi 48 MP0/MPASP) registers and PSP GFX ring interface.
 * Derived from upstream Linux include/asic_reg/mp/mp_14_0_2_{offset,sh_mask}.h, amdgpu/psp_v14_0.c, and amdgpu/psp_gfx_if.h
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_PSP_14_0_2_REGS_H
#define RDNA4_HW_PSP_14_0_2_REGS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef RDNA4_REG_FIELD_HELPERS
#define RDNA4_REG_FIELD_HELPERS
#define RDNA4_REG_GET_FIELD(val, reg, field) \
    (((uint32_t)(val) & (uint32_t)(reg##__##field##_MASK)) >> (reg##__##field##__SHIFT))
#define RDNA4_REG_SET_FIELD(orig, reg, field, fieldval) \
    (((uint32_t)(orig) & ~(uint32_t)(reg##__##field##_MASK)) | \
     (((uint32_t)(fieldval) << (reg##__##field##__SHIFT)) & (uint32_t)(reg##__##field##_MASK)))
#endif

/* PSP 14.0.2 / 14.0.3 (MPASP) Register Offsets (in MP0 IP block) */
#define regMPASP_SMN_C2PMSG_101                                    0x00a5u
#define regMPASP_SMN_C2PMSG_101_BASE_IDX                           0u
#define regMPASP_SMN_C2PMSG_102                                    0x00a6u
#define regMPASP_SMN_C2PMSG_102_BASE_IDX                           0u
#define regMPASP_SMN_C2PMSG_103                                    0x00a7u
#define regMPASP_SMN_C2PMSG_103_BASE_IDX                           0u
#define regMPASP_SMN_C2PMSG_115                                    0x00b3u
#define regMPASP_SMN_C2PMSG_115_BASE_IDX                           0u
#define regMPASP_SMN_C2PMSG_116                                    0x00b4u
#define regMPASP_SMN_C2PMSG_116_BASE_IDX                           0u
#define regMPASP_SMN_C2PMSG_33                                     0x0061u
#define regMPASP_SMN_C2PMSG_33_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_35                                     0x0063u
#define regMPASP_SMN_C2PMSG_35_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_36                                     0x0064u
#define regMPASP_SMN_C2PMSG_36_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_64                                     0x0080u
#define regMPASP_SMN_C2PMSG_64_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_67                                     0x0083u
#define regMPASP_SMN_C2PMSG_67_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_69                                     0x0085u
#define regMPASP_SMN_C2PMSG_69_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_70                                     0x0086u
#define regMPASP_SMN_C2PMSG_70_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_71                                     0x0087u
#define regMPASP_SMN_C2PMSG_71_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_73                                     0x0089u
#define regMPASP_SMN_C2PMSG_73_BASE_IDX                            0u
#define regMPASP_SMN_C2PMSG_81                                     0x0091u
#define regMPASP_SMN_C2PMSG_81_BASE_IDX                            0u

/* PSP MPASP Field Shifts & Masks */
#define MPASP_SMN_C2PMSG_33__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_33__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_35__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_35__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_36__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_36__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_64__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_64__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_67__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_67__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_69__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_69__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_70__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_70__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_71__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_71__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_73__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_73__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_81__CONTENT__SHIFT                            0x0u
#define MPASP_SMN_C2PMSG_81__CONTENT_MASK                              0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_101__CONTENT__SHIFT                           0x0u
#define MPASP_SMN_C2PMSG_101__CONTENT_MASK                             0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_102__CONTENT__SHIFT                           0x0u
#define MPASP_SMN_C2PMSG_102__CONTENT_MASK                             0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_103__CONTENT__SHIFT                           0x0u
#define MPASP_SMN_C2PMSG_103__CONTENT_MASK                             0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_115__CONTENT__SHIFT                           0x0u
#define MPASP_SMN_C2PMSG_115__CONTENT_MASK                             0xFFFFFFFFu
#define MPASP_SMN_C2PMSG_116__CONTENT__SHIFT                           0x0u
#define MPASP_SMN_C2PMSG_116__CONTENT_MASK                             0xFFFFFFFFu

/* PSP Ring & Command Interface Constants (from psp_gfx_if.h) */
#define PSP_GFX_CMD_BUF_VERSION             0x00000001u
#define PSP_BL_READY_FLAG                   0x80000000u
#define PSP_RING_CTRL_DESTROY_RINGS         0x80000000u

enum psp_gfx_ring_type {
    PSP_RING_TYPE_INVALID = 0,
    PSP_RING_TYPE_UM      = 1, /* User mode ring */
    PSP_RING_TYPE_KM      = 2  /* Kernel mode ring (GPCOM) */
};

enum psp_gfx_cmd_id {
    GFX_CMD_ID_LOAD_TA            = 0x00000001u,
    GFX_CMD_ID_UNLOAD_TA          = 0x00000002u,
    GFX_CMD_ID_INVOKE_CMD         = 0x00000003u,
    GFX_CMD_ID_LOAD_ASD           = 0x00000004u,
    GFX_CMD_ID_SETUP_TMR          = 0x00000005u,
    GFX_CMD_ID_LOAD_IP_FW         = 0x00000006u,
    GFX_CMD_ID_DESTROY_TMR        = 0x00000007u,
    GFX_CMD_ID_SAVE_RESTORE       = 0x00000008u,
    GFX_CMD_ID_SETUP_VMR          = 0x00000009u,
    GFX_CMD_ID_DESTROY_VMR        = 0x0000000Au,
    GFX_CMD_ID_PROG_REG           = 0x0000000Bu,
    GFX_CMD_ID_GET_FW_ATTESTATION = 0x0000000Fu,
    GFX_CMD_ID_LOAD_TOC           = 0x00000020u,
    GFX_CMD_ID_AUTOLOAD_RLC       = 0x00000021u,
    GFX_CMD_ID_BOOT_CFG           = 0x00000022u
};

enum psp_gfx_fw_type {
    GFX_FW_TYPE_NONE                       = 0,
    GFX_FW_TYPE_CP_ME                      = 1,
    GFX_FW_TYPE_CP_PFP                     = 2,
    GFX_FW_TYPE_CP_CE                      = 3,
    GFX_FW_TYPE_CP_MEC                     = 4,
    GFX_FW_TYPE_RLC_V                      = 7,
    GFX_FW_TYPE_RLC_G                      = 8,
    GFX_FW_TYPE_SDMA0                      = 9,
    GFX_FW_TYPE_SDMA1                      = 10,
    GFX_FW_TYPE_VCN                        = 13,
    GFX_FW_TYPE_SMU                        = 18,
    GFX_FW_TYPE_RLC_RESTORE_LIST_GPM_MEM   = 20,
    GFX_FW_TYPE_RLC_RESTORE_LIST_SRM_MEM   = 21,
    GFX_FW_TYPE_RLC_RESTORE_LIST_SRM_CNTL  = 22,
    GFX_FW_TYPE_TOC                        = 24,
    GFX_FW_TYPE_RLC_P                      = 25,
    GFX_FW_TYPE_RLC_IRAM                   = 26,
    GFX_FW_TYPE_CP_MES                     = 33,
    GFX_FW_TYPE_MES_STACK                  = 34,
    GFX_FW_TYPE_RLC_DRAM_BOOT              = 48,
    GFX_FW_TYPE_VCN0_RAM                   = 49,
    GFX_FW_TYPE_DMUB                       = 51,
    GFX_FW_TYPE_IMU_I                      = 68,
    GFX_FW_TYPE_IMU_D                      = 69,
    GFX_FW_TYPE_LSDMA                      = 70,
    GFX_FW_TYPE_SDMA_UCODE_TH0             = 71,
    GFX_FW_TYPE_SDMA_UCODE_TH1             = 72,
    GFX_FW_TYPE_PPTABLE                    = 73,
    GFX_FW_TYPE_RS64_MES                   = 76,
    GFX_FW_TYPE_RS64_MES_STACK             = 77,
    GFX_FW_TYPE_RS64_KIQ                   = 78,
    GFX_FW_TYPE_RS64_KIQ_STACK             = 79,
    GFX_FW_TYPE_CP_MES_KIQ                 = 81,
    GFX_FW_TYPE_MES_KIQ_STACK              = 82,
    GFX_FW_TYPE_RS64_PFP                   = 87,
    GFX_FW_TYPE_RS64_ME                    = 88,
    GFX_FW_TYPE_RS64_MEC                   = 89,
    GFX_FW_TYPE_RS64_PFP_P0_STACK          = 90,
    GFX_FW_TYPE_RS64_PFP_P1_STACK          = 91,
    GFX_FW_TYPE_RS64_ME_P0_STACK           = 92,
    GFX_FW_TYPE_RS64_ME_P1_STACK           = 93,
    GFX_FW_TYPE_RS64_MEC_P0_STACK          = 94,
    GFX_FW_TYPE_RS64_MEC_P1_STACK          = 95,
    GFX_FW_TYPE_RS64_MEC_P2_STACK          = 96,
    GFX_FW_TYPE_RS64_MEC_P3_STACK          = 97,
    GFX_FW_TYPE_JPEG_RAM                   = 128,
    GFX_FW_TYPE_P2S_TABLE                  = 129,
    GFX_FW_TYPE_MAX
};

#pragma pack(push, 1)

/* 64-byte PSP ring buffer submission frame */
struct psp_gfx_rb_frame {
    uint32_t cmd_buf_addr_lo;
    uint32_t cmd_buf_addr_hi;
    uint32_t cmd_buf_size;
    uint32_t fence_addr_lo;
    uint32_t fence_addr_hi;
    uint32_t fence_value;
    uint32_t sid_lo;
    uint32_t sid_hi;
    uint8_t  vmid;
    uint8_t  frame_type;
    uint8_t  reserved1[2];
    uint32_t reserved2[7];
};

struct psp_gfx_cmd_setup_tmr {
    uint32_t buf_phy_addr_lo;
    uint32_t buf_phy_addr_hi;
    uint32_t buf_size;
    uint32_t tmr_flags;
    uint32_t system_phy_addr_lo;
    uint32_t system_phy_addr_hi;
};

struct psp_gfx_cmd_load_ip_fw {
    uint32_t fw_phy_addr_lo;
    uint32_t fw_phy_addr_hi;
    uint32_t fw_size;
    uint32_t fw_type; /* enum psp_gfx_fw_type */
};

struct psp_gfx_cmd_load_toc {
    uint32_t toc_phy_addr_lo;
    uint32_t toc_phy_addr_hi;
    uint32_t toc_size;
};

struct psp_gfx_cmd_load_ta {
    uint32_t app_phy_addr_lo;
    uint32_t app_phy_addr_hi;
    uint32_t app_len;
    uint32_t cmd_buf_phy_addr_lo;
    uint32_t cmd_buf_phy_addr_hi;
    uint32_t cmd_buf_len;
};

struct psp_gfx_cmd_unload_ta {
    uint32_t session_id;
};

struct psp_gfx_cmd_invoke_cmd {
    uint32_t session_id;
    uint32_t ta_cmd_id;
    uint32_t buf_num;
    struct {
        uint32_t buf_phy_addr_lo;
        uint32_t buf_phy_addr_hi;
        uint32_t buf_size;
    } bufs[4];
};

struct psp_gfx_cmd_boot_cfg {
    uint32_t timestamp;
    uint32_t sub_cmd;
    uint32_t boot_config;
    uint32_t boot_config_valid;
};

struct psp_gfx_resp {
    uint32_t status;
    uint32_t session_id;
    uint32_t fw_addr_lo;
    uint32_t fw_addr_hi;
    uint32_t tmr_size;
    uint32_t reserved[11];
    uint32_t uresp_raw[8]; /* 32 bytes command-specific response */
};

union psp_gfx_commands {
    struct psp_gfx_cmd_load_ta     cmd_load_ta;
    struct psp_gfx_cmd_unload_ta   cmd_unload_ta;
    struct psp_gfx_cmd_invoke_cmd  cmd_invoke_cmd;
    struct psp_gfx_cmd_setup_tmr   cmd_setup_tmr;
    struct psp_gfx_cmd_load_ip_fw  cmd_load_ip_fw;
    struct psp_gfx_cmd_load_toc    cmd_load_toc;
    struct psp_gfx_cmd_boot_cfg    boot_cfg;
};

/* 1024-byte PSP GPCOM command/response buffer (must be 4 KiB aligned) */
struct psp_gfx_cmd_resp {
    uint32_t               buf_size;
    uint32_t               buf_version;
    uint32_t               cmd_id;
    uint32_t               resp_buf_addr_lo;
    uint32_t               resp_buf_addr_hi;
    uint32_t               resp_offset;
    uint32_t               resp_buf_size;
    union psp_gfx_commands cmd;
    uint8_t                reserved_1[864 - sizeof(union psp_gfx_commands) - 28];
    struct psp_gfx_resp    resp;
    uint8_t                reserved_2[1024 - 864 - sizeof(struct psp_gfx_resp)];
};

#pragma pack(pop)

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_PSP_14_0_2_REGS_H */
