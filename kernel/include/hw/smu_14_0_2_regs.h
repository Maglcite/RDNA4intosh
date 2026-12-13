/*
 * SPDX-License-Identifier: MIT
 *
 * SMU 14.0.2 / 14.0.3 (Navi 44 / Navi 48 MP1) C2PMSG registers, PPSMC messages, workload profiles, and SmuMetrics_t.
 * Derived from upstream Linux include/asic_reg/mp/mp_14_0_2_offset.h, pm/swsmu/inc/pmfw_if/smu_v14_0_2_ppsmc.h, and smu14_driver_if_v14_0.h
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_SMU_14_0_2_REGS_H
#define RDNA4_HW_SMU_14_0_2_REGS_H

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

/* SMU 14.0.2 / 14.0.3 MP1 C2PMSG Mailbox Registers (in MP1 IP block) */
#define regMP1_SMN_C2PMSG_53                                       0x0075u
#define regMP1_SMN_C2PMSG_53_BASE_IDX                              1u
#define regMP1_SMN_C2PMSG_54                                       0x0076u
#define regMP1_SMN_C2PMSG_54_BASE_IDX                              1u
#define regMP1_SMN_C2PMSG_66                                       0x0082u
#define regMP1_SMN_C2PMSG_66_BASE_IDX                              1u
#define regMP1_SMN_C2PMSG_75                                       0x008bu
#define regMP1_SMN_C2PMSG_75_BASE_IDX                              1u
#define regMP1_SMN_C2PMSG_82                                       0x0092u
#define regMP1_SMN_C2PMSG_82_BASE_IDX                              1u
#define regMP1_SMN_C2PMSG_90                                       0x009au
#define regMP1_SMN_C2PMSG_90_BASE_IDX                              1u
#define regMP1_SMN_IH_SW_INT                                       0x0141u
#define regMP1_SMN_IH_SW_INT_BASE_IDX                              1u
#define regMP1_SMN_IH_SW_INT_CTRL                                  0x0142u
#define regMP1_SMN_IH_SW_INT_CTRL_BASE_IDX                         1u

/* MP1 Firmware Status Register (mp_14_0_2_offset.h / mp_14_0_2_sh_mask.h / smu_v14_0.h) */
#define regMP1_CRU1_MP1_FIRMWARE_FLAGS                             0x4009u
#define regMP1_CRU1_MP1_FIRMWARE_FLAGS_BASE_IDX                    7u
#define MP1_CRU1_MP1_FIRMWARE_FLAGS__INTERRUPTS_ENABLED__SHIFT     0x0u
#define MP1_CRU1_MP1_FIRMWARE_FLAGS__INTERRUPTS_ENABLED_MASK       0x00000001u

/* SMN aperture address for NBIF RSMU_INDEX indirect read (smu_v14_0.h:33,38) */
#define SMU14_MP1_PUBLIC_BASE               0x03b00000u
#define SMU14_SMN_MP1_FIRMWARE_FLAGS        0x03010024u
#define SMU14_MP1_FIRMWARE_FLAGS_SMN_ADDR   (SMU14_MP1_PUBLIC_BASE | SMU14_SMN_MP1_FIRMWARE_FLAGS)

/* Mailbox register semantic aliases (verified from smu_v14_0_2_ppt.c) */
#define SMU14_MSG_REG                       regMP1_SMN_C2PMSG_66
#define SMU14_ARG_REG                       regMP1_SMN_C2PMSG_82
#define SMU14_RESP_REG                      regMP1_SMN_C2PMSG_90
#define SMU14_DBG_PARAM_REG                 regMP1_SMN_C2PMSG_53
#define SMU14_DBG_RESP_REG                  regMP1_SMN_C2PMSG_54
#define SMU14_DBG_MSG_REG                   regMP1_SMN_C2PMSG_75

#define SMU14_DRIVER_IF_VERSION_V14_0_2     0x2Eu

/* Feature power domain parameter for PPSMC_MSG_EnableAllSmuFeatures (smu14_driver_if_v14_0.h:131) */
#define SMU14_FEATURE_PWR_ALL               0u
#define SMU14_FEATURE_PWR_S5                1u
#define SMU14_FEATURE_PWR_BACO              2u
#define SMU14_FEATURE_PWR_SOC               3u
#define SMU14_FEATURE_PWR_GFX               4u

/* PPSMC Response Codes */
#define PPSMC_Result_OK                     0x01u
#define PPSMC_Result_Failed                 0xFFu
#define PPSMC_Result_UnknownCmd             0xFEu
#define PPSMC_Result_CmdRejectedPrereq      0xFDu
#define PPSMC_Result_CmdRejectedBusy        0xFCu

/* PPSMC Message IDs (from smu_v14_0_2_ppsmc.h) */
#define PPSMC_MSG_TestMessage                     0x01u
#define PPSMC_MSG_GetSmuVersion                   0x02u
#define PPSMC_MSG_GetDriverIfVersion              0x03u
#define PPSMC_MSG_SetAllowedFeaturesMaskLow       0x04u
#define PPSMC_MSG_SetAllowedFeaturesMaskHigh      0x05u
#define PPSMC_MSG_EnableAllSmuFeatures            0x06u
#define PPSMC_MSG_DisableAllSmuFeatures           0x07u
#define PPSMC_MSG_EnableSmuFeaturesLow            0x08u
#define PPSMC_MSG_EnableSmuFeaturesHigh           0x09u
#define PPSMC_MSG_DisableSmuFeaturesLow           0x0Au
#define PPSMC_MSG_DisableSmuFeaturesHigh          0x0Bu
#define PPSMC_MSG_GetRunningSmuFeaturesLow        0x0Cu
#define PPSMC_MSG_GetRunningSmuFeaturesHigh       0x0Du
#define PPSMC_MSG_SetDriverDramAddrHigh           0x0Eu
#define PPSMC_MSG_SetDriverDramAddrLow            0x0Fu
#define PPSMC_MSG_SetToolsDramAddrHigh            0x10u
#define PPSMC_MSG_SetToolsDramAddrLow             0x11u
#define PPSMC_MSG_TransferTableSmu2Dram           0x12u
#define PPSMC_MSG_TransferTableDram2Smu           0x13u
#define PPSMC_MSG_UseDefaultPPTable               0x14u
#define PPSMC_MSG_EnterBaco                       0x15u
#define PPSMC_MSG_ExitBaco                        0x16u
#define PPSMC_MSG_ArmD3                           0x17u
#define PPSMC_MSG_BacoAudioD3PME                  0x18u
#define PPSMC_MSG_SetSoftMinByFreq                0x19u
#define PPSMC_MSG_SetSoftMaxByFreq                0x1Au
#define PPSMC_MSG_SetHardMinByFreq                0x1Bu
#define PPSMC_MSG_SetHardMaxByFreq                0x1Cu
#define PPSMC_MSG_GetMinDpmFreq                   0x1Du
#define PPSMC_MSG_GetMaxDpmFreq                   0x1Eu
#define PPSMC_MSG_GetDpmFreqByIndex               0x1Fu
#define PPSMC_MSG_OverridePcieParameters          0x20u
#define PPSMC_MSG_SetWorkloadMask                 0x24u
#define PPSMC_MSG_GetDcModeMaxDpmFreq             0x27u
#define PPSMC_MSG_AllowGfxOff                     0x28u
#define PPSMC_MSG_DisallowGfxOff                  0x29u
#define PPSMC_MSG_PowerUpVcn                      0x2Au
#define PPSMC_MSG_PowerDownVcn                    0x2Bu
#define PPSMC_MSG_PowerUpJpeg                     0x2Cu
#define PPSMC_MSG_PowerDownJpeg                   0x2Du
#define PPSMC_MSG_PrepareMp1ForUnload             0x2Eu
#define PPSMC_MSG_SetSystemVirtualDramAddrHigh    0x30u
#define PPSMC_MSG_SetSystemVirtualDramAddrLow     0x31u
#define PPSMC_MSG_SetPptLimit                     0x32u
#define PPSMC_MSG_GetPptLimit                     0x33u
#define PPSMC_MSG_NotifyPowerSource               0x35u
#define PPSMC_MSG_RunDcBtc                        0x36u
#define PPSMC_MSG_SetExternalClientDfCstateAllow  0x3Bu
#define PPSMC_MSG_UseProfilingMode                0x42u
#define PPSMC_MSG_AllowGfxDcs                     0x43u
#define PPSMC_MSG_DisallowGfxDcs                  0x44u
#define PPSMC_MSG_Mode3Reset                      0x4Fu
#define PPSMC_MSG_SetDriverDramAddr               0x50u
#define PPSMC_MSG_SetToolsDramAddr                0x51u
#define PPSMC_MSG_TransferTableSmu2DramWithAddr   0x52u
#define PPSMC_MSG_TransferTableDram2SmuWithAddr   0x53u
#define PPSMC_MSG_GetAllRunningSmuFeatures        0x54u
#define PPSMC_Message_Count                       0x59u

/* Workload Profile Bits (passed as bitmask 1u << bit to PPSMC_MSG_SetWorkloadMask) */
#define WORKLOAD_PPLIB_DEFAULT_BIT                0u
#define WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT         1u
#define WORKLOAD_PPLIB_POWER_SAVING_BIT           2u
#define WORKLOAD_PPLIB_VIDEO_BIT                  3u
#define WORKLOAD_PPLIB_VR_BIT                     4u
#define WORKLOAD_PPLIB_COMPUTE_BIT                5u
#define WORKLOAD_PPLIB_CUSTOM_BIT                 6u
#define WORKLOAD_PPLIB_WINDOW_3D_BIT              7u
#define WORKLOAD_PPLIB_DIRECT_ML_BIT              8u
#define WORKLOAD_PPLIB_CGVDI_BIT                  9u
#define WORKLOAD_PPLIB_COUNT                      10u

/* Driver-level power profile IDs */
#define PP_SMC_POWER_PROFILE_BOOTUP_DEFAULT       0u
#define PP_SMC_POWER_PROFILE_FULLSCREEN3D         1u
#define PP_SMC_POWER_PROFILE_POWERSAVING          2u
#define PP_SMC_POWER_PROFILE_VIDEO                3u
#define PP_SMC_POWER_PROFILE_VR                   4u
#define PP_SMC_POWER_PROFILE_COMPUTE              5u
#define PP_SMC_POWER_PROFILE_CUSTOM               6u
#define PP_SMC_POWER_PROFILE_WINDOW3D             7u

/* SMU Table IDs (passed to TransferTableSmu2Dram / Dram2Smu) */
#define SMU14_TABLE_PPTABLE                       0u
#define SMU14_TABLE_COMBO_PPTABLE                 1u
#define SMU14_TABLE_WATERMARKS                    2u
#define SMU14_TABLE_AVFS_PSM_DEBUG                3u
#define SMU14_TABLE_PMSTATUSLOG                   4u
#define SMU14_TABLE_SMU_METRICS                   5u
#define SMU14_TABLE_DRIVER_SMU_CONFIG             6u
#define SMU14_TABLE_ACTIVITY_MONITOR_COEFF        7u
#define SMU14_TABLE_OVERDRIVE                     8u
#define SMU14_TABLE_I2C_COMMANDS                  9u
#define SMU14_TABLE_DRIVER_INFO                   10u
#define SMU14_TABLE_ECCINFO                       11u
#define SMU14_TABLE_CUSTOM_SKUTABLE               12u

enum smu14_ppclk {
    SMU14_PPCLK_GFXCLK   = 0,
    SMU14_PPCLK_SOCCLK   = 1,
    SMU14_PPCLK_UCLK     = 2,
    SMU14_PPCLK_FCLK     = 3,
    SMU14_PPCLK_DCLK_0   = 4,
    SMU14_PPCLK_VCLK_0   = 5,
    SMU14_PPCLK_DISPCLK  = 6,
    SMU14_PPCLK_DPPCLK   = 7,
    SMU14_PPCLK_DPREFCLK = 8,
    SMU14_PPCLK_DCFCLK   = 9,
    SMU14_PPCLK_DTBCLK   = 10,
    SMU14_PPCLK_COUNT    = 11
};

enum smu14_svi_plane {
    SMU14_SVI_PLANE_VDD_GFX   = 0,
    SMU14_SVI_PLANE_VDD_SOC   = 1,
    SMU14_SVI_PLANE_VDDCI_MEM = 2,
    SMU14_SVI_PLANE_VDDIO_MEM = 3,
    SMU14_SVI_PLANE_COUNT     = 4
};

enum smu14_temp_sensor {
    SMU14_TEMP_EDGE        = 0,
    SMU14_TEMP_HOTSPOT     = 1,
    SMU14_TEMP_HOTSPOT_GFX = 2,
    SMU14_TEMP_HOTSPOT_SOC = 3,
    SMU14_TEMP_MEM         = 4,
    SMU14_TEMP_VR_GFX      = 5,
    SMU14_TEMP_VR_SOC      = 6,
    SMU14_TEMP_VR_MEM0     = 7,
    SMU14_TEMP_VR_MEM1     = 8,
    SMU14_TEMP_LIQUID0     = 9,
    SMU14_TEMP_LIQUID1     = 10,
    SMU14_TEMP_PLX         = 11,
    SMU14_TEMP_COUNT       = 12
};

#define SMU14_THROTTLER_COUNT                     21u
#define SMU14_D3HOT_SEQUENCE_COUNT                4u

#pragma pack(push, 1)

/* Exact SmuMetrics_t layout from smu14_driver_if_v14_0.h */
struct smu14_metrics_t {
    uint32_t CurrClock[SMU14_PPCLK_COUNT];

    uint16_t AverageGfxclkFrequencyTarget;
    uint16_t AverageGfxclkFrequencyPreDs;
    uint16_t AverageGfxclkFrequencyPostDs;
    uint16_t AverageFclkFrequencyPreDs;
    uint16_t AverageFclkFrequencyPostDs;
    uint16_t AverageMemclkFrequencyPreDs;
    uint16_t AverageMemclkFrequencyPostDs;
    uint16_t AverageVclk0Frequency;
    uint16_t AverageDclk0Frequency;
    uint16_t AverageVclk1Frequency;
    uint16_t AverageDclk1Frequency;
    uint16_t AveragePCIeBusy;
    uint16_t dGPU_W_MAX;
    uint16_t padding;

    uint16_t MovingAverageGfxclkFrequencyTarget;
    uint16_t MovingAverageGfxclkFrequencyPreDs;
    uint16_t MovingAverageGfxclkFrequencyPostDs;
    uint16_t MovingAverageFclkFrequencyPreDs;
    uint16_t MovingAverageFclkFrequencyPostDs;
    uint16_t MovingAverageMemclkFrequencyPreDs;
    uint16_t MovingAverageMemclkFrequencyPostDs;
    uint16_t MovingAverageVclk0Frequency;
    uint16_t MovingAverageDclk0Frequency;
    uint16_t MovingAverageGfxActivity;
    uint16_t MovingAverageUclkActivity;
    uint16_t MovingAverageVcn0ActivityPercentage;
    uint16_t MovingAveragePCIeBusy;
    uint16_t MovingAverageUclkActivity_MAX;
    uint16_t MovingAverageSocketPower;
    uint16_t MovingAveragePadding;

    uint32_t MetricsCounter;

    uint16_t AvgVoltage[SMU14_SVI_PLANE_COUNT];
    uint16_t AvgCurrent[SMU14_SVI_PLANE_COUNT];

    uint16_t AverageGfxActivity;
    uint16_t AverageUclkActivity;
    uint16_t AverageVcn0ActivityPercentage;
    uint16_t Vcn1ActivityPercentage;

    uint32_t EnergyAccumulator;
    uint16_t AverageSocketPower;
    uint16_t AverageTotalBoardPower;

    uint16_t AvgTemperature[SMU14_TEMP_COUNT];
    uint16_t AvgTemperatureFanIntake;

    uint8_t  PcieRate;
    uint8_t  PcieWidth;
    uint8_t  AvgFanPwm;
    uint8_t  Padding[1];
    uint16_t AvgFanRpm;

    uint8_t  ThrottlingPercentage[SMU14_THROTTLER_COUNT];
    uint8_t  VmaxThrottlingPercentage;
    uint8_t  padding1[2];

    uint32_t D3HotEntryCountPerMode[SMU14_D3HOT_SEQUENCE_COUNT];
    uint32_t D3HotExitCountPerMode[SMU14_D3HOT_SEQUENCE_COUNT];
    uint32_t ArmMsgReceivedCountPerMode[SMU14_D3HOT_SEQUENCE_COUNT];

    uint16_t ApuSTAPMSmartShiftLimit;
    uint16_t ApuSTAPMLimit;
    uint16_t AvgApuSocketPower;
    uint16_t AverageUclkActivity_MAX;

    uint32_t PublicSerialNumberLower;
    uint32_t PublicSerialNumberUpper;
};

struct smu14_metrics_external_t {
    struct smu14_metrics_t SmuMetrics;
    uint32_t Spare[30];
    uint32_t MmHubPadding[8];
};

#pragma pack(pop)

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_SMU_14_0_2_REGS_H */
