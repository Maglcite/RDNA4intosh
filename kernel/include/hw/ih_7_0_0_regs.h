/*
 * SPDX-License-Identifier: MIT
 *
 * IH 7.0.0 (OSSSYS 7.0.0 / Navi 44) register offsets, masks, 32-byte IV ring entry, and Client/Source IDs.
 * Derived from upstream Linux include/asic_reg/oss/osssys_7_0_0_{offset,sh_mask}.h, soc15_ih_clientid.h, irqsrcs_gfx_12_0_0.h, and ih_v7_0.c
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_IH_7_0_0_REGS_H
#define RDNA4_HW_IH_7_0_0_REGS_H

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

/* OSSSYS / IH 7.0.0 Register Offsets */
#define regIH_CHICKEN                                              0x018au
#define regIH_CHICKEN_BASE_IDX                                     0u
#define regIH_CLK_CTRL                                             0x00a9u
#define regIH_CLK_CTRL_BASE_IDX                                    0u
#define regIH_CNTL2                                                0x00c1u
#define regIH_CNTL2_BASE_IDX                                       0u
#define regIH_DOORBELL_RETRY_CAM                                   0x0088u
#define regIH_DOORBELL_RETRY_CAM_BASE_IDX                          0u
#define regIH_DOORBELL_RPTR                                        0x0087u
#define regIH_DOORBELL_RPTR_BASE_IDX                               0u
#define regIH_DOORBELL_RPTR_RING1                                  0x0093u
#define regIH_DOORBELL_RPTR_RING1_BASE_IDX                         0u
#define regIH_INT_FLOOD_CNTL                                       0x00d5u
#define regIH_INT_FLOOD_CNTL_BASE_IDX                              0u
#define regIH_MEM_POWER_CTRL                                       0x00adu
#define regIH_MEM_POWER_CTRL_BASE_IDX                              0u
#define regIH_MSI_STORM_CTRL                                       0x00f1u
#define regIH_MSI_STORM_CTRL_BASE_IDX                              0u
#define regIH_RB_BASE                                              0x0083u
#define regIH_RB_BASE_BASE_IDX                                     0u
#define regIH_RB_BASE_HI                                           0x0084u
#define regIH_RB_BASE_HI_BASE_IDX                                  0u
#define regIH_RB_BASE_HI_RING1                                     0x0090u
#define regIH_RB_BASE_HI_RING1_BASE_IDX                            0u
#define regIH_RB_BASE_RING1                                        0x008fu
#define regIH_RB_BASE_RING1_BASE_IDX                               0u
#define regIH_RB_CNTL                                              0x0080u
#define regIH_RB_CNTL_BASE_IDX                                     0u
#define regIH_RB_CNTL_RING1                                        0x008cu
#define regIH_RB_CNTL_RING1_BASE_IDX                               0u
#define regIH_RB_RPTR                                              0x0081u
#define regIH_RB_RPTR_BASE_IDX                                     0u
#define regIH_RB_RPTR_RING1                                        0x008du
#define regIH_RB_RPTR_RING1_BASE_IDX                               0u
#define regIH_RB_WPTR                                              0x0082u
#define regIH_RB_WPTR_BASE_IDX                                     0u
#define regIH_RB_WPTR_ADDR_HI                                      0x0085u
#define regIH_RB_WPTR_ADDR_HI_BASE_IDX                             0u
#define regIH_RB_WPTR_ADDR_LO                                      0x0086u
#define regIH_RB_WPTR_ADDR_LO_BASE_IDX                             0u
#define regIH_RB_WPTR_RING1                                        0x008eu
#define regIH_RB_WPTR_RING1_BASE_IDX                               0u
#define regIH_RETRY_INT_CAM_CNTL                                   0x00acu
#define regIH_RETRY_INT_CAM_CNTL_BASE_IDX                          0u
#define regIH_RING1_CLIENT_CFG_DATA                                0x0184u
#define regIH_RING1_CLIENT_CFG_DATA_BASE_IDX                       0u
#define regIH_RING1_CLIENT_CFG_INDEX                               0x0183u
#define regIH_RING1_CLIENT_CFG_INDEX_BASE_IDX                      0u
#define regIH_STORM_CLIENT_LIST_CNTL                               0x00aau
#define regIH_STORM_CLIENT_LIST_CNTL_BASE_IDX                      0u

/* OSSSYS / IH 7.0.0 Field Shifts & Masks */
#define IH_RB_CNTL__RB_ENABLE__SHIFT                                   0x0u
#define IH_RB_CNTL__RB_SIZE__SHIFT                                     0x1u
#define IH_RB_CNTL__WPTR_WRITEBACK_ENABLE__SHIFT                       0x8u
#define IH_RB_CNTL__RB_FULL_DRAIN_ENABLE__SHIFT                        0x9u
#define IH_RB_CNTL__FULL_DRAIN_CLEAR__SHIFT                            0xau
#define IH_RB_CNTL__PAGE_RB_CLEAR__SHIFT                               0xbu
#define IH_RB_CNTL__RB_USED_INT_THRESHOLD__SHIFT                       0xcu
#define IH_RB_CNTL__WPTR_OVERFLOW_ENABLE__SHIFT                        0x10u
#define IH_RB_CNTL__ENABLE_INTR__SHIFT                                 0x11u
#define IH_RB_CNTL__MC_SWAP__SHIFT                                     0x12u
#define IH_RB_CNTL__MC_SNOOP__SHIFT                                    0x14u
#define IH_RB_CNTL__RPTR_REARM__SHIFT                                  0x15u
#define IH_RB_CNTL__MC_RO__SHIFT                                       0x16u
#define IH_RB_CNTL__MC_VMID__SHIFT                                     0x18u
#define IH_RB_CNTL__MC_SPACE__SHIFT                                    0x1cu
#define IH_RB_CNTL__WPTR_OVERFLOW_CLEAR__SHIFT                         0x1fu
#define IH_RB_CNTL__RB_ENABLE_MASK                                     0x00000001u
#define IH_RB_CNTL__RB_SIZE_MASK                                       0x0000003Eu
#define IH_RB_CNTL__WPTR_WRITEBACK_ENABLE_MASK                         0x00000100u
#define IH_RB_CNTL__RB_FULL_DRAIN_ENABLE_MASK                          0x00000200u
#define IH_RB_CNTL__FULL_DRAIN_CLEAR_MASK                              0x00000400u
#define IH_RB_CNTL__PAGE_RB_CLEAR_MASK                                 0x00000800u
#define IH_RB_CNTL__RB_USED_INT_THRESHOLD_MASK                         0x0000F000u
#define IH_RB_CNTL__WPTR_OVERFLOW_ENABLE_MASK                          0x00010000u
#define IH_RB_CNTL__ENABLE_INTR_MASK                                   0x00020000u
#define IH_RB_CNTL__MC_SWAP_MASK                                       0x000C0000u
#define IH_RB_CNTL__MC_SNOOP_MASK                                      0x00100000u
#define IH_RB_CNTL__RPTR_REARM_MASK                                    0x00200000u
#define IH_RB_CNTL__MC_RO_MASK                                         0x00400000u
#define IH_RB_CNTL__MC_VMID_MASK                                       0x0F000000u
#define IH_RB_CNTL__MC_SPACE_MASK                                      0x70000000u
#define IH_RB_CNTL__WPTR_OVERFLOW_CLEAR_MASK                           0x80000000u
#define IH_RB_RPTR__OFFSET__SHIFT                                      0x2u
#define IH_RB_RPTR__OFFSET_MASK                                        0x0003FFFCu
#define IH_RB_WPTR__RB_OVERFLOW__SHIFT                                 0x0u
#define IH_RB_WPTR__OFFSET__SHIFT                                      0x2u
#define IH_RB_WPTR__RB_LEFT_NONE__SHIFT                                0x12u
#define IH_RB_WPTR__RB_MAY_OVERFLOW__SHIFT                             0x13u
#define IH_RB_WPTR__RB_OVERFLOW_MASK                                   0x00000001u
#define IH_RB_WPTR__OFFSET_MASK                                        0x0003FFFCu
#define IH_RB_WPTR__RB_LEFT_NONE_MASK                                  0x00040000u
#define IH_RB_WPTR__RB_MAY_OVERFLOW_MASK                               0x00080000u
#define IH_RB_BASE__ADDR__SHIFT                                        0x0u
#define IH_RB_BASE__ADDR_MASK                                          0xFFFFFFFFu
#define IH_RB_BASE_HI__ADDR__SHIFT                                     0x0u
#define IH_RB_BASE_HI__ADDR_MASK                                       0x000000FFu
#define IH_RB_WPTR_ADDR_HI__ADDR__SHIFT                                0x0u
#define IH_RB_WPTR_ADDR_HI__ADDR_MASK                                  0x0000FFFFu
#define IH_RB_WPTR_ADDR_LO__ADDR__SHIFT                                0x2u
#define IH_RB_WPTR_ADDR_LO__ADDR_MASK                                  0xFFFFFFFCu
#define IH_DOORBELL_RPTR__OFFSET__SHIFT                                0x0u
#define IH_DOORBELL_RPTR__ENABLE__SHIFT                                0x1cu
#define IH_DOORBELL_RPTR__OFFSET_MASK                                  0x03FFFFFFu
#define IH_DOORBELL_RPTR__ENABLE_MASK                                  0x10000000u
#define IH_DOORBELL_RETRY_CAM__OFFSET__SHIFT                           0x0u
#define IH_DOORBELL_RETRY_CAM__ENABLE__SHIFT                           0x1cu
#define IH_DOORBELL_RETRY_CAM__OFFSET_MASK                             0x03FFFFFFu
#define IH_DOORBELL_RETRY_CAM__ENABLE_MASK                             0x10000000u
#define IH_RB_CNTL_RING1__RB_ENABLE__SHIFT                             0x0u
#define IH_RB_CNTL_RING1__RB_SIZE__SHIFT                               0x1u
#define IH_RB_CNTL_RING1__RB_FULL_DRAIN_ENABLE__SHIFT                  0x9u
#define IH_RB_CNTL_RING1__FULL_DRAIN_CLEAR__SHIFT                      0xau
#define IH_RB_CNTL_RING1__PAGE_RB_CLEAR__SHIFT                         0xbu
#define IH_RB_CNTL_RING1__RB_USED_INT_THRESHOLD__SHIFT                 0xcu
#define IH_RB_CNTL_RING1__WPTR_OVERFLOW_ENABLE__SHIFT                  0x10u
#define IH_RB_CNTL_RING1__MC_SWAP__SHIFT                               0x12u
#define IH_RB_CNTL_RING1__MC_SNOOP__SHIFT                              0x14u
#define IH_RB_CNTL_RING1__MC_RO__SHIFT                                 0x16u
#define IH_RB_CNTL_RING1__MC_VMID__SHIFT                               0x18u
#define IH_RB_CNTL_RING1__MC_SPACE__SHIFT                              0x1cu
#define IH_RB_CNTL_RING1__WPTR_OVERFLOW_CLEAR__SHIFT                   0x1fu
#define IH_RB_CNTL_RING1__RB_ENABLE_MASK                               0x00000001u
#define IH_RB_CNTL_RING1__RB_SIZE_MASK                                 0x0000003Eu
#define IH_RB_CNTL_RING1__RB_FULL_DRAIN_ENABLE_MASK                    0x00000200u
#define IH_RB_CNTL_RING1__FULL_DRAIN_CLEAR_MASK                        0x00000400u
#define IH_RB_CNTL_RING1__PAGE_RB_CLEAR_MASK                           0x00000800u
#define IH_RB_CNTL_RING1__RB_USED_INT_THRESHOLD_MASK                   0x0000F000u
#define IH_RB_CNTL_RING1__WPTR_OVERFLOW_ENABLE_MASK                    0x00010000u
#define IH_RB_CNTL_RING1__MC_SWAP_MASK                                 0x000C0000u
#define IH_RB_CNTL_RING1__MC_SNOOP_MASK                                0x00100000u
#define IH_RB_CNTL_RING1__MC_RO_MASK                                   0x00400000u
#define IH_RB_CNTL_RING1__MC_VMID_MASK                                 0x0F000000u
#define IH_RB_CNTL_RING1__MC_SPACE_MASK                                0x70000000u
#define IH_RB_CNTL_RING1__WPTR_OVERFLOW_CLEAR_MASK                     0x80000000u
#define IH_RB_RPTR_RING1__OFFSET__SHIFT                                0x2u
#define IH_RB_RPTR_RING1__OFFSET_MASK                                  0x0003FFFCu
#define IH_RB_WPTR_RING1__RB_OVERFLOW__SHIFT                           0x0u
#define IH_RB_WPTR_RING1__OFFSET__SHIFT                                0x2u
#define IH_RB_WPTR_RING1__RB_LEFT_NONE__SHIFT                          0x12u
#define IH_RB_WPTR_RING1__RB_MAY_OVERFLOW__SHIFT                       0x13u
#define IH_RB_WPTR_RING1__RB_OVERFLOW_MASK                             0x00000001u
#define IH_RB_WPTR_RING1__OFFSET_MASK                                  0x0003FFFCu
#define IH_RB_WPTR_RING1__RB_LEFT_NONE_MASK                            0x00040000u
#define IH_RB_WPTR_RING1__RB_MAY_OVERFLOW_MASK                         0x00080000u
#define IH_RB_BASE_RING1__ADDR__SHIFT                                  0x0u
#define IH_RB_BASE_RING1__ADDR_MASK                                    0xFFFFFFFFu
#define IH_RB_BASE_HI_RING1__ADDR__SHIFT                               0x0u
#define IH_RB_BASE_HI_RING1__ADDR_MASK                                 0x000000FFu
#define IH_DOORBELL_RPTR_RING1__OFFSET__SHIFT                          0x0u
#define IH_DOORBELL_RPTR_RING1__ENABLE__SHIFT                          0x1cu
#define IH_DOORBELL_RPTR_RING1__OFFSET_MASK                            0x03FFFFFFu
#define IH_DOORBELL_RPTR_RING1__ENABLE_MASK                            0x10000000u
#define IH_CLK_CTRL__IH_PASID_LUT_MEM_CLK_SOFT_OVERRIDE__SHIFT         0x17u
#define IH_CLK_CTRL__MSI_STORM_COUNTER_CLK_SOFT_OVERRIDE__SHIFT        0x18u
#define IH_CLK_CTRL__IH_RETRY_INT_CAM_MEM_CLK_SOFT_OVERRIDE__SHIFT     0x19u
#define IH_CLK_CTRL__IH_BUFFER_MEM_CLK_SOFT_OVERRIDE__SHIFT            0x1au
#define IH_CLK_CTRL__DBUS_MUX_CLK_SOFT_OVERRIDE__SHIFT                 0x1bu
#define IH_CLK_CTRL__OSSSYS_SHARE_CLK_SOFT_OVERRIDE__SHIFT             0x1cu
#define IH_CLK_CTRL__LIMIT_SMN_CLK_SOFT_OVERRIDE__SHIFT                0x1du
#define IH_CLK_CTRL__DYN_CLK_SOFT_OVERRIDE__SHIFT                      0x1eu
#define IH_CLK_CTRL__REG_CLK_SOFT_OVERRIDE__SHIFT                      0x1fu
#define IH_CLK_CTRL__IH_PASID_LUT_MEM_CLK_SOFT_OVERRIDE_MASK           0x00800000u
#define IH_CLK_CTRL__MSI_STORM_COUNTER_CLK_SOFT_OVERRIDE_MASK          0x01000000u
#define IH_CLK_CTRL__IH_RETRY_INT_CAM_MEM_CLK_SOFT_OVERRIDE_MASK       0x02000000u
#define IH_CLK_CTRL__IH_BUFFER_MEM_CLK_SOFT_OVERRIDE_MASK              0x04000000u
#define IH_CLK_CTRL__DBUS_MUX_CLK_SOFT_OVERRIDE_MASK                   0x08000000u
#define IH_CLK_CTRL__OSSSYS_SHARE_CLK_SOFT_OVERRIDE_MASK               0x10000000u
#define IH_CLK_CTRL__LIMIT_SMN_CLK_SOFT_OVERRIDE_MASK                  0x20000000u
#define IH_CLK_CTRL__DYN_CLK_SOFT_OVERRIDE_MASK                        0x40000000u
#define IH_CLK_CTRL__REG_CLK_SOFT_OVERRIDE_MASK                        0x80000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT1_IS_STORM_CLIENT__SHIFT      0x1u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT2_IS_STORM_CLIENT__SHIFT      0x2u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT3_IS_STORM_CLIENT__SHIFT      0x3u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT4_IS_STORM_CLIENT__SHIFT      0x4u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT5_IS_STORM_CLIENT__SHIFT      0x5u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT6_IS_STORM_CLIENT__SHIFT      0x6u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT7_IS_STORM_CLIENT__SHIFT      0x7u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT8_IS_STORM_CLIENT__SHIFT      0x8u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT9_IS_STORM_CLIENT__SHIFT      0x9u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT10_IS_STORM_CLIENT__SHIFT     0xau
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT11_IS_STORM_CLIENT__SHIFT     0xbu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT12_IS_STORM_CLIENT__SHIFT     0xcu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT13_IS_STORM_CLIENT__SHIFT     0xdu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT14_IS_STORM_CLIENT__SHIFT     0xeu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT15_IS_STORM_CLIENT__SHIFT     0xfu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT16_IS_STORM_CLIENT__SHIFT     0x10u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT17_IS_STORM_CLIENT__SHIFT     0x11u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT18_IS_STORM_CLIENT__SHIFT     0x12u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT19_IS_STORM_CLIENT__SHIFT     0x13u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT20_IS_STORM_CLIENT__SHIFT     0x14u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT21_IS_STORM_CLIENT__SHIFT     0x15u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT22_IS_STORM_CLIENT__SHIFT     0x16u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT23_IS_STORM_CLIENT__SHIFT     0x17u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT24_IS_STORM_CLIENT__SHIFT     0x18u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT25_IS_STORM_CLIENT__SHIFT     0x19u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT26_IS_STORM_CLIENT__SHIFT     0x1au
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT27_IS_STORM_CLIENT__SHIFT     0x1bu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT28_IS_STORM_CLIENT__SHIFT     0x1cu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT29_IS_STORM_CLIENT__SHIFT     0x1du
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT30_IS_STORM_CLIENT__SHIFT     0x1eu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT31_IS_STORM_CLIENT__SHIFT     0x1fu
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT1_IS_STORM_CLIENT_MASK        0x00000002u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT2_IS_STORM_CLIENT_MASK        0x00000004u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT3_IS_STORM_CLIENT_MASK        0x00000008u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT4_IS_STORM_CLIENT_MASK        0x00000010u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT5_IS_STORM_CLIENT_MASK        0x00000020u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT6_IS_STORM_CLIENT_MASK        0x00000040u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT7_IS_STORM_CLIENT_MASK        0x00000080u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT8_IS_STORM_CLIENT_MASK        0x00000100u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT9_IS_STORM_CLIENT_MASK        0x00000200u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT10_IS_STORM_CLIENT_MASK       0x00000400u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT11_IS_STORM_CLIENT_MASK       0x00000800u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT12_IS_STORM_CLIENT_MASK       0x00001000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT13_IS_STORM_CLIENT_MASK       0x00002000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT14_IS_STORM_CLIENT_MASK       0x00004000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT15_IS_STORM_CLIENT_MASK       0x00008000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT16_IS_STORM_CLIENT_MASK       0x00010000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT17_IS_STORM_CLIENT_MASK       0x00020000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT18_IS_STORM_CLIENT_MASK       0x00040000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT19_IS_STORM_CLIENT_MASK       0x00080000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT20_IS_STORM_CLIENT_MASK       0x00100000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT21_IS_STORM_CLIENT_MASK       0x00200000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT22_IS_STORM_CLIENT_MASK       0x00400000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT23_IS_STORM_CLIENT_MASK       0x00800000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT24_IS_STORM_CLIENT_MASK       0x01000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT25_IS_STORM_CLIENT_MASK       0x02000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT26_IS_STORM_CLIENT_MASK       0x04000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT27_IS_STORM_CLIENT_MASK       0x08000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT28_IS_STORM_CLIENT_MASK       0x10000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT29_IS_STORM_CLIENT_MASK       0x20000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT30_IS_STORM_CLIENT_MASK       0x40000000u
#define IH_STORM_CLIENT_LIST_CNTL__CLIENT31_IS_STORM_CLIENT_MASK       0x80000000u
#define IH_RETRY_INT_CAM_CNTL__CAM_SIZE__SHIFT                         0x0u
#define IH_RETRY_INT_CAM_CNTL__BACK_PRESSURE_SKID_VALUE__SHIFT         0x8u
#define IH_RETRY_INT_CAM_CNTL__ENABLE__SHIFT                           0x10u
#define IH_RETRY_INT_CAM_CNTL__MM_BACK_PRESSURE_ENABLE__SHIFT          0x11u
#define IH_RETRY_INT_CAM_CNTL__GC_BACK_PRESSURE_ENABLE__SHIFT          0x12u
#define IH_RETRY_INT_CAM_CNTL__PER_VF_ENTRY_SIZE__SHIFT                0x14u
#define IH_RETRY_INT_CAM_CNTL__CAM_SIZE_MASK                           0x0000001Fu
#define IH_RETRY_INT_CAM_CNTL__BACK_PRESSURE_SKID_VALUE_MASK           0x00003F00u
#define IH_RETRY_INT_CAM_CNTL__ENABLE_MASK                             0x00010000u
#define IH_RETRY_INT_CAM_CNTL__MM_BACK_PRESSURE_ENABLE_MASK            0x00020000u
#define IH_RETRY_INT_CAM_CNTL__GC_BACK_PRESSURE_ENABLE_MASK            0x00040000u
#define IH_RETRY_INT_CAM_CNTL__PER_VF_ENTRY_SIZE_MASK                  0x00300000u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_CTRL_EN__SHIFT          0x0u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_LS_EN__SHIFT            0x1u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_DS_EN__SHIFT            0x2u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_SD_EN__SHIFT            0x3u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_IDLE_HYSTERESIS__SHIFT        0x4u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_UP_RECOVER_DELAY__SHIFT 0x8u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_DOWN_ENTER_DELAY__SHIFT 0xeu
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_CTRL_EN__SHIFT   0x10u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_LS_EN__SHIFT     0x11u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_DS_EN__SHIFT     0x12u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_SD_EN__SHIFT     0x13u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_IDLE_HYSTERESIS__SHIFT 0x14u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_UP_RECOVER_DELAY__SHIFT 0x18u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_DOWN_ENTER_DELAY__SHIFT 0x1eu
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_CTRL_EN_MASK            0x00000001u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_LS_EN_MASK              0x00000002u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_DS_EN_MASK              0x00000004u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_SD_EN_MASK              0x00000008u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_IDLE_HYSTERESIS_MASK          0x00000070u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_UP_RECOVER_DELAY_MASK   0x00003F00u
#define IH_MEM_POWER_CTRL__IH_BUFFER_MEM_POWER_DOWN_ENTER_DELAY_MASK   0x0000C000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_CTRL_EN_MASK     0x00010000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_LS_EN_MASK       0x00020000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_DS_EN_MASK       0x00040000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_SD_EN_MASK       0x00080000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_IDLE_HYSTERESIS_MASK   0x00700000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_UP_RECOVER_DELAY_MASK 0x3F000000u
#define IH_MEM_POWER_CTRL__IH_RETRY_INT_CAM_MEM_POWER_DOWN_ENTER_DELAY_MASK 0xC0000000u
#define IH_CNTL2__SELF_IV_FORCE_WPTR_UPDATE_TIMEOUT__SHIFT             0x0u
#define IH_CNTL2__SELF_IV_FORCE_WPTR_UPDATE_ENABLE__SHIFT              0x8u
#define IH_CNTL2__SELF_IV_FORCE_WPTR_UPDATE_TIMEOUT_MASK               0x0000001Fu
#define IH_CNTL2__SELF_IV_FORCE_WPTR_UPDATE_ENABLE_MASK                0x00000100u
#define IH_INT_FLOOD_CNTL__HIGHWATER__SHIFT                            0x0u
#define IH_INT_FLOOD_CNTL__FLOOD_CNTL_ENABLE__SHIFT                    0x3u
#define IH_INT_FLOOD_CNTL__CLEAR_INT_FLOOD_STATUS__SHIFT               0x4u
#define IH_INT_FLOOD_CNTL__HIGHWATER_MASK                              0x00000007u
#define IH_INT_FLOOD_CNTL__FLOOD_CNTL_ENABLE_MASK                      0x00000008u
#define IH_INT_FLOOD_CNTL__CLEAR_INT_FLOOD_STATUS_MASK                 0x00000010u
#define IH_MSI_STORM_CTRL__DELAY__SHIFT                                0x0u
#define IH_MSI_STORM_CTRL__DELAY_MASK                                  0x00000FFFu
#define IH_RING1_CLIENT_CFG_INDEX__INDEX__SHIFT                        0x0u
#define IH_RING1_CLIENT_CFG_INDEX__INDEX_MASK                          0x00000007u
#define IH_RING1_CLIENT_CFG_DATA__CLIENT_ID__SHIFT                     0x0u
#define IH_RING1_CLIENT_CFG_DATA__SOURCE_ID__SHIFT                     0x8u
#define IH_RING1_CLIENT_CFG_DATA__SOURCE_ID_MATCH_ENABLE__SHIFT        0x10u
#define IH_RING1_CLIENT_CFG_DATA__CLIENT_ID_MASK                       0x000000FFu
#define IH_RING1_CLIENT_CFG_DATA__SOURCE_ID_MASK                       0x0000FF00u
#define IH_RING1_CLIENT_CFG_DATA__SOURCE_ID_MATCH_ENABLE_MASK          0x00010000u
#define IH_CHICKEN__ACTIVE_FCN_ID_PROT_ENABLE__SHIFT                   0x0u
#define IH_CHICKEN__DBGU_TRIGGER_ENABLE__SHIFT                         0x1u
#define IH_CHICKEN__CROSS_TRIGGER_ENABLE__SHIFT                        0x2u
#define IH_CHICKEN__MC_SPACE_FBPA_ENABLE__SHIFT                        0x3u
#define IH_CHICKEN__MC_SPACE_GPA_ENABLE__SHIFT                         0x4u
#define IH_CHICKEN__REG_FIREWALL_ENABLE__SHIFT                         0x5u
#define IH_CHICKEN__ACTIVE_FCN_ID_PROT_ENABLE_MASK                     0x00000001u
#define IH_CHICKEN__DBGU_TRIGGER_ENABLE_MASK                           0x00000002u
#define IH_CHICKEN__CROSS_TRIGGER_ENABLE_MASK                          0x00000004u
#define IH_CHICKEN__MC_SPACE_FBPA_ENABLE_MASK                          0x00000008u
#define IH_CHICKEN__MC_SPACE_GPA_ENABLE_MASK                           0x00000010u
#define IH_CHICKEN__REG_FIREWALL_ENABLE_MASK                           0x00000020u

/* 32-byte Interrupt Vector (IV) Ring Entry (8 dwords) */
#define RDNA4_IH_IV_ENTRY_BYTES             32u
#define RDNA4_IH_IV_ENTRY_DWORDS            8u

struct rdna4_ih_iv_entry {
    uint32_t dw[8];
};

/* IV Entry Decode Helpers (matching Linux ih_v7_0_decode_iv) */
#define RDNA4_IV_CLIENT_ID(dw0)             ((dw0) & 0xFFu)
#define RDNA4_IV_SRC_ID(dw0)                (((dw0) >> 8) & 0xFFu)
#define RDNA4_IV_RING_ID(dw0)               (((dw0) >> 16) & 0xFFu)
#define RDNA4_IV_VMID(dw0)                  (((dw0) >> 24) & 0x0Fu)
#define RDNA4_IV_VMID_SRC(dw0)              (((dw0) >> 31) & 0x01u)
#define RDNA4_IV_TIMESTAMP(dw1, dw2)        ((uint64_t)(dw1) | (((uint64_t)((dw2) & 0xFFFFu)) << 32))
#define RDNA4_IV_TIMESTAMP_SRC(dw2)         (((dw2) >> 31) & 0x01u)
#define RDNA4_IV_PASID(dw3)                 ((dw3) & 0xFFFFu)
#define RDNA4_IV_NODE_ID(dw3)               (((dw3) >> 16) & 0xFFu)
#define RDNA4_IV_SRC_DATA(entry, idx)       ((entry)->dw[4u + (idx)])

/* SOC21 / SOC24 IH Client IDs (from soc15_ih_clientid.h) */
enum rdna4_ih_client_id {
    SOC21_IH_CLIENTID_IH        = 0x00,
    SOC21_IH_CLIENTID_ATHUB     = 0x02,
    SOC21_IH_CLIENTID_BIF       = 0x03,
    SOC21_IH_CLIENTID_DCN       = 0x04,
    SOC21_IH_CLIENTID_ISP       = 0x05,
    SOC21_IH_CLIENTID_MP3       = 0x06,
    SOC21_IH_CLIENTID_RLC       = 0x07,
    SOC21_IH_CLIENTID_GFX       = 0x0A, /* GFX12 + SDMA 7.0.0 */
    SOC21_IH_CLIENTID_IMU       = 0x0B,
    SOC21_IH_CLIENTID_VCN1      = 0x0E,
    SOC21_IH_CLIENTID_THM       = 0x0F,
    SOC21_IH_CLIENTID_VCN       = 0x10,
    SOC21_IH_CLIENTID_VPE1      = 0x11,
    SOC21_IH_CLIENTID_VMC       = 0x12,
    SOC21_IH_CLIENTID_GRBM_CP   = 0x14,
    SOC21_IH_CLIENTID_ROM_SMUIO = 0x16,
    SOC21_IH_CLIENTID_DF        = 0x17,
    SOC21_IH_CLIENTID_VPE       = 0x18,
    SOC21_IH_CLIENTID_PWR       = 0x19,
    SOC21_IH_CLIENTID_LSDMA     = 0x1A,
    SOC21_IH_CLIENTID_UTCL2     = 0x1B,
    SOC21_IH_CLIENTID_MP0       = 0x1E,
    SOC21_IH_CLIENTID_MP1       = 0x1F
};

/* GFX12 / SDMA7 Source IDs (under SOC21_IH_CLIENTID_GFX = 0x0A, from irqsrcs_gfx_12_0_0.h) */
#define GFX_12_0_0__SRCID__UTCL2_FAULT                  0u
#define GFX_12_0_0__SRCID__SDMA_ATOMIC_RTN_DONE         48u
#define GFX_12_0_0__SRCID__SDMA_TRAP                    49u
#define GFX_12_0_0__SRCID__SDMA_SRBMWRITE               50u
#define GFX_12_0_0__SRCID__SDMA_CTXEMPTY                51u
#define GFX_12_0_0__SRCID__SDMA_PREEMPT                 52u
#define GFX_12_0_0__SRCID__SDMA_DOORBELL_INVALID        54u
#define GFX_12_0_0__SRCID__SDMA_QUEUE_HANG              55u
#define GFX_12_0_0__SRCID__SDMA_PAGE_FAULT              60u
#define GFX_12_0_0__SRCID__SDMA_VM_HOLE                 61u
#define GFX_12_0_0__SRCID__SDMA_FENCE                   70u
#define GFX_12_0_0__SRCID__CP_GENERIC_INT               177u
#define GFX_12_0_0__SRCID__CP_EOP_INTERRUPT             181u
#define GFX_12_0_0__SRCID__CP_BAD_OPCODE_ERROR          183u
#define GFX_12_0_0__SRCID__CP_PRIV_REG_FAULT            184u
#define GFX_12_0_0__SRCID__CP_PRIV_INSTR_FAULT          185u
#define GFX_12_0_0__SRCID__CP_CTX_EMPTY_INTERRUPT       187u
#define GFX_12_0_0__SRCID__CP_PREEMPT_ACK               194u
#define GFX_12_0_0__SRCID__CP_GPF                       195u
#define GFX_12_0_0__SRCID__GRBM_RD_TIMEOUT_ERROR        232u
#define GFX_12_0_0__SRCID__GRBM_REG_GUI_IDLE            233u
#define GFX_12_0_0__SRCID__SQ_INTERRUPT_ID              239u

/* VMC Source IDs (under SOC21_IH_CLIENTID_VMC = 0x12, from irqsrcs_vmc_1_0.h) */
#define VMC_1_0__SRCID__VM_FAULT                        0u
#define VMC_1_0__SRCID__VM_RETRY                        1u
#define VMC_1_0__SRCID__HUB_0_0                         16u
#define VMC_1_0__SRCID__HUB_0_1                         17u

/* Key DCN Source IDs (under SOC21_IH_CLIENTID_DCN = 0x04, from irqsrcs_dcn_1_0.h) */
#define DCN_1_0__SRCID__DC_D1_OTG_VSTARTUP              1u
#define DCN_1_0__SRCID__DC_D2_OTG_VSTARTUP              2u
#define DCN_1_0__SRCID__DC_D3_OTG_VSTARTUP              3u
#define DCN_1_0__SRCID__DC_D4_OTG_VSTARTUP              4u
#define DCN_1_0__SRCID__OTG1_VERTICAL_INTERRUPT0_CONTROL 7u
#define DCN_1_0__SRCID__OTG2_VERTICAL_INTERRUPT0_CONTROL 11u
#define DCN_1_0__SRCID__OTG3_VERTICAL_INTERRUPT0_CONTROL 15u
#define DCN_1_0__SRCID__OTG4_VERTICAL_INTERRUPT0_CONTROL 19u
#define DCN_1_0__SRCID__HUBP0_FLIP_INTERRUPT            93u
#define DCN_1_0__SRCID__HUBP1_FLIP_INTERRUPT            94u
#define DCN_1_0__SRCID__HUBP2_FLIP_INTERRUPT            95u
#define DCN_1_0__SRCID__HUBP3_FLIP_INTERRUPT            96u
#define DCN_1_0__SRCID__DC_HPD1_INTERRUPT               42u
#define DCN_1_0__SRCID__DC_HPD2_INTERRUPT               44u
#define DCN_1_0__SRCID__DC_HPD3_INTERRUPT               46u
#define DCN_1_0__SRCID__DC_HPD4_INTERRUPT               48u

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_IH_7_0_0_REGS_H */
