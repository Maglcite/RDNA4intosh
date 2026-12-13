/*
 * SPDX-License-Identifier: MIT
 *
 * GFX12 (RDNA 4 / Navi 44) PM4 Packet3 definitions and VGT event types.
 * Derived from upstream Linux drivers/gpu/drm/amd/amdgpu/nvd.h,
 * include/soc24_enum.h, and amdgpu/gfx_v12_0.c (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_PM4_GFX12_H
#define RDNA4_HW_PM4_GFX12_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* PM4 Packet Types */
#define RDNA4_PACKET_TYPE0                  0u
#define RDNA4_PACKET_TYPE1                  1u
#define RDNA4_PACKET_TYPE2                  2u
#define RDNA4_PACKET_TYPE3                  3u

/* PM4 Packet Header Builders (n = count - 1 dwords following header) */
#define RDNA4_PACKET0(reg, n)               (((uint32_t)RDNA4_PACKET_TYPE0 << 30) | \
                                             (((uint32_t)(reg) & 0xFFFFu) << 0) | \
                                             (((uint32_t)(n) & 0x3FFFu) << 16))

#define RDNA4_PACKET3(op, n)                (((uint32_t)RDNA4_PACKET_TYPE3 << 30) | \
                                             (((uint32_t)(op) & 0xFFu) << 8) | \
                                             (((uint32_t)(n) & 0x3FFFu) << 16))

#define RDNA4_PACKET3_COMPUTE(op, n)        (RDNA4_PACKET3((op), (n)) | (1u << 1))

/* Single-dword GFX12 NOP padding word: PACKET3(PACKET3_NOP, 0x3FFF) */
#define RDNA4_PM4_NOP_DWORD                 0xFFFF1000u

/* PM4 Packet3 Opcodes */
#define PACKET3_NOP                         0x10u
#define PACKET3_SET_BASE                    0x11u
#define PACKET3_CLEAR_STATE                 0x12u
#define PACKET3_DISPATCH_DIRECT             0x15u
#define PACKET3_DISPATCH_INDIRECT           0x16u
#define PACKET3_INDIRECT_BUFFER_END         0x17u
#define PACKET3_ATOMIC_GDS                  0x1Du
#define PACKET3_ATOMIC_MEM                  0x1Eu
#define PACKET3_COND_EXEC                   0x22u
#define PACKET3_DRAW_INDEX_INDIRECT         0x25u
#define PACKET3_DRAW_INDEX_2                0x27u
#define PACKET3_CONTEXT_CONTROL             0x28u
#define PACKET3_INDEX_TYPE                  0x2Au
#define PACKET3_DRAW_INDEX_AUTO             0x2Du
#define PACKET3_NUM_INSTANCES               0x2Fu
#define PACKET3_DRAW_INDEX_MULTI_AUTO       0x30u
#define PACKET3_INDIRECT_BUFFER_PRIV        0x32u
#define PACKET3_INDIRECT_BUFFER_CNST        0x33u
#define PACKET3_DRAW_INDEX_OFFSET_2         0x35u
#define PACKET3_WRITE_DATA                  0x37u
#define PACKET3_DRAW_INDEX_INDIRECT_MULTI   0x38u
#define PACKET3_DRAW_INDEX_MULTI_INST       0x3Au
#define PACKET3_WAIT_REG_MEM                0x3Cu
#define PACKET3_INDIRECT_BUFFER             0x3Fu
#define PACKET3_COPY_DATA                   0x40u
#define PACKET3_PFP_SYNC_ME                 0x42u
#define PACKET3_EVENT_WRITE                 0x46u
#define PACKET3_EVENT_WRITE_EOP             0x47u
#define PACKET3_EVENT_WRITE_EOS             0x48u
#define PACKET3_RELEASE_MEM                 0x49u
#define PACKET3_DMA_DATA                    0x50u
#define PACKET3_ACQUIRE_MEM                 0x58u
#define PACKET3_INDIRECT_BUFFER_PASID       0x5Cu
#define PACKET3_PRIME_UTCL2                 0x5Du
#define PACKET3_LOAD_UCONFIG_REG            0x5Eu
#define PACKET3_LOAD_SH_REG                 0x5Fu
#define PACKET3_LOAD_CONFIG_REG             0x60u
#define PACKET3_LOAD_CONTEXT_REG            0x61u
#define PACKET3_LOAD_SH_REG_INDEX           0x63u
#define PACKET3_SET_CONTEXT_REG             0x69u
#define PACKET3_SET_CONTEXT_REG_INDEX       0x6Au
#define PACKET3_SET_SH_REG_DI               0x72u
#define PACKET3_SET_CONTEXT_REG_INDIRECT    0x73u
#define PACKET3_SET_SH_REG_DI_MULTI         0x74u
#define PACKET3_SET_SH_REG                  0x76u
#define PACKET3_SET_SH_REG_OFFSET           0x77u
#define PACKET3_SET_UCONFIG_REG             0x79u
#define PACKET3_SET_UCONFIG_REG_INDEX       0x7Au
#define PACKET3_SWITCH_BUFFER               0x8Bu
#define PACKET3_FRAME_CONTROL               0x90u
#define PACKET3_WAIT_REG_MEM64              0x93u
#define PACKET3_HDP_FLUSH                   0x95u
#define PACKET3_COPY_DATA_RB                0x96u
#define PACKET3_DMA_DATA_FILL_MULTI         0x9Au
#define PACKET3_SET_SH_REG_INDEX            0x9Bu
#define PACKET3_DRAW_INDEX_INDIRECT_COUNT_MULTI 0x9Du
#define PACKET3_LOAD_CONTEXT_REG_INDEX      0x9Fu
#define PACKET3_RUN_LIST                    0xA5u
#define PACKET3_SET_Q_PREEMPTION_MODE       0xF0u

/* Register Space Base Offsets (dword offsets) */
#define PACKET3_SET_SH_REG_START            0x00002C00u
#define PACKET3_SET_SH_REG_END              0x00003000u
#define PACKET3_SET_CONTEXT_REG_START       0x0000A000u
#define PACKET3_SET_CONTEXT_REG_END         0x0000A400u
#define PACKET3_SET_UCONFIG_REG_START       0x0000C000u
#define PACKET3_SET_UCONFIG_REG_END         0x0000C400u

/* INDIRECT_BUFFER control dword fields */
#define PACKET3_INDIRECT_BUFFER_VALID       (1u << 23)
#define PACKET3_INDIRECT_BUFFER_VMID(x)     (((uint32_t)(x) & 0xFu) << 24)

/* WRITE_DATA control dword fields */
#define WRITE_DATA_DST_SEL(x)               (((uint32_t)(x) & 0xFu) << 8)
#define WRITE_DATA_DST_REG                  0u
#define WRITE_DATA_DST_TC_L2                2u
#define WRITE_DATA_DST_GDS                  3u
#define WRITE_DATA_DST_MEMORY               5u
#define WRITE_DATA_ADDR_INCR_DISABLE        (1u << 16)
#define WRITE_DATA_WR_CONFIRM               (1u << 20)
#define WRITE_DATA_CACHE_POLICY(x)          (((uint32_t)(x) & 0x3u) << 25)
#define WRITE_DATA_ENGINE_SEL(x)            (((uint32_t)(x) & 0x3u) << 30)
#define WRITE_DATA_ENGINE_ME                0u
#define WRITE_DATA_ENGINE_PFP               1u

/* WAIT_REG_MEM control dword fields */
#define WAIT_REG_MEM_FUNCTION(x)            (((uint32_t)(x) & 0x7u) << 0)
#define WAIT_REG_MEM_FUNC_ALWAYS            0u
#define WAIT_REG_MEM_FUNC_LT                1u
#define WAIT_REG_MEM_FUNC_LE                2u
#define WAIT_REG_MEM_FUNC_EQ                3u
#define WAIT_REG_MEM_FUNC_NE                4u
#define WAIT_REG_MEM_FUNC_GE                5u
#define WAIT_REG_MEM_FUNC_GT                6u
#define WAIT_REG_MEM_MEM_SPACE(x)           (((uint32_t)(x) & 0x3u) << 4) /* 0=reg, 1=mem */
#define WAIT_REG_MEM_OPERATION(x)           (((uint32_t)(x) & 0x3u) << 6) /* 0=wait, 1=wr_wait_wr */
#define WAIT_REG_MEM_ENGINE(x)              (((uint32_t)(x) & 0x1u) << 8) /* 0=ME, 1=PFP */

/* EVENT_WRITE dword 1 fields */
#define PACKET3_EVENT_WRITE_TYPE(x)         (((uint32_t)(x) & 0x3Fu) << 0)
#define PACKET3_EVENT_WRITE_INDEX(x)        (((uint32_t)(x) & 0xFu) << 8)
#define EVENT_INDEX_OTHER                   0u
#define EVENT_INDEX_SAMPLE_PIPELINESTAT     2u
#define EVENT_INDEX_CS_PARTIAL_FLUSH        4u
#define EVENT_INDEX_EOP                     5u

/* RELEASE_MEM dword 1 (event/GCR control) */
#define PACKET3_RELEASE_MEM_EVENT_TYPE(x)   (((uint32_t)(x) & 0x3Fu) << 0)
#define PACKET3_RELEASE_MEM_EVENT_INDEX(x)  (((uint32_t)(x) & 0xFu) << 8)
#define PACKET3_RELEASE_MEM_GCR_GLM_WB      (1u << 12)
#define PACKET3_RELEASE_MEM_GCR_GLM_INV     (1u << 13)
#define PACKET3_RELEASE_MEM_GCR_GLV_INV     (1u << 14)
#define PACKET3_RELEASE_MEM_GCR_GL1_INV     (1u << 15)
#define PACKET3_RELEASE_MEM_GCR_GL2_US      (1u << 16)
#define PACKET3_RELEASE_MEM_GCR_GL2_RANGE   (1u << 17)
#define PACKET3_RELEASE_MEM_GCR_GL2_DISCARD (1u << 19)
#define PACKET3_RELEASE_MEM_GCR_GL2_INV     (1u << 20)
#define PACKET3_RELEASE_MEM_GCR_GL2_WB      (1u << 21)
#define PACKET3_RELEASE_MEM_GCR_SEQ         (1u << 22)
#define PACKET3_RELEASE_MEM_CACHE_POLICY(x) (((uint32_t)(x) & 0x3u) << 25)
#define PACKET3_RELEASE_MEM_EXECUTE         (1u << 28)

/* RELEASE_MEM dword 2 (destination / data / interrupt selection) */
#define PACKET3_RELEASE_MEM_DST_SEL(x)      (((uint32_t)(x) & 0x3u) << 16)
#define PACKET3_RELEASE_MEM_INT_SEL(x)      (((uint32_t)(x) & 0x7u) << 24)
#define PACKET3_RELEASE_MEM_DATA_SEL(x)     (((uint32_t)(x) & 0x7u) << 29)
#define RELEASE_MEM_DATA_NONE               0u
#define RELEASE_MEM_DATA_IMM32              1u
#define RELEASE_MEM_DATA_IMM64              2u
#define RELEASE_MEM_DATA_GPU_CLOCK          3u
#define RELEASE_MEM_INT_NONE                0u
#define RELEASE_MEM_INT_ONLY                1u
#define RELEASE_MEM_INT_AFTER_WRITE_CONFIRM 2u

/* ACQUIRE_MEM GCR_CNTL dword (dword 7, bits [18:0]) */
#define PACKET3_ACQUIRE_MEM_GCR_GLI_INV(x)  (((uint32_t)(x) & 0x3u) << 0)
#define PACKET3_ACQUIRE_MEM_GCR_GL1_RANGE(x)(((uint32_t)(x) & 0x3u) << 2)
#define PACKET3_ACQUIRE_MEM_GCR_GLM_WB      (1u << 4)
#define PACKET3_ACQUIRE_MEM_GCR_GLM_INV     (1u << 5)
#define PACKET3_ACQUIRE_MEM_GCR_GLK_WB      (1u << 6)
#define PACKET3_ACQUIRE_MEM_GCR_GLK_INV     (1u << 7)
#define PACKET3_ACQUIRE_MEM_GCR_GLV_INV     (1u << 8)
#define PACKET3_ACQUIRE_MEM_GCR_GL1_INV     (1u << 9)
#define PACKET3_ACQUIRE_MEM_GCR_GL2_US      (1u << 10)
#define PACKET3_ACQUIRE_MEM_GCR_GL2_RANGE(x)(((uint32_t)(x) & 0x3u) << 11)
#define PACKET3_ACQUIRE_MEM_GCR_GL2_DISCARD (1u << 13)
#define PACKET3_ACQUIRE_MEM_GCR_GL2_INV     (1u << 14)
#define PACKET3_ACQUIRE_MEM_GCR_GL2_WB      (1u << 15)
#define PACKET3_ACQUIRE_MEM_GCR_SEQ(x)      (((uint32_t)(x) & 0x3u) << 16)
#define PACKET3_ACQUIRE_MEM_GCR_RANGE_IS_PA (1u << 18)

/* DMA_DATA flags */
#define PACKET3_DMA_DATA_ENGINE(x)          (((uint32_t)(x) & 0x1u) << 0)
#define PACKET3_DMA_DATA_SRC_CACHE_POLICY(x)(((uint32_t)(x) & 0x3u) << 13)
#define PACKET3_DMA_DATA_DST_SEL(x)         (((uint32_t)(x) & 0x3u) << 20)
#define PACKET3_DMA_DATA_DST_CACHE_POLICY(x)(((uint32_t)(x) & 0x3u) << 25)
#define PACKET3_DMA_DATA_SRC_SEL(x)         (((uint32_t)(x) & 0x3u) << 29)
#define PACKET3_DMA_DATA_CP_SYNC            (1u << 31)

/* GFX12 VGT_EVENT_TYPE (from soc24_enum.h) */
enum rdna4_vgt_event_type {
    VGT_EVENT_CACHE_FLUSH_TS             = 0x04,
    VGT_EVENT_CONTEXT_DONE               = 0x05,
    VGT_EVENT_CACHE_FLUSH                = 0x06,
    VGT_EVENT_CS_PARTIAL_FLUSH           = 0x07,
    VGT_EVENT_VS_PARTIAL_FLUSH           = 0x0F,
    VGT_EVENT_PS_PARTIAL_FLUSH           = 0x10,
    VGT_EVENT_CACHE_FLUSH_AND_INV_TS     = 0x14,
    VGT_EVENT_CACHE_FLUSH_AND_INV        = 0x16,
    VGT_EVENT_SAMPLE_PIPELINESTAT        = 0x1E,
    VGT_EVENT_VGT_FLUSH                  = 0x24,
    VGT_EVENT_BOTTOM_OF_PIPE_TS          = 0x28,
    VGT_EVENT_DB_CACHE_FLUSH_AND_INV     = 0x2A,
    VGT_EVENT_FLUSH_AND_INV_DB_DATA_TS   = 0x2B,
    VGT_EVENT_FLUSH_AND_INV_DB_META      = 0x2C,
    VGT_EVENT_FLUSH_AND_INV_CB_DATA_TS   = 0x2D,
    VGT_EVENT_FLUSH_AND_INV_CB_META      = 0x2E,
    VGT_EVENT_CS_DONE                    = 0x2F,
    VGT_EVENT_PS_DONE                    = 0x30,
    VGT_EVENT_DRAW_DONE                  = 0x3F
};

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_PM4_GFX12_H */
