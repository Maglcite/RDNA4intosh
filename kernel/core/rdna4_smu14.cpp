/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * SMU 14.0.2 / 14.0.3 (Navi 44 / Navi 48 MP1) C2PMSG mailbox, DPM performance
 * profiles (unlocking 3130 MHz GFXCLK & 2500 MHz / 20 Gbps GDDR6 UCLK),
 * GFXOFF control, and SmuMetrics_t live telemetry.
 *
 * Mailbox protocol and PPSMC command sequences derived from upstream Linux
 * amdgpu smu_v14_0_2_ppt.c / smu_v14_0.c / smu_cmn.c
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "rdna4_smu14.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/ip_discovery.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/smu_14_0_2_regs.h"

#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
#include <kern/clock.h>
#include <kern/thread_call.h>
#include <pexpert/pexpert.h>
#endif

#define SMU14_MAILBOX_TIMEOUT_US       2000000u /* 2 s mailbox poll timeout */
#define SMU14_FW_READY_TIMEOUT_MS      500u     /* 500 ms MP1_FIRMWARE_FLAGS poll */
#define SMU14_BUSY_RETRY_COUNT         10u
#define SMU14_BUSY_THRESHOLD_PCT       5u       /* Matches smu_v14_0_2_ppt.c:627 */
#define SMU14_METRICS_TORN_RETRIES     3u       /* Retry budget on MetricsCounter tear */

/* THM 14.0.2 BAR5 dword offsets (thm_14_0_2_offset.h, base 0x59800 / 4 = 0x16600) */
#define SMU14_THM_DEFAULT_BASE_DWORD   0x16600u
#define SMU14_REG_THM_TCON_CUR_TMP     0x0000u
#define SMU14_REG_CG_TACH_STATUS       0x0015u

#define SMU14_AUTOBOOST_MAX_DEVICES    4u
#define SMU14_AUTOBOOST_REARM_MIN_MS   50u

static_assert((offsetof(struct smu14_metrics_t, MetricsCounter) % 4u) == 0u,
              "SmuMetrics_t::MetricsCounter must be 4-byte aligned");

/* Upstream Linux commit 239d0ccf567c (smu_v14_0.h:54): round up integer-truncated
 * soft max frequencies by +1 MHz so discrete DPM ceilings (e.g. 1258.5 MHz UCLK)
 * are never locked out of the top P-state. */
#define SMU14_SOFT_FREQ_ROUND(x)       (((x) < 0xFFFEu) ? ((x) + 1u) : (x))

/* SMU 14.0.2 Deep Sleep feature mask (smu14_driver_if_v14_0.h:56-61):
 * DS_GFXCLK(10) | DS_SOCCLK(11) | DS_FCLK(12) | DS_LCLK(13) | DS_UCLK(15) */
#define SMU14_DS_FEATURES_LOW_MASK     ((1u << 10) | (1u << 11) | (1u << 12) | (1u << 13) | (1u << 15))

/* Navi 44 XT (RX 9060 XT 16GB) fallback clock targets when DPM query is unavailable */
#define SMU14_NAVI44_MIN_GFXCLK_MHZ    500u     /* Idle GFXCLK fallback */
#define SMU14_NAVI44_MAX_GFXCLK_MHZ    3130u    /* 3.13 GHz boost fallback */
#define SMU14_NAVI44_PERF_MIN_GFX_MHZ  2000u    /* Responsive 3D floor */
#define SMU14_NAVI44_MIN_UCLK_MHZ      96u      /* Idle UCLK fallback */
#define SMU14_NAVI44_MAX_UCLK_MHZ      1258u    /* 20.1 Gbps GDDR6 (16x UCLK) fallback */
#define SMU14_NAVI44_ABS_MAX_CLK_MHZ   4000u    /* Sanity bound for user clocks */

#define SMU14_GART_UC_PTE_FLAGS \
    (AMDGPU_PTE_VALID | AMDGPU_PTE_SYSTEM | AMDGPU_PTE_SNOOPED | \
     AMDGPU_PTE_EXECUTABLE | AMDGPU_PTE_READABLE | AMDGPU_PTE_WRITEABLE | \
     AMDGPU_PTE_MTYPE_UC | AMDGPU_PTE_IS_PTE)

/* Match upstream smu_safe_u16_nn() (smu_v14_0_2_ppt.c:672,678,699): clamp
 * negative/0xFFFF N/A activity sentinels to 0. */
static inline uint32_t smu14_safe_u16(uint16_t v)
{
    return ((int16_t)v < 0) ? 0u : (uint32_t)v;
}

static inline uint32_t smu14_clk_freq_param(enum smu14_ppclk clk, uint32_t mhz)
{
    return ((((uint32_t)clk) & 0xFFFFu) << 16) | (mhz & 0xFFFFu);
}

static inline uint64_t smu14_buf_mc_addr(const struct rdna4_dma_buf *buf)
{
    return (buf->gpu_addr != 0ULL) ? buf->gpu_addr : buf->dma_addr;
}

static int smu14_dma_alloc(struct rdna4_device *adev,
                           struct rdna4_dma_buf *buf,
                           uint64_t size)
{
    uint32_t flags = RDNA4_DMA_COHERENT | RDNA4_DMA_UNCACHED |
                     RDNA4_DMA_CONTIGUOUS | RDNA4_DMA_ZERO;
    int rc = rdna4_dma_alloc(buf, size, RDNA4_PAGE_SIZE, flags);
    if (rc != RDNA4_OK)
        return rc;

    if (adev->gmc.initialized) {
        rc = rdna4_gmc12_gart_map(adev, buf, SMU14_GART_UC_PTE_FLAGS);
        if (rc != RDNA4_OK) {
            rdna4_dma_free_guarded(adev, buf);
            return rc;
        }
    }

    return RDNA4_OK;
}

static void smu14_dma_free(struct rdna4_device *adev, struct rdna4_dma_buf *buf)
{
    if (!buf || !buf->cpu_addr)
        return;

    if (buf->gpu_addr != 0ULL && adev != NULL && adev->gmc.initialized)
        rdna4_gmc12_gart_unmap(adev, buf);

    rdna4_dma_free_guarded(adev, buf);
}

static uint32_t smu14_rreg32_smn(struct rdna4_device *adev, uint32_t smn_addr)
{
    /* Delegate to shared rdna4_smn_rreg32 so SMN reads serialize under the
     * exact same mmio_indirect_lock spinlock as BAR5 >512 KiB indirect MMIO. */
    return rdna4_smn_rreg32(adev, smn_addr);
}

static void smu14_wait_fw_ready_locked(struct rdna4_device *adev)
{
    uint32_t flags      = 0u;
    uint32_t elapsed_ms = 0u;

    /* Match smu_v14_0_check_fw_status (smu_v14_0.c:213-230): poll MP1_FIRMWARE_FLAGS
     * for INTERRUPTS_ENABLED up to 500 ms before posting the first mailbox message. */
    while (elapsed_ms <= SMU14_FW_READY_TIMEOUT_MS) {
        if (RDNA4_UNLIKELY(adev->device_lost))
            return;

        flags = smu14_rreg32_smn(adev, SMU14_MP1_FIRMWARE_FLAGS_SMN_ADDR);
        if (RDNA4_UNLIKELY(flags == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(adev)) {
                adev->device_lost = true;
                return;
            }
        } else if (RDNA4_REG_GET_FIELD(flags, MP1_CRU1_MP1_FIRMWARE_FLAGS,
                                       INTERRUPTS_ENABLED) != 0u) {
            RDNA4_INFO("smu14: MP1 firmware ready (MP1_FIRMWARE_FLAGS=0x%08x, %u ms)\n",
                       flags, elapsed_ms);
            return;
        }

        if (elapsed_ms == SMU14_FW_READY_TIMEOUT_MS)
            break;

        rdna4_msleep(1u);
        elapsed_ms += 1u;
    }

    RDNA4_WARN("smu14: MP1_FIRMWARE_FLAGS.INTERRUPTS_ENABLED not observed after %u ms (val=0x%08x); proceeding to TestMessage\n",
               SMU14_FW_READY_TIMEOUT_MS, flags);
}

static int smu14_decode_resp(uint32_t resp)
{
    switch (resp) {
    case PPSMC_Result_OK:
        return RDNA4_OK;
    case 0u:
        return RDNA4_ERR_TIMEOUT;
    case PPSMC_Result_CmdRejectedBusy:
        return RDNA4_ERR_BUSY;
    case PPSMC_Result_CmdRejectedPrereq:
        return RDNA4_ERR_INVAL;
    case PPSMC_Result_UnknownCmd:
        return RDNA4_ERR_NOSYS;
    case PPSMC_Result_Failed:
    default:
        return RDNA4_ERR_IO;
    }
}

static int smu14_poll_resp(struct rdna4_device *adev, uint32_t *out_resp)
{
    uint32_t resp = 0;
    uint32_t elapsed = 0;
    const uint32_t spin_limit_us = 1000u;

    while (elapsed <= SMU14_MAILBOX_TIMEOUT_US) {
        if (RDNA4_UNLIKELY(adev->device_lost))
            return RDNA4_ERR_NODEV;

        resp = RREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_90);
        if (RDNA4_UNLIKELY(resp == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(adev)) {
                adev->device_lost = true;
                return RDNA4_ERR_NODEV;
            }
        }

        if (resp != 0u) {
            if (out_resp)
                *out_resp = resp;
            return RDNA4_OK;
        }

        if (elapsed < spin_limit_us) {
            rdna4_udelay(10u);
            elapsed += 10u;
        } else {
            rdna4_msleep(1u);
            elapsed += 1000u;
        }
    }

    if (out_resp)
        *out_resp = 0u;
    return RDNA4_ERR_TIMEOUT;
}

static int smu14_send_msg_locked(struct rdna4_device *adev,
                                 uint32_t msg,
                                 uint32_t param,
                                 uint32_t *read_arg)
{
    if (RDNA4_UNLIKELY(adev->device_lost))
        return RDNA4_ERR_NODEV;

    uint32_t resp = 0;
    int rc = RDNA4_OK;

    for (uint32_t attempt = 0; attempt < SMU14_BUSY_RETRY_COUNT; attempt++) {
        /* 1. Wait until previous SMU command has completed (RESP != 0).
         * Skip pre-poll on the very first cold-boot message (smu_cmn.c:534-537)
         * because C2PMSG_90 starts at 0 before SMU_FW_RUNTIME. */
        if (adev->smu.msg_sent) {
            rc = smu14_poll_resp(adev, &resp);
            if (rc != RDNA4_OK) {
                RDNA4_ERR("smu14: pre-send RESP poll failed for msg 0x%02x (rc=%d)\n", msg, rc);
                return rc;
            }
        }

        /* 2. Clear RESP = 0, write ARG0, then write MSG to trigger MP1 IRQ. */
        WREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_90, 0u);
        WREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_82, param);
        WREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_66, msg);
        adev->smu.msg_sent = true;

        /* 3. Poll RESP until SMU writes non-zero result code. */
        rc = smu14_poll_resp(adev, &resp);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("smu14: msg 0x%02x (param=0x%08x) timed out (rc=%d, c66=0x%08x c82=0x%08x c90=0x%08x flags=0x%08x)\n",
                  msg, param, rc,
                  RREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_66),
                  RREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_82),
                  RREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_90),
                  adev->is_simulated ? 0u : smu14_rreg32_smn(adev, SMU14_MP1_FIRMWARE_FLAGS_SMN_ADDR));
            return rc;
        }

        if (read_arg != NULL)
            *read_arg = RREG32_SOC24(adev, RDNA4_MP1_HWIP, 0, regMP1_SMN_C2PMSG_82);

        rc = smu14_decode_resp(resp);
        if (rc == RDNA4_OK)
            return RDNA4_OK;

        if (rc == RDNA4_ERR_BUSY) {
            rdna4_msleep(1u);
            continue;
        }

        /* SetAllowedFeaturesMaskLow/High are rejected with CmdRejectedPrereq (0xfd)
         * when SCPM is enabled in PMFW (amdgpu_smu.c:1815-1825); keep boot log clean. */
        if ((msg == PPSMC_MSG_SetAllowedFeaturesMaskLow ||
             msg == PPSMC_MSG_SetAllowedFeaturesMaskHigh) &&
            resp == PPSMC_Result_CmdRejectedPrereq) {
            RDNA4_DBG("smu14: msg 0x%02x (param=0x%08x) skipped by SCPM (resp=0x%02x)\n",
                      msg, param, resp);
        } else {
            RDNA4_ERR("smu14: msg 0x%02x (param=0x%08x) rejected with resp=0x%02x (rc=%d)\n",
                      msg, param, resp, rc);
        }
        return rc;
    }

    RDNA4_ERR("smu14: msg 0x%02x stayed busy after %u retries\n", msg, SMU14_BUSY_RETRY_COUNT);
    return RDNA4_ERR_BUSY;
}

extern "C" int rdna4_smu14_send_msg_with_param(struct rdna4_device *adev,
                                               uint32_t msg,
                                               uint32_t param,
                                               uint32_t *read_arg)
{
    if (!adev)
        return RDNA4_ERR_INVAL;

    if (adev->smu.lock)
        rdna4_mutex_lock(adev->smu.lock);

    int rc = smu14_send_msg_locked(adev, msg, param, read_arg);

    if (adev->smu.lock)
        rdna4_mutex_unlock(adev->smu.lock);

    return rc;
}

static void smu14_query_dpm_bounds_locked(struct rdna4_device *adev)
{
    struct rdna4_smu_state *smu = &adev->smu;
    uint32_t min_gfx = 0u, max_gfx = 0u;
    uint32_t min_uclk = 0u, max_uclk = 0u;
    uint32_t min_fclk = 0u, max_fclk = 0u;
    uint32_t min_soc = 0u, max_soc = 0u;

    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMinDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, 0u), &min_gfx) != RDNA4_OK) {
        min_gfx = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMaxDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, 0u), &max_gfx) != RDNA4_OK) {
        max_gfx = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMinDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_UCLK, 0u), &min_uclk) != RDNA4_OK) {
        min_uclk = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMaxDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_UCLK, 0u), &max_uclk) != RDNA4_OK) {
        max_uclk = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMinDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_FCLK, 0u), &min_fclk) != RDNA4_OK) {
        min_fclk = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMaxDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_FCLK, 0u), &max_fclk) != RDNA4_OK) {
        max_fclk = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMinDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, 0u), &min_soc) != RDNA4_OK) {
        min_soc = 0u;
    }
    if (smu14_send_msg_locked(adev, PPSMC_MSG_GetMaxDpmFreq,
                              smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, 0u), &max_soc) != RDNA4_OK) {
        max_soc = 0u;
    }

    smu->max_gfxclk_mhz = (max_gfx > 0u && max_gfx <= SMU14_NAVI44_ABS_MAX_CLK_MHZ)
                              ? max_gfx : SMU14_NAVI44_MAX_GFXCLK_MHZ;
    smu->min_gfxclk_mhz = (min_gfx > 0u && min_gfx <= smu->max_gfxclk_mhz)
                              ? min_gfx : RDNA4_MIN(SMU14_NAVI44_MIN_GFXCLK_MHZ, smu->max_gfxclk_mhz);
    smu->max_uclk_mhz   = (max_uclk > 0u && max_uclk <= SMU14_NAVI44_ABS_MAX_CLK_MHZ)
                              ? max_uclk : SMU14_NAVI44_MAX_UCLK_MHZ;
    smu->min_uclk_mhz   = (min_uclk > 0u && min_uclk <= smu->max_uclk_mhz)
                              ? min_uclk : RDNA4_MIN(SMU14_NAVI44_MIN_UCLK_MHZ, smu->max_uclk_mhz);
    smu->max_fclk_mhz   = (max_fclk > 0u && max_fclk <= SMU14_NAVI44_ABS_MAX_CLK_MHZ) ? max_fclk : 0u;
    smu->min_fclk_mhz   = (min_fclk > 0u && min_fclk <= smu->max_fclk_mhz) ? min_fclk : 0u;
    smu->max_socclk_mhz = (max_soc > 0u && max_soc <= SMU14_NAVI44_ABS_MAX_CLK_MHZ) ? max_soc : 0u;
    smu->min_socclk_mhz = (min_soc > 0u && min_soc <= smu->max_socclk_mhz) ? min_soc : 0u;

    adev->hw_info.max_engine_clk_khz = smu->max_gfxclk_mhz * 1000u;
    adev->hw_info.max_memory_clk_khz = smu->max_uclk_mhz * 1000u;

    RDNA4_INFO("smu14: DPM bounds GFXCLK=%u..%u MHz, UCLK=%u..%u MHz, FCLK=%u..%u MHz, SOCCLK=%u..%u MHz\n",
               smu->min_gfxclk_mhz, smu->max_gfxclk_mhz,
               smu->min_uclk_mhz, smu->max_uclk_mhz,
               smu->min_fclk_mhz, smu->max_fclk_mhz,
               smu->min_socclk_mhz, smu->max_socclk_mhz);
}

/* =========================================================================
 * Clean-room Kernel Auto Busy-Boost (100 ms sliding window, 12% duty, 2 s hold)
 * ========================================================================= */
struct smu14_autoboost_slot {
    uint32_t                        in_use;
    struct rdna4_device            *owner;
    struct rdna4_smu14_boost_window win;
    uint32_t                        win_lock;
    uint32_t                        call_refs;
    uint32_t                        in_flight;   /* handler invocations currently executing */
    uint32_t                        kick_pending;
    bool                            enabled;
    bool                            stopping;
    bool                            hw_boosted;
    bool                            manual_clocks_active;
#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
    thread_call_t                   call;
#endif
};

static struct smu14_autoboost_slot g_autoboost_slots[SMU14_AUTOBOOST_MAX_DEVICES];

static struct smu14_autoboost_slot *smu14_autoboost_find(const struct rdna4_device *adev)
{
    if (!adev)
        return NULL;
    for (uint32_t i = 0u; i < SMU14_AUTOBOOST_MAX_DEVICES; ++i) {
        if (__atomic_load_n(&g_autoboost_slots[i].owner, __ATOMIC_ACQUIRE) == adev)
            return &g_autoboost_slots[i];
    }
    return NULL;
}

extern "C" bool rdna4_smu14_boost_window_note(struct rdna4_smu14_boost_window *w,
                                              uint64_t now_ns,
                                              uint64_t job_busy_ns)
{
    if (!w)
        return false;
    if (job_busy_ns == 0ULL)
        return w->boosted;

    if (job_busy_ns > RDNA4_SMU14_AUTOBOOST_SAMPLE_CAP_NS)
        job_busy_ns = RDNA4_SMU14_AUTOBOOST_SAMPLE_CAP_NS;

    if (w->window_start_ns == 0ULL ||
        now_ns < w->window_start_ns ||
        (now_ns - w->window_start_ns) >= RDNA4_SMU14_AUTOBOOST_WINDOW_NS) {
        w->window_start_ns = now_ns;
        w->busy_ns         = job_busy_ns;
    } else {
        uint64_t sum = w->busy_ns + job_busy_ns;
        w->busy_ns = (sum > RDNA4_SMU14_AUTOBOOST_WINDOW_NS)
                         ? RDNA4_SMU14_AUTOBOOST_WINDOW_NS
                         : sum;
    }

    if (w->busy_ns >= RDNA4_SMU14_AUTOBOOST_THRESHOLD_NS) {
        w->boosted        = true;
        w->boost_until_ns = now_ns + RDNA4_SMU14_AUTOBOOST_HOLD_NS;
    } else if (w->boosted && now_ns >= w->boost_until_ns) {
        w->boosted = false;
    }

    return w->boosted;
}

extern "C" bool rdna4_smu14_boost_window_expired(struct rdna4_smu14_boost_window *w,
                                                 uint64_t now_ns)
{
    if (!w || !w->boosted)
        return false;

    if (now_ns >= w->boost_until_ns) {
        w->boosted         = false;
        w->window_start_ns = 0ULL;
        w->busy_ns         = 0ULL;
        return true;
    }

    return false;
}

static void smu14_autoboost_reset_window(struct smu14_autoboost_slot *slot)
{
    if (!slot)
        return;
    while (__atomic_exchange_n(&slot->win_lock, 1u, __ATOMIC_ACQUIRE) != 0u)
        rdna4_cpu_relax();
    memset(&slot->win, 0, sizeof(slot->win));
    __atomic_store_n(&slot->win_lock, 0u, __ATOMIC_RELEASE);
}

static int smu14_apply_autoboost_locked(struct rdna4_device *adev, bool engage)
{
    struct rdna4_smu_state *smu = &adev->smu;
    if (RDNA4_UNLIKELY(adev->device_lost || !smu->initialized))
        return RDNA4_ERR_NODEV;

    const uint32_t max_gfx  = smu->max_gfxclk_mhz ? smu->max_gfxclk_mhz : SMU14_NAVI44_MAX_GFXCLK_MHZ;
    const uint32_t max_uclk = smu->max_uclk_mhz ? smu->max_uclk_mhz : SMU14_NAVI44_MAX_UCLK_MHZ;

    const uint32_t gfx_min  = engage ? max_gfx  : 0u;
    const uint32_t uclk_min = engage ? max_uclk : 0u;
    const uint32_t fclk_min = engage ? smu->max_fclk_mhz : 0u;
    const uint32_t soc_min  = engage ? smu->max_socclk_mhz : 0u;

    int rc = RDNA4_OK;
    if (engage) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, 0xFFFFu), NULL);
        if (rc != RDNA4_OK)
            return rc;
    }
    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, gfx_min), NULL);
    if (rc != RDNA4_OK)
        return rc;

    if (engage) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_UCLK, 0xFFFFu), NULL);
        if (rc != RDNA4_OK)
            return rc;
    }
    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_UCLK, uclk_min), NULL);
    if (rc != RDNA4_OK)
        return rc;

    if (smu->max_fclk_mhz > 0u) {
        if (engage) {
            (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                        smu14_clk_freq_param(SMU14_PPCLK_FCLK, 0xFFFFu), NULL);
        }
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_FCLK, fclk_min), NULL);
    }
    if (smu->max_socclk_mhz > 0u) {
        if (engage) {
            (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                        smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, 0xFFFFu), NULL);
        }
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, soc_min), NULL);
    }

    /*
     * Disable Deep Sleep during active 3D auto-boost (matching HIGH_DPM) so default
     * FULLSCREEN_3D does not micro-dip clocks between frames; re-enable on idle release.
     */
    if (engage && !smu->ds_disabled) {
        if (smu14_send_msg_locked(adev, PPSMC_MSG_DisableSmuFeaturesLow,
                                  SMU14_DS_FEATURES_LOW_MASK, NULL) == RDNA4_OK) {
            smu->ds_disabled = true;
        }
    } else if (!engage && smu->ds_disabled && smu->active_profile != 2u) {
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_EnableSmuFeaturesLow,
                                    SMU14_DS_FEATURES_LOW_MASK, NULL);
        smu->ds_disabled = false;
    }

    return RDNA4_OK;
}

#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
static void smu14_autoboost_run(struct smu14_autoboost_slot *slot);

/*
 * Thread-call entry point. `in_flight` is what lets smu14_autoboost_stop() tell whether this
 * handler is executing: thread_call_cancel_wait() is declared in the SDK but is not exported to
 * third-party kexts on macOS 26 (kmutil cannot bind it into the AuxKC), so teardown has to work
 * with thread_call_cancel() plus an explicit in-flight marker.
 */
static void smu14_autoboost_thread_call(thread_call_param_t param0,
                                        thread_call_param_t param1)
{
    (void)param1;
    struct smu14_autoboost_slot *slot = (struct smu14_autoboost_slot *)param0;
    if (!slot)
        return;

    __atomic_fetch_add(&slot->in_flight, 1u, __ATOMIC_ACQ_REL);
    smu14_autoboost_run(slot);
    __atomic_fetch_sub(&slot->in_flight, 1u, __ATOMIC_RELEASE);
}

static void smu14_autoboost_run(struct smu14_autoboost_slot *slot)
{
    __atomic_store_n(&slot->kick_pending, 0u, __ATOMIC_RELEASE);

    struct rdna4_device *adev = __atomic_load_n(&slot->owner, __ATOMIC_ACQUIRE);
    if (!adev ||
        __atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE) ||
        adev->device_lost ||
        !adev->smu.initialized ||
        !adev->smu.lock) {
        return;
    }

    rdna4_mutex_lock(adev->smu.lock);

    if (__atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE) ||
        adev->device_lost ||
        !adev->smu.initialized) {
        rdna4_mutex_unlock(adev->smu.lock);
        return;
    }

    /* Never override or downgrade explicit HIGH_DPM (profile=2) or manual clocks */
    if (adev->smu.active_profile == 2u ||
        __atomic_load_n(&slot->manual_clocks_active, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&slot->hw_boosted, false, __ATOMIC_RELEASE);
        rdna4_mutex_unlock(adev->smu.lock);
        return;
    }

    while (__atomic_exchange_n(&slot->win_lock, 1u, __ATOMIC_ACQUIRE) != 0u)
        rdna4_cpu_relax();
    const uint64_t now_ns = rdna4_time_ns();
    (void)rdna4_smu14_boost_window_expired(&slot->win, now_ns);
    const bool     want_boost = slot->win.boosted;
    const uint64_t until_ns   = slot->win.boost_until_ns;
    __atomic_store_n(&slot->win_lock, 0u, __ATOMIC_RELEASE);

    const bool cur_hw = __atomic_load_n(&slot->hw_boosted, __ATOMIC_RELAXED);
    if (want_boost && !cur_hw) {
        if (smu14_apply_autoboost_locked(adev, true) == RDNA4_OK) {
            __atomic_store_n(&slot->hw_boosted, true, __ATOMIC_RELEASE);
            RDNA4_INFO("smu14: autoboost engaged (gfx>=%u MHz, uclk>=%u MHz)\n",
                       adev->smu.max_gfxclk_mhz ? adev->smu.max_gfxclk_mhz : SMU14_NAVI44_MAX_GFXCLK_MHZ,
                       adev->smu.max_uclk_mhz ? adev->smu.max_uclk_mhz : SMU14_NAVI44_MAX_UCLK_MHZ);
        }
    } else if (!want_boost && cur_hw) {
        (void)smu14_apply_autoboost_locked(adev, false);
        __atomic_store_n(&slot->hw_boosted, false, __ATOMIC_RELEASE);
        RDNA4_INFO("smu14: autoboost released (returned to idle DPM)\n");
    }

    const bool rearm = want_boost &&
                       __atomic_load_n(&slot->hw_boosted, __ATOMIC_RELAXED) &&
                       !__atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE) &&
                       !adev->device_lost;
    uint32_t delay_ms = 0u;
    if (rearm) {
        const uint64_t now2   = rdna4_time_ns();
        const uint64_t rem_ns = (until_ns > now2) ? (until_ns - now2) : 0ULL;
        uint64_t rem_ms       = (rem_ns + 999999ULL) / 1000000ULL;
        const uint64_t max_ms = (RDNA4_SMU14_AUTOBOOST_HOLD_NS / 1000000ULL) + 100ULL;
        if (rem_ms < SMU14_AUTOBOOST_REARM_MIN_MS)
            rem_ms = SMU14_AUTOBOOST_REARM_MIN_MS;
        if (rem_ms > max_ms)
            rem_ms = max_ms;
        delay_ms = (uint32_t)rem_ms;
    }

    rdna4_mutex_unlock(adev->smu.lock);

    /*
     * Re-arm under the same call_refs protocol the hot path uses. smu14_autoboost_stop() drains
     * call_refs before it cancels; without this guard a handler could queue a fresh invocation
     * after that cancel and before the call is freed.
     */
    if (rearm) {
        __atomic_fetch_add(&slot->call_refs, 1u, __ATOMIC_ACQ_REL);
        if (!__atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE) && slot->call != NULL) {
            uint64_t deadline = 0ULL;
            clock_interval_to_deadline(delay_ms, 1000000u, &deadline);
            (void)thread_call_enter_delayed(slot->call, deadline);
        }
        __atomic_fetch_sub(&slot->call_refs, 1u, __ATOMIC_RELEASE);
    }
}
#endif /* KERNEL && !RDNA4_HOST_SIM */

static void smu14_autoboost_init_locked(struct rdna4_device *adev)
{
    bool enabled = true;
#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
    uint32_t boot_val = 1u;
    if (PE_parse_boot_argn("rdna4_autoboost", &boot_val, sizeof(boot_val)))
        enabled = (boot_val != 0u);
#endif

    struct smu14_autoboost_slot *slot = NULL;
    for (uint32_t i = 0u; i < SMU14_AUTOBOOST_MAX_DEVICES; ++i) {
        uint32_t expected = 0u;
        if (__atomic_compare_exchange_n(&g_autoboost_slots[i].in_use, &expected, 1u,
                                        false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            slot = &g_autoboost_slots[i];
            break;
        }
    }
    if (!slot) {
        RDNA4_WARN("smu14: no free autoboost slot; disabling kernel auto busy-boost\n");
        adev->hw_info.marketing_flags &= ~RDNA4_CAP_AUTO_BUSY_BOOST;
        return;
    }

    memset(&slot->win, 0, sizeof(slot->win));
    slot->win_lock             = 0u;
    slot->call_refs            = 0u;
    slot->kick_pending         = 0u;
    slot->stopping             = false;
    slot->hw_boosted           = false;
    slot->manual_clocks_active = false;
    slot->enabled              = enabled;

#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
    /* Reuse a call that a previous stop had to leave allocated (see smu14_autoboost_stop). */
    if (enabled && slot->call == NULL) {
        slot->call = thread_call_allocate_with_options(smu14_autoboost_thread_call,
                                                       slot,
                                                       THREAD_CALL_PRIORITY_KERNEL,
                                                       THREAD_CALL_OPTIONS_ONCE);
        if (!slot->call) {
            RDNA4_WARN("smu14: thread_call_allocate_with_options failed; autoboost disabled\n");
            slot->enabled = false;
        }
    }
#endif

    if (slot->enabled)
        adev->hw_info.marketing_flags |= RDNA4_CAP_AUTO_BUSY_BOOST;
    else
        adev->hw_info.marketing_flags &= ~RDNA4_CAP_AUTO_BUSY_BOOST;

    __atomic_store_n(&slot->owner, adev, __ATOMIC_RELEASE);
}

/*
 * Must be called WITHOUT holding adev->smu.lock so an in-flight smu14_autoboost_thread_call()
 * can never deadlock against the teardown below.
 */
static void smu14_autoboost_stop(struct rdna4_device *adev, bool *out_was_hw_boosted)
{
    if (out_was_hw_boosted)
        *out_was_hw_boosted = false;

    struct smu14_autoboost_slot *slot = smu14_autoboost_find(adev);
    if (!slot)
        return;

    __atomic_store_n(&slot->stopping, true, __ATOMIC_RELEASE);
    __atomic_store_n(&slot->enabled, false, __ATOMIC_RELEASE);
    __atomic_store_n(&slot->owner, NULL, __ATOMIC_RELEASE);

    /* Wait for any lock-free hot-path thread_call_enter() caller to exit */
    for (uint32_t i = 0u; i < 2000u; ++i) {
        if (__atomic_load_n(&slot->call_refs, __ATOMIC_ACQUIRE) == 0u)
            break;
        rdna4_udelay(50u);
    }

#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
    if (slot->call != NULL) {
        /*
         * thread_call_cancel_wait() is declared in the SDK but is not exported to third-party
         * kexts on macOS 26 (kmutil refuses to link it into the AuxKC), so teardown works with
         * thread_call_cancel() plus the in_flight marker:
         *
         *   TRUE  - nothing was dequeued, and no new invocation can be queued (stopping is set
         *           and the call_refs drain above guarantees no enterer is in flight, including
         *           the handler's own re-arm). Once in_flight reaches 0 the call is provably
         *           idle and can be freed.
         *   FALSE - an invocation was already dequeued and may still start, so there is no point
         *           at which the call can be proven idle. It is left allocated and reused by the
         *           next start; a late invocation is harmless because the handler returns as soon
         *           as it sees slot->stopping, and the slot is static storage.
         */
        if (thread_call_cancel(slot->call)) {
            for (uint32_t i = 0u; i < 2000u; ++i) {
                if (__atomic_load_n(&slot->in_flight, __ATOMIC_ACQUIRE) == 0u)
                    break;
                rdna4_udelay(50u);
            }
            if (__atomic_load_n(&slot->in_flight, __ATOMIC_ACQUIRE) == 0u) {
                (void)thread_call_free(slot->call);
                slot->call = NULL;
            }
        }
    }
#endif

    if (out_was_hw_boosted)
        *out_was_hw_boosted = __atomic_load_n(&slot->hw_boosted, __ATOMIC_ACQUIRE);

    memset(&slot->win, 0, sizeof(slot->win));
    slot->hw_boosted           = false;
    slot->manual_clocks_active = false;
    slot->kick_pending         = 0u;
    slot->stopping             = false;
    __atomic_store_n(&slot->in_use, 0u, __ATOMIC_RELEASE);
}

extern "C" bool rdna4_smu14_autoboost_enabled(const struct rdna4_device *dev)
{
    struct smu14_autoboost_slot *slot = smu14_autoboost_find(dev);
    if (!slot)
        return false;
    return __atomic_load_n(&slot->enabled, __ATOMIC_ACQUIRE) &&
           !__atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE);
}

extern "C" void rdna4_smu14_note_gpu_busy(struct rdna4_device *dev, uint64_t busy_ns)
{
    if (!dev || busy_ns == 0ULL || RDNA4_UNLIKELY(dev->device_lost) || !dev->smu.initialized)
        return;

    struct smu14_autoboost_slot *slot = smu14_autoboost_find(dev);
    if (!slot)
        return;

    if (!__atomic_load_n(&slot->enabled, __ATOMIC_ACQUIRE) ||
        __atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE)) {
        return;
    }

    if (__atomic_load_n(&dev->smu.active_profile, __ATOMIC_RELAXED) == 2u ||
        __atomic_load_n(&slot->manual_clocks_active, __ATOMIC_RELAXED)) {
        return;
    }

    /* Strictly non-blocking on the scheduler hot path: drop sample if contended */
    if (__atomic_exchange_n(&slot->win_lock, 1u, __ATOMIC_ACQUIRE) != 0u)
        return;

    const uint64_t now_ns      = rdna4_time_ns();
    const bool     was_boosted = slot->win.boosted;
    const bool     now_boosted = rdna4_smu14_boost_window_note(&slot->win, now_ns, busy_ns);
    const bool     hw_boosted  = __atomic_load_n(&slot->hw_boosted, __ATOMIC_RELAXED);
    const bool     need_kick   = now_boosted && (!was_boosted || !hw_boosted);

    __atomic_store_n(&slot->win_lock, 0u, __ATOMIC_RELEASE);

#if defined(KERNEL) && !defined(RDNA4_HOST_SIM)
    if (need_kick && __atomic_exchange_n(&slot->kick_pending, 1u, __ATOMIC_ACQ_REL) == 0u) {
        __atomic_fetch_add(&slot->call_refs, 1u, __ATOMIC_ACQ_REL);
        if (!__atomic_load_n(&slot->stopping, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&slot->owner, __ATOMIC_ACQUIRE) == dev &&
            slot->call != NULL) {
            (void)thread_call_enter(slot->call);
        } else {
            __atomic_store_n(&slot->kick_pending, 0u, __ATOMIC_RELEASE);
        }
        __atomic_fetch_sub(&slot->call_refs, 1u, __ATOMIC_RELEASE);
    }
#else
    (void)need_kick;
#endif
}

static int smu14_set_perf_profile_locked(struct rdna4_device *adev, uint32_t profile)
{
    struct rdna4_smu_state *smu = &adev->smu;
    const uint32_t max_gfx_bound  = smu->max_gfxclk_mhz ? smu->max_gfxclk_mhz : SMU14_NAVI44_MAX_GFXCLK_MHZ;
    const uint32_t max_uclk_bound = smu->max_uclk_mhz ? smu->max_uclk_mhz : SMU14_NAVI44_MAX_UCLK_MHZ;

    uint32_t workload_mask  = 0u;
    uint32_t gfx_soft_min   = 0u;
    uint32_t gfx_soft_max   = 0xFFFFu;
    uint32_t uclk_soft_min  = 0u;
    uint32_t uclk_soft_max  = 0xFFFFu;
    uint32_t fclk_soft_min  = 0u;
    uint32_t soc_soft_min   = 0u;
    bool     disable_ds     = false;

    switch (profile) {
    case 0u: /* AUTO: full dynamic DPM range, drops to idle clocks when GPU is idle */
        workload_mask = (1u << WORKLOAD_PPLIB_DEFAULT_BIT);
        gfx_soft_min  = 0u;
        gfx_soft_max  = 0xFFFFu;
        uclk_soft_min = 0u;
        uclk_soft_max = 0xFFFFu;
        break;

    case 1u: /* 3D_FULL_SCREEN: aggressive 3D boost policy, unbounded auto ceiling (0xFFFF)
              * so integer-truncated GetMaxDpmFreq(UCLK)=1258 never locks out the top
              * 1258.5 MHz (20.1 Gbps / 322 GB/s) GDDR6 P-state (Linux commit 239d0ccf567c). */
        workload_mask = (1u << WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT);
        gfx_soft_min  = 0u;
        gfx_soft_max  = 0xFFFFu;
        uclk_soft_min = 0u;
        uclk_soft_max = 0xFFFFu;
        break;

    case 2u: /* HIGH_DPM: lock peak board DPM GFXCLK, UCLK, FCLK & SOCCLK with 0xFFFF ceiling */
        workload_mask = (1u << WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT) |
                        (1u << WORKLOAD_PPLIB_COMPUTE_BIT);
        gfx_soft_min  = max_gfx_bound;
        gfx_soft_max  = 0xFFFFu;
        uclk_soft_min = max_uclk_bound;
        uclk_soft_max = 0xFFFFu;
        fclk_soft_min = smu->max_fclk_mhz;
        soc_soft_min  = smu->max_socclk_mhz;
        disable_ds    = true;
        break;

    default:
        return RDNA4_ERR_INVAL;
    }

    int rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetWorkloadMask, workload_mask, NULL);
    if (rc != RDNA4_OK)
        return rc;

    /*
     * Per smu_v14_0.c:1017-1060, lift soft max to 0xFFFF before programming
     * soft_min -> soft_max so transitions from HIGH_DPM -> 3D/AUTO never hit
     * CmdRejectedPrereq (soft_min > soft_max).
     */
    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, 0xFFFFu), NULL);
    if (rc != RDNA4_OK)
        return rc;

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, gfx_soft_min), NULL);
    if (rc != RDNA4_OK)
        return rc;

    if (gfx_soft_max != 0xFFFFu) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, SMU14_SOFT_FREQ_ROUND(gfx_soft_max)), NULL);
        if (rc != RDNA4_OK)
            return rc;
    }

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_UCLK, 0xFFFFu), NULL);
    if (rc != RDNA4_OK)
        return rc;

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                               smu14_clk_freq_param(SMU14_PPCLK_UCLK, uclk_soft_min), NULL);
    if (rc != RDNA4_OK)
        return rc;

    if (uclk_soft_max != 0xFFFFu) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_UCLK, SMU14_SOFT_FREQ_ROUND(uclk_soft_max)), NULL);
        if (rc != RDNA4_OK)
            return rc;
    }

    /* Lock/unlock FCLK & SOCCLK alongside GFXCLK/UCLK (matches smu_v14_0.c:1125-1132) */
    if (smu->max_fclk_mhz > 0u) {
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_FCLK, 0xFFFFu), NULL);
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_FCLK, fclk_soft_min), NULL);
    }
    if (smu->max_socclk_mhz > 0u) {
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, 0xFFFFu), NULL);
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                                    smu14_clk_freq_param(SMU14_PPCLK_SOCCLK, soc_soft_min), NULL);
    }

    /* Match smu_v14_0_2_ppt.c:1940-1944: disable Deep Sleep on HIGH_DPM (COMPUTE), re-enable on 0/1 */
    if (disable_ds && !smu->ds_disabled) {
        if (smu14_send_msg_locked(adev, PPSMC_MSG_DisableSmuFeaturesLow,
                                  SMU14_DS_FEATURES_LOW_MASK, NULL) == RDNA4_OK) {
            smu->ds_disabled = true;
        }
    } else if (!disable_ds && smu->ds_disabled) {
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_EnableSmuFeaturesLow,
                                    SMU14_DS_FEATURES_LOW_MASK, NULL);
        smu->ds_disabled = false;
    }

    smu->active_profile = profile;
    adev->hw_info.max_engine_clk_khz = max_gfx_bound * 1000u;
    adev->hw_info.max_memory_clk_khz = max_uclk_bound * 1000u;

    /* Explicit profile programming supersedes any prior auto-boost or manual clocks */
    struct smu14_autoboost_slot *ab = smu14_autoboost_find(adev);
    if (ab) {
        __atomic_store_n(&ab->hw_boosted, false, __ATOMIC_RELEASE);
        __atomic_store_n(&ab->manual_clocks_active, false, __ATOMIC_RELEASE);
        smu14_autoboost_reset_window(ab);
    }

    RDNA4_INFO("smu14: set perf profile=%u (workload=0x%x, gfx=%u..%u MHz, uclk=%u..%u MHz, ds=%s)\n",
               profile, workload_mask, gfx_soft_min,
               (gfx_soft_max == 0xFFFFu) ? max_gfx_bound : gfx_soft_max,
               uclk_soft_min,
               (uclk_soft_max == 0xFFFFu) ? max_uclk_bound : uclk_soft_max,
               smu->ds_disabled ? "off" : "on");
    return RDNA4_OK;
}

static int smu14_set_gfxoff_locked(struct rdna4_device *adev, bool enable)
{
    if (adev->smu.gfxoff_pause_count > 0u) {
        /* DisallowGfxOff is already active via transient pause; record desired steady state */
        adev->smu.gfxoff_disabled = !enable;
        RDNA4_INFO("smu14: GFXOFF %s (deferred until pause completes)\n",
                   enable ? "allowed" : "disallowed");
        return RDNA4_OK;
    }

    uint32_t msg = enable ? PPSMC_MSG_AllowGfxOff : PPSMC_MSG_DisallowGfxOff;
    int rc = smu14_send_msg_locked(adev, msg, 0u, NULL);
    if (rc != RDNA4_OK)
        return rc;

    adev->smu.gfxoff_disabled = !enable;
    RDNA4_INFO("smu14: GFXOFF %s\n", enable ? "allowed" : "disallowed");
    return RDNA4_OK;
}

static inline uint32_t smu14_read_metrics_counter_volatile(const struct smu14_metrics_t *m)
{
    const uintptr_t addr = (uintptr_t)m + offsetof(struct smu14_metrics_t, MetricsCounter);
    return *(const volatile uint32_t *)addr;
}

static int smu14_get_telemetry_locked(struct rdna4_device *adev,
                                      struct rdna4_uapi_smu_out *out)
{
    if (!adev->smu.metrics_cpu_ptr)
        return RDNA4_ERR_INVAL;
    if (RDNA4_UNLIKELY(adev->device_lost))
        return RDNA4_ERR_NODEV;

    struct smu14_metrics_t snap;
    bool snapshot_ok = false;

    for (uint32_t attempt = 0u; attempt < SMU14_METRICS_TORN_RETRIES; ++attempt) {
        int rc = smu14_send_msg_locked(adev, PPSMC_MSG_TransferTableSmu2Dram,
                                       SMU14_TABLE_SMU_METRICS, NULL);
        if (rc != RDNA4_OK)
            return rc;

        if (adev->smu.metrics_in_vram) {
            rdna4_nbif_hdp_flush(adev);
            rdna4_rmb();
            if (RDNA4_UNLIKELY(adev->device_lost))
                return RDNA4_ERR_NODEV;
        } else {
            rdna4_dma_sync_for_cpu(&adev->smu.metrics_buf);
            rdna4_rmb();
        }

        const struct smu14_metrics_external_t *ext =
            (const struct smu14_metrics_external_t *)adev->smu.metrics_cpu_ptr;
        const struct smu14_metrics_t *live_m = &ext->SmuMetrics;

        uint32_t counter_before = smu14_read_metrics_counter_volatile(live_m);
        rdna4_rmb();

        if (RDNA4_UNLIKELY(!adev->is_simulated && counter_before == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(adev)) {
                adev->device_lost = true;
                return RDNA4_ERR_NODEV;
            }
            rdna4_udelay(20u);
            continue;
        }

        memcpy(&snap, live_m, sizeof(snap));
        rdna4_rmb();
        uint32_t counter_after = smu14_read_metrics_counter_volatile(live_m);

        if (counter_before == snap.MetricsCounter && counter_after == counter_before) {
            snapshot_ok = true;
            break;
        }

        rdna4_udelay(20u);
    }

    if (!snapshot_ok) {
        RDNA4_WARN("smu14: MetricsCounter torn read after %u attempts\n",
                   SMU14_METRICS_TORN_RETRIES);
        return RDNA4_ERR_BUSY;
    }

    const struct smu14_metrics_t *m = &snap;

    memset(out, 0, sizeof(*out));

    uint32_t gfx_busy = smu14_safe_u16(m->AverageGfxActivity);
    uint32_t mem_busy = smu14_safe_u16(m->AverageUclkActivity);

    /*
     * Per upstream smu_v14_0_2_ppt.c:665-685 & 2283-2298, live GFXCLK/UCLK/FCLK
     * MUST be read from Average*FrequencyPostDs/PreDs (CurrClock[GFXCLK] stays
     * frozen at VBIOS bootup 1000 MHz on Navi 44). Fall back to CurrClock only if 0.
     */
    uint32_t gfxclk = (gfx_busy <= SMU14_BUSY_THRESHOLD_PCT)
                          ? (uint32_t)m->AverageGfxclkFrequencyPostDs
                          : (uint32_t)m->AverageGfxclkFrequencyPreDs;
    if (gfxclk == 0u)
        gfxclk = m->CurrClock[SMU14_PPCLK_GFXCLK];

    uint32_t raw_mclk = (mem_busy <= SMU14_BUSY_THRESHOLD_PCT)
                            ? (uint32_t)m->AverageMemclkFrequencyPostDs
                            : (uint32_t)m->AverageMemclkFrequencyPreDs;
    uint32_t uclk;
    if (raw_mclk != 0u) {
        /*
         * On real Navi 44 silicon (smu14_driver_if_v14_0.h:1657), AverageMemclkFrequency*
         * reports 2x UCLK (scaled MCLK: 192..2518 MHz), whereas GetMaxDpmFreq(UCLK) and
         * rdna4ctl's 16x GDDR6 Gbps multiplier use 1x UCLK (96..1259 MHz). Divide by 2
         * on live silicon for consistent 1x UCLK reporting; keep simulator undivided.
         */
        uclk = adev->is_simulated ? raw_mclk : ((raw_mclk + 1u) >> 1);
    } else {
        uclk = m->CurrClock[SMU14_PPCLK_UCLK];
    }

    uint32_t fclk = (mem_busy <= SMU14_BUSY_THRESHOLD_PCT)
                        ? (uint32_t)m->AverageFclkFrequencyPostDs
                        : (uint32_t)m->AverageFclkFrequencyPreDs;
    if (fclk == 0u)
        fclk = m->CurrClock[SMU14_PPCLK_FCLK];

    uint32_t power_w = (m->AverageSocketPower != 0u)
                           ? (uint32_t)m->AverageSocketPower
                           : (uint32_t)m->AverageTotalBoardPower;

    out->gfxclk_mhz     = gfxclk;
    out->uclk_mhz       = uclk;
    out->fclk_mhz       = fclk;
    out->socclk_mhz     = m->CurrClock[SMU14_PPCLK_SOCCLK];
    out->temp_edge_c    = (uint32_t)m->AvgTemperature[SMU14_TEMP_EDGE];
    out->temp_hotspot_c = (uint32_t)m->AvgTemperature[SMU14_TEMP_HOTSPOT];
    out->temp_mem_c     = (uint32_t)m->AvgTemperature[SMU14_TEMP_MEM];
    out->power_mw       = power_w * 1000u;
    out->fan_rpm        = (uint32_t)m->AvgFanRpm;
    out->gfx_busy_pct   = gfx_busy;
    out->mem_busy_pct   = mem_busy;
    out->active_profile = adev->smu.active_profile;
    out->smu_fw_version = adev->smu.smu_version;
    out->gfxoff_enabled = adev->smu.gfxoff_disabled ? 0u : 1u;

    adev->smu.last_telemetry        = *out;
    adev->hw_info.cur_engine_clk_khz = gfxclk * 1000u;
    adev->hw_info.cur_memory_clk_khz = uclk * 1000u;

    return RDNA4_OK;
}

extern "C" int rdna4_smu14_init(struct rdna4_device *adev)
{
    if (!adev)
        return RDNA4_ERR_INVAL;

    struct rdna4_smu_state *smu = &adev->smu;
    if (smu->initialized)
        return RDNA4_OK;

    smu->lock = rdna4_mutex_create();
    if (!smu->lock)
        return RDNA4_ERR_NOMEM;

    rdna4_mutex_lock(smu->lock);

    uint32_t reply         = 0;
    uint32_t smu_ver       = 0;
    uint32_t driver_if_ver = 0;
    uint64_t metrics_sz    = 0;
    uint64_t mc_addr       = 0;
    uint32_t addr_hi       = 0;
    uint32_t addr_lo       = 0;
    uint32_t init_profile  = 1u;
    struct rdna4_uapi_smu_out telem;
    int rc = RDNA4_OK;

    RDNA4_INFO("smu14: MP1 bases=[0x%x,0x%x,0x%x,0x%x] C2PMSG_66=0x%x C2PMSG_82=0x%x C2PMSG_90=0x%x\n",
               adev->reg_offset[RDNA4_MP1_HWIP][0][0],
               adev->reg_offset[RDNA4_MP1_HWIP][0][1],
               adev->reg_offset[RDNA4_MP1_HWIP][0][2],
               adev->reg_offset[RDNA4_MP1_HWIP][0][3],
               rdna4_reg_addr(adev, RDNA4_MP1_HWIP, 0,
                              regMP1_SMN_C2PMSG_66_BASE_IDX, regMP1_SMN_C2PMSG_66),
               rdna4_reg_addr(adev, RDNA4_MP1_HWIP, 0,
                              regMP1_SMN_C2PMSG_82_BASE_IDX, regMP1_SMN_C2PMSG_82),
               rdna4_reg_addr(adev, RDNA4_MP1_HWIP, 0,
                              regMP1_SMN_C2PMSG_90_BASE_IDX, regMP1_SMN_C2PMSG_90));

    if (!adev->is_simulated)
        smu14_wait_fw_ready_locked(adev);

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_TestMessage, 0x11111111u, &reply);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("smu14: TestMessage failed (rc=%d)\n", rc);
        goto err_unlock;
    }

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_GetSmuVersion, 0u, &smu_ver);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("smu14: GetSmuVersion failed (rc=%d)\n", rc);
        goto err_unlock;
    }
    smu->smu_version = smu_ver;
    if (smu_ver != 0u)
        adev->hw_info.smu_fw_version = smu_ver;

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_GetDriverIfVersion, 0u, &driver_if_ver);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("smu14: GetDriverIfVersion failed (rc=%d)\n", rc);
        goto err_unlock;
    }
    if (driver_if_ver != SMU14_DRIVER_IF_VERSION_V14_0_2) {
        RDNA4_WARN("smu14: driver IF version mismatch (got=0x%x, expected=0x%x)\n",
                   driver_if_ver, SMU14_DRIVER_IF_VERSION_V14_0_2);
    }

    /* Per smu_v14_0_2_ppt.c:390-408, SMU 14.0.2 mandates that SetDriverDramAddr
     * points to VRAM (AMDGPU_GEM_DOMAIN_VRAM) on real Navi 44 silicon. Fall back
     * to GART DMA on the simulator or if CPU-visible VRAM allocation fails. */
    metrics_sz = RDNA4_ALIGN_UP((uint64_t)sizeof(struct smu14_metrics_external_t),
                                RDNA4_PAGE_SIZE);
    smu->metrics_in_vram = false;
    smu->metrics_cpu_ptr = NULL;
    smu->metrics_mc_addr = 0ULL;

    if (!adev->is_simulated && adev->vram_alloc != NULL && adev->bus.vram_cpu_ptr != NULL) {
        int vrc = rdna4_vram_alloc(adev, metrics_sz, RDNA4_PAGE_SIZE, true, &smu->metrics_vram);
        if (vrc == RDNA4_OK) {
            void *cpu_ptr = adev->bus.vram_cpu_ptr(adev->bus.ctx,
                                                   smu->metrics_vram.offset,
                                                   metrics_sz);
            if (cpu_ptr != NULL) {
                memset(cpu_ptr, 0, (size_t)metrics_sz);
                rdna4_nbif_hdp_flush(adev);
                smu->metrics_cpu_ptr = cpu_ptr;
                smu->metrics_mc_addr = adev->gmc.vram_start + smu->metrics_vram.offset;
                smu->metrics_in_vram = true;
                RDNA4_INFO("smu14: metrics table in CPU-visible VRAM (off=0x%llx, mc=0x%llx, sz=%llu)\n",
                           (unsigned long long)smu->metrics_vram.offset,
                           (unsigned long long)smu->metrics_mc_addr,
                           (unsigned long long)metrics_sz);
            } else {
                RDNA4_WARN("smu14: vram_cpu_ptr returned NULL for metrics VRAM off=0x%llx; falling back to GART\n",
                           (unsigned long long)smu->metrics_vram.offset);
                rdna4_vram_free(adev, &smu->metrics_vram);
                memset(&smu->metrics_vram, 0, sizeof(smu->metrics_vram));
            }
        } else {
            RDNA4_WARN("smu14: CPU-visible VRAM metrics alloc failed (rc=%d); falling back to GART\n",
                       vrc);
        }
    }

    if (!smu->metrics_in_vram) {
        rc = smu14_dma_alloc(adev, &smu->metrics_buf, metrics_sz);
        if (rc != RDNA4_OK) {
            RDNA4_ERR("smu14: failed to allocate metrics DMA buffer (rc=%d)\n", rc);
            goto err_unlock;
        }
        smu->metrics_cpu_ptr = smu->metrics_buf.cpu_addr;
        smu->metrics_mc_addr = smu14_buf_mc_addr(&smu->metrics_buf);
    }

    mc_addr = smu->metrics_mc_addr;
    addr_hi = (uint32_t)(mc_addr >> 32);
    addr_lo = (uint32_t)(mc_addr & 0xFFFFFFFFULL);

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetDriverDramAddrHigh, addr_hi, NULL);
    if (rc == RDNA4_OK)
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetDriverDramAddrLow, addr_lo, NULL);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("smu14: SetDriverDramAddr failed (rc=%d)\n", rc);
        goto err_unlock;
    }

    /* Intentionally omit SetToolsDramAddr: PMStatusLog requires a dedicated 0x19000-byte
     * buffer (smu_v14_0.h:43); aliasing 4 KiB metrics_buf risks a 96 KiB GPU DMA overwrite. */

    /*
     * Per amdgpu_smu.c:1819-1825 & smu_v14_0_2_ppt.c:281, allow all SMU features
     * before EnableAllSmuFeatures (non-fatal if PMFW runs with SCPM enabled).
     */
    (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetAllowedFeaturesMaskHigh, 0xFFFFFFFFu, NULL);
    (void)smu14_send_msg_locked(adev, PPSMC_MSG_SetAllowedFeaturesMaskLow,  0xFFFFFFFFu, NULL);

    rc = smu14_send_msg_locked(adev, PPSMC_MSG_EnableAllSmuFeatures, SMU14_FEATURE_PWR_ALL, NULL);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("smu14: EnableAllSmuFeatures failed (rc=%d)\n", rc);
        goto err_unlock;
    }

    {
        uint32_t feat_lo = 0u, feat_hi = 0u;
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_GetRunningSmuFeaturesLow, 0u, &feat_lo);
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_GetRunningSmuFeaturesHigh, 0u, &feat_hi);
        RDNA4_INFO("smu14: running SMU features (pre-GFX)=0x%08x_%08x\n", feat_hi, feat_lo);
    }

    smu14_query_dpm_bounds_locked(adev);

    smu->initialized = true;

    init_profile = (adev->cfg.dpm_profile <= 2u) ? adev->cfg.dpm_profile : 0u;
    rc = smu14_set_perf_profile_locked(adev, init_profile);
    if (rc != RDNA4_OK) {
        RDNA4_WARN("smu14: initial perf profile %u setup returned rc=%d\n", init_profile, rc);
    }

    if (adev->cfg.disable_gfxoff) {
        rc = smu14_set_gfxoff_locked(adev, false);
        if (rc != RDNA4_OK)
            RDNA4_WARN("smu14: DisallowGfxOff returned rc=%d\n", rc);
    } else {
        smu->gfxoff_disabled = false;
    }

    if (smu14_get_telemetry_locked(adev, &telem) != RDNA4_OK) {
        RDNA4_WARN("smu14: initial telemetry read failed\n");
    } else {
        RDNA4_INFO("smu14: initial telemetry gfx=%u MHz uclk=%u MHz edge=%u C hotspot=%u C pwr=%u mW fan=%u RPM\n",
                   telem.gfxclk_mhz, telem.uclk_mhz, telem.temp_edge_c,
                   telem.temp_hotspot_c, telem.power_mw, telem.fan_rpm);
    }

    smu14_autoboost_init_locked(adev);

    RDNA4_INFO("smu14: initialized (fw=0x%08x, if=0x%02x, profile=%u, gfxoff=%s, autoboost=%s)\n",
               smu->smu_version, driver_if_ver, smu->active_profile,
               smu->gfxoff_disabled ? "off" : "on",
               rdna4_smu14_autoboost_enabled(adev) ? "on" : "off");

    rdna4_mutex_unlock(smu->lock);
    return RDNA4_OK;

err_unlock:
    rdna4_mutex_unlock(smu->lock);
    rdna4_smu14_fini(adev);
    return rc;
}

extern "C" int rdna4_smu14_enable_gfx_features(struct rdna4_device *adev)
{
    if (!adev || !adev->smu.initialized || adev->device_lost)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->smu.lock);

    /*
     * Per upstream smu_v14_0_2_ppt.c:2213-2222, enable FEATURE_PWR_GFX (4)
     * after GC 12.0 / RLC / MES / clock-gating init so GFX DPM, DS_GFXCLK,
     * and GFXOFF engage cleanly on Navi 44 (MP1 14.0.2).
     */
    int rc = smu14_send_msg_locked(adev, PPSMC_MSG_EnableAllSmuFeatures,
                                   SMU14_FEATURE_PWR_GFX, NULL);
    if (rc != RDNA4_OK) {
        RDNA4_WARN("smu14: EnableAllSmuFeatures(FEATURE_PWR_GFX) returned rc=%d\n", rc);
    } else {
        uint32_t feat_lo = 0u, feat_hi = 0u;
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_GetRunningSmuFeaturesLow, 0u, &feat_lo);
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_GetRunningSmuFeaturesHigh, 0u, &feat_hi);
        RDNA4_INFO("smu14: GFX power features enabled (running=0x%08x_%08x)\n",
                   feat_hi, feat_lo);
    }

    if (!adev->cfg.disable_gfxoff) {
        (void)smu14_set_gfxoff_locked(adev, true);
    }

    struct rdna4_uapi_smu_out telem;
    if (smu14_get_telemetry_locked(adev, &telem) == RDNA4_OK) {
        RDNA4_INFO("smu14: post-GFX telemetry gfx=%u MHz uclk=%u MHz busy=%u%% edge=%u C hotspot=%u C pwr=%u mW fan=%u RPM\n",
                   telem.gfxclk_mhz, telem.uclk_mhz, telem.gfx_busy_pct,
                   telem.temp_edge_c, telem.temp_hotspot_c, telem.power_mw, telem.fan_rpm);
    }

    rdna4_mutex_unlock(adev->smu.lock);
    return rc;
}

extern "C" int rdna4_smu14_set_perf_profile(struct rdna4_device *adev, uint32_t profile)
{
    if (!adev || !adev->smu.initialized)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->smu.lock);
    int rc = smu14_set_perf_profile_locked(adev, profile);
    rdna4_mutex_unlock(adev->smu.lock);
    return rc;
}

extern "C" int rdna4_smu14_set_clocks(struct rdna4_device *adev,
                                      uint32_t min_mhz,
                                      uint32_t max_mhz)
{
    if (!adev || !adev->smu.initialized)
        return RDNA4_ERR_INVAL;

    if (max_mhz != 0u && min_mhz > max_mhz)
        return RDNA4_ERR_INVAL;

    if (min_mhz > SMU14_NAVI44_ABS_MAX_CLK_MHZ || max_mhz > SMU14_NAVI44_ABS_MAX_CLK_MHZ)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->smu.lock);

    const uint32_t min_bound = adev->smu.min_gfxclk_mhz;
    const uint32_t max_bound = adev->smu.max_gfxclk_mhz;
    uint32_t eff_min = min_mhz;
    uint32_t eff_max = max_mhz;
    if (eff_max > 0u && max_bound > 0u && eff_max > max_bound)
        eff_max = max_bound;
    if (eff_min > 0u && max_bound > 0u && eff_min > max_bound)
        eff_min = max_bound;
    if (eff_min > 0u && min_bound > 0u && eff_min < min_bound)
        eff_min = min_bound;
    if (eff_max > 0u && eff_min > eff_max)
        eff_min = eff_max;

    /*
     * Raise soft max ceiling to 0xFFFF first so lowering eff_max below a prior
     * soft_min (e.g. leaving HIGH_DPM) never fails with CmdRejectedPrereq.
     */
    int rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, 0xFFFFu), NULL);
    if (rc == RDNA4_OK) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMinByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_GFXCLK, eff_min), NULL);
    }
    if (rc == RDNA4_OK && eff_max > 0u) {
        rc = smu14_send_msg_locked(adev, PPSMC_MSG_SetSoftMaxByFreq,
                                   smu14_clk_freq_param(SMU14_PPCLK_GFXCLK,
                                                        SMU14_SOFT_FREQ_ROUND(eff_max)), NULL);
    }

    if (rc == RDNA4_OK) {
        struct smu14_autoboost_slot *ab = smu14_autoboost_find(adev);
        if (ab) {
            const bool manual = (min_mhz != 0u || max_mhz != 0u);
            __atomic_store_n(&ab->manual_clocks_active, manual, __ATOMIC_RELEASE);
            __atomic_store_n(&ab->hw_boosted, false, __ATOMIC_RELEASE);
            if (manual)
                smu14_autoboost_reset_window(ab);
        }
        if (adev->smu.ds_disabled && adev->smu.active_profile != 2u) {
            (void)smu14_send_msg_locked(adev, PPSMC_MSG_EnableSmuFeaturesLow,
                                        SMU14_DS_FEATURES_LOW_MASK, NULL);
            adev->smu.ds_disabled = false;
        }
    }

    rdna4_mutex_unlock(adev->smu.lock);
    return rc;
}

extern "C" int rdna4_smu14_set_gfxoff(struct rdna4_device *adev, bool enable)
{
    if (!adev || !adev->smu.initialized)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->smu.lock);
    int rc = smu14_set_gfxoff_locked(adev, enable);
    rdna4_mutex_unlock(adev->smu.lock);
    return rc;
}

extern "C" void rdna4_smu14_gfxoff_pause(struct rdna4_device *adev)
{
    if (!adev || !adev->smu.initialized || !adev->smu.lock || adev->device_lost)
        return;

    rdna4_mutex_lock(adev->smu.lock);
    if (adev->smu.initialized && !adev->device_lost) {
        if (adev->smu.gfxoff_pause_count == 0u && !adev->smu.gfxoff_disabled) {
            (void)smu14_send_msg_locked(adev, PPSMC_MSG_DisallowGfxOff, 0u, NULL);
        }
        adev->smu.gfxoff_pause_count++;
    }
    rdna4_mutex_unlock(adev->smu.lock);
}

extern "C" void rdna4_smu14_gfxoff_resume(struct rdna4_device *adev)
{
    if (!adev || !adev->smu.initialized || !adev->smu.lock || adev->device_lost)
        return;

    rdna4_mutex_lock(adev->smu.lock);
    if (adev->smu.gfxoff_pause_count > 0u) {
        adev->smu.gfxoff_pause_count--;
        if (adev->smu.gfxoff_pause_count == 0u &&
            adev->smu.initialized && !adev->device_lost &&
            !adev->smu.gfxoff_disabled) {
            (void)smu14_send_msg_locked(adev, PPSMC_MSG_AllowGfxOff, 0u, NULL);
        }
    }
    rdna4_mutex_unlock(adev->smu.lock);
}

extern "C" int rdna4_smu14_get_telemetry(struct rdna4_device *adev,
                                         struct rdna4_uapi_smu_out *out)
{
    if (!adev || !out || !adev->smu.initialized)
        return RDNA4_ERR_INVAL;

    rdna4_mutex_lock(adev->smu.lock);
    int rc = smu14_get_telemetry_locked(adev, out);
    rdna4_mutex_unlock(adev->smu.lock);
    return rc;
}

extern "C" void rdna4_smu14_log_telemetry(struct rdna4_device *adev, const char *tag)
{
    if (!adev || !adev->smu.initialized || adev->device_lost)
        return;

    struct rdna4_uapi_smu_out telem;
    if (rdna4_smu14_get_telemetry(adev, &telem) == RDNA4_OK) {
        RDNA4_INFO("smu14: [%s] gfx=%u MHz uclk=%u MHz busy=%u%% mem_busy=%u%% edge=%u C hotspot=%u C pwr=%u mW fan=%u RPM\n",
                   tag ? tag : "telem",
                   telem.gfxclk_mhz, telem.uclk_mhz, telem.gfx_busy_pct, telem.mem_busy_pct,
                   telem.temp_edge_c, telem.temp_hotspot_c, telem.power_mw, telem.fan_rpm);
    }
}

extern "C" int rdna4_smu14_read_thm_fast(struct rdna4_device *dev,
                                         int32_t *out_temp_c,
                                         uint32_t *out_fan_rpm)
{
    if (!dev || (!out_temp_c && !out_fan_rpm))
        return RDNA4_ERR_INVAL;

    if (RDNA4_UNLIKELY(dev->device_lost))
        return RDNA4_ERR_NODEV;

    if (dev->is_simulated) {
        if (!dev->smu.initialized)
            return RDNA4_ERR_NODEV;
        if (out_temp_c) {
            uint32_t t = dev->smu.last_telemetry.temp_hotspot_c
                             ? dev->smu.last_telemetry.temp_hotspot_c
                             : dev->smu.last_telemetry.temp_edge_c;
            *out_temp_c = (int32_t)t;
        }
        if (out_fan_rpm)
            *out_fan_rpm = dev->smu.last_telemetry.fan_rpm;
        return RDNA4_OK;
    }

    uint32_t thm_base = dev->reg_offset[RDNA4_THM_HWIP][0][0];
    if (thm_base == 0u)
        thm_base = SMU14_THM_DEFAULT_BASE_DWORD;

    int32_t  temp_c  = 0;
    uint32_t fan_rpm = 0u;

    if (out_temp_c) {
        uint32_t raw_t = rdna4_rreg32(dev, thm_base + SMU14_REG_THM_TCON_CUR_TMP);
        if (RDNA4_UNLIKELY(raw_t == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(dev)) {
                dev->device_lost = true;
                return RDNA4_ERR_NODEV;
            }
            return RDNA4_ERR_IO;
        }
        /* THM_TCON_CUR_TMP: CUR_TEMP [31:21] (1/8 C), CUR_TEMP_RANGE_SEL [19] (-49 C) */
        int32_t c8 = (int32_t)(raw_t >> 21) - (((raw_t >> 19) & 1u) ? (49 * 8) : 0);
        if (c8 <= 0 || c8 >= (125 * 8))
            return RDNA4_ERR_IO;
        temp_c = (c8 + 4) / 8;
    }

    if (out_fan_rpm) {
        uint32_t raw_f = rdna4_rreg32(dev, thm_base + SMU14_REG_CG_TACH_STATUS);
        if (RDNA4_UNLIKELY(raw_f == 0xFFFFFFFFu)) {
            if (!rdna4_pci_check_alive(dev)) {
                dev->device_lost = true;
                return RDNA4_ERR_NODEV;
            }
            return RDNA4_ERR_IO;
        }
        if (raw_f != 0u) {
            uint64_t rpm = 1500000000ULL / (uint64_t)raw_f;
            fan_rpm = (rpm < 10000ULL) ? (uint32_t)rpm : 0u;
        }
    }

    if (out_temp_c)
        *out_temp_c = temp_c;
    if (out_fan_rpm)
        *out_fan_rpm = fan_rpm;

    return RDNA4_OK;
}

extern "C" void rdna4_smu14_quiesce(struct rdna4_device *adev)
{
    if (!adev || adev->device_lost)
        return;

    struct rdna4_smu_state *smu = &adev->smu;
    if (!smu->initialized)
        return;

    /*
     * Cancel and free the async auto-boost thread_call BEFORE acquiring
     * smu->lock so an in-flight worker can never deadlock with teardown.
     */
    bool was_autoboosted = false;
    smu14_autoboost_stop(adev, &was_autoboosted);

    if (smu->lock)
        rdna4_mutex_lock(smu->lock);

    if (was_autoboosted && smu->active_profile != 2u)
        (void)smu14_apply_autoboost_locked(adev, false);

    smu->gfxoff_pause_count = 0u;
    if (smu->ds_disabled) {
        (void)smu14_send_msg_locked(adev, PPSMC_MSG_EnableSmuFeaturesLow,
                                    SMU14_DS_FEATURES_LOW_MASK, NULL);
        smu->ds_disabled = false;
    }
    if (smu->gfxoff_disabled)
        (void)smu14_set_gfxoff_locked(adev, true);

    (void)smu14_send_msg_locked(adev, PPSMC_MSG_PrepareMp1ForUnload, 0u, NULL);

    if (smu->lock)
        rdna4_mutex_unlock(smu->lock);
}

extern "C" void rdna4_smu14_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    /*
     * P0-3: unboost / DS / GFXOFF / MP1-unload MMIO first (skipped once
     * device_lost is set); rdna4_smu14_quiesce() also stops the auto-boost
     * worker before its messages.
     */
    rdna4_smu14_quiesce(adev);

    /*
     * Cancel and free the async auto-boost thread_call BEFORE acquiring
     * smu->lock so an in-flight worker can never deadlock with teardown.
     * Idempotent: covers the device-lost path where quiesce was skipped.
     */
    bool was_autoboosted = false;
    smu14_autoboost_stop(adev, &was_autoboosted);
    adev->hw_info.marketing_flags &= ~RDNA4_CAP_AUTO_BUSY_BOOST;

    struct rdna4_smu_state *smu = &adev->smu;
    smu->initialized = false;

    if (smu->metrics_in_vram) {
        if (adev->vram_alloc != NULL && smu->metrics_vram.size > 0ULL)
            rdna4_vram_free(adev, &smu->metrics_vram);
        smu->metrics_in_vram = false;
    } else {
        smu14_dma_free(adev, &smu->metrics_buf);
    }
    smu->metrics_cpu_ptr = NULL;
    smu->metrics_mc_addr = 0ULL;

    if (smu->lock) {
        rdna4_mutex_destroy(smu->lock);
        smu->lock = NULL;
    }

    memset(smu, 0, sizeof(*smu));
}
