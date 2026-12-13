/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * SMU 14.0.2 (MP1) power management, DPM clock scaling, and metrics table
 * state machine for Virtual Navi 44 (AMD Radeon RX 9060 XT 16GB).
 */

#include "sim_navi44.h"

#include "hw/smu_14_0_2_regs.h"

#include <algorithm>
#include <cstring>

namespace rdna4 {

namespace {

void recompute_clocks(SimSmu14State &smu, struct rdna4_sim_stats &stats) {
    uint32_t target_gfx  = 500u;
    uint32_t target_uclk = 1000u;
    uint32_t target_fclk = 1200u;
    uint32_t target_soc  = 800u;

    const uint32_t perf_bits =
        (1u << WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT) |
        (1u << WORKLOAD_PPLIB_COMPUTE_BIT) |
        (1u << WORKLOAD_PPLIB_VR_BIT) |
        (1u << WORKLOAD_PPLIB_WINDOW_3D_BIT);

    if ((smu.workload_mask & perf_bits) != 0u) {
        /* Boost RX 9060 XT to full 3130 MHz GFXCLK / 2500 MHz UCLK (20 Gbps GDDR6) */
        target_gfx  = 3130u;
        target_uclk = 2500u;
        target_fclk = 2100u;
        target_soc  = 1500u;
    } else if ((smu.workload_mask & (1u << WORKLOAD_PPLIB_POWER_SAVING_BIT)) != 0u) {
        target_gfx  = 500u;
        target_uclk = 1000u;
        target_fclk = 1200u;
        target_soc  = 800u;
    }

    target_gfx  = std::max(target_gfx, smu.soft_min_gfxclk);
    target_gfx  = std::min(target_gfx, smu.hard_max_gfxclk);
    target_uclk = std::max(target_uclk, smu.soft_min_uclk);
    target_uclk = std::min(target_uclk, smu.hard_max_uclk);

    smu.gfxclk_mhz     = target_gfx;
    smu.uclk_mhz       = target_uclk;
    smu.fclk_mhz       = target_fclk;
    smu.socclk_mhz     = target_soc;
    stats.smu_gfxclk_mhz = target_gfx;
    stats.smu_uclk_mhz   = target_uclk;
}

void write_metrics_table(SimNavi44 &sim, uint64_t dst_addr) {
    auto &smu   = sim.smu();
    auto &stats = sim.stats_mut();

    struct smu14_metrics_external_t ext{};
    auto &m = ext.SmuMetrics;

    m.CurrClock[SMU14_PPCLK_GFXCLK]   = smu.gfxclk_mhz;
    m.CurrClock[SMU14_PPCLK_SOCCLK]   = smu.socclk_mhz;
    m.CurrClock[SMU14_PPCLK_UCLK]     = smu.uclk_mhz;
    m.CurrClock[SMU14_PPCLK_FCLK]     = smu.fclk_mhz;
    m.CurrClock[SMU14_PPCLK_DCLK_0]   = 1200u;
    m.CurrClock[SMU14_PPCLK_VCLK_0]   = 1500u;
    m.CurrClock[SMU14_PPCLK_DISPCLK]  = 1600u;
    m.CurrClock[SMU14_PPCLK_DPPCLK]   = 1600u;
    m.CurrClock[SMU14_PPCLK_DPREFCLK] = 750u;
    m.CurrClock[SMU14_PPCLK_DCFCLK]   = 1200u;
    m.CurrClock[SMU14_PPCLK_DTBCLK]   = 600u;

    const uint16_t gfx16  = static_cast<uint16_t>(smu.gfxclk_mhz);
    const uint16_t uclk16 = static_cast<uint16_t>(smu.uclk_mhz);
    const uint16_t fclk16 = static_cast<uint16_t>(smu.fclk_mhz);

    m.AverageGfxclkFrequencyTarget       = gfx16;
    m.AverageGfxclkFrequencyPreDs        = gfx16;
    m.AverageGfxclkFrequencyPostDs       = gfx16;
    m.AverageFclkFrequencyPreDs          = fclk16;
    m.AverageFclkFrequencyPostDs         = fclk16;
    m.AverageMemclkFrequencyPreDs        = uclk16;
    m.AverageMemclkFrequencyPostDs       = uclk16;
    m.dGPU_W_MAX                         = 160u;

    m.MovingAverageGfxclkFrequencyTarget = gfx16;
    m.MovingAverageGfxclkFrequencyPreDs  = gfx16;
    m.MovingAverageGfxclkFrequencyPostDs = gfx16;
    m.MovingAverageFclkFrequencyPreDs    = fclk16;
    m.MovingAverageFclkFrequencyPostDs   = fclk16;
    m.MovingAverageMemclkFrequencyPreDs  = uclk16;
    m.MovingAverageMemclkFrequencyPostDs = uclk16;

    const bool boosted = (smu.gfxclk_mhz >= 2000u);
    m.AverageGfxActivity                 = boosted ? 86u : 4u;
    m.AverageUclkActivity                = boosted ? 64u : 3u;
    m.MovingAverageGfxActivity           = m.AverageGfxActivity;
    m.MovingAverageUclkActivity          = m.AverageUclkActivity;
    m.AverageSocketPower                 = boosted ? 158u : 22u;
    m.AverageTotalBoardPower             = boosted ? 162u : 25u;
    m.MovingAverageSocketPower           = m.AverageSocketPower;

    m.AvgVoltage[SMU14_SVI_PLANE_VDD_GFX]   = boosted ? 1050u : 720u;
    m.AvgVoltage[SMU14_SVI_PLANE_VDD_SOC]   = 850u;
    m.AvgVoltage[SMU14_SVI_PLANE_VDDCI_MEM] = 750u;
    m.AvgVoltage[SMU14_SVI_PLANE_VDDIO_MEM] = 1350u;

    m.AvgTemperature[SMU14_TEMP_EDGE]        = boosted ? 56u : 34u;
    m.AvgTemperature[SMU14_TEMP_HOTSPOT]     = boosted ? 69u : 38u;
    m.AvgTemperature[SMU14_TEMP_HOTSPOT_GFX] = boosted ? 69u : 38u;
    m.AvgTemperature[SMU14_TEMP_HOTSPOT_SOC] = boosted ? 52u : 35u;
    m.AvgTemperature[SMU14_TEMP_MEM]         = boosted ? 64u : 36u;

    m.PcieRate   = 4u; /* PCIe Gen4/Gen5 */
    m.PcieWidth  = 16u;
    m.AvgFanPwm  = boosted ? 45u : 0u;
    m.AvgFanRpm  = boosted ? 1520u : 0u;

    m.MetricsCounter = ++smu.metrics_counter;

    if (dst_addr != 0ULL) {
        sim.write_phys_or_gpu(0u, dst_addr, &ext, sizeof(ext));
        stats.smu_metrics_transfers++;
    }
}

void execute_smu_message(SimNavi44 &sim, uint32_t msg) {
    auto &smu   = sim.smu();
    auto &stats = sim.stats_mut();
    uint32_t resp = PPSMC_Result_OK;

    switch (msg) {
        case PPSMC_MSG_TestMessage:
            /* Standard AMD SMU protocol: TestMessage increments argument by 1 */
            smu.arg_reg += 1u;
            break;

        case PPSMC_MSG_GetSmuVersion:
            smu.arg_reg = smu.smu_version;
            break;

        case PPSMC_MSG_GetDriverIfVersion:
            smu.arg_reg = SMU14_DRIVER_IF_VERSION_V14_0_2;
            break;

        case PPSMC_MSG_SetAllowedFeaturesMaskLow:
            smu.features_mask = (smu.features_mask & 0xFFFFFFFF00000000ULL) | smu.arg_reg;
            break;

        case PPSMC_MSG_SetAllowedFeaturesMaskHigh:
            smu.features_mask = (smu.features_mask & 0x00000000FFFFFFFFULL) |
                                (static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_EnableAllSmuFeatures:
            smu.features_mask = 0xFFFFFFFFFFFFFFFFULL;
            break;

        case PPSMC_MSG_DisableAllSmuFeatures:
            smu.features_mask = 0ULL;
            break;

        case PPSMC_MSG_EnableSmuFeaturesLow:
            smu.features_mask |= smu.arg_reg;
            break;

        case PPSMC_MSG_EnableSmuFeaturesHigh:
            smu.features_mask |= (static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_DisableSmuFeaturesLow:
            smu.features_mask &= ~static_cast<uint64_t>(smu.arg_reg);
            break;

        case PPSMC_MSG_DisableSmuFeaturesHigh:
            smu.features_mask &= ~(static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_GetRunningSmuFeaturesLow:
            smu.arg_reg = static_cast<uint32_t>(smu.features_mask & 0xFFFFFFFFULL);
            break;

        case PPSMC_MSG_GetRunningSmuFeaturesHigh:
            smu.arg_reg = static_cast<uint32_t>((smu.features_mask >> 32) & 0xFFFFFFFFULL);
            break;

        case PPSMC_MSG_SetDriverDramAddrHigh:
            smu.driver_dram_addr = (smu.driver_dram_addr & 0x00000000FFFFFFFFULL) |
                                   (static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_SetDriverDramAddrLow:
        case PPSMC_MSG_SetDriverDramAddr:
            smu.driver_dram_addr = (smu.driver_dram_addr & 0xFFFFFFFF00000000ULL) |
                                   smu.arg_reg;
            break;

        case PPSMC_MSG_SetToolsDramAddrHigh:
            smu.tools_dram_addr = (smu.tools_dram_addr & 0x00000000FFFFFFFFULL) |
                                  (static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_SetToolsDramAddrLow:
        case PPSMC_MSG_SetToolsDramAddr:
            smu.tools_dram_addr = (smu.tools_dram_addr & 0xFFFFFFFF00000000ULL) |
                                  smu.arg_reg;
            break;

        case PPSMC_MSG_SetSystemVirtualDramAddrHigh:
            smu.sys_dram_addr = (smu.sys_dram_addr & 0x00000000FFFFFFFFULL) |
                                (static_cast<uint64_t>(smu.arg_reg) << 32);
            break;

        case PPSMC_MSG_SetSystemVirtualDramAddrLow:
            smu.sys_dram_addr = (smu.sys_dram_addr & 0xFFFFFFFF00000000ULL) |
                                smu.arg_reg;
            break;

        case PPSMC_MSG_TransferTableSmu2Dram:
        case PPSMC_MSG_TransferTableSmu2DramWithAddr: {
            const uint32_t table_id = smu.arg_reg & 0xFFFFu;
            if (table_id == SMU14_TABLE_SMU_METRICS) {
                const uint64_t dst = (smu.driver_dram_addr != 0ULL) ? smu.driver_dram_addr
                                   : (smu.tools_dram_addr != 0ULL)  ? smu.tools_dram_addr
                                                                    : smu.sys_dram_addr;
                write_metrics_table(sim, dst);
            }
            break;
        }

        case PPSMC_MSG_SetWorkloadMask:
            smu.workload_mask = smu.arg_reg;
            recompute_clocks(smu, stats);
            break;

        case PPSMC_MSG_SetSoftMinByFreq:
        case PPSMC_MSG_SetHardMinByFreq: {
            const uint32_t clk_id   = (smu.arg_reg >> 16) & 0xFFFFu;
            const uint32_t freq_mhz = smu.arg_reg & 0xFFFFu;
            if (clk_id == SMU14_PPCLK_GFXCLK && freq_mhz > 0u) {
                smu.soft_min_gfxclk = std::clamp(freq_mhz, 500u, 3130u);
            } else if (clk_id == SMU14_PPCLK_UCLK && freq_mhz > 0u) {
                smu.soft_min_uclk = std::clamp(freq_mhz, 500u, 2500u);
            }
            recompute_clocks(smu, stats);
            break;
        }

        case PPSMC_MSG_SetSoftMaxByFreq:
        case PPSMC_MSG_SetHardMaxByFreq: {
            const uint32_t clk_id   = (smu.arg_reg >> 16) & 0xFFFFu;
            const uint32_t freq_mhz = smu.arg_reg & 0xFFFFu;
            if (clk_id == SMU14_PPCLK_GFXCLK && freq_mhz > 0u) {
                smu.hard_max_gfxclk = std::clamp(freq_mhz, 500u, 3130u);
            } else if (clk_id == SMU14_PPCLK_UCLK && freq_mhz > 0u) {
                smu.hard_max_uclk = std::clamp(freq_mhz, 500u, 2500u);
            }
            recompute_clocks(smu, stats);
            break;
        }

        case PPSMC_MSG_GetMinDpmFreq: {
            const uint32_t clk_id = (smu.arg_reg >> 16) & 0xFFFFu;
            if (clk_id == SMU14_PPCLK_GFXCLK)      smu.arg_reg = 500u;
            else if (clk_id == SMU14_PPCLK_UCLK)   smu.arg_reg = 1000u;
            else if (clk_id == SMU14_PPCLK_FCLK)   smu.arg_reg = 1200u;
            else                                   smu.arg_reg = 800u;
            break;
        }

        case PPSMC_MSG_GetMaxDpmFreq: {
            const uint32_t clk_id = (smu.arg_reg >> 16) & 0xFFFFu;
            if (clk_id == SMU14_PPCLK_GFXCLK)      smu.arg_reg = 3130u;
            else if (clk_id == SMU14_PPCLK_UCLK)   smu.arg_reg = 2500u;
            else if (clk_id == SMU14_PPCLK_FCLK)   smu.arg_reg = 2100u;
            else                                   smu.arg_reg = 1500u;
            break;
        }

        case PPSMC_MSG_AllowGfxOff:
            smu.gfxoff_allowed = true;
            break;

        case PPSMC_MSG_DisallowGfxOff:
            smu.gfxoff_allowed = false;
            break;

        case PPSMC_MSG_GetPptLimit:
            smu.arg_reg = 160u; /* 160W RX 9060 XT TBP */
            break;

        case PPSMC_MSG_UseDefaultPPTable:
        case PPSMC_MSG_TransferTableDram2Smu:
        case PPSMC_MSG_TransferTableDram2SmuWithAddr:
        case PPSMC_MSG_NotifyPowerSource:
        case PPSMC_MSG_SetPptLimit:
        case PPSMC_MSG_PrepareMp1ForUnload:
        case PPSMC_MSG_PowerUpVcn:
        case PPSMC_MSG_PowerDownVcn:
        case PPSMC_MSG_PowerUpJpeg:
        case PPSMC_MSG_PowerDownJpeg:
        case PPSMC_MSG_UseProfilingMode:
        case PPSMC_MSG_AllowGfxDcs:
        case PPSMC_MSG_DisallowGfxDcs:
        case PPSMC_MSG_Mode3Reset:
        case PPSMC_MSG_OverridePcieParameters:
        case PPSMC_MSG_GetAllRunningSmuFeatures:
            break;

        default:
            resp = PPSMC_Result_UnknownCmd;
            break;
    }

    smu.resp_reg = resp;
    stats.smu_msgs_processed++;
}

} /* namespace */

bool SimNavi44::smu_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out) {
    if (seg != 1u) {
        return false;
    }
    switch (reg_off) {
        case SMU14_MSG_REG:       *out = smu_.msg_reg;       return true;
        case SMU14_ARG_REG:       *out = smu_.arg_reg;       return true;
        case SMU14_RESP_REG:      *out = smu_.resp_reg;      return true;
        case SMU14_DBG_PARAM_REG: *out = smu_.dbg_param_reg; return true;
        case SMU14_DBG_RESP_REG:  *out = smu_.dbg_resp_reg;  return true;
        case SMU14_DBG_MSG_REG:   *out = smu_.dbg_msg_reg;   return true;
        default:                  return false;
    }
}

bool SimNavi44::smu_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val) {
    if (seg != 1u) {
        return false;
    }
    switch (reg_off) {
        case SMU14_RESP_REG:
            /* Driver clears RESP to 0 before posting MSG to C2PMSG_66 */
            smu_.resp_reg = val;
            return true;

        case SMU14_ARG_REG:
            smu_.arg_reg = val;
            return true;

        case SMU14_MSG_REG:
            smu_.msg_reg = val;
            execute_smu_message(*this, val);
            return true;

        case SMU14_DBG_PARAM_REG:
            smu_.dbg_param_reg = val;
            return true;

        case SMU14_DBG_RESP_REG:
            smu_.dbg_resp_reg = val;
            return true;

        case SMU14_DBG_MSG_REG:
            smu_.dbg_msg_reg  = val;
            smu_.dbg_resp_reg = PPSMC_Result_OK;
            return true;

        default:
            return false;
    }
}

} /* namespace rdna4 */
