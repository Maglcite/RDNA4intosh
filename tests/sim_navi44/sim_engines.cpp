/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * MES 12.0 Hardware Scheduler, GFX 12.0.0 / Compute PM4 Command Processor,
 * and SDMA 7.0.0 Real Memory-Copy/Const-Fill Executor for Virtual Navi 44.
 */

#include "sim_navi44.h"

#include "hw/gc_12_0_0_regs.h"
#include "hw/gmc_12_0_regs.h"
#include "hw/ih_7_0_0_regs.h"
#include "hw/mes_v12_api.h"
#include "hw/nbif_6_3_1_regs.h"
#include "hw/pm4_gfx12.h"
#include "hw/sdma_7_0_0_regs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace rdna4 {

namespace {

uint32_t normalize_doorbell_qword(uint32_t raw_offset, SimQueueKind kind) {
    /* AMD HW doorbell registers store DWORD offsets (qword_index * 2), whereas
     * some callers pass QWORD indices directly. Disambiguate by engine range. */
    switch (kind) {
        case SimQueueKind::kSdma:
            if (raw_offset >= (RDNA4_DOORBELL_SDMA_ENGINE0 * 2u)) {
                return raw_offset >> 1;
            }
            return raw_offset;

        case SimQueueKind::kGfx:
            if (raw_offset >= (RDNA4_DOORBELL_GFX_RING0 * 2u)) {
                return raw_offset >> 1;
            }
            return raw_offset;

        case SimQueueKind::kMes:
            if (raw_offset == (RDNA4_DOORBELL_MES_RING0 * 2u) ||
                raw_offset == (RDNA4_DOORBELL_MES_RING1 * 2u)) {
                return raw_offset >> 1;
            }
            return raw_offset;

        case SimQueueKind::kKiq:
            return raw_offset;

        case SimQueueKind::kCompute:
            if (raw_offset > RDNA4_DOORBELL_USERQUEUE_END) {
                return raw_offset >> 1;
            }
            if ((raw_offset & 1u) == 0u &&
                raw_offset >= (RDNA4_DOORBELL_MEC_RING0 * 2u) &&
                raw_offset <= (RDNA4_DOORBELL_MEC_RING7 * 2u)) {
                /* Wait: 0x06..0x14 overlaps MEC_RING3..USERQUEUE; keep exact if inside MEC range
                 * and also look up both qword and qword*2 in doorbell dispatch! */
                return raw_offset >> 1;
            }
            return raw_offset;

        default:
            return raw_offset;
    }
}

uint32_t decode_cp_ring_bytes(uint32_t bufsz_field) {
    /* CP RB_BUFSZ / PQ_CONTROL.QUEUE_SIZE: size_dw = 2 << field => bytes = 8 << field */
    const uint32_t f = bufsz_field & 0x1Fu;
    if (f == 0u || f > 20u) {
        return 4096u;
    }
    return 8u << f;
}

uint32_t decode_sdma_ring_bytes(uint32_t rb_size_field) {
    /* SDMA RB_SIZE: size_dw = 1 << field => bytes = 4 << field */
    const uint32_t f = rb_size_field & 0x1Fu;
    if (f == 0u || f > 20u) {
        return 4096u;
    }
    return 4u << f;
}

/* Helper to read 1 dword from a circular ring buffer (CPF/SDMA require PTE.X=1 on GFX12) */
bool read_ring_dw(SimNavi44 &sim, const SimQueueState &q, uint64_t dw_index, uint32_t *out) {
    const uint32_t ring_dw = q.ring_size_bytes / 4u;
    if (ring_dw == 0u) {
        return false;
    }
    const uint64_t byte_off = (dw_index % ring_dw) * 4ULL;
    return sim.read_phys_or_gpu(0u, q.ring_base_addr + byte_off, out, sizeof(uint32_t),
                                SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC);
}

/* Bulk-read contiguous chunks from a circular ring buffer (1-2 calls across wraparound) */
bool read_ring_dws(SimNavi44 &sim, const SimQueueState &q, uint64_t start_dw,
                   uint32_t *out, uint64_t count_dw) {
    const uint64_t ring_dw = q.ring_size_bytes / 4ULL;
    if (ring_dw == 0ULL || count_dw == 0ULL) {
        return false;
    }
    const uint64_t off_dw   = start_dw % ring_dw;
    const uint64_t first_dw = std::min<uint64_t>(count_dw, ring_dw - off_dw);
    bool ok = sim.read_phys_or_gpu(0u, q.ring_base_addr + (off_dw * 4ULL),
                                   out, first_dw * 4ULL,
                                   SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC);
    if (ok && first_dw < count_dw) {
        const uint64_t rem_dw = count_dw - first_dw;
        ok = sim.read_phys_or_gpu(0u, q.ring_base_addr,
                                  out + first_dw, rem_dw * 4ULL,
                                  SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC);
    }
    return ok;
}

/* =========================================================================
 * MES 12.0 Packet Processor
 * ========================================================================= */
void write_mes_fence(SimNavi44 &sim, const struct MES_API_STATUS &st) {
    if (st.api_completion_fence_addr != 0ULL) {
        const uint64_t val = st.api_completion_fence_value;
        sim.write_phys_or_gpu(0u, st.api_completion_fence_addr, &val, sizeof(val));
        if (sim.engines().mes_fence_int_enabled) {
            /* AMD GFX12 hardware: MES EOP uses ME ID = 3 -> ring_id = (3 << 2) = 0x0C */
            sim.inject_ih_iv(SOC21_IH_CLIENTID_GFX,
                             GFX_12_0_0__SRCID__CP_EOP_INTERRUPT,
                             0x0Cu, 0u, 0u,
                             0xB1u, 0u, 0u, 0u);
        }
    }
}

void process_mes_add_queue(SimNavi44 &sim, const union MESAPI__ADD_QUEUE &pkt) {
    auto &stats = sim.stats_mut();
    if (pkt.mqd_addr == 0ULL) {
        return;
    }

    SimQueueState q{};
    q.active   = true;
    q.mqd_addr = pkt.mqd_addr;
    q.wptr_poll_addr = pkt.wptr_addr;

    if (pkt.queue_type == MES_QUEUE_TYPE_GFX) {
        q.kind = SimQueueKind::kGfx;
        q.doorbell_qword = normalize_doorbell_qword(pkt.doorbell_offset, SimQueueKind::kGfx);
        q.ring_id = pkt.queue_id;

        struct v12_gfx_mqd mqd{};
        if (sim.read_phys_or_gpu(0u, pkt.mqd_addr, &mqd, sizeof(mqd))) {
            const uint64_t raw_base =
                (static_cast<uint64_t>(mqd.cp_gfx_hqd_base_hi) << 32) | mqd.cp_gfx_hqd_base;
            q.ring_base_addr = (raw_base << 8);
            if (q.ring_base_addr == 0ULL) {
                q.ring_base_addr = raw_base;
            }
            q.ring_size_bytes = decode_cp_ring_bytes(
                RDNA4_REG_GET_FIELD(mqd.cp_gfx_hqd_cntl, CP_GFX_HQD_CNTL, RB_BUFSZ));
            q.rptr_report_addr =
                (static_cast<uint64_t>(mqd.cp_gfx_hqd_rptr_addr_hi) << 32) |
                mqd.cp_gfx_hqd_rptr_addr;
            if (q.wptr_poll_addr == 0ULL) {
                q.wptr_poll_addr =
                    (static_cast<uint64_t>(mqd.cp_rb_wptr_poll_addr_hi) << 32) |
                    mqd.cp_rb_wptr_poll_addr_lo;
            }
            q.vmid = mqd.cp_gfx_hqd_vmid & 0xFu;
        }
    } else if (pkt.queue_type == MES_QUEUE_TYPE_COMPUTE) {
        q.kind = SimQueueKind::kCompute;
        q.doorbell_qword = normalize_doorbell_qword(pkt.doorbell_offset, SimQueueKind::kCompute);
        q.ring_id = pkt.queue_id;

        struct v12_compute_mqd mqd{};
        if (sim.read_phys_or_gpu(0u, pkt.mqd_addr, &mqd, sizeof(mqd))) {
            const uint64_t raw_base =
                (static_cast<uint64_t>(mqd.cp_hqd_pq_base_hi) << 32) | mqd.cp_hqd_pq_base_lo;
            q.ring_base_addr = (raw_base << 8);
            q.ring_size_bytes = decode_cp_ring_bytes(
                RDNA4_REG_GET_FIELD(mqd.cp_hqd_pq_control, CP_HQD_PQ_CONTROL, QUEUE_SIZE));
            q.rptr_report_addr =
                (static_cast<uint64_t>(mqd.cp_hqd_pq_rptr_report_addr_hi) << 32) |
                mqd.cp_hqd_pq_rptr_report_addr_lo;
            if (q.wptr_poll_addr == 0ULL) {
                q.wptr_poll_addr =
                    (static_cast<uint64_t>(mqd.cp_hqd_pq_wptr_poll_addr_hi) << 32) |
                    mqd.cp_hqd_pq_wptr_poll_addr_lo;
            }
            q.vmid = mqd.cp_hqd_vmid & 0xFu;
        }
    } else if (pkt.queue_type == MES_QUEUE_TYPE_SDMA) {
        q.kind = SimQueueKind::kSdma;
        q.doorbell_qword = normalize_doorbell_qword(pkt.doorbell_offset, SimQueueKind::kSdma);
        q.ring_id = pkt.pipe_id;

        struct v12_sdma_mqd mqd{};
        if (sim.read_phys_or_gpu(0u, pkt.mqd_addr, &mqd, sizeof(mqd))) {
            const uint64_t raw_base =
                (static_cast<uint64_t>(mqd.sdmax_rlcx_rb_base_hi) << 32) |
                mqd.sdmax_rlcx_rb_base;
            q.ring_base_addr = (raw_base << 8);
            q.ring_size_bytes = decode_sdma_ring_bytes(
                RDNA4_REG_GET_FIELD(mqd.sdmax_rlcx_rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_SIZE));
            q.rptr_report_addr =
                (static_cast<uint64_t>(mqd.sdmax_rlcx_rb_rptr_addr_hi) << 32) |
                mqd.sdmax_rlcx_rb_rptr_addr_lo;
            if (q.wptr_poll_addr == 0ULL) {
                q.wptr_poll_addr =
                    (static_cast<uint64_t>(mqd.sdmax_rlcx_rb_wptr_poll_addr_hi) << 32) |
                    mqd.sdmax_rlcx_rb_wptr_poll_addr_lo;
            }
            q.vmid = 0u;
        }
    }

    /* Bind process root page table to VMID if provided */
    if (pkt.page_table_base_addr != 0ULL && q.vmid >= 1u && q.vmid < 16u) {
        sim.gmc_bind_vmid_root(q.vmid, pkt.page_table_base_addr, 3u);
    }
    if (pkt.process_context_addr != 0ULL && q.vmid >= 1u && q.vmid < 16u) {
        sim.engines().proc_ctx_vmid[pkt.process_context_addr] = q.vmid;
    }

    sim.register_queue(q);
    sim.engines().mapped_queues_mask |= (1u << (q.doorbell_qword & 31u));
    stats.mes_queues_added++;

    write_mes_fence(sim, pkt.api_status);
}

void process_mes_ring(SimNavi44 &sim, SimQueueState &q, uint64_t new_wptr) {
    auto &stats = sim.stats_mut();
    uint64_t cur = q.rptr;
    uint32_t guard = 0u;

    while (cur < new_wptr && guard < 1024u) {
        uint32_t dw0 = 0u;
        if (!read_ring_dw(sim, q, cur, &dw0)) {
            break;
        }

        /*
         * MES v12 hardware framing (mes_v12_0.c):
         *   - KIQ (legacy PM4 ring): pads with 0xFFFF1000 / PACKET3_NOP; 0x00000000 hangs CP!
         *   - MES_SCH (MES API ring): fixed 64-dword MES_API_HEADER frames (align_mask=1, nop=0);
         *     NO 0xFFFF1000 PM4 NOP padding (header.type == 0 is invalid on MES_SCH!).
         */
        if (dw0 == 0u) {
            stats.mes_zero_dword_rejections++;
            /* Leave rptr stalled at the bad dword and withhold completion fence */
            q.rptr = cur;
            return;
        }

        if (q.kind == SimQueueKind::kKiq) {
            if (dw0 == RDNA4_PM4_NOP_DWORD) {
                cur += 1u;
                guard++;
                continue;
            }
            /* Handle standard PM4 NOP with explicit count on KIQ */
            if (((dw0 >> 30) == RDNA4_PACKET_TYPE3) && (((dw0 >> 8) & 0xFFu) == PACKET3_NOP)) {
                const uint32_t cnt = (dw0 >> 16) & 0x3FFFu;
                cur += (cnt == 0x3FFFu) ? 1u : (cnt + 2u);
                guard++;
                continue;
            }
        } else if (dw0 == RDNA4_PM4_NOP_DWORD) {
            /* PM4 NOP 0xFFFF1000 is illegal on MES scheduler API ring (header.type == 0) */
            stats.pm4_errors++;
            q.rptr = cur;
            return;
        }

        union MES_API_HEADER hdr{};
        hdr.u32All = dw0;

        if (hdr.type != MES_API_TYPE_SCHEDULER || hdr.dwsize == 0u ||
            hdr.dwsize > API_FRAME_SIZE_IN_DWORDS) {
            stats.pm4_errors++;
            cur += 1u;
            guard++;
            continue;
        }

        /* Read 64-dword MES API frame (remaining dwords beyond dwsize are ignored/zero) */
        uint32_t frame[API_FRAME_SIZE_IN_DWORDS]{};
        const uint32_t copy_dw = std::min<uint32_t>(API_FRAME_SIZE_IN_DWORDS,
                                                    static_cast<uint32_t>(new_wptr - cur));
        for (uint32_t i = 0u; i < copy_dw; ++i) {
            read_ring_dw(sim, q, cur + i, &frame[i]);
        }

        /* Advance by full API frame (64 dw) if available, else hdr.dwsize */
        const uint32_t advance_dw =
            (new_wptr - cur >= API_FRAME_SIZE_IN_DWORDS) ? API_FRAME_SIZE_IN_DWORDS : hdr.dwsize;

        switch (hdr.opcode) {
            case MES_SCH_API_SET_HW_RSRC: {
                union MESAPI_SET_HW_RESOURCES pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                sim.engines().mes_fence_int_enabled = (pkt.enable_mes_fence_int != 0u);
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_SET_HW_RSRC_1: {
                union MESAPI_SET_HW_RESOURCES_1 pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_QUERY_SCHEDULER_STATUS: {
                union MESAPI__QUERY_MES_STATUS pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                if (pkt.subopcode == MES_API_QUERY_MES__CHECK_HEALTHY &&
                    pkt.healthy_check.healthy_addr != 0ULL) {
                    const uint32_t healthy = 1u;
                    sim.write_phys_or_gpu(0u, pkt.healthy_check.healthy_addr,
                                          &healthy, sizeof(healthy));
                }
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_ADD_QUEUE: {
                union MESAPI__ADD_QUEUE pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                process_mes_add_queue(sim, pkt);
                break;
            }
            case MES_SCH_API_REMOVE_QUEUE: {
                union MESAPI__REMOVE_QUEUE pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                const SimQueueKind k =
                    (pkt.queue_type == MES_QUEUE_TYPE_GFX)     ? SimQueueKind::kGfx :
                    (pkt.queue_type == MES_QUEUE_TYPE_COMPUTE) ? SimQueueKind::kCompute :
                                                                 SimQueueKind::kSdma;
                const uint32_t db_qw = normalize_doorbell_qword(pkt.doorbell_offset, k);
                sim.unregister_queue(db_qw);
                sim.engines().mapped_queues_mask &= ~(1u << (db_qw & 31u));
                stats.mes_queues_removed++;
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_RESET: {
                union MESAPI__RESET pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                if (pkt.reset_queue_only) {
                    const SimQueueKind k =
                        (pkt.queue_type == MES_QUEUE_TYPE_GFX)     ? SimQueueKind::kGfx :
                        (pkt.queue_type == MES_QUEUE_TYPE_COMPUTE) ? SimQueueKind::kCompute :
                                                                     SimQueueKind::kSdma;
                    const uint32_t db_qw = normalize_doorbell_qword(pkt.doorbell_offset, k);
                    auto it = sim.engines().queues.find(db_qw);
                    if (it != sim.engines().queues.end()) {
                        it->second.hung = false;
                        it->second.rptr = it->second.wptr;
                    }
                } else {
                    /* Reset any hung queues */
                    for (auto &kv : sim.engines().queues) {
                        if (kv.second.hung) {
                            kv.second.hung = false;
                            kv.second.rptr = kv.second.wptr;
                        }
                    }
                }
                stats.mes_resets++;
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_UPDATE_ROOT_PAGE_TABLE: {
                union MESAPI__UPDATE_ROOT_PAGE_TABLE pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                uint32_t target_vmid = 0u;
                if (pkt.process_context_addr != 0ULL) {
                    auto it = sim.engines().proc_ctx_vmid.find(pkt.process_context_addr);
                    if (it != sim.engines().proc_ctx_vmid.end()) {
                        target_vmid = it->second;
                    }
                }
                if (target_vmid == 0u &&
                    pkt.process_context_array_index >= 1u &&
                    pkt.process_context_array_index < 16u) {
                    target_vmid = pkt.process_context_array_index;
                }
                if (target_vmid >= 1u && target_vmid < 16u && pkt.page_table_base_addr != 0ULL) {
                    sim.gmc_bind_vmid_root(target_vmid, pkt.page_table_base_addr, 3u);
                    sim.gmc().mm_ctx[target_vmid].pt_base = pkt.page_table_base_addr;
                }
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_INV_TLBS: {
                union MESAPI__INV_TLBS pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                stats.vm_tlb_flushes++;
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_SET_LOG_BUFFER: {
                union MESAPI__SET_LOGGING_BUFFER pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_SET_SCHEDULING_CONFIG: {
                union MESAPI__SET_SCHEDULING_CONFIG pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_SUSPEND: {
                union MESAPI__SUSPEND pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_RESUME: {
                union MESAPI__RESUME pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            case MES_SCH_API_MISC: {
                union MESAPI__MISC pkt{};
                std::memcpy(&pkt, frame, sizeof(pkt));
                write_mes_fence(sim, pkt.api_status);
                break;
            }
            default:
                break;
        }

        stats.mes_cmds_processed++;
        cur += advance_dw;
        guard++;
    }

    q.rptr = cur;
    q.wptr = new_wptr;
    if (q.rptr_report_addr != 0ULL) {
        const uint32_t rptr32 = static_cast<uint32_t>(q.rptr & 0xFFFFFFFFULL);
        sim.write_phys_or_gpu(0u, q.rptr_report_addr, &rptr32, sizeof(rptr32));
    }
}

/* =========================================================================
 * GFX 12.0.0 & Compute PM4 Command Stream Validator + Executor
 * ========================================================================= */
void verify_shader_executable(SimNavi44 &sim, uint32_t vmid, uint64_t shader_va) {
    if (shader_va == 0ULL) {
        return;
    }
    GmcTranslation tr{};
    if (sim.gmc_translate(vmid, shader_va, SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC, &tr)) {
        sim.stats_mut().pm4_shader_fetches_verified++;
    }
}

void execute_pm4_stream(SimNavi44 &sim,
                        SimQueueState &q,
                        const uint32_t *dws,
                        size_t num_dws,
                        uint32_t cur_vmid,
                        uint32_t ib_depth) {
    auto &stats = sim.stats_mut();
    size_t idx = 0u;

    while (idx < num_dws) {
        const uint32_t hdr = dws[idx];

        /* Single-dword GFX12 NOP padding */
        if (hdr == RDNA4_PM4_NOP_DWORD) {
            stats.pm4_packets_parsed++;
            idx += 1u;
            continue;
        }

        const uint32_t pkt_type = (hdr >> 30) & 0x3u;
        if (pkt_type == RDNA4_PACKET_TYPE2) {
            /* Legacy Type-2 NOP */
            stats.pm4_packets_parsed++;
            idx += 1u;
            continue;
        }
        if (pkt_type == RDNA4_PACKET_TYPE0) {
            const uint32_t count = ((hdr >> 16) & 0x3FFFu) + 1u;
            if (idx + 1u + count > num_dws) {
                stats.pm4_errors++;
                break;
            }
            stats.pm4_packets_parsed++;
            idx += 1u + count;
            continue;
        }
        if (pkt_type != RDNA4_PACKET_TYPE3) {
            stats.pm4_errors++;
            idx += 1u;
            continue;
        }

        const uint32_t op       = (hdr >> 8) & 0xFFu;
        const uint32_t count_m1 = (hdr >> 16) & 0x3FFFu;
        const uint32_t body_dw  = (op == PACKET3_NOP && count_m1 == 0x3FFFu) ? 0u : (count_m1 + 1u);

        if (idx + 1u + body_dw > num_dws) {
            stats.pm4_errors++;
            break;
        }

        const uint32_t *body = &dws[idx + 1u];
        stats.pm4_packets_parsed++;

        switch (op) {
            case PACKET3_NOP:
                break;

            case PACKET3_INDIRECT_BUFFER:
            case PACKET3_INDIRECT_BUFFER_PRIV:
            case PACKET3_INDIRECT_BUFFER_CNST:
            case PACKET3_INDIRECT_BUFFER_PASID: {
                if (body_dw >= 3u && ib_depth < 8u) {
                    /* Per AMD GFX12 HW / gfx_v12_0.c:4558, MEC compute rings require
                     * PACKET3_INDIRECT_BUFFER_VALID (bit 23); GFX PFP/ME rings do not set it. */
                    if (q.kind == SimQueueKind::kCompute &&
                        (body[2] & PACKET3_INDIRECT_BUFFER_VALID) == 0u) {
                        stats.pm4_errors++;
                        break;
                    }
                    const uint64_t ib_va =
                        (static_cast<uint64_t>(body[1]) << 32) | (body[0] & 0xFFFFFFFCu);
                    const uint32_t ib_sz_dw = body[2] & 0xFFFFFu;
                    const uint32_t ib_vmid  = (body[2] >> 24) & 0xFu;
                    const uint32_t eff_vmid = (ib_vmid != 0u) ? ib_vmid : cur_vmid;

                    if (ib_sz_dw > 0u && ib_sz_dw <= (256u * 1024u)) {
                        std::vector<uint32_t> ib_buf(ib_sz_dw);
                        if (sim.gmc_read(eff_vmid, ib_va, ib_buf.data(),
                                         static_cast<uint64_t>(ib_sz_dw) * 4ULL,
                                         SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC)) {
                            stats.pm4_ibs_executed++;
                            execute_pm4_stream(sim, q, ib_buf.data(), ib_buf.size(),
                                               eff_vmid, ib_depth + 1u);
                        } else {
                            stats.pm4_errors++;
                        }
                    }
                }
                break;
            }

            case PACKET3_SET_SH_REG:
            case PACKET3_SET_SH_REG_INDEX:
            case 0xBAu: { /* PKT3_SET_SH_REG_PAIRS (GFX12): (offset, value)^n */
                auto handle_sh_reg = [&](uint32_t sh_off, uint32_t val) {
                    /* Exact GFX12 SH shader PC offsets (from gfx12.json, relative to 0x2C00):
                     *   PS: LO=0x008, HI=0x009
                     *   ES (merged NGG VS/TES/GS): LO=0x089, HI=0x086
                     *   LS (merged HS/TCS): LO=0x109, HI=0x106
                     *   CS: LO=0x20C, HI=0x20D
                     * Note: 0x084/0x085 (SPI_SHADER_PGM_LO/HI_GS) holds an unshifted 64-bit
                     * descriptor BO VA on GFX12 and is NOT a << 8 shifted shader PC. */
                    if (sh_off == 0x008u) {
                        q.sh_pgm_ps_lo = val;
                        q.sh_pgm_ps_va = ((static_cast<uint64_t>(q.sh_pgm_ps_hi) << 32) | q.sh_pgm_ps_lo) << 8;
                    } else if (sh_off == 0x009u) {
                        q.sh_pgm_ps_hi = val;
                        q.sh_pgm_ps_va = ((static_cast<uint64_t>(q.sh_pgm_ps_hi) << 32) | q.sh_pgm_ps_lo) << 8;
                    } else if (sh_off == 0x089u) {
                        q.sh_pgm_es_lo = val;
                        q.sh_pgm_es_va = ((static_cast<uint64_t>(q.sh_pgm_es_hi) << 32) | q.sh_pgm_es_lo) << 8;
                    } else if (sh_off == 0x086u) {
                        q.sh_pgm_es_hi = val;
                        q.sh_pgm_es_va = ((static_cast<uint64_t>(q.sh_pgm_es_hi) << 32) | q.sh_pgm_es_lo) << 8;
                    } else if (sh_off == 0x109u) {
                        q.sh_pgm_ls_lo = val;
                        q.sh_pgm_ls_va = ((static_cast<uint64_t>(q.sh_pgm_ls_hi) << 32) | q.sh_pgm_ls_lo) << 8;
                    } else if (sh_off == 0x106u) {
                        q.sh_pgm_ls_hi = val;
                        q.sh_pgm_ls_va = ((static_cast<uint64_t>(q.sh_pgm_ls_hi) << 32) | q.sh_pgm_ls_lo) << 8;
                    } else if (sh_off == 0x20Cu) {
                        q.sh_pgm_cs_lo = val;
                        q.sh_pgm_cs_va = ((static_cast<uint64_t>(q.sh_pgm_cs_hi) << 32) | q.sh_pgm_cs_lo) << 8;
                    } else if (sh_off == 0x20Du) {
                        q.sh_pgm_cs_hi = val;
                        q.sh_pgm_cs_va = ((static_cast<uint64_t>(q.sh_pgm_cs_hi) << 32) | q.sh_pgm_cs_lo) << 8;
                    }
                };
                if (op == 0xBAu) {
                    for (uint32_t p = 0u; p + 1u < body_dw; p += 2u) {
                        handle_sh_reg(body[p] & 0xFFFFu, body[p + 1u]);
                    }
                } else if (body_dw >= 2u) {
                    const uint32_t base_off = body[0] & 0xFFFFu;
                    for (uint32_t r = 1u; r < body_dw; ++r) {
                        handle_sh_reg(base_off + (r - 1u), body[r]);
                    }
                }
                break;
            }

            case PACKET3_SET_CONTEXT_REG:
            case PACKET3_SET_CONTEXT_REG_INDEX:
            case PACKET3_SET_UCONFIG_REG:
            case PACKET3_SET_UCONFIG_REG_INDEX:
            case 0xB8u: /* PKT3_SET_CONTEXT_REG_PAIRS (GFX12) */
            case 0xB9u: /* PKT3_SET_CONTEXT_REG_PAIRS_PACKED */
            case 0xBBu: /* PKT3_SET_SH_REG_PAIRS_PACKED */
            case 0xBDu: /* PKT3_SET_SH_REG_PAIRS_PACKED_N */
            case 0xBEu: /* PKT3_SET_UCONFIG_REG_PAIRS (GFX12) */
            case PACKET3_ACQUIRE_MEM:
            case PACKET3_EVENT_WRITE:
            case PACKET3_PFP_SYNC_ME:
            case PACKET3_CONTEXT_CONTROL:
            case PACKET3_CLEAR_STATE:
            case PACKET3_INDEX_TYPE:
            case PACKET3_NUM_INSTANCES:
            case PACKET3_WAIT_REG_MEM: {
                /* op == 1 (reg_write_reg_wait) writes body[3] to register body[1] */
                if (body_dw >= 5u && ((body[0] >> 4) & 0x3u) == 1u) {
                    sim.mmio_write32(body[1], body[3]);
                }
                break;
            }
            case PACKET3_WAIT_REG_MEM64:
            case PACKET3_PRIME_UTCL2:
            case PACKET3_DMA_DATA:
                break;

            case PACKET3_HDP_FLUSH:
                stats.hdp_flushes++;
                break;

            case PACKET3_DRAW_INDEX_2:
            case PACKET3_DRAW_INDEX_AUTO:
            case PACKET3_DRAW_INDEX_INDIRECT:
            case PACKET3_DRAW_INDEX_OFFSET_2:
            case PACKET3_DRAW_INDEX_MULTI_AUTO:
            case PACKET3_DRAW_INDEX_INDIRECT_MULTI:
            case PACKET3_DRAW_INDEX_MULTI_INST:
                stats.pm4_draws++;
                verify_shader_executable(sim, cur_vmid, q.sh_pgm_es_va);
                verify_shader_executable(sim, cur_vmid, q.sh_pgm_ls_va);
                verify_shader_executable(sim, cur_vmid, q.sh_pgm_ps_va);
                break;

            case PACKET3_DISPATCH_DIRECT:
            case PACKET3_DISPATCH_INDIRECT:
                stats.pm4_dispatches++;
                verify_shader_executable(sim, cur_vmid, q.sh_pgm_cs_va);
                break;

            case PACKET3_WRITE_DATA: {
                if (body_dw >= 4u) {
                    const uint32_t dst_sel = (body[0] >> 8) & 0xFu;
                    const uint64_t dst_addr =
                        (static_cast<uint64_t>(body[2]) << 32) | (body[1] & 0xFFFFFFFCu);
                    const uint32_t data_cnt = body_dw - 3u;
                    if (dst_sel == WRITE_DATA_DST_REG) {
                        for (uint32_t w = 0u; w < data_cnt; ++w) {
                            sim.mmio_write32(body[1] + w, body[3u + w]);
                        }
                    } else if (dst_sel == WRITE_DATA_DST_MEMORY || dst_sel == WRITE_DATA_DST_TC_L2) {
                        sim.write_phys_or_gpu(cur_vmid, dst_addr, &body[3],
                                              static_cast<uint64_t>(data_cnt) * 4ULL);
                    }
                }
                break;
            }

            case PACKET3_RELEASE_MEM: {
                if (body_dw >= 6u) {
                    const uint32_t data_ctrl = body[1];
                    const uint32_t int_sel   = (data_ctrl >> 24) & 0x7u;
                    const uint32_t data_sel  = (data_ctrl >> 29) & 0x7u;
                    const uint64_t addr      =
                        (static_cast<uint64_t>(body[3]) << 32) | body[2];
                    const uint32_t data_lo   = body[4];
                    const uint32_t data_hi   = body[5];
                    const uint32_t int_ctx   = (body_dw >= 7u) ? body[6] : data_lo;

                    if (addr != 0ULL) {
                        if (data_sel == RELEASE_MEM_DATA_IMM32) {
                            sim.write_phys_or_gpu(cur_vmid, addr, &data_lo, sizeof(uint32_t));
                            stats.pm4_fences_written++;
                        } else if (data_sel == RELEASE_MEM_DATA_IMM64) {
                            const uint64_t val64 =
                                (static_cast<uint64_t>(data_hi) << 32) | data_lo;
                            sim.write_phys_or_gpu(cur_vmid, addr, &val64, sizeof(uint64_t));
                            stats.pm4_fences_written++;
                        } else if (data_sel == RELEASE_MEM_DATA_GPU_CLOCK) {
                            const uint64_t clk = sim.ih().timestamp + 100ULL;
                            sim.write_phys_or_gpu(cur_vmid, addr, &clk, sizeof(uint64_t));
                            stats.pm4_fences_written++;
                        }
                    }

                    if (int_sel == RELEASE_MEM_INT_ONLY ||
                        int_sel == RELEASE_MEM_INT_AFTER_WRITE_CONFIRM) {
                        const uint8_t iv_ring_id =
                            (q.kind == SimQueueKind::kCompute)
                                ? static_cast<uint8_t>((1u << 2) | (q.ring_id & 0x3u))
                                : static_cast<uint8_t>(q.ring_id & 0xFFu);
                        sim.inject_ih_iv(SOC21_IH_CLIENTID_GFX,
                                         GFX_12_0_0__SRCID__CP_EOP_INTERRUPT,
                                         iv_ring_id,
                                         static_cast<uint8_t>(cur_vmid & 0xFu),
                                         0u,
                                         int_ctx, data_hi, 0u, 0u);
                    }
                }
                break;
            }

            default:
                break;
        }

        idx += 1u + body_dw;
    }
}

void process_pm4_ring(SimNavi44 &sim, SimQueueState &q, uint64_t new_wptr) {
    if (q.hung) {
        /* Simulated hang: record wptr but do NOT advance rptr or execute packets */
        q.wptr = new_wptr;
        return;
    }

    if (new_wptr <= q.rptr || q.ring_size_bytes == 0u) {
        q.wptr = new_wptr;
        return;
    }

    const uint64_t count_dw = std::min<uint64_t>(new_wptr - q.rptr, q.ring_size_bytes / 4ULL);
    std::vector<uint32_t> linear(static_cast<size_t>(count_dw));
    (void)read_ring_dws(sim, q, q.rptr, linear.data(), count_dw);

    execute_pm4_stream(sim, q, linear.data(), linear.size(), q.vmid, 0u);

    q.rptr = new_wptr;
    q.wptr = new_wptr;

    if (q.rptr_report_addr != 0ULL) {
        const uint32_t rptr32 = static_cast<uint32_t>(q.rptr & 0xFFFFFFFFULL);
        sim.write_phys_or_gpu(0u, q.rptr_report_addr, &rptr32, sizeof(rptr32));
    }
}

/* =========================================================================
 * SDMA 7.0.0 Real Memory-Copy / Const-Fill / Fence / Trap Executor
 * ========================================================================= */
void execute_sdma_stream(SimNavi44 &sim,
                         SimQueueState &q,
                         const uint32_t *dws,
                         size_t num_dws,
                         uint32_t cur_vmid,
                         uint32_t ib_depth) {
    auto &stats = sim.stats_mut();
    size_t idx = 0u;

    while (idx < num_dws) {
        const uint32_t hdr    = dws[idx];
        const uint32_t op     = hdr & 0xFFu;
        const uint32_t sub_op = (hdr >> 8) & 0xFFu;

        stats.sdma_packets_executed++;
        switch (op) {
            case SDMA_OP_NOP: {
                const uint32_t extra = (hdr >> 16) & 0x3FFFu;
                idx += 1u + extra;
                break;
            }

            case SDMA_OP_COPY: {
                /* SDMA 7.0 SDMA_SUBOP_COPY_LINEAR is 8 dwords when CPV=1 (bit 19), 7 dwords otherwise */
                const size_t pkt_dw = ((hdr & (1u << 19)) != 0u) ? 8u : 7u;
                if (sub_op == SDMA_SUBOP_COPY_LINEAR && idx + pkt_dw <= num_dws) {
                    const uint64_t byte_cnt = static_cast<uint64_t>(dws[idx + 1u] & 0x3FFFFFFFu) + 1ULL;
                    const uint64_t src_addr =
                        (static_cast<uint64_t>(dws[idx + 4u]) << 32) | dws[idx + 3u];
                    const uint64_t dst_addr =
                        (static_cast<uint64_t>(dws[idx + 6u]) << 32) | dws[idx + 5u];

                    /* Execute real byte-for-byte copy in 64 KiB streaming chunks through GMC 12.0! */
                    std::vector<uint8_t> tmp(static_cast<size_t>(std::min<uint64_t>(byte_cnt, 65536ULL)));
                    uint64_t copied = 0ULL;
                    bool ok = true;
                    while (copied < byte_cnt) {
                        const uint64_t chunk = std::min<uint64_t>(byte_cnt - copied, tmp.size());
                        if (!sim.read_phys_or_gpu(cur_vmid, src_addr + copied, tmp.data(), chunk) ||
                            !sim.write_phys_or_gpu(cur_vmid, dst_addr + copied, tmp.data(), chunk)) {
                            ok = false;
                            break;
                        }
                        copied += chunk;
                    }
                    if (ok) {
                        stats.sdma_copies++;
                        stats.sdma_copy_bytes += byte_cnt;
                    }
                    idx += std::min(pkt_dw, num_dws - idx);
                } else {
                    idx += std::min(pkt_dw, num_dws - idx);
                }
                break;
            }

            case SDMA_OP_CONST_FILL: {
                if (idx + 5u <= num_dws) {
                    const uint64_t dst_addr =
                        (static_cast<uint64_t>(dws[idx + 2u]) << 32) | dws[idx + 1u];
                    const uint32_t fill_val = dws[idx + 3u];
                    const uint64_t byte_cnt = static_cast<uint64_t>(dws[idx + 4u] & 0x3FFFFFFFu) + 1ULL;

                    const size_t buf_bytes = static_cast<size_t>(std::min<uint64_t>(byte_cnt, 65536ULL));
                    std::vector<uint8_t> pattern(buf_bytes);
                    for (size_t off = 0u; off < buf_bytes; ++off) {
                        pattern[off] = static_cast<uint8_t>((fill_val >> ((off & 3u) * 8u)) & 0xFFu);
                    }

                    uint64_t filled = 0ULL;
                    bool ok = true;
                    while (filled < byte_cnt) {
                        const uint64_t chunk = std::min<uint64_t>(byte_cnt - filled, pattern.size());
                        if (!sim.write_phys_or_gpu(cur_vmid, dst_addr + filled, pattern.data(), chunk)) {
                            ok = false;
                            break;
                        }
                        filled += chunk;
                    }
                    if (ok) {
                        stats.sdma_const_fills++;
                        stats.sdma_const_fill_bytes += byte_cnt;
                    }
                }
                idx += 5u;
                break;
            }

            case SDMA_OP_WRITE: {
                if (idx + 4u <= num_dws) {
                    const uint64_t dst_addr =
                        (static_cast<uint64_t>(dws[idx + 2u]) << 32) | dws[idx + 1u];
                    const uint32_t count_dw = (dws[idx + 3u] & 0xFFFFFu) + 1u;
                    if (idx + 4u + count_dw <= num_dws) {
                        sim.write_phys_or_gpu(cur_vmid, dst_addr, &dws[idx + 4u],
                                              static_cast<uint64_t>(count_dw) * 4ULL);
                    }
                    idx += 4u + count_dw;
                } else {
                    idx = num_dws;
                }
                break;
            }

            case SDMA_OP_INDIRECT: {
                if (idx + 6u <= num_dws && ib_depth < 8u) {
                    const uint32_t ib_vmid = (hdr >> 16) & 0xFu;
                    const uint32_t eff_vmid = (ib_vmid != 0u) ? ib_vmid : cur_vmid;
                    const uint64_t ib_va =
                        (static_cast<uint64_t>(dws[idx + 2u]) << 32) | (dws[idx + 1u] & 0xFFFFFFFCu);
                    const uint32_t ib_dw = dws[idx + 3u] & 0xFFFFFu;
                    if (ib_dw > 0u && ib_dw <= (256u * 1024u)) {
                        std::vector<uint32_t> ib_buf(ib_dw);
                        if (sim.gmc_read(eff_vmid, ib_va, ib_buf.data(),
                                         static_cast<uint64_t>(ib_dw) * 4ULL,
                                         SIM_VM_ACCESS_READ | SIM_VM_ACCESS_EXEC)) {
                            execute_sdma_stream(sim, q, ib_buf.data(), ib_buf.size(),
                                                eff_vmid, ib_depth + 1u);
                        }
                    }
                }
                idx += 6u;
                break;
            }

            case SDMA_OP_FENCE: {
                if (idx + 4u <= num_dws) {
                    const uint64_t addr =
                        (static_cast<uint64_t>(dws[idx + 2u]) << 32) | dws[idx + 1u];
                    const uint32_t seq = dws[idx + 3u];
                    if (addr != 0ULL) {
                        sim.write_phys_or_gpu(cur_vmid, addr, &seq, sizeof(seq));
                        stats.sdma_fences_written++;
                    }
                }
                idx += 4u;
                break;
            }

            case SDMA_OP_TRAP: {
                const uint32_t int_ctx = (idx + 1u < num_dws) ? dws[idx + 1u] : 0u;
                stats.sdma_traps++;
                sim.inject_ih_iv(SOC21_IH_CLIENTID_GFX,
                                 GFX_12_0_0__SRCID__SDMA_TRAP,
                                 static_cast<uint8_t>(q.ring_id & 0xFFu),
                                 static_cast<uint8_t>(cur_vmid & 0xFu),
                                 0u,
                                 int_ctx, 0u, 0u, 0u);
                idx += 2u;
                break;
            }

            case SDMA_OP_POLL_REGMEM:
                idx += 6u;
                break;

            case SDMA_OP_GPUVM_INV:
                stats.vm_tlb_flushes++;
                idx += 2u;
                break;

            case SDMA_OP_GCR_REQ:
                idx += 4u;
                break;

            case SDMA_OP_TIMESTAMP:
                idx += 3u;
                break;

            case SDMA_OP_SEM:
                idx += 3u;
                break;

            case SDMA_OP_SRBM_WRITE:
                if (idx + 3u <= num_dws) {
                    sim.mmio_write32(dws[idx + 1u] >> 2, dws[idx + 2u]);
                }
                idx += 3u;
                break;

            case SDMA_OP_ATOMIC:
                idx += 8u;
                break;

            default:
                idx += 1u;
                break;
        }
    }
}

void process_sdma_ring(SimNavi44 &sim, SimQueueState &q, uint64_t new_wptr_raw) {
    if (q.hung) {
        q.wptr = new_wptr_raw;
        return;
    }

    if (q.ring_size_bytes == 0u || new_wptr_raw <= q.rptr) {
        q.wptr = new_wptr_raw;
        return;
    }

    /* Strict AMD SDMA v7 byte-offset doorbells (wptr_dw << 2) */
    const uint64_t delta_raw = new_wptr_raw - q.rptr;
    if ((delta_raw & 3ULL) != 0ULL || (q.rptr & 3ULL) != 0ULL) {
        sim.stats_mut().pm4_errors++;
        return;
    }
    const uint64_t start_dw = q.rptr >> 2;
    const uint64_t count_dw = std::min<uint64_t>(delta_raw >> 2, q.ring_size_bytes / 4ULL);

    std::vector<uint32_t> linear(static_cast<size_t>(count_dw));
    (void)read_ring_dws(sim, q, start_dw, linear.data(), count_dw);

    execute_sdma_stream(sim, q, linear.data(), linear.size(), q.vmid, 0u);

    q.rptr = new_wptr_raw;
    q.wptr = new_wptr_raw;

    if (q.rptr_report_addr != 0ULL) {
        const uint64_t rptr64 = q.rptr;
        sim.write_phys_or_gpu(0u, q.rptr_report_addr, &rptr64, sizeof(rptr64));
    }

    const uint32_t inst = (q.ring_id < 2u) ? q.ring_id : 0u;
    sim.engines().sdma_regs[inst].rb_rptr    = static_cast<uint32_t>(q.rptr & 0xFFFFFFFFULL);
    sim.engines().sdma_regs[inst].rb_rptr_hi = static_cast<uint32_t>(q.rptr >> 32);
}

void activate_cp_hqd(SimNavi44 &sim) {
    auto &eng = sim.engines();
    const uint32_t raw_db = RDNA4_REG_GET_FIELD(eng.cp_hqd_pq_doorbell_cntl,
                                                CP_HQD_PQ_DOORBELL_CONTROL, DOORBELL_OFFSET);

    SimQueueKind kind = SimQueueKind::kCompute;
    uint32_t db_qw = raw_db;
    if (raw_db == RDNA4_DOORBELL_MES_RING0 || raw_db == (RDNA4_DOORBELL_MES_RING0 * 2u)) {
        kind  = SimQueueKind::kMes;
        db_qw = RDNA4_DOORBELL_MES_RING0;
    } else if (raw_db == RDNA4_DOORBELL_MES_RING1 || raw_db == (RDNA4_DOORBELL_MES_RING1 * 2u)) {
        kind  = SimQueueKind::kMes;
        db_qw = RDNA4_DOORBELL_MES_RING1;
    } else if (raw_db == RDNA4_DOORBELL_KIQ) {
        kind  = SimQueueKind::kKiq;
        db_qw = RDNA4_DOORBELL_KIQ;
    } else {
        db_qw = normalize_doorbell_qword(raw_db, SimQueueKind::kCompute);
    }

    SimQueueState q{};
    q.kind             = kind;
    q.active           = true;
    q.doorbell_qword   = db_qw;
    q.ring_id          = (db_qw >= RDNA4_DOORBELL_MEC_RING0 && db_qw <= RDNA4_DOORBELL_MEC_RING7)
                             ? (db_qw - RDNA4_DOORBELL_MEC_RING0)
                             : 0u;
    q.vmid             = eng.cp_hqd_vmid & 0xFu;
    q.ring_base_addr   = ((static_cast<uint64_t>(eng.cp_hqd_pq_base_hi) << 32) |
                          eng.cp_hqd_pq_base) << 8;
    q.ring_size_bytes  = decode_cp_ring_bytes(
        RDNA4_REG_GET_FIELD(eng.cp_hqd_pq_control, CP_HQD_PQ_CONTROL, QUEUE_SIZE));
    q.rptr_report_addr = (static_cast<uint64_t>(eng.cp_hqd_pq_rptr_addr_hi) << 32) |
                         eng.cp_hqd_pq_rptr_addr;
    q.wptr_poll_addr   = (static_cast<uint64_t>(eng.cp_hqd_pq_wptr_poll_hi) << 32) |
                         eng.cp_hqd_pq_wptr_poll_lo;

    sim.register_queue(q);
}

void activate_gfx_rb0(SimNavi44 &sim) {
    auto &eng = sim.engines();
    const uint32_t raw_db = RDNA4_REG_GET_FIELD(eng.cp_rb0_doorbell_cntl,
                                                CP_RB_DOORBELL_CONTROL, DOORBELL_OFFSET);
    const uint32_t db_qw = (raw_db != 0u)
                               ? normalize_doorbell_qword(raw_db, SimQueueKind::kGfx)
                               : RDNA4_DOORBELL_GFX_RING0;

    SimQueueState q{};
    q.kind             = SimQueueKind::kGfx;
    q.active           = true;
    q.doorbell_qword   = db_qw;
    q.ring_id          = 0u;
    q.vmid             = eng.cp_rb0_vmid & 0xFu;
    q.ring_base_addr   = ((static_cast<uint64_t>(eng.cp_rb0_base_hi) << 32) |
                          eng.cp_rb0_base) << 8;
    q.ring_size_bytes  = decode_cp_ring_bytes(
        RDNA4_REG_GET_FIELD(eng.cp_rb0_cntl, CP_RB0_CNTL, RB_BUFSZ));
    q.rptr_report_addr = (static_cast<uint64_t>(eng.cp_rb0_rptr_addr_hi) << 32) |
                         eng.cp_rb0_rptr_addr;
    q.wptr_poll_addr   = (static_cast<uint64_t>(eng.cp_rb0_wptr_poll_hi) << 32) |
                         eng.cp_rb0_wptr_poll_lo;

    sim.register_queue(q);
}

void activate_sdma_queue(SimNavi44 &sim, uint32_t inst) {
    auto &sr = sim.engines().sdma_regs[inst];
    const uint32_t raw_db = RDNA4_REG_GET_FIELD(sr.doorbell_offset,
                                                SDMA0_QUEUE0_DOORBELL_OFFSET, OFFSET);
    const uint32_t default_db = (inst == 0u) ? RDNA4_DOORBELL_SDMA_ENGINE0
                                             : RDNA4_DOORBELL_SDMA_ENGINE1;
    const uint32_t db_qw = (raw_db != 0u)
                               ? normalize_doorbell_qword(raw_db, SimQueueKind::kSdma)
                               : default_db;

    SimQueueState q{};
    q.kind             = SimQueueKind::kSdma;
    q.active           = true;
    q.doorbell_qword   = db_qw;
    q.ring_id          = inst;
    q.vmid             = 0u;
    q.ring_base_addr   = ((static_cast<uint64_t>(sr.rb_base_hi) << 32) | sr.rb_base) << 8;
    q.ring_size_bytes  = decode_sdma_ring_bytes(
        RDNA4_REG_GET_FIELD(sr.rb_cntl, SDMA0_QUEUE0_RB_CNTL, RB_SIZE));
    q.rptr_report_addr = (static_cast<uint64_t>(sr.rb_rptr_addr_hi) << 32) |
                         sr.rb_rptr_addr_lo;
    q.wptr_poll_addr   = (static_cast<uint64_t>(sr.wptr_poll_hi) << 32) | sr.wptr_poll_lo;

    sim.register_queue(q);
}

} /* namespace */

void SimNavi44::register_queue(const SimQueueState &q) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    engines_.queues[q.doorbell_qword] = q;
}

void SimNavi44::unregister_queue(uint32_t doorbell_qword) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    engines_.queues.erase(doorbell_qword);
}

void SimNavi44::inject_hang(uint32_t doorbell_qword, bool hung) {
    std::lock_guard<std::recursive_mutex> lk(mtx_);
    auto it = engines_.queues.find(doorbell_qword);
    if (it != engines_.queues.end()) {
        it->second.hung = hung;
    } else {
        SimQueueState q{};
        q.doorbell_qword = doorbell_qword;
        q.hung           = hung;
        engines_.queues[doorbell_qword] = q;
    }
}

void SimNavi44::inject_gfx_hang(bool hung) {
    inject_hang(RDNA4_DOORBELL_GFX_RING0, hung);
}

void SimNavi44::engines_doorbell(uint32_t qword_index, uint64_t val) {
    auto it = engines_.queues.find(qword_index);
    if (it == engines_.queues.end()) {
        /* Fallback: check if queue was registered under DWORD offset (qword * 2) */
        it = engines_.queues.find(qword_index * 2u);
    }
    if (it == engines_.queues.end() || !it->second.active) {
        return;
    }

    auto &q = it->second;
    switch (q.kind) {
        case SimQueueKind::kMes:
        case SimQueueKind::kKiq:
            process_mes_ring(*this, q, val);
            break;

        case SimQueueKind::kGfx:
        case SimQueueKind::kCompute:
            process_pm4_ring(*this, q, val);
            break;

        case SimQueueKind::kSdma:
            process_sdma_ring(*this, q, val);
            break;

        default:
            break;
    }
}

bool SimNavi44::engines_sdma_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out) {
    if (seg != 0u) {
        return false;
    }

    uint32_t inst = 0u;
    uint32_t rel  = reg_off;
    if (reg_off >= 0x0600u && reg_off < 0x0800u) {
        inst = 1u;
        rel  = reg_off - 0x0600u;
    } else if (reg_off >= 0x0200u) {
        return false;
    }

    const auto &sr = engines_.sdma_regs[inst];
    switch (rel) {
        case regSDMA0_UCODE_REV:             *out = 0x00798E96u; return true; /* real sdma_7_0_0.bin */
        case regSDMA0_STATUS_REG:            *out = 0x00000001u; return true; /* idle */
        case regSDMA0_QUEUE0_RB_CNTL:        *out = sr.rb_cntl; return true;
        case regSDMA0_QUEUE0_RB_BASE:        *out = sr.rb_base; return true;
        case regSDMA0_QUEUE0_RB_BASE_HI:     *out = sr.rb_base_hi; return true;
        case regSDMA0_QUEUE0_RB_RPTR:        *out = sr.rb_rptr; return true;
        case regSDMA0_QUEUE0_RB_RPTR_HI:     *out = sr.rb_rptr_hi; return true;
        case regSDMA0_QUEUE0_RB_WPTR:        *out = sr.rb_wptr; return true;
        case regSDMA0_QUEUE0_RB_WPTR_HI:     *out = sr.rb_wptr_hi; return true;
        case regSDMA0_QUEUE0_RB_RPTR_ADDR_LO:*out = sr.rb_rptr_addr_lo; return true;
        case regSDMA0_QUEUE0_RB_RPTR_ADDR_HI:*out = sr.rb_rptr_addr_hi; return true;
        case regSDMA0_QUEUE0_DOORBELL:       *out = sr.doorbell; return true;
        case regSDMA0_QUEUE0_DOORBELL_OFFSET:*out = sr.doorbell_offset; return true;
        case regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_LO: *out = sr.wptr_poll_lo; return true;
        case regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_HI: *out = sr.wptr_poll_hi; return true;
        case regSDMA0_QUEUE0_IB_CNTL:        *out = sr.ib_cntl; return true;
        default:                             return false;
    }
}

bool SimNavi44::engines_sdma_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val) {
    if (seg != 0u) {
        return false;
    }

    uint32_t inst = 0u;
    uint32_t rel  = reg_off;
    if (reg_off >= 0x0600u && reg_off < 0x0800u) {
        inst = 1u;
        rel  = reg_off - 0x0600u;
    } else if (reg_off >= 0x0200u) {
        return false;
    }

    auto &sr = engines_.sdma_regs[inst];
    switch (rel) {
        case regSDMA0_QUEUE0_RB_CNTL:
            sr.rb_cntl = val;
            if ((val & SDMA0_QUEUE0_RB_CNTL__RB_ENABLE_MASK) != 0u && sr.rb_base != 0u) {
                activate_sdma_queue(*this, inst);
            }
            return true;
        case regSDMA0_QUEUE0_RB_BASE:        sr.rb_base = val; return true;
        case regSDMA0_QUEUE0_RB_BASE_HI:     sr.rb_base_hi = val; return true;
        case regSDMA0_QUEUE0_RB_RPTR:        sr.rb_rptr = val; return true;
        case regSDMA0_QUEUE0_RB_RPTR_HI:     sr.rb_rptr_hi = val; return true;
        case regSDMA0_QUEUE0_RB_WPTR:        sr.rb_wptr = val; return true;
        case regSDMA0_QUEUE0_RB_WPTR_HI:     sr.rb_wptr_hi = val; return true;
        case regSDMA0_QUEUE0_RB_RPTR_ADDR_LO:sr.rb_rptr_addr_lo = val; return true;
        case regSDMA0_QUEUE0_RB_RPTR_ADDR_HI:sr.rb_rptr_addr_hi = val; return true;
        case regSDMA0_QUEUE0_DOORBELL:
            sr.doorbell = val;
            if ((val & SDMA0_QUEUE0_DOORBELL__ENABLE_MASK) != 0u &&
                (sr.rb_cntl & SDMA0_QUEUE0_RB_CNTL__RB_ENABLE_MASK) != 0u &&
                sr.rb_base != 0u) {
                activate_sdma_queue(*this, inst);
            }
            return true;
        case regSDMA0_QUEUE0_DOORBELL_OFFSET:sr.doorbell_offset = val; return true;
        case regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_LO: sr.wptr_poll_lo = val; return true;
        case regSDMA0_QUEUE0_RB_WPTR_POLL_ADDR_HI: sr.wptr_poll_hi = val; return true;
        case regSDMA0_QUEUE0_IB_CNTL:        sr.ib_cntl = val; return true;
        default:                             return false;
    }
}

bool SimNavi44::engines_gc_mmio_read(uint32_t seg, uint32_t reg_off, uint32_t *out) {
    if (seg == 0u) {
        if (engines_sdma_mmio_read(0u, reg_off, out)) {
            return true;
        }
        switch (reg_off) {
            case regGRBM_STATUS:
            case regGRBM_STATUS2:
            case regGRBM_STATUS3:
            case regCP_STAT:
            case regCP_BUSY_STAT:
                *out = 0u; /* Engines idle */
                return true;
            case regGB_ADDR_CONFIG:
                *out = 0x00000243u; /* Navi 44 GFX1200: NUM_PKRS=2 (4 packers), NUM_PIPES=3 (8 pipes) */
                return true;
            case regCC_GC_SHADER_ARRAY_CONFIG:
            case regCC_RB_BACKEND_DISABLE:
                *out = 0u; /* All 32 CUs and 8 RBs active */
                return true;
            case regCP_RB0_RPTR: {
                auto it = engines_.queues.find(RDNA4_DOORBELL_GFX_RING0);
                *out = (it != engines_.queues.end())
                           ? static_cast<uint32_t>(it->second.rptr & 0xFFFFFFFFULL)
                           : 0u;
                return true;
            }
            case regCP_HQD_PQ_RPTR:
                *out = 0u;
                return true;
            case regCP_HQD_ACTIVE:
                *out = 1u;
                return true;
            case regCP_GFX_HQD_ACTIVE:
                *out = 1u;
                return true;
            default:
                return false;
        }
    }

    if (seg == 1u) {
        switch (reg_off) {
            case regRLC_RLCS_BOOTLOAD_STATUS:
                *out = 0x00000001u; /* RLC bootloaded */
                return true;
            case regRLC_SAFE_MODE:
                *out = 0u; /* Exited safe mode */
                return true;
            case regGC_USER_SHADER_ARRAY_CONFIG:
            case regGC_USER_RB_BACKEND_DISABLE:
                *out = 0u;
                return true;
            case regGRBM_GFX_INDEX:
                *out = engines_.grbm_gfx_index;
                return true;
            case regGRBM_GFX_CNTL:
                *out = engines_.grbm_gfx_cntl;
                return true;
            case regCP_MES_GP3_LO:
                *out = 0x00000014u; /* MES_API_VERSION = 0x14 */
                return true;
            default:
                return false;
        }
    }

    return false;
}

bool SimNavi44::engines_gc_mmio_write(uint32_t seg, uint32_t reg_off, uint32_t val) {
    if (seg == 0u) {
        if (engines_sdma_mmio_write(0u, reg_off, val)) {
            return true;
        }
        switch (reg_off) {
            case regGRBM_SOFT_RESET:
                if (val != 0u) {
                    /* Soft reset clears hung GFX/Compute queues */
                    for (auto &kv : engines_.queues) {
                        if (kv.second.kind == SimQueueKind::kGfx ||
                            kv.second.kind == SimQueueKind::kCompute) {
                            kv.second.hung = false;
                            kv.second.rptr = kv.second.wptr;
                        }
                    }
                }
                return true;

            case regCP_RB0_BASE:          engines_.cp_rb0_base = val; return true;
            case regCP_RB0_BASE_HI:       engines_.cp_rb0_base_hi = val; return true;
            case regCP_RB0_CNTL:
                engines_.cp_rb0_cntl = val;
                if (engines_.cp_rb0_base != 0u) {
                    activate_gfx_rb0(*this);
                }
                return true;
            case regCP_RB0_RPTR_ADDR:     engines_.cp_rb0_rptr_addr = val; return true;
            case regCP_RB0_RPTR_ADDR_HI:  engines_.cp_rb0_rptr_addr_hi = val; return true;
            case regCP_RB_DOORBELL_CONTROL:
                engines_.cp_rb0_doorbell_cntl = val;
                if ((val & CP_RB_DOORBELL_CONTROL__DOORBELL_EN_MASK) != 0u &&
                    engines_.cp_rb0_base != 0u) {
                    activate_gfx_rb0(*this);
                }
                return true;
            case regCP_RB_WPTR_POLL_ADDR_LO: engines_.cp_rb0_wptr_poll_lo = val; return true;
            case regCP_RB_WPTR_POLL_ADDR_HI: engines_.cp_rb0_wptr_poll_hi = val; return true;
            case regCP_RB_VMID:              engines_.cp_rb0_vmid = val; return true;

            case regCP_HQD_PQ_BASE:          engines_.cp_hqd_pq_base = val; return true;
            case regCP_HQD_PQ_BASE_HI:       engines_.cp_hqd_pq_base_hi = val; return true;
            case regCP_HQD_PQ_CONTROL:       engines_.cp_hqd_pq_control = val; return true;
            case regCP_HQD_PQ_DOORBELL_CONTROL: engines_.cp_hqd_pq_doorbell_cntl = val; return true;
            case regCP_HQD_PQ_RPTR_REPORT_ADDR: engines_.cp_hqd_pq_rptr_addr = val; return true;
            case regCP_HQD_PQ_RPTR_REPORT_ADDR_HI: engines_.cp_hqd_pq_rptr_addr_hi = val; return true;
            case regCP_HQD_PQ_WPTR_POLL_ADDR: engines_.cp_hqd_pq_wptr_poll_lo = val; return true;
            case regCP_HQD_PQ_WPTR_POLL_ADDR_HI: engines_.cp_hqd_pq_wptr_poll_hi = val; return true;
            case regCP_HQD_VMID:             engines_.cp_hqd_vmid = val; return true;
            case regCP_HQD_ACTIVE:
                if (val != 0u) {
                    activate_cp_hqd(*this);
                }
                return true;

            case regCP_GFX_HQD_BASE:         engines_.cp_gfx_hqd_base = val; return true;
            case regCP_GFX_HQD_BASE_HI:      engines_.cp_gfx_hqd_base_hi = val; return true;
            case regCP_GFX_HQD_CNTL:         engines_.cp_gfx_hqd_cntl = val; return true;
            case regCP_GFX_HQD_VMID:         engines_.cp_gfx_hqd_vmid = val; return true;
            case regCP_GFX_MQD_BASE_ADDR:    engines_.cp_gfx_mqd_base = val; return true;
            case regCP_GFX_MQD_BASE_ADDR_HI: engines_.cp_gfx_mqd_base_hi = val; return true;
            case regCP_GFX_HQD_ACTIVE:
                if (val != 0u && engines_.cp_gfx_hqd_base != 0u) {
                    engines_.cp_rb0_base    = engines_.cp_gfx_hqd_base;
                    engines_.cp_rb0_base_hi = engines_.cp_gfx_hqd_base_hi;
                    engines_.cp_rb0_cntl    = engines_.cp_gfx_hqd_cntl;
                    engines_.cp_rb0_vmid    = engines_.cp_gfx_hqd_vmid;
                    activate_gfx_rb0(*this);
                }
                return true;

            default:
                return false;
        }
    }

    if (seg == 1u) {
        switch (reg_off) {
            case regGRBM_GFX_INDEX: engines_.grbm_gfx_index = val; return true;
            case regGRBM_GFX_CNTL:  engines_.grbm_gfx_cntl  = val; return true;
            default:                return false;
        }
    }

    return false;
}

} /* namespace rdna4 */
