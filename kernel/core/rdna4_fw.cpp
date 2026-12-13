/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * Firmware staging, validation, and header parsing for Navi 44 / Navi 48
 * (GFX1200 / RDNA 4, PSP 14.0.2/14.0.3, SMU 14.0.2/14.0.3, SDMA 7.0.0,
 * DCN 4.0.1, VCN 5.0.0).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#ifdef RDNA4_HOST_SIM
#include <stdio.h>
#elif defined(KERNEL)
#include <libkern/libkern.h>
#include <sys/fcntl.h>
#include <sys/uio.h>
#include <sys/kauth.h>
#include <sys/vnode.h>
#endif

#include "rdna4_compat.h"
#include "rdna4_device.h"
#include "hw/amd_ucode_hdr.h"
#include "hw/ip_discovery.h"

#define RDNA4_FW_MAX_BLOB_SIZE (64ULL * 1024ULL * 1024ULL)

static const char *rdna4_fw_id_name(enum rdna4_fw_blob_id id)
{
    switch (id) {
    case RDNA4_FW_PSP_SOS:    return "psp_sos";
    case RDNA4_FW_PSP_TA:     return "psp_ta";
    case RDNA4_FW_SMU:        return "smu";
    case RDNA4_FW_GC_TOC:     return "gc_toc";
    case RDNA4_FW_GC_IMU:     return "gc_imu";
    case RDNA4_FW_GC_RLC:     return "gc_rlc";
    case RDNA4_FW_GC_PFP:     return "gc_pfp";
    case RDNA4_FW_GC_ME:      return "gc_me";
    case RDNA4_FW_GC_MEC:     return "gc_mec";
    case RDNA4_FW_GC_MES:     return "gc_mes";
    case RDNA4_FW_GC_MES1:    return "gc_mes1";
    case RDNA4_FW_GC_UNI_MES: return "gc_uni_mes";
    case RDNA4_FW_SDMA0:      return "sdma0";
    case RDNA4_FW_DCN_DMUB:   return "dcn_dmub";
    case RDNA4_FW_VCN0:       return "vcn0";
    default:                  return "unknown";
    }
}

static bool rdna4_fw_range_valid(uint32_t offset, uint32_t length, uint32_t total_size)
{
    uint64_t end = (uint64_t)offset + (uint64_t)length;
    return end <= (uint64_t)total_size;
}

static void rdna4_fw_release_blob(struct rdna4_device *adev, struct rdna4_fw_blob *blob)
{
    if (!blob)
        return;

    if (blob->gpu_buf.cpu_addr != NULL) {
        if (blob->gpu_buf.gpu_addr != 0 && adev != NULL && adev->gmc.initialized)
            rdna4_gmc12_gart_unmap(adev, &blob->gpu_buf);
        rdna4_dma_free_guarded(adev, &blob->gpu_buf);
    }

    if (blob->owned && blob->data != NULL)
        rdna4_free((void *)(uintptr_t)blob->data, blob->size);

    memset(blob, 0, sizeof(*blob));
}

static int rdna4_fw_parse_subheader(enum rdna4_fw_blob_id id,
                                    const uint8_t *data,
                                    uint32_t size,
                                    struct rdna4_fw_blob *blob)
{
    const struct common_firmware_header *common =
        (const struct common_firmware_header *)data;
    uint16_t maj = common->header_version_major;
    uint16_t min = common->header_version_minor;

    switch (id) {
    case RDNA4_FW_PSP_SOS:
        if (maj == 2u) {
            uint32_t bin_count = 0;
            uint32_t table_off = 0;
            const struct psp_fw_bin_desc *bins = NULL;

            if (min == 1u) {
                if (size < sizeof(struct psp_firmware_header_v2_1))
                    return RDNA4_ERR_INVAL;
                const struct psp_firmware_header_v2_1 *hdr21 =
                    (const struct psp_firmware_header_v2_1 *)data;
                bin_count = hdr21->psp_fw_bin_count;
                table_off = (uint32_t)offsetof(struct psp_firmware_header_v2_1, psp_fw_bin);
                bins = hdr21->psp_fw_bin;
            } else {
                if (size < sizeof(struct psp_firmware_header_v2_0))
                    return RDNA4_ERR_INVAL;
                const struct psp_firmware_header_v2_0 *hdr20 =
                    (const struct psp_firmware_header_v2_0 *)data;
                bin_count = hdr20->psp_fw_bin_count;
                table_off = (uint32_t)offsetof(struct psp_firmware_header_v2_0, psp_fw_bin);
                bins = hdr20->psp_fw_bin;
            }

            if (bin_count == 0u || bin_count > 32u)
                return RDNA4_ERR_INVAL;
            if (!rdna4_fw_range_valid(table_off,
                                      bin_count * (uint32_t)sizeof(struct psp_fw_bin_desc),
                                      size))
                return RDNA4_ERR_INVAL;

            for (uint32_t i = 0; i < bin_count; i++) {
                uint64_t comp_off = (uint64_t)common->ucode_array_offset_bytes +
                                    (uint64_t)bins[i].offset_bytes;
                if (comp_off + (uint64_t)bins[i].size_bytes > (uint64_t)size)
                    return RDNA4_ERR_INVAL;
                if (bins[i].fw_type == PSP_FW_TYPE_PSP_SOS && blob->ucode_version == 0u)
                    blob->ucode_version = bins[i].fw_version;
            }
        }
        break;

    case RDNA4_FW_PSP_TA:
        if (maj == 2u) {
            if (size < sizeof(struct ta_firmware_header_v2_0))
                return RDNA4_ERR_INVAL;
            const struct ta_firmware_header_v2_0 *ta_hdr =
                (const struct ta_firmware_header_v2_0 *)data;
            uint32_t ta_count = ta_hdr->ta_fw_bin_count;
            uint32_t table_off = (uint32_t)offsetof(struct ta_firmware_header_v2_0, ta_fw_bin);
            if (ta_count > 32u)
                return RDNA4_ERR_INVAL;
            if (!rdna4_fw_range_valid(table_off,
                                      ta_count * (uint32_t)sizeof(struct psp_fw_bin_desc),
                                      size))
                return RDNA4_ERR_INVAL;
            for (uint32_t i = 0; i < ta_count; i++) {
                uint64_t comp_off = (uint64_t)common->ucode_array_offset_bytes +
                                    (uint64_t)ta_hdr->ta_fw_bin[i].offset_bytes;
                if (comp_off + (uint64_t)ta_hdr->ta_fw_bin[i].size_bytes > (uint64_t)size)
                    return RDNA4_ERR_INVAL;
            }
        }
        break;

    case RDNA4_FW_SMU:
        if (maj == 2u && min == 1u) {
            if (size < sizeof(struct smc_firmware_header_v2_1))
                return RDNA4_ERR_INVAL;
            const struct smc_firmware_header_v2_1 *smc21 =
                (const struct smc_firmware_header_v2_1 *)data;
            if (smc21->pptable_count > 64u)
                return RDNA4_ERR_INVAL;
            if (smc21->pptable_count > 0u) {
                if (!rdna4_fw_range_valid(smc21->pptable_entry_offset,
                                          smc21->pptable_count *
                                              (uint32_t)sizeof(struct smc_soft_pptable_entry),
                                          size))
                    return RDNA4_ERR_INVAL;
                const struct smc_soft_pptable_entry *entries =
                    (const struct smc_soft_pptable_entry *)(data + smc21->pptable_entry_offset);
                for (uint32_t i = 0u; i < smc21->pptable_count; i++) {
                    if (entries[i].ppt_size_bytes > 0u &&
                        !rdna4_fw_range_valid(entries[i].ppt_offset_bytes,
                                              entries[i].ppt_size_bytes, size))
                        return RDNA4_ERR_INVAL;
                }
            }
        } else if (maj == 2u && min == 0u) {
            if (size < sizeof(struct smc_firmware_header_v2_0))
                return RDNA4_ERR_INVAL;
            const struct smc_firmware_header_v2_0 *smc20 =
                (const struct smc_firmware_header_v2_0 *)data;
            if (smc20->ppt_size_bytes > 0u &&
                !rdna4_fw_range_valid(smc20->ppt_offset_bytes, smc20->ppt_size_bytes, size))
                return RDNA4_ERR_INVAL;
        }
        break;

    case RDNA4_FW_GC_PFP:
    case RDNA4_FW_GC_ME:
    case RDNA4_FW_GC_MEC:
        if (maj == 2u) {
            if (size < sizeof(struct gfx_firmware_header_v2_0))
                return RDNA4_ERR_INVAL;
            const struct gfx_firmware_header_v2_0 *gfx20 =
                (const struct gfx_firmware_header_v2_0 *)data;
            if (gfx20->ucode_size_bytes == 0u ||
                !rdna4_fw_range_valid(gfx20->ucode_offset_bytes, gfx20->ucode_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (gfx20->data_size_bytes > 0u &&
                !rdna4_fw_range_valid(gfx20->data_offset_bytes, gfx20->data_size_bytes, size))
                return RDNA4_ERR_INVAL;
        }
        break;

    case RDNA4_FW_GC_MES:
    case RDNA4_FW_GC_MES1:
    case RDNA4_FW_GC_UNI_MES:
        if (maj == 1u) {
            if (size < sizeof(struct mes_firmware_header_v1_0))
                return RDNA4_ERR_INVAL;
            const struct mes_firmware_header_v1_0 *mes10 =
                (const struct mes_firmware_header_v1_0 *)data;
            if (mes10->mes_ucode_size_bytes == 0u ||
                !rdna4_fw_range_valid(mes10->mes_ucode_offset_bytes,
                                      mes10->mes_ucode_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (mes10->mes_ucode_data_size_bytes > 0u &&
                !rdna4_fw_range_valid(mes10->mes_ucode_data_offset_bytes,
                                      mes10->mes_ucode_data_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (mes10->mes_ucode_version != 0u) {
                blob->ucode_version = mes10->mes_ucode_version;
            } else if (rdna4_fw_range_valid(common->ucode_array_offset_bytes,
                                            25u * (uint32_t)sizeof(uint32_t), size)) {
                /* MES v12 embeds version in ucode dword[24] (AMDGPU_MES_VERSION_MASK = 0xfff) */
                uint32_t ver_word = 0u;
                memcpy(&ver_word, data + common->ucode_array_offset_bytes + (24u * 4u),
                       sizeof(ver_word));
                blob->ucode_version = ver_word & 0x00000FFFu;
            }
        }
        break;

    case RDNA4_FW_GC_RLC:
        if (maj == 2u) {
            if (size < sizeof(struct rlc_firmware_header_v2_0))
                return RDNA4_ERR_INVAL;
            const struct rlc_firmware_header_v2_0 *rlc20 =
                (const struct rlc_firmware_header_v2_0 *)data;
            if (rlc20->reg_list_format_size_bytes > 0u &&
                !rdna4_fw_range_valid(rlc20->reg_list_format_array_offset_bytes,
                                      rlc20->reg_list_format_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (rlc20->reg_list_size_bytes > 0u &&
                !rdna4_fw_range_valid(rlc20->reg_list_array_offset_bytes,
                                      rlc20->reg_list_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (rlc20->reg_list_format_separate_size_bytes > 0u &&
                !rdna4_fw_range_valid(rlc20->reg_list_format_separate_array_offset_bytes,
                                      rlc20->reg_list_format_separate_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (rlc20->reg_list_separate_size_bytes > 0u &&
                !rdna4_fw_range_valid(rlc20->reg_list_separate_array_offset_bytes,
                                      rlc20->reg_list_separate_size_bytes, size))
                return RDNA4_ERR_INVAL;
            if (min >= 1u) {
                if (size < sizeof(struct rlc_firmware_header_v2_1))
                    return RDNA4_ERR_INVAL;
                const struct rlc_firmware_header_v2_1 *rlc21 =
                    (const struct rlc_firmware_header_v2_1 *)data;
                if (rlc21->save_restore_list_cntl_size_bytes > 0u &&
                    !rdna4_fw_range_valid(rlc21->save_restore_list_cntl_offset_bytes,
                                          rlc21->save_restore_list_cntl_size_bytes, size))
                    return RDNA4_ERR_INVAL;
                if (rlc21->save_restore_list_gpm_size_bytes > 0u &&
                    !rdna4_fw_range_valid(rlc21->save_restore_list_gpm_offset_bytes,
                                          rlc21->save_restore_list_gpm_size_bytes, size))
                    return RDNA4_ERR_INVAL;
                if (rlc21->save_restore_list_srm_size_bytes > 0u &&
                    !rdna4_fw_range_valid(rlc21->save_restore_list_srm_offset_bytes,
                                          rlc21->save_restore_list_srm_size_bytes, size))
                    return RDNA4_ERR_INVAL;
            }
            if (min >= 2u) {
                if (size < sizeof(struct rlc_firmware_header_v2_2))
                    return RDNA4_ERR_INVAL;
                const struct rlc_firmware_header_v2_2 *rlc22 =
                    (const struct rlc_firmware_header_v2_2 *)data;
                if (rlc22->rlc_iram_ucode_size_bytes > 0u &&
                    !rdna4_fw_range_valid(rlc22->rlc_iram_ucode_offset_bytes,
                                          rlc22->rlc_iram_ucode_size_bytes, size))
                    return RDNA4_ERR_INVAL;
                if (rlc22->rlc_dram_ucode_size_bytes > 0u &&
                    !rdna4_fw_range_valid(rlc22->rlc_dram_ucode_offset_bytes,
                                          rlc22->rlc_dram_ucode_size_bytes, size))
                    return RDNA4_ERR_INVAL;
            }
        }
        break;

    case RDNA4_FW_GC_IMU:
        if (maj == 1u) {
            if (size < sizeof(struct imu_firmware_header_v1_0))
                return RDNA4_ERR_INVAL;
            const struct imu_firmware_header_v1_0 *imu10 =
                (const struct imu_firmware_header_v1_0 *)data;
            uint64_t total_imu = (uint64_t)common->ucode_array_offset_bytes +
                                 (uint64_t)imu10->imu_iram_ucode_size_bytes +
                                 (uint64_t)imu10->imu_dram_ucode_size_bytes;
            if (total_imu > (uint64_t)size)
                return RDNA4_ERR_INVAL;
            uint64_t iram_end = (uint64_t)common->ucode_array_offset_bytes +
                                (uint64_t)imu10->imu_iram_ucode_offset_bytes +
                                (uint64_t)imu10->imu_iram_ucode_size_bytes;
            uint64_t dram_end = (uint64_t)common->ucode_array_offset_bytes +
                                (uint64_t)imu10->imu_dram_ucode_offset_bytes +
                                (uint64_t)imu10->imu_dram_ucode_size_bytes;
            if (iram_end > (uint64_t)size || dram_end > (uint64_t)size)
                return RDNA4_ERR_INVAL;
        }
        break;

    case RDNA4_FW_SDMA0:
        if (maj == 3u) {
            if (size < sizeof(struct sdma_firmware_header_v3_0))
                return RDNA4_ERR_INVAL;
            const struct sdma_firmware_header_v3_0 *sdma30 =
                (const struct sdma_firmware_header_v3_0 *)data;
            if (sdma30->ucode_size_bytes == 0u ||
                !rdna4_fw_range_valid(sdma30->ucode_offset_bytes, sdma30->ucode_size_bytes, size))
                return RDNA4_ERR_INVAL;
        }
        break;

    case RDNA4_FW_DCN_DMUB:
        if (maj == 1u) {
            if (size < sizeof(struct dmcub_firmware_header_v1_0))
                return RDNA4_ERR_INVAL;
            const struct dmcub_firmware_header_v1_0 *dmcub10 =
                (const struct dmcub_firmware_header_v1_0 *)data;
            if (dmcub10->inst_const_bytes > 0u &&
                !rdna4_fw_range_valid(common->ucode_array_offset_bytes,
                                      dmcub10->inst_const_bytes, size))
                return RDNA4_ERR_INVAL;
        }
        break;

    case RDNA4_FW_GC_TOC:
    case RDNA4_FW_VCN0:
    default:
        break;
    }

    return RDNA4_OK;
}

static void rdna4_fw_update_hw_info_version(struct rdna4_device *adev,
                                            enum rdna4_fw_blob_id id,
                                            uint32_t ucode_version)
{
    switch (id) {
    case RDNA4_FW_GC_PFP:
        adev->hw_info.pfp_fw_version = ucode_version;
        break;
    case RDNA4_FW_GC_ME:
        adev->hw_info.me_fw_version = ucode_version;
        break;
    case RDNA4_FW_GC_MEC:
        adev->hw_info.mec_fw_version = ucode_version;
        break;
    case RDNA4_FW_GC_MES:
        adev->hw_info.mes_fw_version = ucode_version;
        break;
    case RDNA4_FW_GC_UNI_MES:
        if (adev->hw_info.mes_fw_version == 0u)
            adev->hw_info.mes_fw_version = ucode_version;
        break;
    case RDNA4_FW_SDMA0:
        adev->hw_info.sdma_fw_version = ucode_version;
        break;
    case RDNA4_FW_SMU:
        adev->hw_info.smu_fw_version = ucode_version;
        break;
    case RDNA4_FW_DCN_DMUB:
        adev->hw_info.dmub_fw_version = ucode_version;
        break;
    default:
        break;
    }
}

extern "C" int rdna4_fw_stage_blob(struct rdna4_device *adev, enum rdna4_fw_blob_id id,
                                   const uint8_t *data, uint32_t size, bool copy)
{
    if (!adev || !data || (uint32_t)id >= (uint32_t)RDNA4_FW_COUNT)
        return RDNA4_ERR_INVAL;

    if (size < sizeof(struct common_firmware_header) || (uint64_t)size > RDNA4_FW_MAX_BLOB_SIZE) {
        RDNA4_ERR("fw[%s]: invalid blob size (%u bytes)\n", rdna4_fw_id_name(id), size);
        return RDNA4_ERR_INVAL;
    }

    const struct common_firmware_header *hdr = (const struct common_firmware_header *)data;

    if (hdr->size_bytes == 0u || hdr->size_bytes > size) {
        RDNA4_ERR("fw[%s]: invalid size_bytes=%u (blob=%u)\n",
                  rdna4_fw_id_name(id), hdr->size_bytes, size);
        return RDNA4_ERR_INVAL;
    }

    if (hdr->header_size_bytes < sizeof(struct common_firmware_header) ||
        hdr->header_size_bytes > hdr->size_bytes) {
        RDNA4_ERR("fw[%s]: invalid header_size_bytes=%u\n",
                  rdna4_fw_id_name(id), hdr->header_size_bytes);
        return RDNA4_ERR_INVAL;
    }

    if (hdr->ucode_array_offset_bytes < hdr->header_size_bytes ||
        hdr->ucode_array_offset_bytes > size) {
        RDNA4_ERR("fw[%s]: invalid ucode_array_offset_bytes=%u\n",
                  rdna4_fw_id_name(id), hdr->ucode_array_offset_bytes);
        return RDNA4_ERR_INVAL;
    }

    if (hdr->ucode_size_bytes == 0u ||
        !rdna4_fw_range_valid(hdr->ucode_array_offset_bytes, hdr->ucode_size_bytes, size)) {
        RDNA4_ERR("fw[%s]: invalid ucode range off=%u len=%u total=%u\n",
                  rdna4_fw_id_name(id), hdr->ucode_array_offset_bytes,
                  hdr->ucode_size_bytes, size);
        return RDNA4_ERR_INVAL;
    }

    struct rdna4_fw_blob parsed;
    memset(&parsed, 0, sizeof(parsed));
    parsed.size          = size;
    parsed.ucode_version = hdr->ucode_version;
    parsed.ucode_offset  = hdr->ucode_array_offset_bytes;
    parsed.ucode_size    = hdr->ucode_size_bytes;
    parsed.hdr_ver_major = hdr->header_version_major;
    parsed.hdr_ver_minor = hdr->header_version_minor;
    parsed.ip_ver_major  = hdr->ip_version_major;
    parsed.ip_ver_minor  = hdr->ip_version_minor;

    int rc = rdna4_fw_parse_subheader(id, data, size, &parsed);
    if (rc != RDNA4_OK) {
        RDNA4_ERR("fw[%s]: subheader validation failed (hdr %u.%u, rc=%d)\n",
                  rdna4_fw_id_name(id), parsed.hdr_ver_major, parsed.hdr_ver_minor, rc);
        return rc;
    }

    const uint8_t *stored_data = data;
    bool owned = false;
    if (copy) {
        uint8_t *buf = (uint8_t *)rdna4_alloc(size);
        if (!buf)
            return RDNA4_ERR_NOMEM;
        memcpy(buf, data, size);
        stored_data = buf;
        owned = true;
    }

    struct rdna4_fw_blob old_blob;
    memset(&old_blob, 0, sizeof(old_blob));
    if (adev->global_lock)
        rdna4_mutex_lock(adev->global_lock);
    struct rdna4_fw_blob *slot = &adev->fw[id];
    old_blob    = *slot;
    *slot       = parsed;
    slot->data  = stored_data;
    slot->owned = owned;
    slot->valid = true;
    rdna4_fw_update_hw_info_version(adev, id, slot->ucode_version);
    if (adev->global_lock)
        rdna4_mutex_unlock(adev->global_lock);

    rdna4_fw_release_blob(adev, &old_blob);

    RDNA4_INFO("fw[%s]: staged %u bytes (hdr %u.%u, ip %u.%u, ver 0x%08x, ucode %u@0x%x)\n",
               rdna4_fw_id_name(id), parsed.size,
               parsed.hdr_ver_major, parsed.hdr_ver_minor,
               parsed.ip_ver_major, parsed.ip_ver_minor,
               parsed.ucode_version, parsed.ucode_size, parsed.ucode_offset);

    return RDNA4_OK;
}

extern "C" void rdna4_fw_fini(struct rdna4_device *adev)
{
    if (!adev)
        return;

    for (uint32_t i = 0; i < (uint32_t)RDNA4_FW_COUNT; i++) {
        struct rdna4_fw_blob old_blob;
        if (adev->global_lock)
            rdna4_mutex_lock(adev->global_lock);
        old_blob = adev->fw[i];
        memset(&adev->fw[i], 0, sizeof(adev->fw[i]));
        if (adev->global_lock)
            rdna4_mutex_unlock(adev->global_lock);
        rdna4_fw_release_blob(adev, &old_blob);
    }
}

#ifdef RDNA4_HOST_SIM

static int rdna4_fw_read_file_and_stage(struct rdna4_device *adev,
                                        enum rdna4_fw_blob_id id,
                                        const char *dir_path,
                                        const char *filename)
{
    char full_path[512];
    int n = snprintf(full_path, sizeof(full_path), "%s/%s", dir_path, filename);
    if (n <= 0 || (size_t)n >= sizeof(full_path))
        return RDNA4_ERR_INVAL;

    FILE *fp = fopen(full_path, "rb");
    if (!fp) {
        RDNA4_ERR("fw[%s]: failed to open %s\n", rdna4_fw_id_name(id), full_path);
        return RDNA4_ERR_NOENT;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return RDNA4_ERR_IO;
    }

    long fsize = ftell(fp);
    if (fsize <= 0 || (uint64_t)fsize > RDNA4_FW_MAX_BLOB_SIZE) {
        fclose(fp);
        return RDNA4_ERR_INVAL;
    }

    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return RDNA4_ERR_IO;
    }

    uint32_t size_u32 = (uint32_t)fsize;
    uint8_t *buf = (uint8_t *)rdna4_alloc(size_u32);
    if (!buf) {
        fclose(fp);
        return RDNA4_ERR_NOMEM;
    }

    size_t nread = fread(buf, 1, size_u32, fp);
    fclose(fp);
    if (nread != size_u32) {
        rdna4_free(buf, size_u32);
        return RDNA4_ERR_IO;
    }

    /* Stage with copy=true then free our temporary read buffer cleanly. */
    int rc = rdna4_fw_stage_blob(adev, id, buf, size_u32, true);
    rdna4_free(buf, size_u32);
    return rc;
}

#elif defined(KERNEL)

static int rdna4_fw_read_file_and_stage(struct rdna4_device *adev,
                                        enum rdna4_fw_blob_id id,
                                        const char *dir_path,
                                        const char *filename)
{
    char full_path[512];
    int n = snprintf(full_path, sizeof(full_path), "%s/%s", dir_path, filename);
    if (n <= 0 || (size_t)n >= sizeof(full_path))
        return RDNA4_ERR_INVAL;

    vfs_context_t ctx = vfs_context_create(NULL);
    if (!ctx) {
        RDNA4_ERR("fw[%s]: vfs_context_create failed for %s\n",
                  rdna4_fw_id_name(id), full_path);
        return RDNA4_ERR_NOMEM;
    }

    vnode_t vp = NULL;
    errno_t err = vnode_open(full_path, FREAD, 0, 0, &vp, ctx);
    if (err != 0 || vp == NULL) {
        RDNA4_ERR("fw[%s]: vnode_open(%s) failed (errno=%d)\n",
                  rdna4_fw_id_name(id), full_path, err);
        vfs_context_rele(ctx);
        return RDNA4_ERR_NOENT;
    }

    /*
     * Query file size via the public com.apple.kpi.bsd vnode_getattr() KPI
     * (vnode_size() is an XNU-private symbol not declared in public SDK headers).
     * Allocate struct vnode_attr on the heap with tail padding to keep XNU
     * kernel stack usage minimal and guard against newer macOS struct extensions.
     */
    const size_t va_alloc_size = sizeof(struct vnode_attr) + 256u;
    struct vnode_attr *va = (struct vnode_attr *)rdna4_zalloc(va_alloc_size);
    if (!va) {
        (void)vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return RDNA4_ERR_NOMEM;
    }

    VATTR_INIT(va);
    VATTR_WANTED(va, va_data_size);
    VATTR_WANTED(va, va_type);
    int attr_err = vnode_getattr(vp, va, ctx);
    if (attr_err != 0 || !VATTR_IS_SUPPORTED(va, va_data_size)) {
        RDNA4_ERR("fw[%s]: vnode_getattr(%s) failed (errno=%d)\n",
                  rdna4_fw_id_name(id), full_path, attr_err);
        rdna4_free(va, va_alloc_size);
        (void)vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return RDNA4_ERR_IO;
    }

    if (VATTR_IS_SUPPORTED(va, va_type) && va->va_type != VREG) {
        RDNA4_ERR("fw[%s]: %s is not a regular file (vtype=%d)\n",
                  rdna4_fw_id_name(id), full_path, (int)va->va_type);
        rdna4_free(va, va_alloc_size);
        (void)vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return RDNA4_ERR_INVAL;
    }

    uint64_t raw_size = va->va_data_size;
    rdna4_free(va, va_alloc_size);
    va = NULL;

    if (raw_size == 0u || raw_size > RDNA4_FW_MAX_BLOB_SIZE) {
        RDNA4_ERR("fw[%s]: invalid file size %llu for %s\n",
                  rdna4_fw_id_name(id), (unsigned long long)raw_size, full_path);
        (void)vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return RDNA4_ERR_INVAL;
    }

    off_t fsize = (off_t)raw_size;
    uint32_t size_u32 = (uint32_t)raw_size;
    uint8_t *buf = (uint8_t *)rdna4_alloc(size_u32);
    if (!buf) {
        (void)vnode_close(vp, FREAD, ctx);
        vfs_context_rele(ctx);
        return RDNA4_ERR_NOMEM;
    }

    kauth_cred_t cred = vfs_context_ucred(ctx);
    proc_t proc = vfs_context_proc(ctx);

    off_t off = 0;
    int read_err = 0;
    while (off < fsize) {
        int chunk = (int)(fsize - off);
        int resid = 0;
        read_err = vn_rdwr(UIO_READ,
                           vp,
                           (caddr_t)(buf + (size_t)off),
                           chunk,
                           off,
                           UIO_SYSSPACE,
                           0,
                           cred,
                           &resid,
                           proc);
        if (read_err != 0) {
            RDNA4_ERR("fw[%s]: vn_rdwr(%s) failed at off=%lld (errno=%d)\n",
                      rdna4_fw_id_name(id), full_path, (long long)off, read_err);
            break;
        }
        if (resid < 0 || resid >= chunk) {
            RDNA4_ERR("fw[%s]: vn_rdwr(%s) short/invalid read resid=%d (chunk=%d, off=%lld)\n",
                      rdna4_fw_id_name(id), full_path, resid, chunk, (long long)off);
            read_err = -1;
            break;
        }
        off += (off_t)(chunk - resid);
    }

    (void)vnode_close(vp, FREAD, ctx);
    vfs_context_rele(ctx);

    if (read_err != 0 || off != fsize) {
        rdna4_free(buf, size_u32);
        return RDNA4_ERR_IO;
    }

    /* Stage with copy=true then free our temporary read buffer cleanly. */
    int rc = rdna4_fw_stage_blob(adev, id, buf, size_u32, true);
    rdna4_free(buf, size_u32);
    return rc;
}

#else

static int rdna4_fw_read_file_and_stage(struct rdna4_device *adev,
                                        enum rdna4_fw_blob_id id,
                                        const char *dir_path,
                                        const char *filename)
{
    (void)adev;
    (void)id;
    (void)dir_path;
    (void)filename;
    return RDNA4_ERR_NOSYS;
}

#endif /* RDNA4_HOST_SIM / KERNEL */

extern "C" int rdna4_fw_load_from_dir(struct rdna4_device *adev, const char *dir_path)
{
    if (!adev || !dir_path || dir_path[0] == '\0')
        return RDNA4_ERR_INVAL;

    uint32_t mp0_ver = adev->ip_versions[RDNA4_MP0_HWIP][0];
    uint32_t mp1_ver = adev->ip_versions[RDNA4_MP1_HWIP][0];
    bool use_psp_14_0_3 = (mp0_ver == RDNA4_NAVI48_PSP_VER);
    bool use_smu_14_0_3 = (mp1_ver == RDNA4_NAVI48_SMU_VER) ||
                          (mp1_ver == 0u && use_psp_14_0_3);

    struct fw_file_entry {
        enum rdna4_fw_blob_id id;
        const char           *filename;
        bool                  optional;
    };

    const struct fw_file_entry table[RDNA4_FW_COUNT] = {
        { RDNA4_FW_PSP_SOS,    use_psp_14_0_3 ? "psp_14_0_3_sos.bin" : "psp_14_0_2_sos.bin", false },
        { RDNA4_FW_PSP_TA,     use_psp_14_0_3 ? "psp_14_0_3_ta.bin"  : "psp_14_0_2_ta.bin",  false },
        { RDNA4_FW_SMU,        use_smu_14_0_3 ? "smu_14_0_3.bin"     : "smu_14_0_2.bin",     false },
        { RDNA4_FW_GC_TOC,     "gc_12_0_0_toc.bin",     false },
        { RDNA4_FW_GC_IMU,     "gc_12_0_0_imu.bin",     false },
        { RDNA4_FW_GC_RLC,     "gc_12_0_0_rlc.bin",     false },
        { RDNA4_FW_GC_PFP,     "gc_12_0_0_pfp.bin",     false },
        { RDNA4_FW_GC_ME,      "gc_12_0_0_me.bin",      false },
        { RDNA4_FW_GC_MEC,     "gc_12_0_0_mec.bin",     false },
        { RDNA4_FW_GC_MES,     "gc_12_0_0_mes.bin",     false },
        { RDNA4_FW_GC_MES1,    "gc_12_0_0_mes1.bin",    false },
        { RDNA4_FW_GC_UNI_MES, "gc_12_0_0_uni_mes.bin", false },
        { RDNA4_FW_SDMA0,      "sdma_7_0_0.bin",        false },
        /*
         * Post-autoload multimedia/display blobs: rdna4_psp14_boot_all_fw already treats a load
         * failure for these as non-fatal and skips any blob that was never staged, so a missing
         * file must not abort the whole cold-boot firmware load (3D bring-up does not need them).
         */
        { RDNA4_FW_DCN_DMUB,   "dcn_4_0_1_dmcub.bin",   true },
        { RDNA4_FW_VCN0,       "vcn_5_0_0.bin",         true },
    };

    for (uint32_t i = 0; i < (uint32_t)RDNA4_ARRAY_SIZE(table); i++) {
        int rc = rdna4_fw_read_file_and_stage(adev, table[i].id, dir_path, table[i].filename);
        if (rc != RDNA4_OK) {
            if (table[i].optional) {
                RDNA4_WARN("fw: optional blob %s unavailable from %s (rc=%d); continuing without it\n",
                           table[i].filename, dir_path, rc);
                continue;
            }
            RDNA4_ERR("fw: failed to load %s from %s (rc=%d)\n",
                      table[i].filename, dir_path, rc);
            rdna4_fw_fini(adev);
            return rc;
        }
    }

    RDNA4_INFO("fw: loaded all %u Navi 44/48 firmware blobs from %s (PSP %s, SMU %s)\n",
               (uint32_t)RDNA4_FW_COUNT, dir_path,
               use_psp_14_0_3 ? "14.0.3" : "14.0.2",
               use_smu_14_0_3 ? "14.0.3" : "14.0.2");
    return RDNA4_OK;
}
