# Navi 44 (AMD Radeon RX 9060 XT 16GB / GFX1200 / RDNA 4) Hardware Specification

> **Verification Basis**: Every IP version, register offset, `BASE_IDX`, bitfield mask, doorbell index, packet opcode, and firmware version in this document was verified directly against upstream Linux `torvalds/linux` (`drivers/gpu/drm/amd/*`) and official unmodified `linux-firmware` binaries fetched via [`tools/fetch_navi44_firmware.py`](../tools/fetch_navi44_firmware.py).

---

## 1. Target Silicon & PCI Identification

| Variant | Marketing Name | Architecture | PCI ID | Primary IP Pairing |
| :--- | :--- | :--- | :--- | :--- |
| **Navi 44 XT** (Primary Target) | AMD Radeon RX 9060 XT 16GB | RDNA 4 / GFX1200 / SOC24 | `1002:7590` | `GC 12.0.0`, `SDMA 7.0.0`, `MP0 14.0.2`, `MP1 14.0.2` |
| **Navi 44 XL** | AMD Radeon RX 9060 | RDNA 4 / GFX1200 / SOC24 | `1002:7591` | `GC 12.0.0`, `SDMA 7.0.0`, `MP0 14.0.2`, `MP1 14.0.2` |
| **Navi 48 XT** (Companion) | AMD Radeon RX 9070 XT | RDNA 4 / GFX1201 / SOC24 | `1002:7550` | `GC 12.0.1`, `SDMA 7.0.1`, `MP0 14.0.3`, `MP1 14.0.3` |
| **Navi 48 XL** (Companion) | AMD Radeon RX 9070 | RDNA 4 / GFX1201 / SOC24 | `1002:7551` | `GC 12.0.1`, `SDMA 7.0.1`, `MP0 14.0.3`, `MP1 14.0.3` |

Linux `amdgpu` matches all RDNA 4 PCI IDs via `CHIP_IP_DISCOVERY` and discovers exact per-IP versions and register segment base addresses dynamically from the VRAM IP Discovery binary.

### PCI BAR Layout (Standard Discrete SOC24)
- **BAR0**: VRAM Aperture (256 MiB default or full 16 GiB with Resizable BAR enabled).
- **BAR2**: Doorbell Aperture (64-bit QWORD doorbell slots, typically 2–8 MiB).
- **BAR5**: MMIO Register Aperture (1 MiB / `rmmio`).

---

## 2. Verified IP Versions (Navi 44 vs. Navi 48)

| Subsystem | HW_ID (`discovery.h`) | Driver `HWIP` | Navi 44 (RX 9060 XT) | Navi 48 (RX 9070 XT) | Header |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Graphics / Compute** | `11` (`GC_HWID`) | `GC_HWIP` | **`12.0.0`** | `12.0.1` | `gc_12_0_0_regs.h` |
| **SDMA** | `42` (`SDMA0_HWID`) | `SDMA0_HWIP` | **`7.0.0`** | `7.0.1` | `sdma_7_0_0_regs.h` |
| **PSP / MP0 (MPASP)** | `255` (`MP0_HWID`) | `MP0_HWIP` | **`14.0.2`** | `14.0.3` | `psp_14_0_2_regs.h` |
| **SMU / MP1** | `1` (`MP1_HWID`) | `MP1_HWIP` | **`14.0.2`** | `14.0.3` | `smu_14_0_2_regs.h` |
| **Display Engine (DCN)** | `271` (`DMU_HWID`) | `DCE_HWIP` | **`4.0.1`** *(discovery `4.1.0`)* | **`4.0.1`** | `dcn_4_0_1_regs.h` |
| **MMHUB** | `34` (`MMHUB_HWID`) | `MMHUB_HWIP` | **`4.1.0`** | **`4.1.0`** | `gmc_12_0_regs.h` |
| **OSSSYS / IH** | `40` (`OSSSYS_HWID`) | `OSSSYS_HWIP` | **`7.0.0`** | **`7.0.0`** | `ih_7_0_0_regs.h` |
| **NBIF / NBIO** | `108` (`NBIF_HWID`) | `NBIO_HWIP` | **`6.3.1`** | **`6.3.1`** | `nbif_6_3_1_regs.h` |
| **HDP** | `41` (`HDP_HWID`) | `HDP_HWIP` | **`7.0.0`** | **`7.0.0`** | `nbif_6_3_1_regs.h` |
| **SMUIO** | `4` (`SMUIO_HWID`) | `SMUIO_HWIP` | **`14.0.2`** | **`14.0.2`** | `ip_discovery.h` |
| **VCN** | `12` (`UVD_HWID`) | `UVD_HWIP` | **`5.0.0`** | **`5.0.0`** | `amd_ucode_hdr.h` |

> **Important DCN 4.0.1 Discovery Quirk** (`amdgpu_discovery.c:3033`): Hardware IP Discovery on Navi 44/48 may report `DCE_HWIP` as `IP_VERSION(4, 1, 0)`; the driver MUST remap `4.1.0 -> 4.0.1` (while register definitions live in `dcn_4_1_0_{offset,sh_mask}.h`, exposed cleanly in `kernel/include/hw/dcn_4_0_1_regs.h`).

---

## 3. IP Discovery & Register Addressing Model

1. **Early Bootstrap Registers** (fixed dword offsets before IP Discovery runs):
   - `MM_INDEX = 0x0000`, `MM_DATA = 0x0001`, `MM_INDEX_HI = 0x0006` (bit 31 of `MM_INDEX` selects VRAM indirect access).
   - `RCC_CONFIG_MEMSIZE = 0x0DE3` (VRAM size in MiB; 16384 for RX 9060 XT 16GB).
   - `MP0_SMN_C2PMSG_33 = 0x16061` (wait until non-zero / IFWI ready before reading TMR).
2. **TMR Binary Location**:
   - Located at `VRAM_SIZE - 64 KiB` (`RDNA4_DISCOVERY_TMR_OFFSET = 64 << 10`), size `10 KiB` (`RDNA4_DISCOVERY_TMR_SIZE = 10 << 10`).
   - Starts with `struct rdna4_binary_header` (`binary_signature = 0x28211407`), followed by `table_list[7]` pointing to `IP_DISCOVERY` (`0x53445049`), `GC` (`0x4347`), `HARVEST_INFO` (`0x56524148`), `VCN_INFO`, `MALL_INFO`, `NPS_INFO`, and `MEM_RESERVED_INFO`.
3. **MMIO Address Calculation**:
   - Every register in `kernel/include/hw/*_regs.h` provides `reg<NAME>` (dword offset) and `reg<NAME>_BASE_IDX` (segment index).
   - Actual BAR5 dword offset: `reg_base[hwip][inst][reg<NAME>_BASE_IDX] + reg<NAME>`, where `reg_base` comes directly from the IP Discovery v4 entry's `base_address[]` array.
   - Byte offset in BAR5: `dword_offset * 4`.
4. **Key Register Anchors**:
   - **GC 12.0.0**: `regGRBM_STATUS = 0x0DA4` (`BASE_IDX=0`), `regDB_MEM_CONFIG = 0x140E`, `regCB_HW_CONTROL_1 = 0x1425`, `regGL2C_CTRL5`.
   - **SDMA 7.0.0**: Lives inside `GC 12.0.0` register space (`regSDMA0_QUEUE0_RB_CNTL = 0x0080`, `BASE_IDX=0`).
   - **PSP 14.0.2 (MPASP)**: `regMPASP_SMN_C2PMSG_81 = 0x0091` (`BASE_IDX=0`, Sign-of-Life register), C2PMSG 64/67/69/70/71/73 for KM ring setup.
   - **SMU 14.0.2 (MP1)**: `regMP1_SMN_C2PMSG_66 = 0x0082` (MSG), `regMP1_SMN_C2PMSG_82 = 0x0092` (ARG0), `regMP1_SMN_C2PMSG_90 = 0x009A` (RESP), all `BASE_IDX=1`.
   - **IH 7.0.0 (OSSSYS)**: `regIH_RB_CNTL = 0x0080` (`BASE_IDX=0`), 32-byte IV entries.
   - **NBIF 6.3.1**: `regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN = 0x00C0` (`BASE_IDX=2`), `regBIF_BX_PF0_GPU_HDP_FLUSH_REQ = 0x0106`, `regBIF_BX_PF0_GPU_HDP_FLUSH_DONE = 0x0107` (`BASE_IDX=2`).
   - **DCN 4.0.1**: `regOTG0_OTG_CONTROL = 0x1B43` (`BASE_IDX=2`), `regHUBPREQ0_DCSURF_PRIMARY_SURFACE_ADDRESS = 0x060A` (`BASE_IDX=2`).

---

## 4. Doorbell Layout (SOC24 / BAR2 64-bit QWORD Slots)

Verified from `amdgpu/soc24.c` (`soc24_init_doorbell_index`) and `amdgpu/amdgpu_doorbell.h`:

| Engine / Queue | QWORD Index (Hex) | Byte Offset in BAR2 | Notes |
| :--- | :---: | :---: | :--- |
| KIQ / HIQ / DIQ | `0x000` – `0x002` | `0x0000` – `0x0010` | Kernel / Hardware / Debug interface |
| MEC Compute Rings 0–7 | `0x003` – `0x00A` | `0x0018` – `0x0050` | Kernel/MES compute rings |
| MES Ring 0 / Ring 1 | `0x00B` – `0x00C` | `0x0058` – `0x0060` | MES v12 scheduler + KIQ pipes |
| Compute Userqueues | `0x00D` – `0x08A` | `0x0068` – `0x0450` | MES-scheduled compute userqueues |
| GFX Ring 0 / Ring 1 | `0x08B` – `0x08C` | `0x0458` – `0x0460` | Primary graphics rings |
| GFX Userqueues | `0x08D` – `0x0FF` | `0x0468` – `0x07F8` | MES-scheduled GFX userqueues |
| SDMA Engine 0 | `0x100` | `0x0800` | `sdma_doorbell_range = 20` (configured in `GDC_S2A0_S2A_DOORBELL_ENTRY_2_CTRL`, AWID `0xE`, AWADDR `[31:28] = 0x3`) |
| SDMA Engine 1 | `0x10A` | `0x0850` | Second SDMA engine |
| IH 7.0.0 | `0x178` | `0x0BC0` | `GDC_S2A0_S2A_DOORBELL_ENTRY_1_CTRL`, range size `8`, AWID `0x0` |
| VCN 5.0.0 Rings | `0x188` – `0x18B` | `0x0C40` – `0x0C58` | 32-bit packed pairs |

Doorbell aperture is enabled via `RCC_DEV0_EPF0_RCC_DOORBELL_APER_EN.BIF_DOORBELL_APER_EN = 1`.

---

## 5. Verified Firmware Manifest (`firmware/navi44/MANIFEST.json`)

All 18 official unmodified binaries + `LICENSE.amdgpu` were downloaded from `git.kernel.org/pub/scm/linux/kernel/git/firmware/linux-firmware.git` and verified against `struct common_firmware_header` (32 bytes):

| Filename | Size (Bytes) | Header Ver | IP Ver | `ucode_version` | SHA-256 (prefix) |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `gc_12_0_0_pfp.bin` | 159,616 | 2.0 | 12.0 | `0x00000c94` | `cb6eb3ce40c79b0a...` |
| `gc_12_0_0_me.bin` | 267,568 | 2.0 | 12.0 | `0x00000c26` | `c288e326b9a5cccc...` |
| `gc_12_0_0_mec.bin` | 259,584 | 2.0 | 12.0 | `0x00000da2` | `9b0788eb46efa7d5...` |
| `gc_12_0_0_rlc.bin` | 150,704 | 2.2 | 12.0 | `0x00bde160` | `6436b582734a4134...` |
| `gc_12_0_0_imu.bin` | 132,352 | 1.0 | 12.0 | `0x0c2c2500` | `aa15e5b3156bffc4...` |
| `gc_12_0_0_toc.bin` | 2,048 | 1.0 | 12.0 | `0x0000000b` | `edad661e1c7bd350...` |
| `gc_12_0_0_mes.bin` | 636,048 | 1.0 | 12.0 | `0x00000000` *(runtime)* | `f8d4abff1de7c7c4...` |
| `gc_12_0_0_mes1.bin` | 609,840 | 1.0 | 12.0 | `0x00000000` *(runtime)* | `0db493cc00ca19b9...` |
| `gc_12_0_0_uni_mes.bin` | 299,408 | 1.0 | 12.0 | `0x00000000` *(runtime)* | `309d60ad4a0210f8...` |
| `sdma_7_0_0.bin` | 47,872 | 3.0 | 7.0 | `0x00798e96` | `beaafb53993a106e...` |
| `psp_14_0_2_sos.bin` | 421,216 | 2.0 | 14.0 | `0x003b0f0d` | `7b538448b57d4f9d...` |
| `psp_14_0_2_ta.bin` | 278,764 | 2.0 | 14.0 | `0x00000000` *(container)* | `21b8898e56524240...` |
| `psp_14_0_3_sos.bin` | 435,632 | 2.0 | 14.0 | `0x003a1214` | `28469a0857c813c5...` |
| `psp_14_0_3_ta.bin` | 291,372 | 2.0 | 14.0 | `0x00000000` *(container)* | `fff8b0b56f21bf1d...` |
| `smu_14_0_2.bin` | 333,236 | 2.0 | 14.0 | `0x00664700` | `1b2054e3f710d1ab...` |
| `smu_14_0_3.bin` | 333,236 | 2.0 | 14.0 | `0x00685000` | `7624724231b0986b...` |
| `dcn_4_0_1_dmcub.bin` | 368,288 | 1.0 | 4.0 | `0x0a005600` | `ea54ff17190254f1...` |
| `vcn_5_0_0.bin` | 440,400 | 1.0 | 5.0 | `0x0910d021` | `9a0ab35bf157c835...` |

---

## 6. Verified Binary ABI Struct Sizes

Confirmed via `static_assert` under `clang++ -std=c++17`:

- `struct common_firmware_header`: **32 B**
- `struct rdna4_ih_iv_entry`: **32 B**
- `struct psp_gfx_rb_frame`: **64 B**
- `struct psp_gfx_cmd_resp`: **1024 B**
- `struct smu14_metrics_t` / `smu14_metrics_external_t`: **260 B** / **412 B**
- `union MESAPI_*` (e.g. `MESAPI_SET_HW_RESOURCES`, `MESAPI__ADD_QUEUE`): **256 B** (64 dwords)
- `struct v12_gfx_mqd`: **2048 B**
- `struct v12_compute_mqd`: **2048 B**
- `struct v12_sdma_mqd`: **512 B**

---

## 7. Architectural Deltas: Navi 32 (GFX11 / RDNA 3) → Navi 44 (GFX12 / RDNA 4)

| Area | Navi 32 (RDNA 3 / GFX1101) | Navi 44 (RDNA 4 / GFX1200) | Driver Impact |
| :--- | :--- | :--- | :--- |
| **GPUVM PTE / PDE Bit Layout** | `MTYPE` in `[50:48]` (3-bit); `PRT = bit 51`; `PDE_PTE = bit 54`; `PDE_BFS` in `[63:59]` | **`MTYPE` in `[55:54]`** (2-bit: `NC=0`, `UC=3`); **`PRT = bit 56`**; **`DCC = bit 58`**; **`BUS_ATOMICS = bit 59`**; **`PDE_BFS` in `[62:58]`**; **`PDE_PTE / IS_PTE = bit 63`** | **Critical**: Using GFX11 PTE bit positions causes immediate UTCL2 page faults on GFX12. Leaf PTEs MUST set `AMDGPU_PTE_IS_PTE` (bit 63). |
| **Hardware DCC Compression** | Separate DCC metadata buffer + HTILE surface | **Metadata-free PTE-controlled DCC (`AMDGPU_PTE_DCC = 1ULL << 58`)** | Dramatically simplifies framebuffer & render-target allocation; DCC is toggled per-BO via PTE bit 58. |
| **Scheduling / MES** | MES v11.0 (`mes_v11_api_def.h`), dual pipes (`mes` + `mes1`) | **MES v12.0 (`MES_API_VERSION = 0x14`)**, `v12_*_mqd`, supports unified MES (`gc_12_0_0_uni_mes.bin`) or split (`mes.bin` + `mes1.bin`) | Use `mes_v12_api.h` (`v12_gfx_mqd`, `v12_compute_mqd`, `v12_sdma_mqd`) and MES v12 opcodes (`MES_SCH_API_*`). |
| **SDMA & Interrupt Routing** | SDMA 6.0.x | **SDMA 7.0.0** (registers inside `GC 12.0.0` space; RS64 firmware header `v3.0`; IRQs routed under `SOC21_IH_CLIENTID_GFX = 0x0A`, `SRCID_SDMA_TRAP = 49`) | Read/write SDMA registers using `GC` IP base, and dispatch SDMA traps from IH client `0x0A`. |
| **PSP / MP0 Registers** | `MP0_SMN_C2PMSG_*` (PSP 13.0.x) | **`MPASP_SMN_C2PMSG_*` (PSP 14.0.2)** (`regMPASP_SMN_C2PMSG_81` for Sign-of-Life) | Update PSP register offsets/names to MPASP (`psp_14_0_2_regs.h`). |
| **SMU / Power Management** | SMU 13.0.x | **SMU 14.0.2** (`smu14_driver_if_v14_0.h`, `SMU14_DRIVER_IF_VERSION = 0x2E`, mailbox `C2PMSG_66/82/90` at `BASE_IDX=1`, workload profile `WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT = 1`) | Send `PPSMC_MSG_SetWorkloadMask` with `1u << WORKLOAD_PPLIB_FULL_SCREEN_3D_BIT` for 3D workloads. |
| **Display Engine** | DCN 3.2 / 3.2.1 | **DCN 4.0.1** (4 pipes, `dcn_4_1_0` register map, DMCUB `dcn_4_0_1_dmcub.bin`) | Remap IP Discovery `DCE 4.1.0 -> 4.0.1`; program OTG/HUBPREQ/DMCUB using `dcn_4_0_1_regs.h`. |
| **Golden Settings** | Extensive GFX11 golden table | Minimal GFX12 table (`DB_MEM_CONFIG`, `CB_HW_CONTROL_1`, `GL2C_CTRL5` in `gc_12_0_0_regs.h`) | Apply `rdna4_golden_settings_gc_12_0` during `gfx_v12_0` hw_init. |
| **Reset Method** | Mode1 / BACO | **Mode1 reset default** (`soc24_asic_reset_method` returns `AMD_RESET_METHOD_MODE1` for MP1 14.0.2/14.0.3) | Prefer Mode1 reset on init/recovery when SOL (`MPASP_SMN_C2PMSG_81`) is non-zero. |
