/*
 * SPDX-License-Identifier: MIT
 *
 * MES v12.0 Hardware Scheduler API packet definitions and GFX12/Compute/SDMA7 MQD layouts.
 * Derived from upstream Linux include/mes_v12_api_def.h and include/v12_structs.h
 * (Copyright Advanced Micro Devices, Inc., MIT).
 */

#ifndef RDNA4_HW_MES_V12_API_H
#define RDNA4_HW_MES_V12_API_H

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

/* ==========================================================================
 * Part 1: MES v12.0 Scheduler API Packet Definitions (mes_v12_api_def.h)
 * ========================================================================== */

#pragma pack(push, 8)

#define MES_API_VERSION 0x14

/* Maximum log buffer size for MES. Needs to be updated if MES expands MES_EVT_INTR_HIST_LOG_12 */
#define  AMDGPU_MES_LOG_BUFFER_SIZE  0xC000

/* Driver submits one API(cmd) as a single Frame and this command size is same for all API
 * to ease the debugging and parsing of ring buffer.
 */
enum {API_FRAME_SIZE_IN_DWORDS = 64};

/* To avoid command in scheduler context to be overwritten whenenver mutilple interrupts come in,
 * this creates another queue
 */
enum {API_NUMBER_OF_COMMAND_MAX   = 32};

enum MES_API_TYPE {
	MES_API_TYPE_SCHEDULER = 1,
	MES_API_TYPE_MAX
};

enum MES_SCH_API_OPCODE {
	MES_SCH_API_SET_HW_RSRC			= 0,
	MES_SCH_API_SET_SCHEDULING_CONFIG	= 1, /* agreegated db, quantums, etc */
	MES_SCH_API_ADD_QUEUE			= 2,
	MES_SCH_API_REMOVE_QUEUE		= 3,
	MES_SCH_API_PERFORM_YIELD		= 4,
	MES_SCH_API_SET_GANG_PRIORITY_LEVEL	= 5, /* For windows GANG = Context */
	MES_SCH_API_SUSPEND			= 6,
	MES_SCH_API_RESUME			= 7,
	MES_SCH_API_RESET			= 8,
	MES_SCH_API_SET_LOG_BUFFER		= 9,
	MES_SCH_API_CHANGE_GANG_PRORITY		= 10,
	MES_SCH_API_QUERY_SCHEDULER_STATUS	= 11,
	MES_SCH_API_SET_DEBUG_VMID		= 13,
	MES_SCH_API_MISC			= 14,
	MES_SCH_API_UPDATE_ROOT_PAGE_TABLE	= 15,
	MES_SCH_API_AMD_LOG			= 16,
	MES_SCH_API_SET_SE_MODE			= 17,
	MES_SCH_API_SET_GANG_SUBMIT		= 18,
	MES_SCH_API_SET_HW_RSRC_1               = 19,
	MES_SCH_API_INV_TLBS                    = 20,

	MES_SCH_API_MAX = 0xFF
};

enum MES_RRMT_MODE {
	MES_RRMT_MODE_LOCAL_XCD,
	MES_RRMT_MODE_LOCAL_REMOTE_AID,
	MES_RRMT_MODE_REMOTE_XCD,
	MES_RRMT_MODE_REMOTE_MID
};

union MES_API_HEADER {
	struct {
		uint32_t type	  : 4; /* 0 - Invalid; 1 - Scheduling; 2 - TBD */
		uint32_t opcode   : 8;
		uint32_t dwsize   : 8; /* including header */
		uint32_t reserved : 12;
	};

	uint32_t u32All;
};

enum MES_AMD_PRIORITY_LEVEL {
	AMD_PRIORITY_LEVEL_LOW		= 0,
	AMD_PRIORITY_LEVEL_NORMAL	= 1,
	AMD_PRIORITY_LEVEL_MEDIUM	= 2,
	AMD_PRIORITY_LEVEL_HIGH		= 3,
	AMD_PRIORITY_LEVEL_REALTIME	= 4,

	AMD_PRIORITY_NUM_LEVELS
};

enum MES_QUEUE_TYPE {
	MES_QUEUE_TYPE_GFX,
	MES_QUEUE_TYPE_COMPUTE,
	MES_QUEUE_TYPE_SDMA,

	MES_QUEUE_TYPE_MAX,
	MES_QUEUE_TYPE_SCHQ = MES_QUEUE_TYPE_MAX,
};

struct MES_API_STATUS {
	uint64_t api_completion_fence_addr;
	uint64_t api_completion_fence_value;
};

/*
 * MES will set api_completion_fence_value in api_completion_fence_addr
 * when it can successflly process the API. MES will also trigger
 * following interrupt when it finish process the API no matter success
 * or failed.
 *     Interrupt source id 181 (EOP) with context ID (DW 6 in the int
 *     cookie) set to 0xb1 and context type set to 8. Driver side need
 *     to enable TIME_STAMP_INT_ENABLE in CPC_INT_CNTL for MES pipe to
 *     catch this interrupt.
 *     Driver side also need to set enable_mes_fence_int = 1 in
 *     set_HW_resource package to enable this fence interrupt.
 * when the API process failed.
 *     lowre 32 bits set to 0.
 *     higher 32 bits set as follows (bit shift within high 32)
 *         bit 0  -  7    API specific error code.
 *         bit 8  - 15    API OPCODE.
 *         bit 16 - 23    MISC OPCODE if any
 *         bit 24 - 30    ERROR category (API_ERROR_XXX)
 *         bit 31         Set to 1 to indicate error status
 *
 */
enum { MES_SCH_ERROR_CODE_HEADER_SHIFT_12 = 8 };
enum { MES_SCH_ERROR_CODE_MISC_OP_SHIFT_12 = 16 };
enum { MES_ERROR_CATEGORY_SHIFT_12 = 24 };
enum { MES_API_STATUS_ERROR_SHIFT_12 = 31 };

enum MES_ERROR_CATEGORY_CODE_12 {
	MES_ERROR_API                = 1,
	MES_ERROR_SCHEDULING         = 2,
	MES_ERROR_UNKNOWN            = 3,
};

#define MES_ERR_CODE(api_err, opcode, misc_op, category) \
			((uint64) (api_err | opcode << MES_SCH_ERROR_CODE_HEADER_SHIFT_12 | \
			misc_op << MES_SCH_ERROR_CODE_MISC_OP_SHIFT_12 | \
			category << MES_ERROR_CATEGORY_SHIFT_12 | \
			1 << MES_API_STATUS_ERROR_SHIFT_12) << 32)

enum { MAX_COMPUTE_PIPES = 8 };
enum { MAX_GFX_PIPES	 = 2 };
enum { MAX_SDMA_PIPES	 = 2 };

enum { MAX_COMPUTE_HQD_PER_PIPE		= 8 };
enum { MAX_GFX_HQD_PER_PIPE		= 8 };
enum { MAX_SDMA_HQD_PER_PIPE		= 10 };
enum { MAX_SDMA_HQD_PER_PIPE_11_0	= 8 };


enum { MAX_QUEUES_IN_A_GANG = 8 };

enum VM_HUB_TYPE {
	VM_HUB_TYPE_GC = 0,
	VM_HUB_TYPE_MM = 1,

	VM_HUB_TYPE_MAX,
};

enum { VMID_INVALID = 0xffff };

enum { MAX_VMID_GCHUB = 16 };
enum { MAX_VMID_MMHUB = 16 };

enum SET_DEBUG_VMID_OPERATIONS {
	DEBUG_VMID_OP_PROGRAM	= 0,
	DEBUG_VMID_OP_ALLOCATE	= 1,
	DEBUG_VMID_OP_RELEASE	= 2,
	DEBUG_VMID_OP_VM_SETUP	= 3 // used to set up the debug vmid page table in the kernel queue case (mode 1)
};

enum MES_MS_LOG_CONTEXT_STATE {
	MES_LOG_CONTEXT_STATE_IDLE		= 0,
	MES_LOG_CONTEXT_STATE_RUNNING		= 1,
	MES_LOG_CONTEXT_STATE_READY		= 2,
	MES_LOG_CONTEXT_STATE_READY_STANDBY	= 3,
	MES_LOG_CONTEXT_STATE_INVALID		= 0xF,
};

enum MES_MS_LOG_OPERATION {
	MES_LOG_OPERATION_CONTEXT_STATE_CHANGE		= 0,
	MES_LOG_OPERATION_QUEUE_NEW_WORK		= 1,
	MES_LOG_OPERATION_QUEUE_UNWAIT_SYNC_OBJECT	= 2,
	MES_LOG_OPERATION_QUEUE_NO_MORE_WORK		= 3,
	MES_LOG_OPERATION_QUEUE_WAIT_SYNC_OBJECT	= 4,
	MES_LOG_OPERATION_QUEUE_INVALID			= 0xF,
};

struct MES_LOG_CONTEXT_STATE_CHANGE {
	uint64_t			h_context;
	enum MES_MS_LOG_CONTEXT_STATE	new_context_state;
};

struct MES_LOG_QUEUE_NEW_WORK {
	uint64_t	h_queue;
	uint64_t	reserved;
};

struct MES_LOG_QUEUE_UNWAIT_SYNC_OBJECT {
	uint64_t	h_queue;
	uint64_t	h_sync_object;
};

struct MES_LOG_QUEUE_NO_MORE_WORK {
	uint64_t	h_queue;
	uint64_t	reserved;
};

struct MES_LOG_QUEUE_WAIT_SYNC_OBJECT {
	uint64_t	h_queue;
	uint64_t	h_sync_object;
};

struct MES_LOG_ENTRY_HEADER {
	uint32_t first_free_entry_index;
	uint32_t wraparound_count;
	uint64_t number_of_entries;
	uint64_t reserved[2];
};

struct MES_LOG_ENTRY_DATA {
	uint64_t gpu_time_stamp;
	uint32_t operation_type; /* operation_type is of MES_LOG_OPERATION type */
	uint32_t reserved_operation_type_bits;
	union {
		struct MES_LOG_CONTEXT_STATE_CHANGE context_state_change;
		struct MES_LOG_QUEUE_NEW_WORK queue_new_work;
		struct MES_LOG_QUEUE_UNWAIT_SYNC_OBJECT queue_unwait_sync_object;
		struct MES_LOG_QUEUE_NO_MORE_WORK queue_no_more_work;
		struct MES_LOG_QUEUE_WAIT_SYNC_OBJECT queue_wait_sync_object;
		uint64_t all[2];
	};
};

struct MES_LOG_BUFFER {
	struct MES_LOG_ENTRY_HEADER header;
	struct MES_LOG_ENTRY_DATA	entries[];
};

enum MES_SWIP_TO_HWIP_DEF {
	MES_MAX_HWIP_SEGMENT = 8,
};

union MESAPI_SET_HW_RESOURCES {
	struct {
		union MES_API_HEADER	header;
		uint32_t		vmid_mask_mmhub;
		uint32_t		vmid_mask_gfxhub;
		uint32_t		gds_size;
		uint32_t		paging_vmid;
		uint32_t		compute_hqd_mask[MAX_COMPUTE_PIPES];
		uint32_t		gfx_hqd_mask[MAX_GFX_PIPES];
		uint32_t		sdma_hqd_mask[MAX_SDMA_PIPES];
		uint32_t		aggregated_doorbells[AMD_PRIORITY_NUM_LEVELS];
		uint64_t		g_sch_ctx_gpu_mc_ptr;
		uint64_t		query_status_fence_gpu_mc_ptr;
		uint32_t		gc_base[MES_MAX_HWIP_SEGMENT];
		uint32_t		mmhub_base[MES_MAX_HWIP_SEGMENT];
		uint32_t		osssys_base[MES_MAX_HWIP_SEGMENT];
		struct MES_API_STATUS	api_status;
		union {
			struct {
				uint32_t disable_reset : 1;
				uint32_t use_different_vmid_compute : 1;
				uint32_t disable_mes_log   : 1;
				uint32_t apply_mmhub_pgvm_invalidate_ack_loss_wa : 1;
				uint32_t apply_grbm_remote_register_dummy_read_wa : 1;
				uint32_t second_gfx_pipe_enabled : 1;
				uint32_t enable_level_process_quantum_check : 1;
				uint32_t legacy_sch_mode : 1;
				uint32_t disable_add_queue_wptr_mc_addr : 1;
				uint32_t enable_mes_event_int_logging : 1;
				uint32_t enable_reg_active_poll : 1;
				uint32_t use_disable_queue_in_legacy_uq_preemption : 1;
				uint32_t send_write_data : 1;
				uint32_t os_tdr_timeout_override : 1;
				uint32_t use_rs64mem_for_proc_gang_ctx : 1;
				uint32_t halt_on_misaligned_access : 1;
				uint32_t use_add_queue_unmap_flag_addr : 1;
				uint32_t enable_mes_sch_stb_log : 1;
				uint32_t limit_single_process : 1;
				uint32_t unmapped_doorbell_handling: 2;
				uint32_t enable_mes_fence_int: 1;
				uint32_t enable_lr_compute_wa : 2;
				uint32_t enable_compute_pipe_reset : 1;
				uint32_t reserved : 7;
			};
			uint32_t uint32_all;
		};
	uint32_t	oversubscription_timer;
	uint64_t	doorbell_info;
	uint64_t	event_intr_history_gpu_mc_ptr;
	uint64_t	timestamp;
	uint32_t	os_tdr_timeout_in_sec;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI_SET_HW_RESOURCES_1 {
	struct {
		union MES_API_HEADER                header;
		struct MES_API_STATUS               api_status;
		uint64_t                            timestamp;
		union {
			struct {
				uint32_t enable_mes_debug_ctx : 1;
				uint32_t mes_coop_mode : 1; /* 0: non-coop; 1: coop */
				uint32_t reserved : 30;
			};
			uint32_t uint32_all;
		};
		uint64_t                            mes_debug_ctx_mc_addr;
		uint32_t                            mes_debug_ctx_size;
		/* unit is 100ms */
		uint32_t                            mes_kiq_unmap_timeout;
		/* shared buffer of master/slaves, valid if mes_coop_mode=1 */
		uint64_t                            coop_sch_shared_mc_addr;
		uint64_t                            cleaner_shader_fence_mc_addr;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__ADD_QUEUE {
	struct {
		union MES_API_HEADER	header;
		uint32_t		process_id;
		uint64_t		page_table_base_addr;
		uint64_t		process_va_start;
		uint64_t		process_va_end;
		uint64_t		process_quantum;
		uint64_t		process_context_addr;
		uint64_t		gang_quantum;
		uint64_t		gang_context_addr;
		uint32_t		inprocess_gang_priority;
		enum MES_AMD_PRIORITY_LEVEL gang_global_priority_level;
		uint32_t		doorbell_offset;
		uint64_t		mqd_addr;
		/* From MES_API_VERSION 2, mc addr is expected for wptr_addr */
		uint64_t		wptr_addr;
		uint64_t		h_context;
		uint64_t		h_queue;
		enum MES_QUEUE_TYPE	queue_type;
		uint32_t		gds_base;
		union {
			/* backwards compatibility with Linux, remove union once they use kfd_queue_size */
			uint32_t	gds_size;
			uint32_t	kfd_queue_size;
		};
		uint32_t		gws_base;
		uint32_t		gws_size;
		uint32_t		oa_mask;
		uint64_t		trap_handler_addr;
		uint32_t		vm_context_cntl;

		struct {
			uint32_t paging	 : 1;
			uint32_t debug_vmid  : 4;
			uint32_t program_gds : 1;
			uint32_t is_gang_suspended : 1;
			uint32_t is_tmz_queue : 1;
			uint32_t map_kiq_utility_queue : 1;
			uint32_t is_kfd_process : 1;
			uint32_t trap_en : 1;
			uint32_t is_aql_queue : 1;
			uint32_t skip_process_ctx_clear : 1;
			uint32_t map_legacy_kq : 1;
			uint32_t exclusively_scheduled : 1;
			uint32_t is_long_running : 1;
			uint32_t is_dwm_queue : 1;
			uint32_t reserved	 : 15;
		};
		struct MES_API_STATUS	api_status;
		uint64_t		tma_addr;
		uint32_t		sch_id;
		uint64_t		timestamp;
		uint32_t		process_context_array_index;
		uint32_t		gang_context_array_index;
		uint32_t		pipe_id;	//used for mapping legacy kernel queue
		uint32_t		queue_id;
		uint32_t		alignment_mode_setting;
		uint32_t		full_sh_mem_config_data;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__REMOVE_QUEUE {
	struct {
		union MES_API_HEADER	header;
		uint32_t		doorbell_offset;
		uint64_t		gang_context_addr;

		struct {
			uint32_t reserved01		  : 1;
			uint32_t unmap_kiq_utility_queue  : 1;
			uint32_t preempt_legacy_gfx_queue : 1;
			uint32_t unmap_legacy_queue	  : 1;
			uint32_t remove_queue_after_reset : 1;
			uint32_t reserved		  : 27;
		};
		struct MES_API_STATUS		api_status;

		uint32_t			pipe_id;
		uint32_t			queue_id;

		uint64_t			tf_addr;
		uint32_t			tf_data;

		enum MES_QUEUE_TYPE		queue_type;
		uint64_t			timestamp;
		uint32_t			gang_context_array_index;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__SET_SCHEDULING_CONFIG {
	struct {
		union MES_API_HEADER	header;
		/* Grace period when preempting another priority band for this priority band.
		 * The value for idle priority band is ignored, as it never preempts other bands.
		 */
		uint64_t		grace_period_other_levels[AMD_PRIORITY_NUM_LEVELS];

		/* Default quantum for scheduling across processes within a priority band. */
		uint64_t		process_quantum_for_level[AMD_PRIORITY_NUM_LEVELS];

		/* Default grace period for processes that preempt each other within a priority band.*/
		uint64_t		process_grace_period_same_level[AMD_PRIORITY_NUM_LEVELS];

		/* For normal level this field specifies the target GPU percentage in situations when it's starved by the high level.
		 * Valid values are between 0 and 50, with the default being 10.
		 */
		uint32_t		normal_yield_percent;

		struct MES_API_STATUS	api_status;
		uint64_t		timestamp;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__PERFORM_YIELD {
	struct {
		union MES_API_HEADER	header;
		uint32_t		dummy;
		struct MES_API_STATUS	api_status;
		uint64_t		timestamp;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__CHANGE_GANG_PRIORITY_LEVEL {
	struct {
		union MES_API_HEADER		header;
		uint32_t			inprocess_gang_priority;
		enum MES_AMD_PRIORITY_LEVEL gang_global_priority_level;
		uint64_t			gang_quantum;
		uint64_t			gang_context_addr;
		struct MES_API_STATUS		api_status;
		uint32_t			doorbell_offset;
		uint64_t			timestamp;
		uint32_t			gang_context_array_index;
		struct {
			uint32_t		queue_quantum_scale	: 2;
			uint32_t		queue_quantum_duration	: 8;
			uint32_t		apply_quantum_all_processes : 1;
			uint32_t		reserved		: 21;
		};
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__SUSPEND {
	struct {
		union MES_API_HEADER	header;
		/* false - suspend all gangs; true - specific gang */
		struct {
			uint32_t      suspend_all_gangs : 1; // suspend all compute gangs (can be set together with suspend_all_sdma_gangs)
			uint32_t      query_status : 1;
			uint32_t      suspend_all_sdma_gangs : 1; // suspend all sdma gangs (can be set together with suspend_all_gangs)
			uint32_t      reserved : 29;
		};
		/* gang_context_addr is valid only if suspend_all = false */

		uint64_t		gang_context_addr;

		uint64_t		suspend_fence_addr;
		uint32_t		suspend_fence_value;

		struct MES_API_STATUS	api_status;

		union {
			uint32_t return_value; // to be removed
			uint32_t sch_id;       //keep the old return_value temporarily for compatibility
		};
		uint32_t		doorbell_offset;
		uint64_t		timestamp;
		enum MES_QUEUE_TYPE	legacy_uq_type;
		enum MES_AMD_PRIORITY_LEVEL legacy_uq_priority_level;
		uint32_t		gang_context_array_index;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__RESUME {
	struct {
		union MES_API_HEADER	header;
		/* false - resume all gangs; true - specified gang */
		struct {
			uint32_t	resume_all_gangs : 1;
			uint32_t	reserved : 31;
		};
		/* valid only if resume_all_gangs = false */
		uint64_t		gang_context_addr;

		struct MES_API_STATUS	api_status;
		uint32_t		doorbell_offset;
		uint64_t		timestamp;
		uint32_t		gang_context_array_index;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__RESET {
	struct {
		union MES_API_HEADER		header;

		struct {
			/* Only reset the queue given by doorbell_offset (not entire gang) */
			uint32_t		reset_queue_only : 1;
			/* Hang detection first then reset any queues that are hung */
			uint32_t		hang_detect_then_reset : 1;
			/* Only do hang detection (no reset) */
			uint32_t		hang_detect_only : 1;
			/* Reset HP and LP kernel queues not managed by MES */
			uint32_t		reset_legacy_gfx : 1;
			/* Fallback to use conneceted queue index when CP_CNTX_STAT method fails (gfx pipe 0) */
			uint32_t		use_connected_queue_index : 1;
			/* For gfx pipe 1 */
			uint32_t		use_connected_queue_index_p1 : 1;
			uint32_t		reserved : 26;
		};

		uint64_t			gang_context_addr;

		/* valid only if reset_queue_only = true */
		uint32_t			doorbell_offset;

		/*
		 * valid only if hang_detect_then_reset or hang_detect_only = true
		 * doorbell_offset_addr will store the structure as follows
		 * struct
		 * {
		 *	uint32_t db_offset[list_size];
		 *	uint32_t hqd_id[list_size];
		 * }
		 * The hqd_id has following defines :
		 * struct
		 * {
		 *	uint32 queue_type : 3;  Type of the queue
		 *	uint32 pipe_index : 4;  pipe Index
		 *	uint32 hqd_index  : 8;  This is queue_index within the pipe
		 *	uint32 reserved   : 17;
		 * };
		 * The list_size is the total queue numbers that been managed by mes.
		 * It can be calculated from all hqd_masks(including gfX, compute and sdma)
		 * on set_hw_resource API
	         */
		uint64_t			doorbell_offset_addr;
		enum MES_QUEUE_TYPE		queue_type;

		/* valid only if reset_legacy_gfx = true */
		uint32_t			pipe_id_lp;
		uint32_t			queue_id_lp;
		uint32_t			vmid_id_lp;
		uint64_t			mqd_mc_addr_lp;
		uint32_t			doorbell_offset_lp;
		uint64_t			wptr_addr_lp;

		uint32_t			pipe_id_hp;
		uint32_t			queue_id_hp;
		uint32_t			vmid_id_hp;
		uint64_t			mqd_mc_addr_hp;
		uint32_t			doorbell_offset_hp;
		uint64_t			wptr_addr_hp;

		struct MES_API_STATUS		api_status;
		uint32_t			active_vmids;
		uint64_t			timestamp;

		uint32_t			gang_context_array_index;

		uint32_t			connected_queue_index;
		uint32_t			connected_queue_index_p1;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__SET_LOGGING_BUFFER {
	struct {
		union MES_API_HEADER		header;
		/* There are separate log buffers for each queue type */
		enum MES_QUEUE_TYPE		log_type;
		/* Log buffer GPU Address */
		uint64_t			logging_buffer_addr;
		/* number of entries in the log buffer */
		uint32_t			number_of_entries;
		/* Entry index at which CPU interrupt needs to be signalled */
		uint32_t			interrupt_entry;

		struct MES_API_STATUS		api_status;
		uint64_t			timestamp;
		uint32_t			vmid;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

enum MES_API_QUERY_MES_OPCODE {
	MES_API_QUERY_MES__GET_CTX_ARRAY_SIZE,
	MES_API_QUERY_MES__CHECK_HEALTHY,
	MES_API_QUERY_MES__MAX,
};

enum { QUERY_MES_MAX_SIZE_IN_DWORDS = 20 };

struct MES_API_QUERY_MES__CTX_ARRAY_SIZE {
	uint64_t	proc_ctx_array_size_addr;
	uint64_t	gang_ctx_array_size_addr;
};

struct MES_API_QUERY_MES__HEALTHY_CHECK {
	uint64_t	healthy_addr;
};

union MESAPI__QUERY_MES_STATUS {
	struct {
		union MES_API_HEADER		header;
		enum MES_API_QUERY_MES_OPCODE	subopcode;
		struct MES_API_STATUS		api_status;
		uint64_t			timestamp;
		union {
			struct MES_API_QUERY_MES__CTX_ARRAY_SIZE	ctx_array_size;
			struct MES_API_QUERY_MES__HEALTHY_CHECK	healthy_check;
			uint32_t data[QUERY_MES_MAX_SIZE_IN_DWORDS];
		};
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__SET_DEBUG_VMID {
	struct {
		union MES_API_HEADER	header;
		struct MES_API_STATUS	api_status;
		union {
			struct {
			uint32_t use_gds   : 1;
			uint32_t operation : 2;
			uint32_t reserved  : 29;
			} flags;
			uint32_t u32All;
		};
		uint32_t		reserved;
		uint32_t		debug_vmid;
		uint64_t		process_context_addr;
		uint64_t		page_table_base_addr;
		uint64_t		process_va_start;
		uint64_t		process_va_end;
		uint32_t		gds_base;
		uint32_t		gds_size;
		uint32_t		gws_base;
		uint32_t		gws_size;
		uint32_t		oa_mask;

		uint64_t		output_addr; // output addr of the acquired vmid value

		uint64_t		timestamp;

		uint32_t		process_vm_cntl;
		enum MES_QUEUE_TYPE	queue_type;

		uint32_t		process_context_array_index;

		uint32_t		alignment_mode_setting;
		uint32_t		full_sh_mem_config_data;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

enum MESAPI_MISC_OPCODE {
	MESAPI_MISC__WRITE_REG,
	MESAPI_MISC__INV_GART,
	MESAPI_MISC__QUERY_STATUS,
	MESAPI_MISC__READ_REG,
	MESAPI_MISC__WAIT_REG_MEM,
	MESAPI_MISC__SET_SHADER_DEBUGGER,
	MESAPI_MISC__NOTIFY_WORK_ON_UNMAPPED_QUEUE,
	MESAPI_MISC__NOTIFY_TO_UNMAP_PROCESSES,
	MESAPI_MISC__QUERY_HUNG_ENGINE_ID,
	MESAPI_MISC__CHANGE_CONFIG,
	MESAPI_MISC__LAUNCH_CLEANER_SHADER,
	MESAPI_MISC__SETUP_MES_DBGEXT,

	MESAPI_MISC__MAX,
};

enum {MISC_DATA_MAX_SIZE_IN_DWORDS = 20};

/*
 * RRMT(Register Remapping Table), allow the firmware to modify the upper
 * address to correctly steer the register transaction to expected DIE
 */
struct RRMT_OPTION {
	union {
		struct {
			uint32_t mode : 4;
			uint32_t mid_die_id : 4;
			uint32_t xcd_die_id : 4;
		};
		uint32_t all;
	};
};


struct WRITE_REG {
	uint32_t                  reg_offset;
	uint32_t                  reg_value;
	struct RRMT_OPTION        rrmt_opt;
};

struct READ_REG {
	uint32_t reg_offset;
	uint64_t buffer_addr;
	union {
		struct {
			uint32_t read64Bits : 1;
			uint32_t reserved : 31;
		} bits;
		uint32_t all;
	} option;
	struct RRMT_OPTION        rrmt_opt;
};

struct INV_GART {
	uint64_t	inv_range_va_start;
	uint64_t	inv_range_size;
};

struct QUERY_STATUS {
	uint32_t context_id;
};

enum WRM_OPERATION {
	WRM_OPERATION__WAIT_REG_MEM,
	WRM_OPERATION__WR_WAIT_WR_REG,

	WRM_OPERATION__MAX,
};

struct WAIT_REG_MEM {
	enum WRM_OPERATION op;
	/* only function = equal_to_the_reference_value and mem_space = register_space supported for now */
	uint32_t reference;
	uint32_t mask;
	uint32_t reg_offset1;
	uint32_t reg_offset2;
	struct RRMT_OPTION rrmt_opt1; /* for reg1 */
	struct RRMT_OPTION rrmt_opt2; /* for reg2 */
};

struct SET_SHADER_DEBUGGER {
	uint64_t process_context_addr;
	union {
		struct {
			uint32_t single_memop : 1; // SQ_DEBUG.single_memop
			uint32_t single_alu_op : 1; // SQ_DEBUG.single_alu_op
			uint32_t lds_oor_reporting : 1; /* SQ_DEBUG.ADDR_OUT_OF_RANGE_REPORTING */
			uint32_t reserved : 29;
		};
		uint32_t u32all;
	} flags;
	uint32_t spi_gdbg_per_vmid_cntl;
	uint32_t tcp_watch_cntl[4]; // TCP_WATCHx_CNTL
	uint32_t trap_en;
};

struct SET_GANG_SUBMIT {
	uint64_t gang_context_addr;
	uint64_t slave_gang_context_addr;
	uint32_t gang_context_array_index;
	uint32_t slave_gang_context_array_index;
};

enum MESAPI_MISC__CHANGE_CONFIG_OPTION {
	MESAPI_MISC__CHANGE_CONFIG_OPTION_LIMIT_SINGLE_PROCESS = 0,
	MESAPI_MISC__CHANGE_CONFIG_OPTION_ENABLE_HWS_LOGGING_BUFFER = 1,
	MESAPI_MISC__CHANGE_CONFIG_OPTION_CHANGE_TDR_CONFIG    = 2,

	MESAPI_MISC__CHANGE_CONFIG_OPTION_MAX = 0x1F
};

struct CHANGE_CONFIG {
	enum MESAPI_MISC__CHANGE_CONFIG_OPTION opcode;
	union {
		struct  {
			uint32_t limit_single_process : 1;
			uint32_t enable_hws_logging_buffer : 1;
			uint32_t reserved : 30;
		} bits;
		uint32_t all;
	} option;

	struct {
		uint32_t tdr_level;
		uint32_t tdr_delay;
	} tdr_config;
};

/*
 * MES firmware debug extension ("mes_dbgext"): the driver hands the MES a
 * GART/GTT log buffer; the MES firmware writes text/binary log items into a
 * circular, zone-partitioned buffer that the driver drains and prints.
 */
struct MES_DBGEXT_INIT_DATA {
	uint64_t dbg_ext_mc_addr;
	union {
		struct {
			uint64_t trigger_interrupt_per_new_msg : 1;
			uint64_t reserved : 63;
		};
		uint64_t u64_all;
	};
};

union MESAPI__MISC {
	struct {
		union MES_API_HEADER	header;
		enum MESAPI_MISC_OPCODE opcode;
		struct MES_API_STATUS	api_status;
		union {
			struct WRITE_REG write_reg;
			struct INV_GART inv_gart;
			struct QUERY_STATUS query_status;
			struct READ_REG read_reg;
			struct WAIT_REG_MEM wait_reg_mem;
			struct SET_SHADER_DEBUGGER set_shader_debugger;
			enum MES_AMD_PRIORITY_LEVEL queue_sch_level;
			struct CHANGE_CONFIG change_config;
			struct MES_DBGEXT_INIT_DATA dbgext_init_data;
			uint32_t data[MISC_DATA_MAX_SIZE_IN_DWORDS];
		};
		uint64_t		timestamp;
		uint32_t		doorbell_offset;
		uint32_t		os_fence;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__UPDATE_ROOT_PAGE_TABLE {
	struct {
		union MES_API_HEADER		header;
		uint64_t			page_table_base_addr;
		uint64_t			process_context_addr;
		struct MES_API_STATUS		api_status;
		uint64_t			timestamp;
		uint32_t			process_context_array_index;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI_AMD_LOG {
	struct {
		union MES_API_HEADER		header;
		uint64_t			p_buffer_memory;
		uint64_t			p_buffer_size_used;
		struct MES_API_STATUS		api_status;
		uint64_t			timestamp;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

enum MES_SE_MODE {
	MES_SE_MODE_INVALID	= 0,
	MES_SE_MODE_SINGLE_SE	= 1,
	MES_SE_MODE_DUAL_SE	= 2,
	MES_SE_MODE_LOWER_POWER	= 3,
};

union MESAPI__SET_SE_MODE {
	struct {
		union MES_API_HEADER header;
		/* the new SE mode to apply*/
		enum MES_SE_MODE new_se_mode;
		/* the fence to make sure the ItCpgCtxtSync packet is completed */
		uint64_t cpg_ctxt_sync_fence_addr;
		uint32_t cpg_ctxt_sync_fence_value;
		/* log_seq_time - Scheduler logs the switch seq start/end ts in the IH cookies */
		union {
			struct {
				uint32_t log_seq_time : 1;
				uint32_t reserved : 31;
			};
			uint32_t uint32_all;
		};
		struct MES_API_STATUS api_status;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

union MESAPI__SET_GANG_SUBMIT {
	struct {
		union MES_API_HEADER	header;
		struct MES_API_STATUS	api_status;
		struct SET_GANG_SUBMIT	set_gang_submit;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

/*
 * @inv_sel        0-select pasid as input to do the invalidation , 1-select vmid
 * @flush_type     0-old style, 1-light weight, 2-heavyweight, 3-heavyweight2
 * @inv_sel_id     specific pasid when inv_sel is 0 and specific vmid if inv_sel is 1
 * @hub_id         0-gc_hub, 1-mm_hub
 */
struct INV_TLBS {
	uint8_t     inv_sel;
	uint8_t     flush_type;
	uint16_t    inv_sel_id;
	uint32_t    hub_id;
	/* If following two inv_range setting are all 0 , whole VM will be invalidated,
	 * otherwise only required range be invalidated
	 */
	uint64_t    inv_range_va_start;
	uint64_t    inv_range_size;
	uint64_t    reserved;
};

union MESAPI__INV_TLBS {
	struct {
		union MES_API_HEADER    header;
		struct MES_API_STATUS   api_status;
		struct INV_TLBS         invalidate_tlbs;
	};

	uint32_t max_dwords_in_api[API_FRAME_SIZE_IN_DWORDS];
};

#pragma pack(pop)

/* ==========================================================================
 * Part 2: GFX12 / Compute / SDMA v7 Memory Queue Descriptors (v12_structs.h)
 * ========================================================================== */

#pragma pack(push, 4)

struct v12_gfx_mqd {
    uint32_t shadow_base_lo; // offset: 0  (0x0)
    uint32_t shadow_base_hi; // offset: 1  (0x1)
    uint32_t reserved_2; // offset: 2  (0x2)
    uint32_t reserved_3; // offset: 3  (0x3)
    uint32_t fw_work_area_base_lo; // offset: 4  (0x4)
    uint32_t fw_work_area_base_hi; // offset: 5  (0x5)
    uint32_t shadow_initialized; // offset: 6  (0x6)
    uint32_t ib_vmid; // offset: 7  (0x7)
    uint32_t reserved_8; // offset: 8  (0x8)
    uint32_t reserved_9; // offset: 9  (0x9)
    uint32_t reserved_10; // offset: 10  (0xA)
    uint32_t reserved_11; // offset: 11  (0xB)
    uint32_t reserved_12; // offset: 12  (0xC)
    uint32_t reserved_13; // offset: 13  (0xD)
    uint32_t reserved_14; // offset: 14  (0xE)
    uint32_t reserved_15; // offset: 15  (0xF)
    uint32_t reserved_16; // offset: 16  (0x10)
    uint32_t reserved_17; // offset: 17  (0x11)
    uint32_t reserved_18; // offset: 18  (0x12)
    uint32_t reserved_19; // offset: 19  (0x13)
    uint32_t reserved_20; // offset: 20  (0x14)
    uint32_t reserved_21; // offset: 21  (0x15)
    uint32_t reserved_22; // offset: 22  (0x16)
    uint32_t reserved_23; // offset: 23  (0x17)
    uint32_t reserved_24; // offset: 24  (0x18)
    uint32_t reserved_25; // offset: 25  (0x19)
    uint32_t reserved_26; // offset: 26  (0x1A)
    uint32_t reserved_27; // offset: 27  (0x1B)
    uint32_t reserved_28; // offset: 28  (0x1C)
    uint32_t reserved_29; // offset: 29  (0x1D)
    uint32_t reserved_30; // offset: 30  (0x1E)
    uint32_t reserved_31; // offset: 31  (0x1F)
    uint32_t reserved_32; // offset: 32  (0x20)
    uint32_t reserved_33; // offset: 33  (0x21)
    uint32_t reserved_34; // offset: 34  (0x22)
    uint32_t reserved_35; // offset: 35  (0x23)
    uint32_t reserved_36; // offset: 36  (0x24)
    uint32_t reserved_37; // offset: 37  (0x25)
    uint32_t reserved_38; // offset: 38  (0x26)
    uint32_t reserved_39; // offset: 39  (0x27)
    uint32_t reserved_40; // offset: 40  (0x28)
    uint32_t reserved_41; // offset: 41  (0x29)
    uint32_t reserved_42; // offset: 42  (0x2A)
    uint32_t reserved_43; // offset: 43  (0x2B)
    uint32_t reserved_44; // offset: 44  (0x2C)
    uint32_t reserved_45; // offset: 45  (0x2D)
    uint32_t reserved_46; // offset: 46  (0x2E)
    uint32_t reserved_47; // offset: 47  (0x2F)
    uint32_t reserved_48; // offset: 48  (0x30)
    uint32_t reserved_49; // offset: 49  (0x31)
    uint32_t reserved_50; // offset: 50  (0x32)
    uint32_t reserved_51; // offset: 51  (0x33)
    uint32_t reserved_52; // offset: 52  (0x34)
    uint32_t reserved_53; // offset: 53  (0x35)
    uint32_t reserved_54; // offset: 54  (0x36)
    uint32_t reserved_55; // offset: 55  (0x37)
    uint32_t reserved_56; // offset: 56  (0x38)
    uint32_t reserved_57; // offset: 57  (0x39)
    uint32_t reserved_58; // offset: 58  (0x3A)
    uint32_t reserved_59; // offset: 59  (0x3B)
    uint32_t reserved_60; // offset: 60  (0x3C)
    uint32_t reserved_61; // offset: 61  (0x3D)
    uint32_t reserved_62; // offset: 62  (0x3E)
    uint32_t reserved_63; // offset: 63  (0x3F)
    uint32_t reserved_64; // offset: 64  (0x40)
    uint32_t reserved_65; // offset: 65  (0x41)
    uint32_t reserved_66; // offset: 66  (0x42)
    uint32_t reserved_67; // offset: 67  (0x43)
    uint32_t reserved_68; // offset: 68  (0x44)
    uint32_t reserved_69; // offset: 69  (0x45)
    uint32_t reserved_70; // offset: 70  (0x46)
    uint32_t reserved_71; // offset: 71  (0x47)
    uint32_t reserved_72; // offset: 72  (0x48)
    uint32_t reserved_73; // offset: 73  (0x49)
    uint32_t reserved_74; // offset: 74  (0x4A)
    uint32_t reserved_75; // offset: 75  (0x4B)
    uint32_t reserved_76; // offset: 76  (0x4C)
    uint32_t reserved_77; // offset: 77  (0x4D)
    uint32_t reserved_78; // offset: 78  (0x4E)
    uint32_t reserved_79; // offset: 79  (0x4F)
    uint32_t reserved_80; // offset: 80  (0x50)
    uint32_t reserved_81; // offset: 81  (0x51)
    uint32_t reserved_82; // offset: 82  (0x52)
    uint32_t reserved_83; // offset: 83  (0x53)
    uint32_t checksum_lo; // offset: 84  (0x54)
    uint32_t checksum_hi; // offset: 85  (0x55)
    uint32_t cp_mqd_query_time_lo; // offset: 86  (0x56)
    uint32_t cp_mqd_query_time_hi; // offset: 87  (0x57)
    uint32_t reserved_88; // offset: 88  (0x58)
    uint32_t reserved_89; // offset: 89  (0x59)
    uint32_t reserved_90; // offset: 90  (0x5A)
    uint32_t reserved_91; // offset: 91  (0x5B)
    uint32_t cp_mqd_query_wave_count; // offset: 92  (0x5C)
    uint32_t cp_mqd_query_gfx_hqd_rptr; // offset: 93  (0x5D)
    uint32_t cp_mqd_query_gfx_hqd_wptr; // offset: 94  (0x5E)
    uint32_t cp_mqd_query_gfx_hqd_offset; // offset: 95  (0x5F)
    uint32_t reserved_96; // offset: 96  (0x60)
    uint32_t reserved_97; // offset: 97  (0x61)
    uint32_t reserved_98; // offset: 98  (0x62)
    uint32_t reserved_99; // offset: 99  (0x63)
    uint32_t reserved_100; // offset: 100  (0x64)
    uint32_t reserved_101; // offset: 101  (0x65)
    uint32_t reserved_102; // offset: 102  (0x66)
    uint32_t reserved_103; // offset: 103  (0x67)
    uint32_t task_shader_control_buf_addr_lo; // offset: 104  (0x68)
    uint32_t task_shader_control_buf_addr_hi; // offset: 105  (0x69)
    uint32_t task_shader_read_rptr_lo; // offset: 106  (0x6A)
    uint32_t task_shader_read_rptr_hi; // offset: 107  (0x6B)
    uint32_t task_shader_num_entries; // offset: 108  (0x6C)
    uint32_t task_shader_num_entries_bits; // offset: 109  (0x6D)
    uint32_t task_shader_ring_buffer_addr_lo; // offset: 110  (0x6E)
    uint32_t task_shader_ring_buffer_addr_hi; // offset: 111  (0x6F)
    uint32_t reserved_112; // offset: 112  (0x70)
    uint32_t reserved_113; // offset: 113  (0x71)
    uint32_t reserved_114; // offset: 114  (0x72)
    uint32_t reserved_115; // offset: 115  (0x73)
    uint32_t reserved_116; // offset: 116  (0x74)
    uint32_t reserved_117; // offset: 117  (0x75)
    uint32_t reserved_118; // offset: 118  (0x76)
    uint32_t reserved_119; // offset: 119  (0x77)
    uint32_t reserved_120; // offset: 120  (0x78)
    uint32_t reserved_121; // offset: 121  (0x79)
    uint32_t reserved_122; // offset: 122  (0x7A)
    uint32_t reserved_123; // offset: 123  (0x7B)
    uint32_t reserved_124; // offset: 124  (0x7C)
    uint32_t reserved_125; // offset: 125  (0x7D)
    uint32_t reserved_126; // offset: 126  (0x7E)
    uint32_t reserved_127; // offset: 127  (0x7F)
    uint32_t cp_mqd_base_addr; // offset: 128  (0x80)
    uint32_t cp_mqd_base_addr_hi; // offset: 129  (0x81)
    uint32_t cp_gfx_hqd_active; // offset: 130  (0x82)
    uint32_t cp_gfx_hqd_vmid; // offset: 131  (0x83)
    uint32_t reserved_132; // offset: 132  (0x84)
    uint32_t reserved_133; // offset: 133  (0x85)
    uint32_t cp_gfx_hqd_queue_priority; // offset: 134  (0x86)
    uint32_t cp_gfx_hqd_quantum; // offset: 135  (0x87)
    uint32_t cp_gfx_hqd_base; // offset: 136  (0x88)
    uint32_t cp_gfx_hqd_base_hi; // offset: 137  (0x89)
    uint32_t cp_gfx_hqd_rptr; // offset: 138  (0x8A)
    uint32_t cp_gfx_hqd_rptr_addr; // offset: 139  (0x8B)
    uint32_t cp_gfx_hqd_rptr_addr_hi; // offset: 140  (0x8C)
    uint32_t cp_rb_wptr_poll_addr_lo; // offset: 141  (0x8D)
    uint32_t cp_rb_wptr_poll_addr_hi; // offset: 142  (0x8E)
    uint32_t cp_rb_doorbell_control; // offset: 143  (0x8F)
    uint32_t cp_gfx_hqd_offset; // offset: 144  (0x90)
    uint32_t cp_gfx_hqd_cntl; // offset: 145  (0x91)
    uint32_t reserved_146; // offset: 146  (0x92)
    uint32_t reserved_147; // offset: 147  (0x93)
    uint32_t cp_gfx_hqd_csmd_rptr; // offset: 148  (0x94)
    uint32_t cp_gfx_hqd_wptr; // offset: 149  (0x95)
    uint32_t cp_gfx_hqd_wptr_hi; // offset: 150  (0x96)
    uint32_t reserved_151; // offset: 151  (0x97)
    uint32_t reserved_152; // offset: 152  (0x98)
    uint32_t reserved_153; // offset: 153  (0x99)
    uint32_t reserved_154; // offset: 154  (0x9A)
    uint32_t reserved_155; // offset: 155  (0x9B)
    uint32_t cp_gfx_hqd_mapped; // offset: 156  (0x9C)
    uint32_t cp_gfx_hqd_que_mgr_control; // offset: 157  (0x9D)
    uint32_t reserved_158; // offset: 158  (0x9E)
    uint32_t reserved_159; // offset: 159  (0x9F)
    uint32_t cp_gfx_hqd_hq_status0; // offset: 160  (0xA0)
    uint32_t cp_gfx_hqd_hq_control0; // offset: 161  (0xA1)
    uint32_t cp_gfx_mqd_control; // offset: 162  (0xA2)
    uint32_t reserved_163; // offset: 163  (0xA3)
    uint32_t reserved_164; // offset: 164  (0xA4)
    uint32_t reserved_165; // offset: 165  (0xA5)
    uint32_t reserved_166; // offset: 166  (0xA6)
    uint32_t reserved_167; // offset: 167  (0xA7)
    uint32_t reserved_168; // offset: 168  (0xA8)
    uint32_t reserved_169; // offset: 169  (0xA9)
    uint32_t reserved_170; // offset: 170  (0xAA)
    uint32_t reserved_171; // offset: 171  (0xAB)
    uint32_t reserved_172; // offset: 172  (0xAC)
    uint32_t reserved_173; // offset: 173  (0xAD)
    uint32_t reserved_174; // offset: 174  (0xAE)
    uint32_t reserved_175; // offset: 175  (0xAF)
    uint32_t reserved_176; // offset: 176  (0xB0)
    uint32_t reserved_177; // offset: 177  (0xB1)
    uint32_t reserved_178; // offset: 178  (0xB2)
    uint32_t reserved_179; // offset: 179  (0xB3)
    uint32_t reserved_180; // offset: 180  (0xB4)
    uint32_t reserved_181; // offset: 181  (0xB5)
    uint32_t reserved_182; // offset: 182  (0xB6)
    uint32_t reserved_183; // offset: 183  (0xB7)
    uint32_t reserved_184; // offset: 184  (0xB8)
    uint32_t reserved_185; // offset: 185  (0xB9)
    uint32_t reserved_186; // offset: 186  (0xBA)
    uint32_t reserved_187; // offset: 187  (0xBB)
    uint32_t reserved_188; // offset: 188  (0xBC)
    uint32_t reserved_189; // offset: 189  (0xBD)
    uint32_t reserved_190; // offset: 190  (0xBE)
    uint32_t reserved_191; // offset: 191  (0xBF)
    uint32_t reserved_192; // offset: 192  (0xC0)
    uint32_t reserved_193; // offset: 193  (0xC1)
    uint32_t reserved_194; // offset: 194  (0xC2)
    uint32_t reserved_195; // offset: 195  (0xC3)
    uint32_t reserved_196; // offset: 196  (0xC4)
    uint32_t reserved_197; // offset: 197  (0xC5)
    uint32_t reserved_198; // offset: 198  (0xC6)
    uint32_t reserved_199; // offset: 199  (0xC7)
    uint32_t reserved_200; // offset: 200  (0xC8)
    uint32_t reserved_201; // offset: 201  (0xC9)
    uint32_t reserved_202; // offset: 202  (0xCA)
    uint32_t reserved_203; // offset: 203  (0xCB)
    uint32_t reserved_204; // offset: 204  (0xCC)
    uint32_t reserved_205; // offset: 205  (0xCD)
    uint32_t reserved_206; // offset: 206  (0xCE)
    uint32_t reserved_207; // offset: 207  (0xCF)
    uint32_t reserved_208; // offset: 208  (0xD0)
    uint32_t reserved_209; // offset: 209  (0xD1)
    uint32_t reserved_210; // offset: 210  (0xD2)
    uint32_t reserved_211; // offset: 211  (0xD3)
    uint32_t reserved_212; // offset: 212  (0xD4)
    uint32_t reserved_213; // offset: 213  (0xD5)
    uint32_t reserved_214; // offset: 214  (0xD6)
    uint32_t reserved_215; // offset: 215  (0xD7)
    uint32_t reserved_216; // offset: 216  (0xD8)
    uint32_t reserved_217; // offset: 217  (0xD9)
    uint32_t reserved_218; // offset: 218  (0xDA)
    uint32_t reserved_219; // offset: 219  (0xDB)
    uint32_t reserved_220; // offset: 220  (0xDC)
    uint32_t reserved_221; // offset: 221  (0xDD)
    uint32_t reserved_222; // offset: 222  (0xDE)
    uint32_t reserved_223; // offset: 223  (0xDF)
    uint32_t reserved_224; // offset: 224  (0xE0)
    uint32_t reserved_225; // offset: 225  (0xE1)
    uint32_t reserved_226; // offset: 226  (0xE2)
    uint32_t reserved_227; // offset: 227  (0xE3)
    uint32_t reserved_228; // offset: 228  (0xE4)
    uint32_t reserved_229; // offset: 229  (0xE5)
    uint32_t reserved_230; // offset: 230  (0xE6)
    uint32_t reserved_231; // offset: 231  (0xE7)
    uint32_t reserved_232; // offset: 232  (0xE8)
    uint32_t reserved_233; // offset: 233  (0xE9)
    uint32_t reserved_234; // offset: 234  (0xEA)
    uint32_t reserved_235; // offset: 235  (0xEB)
    uint32_t reserved_236; // offset: 236  (0xEC)
    uint32_t reserved_237; // offset: 237  (0xED)
    uint32_t reserved_238; // offset: 238  (0xEE)
    uint32_t reserved_239; // offset: 239  (0xEF)
    uint32_t reserved_240; // offset: 240  (0xF0)
    uint32_t reserved_241; // offset: 241  (0xF1)
    uint32_t reserved_242; // offset: 242  (0xF2)
    uint32_t reserved_243; // offset: 243  (0xF3)
    uint32_t reserved_244; // offset: 244  (0xF4)
    uint32_t reserved_245; // offset: 245  (0xF5)
    uint32_t reserved_246; // offset: 246  (0xF6)
    uint32_t reserved_247; // offset: 247  (0xF7)
    uint32_t reserved_248; // offset: 248  (0xF8)
    uint32_t reserved_249; // offset: 249  (0xF9)
    uint32_t reserved_250; // offset: 250  (0xFA)
    uint32_t reserved_251; // offset: 251  (0xFB)
    uint32_t reserved_252; // offset: 252  (0xFC)
    uint32_t reserved_253; // offset: 253  (0xFD)
    uint32_t reserved_254; // offset: 254  (0xFE)
    uint32_t reserved_255; // offset: 255  (0xFF)
    uint32_t reserved_256; // offset: 256  (0x100)
    uint32_t reserved_257; // offset: 257  (0x101)
    uint32_t reserved_258; // offset: 258  (0x102)
    uint32_t reserved_259; // offset: 259  (0x103)
    uint32_t reserved_260; // offset: 260  (0x104)
    uint32_t reserved_261; // offset: 261  (0x105)
    uint32_t reserved_262; // offset: 262  (0x106)
    uint32_t reserved_263; // offset: 263  (0x107)
    uint32_t reserved_264; // offset: 264  (0x108)
    uint32_t reserved_265; // offset: 265  (0x109)
    uint32_t reserved_266; // offset: 266  (0x10A)
    uint32_t reserved_267; // offset: 267  (0x10B)
    uint32_t reserved_268; // offset: 268  (0x10C)
    uint32_t reserved_269; // offset: 269  (0x10D)
    uint32_t reserved_270; // offset: 270  (0x10E)
    uint32_t reserved_271; // offset: 271  (0x10F)
    uint32_t dfwx_flags; // offset: 272  (0x110)
    uint32_t dfwx_slot; // offset: 273  (0x111)
    uint32_t dfwx_client_data_addr_lo; // offset: 274  (0x112)
    uint32_t dfwx_client_data_addr_hi; // offset: 275  (0x113)
    uint32_t reserved_276; // offset: 276  (0x114)
    uint32_t reserved_277; // offset: 277  (0x115)
    uint32_t reserved_278; // offset: 278  (0x116)
    uint32_t reserved_279; // offset: 279  (0x117)
    uint32_t reserved_280; // offset: 280  (0x118)
    uint32_t reserved_281; // offset: 281  (0x119)
    uint32_t reserved_282; // offset: 282  (0x11A)
    uint32_t reserved_283; // offset: 283  (0x11B)
    uint32_t reserved_284; // offset: 284  (0x11C)
    uint32_t reserved_285; // offset: 285  (0x11D)
    uint32_t reserved_286; // offset: 286  (0x11E)
    uint32_t reserved_287; // offset: 287  (0x11F)
    uint32_t reserved_288; // offset: 288  (0x120)
    uint32_t reserved_289; // offset: 289  (0x121)
    uint32_t reserved_290; // offset: 290  (0x122)
    uint32_t reserved_291; // offset: 291  (0x123)
    uint32_t reserved_292; // offset: 292  (0x124)
    uint32_t reserved_293; // offset: 293  (0x125)
    uint32_t reserved_294; // offset: 294  (0x126)
    uint32_t reserved_295; // offset: 295  (0x127)
    uint32_t reserved_296; // offset: 296  (0x128)
    uint32_t reserved_297; // offset: 297  (0x129)
    uint32_t reserved_298; // offset: 298  (0x12A)
    uint32_t reserved_299; // offset: 299  (0x12B)
    uint32_t reserved_300; // offset: 300  (0x12C)
    uint32_t reserved_301; // offset: 301  (0x12D)
    uint32_t reserved_302; // offset: 302  (0x12E)
    uint32_t reserved_303; // offset: 303  (0x12F)
    uint32_t reserved_304; // offset: 304  (0x130)
    uint32_t reserved_305; // offset: 305  (0x131)
    uint32_t reserved_306; // offset: 306  (0x132)
    uint32_t reserved_307; // offset: 307  (0x133)
    uint32_t reserved_308; // offset: 308  (0x134)
    uint32_t reserved_309; // offset: 309  (0x135)
    uint32_t reserved_310; // offset: 310  (0x136)
    uint32_t reserved_311; // offset: 311  (0x137)
    uint32_t reserved_312; // offset: 312  (0x138)
    uint32_t reserved_313; // offset: 313  (0x139)
    uint32_t reserved_314; // offset: 314  (0x13A)
    uint32_t reserved_315; // offset: 315  (0x13B)
    uint32_t reserved_316; // offset: 316  (0x13C)
    uint32_t reserved_317; // offset: 317  (0x13D)
    uint32_t reserved_318; // offset: 318  (0x13E)
    uint32_t reserved_319; // offset: 319  (0x13F)
    uint32_t reserved_320; // offset: 320  (0x140)
    uint32_t reserved_321; // offset: 321  (0x141)
    uint32_t reserved_322; // offset: 322  (0x142)
    uint32_t reserved_323; // offset: 323  (0x143)
    uint32_t reserved_324; // offset: 324  (0x144)
    uint32_t reserved_325; // offset: 325  (0x145)
    uint32_t reserved_326; // offset: 326  (0x146)
    uint32_t reserved_327; // offset: 327  (0x147)
    uint32_t reserved_328; // offset: 328  (0x148)
    uint32_t reserved_329; // offset: 329  (0x149)
    uint32_t reserved_330; // offset: 330  (0x14A)
    uint32_t reserved_331; // offset: 331  (0x14B)
    uint32_t reserved_332; // offset: 332  (0x14C)
    uint32_t reserved_333; // offset: 333  (0x14D)
    uint32_t reserved_334; // offset: 334  (0x14E)
    uint32_t reserved_335; // offset: 335  (0x14F)
    uint32_t reserved_336; // offset: 336  (0x150)
    uint32_t reserved_337; // offset: 337  (0x151)
    uint32_t reserved_338; // offset: 338  (0x152)
    uint32_t reserved_339; // offset: 339  (0x153)
    uint32_t reserved_340; // offset: 340  (0x154)
    uint32_t reserved_341; // offset: 341  (0x155)
    uint32_t reserved_342; // offset: 342  (0x156)
    uint32_t reserved_343; // offset: 343  (0x157)
    uint32_t reserved_344; // offset: 344  (0x158)
    uint32_t reserved_345; // offset: 345  (0x159)
    uint32_t reserved_346; // offset: 346  (0x15A)
    uint32_t reserved_347; // offset: 347  (0x15B)
    uint32_t reserved_348; // offset: 348  (0x15C)
    uint32_t reserved_349; // offset: 349  (0x15D)
    uint32_t reserved_350; // offset: 350  (0x15E)
    uint32_t reserved_351; // offset: 351  (0x15F)
    uint32_t reserved_352; // offset: 352  (0x160)
    uint32_t reserved_353; // offset: 353  (0x161)
    uint32_t reserved_354; // offset: 354  (0x162)
    uint32_t reserved_355; // offset: 355  (0x163)
    uint32_t reserved_356; // offset: 356  (0x164)
    uint32_t reserved_357; // offset: 357  (0x165)
    uint32_t reserved_358; // offset: 358  (0x166)
    uint32_t reserved_359; // offset: 359  (0x167)
    uint32_t reserved_360; // offset: 360  (0x168)
    uint32_t reserved_361; // offset: 361  (0x169)
    uint32_t reserved_362; // offset: 362  (0x16A)
    uint32_t reserved_363; // offset: 363  (0x16B)
    uint32_t reserved_364; // offset: 364  (0x16C)
    uint32_t reserved_365; // offset: 365  (0x16D)
    uint32_t reserved_366; // offset: 366  (0x16E)
    uint32_t reserved_367; // offset: 367  (0x16F)
    uint32_t reserved_368; // offset: 368  (0x170)
    uint32_t reserved_369; // offset: 369  (0x171)
    uint32_t reserved_370; // offset: 370  (0x172)
    uint32_t reserved_371; // offset: 371  (0x173)
    uint32_t reserved_372; // offset: 372  (0x174)
    uint32_t reserved_373; // offset: 373  (0x175)
    uint32_t reserved_374; // offset: 374  (0x176)
    uint32_t reserved_375; // offset: 375  (0x177)
    uint32_t reserved_376; // offset: 376  (0x178)
    uint32_t reserved_377; // offset: 377  (0x179)
    uint32_t reserved_378; // offset: 378  (0x17A)
    uint32_t reserved_379; // offset: 379  (0x17B)
    uint32_t reserved_380; // offset: 380  (0x17C)
    uint32_t reserved_381; // offset: 381  (0x17D)
    uint32_t reserved_382; // offset: 382  (0x17E)
    uint32_t reserved_383; // offset: 383  (0x17F)
    uint32_t reserved_384; // offset: 384  (0x180)
    uint32_t reserved_385; // offset: 385  (0x181)
    uint32_t reserved_386; // offset: 386  (0x182)
    uint32_t reserved_387; // offset: 387  (0x183)
    uint32_t reserved_388; // offset: 388  (0x184)
    uint32_t reserved_389; // offset: 389  (0x185)
    uint32_t reserved_390; // offset: 390  (0x186)
    uint32_t reserved_391; // offset: 391  (0x187)
    uint32_t reserved_392; // offset: 392  (0x188)
    uint32_t reserved_393; // offset: 393  (0x189)
    uint32_t reserved_394; // offset: 394  (0x18A)
    uint32_t reserved_395; // offset: 395  (0x18B)
    uint32_t reserved_396; // offset: 396  (0x18C)
    uint32_t reserved_397; // offset: 397  (0x18D)
    uint32_t reserved_398; // offset: 398  (0x18E)
    uint32_t reserved_399; // offset: 399  (0x18F)
    uint32_t reserved_400; // offset: 400  (0x190)
    uint32_t reserved_401; // offset: 401  (0x191)
    uint32_t reserved_402; // offset: 402  (0x192)
    uint32_t reserved_403; // offset: 403  (0x193)
    uint32_t reserved_404; // offset: 404  (0x194)
    uint32_t reserved_405; // offset: 405  (0x195)
    uint32_t reserved_406; // offset: 406  (0x196)
    uint32_t reserved_407; // offset: 407  (0x197)
    uint32_t reserved_408; // offset: 408  (0x198)
    uint32_t reserved_409; // offset: 409  (0x199)
    uint32_t reserved_410; // offset: 410  (0x19A)
    uint32_t reserved_411; // offset: 411  (0x19B)
    uint32_t reserved_412; // offset: 412  (0x19C)
    uint32_t reserved_413; // offset: 413  (0x19D)
    uint32_t reserved_414; // offset: 414  (0x19E)
    uint32_t reserved_415; // offset: 415  (0x19F)
    uint32_t reserved_416; // offset: 416  (0x1A0)
    uint32_t reserved_417; // offset: 417  (0x1A1)
    uint32_t reserved_418; // offset: 418  (0x1A2)
    uint32_t reserved_419; // offset: 419  (0x1A3)
    uint32_t reserved_420; // offset: 420  (0x1A4)
    uint32_t reserved_421; // offset: 421  (0x1A5)
    uint32_t reserved_422; // offset: 422  (0x1A6)
    uint32_t reserved_423; // offset: 423  (0x1A7)
    uint32_t reserved_424; // offset: 424  (0x1A8)
    uint32_t reserved_425; // offset: 425  (0x1A9)
    uint32_t reserved_426; // offset: 426  (0x1AA)
    uint32_t reserved_427; // offset: 427  (0x1AB)
    uint32_t reserved_428; // offset: 428  (0x1AC)
    uint32_t reserved_429; // offset: 429  (0x1AD)
    uint32_t reserved_430; // offset: 430  (0x1AE)
    uint32_t reserved_431; // offset: 431  (0x1AF)
    uint32_t reserved_432; // offset: 432  (0x1B0)
    uint32_t reserved_433; // offset: 433  (0x1B1)
    uint32_t reserved_434; // offset: 434  (0x1B2)
    uint32_t reserved_435; // offset: 435  (0x1B3)
    uint32_t reserved_436; // offset: 436  (0x1B4)
    uint32_t reserved_437; // offset: 437  (0x1B5)
    uint32_t reserved_438; // offset: 438  (0x1B6)
    uint32_t reserved_439; // offset: 439  (0x1B7)
    uint32_t reserved_440; // offset: 440  (0x1B8)
    uint32_t reserved_441; // offset: 441  (0x1B9)
    uint32_t reserved_442; // offset: 442  (0x1BA)
    uint32_t reserved_443; // offset: 443  (0x1BB)
    uint32_t reserved_444; // offset: 444  (0x1BC)
    uint32_t reserved_445; // offset: 445  (0x1BD)
    uint32_t reserved_446; // offset: 446  (0x1BE)
    uint32_t reserved_447; // offset: 447  (0x1BF)
    uint32_t reserved_448; // offset: 448  (0x1C0)
    uint32_t reserved_449; // offset: 449  (0x1C1)
    uint32_t reserved_450; // offset: 450  (0x1C2)
    uint32_t reserved_451; // offset: 451  (0x1C3)
    uint32_t reserved_452; // offset: 452  (0x1C4)
    uint32_t reserved_453; // offset: 453  (0x1C5)
    uint32_t reserved_454; // offset: 454  (0x1C6)
    uint32_t reserved_455; // offset: 455  (0x1C7)
    uint32_t reserved_456; // offset: 456  (0x1C8)
    uint32_t reserved_457; // offset: 457  (0x1C9)
    uint32_t reserved_458; // offset: 458  (0x1CA)
    uint32_t reserved_459; // offset: 459  (0x1CB)
    uint32_t reserved_460; // offset: 460  (0x1CC)
    uint32_t reserved_461; // offset: 461  (0x1CD)
    uint32_t reserved_462; // offset: 462  (0x1CE)
    uint32_t reserved_463; // offset: 463  (0x1CF)
    uint32_t reserved_464; // offset: 464  (0x1D0)
    uint32_t reserved_465; // offset: 465  (0x1D1)
    uint32_t reserved_466; // offset: 466  (0x1D2)
    uint32_t reserved_467; // offset: 467  (0x1D3)
    uint32_t reserved_468; // offset: 468  (0x1D4)
    uint32_t reserved_469; // offset: 469  (0x1D5)
    uint32_t reserved_470; // offset: 470  (0x1D6)
    uint32_t reserved_471; // offset: 471  (0x1D7)
    uint32_t reserved_472; // offset: 472  (0x1D8)
    uint32_t reserved_473; // offset: 473  (0x1D9)
    uint32_t reserved_474; // offset: 474  (0x1DA)
    uint32_t reserved_475; // offset: 475  (0x1DB)
    uint32_t reserved_476; // offset: 476  (0x1DC)
    uint32_t reserved_477; // offset: 477  (0x1DD)
    uint32_t reserved_478; // offset: 478  (0x1DE)
    uint32_t reserved_479; // offset: 479  (0x1DF)
    uint32_t reserved_480; // offset: 480  (0x1E0)
    uint32_t reserved_481; // offset: 481  (0x1E1)
    uint32_t reserved_482; // offset: 482  (0x1E2)
    uint32_t reserved_483; // offset: 483  (0x1E3)
    uint32_t reserved_484; // offset: 484  (0x1E4)
    uint32_t reserved_485; // offset: 485  (0x1E5)
    uint32_t reserved_486; // offset: 486  (0x1E6)
    uint32_t reserved_487; // offset: 487  (0x1E7)
    uint32_t reserved_488; // offset: 488  (0x1E8)
    uint32_t reserved_489; // offset: 489  (0x1E9)
    uint32_t reserved_490; // offset: 490  (0x1EA)
    uint32_t reserved_491; // offset: 491  (0x1EB)
    uint32_t reserved_492; // offset: 492  (0x1EC)
    uint32_t reserved_493; // offset: 493  (0x1ED)
    uint32_t reserved_494; // offset: 494  (0x1EE)
    uint32_t reserved_495; // offset: 495  (0x1EF)
    uint32_t reserved_496; // offset: 496  (0x1F0)
    uint32_t reserved_497; // offset: 497  (0x1F1)
    uint32_t reserved_498; // offset: 498  (0x1F2)
    uint32_t reserved_499; // offset: 499  (0x1F3)
    uint32_t reserved_500; // offset: 500  (0x1F4)
    uint32_t reserved_501; // offset: 501  (0x1F5)
    uint32_t reserved_502; // offset: 502  (0x1F6)
    uint32_t reserved_503; // offset: 503  (0x1F7)
    uint32_t reserved_504; // offset: 504  (0x1F8)
    uint32_t reserved_505; // offset: 505  (0x1F9)
    uint32_t reserved_506; // offset: 506  (0x1FA)
    uint32_t reserved_507; // offset: 507  (0x1FB)
    uint32_t reserved_508; // offset: 508  (0x1FC)
    uint32_t reserved_509; // offset: 509  (0x1FD)
    uint32_t fence_address_lo; // offset: 510  (0x1FE)
    uint32_t fence_address_hi; // offset: 511  (0x1FF)
};

struct v12_compute_mqd {
    uint32_t header; // offset: 0  (0x0)
    uint32_t compute_dispatch_initiator; // offset: 1  (0x1)
    uint32_t compute_dim_x; // offset: 2  (0x2)
    uint32_t compute_dim_y; // offset: 3  (0x3)
    uint32_t compute_dim_z; // offset: 4  (0x4)
    uint32_t compute_start_x; // offset: 5  (0x5)
    uint32_t compute_start_y; // offset: 6  (0x6)
    uint32_t compute_start_z; // offset: 7  (0x7)
    uint32_t compute_num_thread_x; // offset: 8  (0x8)
    uint32_t compute_num_thread_y; // offset: 9  (0x9)
    uint32_t compute_num_thread_z; // offset: 10  (0xA)
    uint32_t compute_pipelinestat_enable; // offset: 11  (0xB)
    uint32_t compute_perfcount_enable; // offset: 12  (0xC)
    uint32_t compute_pgm_lo; // offset: 13  (0xD)
    uint32_t compute_pgm_hi; // offset: 14  (0xE)
    uint32_t compute_dispatch_pkt_addr_lo; // offset: 15  (0xF)
    uint32_t compute_dispatch_pkt_addr_hi; // offset: 16  (0x10)
    uint32_t compute_dispatch_scratch_base_lo; // offset: 17  (0x11)
    uint32_t compute_dispatch_scratch_base_hi; // offset: 18  (0x12)
    uint32_t compute_pgm_rsrc1; // offset: 19  (0x13)
    uint32_t compute_pgm_rsrc2; // offset: 20  (0x14)
    uint32_t compute_vmid; // offset: 21  (0x15)
    uint32_t compute_resource_limits; // offset: 22  (0x16)
    uint32_t compute_static_thread_mgmt_se0; // offset: 23  (0x17)
    uint32_t compute_static_thread_mgmt_se1; // offset: 24  (0x18)
    uint32_t compute_tmpring_size; // offset: 25  (0x19)
    uint32_t compute_static_thread_mgmt_se2; // offset: 26  (0x1A)
    uint32_t compute_static_thread_mgmt_se3; // offset: 27  (0x1B)
    uint32_t compute_restart_x; // offset: 28  (0x1C)
    uint32_t compute_restart_y; // offset: 29  (0x1D)
    uint32_t compute_restart_z; // offset: 30  (0x1E)
    uint32_t compute_thread_trace_enable; // offset: 31  (0x1F)
    uint32_t compute_misc_reserved; // offset: 32  (0x20)
    uint32_t compute_dispatch_id; // offset: 33  (0x21)
    uint32_t compute_threadgroup_id; // offset: 34  (0x22)
    uint32_t compute_req_ctrl; // offset: 35  (0x23)
    uint32_t reserved_36; // offset: 36  (0x24)
    uint32_t compute_user_accum_0; // offset: 37  (0x25)
    uint32_t compute_user_accum_1; // offset: 38  (0x26)
    uint32_t compute_user_accum_2; // offset: 39  (0x27)
    uint32_t compute_user_accum_3; // offset: 40  (0x28)
    uint32_t compute_pgm_rsrc3; // offset: 41  (0x29)
    uint32_t compute_ddid_index; // offset: 42  (0x2A)
    uint32_t compute_shader_chksum; // offset: 43  (0x2B)
    uint32_t compute_static_thread_mgmt_se4; // offset: 44  (0x2C)
    uint32_t compute_static_thread_mgmt_se5; // offset: 45  (0x2D)
    uint32_t compute_static_thread_mgmt_se6; // offset: 46  (0x2E)
    uint32_t compute_static_thread_mgmt_se7; // offset: 47  (0x2F)
    uint32_t compute_dispatch_interleave; // offset: 48  (0x30)
    uint32_t compute_relaunch; // offset: 49  (0x31)
    uint32_t compute_wave_restore_addr_lo; // offset: 50  (0x32)
    uint32_t compute_wave_restore_addr_hi; // offset: 51  (0x33)
    uint32_t compute_wave_restore_control; // offset: 52  (0x34)
    uint32_t reserved_53; // offset: 53  (0x35)
    uint32_t reserved_54; // offset: 54  (0x36)
    uint32_t reserved_55; // offset: 55  (0x37)
    uint32_t reserved_56; // offset: 56  (0x38)
    uint32_t reserved_57; // offset: 57  (0x39)
    uint32_t reserved_58; // offset: 58  (0x3A)
    uint32_t compute_static_thread_mgmt_se8; // offset: 59  (0x3B)
    uint32_t reserved_60; // offset: 60  (0x3C)
    uint32_t reserved_61; // offset: 61  (0x3D)
    uint32_t reserved_62; // offset: 62  (0x3E)
    uint32_t reserved_63; // offset: 63  (0x3F)
    uint32_t reserved_64; // offset: 64  (0x40)
    uint32_t compute_user_data_0; // offset: 65  (0x41)
    uint32_t compute_user_data_1; // offset: 66  (0x42)
    uint32_t compute_user_data_2; // offset: 67  (0x43)
    uint32_t compute_user_data_3; // offset: 68  (0x44)
    uint32_t compute_user_data_4; // offset: 69  (0x45)
    uint32_t compute_user_data_5; // offset: 70  (0x46)
    uint32_t compute_user_data_6; // offset: 71  (0x47)
    uint32_t compute_user_data_7; // offset: 72  (0x48)
    uint32_t compute_user_data_8; // offset: 73  (0x49)
    uint32_t compute_user_data_9; // offset: 74  (0x4A)
    uint32_t compute_user_data_10; // offset: 75  (0x4B)
    uint32_t compute_user_data_11; // offset: 76  (0x4C)
    uint32_t compute_user_data_12; // offset: 77  (0x4D)
    uint32_t compute_user_data_13; // offset: 78  (0x4E)
    uint32_t compute_user_data_14; // offset: 79  (0x4F)
    uint32_t compute_user_data_15; // offset: 80  (0x50)
    uint32_t cp_compute_csinvoc_count_lo; // offset: 81  (0x51)
    uint32_t cp_compute_csinvoc_count_hi; // offset: 82  (0x52)
    uint32_t reserved_83; // offset: 83  (0x53)
    uint32_t reserved_84; // offset: 84  (0x54)
    uint32_t reserved_85; // offset: 85  (0x55)
    uint32_t cp_mqd_query_time_lo; // offset: 86  (0x56)
    uint32_t cp_mqd_query_time_hi; // offset: 87  (0x57)
    uint32_t cp_mqd_connect_start_time_lo; // offset: 88  (0x58)
    uint32_t cp_mqd_connect_start_time_hi; // offset: 89  (0x59)
    uint32_t cp_mqd_connect_end_time_lo; // offset: 90  (0x5A)
    uint32_t cp_mqd_connect_end_time_hi; // offset: 91  (0x5B)
    uint32_t cp_mqd_connect_end_wf_count; // offset: 92  (0x5C)
    uint32_t cp_mqd_connect_end_pq_rptr; // offset: 93  (0x5D)
    uint32_t cp_mqd_connect_end_pq_wptr; // offset: 94  (0x5E)
    uint32_t cp_mqd_connect_end_ib_rptr; // offset: 95  (0x5F)
    uint32_t cp_mqd_readindex_lo; // offset: 96  (0x60)
    uint32_t cp_mqd_readindex_hi; // offset: 97  (0x61)
    uint32_t cp_mqd_save_start_time_lo; // offset: 98  (0x62)
    uint32_t cp_mqd_save_start_time_hi; // offset: 99  (0x63)
    uint32_t cp_mqd_save_end_time_lo; // offset: 100  (0x64)
    uint32_t cp_mqd_save_end_time_hi; // offset: 101  (0x65)
    uint32_t cp_mqd_restore_start_time_lo; // offset: 102  (0x66)
    uint32_t cp_mqd_restore_start_time_hi; // offset: 103  (0x67)
    uint32_t cp_mqd_restore_end_time_lo; // offset: 104  (0x68)
    uint32_t cp_mqd_restore_end_time_hi; // offset: 105  (0x69)
    uint32_t disable_queue; // offset: 106  (0x6A)
    uint32_t reserved_107; // offset: 107  (0x6B)
    uint32_t reserved_108; // offset: 108  (0x6C)
    uint32_t reserved_109; // offset: 109  (0x6D)
    uint32_t reserved_110; // offset: 110  (0x6E)
    uint32_t reserved_111; // offset: 111  (0x6F)
    uint32_t reserved_112; // offset: 112  (0x70)
    uint32_t reserved_113; // offset: 113  (0x71)
    uint32_t cp_pq_exe_status_lo; // offset: 114  (0x72)
    uint32_t cp_pq_exe_status_hi; // offset: 115  (0x73)
    uint32_t cp_packet_id_lo; // offset: 116  (0x74)
    uint32_t cp_packet_id_hi; // offset: 117  (0x75)
    uint32_t cp_packet_exe_status_lo; // offset: 118  (0x76)
    uint32_t cp_packet_exe_status_hi; // offset: 119  (0x77)
    uint32_t reserved_120; // offset: 120  (0x78)
    uint32_t reserved_121; // offset: 121  (0x79)
    uint32_t reserved_122; // offset: 122  (0x7A)
    uint32_t reserved_123; // offset: 123  (0x7B)
    uint32_t ctx_save_base_addr_lo; // offset: 124  (0x7C)
    uint32_t ctx_save_base_addr_hi; // offset: 125  (0x7D)
    uint32_t reserved_126; // offset: 126  (0x7E)
    uint32_t reserved_127; // offset: 127  (0x7F)
    uint32_t cp_mqd_base_addr_lo; // offset: 128  (0x80)
    uint32_t cp_mqd_base_addr_hi; // offset: 129  (0x81)
    uint32_t cp_hqd_active; // offset: 130  (0x82)
    uint32_t cp_hqd_vmid; // offset: 131  (0x83)
    uint32_t cp_hqd_persistent_state; // offset: 132  (0x84)
    uint32_t cp_hqd_pipe_priority; // offset: 133  (0x85)
    uint32_t cp_hqd_queue_priority; // offset: 134  (0x86)
    uint32_t cp_hqd_quantum; // offset: 135  (0x87)
    uint32_t cp_hqd_pq_base_lo; // offset: 136  (0x88)
    uint32_t cp_hqd_pq_base_hi; // offset: 137  (0x89)
    uint32_t cp_hqd_pq_rptr; // offset: 138  (0x8A)
    uint32_t cp_hqd_pq_rptr_report_addr_lo; // offset: 139  (0x8B)
    uint32_t cp_hqd_pq_rptr_report_addr_hi; // offset: 140  (0x8C)
    uint32_t cp_hqd_pq_wptr_poll_addr_lo; // offset: 141  (0x8D)
    uint32_t cp_hqd_pq_wptr_poll_addr_hi; // offset: 142  (0x8E)
    uint32_t cp_hqd_pq_doorbell_control; // offset: 143  (0x8F)
    uint32_t reserved_144; // offset: 144  (0x90)
    uint32_t cp_hqd_pq_control; // offset: 145  (0x91)
    uint32_t cp_hqd_ib_base_addr_lo; // offset: 146  (0x92)
    uint32_t cp_hqd_ib_base_addr_hi; // offset: 147  (0x93)
    uint32_t cp_hqd_ib_rptr; // offset: 148  (0x94)
    uint32_t cp_hqd_ib_control; // offset: 149  (0x95)
    uint32_t cp_hqd_iq_timer; // offset: 150  (0x96)
    uint32_t cp_hqd_iq_rptr; // offset: 151  (0x97)
    uint32_t cp_hqd_dequeue_request; // offset: 152  (0x98)
    uint32_t cp_hqd_dma_offload; // offset: 153  (0x99)
    uint32_t cp_hqd_sema_cmd; // offset: 154  (0x9A)
    uint32_t cp_hqd_msg_type; // offset: 155  (0x9B)
    uint32_t cp_hqd_atomic0_preop_lo; // offset: 156  (0x9C)
    uint32_t cp_hqd_atomic0_preop_hi; // offset: 157  (0x9D)
    uint32_t cp_hqd_atomic1_preop_lo; // offset: 158  (0x9E)
    uint32_t cp_hqd_atomic1_preop_hi; // offset: 159  (0x9F)
    uint32_t cp_hqd_hq_status0; // offset: 160  (0xA0)
    uint32_t cp_hqd_hq_control0; // offset: 161  (0xA1)
    uint32_t cp_mqd_control; // offset: 162  (0xA2)
    uint32_t cp_hqd_hq_status1; // offset: 163  (0xA3)
    uint32_t cp_hqd_hq_control1; // offset: 164  (0xA4)
    uint32_t cp_hqd_eop_base_addr_lo; // offset: 165  (0xA5)
    uint32_t cp_hqd_eop_base_addr_hi; // offset: 166  (0xA6)
    uint32_t cp_hqd_eop_control; // offset: 167  (0xA7)
    uint32_t cp_hqd_eop_rptr; // offset: 168  (0xA8)
    uint32_t cp_hqd_eop_wptr; // offset: 169  (0xA9)
    uint32_t cp_hqd_eop_done_events; // offset: 170  (0xAA)
    uint32_t cp_hqd_ctx_save_base_addr_lo; // offset: 171  (0xAB)
    uint32_t cp_hqd_ctx_save_base_addr_hi; // offset: 172  (0xAC)
    uint32_t cp_hqd_ctx_save_control; // offset: 173  (0xAD)
    uint32_t cp_hqd_cntl_stack_offset; // offset: 174  (0xAE)
    uint32_t cp_hqd_cntl_stack_size; // offset: 175  (0xAF)
    uint32_t cp_hqd_wg_state_offset; // offset: 176  (0xB0)
    uint32_t cp_hqd_ctx_save_size; // offset: 177  (0xB1)
    uint32_t reserved_178; // offset: 178  (0xB2)
    uint32_t cp_hqd_error; // offset: 179  (0xB3)
    uint32_t cp_hqd_eop_wptr_mem; // offset: 180  (0xB4)
    uint32_t cp_hqd_aql_control; // offset: 181  (0xB5)
    uint32_t cp_hqd_pq_wptr_lo; // offset: 182  (0xB6)
    uint32_t cp_hqd_pq_wptr_hi; // offset: 183  (0xB7)
    uint32_t reserved_184; // offset: 184  (0xB8)
    uint32_t reserved_185; // offset: 185  (0xB9)
    uint32_t reserved_186; // offset: 186  (0xBA)
    uint32_t reserved_187; // offset: 187  (0xBB)
    uint32_t reserved_188; // offset: 188  (0xBC)
    uint32_t reserved_189; // offset: 189  (0xBD)
    uint32_t reserved_190; // offset: 190  (0xBE)
    uint32_t reserved_191; // offset: 191  (0xBF)
    uint32_t iqtimer_pkt_header; // offset: 192  (0xC0)
    uint32_t iqtimer_pkt_dw0; // offset: 193  (0xC1)
    uint32_t iqtimer_pkt_dw1; // offset: 194  (0xC2)
    uint32_t iqtimer_pkt_dw2; // offset: 195  (0xC3)
    uint32_t iqtimer_pkt_dw3; // offset: 196  (0xC4)
    uint32_t iqtimer_pkt_dw4; // offset: 197  (0xC5)
    uint32_t iqtimer_pkt_dw5; // offset: 198  (0xC6)
    uint32_t iqtimer_pkt_dw6; // offset: 199  (0xC7)
    uint32_t iqtimer_pkt_dw7; // offset: 200  (0xC8)
    uint32_t iqtimer_pkt_dw8; // offset: 201  (0xC9)
    uint32_t iqtimer_pkt_dw9; // offset: 202  (0xCA)
    uint32_t iqtimer_pkt_dw10; // offset: 203  (0xCB)
    uint32_t iqtimer_pkt_dw11; // offset: 204  (0xCC)
    uint32_t iqtimer_pkt_dw12; // offset: 205  (0xCD)
    uint32_t iqtimer_pkt_dw13; // offset: 206  (0xCE)
    uint32_t iqtimer_pkt_dw14; // offset: 207  (0xCF)
    uint32_t iqtimer_pkt_dw15; // offset: 208  (0xD0)
    uint32_t iqtimer_pkt_dw16; // offset: 209  (0xD1)
    uint32_t iqtimer_pkt_dw17; // offset: 210  (0xD2)
    uint32_t iqtimer_pkt_dw18; // offset: 211  (0xD3)
    uint32_t iqtimer_pkt_dw19; // offset: 212  (0xD4)
    uint32_t iqtimer_pkt_dw20; // offset: 213  (0xD5)
    uint32_t iqtimer_pkt_dw21; // offset: 214  (0xD6)
    uint32_t iqtimer_pkt_dw22; // offset: 215  (0xD7)
    uint32_t iqtimer_pkt_dw23; // offset: 216  (0xD8)
    uint32_t iqtimer_pkt_dw24; // offset: 217  (0xD9)
    uint32_t iqtimer_pkt_dw25; // offset: 218  (0xDA)
    uint32_t iqtimer_pkt_dw26; // offset: 219  (0xDB)
    uint32_t iqtimer_pkt_dw27; // offset: 220  (0xDC)
    uint32_t iqtimer_pkt_dw28; // offset: 221  (0xDD)
    uint32_t iqtimer_pkt_dw29; // offset: 222  (0xDE)
    uint32_t iqtimer_pkt_dw30; // offset: 223  (0xDF)
    uint32_t iqtimer_pkt_dw31; // offset: 224  (0xE0)
    uint32_t reserved_225; // offset: 225  (0xE1)
    uint32_t reserved_226; // offset: 226  (0xE2)
    uint32_t reserved_227; // offset: 227  (0xE3)
    uint32_t set_resources_header; // offset: 228  (0xE4)
    uint32_t set_resources_dw1; // offset: 229  (0xE5)
    uint32_t set_resources_dw2; // offset: 230  (0xE6)
    uint32_t set_resources_dw3; // offset: 231  (0xE7)
    uint32_t set_resources_dw4; // offset: 232  (0xE8)
    uint32_t set_resources_dw5; // offset: 233  (0xE9)
    uint32_t set_resources_dw6; // offset: 234  (0xEA)
    uint32_t set_resources_dw7; // offset: 235  (0xEB)
    uint32_t reserved_236; // offset: 236  (0xEC)
    uint32_t reserved_237; // offset: 237  (0xED)
    uint32_t reserved_238; // offset: 238  (0xEE)
    uint32_t reserved_239; // offset: 239  (0xEF)
    uint32_t queue_doorbell_id0; // offset: 240  (0xF0)
    uint32_t queue_doorbell_id1; // offset: 241  (0xF1)
    uint32_t queue_doorbell_id2; // offset: 242  (0xF2)
    uint32_t queue_doorbell_id3; // offset: 243  (0xF3)
    uint32_t queue_doorbell_id4; // offset: 244  (0xF4)
    uint32_t queue_doorbell_id5; // offset: 245  (0xF5)
    uint32_t queue_doorbell_id6; // offset: 246  (0xF6)
    uint32_t queue_doorbell_id7; // offset: 247  (0xF7)
    uint32_t queue_doorbell_id8; // offset: 248  (0xF8)
    uint32_t queue_doorbell_id9; // offset: 249  (0xF9)
    uint32_t queue_doorbell_id10; // offset: 250  (0xFA)
    uint32_t queue_doorbell_id11; // offset: 251  (0xFB)
    uint32_t queue_doorbell_id12; // offset: 252  (0xFC)
    uint32_t queue_doorbell_id13; // offset: 253  (0xFD)
    uint32_t queue_doorbell_id14; // offset: 254  (0xFE)
    uint32_t queue_doorbell_id15; // offset: 255  (0xFF)
    uint32_t control_buf_addr_lo; // offset: 256  (0x100)
    uint32_t control_buf_addr_hi; // offset: 257  (0x101)
    uint32_t control_buf_wptr_lo; // offset: 258  (0x102)
    uint32_t control_buf_wptr_hi; // offset: 259  (0x103)
    uint32_t control_buf_dptr_lo; // offset: 260  (0x104)
    uint32_t control_buf_dptr_hi; // offset: 261  (0x105)
    uint32_t control_buf_num_entries; // offset: 262  (0x106)
    uint32_t draw_ring_addr_lo; // offset: 263  (0x107)
    uint32_t draw_ring_addr_hi; // offset: 264  (0x108)
    uint32_t reserved_265; // offset: 265  (0x109)
    uint32_t reserved_266; // offset: 266  (0x10A)
    uint32_t reserved_267; // offset: 267  (0x10B)
    uint32_t reserved_268; // offset: 268  (0x10C)
    uint32_t reserved_269; // offset: 269  (0x10D)
    uint32_t reserved_270; // offset: 270  (0x10E)
    uint32_t reserved_271; // offset: 271  (0x10F)
    uint32_t dfwx_flags; // offset: 272  (0x110)
    uint32_t dfwx_slot; // offset: 273  (0x111)
    uint32_t dfwx_client_data_addr_lo; // offset: 274  (0x112)
    uint32_t dfwx_client_data_addr_hi; // offset: 275  (0x113)
    uint32_t reserved_276; // offset: 276  (0x114)
    uint32_t reserved_277; // offset: 277  (0x115)
    uint32_t reserved_278; // offset: 278  (0x116)
    uint32_t reserved_279; // offset: 279  (0x117)
    uint32_t reserved_280; // offset: 280  (0x118)
    uint32_t reserved_281; // offset: 281  (0x119)
    uint32_t reserved_282; // offset: 282  (0x11A)
    uint32_t reserved_283; // offset: 283  (0x11B)
    uint32_t reserved_284; // offset: 284  (0x11C)
    uint32_t reserved_285; // offset: 285  (0x11D)
    uint32_t reserved_286; // offset: 286  (0x11E)
    uint32_t reserved_287; // offset: 287  (0x11F)
    uint32_t reserved_288; // offset: 288  (0x120)
    uint32_t reserved_289; // offset: 289  (0x121)
    uint32_t reserved_290; // offset: 290  (0x122)
    uint32_t reserved_291; // offset: 291  (0x123)
    uint32_t reserved_292; // offset: 292  (0x124)
    uint32_t reserved_293; // offset: 293  (0x125)
    uint32_t reserved_294; // offset: 294  (0x126)
    uint32_t reserved_295; // offset: 295  (0x127)
    uint32_t reserved_296; // offset: 296  (0x128)
    uint32_t reserved_297; // offset: 297  (0x129)
    uint32_t reserved_298; // offset: 298  (0x12A)
    uint32_t reserved_299; // offset: 299  (0x12B)
    uint32_t reserved_300; // offset: 300  (0x12C)
    uint32_t reserved_301; // offset: 301  (0x12D)
    uint32_t reserved_302; // offset: 302  (0x12E)
    uint32_t reserved_303; // offset: 303  (0x12F)
    uint32_t reserved_304; // offset: 304  (0x130)
    uint32_t reserved_305; // offset: 305  (0x131)
    uint32_t reserved_306; // offset: 306  (0x132)
    uint32_t reserved_307; // offset: 307  (0x133)
    uint32_t reserved_308; // offset: 308  (0x134)
    uint32_t reserved_309; // offset: 309  (0x135)
    uint32_t reserved_310; // offset: 310  (0x136)
    uint32_t reserved_311; // offset: 311  (0x137)
    uint32_t reserved_312; // offset: 312  (0x138)
    uint32_t reserved_313; // offset: 313  (0x139)
    uint32_t reserved_314; // offset: 314  (0x13A)
    uint32_t reserved_315; // offset: 315  (0x13B)
    uint32_t reserved_316; // offset: 316  (0x13C)
    uint32_t reserved_317; // offset: 317  (0x13D)
    uint32_t reserved_318; // offset: 318  (0x13E)
    uint32_t reserved_319; // offset: 319  (0x13F)
    uint32_t reserved_320; // offset: 320  (0x140)
    uint32_t reserved_321; // offset: 321  (0x141)
    uint32_t reserved_322; // offset: 322  (0x142)
    uint32_t reserved_323; // offset: 323  (0x143)
    uint32_t reserved_324; // offset: 324  (0x144)
    uint32_t reserved_325; // offset: 325  (0x145)
    uint32_t reserved_326; // offset: 326  (0x146)
    uint32_t reserved_327; // offset: 327  (0x147)
    uint32_t reserved_328; // offset: 328  (0x148)
    uint32_t reserved_329; // offset: 329  (0x149)
    uint32_t reserved_330; // offset: 330  (0x14A)
    uint32_t reserved_331; // offset: 331  (0x14B)
    uint32_t reserved_332; // offset: 332  (0x14C)
    uint32_t reserved_333; // offset: 333  (0x14D)
    uint32_t reserved_334; // offset: 334  (0x14E)
    uint32_t reserved_335; // offset: 335  (0x14F)
    uint32_t reserved_336; // offset: 336  (0x150)
    uint32_t reserved_337; // offset: 337  (0x151)
    uint32_t reserved_338; // offset: 338  (0x152)
    uint32_t reserved_339; // offset: 339  (0x153)
    uint32_t reserved_340; // offset: 340  (0x154)
    uint32_t reserved_341; // offset: 341  (0x155)
    uint32_t reserved_342; // offset: 342  (0x156)
    uint32_t reserved_343; // offset: 343  (0x157)
    uint32_t reserved_344; // offset: 344  (0x158)
    uint32_t reserved_345; // offset: 345  (0x159)
    uint32_t reserved_346; // offset: 346  (0x15A)
    uint32_t reserved_347; // offset: 347  (0x15B)
    uint32_t reserved_348; // offset: 348  (0x15C)
    uint32_t reserved_349; // offset: 349  (0x15D)
    uint32_t reserved_350; // offset: 350  (0x15E)
    uint32_t reserved_351; // offset: 351  (0x15F)
    uint32_t reserved_352; // offset: 352  (0x160)
    uint32_t reserved_353; // offset: 353  (0x161)
    uint32_t reserved_354; // offset: 354  (0x162)
    uint32_t reserved_355; // offset: 355  (0x163)
    uint32_t reserved_356; // offset: 356  (0x164)
    uint32_t reserved_357; // offset: 357  (0x165)
    uint32_t reserved_358; // offset: 358  (0x166)
    uint32_t reserved_359; // offset: 359  (0x167)
    uint32_t reserved_360; // offset: 360  (0x168)
    uint32_t reserved_361; // offset: 361  (0x169)
    uint32_t reserved_362; // offset: 362  (0x16A)
    uint32_t reserved_363; // offset: 363  (0x16B)
    uint32_t reserved_364; // offset: 364  (0x16C)
    uint32_t reserved_365; // offset: 365  (0x16D)
    uint32_t reserved_366; // offset: 366  (0x16E)
    uint32_t reserved_367; // offset: 367  (0x16F)
    uint32_t reserved_368; // offset: 368  (0x170)
    uint32_t reserved_369; // offset: 369  (0x171)
    uint32_t reserved_370; // offset: 370  (0x172)
    uint32_t reserved_371; // offset: 371  (0x173)
    uint32_t reserved_372; // offset: 372  (0x174)
    uint32_t reserved_373; // offset: 373  (0x175)
    uint32_t reserved_374; // offset: 374  (0x176)
    uint32_t reserved_375; // offset: 375  (0x177)
    uint32_t reserved_376; // offset: 376  (0x178)
    uint32_t reserved_377; // offset: 377  (0x179)
    uint32_t reserved_378; // offset: 378  (0x17A)
    uint32_t reserved_379; // offset: 379  (0x17B)
    uint32_t reserved_380; // offset: 380  (0x17C)
    uint32_t reserved_381; // offset: 381  (0x17D)
    uint32_t reserved_382; // offset: 382  (0x17E)
    uint32_t reserved_383; // offset: 383  (0x17F)
    uint32_t reserved_384; // offset: 384  (0x180)
    uint32_t reserved_385; // offset: 385  (0x181)
    uint32_t reserved_386; // offset: 386  (0x182)
    uint32_t reserved_387; // offset: 387  (0x183)
    uint32_t reserved_388; // offset: 388  (0x184)
    uint32_t reserved_389; // offset: 389  (0x185)
    uint32_t reserved_390; // offset: 390  (0x186)
    uint32_t reserved_391; // offset: 391  (0x187)
    uint32_t reserved_392; // offset: 392  (0x188)
    uint32_t reserved_393; // offset: 393  (0x189)
    uint32_t reserved_394; // offset: 394  (0x18A)
    uint32_t reserved_395; // offset: 395  (0x18B)
    uint32_t reserved_396; // offset: 396  (0x18C)
    uint32_t reserved_397; // offset: 397  (0x18D)
    uint32_t reserved_398; // offset: 398  (0x18E)
    uint32_t reserved_399; // offset: 399  (0x18F)
    uint32_t reserved_400; // offset: 400  (0x190)
    uint32_t reserved_401; // offset: 401  (0x191)
    uint32_t reserved_402; // offset: 402  (0x192)
    uint32_t reserved_403; // offset: 403  (0x193)
    uint32_t reserved_404; // offset: 404  (0x194)
    uint32_t reserved_405; // offset: 405  (0x195)
    uint32_t reserved_406; // offset: 406  (0x196)
    uint32_t reserved_407; // offset: 407  (0x197)
    uint32_t reserved_408; // offset: 408  (0x198)
    uint32_t reserved_409; // offset: 409  (0x199)
    uint32_t reserved_410; // offset: 410  (0x19A)
    uint32_t reserved_411; // offset: 411  (0x19B)
    uint32_t reserved_412; // offset: 412  (0x19C)
    uint32_t reserved_413; // offset: 413  (0x19D)
    uint32_t reserved_414; // offset: 414  (0x19E)
    uint32_t reserved_415; // offset: 415  (0x19F)
    uint32_t reserved_416; // offset: 416  (0x1A0)
    uint32_t reserved_417; // offset: 417  (0x1A1)
    uint32_t reserved_418; // offset: 418  (0x1A2)
    uint32_t reserved_419; // offset: 419  (0x1A3)
    uint32_t reserved_420; // offset: 420  (0x1A4)
    uint32_t reserved_421; // offset: 421  (0x1A5)
    uint32_t reserved_422; // offset: 422  (0x1A6)
    uint32_t reserved_423; // offset: 423  (0x1A7)
    uint32_t reserved_424; // offset: 424  (0x1A8)
    uint32_t reserved_425; // offset: 425  (0x1A9)
    uint32_t reserved_426; // offset: 426  (0x1AA)
    uint32_t reserved_427; // offset: 427  (0x1AB)
    uint32_t reserved_428; // offset: 428  (0x1AC)
    uint32_t reserved_429; // offset: 429  (0x1AD)
    uint32_t reserved_430; // offset: 430  (0x1AE)
    uint32_t reserved_431; // offset: 431  (0x1AF)
    uint32_t reserved_432; // offset: 432  (0x1B0)
    uint32_t reserved_433; // offset: 433  (0x1B1)
    uint32_t reserved_434; // offset: 434  (0x1B2)
    uint32_t reserved_435; // offset: 435  (0x1B3)
    uint32_t reserved_436; // offset: 436  (0x1B4)
    uint32_t reserved_437; // offset: 437  (0x1B5)
    uint32_t reserved_438; // offset: 438  (0x1B6)
    uint32_t reserved_439; // offset: 439  (0x1B7)
    uint32_t reserved_440; // offset: 440  (0x1B8)
    uint32_t reserved_441; // offset: 441  (0x1B9)
    uint32_t reserved_442; // offset: 442  (0x1BA)
    uint32_t reserved_443; // offset: 443  (0x1BB)
    uint32_t reserved_444; // offset: 444  (0x1BC)
    uint32_t reserved_445; // offset: 445  (0x1BD)
    uint32_t fence_address_lo; // offset: 446  (0x1BE)
    uint32_t fence_address_hi; // offset: 447  (0x1BF)
    uint32_t gws_0_val; // offset: 448  (0x1C0)
    uint32_t gws_1_val; // offset: 449  (0x1C1)
    uint32_t gws_2_val; // offset: 450  (0x1C2)
    uint32_t gws_3_val; // offset: 451  (0x1C3)
    uint32_t gws_4_val; // offset: 452  (0x1C4)
    uint32_t gws_5_val; // offset: 453  (0x1C5)
    uint32_t gws_6_val; // offset: 454  (0x1C6)
    uint32_t gws_7_val; // offset: 455  (0x1C7)
    uint32_t gws_8_val; // offset: 456  (0x1C8)
    uint32_t gws_9_val; // offset: 457  (0x1C9)
    uint32_t gws_10_val; // offset: 458  (0x1CA)
    uint32_t gws_11_val; // offset: 459  (0x1CB)
    uint32_t gws_12_val; // offset: 460  (0x1CC)
    uint32_t gws_13_val; // offset: 461  (0x1CD)
    uint32_t gws_14_val; // offset: 462  (0x1CE)
    uint32_t gws_15_val; // offset: 463  (0x1CF)
    uint32_t gws_16_val; // offset: 464  (0x1D0)
    uint32_t gws_17_val; // offset: 465  (0x1D1)
    uint32_t gws_18_val; // offset: 466  (0x1D2)
    uint32_t gws_19_val; // offset: 467  (0x1D3)
    uint32_t gws_20_val; // offset: 468  (0x1D4)
    uint32_t gws_21_val; // offset: 469  (0x1D5)
    uint32_t gws_22_val; // offset: 470  (0x1D6)
    uint32_t gws_23_val; // offset: 471  (0x1D7)
    uint32_t gws_24_val; // offset: 472  (0x1D8)
    uint32_t gws_25_val; // offset: 473  (0x1D9)
    uint32_t gws_26_val; // offset: 474  (0x1DA)
    uint32_t gws_27_val; // offset: 475  (0x1DB)
    uint32_t gws_28_val; // offset: 476  (0x1DC)
    uint32_t gws_29_val; // offset: 477  (0x1DD)
    uint32_t gws_30_val; // offset: 478  (0x1DE)
    uint32_t gws_31_val; // offset: 479  (0x1DF)
    uint32_t gws_32_val; // offset: 480  (0x1E0)
    uint32_t gws_33_val; // offset: 481  (0x1E1)
    uint32_t gws_34_val; // offset: 482  (0x1E2)
    uint32_t gws_35_val; // offset: 483  (0x1E3)
    uint32_t gws_36_val; // offset: 484  (0x1E4)
    uint32_t gws_37_val; // offset: 485  (0x1E5)
    uint32_t gws_38_val; // offset: 486  (0x1E6)
    uint32_t gws_39_val; // offset: 487  (0x1E7)
    uint32_t gws_40_val; // offset: 488  (0x1E8)
    uint32_t gws_41_val; // offset: 489  (0x1E9)
    uint32_t gws_42_val; // offset: 490  (0x1EA)
    uint32_t gws_43_val; // offset: 491  (0x1EB)
    uint32_t gws_44_val; // offset: 492  (0x1EC)
    uint32_t gws_45_val; // offset: 493  (0x1ED)
    uint32_t gws_46_val; // offset: 494  (0x1EE)
    uint32_t gws_47_val; // offset: 495  (0x1EF)
    uint32_t gws_48_val; // offset: 496  (0x1F0)
    uint32_t gws_49_val; // offset: 497  (0x1F1)
    uint32_t gws_50_val; // offset: 498  (0x1F2)
    uint32_t gws_51_val; // offset: 499  (0x1F3)
    uint32_t gws_52_val; // offset: 500  (0x1F4)
    uint32_t gws_53_val; // offset: 501  (0x1F5)
    uint32_t gws_54_val; // offset: 502  (0x1F6)
    uint32_t gws_55_val; // offset: 503  (0x1F7)
    uint32_t gws_56_val; // offset: 504  (0x1F8)
    uint32_t gws_57_val; // offset: 505  (0x1F9)
    uint32_t gws_58_val; // offset: 506  (0x1FA)
    uint32_t gws_59_val; // offset: 507  (0x1FB)
    uint32_t gws_60_val; // offset: 508  (0x1FC)
    uint32_t gws_61_val; // offset: 509  (0x1FD)
    uint32_t gws_62_val; // offset: 510  (0x1FE)
    uint32_t gws_63_val; // offset: 511  (0x1FF)
};

struct v12_sdma_mqd {
    uint32_t sdmax_rlcx_rb_cntl; // offset: 0  (0x0)
    uint32_t sdmax_rlcx_rb_base; // offset: 1  (0x1)
    uint32_t sdmax_rlcx_rb_base_hi; // offset: 2  (0x2)
    uint32_t sdmax_rlcx_rb_rptr; // offset: 3  (0x3)
    uint32_t sdmax_rlcx_rb_rptr_hi; // offset: 4  (0x4)
    uint32_t sdmax_rlcx_rb_wptr; // offset: 5  (0x5)
    uint32_t sdmax_rlcx_rb_wptr_hi; // offset: 6  (0x6)
    uint32_t sdmax_rlcx_rb_rptr_addr_lo; // offset: 7  (0x7)
    uint32_t sdmax_rlcx_rb_rptr_addr_hi; // offset: 8  (0x8)
    uint32_t sdmax_rlcx_ib_cntl; // offset: 9  (0x9)
    uint32_t sdmax_rlcx_ib_rptr; // offset: 10  (0xA)
    uint32_t sdmax_rlcx_ib_offset; // offset: 11  (0xB)
    uint32_t sdmax_rlcx_ib_base_lo; // offset: 12  (0xC)
    uint32_t sdmax_rlcx_ib_base_hi; // offset: 13  (0xD)
    uint32_t sdmax_rlcx_ib_size; // offset: 14  (0xE)
    uint32_t sdmax_rlcx_doorbell; // offset: 15  (0xF)
    uint32_t sdmax_rlcx_doorbell_log; // offset: 16  (0x10)
    uint32_t sdmax_rlcx_doorbell_offset; // offset: 17  (0x11)
    uint32_t sdmax_rlcx_csa_addr_lo; // offset: 18  (0x12)
    uint32_t sdmax_rlcx_csa_addr_hi; // offset: 19  (0x13)
    uint32_t sdmax_rlcx_sched_cntl; // offset: 20  (0x14)
    uint32_t sdmax_rlcx_ib_sub_remain; // offset: 21  (0x15)
    uint32_t sdmax_rlcx_preempt; // offset: 22  (0x16)
    uint32_t sdmax_rlcx_dummy_reg; // offset: 23  (0x17)
    uint32_t sdmax_rlcx_rb_wptr_poll_addr_lo; // offset: 24  (0x18)
    uint32_t sdmax_rlcx_rb_wptr_poll_addr_hi; // offset: 25  (0x19)
    uint32_t sdmax_rlcx_rb_aql_cntl; // offset: 26  (0x1A)
    uint32_t sdmax_rlcx_minor_ptr_update; // offset: 27  (0x1B)
    uint32_t sdmax_rlcx_mcu_dbg0; // offset: 28  (0x1C)
    uint32_t sdmax_rlcx_mcu_dbg1; // offset: 29  (0x1D)
    uint32_t sdmax_rlcx_context_switch_status; // offset: 30  (0x1E)
    uint32_t sdmax_rlcx_midcmd_cntl; // offset: 31  (0x1F)
    uint32_t sdmax_rlcx_midcmd_data0; // offset: 32  (0x20)
    uint32_t sdmax_rlcx_midcmd_data1; // offset: 33  (0x21)
    uint32_t sdmax_rlcx_midcmd_data2; // offset: 34  (0x22)
    uint32_t sdmax_rlcx_midcmd_data3; // offset: 35  (0x23)
    uint32_t sdmax_rlcx_midcmd_data4; // offset: 36  (0x24)
    uint32_t sdmax_rlcx_midcmd_data5; // offset: 37  (0x25)
    uint32_t sdmax_rlcx_midcmd_data6; // offset: 38  (0x26)
    uint32_t sdmax_rlcx_midcmd_data7; // offset: 39  (0x27)
    uint32_t sdmax_rlcx_midcmd_data8; // offset: 40  (0x28)
    uint32_t sdmax_rlcx_midcmd_data9; // offset: 41  (0x29)
    uint32_t sdmax_rlcx_midcmd_data10; // offset: 42  (0x2A)
    uint32_t sdmax_rlcx_wait_unsatisfied_thd; // offset: 43  (0x2B)
    uint32_t sdmax_rlcx_mqd_base_addr_lo; // offset: 44  (0x2C)
    uint32_t sdmax_rlcx_mqd_base_addr_hi; // offset: 45  (0x2D)
    uint32_t sdmax_rlcx_mqd_control; // offset: 46  (0x2E)
    uint32_t reserved_47; // offset: 47  (0x2F)
    uint32_t reserved_48; // offset: 48  (0x30)
    uint32_t reserved_49; // offset: 49  (0x31)
    uint32_t reserved_50; // offset: 50  (0x32)
    uint32_t reserved_51; // offset: 51  (0x33)
    uint32_t reserved_52; // offset: 52  (0x34)
    uint32_t reserved_53; // offset: 53  (0x35)
    uint32_t reserved_54; // offset: 54  (0x36)
    uint32_t reserved_55; // offset: 55  (0x37)
    uint32_t reserved_56; // offset: 56  (0x38)
    uint32_t reserved_57; // offset: 57  (0x39)
    uint32_t reserved_58; // offset: 58  (0x3A)
    uint32_t reserved_59; // offset: 59  (0x3B)
    uint32_t reserved_60; // offset: 60  (0x3C)
    uint32_t reserved_61; // offset: 61  (0x3D)
    uint32_t reserved_62; // offset: 62  (0x3E)
    uint32_t reserved_63; // offset: 63  (0x3F)
    uint32_t reserved_64; // offset: 64  (0x40)
    uint32_t reserved_65; // offset: 65  (0x41)
    uint32_t reserved_66; // offset: 66  (0x42)
    uint32_t reserved_67; // offset: 67  (0x43)
    uint32_t reserved_68; // offset: 68  (0x44)
    uint32_t reserved_69; // offset: 69  (0x45)
    uint32_t reserved_70; // offset: 70  (0x46)
    uint32_t reserved_71; // offset: 0  (0x47)
    uint32_t reserved_72; // offset: 1  (0x48)
    uint32_t reserved_73; // offset: 2  (0x49)
    uint32_t reserved_74; // offset: 3  (0x4A)
    uint32_t reserved_75; // offset: 4  (0x4B)
    uint32_t reserved_76; // offset: 5  (0x4C)
    uint32_t reserved_77; // offset: 6  (0x4D)
    uint32_t reserved_78; // offset: 7  (0x4E)
    uint32_t reserved_79; // offset: 79  (0x4F)
    uint32_t reserved_80; // offset: 80  (0x50)
    uint32_t reserved_81; // offset: 81  (0x51)
    uint32_t reserved_82; // offset: 82  (0x52)
    uint32_t reserved_83; // offset: 83  (0x53)
    uint32_t reserved_84; // offset: 84  (0x54)
    uint32_t reserved_85; // offset: 85  (0x55)
    uint32_t reserved_86; // offset: 86  (0x56)
    uint32_t reserved_87; // offset: 87  (0x57)
    uint32_t reserved_88; // offset: 88  (0x58)
    uint32_t reserved_89; // offset: 89  (0x59)
    uint32_t reserved_90; // offset: 90  (0x5A)
    uint32_t reserved_91; // offset: 91  (0x5B)
    uint32_t reserved_92; // offset: 92  (0x5C)
    uint32_t reserved_93; // offset: 93  (0x5D)
    uint32_t reserved_94; // offset: 94  (0x5E)
    uint32_t reserved_95; // offset: 95  (0x5F)
    uint32_t reserved_96; // offset: 96  (0x60)
    uint32_t reserved_97; // offset: 97  (0x61)
    uint32_t reserved_98; // offset: 98  (0x62)
    uint32_t reserved_99; // offset: 99  (0x63)
    uint32_t reserved_100; // offset: 100  (0x64)
    uint32_t reserved_101; // offset: 101  (0x65)
    uint32_t reserved_102; // offset: 102  (0x66)
    uint32_t reserved_103; // offset: 103  (0x67)
    uint32_t reserved_104; // offset: 104  (0x68)
    uint32_t reserved_105; // offset: 105  (0x69)
    uint32_t reserved_106; // offset: 106  (0x6A)
    uint32_t reserved_107; // offset: 107  (0x6B)
    uint32_t reserved_108; // offset: 108  (0x6C)
    uint32_t reserved_109; // offset: 109  (0x6D)
    uint32_t reserved_110; // offset: 110  (0x6E)
    uint32_t reserved_111; // offset: 111  (0x6F)
    uint32_t reserved_112; // offset: 112  (0x70)
    uint32_t reserved_113; // offset: 113  (0x71)
    uint32_t reserved_114; // offset: 114  (0x72)
    uint32_t reserved_115; // offset: 115  (0x73)
    uint32_t reserved_116; // offset: 116  (0x74)
    uint32_t reserved_117; // offset: 117  (0x75)
    uint32_t reserved_118; // offset: 118  (0x76)
    uint32_t reserved_119; // offset: 119  (0x77)
    uint32_t reserved_120; // offset: 120  (0x78)
    uint32_t reserved_121; // offset: 121  (0x79)
    uint32_t reserved_122; // offset: 122  (0x7A)
    uint32_t reserved_123; // offset: 123  (0x7B)
    uint32_t reserved_124; // offset: 124  (0x7C)
    uint32_t reserved_125; // offset: 125  (0x7D)
	/* reserved_126,127: repurposed for driver-internal use */
	uint32_t sdma_engine_id;
	uint32_t sdma_queue_id;
};

#pragma pack(pop)

#ifdef __cplusplus
}
#endif

#endif /* RDNA4_HW_MES_V12_API_H */
