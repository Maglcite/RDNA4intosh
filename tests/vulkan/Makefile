# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors

ROOT      := $(abspath ../..)
TOOLCHAIN := $(ROOT)/.toolchain
GLSLANG   := $(TOOLCHAIN)/bin/glslangValidator
CC        := clang
CFLAGS    := -O2 -Wall -Wextra -I$(TOOLCHAIN)/include -I$(ROOT)/kernel/include -I$(ROOT)/userspace/mesa-bridge -I.
LDFLAGS   := -L$(TOOLCHAIN)/lib -lvulkan -Wl,-rpath,$(TOOLCHAIN)/lib -Wl,-rpath,$(ROOT)/build/Release

SPV_HDRS  := stress_comp_spv.h heaven_vert_spv.h heaven_tesc_spv.h heaven_tese_spv.h heaven_frag_spv.h
BINS      := vk_info vk_compute_stress vk_raster_msaa8x

.PHONY: all run clean

all: $(BINS)

stress_comp_spv.h: shaders/stress.comp
	$(GLSLANG) -V --target-env vulkan1.3 --vn stress_comp_spv -o $@ $<

heaven_vert_spv.h: shaders/heaven.vert
	$(GLSLANG) -V --target-env vulkan1.3 --vn heaven_vert_spv -o $@ $<

heaven_tesc_spv.h: shaders/heaven.tesc
	$(GLSLANG) -V --target-env vulkan1.3 --vn heaven_tesc_spv -o $@ $<

heaven_tese_spv.h: shaders/heaven.tese
	$(GLSLANG) -V --target-env vulkan1.3 --vn heaven_tese_spv -o $@ $<

heaven_frag_spv.h: shaders/heaven.frag
	$(GLSLANG) -V --target-env vulkan1.3 --vn heaven_frag_spv -o $@ $<

vk_info: vk_info.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

vk_compute_stress: vk_compute_stress.c stress_comp_spv.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

vk_raster_msaa8x: vk_raster_msaa8x.c heaven_vert_spv.h heaven_tesc_spv.h heaven_tese_spv.h heaven_frag_spv.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

run: all
	RDNA4_SIM=1 RDNA4_FW_DIR=$(ROOT)/firmware/navi44 VK_ICD_FILENAMES=$(ROOT)/build/Release/rdna4_icd.json ./vk_info
	RDNA4_SIM=1 RDNA4_FW_DIR=$(ROOT)/firmware/navi44 VK_ICD_FILENAMES=$(ROOT)/build/Release/rdna4_icd.json ./vk_compute_stress
	RDNA4_SIM=1 RDNA4_FW_DIR=$(ROOT)/firmware/navi44 VK_ICD_FILENAMES=$(ROOT)/build/Release/rdna4_icd.json ./vk_raster_msaa8x

clean:
	rm -f $(BINS) $(SPV_HDRS)
