# RDNA4intosh — Top-level Makefile
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors

SHELL := /bin/zsh
ROOT_DIR := $(CURDIR)
TOOLCHAIN_ENV := $(ROOT_DIR)/.toolchain/env.sh
SDK := $(ROOT_DIR)/third_party/MacKernelSDK
BUILD_DIR := $(ROOT_DIR)/build
CONFIG ?= Release
OUT := $(BUILD_DIR)/$(CONFIG)
OBJ := $(OUT)/obj
DIST_DIR := $(ROOT_DIR)/dist
NCPU := $(shell sysctl -n hw.ncpu)

ifeq ($(CONFIG),Debug)
OPT := -O0 -g -DDEBUG
else
OPT := -Os
endif

SIGN_ID ?= -
define SIGN_BUNDLE
	xattr -cr $(1) 2>/dev/null || true
	codesign -f -s "$(SIGN_ID)" --timestamp=none $(1)
	codesign --verify --deep --strict $(1)
endef

CXX := clang++
CC := clang
ARCH := -arch x86_64

KEXT_CXXFLAGS := $(ARCH) $(OPT) -std=c++17 -fno-rtti -fno-exceptions -fno-builtin -fno-common -mkernel \
	-nostdinc -isystem $(SDK)/Headers -DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE \
	-DAPPLE -DNeXT -mmacosx-version-min=12.0 \
	-Ikernel/compat/include -Ikernel/include \
	-Wall -Wextra -Werror -Wframe-larger-than=2048

KEXT_CFLAGS := $(ARCH) $(OPT) -mkernel -nostdinc -isystem $(SDK)/Headers -DKERNEL \
	-mmacosx-version-min=12.0 -Wall -Wextra -Werror

KEXT_LDFLAGS := $(ARCH) -Xlinker -kext -nostdlib -lkmod -L$(SDK)/Library -lkmodc++ -lcc_kext \
	-Xlinker -object_path_lto -Xlinker /dev/null -mmacosx-version-min=12.0

HOST_CXXFLAGS := $(ARCH) -O2 -std=c++17 -DRDNA4_HOST_SIM=1 \
	-Ikernel/compat/include -Ikernel/include -Itests/sim_navi44 \
	-Wall -Wextra -Werror

CORE_SHARED_SRCS := \
	kernel/core/rdna4_pci.cpp \
	kernel/core/rdna4_nbif.cpp \
	kernel/core/rdna4_discovery.cpp \
	kernel/core/rdna4_vram.cpp \
	kernel/core/rdna4_fw.cpp \
	kernel/core/rdna4_psp14.cpp \
	kernel/core/rdna4_smu14.cpp \
	kernel/core/rdna4_gmc12.cpp \
	kernel/core/rdna4_vm.cpp \
	kernel/core/rdna4_ih7.cpp \
	kernel/core/rdna4_gfx12.cpp \
	kernel/core/rdna4_mes12.cpp \
	kernel/core/rdna4_sdma7.cpp \
	kernel/core/rdna4_sched.cpp \
	kernel/core/rdna4_edid.cpp \
	kernel/core/rdna4_dcn401.cpp \
	kernel/core/rdna4_userclient.cpp

CORE_KEXT_OBJS := \
	$(OBJ)/kern/compat_xnu.o \
	$(patsubst kernel/core/%.cpp,$(OBJ)/kern/%.o,$(CORE_SHARED_SRCS)) \
	$(OBJ)/kern/rdna4_kext.o \
	$(OBJ)/kern/core_info.o

FB_KEXT_OBJS := \
	$(OBJ)/kern/fb_kern_fb.o \
	$(OBJ)/kern/fb_info.o

ACCEL_KEXT_OBJS := \
	$(OBJ)/kern/accel_kern_accel.o \
	$(OBJ)/kern/accel_info.o

SIM_SRCS := \
	tests/sim_navi44/sim_navi44.cpp \
	tests/sim_navi44/sim_ip_discovery.cpp \
	tests/sim_navi44/sim_psp14.cpp \
	tests/sim_navi44/sim_smu14.cpp \
	tests/sim_navi44/sim_gmc12.cpp \
	tests/sim_navi44/sim_engines.cpp \
	tests/sim_navi44/sim_dcn401.cpp \
	tests/sim_navi44/sim_uapi_bridge.cpp

HOST_CORE_OBJS := \
	$(OBJ)/sim/compat_host.o \
	$(patsubst kernel/core/%.cpp,$(OBJ)/sim/%.o,$(CORE_SHARED_SRCS)) \
	$(patsubst tests/sim_navi44/%.cpp,$(OBJ)/sim/%.o,$(SIM_SRCS))

CORE_KEXT    := $(OUT)/RDNA4Core.kext
FB_KEXT      := $(OUT)/RDNA4FB.kext
ACCEL_KEXT   := $(OUT)/RDNA4Accel.kext
SIM_DYLIB    := $(OUT)/librdna4_sim.dylib
SIM_TEST     := $(OUT)/tests/test_navi44_e2e
RDNA4CTL     := $(OUT)/rdna4ctl
RADV_DYLIB   := $(OUT)/libvulkan_radeon.dylib
AIR_DYLIB    := $(OUT)/librdna4_air2spirv.dylib
MTL_BUNDLE   := $(OUT)/RDNA4MTLDriver.bundle
GL_DYLIB     := $(OUT)/libRDNA4GL.dylib

SIM_ENV := RDNA4_SIM=1 RDNA4_FW_DIR=$(ROOT_DIR)/firmware/navi44 \
	VK_ICD_FILENAMES=$(OUT)/rdna4_icd.json \
	DYLD_LIBRARY_PATH=$(ROOT_DIR)/.toolchain/lib:$(OUT):$(OUT)/zink/lib

.PHONY: all help toolchain-check kexts verify-kpi sim-lib rdna4ctl radv air2spirv \
	metal-plugin opengl-zink test-sim test-vulkan test-air test-metal test-opengl \
	test-all clean distclean

all: kexts sim-lib $(SIM_TEST) rdna4ctl radv air2spirv metal-plugin opengl-zink

help:
	@echo "RDNA4intosh build & verification targets:"
	@echo "  make all              - Build all kexts, simulator, RADV+ACO, AIR->SPIR-V, Metal 3 plugin, Zink GL, rdna4ctl"
	@echo "  make kexts            - Build & sign RDNA4Core.kext, RDNA4FB.kext, RDNA4Accel.kext"
	@echo "  make verify-kpi       - Verify all 3 kexts against live macOS 26.7.3 kernel/SystemKC KPIs"
	@echo "  make sim-lib          - Build librdna4_sim.dylib (Virtual Navi 44 + RDNA4Core)"
	@echo "  make rdna4ctl         - Build rdna4ctl diagnostic/tuning CLI"
	@echo "  make radv             - Build Mesa RADV + ACO GFX1200 (libvulkan_radeon.dylib)"
	@echo "  make air2spirv        - Build standalone LGPL-3.0 librdna4_air2spirv.dylib"
	@echo "  make metal-plugin     - Build & sign RDNA4MTLDriver.bundle"
	@echo "  make opengl-zink      - Build libRDNA4GL.dylib (Mesa Zink OpenGL 4.6 interposer)"
	@echo "  make test-all         - Run full verification suite (KPI, Sim E2E, Vulkan, AIR, Metal, OpenGL Zink)"
	@echo "  make toolchain-check  - Verify local .toolchain/ and third_party/ dependencies"

# --- Kernel Object Compilation ---
$(OBJ)/kern/compat_xnu.o: kernel/compat/src/compat_xnu.cpp kernel/compat/include/rdna4_compat.h
	@mkdir -p $(dir $@)
	$(CXX) $(KEXT_CXXFLAGS) -c $< -o $@

$(OBJ)/kern/%.o: kernel/core/%.cpp $(wildcard kernel/include/*.h kernel/include/hw/*.h kernel/compat/include/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(KEXT_CXXFLAGS) -c $< -o $@

$(OBJ)/kern/core_info.o: kernel/core/kern_info.c
	@mkdir -p $(dir $@)
	$(CC) $(KEXT_CFLAGS) -c $< -o $@

$(OBJ)/kern/fb_kern_fb.o: kernel/fb/kern_fb.cpp $(wildcard kernel/include/*.h kernel/compat/include/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(KEXT_CXXFLAGS) -c $< -o $@

$(OBJ)/kern/fb_info.o: kernel/fb/kern_info.c
	@mkdir -p $(dir $@)
	$(CC) $(KEXT_CFLAGS) -c $< -o $@

$(OBJ)/kern/accel_kern_accel.o: kernel/accel/kern_accel.cpp $(wildcard kernel/accel/generated/* kernel/include/*.h kernel/compat/include/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(KEXT_CXXFLAGS) -Ikernel/accel/generated -c $< -o $@

$(OBJ)/kern/accel_info.o: kernel/accel/kern_info.c
	@mkdir -p $(dir $@)
	$(CC) $(KEXT_CFLAGS) -c $< -o $@

# --- KEXT Bundle Linking & Ad-hoc Signing ---
$(CORE_KEXT): $(CORE_KEXT_OBJS) kernel/core/Info.plist.in
	@mkdir -p $(CORE_KEXT)/Contents/MacOS
	$(CXX) $(KEXT_LDFLAGS) $(CORE_KEXT_OBJS) -o $(CORE_KEXT)/Contents/MacOS/RDNA4Core
	cp kernel/core/Info.plist.in $(CORE_KEXT)/Contents/Info.plist
	$(call SIGN_BUNDLE,$(CORE_KEXT))
	@echo "Built $(CORE_KEXT)"

$(FB_KEXT): $(FB_KEXT_OBJS) kernel/fb/Info.plist.in
	@mkdir -p $(FB_KEXT)/Contents/MacOS
	$(CXX) $(KEXT_LDFLAGS) $(FB_KEXT_OBJS) -o $(FB_KEXT)/Contents/MacOS/RDNA4FB
	cp kernel/fb/Info.plist.in $(FB_KEXT)/Contents/Info.plist
	$(call SIGN_BUNDLE,$(FB_KEXT))
	@echo "Built $(FB_KEXT)"

$(ACCEL_KEXT): $(ACCEL_KEXT_OBJS) kernel/accel/Info.plist.in
	@mkdir -p $(ACCEL_KEXT)/Contents/MacOS
	$(CXX) $(KEXT_LDFLAGS) $(ACCEL_KEXT_OBJS) -o $(ACCEL_KEXT)/Contents/MacOS/RDNA4Accel
	cp kernel/accel/Info.plist.in $(ACCEL_KEXT)/Contents/Info.plist
	$(call SIGN_BUNDLE,$(ACCEL_KEXT))
	@echo "Built $(ACCEL_KEXT)"

kexts: $(CORE_KEXT) $(FB_KEXT) $(ACCEL_KEXT)

verify-kpi: kexts
	python3 tools/verify_kext_kpi.py --bootkc -v $(CORE_KEXT)
	python3 tools/verify_kext_kpi.py -v $(FB_KEXT) $(ACCEL_KEXT)

# --- Host Simulation Objects, librdna4_sim.dylib & E2E Test ---
$(OBJ)/sim/compat_host.o: kernel/compat/src/compat_host.cpp kernel/compat/include/rdna4_compat.h
	@mkdir -p $(dir $@)
	$(CXX) $(HOST_CXXFLAGS) -fPIC -c $< -o $@

$(OBJ)/sim/%.o: kernel/core/%.cpp $(wildcard kernel/include/*.h kernel/include/hw/*.h kernel/compat/include/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(HOST_CXXFLAGS) -fPIC -c $< -o $@

$(OBJ)/sim/%.o: tests/sim_navi44/%.cpp $(wildcard tests/sim_navi44/*.h kernel/include/*.h kernel/include/hw/*.h kernel/compat/include/*.h)
	@mkdir -p $(dir $@)
	$(CXX) $(HOST_CXXFLAGS) -fPIC -c $< -o $@

$(SIM_DYLIB): $(HOST_CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(ARCH) -dynamiclib -install_name @rpath/librdna4_sim.dylib $(HOST_CORE_OBJS) -lpthread -o $@
	@echo "Built $(SIM_DYLIB)"

sim-lib: $(SIM_DYLIB)

$(SIM_TEST): $(HOST_CORE_OBJS) tests/host/test_navi44_e2e.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(HOST_CXXFLAGS) $(HOST_CORE_OBJS) tests/host/test_navi44_e2e.cpp -lpthread -o $@
	@echo "Built $(SIM_TEST)"

# --- Userspace CLI & 3D Stack Components ---
$(RDNA4CTL): tools/rdna4ctl.cpp kernel/include/rdna4_uapi.h tests/sim_navi44/sim_uapi_bridge.h
	@mkdir -p $(dir $@)
	$(CXX) $(ARCH) -std=c++17 -O2 -Wall -Wextra -Werror \
		-Ikernel/include -Ikernel/compat/include -Itests/sim_navi44 \
		-framework IOKit -framework CoreFoundation \
		tools/rdna4ctl.cpp -o $@
	@echo "Built $(RDNA4CTL)"

rdna4ctl: $(RDNA4CTL)

radv:
	@if [ -d build/mesa-radv ]; then \
		cp userspace/mesa-bridge/ac_apple_iokit.c userspace/mesa-bridge/ac_apple_iokit.h \
		   userspace/mesa-bridge/rdna4_bridge.c userspace/mesa-bridge/rdna4_bridge.h \
		   userspace/mesa-bridge/amdgpu.h userspace/mesa-bridge/xf86drm.h \
		   kernel/include/rdna4_uapi.h build/mesa-radv-src/src/amd/common/apple/ && \
		source "$(TOOLCHAIN_ENV)" && ninja -C build/mesa-radv -j4 && \
		cp build/mesa-radv/src/amd/vulkan/libvulkan_radeon.dylib $(RADV_DYLIB) && \
		install_name_tool -id @rpath/libvulkan_radeon.dylib $(RADV_DYLIB) && \
		codesign -f -s "$(SIGN_ID)" --timestamp=none $(RADV_DYLIB); \
	elif [ -f "$(RADV_DYLIB)" ]; then \
		echo "Using built $(RADV_DYLIB)"; \
	else \
		echo "ERROR: build/mesa-radv not configured"; exit 1; \
	fi

air2spirv:
	@export PATH="$$HOME/.cargo/bin:$$PATH" && \
	cargo build --release --manifest-path userspace/air2spirv/rdna4_capi/Cargo.toml && \
	cp userspace/air2spirv/rdna4_capi/target/release/librdna4_air2spirv.dylib $(AIR_DYLIB) && \
	echo "Built $(AIR_DYLIB)"

metal-plugin:
	$(MAKE) -C userspace/metal-plugin all

opengl-zink:
	$(MAKE) -C userspace/opengl-zink all

# --- Verification & Test Suites ---
test-sim: $(SIM_TEST)
	$(SIM_TEST) $(ROOT_DIR)/firmware/navi44

test-vulkan: sim-lib radv
	$(MAKE) -C tests/vulkan all
	$(SIM_ENV) ./tests/vulkan/vk_info
	$(SIM_ENV) ./tests/vulkan/vk_compute_stress
	$(SIM_ENV) ./tests/vulkan/vk_raster_msaa8x

# Test harness binaries are rebuilt whenever the backend ABI headers change:
# a stale harness linked against a newer rdna4_vk_backend.h overruns its stack
# structs (stack-canary SIGABRT) inside the Metal plugin tests.
TEST_OBJCXXFLAGS := $(ARCH) -O2 -g -std=c++17 -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
	-Iuserspace/metal-plugin/include -Iuserspace/air2spirv/include \
	-Ikernel/include -I.toolchain/include

MTL_TEST := tests/metal/test_mtl_plugin
AIR_TEST := tests/air/test_air2spirv

$(MTL_TEST): tests/metal/test_mtl_plugin.mm \
		userspace/metal-plugin/include/rdna4_vk_backend.h \
		userspace/metal-plugin/include/metallib_parser.h \
		userspace/air2spirv/include/rdna4_air.h
	$(CXX) $(TEST_OBJCXXFLAGS) $< -o $@ -framework Foundation -framework Metal -framework IOSurface

$(AIR_TEST): tests/air/test_air2spirv.mm \
		userspace/air2spirv/include/rdna4_air.h \
		userspace/metal-plugin/include/rdna4_vk_backend.h
	$(CXX) $(TEST_OBJCXXFLAGS) $< -o $@ -framework Foundation -framework Metal -framework IOSurface

test-air: air2spirv $(AIR_TEST)
	$(AIR_TEST) $(AIR_DYLIB) $(ROOT_DIR)/.toolchain/bin/spirv-val

test-metal: sim-lib radv air2spirv metal-plugin $(MTL_TEST)
	$(SIM_ENV) $(MTL_TEST)

test-opengl: sim-lib radv opengl-zink
	$(SIM_ENV) $(MAKE) -C tests/opengl all run

test-all: verify-kpi test-sim test-vulkan test-air test-metal test-opengl

toolchain-check:
	@test -f "$(TOOLCHAIN_ENV)" || { echo "ERROR: Missing $(TOOLCHAIN_ENV)"; exit 1; }
	@source "$(TOOLCHAIN_ENV)" && \
		echo "python3:          $$(python3 --version)" && \
		echo "meson:            $$(meson --version)" && \
		echo "ninja:            $$(ninja --version)" && \
		echo "cmake:            $$(cmake --version | head -n 1)" && \
		echo "pkg-config:       $$(pkg-config --version)" && \
		echo "glslangValidator: $$(glslangValidator --version | head -n 1)" && \
		echo "spirv-val:        $$(spirv-val --version | head -n 1)" && \
		ls -la "$(ROOT_DIR)/.toolchain/lib/libvulkan"*
	@test -f "$(ROOT_DIR)/third_party/MacKernelSDK/Headers/IOKit/IOService.h"
	@test -d "$(ROOT_DIR)/third_party/MacKernelSDK/Library"
	@test -f "$(ROOT_DIR)/third_party/linux-amdgpu/drivers/gpu/drm/amd/amdgpu/gfx_v12_0.c"
	@test -f "$(ROOT_DIR)/third_party/mesa/meson.build"
	@test -f "$(ROOT_DIR)/third_party/rednavi-ref/Makefile"
	@echo "All toolchain and third_party checks passed."

clean:
	rm -rf "$(BUILD_DIR)/Release/obj" "$(CORE_KEXT)" "$(FB_KEXT)" "$(ACCEL_KEXT)" "$(SIM_DYLIB)" "$(SIM_TEST)" "$(RDNA4CTL)"
	rm -f "$(MTL_TEST)" "$(AIR_TEST)" tests/opengl/test_gl_stack

distclean:
	rm -rf "$(BUILD_DIR)" "$(DIST_DIR)"
