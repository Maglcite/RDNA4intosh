# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 RDNA4intosh Contributors
#
# Builds RDNA4MTLDriver.bundle (Metal 3 Driver Plugin for Navi 44 / GFX1200)

ROOT_DIR     := $(abspath ../..)
TOOLCHAIN    := $(ROOT_DIR)/.toolchain
BUILD_DIR    := $(ROOT_DIR)/build/Release
BUNDLE_DIR   := $(BUILD_DIR)/RDNA4MTLDriver.bundle
MACOS_DIR    := $(BUNDLE_DIR)/Contents/MacOS
TARGET_BIN   := $(MACOS_DIR)/RDNA4MTLDriver
TARGET_PLIST := $(BUNDLE_DIR)/Contents/Info.plist
OBJ_DIR      := obj

CC           := clang
CXX          := clang++

COMMON_INC   := -Iinclude \
                -I$(ROOT_DIR)/userspace/air2spirv/include \
                -I$(ROOT_DIR)/kernel/include \
                -I$(TOOLCHAIN)/include

COMMON_WARN  := -Wall -Wextra -Werror=implicit-function-declaration
ARCH_FLAGS   := -arch x86_64 -mmacosx-version-min=26.0 -O2 -g

CFLAGS       := $(ARCH_FLAGS) $(COMMON_WARN) $(COMMON_INC) -std=c11 -fPIC
CXXFLAGS     := $(ARCH_FLAGS) $(COMMON_WARN) $(COMMON_INC) -std=c++17 -fPIC
OBJCXXFLAGS  := $(ARCH_FLAGS) $(COMMON_WARN) $(COMMON_INC) -std=c++17 -fobjc-arc -fPIC

LDFLAGS      := $(ARCH_FLAGS) -bundle \
                -framework Metal \
                -framework Foundation \
                -framework IOSurface \
                -framework IOKit \
                -framework CoreGraphics \
                -L$(TOOLCHAIN)/lib -lvulkan \
                -Wl,-rpath,@loader_path/../../.. \
                -Wl,-rpath,@loader_path/../../../lib \
                -Wl,-rpath,@loader_path/../../../../../.toolchain/lib \
                -Wl,-rpath,"/Library/Application Support/RDNA4intosh/lib"

OBJS := $(OBJ_DIR)/metallib_parser.o \
        $(OBJ_DIR)/rdna4_vk_backend.o \
        $(OBJ_DIR)/RDNA4MTLResources.o \
        $(OBJ_DIR)/RDNA4MTLPipeline.o \
        $(OBJ_DIR)/RDNA4MTLCommandBuffer.o \
        $(OBJ_DIR)/RDNA4MTLDevice.o

.PHONY: all clean verify

all: $(TARGET_BIN) $(TARGET_PLIST) verify

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

$(MACOS_DIR):
	@mkdir -p $(MACOS_DIR)

$(OBJ_DIR)/metallib_parser.o: src/metallib_parser.c include/metallib_parser.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/rdna4_vk_backend.o: src/rdna4_vk_backend.cpp include/rdna4_vk_backend.h include/metallib_parser.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.mm include/RDNA4MTLInternal.h include/rdna4_vk_backend.h include/metallib_parser.h | $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(TARGET_PLIST): Info.plist | $(MACOS_DIR)
	@cp $< $@

$(TARGET_BIN): $(OBJS) $(TARGET_PLIST) | $(MACOS_DIR)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@
	codesign --force --sign - --deep $(BUNDLE_DIR)

verify: $(TARGET_BIN)
	codesign --verify --deep --strict --verbose=2 $(BUNDLE_DIR)

clean:
	rm -rf $(OBJ_DIR) $(BUNDLE_DIR)
