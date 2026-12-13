# Copyright (c) 2026 RDNA4intosh Contributors.
# SPDX-License-Identifier: BSD-3-Clause
#
# Builds libRDNA4GL.dylib (macOS x86_64 CGL/OpenGL -> Mesa Zink/RADV interposer)

ROOT_DIR    ?= $(abspath ../..)
BUILD_DIR   ?= $(ROOT_DIR)/build/Release
OBJ_DIR     ?= $(CURDIR)/.obj
TARGET      := $(BUILD_DIR)/libRDNA4GL.dylib

CXX         := clang++
COMMONFLAGS := -arch x86_64 -O2 -fPIC -Wall -Wextra -Werror \
               -fvisibility=default -DGL_SILENCE_DEPRECATION
CXXFLAGS    := $(COMMONFLAGS) -std=c++17
OBJCXXFLAGS := $(COMMONFLAGS) -std=c++17 -fobjc-arc

LDFLAGS     := -arch x86_64 -dynamiclib \
               -install_name @rpath/libRDNA4GL.dylib \
               -Wl,-rpath,@loader_path \
               -Wl,-rpath,@loader_path/zink/lib \
               -Wl,-rpath,@loader_path/../zink/lib \
               -Wl,-rpath,"/Library/Application Support/RDNA4intosh/lib" \
               -Wl,-rpath,"/Library/Application Support/RDNA4intosh/zink/lib" \
               -Wl,-rpath,"/Library/Application Support/RDNA4intosh/lib/zink/lib" \
               -framework OpenGL \
               -framework IOSurface \
               -framework QuartzCore \
               -framework CoreFoundation \
               -framework Foundation

OBJS := $(OBJ_DIR)/rdna4_gl_zink_ctx.o \
        $(OBJ_DIR)/rdna4_gl_present.o \
        $(OBJ_DIR)/rdna4_gl_interpose.o

.PHONY: all clean

all: $(TARGET)

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/rdna4_gl_zink_ctx.o: rdna4_gl_zink_ctx.cpp rdna4_gl.h rdna4_gl_internal.h | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/rdna4_gl_present.o: rdna4_gl_present.mm rdna4_gl.h rdna4_gl_internal.h | $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(OBJ_DIR)/rdna4_gl_interpose.o: rdna4_gl_interpose.mm rdna4_gl.h rdna4_gl_internal.h | $(OBJ_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	@mkdir -p $(dir $(TARGET))
	$(CXX) $(LDFLAGS) $(OBJS) -o $(TARGET)
	codesign --force --sign - $(TARGET)

clean:
	rm -rf $(OBJ_DIR) $(TARGET)
