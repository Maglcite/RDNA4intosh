# Copyright (c) 2026 RDNA4intosh Contributors.
# SPDX-License-Identifier: BSD-3-Clause

ROOT_DIR  ?= $(abspath ../..)
BUILD_DIR ?= $(ROOT_DIR)/build/Release
TARGET    := $(CURDIR)/test_gl_stack

CXX       := clang++
CXXFLAGS  := -arch x86_64 -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -DGL_SILENCE_DEPRECATION
LDFLAGS   := -arch x86_64 \
             -L$(BUILD_DIR) -lRDNA4GL \
             -Wl,-rpath,$(BUILD_DIR) \
             -Wl,-rpath,$(BUILD_DIR)/zink/lib \
             -Wl,-rpath,$(ROOT_DIR)/.toolchain/lib \
             -framework OpenGL \
             -framework IOSurface \
             -framework QuartzCore \
             -framework Foundation

.PHONY: all run clean

all: $(TARGET)

$(TARGET): test_gl_stack.mm $(BUILD_DIR)/libRDNA4GL.dylib
	@mkdir -p $(dir $(TARGET))
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@
	codesign --force --sign - $@

run: $(TARGET)
	$(TARGET)

clean:
	rm -f $(TARGET)
