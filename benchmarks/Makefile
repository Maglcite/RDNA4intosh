# Copyright (c) 2026 RDNA4intosh Contributors
# SPDX-License-Identifier: BSD-3-Clause

CXX := clang++
OBJCXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fobjc-arc -arch x86_64
METAL_LDFLAGS := -framework Foundation -framework Metal -framework QuartzCore
GL_LDFLAGS := -framework Foundation -framework OpenGL -framework CoreGraphics

BIN_METAL := rx6600_metal_bench
BIN_GL := rx6600_gl_bench
BIN_PROBE := rx6600_gl_stutter_probe

.PHONY: all clean run run-metal run-gl run-probe

all: $(BIN_METAL) $(BIN_GL) $(BIN_PROBE)

$(BIN_METAL): rx6600_metal_bench.mm
	$(CXX) $(OBJCXXFLAGS) $< -o $@ $(METAL_LDFLAGS)

$(BIN_GL): rx6600_gl_bench.mm
	$(CXX) $(OBJCXXFLAGS) -DGL_SILENCE_DEPRECATION $< -o $@ $(GL_LDFLAGS)

$(BIN_PROBE): rx6600_gl_stutter_probe.mm
	$(CXX) $(OBJCXXFLAGS) -DGL_SILENCE_DEPRECATION $< -o $@ $(GL_LDFLAGS)

run-metal: $(BIN_METAL)
	./$(BIN_METAL)

run-gl: $(BIN_GL)
	./$(BIN_GL)

run-probe: $(BIN_PROBE)
	./$(BIN_PROBE)

run: $(BIN_METAL) $(BIN_GL)
	./$(BIN_METAL)
	./$(BIN_GL)

clean:
	rm -f $(BIN_METAL) $(BIN_GL) $(BIN_PROBE)
