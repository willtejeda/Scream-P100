# From engine-hy41: make -f bench/gguf.mk reader [experts]
CXX = g++-13
OUT = ../build/hy41-gguf
CPUFLAGS = -O3 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra
OBJECTS = $(OUT)/gguf_min.o $(OUT)/hy41_gguf.o
.PHONY: reader
reader: $(OUT)/mb_gguf
$(OUT):
	mkdir -p $@
$(OUT)/%.o: src/%.cpp | $(OUT)
	$(CXX) $(CPUFLAGS) -MMD -MP -c $< -o $@
$(OUT)/mb_gguf: bench/mb_gguf.cpp $(OBJECTS)
	$(CXX) $(CPUFLAGS) $^ -o $@
-include $(OBJECTS:.o=.d)

NVCC = /usr/local/cuda-12.9/bin/nvcc
CUDAFLAGS = -O3 -std=c++17 -arch=sm_60 -ccbin $(CXX) -lineinfo -diag-suppress 177
.PHONY: experts
experts: $(OUT)/mb_iq
$(OUT)/mb_iq: bench/mb_iq.cu $(OBJECTS) $(wildcard src/*.cuh) src/hy41_shapes.h
	$(NVCC) $(CUDAFLAGS) $< $(OBJECTS) -o $@
