# From engine-hy41: make -f bench/gguf.mk reader [experts]
CXX = g++-13
OUT = ../build/hy41-gguf
CPUFLAGS = -O3 -std=c++17 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra
OBJECTS = $(OUT)/gguf_min.o $(OUT)/hy41_gguf.o
.PHONY: reader reference
reference: $(OUT)/ref_rows.so
$(OUT)/ref_rows.so: ref/rows.cpp src/gguf_min.cpp src/hy41_gguf.cpp src/hy41_gguf.hpp src/hy41_iq3s.inc | $(OUT)
	$(CXX) $(CPUFLAGS) -fPIC -shared $(filter %.cpp,$^) -o $@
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

.PHONY: plan engine
plan: $(OUT)/mb_iq_plan
engine: $(OUT)/hy41-iq
$(OUT)/mb_iq_plan: bench/mb_iq_plan.cpp $(OBJECTS) src/hy41_iq_plan.hpp src/hy41_iq_dense.hpp src/hy41_engram.h
	$(CXX) $(CPUFLAGS) $< $(OBJECTS) -o $@
$(OUT)/hy41_cpu.o: CPUFLAGS += -mbmi2
$(OUT)/hy41-iq: src/hy41.cu $(OBJECTS) $(OUT)/hy41_cpu.o $(OUT)/q4e_serve.o $(wildcard src/*.cuh src/*.hpp src/*.h src/*.inc)
	$(NVCC) $(CUDAFLAGS) -DHY41_GGUF=1 $< $(OBJECTS) $(OUT)/hy41_cpu.o $(OUT)/q4e_serve.o -lpthread -lcublas -o $@
-include $(OUT)/hy41_cpu.d $(OUT)/q4e_serve.d
