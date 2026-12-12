# NVIDIA B300 (Blackwell Ultra) Hardware Performance Calibrator - Standalone Makefile
# Default target architecture: NVIDIA B300 (Blackwell Ultra sm_103a)
# Override example for B200: make GPU_ARCH=sm_100a

NVCC       ?= nvcc
PYTHON     ?= python3
GPU_ARCH   ?= sm_103a

COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(GPU_ARCH))

BUILD_DIR  := build
TARGET     := $(BUILD_DIR)/gpu_calibrator

NVCC_FLAGS := -O3 -std=c++17 \
              -gencode arch=$(COMPUTE_ARCH),code=$(GPU_ARCH) \
              --expt-relaxed-constexpr \
              -lineinfo \
              -Xcompiler "-Wall -Wextra -Wno-unused-parameter" \
              -Iinclude -Iprobes -Ifitters

LDFLAGS    := -ldl

CU_SOURCES := \
    runner/main.cu \
    probes/01_compute/single_isa_bench.cu \
    probes/01_compute/sfu_bench.cu \
    probes/01_compute/tensor_core_bench.cu \
    probes/01_compute/pipeline_concurrency_bench.cu \
    probes/01_compute/roofline_sweep_bench.cu \
    probes/02_memory/hierarchy_topology_bench.cu \
    probes/02_memory/access_matrix_bench.cu \
    probes/02_memory/data_hazards_bench.cu \
    probes/02_memory/special_patterns_bench.cu \
    probes/03_movement/intra_sm_movement_bench.cu \
    probes/03_movement/tma_bench.cu \
    probes/03_movement/dma_and_overlap_bench.cu \
    probes/04_interconnect_rdma/intra_and_nvlink_bench.cu \
    probes/04_interconnect_rdma/ptx_rdma_and_consistency_bench.cu \
    probes/05_consistency_atomics/fences_and_orderings_bench.cu \
    probes/05_consistency_atomics/atomics_full_suite_bench.cu

CU_OBJECTS := $(patsubst %.cu,$(BUILD_DIR)/%.o,$(CU_SOURCES))

.PHONY: all clean verify-isa verify-sass run-quick run-full fit-b300-profile

all: $(TARGET)

$(TARGET): $(CU_OBJECTS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -MMD -MP -c $< -o $@

-include $(CU_OBJECTS:.o=.d)

verify-isa: $(TARGET)
	$(PYTHON) scripts/verify_isa.py $(TARGET) --arch $(GPU_ARCH)

verify-sass: verify-isa

run-quick: $(TARGET)
	@mkdir -p profiles
	./$(TARGET) --suite all --quick --output profiles/b300_quick_profile.json

run-full: $(TARGET)
	@mkdir -p profiles
	./$(TARGET) --suite all --output profiles/b300_sm103a_profile.json

fit-b300-profile:
	PYTHONPATH=fitters $(PYTHON) fitters/b300_profile_fitter.py \
		--input profiles/b300_sm103a_profile.json \
		--output profiles/b300_modeler_profile.json

clean:
	rm -rf $(BUILD_DIR)

.PHONY: test
test:
	$(PYTHON) -B -m unittest discover -s fitters
	$(PYTHON) -B -m unittest discover -s scripts/isa_checks
	$(PYTHON) -B -m unittest scripts.calibration_checks.test_calibration
	$(PYTHON) -B scripts/verify_isa.py --self-test
