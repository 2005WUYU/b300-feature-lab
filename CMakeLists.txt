cmake_minimum_required(VERSION 3.24)
project(b300_gpu_perf_calibrator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to Blackwell Ultra B300 accelerated architecture (103a)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "103a")
endif()

set(CU_SOURCES
    runner/main.cu
    probes/01_compute/single_isa_bench.cu
    probes/01_compute/sfu_bench.cu
    probes/01_compute/tensor_core_bench.cu
    probes/01_compute/pipeline_concurrency_bench.cu
    probes/01_compute/roofline_sweep_bench.cu
    probes/02_memory/hierarchy_topology_bench.cu
    probes/02_memory/access_matrix_bench.cu
    probes/02_memory/data_hazards_bench.cu
    probes/02_memory/special_patterns_bench.cu
    probes/03_movement/intra_sm_movement_bench.cu
    probes/03_movement/tma_bench.cu
    probes/03_movement/dma_and_overlap_bench.cu
    probes/04_interconnect_rdma/intra_and_nvlink_bench.cu
    probes/04_interconnect_rdma/ptx_rdma_and_consistency_bench.cu
    probes/05_consistency_atomics/fences_and_orderings_bench.cu
    probes/05_consistency_atomics/atomics_full_suite_bench.cu
)

add_executable(gpu_calibrator ${CU_SOURCES})

target_include_directories(gpu_calibrator PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/probes
    ${CMAKE_CURRENT_SOURCE_DIR}/fitters
)

target_compile_options(gpu_calibrator PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -O3
        --expt-relaxed-constexpr
        -lineinfo
        -Xcompiler=-Wall,-Wextra,-Wno-unused-parameter
    >
)

target_link_libraries(gpu_calibrator PRIVATE ${CMAKE_DL_LIBS})

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_custom_target(verify_isa
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_isa.py $<TARGET_FILE:gpu_calibrator> --arch sm_103a
        DEPENDS gpu_calibrator
        COMMENT "Running 100% template-instance ISA/SASS verification on compiled B300 micro-probes"
    )
    add_custom_target(verify_sass DEPENDS verify_isa)
endif()
