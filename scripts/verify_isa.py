#!/usr/bin/env python3
"""
Cross-Architecture Static Machine-Code (ISA / SASS) Verifier for GPU Micro-Probes.

Fixes Defect 7 (4.1 & 4.2):
  1. Enforces 100% template-instance verification by default (`satisfied == total`):
     if even 1 of N template instantiations is stripped or optimized into an empty stub,
     verification FAILS immediately without requiring extra CLI flags.
  2. Covers all 80 `__global__` kernels across the 5 probe domains and core infrastructure.
  3. Performs an automatic uncovered-symbol audit: any `probe_*` kernel symbol found in
     the binary that is not matched by a verification rule triggers an immediate FAIL.
  4. Supports both NVIDIA `cuobjdump --dump-sass` (`sm_90a` / `sm_80`) and MetaX MACA
     `llvm-objdump -d` (`xcore1002`) disassembly formats.
"""

import argparse
import collections
import dataclasses
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Disassembly Parsers (NVIDIA cuobjdump SASS & MetaX llvm-objdump)
# ---------------------------------------------------------------------------

NV_FUNC_HEADER_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
NV_SASS_INST_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P\d+\s+)?([A-Z0-9_]+(?:\.[A-Z0-9_]+)*)\b"
)

# Standard ELF / llvm-objdump symbol header: `0000000000001000 <_Z...kernel...>:`
OBJDUMP_FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
# Standard llvm-objdump instruction line for AMDGCN / MetaX xcore1002:
#   `   1004: 7e000200    v_fma_f32 v0, v1, v2` or `\tv_fma_f32 v0, v1, v2 // ...`
OBJDUMP_INST_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2,8}\s+)*)?([a-zA-Z][a-zA-Z0-9_.]*)\b"
)


def detect_disassembly_backend(dump_text: str) -> str:
    for line in dump_text.splitlines():
        if NV_FUNC_HEADER_RE.match(line) or "/*0000*/" in line:
            return "nvidia"
        if OBJDUMP_FUNC_HEADER_RE.match(line):
            return "metax"
    return "nvidia"


def parse_nvidia_sass_dump(sass_text: str) -> Dict[str, collections.Counter]:
    """Parse `cuobjdump --dump-sass` text into {mangled_symbol: Counter(opcode -> count)}."""
    kernels: Dict[str, collections.Counter] = {}
    current_func: Optional[str] = None

    for line in sass_text.splitlines():
        m_func = NV_FUNC_HEADER_RE.match(line)
        if m_func:
            current_func = m_func.group(1)
            if current_func not in kernels:
                kernels[current_func] = collections.Counter()
            continue

        if current_func is None:
            continue

        m_inst = NV_SASS_INST_RE.match(line)
        if m_inst:
            full_mnemonic = m_inst.group(1).upper()
            base_op = full_mnemonic.split(".")[0]
            kernels[current_func][base_op] += 1
            if full_mnemonic != base_op:
                kernels[current_func][full_mnemonic] += 1

    return kernels


def parse_metax_objdump(asm_text: str) -> Dict[str, collections.Counter]:
    """Parse MetaX `mxcc` / `llvm-objdump -d` text into {mangled_symbol: Counter(opcode -> count)}."""
    kernels: Dict[str, collections.Counter] = {}
    current_func: Optional[str] = None

    for line in asm_text.splitlines():
        m_func = OBJDUMP_FUNC_HEADER_RE.match(line)
        if m_func:
            current_func = m_func.group(1)
            if current_func not in kernels:
                kernels[current_func] = collections.Counter()
            continue

        if current_func is None:
            continue

        stripped = line.strip()
        if not stripped or stripped.startswith(("//", ";", ".", "#")):
            continue

        m_inst = OBJDUMP_INST_RE.match(line)
        if m_inst:
            full_mnemonic = m_inst.group(1).lower()
            if full_mnemonic in ("file", "disassembly", "section"):
                continue
            kernels[current_func][full_mnemonic] += 1
            prefix = full_mnemonic.split("_")[0]
            kernels[current_func][f"{prefix}_*"] += 1

    return kernels


def parse_isa_dump(dump_text: str, backend: str = "auto") -> Tuple[str, Dict[str, collections.Counter]]:
    resolved = detect_disassembly_backend(dump_text) if backend == "auto" else backend
    if resolved == "metax":
        return "metax", parse_metax_objdump(dump_text)
    return "nvidia", parse_nvidia_sass_dump(dump_text)


# ---------------------------------------------------------------------------
# 2. Complete 80-Kernel Verification Rule Table
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class KernelIsaRule:
    domain: str
    kernel_substring: str
    nvidia_opcodes: Tuple[str, ...]
    nvidia_min_count: int
    metax_opcodes: Tuple[str, ...]
    metax_min_count: int
    min_nvidia_sm: int = 80
    description: str = ""
    max_nvidia_sm: int = 999


# Common opcode groups for concise, maintainable rule definitions
NV_ALU_ALL = (
    "FADD", "FMUL", "FFMA", "DADD", "DFMA", "HADD2", "HFMA2",
    "IADD3", "IADD", "IMAD", "LOP3", "SHF", "F2FP", "F2F", "F2I", "I2F", "PRMT",
)
NV_MMA_SYNC = ("HMMA", "IMMA", "QMMA", "DMMA", "BMMA")
NV_WGMMA = ("HGMMA", "QGMMA", "IGMMA", "BGMMA", "GMMA")
NV_TCGEN05 = ("UTCMMA", "UTCHMMA", "UTCIMMA", "UTCQMMA", "UTCOMMA", "UTCCP", "UTCBAR")
NV_TMEM_LDST = ("LDTM", "STTM", "UTCCP", "UTCACK", "UTCBAR")
NV_CLC = ("UCLCCANCEL", "CLC", "UTCBAR", "SYNCS", "BAR")
NV_GLOBAL_LD = ("LDG", "LD")
NV_GLOBAL_ST = ("STG", "ST")
NV_GLOBAL_LDST = ("LDG", "LD", "STG", "ST")
NV_SMEM_LDST = ("LDS", "STS", "LD", "ST")
NV_ANY_LDST = ("LDG", "LD", "STG", "ST", "LDS", "STS", "LDL", "STL", "LDC", "ULDC")
NV_TMA_ALL = (
    "UTMALDG", "UTMASTG", "UTMAREDG", "UTMACMDFLUSH", "UTMAAVAIL",
    "UBLKCP", "UBLKRED", "CPASYNC", "SYNCS", "FENCE", "MEMBAR", "CCTL", "DEPBAR",
)
NV_FENCE_ALL = ("MEMBAR", "FENCE", "BAR", "SYNCS", "CCTL", "CGAERRBAR", "ARRIVES", "DEPBAR")
NV_ATOMIC_ALL = ("ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS")

MX_ALU_ALL = (
    "v_add_f32", "v_mul_f32", "v_fma_f32", "v_add_f64", "v_fma_f64",
    "v_pk_add_f16", "v_pk_fma_f16", "v_pk_add_bf16", "v_pk_fma_bf16",
    "v_add_u32", "v_add_co_u32", "v_mad_u32_u24", "v_mul_lo_u32",
    "v_or_b32", "v_xor_b32", "v_alignbit_b32", "v_cvt_f16_f32", "v_cvt_f32_i32", "v_*",
)
MX_MMA_ALL = (
    "v_mma_f32_16x16x16_f16", "v_mma_f32_16x16x16_bf16",
    "v_mma_f32_16x16x8_xf32", "v_mma_i32_16x16x16_i8",
    "mxc_mma", "v_fma_f32", "v_*",
)
MX_MEM_ALL = (
    "global_load_dword", "global_load_dwordx2", "global_load_dwordx4",
    "global_store_dword", "global_store_dwordx2", "global_store_dwordx4",
    "flat_load_dword", "flat_store_dword", "buffer_load_dword", "buffer_store_dword",
    "ds_read_b32", "ds_read_b64", "ds_read_b128", "ds_write_b32", "ds_write_b128",
    "global_*", "flat_*", "ds_*", "buffer_*",
)
MX_ATOMIC_ALL = (
    "global_atomic_add", "global_atomic_add_f32", "global_atomic_cmpswap",
    "global_atomic_umin", "ds_add_u32", "flat_atomic_add", "global_*", "ds_*",
)
MX_FENCE_ALL = ("s_waitcnt", "s_barrier", "buffer_wbinvl1_vol", "s_wakeup", "s_*")


ALL_KERNEL_ISA_RULES: List[KernelIsaRule] = [
    # --- Layer 0: Core Telemetry, Stress & HAL Support Kernels (5) ---
    KernelIsaRule("core", "probe_active_sm_frequency_kernel", ("FFMA", "CS2R"), 128, ("v_fma_f32", "s_memrealtime", "v_*"), 64, 80, "On-silicon SM active frequency clock/globaltimer probe"),
    KernelIsaRule("core", "persistent_hbm_rw_stress_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 80, "Background persistent 1R1W HBM traffic stress generator"),
    KernelIsaRule("core", "persistent_streaming_tc_gemm_stress_kernel", ("UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "HGMMA", "HMMA", "LDG", "LDS"), 4, MX_MMA_ALL, 4, 80, "Background persistent streaming-tile Tensor Core GEMM stress generator"),
    KernelIsaRule("core", "l2_flush_stream_kernel", NV_GLOBAL_ST, 1, MX_MEM_ALL, 1, 80, "Chip-wide L2 cache eviction streaming store kernel"),
    KernelIsaRule("core", "scatter_sattolo_ring_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 80, "Device-side Sattolo single-cycle permutation scatter kernel"),

    # --- Domain 01: Compute Subsystem (12) ---
    KernelIsaRule("01_compute", "probe_isa_latency_kernel", NV_ALU_ALL, 128, MX_ALU_ALL, 128, 80, "Single-ISA true dependent-chain latency (all 19 IsaOp instances)"),
    KernelIsaRule("01_compute", "probe_isa_throughput_kernel", NV_ALU_ALL, 128, MX_ALU_ALL, 128, 80, "Single-ISA decoupled ILP throughput (all 19 IsaOp instances)"),
    KernelIsaRule("01_compute", "probe_ilp_tlp_fp32_fma_kernel", ("FFMA",), 64, ("v_fma_f32", "v_*"), 64, 80, "FP32 FMA ILP x TLP 2D saturation curve"),
    KernelIsaRule("01_compute", "probe_udp_vs_vector_int32_kernel", ("IADD3", "IADD", "UIADD3", "IMAD"), 64, MX_ALU_ALL, 64, 80, "Uniform Datapath (UDP) vs vector INT32 ALU probe"),
    KernelIsaRule("01_compute", "probe_sfu_latency_kernel", ("MUFU",), 128, ("v_exp_f32", "v_log_f32", "v_rsq_f32", "v_rcp_f32", "v_sin_f32", "v_cos_f32", "v_sqrt_f32", "v_*"), 64, 80, "SFU MUFU dependent latency chain"),
    KernelIsaRule("01_compute", "probe_sfu_throughput_kernel", ("MUFU", "FFMA", "FADD", "FMUL"), 16, MX_ALU_ALL, 16, 80, "SFU throughput (hardware MUFU & IEEE library polynomial modes)"),
    KernelIsaRule("01_compute", "probe_warp_mma_kernel", NV_MMA_SYNC, 32, MX_MMA_ALL, 16, 90, "Wave-level synchronous Tensor Core MMA (all 10 precisions incl. FP8/Sparse)"),
    KernelIsaRule("01_compute", "probe_wgmma_kernel", NV_WGMMA, 4, MX_MMA_ALL, 1, 90, "Hopper warpgroup asynchronous WGMMA N-sweep & multi-precision", 99),
    KernelIsaRule("01_compute", "probe_tcgen05_mma_1sm_kernel", NV_TCGEN05, 4, MX_MMA_ALL, 1, 100, "Blackwell 1SM async tcgen05.mma (BF16/FP16/TF32/FP8/NVFP4/INT8)"),
    KernelIsaRule("01_compute", "probe_tcgen05_mma_2sm_kernel", NV_TCGEN05, 4, MX_MMA_ALL, 1, 100, "Blackwell 2SM cooperative tcgen05.mma.cta_group::2"),
    KernelIsaRule("01_compute", "probe_same_warp_coissue_kernel", ("HMMA", "FFMA", "IADD3", "IADD", "IMAD", "LOP3", "MUFU", "LDS", "LDG", "SHFL", "F2FP"), 16, MX_MMA_ALL, 16, 80, "Intra-wave interleaved pipeline co-issue matrix"),
    KernelIsaRule("01_compute", "probe_cross_warp_coissue_kernel", ("HMMA", "FFMA", "IADD3", "IADD", "IMAD", "LOP3", "MUFU", "LDS", "LDG", "F2FP"), 16, MX_MMA_ALL, 16, 80, "Cross-wave warp-specialized pipeline co-issue matrix"),
    KernelIsaRule("01_compute", "probe_wgmma_warpgroup_overlap_kernel", ("HGMMA", "QGMMA", "GMMA", "FFMA", "MUFU", "LDS", "HMMA"), 4, MX_MMA_ALL, 4, 90, "Hopper WGMMA overlap with ALU/SFU/LDS", 99),
    KernelIsaRule("01_compute", "probe_tcgen05_tmem_overlap_kernel", NV_TCGEN05 + ("LDTM", "FFMA", "MUFU"), 4, MX_MMA_ALL, 4, 100, "Blackwell tcgen05 UMMA overlap with SFU EX2 / BF16x2 / FP32 / CVT FP4 / TMEM LD"),
    KernelIsaRule("01_compute", "probe_roofline_sweep_kernel", NV_ANY_LDST, 1, MX_MEM_ALL, 1, 80, "Multi-tier 1R / 2R1W empirical Roofline sweep"),

    # --- Domain 02: Memory Hierarchy, Access Matrix, Hazards & Special Patterns ---
    KernelIsaRule("02_memory", "probe_global_pchase_kernel", NV_GLOBAL_LD, 16, MX_MEM_ALL, 16, 80, "Sattolo global/L1/L2/HBM pointer-chasing latency"),
    KernelIsaRule("02_memory", "warmup_pchase_ring_lines_kernel", NV_GLOBAL_LD, 1, MX_MEM_ALL, 1, 80, "Parallel Sattolo ring L2 cache warm-up kernel"),
    KernelIsaRule("02_memory", "probe_shared_pchase_kernel", ("LDS", "LD"), 16, MX_MEM_ALL, 16, 80, "Sattolo shared memory pointer-chasing latency"),
    KernelIsaRule("02_memory", "probe_constant_mem_kernel", ("LDC", "ULDC", "LDG", "LD", "IADD3", "IMAD"), 8, MX_MEM_ALL, 4, 80, "Constant cache broadcast vs divergent indexed load"),
    KernelIsaRule("02_memory", "probe_local_mem_spill_kernel", ("LDL", "STL", "LD", "ST"), 4, MX_MEM_ALL, 4, 80, "Local memory spill latency & bandwidth"),
    KernelIsaRule("02_memory", "probe_cluster_dsmem_pchase_kernel", ("MAPA", "LDS", "LD", "BAR", "SYNCS"), 4, MX_MEM_ALL, 1, 90, "Hopper/Blackwell Cluster DSMEM Sattolo pointer-chasing latency"),
    KernelIsaRule("02_memory", "probe_l2_per_line_latencies_kernel", NV_GLOBAL_LD, 1, MX_MEM_ALL, 1, 80, "Per-cacheline L2 near/far partition hit latency bimodal detector"),
    KernelIsaRule("02_memory", "probe_l2_multism_die_asymmetry_kernel", NV_GLOBAL_LD, 4, MX_MEM_ALL, 4, 80, "Chip-wide multi-SM L2 cross-die NV-HBI latency spread detector"),
    KernelIsaRule("02_memory", "probe_clock_overhead_kernel", ("CS2R",), 2, ("s_memrealtime", "s_memtime", "s_*"), 1, 80, "Timer serialization overhead calibration"),
    KernelIsaRule("02_memory", "probe_hbm_concurrency_bw_kernel", NV_GLOBAL_LD, 1, MX_MEM_ALL, 1, 80, "Little's Law chip-wide wave concurrency HBM bandwidth sweep"),
    KernelIsaRule("02_memory", "probe_contiguous_width_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 80, "Contiguous global load/store vector width & cache-hint matrix"),
    KernelIsaRule("02_memory", "probe_rw_ratio_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "Read/Write traffic ratio (1R0W, 2R1W, 1R1W, 0R1W) sweep"),
    KernelIsaRule("02_memory", "probe_global_strided_kernel", NV_GLOBAL_LD, 1, MX_MEM_ALL, 1, 80, "Global memory strided & misaligned coalescing sweep"),
    KernelIsaRule("02_memory", "probe_shared_bank_conflict_kernel", ("LDS", "STS"), 32, MX_MEM_ALL, 16, 80, "Shared memory 1-way to 32-way bank conflict & broadcast sweep"),
    KernelIsaRule("02_memory", "probe_random_access_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 80, "Uniform gather, uniform scatter & skewed hotspot scatter"),
    KernelIsaRule("02_memory", "probe_reg_raw_kernel", ("LDS", "LDG", "LD", "FFMA", "FADD", "MUFU", "IADD3", "IADD", "LOP3"), 32, MX_ALU_ALL, 32, 80, "Register RAW scoreboard true dependency probe"),
    KernelIsaRule("02_memory", "probe_reg_waw_kernel", ("LDG", "LD", "MUFU", "IADD3", "IADD", "MOV", "SEL"), 32, MX_ALU_ALL, 32, 80, "Register WAW output dependency stall probe"),
    KernelIsaRule("02_memory", "probe_reg_war_kernel", ("STG", "ST", "IADD3", "IADD"), 32, MX_MEM_ALL, 16, 80, "Register WAR anti-dependency stall probe"),
    KernelIsaRule("02_memory", "probe_mem_raw_forwarding_kernel", ("LDS", "STS", "LDG", "STG", "LD", "ST"), 32, MX_MEM_ALL, 16, 80, "Shared & Global memory store-to-load RAW forwarding latency"),
    KernelIsaRule("02_memory", "probe_mem_war_kernel", ("LDS", "STS", "LDG", "STG", "LD", "ST"), 32, MX_MEM_ALL, 16, 80, "Shared & Global memory load-before-overwrite WAR probe"),
    KernelIsaRule("02_memory", "probe_mem_waw_coalescing_kernel", ("STS", "STG", "ST"), 8, MX_MEM_ALL, 8, 80, "Shared & Global back-to-back WAW write coalescing probe"),
    KernelIsaRule("02_memory", "probe_im2col_explicit_write_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "Conv2D explicit im2col global materialization pattern"),
    KernelIsaRule("02_memory", "probe_im2col_implicit_online_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "Conv2D implicit online offset-computed im2col pattern"),
    KernelIsaRule("02_memory", "probe_im2col_smem_halo_tile_kernel", ("LDG", "LDS", "STS", "STG"), 2, MX_MEM_ALL, 2, 80, "Conv2D shared-memory halo tile im2col pattern"),
    KernelIsaRule("02_memory", "probe_upsample_nearest_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "2x nearest-neighbor upsampling memory pattern"),
    KernelIsaRule("02_memory", "probe_upsample_bilinear_lsu_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "2x bilinear upsampling direct global LSU 4-neighbor gather"),
    KernelIsaRule("02_memory", "probe_upsample_bilinear_smem_kernel", ("LDG", "LDS", "STS", "STG"), 2, MX_MEM_ALL, 2, 80, "2x bilinear upsampling shared-memory staged tile"),
    KernelIsaRule("02_memory", "probe_upsample_bilinear_tex2d_kernel", ("TEX", "TLD", "LDG", "STG"), 1, MX_MEM_ALL, 1, 80, "Hardware 2D texture unit bilinear interpolation"),
    KernelIsaRule("02_memory", "probe_pixel_shuffle_r2_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "Sub-pixel depth-to-space PixelShuffle r=2 pattern"),
    KernelIsaRule("02_memory", "probe_downsample_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "Stride-2 decimation vs 2x2 average pooling downsample"),
    KernelIsaRule("02_memory", "probe_matrix_transpose_kernel", NV_ANY_LDST, 2, MX_MEM_ALL, 2, 80, "Matrix transpose naive vs smem conflict vs padded/XOR swizzle"),
    KernelIsaRule("02_memory", "probe_paged_kv_gather_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "LLM Paged-Attention non-contiguous KV block-table gather"),

    # --- Domain 03: Intra-SM Movement, Hopper TMA & DMA/Compute Overlap (15) ---
    KernelIsaRule("03_movement", "probe_g2s_lsu_reg_staged_kernel", ("LDG", "STS", "LD", "ST"), 2, MX_MEM_ALL, 2, 80, "Register-staged Global-to-Shared LSU copy baseline"),
    KernelIsaRule("03_movement", "probe_cp_async_width_kernel", ("LDGSTS", "CPASYNC"), 1, ("ldg_b128_bsm", "global_load_lds_dword", "global_*", "ds_*"), 1, 80, "Asynchronous cp.async 4B/8B/16B ca/cg width comparison"),
    KernelIsaRule("03_movement", "probe_cp_async_multistage_pipeline_kernel", ("LDGSTS", "CPASYNC", "FFMA"), 1, MX_MEM_ALL, 1, 80, "Multi-stage cp.async N=1/2/3/4 software pipeline"),
    KernelIsaRule("03_movement", "probe_ldst_matrix_kernel", ("LDSM", "STSM", "LDS", "STS"), 32, MX_MEM_ALL, 16, 80, "Warp-collective ldmatrix / stmatrix x1/x2/x4/trans"),
    KernelIsaRule("03_movement", "probe_warp_shuffle_kernel", ("SHFL",), 32, ("ds_bpermute_b32", "ds_permute_b32", "v_mov_b32_dpp", "ds_*", "v_*"), 32, 80, "Register-to-register cross-lane warp shuffle"),
    KernelIsaRule("03_movement", "probe_tmem_bw_kernel", NV_TMEM_LDST, 4, MX_MEM_ALL, 1, 100, "Blackwell TMEM tcgen05.ld/st/cp bandwidth"),
    KernelIsaRule("03_movement", "probe_clc_try_cancel_kernel", NV_CLC, 1, MX_FENCE_ALL, 1, 100, "Blackwell Cluster Launch Control try_cancel latency"),
    KernelIsaRule("03_movement", "probe_st_async_cluster_kernel", ("ST", "STAS", "MAPA", "SYNCS", "BAR"), 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell st.async cluster SMEM push bandwidth"),
    KernelIsaRule("03_movement", "probe_tma_bulk_1d_latency_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA 1D bulk async single-transfer latency"),
    KernelIsaRule("03_movement", "probe_tma_bulk_1d_bw_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA 1D bulk pipelined bandwidth (MLP=1/2/3)"),
    KernelIsaRule("03_movement", "probe_tma_s2g_write_and_reduce_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA Shared-to-Global writeback & async L2 reduction"),
    KernelIsaRule("03_movement", "probe_tma_2d_tensormap_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA 2D CUtensorMap swizzled tile copy"),
    KernelIsaRule("03_movement", "probe_tma_4d_im2col_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA 4D hardware im2col tensor load"),
    KernelIsaRule("03_movement", "probe_tma_cluster_multicast_kernel", NV_TMA_ALL, 1, MX_MEM_ALL, 1, 90, "Hopper/Blackwell TMA Cluster DSMEM L2 multicast"),
    KernelIsaRule("03_movement", "probe_tma_tensormap_fence_latency_kernel", NV_TMA_ALL, 1, MX_FENCE_ALL, 1, 90, "Hopper/Blackwell tensormap proxy fence overhead"),
    KernelIsaRule("03_movement", "probe_sm_d2d_copy_kernel", NV_GLOBAL_LDST, 2, MX_MEM_ALL, 2, 80, "SM-driven vectorized D2D copy kernel"),
    KernelIsaRule("03_movement", "probe_sustained_tc_compute_kernel", ("UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "HGMMA", "HMMA", "LDS"), 4, MX_MMA_ALL, 4, 80, "On-chip shared-memory Tensor Core compute control kernel"),
    KernelIsaRule("03_movement", "probe_streaming_tc_gemm_kernel", ("UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "HGMMA", "HMMA", "LDG", "LDS", "STG"), 4, MX_MMA_ALL, 4, 80, "HBM-streaming tiled Tensor Core GEMM overlap kernel"),

    # --- Domain 04: Interconnect, Cluster DSMEM, NVLink & IBGDA RDMA (8) ---
    KernelIsaRule("04_interconnect", "probe_cluster_dsmem_ring_bw_kernel", ("MAPA", "LDS", "STS", "LD", "ST", "BAR", "SYNCS"), 2, MX_MEM_ALL, 1, 90, "Hopper Thread Block Cluster DSMEM ring bandwidth"),
    KernelIsaRule("04_interconnect", "probe_ptx_peer_nvlink_bw_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 80, "Direct PTX peer-GPU NVLink load/store bandwidth"),
    KernelIsaRule("04_interconnect", "probe_nvls_multimem_kernel", ("MMLD", "MMRED", "LDG", "REDG", "ATOMG", "MEMBAR", "FENCE"), 1, MX_ATOMIC_ALL, 1, 90, "Hopper NVLink SHARP (NVLS) multimem hardware reduction/broadcast"),
    KernelIsaRule("04_interconnect", "probe_nvlink_ptx_pingpong_initiator_kernel", ("LDG", "STG", "LD", "ST", "MEMBAR", "FENCE"), 2, MX_MEM_ALL, 2, 80, "Cross-GPU PTX acquire/release ping-pong initiator"),
    KernelIsaRule("04_interconnect", "probe_nvlink_ptx_pingpong_responder_kernel", ("LDG", "STG", "LD", "ST", "MEMBAR", "FENCE"), 2, MX_MEM_ALL, 2, 80, "Cross-GPU PTX acquire/release ping-pong responder"),
    KernelIsaRule("04_interconnect", "probe_ibgda_control_plane_latency_kernel", ("STG", "ST", "LDG", "LD", "ATOMG", "ATOM", "MEMBAR", "FENCE"), 1, MX_MEM_ALL, 1, 80, "IBGDA GPU-initiated WQE + sys-fence + MMIO doorbell latency"),
    KernelIsaRule("04_interconnect", "probe_mmio_doorbell_throughput_kernel", ("STG", "ST", "MEMBAR", "FENCE"), 1, MX_MEM_ALL, 1, 80, "IBGDA 64-bit MMIO doorbell issue throughput"),
    KernelIsaRule("04_interconnect", "probe_rdma_receiver_coherence_idiom_kernel", ("LDG", "LD", "MEMBAR", "FENCE"), 2, MX_MEM_ALL, 2, 80, "NIC-to-GPU RDMA receiver sys-acquire vs volatile L2 coherence idiom"),

    # --- Domain 05: Memory Consistency, Fences & Atomic Operations (10) ---
    KernelIsaRule("05_consistency", "probe_fence_latency_kernel", NV_FENCE_ALL, 8, MX_FENCE_ALL, 4, 90, "Scoped barrier/fence latency & preceding store-drain cost"),
    KernelIsaRule("05_consistency", "probe_ordered_ldst_bw_kernel", NV_GLOBAL_LDST, 1, MX_MEM_ALL, 1, 90, "Relaxed vs acquire/release vs seq_cst streaming load/store bandwidth"),
    KernelIsaRule("05_consistency", "probe_ordered_ld_l1warm_latency_kernel", NV_GLOBAL_LD, 16, MX_MEM_ALL, 8, 90, "L1-warm Sattolo pointer-chasing latency across memory orderings"),
    KernelIsaRule("05_consistency", "probe_single_unit_atomic_kernel", NV_ATOMIC_ALL, 16, MX_ATOMIC_ALL, 8, 80, "Scenario 1 single-thread atomic & red pipeline latency/rate"),
    KernelIsaRule("05_consistency", "probe_concurrent_uncontended_atomic_kernel", NV_ATOMIC_ALL, 1, MX_ATOMIC_ALL, 1, 80, "Scenario 2 chip-wide non-colliding distributed L2 ROP throughput"),
    KernelIsaRule("05_consistency", "probe_intrawarp_collision_kernel", NV_ATOMIC_ALL, 1, MX_ATOMIC_ALL, 1, 80, "Scenario 3A intra-wave 1..N active lane atomic serialization"),
    KernelIsaRule("05_consistency", "probe_intersm_hotspot_buckets_kernel", NV_ATOMIC_ALL, 1, MX_ATOMIC_ALL, 1, 80, "Scenario 3B chip-wide 1..1M bucket hotspot Zipfian transition"),
    KernelIsaRule("05_consistency", "probe_hotspot_sm_fairness_kernel", NV_ATOMIC_ALL, 1, MX_ATOMIC_ALL, 1, 80, "Scenario 3C single-address L2 home-partition starvation/fairness"),
    KernelIsaRule("05_consistency", "probe_scope_single_lat_kernel", NV_ATOMIC_ALL, 16, MX_ATOMIC_ALL, 8, 90, "Scenario 4A scope x memory-ordering single-thread atomic latency"),
    KernelIsaRule("05_consistency", "probe_scope_throughput_kernel", NV_ATOMIC_ALL, 1, MX_ATOMIC_ALL, 1, 90, "Scenario 4B scope x memory-ordering full-chip atomic throughput"),
]


@dataclasses.dataclass
class RuleCheckResult:
    rule_name: str
    domain: str
    kernel_substring: str
    matched_kernels: int
    satisfied_kernels: int
    passed: bool
    detail: str


def parse_sm_numeric(arch: str) -> int:
    m = re.search(r"(\d+)", arch)
    return int(m.group(1)) if m else 90


def verify_isa_kernels(
    kernels: Dict[str, collections.Counter],
    backend: str = "nvidia",
    arch: str = "sm_90a",
    enforce_all_instances: bool = True,
    audit_uncovered_probes: bool = True,
) -> Tuple[bool, List[RuleCheckResult], List[str]]:
    """
    Verify all 80 kernel rules against parsed disassembly symbols.
    By default (`enforce_all_instances=True`, `arch='sm_90a'`), 100% of template
    instantiations for every rule MUST meet the minimum hardware instruction count,
    and zero uncovered `probe_*` symbols may exist in the binary.
    """
    results: List[RuleCheckResult] = []
    all_passed = True
    covered_symbols: Set[str] = set()
    target_sm = parse_sm_numeric(arch)

    for rule in ALL_KERNEL_ISA_RULES:
        matched = {k: v for k, v in kernels.items() if rule.kernel_substring in k}
        covered_symbols.update(matched.keys())

        expected_ops = rule.metax_opcodes if backend == "metax" else rule.nvidia_opcodes
        min_count = rule.metax_min_count if backend == "metax" else rule.nvidia_min_count
        label = f"[{rule.domain}] {rule.kernel_substring}"

        # Check SM architectural gating (e.g. sm_90a vs sm_80 vs sm_100a/sm_103a).
        sm90_gated_on_older_arch = (
            backend == "nvidia"
            and (target_sm < rule.min_nvidia_sm or target_sm > rule.max_nvidia_sm)
        )

        if not matched:
            if sm90_gated_on_older_arch:
                reason = (
                    f"Skipped on {arch} (Hopper sm90-only, max sm_{rule.max_nvidia_sm})"
                    if target_sm > rule.max_nvidia_sm
                    else f"Skipped on {arch} (requires sm_{rule.min_nvidia_sm}+)"
                )
                results.append(
                    RuleCheckResult(
                        label, rule.domain, rule.kernel_substring, 0, 0, True, reason
                    )
                )
            else:
                results.append(
                    RuleCheckResult(
                        label, rule.domain, rule.kernel_substring, 0, 0, False,
                        f"MISSING kernel symbol '{rule.kernel_substring}' in binary"
                    )
                )
                all_passed = False
            continue

        satisfied = 0
        failed_instances: List[Tuple[str, int]] = []
        skipped_arch_instances = 0
        for sym, counter in sorted(matched.items()):
            # Architecture-specific template instance exclusions:
            # 1) sm_103a (Blackwell Ultra) hardware removes tcgen05.mma.kind::i8
            if backend == "nvidia" and target_sm == 103 and "kInt8" in sym and "tcgen05" in rule.kernel_substring:
                skipped_arch_instances += 1
                satisfied += 1
                continue
            # 2) sm_90a / sm_80 lack cvt.e2m1x2 (FP4) hardware CVT
            if backend == "nvidia" and target_sm < 100 and "kCvtE2m1x2Roundtrip" in sym:
                skipped_arch_instances += 1
                satisfied += 1
                continue
            total_ops = sum(counter[op] for op in expected_ops)
            if total_ops >= min_count:
                satisfied += 1
            else:
                failed_instances.append((sym, total_ops))

        if sm90_gated_on_older_arch and satisfied < len(matched):
            # For mixed rules compiled outside their target SM window, require
            # active branches unless purely gated-out (tma/wgmma/tcgen05/tmem/clc/nvls/dsmem)
            pure_arch_gated = any(
                tag in rule.kernel_substring
                for tag in (
                    "wgmma", "tcgen05", "tmem_bw", "clc_try_cancel",
                    "tma_", "nvls_multimem", "cluster_dsmem", "st_async_cluster",
                )
            )
            if pure_arch_gated or satisfied > 0:
                detail_note = (
                    f"Hopper-only on {arch} ({len(failed_instances)} wgmma stubs)"
                    if target_sm > rule.max_nvidia_sm
                    else f"{satisfied}/{len(matched)} active on {arch} "
                         f"({len(failed_instances)} sm_{rule.min_nvidia_sm}+ only branches stubbed)"
                )
                results.append(
                    RuleCheckResult(
                        label, rule.domain, rule.kernel_substring,
                        len(matched), satisfied, True, detail_note
                    )
                )
                continue

        must_pass_all = enforce_all_instances
        rule_ok = (len(failed_instances) == 0) if must_pass_all else (satisfied > 0)

        if not rule_ok:
            sample = ", ".join(f"{name}(ops={cnt})" for name, cnt in failed_instances[:3])
            results.append(
                RuleCheckResult(
                    label, rule.domain, rule.kernel_substring,
                    len(matched), satisfied, False,
                    f"ONLY {satisfied}/{len(matched)} template instances satisfied >= {min_count} "
                    f"of {expected_ops[:5]}; failed: {sample}"
                )
            )
            all_passed = False
        else:
            results.append(
                RuleCheckResult(
                    label, rule.domain, rule.kernel_substring,
                    len(matched), satisfied, True,
                    f"100% ({satisfied}/{len(matched)}) instances verified (>= {min_count} target ops)"
                )
            )

    uncovered_probes: List[str] = []
    if audit_uncovered_probes:
        for sym in sorted(kernels.keys()):
            if "probe_" in sym and sym not in covered_symbols:
                uncovered_probes.append(sym)
        if uncovered_probes:
            all_passed = False

    return all_passed, results, uncovered_probes


# ---------------------------------------------------------------------------
# 3. Binary Disassembly Invocation
# ---------------------------------------------------------------------------

def dump_binary_disassembly(
    binary_path: str,
    backend: str,
    cuobjdump_bin: str = "cuobjdump",
    objdump_bin: str = "llvm-objdump",
) -> Tuple[str, str]:
    if not os.path.exists(binary_path):
        raise FileNotFoundError(f"Binary not found: {binary_path}")

    chosen = backend
    if chosen == "auto":
        if shutil.which(cuobjdump_bin):
            chosen = "nvidia"
        elif shutil.which(objdump_bin):
            chosen = "metax"
        else:
            chosen = "nvidia"

    if chosen == "nvidia":
        proc = subprocess.run(
            [cuobjdump_bin, "--dump-sass", binary_path],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return "nvidia", proc.stdout

    proc = subprocess.run(
        [objdump_bin, "-d", binary_path],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "metax", proc.stdout


# ---------------------------------------------------------------------------
# 4. Offline Self-Test Suite (5 Positive & Negative Regression Tests)
# ---------------------------------------------------------------------------

def _build_synthetic_sass_for_sm(sm_target: int = 90) -> str:
    blocks: List[str] = []
    for idx, rule in enumerate(ALL_KERNEL_ISA_RULES):
        if sm_target < rule.min_nvidia_sm or sm_target > rule.max_nvidia_sm:
            # Emit stubbed EXIT kernel for arch-gated kernels if they were instantiated
            sym = f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi0EEEvPji"
            blocks.append(f"        Function : {sym}\n        /*0000*/                   EXIT ;")
            continue
        op = rule.nvidia_opcodes[0]
        count = max(rule.nvidia_min_count, 2)
        num_instances = 14 if rule.kernel_substring == "probe_isa_latency_kernel" else 2
        for inst_id in range(num_instances):
            sym = f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi{inst_id}EEEvPji"
            lines = [
                f"        Function : {sym}",
                f'        .headerflags @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM{sm_target}"',
            ]
            for extra_op in rule.nvidia_opcodes[:2]:
                lines.append(f"        /*0000*/                   {extra_op} R2, R2 ;")
            for k in range(count):
                lines.append(f"        /*{(k + 2) * 16:04x}*/                   {op} R4, R4, R5 ;")
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_synthetic_full_sm90a_sass() -> str:
    return _build_synthetic_sass_for_sm(90)


def _build_synthetic_full_metax_asm() -> str:
    blocks: List[str] = []
    for idx, rule in enumerate(ALL_KERNEL_ISA_RULES):
        raw_op = rule.metax_opcodes[0]
        op = "v_fma_f32" if raw_op.endswith("_*") else raw_op
        count = max(rule.metax_min_count, 2)
        addr = (idx + 1) * 0x1000
        sym = f"_ZN8gpucalib6domain{len(rule.kernel_substring)}{rule.kernel_substring}ILi0EEEvPji"
        lines = [f"{addr:016x} <{sym}>:"]
        for k in range(count):
            lines.append(f"  {addr + k * 4:x}:\t7e000200 \t{op} v0, v1, v2")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def run_self_test() -> int:
    print("=== Cross-Architecture ISA/SASS Verifier Self-Test (80 Kernel Rules) ===")

    # 1. Full positive Hopper sm_90a verification
    full_sass = _build_synthetic_full_sm90a_sass()
    backend, kernels = parse_isa_dump(full_sass, backend="auto")
    assert backend == "nvidia", f"Expected nvidia backend, got {backend}"
    ok, results, uncovered = verify_isa_kernels(kernels, backend="nvidia", arch="sm_90a")
    if not ok or uncovered or len(results) != len(ALL_KERNEL_ISA_RULES):
        print("[SELF-TEST FAIL] Case 1 (full sm_90a SASS suite) failed unexpectedly!")
        for r in results:
            if not r.passed:
                print(f"  BROKEN RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(f"  [PASS] Case 1: All {len(results)} sm_90a rules & multi-instance templates verified.")

    # 2. Defect 7 regression: 13 of 14 template instances valid, 1 instance DCE-stripped to 0 ops
    partial_dce_sass = full_sass + """
        Function : _ZN8gpucalib6domain24probe_isa_latency_kernelILi99EEEvPji
        /*0000*/                   EXIT ;
    """
    _, partial_kernels = parse_isa_dump(partial_dce_sass, backend="nvidia")
    ok_partial, res_partial, _ = verify_isa_kernels(partial_kernels, backend="nvidia", arch="sm_90a")
    if ok_partial:
        print("[SELF-TEST FAIL] Case 2 (1-of-15 empty template instance) was NOT caught by default!")
        return 1
    failed_lat = [r for r in res_partial if r.kernel_substring == "probe_isa_latency_kernel" and not r.passed]
    assert len(failed_lat) == 1 and "14/15" in failed_lat[0].detail
    print(f"  [PASS] Case 2: Caught single DCE-stripped template instance ({failed_lat[0].detail}).")

    # 3. Missing kernel detection
    missing_kernels = {k: v for k, v in kernels.items() if "probe_tma_bulk_1d_bw_kernel" not in k}
    ok_missing, _, _ = verify_isa_kernels(missing_kernels, backend="nvidia", arch="sm_90a")
    if ok_missing:
        print("[SELF-TEST FAIL] Case 3 (missing TMA kernel on sm_90a) was NOT caught!")
        return 1
    print("  [PASS] Case 3: Caught missing kernel symbol on sm_90a.")

    # 4. Uncovered `probe_*` symbol audit detection
    rogue_sass = full_sass + """
        Function : _ZN8gpucalib6domain30probe_unregistered_new_kernelEv
        /*0000*/                   FFMA R4, R4, R5, R6 ;
    """
    _, rogue_kernels = parse_isa_dump(rogue_sass, backend="nvidia")
    ok_rogue, _, uncovered_rogue = verify_isa_kernels(rogue_kernels, backend="nvidia", arch="sm_90a")
    if ok_rogue or len(uncovered_rogue) != 1:
        print("[SELF-TEST FAIL] Case 4 (uncovered probe_* symbol audit) failed!")
        return 1
    print(f"  [PASS] Case 4: Uncovered symbol audit caught '{uncovered_rogue[0]}'.")

    # 5. MetaX xcore1002 disassembly verification
    full_metax = _build_synthetic_full_metax_asm()
    mx_backend, mx_kernels = parse_isa_dump(full_metax, backend="auto")
    assert mx_backend == "metax", f"Expected metax backend, got {mx_backend}"
    ok_mx, res_mx, uncov_mx = verify_isa_kernels(mx_kernels, backend="metax", arch="xcore1002")
    if not ok_mx or uncov_mx:
        print("[SELF-TEST FAIL] Case 5 (MetaX xcore1002 disassembly suite) failed!")
        for r in res_mx:
            if not r.passed:
                print(f"  BROKEN METAX RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(f"  [PASS] Case 5: MetaX xcore1002 disassembly parser & all {len(res_mx)} rules verified.")

    # 6. Full positive Blackwell Ultra sm_103a verification (wgmma stubbed, tcgen05/tmem/clc active, i8 excluded)
    sm103_sass = _build_synthetic_sass_for_sm(103) + """
        Function : _ZN8gpucalib7compute27probe_tcgen05_mma_1sm_kernelILNS0_11Tcgen05KindE10kInt8M128N128K32ELb0EEEvPji
        /*0000*/                   EXIT ;
    """
    _, sm103_kernels = parse_isa_dump(sm103_sass, backend="nvidia")
    ok_103, res_103, uncov_103 = verify_isa_kernels(sm103_kernels, backend="nvidia", arch="sm_103a")
    if not ok_103 or uncov_103:
        print("[SELF-TEST FAIL] Case 6 (Blackwell Ultra sm_103a SASS suite) failed unexpectedly!")
        for r in res_103:
            if not r.passed:
                print(f"  BROKEN SM103 RULE: {r.rule_name} -> {r.detail}")
        return 1
    print(f"  [PASS] Case 6: Blackwell Ultra sm_103a rules ({len(res_103)}) verified (incl. wgmma skip & sm_103 i8 skip).")

    # 7. Missing tcgen05 on sm_103a MUST be caught!
    bad_103_kernels = {k: v for k, v in sm103_kernels.items() if "probe_tcgen05_mma_1sm_kernel" not in k}
    ok_bad_103, _, _ = verify_isa_kernels(bad_103_kernels, backend="nvidia", arch="sm_103a")
    if ok_bad_103:
        print("[SELF-TEST FAIL] Case 7 (missing tcgen05 on sm_103a) was NOT caught!")
        return 1
    print("  [PASS] Case 7: Caught missing tcgen05 kernel on sm_103a.")

    print("[SELF-TEST PASSED] All 7 positive & negative static ISA verification checks succeeded.")
    return 0


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify 100% of compiled GPU micro-probe template instances in SASS / MACA ISA."
    )
    parser.add_argument("binary", nargs="?", help="Compiled GPU binary path (e.g. build/gpu_calibrator)")
    parser.add_argument("--dump-file", "--sass-file", dest="dump_file", help="Offline SASS or objdump text file")
    parser.add_argument("--backend", choices=["auto", "nvidia", "metax"], default="auto", help="Disassembly format")
    parser.add_argument("--arch", default="sm_90a", help="Target GPU architecture (default: sm_90a)")
    parser.add_argument("--cuobjdump", default="cuobjdump", help="Path to NVIDIA cuobjdump")
    parser.add_argument("--objdump", default="llvm-objdump", help="Path to MetaX / LLVM objdump")
    parser.add_argument(
        "--strict-sm90a",
        action="store_true",
        help="Compatibility flag (100% strict sm_90a instance checking is now ON by default)",
    )
    parser.add_argument("--self-test", action="store_true", help="Run 5-scenario offline self-test suite")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    arch = "sm_90a" if args.strict_sm90a else args.arch

    if args.dump_file:
        with open(args.dump_file, "r", encoding="utf-8", errors="replace") as f:
            raw_text = f.read()
        backend, kernels = parse_isa_dump(raw_text, backend=args.backend)
    elif args.binary:
        try:
            detected_backend, raw_text = dump_binary_disassembly(
                args.binary,
                backend=args.backend,
                cuobjdump_bin=args.cuobjdump,
                objdump_bin=args.objdump,
            )
            backend, kernels = parse_isa_dump(raw_text, backend=detected_backend)
        except FileNotFoundError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] Disassembler command failed:\n{exc.stderr}", file=sys.stderr)
            return 2
    else:
        parser.print_help()
        return 1

    print(
        f"Parsed {len(kernels)} kernel symbols (backend={backend}, target_arch={arch}, "
        f"strict_100pct_instances=True)."
    )
    ok, results, uncovered = verify_isa_kernels(
        kernels,
        backend=backend,
        arch=arch,
        enforce_all_instances=True,
        audit_uncovered_probes=True,
    )

    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.rule_name:<52} | {r.detail}")

    if uncovered:
        print("\n  [FAIL] Uncovered `probe_*` kernel symbols lacking ISA rules:")
        for sym in uncovered:
            print(f"         - {sym}")

    if not ok:
        print(
            "\n[VERIFICATION FAILED] One or more kernel template instances were eliminated, "
            "missing, or uncovered."
        )
        return 1

    print(
        f"\n[VERIFICATION PASSED] All {len(results)} kernel rules (100% template instances) "
        "verified with zero uncovered probes."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
