"""Core Telemetry, Stress & HAL Support Kernels."""

from ..models import KernelIsaRule
from ..opcodes import MX_MEM_ALL, MX_MMA_ALL, NV_GLOBAL_LDST, NV_GLOBAL_ST

RULES = [
    KernelIsaRule(
        "core",
        "probe_active_sm_frequency_kernel",
        ("FFMA", "CS2R"),
        128,
        ("v_fma_f32", "s_memrealtime", "v_*"),
        64,
        description="On-silicon SM active frequency clock/globaltimer probe",
    ),
    KernelIsaRule(
        "core",
        "persistent_hbm_rw_stress_kernel",
        NV_GLOBAL_LDST,
        1,
        MX_MEM_ALL,
        1,
        description="Background persistent 1R1W HBM traffic stress generator",
    ),
    KernelIsaRule(
        "core",
        "persistent_streaming_tc_gemm_stress_kernel",
        ("UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "HGMMA", "HMMA", "LDG", "LDS"),
        4,
        MX_MMA_ALL,
        4,
        description="Background persistent streaming-tile Tensor Core GEMM stress generator",
    ),
    KernelIsaRule(
        "core",
        "l2_flush_stream_kernel",
        NV_GLOBAL_ST,
        1,
        MX_MEM_ALL,
        1,
        description="Chip-wide L2 cache eviction streaming store kernel",
    ),
    KernelIsaRule(
        "core",
        "scatter_sattolo_ring_kernel",
        NV_GLOBAL_LDST,
        1,
        MX_MEM_ALL,
        1,
        description="Device-side Sattolo single-cycle permutation scatter kernel",
    ),
]
