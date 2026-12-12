"""Interconnect, Cluster DSMEM, NVLink & IBGDA RDMA."""

from ..models import KernelIsaRule
from ..opcodes import MX_ATOMIC_ALL, MX_MEM_ALL, NV_GLOBAL_LDST

RULES = [
    KernelIsaRule(
        "04_interconnect",
        "probe_cluster_dsmem_ring_bw_kernel",
        ("MAPA", "LDS", "STS", "LD", "ST", "BAR", "SYNCS"),
        2,
        MX_MEM_ALL,
        1,
        min_nvidia_sm=90,
        description="Hopper Thread Block Cluster DSMEM ring bandwidth",
    ),
    KernelIsaRule(
        "04_interconnect",
        "probe_ptx_peer_nvlink_bw_kernel",
        NV_GLOBAL_LDST,
        1,
        MX_MEM_ALL,
        1,
        description="Direct PTX peer-GPU NVLink load/store bandwidth",
    ),
    # NOTE: on Blackwell, multimem.ld_reduce lowers to LDGMC and multimem.st
    # lowers to STG.E.128.STRONG.SYS (the multicast VA routes the store); the
    # guessed MMLD/MMRED mnemonics never appear in SASS.
    KernelIsaRule(
        "04_interconnect",
        "probe_nvls_multimem_kernel",
        ("MMLD", "MMRED", "LDGMC", "STGMC", "REDMC", "LDG", "STG", "REDG", "ATOMG"),
        1,
        MX_ATOMIC_ALL,
        1,
        min_nvidia_sm=90,
        description="Hopper NVLink SHARP (NVLS) multimem hardware reduction/broadcast",
    ),
    KernelIsaRule(
        "04_interconnect",
        "probe_nvlink_ptx_pingpong_initiator_kernel",
        ("LDG", "STG", "LD", "ST", "MEMBAR", "FENCE"),
        2,
        MX_MEM_ALL,
        2,
        description="Cross-GPU PTX acquire/release ping-pong initiator",
    ),
    KernelIsaRule(
        "04_interconnect",
        "probe_nvlink_ptx_pingpong_responder_kernel",
        ("LDG", "STG", "LD", "ST", "MEMBAR", "FENCE"),
        2,
        MX_MEM_ALL,
        2,
        description="Cross-GPU PTX acquire/release ping-pong responder",
    ),
    KernelIsaRule(
        "04_interconnect",
        "probe_ibgda_control_plane_latency_kernel",
        ("STG", "ST", "LDG", "LD", "ATOMG", "ATOM", "MEMBAR", "FENCE"),
        1,
        MX_MEM_ALL,
        1,
        description="IBGDA GPU-initiated WQE + sys-fence + MMIO doorbell latency",
    ),
    KernelIsaRule(
        "04_interconnect",
        "probe_mmio_doorbell_throughput_kernel",
        ("STG", "ST", "MEMBAR", "FENCE"),
        1,
        MX_MEM_ALL,
        1,
        description="IBGDA 64-bit MMIO doorbell issue throughput",
    ),
    # NOTE: on Blackwell (sm_100a/sm_103a), `ld.acquire.sys.global` compiles to a single
    # `LDG.E.STRONG.SYS` instruction -- the acquire semantics are encoded in the load itself,
    # so no separate MEMBAR/FENCE appears. Requiring >=2 distinct mem ops here would false-fail
    # the ReceiverMode==1 (sys-acquire) instance, which is the CORRECT codegen. Require >=1.
    KernelIsaRule(
        "04_interconnect",
        "probe_rdma_receiver_coherence_idiom_kernel",
        ("LDG", "LD", "MEMBAR", "FENCE"),
        1,
        MX_MEM_ALL,
        1,
        description="NIC-to-GPU RDMA receiver sys-acquire vs volatile L2 coherence idiom",
    ),
]
