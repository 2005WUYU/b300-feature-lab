"""目标 GPU 硬件实测校准档案 Schema (HardwareProfile)。

设计红线：
1. 校准档案中所有参数均标注软件栈影响等级 (S0 / S1 / S2)，自研内核寻优默认仅消费 S0 + S1。
2. 每个拟合出的模型参数均附带 FittedParameterRecord 溯源元数据（原始微探针出处、拟合数学公式、残差误差），
   杜绝任何来历不明的经验魔法常数。
"""

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FittedParameterRecord:
    """参数推导与拟合可解释性溯源记录。"""
    param_name: str
    value: float
    unit: str
    tier: str                           # "S0" | "S1" | "S2"
    formula_desc: str                   # 数学推导或拟合方法说明
    source_probes: List[str]            # 引用的微探针模块与行号（严禁引用第 6 模块算子数据）
    fit_mape_pct: float = 0.0           # 在底层微探针采样点上的回代平均绝对百分比误差


@dataclass
class QuotaAndCapabilities:
    """第 0 域 + 第 6 域前半部分：硬件物理配额、分配粒度与指令集可用性硬边界。"""
    device_name: str
    arch_code: str                      # 如 "xcore1002"
    driver_and_toolchain: str           # 如 "Driver 3.8.1 / MACA 3.7.0.38 / mxcc 1.0.0"
    cu_count: int                       # 104
    wave_size: int                      # 64
    max_threads_per_cu: int             # 2048 (32 Waves)
    max_waves_per_cu: int               # 32
    max_blocks_per_cu: int              # 16
    max_threads_per_block: int          # 1024
    registers_per_cu: int               # 131072
    max_registers_per_thread: int       # 256
    register_alloc_granularity: int     # 线程级寄存器分配对齐粒度（如 4）
    max_local_spill_bytes_per_thread: int  # 超过该局部内存溢出字节触发编译/启动报错 (code 32)
    shared_mem_per_cu_bytes: int        # 65536
    max_shared_mem_per_block_bytes: int # 65536
    shared_alloc_granularity_bytes: int # 512
    shared_gt_half_locks_1blk: bool     # 单块超 32 KiB 锁死 1 Block/CU
    l1_cache_per_cu_bytes: int          # 32768
    l2_cache_total_bytes: int           # 8388608 (8 MiB)
    cache_line_bytes: int               # 128
    hbm_capacity_bytes: int             # 64 GiB (实测可触页上限约 62.94 GiB)
    active_clock_mhz_burst: float       # 1371.0 MHz
    active_clock_mhz_sustained: float   # 1205.0 MHz (60s 持续满载中位值 1125~1285 MHz)
    launch_overhead_host_us: float      # 3.49 us
    launch_overhead_device_us: float    # 3.61 us (S1 流式连续下发设备间隔)
    launch_overhead_graph_us: float     # 2.16 us (S1 Graph 重放设备间隔)
    standalone_event_envelope_us: float # S1 单算子独立评测启动+冷流水排空固定包络（由 1.2/2.1 多尺寸带宽截距拟合）

    # 硬件/底层工具链特性可用性硬开关（S0/S1）
    supports_fp8_mma: bool = False
    supports_int8_mma: bool = True
    supports_bf16_mma: bool = True
    supports_fp16_mma: bool = True
    supports_tf32_mma: bool = True
    supports_fp32_mma: bool = True
    supports_fp64_mma: bool = True
    supports_bsm_direct_copy: bool = True
    bsm_dst_xor_corrupts_data: bool = True
    supports_tma: bool = False
    supports_cluster_dsmem: bool = False
    supports_multicast: bool = False
    supports_cas_b128: bool = False
    rdma_gpu_poll_requires_finegrained: bool = True
    register_alloc_granularity_256thr: Optional[int] = None
    subcores_per_cu: int = 4
    python_dispatch_per_launch_us: Optional[float] = None
    aten_metadata_call_us: Optional[float] = None


@dataclass
class UnitSpec:
    """单个计算执行单元的峰值速率、单指令延迟与最小饱和并发度。"""
    unit_name: str
    peak_rate_tops_burst: float         # 全片峰值吞吐 (TFLOPS 或 TOps/s，短脉冲态)
    peak_rate_tops_sustained: float     # 全片持续稳态吞吐
    true_latency_ticks: float           # 单指令真数据依赖延迟 (Ticks, S0)
    work_per_wave_inst: float           # 单条 Wave 指令完成的逻辑操作数 (FLOPs 或 Ops)
    mma_tile_mnk: Optional[Tuple[int, int, int]] = None  # 若为矩阵指令，记录硬件原子形状 (M, N, K)
    regs_per_mma_inst: int = 0          # 单条矩阵指令基础寄存器数
    tier: str = "S1"


@dataclass
class ComputeSubsystemProfile:
    """第 1 域：计算子系统校准参数。"""
    units: Dict[str, UnitSpec]          # 键名如 "mma_f16", "mma_bf16", "vfma_f32", "sfu_exp2", "cvt" 等
    co_issue_eta_same_wave: Dict[str, float]   # 键格式 "unitA__unitB" -> eta_net (S0)
    co_issue_eta_split_wave: Dict[str, float]  # 键格式 "unitA__unitB" -> eta_net (S0)
    roofline_lp_exponent: float         # 由 1A(1) 18 点流式 Roofline 拟合出的 l_p 范数指数 p (4.270)
    fast_trig_large_angle_max_err: float       # 快速近似 __sinf/__cosf 在大角度下的实测最大误差 (0.0746)
    exact_trig_max_err: float                  # 标准 sinf/cosf 实测最大误差 (5.96e-8)
    bare_mma_cu_scaling_tops: Optional[Dict[str, Dict[str, float]]] = None


@dataclass
class MemorySubsystemProfile:
    """第 2 域：访存与多级存储子系统校准参数。"""
    hbm_peak_bw_1r1w_vec4_gbs: float    # 1503.4 GB/s (扣除固定启动包络后的大块渐近带宽)
    hbm_peak_bw_1r1w_scalar_gbs: float  # 805.7 GB/s
    hbm_peak_bw_read_only_vec4_gbs: float  # 1434.8 GB/s (1A.2 1R_block_sum 反演渐近纯读上限)
    hbm_peak_bw_write_only_gbs: float   # 1296.9 GB/s (64 MiB 纯写按大块比例折算)
    hbm_peak_bw_2r1w_vec4_gbs: float    # 1503.4 GB/s
    l2_hot_read_bw_gbs: float           # 3476.9 GB/s (8 MiB 内全卡重复读相对 HBM 提速倍率折算)
    shared_bank_free_bw_gbs: float      # 3859.4 GB/s (stride=1/33)
    shared_broadcast_bw_gbs: float      # 4207.2 GB/s (stride=0)
    shared_32way_conflict_bw_gbs: float # 553.9 GB/s (stride=32)

    # 指针追逐延迟阶梯 (ns)
    l1_hit_latency_ns: float            # 45.5 ns (<=32 KiB)
    l2_hit_latency_ns: float            # 154.4 ns (64..512 KiB 中位)
    hbm_zero_load_latency_ns: float     # 278.5 ns (1..64 MiB)
    tlb_large_span_extra_ns: float      # +54.0 ns (>64 MiB 页跨度附加开销)
    loaded_latency_max_multiplier: float  # 满载带宽争用下延迟放大倍数 (416.63 / 263.81 = 1.579)
    littles_law_half_sat_bytes: float   # BW_asym * Lat_0 半饱和全片在途字节数 (418700.8 B ≈ 408.9 KiB)

    # 步长扇区分裂效率查表: stride_words -> 相对连续访问带宽保留比例 [0, 1]
    read_stride_retention_lut: Dict[str, float]
    write_stride_retention_lut: Dict[str, float]

    # 访问指令字节宽度 x 首地址偏移模 64B 带宽保留系数: "widthB__offsetB" -> retention [0, 1]
    width_alignment_retention_lut: Dict[str, float]

    # 局部内存溢出惩罚斜率: 每线程每溢出字节在单轮活跃访问下的附加停顿系数
    local_spill_ns_per_thread_byte_chip: float
    # 单活跃线程束基础在途字节数（由模块 2.2.2 并发块数带宽饱和曲线 1..416 Blocks 拟合）
    inflight_bytes_per_wave_base: float = 402.0


@dataclass
class MovementSubsystemProfile:
    """第 3 域：成块数据搬运与异步流水校准参数。"""
    bsm_direct_bw_gbs: float            # 753.3 GB/s (源侧 XOR)
    ldg_sts_bw_gbs: float               # 744.7 GB/s
    d2d_runtime_bw_gbs: float           # 1052.9 GB/s (64 MiB R+W / 0.1275 ms)
    sm_copy_bw_gbs: float               # 1285.6 GB/s
    pcie_h2d_numa0_bw_gbs: float        # 50.67 GB/s
    pcie_h2d_numa1_bw_gbs: float        # 46.61 GB/s
    pcie_d2h_numa0_bw_gbs: float        # 56.68 GB/s
    pcie_bidir_speedup: float           # 1.53x
    deferred_wait_speedup_multi_tile: float  # 1.239x (52.61 / 42.46)


@dataclass
class InterconnectRdmaProfile:
    """第 4 域：机内 MetaXLink、集合通信与跨机 GPUDirect RDMA 校准参数。"""
    p2p_min_latency_us: float           # 16.85 us (无 Event 仪表最小 P2P)
    p2p_uni_bw_gbs: float               # 53.36 GB/s
    p2p_bidir_bw_gbs: float             # 104.76 GB/s
    p2p_4way_bw_gbs: float              # 207.14 GB/s

    # MCCL 集合通信实测表 (键如 "allreduce_2gpu", "allreduce_4gpu", 值: {size_bytes_str: algbw_gbs} 及 base_lat_us)
    collective_base_latency_us: Dict[str, float]
    collective_algbw_lut_gbs: Dict[str, Dict[str, float]]

    # 跨机 RoCE GPUDirect RDMA 实测表 (size_bytes_str -> (latency_us, bw_gbs))
    roce_write_lut: Dict[str, Tuple[float, float]]
    roce_read_lut: Dict[str, Tuple[float, float]]

    # 计算与通信双流重叠相互拉伸系数: comm_bytes_str -> (gamma_comp, gamma_comm)
    comp_comm_stretch_lut: Dict[str, Tuple[float, float]]
    comm_first_launch_delay_us: float   # 先提交通信推迟大 GEMM 启动的 API 排队延迟 (~75.0 us, 4A.3 L513)
    ranks_per_node: int = 8             # 单物理节点内的卡数（共享机内 MetaXLink 与节点侧 RoCE 网卡出口）
    intra_node_8gpu_ring_agg_bw_gbs: Optional[float] = None  # 机内全卡环形并发实测聚合带宽 (GB/s)
    roce_24gpu_ring_lut: Optional[Dict[str, Tuple[float, float]]] = None  # 跨机多卡共享网卡环写实测表: bytes_str -> (lat_us, per_rank_bw_gbs)


@dataclass
class ConsistencyAtomicsProfile:
    """第 5 域：内存一致性栅栏与原子操作校准参数。"""
    # 无冲突全局/共享内存原子峰值吞吐 (G更新/s): "op__dtype__space" -> gops
    uncontended_atomic_gops_lut: Dict[str, float]
    return_value_retention_ratio: float         # 需要旧值返回时的保留比例 (11.02 / 17.16 = 0.642)
    stride_cacheline_retention_ratio: float     # 跨 128B 缓存行私有原子的保留比例 (10.95 / 17.16 = 0.638)
    block_bucket_64way_retention_ratio: float   # 64 线程争 1 桶保留比例 (8.79 / 17.16 = 0.512)
    single_hotspot_gops: float                  # 全卡单热点桶极限吞吐 (1.29 G/s)
    wave_leader_agg_recovery_ratio: float       # manual_group Wave 预聚合恢复比例 (0.924)
    peer_atomic_retention_ratio: float          # 跨卡 Peer 原子相对本卡同测例保留比例 (8.078 / 8.490 = 0.951)
    host_pinned_atomic_gops: float              # 跨 PCIe Host 原子吞吐 (0.012 G/s)

    # 作用域与内存序升级折损系数: "scope__order" -> retention [0, 1]
    scope_order_retention_lut: Dict[str, float]
    fence_empty_us_104x64r: float               # 18.4 us (Grid 104, 64 轮空载栅栏)
    fence_4writes_us_104x64r: float             # 117.0 us (前置 4 次全局写排空)
    global_u32_add_bucket_gops_104x256: Optional[Dict[str, float]] = None  # 12 档冲突桶数下全卡 L2 原子实测净吞吐 (G更新/s)


@dataclass
class HardwareProfile:
    """完整目标卡型校准档案根对象。"""
    schema_version: str
    profile_id: str
    quota: QuotaAndCapabilities
    compute: ComputeSubsystemProfile
    memory: MemorySubsystemProfile
    movement: MovementSubsystemProfile
    interconnect: InterconnectRdmaProfile
    atomics: ConsistencyAtomicsProfile
    fitted_records: List[FittedParameterRecord] = field(default_factory=list)
    supplement: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str) -> "HardwareProfile":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareProfile":
        units = {
            k: UnitSpec(
                unit_name=v["unit_name"],
                peak_rate_tops_burst=float(v["peak_rate_tops_burst"]),
                peak_rate_tops_sustained=float(v["peak_rate_tops_sustained"]),
                true_latency_ticks=float(v["true_latency_ticks"]),
                work_per_wave_inst=float(v["work_per_wave_inst"]),
                mma_tile_mnk=tuple(v["mma_tile_mnk"]) if v.get("mma_tile_mnk") else None,
                regs_per_mma_inst=int(v.get("regs_per_mma_inst", 0)),
                tier=v.get("tier", "S1"),
            )
            for k, v in data["compute"]["units"].items()
        }
        raw_mma_scaling = data["compute"].get("bare_mma_cu_scaling_tops")
        compute = ComputeSubsystemProfile(
            units=units,
            co_issue_eta_same_wave={k: float(v) for k, v in data["compute"]["co_issue_eta_same_wave"].items()},
            co_issue_eta_split_wave={k: float(v) for k, v in data["compute"]["co_issue_eta_split_wave"].items()},
            roofline_lp_exponent=float(data["compute"]["roofline_lp_exponent"]),
            fast_trig_large_angle_max_err=float(data["compute"]["fast_trig_large_angle_max_err"]),
            exact_trig_max_err=float(data["compute"]["exact_trig_max_err"]),
            bare_mma_cu_scaling_tops=(
                {k: {gk: float(gv) for gk, gv in v.items()} for k, v in raw_mma_scaling.items()}
                if raw_mma_scaling is not None
                else None
            ),
        )
        inter_raw = data["interconnect"]
        raw_roce_24 = inter_raw.get("roce_24gpu_ring_lut")
        interconnect = InterconnectRdmaProfile(
            p2p_min_latency_us=float(inter_raw["p2p_min_latency_us"]),
            p2p_uni_bw_gbs=float(inter_raw["p2p_uni_bw_gbs"]),
            p2p_bidir_bw_gbs=float(inter_raw["p2p_bidir_bw_gbs"]),
            p2p_4way_bw_gbs=float(inter_raw["p2p_4way_bw_gbs"]),
            collective_base_latency_us={k: float(v) for k, v in inter_raw["collective_base_latency_us"].items()},
            collective_algbw_lut_gbs={
                k: {sk: float(sv) for sk, sv in v.items()}
                for k, v in inter_raw["collective_algbw_lut_gbs"].items()
            },
            roce_write_lut={k: (float(v[0]), float(v[1])) for k, v in inter_raw["roce_write_lut"].items()},
            roce_read_lut={k: (float(v[0]), float(v[1])) for k, v in inter_raw["roce_read_lut"].items()},
            comp_comm_stretch_lut={
                k: (float(v[0]), float(v[1])) for k, v in inter_raw["comp_comm_stretch_lut"].items()
            },
            comm_first_launch_delay_us=float(inter_raw["comm_first_launch_delay_us"]),
            ranks_per_node=int(inter_raw.get("ranks_per_node", 8)),
            intra_node_8gpu_ring_agg_bw_gbs=(
                float(inter_raw["intra_node_8gpu_ring_agg_bw_gbs"])
                if inter_raw.get("intra_node_8gpu_ring_agg_bw_gbs") is not None
                else None
            ),
            roce_24gpu_ring_lut=(
                {k: (float(v[0]), float(v[1])) for k, v in raw_roce_24.items()}
                if raw_roce_24 is not None
                else None
            ),
        )
        return cls(
            schema_version=data["schema_version"],
            profile_id=data["profile_id"],
            quota=QuotaAndCapabilities(**data["quota"]),
            compute=compute,
            memory=MemorySubsystemProfile(**data["memory"]),
            movement=MovementSubsystemProfile(**data["movement"]),
            interconnect=interconnect,
            atomics=ConsistencyAtomicsProfile(**data["atomics"]),
            fitted_records=[FittedParameterRecord(**r) for r in data.get("fitted_records", [])],
            supplement=data.get("supplement"),
        )
