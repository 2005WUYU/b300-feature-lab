# NVIDIA B300 (Blackwell Ultra, `sm_103a`) 硬件参数采集方案与详细维度设计

本文档系统阐述硬件参数采集的原理与工程意义，拆解 NVIDIA B300 (Blackwell Ultra / Compute Capability `10.3a`) 的微架构特性、ISA 变更边界、五大采集域详细维度、关键测量陷阱与规避手段，以及从原始探针 JSON 到性能建模器 `HardwareProfile` 的白盒拟合映射关系。

---

## 一、参数采集的意义与核心原理

1. **零外部先验原则**：禁止直接填写芯片规格书理论峰值。所有指令延迟、算力上限、流水线并发保留率、Roofline 拐点指数与访存带宽退化曲线，均来自硬件实测微探针（Micro-probes）与白盒最小二乘拟合，从而把厂商标称算力转化为算子级可执行性能上限。
2. **S0 / S1 / S2 软件栈耦合度三级隔离**：
   - **`S0`（硅片物理不变量）**：与编译器调度和驱动栈解耦的硬件固有物理量，包括 L1/SMEM/TMEM/L2 容量、单指令真数据依赖链延迟（Cycle）、空载 HBM 延迟（ns）、Little's Law 半饱和字节数 $V_{1/2}$、以及不同作用域 Fence/Atomic 的固有开销。
   - **`S1`（裸指令与工具链上限）**：反映裸 PTX/SASS 指令集与编译器指令排程共同决定的实测上限，包括 `tcgen05.mma`（1SM 与 2SM）、MUFU `ex2.approx.ftz.bf16x2`、TMA 批量异步拷贝、以及 Smooth-Roofline 拟合指数 $p$。
   - **`S2`（驱动与 Copy Engine 特性）**：受限于驱动、PCIe 拓扑与异步拷贝引擎的运行时特性，包括 Pinned H2D/D2H、CE D2D 与 SM 计算并发干扰系数、以及 IBGDA GPU 主动门铃与 RDMA 接收一致性延迟。
3. **四层跨架构 HAL 统一抽象**：所有内联 PTX 指令（含 `tcgen05`、TMEM、`clusterlaunchcontrol`、NVFP4 CVT、scoped atomics）全部封装在 `include/hal/hal_nvidia_ptx.cuh`，探针层（`probes/`）保持零原始 `asm volatile` 与零硬编码 `warp=32` 位掩码；每次构建后通过 `scripts/verify_isa.py` 对 100% 模板实例执行 SASS 反汇编强校验，防止编译器将硬件探针优化为空桩或死代码消除（DCE）。

---

## 二、NVIDIA B300 (`sm_103a`) 微架构特性与 H200 (`sm_90a`) 核心差异

| 硬件维度 | NVIDIA H200 (`sm_90a`) | NVIDIA B300 (`sm_103a`, Blackwell Ultra) | 采集器适配与建模要点 |
| :--- | :--- | :--- | :--- |
| **芯片封装与 Die 拓扑** | 单 Die（132 SM） | 双 Die 通过 **10 TB/s NV-HBI** 互联封装为单一逻辑 GPU（至多 160 SM，每 Die 80 SM） | `probe_l2_multism_die_asymmetry_kernel` 采用 `turn_token` 轮转串行隔离测量各 SM 访问固定 L2 切片地址的未排队延迟，提取近 Die 与跨 NV-HBI 远 Die 延迟差 |
| **Tensor Core 代际与发射模型** | 第 4 代 `wgmma.mma_async`（WarpGroup 128 线程协同发射，累加器驻留通用寄存器 RF） | 第 5 代 **`tcgen05.mma`**（单线程异步发射；支持单 SM `cta_group::1` 与双 SM 协同 `cta_group::2`），**硬件移除 `wgmma`** | 严格以 `HAL_NV_HAS_SM90_ONLY` 与 `HAL_NV_HAS_SM100_ALL` 隔离；1SM 与 2SM 全精度实测（BF16/FP16/TF32/FP8/NVFP4） |
| **片上 Tensor 专用存储** | 无独立 TMEM（每 SM 256 KiB 统一 L1/SMEM + 256 KiB RF） | 每 SM 256 KiB 统一 L1/SMEM **+ 256 KiB 独立 Tensor Memory (`TMEM`: 128×512×32b)** | 累加器与块缩放因子常驻 TMEM；新增 `tcgen05.alloc/dealloc/ld/st/cp` 带宽及 TMEM/MMA 并发重叠度探针 |
| **核心算力与精度支持** | FP8 ≈ 1,979 TFLOPS, BF16 ≈ 989 TFLOPS, `wgmma` 支持 INT8, FP64 ≈ 67 TFLOPS | 新增硬件微缩放 **NVFP4 (`mxf4nvf4`, E2M1 + UE4M3)** 峰值约 13.5–15 PFLOPS；FP8 ≈ 4,500 TFLOPS；BF16 ≈ 2,250 TFLOPS；**`sm_103a` 硬件移除 `tcgen05.mma.kind::i8`**；FP64 单元大幅缩减 | `tcgen05.mma.kind::i8` 按 `!HAL_NV_HAS_SM103_ALL` 隔离（`sm_100a` 保留，`sm_103a` 跳过）；保留 Warp 级 `mma.sync.s8` 与 `f64` 实测 |
| **SFU `MUFU.EX2` 吞吐** | 单倍 `ex2.approx.ftz.f32`（每 SM 16 ops/cycle） | **MUFU `ex2` 吞吐翻倍**（每 SM 32 ops/cycle f32），新增 `ex2.approx.f16x2` 与 `ex2.approx.ftz.bf16x2`（64 ops/cycle） | 在 `sfu_bench.cu` 与 `pipeline_concurrency_bench.cu` 中单独采集 `f16x2` / `bf16x2` 及 `tcgen05`+`ex2.bf16x2` 并发效率 |
| **L2 Cache 与 HBM3e** | 50–60 MiB L2；141 GB HBM3e (~4.8 TB/s) | **126–144 MiB** 统一共享 L2；**288 GB HBM3e (~8.0 TB/s)** | 修复游标复位缺陷，采用持久化 `d_cursor` 与分层预热；缓冲区按 `max(256 MiB, 4*L2)` 扩展至 512 MiB+，确保打穿 128 MiB 级 L2 |
| **片间互联与功耗热包络** | NVLink 4.0 (900 GB/s 双向)，700W TDP | **NVLink 5.0 (1.8 TB/s 双向)** + NVLS `multimem`；Cluster 扩展至 16；**1200W–1400W TDP** | P2P 缓冲区扩大至 128–512 MiB；SM 扩展扫描至 `64 / 128 / sm_count`；通过启动预热与逐探针频率/功耗遥测追踪热稳态降频 |
| **硬件调度与异步推送** | TMA + Cluster DSMEM | 新增 **Cluster Launch Control (`clusterlaunchcontrol.try_cancel`)** 与 `st.async.shared::cluster` | 在 `intra_sm_movement_bench.cu` 中单独定量采集 CLC 取消延迟与 `st.async` 跨 CTA 推送带宽 |

---

## 三、五大采集域详细维度与参数含义

### 1. Compute 子系统 (`probes/01_compute/`)

- **单指令微基准 (`single_isa_bench.cu`)**：
  - 采集全部 19 条标量/向量指令的真实依赖链延迟（`true_latency_cycles`）与独立 ILP 峰值吞吐（`peak_ops_per_cycle_per_sm`、`full_chip_sustained_tops_or_tflops`）。
  - 在 `sm_100a / sm_103a` 上激活 Blackwell 原生 NVFP4 转换指令链 `cvt.rn.satfinite.e2m1x2.f32` $\rightarrow$ `cvt.rn.f16x2.e2m1x2`（以 `cvt.rn.e2m1x2.f32` 键输出），量化反量化与量化打包开销。
- **SFU 特殊函数 (`sfu_bench.cu`)**：
  - 覆盖硬件 MUFU `.approx` 与软件 IEEE 精度库两条路径，重点测量 `ex2.approx.ftz.f32`、`ex2.approx.f16x2`、`ex2.approx.ftz.bf16x2` 与 `tanh.approx.bf16x2` 的真实延迟和单 SM 吞吐，验证 B300 `MUFU.EX2` 双倍吞吐特性。
- **Tensor Core (`tensor_core_bench.cu`)**：
  - **Warp 级 `mma.sync`**：保留全 10 种精度与 2:4 稀疏矩阵指令，包含 `m16n8k32.s32.s8.s8.s32` 与 `m16n8k16.f64`（用于量化 B300 在移除 `tcgen05.i8` 及缩减 FP64 后的真实算力回落）。
  - **Blackwell 1SM `tcgen05.mma.cta_group::1`**：实测 BF16 (`M128N128K16` / `M128N256K16`)、FP16 (`M128N128K16` / `M128N256K16`)、TF32 (`M128N128K8`)、FP8 E4M3 (`M128N128K32` F32/F16 累加器与 `M128N256K32`)、NVFP4 (`M128N128K64` / `M128N256K64`)，输出 `single_group_drain_cycles`、`pipelined_ops_per_cycle_per_sm` 与 `full_chip_sustained_tflops_or_tops`。
  - **Blackwell 2SM `tcgen05.mma.cta_group::2`**：通过 `cudaLaunchKernelEx` 绑定 `clusterDim={2,1,1}` 覆盖 2SM 协同模式（`M256N256K16` BF16/FP16、`M256N128K8` TF32、`M256N256K32` FP8、`M256N256K64` NVFP4）。
- **流水线并发矩阵 (`pipeline_concurrency_bench.cu`)**：
  - 保留同 Warp 交错、跨 Warp 特化及 1SM `probe_tcgen05_tmem_overlap_kernel`，定量采集 `tcgen05.mma` 与邻近 Warp 并发执行 `{SFU ex2.f32, SFU ex2.bf16x2, FP32 FMA, CVT e2m1x2, TMEM tcgen05.ld}` 时的并发效率因子 $\eta$（用于 Attention Softmax / Epilogue 与 GEMM 重叠建模）。
- **实证 Roofline (`roofline_sweep_bench.cu`)**：
  - 新增 `kBlackwellTcgen05Bf16` 与 `kBlackwellTcgen05Fp4`（以 `blackwell_tcgen05_nvfp4` 键输出）两条计算流水线，跨越 HBM Cold、L2 Resident 与 Shared Memory 三个层级执行自适应二阶斜率加密扫描，用于拟合 Smooth-Roofline 曲线指数 $p$。

### 2. Memory 子系统 (`probes/02_memory/`)

- **存储层级延迟与容量自动探测 (`hierarchy_topology_bench.cu`)**：
  - **有状态 Sattolo 单环指针追踪**：跨内核发射持久化 `d_cursor`，当工作集 $\le 2 \times \text{L2}$ 时由 `warmup_pchase_ring_lines_kernel` 并行填满 L2 标签；当工作集 $> 2 \times \text{L2}$ 时先刷新 L2 再推进游标，防止 L2 残留命中污染 HBM 延迟曲线。
  - **双 Die NV-HBI 跨 Die L2 延迟分布**：`probe_l2_multism_die_asymmetry_kernel` 让全部 SM（如 160 SM）依次探测同一 L2 切片缓存行，提取 `P10 / P50 / P90` 与 `multism_cross_die_spread_cycles`。
  - **Little's Law 并发饱和与带载延迟曲线**：扫描并发活跃 Warp 数提取峰值读带宽 `peak_hbm_read_bw_gbps`、半饱和字节数 $V_{1/2}$ 与 95% 饱和字节数；并在后台 1R1W 压力下测量前景 HBM 延迟膨胀倍数 `max_loaded_latency_multiplier`。
  - **TLB 覆盖范围**：以 64 KB 与 2 MB 步长扫描跨度，捕捉 L1/L2 TLB 未命中页表遍历开销。
- **访存模式与数据冒险矩阵 (`access_matrix_bench.cu`, `data_hazards_bench.cu`, `special_patterns_bench.cu`)**：
  - 连续访存向量宽度（1B/2B/4B/8B/16B）与非对齐偏移、读写比（1R0W/2R1W/1R1W/0R1W）、跨步（Stride）保留率、Shared Memory 1-way 到 32-way Bank 冲突、寄存器 RAW/WAW/WAR 记分牌停顿、以及 Conv2D im2col / Upsample / Transpose / Paged-KV 算子级访存模式。

### 3. Movement 子系统 (`probes/03_movement/`)

- **片内搬运、TMEM、CLC 与 `st.async` (`intra_sm_movement_bench.cu`)**：
  - 采集 LSU 寄存器中转、`cp.async`（4B/8B/16B ca/cg）及多级流水线、`ldmatrix`/`stmatrix` 与 Warp Shuffle 带宽。
  - 新增 `probe_tmem_bw_kernel` 测量 `tcgen05.ld.32x32b.x16`、`tcgen05.st.32x32b.x4` 与 `tcgen05.cp.32x128b.warpx4` 单 SM 每周期字节吞吐；新增 `probe_clc_try_cancel_kernel` 测量 `clusterlaunchcontrol.try_cancel` 往返周期；新增 `probe_st_async_cluster_kernel` 测量 `st.async.weak.shared::cluster` 推送带宽。
- **TMA 异步张量引擎 (`tma_bench.cu`)**：
  - 采集 1D Bulk 延迟与多深度预取带宽（MLP=1/2/3）、S2G 回写与归约、2D CUtensorMap Swizzle、4D im2col、Tensormap Proxy Fence 开销，并在 Cluster Multicast 组播扫描中扩展至 **`Cluster = 1, 2, 4, 8, 16`**（配置 `cudaFuncAttributeNonPortableClusterSizeAllowed`）。
- **DMA Copy Engine 与 Tensor Core 计算竞争 (`dma_and_overlap_bench.cu`)**：
  - 在 `probe_sustained_tc_compute_kernel` 与 `probe_streaming_tc_gemm_kernel` 中接入 `tcgen05` 计算路径，实测 B300 Copy Engine（PCIe H2D/D2H 与 D2D CE）与第 5 代 Tensor Core 流式 GEMM 并发时的双方性能降速比。

### 4. Interconnect & Consistency 子系统 (`probes/04_*`, `probes/05_*`)

- **集群 DSMEM 与 NVLink 5.0 (`intra_and_nvlink_bench.cu`, `ptx_rdma_and_consistency_bench.cu`)**：
  - 扫描 `Cluster = 2, 4, 8, 16` 的 DSMEM 环形带宽；在 NVLink 5.0 上按 128–512 MiB 缓冲区与 `{1..64, 128, sm_count}` 并发规模测量 P2P 负载带宽、NVLS `multimem` 硬件归约与 PTX acquire/release 乒乓延迟；采集 IBGDA 控制面 WQE+Fence+MMIO 门铃延迟及 RDMA 接收端一致性开销。
- **内存一致性、Fence 与原子操作四场景 (`fences_and_orderings_bench.cu`, `atomics_full_suite_bench.cu`)**：
  - 采集 `cta / cluster / gpu / sys` 作用域的 `fence.acq_rel` / `fence.sc` 延迟与 Preceding-Store Drain 代价；以及原子操作四场景（单线程延迟、全芯片无冲突分布式 L2 ROP 吞吐、Warp 内/跨 SM 热点冲突公平性、`scope x ordering` 退化矩阵）。

---

## 四、B300 实测关键陷阱与工程解决策略

1. **NVFP4 块缩放因子（SF）TMEM 布局与 `mxf4nvf4` 描述符编码**：
   - `tcgen05.mma.kind::mxf4nvf4.block_scale.scale_vec::4X` 要求累加器与 A/B 缩放因子（UE4M3）使用互不重叠的 TMEM 列区间。探针在 NVFP4 模式下将分配列数从 256 扩展至 **512 列**，累加器占用 `[0..256)`，SFA/SFB 分别放置于 `tmem_base + 256` 与 `tmem_base + 320`，并通过 `tcgen05.cp.32x128b.warpx4` 从 SMEM 载入；同时使用 `make_tcgen05_mx_instr_desc` 设置 `scale_fmt=0`（UE4M3）。
2. **`sm_103a` 硬件移除 `tcgen05.mma.kind::i8` 导致的编译与审计报错**：
   - B300 (`sm_103a`) 在硬件与工具链层面移除了 `tcgen05.mma.kind::i8`（B200 `sm_100a` 保留）。工程上在 HAL 中采用 `#if HAL_NV_HAS_SM100_ALL && !HAL_NV_HAS_SM103_ALL` 编译隔离，运行时通过 `ctx.supports_tcgen05_i8()` 跳过该分支，并在 `scripts/verify_isa.py` 中仅对 `target_sm == 103` 且符号含 `kInt8` 的 `tcgen05` 实例豁免空桩检查，确保 `sm_100a` 与 `sm_103a` 均能完成 100% SASS 审计。
3. **双 Die NV-HBI 跨 Die L2 探测的多 SM 端口排队干扰**：
   - 若 160 个 SM 同时向固定地址 `buf[0]` 发起 `.cg` 加载，L2 切片端口的并发排队会抬高所有 SM 的 `min_lat`，掩盖近 Die 与跨 NV-HBI 远 Die 的真实物理延迟差。`probe_l2_multism_die_asymmetry_kernel` 引入初始化为 `0` 的全局 `turn_token`，每个 Block 按 `blockIdx.x` 顺序通过 `ld_acquire_gpu_u32` 等待轮次（循环内插入 `nanosleep_u32(250)` 退避以消除等待 SM 对 L2/NV-HBI 总线的无效轮询拥塞，并附带 `200,000,000` 周期超时保护以防抢占或非全驻留调度死锁），独自完成预热与 64 次计时探测后，再通过 `fence_acq_rel_gpu` + `atom_acq_rel_gpu_add_u32` 释放令牌给下一 Block；宿主机汇总时剔除 `raw == 0` 的异常样本。
4. **2SM `cta_group::2` TMEM 组一致性、集群地址映射与栅栏协议**：
   - `probe_tcgen05_mma_2sm_kernel` 通过 `tcgen05.alloc.cta_group::2` 分配双 CTA 协同 TMEM，因此所有配套搬运与提交必须同属 `cta_group::2` 语义：
     - NVFP4 缩放因子复制使用 `tcgen05.cp.cta_group::2.32x128b.warpx4` 与 `tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64`，且仅由 `cta_rank == 0 && tid == 0` 发起。
     - `tcgen05.commit` 的 `.shared::cluster.b64` 操作数必须先经 `mapa.shared::cluster.u32` 将 CTA 0 本地 `s_mbar` 映射为集群共享地址 `s_mbar_cluster_u32`，而本地 `mbarrier.try_wait.parity.shared::cta.b64` 继续使用 `s_mbar_u32`。
     - MMA 计算完成后，CTA 0 发起线程执行 `tcgen05.fence::before_thread_sync`，经 `barrier.cluster` 同步双 CTA 后，CTA 0 与 CTA 1 在调用 `tcgen05.ld` 读取 TMEM 前**必须**先执行 `tcgen05.fence::after_thread_sync`，保证双 CTA 观测到完整的 TMEM 写入结果。全套其余 `tcgen05` 探针（含 `probe_tcgen05_tmem_overlap_kernel`、`probe_roofline_sweep_kernel`、`probe_sustained_tc_compute_kernel`、`probe_streaming_tc_gemm_kernel` 与后台压力核）均统一遵守该双端栅栏协议。
5. **16-SM Cluster DSMEM 与 `st.async.weak.shared::cluster` 调度限制**：
   - Blackwell 将可编程 Cluster 尺寸扩展至 16（需开启 `cudaFuncAttributeNonPortableClusterSizeAllowed`）。DSMEM Ring 与 TMA Multicast 探针均按 `1/2/4/8/16` 动态配置 Cluster 属性；`st.async` 探针中每个发射线程先通过 `mapa.shared::cluster` 解析对端缓冲区与远程 mbarrier 地址，配合本地 `mbarrier.arrive.expect_tx` 完成异步字节计数同步。
6. **Cluster Launch Control (`clusterlaunchcontrol.try_cancel`) 异步字节语义**：
   - `clc_try_cancel_1sm` 向本地 16 字节对齐的 `s_resp` 写入取消响应并完成对应 `mbarrier` 事务字节计数，因此每次发射前必须执行 `mbarrier_arrive_expect_tx(s_mbar, 16u)`，等待后通过 `clc_query_cancel_is_canceled` 解析谓词位。
7. **MUFU 2× `ex2` 并发与反 DCE 构造**：
   - B300 的 `MUFU.EX2` 在 `f32` 与向量 `f16x2` / `bf16x2` 模式下具备更高吞吐，探针内部采用 4 路独立依赖槽与 `CALIB_REP_16` 展开以掩盖约 15 周期流水线延迟，避免指令发射前端成为瓶颈导致测出错误偏低值。
8. **200 ms 稳态预热与 1200W–1400W TDP 热降频监控**：
   - B300 在 1200W–1400W TDP 下存在显著的升压（Burst）与持续稳态（Sustained）频率切换。`ProbeTelemetryRunner` 在首项测试前通过 `measure_silicon_sm_clock_mhz(..., full_warmup=true, steady_state_200ms=!cfg_.quick_mode)` 在全量模式下执行至少 200 ms 的全芯片密集 FMA 预热（随后执行 8192 loops 采样式频标定；`--quick` 模式下执行轻量 2048+8192 loops 预热），激活稳态供电与频率状态；并在每个子探针前后采集硅片 `clock64/globaltimer` 实测主频与 NVML 温度/功耗快照，在 `calibration_environment` 中记录 `max_observed_silicon_sm_clock_mhz`（Burst）、`median_sustained_silicon_sm_clock_mhz`（Sustained）与 `thermal_throttling_detected` 标志（掉频超过 5% 自动告警）。

---

## 五、`b300_profile_fitter.py` 与 `HardwareProfile` Schema 映射关系

`fitters/b300_profile_fitter.py` 读取原始校准 JSON 后，按以下白盒映射规则产出可直接接入 `perf_modeler` 的 `HardwareProfile`：

| 原始校准 JSON 路径 | 拟合 / 转换逻辑 | 目标 `HardwareProfile` 字段 | Tier |
| :--- | :--- | :--- | :--- |
| `calibration_environment.max_observed_silicon_sm_clock_mhz` / `median_sustained_silicon_sm_clock_mhz` | 直接提取并计算 `sustained_ratio = sustained / burst` | `quota.active_clock_mhz_burst`, `quota.active_clock_mhz_sustained` | S0 |
| `compute_subsystem.tensor_core.blackwell_tcgen05` | 在 `2sm` 与 `1sm` 实测键中选取最高实测 TFLOPS，乘 `sustained_ratio` 得持续算力；累加器在 TMEM 故 `regs_per_mma_inst=0` | `compute.units["mma_bf16" / "mma_f16" / "mma_tf32" / "mma_fp8" / "mma_nvfp4"]` | S1 |
| `compute_subsystem.sfu_special_functions.hardware_approx_mufu` | 提取 `ex2.approx.ftz.f32`、`ex2.approx.ftz.bf16x2`、`ex2.approx.f16x2`、`tanh.approx.bf16x2` 吞吐与延迟 | `compute.units["sfu_exp2" / "sfu_exp2_bf16x2" / "sfu_exp2_f16x2" / "sfu_tanh_bf16x2"]` | S0/S1 |
| `compute_subsystem.single_instruction_isa["cvt.rn.e2m1x2.f32"]` | 提取 NVFP4 打包转换延迟与芯片级持续吞吐 | `compute.units["cvt_fp4"]` | S0/S1 |
| `compute_subsystem.pipeline_concurrency_matrix.blackwell_tcgen05_overlap` | 提取 `tcgen05_bf16__sfu_ex2_f32`、`tcgen05_bf16__sfu_ex2_bf16x2`、`tcgen05_bf16__tmem_ld` 的 `concurrency_efficiency_eta` | `compute.co_issue_eta_split_wave` | S0 |
| `compute_subsystem.empirical_roofline.hbm_cold_tier.blackwell_tcgen05_bf16` | 最小二乘拟合 $P(AI)=((AI\cdot BW_0)^{-p}+P_{\text{peak}}^{-p})^{-1/p}$ | `compute.roofline_lp_exponent` | S1 |
| `memory_subsystem.hierarchy_and_topology` | 提取 L1/L2/HBM 延迟与峰值带宽，计算 $V_{1/2} = BW_{\text{peak}} \times \text{Lat}_0$ | `memory.*`, `memory.littles_law_half_sat_bytes` | S0 |
| `device_meta.tmem_per_sm_bytes`, `supports_tcgen05*`, `movement_subsystem...blackwell_tmem_and_clc_movement`, `l2_partition_asymmetry.multism_cross_die_spread_cycles` | 汇总写入 Blackwell 专属扩展元数据块（单位由 `bytes/cycle/SM` 乘 `sm_count * burst_ghz` 转为 `GB/s`） | `supplement["blackwell_architecture"]` | S0/S1 |

---

## 六、上机部署、编译与验证流程

独立打包目录 `b300_gpu_perf_calibrator/` 可直接拷贝至 B300 服务器运行：

```bash
cd b300_gpu_perf_calibrator
./run_b300_calibration.sh --quick   # 快速验证（约 1-3 分钟）
./run_b300_calibration.sh           # 全量高精度 B300 参数采集 + SASS 审计 + Profile 拟合
```

1. **工具链自适应**：B300 (`sm_103a`) 需 CUDA Toolkit 12.9+ / 13.0+；若集群仅安装 CUDA 12.8，`run_b300_calibration.sh` 自动回退至 `GPU_ARCH=sm_100a` 编译运行（也可手动指定 `GPU_ARCH=sm_100a` 或 `sm_103a`）。
2. **100% SASS 强制审计**：编译完成后脚本自动调用 `python3 scripts/verify_isa.py build/gpu_calibrator --arch "${TARGET_ARCH}"`，校验 `UTCMMA`、`LDTM`、`STTM`、`UTCCP`、`UCLCCANCEL`、`UTMALDG` 等核心硬件指令 100% 落盘且无任何未覆盖探针符号。
3. **产出文件**：
   - 原始硬件遥测 JSON：`profiles/b300_${TARGET_ARCH}_profile.json`
   - 性能建模器 `HardwareProfile` JSON：`profiles/b300_modeler_profile.json`
