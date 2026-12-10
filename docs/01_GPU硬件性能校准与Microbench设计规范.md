# GPU 硬件性能校准与 Microbenchmark 工具设计规范（首发靶机：H200）

## 0. 文档定位与设计原则

### 0.1 核心目标
本文档定义一款**通用 GPU 底层性能自动剖析与校准工具**的技术规范。该工具先在 **NVIDIA H200（Hopper 架构，`sm_90a`）** 上完成开发、运行与验证，后续作为跨 GPU 硬件底座校准层，为大模型训练与推理性能建模提供实测硬件参数。

### 0.2 三条基本原则
1. **零外部先验依赖**：工具不内置网上公开的测评数据或官方白皮书纸面峰值，所有缓存层级、延迟周期、可持续带宽、管线重叠率、一致性代价均由微探针（Micro-probes）在目标机器上实测得出。
2. **测出真实曲线而非单一峰值**：实际训推算子很少工作在 100% 理想满载点。工具对每个硬件维度均输出**随并发度、块大小、步长、冲突度变化的分段响应曲线或查找表（LUT）**，准确刻画未饱和区、过渡拐点区与争用退化区。
3. **贴近底层硬件真实执行语义**：核心探针直接使用内联 PTX（Inline PTX）编写，并在编译阶段通过 `cuobjdump --dump-sass` 自动校验最终生成的机器码（SASS），防止编译器死代码消除、指令合并、循环展开篡改或自动聚合掩盖真实的硬件行为。

---

## 1. 全局测量方法论与防失真机制

在进入五大业务测试域之前，所有底层探针统一遵循以下测量与环境控制规范，消除测量噪声：

### 1.1 双时间基准采集与频率锁定
- **周期级精确测量（Cycle-accurate Timing）**：在 Kernel 内部通过 PTX 读取 `%clock64` 寄存器。`%clock64` 与 SM 核心时钟严格同步，不受 GPU Boost 动态调频影响，用于校准单指令真实延迟（Cycles）、CPI、各级缓存命中周期及栅栏停顿周期。
- **纳秒级墙钟测量（Wall-clock Timing）**：通过 PTX 读取 `%globaltimer`（1ns 分辨率全局计时器）以及 Host 侧 CUDA Event，用于计算绝对算力（TFLOPS）与绝对带宽（GB/s）。
- **频率控制与采样**：测试运行前优先通过 `nvidia-smi -lgc` / `-lmc` 锁定 SM 核心频率与 HBM 频率；若目标环境无锁频权限，则在每次 Kernel 执行前后运行高频预热负载并同步采集 NVML 实时频率，记录校准时刻的实际工作频率，确保周期数与墙钟时间严格可换算。

### 1.2 编译器优化隔离与 SASS 静态核验
- **防死代码消除（Anti-DCE）**：所有探针的累加器或最终加载结果统一汇聚至寄存器 `sink_reg`，在 Kernel 末尾使用编译器无法静态推翻、但运行期恒为假的条件判断（例如 `if (sink_reg == runtime_impossible_val) *global_sink = sink_reg;`）绑定全局内存写操作。这样既保留整条测试指令链，又不在主循环和收尾阶段引入实际的内存写流量。
- **防指令重排与合并**：在需要严格保序的单指令延迟或冒险探针中，通过内联 PTX 的显式寄存器数据依赖或 `asm volatile` 约束阻止 `ptxas` 跨指令重排；编译产物必须经过 `verify_sass.py` 检查生成的 SASS 序列（如确认预期生成的 `FFMA`、`MUFU`、`WGMMA`、`ATOMG` 指令数量和顺序与设计完全一致）。

### 1.3 缓存冷热状态精确构造
- **Cold Cache（全冷态，直测 HBM）**：每次迭代前使用远大于全片 L2 容量的独立冲刷缓冲区（如在 H200 上分配 256MB 以上的 Flush Buffer）执行流式覆盖写，确保目标测试数据不在 L1 或 L2 中驻留。
- **Warm L2 / Cold L1（热 L2 冷 L1）**：先预热工作集使其驻留 L2，随后在同 SM 上读取略大于单 SM L1 容量（如 512KB）的辅助数组冲刷本地 L1（使用 `.ca` 路径），再启动正式测量。
- **Warm L1（全热态）**：工作集小于单 SM L1 可用容量，正式计时前先在同 Block 内完成一轮预读。

### 1.4 双规模探针运行模式
每个微基准均支持两种规模维度运行：
1. **单 SM 隔离模式（Single-SM Isolation，`gridDim = 1`）**：扫掠 `blockDim`（1 Thread、1 Warp、4 Warps 至满驻留 Warps）。用于排除片上交叉开关（Xbar）、L2 分区争用和 HBM 带宽瓶颈，纯粹测定单个 SM 内部Warp 调度器、功能单元、寄存器文件与 L1/SMEM 的物理极限。
2. **全片扩展模式（Full-Chip Scaling，扫掠 `gridDim` 从 1 SM 至全卡满 SM 数）**：观测吞吐随活跃 SM 数增加的线性度、饱和拐点及多 SM 争用退化斜率。

---

## 2. 第一大类：计算子系统（Compute Subsystem）

本模块覆盖 GPU 内所有可编程算术与矩阵执行单元，测定单指令延迟/吞吐、管线并发重叠能力、SFU 超越函数特性及经验 Roofline 曲线。

```mermaid
flowchart TD
    C["第一大类：计算子系统"] --> C1["2.1 全计算单元枚举"]
    C --> C2["2.2 单条汇编延迟与吞吐"]
    C --> C3["2.3 SFU 特殊函数专项"]
    C --> C4["2.4 管线并发与浮点/整数独立性"]
    C --> C5["2.5 计算强度扫掠 (Empirical Roofline)"]

    C1 --> U1["FP32 / FP64 标量管线"]
    C1 --> U2["FP16 / BF16 SIMD2 向量管线"]
    C1 --> U3["INT32 / INT64 / 位运算管线"]
    C1 --> U4["SFU 超越函数管线"]
    C1 --> U5["Tensor Core (mma / Hopper wgmma 稠密与2:4稀疏)"]
    C1 --> U6["CVT 类型转换管线 & UDP 统一标量通路"]
```

### 2.1 所有计算单元全集定义
工具对以下全部硬件执行单元建立独立探针：

| 计算单元类别 | 覆盖精度与运算类型 | 代表性 PTX 指令族（H200 `sm_90a` 校准集） | 建模对应上层负载 |
| :--- | :--- | :--- | :--- |
| **FP32 CUDA Core** | FP32 加、乘、融合乘加（含 `.ftz` 冲零对比）、比较最值 | `add.f32`, `mul.f32`, `fma.rn.f32`, `min.f32`, `max.f32` | Softmax 累加、归一化、高精度残差更新、优化器状态更新 |
| **FP64 单元** | FP64 标量加、乘、融合乘加 | `add.f64`, `mul.f64`, `fma.rn.f64` | 高精度科学计算、双精度统计量规约 |
| **半精度 ALU (SIMD2)** | 非 Tensor Core 的 FP16 / BF16 标量与双路打包运算 | `add.f16x2`, `fma.rn.f16x2`, `add.bf16x2`, `fma.rn.bf16x2` | Element-wise 激活（SiLU/GELU）、RoPE 旋转位置编码、逐元素残差相加 |
| **整数与逻辑 ALU** | INT32 加减、32位乘加、64位整数寻址加减、位逻辑、三输入查找表、移位、前导零/位计数 | `add.s32`, `mad.lo.s32`, `add.s64`, `and/or/xor.b32`, `lop3.b32`, `shl/shr/shf`, `popc.b32`, `bfind.u32` | 动态张量下标计算、随机种子生成、低比特位打包解包（INT4/FP4）、掩码计算 |
| **SFU（特殊函数单元）** | 指数、对数、正弦、余弦、平方根、倒数平方根、倒数、双曲正切 | `ex2.approx.f32`, `lg2.approx.f32`, `sin/cos.approx.f32`, `sqrt/rsqrt/rcp.approx.f32`, `tanh.approx.f32/f16x2` | FlashAttention 在线 Softmax、LayerNorm/RMSNorm、激活函数 |
| **Tensor Core（Warp 级）** | FP16, BF16, TF32, FP8 (`e4m3`/`e5m2`), INT8, FP64 DMMA | `mma.sync.aligned.m16n8k*` | 小 Batch 矩阵乘、兼容层算子、寄存器驻留小块矩阵乘 |
| **Tensor Core（Hopper Warp-Group 级）** | 4-Warp 协同异步矩阵乘（SS 双共享内存源 / RS 寄存器+共享内存源）；覆盖 FP8（**严格区分 FP32 累加与 FP16 累加**）、FP16、BF16、TF32、INT8；以及 **2:4 结构化稀疏模式** | `wgmma.mma_async.sync.aligned.m64n*k*`, `wgmma.mma_async.sp.*` | H200 主力大矩阵 GEMM、Grouped GEMM（MoE）、FlashAttention-3 QK/PV 矩阵乘 |
| **CVT 类型转换单元** | 跨位宽/跨格式转换及饱和截断 | `cvt.rn.f16x2.f32`, `cvt.rn.bf16x2.f32`, `cvt.rn.satfinite.e4m3x2.f32`, `cvt.rni.s8.f32` | FP8 / INT8 在线量化与反量化、混合精度 Master Weight 转换 |
| **UDP（统一数据通路）** | Warp 内 32 线程值完全相同时的标量运算与统一寄存器（`UR`）操作 | 编译期/SASS 级 `UADD3`, `UMOV`, `ULDC`, `USHF` | 循环计数器推进、全 Warp 共享基地址与描述符偏移计算 |

### 2.2 单条汇编微基准（Latency & Throughput）
针对 2.1 表中每条核心指令，分别构造两类探针：
1. **纯指令延迟探针（True Latency Probe）**：
   - **构造方法**：单 SM、单 Warp，循环体内展开 256 条背靠背严格真数据依赖（RAW）的同种指令，如 `fma.rn.f32 r0, r0, r1, r2;` 连续串接。对于 `wgmma`，测量从 `wgmma.commit_group` 到 `wgmma.wait_group 0` 完成单次异步指令的端到端延迟，以及连续背靠背发射间隔。
   - **提取指标**：单条指令无争用真实管线延迟（Cycles/Op）。
2. **峰值吞吐与最小饱和并行度探针（Peak Throughput & ILP/TLP Probe）**：
   - **构造方法**：消除循环内指令间依赖，构造 $M$ 条完全独立的寄存器累加链（扫掠指令级并行度 $\text{ILP} \in \{1, 2, 4, 8, 16\}$），同时在主机侧扫掠每个 SM 驻留的活跃 Warp 数（线程级并行度 $\text{TLP} \in \{1, 2, 4, 8, 16, 32, 64\}$）以及全卡 SM 数量。
   - **提取指标**：
     - 单 SM 每周期最大完成指令数（IPC per SM）与算术吞吐（Ops/cycle/SM）；
     - 填满该功能管线所需的最小 $\text{ILP} \times \text{TLP}$ 乘积（用于评估低占用率 Kernel 能否靠单线程多路展开跑满算力）；
     - 针对 `wgmma`，额外扫掠输出矩阵宽度 $N \in \{8, 16, 32, 64, 128, 256\}$，测定小 $N$ 形状下的发射效率折损与达到峰值算力的最小 Tile 尺寸。

### 2.3 SFU 特殊函数单元专项剖析
SFU 吞吐通常远低于常规 FP32 管线，在 Attention 与归一化算子中极易成为实际限速环节。专项测试包含三个维度：
1. **原生硬件指令性能对比**：逐一测定 `ex2.approx`、`lg2.approx`、`sin.approx`、`cos.approx`、`sqrt.approx`、`rsqrt.approx`、`rcp.approx`、`tanh.approx` 在 SASS 映射为单条 `MUFU.*` 指令时的延迟周期与每 SM 每周期吞吐上限。
2. **硬件近似模式（`.approx`）与 IEEE 标准精确模式对比**：对比 CUDA 中 `__expf(x)` / `rsqrtf(x)`（单条硬件 SFU 指令）与标准 `expf(x)` / `sqrtf(x)` / `sinf(x)`（编译器展开为多条 `FMA` + `MUFU` 牛顿迭代与区间修正序列）的指令膨胀倍数、寄存器增量与吞吐落差。
3. **输入值域敏感性探测（Fast Path vs Slow Range-Reduction Path）**：对三角函数 `sin` / `cos` 与指数函数扫掠不同量级的输入值域（如 $|x| < \pi$、$|x| \in [10^2, 10^6]$、次正规数 Subnormals、`Inf/NaN`），检测大自变量触发慢速区间归约分支时的吞吐跌落比例。

### 2.4 管线并发与双发射/多管线重叠探测（Pipeline Concurrency）
本节直接回答**“浮点管线和整数管线是否是物理分开的，能否真正并行执行”**以及各异构计算单元之间的并发干扰程度。

#### 2.4.1 浮点与整数管线并发度精确测定
- **背景逻辑**：即使硬件存在独立的 FP32 单元和 INT32 单元，它们在单个 SM 子分区（Sub-partition / Processing Block）内仍可能受限于 Warp 调度器的每周期指令发射端口宽度（如单周期单发射 vs 双发射），或者部分整数运算（如 32 位整数乘加 `IMAD`）与浮点运算共享数据通路或寄存器读端口。
- **探针构造**：
  - 分别建立纯 `FP32 FMA` 基准吞吐 $T_{\text{fp}}$、纯 `INT32 ADD` 基准吞吐 $T_{\text{iadd}}$、纯 `INT32 MAD` 基准吞吐 $T_{\text{imad}}$、纯位逻辑 `LOP3` 基准吞吐 $T_{\text{lop}}$。
  - 构造无依赖交织指令块，按不同配比 $p:q \in \{4:1, 2:1, 1:1, 1:2, 1:4\}$ 混排浮点与整数指令；同时测试**同 Warp 内指令交织（检验单调度器双发射能力）**与**跨 Warp 异构分工（Warp 0 纯跑 FP32，Warp 1 纯跑 INT32，检验子分区多管线并发能力）**两种模式。
- **量化判据**：设单独执行完等量浮点指令耗时 $C_{\text{fp}}$ 周期，单独执行完等量整数指令耗时 $C_{\text{int}}$ 周期，混合执行实测耗时 $C_{\text{mix}}$ 周期，定义**管线并发效率系数 $\eta$**：
  $$\eta = \frac{C_{\text{fp}} + C_{\text{int}} - C_{\text{mix}}}{\min(C_{\text{fp}}, C_{\text{int}})}$$
  - 当 $\eta \approx 1$：两条管线完全物理独立且发射无阻塞，较短一侧的指令耗时被完全免费隐藏；
  - 当 $\eta \approx 0$：两条管线完全串行抢占同一发射槽或同一执行通路，总耗时等于两者简单相加；
  - 当 $0 < \eta < 1$：存在部分并行，但受发射宽度或寄存器文件端口争用制约，工具直接记录不同配比下的 $\eta(p:q)$ 曲线供算子建模查表。

#### 2.4.2 全管线两两并发重叠矩阵（Pairwise Co-issue Matrix）
采用相同的交织与跨 Warp 分工（Warp Specialization）两套方法，测出以下全部组合的并发重叠效率矩阵：
1. `FP32 FMA` × `INT32 ADD` / `INT32 MAD` / `UDP 统一标量运算`
2. `FP32 FMA` × `SFU (MUFU.EX2 / RSQRT)`
3. `Hopper Tensor Core (wgmma)` × `SFU (MUFU.EX2)`（直接校准 FlashAttention 中矩阵乘与在线 Softmax 指数运算并发时的相互降速比例）
4. `Hopper Tensor Core (wgmma)` × `FP32 FMA` / `CVT 类型转换`（直接校准主循环中矩阵乘与在线反量化、激活后处理重叠时的寄存器端口争用折损）
5. `各计算管线` × `LSU (Shared Load / Global Load)`

### 2.5 计算强度扫掠（Arithmetic Intensity Sweep / Empirical Roofline）
- **构造方法**：固定流式访存内核（每次迭代从指定存储层级加载 16B 向量数据），通过编译期模板参数 $K \in \{0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512\}$ 控制每加载 16B 数据后紧跟执行的计算指令数。
- **三维正交组合**：
  - 数据源层级：`HBM3e (Cold Cache)`、`L2 Cache Resident`、`L1 / Shared Memory Resident`
  - 计算单元：`FP32 FMA`、`FP16/BF16 SIMD2`、`SFU EX2`、`Tensor Core wgmma (BF16 / FP8)`
  - 访存混合比：纯读 + 计算 vs 2读1写 + 计算
- **校准输出**：绘出实测算力随计算强度（FLOPs/Byte）变化的真实曲线，提取：① 经验拐点计算强度 $I_{\text{ridge}}$；② 拐点处的真实算力达成率（通常因访存与计算停顿切换开销低于理论折线交点 10%~25%，该实测折损函数是防止算子建模过于乐观的关键校准项）。

---

## 3. 第二大类：访存子系统（Memory Access Subsystem）

本模块专注于**SM 线程通过加载/存储单元（LSU）及专用纹理/常量路径发起的数据读写行为**，涵盖所有访存通路、存储层级自动探测、空间与读写模式组合、RAW/WAR/WAW 依赖冒险以及典型算子特殊访存形态。

```mermaid
flowchart TD
    M["第二大类：访存子系统"] --> M1["3.1 全访存单元与缓存路径"]
    M --> M2["3.2 存储层次与 TLB 自动探测"]
    M --> M3["3.3 空间模式 × 读写模式矩阵"]
    M --> M4["3.4 RAW / WAR / WAW 寄存器与内存依赖"]
    M --> M5["3.5 特殊算子访存 (im2col / 上下采样等)"]
```

### 3.1 所有访存路径与修饰符覆盖
工具针对以下每条硬件访存通路分别建立延迟与带宽探针：
1. **Global Memory 标准与缓存提示路径**：
   - `ld.global.ca`（Cache at All levels：经 L1 与 L2）
   - `ld.global.cg`（Cache at Global level：绕过 L1，仅缓存于 L2，粒度 32B Sector）
   - `ld.global.cs`（Cache Streaming：标记为流式低优先级驻留，避免污染热点缓存）
   - `ld.global.nc`（Non-coherent / Read-only Cache 路径）
   - 写路径：`st.global.wb`（L2 写回） vs `st.global.wt`（写穿） vs `st.global.cs`
2. **Shared Memory 路径**：`ld.shared.{b8,b16,b32,b64,v2.b32,v4.b32}` 与对应 `st.shared`。
3. **Distributed Shared Memory（Hopper DSMEM 路径）**：使用 `mapa.shared::cluster` 获取同 Cluster 内其他 Block 的 SMEM 地址后直接执行 `ld.shared::cluster` / `st.shared::cluster`。
4. **Constant Memory 路径**：`ld.const` 对比全 Warp 访问同一偏移（单周期硬件广播）与访问 32 个不同偏移（按不同地址数线性串行化退化）的性能斜率。
5. **Texture / Surface 硬件采样路径**：1D Buffer Texture 与 2D Block-Linear Texture 读取，测定纹理缓存空间局部性收益与硬件边界裁剪（Clamp/Zero）零分支优势。
6. **Local Memory（寄存器溢出路径）**：构造超出每线程 255 寄存器上限的受控内核，分别测量 Spill 数据完全命中 L1 与溢出穿透至 L2/HBM 时的真实吞吐折损。

### 3.2 内存结构体系全自动探测（Cache Hierarchy, NUMA L2 & TLB）
工具不硬编码任何缓存大小，通过二维参数扫掠自动识别目标 GPU 的完整存储拓扑：

1. **多级数据缓存级数、容量、行宽与关联度识别（Fine-grained Pointer Chasing）**：
   - **构造方法**：单 SM 单线程执行指针追踪链 `idx = array[idx]`（每次加载地址严格依赖上一次加载返回值，彻底消除硬件并发重叠），二维扫掠**工作集总大小 $W$（从 4KB 按 1.125 倍几何级数细密递增至 512MB）**与**指针跳跃步长 $S$（从 4B 倍增至 4MB）**。
   - **自动解析逻辑**：
     - 随 $W$ 增大出现的每一次延迟阶跃平台，直接对应一级存储边界：L1 Data Cache 实际可用容量（及不同 `cudaFuncAttributeMaxDynamicSharedMemorySize` 切分比例下的剩余 L1 容量） -> 本地 L2 分区容量 -> 全片聚合 L2 总容量 -> HBM 主存空载延迟。
     - 在缓存容量边界附近固定 $W$ 扫掠步长 $S$，根据冲突缺失陡增点反推硬件 Sector 大小、Cache Line 大小及组相联度（Associativity）。
2. **Hopper 双 L2 分区（Dual L2 Partitions）非对称性探测**：
   - H200 等大芯片内部将 L2 物理拆分为两个通过交叉开关互联的分区（uGPU0 / uGPU1），每个 GPC 归属其中一个本地 L2 分区。
   - **构造方法**：通过读取 `%smid` 筛选归属不同 GPC 的 SM，构造定向驻留特定 L2 分区的数据块，分别测量**SM 访问本地 L2 分区**与**跨 Xbar 访问远端 L2 分区**的命中延迟差和单 SM 最大读取带宽差。
3. **多级 TLB 层次与页表遍历惩罚探测**：
   - **构造方法**：分配数 GB 显存（分别在常规默认页、CUDA 虚拟内存管理 `cuMemCreate` 2MB 大页配置下测试），构造步长大于等于页大小（如 $S = 64\text{KB}, 2\text{MB}, 16\text{MB}$）且跨页随机打乱的短指针追踪链——保持总访问节点数很少（如仅访问 64~8192 个元素，总数据量远小于 L2 数据缓存容量，确保数据本身命中 L2），从而剥离数据缓存未命中，单独触发各级 TLB Miss。
   - **提取指标**：L1 TLB、L2 TLB（及可能存在的 L3 TLB）的条目覆盖跨度（TLB Reach）与页表遍历（Page Walk）附加延迟周期。
4. **各级存储吞吐上限与满载延迟曲线（Loaded Latency & Little's Law 校准）**：
   - 在 Shared Memory、L1、L2、HBM 四个层级上，从单 Warp 单在途请求逐步调高全卡活跃 Warp 数与单线程展开度，同步记录实测带宽与辅助指针链测得的实时排队延迟，确定跑满 HBM 95% 峰值带宽所需的**全片最小并发在途字节数（Minimum In-flight Bytes）**。

### 3.3 基础空间模式 × 读写类型正交微基准矩阵
对以下两个维度的笛卡尔积组合进行全覆盖扫掠：

#### 维度 A：空间访存模式
1. **连续访存（Contiguous / Coalesced）**：
   - 线程 `tid` 访问 `base + tid * elem_bytes`。
   - 扫掠元素位宽：`1B (u8)`, `2B (u16)`, `4B (u32)`, `8B (u64)`, `16B (v4.u32)`；
   - 扫掠起始地址偏移对齐度：`offset` 偏离 128B 边界 `0B, 4B, 16B, 32B, 64B`，量化非对齐导致单个 Warp 请求分裂为额外 Sector 事务时的带宽跌落比。
2. **间隔访存（Strided Access）**：
   - 线程 `tid` 访问 `base + tid * stride`。
   - Global 路径扫掠 `stride` 从 `1` 到 `4096` 元素：完整测出有效载荷比随跨 Sector（32B）、跨 Cache Line（128B）下降的理论折损，以及在 `stride` 为 2 的高次幂（如 `4KB, 64KB, 1MB`）时因落入相同 L2 Slice / HBM Channel 哈希桶引发的**通道分区冲突（Partition Camping）额外暴跌**。
   - Shared Memory 路径扫掠 `stride` 从 `1` 到 `32`（4B 与 8B/16B 宽度分别测试）：验证无冲突、2-way、4-way 直至 32-way Bank Conflict 的吞吐退化线性度，以及全线程读同一地址时的硬件广播豁免机制。
3. **随机访存（Random Gather / Scatter）**：
   - 预生成无规则下标数组（包含**均匀随机分布**与模拟真实热词/热门专家的 **Zipf 偏斜分布**两种生成器），扫掠随机寻址窗口大小 $R$（从 32KB 直至 64GB）。
   - 通过单独测量“仅读下标数组”的耗时或采用轻量级寄存器哈希伪随机生成地址（如 Xorshift），剥离下标读取成本，得到纯粹随机访存的有效事务吞吐（Transactions/s）与有效字节带宽。

#### 维度 B：读写操作类型
1. **纯读（Read-only）**：测量各级只读最大可持续带宽。
2. **纯写（Write-only）**：
   - 重点区分**完整缓存行/扇区覆盖写（Full-Sector 32B / 128B Coalesced Store）**与**部分字节掩码写（Partial Write，如跨步写 4B）**。部分写如果采用写分配策略会迫使 L2 先从 HBM 读回旧行再合并（产生隐藏的 1:1 额外读流量），对比 `.wb` 与 `.wt` / `.cs` 在纯写场景下的实际 HBM 带宽消耗。
3. **确定性读写混合（Deterministic Read-Write Mix）**：
   - **异地址流式混合**：扫掠读写数据量配比 `R:W` 为 `8:1, 4:1, 2:1, 1:1, 1:2, 1:4`（典型如 `Out[i] = A[i] + B[i]` 为 `2:1`），测定 HBM 总线在高频读写方向切换（Read-to-Write Turnaround）时的总线效率损失（即实测读写总带宽与纯读峰值带宽之比）。
   - **同地址读改写（In-place Read-Modify-Write）**：`A[i] = A[i] * alpha + beta`，测量读出后原地回写对缓存行的复用增益。
4. **随机读写混合（Random R/W Mix）**：
   - 按可控读写概率 $P_{\text{read}} \in \{0.25, 0.5, 0.75, 0.9\}$ 动态交替发出随机地址读与随机地址写，校准复杂动态内存池管理或图节点更新负载下的最坏带宽底线。

### 3.4 数据依赖与流水线冒险测试（RAW / WAR / WAW Hazards）
针对用户明确要求的**写后读（RAW）、读后写（WAR）、写后写（WAW）**三类依赖，硬件在**寄存器文件（Scoreboard 记分牌）**和**内存子系统（LSU 与缓存队列）**具有完全不同的处理机制，必须分两层分别建探针：

#### 3.4.1 寄存器记分牌层冒险（Register-level Dependencies）
1. **寄存器 RAW（写后读，真数据依赖）**：
   - 探针模式：`Prod_Inst %r1, ...` 后间隔 $N \in \{0, 1, 2, \dots, 32\}$ 条无关指令，再执行 `Cons_Inst ..., %r1`。
   - 覆盖组合：`Global Load (L1 Hit / L2 Hit / HBM)` -> `ALU`、`Shared Load` -> `ALU`、`SFU` -> `ALU`、`Shuffle` -> `ALU`、`ALU` -> `Branch Predicate`。
   - 校准指标：不同产生者-消费者组合的精确停顿周期（Load-to-Use / Exec-to-Use Stall Cycles）及完全隐藏该停顿所需的最小独立指令填充数。
2. **寄存器 WAW（写后写，输出依赖）**：
   - 探针模式：先发射一条长延迟或可变延迟管线指令写入 `%r1`（例如 `ld.global.cg.u32 %r1, [addr]` 或 `rcp.approx.f32 %r1, %r2`），不读取 `%r1`，紧接着发射一条短固定延迟 ALU 指令覆写同一目标寄存器 `mov.u32 %r1, %r3`（在 PTX 内使用条件执行或特定内联块阻止 `ptxas` 直接删掉前一条指令）。
   - 校准指标：硬件写记分牌（Write Scoreboard / Wait Barrier）为防止先发射的慢指令晚写回破坏最终值，强制阻塞后一条快指令所产生的停顿周期。
3. **寄存器 WAR（读后写，反依赖）**：
   - 探针模式：先发射一条异步/缓冲消费源寄存器 `%r1` 的指令（典型场景一：`st.global [addr], %r1` 在存储队列积压时；典型场景二：Hopper `wgmma` 的 RS 模式从寄存器读取矩阵 A 分片），紧接着下一条指令立即修改 `%r1`（`add.f32 %r1, %r1, 1.0`）。
   - 校准指标：硬件读记分牌（Read Hold / Register Reuse Hazard）释放源寄存器前的等待周期开销。

#### 3.4.2 内存地址层冒险（Memory-level Aliasing & Forwarding）
在同一线程或同一 Warp 内对**完全相同的内存地址 `[addr]`** 构造背靠背序列（分别在 Shared Memory 和 Global Memory 上测试，间隔 $N \in \{0, 1, 2, 4, 8, 16\}$ 条无关指令）：
1. **内存 RAW（Store -> Load 同地址转发测试）**：
   - `st [addr], val1` 后紧跟 `ld reg, [addr]`。
   - 校准目标：探测 Shared Memory 与 L1 Data Cache 是否支持低延迟写到读直接转发（Store-to-Load Forwarding），抑或是由于 L1 Write-through 策略导致 `st` 引发本地行失效或必须等待写请求排空至 L2 后 `ld` 才能拿到新数据的高额停顿周期。
2. **内存 WAR（Load -> Store 同地址测试）**：
   - `ld reg, [addr]` 后紧跟 `st [addr], val2`。
   - 校准目标：测量 LSU 读写队列保序开销及紧跟的写操作是否破坏在途读批次合并。
3. **内存 WAW（Store -> Store 同地址/同扇区连续写测试）**：
   - 对同一地址或同一 32B Sector 内相邻字节连续发出 $K \in \{2, 4, 8, 16\}$ 次 `st`。
   - 校准目标：测定写合并缓冲（Write-Combining Buffer）的深度与吸收效率——即连续写同一行是被硬件合并为单次 L2/HBM 事务，还是产生 $K$ 倍排队背压。

### 3.5 算子级特殊访存模式微基准
针对视觉、多模态与序列模型中无法简化为规则连续/固定步长的典型特殊访存建立专用参数化探针：

1. **卷积转矩阵乘访存模式（im2col / Implicit GEMM 滑动窗口重叠读）**：
   - **访存本质**：输入张量 $(N, H, W, C)$ 经卷积核 $(R, S)$、步长 $(\text{stride}_h, \text{stride}_w)$、膨胀率 $(\text{dilation}_h, \text{dilation}_w)$ 映射为逻辑矩阵 $(N\cdot H_{out}\cdot W_{out}, C\cdot R\cdot S)$。相邻空间窗口高度重用同一批输入元素（数据重用度约为 $R\cdot S / (\text{stride}_h\cdot \text{stride}_w)$），但当通道数 $C$ 较小时（如首层 $C=3, 4, 8$ 或分组卷积 Depthwise $C=1$）存在严重的短向量截断与非对齐读取；当膨胀率大于 1 时产生二维跳跃跨步。
   - **探针扫掠参数**：$C \in \{1, 3, 4, 8, 16, 32, 64, 128\}$、卷积核 $3\times 3 / 5\times 5 / 7\times 7$、步长 $1 / 2$、膨胀率 $1 / 2 / 4$。
   - **三路径横向校准**：
     - 路径 A：显式 `im2col` 展开写回 HBM 所需的额外读写带宽开销；
     - 路径 B：Implicit GEMM 通过 SM LSU 在线计算多维坐标与边界谓词（Predicated Load）加载至 Shared Memory 的有效吞吐及地址计算指令占比；
     - 路径 C：**Hopper TMA 硬件 `im2col` 模式**（`cp.async.bulk.tensor.3d/4d/5d...im2col`），实测硬件张量引擎自动处理滑动窗口偏移与 Padding 填零相比路径 B 节省的指令数与有效带宽提升。
2. **上下采样访存模式（Upsampling & Downsampling）**：
   - **上采样（Upsampling）**：
     - *最近邻（Nearest Neighbor）*：按放大倍数 $s \in \{2, 4\}$ 或非整数比例映射，相邻输出线程重复读取同一输入像素，校准 L1 Cache 扇出多播吸收重复读的能力。
     - *双线性与双三次插值（Bilinear / Bicubic）*：每个输出点需读取源图二维 $2\times 2$ 或 $4\times 4$ 邻域（跨行距离为图像宽度 $W \times C$），且非整数缩放时相邻线程的 $2\times 2$ 窗口会随机跨越 32B Sector 与 128B Cache Line 边界。工具对比三种实现路径的有效吞吐：① Global LSU 直接发 4/16 次读取；② 协同预取二维 Halo Tile 进 Shared Memory 再插值；③ **2D Texture 硬件线性插值路径（`tex.2d.v4.f32.f32`）**。
     - *亚像素重排（PixelShuffle / Depth-to-Space）*：通道维与空间维重排 $(C\cdot r^2, H, W) \to (C, H\cdot r, W\cdot r)$，校准小通道粒度下的交错写合并折损。
   - **下采样（Downsampling）**：
     - *带步长下采样与局部池化（Strided Subsampling / Avg & Max Pool）*：扫掠窗口与步长 $2\times 2, 3\times 3, 4\times 4$，量化高读写不对称比（如读 4 写 1 或跳行抽样读）下的 Sector 有效利用率。
3. **通用补充特殊模式（模块化预留，服务后续训推算子）**：
   - **二维/高维转置（Transpose）**：直写跨步读 vs Shared Memory 中转（含 Bank Conflict Padding 与 Swizzle 对比）。
   - **分页块表间接寻址（Paged Block Access）**：先查二级页表 `block_table[seq][logical_blk]` 再按块大小（如 Block Size = 16, 32, 64, 128 Tokens）连续读取，校准小页块碎片化对 HBM 预取与带宽达成率的影响。

---

## 4. 第三大类：数据搬运子系统（Data Movement Subsystem）

**与“访存子系统”的严格区分**：“访存”考察计算线程通过寄存器读写数据的细粒度行为；“搬运”考察通过专用拷贝指令、异步硬件通道或独立 DMA 引擎在不同存储层级或设备间成块迁移数据的效率，重点关注**块大小-带宽曲线、固定启动延迟、对 SM 寄存器/发射槽的占用，以及与后台计算并发时的资源抢占**。

### 4.1 全数据搬运单元与通道覆盖

| 搬运层级与路径 | 硬件搬运执行单元 | 核心 PTX / API 原语 | 核心校准关注点 |
| :--- | :--- | :--- | :--- |
| **Global <-> Shared（传统路径）** | SM LSU + 通用寄存器中转 | `ld.global` -> `reg` -> `st.shared` | 占用大量临时寄存器与两条发射指令，带宽受活跃线程数限制 |
| **Global -> Shared（异步拷贝）** | Async Copy 通道 | `cp.async.ca.shared.global` (4/8/16B), `cp.async.cg.shared.global` (16B bypass L1) | 绕过寄存器直写 SMEM；测试多级流水 `commit_group` / `wait_group` 深度对延迟的隐藏效果 |
| **Global <-> Shared / DSMEM（Hopper TMA）** | **TMA（Tensor Memory Accelerator）独立硬件引擎** | `cp.async.bulk.tensor.*`, `cp.async.bulk.*`, `cp.reduce.async.bulk.*`, `mbarrier` | 单线程发起、硬件多维寻址、Swizzle 排布、自动越界填零、写回硬件归约、**Cluster 多播** |
| **Shared <-> Register（矩阵分片）** | SMEM 矩阵加载/存储重排单元 | `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}{.trans}.b16`, `stmatrix.*` | 专为 Tensor Core 排布寄存器分片；对比带 `.trans` 硬件16位转置与不转置的吞吐差异 |
| **Register <-> Register（Warp 内）** | Warp Shuffle 交叉网络 | `shfl.sync.{idx,up,down,bfly}.b32` | Warp 内规约、广播、蝶形交换的真实延迟与每周期字节带宽 |
| **Host <-> Device / Peer <-> Peer** | **硬件 DMA Copy Engine (CE)** | `cudaMemcpyAsync` / `cuMemcpyAsync` | 独立于 SM 执行，零 SM 算力占用，但存在驱动下发开销及与 SM 争抢 L2/HBM 接口带宽 |

### 4.2 Hopper TMA 深度校准专项
TMA 是 H200 高性能算子（GEMM、FlashAttention-3、卷积）最关键的数据供给通道，单独设立五项定量校准实验：
1. **块粒度与启动开销扫掠**：单次 TMA 传输字节数从 `128B` 倍增至 `64KB`，测定摊薄单线程发起指令、`mbarrier.arrive.expect_tx` 与异步完成通知开销所需的最小高效 Tile 尺寸，以及 TensorMap 描述符驻留全局内存/常量缓存 vs 动态修改后执行 `fence.proxy.tensormap` 的延迟代价。
2. **多维形状与边界越界惩罚**：对比 1D Bulk 连续搬运与 2D/3D/4D/5D TensorMap 搬运（扫掠内层连续维字节宽度 `BoxDim[0]` 从 32B、64B、128B 到 256B，以及部分块落在张量边界外触发硬件自动填零时的吞吐变化）。
3. **Swizzle 布局吞吐验证**：对比 `SWIZZLE_NONE`、`SWIZZLE_32B`、`SWIZZLE_64B`、`SWIZZLE_128B` 在写入 Shared Memory 时的 TMA 搬运速率，并串联紧随其后的 `wgmma` / `ldmatrix` 读取阶段测定端到端无 Bank Conflict 收益。
4. **TMA 反向写回与异步硬件归约（`cp.reduce.async.bulk`）**：对比普通 SM `st.global`、TMA `cp.async.bulk` 覆盖写回，以及 TMA 异步归约写回（支持 `add`/`min`/`max`/`inc`/`and`/`or`/`xor` 直接在 L2/SMEM 完成累加，广泛用于 Split-K 矩阵乘与梯度汇总）的带宽曲线。
5. **TMA Cluster Multicast（跨 SM 硬件多播搬运）**：在 Thread Block Cluster 规模为 `1, 2, 4, 8, 16` 时，测量 `cp.async.bulk.tensor...multicast::cluster` 从 L2 读取一份数据同时广播写入多个 SM Shared Memory 的聚合有效带宽，以及实测对 L2 读取流量的成倍削减效果。

### 4.3 DMA Copy Engine (CE) 探测及“搬运 vs 计算”并发干扰校准
1. **硬件 CE 拓扑与双工能力探测**：
   - 自动递增并发 CUDA Stream 数量，同时提交 H2D、D2H、D2D、P2P（跨卡 NVLink）任务，识别硬件真实可用的独立异步 Copy Engine 数量及单向/双向并发总带宽。
   - **Host NUMA 亲和性对比**：在双路 CPU 服务器上，分别绑定与目标 H200 直连同一 PCIe Root Complex 的近端 NUMA 节点锁页内存（Pinned Memory）与跨 CPU Socket 互联的远端 NUMA 节点锁页内存，校准跨 Socket 带来的 PCIe Gen5 带宽折损与延迟增量。
2. **数据搬运与主计算 Kernel 并发干扰模型（Overlap Interference Calibration）**：
   - **问题背景**：在训推流水线（如 ZeRO 参数预取、KV Cache 卸载、张量并行通信掩盖）中，常假设计算与搬运可以 100% 免费重叠；实际上两者会共享 HBM 控制器与 L2 交叉开关，若使用少量专用 SM 搬运还会挤占全卡功耗预算与SM配额。
   - **对照探针设计**：后台持续运行高算力 `wgmma` GEMM 或访存密集型 Kernel，前台同时启动数据搬运，对比以下两种搬运机制在不同搬运流量强度下对主计算 Kernel 造成的**算力降幅百分比 $\Delta \text{Perf}_{\text{compute}}$** 与**搬运自身带宽降幅百分比 $\Delta \text{BW}_{\text{move}}$**：
     - 方案一：使用**硬件 Copy Engine (`cudaMemcpyAsync`)** 在后台搬运；
     - 方案二：切分 $K \in \{2, 4, 8, 16, 24\}$ 个 SM 运行**通信/搬运专用 Kernel（SM-based Copy / TMA Copy）**，其余 $N_{\text{SM}} - K$ 个 SM（$N_{\text{SM}}$ 为运行时探测的全卡可用 SM 总数）运行主计算。

---

## 5. 第四大类：通信、互联与 PTX 级 RDMA 深度剖析

本模块从片内跨 SM、单机多卡 NVLink/NVSwitch 到跨机 PCIe RDMA 网卡逐层测定通信延迟与带宽，并深入到 **PTX 指令集层面**界定硬件原生支持的 RDMA 形态及其严格保证的内存一致性边界。

```mermaid
flowchart LR
    subgraph IntraGPU["Tier 0: 片内跨 SM (GPC Cluster)"]
        SM0["SM A"] <-->|"DSMEM ld/st/cp.async.bulk"| SM1["SM B"]
    end
    subgraph IntraNode["Tier 1: 单机多卡 (NVLink 4.0 / NVSwitch)"]
        GPU0["H200 #0"] <-->|"Peer PTX ld/st/atom/cp.async.bulk\n& NVLS multimem.ld_reduce/st"| GPU1["H200 #1..#7"]
    end
    subgraph InterNode["Tier 2: 跨机网络 (GPUDirect RDMA / IBGDA)"]
        GPU0 <-->|"PCIe Gen5:\n1. NIC DMA 读写 HBM\n2. GPU PTX st.mmio 直敲网卡 Doorbell"| NIC["RDMA NIC (IB / RoCEv2)"]
    end
```

### 5.1 全层级互联带宽与延迟矩阵校准
对每个互联层级，统一扫掠消息字节数（从 `4B` 超小同步信号、`128B` 单缓存行、`4KB~256KB` 中小消息，直至 `64MB~1GB` 大张量），拟合分段通信延迟-带宽模型：

1. **Tier 0 - 片内跨 SM 互联（Hopper Cluster DSMEM）**：
   - 扫掠 Cluster Size $\in \{2, 4, 8, 16\}$，测试同 Cluster 内相邻 SM 点对点读写、环形交换（Ring）与全交换（All-to-All）延迟与聚合带宽，对比经由 Shared Memory Cluster 直连与经由 L2 Cache 中转的性能盈亏平衡点。
2. **Tier 1 - 单机卡间互联（NVLink / NVSwitch Scale-up）**：
   - **拓扑矩阵探测**：自动遍历机内所有 GPU 对 $(i, j)$，测出单向写、单向读（评估 NVLink P2P Push Write 与 Pull Read 效率差异）、双向全双工对打、1 对 $N$ 广播、全卡并发 All-to-All 带宽矩阵。
   - **Hopper NVLS（NVLink SHARP）硬件多播与网内规约校准**：
     - 通过 `cuMemCreate` + 多播对象绑定（Multicast Handle）映射多卡对称地址，直接使用 **PTX `multimem` 指令族**（`multimem.ld_reduce.{add,min,max}.{f32,f16x2,bf16x2}` 与 `multimem.st`）进行实测；
     - 横向对比三种单机 AllReduce 底层实现路径的延迟与总线利用率：① 传统 SM P2P `ld.global` 逐卡拉取累加再 `st.global` 写回；② Copy Engine 分段 Ring 搬运；③ PTX `multimem` 交换芯片硬件网内规约与单次多播写回。
3. **Tier 2 - 跨机网卡直连（GPUDirect RDMA Scale-out）**：
   - 在多机或单机双网卡环回环境下，对比 **GPUDirect RDMA 零拷贝路径（NIC PCIe 直读直写 HBM）** 与 **Host Pinned Memory 中转路径（GPU <-> Host <-> NIC）** 在不同消息大小、不同并发 Queue Pair (QP) 数量下的端到端延迟与线速达成率。

### 5.2 PTX 级别 RDMA 支持深度拆解
在 GPU 体系结构中，“PTX 级别的 RDMA”对应两种不同物理范围但语义紧密衔接的硬件机制，工具分别对其底层指令序列建立基准探针：

#### 形态一：NVLink / Fabric 内存语义单边直访 RDMA（Load/Store Native RDMA）
- **支持程度**：在单机 NVSwitch 域（如 8 卡 H200）或多节点 NVLink Fabric 域内，远端 GPU 的 HBM（乃至同 Cluster 内远端 SM 的 DSMEM）通过统一虚拟地址空间直接暴露给本卡 SM。**PTX 的常规与异步内存指令本身就是单边硬件 RDMA 原语**，完全不需要远端 GPU 启动任何接收线程参与：
  - 细粒度单边读写与同步：`ld.acquire.sys.global`、`st.release.sys.global`（最小支持 1B~16B 原子级低延迟信令传递，适合极小 Token 路由与低延迟推理通信）；
  - 单边远程原子操作：`atom.*.sys.global`、`red.*.sys.global`（直接在远端 GPU 的 L2 Atomic Unit 或 NVSwitch 上完成原子修改或累加）；
  - 块级异步单边 RDMA：TMA / `cp.async.bulk` 直接以远端 Peer 映射地址为源或目的搬运大块数据；
  - 网内多播 RDMA：`multimem.st.*` / `multimem.ld_reduce.*`。
- **微探针设计**：构造双卡 Ping-Pong 探针（卡 0 SM 执行单条 PTX `st.release.sys.global.v4.u32` 写负载并翻转远端标志字，卡 1 SM 执行 `ld.acquire.sys.global.u32` 轮询标志字并回写），精确测定跨卡 PTX Load/Store 单边 RDMA 的**最小空载往返延迟（Zero-load RTT）**及随活跃 Warp 数扩展的带宽曲线（例如需要多少个 SM 专门发包即可跑满双向 NVLink 带宽，释放其余 SM 给矩阵计算）。

#### 形态二：GPU 线程直驱 PCIe 网卡的跨机 RDMA（IBGDA / GPU-Initiated RDMA）
- **支持程度**：跨以太网（RoCEv2）或 InfiniBand 时，物理传输由 RDMA 网卡（RNIC）完成。PTX 没有名为 `rdma_post_send` 的高层指令，但 **PTX 8.x 提供了完整的底层内存序、系统级栅栏与设备 MMIO 写指令，使 GPU 线程无需中断或唤醒 CPU 即可在 Kernel 内直接组装工作队列（WQE）、写入网卡 Doorbell 寄存器并轮询完成队列（CQE）**：
  1. **准备发送数据与 WQE 描述符**：GPU Warp 将待发数据写入 HBM 发送缓冲区，并将 RDMA Write / Atomic WQE 结构体写入映射到 GPU 地址空间的发送环（SQ Buffer，位于 HBM 或 Host Memory）。
  2. **系统域可见性保序**：执行 PTX `fence.acq_rel.sys`（确保在触发 Doorbell 前，上述 HBM/内存中的负载数据和 WQE 字节已对 PCIe 域内的网卡 DMA 引擎完全可见，不会被乱序延后）。
  3. **PTX 设备寄存器直写（Doorbell 触发）**：网卡的 User Access Region（UAR / BlueFlame Doorbell 寄存器）通过 PCIe BAR 映射进 GPU 虚拟地址空间。GPU 选举单个线程执行 PTX **`st.mmio.relaxed.sys.global.u64 [uar_doorbell_addr], doorbell_val`**（PTX 8.2+ 专用 `.mmio` 修饰符，明确告知硬件该目标为有副作用的内存映射 I/O 寄存器，严禁缓存、严禁合并消除或无故拆分；若编译目标低于 PTX 8.2 则对应 `st.volatile.global` 配合系统栅栏）。
  4. **完成通知轮询（CQ Polling）**：发送端确认发完或接收端等待远端 RDMA Write with Immediate / Atomic 到达时，GPU 线程在循环中执行 PTX **`ld.acquire.sys.global.u32 %cqe_flag, [cq_addr]`** 轮询完成位。
- **微探针设计**：
  - 单独测定 GPU SM 发起 PCIe BAR 空间 `st.mmio.relaxed.sys` 写操作的发射延迟、最大每秒 Doorbell 触发率（Doorbells/s）以及多 Warp 并发写同一/不同 UAR 页时的队列锁或 PCIe Posted Write 吞吐上限；
  - 如有 RNIC 环境，实测 CPU 代理下发 RDMA（CPU Proxy GDR）与 GPU PTX 直驱下发（IBGDA）在小包（64B ~ 8KB，典型 MoE All-to-All Dispatch 粒度）下的延迟差与消息率（MPS）上限。

### 5.3 RDMA 路径下硬件保证的一致性级别边界与同步开销校准
这是构建正确跨卡/跨机融合算子以及准确预测同步开销的关键，文档明确界定以下三条硬件一致性边界并通过探针量化其开销：

1. **边界一：外部 RDMA 写入仅保证到本卡 L2 Cache 一致性域，不自动穿透刷新私有 L1 Cache**
   - **硬件事实**：无论是远端 GPU 通过 NVLink 发起的 P2P 写，还是远端网卡通过 PCIe GPUDirect RDMA 发起的 DMA 写，事务到达接收端 GPU 时均落地于接收端的 **L2 Cache / HBM 一致性域**。GPU 内部**没有在全片各个 SM 的私有 L1 Data Cache 之间运行硬件缓存监听失效协议（Snooping）**。
   - **PTX 行为差异与后果**：若接收端线程使用默认的弱序指令 `ld.weak.global.ca`（默认 C++ 普通指针解引用），一旦本地 L1 中残留该地址的旧缓存行，就会直接命中脏数据！当且仅当 PTX 指令显式声明作用域为 `.gpu`（同卡跨 SM）或 `.sys`（跨卡/跨 PCIe 网卡/跨 CPU），例如 `ld.relaxed.sys.global`、`ld.acquire.sys.global` 或在读取前执行 `fence.acq_rel.sys` 时，硬件才强制绕过本地陈旧 L1 直取 L2 一致性域数据（或触发受控失效）。
   - **探针量化**：实测跨卡/跨设备数据到达后，使用 `.sys` / `.gpu` 限定符直接读取与先经栅栏刷新后批量 `.nc`/`.cg` 读取之间的带宽与延迟差。

2. **边界二：Payload 与 Flag 的跨设备保序保证（Release-Acquire 语义边界）**
   - **硬件事实**：
     - 在 NVLink 跨卡通信中，网络路由本身可能因多链路负载均衡产生数据包乱序到达！如果发送端用普通写发 Payload 紧接着用普通写发 Flag，接收端可能先看到 Flag 置位但 Payload 尚未全部落盘。发送端必须使用 `st.release.sys` 写 Flag（或 `st.weak` 写完 Payload 后执行 `fence.acq_rel.sys` 再写 Flag），接收端必须使用 `ld.acquire.sys` 读 Flag，硬件才会排空此前所有在途写事务并阻塞后续读提前执行。
     - 在跨机 RNIC PCIe DMA 写入场景下，网卡按序向 PCIe 发出 Payload Posted Writes，最后发出最后字节或 CQE Posted Write（关闭 PCIe Relaxed Ordering 位时）。PCIe 协议保证后发的 CQE 写不会越过先发的 Payload 写提前到达 GPU Root Complex / L2；此时接收端 GPU 只需对 CQE 执行 `ld.acquire.sys`，一旦读到新 CQE，硬件即保证此前网卡写入的所有 Payload 在本卡 **通用 SM `.sys` 读路径**下已完全可见。

3. **边界三：通用内存代理（Generic Proxy）与异步硬件引擎代理（Async Proxy：TMA / `wgmma`）的一致性隔离**
   - **硬件事实（Hopper 极易踩坑点）**：在 H200 上，即便接收端 SM 线程已经通过 `ld.acquire.sys` 确认远端 NVLink 或 RDMA 网卡发来的矩阵分片到达了 HBM/L2，如果接下来该 SM 立即启动 **TMA (`cp.async.bulk.tensor`)** 去搬运这块数据，或者在 DSMEM 上收到远端写后立即启动 **`wgmma`** 读取 Shared Memory，由于 TMA、TensorMap 读取器与 `wgmma` 走的是独立于通用 LSU 的**异步代理通道（Async Proxy）**，普通 `.acquire.sys` 不能自动约束异步代理的预取顺序！必须显式执行 **`fence.proxy.async`**（或修改描述符后执行 `fence.proxy.tensormap`）打通代理间可见性。
   - **探针量化**：工具专门测量 `fence.proxy.async` 在不同作用域下的独立延迟周期与对流水线发射的停顿影响。

---

## 6. 第五大类：内存一致性级别与原子操作深度剖析

本模块独立测定各级内存一致性栅栏的代价，并围绕用户提出的四个核心维度对 GPU 原子操作进行全场景定量剖析。

### 6.1 内存一致性级别（Scopes & Orderings）基准测试
1. **四大作用域（Scope）定义与物理边界**：
   - `.cta`：单个 Thread Block（CTA）内部可见，同步边界止步于所属 SM 的 L1 / Shared Memory。
   - `.cluster`（Hopper 新增）：同 Thread Block Cluster 内多个 SM 之间可见，覆盖 GPC 内部跨 SM 网络与 DSMEM。
   - `.gpu`：单张 GPU 内所有 SM 与本地引擎可见，同步边界位于本卡全片 L2 Cache。
   - `.sys`：全系统可见，跨越 NVLink 至远端 GPU、跨越 PCIe 至主机 CPU 与 RDMA 网卡。
2. **栅栏与带序访存微探针**：
   - 测量纯栅栏指令在空载流水线与前置存在 $N \in \{1, 4, 16, 64\}$ 个未完成写请求时的排空等待周期（Drain Latency）：
     - 块级与簇级屏障：`bar.sync` vs `barrier.cluster.arrive` + `barrier.cluster.wait`
     - 获取释放栅栏：`fence.acq_rel.{cta, cluster, gpu, sys}`
     - 顺序一致强栅栏：`fence.sc.{cta, cluster, gpu, sys}`（重点测量 `.sc.sys` 为保证全局全序而冲刷并等待全系统写确认返回的高昂停顿周期）
   - 测量带序加载/存储单指令相比 `.weak` 普通指令的吞吐比率：
     - `ld.{weak, relaxed, acquire}.{cta, cluster, gpu, sys}.global`
     - `st.{weak, relaxed, release}.{cta, cluster, gpu, sys}.global`

### 6.2 原子操作四维全场景微基准（Atomic Operations Suite）

#### 6.2.1 被测指令空间定义
所有原子实验统一正交覆盖以下指令属性，确保不遗漏实际训推算子用到的任何原子形态：
- **返回语义二分**：
  - `atom.*`：**带返回值原子操作**（请求必须发往目标存储单元执行完毕并将旧值原路返回至 SM 目标寄存器，受往返延迟与寄存器写回带宽双重制约）。
  - `red.*`：**无返回值归约原子操作**（Reduction，单向投递即忘 Fire-and-Forget，SM 发出后无需等待旧值返回，L2 Atomic Unit 或 NVSwitch 可直接流水化吞吐，常比 `atom` 快数倍！）。
- **数据类型与运算类型**：
  - 整数：`u32 / s32 / u64` 上的 `add, min, max, inc, dec, and, or, xor, exch, cas`；
  - 单精度浮点：`f32` 上的 `add`；
  - 半精度打包向量：**`f16x2` 与 `bf16x2` 上的 `add`**（大模型反向传播梯度累加、Embedding 梯度聚合与 MoE Combine 高频使用，检验双路向量化原子加相对标量 `f32` 的吞吐收益）；
  - 双精度与宽位宽：`f64 add`、Hopper 支持的 **`b128 exch / cas`**（16 字节无锁队列节点原子替换）。
- **目标存储位置**：`Shared Memory (.shared::cta)`、`Cluster DSMEM (.shared::cluster)`、`本地 Global Memory (.global)`、`跨 NVLink 远端 Peer Global Memory`、`跨 PCIe Host Pinned Memory`。

```mermaid
flowchart TD
    A["6.2 原子操作全维度剖析"] --> S1["场景一：单个单元发出原子操作\n(单线程无竞争延迟与发射率)"]
    A --> S2["场景二：高并发但零碰撞\n(同缓存行合并 vs 跨L2分区峰值吞吐)"]
    A --> S3["场景三：地址碰撞性能扫掠\n(剥离编译器预聚合 vs 真实硬件碰撞队列)"]
    A --> S4["场景四：不同一致性级别对比\n(.cta/.cluster/.gpu/.sys × .relaxed/.acq_rel)"]
```

#### 6.2.2 场景一：单个单元发出原子操作（Single-Unit Uncontended Baseline）
- **配置**：`gridDim = 1, blockDim = 1`（仅激活单个 SM 上的单个线程，完全零竞争）。
- **测试子项**：
  1. **往返延迟（RTT Latency）**：使用 `atom.add` 构造数据依赖链（将本次 `atom` 返回值作为下一次操作数或地址偏移参与计算，偏移量为 0 以保持同一地址或按步长递进），分别在**目标地址热驻留 L2**、**冷态直穿 HBM**、**位于 Shared Memory**、**位于跨 NVLink 远端卡 HBM** 四种位置测定单次原子操作的完整往返周期数。
  2. **单线程发射速率（Single-Thread Issue Throughput）**：解除指令间依赖，对比单个线程背靠背连续发射独立 `atom` 与连续发射独立 `red` 的每周期发射上限及在途请求队列深度限制。

#### 6.2.3 场景二：原子操作并发但不碰撞时的性能（Concurrent, Non-Colliding）
- **配置**：逐步增加活跃 SM 数（1 -> 全卡满 SM）与每 SM 活跃 Warp 数，保证全卡所有并发线程在同一时刻访问**互不重叠的独立内存地址**。
- **三个微架构揭示子实验**：
  1. **同缓存行/同扇区内相邻独立地址（Coalesced Distinct Words）**：Warp 内第 `lane` 号线程操作 `base + warp_global_id * 128B + lane * 4B`。测试硬件 LSU 是否能将同一 Warp 对同一 32B Sector / 128B Cache Line 内不同槽位的 32 个独立原子请求打包合并为一个宽事务送入 L2 Atomic Unit。
  2. **跨缓存行均匀打散至全片所有 L2 Slices（Distributed Peak Atomic Throughput）**：每个线程操作相距 `128B` 或大质数步长的独立缓存行，使请求均匀散列到全芯片所有 L2 分区与全部 ROP/Atomic 子单元，测出整张 H200 硬件原子处理单元的**绝对峰值无碰撞吞吐（GOps/s）**。
  3. **跨缓存行但哈希集中于单一 L2 Slice（Single-Slice Bottleneck）**：按 L2 Slice 哈希周期步长选址，使不同地址全部落入同一个 L2 子切片，测定单个 L2 原子管道的局部吞吐上限。

#### 6.2.4 场景三：原子操作碰撞之后的性能（Address Collision & Hotspot Contention）
- **关键防失真设计——剥离编译器自动 Warp 预聚合优化**：
  - 当用户在 CUDA C++ 中直接写 `atomicAdd(same_ptr, val)` 且 Warp 内多个线程指向同一地址时，`nvcc` 编译器通常会在生成 PTX/SASS 时自动插入一段基于 `match.any.sync` + `redux.sync` / `shfl.sync` 的分支代码：先在寄存器内把同地址的线程值加起来，只推选 1 个 Leader 线程发出 1 次硬件原子指令！这会导致测出来的是“寄存器规约性能”而非“硬件原子碰撞性能”，而在 CAS 自旋锁或复杂动态下标未命中编译器模式时性能却突然暴跌。
  - 因此，本工具在场景三中**强制同时运行两套对照探针**：
    1. **裸硬件内联 PTX 探针（Raw PTX `atom` / `red`）**：直接内联单条 PTX 原子指令，禁止编译器插入任何 Warp 级预聚合，真实测定硬件原子单元面对地址碰撞时的硬件合并能力与排队串行化曲线（同时检验硬件本身是否对同 Warp 同地址 `red.add` 具备微架构级自动合并，而对 `atom.cas` 必须严格 32 次串行执行！）。
    2. **编译器高级原语 / 手工 Warp 聚合对照探针（Aggregated `atomicAdd`）**：量化软件/编译器预聚合在各种碰撞度下带来的实际加速收益与低碰撞度时的额外 `match` 指令开销。
- **碰撞度连续扫掠维度**：
  1. **Warp 内局部碰撞度扫掠**：固定单 Warp 32 线程，令每 $C \in \{1, 2, 4, 8, 16, 32\}$ 个线程碰撞到同一地址（分别在 Shared Memory 原子锁单元与 Global L2 原子单元上测试）。
  2. **跨 Block / 全卡全局热点碰撞扫掠（Inter-SM Hotspot Contention）**：
     - 固定全局共享桶数量 $B \in \{1, 2, 4, 8, 16, 64, 256, 1024, 4096\}$（当 $B=1$ 时即全卡数万线程同时争抢唯一全局计数器或全局自旋锁）；
     - 扫掠参与竞争的 SM 数量从 `1 SM` 到全卡满配 `N_SM`：
       - 记录全局有效完成吞吐（GOps/s）随竞争 SM 数上升的变化曲线（识别饱和持平还是锁颠簸退化）；
       - 记录单次 `atom` / `cas` 的平均延迟与 **P99 尾延迟分布**；
       - **H200 双 L2 分区饥饿与不公平性检测（Cross-Partition Fairness）**：统计每个 SM 在固定时间窗口内成功抢到热点原子操作的次数分布，检验目标地址所属**本地 L2 分区的 SM 是否因路径更短而以数倍速率压制跨 Xbar 远端 L2 分区的 SM**（这对实现全卡负载均衡任务队列 Work-Stealing 极为关键）。

#### 6.2.5 场景四：不同一致性级别与内存序的性能差别（Consistency Scope & Ordering Delta）
- **控制变量对照矩阵**：将上述场景一（单发延迟）、场景二（全卡无碰撞峰值吞吐）、场景三（全卡单地址热点碰撞）作为三个标准负载工况，在每个工况下完整跑通以下三维组合矩阵：
  $$\text{OpMode} \in \{\texttt{red}, \texttt{atom}\} \times \text{Order} \in \{\texttt{.relaxed}, \texttt{.acquire}, \texttt{.release}, \texttt{.acq\_rel}\} \times \text{Scope} \in \{\texttt{.cta}, \texttt{.cluster}, \texttt{.gpu}, \texttt{.sys}\}$$
- **核心量化提取指标**：
  1. **作用域升级惩罚比**：即便操作的物理地址完全位于本卡本地 HBM 上，将修饰符从 `.cta` -> `.cluster` -> `.gpu` -> `.sys` 逐级扩大时，吞吐下降比例与延迟增加周期（特别是升级到 `.sys` 时，L2 控制器是否需要额外发起 NVLink Fabric / PCIe 一致性广播或禁用特定快速路径）；
  2. **内存序升级惩罚比**：在同一作用域下，将 `.relaxed`（仅保证该地址自身修改原子性，常用于梯度累加、直方图统计）升级为 `.acq_rel`（常用于跨块信号量通知、MoE 队列尾指针更新、自旋锁加解锁）时，因排空前后普通读写流水线带来的吞吐折损系数；
  3. **`red` 相对 `atom` 的加速倍率矩阵**：明确给出在不需要旧返回值的场景下用 `red` 替代 `atom` 在不同碰撞度与不同作用域下的真实性能倍率。

---

## 7. 工具软件架构与标准化校准产物规范

### 7.1 工具模块化软件架构

```mermaid
flowchart TD
    CLI["CLI / 配置入口\n(选择测试域、快速校准 / 全量扫掠模式)"] --> Env["环境守护与锁频模块\n(NVML 频率锁定/采样、NUMA 绑定、拓扑发现)"]
    Env --> Scheduler["自适应参数扫掠引擎\n(粗粒度定位拐点 + 拐点附近自动加密采样)"]
    Scheduler --> Probes["参数化 CUDA + Inline PTX 微探针库\n(Compute / Memory / Movement / RDMA / Atomics)"]
    Probes --> Verifier["SASS 静态核验器\n(cuobjdump 检查指令保真度)"]
    Probes --> RawData["原始周期与墙钟采样序列\n(多轮重复中位数、P99、剔除离群噪声)"]
    RawData --> Fitter["曲线拟合与特征提取器\n(Roofline 折损拟合、容量阶跃检测、分段 LUT 生成)"]
    Fitter --> Profile["标准化硬件校准档案\n(h200_sm90a_calibrated_profile.json)"]
```

1. **自适应扫掠策略（Adaptive Sweep）**：全量笛卡尔积暴力网格搜索耗时过长。调度器先以 2 倍对数步长快速扫描，一旦检测到斜率突变（如穿过某级 Cache 容量边界、进入 Roofline 拐点区、或出现原子碰撞排队拐点），自动在该区间内切换为细粒度线性加密采样，兼顾校准耗时与曲线拐点精度。
2. **多轮统计与抗噪机制**：每个采样点默认执行 3 轮预热 + 15~30 轮正式计时，同时输出中位数（Median）、均值（Mean）、标准差（Std）与 P99 分位数；若变异系数（CV）超过 3% 则自动标记并重测，防止后台系统抖动污染校准表。

### 7.2 校准产物结构化示例（Hardware Profile Schema）
工具运行完毕后生成自包含的 JSON 文件，不存散乱日志，直接提供后续建模器可插值调用的结构化数据：

```json
{
  "device_meta": {
    "name": "NVIDIA H200",
    "compute_capability": "9.0a",
    "sm_count": null,
    "calibrated_sm_clock_mhz": null,
    "calibrated_mem_clock_mhz": null
  },
  "compute_subsystem": {
    "single_instruction_isa": {
      "fma.rn.f32": { "true_latency_cycles": null, "peak_ops_per_cycle_per_sm": null, "min_ilp_tlp_to_saturate": null },
      "mufu.ex2.f32": { "true_latency_cycles": null, "peak_ops_per_cycle_per_sm": null },
      "wgmma.m64n256k32.f32.e4m3.e4m3": { "group_latency_cycles": null, "peak_ops_per_cycle_per_sm": null }
    },
    "pipeline_concurrency_matrix": {
      "fp32_fma__int32_add": { "same_warp_eta_1to1": null, "cross_warp_eta_1to1": null },
      "wgmma_bf16__mufu_ex2": { "cross_warpgroup_eta": null }
    },
    "empirical_roofline_lut": []
  },
  "memory_subsystem": {
    "detected_hierarchy": {
      "l1_max_bytes_per_sm": null,
      "l2_local_partition_bytes": null,
      "l2_total_bytes": null,
      "l2_local_hit_cycles": null,
      "l2_remote_partition_hit_cycles": null,
      "hbm_zero_load_cycles": null,
      "hbm_min_inflight_bytes_for_95pct_bw": null,
      "tlb_levels": []
    },
    "access_pattern_bw_lut": {},
    "hazards_cycles": {
      "reg_raw": {}, "reg_waw": {}, "reg_war": {},
      "mem_raw_forwarding": {}, "mem_war": {}, "mem_waw": {}
    },
    "special_patterns": {
      "im2col_efficiency_lut": [],
      "upsample_downsample_lut": []
    }
  },
  "movement_subsystem": {
    "cp_async_lut": [],
    "tma_bulk_and_multicast_lut": [],
    "dma_copy_engines": {},
    "compute_movement_overlap_degradation_lut": []
  },
  "interconnect_and_rdma": {
    "cluster_dsmem_lut": [],
    "nvlink_p2p_and_multimem_lut": [],
    "ptx_rdma_doorbell_and_pingpong": {},
    "proxy_and_sys_fence_overhead_cycles": {}
  },
  "consistency_and_atomics": {
    "fence_latency_cycles": {},
    "single_unit_atomics": {},
    "concurrent_uncontended_atomics": {},
    "collision_sweep_raw_ptx_vs_compiler": {},
    "scope_and_ordering_delta_matrix": {}
  }
}
```
*(注：上表中的 `null` 与空数组代表待工具在 H200 实机跑测后自动填入的实测校准值，不预先手工填写任何纸面数值。)*

### 7.3 向上衔接训推系统性能建模的接口预留（下一阶段锚点）
在完成上述五大硬件域校准后，下一阶段构建模型训练与推理性能预测器时，将直接按如下方式消费该校准文件，无需重新探测底层硬件：
1. **矩阵类算子（GEMM / Grouped GEMM / Conv）**：读取 `wgmma` 各形状有效吞吐表、`TMA + Multicast` 搬运带宽表、`im2col` 效率表及 `wgmma × ALU/CVT` 并发折损系数，根据具体 $M, N, K$ 与驻留波次（Wave Quantization）计算真实耗时。
2. **融合访存与非线性算子（FlashAttention / RMSNorm / RoPE / SwiGLU / Quantization）**：读取 `SFU` 吞吐、`CVT` 转换吞吐、`wgmma × SFU` 并发效率系数以及经验 Roofline 过渡区折损曲线。
3. **动态路由与稀疏同步算子（MoE Gate / Dispatch / Combine / Paged KV Cache）**：读取随机/分页访存有效带宽表、原子操作碰撞曲线、`.sys` 作用域开销以及 PTX 级单边 RDMA / `multimem` 小包延迟-带宽曲线。
4. **并行通信掩盖评估（TP / PP / EP / ZeRO Overlap）**：直接查表读取“计算与 CE / 专用通信 SM 并发干扰退化表”，准确算出通信掩盖期间主计算算子被拖慢的真实百分比。

---

### 7.4 短循环微探针的数据契约

设备档的 `supplement.transient_probes` 记录架构、设备 UUID、工具链、时钟校准、原始文件的 SHA256 和两张表。同一规范可以用于不同后端，各后端提供本机原生探针、计数器语义和编译产物。

| 表 | 每项的匹配条件 | 观测口径 |
|---|---|---|
| `native_activity` | CTA 线程数、网格 CTA 数 | 空核、每 wave 单写、复制、shuffle 树的设备活动时长。只有一 CTA、一 wave 的单写探针在整核只写一次。 |
| `panel_handoff` | CTA 线程数、网格、每 CTA 面板字节数、面板数、可在途面板数、搬运方式、同步语义、消费者和缓存准备 | 无打点的完整核体、匹配对照的逐次差，以及另一次打点采集的同 wave 时钟间隔。 |

两表均保存每个路径的观测次数、最小值、上下四分位数、中位数和最大值。时间以微秒记录，`first_ready_ticks` 保留设备时钟 tick。对全部条件匹配的行，`transient_activity_us(table, conditions, path)` 返回完整活动时间。已经计过同场对照的成本时，传入 `relative_to` 只取成对增量。未测条件或缺少成对对照的查询返回 `None`。

公开求解器中的每 wave 一行 FP32 归约用自身网格查询空载表。相同线程数的两个实测网格之间作线性插值，覆盖范围外使用带来源标记的本设备典型空载值。阶段报告的 `empty_activity_observation` 给出选用的观测点。面板表表示一个实际在途的顺序搬运、同步和指定操作数消费，其他流水深度和矩阵消费方式另行匹配。

C550 后端的 `pre_read` 预先读取同一段数据，`evicted` 在相同设备流先读四倍 L2 容量的独立工作集。两张 C550 上，逐出准备均延长首面板 ready 时间，但 FB 读事务相同。`evicted_minus_pre_read_first_ready_us` 保存这一有符号实测差，`cold_first_ready_increment_us` 在缺乏独立流量佐证时留空。归档包含原始时间线、每波时钟、计数器和编译件。[C550 实测轮](http://127.0.0.1:8091/operator-timeline?round=transient-98627)

## 8. H200 落地实施优先级路线（Implementation Phases）

为保证工具稳步推进、每一步可独立验证，建议按以下四个里程碑编写和校准探针代码：

- **Milestone 1（基础框架 + 计算与单指令基准）**：搭建高精度计时、防 DCE 宏与 `verify_sass.py` 校验器；实现全计算单元单指令延迟/吞吐、SFU 专项、浮点与整数管线并发矩阵、经验 Roofline 扫掠。
- **Milestone 2（存储体系探测 + 访存模式与依赖冒险）**：实现多级缓存/双 L2 分区/TLB 自动探测、连续/间隔/随机 × 纯读/纯写/读写混合矩阵、寄存器与内存级 RAW/WAR/WAW 探针，以及 `im2col` 与上下采样特殊模式探针。
- **Milestone 3（数据搬运引擎专项）**：实现 `cp.async`、Hopper TMA（含多维 Swizzle、硬件归约写回、Cluster Multicast）、`ldmatrix`/`shfl`、DMA Copy Engine 拓扑及计算-搬运并发干扰探针。
- **Milestone 4（一致性、原子操作与 PTX 级互联/RDMA）**：实现全作用域/全内存序栅栏基准、原子操作四大场景（单发、无碰撞并发、裸 PTX vs 编译器碰撞扫掠、一致性级别对比），以及 DSMEM、NVLink/`multimem` 与 PTX 级 RDMA 探针，汇总导出完整 `h200_sm90a_calibrated_profile.json`。
