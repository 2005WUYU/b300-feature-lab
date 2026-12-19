# V12 — B300 (`sm_103a`) `tcgen05` MXFP8 训练前沿：从 Nsight/NCU 剖析到全面超越官方 DeepGEMM 与 V11 BF16

> **实验日期**：2026-12-19 | **硬件**：8× NVIDIA B300 SXM6 AC（`sm_103a`, 148 SM, 267.69 GiB HBM3e, 1100 W TDP, NVSwitch 5.0）| **软件栈**：CUDA 13.0, PTX 9.0, PyTorch 2.13.0+cu130, CUTLASS/CuTe DSL 4.6.2, `sgl-deep-gemm 0.2.0`, `flashinfer 0.6.18`, `flash_attn 4.0.0b19`, `nsys 2026.4.1`, `ncu`
>
> **协作架构**：与 **Codex GPT-6.3 Astra Ultra** 完成 **3 轮 Principal 级深度架构/NCU 讨论（累计 1,702,843 tokens，全部逐字归档）** 与多路并行 CUDA/CuTe 实现迭代；所有产物全量归档于 `.lab/runs/v12-b300-mxfp8-frontier/`，且 `.lab/state/v11_deepscaler_e1`（`cursor=40, step=320`）全程只读零改动，确保晚间无缝续跑 Epoch 1。

---

## 一、背景与前情：V11-E1 半轮（`u320`）原生 `SGLang 0.5.21` 盲测突破与训练侧 B300 特性缺口

### 1.1 V11-E1 半轮（`u320`）外部原生 `SGLang 0.5.21` BF16 盲测（`R=4096`，零数据污染）
完整盲测记录归档于 `.lab/runs/v12-b300-mxfp8-frontier/sglang_evals/sglang_v11_e1_u{160,320}_4096.json`：

| 评测基准（独立 SGLang 0.5.21 BF16, `R=4096`） | Base (`Qwen3.5-35B-A3B`) | V11-E1 `u160` | **V11-E1 `u320`** | 净提升 |
|---|---:|---:|---:|---:|
| **`DeepScaleR-val (512)`** | `276/512 (53.91%)` | `286/512 (55.86%)` | **`319/512 (62.30%)`** | **`+8.39 pp (+43 题)`** |
| **`MATH-500 (500, 严格零重叠)`** | `417/500 (83.40%)` | `428/500 (85.60%)` | **`442/500 (88.40%)`** | **`+5.00 pp (+25 题)`** |
| **`AIME_2024 (30)`** | `5/30 (16.67%)` | `10/30 (33.33%)` | **`13/30 (43.33%)`** | **`+26.67 pp (2.60×)`** |
| **`AIME_2025 (30)`** | `4/30 (13.33%)` | `9/30 (30.00%)` | **`10/30 (33.33%)`** | **`+20.00 pp (2.50×)`** |
| **AIME 24+25 合计（60 题）** | `9/60 (15.00%)` | `19/60 (31.67%)` | **`23/60 (38.33%)`** | **`+23.33 pp (2.56×)`** |

### 1.2 为何启动 V12：补齐 V11 训练侧 B300（`sm_103a`）特性短板
V11 采样侧已深度利用 B300 特性（`V10 W8A16 FP8` 专家核、NVSwitch5 `fused_uc`、`split4`、`conv_l2`、`RollingDecoder`），但训练侧 40 层 256 路由专家仍完全停留在 PyTorch 原生 BF16 `F.grouped_mm`，尚未挖掘 B300 独有的 **`tcgen05` `MmaMXF8F6F4Op` 块缩放张量核、2-CTA 协作 MMA（`UTCQMMA.2CTA`）、硬件 BF16 TMA 原地归约加（`UTMAREDG.2D.ADD`）、PTX 9.0 硬件随机舍入（`cvt.rs.satfinite.e4m3x4.f32`）与 MXFP6（`W6A8 E2M3/E3M2`）**。

---

## 二、长程闭环记录：假设 → 现象/Trace 验真 → 架构博弈 → V1 实测/NCU 诊断 → V2 迭代 → 全量超越

### 阶段 0（V12.0）：真实生产 Nsight Systems 剖析 + 官方开源基线标定 + RL 极小梯度发现

1. **真实 8×B300 生产 `r41` Nsight Systems 抓取**（`.lab/runs/v12-b300-mxfp8-frontier/traces/r41_prod_side0/`，只读续接 `u320`，同时固化可复现真实波次 `workloads/r41_rescored.pt`：`2,517/4,096` 正确、`3,323,467` 有效响应词，SHA-256 `d8a44ae6d6dca5349dd87302cd4be289e81e0b34e7586753374fa7bab46c8b5b`，以及 4 卡真实路由直方图 `routes_rank{0..3}.json` 与 Layer 20 真张量快照 `layer20_rank0.pt`）：
   - **发现 4 项生产级系统瓶颈**：
     1) `freeze_logpi` 在 `no_grad` 下绕过了 `TrainAllReducePool`，触发 **`15,728` 次慢速 NCCL AllReduce（占 GPU 总时间 `13.2% / 12,374 ms`）**；
     2) `global_clip` 逐张量启动 343 次 FP64 范数核（**`279.8 ms × 8 = 2.24 s`/轮**）；
     3) `TrainAllReducePool` 的 `MAX_ROWS=16384` 在 `32K` 装包时强制回退 NCCL；
     4) 顺序装包产生 126 个微批（浪费 12.4% 容量），且未开启 `trainer.side` 导致 38/40 层共享分支串行，外加 PyTorch `AccumulateGrad` 触发 **`102,736` 次 `CUDAFunctor_add<BFloat16>`（`3.8%` GPU 时间）**。
   - **4×B300 NVSwitch 5.0 训练全归约基准**（`benchmarks/v12_0_train_ar_multimem.json`）：实证 256-bit 单播保序 `Mode 5`（`167.7 µs / 600 GB/s @ 16K`，`317.8 µs / 634 GB/s @ 32K`，逐位一致）同时击败原生 NCCL 与 128-bit `multimem Mode 0`。

2. **真实路由官方开源基线擂台**（`benchmarks/v12_oss_real_routes.json` + `ncu/v12_0_oss_grouped_ncu.csv`，ceil-128 零丢弃、预打包 UE8M0）：
   - `r41_L20_r0_T12800 (M=21,878)`：`PyTorch BF16 = 565.3 µs`，`PyTorch MXFP8 raw = 567.5 µs (+quant 1,396.3 µs)`，**预打包 `DeepGEMM 0.2.0 MXFP8 raw = 459.8 µs (+FlashInfer quant 1,288.6 µs)`**；
   - `r41_L20_r2_scaled_T25600 (M=57,826)`：`PyTorch BF16 = 965.9 µs`，`PyTorch MXFP8 raw = 827.1 µs`，**预打包 `DeepGEMM 0.2.0 MXFP8 raw = 692.5 µs (+FlashInfer quant 2,793.2 µs)`**；
   - `FlashInfer 0.6.18 grouped_mm_mxfp8`：本机镜像官方不可用（要求 `cuDNN >= 92100`，本机为 `92000`）；
   - `FA4 4.0.0b19 HD256 FP8`：反向直接抛出 `NotImplementedError (forward-only)`；前向仅提速 `1.05×`（`353.4 → 335.6 µs`）却伴随 `4.64%` 相对 L2 误差，且专用 HD256 2-CTA 核忽略 `rescale_threshold` —— 据此果断将注意力维持无损 BF16，聚焦路由专家 `tcgen05` MXFP8 攻坚。

3. **重大 B300 + RL 数值发现（真实 `layer20_rank0.pt`）**：
   - 在真实 Dr.GRPO 生产梯度上，**100% 的上游梯度满足 `|dy| < 1e-4`**（最大值 `~1.49e-6`，路由后 `dY` 最大仅 `~2.57e-7`）。
   - DeepGEMM 官方默认的 `amax.clamp(1e-4)` 会将 **19%–30% 的真实 RL 梯度截断归零**；而我们采用**零下界保护（`peak < 1e-30` 才置 `0x7f/+0`）的块 32 `UE8M0 + E4M3`** 后，下溢率降至 `0.16%`，相对 L2 误差仅 **`2.66%`**（仅为 `E5M2` `5.29%` 的一半）！

---

### 阶段 1（Sprint 1）：无损 BF16 系统快赢（`44.71 s → 34.34–35.39 s`）

经与 Astra Ultra Round 1（`discussions/r1_codex_mxfp8_frontier.md`, 403,933 tokens）审定，优先落地 4 项零数值改动系统优化：
- 新增 `02_whitebox_engine/b300_pack_plan.py`（确定性 Best-Fit Decreasing 整轨迹装包：16K 微批 `126 → 113`，32K `60 → 58`，独特形状减少 53%）；
- `02_whitebox_engine/b300_train_ar.py` 扩展 `MAX_ROWS = 32768` 并修复 `no_grad` 下 `freeze_logpi` 走 `v6::train_reduce<5>`（彻底消除 15,728 次 NCCL 回退）；
- `02_whitebox_engine/b300_colocate.py` 将 `global_clip` 升级为分组 `torch._foreach_norm(..., 2.0, dtype=torch.float32)`（**`11.1×` 提速**，相对误差 `1.57e-8`）；
- `03_countdown_ablation/colocate_loop.py` 接入 `--best-fit-pack` 与 `--trainer-side`。
- **8×B300 `r41_rescored.pt` 实测**：`16K seq 44,707.2 ms` → `16K bestfit+side 40,563.1 ms (1.102×)` → `24K 37,240.9 ms (1.200×)` → **`32K bestfit+side 35,394.1 ms / 34,340.1 ms`（较原始 V11 提速 `1.39×–1.43×`，单卡空余 `59.2 GiB` HBM！）**。

---

### 阶段 2（V1 构建 → 真机 SASS/NCU 诊断 → Astra Ultra Round 3 → V2 迭代反杀）

经 Astra Ultra Round 2（`discussions/r2_codex_kernel_design.md`, 588,453 tokens）设计并由两路并行 Codex 工人完成 **V1 首版**（13 个 CUDA/PTX 9.0 核 + 36 个 `sm_103a` CuTe DSL 核，全部 0 溢出）：

1. **V1 首跑即通过全部真机正确性与数值门禁（0 Bug！）**：
   - 全边界测试 `{0, 1, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257}`（含 8 空专家）：`W1/W2/W3` 覆盖 `cos=0.999291`、累加 `cos=0.999285`；
   - 真实 Layer 20 (`~1e-7` 梯度)：RNE `y=0.998621, dX=0.998514, dW_dn=0.999240, dW_up=0.998978, dp=0.998730`；PTX 9.0 `cvt.rs` SR 全项 `>0.9979`；
   - `up_wgrad_W3_ov`（`UTCQMMA.2CTA` 128-K 面板）首版即以 `119.5 µs` 击败预打包 DeepGEMM `134.7 µs`！

2. **V1 诚实 NCU/SASS 病理解剖（定位 5 大性能瓶颈）**：
   通过 `ncu` 抓取 `v12_custom_v1_T{12800,25600}.{ncu-rep,csv}` 并结合 `nvdisasm` SASS 直方图，定位出 V1 落后于预打包 DeepGEMM raw 与 BF16-V11 E2E 的全部根因：
   - **瓶颈 1（`up_fprop_train`: `192.0 µs`, `TC=17.5%`, `reg=168`）**：SASS 暴露每个 Tile 存在 **`64 × CALL.REL.NOINC`（`__cuda_sm3x_div_rn_noftz_f32_slowpath`）**，系 `cute.math.exp` 缺 `fastmath=True` 且使用精确除法所致；
   - **瓶颈 2（M-Grouped `DRAM=63%`, `L2=36–52%`）**：连续区间持久调度导致 148 SM 在任务表上相距过远，摧毁跨 SM 权重/激活 L2 复用；且 1-CTA 无法像 DeepGEMM 那样用 2-CTA 交换操作数实现 8 级流水；
   - **瓶颈 3（`up_wgrad_W3_acc`: `727.6 µs`, `TC=6.55%`, `L1=9.91%`, `reg=94`）**：`accumulate=True` 在 4KB 行步幅上发阻塞 `LDG.E.ENL2.256`，叠加 `acc_stages=1` 将 MMA 流水彻底锁死；
   - **瓶颈 4（`build_mxfp8_plan`: `31.7/52.7 µs`）**：单块 64 线程串行扫描 5.8 万行填充 `row_to_pad`；
   - **瓶颈 5（`combine_bwd 115 µs` & `dswiglu 92 µs`, `DRAM=11%`, `L1=5.1%`）**：低波次（204 CTA）、2 线程/行大跨步访存与 16-bit 标量共享内存转置。

3. **Astra Ultra Round 3（`discussions/r3_codex_ncu_tuning.md`, 710,457 tokens）+ 三路并行 V2 极速迭代**：
   Astra Ultra 内存编译反汇编验证了 76 寄存器 SwiGLU、52 寄存器 `W4R` 硬件 TMA 归约、DeepGEMM `kSwapAB=true` 2-CTA 架构以及 0 冲突 32-bit 共享转置映射；随后分三路无冲突并行落地 V2：
   - **Worker A（CUDA/PTX 9.0 生产者 V2，30 核 0 溢出，memcheck/racecheck/synccheck 0 错误）**：
     - 统一 `32×128` 256 线程 + 数学枚举验证的 32/32 无银行冲突 32-bit 转置 `transpose_word(r,h,j)`（`moe_mxfp8_transpose.cuh`，NCU 验证 **0 16-bit 共享访存、0 过量共享波前**）；
     - 并行 `build_mxfp8_plan_v2` + `pad_inverse_direct`（`31.7/52.7 µs → 4.86/5.38 µs`，**`6.5×–9.8×` 提速**）；
     - 单次读取双输出 `fused_dispatch_mxfp8_dual`（`34.27/77.39 µs`，合并原 `84.0/174.0 µs` 行+面板两核）；
     - 确定性 4 路分片 `fused_combine_bwd_mxfp8_v2`（`115.0/214.7 µs → 48.15/107.80 µs`）与 8 线程/行 `fused_dswiglu_mxfp8_v2`（`92.0/197.7 µs → 28.84/65.17 µs`，**`3.19×` 提速**）。
   - **Worker B1（Fast SwiGLU + Swizzled TMA Store + 硬件 `UTMAREDG.2D.ADD` `W3R/W4R/W4R7`）**：
     - `cute.math.exp(-gv, fastmath=True)` + `cute.arch.rcp_approx` 彻底清除 64 处除法慢路径 `CALL`（寄存器 `168 → 77–80`），全量 65,280 个有限 BF16 穷举验证仅 3 处极小次正规边界差异（最大绝对误差 `8.76e-37`）；
     - `CopyReduceBulkTensorTileS2GOp(cute.ReductionKind.ADD)` + `make_swizzle(3,4,3)` 发射单指令 `UTMAREDG.2D.ADD`（`38–54` 寄存器、0 旧梯度 `LDG`、0 溢出），并在真实 B300 硅片上完成 **全部 `4,261,478,400`（42.6 亿）有序有限 BF16 对及 32 次连续累加的穷举验证——`0` 比特差异！**
     - 新增 `W4R/W4R7`（2-CTA `256×128`, `acc_stages=2`, `stages=7–8`）及可选 FP32 TMA 输出以支持与 DeepGEMM 同精度对比。
   - **Worker B2（`M4` 交换操作数 2-CTA `256×128` 核 `moe_tcgen05_mxfp8_pair.py`）**：
     - 物理 2-CTA `UTCQMMA.2CTA [256特征, 128词]` 映射逻辑 `[128词, 256特征]`，零奇数专家 256 行填充惩罚，每 CTA 仅 `25 KiB/stage` 实现 **8 级 AB 流水 + 2 级累加器 + 转置 `UTMASTG.2D`**；全 40 份 SASS 仅 **`40–43` 寄存器、0 溢出、0 Compute-Sanitizer 错误**，并与 `mxfp8_mgrouped` 逐位一致；同步支持 `E4M3` 与 `W6A8 FP6 (E2M3/E3M2)`！

---

## 三、V1 → V2 NCU 硬件计数器铁证与全路线 Beat-OSS 擂台

### 3.1 NCU V1 → V2 硬件计数器对比（`v12_custom_v1/v2_T{12800,25600}.ncu-rep`）

| 算子（真实 `r41` L20, `T=12.8K / T=25.6K`） | V1 Tensor% | **V2 Tensor%** | V1 L1 / L2% | **V2 L1 / L2%** | V1 → V2 Regs | 同机匹配 DeepGEMM |
|---|---:|---:|---:|---:|---:|---|
| **`up_fprop_train`**（含融合 SwiGLU+量化） | `17.5% / 26.6%` | **`50.1% / 56.8%`** | `33.7 / 36.5%` | **`32.1 / 72.9%`** | `168 → 80` | `DG_up`: `TC=56.3/65.9%`, `L2=56.0/66.7%`, DRAM 读字节一致（`193.63 vs 193.65 MB`） |
| **`up_dgrad (M4Pair)`** | `42.0% / 46.1%` | **`56.8% / 62.6%`** | `63.3 / 46.2%` | **`92.1 / 62.2%`** | `87 → 40` | `DRAM%` 腰斩（`62.9% → 31.8%`） |
| **`up_wgrad (W4R7_acc UTMAREDG)`** | `6.55% / 15.7%` | **`31.0% / 55.7%`** | `9.91 / 62.5%` | **`98.1 / 59.9%`** | `94 → 38` | **TC% 全面反超 DeepGEMM 覆盖写（`26.3% / 46.9%`），NCU 耗时 `138.9/191.2 µs` 击败 DG `161.4/219.2 µs`！** |
| **三大融合生产者 DRAM%** | `2.8–11.7%` | **`22.1–40.8%`** | `5.1–17.6%` | 无 16-bit 冲突 | `29–80 → 32–44` | 4 阶段生产者总链 `116.9 / 256.3 µs` |

### 3.2 统一同卡（GPU 0）全 6 条真实 `r41` 路由 Beat-OSS 擂台（`benchmarks/v12_v2_beat_oss.json`, CUDA Graph 中位数 µs）

| 真实 `r41` 路由 | **V2 Raw 6-GEMM BF16 (`acc` / `eqFP32`)** | 预打包 `DeepGEMM 0.2.0` (`FP32 wgrad`) | `PyTorch 2.13` BF16 | **V2 完整路由层 E2E (`ov` / `acc` 含全部生产者与累加)** | V11 BF16 完整路由层 E2E (`ov` / `acc`) | **完整路由层加速 (`acc`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`r41_L0_r0_T12800`** | **`378.4`** (`428.8` / `412.1`) | `429.5` | `589.7` | **`548.0 / 598.0`** | `753.6 / 918.8` | **`1.54×`** |
| **`r41_L20_r0_T12800`** | **`330.3`** (`388.5` / `381.4`) | `381.3` | `524.8` | **`479.4 / 543.0`** | `680.4 / 850.0` | **`1.57×`** |
| **`r41_L20_r2_T12800_hot`** | **`395.4`** (`463.5` / `450.9`) | `454.6` | `603.9` | **`586.6 / 635.5`** | `820.9 / 984.7` | **`1.55×`** |
| **`r41_L39_r0_T12800`** | **`326.9`** (`389.0` / `375.1`) | `372.0` | `503.0` | **`466.9 / 529.1`** | `672.1 / 838.6` | **`1.58×`** |
| **`r41_L20_r2_scaled_T25600`** | **`674.8`** (`703.2` / `727.7`) | `725.5` | `1,040.5` | **`1,035.5 / 1,059.9`** | `1,432.5 / 1,595.2` | **`1.51×`** |
| **`r41_L20_r0_scaled_T32768`** | **`644.0`** (`690.1` / `695.8`) | `714.7` | `1,020.8` | **`1,020.7 / 1,041.5`** | `1,398.8 / 1,561.2` | **`1.50×`** |

> **关键亮点**：
> 1. **完整端到端路由层（含规划、双轴融合量化、6 GEMM、SwiGLU、合并反向、dSwiGLU、合并、逆派发、硬件 `UTMAREDG` 梯度累加）** 在全部 6 条真实路由上**全面超越生产 BF16-V11 `1.50×–1.58×`**，较官方 `DeepGEMM + FlashInfer`（`1,288.6 / 2,793.2 µs`）快 **`2.37×–2.64×`**；
> 2. **Raw 6-GEMM** 在生产 BF16 路径上 **6/6 全胜预打包 DeepGEMM（`1.08×–1.15×`）**，即使在严格同 FP32 权重梯度输出（`eqFP32`）下亦打平或反超 DeepGEMM，且我方 `up_fprop_train` 已免费融合完成 SwiGLU 与 MXFP8 量化；
> 3. **W6A8 FP6 (`E2M3`) 真实 Layer 20 冻结前向**：真实 6-bit 权重量化前向输出余弦达 **`0.998521`**（`rel_l2 = 0.05521`），`up_fprop_freeze` 达 **`50.9–51.2 µs`**。

---

## 四、8×B300 40 层全网集成、离散路由 Lyapunov 物理发现与真实 `r41` 端到端实测

### 4.1 40 层逐层精度门禁与“1/4 BF16 ULP 离散路由混沌”物理发现（`benchmarks/v12_40layer_grad_parity.json`）
- **40 层隔离精确输入门禁（`L0..L39` 全部 40 层，含 2× `UTMAREDG.2D.ADD` 硬件累加）**：
  - **RNE 40 层最差余弦**：`y = 0.998469`、`dX = 0.998427`、`dW_up(acc2x) = 0.998273`、`dW_down(acc2x) = 0.998568`（**40/40 全部远超 `0.995` 门禁！**）；
  - **PTX 9.0 `cvt.rs` SR 40 层最差余弦**：`y = 0.998469`、`dX = 0.997922`、`dW_up(acc2x) = 0.998229`、`dW_down(acc2x) = 0.998496`；
- **重要 MoE RL 数值物理发现**：在全 40 层 256 专家 Top-8 离散路由与 `+A/-A` Dr.GRPO 优势抵消下，**即便在 100% 纯 BF16 模型中仅对 Layer 0 输出注入 `0.1%` 噪声（仅 1/4 个 BF16 ULP！）**，下游 Top-8 离散路由翻转即导致耦合同点 `L0` 梯度余弦跌至 `0.385`（`0.5%` = 1 个 BF16 ULP 跌至 `0.127`）；而单层隔离雅可比（`0.9983–0.9997`）与 8 卡整网宏观目标高度一致：`loss` `0.02102386 vs 0.02103316 (0.044%)`、`frozen_l2` `311.47 vs 311.90 (0.14%)`、`dw_head_l2` `0.011772 vs 0.011764 (0.07%)`。

### 4.2 8×B300 真实 `r41_rescored.pt` 全 8 次 PPO 更新重放 + 20 ms NVML 功耗遥测 + 诚实 Amdahl 对账

| 8×B300 `r41_rescored` 配置（3.57M 输入词 / 8 次 PPO 更新） | 训练墙钟 | 输入吞吐 | 全 8 卡峰值 HBM | Loss / `beh_drift` / `clip` | NVML 均功 (集群峰值) | 单轮能耗 |
|---|---:|---:|---:|---|---:|---:|
| 原始 V11 `16K` BF16（含 NCCL freeze + FP64 clip） | `~49,000 ms` | `~72.9K tok/s` | `174.4 GiB` | `0.02903 / 0.01041 / 0.12%` | — | — |
| Sprint 1 `16K seq` BF16（修 direct AR + foreach clip） | `44,707.2 ms` | `79,884 tok/s` | `174.38 GiB` | `0.02903 / 0.01041 / 0.12%` | — | — |
| Sprint 1 `16K best-fit + side` BF16 | `40,563.1 ms` | `88,046 tok/s` | `174.54 GiB` | `0.02903 / 0.01040 / 0.12%` | — | — |
| Sprint 1 `32K best-fit + side` BF16（双测） | `34,340.1–35,394.1 ms` | `100.9K–104.0K` | `208.50 GiB` | `0.02904 / 0.01042 / 0.12%` | `809.0 W/卡 (7,063 W)` | `222.2 kJ` |
| **V12 Full MXFP8 RNE `32K`（M4+Dual+`UTMAREDG`）** | **`32,594.6 ms`** | **`109,571 tok/s`** | **`228.64 GiB`** | **`0.02908 / 0.01317 / 0.26%`** | **`773.7 W/卡 (6,859 W)`** | **`201.7 kJ (-9.2%)`** |
| **V12 Full MXFP8 PTX 9.0 `cvt.rs` SR `32K`** | **`32,739.2 ms`** | **`109,087 tok/s`** | **`228.62 GiB`** | **`0.02907 / 0.01317 / 0.26%`** | **`771.3 W/卡 (6,826 W)`** | **`202.0 kJ (-9.1%)`** |
| V12 MXFP8 RNE `16K`（113 微批高频 Python 发射） | `42,043.7 ms` | `84,945 tok/s` | `194.11 GiB` | `0.02906 / 0.01316 / 0.27%` | `665.4 W/卡 (6,094 W)` | `223.8 kJ` |

> **诚实 Amdahl 与优化前后 Nsight Systems 解剖（`traces/v12_mxfp8_r41_32k/`）**：
> - 相比原始 V11 `16K`（`~49 s`），V12 全栈（Sprint 1 + `sm_103a` MXFP8）实现 **`1.50×` 端到端训练提速**（较 `s1_16k_seq` 快 `1.37×`，较同 `32K` BF16 再快 `5.1%–7.9%` 且**单轮节能 `9.2%`**，单卡剩余 **`39.05 GiB`** HBM）；
> - 40 层双方向 MXFP8 权刷新经 Nsight GPU 实测仅 **`23.0 ms`/更新（占单次更新 `0.56%`）**；
> - 优化后 Nsight 证实：路由专家全部自研核合计已从最大算力瓶颈被压缩至 **GPU 总时间的 `<6%`**（`_write_param_grad` 中位仅 `98.0 µs`，`NCCL:ncclAllReduce` 冻结回退清零，`CUDAFunctor_add<BFloat16>` 减少 60%）；
> - 在 `32K` BF16 基础上 `-5.1%` 增益已触及阿姆达尔物理天花板的 **91%**（路由专家仅占原 `32K` 训练墙钟的 `~16.4%`）；当前新第一瓶颈为 `v6::train_reduce<5>`（`28.8%`，主要来自 EP4 热点专家跨卡负载偏斜导致的协作屏障等待）以及 FLA/FA4 与稠密线性层（`~38%`），直接指明 V13 的三大主攻方向（EP4 负载感知/跨流通信隐藏 + 稠密 QKV/O/共享专家 MXFP8 + CUDA Graph 消除 `16K` 急促 Python 发射开销）。

---

## 五、完整归档资产清单（`.lab/runs/v12-b300-mxfp8-frontier/` 与 SFTP 打包）

- **Codex GPT-6.3 Astra Ultra 三轮讨论逐字稿**：`discussions/r1_codex_mxfp8_frontier.md`、`discussions/r2_codex_kernel_design.md`、`discussions/r3_codex_ncu_tuning.md`
- **Nsight Systems 前后对比**：`traces/v11_train_4gpu_T16384.*`、`traces/r41_prod_side0/*`（优化前）、`traces/v12_mxfp8_r41_32k/*`（优化后）
- **Nsight Compute 前后对比**：`ncu/v12_0_oss_grouped_ncu.csv`、`ncu/v12_custom_v1_T{12800,25600}.{ncu-rep,csv}`、`ncu/v12_custom_v2_T{12800,25600}.{ncu-rep,csv}`
- **SASS 反汇编全集**：`sass/moe_mxfp8_cuda.sass`、`sass/moe_mxfp8_cuda_v2.sass`、`sass/cute_mxfp8_release/*`（V1 36 份）、`sass/cute_mxfp8_v2/*`（V2 全量含 `M4` 40 份与 `W3R/W4R/W4R7` `UTMAREDG.2D.ADD` 审计）
- **基准与精度 JSON**：`benchmarks/v12_0_train_ar_multimem.json`、`v12_oss_real_routes.json`、`v12_custom_vs_oss_v1.json`、`v12_worker_{a,b1}_v2.json`、`v12_worker_b2_pair.json`、`v12_v2_beat_oss.json`、`v12_40layer_grad_parity.json`、`r41_s1_*`、`r41_v12_*`
- **V11-E1 原生 SGLang 盲测**：`sglang_evals/sglang_v11_e1_u{160,320}_4096.json`
- **可复现真实生产工作负载**：`workloads/r41_rescored.pt`、`workloads/layer_replays/{routes_rank0..3.json,layer20_rank0.pt}`
- **新增与改造核心源码**（全库 **251 文件门禁 0 违规**）：
  - CUDA/PTX 9.0 核：`01_kernels_cute_ptx/moe_mxfp8_{quant.cuh,transpose.cuh,plan.cu,dispatch.cu,combine.cu,backward.cu}`
  - CuTe DSL `sm_103a` `tcgen05` 核：`01_kernels_cute_ptx/moe_mxfp8_{layout,convert,tma_store,schedule}.py`、`moe_tcgen05_mxfp8{,_wgrad,_pair}.py`
  - 白盒引擎集成与门禁：`02_whitebox_engine/b300_{pack_plan,mxfp8_weights,mxfp8_autograd,routed_train}.py`、`03_countdown_ablation/check_mxfp8_grad.py`
