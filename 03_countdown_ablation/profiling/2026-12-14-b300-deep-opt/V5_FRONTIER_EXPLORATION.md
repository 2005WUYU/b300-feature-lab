# V5：超越文档十项清单的 Blackwell / B300（`sm_103a`）全栈前沿特性深挖与 NCU/SASS 迭代闭环

> **核心目标**：在 V1–V4（`47245e8` → `6f32203` → `760ede7` → `4fc4ce1`）及独立白盒审计修复版 V4.1（`d83f43d`）的基础上，突破原始 10 项特性清单，围绕 **Blackwell 硬件微架构、PTX 9.0 语言特性、CUTLASS 4.6.2 / CuTe Python DSL（`cutlass.cute`）、训练特性、推理特性与训推协同特性** 展开 7 条并行前沿探索。每一项探索均严格执行 **假设 → NCU / SASS 诊断 → 内核改写 → 复测 / ABBA 对照原生库 → 诚实披露反例与精度权衡** 的完整长程闭环。

---

## 0. 七大前沿特性总览与与原生算子对照总表

| 编号 | 探索领域 | 挖掘的 B300 / `sm_103a` 硬件与语言特性 | 对应白盒源码与动态库 | NCU / SASS 诊断驱动的迭代改写 | 相对原版与原生库实测结果 | 关键反例与架构边界 |
|---|---|---|---|---|---|---|
| **V5-1** | **硬件簇 DSMEM × 推理路由** | `__cluster_dims__(4,1,1)`、`mapa.shared::cluster`、`UCGABAR_ARV/WAIT` | `ep_route_dsmem.cu`、`b300_ep_dsmem.py` | Iter 1 单 CTA 融合（`18.50 µs`，未胜 V3）→ NCU 证实单 SM 串行（`33.98 µs`）→ Iter 2 改为 **4-CTA 硬件簇 DSMEM** | 路由本体 **`6.221 µs`**（**2.98× vs V3 8 核 `18.516 µs`**，**100% 逐位一致**，`32 regs / 0 spill`）；含 `F.linear` **`12.381 vs 24.914 µs`（2.01×）** | 8-CTA DSMEM 实测 `6.214 µs`（打平），证实单 Warp Top8 已触达延迟下限。 |
| **V5-2** | **训推协同 × 248K 词表策略头** | `ld.global.L2::256B.v8.f32`、2×ILP、`st.global.L1::no_allocate.v4.u64`、`MUFU.EX2`、单次轻量 `all_gather_single` | `grpo_head.cu`、`b300_grpo_head.py` | Iter 1（`250.64 µs`）→ NCU 定位 `long_scoreboard` 与未对齐写回 → Iter 2 改为 2×ILP 256B 预取 + 256-bit 无分配写回，DRAM SOL 冲至 **`77.14% / 77.98%`** | 单卡策略头 **`242.56 vs 1531.34 µs`（6.31×，等效 `5,241.6 GB/s`，NCU 核和 `6,060 GB/s`）**；4 卡 TP4 含 3 次 GEMM 全流程 **`1,394.48 vs 2,898.99 µs`（2.08×）**，`dx/dw rel_l2 = 1e-7` | 无精度折损（开关 TIS 均 `logpi_max_abs = 1.9e-6`），`32/36 regs / 0 spill`。 |
| **V5-3** | **NVSwitch4 互联 × 训练通信** | `multimem.ld_reduce.relaxed.sys` + 单包 `multimem.red.release.sys`（`REDG.E.ADD.STRONG.SYS`）核内全局屏障 + 低 SM 占用 | `multimem_fast.cu`、`tests/test_v5_frontier.py` | **翻转 V1-C 负对照**：SASS 揭露旧 `multimem.cu` 逐向量发 `MEMBAR.ALL.SYS+ERRBAR` 且叠加 2 次 `symm.barrier()` → Iter 1 `.relaxed.sys` + 合并 4×ILP → Iter 2 单包核内屏障 + 网格扫描 `148→8 CTA` | **仅占 8 个 SM（5.4% 芯片）**：43.25 MiB **`117.24–118.49 µs`（`574.1–580.2 GB/s` BusBW，1.22×–1.23× 快于 NCCL `144.48 µs`）**；4 MiB **`28.22 vs 40.97 µs`（1.452×）**，**100% 逐位一致** | 两大反例：(1) 非合并 `tid*4` 暴跌至 `809.0 µs`；(2) `NCCL_ALGO=NVLS` 未注册 BF16 缓冲反退化至 `408.48 µs`。 |
| **V5-4** | **PTX 9.0 打包算术 × 短预填充注意力** | `MUFU.EX2.BF16x2` + `FFMA2` / `FADD2` / `FMUL2` + `HFMA2`/`HADD2`/`HMNMX2` + Warp 一致因果跳块 | `b300_ptx.cuh`、`attention.cu`（`mode=3`） | NCU 诊断 V4 `B64_T173` 慢于 SDPA（`33.20 vs 32.62 µs`）：单 CTA/SM 零隐藏延迟下多出 `+119k` ALU 指令，`stall_wait 0.71→0.87` → 改写为双路 `FFMA2/FADD2/FMUL2` + 因果快路径，动态总指令 **`-48.2%`**、ALU **`-62.7%`**、XU **`-66.3%`** | **`B64_T173` 从输给 SDPA 翻转为击败 SDPA：`33.20 → 31.18–31.29 µs`（1.059×–1.065× vs V4，1.034×–1.046× vs PyTorch SDPA）**；`B8_T256` **`12.63 µs`（1.814× vs SDPA）**；42 模板 0 溢出、40 组 FP64 全过 | 低波次 `B8_T256` 仅提速 `~0.5%`，因 NCU 证实 Softmax 已被 TMA `V` 加载掩盖（`long_scoreboard 1.48→3.11`）。 |
| **V5-5** | **Blackwell 硬件 PDL（网格级依赖重叠）** | `griddepcontrol.launch_dependents`（**`PREEXIT` `0x782d`**）+ `griddepcontrol.wait`（**`ACQBULK` `0x782e`**）+ `cudaLaunchKernelEx` | `b300_ptx.cuh`、`decode_attn.cu`、`ep_nvfp4.cu` | **Iter 1→2 寄存器悬崖闭环**：Iter 1 在 `down_proj` 的 `ACQBULK` 前预载 2 组 `ulonglong4` 权重，使 `BM=32` 寄存器从 `72→96` 跌落占用率（`T=256/512` 退化 `-1.7%..-2.8%`）→ Iter 2 仅重叠二分查找/早退/`w_gain` 序言恢复 `72 regs` | **100% 逐位一致且全尺寸正收益**：`ep_nvfp4` `T=64` 冷图 `45.02→43.01 µs`（**-4.5%**，2.52× vs PyTorch）、`T=256/512` 均赢；`decode_attn` `B=64` 生产实测 `pos=172` **`8.635 µs`**（图内 **-6.0%..-8.8%**，eager **-15.0%..-17.1%**）；`quant` down **-3.2%/-5.8%** | `B=64` 高占用下 `pdl_late`（KV 扫描后触发）优于 `pdl_early`（`8.90 vs 9.12 µs`），避免与阶段 1 争抢 L2。 |
| **V5-6** | **NCU 停顿驱动 × 双芯片 L2 驱逐策略** | `createpolicy.fractional.L2::evict_first/last.b64` + `L2::256B`（`LDG.E.ENL2.LTC256B.256 desc[UR]`）+ 同步前提前加载 + `FFMA2/FMUL2` | `b300_ptx.cuh`、`decode_delta.cu`（`warp8_l2`）、`ep_nvfp4.cu`（`BM=32`） | (A) `decode_delta` NCU 揭露 `long_sb=6.71, barrier=4.46`（Warp4–7 屏障前空转）→ 提前发 256-bit 状态读 + `evict_first.256B` + `88×FFMA2/40×FMUL2`，`long_sb` 暴降 **-29.8%**；(B) `ep_nvfp4` 4-wave NCU 揭露 `T=256` `L2_hit` 仅 `16.5%–21.7%` → 双策略令 `L2_hit` 翻倍且 `BM=32` 降为 `64 regs` | (A) `decode_delta warp8_l2` 30 层 960 MiB 冷 HBM 图实测 **`16.043 vs 16.453 µs`（`4,183.1 GB/s`，3.02× vs FLA，逐位一致）**；(B) `ep_nvfp4_l2` `T=256` 4-wave 暖 **`81.46→75.44 µs`（+7.98%，L2 命中率翻倍至 `38.4%`）** | 诚实反例：(1) `decode_delta` 仅加 L2 策略不重叠加载无收益（`16.936 vs 16.931 µs`），`warp16` 重叠微退化；(2) `ep_nvfp4_l2` `T=64` 冷态退化（`46.08→50.14 µs`），因 108 MiB 跨双 Die `63.25 MiB/die` 且 `L2::256B` 对 16B `w_sf` 过取 → 仅对 `BM=32` `w_fp4` 启用。 |
| **V5-7** | **CUTLASS 4.6.2 / CuTe DSL `tcgen05` NVFP4 MoE** | `SM103MmaMXF4NVF4Op(128,256,96)`（`UTCOMMA.BLOCK16`）、`CLC`（`UGETNEXTWORKID`）、静态步幅重构 `STG.E.ENL2.256`、`Ld32x32bOp(Repetition.x32)` 零溢出融合 SwiGLU | `moe_tcgen05_nvfp4.py`（+ 7 候选横向基准、NCU CSV、SASS） | **两轮 NCU+SASS 救命调优（5.44×–6.81×）**：Iter 0 动态步幅使 `autovec_copy` 静默退化为 **`256× 标量 STG.E.U16`**（L2 写 `66.2%`、`TC_act=1.0–3.3%`，`487 µs`）→ Iter 1 `@cute.jit` 静态步幅重构恢复 `STG.E.ENL2.256`（`487→89.5 µs`）→ Iter 2 NCU 抓出融合 `up` `REG:255 / STACK:288B / 55 STL / 88 LDL`，改 `Repetition.x32` 压至 **`REG:198 / 0 SPILL`** | 真实偏斜 `T=9024`（CUDA Graph）：自研 CuTe DSL v3b **`89.5–90.3 µs` GEMM / `115.0 µs` E2E**（**全段击败 PyTorch `F.scaled_grouped_mm` `128.6 µs`**，快于 BF16 `166.5 µs` **1.45×**，快于 V3 `514.7 µs` **4.48×**）；FlashInfer `CuteDslMoE(w4a4)` 图内 **`75.5 µs` E2E（冷 L2 `84.0 µs`，2.21× vs BF16，6.82× vs V3）**；证实 `K=96` 比 `K=64` 精确少发 **31.25%/25%** MMA | (1) Eager FlashInfer 含 `~260 µs` CPU 派发气泡，必须用 CUDA Graph；(2) W4A4 vs W4A16 诚实精度账：真实第 0 层 `rel_l2` 从 `9.84%`（`cos=0.99515`）升至 `13.46%`（`cos=0.99090`），给出 `T_cross` 混合分发策略。 |

---

## 1. V5-1：Blackwell 硬件线程块簇（Thread Block Cluster `DSMEM`）单核解码路由

### 1.1 现象诊断与假设
从 V3 `sampler.sqlite` 统计发现，35B 每步解码 40 层路由仅处理 `[64, 256]`（`32 KiB`）极小矩阵，却需要依次发射 8 个独立核（`softmax` + `select_ep8` + `sum` + `div` + `histogram` + `CUB ScanInit` + `CUB Scan` + `place`），CUDA Graph 实测纯路由耗时 **`18.516 µs`**（含 `F.linear(x, gate)` 为 **`24.914 µs`**），31 步 rollout 合计 `1,240 × 8 = 9,920` 次核启动与 8 次 L2 往返。

### 1.2 迭代 1（负对照）→ NCU 诊断 → 迭代 2（4-CTA 硬件簇 DSMEM 突破）
1. **迭代 1（单 CTA 全融合 `<<<1, 512>>>`）**：将 8 核合并到单个 16-Warp CTA，每 Warp 串行处理 4 个 token。实测 **`18.502 µs`**（几乎未快于 V3 的 `18.516 µs`！）。NCU 剖析（`task-474` / `ncu_target`）揭示：**单 CTA 仅占用 1/148 个 SM（`sm__throughput = 0.30%`，冷态 NCU `33.98 µs`）**，每个 Warp 串行做 4 次 256 选 8 与 4 次原子直方图，彻底抵消了核融合收益。
2. **迭代 2（Blackwell 4-CTA 硬件簇 `DSMEM`，`__cluster_dims__(4, 1, 1)`）**：将 64 个 token 均分到硬件簇内 4 个 SM（每 CTA 16 Warp，1 Warp = 1 token，消除串行循环），利用 `sm_103a` 硬件簇原语：
   - `barrier.cluster.arrive.aligned` / `barrier.cluster.wait.aligned` → SASS **`UCGABAR_ARV` / `UCGABAR_WAIT`**（跨 SM 硬件簇屏障，零全局显存访问）；
   - `mapa.shared::cluster.u32` + `ld.shared::cluster.s32` → SASS **`LDS` 跨 SM 分布式共享内存直读**，4 个 SM 通过 DSMEM 直接读取彼此的 64 槽局部直方图并一次性完成前缀和与全局落位；
   - 中间排错记录：初版内联 PTX 将 `ld_dsmem_s32` 的 `%1` 输出与 `%2` 地址索引写反触发 `cudaErrorIllegalAddress`，改为显式 `.reg .u32 raddr` 后立刻通过全部逐位校验。
3. **迭代 3（8-CTA 硬件簇探测）**：进一步将簇扩至 8 CTA × 256 线程（`fused_ep_route_dsmem8.cu`），实测 `6.214 µs` vs 4-CTA `6.224 µs`（打平），证实单 Warp 256 选 8 + 簇同步已触达物理延迟底线，最终生产集成选更省簇调度资源的 4-CTA 版本（`01_kernels_cute_ptx/ep_route_dsmem.cu`，`32 regs, 0 spills, 4× UCGABAR`）。

### 1.3 实测与逐位精度对账（GPU 0 / 4 卡 `test_v5_frontier.py`）

| 实现 | 核数 | CUDA Graph 中位 (µs) | 相对 V3 提速 | `ids/ends/order/inv` | `prob_max_abs` |
|---|---:|---:|---:|---|---:|
| PyTorch Eager 路由基线 | 10+ | ~4,800 | 0.004× | 参考 | 0.0 |
| V3 8 核 CUDA Graph（纯路由） | 8 | 18.516 | 1.00× | 精确 | 0.0 |
| Iter 1 单 CTA 融合（负对照） | 1 | 18.502 | 1.00× | 精确 | 4.88e-4 (`ex2`) |
| **Iter 2 4-CTA DSMEM（`expf`，生产版）** | **1** | **6.221** | **2.98×** | **100% 逐位一致** | **0.0** |
| Iter 2 4-CTA DSMEM（`ex2` 对照） | 1 | 6.220 | 2.98× | 100% 逐位一致 | 4.88e-4 |
| V3 `F.linear` + 8 核（`test_v5_frontier`） | 10 | 24.914 | 1.00× | 精确 | 0.0 |
| **V5 `F.linear` + 4-CTA DSMEM（生产版）** | **3** | **12.381** | **2.01×** | **100% 逐位一致** | **0.0** |

> 另附 Decode `splitKreduce` 精确溯源（2,790 / 2,790 全覆盖）：通过逐形 PyTorch Profiler 拆解，V3 解码图中残余的 2,790 次 `cublasLt::splitKreduce_kernel` 100% 源自 4 处窄输出投影——`router_2048_256`（1,240 次，`4.93 µs`）、`attn_k/v_2048_256`（620 次）、`shared_up_2048_512`（620 次，`5.13 µs`）与 `shared_gate_2048_1`（310 次，`4.41 µs`）；`shared_down_512_2048`（`2.68 µs`）与 `delta_qkv_2048_2048`（`4.44 µs`）均为单核无 splitK。

---

## 2. V5-2：248,320 词表 TP4 在线 Softmax + GRPO-TIS 融合策略头

### 2.1 现象诊断与假设
35B 与 4B 均采用 `248,320` 超大词表（TP4 每卡 `62,080` 列），原 `b300_train.py::policy_head` 对每个 `C=2048` 词块的 FP32 `scores [2048, 62080]`（`508.6 MiB`）执行 10 遍逐算子 HBM 读写（`amax`、2 次 `all_reduce`、`sub`、`exp`、`sum`、`log`、`gather`、`div`、`scatter_add`、`to(bf16)`），合计 `~4.6 GB/chunk` 流量，单卡局部开销 **`1,531.34 µs`**，4 卡含 3 次 GEMM 全流程高达 **`2,898.99 µs`**。

### 2.2 迭代 1 → NCU 诊断 → 迭代 2（2×ILP + `L2::256B` + `L1::no_allocate` 256-bit 写回）
1. **迭代 1（`grpo_head_b300.cu`）**：将 10 遍 HBM 压缩为 2 遍核（Pass 1 `online_row_stats` 单趟在线维护 `(m, l, target_logit)` + Pass 2 `fused_grad_bf16` 直接输出 `dscores [C, 62080]` BF16），并将 2 次 TP4 `all_reduce` 合并为 **单次 `all_gather_single([4, 3, C]) = 96 KiB`** 轻量同步。单卡已压至 `250.64 µs`（`6.11×`）。
2. **NCU 诊断与迭代 2（`grpo_head.cu`）**：NCU 指向高 `long_scoreboard` 停顿与 128-bit 写回未吃满写入带宽；改用 **2×ILP `ld.global.L2::256B.v8.f32`** 双路预取 + **256-bit `st.global.L1::no_allocate.v4.u64`** 绕过 L1 直接写回 16 个 BF16 + 硬件 `ex2.approx.ftz.f32`（`MUFU.EX2`），寄存器仅 `36 / 32`，0 溢出。
3. **NCU 复测（`task-487.log`）**：
   - `online_row_stats_v2`：`dram__throughput = 77.14%`，`dur = 87.26 µs`，`pipe_xu = 35.71%`，`long_scoreboard = 74.16%`；
   - `fused_grad_bf16_v2`：`dram__throughput = 77.98%`，`dur = 122.69 µs`，`pipe_xu = 23.60%`，`long_scoreboard = 82.10%`；
   - 双核 NCU 总时长 **`209.95 µs`**，有效 HBM3e 带宽达 **`6,060 GB/s`**！

### 2.3 单卡与 4 卡 TP4 完整实测（`test_v5_frontier.py`）

| 测试口径（`T=2048, V=248320, TP4`） | PyTorch 原生 (µs) | V5 `grpo_head.cu` (µs) | 提速比 | `logpi_max_abs` | `dx_rel_l2` | `dw_rel_l2` |
|---|---:|---:|---:|---:|---:|---:|
| 单卡策略头局部（不含 GEMM） | 1,531.34 | **242.56**（Iter1 `250.64`） | **6.31×**（`5,241.6 GB/s`） | `1.9e-6` | — | `9.7e-6` (`grad`) |
| **4 卡 TP4 完整策略头（含全部 3 次 GEMM + 通信 + TIS）** | **2,898.99** | **1,394.48** | **2.08×** | **`1.9e-6`** | **`1.0e-7`** | **`1.0e-7`** |
| 4 卡 TP4 精度校验（关闭 TIS `no_tis`） | — | — | — | **`1.9e-6`** | **`1.0e-7`** | **`1.0e-7`** |

---

## 3. V5-3：NVSwitch4 `.relaxed.sys` + 单包 `REDG` 核内全局屏障（翻转 V1-C 负对照！）

### 3.1 现象诊断：为什么 V1-C 的 `multimem.cu` 输给 NCCL？
在 V1-C 中，43.25 MiB 训练 AllReduce 上 `multimem.cu` 耗时 `157.54 µs`，输给 NCCL 的 `144.48 µs`（反例）。本次对 `multimem.cu` 反汇编抓出两大硬件根因：
1. 每条 `multimem.ld_reduce.acquire.sys` 与 `multimem.st.release.sys` 在 SASS 中被迫附带 **`MEMBAR.ALL.SYS` + `ERRBAR` + `CGAERRBAR`**，每 16 字节插入一次系统级重栅栏，彻底破坏 NVLink5 流水深度；
2. 每次归约前后还各发 1 次独立的 `symm.barrier()`，叠加约 `16 µs` 启动与同步气泡。

### 3.2 迭代 1 → 迭代 2 → CTA 并发度扫描（实测 8 个 SM 跑出 `580.2 GB/s` BusBW！）
1. **迭代 1（`.relaxed.sys` + 合并访存 + 4×ILP）**：将循环内指令改为 `multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2` 与 `multimem.st.relaxed.sys.global.v4.f32`，仅在核首尾做屏障，立刻压至 `132.5 µs`（反超 NCCL！）；同步验证负对照 **非合并 `tid*4` 步进**暴跌至 **`809.0 µs`**，证明 Warp 合并访问对 NVSwitch4 多播吞吐的决定性作用。
2. **迭代 2（单包核内全局屏障 `REDG.E.ADD.STRONG.SYS`）**：彻底去掉外部 2 次 `symm.barrier()`，在核内用本卡原子计数 + 最后到达 CTA 发 **单包 `multimem.red.release.sys.global.add.u32`**（SASS `REDG.E.ADD.STRONG.SYS`，每卡每次屏障仅 1 个跨卡包！）并轮询本地单播视图等待 `4 * gen`。（排错记录：初版未在 `mc_flag.zero_()` 后插 `torch.cuda.synchronize(); dist.barrier()` 导致 rank 0 抢跑挂起，加齐初始化屏障并清理孤儿进程后在全空闲 4 卡稳定复测。）
3. **CTA 并发度扫描（`sweep_low_cta.py`，43.25 MiB BF16，4× B300 NVSwitch4）**：发现全芯片 148 CTA 会造成 NVLink5 重排队列拥塞；**仅用 `8 CTA × 1024 线程`（5.4% 芯片 SM！）+ 8×ILP** 即达到物理峰值 **`117.24 µs`（`580.2 GB/s` BusBW）**！

| 方案（4 卡 B300 NVSwitch4，BF16，ABBA 中位） | 消息尺寸 | 耗时 (µs) | 算法带宽 (GB/s) | 总线带宽 BusBW (GB/s) | 相对 NCCL | 逐位一致 |
|---|---|---:|---:|---:|---:|---|
| NCCL 2.30.7 默认 | 43.25 MiB | 144.48 | 313.9 | 470.8 | 1.000× | 参考 |
| V1-C 旧 `multimem.cu`（`.acquire/release.sys` + 2× `barrier`） | 43.25 MiB | 157.54 | 287.9 | 431.8 | 0.917×（负对照） | 是 |
| `NCCL_ALGO=NVLS`（未注册普通 BF16 缓冲，负对照） | 43.25 MiB | 408.48 | 111.0 | 166.5 | 0.354×（负对照） | 是 |
| 非合并 `tid*4` `.relaxed.sys`（负对照） | 43.25 MiB | 809.00 | 56.1 | 84.1 | 0.179×（负对照） | 是 |
| V5 `multimem_fast` `u4_4x1024`（仅 4 SM） | 43.25 MiB | 131.18 | 345.7 | 518.6 | 1.101× | 是 |
| V5 `multimem_fast` `u4_8x1024`（仅 8 SM，32 regs） | 43.25 MiB | 117.66 | 385.5 | 578.2 | 1.228× | 是 |
| **V5 `multimem_fast` `u8_8x1024`（仅 8 SM，56 regs）** | **43.25 MiB** | **117.24**（`test_v5` **118.49**） | **386.8** | **580.2**（`574.1`） | **1.232×**（**1.219×**） | **100% 逐位一致** |
| NCCL 2.30.7 默认 | 4.00 MiB | 40.97 | 102.4 | 153.6 | 1.000× | 参考 |
| **V5 `multimem_fast` `u4_16x512`（16 SM）** | **4.00 MiB** | **28.22** | **148.6** | **222.9** | **1.452×** | **100% 逐位一致** |

---

## 4. V5-4：NCU 驱动 `MUFU.EX2.BF16x2` + `FFMA2/FADD2/FMUL2` 短注意力优化

### 4.1 NCU 诊断 V4 退化根因
V4 `attention.cu`（`mode=3`）虽将 `MUFU.EX2` 精确减半（64→32），但在 64 独立样本满芯片场景 `B64_T173` 上耗时 `33.20 µs`，反而略慢于标量 `ex2`（`33.16 µs`）与 PyTorch SDPA（`32.62 µs`）。GPU 5 NCU 剖析（`ncu_attn_v4.csv`、`ncu_attn_v4_stalls.csv`）直指微架构本质：
- 512 列 TMEM 限制每 SM 仅驻留 **1 CTA（4 Warp = 1 Warp/SMSP）**，`stall_not_selected = 0.00`、`stall_math_pipe_throttle = 0.00`；无兄弟 Warp 掩盖延迟，任何冗余 ALU 指令都直接暴露为 `stall_wait`；
- V4 `ex2_bf16x2` 虽把 `XU` 压半（`398k → 202k`），却引入 64 条冗余 `FMNMX(-128)` 与 64 条 `IMAD/LOP3` 解包指令，使 `pipe_alu` 暴增 `+118,784` 条、`stall_wait` 恶化 `+22.5%`（`0.71 → 0.87`）。

### 4.2 改写与生产落地（`01_kernels_cute_ptx/b300_ptx.cuh` + `attention.cu`）
我们在 `attention_bf16x2_v2.cu` 上对照验证了纯 `BF16x2`（`HFMA2.BF16_V2`/`HADD2.BF16_V2`/`HMNMX2.BF16_V2`）、混合 `FFMA2`+`HADD2` 及 **Blackwell 双路 FP32 SIMD（`FFMA2`/`FADD2`/`FMUL2`）+ `MUFU.EX2.BF16x2` + Warp 一致因果跳块（`v2d_f32x2_causal`）**，并将最优且保持精确 FP32 行和的 `v2d_f32x2_causal` 集成回生产 `01_kernels_cute_ptx/attention.cu`（排错记录：初次合入时把 `if (!inside)` 放在 `#pragma unroll` 循环内导致 `BRA` 增至 192 条、`B64_T173` 退化到 `37.24 µs`；将 `if (j + 15 <= wmin)` 提到循环外特化后 `BRA` 降至 168、`FFMA2` 恢复 64，立刻回到 `31.29 µs`！）。

| 形状（`D=256`，CUDA Graph ABBA） | PyTorch SDPA (µs) | V4 `ex2` (µs) | V4 `bf16x2` (µs) | 独立 `v2d` (µs) | **生产 V5 `attention.so` (µs)** | 相对 V4 / SDPA | `rel_l2` / `row_sum` / 因果泄漏 |
|---|---:|---:|---:|---:|---:|---:|---|
| `B8_T141` | 16.768 | 10.628 | 10.676 | 10.640 | **10.604** | 1.007× / **1.581×** | `0.00263` / `1e-7` / `0.0` |
| `B8_T192` | 17.964 | 10.678 | 10.668 | 10.656 | **10.632** | 1.003× / **1.690×** | `0.00268` / `1e-7` / `0.0` |
| `B8_T256` | 22.914 | 12.636 | 12.684 | 12.674 | **12.630** | 1.004× / **1.814×** | `0.00273` / `1e-7` / `0.0` |
| **`B64_T173`（满芯片 512 CTA）** | **32.358**（GPU5 `32.620`） | 33.124 | 33.198 | **31.182** | **31.294** | **1.061× / 1.034×（翻转击败 SDPA！）** | **`0.00266` / `1e-7` / `0.0`** |

NCU 复测（`ncu_attn_v2.csv`）证实：`B64_T173` 总执行指令从 `6.72M` 锐减至 **`3.48M`（-48.2%）**，FMA `-52.7%`，ALU **`-62.7%`**，XU 相对 `ex2` **`-66.3%`**；全部 42 个编译模板 0 溢出，40 组 FP64 边界检验全过。

---

## 5. V5-5：Blackwell 硬件 PDL（Programmatic Dependent Launch，`PREEXIT` + `ACQBULK`）

### 5.1 硬件机制与 `sm_103a` SASS 实证
Blackwell 允许同流上的后继核经 `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization=1` 在前驱核执行 `griddepcontrol.launch_dependents`（SASS **`PREEXIT` `0x782d`**）后立即抢跑无数据依赖的序言与预取，读取前驱结果前再以 `griddepcontrol.wait`（SASS **`ACQBULK` `0x782e`**）硬件同步，完整支持 Eager 与 CUDA Graph。

### 5.2 迭代 1（寄存器悬崖反例）→ 迭代 2（零增涨全胜）与生产落地
在 3 组真实 35B 串行核对上逐一验证（全部 100% 逐位一致、0 溢出）：
1. **`ep_nvfp4` `up_proj → down_proj`（2,480 对/rollout）**：
   - **Iter 1（`pdl_v1_pref`）**：在 `down_proj` 的 `ACQBULK` 前预载 2 组 `ulonglong4` 权重。`T=64`（`BM=8`）冷图降 `-4.5%`，但 **`T=256/512`（`BM=32`）反退化 `-1.7%..-2.8%`**！`ptxas -v` 抓出根因：跨越 `ACQBULK` 保留双宽权重使寄存器从 **`72 → 96`**，SM 驻留块数从 3 跌至 2（-33% 占用率悬崖）！
   - **Iter 2（`pdl_v2_nopref_late`，已集成生产 `ep_nvfp4.cu`）**：仅重叠 `ends` 二分查找、空块早退、基址计算与 `w_gain[e]`，零额外活跃寄存器，立即恢复 `72 regs`，使 **`T=64/256/512` 在冷图、暖图与 eager 下全线正收益**（`T=64` 冷图 **`45.02 → 43.01 µs` `-4.5%`**，eager `-3.8%`；`T=256` 冷图 `83.94 → 81.92 µs` `-2.4%`；`T=512` 冷图 `90.08 → 88.06 µs` `-2.2%`）。
2. **`decode_attn` `split2 → combine`（310 对/rollout，已集成生产 `decode_attn.cu`）**：阶段 2 在 `ACQBULK` 前提前加载独立的 `proj` 门控并算完全部 8 路 `sigmoid`；`B=64` 下 `pdl_late`（阶段 1 KV 循环结束后发 `PREEXIT`）优于 `pdl_early`（`8.90 vs 9.12 µs`），生产 `test_decode_attn.py` 实测 `pos=172` 压至 **`8.635 µs`**（图内 **`-6.0%..-8.8%`**，eager **`-15.0%..-17.1%`**，100% 逐位一致）。
3. **`ep_nvfp4` `quant_p1 → quant_p2`（80 对/步，已集成生产 `ep_nvfp4.cu`）**：`gate_up` 冷图 `-1.6%` / eager `-2.1%`；`down` 冷图 **`-3.2%`** / eager **`-5.8%`**。

---

## 6. V5-6：NCU 停顿驱动加载重叠与 B300 双芯片 L2 缓存驱逐策略

### 6.1 `decode_delta.cu`（`warp8_l2`）：消除屏障前空转，压低 `long_scoreboard` 近三成
- **NCU 诊断（`ncu_delta_v2.csv`）**：30 层 960 MiB 冷 HBM 剖析显示 `decode_delta_kernel<8>` 两大停顿源为 `long_scoreboard = 6.71` 与 `barrier = 4.46`——Warp 4–7 在首个 `__syncthreads()` 前完全空转等待 Warp 0–3 完成 `prepare_head`，直到屏障后才发出 8 次 256-bit 状态读取。
- **改写（生产 `decode_delta.cu` `mode=2` `warp8_l2`）**：全 Warp 在 `__syncthreads()` **之前**立即发射 `ld.global.L2::cache_hint.L2::256B.v8.f32`（配合 `createpolicy.fractional.L2::evict_first.b64` 流式不污染权重 L2），并改用 `88× FFMA2` + `40× FMUL2`（总指令 `-12.4%`）。
- **NCU 复测与生产验证**：`long_scoreboard` 暴降 **`6.71 → 4.71`（-29.8%）**，`L2_hit` 从 `49.09% → 36.44%`（干净流式绕过），生产 `test_decode_delta.py`（GPU 0，30 层 960 MiB 冷图 ABBA）实测 **`16.043 vs 16.453 µs`（`4,183.1 GB/s`，3.02× vs FLA `48.40 µs`，`state_max` 与 `warp8` 逐位完全相同！）**。
- **诚实反例**：仅加 `L2::evict_first` 不做同步前加载重叠无收益（`16.936 vs 16.931 µs`）；`warp16` 重叠因 16 Warp 突发 LG 压力反微退化（`16.862 → 16.999 µs`）。

### 6.2 `ep_nvfp4_l2.cu`：4-Wave 双芯片 L2 策略（`T=256` L2 命中率翻倍 vs `T=64` 边界反例）
- 对持久化 108 MiB 专家权重施加 `L2::evict_last + L2::256B`，对流式激活/输出施加 `L2::evict_first`（100% 逐位一致、0 溢出，且统一描述符进入 `UR` 顺带把 `BM=32` 寄存器从 `72 → 64`）：
  - **`T=256`（`BM=32`）显著收益**：NCU 4-wave（`--replay-mode application --cache-control none`）实测 **`L2_hit` 翻倍（`17.2%..21.7% → 35.2%..38.4%`）**，4 波 DRAM 读取少 `10.09 MB`，占用率 `31.7%→38.0% / 34.5%→44.8%`，ABBA 冷态 **`87.23 → 80.90 µs`（+7.83%）**、4 波暖均 **`81.46 → 75.44 µs`（+7.98%）**；
  - **`T=64`（`BM=8`）诚实反例**：L2 命中率虽升 `+2.8..+12.4 pct pts`，但冷态反退化 `46.08 → 50.14 µs`，因 B300 双芯片 L2 为 **`2 × 63.25 MiB/die`** 跨 Die 随机路由无法常驻 108 MiB，且 `L2::256B` 对 16B `w_sf` 过取 → 生产 `ep_nvfp4.cu` 精准只对 `BM=32` 的 `w_fp4` 启用 `ld_wt_l2`（在 `test_ep_nvfp4.py` 中 `T=512` 实测 `86.54 → 83.53 µs`、`T=2048` `175.85 → 172.50 µs`，`BM=32 down` 稳居 `64 regs`）。

---

## 7. V5-7：CUTLASS 4.6.2 / CuTe DSL `sm_103a` `tcgen05` NVFP4 分组 MoE 全栈探索

### 7.1 两轮 NCU + SASS 调优闭环（自研白盒 CuTe DSL 提速 `5.44×–6.81×`！）
针对 V3 `ep_nvfp4.cu`（`HMMA.16816` W4A16）在大批量预填充 `T=9024` 退化至 `514.7 µs`（慢于 BF16 `166.5 µs` 3.09×）的结构性瓶颈，我们在 GPU 6 上使用真实 35B 第 0 层权重（`E=64, up:[64,1024,2048], down:[64,2048,512]`）与真实偏斜路由（`T=9024`，15,499 有效行，49/64 活跃专家，最大专家 1,475 行）展开 7 候选横向基准与自研 `sm_103a` CuTe DSL（`01_kernels_cute_ptx/moe_tcgen05_nvfp4.py`）两轮 NCU/SASS 深度调优：

1. **Iter 0（`v1/v2` 动态步幅陷阱）**：`from_dlpack(...).mark_layout_dynamic(leading_dim=1)` 使输出 `c` 的行步幅沦为运行期变量，导致 `cute.autovec_copy` 静默退化为 **`256× 标量 STG.E.U16`**！NCU 揭露 L2 写打满 **`66.2%`**、`barrier = 13.9%`、TensorCore 仅 **`1.0%–3.3%`**，`T=9024` 偏斜高达 `487.1 µs`。
2. **Iter 1（`v3` `@cute.jit` 静态步幅重构）**：保持动态 `m_rows` 编译复用，在 `@cute.jit` 入口用编译期 `stride=(out_n, 1)` 重建张量视图，瞬间恢复 **`8/16× STG.E.ENL2.256`**！`T=9024` 偏斜 GEMM 从 **`487.1 → 89.5 µs`（5.44×）**、`2CTA` 从 **`618.5 → 90.8 µs`（6.81×）**，`TC_act` 跃升 **4.7×–7.7×**，`barrier` 从 `13.9% → 0.9%`。
3. **Iter 2（`v3b` `128×256` 单 CTA 融合 SwiGLU 零溢出修复，`moe_tcgen05_nvfp4.py`）**：NCU 抓出 `v3` `Repetition.x64` 同时在寄存器持有 64 列 gate + 64 列 up 触发 **`REG:255 / STACK:288 B / 55 STL / 88 LDL`** 局部溢出（`up_fused = 58.8 µs`）。改为 `Ld32x32bOp(Repetition.x32)` 后，编译资源压降至 **`REG:198 / STACK:0 B / 0 STL / 0 LDL`**，`up_fused` 降至 `50.9 µs`（`T=2048` 均匀 `33.0 → 26.4 µs`），**全段 `T=64..9024` 同时击败 PyTorch 原生 `F.scaled_grouped_mm` 的 GEMM 与 E2E**！
4. **`sm_103a` 独占 `K=96`（`UTCOMMA.BLOCK16`）硬件计数器铁证**：NCU 证实对比 `sm_100f` `K=64`（`UTCOMMA.4X`），`K=96` 在 `up` 精确少发 **31.25%** MMA（`7,744 vs 11,264` 2CTA），在 `down` 精确少发 **25.00%** MMA（`4,224 vs 5,632` 2CTA；`6,720 vs 8,960` 1CTA）。

### 7.2 七候选 CUDA-Graph 实测（真实偏斜 35B 路由 + 冷 L2 对照 + 诚实精度账）

| 候选后端（真实偏斜路由，CUDA Graph 纯 GPU 中位 µs） | `T=64` 暖 / 冷 L2 | `T=512` 暖 / 冷 L2 | `T=2048` 暖 / 冷 L2 | **`T=9024` 暖 / 冷 L2** | 真实第 0 层 `rel_l2` / `cosine` |
|---|---:|---:|---:|---:|---|
| BF16 `F.grouped_mm`（V2 基线，vs FP32） | 34.9 / 47.1 | 43.5 / 55.3 | 82.3 / 92.1 | 166.5 / 174.1 | `0.00311` / `0.999995` |
| V3 W4A16 `ep_nvfp4.cu`（`HMMA.16816`，0 `tcgen05`） | 17.9 / 26.7 | 54.3 / 61.4 | 138.5 / 147.5 | 514.7 / 520.2 | **`0.09839` / `0.995149`** |
| FlashInfer `CuteDslMoE(w4a16)`（`tcgen05` 在线解码） | 19.8 / 28.6 | 33.0 / 45.0 | **77.5 / 86.0** | 288.7 / 294.9 | **`0.09831` / `0.995156`** |
| FlashInfer `cutlass_fused_moe`（W4A4 C++） | 30.4 / — | 42.5 / — | 82.4 / — | 231.4 / — | `0.13474` / `0.990881` |
| PyTorch 原生 `F.scaled_grouped_mm`（W4A4，E2E） | 29.5 / 41.0 | 41.6 / 53.3 | 65.4 / 73.7 | 128.6 / 133.1 | `0.13511` / `0.990836` |
| **自研 CuTe DSL `moe_tcgen05_nvfp4.py`（`128×256×96 x32`，E2E）** | **19.8**（G `16.8`） | **24.5**（G `18.8`） | **51.0**（G `41.5`） | **115.0**（冷 G `104.4`） | **`0.13464` / `0.990899`** |
| **FlashInfer `CuteDslMoE(w4a4)`（`tcgen05` 全融合，E2E）** | **16.4 / 24.5** | **18.8 / 30.7** | **34.3 / 47.1** | **75.5 / 84.0**（**2.21× vs BF16**） | **`0.13454` / `0.990908`** |

> **关键部署发现与 `T_cross` 路由建议**：(1) Eager 模式 FlashInfer Python 调度带 `~260–290 µs` CPU 气泡（`339.5 vs 75.5 µs`），生产必须捕获进 CUDA Graph；(2) `flashinfer.grouped_mm_fp4`（cuDNN）因本机 cuDNN 为 `92000 < 92100` 不可用；(3) **推荐混合策略**：解码（`T ≤ 128`）保留 **V3 W4A16**（冷 L2 与 `FI_W4A4` 打平 `49.1 µs` 且零激活量化漂移），大批量预填充（`T ≥ 512..9024`）切 **`tcgen05` W4A4**（40 层 MoE 从 V3 `20.80 ms` / BF16 `6.96 ms` 压至 **`3.36 ms`**，或严格 W4A16 场景在 `T ≤ 2048` 切 `FI_W4A16`）。

---

## 8. V5 八卡 35B-A3B 端到端闭环验证与 Nsight Systems Trace

在 8 张空闲 NVIDIA B300（`sm_103a`，4 训练卡 0–3 + 4 采样卡 4–7）上，将 V5 已落地的 5 项生产加速特性完整叠加于 V3 流水直推配置之上（`--decode-delta warp8_l2 --decode-attn split2[PDL] --decode-ab-fuse --decode-route-dsmem --ep-nvfp4[PDL+BM32-L2] --compact-ipc pipelined --ipc-chunk 8 --fast-grpo-head`），完成 32 步真实更新（`35b-loop-_7cbt2qo` + `devices-hh61vp19`，32/32 更新、`ipc_verified=true`）与独立第 5 批 Nsight Systems 硬件 Trace（`trace-grpo-lhij4e6w`）：

### 8.1 八卡 35B-A3B 稳态 28 批（`versions 4..31`）跨版本总账

| 版本 | 稳态整步中位 ms | 相对基线 `d755a9b` | 相对 V3 | Rollout ms（Prefill / Decode） | Train ms | IPC 刷新 ms | 八卡能耗 J/步 | 采样 / 训练 NVML GiB | 稳态 28 批奖励 / 正确数（全 32 批） |
|---|---:|---:|---:|---|---:|---:|---:|---|---|
| 基线 `d755a9b` | 719.50 | — | — | 299.32 | 338.02 | 37.14 | 2,395.29 | 69.73 / 185.43 | — |
| V1 `47245e8` | 619.59 | -13.89% | — | 299.32 | 238.88 | 37.14 | 2,068.52 | 69.73 / 173.40 | — |
| V2 `6f32203` | 538.07（复跑 534.97） | -25.22% | — | 211.65 | 238.88 | 37.14 | 1,810.56 | 69.56 / 173.41 | 222 / 1792 |
| V3 `760ede7` | 454.53（复跑 451.17） | -36.83% | — | 181.34 | 238.88 | 11.7 | 1,521.43 | 26.32 / 177.95 | 0.1871 / 209（复跑 218）/ 1792 |
| **V5（本轮）** | **429.13**（均值 429.49，最小 427.51） | **-40.36%（1.677×）** | **-5.59%**（-25.40 ms） | **159.86**（**17.03 / 142.63**） | **237.30** | **11.72** | **1,464.93**（**-38.84%**） | **26.31 / 177.94** | **0.1929 / 220 / 1792**（全 32 批 **234/2048**） |

- **质量与漂移核验**：第 0 批 `loss = -0.222393`（与 V3 的 `-0.222393` 6 位小数完全一致）、`grad_norm = 12.400695`；稳态 28 批平均绝对对数概率漂移 `drift_mean = 0.041`、最大漂移 `max_drift = 2.070`、越界 `73/28,166`，32 步后全卡副本校验与独立 NCCL 校验 100% 通过。

### 8.2 第 5 批 Nsight Systems 硬件铁证（`trace-grpo-lhij4e6w`）

| 角色与指标 | V3 流水直推（`trace`） | **V5 全开（`trace-grpo-lhij4e6w`）** | 变化与硬件验证结论 |
|---|---:|---:|---|
| 采样总核数（Rollout 窗口） | 40,053 | **28,893**（图节点 28,790） | **单步 Rollout 净减少 11,160 次核发射（-27.9%）！** |
| 采样 Rollout 跨度 / 核并集 ms | 182.361 / — | **160.862 / 149.252** | 仅 Trace 窗口即缩短 **-21.50 ms** |
| `route_decode_dsmem`（4-CTA DSMEM 硬件簇） | 0 | **1,240 次 / 6.393 ms（均 5.156 µs）** | 100% 取代解码阶段 8 核路由；`select_ep8/histogram/place` 从 `1,280 → 40`（仅余预填充） |
| `decode_delta_kernel`（`warp8_l2`） | 930 次 | **930 次 / 13.763 ms（均 14.799 µs）** | 同步前 256-bit 重叠 + `L2::evict_first.256B` + `88×FFMA2` |
| `decode_attn` + `decode_combine`（硬件 PDL） | 310 + 310 | **310 + 310 / 2.193 + 0.827 ms** | `PREEXIT`/`ACQBULK` 硬件重叠门控 `proj` 预计算 |
| `gemv_mma`（硬件 PDL + `BM=32` `L2::evict_last`） | 2,560 次 | **2,560 次 / 44.173 ms（均 17.255 µs）** | 零回退，与 `quant_p1/p2`（`3.034 + 3.412 ms`）均启用硬件 PDL |
| 训练总核数 / 策略头融合核 | 5,969 / 0 | **5,948** / **`online_row_stats` (51.4 µs) + `fused_grad_bf16` (62.0 µs)** | 248K 词表策略头纯核总计仅 **113.4 µs**（原 10 遍逐算子彻底消除） |

---

## 9. V5 编译、验证与复现命令

```bash
A=03_countdown_ablation
R=$A/run_local.sh
K=01_kernels_cute_ptx
CUTLASS_INC=$(python3 -c 'import flashinfer, pathlib; print(pathlib.Path(flashinfer.__file__).parent / "data/cutlass/include")')

# 1. 编译全部 V5 / 升级内核至 sm_103a（全部 0 溢出、0 HGMMA、0 FP64）
for f in ep_route_dsmem grpo_head multimem_fast decode_delta decode_attn ep_nvfp4; do
  nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Xptxas=-v --shared -Xcompiler=-fPIC "$K/$f.cu" -o ".lab/cache/$f.so"
done
nvcc -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_103a,code=sm_103a -O3 -Xptxas=-v --shared -Xcompiler=-fPIC \
  -I"$CUTLASS_INC" "$K/attention.cu" -lcuda -o .lab/cache/attention.so

# 2. 单卡与四卡白盒精度、SASS 与 ABBA 验收
CUDA_VISIBLE_DEVICES=0 bash "$R" python3 -B "$A/verify_attention.py"
CUDA_VISIBLE_DEVICES=0 bash "$R" python3 -B "$K/tests/test_ex2_bf16x2.py"
CUDA_VISIBLE_DEVICES=0 bash "$R" python3 -B "$K/tests/test_ep_nvfp4.py"
CUDA_VISIBLE_DEVICES=0 bash "$R" python3 -B "$K/tests/test_decode_attn.py"
CUDA_VISIBLE_DEVICES=0 bash "$R" python3 -B "$K/tests/test_decode_delta.py"
CUDA_VISIBLE_DEVICES=0,1,2,3 bash "$R" torchrun --standalone --nproc-per-node=4 "$K/tests/test_v5_frontier.py"

# 3. 八卡 35B-A3B 32 步真实更新与 Nsight Systems Trace（运行前先 nvidia-smi 确认全卡空闲）
nvidia-smi
unset CUDA_VISIBLE_DEVICES
common=(--direct-ipc --fusion all --train-norm --parallel-shared --decode-reduce multicast --fast-optim --fast-moe)
dec=(--decode-delta warp8_l2 --decode-attn split2 --decode-ab-fuse --decode-route-dsmem)
opt=(--ep-nvfp4 --compact-ipc pipelined --ipc-chunk 8 --fast-grpo-head)
bash "$R" python3 -B "$A/watch_mesh.py" --model Qwen/Qwen3.5-35B-A3B-Base --prefill shared --seed 2026 --lr 2e-7 --steps 32 "${common[@]}" "${dec[@]}" "${opt[@]}"
bash "$R" python3 -B "$A/trace_grpo.py" --backend mesh "${common[@]}" "${dec[@]}" "${opt[@]}"

# 4. 可读性门禁校验（必须 0 违规）
python3 -B "$A/check_readability_gate.py"
```

V5 完整证据归档于 `.lab/exports/2026-12-14-v5-frontier/v5_frontier.tar.gz`（含全部 NCU CSV、SASS 反汇编、ABBA JSON、8 卡 `35b-loop-_7cbt2qo` + `devices-hh61vp19` + `trace-grpo-lhij4e6w` 原始 SQLite/nsys-rep 及 `MANIFEST.sha256`），并与 V1–V4 一同打包进单一 SFTP 总包 `.lab/exports/2026-12-14-all-evidence/b300_2026-12-14_v1_to_v5_evidence.tar`。
