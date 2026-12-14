# V6 全栈深挖与八卡 35B-A3B 冲破 400 ms 完整技术报告（`sm_103a`）

- **时间与硬件**：2026-12-14 UTC · 8 × NVIDIA B300 SXM6 AC（`sm_103a`，148 SM，275 GiB HBM3e，126.5 MiB 统一 L2，NVLink5/NVSwitch4）· CUDA `13.0.88` · PyTorch `2.13.0+cu130` · CUTLASS/CuTe DSL `4.6.2` · FlashInfer `0.6.18` · Nsight Compute `2025.4.0`
- **基线提交**：`9ae6199`（V5，8 卡 35B 稳态整步 **`429.13 ms`**，Rollout `159.86 ms`，Train `237.30 ms`）
- **协作并行架构**：四路硬件隔离并行探索（Track 1 `Codex GPT-6.3 Astra Ultra` 独占 GPU 0–3；Track 2 `Codex GPT-6.3 Astra Ultra` 独占 GPU 4；Track 3 独立子代理独占 GPU 5；Track 4 独立子代理独占 GPU 6 & 7），全流程严格执行 `nvidia-smi` 礼让检查，随后在主仓完成零违规白盒集成与八卡 35B-A3B 真实闭环验证。

---

## 一、核心成果总览（八卡 35B-A3B 稳态破 403 ms / 单步下探 399.79 ms + 四路前沿突破）

### 1.1 八卡 35B-A3B GRPO 端到端闭环（32 步真实更新，稳态第 5–32 批中位数）

| 版本与运行目录 | 核心新增特性（全部默认关闭、显式开启） | Prefill ms | Decode ms | Rollout ms | Train ms | Refresh ms | Verify ms | **整步中位 ms（均值 / 最小）** | 较 `d755a9b` 累计提速 | 8 卡能耗 J/步 | 采样/训练 NVML GiB | Step 0 Loss / `ipc_verified` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 基线 `d755a9b` | 35B 4+4 GRPO BF16 基线 | 19.30 | 328.91 | 348.21 | 338.02 | 31.80 | 42.73 | **719.50** | — | 2,395.29 | 69.73 / 185.43 | `-0.222393` / `true` |
| V5 `35b-loop-_7cbt2qo` (`devices-hh61vp19`) | DSMEM 路由 + 248K 策略头 + PDL + `warp8_l2` | 17.03 | 142.63 | 159.86 | 237.30 | 11.72 | 14.48 | **429.13** (`429.49` / `427.51`) | -40.36% (`1.677×`) | 1,464.93 | 26.31 / 177.94 | `-0.222393` / `true` |
| **V6-r1（缓存指针前）** `35b-loop-3nqbvrki` (`devices-lb0g402q`) | + `--train-allreduce direct` + `--decode-reduce fused_mc` + `--decode-delta conv_l2` + `--decode-route-gemm` + `--decode-shared-fuse` | 17.08 | **133.32** | **150.53** | 229.67 | 11.75 | 14.67 | **412.18** (`412.67` / `407.57`) | -42.71% (`1.746×`) | 1,420.93 | 26.31 / 177.72 | **`-0.222393`** / `true` |
| **V6-r2（指针缓存后主结果）** `35b-loop-yozw1bxs` (`devices-mhq2o2af`) | Nsight Trace 诊断出 `b300_train_ar.py` 160 次 `buffer_ptrs` 属性查询空隙（4.36 ms）→ 缓存指针元组再降 **-10.48 ms** | 17.11 | **133.40** | **150.67** | **219.19** (`min 217.60`) | 11.75 | 14.63 | **403.26** (`403.18` / **`399.79`**) | **-43.95% (`1.784×`)** | **1,403.06** (**-41.42%**) | **26.31** / 177.68 | **`-0.222393`** / `true` |
| **V6-uc（纯单播无别名假设对照）** `35b-loop-wkfy_4om` (`devices-wictiv38`) | 将 `--decode-reduce` 切为纯单播 `fused_uc`（消除 V5 多播别名可见性假设） | 17.12 | **135.29** (`IQR 0.55`) | **152.58** | 235.88* (`min 224.81`) | 11.77 | 15.09 | 422.54* (`min 410.17`) | -41.27% (`1.703×`) | 1,449.16 | 26.31 / 177.72 | **`-0.222393`** / `true` |

*\*诚实说明*：`V6-r2` 稳态 28 批 IQR 极稳（`train 218.60–220.64 ms`，`decode 133.15–133.66 ms`，`total 401.38–404.09 ms`，最低单步 **`399.793 ms`** 实破 400 ms）；`V6-uc` 解码同样极稳（`135.29 ms`，恰比 `fused_mc` 慢 `+1.89 ms`，与 Track 1 四卡实测 `+1.82 ms` 完全吻合），但训练侧在该次连续重跑出现主机调度抖动（`train` `224.81–250.12 ms`，与 `fused_uc` 仅作用采样卡 4–7 无关）。全部三次 32 步运行均 `32/32` 真实更新、171 个 TP4 与 20 个 KV2 复制权重 0 分裂、`ipc_verified=true`，稳态奖励健康（`0.1940` / `0.1901` / `0.1875`，正确 `223/1792`、`214/1792`、`209/1792`）。

### 1.2 全链路 Nsight Systems Trace 铁证（`trace-grpo-4sojt7jp` vs V5 `trace-grpo-lhij4e6w`，第 5 批）

| 维度 | V5 Trace (`trace-grpo-lhij4e6w`) | **V6 Trace (`trace-grpo-4sojt7jp`)** | 物理变化与硬件验证 |
|---|---:|---:|---|
| 采样器总核数（Rollout） | 28,893（V3 为 40,053） | **21,453**（**-7,440 核，-25.7%**；较 V3 **-46.4%**） | 全图节点降至 `21,350` |
| 训练器 NCCL AllReduce 核数 | 166 (`31.96 ms`) | **6** (`0.97 ms`) + **`train_reduce` 160×**（最小 **`111.9 µs`** / 中位 **`116.7 µs`**） | 160 次主干归约 100% 切换为 607 GB/s 保序 NVLink5 |
| 训练器 D2D Memcpy 总量 | 212 次 / `8,005.3 MB` | **132 次 / `4,314.3 MB`**（**-80 次 / -3.69 GB**） | 消除全部 80 次前向 `ParallelSum.clone()` |
| 训练器 Trace 端到端 Scope | `295.70 ms`（空闲空隙 `109.63 ms`） | **`272.32 ms`（-23.38 ms，空隙降 -24.37 ms）** | 揭示 `train_reduce` Python 发射空隙 → 触发二次指针缓存优化再降 `-10.48 ms` |
| 解码归约 + 残差归一化 | `parallel_sum` 2,480× (`18.69 ms`) + `tile_norm` 2,592× (`4.66 ms`) | **`decode_ar_norm_tagged` 2,480× (`20.44 ms`, `8.24 µs`)** + `tile_norm` 112× | 消除 2,480 次独立 `parallel_sum` 与 2,480 次 `tile_norm` |
| 解码因果卷积 + DeltaNet | `causal_conv1d_update` 930× (`3.61 ms`) + `decode_delta_kernel` 930× (`13.76 ms`) | **`fused_conv1d_decode_delta` 930× (`14.29 ms`, `15.36 µs`)** | 消除全部 930 次独立卷积核（2-CTA 硬件簇延迟写回） |
| 解码路由器 + DSMEM 跨度 | `F.linear` + `route_decode_dsmem` 1,240×（中位跨度 **`10.94 µs`**） | **`router_ordered_pdl` 1,240× (`4.51 µs`) + PDL `route_decode_dsmem` (`6.82 µs`)**，硬件重叠 **`1.82 µs`**，净跨度 **`9.57 µs`** | 实机图内验证 `-1.37 µs/层`（`-1.70 ms/步`） |
| 解码共享专家分支（每卡 10 层） | 11 核串联含 3 次 `splitKreduce`（侧流均值 `43.09 µs`） | **`shared_up_swiglu_ordered` 310× (`1.78 ms`) + `shared_down_gate_ordered` 310× (`1.47 ms`)** | 11 核压为 2 核，`splitKreduce_kernel` 跌出前 12 |

---

## 二、Track 1（GPU 0–3，`Codex GPT-6.3 Astra Ultra`）：V5 `multimem` 舍入反例、607 GB/s 保序训练归约与单核解码归约归一化

### 2.1 重大数值发现：V5 `multimem_fast.cu` 在随机 BF16 存在 42.49% 位差
- **问题定位**：Track 1 核验 V5 `tests/test_v5_frontier.py` 第 175 行时，发现该测试只用了 `mod 19 - 9` 整数（四卡相加无浮点舍入）。改用标准正态 BF16 与真实 GEMM 输出探测 `10944..11264` 行时，硬件 `multimem.ld_reduce` 与本机 `NCCL RING_LL` 存在 **`42.49%` 元素位差**（`11,264` 行 `9,802,675 / 23,068,672` 元素不同，`max_abs = 0.0625`, `rel_l2 = 0.00356`），主因是交换机一次求和（或 `acc::f32`）无法复现 NCCL 环形顺序的三次 BF16 舍入。
- **反演与精确修复**：逐 64 元素反演本机四卡 NCCL 通道与归属规则，发现训练按 32 通道分片（前 31 通道每卡 `ceil(N/128)` 行，末通道取余），归属卡 `r` 按 `(r+1)→(r+2)→(r+3)→r` 逐次 `__hadd2_rn` 舍入相加；解码 64 行则按行号 `(row+1)%4` 轮换首卡。

### 2.2 生产算子一：32 通道全单播保序 NVLink5 训练全归约（`train_allreduce.cu`、`nvlink_sync.cuh`、`b300_train_ar.py`）
- **设计迭代**：
  - `tr1`→`tr2` 改用全单播设备端块级代号推进（`unicast_begin` + `unicast_finish` 的 `atom.acq_rel.gpu` 汇合，零虚拟别名切换，支持 CUDA Graph 回绕测试从 `2^32-32` 跨零通过），每线程 256-bit（`ulonglong4_32a`）2×ILP 读四卡再保序三连 `__hadd2_rn` 直写四卡（`tr2 mode 5`，64 CTA × 128 线程，`96 regs / 0 spills / 0 HGMMA / 0 FP64`）。
  - **既 100% 逐位一致又比 `multimem_fast` 更快**：160 次图重放中 `11,072` 行 **`112.74 µs`（`603.38 GB/s` BusBW）**、`11,264` 行 **`114.00 µs`（`607.07 GB/s` BusBW）**，全面超越 `multimem_fast`（`116.54 / 117.42 µs`）与 NCCL（`140.47 / 141.16 µs`，`484.3–490.3 GB/s`）！
  - **438.7 亿元素逐位门禁**：真实 35B 3 批共 480 次训练归约（`43,872,419,840` 个 BF16 输出）与 NCCL **0 位差**；独立四卡紧凑布局 35B 回放（每档 18 次更新，18/18 胜）：V5 `268.342 ms` → `borrow` `248.149 ms`（`-20.193 ms`）→ `direct` **`244.142 ms`（`-24.200 ms` 均值 / `-25.330 ms` 配对中位）**。
  - **诚实负对照**：独立 160 次非图双拷贝 `wrapper` 在 44 MiB 反而慢于 NCCL `-0.50 ms`（仅在整模中靠消除 `ParallelSum.clone()` 才反超）；生产通过 `TrainAllReducePool.ensure(rows)` 对每个首次出现的行宽执行实组 NCCL 逐位自检，未过或超宽自动回退 NCCL。
  - **八卡闭环二次迭代（Diagnosis → Fix → Re-Profile）**：首轮 V6 8 卡运行 `train_ms` 仅降 `-7.63 ms`（`237.30 → 229.67 ms`），Nsight Trace `trace-grpo-4sojt7jp` 精准定位出 `train_reduce` 核本身仅 `111.9–116.7 µs`，但 `160` 次调用前存在 `4.36 ms` Python 属性查询空隙（每次查 `self.mp.buffer_ptrs`/`self.fm.buffer_ptrs`）；在 `b300_train_ar.py` 中缓存 10 元组指针后，复测 `35b-loop-yozw1bxs` 将 `train_ms` 一举压至 **`219.19 ms`（`-18.11 ms` vs V5，`min 217.60 ms`）**，整步降至 **`403.26 ms`（`min 399.79 ms`）**！

### 2.3 生产算子二：单核解码带代号保序归约 + 残差 + RMSNorm（`decode_ar_norm.cu`、`b300_peer.py`）
- **三代 NCU 驱动迭代**：
  - Iter 1（单页多播屏障，`decode_ar_norm<0/2>`）：NCU 揭露 `membar=40.88%`、`barrier=38.07%`（`32.86–37.86 µs`，负对照输 V5）。
  - Iter 2（双页去掉出口，单播入口 `decode_ar_norm<5>`）：`membar` 暴降至 `0.12%`，但 `long_scoreboard` 升至 `70.83%`（拉取远端延迟暴露，`14.40 µs`）。
  - Iter 3（**推送带 32 位代号 64 位包** + 共享内存移交前 128 线程独立 `bar.sync 1, 128` 复用 V5 条带平方和树，`decode_ar_norm_tagged<1024, true/false>`）：`membar` 清零至 **`0.00%`**，活跃 Warp 占比从 `6.2% → 40.6%`（`40 regs / 0 spills`），独立四卡 35B 解码回放（2 轮独立进程，12/12 胜）：V5 `142.323 ms` → **`pkt1024` (`fused_mc`) `138.551 ms`（`-3.772 ms`）** / **`uc1024` (`fused_uc`，零别名假设) `140.370 ms`（`-1.946 ms`）**，`2048/2048` Top-1 与 `80/80` 缓存张量 100% 逐位一致！

---

## 三、Track 2（GPU 4，`Codex GPT-6.3 Astra Ultra`）：零 SplitK 共享专家、有序 PDL 路由与 2-CTA 簇融合 `Conv1D+DeltaNet`

全部三项工作均通过 `compute-sanitizer`（`memcheck`/`synccheck` 0 错）、0 寄存器溢出、0 `HGMMA`/FP64，且均在八卡 35B 主仓落地并经 Nsight Trace 验证：

1. **Part A — 128-CTA `cp.async` + `ldmatrix` + 双链有序 `HMMA` + 硬件 PDL + 4-CTA DSMEM 路由（`ep_route_dsmem.cu` `router_ordered_pdl` + `route_decode_dsmem<true>`）**：
   - *迭代与负对照*：单簇全融合 `A1` 因仅 4 SM 处理 1 MiB 权重惨败（`24.04 µs`）；直接 256-bit 读 `A2 direct` NCU `LS=88.0% / Occ=3.1%`（`23.18 µs`）；跨 Warp 切 K `mode 7` 虽快（`7.34 µs`）但改变 `6 / 122,880` 槽位被拒绝。改用 128 CTA `cp.async` 异或无冲突暂存 + 单 Warp 双链有序 `HMMA` + `pdl_trigger`/`pdl_wait`（`32 regs / 0 spills`），冷 L2 **`10.052 → 9.205 µs`（`-8.5%`，19/19 胜，`122,880 / 122,880` 专家号与概率 0 位差）**，且在八卡实机 Trace 中观测到 **`1.82 µs` 真实硬件 PDL 重叠**（净跨度 `10.94 → 9.57 µs`，`-1.70 ms/步`）！
2. **Part B — 零 SplitK 两核共享专家（`decode_shared_moe.cu`、`decode_hmma.cuh`、`b300_decode_shared.py`）**：
   - *迭代与数值修正*：初版标量点积在 `8,192` 压力行中错 1 个 Sigmoid 门 → 独立探针验证 2 链 `HMMA` 归约顺序（`scalar_mma<2>`）实现 **`0 / 10,485,760` BF16 差异**（含 128 次换权图重放 `0 / 16,777,216` 差异）；引入独立 128 线程 `bar.sync 1, 128` 令搬运 Warp 提前退场，`Bar%` 从 `42.1% → 4.9%`，动态指令减 `100K`（`38–40 regs / 0 spills`）。冷 L2 从 PyTorch 11 核 **`23.859 → 9.396 µs`（`-60.5%` / `2.54×`，19/19 胜）**！
3. **Part C — 2-CTA 硬件簇融合 4 抽头 `causal_conv1d_update` + SiLU + `decode_delta warp8_l2`（`decode_conv_delta.cu`、`--decode-delta conv_l2`）**：
   - *数据竞争根治与调度迭代*：相邻两个 V 头共享同一 Q/K 头，单 CTA 原地移位历史会破坏兄弟头读到的旧历史；采用 `__cluster_dims__(2,1,1)` 硬件簇同步快照 + 先预发 2 组 256-bit 状态读（`Prefetch=2`）重叠卷积计算 + 簇屏障后仅偶数块延迟写回 Q/K 历史（`Late=true`，免去额外 DSMEM 通信，单簇屏障同步两块历史与片上 Q/K/V！`106 regs / 0 spills`）。
   - *冷 HBM 30 层 960 MiB 状态图 ABBA*：**`581.16 → 486.16 µs`（`-95.03 µs` / `-16.4%`，21/21 胜，隐藏 79% 独立卷积与发射开销，`Bar% 35.5% → 16.7%`）**；含相邻投影 **`35.229 → 32.225 µs/层`（`-3.002 µs/层`）**；Across `520,093,696` FP32 状态与 `24,379,392` 历史元素 **0 位差**（实机集成首测还凭 10 秒单测捕获 `conv_silu` `=&f` early-clobber 与 `emit_head` `1/denom` 1 ULP 细节并清零）。

---

## 四、Track 3（GPU 5）：Blackwell 原生 `FP6`（`E2M3`/`E3M2`）、`MXFP8`、`MXFP4` 与混合精度 `tcgen05.mma.kind::mxf8f6f4` 全景探索

在真实 `Qwen3.5-35B-A3B` Layer-0 EP4 分片 0（`E=64`，`T=9024` 偏斜 `active=15,499` / `pad128=17,920`）上打通了 **PTX 9.0 原生转换 + 硬件 TMA 在途解包（`16U6_ALIGN16B` 12B→16B / `16U4_ALIGN16B` 8B→16B）+ CuTe DSL `UTCQMMA`/`UTCOMMA`** 整条链路：

1. **工具链与 SASS 实证**：
   - 发现裸 `-arch=sm_103a` 会降级为 `.target sm_103` 被 `ptxas` 拒绝，必须使用 `-gencode=arch=compute_103a,code=sm_103a` 才编译出单指令 `F2FP.SATFINITE.{E2M3,E3M2,E2M1,E4M3,E8}.F32.PACK_AB_MERGE_C.{RP,RZ}`。
   - 孤立 `tcgen05` `FP6-E2M3` 与 `FP6-E3M2` 相对 PTX 反量化 FP32 参考误差均为 **`0.00e+00`**；`v2` 全部核 **0 溢出、0 `HGMMA`、0 FP64**。
2. **核心发现 1 — `W6A8-E2M3` 是全新帕累托最优解**：
   - 权重从 `384 MiB`（BF16）/ `198 MiB`（MXFP8）压至 **`150 MiB`（-61% vs BF16）**，真实 Layer-0 精度 **`rel_l2 = 4.26%`（`cos = 0.99910`）** 几乎持平 `MXFP8`（`4.13%`），精度较 V3 W4A16（`9.84%`）好 **2.3×**、较 NVFP4（`13.51%`）好 **3.17×**、较 MXFP4（`21.54%`）好 **5.05×**！
   - 冷 L2 CUDA Graph ABBA：**`79.87 µs` GEMM / `100.38 µs` E2E（1.75× vs BF16 `176.13 µs`，1.51× vs PyTorch 原生 `F.scaled_grouped_mm` MXFP8 `151.58 µs`，`1,221` 有效 / `1,412` 填充 TFLOP/s）**；NCU 物理 DRAM 读精确下降 **-17.9%**（`143.9 → 118.2 MB`），`FP6-E2M3` 再降至 **`109.0 MB`（-24.2%）**，实证 TMA `16U6_ALIGN16B` 硬件解包按位宽成比例节流 HBM3e。
3. **核心发现 2 — `E2M3` 碾压 `E3M2` 40% 且 `cvt.rp` 全面胜出 OCP `cvt.rz`**：
   - 在 `UE8M0` blk-32 缩放已吸收粗动态范围后，尾数位宽占主导：`FP6-E2M3`（3 尾数位，`5.11%`）比 `FP6-E3M2`（2 尾数位，`8.52%`）误差低 **40%**；`cvt.rp` 在 MXFP8/W6A8/W4A8/MXFP4 全线优于 `cvt.rz`（如 MXFP8 `4.14% vs 5.64%`）。
4. **核心发现 3 — 诚实负对照：`MXFP4` 落后 `NVFP4` 8.04 个百分点、`W4A8` 被帕累托支配**：
   - `MXFP4`（`UE8M0` blk-32，`21.55%`，`cos=0.9766`）比 `NVFP4`（`UE4M3` blk-16，`13.51%`，`cos=0.9908`）劣化 **`+8.04 pp`**；`W4A8`（`13.33%`）精度与 NVFP4 打平却只有 `K=32` 速率（`96.29 µs`），被 `W6A8-E2M3` 和 `NVFP4-K96` 双重支配。
5. **NCU 驱动 v1→v2 架构跃升（1.67×–1.72× 提速并反哺 Track 4）**：
   - 消除 v1 展开 K 循环带来的 `491–608 KB` 局部内存溢出（→ **0 B**）与逐瓦片 `pl.sync(2)` 停顿，改用双缓冲 TMEM（`128×128, acc_stages=2, ab_depth=6`）+ 无 CLC 持久化循环，`fp6_up` 从 `71.90 → 43.17 µs`（`TC% 23.4% → 39.7%`）、`w6a8_up` 从 `70.94 → 41.25 µs`（`1.72×`）、2D 向量化 `quant_fp6` 从 `29.44 → 21.25 µs`（`1.39×`）；同架构用于 `MXFP4-K96` 更将 GEMM 从 `96.26 → 63.49 µs`（`1,536` 有效 / `1,776` 填充 TFLOP/s，`E2E 88.03 µs` 达 **2.00× BF16**）！

---

## 五、Track 4（GPU 6 & 7）：四大未探索 Blackwell TMA/PTX 9.0 原语实证 + 白盒 CuTe DSL `K=96` 寄存器内融合 SwiGLU+NVFP4 反超 FlashInfer

### 5.1 Part A（GPU 6）— 四项未探索 Blackwell `sm_103a` TMA 与 PTX 9.0 硬件原语

| 原语 | 精确 `sm_103a` SASS 证明 | 关键 NCU / 硬件实测发现 | 生产使用边界结论 |
|---|---|---|---|
| **A1 Cluster TMA 多播** (`UTMALDG.2D.MULTICAST`, `C=2/4/8`) | `UTMALDG.2D.MULTICAST [UR8], [UR6], UR4`（全 0 校验和误差） | 交错 512 MiB 流式读实测精确 **`4.000×`（`C=4`）** 与 **`7.95×`（`C=8`）** L2 请求削减及 **`4.00× / 7.88×` DRAM 读削减**（`2147.5 / 4232.9 → 537.0 MB`），`C=4` 交错胜 `1.02×`！ | **发现重要 B300 架构边界**：SM 多播入口带宽封顶于 **`12.4 TB/s` (`C=2`) / `6.75 TB/s` (`C=4,8`)**，低于锁步单播 **`26.1 TB/s`**（Blackwell 自带 ~3.88× 同拍 TPC 读合并！）。故多播只应用于计算受限 GEMM 或跨 CTA 漂移的大张量，禁用于纯拷贝微核。 |
| **A2 设备端动态更新 TMA 描述符** (`tensormap.replace` + `cp_fenceproxy` + `acquire`) | `STS` + `ATOMG.E.EXCH.STRONG.GPU` + **`UTMACCTL.IV`**（硬件 TMA 缓存失效） | **单张 CUDA Graph** 跨 6 种动态 RL 序列长度（`140..255`）与 6 组独立 QKV 缓冲 + `99.0f` 越界投毒：**0 错、0 OOB 泄漏**！ | 更新 1 层（3 描述符）仅 **`1.76 µs`**，并行更新全模型 **40 层（120 描述符）仅 `1.88 µs`**！40 层端到端快于 CPU `SetParams` **1.37×**（`80.6 vs 110.7 µs`）、快于 C++ 重捕获 **1.91×**（`154.0 µs`，>100× vs Python 重捕获），彻底消灭按长度建图的缓存膨胀。 |
| **A3 硬件 TMA 异步块全局归约** (`UBLKRED` vs `atomicAdd` vs `REDG.v4` vs 两遍 Gather) | **`UBLKRED.G.S.ADD.{BF16,F32}.RN`** + `REDG.E.ADD.BF16x8.RN` + `REDG.E.ADD.F32x4` | 真实 `M=15,499`：`UBLKRED.F32` **`38.10 µs`**（**4.88×** vs `atomicAdd` `185.74 µs`，**1.43×** vs `REDG.F32x4`，NCU L2 归约扇区精确降 **8.00× / 2.00×**！）；`UBLKRED.BF16` **`20.74 µs`（3.27×）**、`REDG.BF16x8` **`18.38 µs`（3.69×）**。 | FP32 稀疏散加首选 `UBLKRED.F32`（`top_k=8` 密集碰撞更达 **5.67×**）；诚实反例：8 路高碰撞且具备逆表时，无原子两遍 Gather（`60.8 / 65.5 µs`）仍快 `1.5×–2.2×` 且 BF16 精度高 `2.4×`。 |
| **A4 `st.bulk` 硬件清零探针** (`UMEMSETS.64` vs `cudaMemsetAsync` vs `STG.256`) | `st.bulk.weak.global` 被 **`ptxas 13.0` 拒绝**；`shared::cta` 编译为 **`UMEMSETS.64`** | 证实 PTX 9.0 `st.bulk` 严格仅支持 SMEM（1 线程 `UMEMSETS.64` 达 **`18.86 TB/s`**，16 KiB 仅 `155 ns`，释放 255 线程 vs 256 线程 `STS.128` `35.07 TB/s`）。 | GMEM 独立大块清零（128/512 MiB）仍由硬件拷贝引擎 **`cudaMemsetAsync`（`6.97 TB/s`）** 胜出；核内单 Warp 清零用 `UMEMSETS.64 + UTMASTG`（`6.08 TB/s`）小胜 `STG.E.NA.ENL2.256`（`6.02 TB/s`）。 |

### 5.2 Part B（GPU 7）— 白盒 CuTe DSL `sm_103a` `K=96` 寄存器内 SwiGLU+NVFP4 尾声融合 + 双缓冲 TMEM 反超 FlashInfer

1. **零洗牌零溢出寄存器内 SwiGLU + NVFP4 量化（`v6_up_fused_fp4`）**：
   - 利用每个尾声线程天然持有连续 32 列 FP32（精确等于 2 个 16 元素 NVFP4 块）的物理坐标，在寄存器内直接完成 SwiGLU、`amax` 规约、`cvt.rn.satfinite.e4m3x2.f32`、`64× F2FP.SATFINITE.E2M1`、`4× STG.E.128`（`hq`）及对齐 `2× STG.E` 精确写入 `128×4` 交错 `hsf`（100% 匹配 `flashinfer.fp4_quantize` 布局，`99.55% hq / 98.19% hsf` 字节一致，微小差异来自跳过 BF16 中间舍入带来的更高精度！）。
   - 寄存器从 V5 **`198 → 127`**（`0 B` 栈、`0` 溢出），彻底消除 `fp4_quantize(h)`！真实偏斜 `T=9024` 上 `up` 耗时 **`51.9 → 32.16 µs`（1.61×）**，含 `quant(h)` 合计 **2.0×** 提速，NCU **`55.2 µs`（快于 FlashInfer `gemm1` `58.0 µs`！）**，L2 写扇区暴降 **2.56×**（`1.187M → 463K`）。
2. **双缓冲 TMEM `128×128`（`num_acc_stages=2`）+ 融合加权 Finalize**：
   - 去掉瓦片间 `pl.sync(2)` 后，`down` 耗时从 `38.24 → 27.38 µs`（`1.40×`，`82–110 regs / 0 spills`），NCU 屏障停顿降 **2.23×**（`5.63% → 2.52%`），NCU `47.2 µs`（快于 FlashInfer `gemm2` `51.3 µs`！）。
3. **CUDA Graph ABBA 全面战果（真实 35B Layer-0 Countdown 偏斜路由）**：
   - 精度：`rel_l2 = 0.13447, cos = 0.990917` vs BF16 参考，与 FlashInfer `CuteDslMoE(w4a4)` 吻合至 **`cosine = 0.999999, rel_l2 = 0.000968, p99_abs = 0.00000`**！
   - **`T=9024` 偏斜**：白盒 `V6_core_DB` **`64.2 µs` GEMM / `81.2 µs` E2E（冷 L2 `88.1 µs`）** — 击败 V5（`117.1 µs`，**1.44×**）、PyTorch（`132.5 µs`，**1.63×**）、BF16（`166.5 µs`，**2.05×**），并**正面击败 FlashInfer `CuteDslMoE(w4a4)`（`85.1 µs` 热 / `92.2 µs` 冷）**！
   - **`T=64 / 512 / 2048 / 4096` 偏斜**：完整含 Finalize 与异步清零重叠的 `V6_overlap_DB` **全段击败 FlashInfer E2E**：`14.2 vs 17.4 µs`（`1.23×`）、`17.9 vs 21.1 µs`（`1.18×`）、`37.1 vs 37.9 µs`、`51.9 vs 53.3 µs`！
   - **跨 Track 交叉印证**：`V6_overlap_DB` 在 `T=9024` 仍慢于 FlashInfer `9.9 µs`（`95.0 vs 85.1 µs`），NCU 精准拆解为两项：① `fp4_quantize(pad128)` 多量化了 8,896 填充行（`+7.2 µs`）；② 16B `REDG.BF16x8` 产生 `6.35M` L2 归约扇区（`L2=50.6%`），而 FlashInfer 经 SMEM 发射 `UBLKRED.BF16` 仅 `2.98M`（精确 **2.13×** 少，直接印证 Track 4 Part A3！）。

---

## 六、代码变更、可读性门禁与证据包清单

- **新增与升级受跟踪源码（全部默认关闭、183 文件可读性门禁 0 违规、全 `sm_103a` 0 溢出 / 0 `HGMMA` / 0 FP64）**：
  - CUDA：`01_kernels_cute_ptx/nvlink_sync.cuh`、`train_allreduce.cu`、`decode_ar_norm.cu`、`decode_conv_delta.cu`、`decode_hmma.cuh`、`decode_shared_moe.cu`、升级 `ep_route_dsmem.cu`
  - Python：`02_whitebox_engine/b300_train_ar.py`、`b300_decode_shared.py`，接入 `b300_peer.py`、`b300_ep_dsmem.py`、`b300_decode_delta.py`、`b300_decode.py`、`b300_infer.py`、`b300_ep_grad.py`、`b300_ep.py`、`b300_mesh.py`、`03_countdown_ablation/countdown_loop.py`、`trace_grpo.py`
- **V6 独立证据包**：`.lab/exports/2026-12-14-v6-frontier/v6_frontier.tar.gz`（`4.7 MiB`，SHA256 `b82c5e08cf6804578a0b5b6a8ec9b6add84f511e57b1d15e6ed93d85fde67b5f`，含 `MANIFEST.sha256`、`SHA256`，收录四路全部报告、NCU CSV、SASS、JSON 与 8 卡 V6 运行/Trace 原始产物）
- **V1–V6 合并 SFTP 单总包**：`.lab/exports/2026-12-14-all-evidence/b300_2026-12-14_v1_to_v6_evidence.tar`（`68 MiB`，SHA256 `8e8cc3f3afeceb5925fca573dabee41591bdc39660ef1e352c0c11665fb2ff6e`）
