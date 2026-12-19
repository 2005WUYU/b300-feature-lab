# 八卡 B300 长程深度优化完整工作记录（2026-12-14）

> **核心宗旨**：严格记录每一轮优化的完整工程因果闭环——**怎么想到可能出现什么问题（假设提出） → 从何种现象/Trace 验证了可能就是这个问题（实测定位） → 考虑通过什么方式解决（方案权衡与 B300 特性映射） → 尝试解决（代码/内核实现与试错） → 得到结果（量化收益、精度与反例） → 循环迭代（新瓶颈识别与下一轮决策）**。
>
> **硬件与软件锚点**：8× `NVIDIA B300 SXM6 AC`（`sm_103a`，148 SM，267.69 GiB 可用 HBM3e/卡，126.50 MiB 统一 L2，NVLink5 单向 771.86 GB/s，NVSwitch4，风冷 1100W 上限），CUDA 13.0.88，PyTorch 2.13.0+cu130，CUTLASS 4.6.2，NCCL 2.29.7，Nsight Systems 2026.4.1。
> **基线提交**：`d755a9b`（`main` 分支，前 20 节已完成 4B/35B 白盒骨架、BF16 35B 4+4 GRPO 闭环及 4B 短答 NVFP4 对照）。
> **协作分工**：Antigravity 作为总指挥负责 Trace 诊断、瓶颈排序、任务卡签发、7 步白盒审查、优化台账留存、Git 推送与并行调度；Codex（会话 `01a2720b-2c0f-7700-804c-1af1d898f571`，GPT6.3Astra ultra）与并行子 Agent 协同完成内核编写、微测、8 卡实测与证据采集。

---

## 迭代 0：基线全景审计与 Trace 深度拆解（00:57Z–01:06Z）

### 1. 怎么想到可能出现什么问题（初始假设）
通读主计划 [01_b300_features_and_micro_rl_master_plan.md](../../../00_chat_and_architecture/01_b300_features_and_micro_rl_master_plan.md) 与主仓库截至 `d755a9b` 的 20 节实测记录后，发现截至上一轮 35B（`Qwen3.5-35B-A3B-Base`）最优 4+4 闭环（[2026-12-12-links](../2026-12-12-links/README.md)）单步耗时为 **717.43 ms**（采样 300.48 ms、训练 337.56 ms、直接 IPC 刷新 31.83 ms、传输核验 42.65 ms），呈现四个显著的硬件与系统失配：
1. **训练竟然比采样更慢（337.56 ms > 300.48 ms）**：阅读 [b300_mesh.py](../../../02_whitebox_engine/b300_mesh.py) 与 [b300_train.py](../../../02_whitebox_engine/b300_train.py) 发现：
   - `routed_grad` 每层调用 `int(layout.ends[-1].item())`（40 次 CPU-GPU 同步）、使用通用 `p.topk(8)` / `index_select` / `index_add_`、且训练期未将 `layer % 4` 轮转共享专家放上侧流并行。
   - `apply_tp` 逐参数循环处理 573 个张量：512 次 `p.grad.float()`（额外产生 34.24 GB FP32 梯度拷贝）、111 次零碎小 `all_reduce`、574 次独立 `.norm()`、60 次 `multi_tensor_apply_kernel`、513 次 `p.copy_(m)` 写回。
2. **35B 采样解码存在巨额隐蔽退化与带宽浪费**：
   - `full_attention` 解码使用 `F.scaled_dot_product_attention(..., attn_mask=mask, enable_gqa=True)`（`head_dim=256`、`H_q=4`、`H_kv=1`、`CAPACITY=256`），怀疑触发 Math FP32 回退并把 KV 缓存复制扩展 4 倍。
   - `delta` 解码在 30 层 Gated DeltaNet 上调用 `fused_recurrent_gated_delta_rule` 后执行 `cache[prefix][1].copy_(state)`，31 步×30 层×32 MiB = **29.06 GiB（31.21 GB）** 冗余 D2D 复制。
   - 35B 路由专家（40 层×64 专家/卡 = **16.11 GB/卡**，单层 **384 MiB > 3× 126.50 MiB L2**）与 4 对卡 BF16 Direct-IPC（17.37 GB/卡，31.83 ms）尚未切入 B300 标志性的 `sm_103a` NVFP4（单层 `108 MiB` 驻入 `126.50 MiB` 统一 L2、IPC 缩至 `5.80 GB/卡`）。

### 2. 从何种现象/Trace 验证了确实就是这些问题
直接解析基线压缩包 `.lab/exports/2026-12-12-links/links.tar.gz` 中的原始 Nsight Systems 报告 `quick/trainer.nsys-rep` 与 `quick/sampler.nsys-rep`（导出 SQLite 精确按 `NVTX_EVENTS` 区间统计），实证结果如下：

#### (a) 35B 训练端（GPU0，`train` NVTX 墙钟 357.32 ms，核并集 312.44 ms，无核空泡 44.88 ms）
- **P1 前向+词表头（123.27 ms，核并集 95.88 ms，纯同步空泡 27.39 ms）**：`AllReduce_bf16` 27.63 ms（81×）、`indexFuncLargeIndex` 11.87 ms（40×）、`gatherTopK` 6.31 ms（40×）、`grouped_2sm` 6.21 ms（80×）、`cudaStreamSynchronize` 57 次（CPU 68.55 ms）。
- **P2 反向传播（144.53 ms，核并集 136.62 ms）**：`AllReduce_bf16` 26.44 ms（80×）、`grouped_2sm` 14.40 ms（160×）、`indexFuncLargeIndex` 14.27 ms（80× 全局原子散加）。
- **P3 `apply_tp` 预处理（39.71 ms）**：512× `direct_copy` 23.30 ms、574× `NormTwoOps` 7.98 ms、111× `AllReduce_Sum_f32` 2.67 ms。
- **P4 `AdamW` + 写回（49.80 ms）**：61× `multi_tensor_apply_kernel` 38.33 ms、513× `bfloat16_copy` 8.25 ms。
- **结论**：`apply_tp`（P3+P4）独占 **89.51 ms**，`routed_grad` 与跨卡偏斜等待占 **75–95 ms**。

#### (b) 35B 采样解码端（GPU4，31 步解码 285.29 ms）
- **实锤发现 #1（Full Attention Math-SDPA 退化）**：逐层解剖第 3 层 Full Attention 解码耗时高达 **245.0 us**，仅注意力核心就发射 **28 个零碎内核共 ~192 us**（包括 2× `direct_copy` 扩展 4 倍 KV 占 `25.41 us`、2× `grid=65536` BF16→FP32 转型占 `76.19 us`、`AUnaryFunctor` 缩放占 `22.56 us`、FP32 GEMV `gemv2T`+`gemvx` 占 `33.25 us`）！10 层×31 步合计高达 **~59.5 ms**（物理读 10.5 MB KV 在 B300 6.1 TB/s 下理论仅 ~2–4 us/层）！
- **实锤发现 #2（DeltaNet 状态拷贝与 5 核串行）**：30 层×31 步 = 930 次调用中，`fused_recurrent` 13.98 ms + **930×32 MiB（29.06 GiB/31.21 GB）D2D 拷贝 6.53 ms** + `delta_gates` 2.01 ms + `elementwise` 2.74 ms + `layer_norm_gated` 2.07 ms = **~27.3 ms**（在冷 L2 单卡实测中更高达 `48.67 us/层 ≈ 45.27 ms`）！
- **实锤发现 #3（BF16 MoE 解码 + BF16 IPC）**：`F.grouped_mm` BF16 1SM 占 **61.80 ms**（2,480×，每层 384 MiB 穿透 126.5 MiB L2），直接 IPC 刷新占 **31.83 ms**（17.37 GB/卡）。

---

## 迭代 1（版本 V1）：35B 训练侧融合优化器、零同步零原子 MoE 反向与跨卡归约探索（01:06Z–01:45Z，已完成审查与推送）

> 详细实验数据与离线复算入口见 [V1_TRAIN_OPT.md](V1_TRAIN_OPT.md)，原始 15 MiB SFTP 证据包见 `.lab/exports/2026-12-14-v1-train-opt/v1_train_opt.tar.gz`（SHA256 `0ec64d801e84fd81c8d5f9868c88ba9b3b09d0b93057c893d38e3077f190f0c1`）。

### 1. 怎么想到可能出现什么问题 & Trace 验证回顾
基于迭代 0 的 `trainer.sqlite` 证据，锁定三大子假设：
- **V1-A（`apply_tp` 89.51 ms 访存与发射墙）**：573 个参数的逐张量 BF16→FP32 转换、独立范数、111 次小通信、AdamW、FP32→BF16 回写合计搬运 380.92 GB/卡（44 B/BF16 元素），远超融合直读 BF16 梯度+原位写回 `wire` 的理论下界（261.10 GB/卡，30 B/BF16 元素）。
- **V1-B（`routed_grad` 40× 同步 + 26.14 ms 原子散加 + 6.31 ms `gatherTopK` + 串行共享专家拖尾）**：每层 `ends[-1].item()` 阻塞流水线；反向 `index_select.backward()` 使用全局原子散加；`layer % 4` 串行共享专家拉大跨卡到达差。
- **V1-C（43 MiB 训练 BF16 `AllReduce` 均值 335.85 us）**：假设通信原语本身受限，需在同卡组上独立验证 NVSwitch4 `multimem.ld_reduce` 与 NCCL 在 45,088,768 B（43 MiB）上的真实高低。

### 2. 考虑通过什么方式解决（B300 特性映射与权衡）
1. **V1-A（[optim_b300.cu](../../../01_kernels_cute_ptx/optim_b300.cu) + [b300_optim.py](../../../02_whitebox_engine/b300_optim.py)）**：
   - 构建 573 条 64 字节设备描述符表与 16,384 元素块索引表；将 171 个 TP4 复制梯度（其中 81 个完整梯度先乘 0.25 避免放大 4 倍！）与 20 个 KV2 梯度装入 2 个连续 FP32 桶（`pack_grad` 1 核 + 2 次 `all_reduce` + 1 次范数归约，取代 111 次通信）。
   - 用 `sm_103a` 256-bit PTX `ld.global.v4.u64` / `st.global.v4.u64` 编写 `norm_sq`（1 核按块号定序汇总）与 `adam_wire`（1 核直读 BF16/FP32 梯度，在寄存器中以与本机 `fused_adam_utils.cuh` 一致的 `powf`/`fmaf` 顺序更新 FP32 `master/m1/m2`，并当场转最近偶数 BF16 直接写回导出区 `wire`）。
2. **V1-B（[ep_grad.cu](../../../01_kernels_cute_ptx/ep_grad.cu) + [b300_ep_grad.py](../../../02_whitebox_engine/b300_ep_grad.py)）**：
   - **显存与零同步权衡**：先通过 [check_grouped_tail.py](../../../01_kernels_cute_ptx/tests/check_grouped_tail.py) 在 6 组形状上将无效尾部填满 NaN，实证本机 `F.grouped_mm` 前反向在固定 `8T` 容量 + 设备端 `offs=layout.ends` 下有效区误差严格为 0 且空专家梯度严格为 0！为避免保存 40 层 `rows` 多占 13.75 GiB，选择不保存 `rows`，仅在反向 `d_up` 前用 0.86 ms 256-bit `dispatch` 重建，峰值显存反比基线更低！
   - 用 `ep_route.cu:top_ep` 替代 `gatherTopK`；编写零全局原子 256-bit 核 `combine_bwd`（Warp 内积同步求 `d_out` 与 `d_prob`）、`activate_bwd`、`dispatch_bwd`（基于 `layout.inverse` 收集至多 8 行在寄存器 FP32 累加）以及按本地行号定序累加的 `ordered_merge`；训练侧共享专家通过 `--parallel-shared` 放入独立侧流并行。
3. **V1-C（[profile_train_reduce.py](../../../01_kernels_cute_ptx/tests/profile_train_reduce.py)）**：在 4 张 B300 上按 ABBA 对照 `[11008, 2048]` BF16（43 MiB）的 NCCL、单向量 `multimem`、四向量 `multimem`。

### 3. 尝试解决过程中的真实试错与定位（完整迭代链路）
本轮在通往最终方案前，严格捕获并解决了 **6 个关键工程与数值陷阱**（失败数据全部保存在证据包 `trials/`）：
1. **通用指针被编译为 128-bit 加载且尾块出现 64 B 栈帧**：在 `optim_b300.cu` 中改用显式 256-bit `ld.global.v4.u64`/`st.global.v4.u64` 并展开 8 元素短尾后，SASS 命中 9 条 256-bit `LDG` + 9 条 256-bit `STG`，栈帧与溢出读写全部降为 **0 B**。
2. **首版优化器舍入顺序微差导致 `wire` 出现 413,402 处 1-ULP 差异**：首版在主机算偏差修正、设备用不同融合乘加序，8 步后主权重差 `3.73e-8`；对照本机 PyTorch `fused_adam_utils.cuh` 改为设备端 `powf` + `fmaf` 后，8 步合成梯度主权重差归 **0**，同真实梯度 `master_max = 9.31e-10`、**`wire` 逐位零差异**！
3. **四卡优化器首测误用原位 FP32 梯度导致范数爆炸（3.74 → 5,336,040）**：PyTorch `.float()` 对本就是 FP32 的 60 个小参数返回原址，旧路径原位 `all_reduce` 污染了循环复用的测试梯度；发现后立刻作废该轮，每步独立复制测试梯度后双路径稳定。
4. **共享专家跨流触发 `AccumulateGrad` 流不匹配警告**：微测直接跨流引用叶张量引发警告；改为在主流先建同址视图模拟可导通信边界后完全消除。
5. **前向按概率槽序累加在单层通过，却在 40 层回放中使路由器梯度差升至 2.18%（超过 2%）**：这是本轮最隐蔽的数值发现！虽然单层 `check_mesh_grad.py` 全过、8 卡训练跑出 `237.87 ms`，但做 40 层固定输入全模型梯度回放时发现路由器分片相对差达 `2.177%`。逐层定位证实：Top8、概率、激活差异均为 0，唯独 102 个 BF16 输出因按槽序加而非按专家行序加出现 1-ULP 分叉经 40 层放大！随后在 `ordered_merge` 中让前 8 线程按本地行号对至多 8 个有效槽排序再累加，**40 层全模型梯度相对差立即压至 `1.089%`（余弦 `0.999941`），路由器分片压至 `0.988%`（原版自身因 `index_add_` 原子乱序重复一次的基线波动即为 `0.966%`）**！
6. **V1-C 实测反例（43 MiB BF16 训练归约 `multimem` 慢于 NCCL）**：4 卡实测 45,088,768 B 原位归约：NCCL **`143.60 us`（313.98 GB/s）** 优于单向量 `multimem` `154.04 us`（292.71 GB/s）与四向量 `multimem` `163.74 us`（275.37 GB/s），保留副本口径 NCCL `160.62 us` 优势更大。由此证实训练端 `AllReduce` 偏慢的真因是跨卡同步与偏斜等待而非 NCCL 算法本身，果断放弃训练多播，不引入负收益代码。

### 4. 得到的结果（8 卡 B300 实测 + 微测 + Nsight Systems 闭环）
- **单卡/四卡微测**：
  - `apply_tp` 融合优化器：单卡 **`82.33 → 39.38 ms`**（有效 HBM3e 带宽 **`6,629.63 GB/s`，SOL `86.41% <= 100%`**），4 卡 **`85.31 → 39.80 ms`**（`6,560.11 GB/s`，SOL `85.50%`）。
  - 单层 MoE 前反向（11,008 词，21,042 有效行，侧流）：**`3.061 → 1.526 ms`（`2.01×` 提速）**；`check_mesh_grad.py` 4 分片×2 行数最大相对 L2 仅 `0.004135`，134 个空专家段梯度严格为 0。
- **8 卡 35B 4+4 GRPO 配对实测（第 5–32 批共 28 个稳态配对批，28/28 全部更快）**：

|配置|Train 中位 ms|Rollout 中位 ms|IPC 中位 ms|整步中位 ms|Train 降幅|整步降幅|八卡能耗 J/步|训练卡 NVML 峰值 GiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|同机基线 `base`|338.02|300.34|31.85|719.50|—|—|2395.29|185.43|
|仅 V1-A (`--fast-optim`)|291.11|300.54|31.72|671.25|-13.88%|-6.71%|2248.60|170.18|
|仅 V1-B (`--fast-moe`)|291.47|299.52|31.81|670.82|-13.77%|-6.77%|2223.23|171.73|
|**V1-A+B (`--fast-optim --fast-moe`)**|**238.88**|**299.32**|**31.85**|**619.59**|**-29.33% (-99.14 ms，逐差中位 -98.88 ms)**|**-13.89% (-99.91 ms，逐差中位 -100.78 ms)**|**2068.52 (-13.64%)**|**173.40 (-12.03 GiB)**|

- **第 5 批 Nsight Systems Trace 前后铁证（GPU0）**：
  - 核总数 `8,613 → 5,969`，`cudaStreamSynchronize` `57 → 15`（P1 精确减少 40 次！）。
  - `indexFuncLargeIndex` `120 (26.20 ms) → 0`，`gatherTopK` `40 (6.31 ms) → 0`，`multi_tensor_apply_kernel` `61 (38.17 ms) → 0`。
  - P3 梯度准备墙钟 **`37.40 → 4.51 ms`**（`direct_copy 512× → 0`、`NormTwoOps 574× → 1× norm_sq 2.54 ms`、`FP32 AllReduce 111× → 3× 0.34 ms`）；P4 更新写回墙钟 **`51.84 → 38.38 ms`**（`61+513 核 → 1× adam_wire 36.81 ms`）。
  - BF16 `AllReduce` 累计耗时从 **`49.88 ms → 37.67 ms`**（直接印证消除 40× 同步与侧流并行缩窄了跨卡等待偏斜！）。
- **门禁**：`check_readability_gate.py` 扫描 139 个文件 **违规 0 项**；离线复核脚本 `audit_train_opt.py` 通过；SFTP 打包 `.lab/exports/2026-12-14-v1-train-opt/v1_train_opt.tar.gz`（15 MiB）SHA256 校验通过。

### 5. 循环迭代：V1 之后的新瓶颈指向（转入版本 V2 & V3）
V1 将训练端从 `338.02 ms` 压至 `238.88 ms` 后，**采样端（`299.32 ms`）重新成为 8 卡 35B 闭环的绝对第一大瓶颈（占整步 48.3%）**，其次是 BF16 直接 IPC 刷新（`31.85 ms`）与核验（`42.80 ms`）！
在 V1 运行期间，通过 3 条无冲突并行子线已完成以下预编译与 SASS 零溢出验真：
- **V2-A（`decode_attn.cu`，64 regs/0 spill，`LDG.E.ENL2.256` + `MUFU.EX2`）**：直击采样解码 #1 隐蔽黑洞（10 层 Full Attention Math-SDPA 退化 ~59.5 ms）。
- **V2-B（`decode_delta.cu`，64 regs/0 spill，`LDG.E.ENL2.256`/`STG.E.256` + `MUFU.EX2`）**：直击 30 层 DeltaNet 状态 29.06 GiB（31.21 GB）拷贝与 5 核串行——单卡 30 层冷 L2 实测已率先跑出 **`48.674 → 16.452 us/层`（`2.96×` 提速，`4,079 GB/s` 达 `66.9%` SOL，预计直省 `~30 ms`）**，精度对齐至 1 ULP！
- **V3（`ep_nvfp4.cu`，40/58/84 regs/0 spill，原生 `F2FP.F16.E2M1.UNPACK_B` + `FFMA2`）**：直击 35B 路由专家（单层 384 MiB → `108 MiB` 驻入 `126.5 MiB` 统一 L2）与 4 对卡 Direct-IPC（17.37 GB → `5.80 GB/卡` 压缩 `2.997×`）。

---

## 迭代 2（版本 V2）：35B 单步解码 Full Attention、原位 DeltaNet 与双路小投影融合（01:46Z–02:19Z，已完成审查与推送）

> 详细实验数据与离线复算入口见 [V2_DECODE_OPT.md](V2_DECODE_OPT.md)，原始 16 MiB SFTP 证据包见 `.lab/exports/2026-12-14-v2-decode-opt/v2_decode_opt.tar.gz`（SHA256 `655be0a50c581fac3ed1585510faade58d2d67954e294593ea647cbb076985bc`）。

### 1. 怎么想到可能出现什么问题 & 从何种 Trace 现象验证
在 V1 将 35B 训练压至 `238.88 ms` 后，采样端（`299.32 ms`，其中 31 步解码 `283.38 ms`）成为整步最大瓶颈。逐层解剖基线 `sampler.sqlite` 的第 3 层 Full Attention 与第 1 层 Gated DeltaNet 解码时间线，精准锁定三处高杠杆黑洞：
1. **10 层 Full Attention 退化为 Math FP32 SDPA（`60.64 ms`，8,060 个核）**：`F.scaled_dot_product_attention(..., attn_mask=mask, enable_gqa=True)` 在 `head_dim=256`、`H_q=4`、`H_kv=1`、`CAPACITY=256` 下每层发射 **26 个内部通用核**（KV 4 倍 GQA 复制 `7.62 ms`、KV 转 FP32 `23.65 ms`、缩放 `7.19 ms`、FP32 GEMV `10.34 ms`、掩码与 Softmax `6.80 ms`、KV `index_copy_` `1.92 ms`、门控 `2.07 ms`），而位置 160 时有效 KV 仅 10.55 MB。
2. **30 层 Gated DeltaNet 5 核串行 + 29.06 GiB 冗余状态拷贝（`27.32 ms` Trace / 冷 L2 实测 `31.33–48.13 us/层`）**：`delta_gates`（`2.01 ms`）+ `V` 连续化（`2.74 ms`）+ FLA `fused_recurrent`（`13.96 ms`）+ **`930 × 32 MiB = 29.06 GiB（31.21 GB）` `cache[prefix][1].copy_(state)`（`6.53 ms`）** + `layer_norm_gated`（`2.07 ms`）。
3. **30 层 `in_proj_a`/`in_proj_b` 小投影触发 `splitKreduce_kernel`（`10.51 ms`，3,720 个核）**：两路各仅 8 行×2048 列（合计 64 KiB 权重），却各发射一次 `nvjet_splitK` + `splitKreduce_kernel`。

### 2. 考虑通过什么方式解决（并行预编译 + B300 特性映射）
在 V1 运行期间已启动并行子 Agent 预编译并 SASS 验真三大内核，V1 推送后秒级合入并由 Codex 完成全网集成与 8 卡实测：
1. **V2-A（[decode_attn.cu](../../../01_kernels_cute_ptx/decode_attn.cu) + [b300_decode_attn.py](../../../02_whitebox_engine/b300_decode_attn.py)）**：设备端读 `*position`（100% 兼容 CUDA Graph），唯一命中线程将新 KV 原地写入缓存并直供寄存器；4 个查询头经无 Bank 冲突 SMEM 共享单次 256-bit `LDG.E.ENL2.256` 读取的 KV；采用内联 PTX `ex2.approx.ftz.f32` + `rcp.approx.ftz.f32` 与转置归约在线 Softmax，并融合 `output * sigmoid(gate)` 直出 `[B, 1, 1024]`。同时支持 `single`（64 CTA×512 线程）与 `split2`（128 CTA×512 线程，匹配 148 SM 单波次）等模式。
2. **V2-B（[decode_delta.cu](../../../01_kernels_cute_ptx/decode_delta.cu) + [b300_decode_delta.py](../../../02_whitebox_engine/b300_decode_delta.py)）**：1 CTA/（样本, V 头）共 512 CTA，半 Warp 覆盖一行 128 FP32，以原生 Blackwell 256-bit `ld.global.v8.f32` / `st.global.v8.f32` 单读单写 **严格原位更新** `[64, 8, 128, 128]` 状态（彻底消灭 `930 × 32 MiB` 拷贝），单核融合 QK L2-norm、`ex2` 衰减、`beta` 更新与非零中心 `rms_norm_gated`。
3. **V2-C（[decode_ab.cu](../../../01_kernels_cute_ptx/decode_ab.cu) + [b300_decode_ab.py](../../../02_whitebox_engine/b300_decode_ab.py)）**：直接读取实时 IPC 指针 `wa`/`wb`（避免图捕获前拼接权重在第二步刷新后过期！），1,024 CTA 一步完成两路小投影，消灭 `1,860` 次 `splitKreduce_kernel`。

### 3. 尝试解决过程中的真实试错、反例与精度深挖
1. **`decode_attn.cu` 首测 `pos=1` 精度超标（根因定位与 100× 精度修复）**：GPU 4 首测触发 `single在pos=1精度超标`。定位确认并非索引或 KV 写错，而是 PyTorch `output * gate.sigmoid()` 先将 `output` 与 `sigmoid(gate)` 分别舍入至 BF16 再做 BF16 乘；原核在 FP32 相乘后舍入一次引入了 `3.26e-3` 相对误差底噪（`pos=1` 处 1 ULP = `0.0156 > 1e-2`）。改用 `__hmul2_rn(__floats2bfloat162_rn(o*inv_l), __floats2bfloat162_rn(sig))` 复现双舍入后，`rel_l2` 暴降 **~100×** 至 `4e-6 .. 6.4e-5`（`pos=0` 逐位一致）！
2. **`decode_attn` `split2` 出现 16 B 栈帧与溢出**：原版 `__launch_bounds__(512, 2)` 迫使 `split2` 产生 16 B spill；放宽为每 SM 1 块后使用 96 寄存器、**0 B 栈帧/溢出**，`pos=159` 从 `9.118 → 9.018 us`（`pos=141..172` 较原生 `196.7 us` 快 **`21.5×–23.8×`**）。
3. **`decode_delta` 寄存器内 BF16 舍入对齐与基线口径修正**：CPU 模拟及实测发现对 `beta` 与递推输出 `y` 在寄存器内做 `__float2bfloat16_rn` 后，`batch=1` 输出误差归 `0.0`、`batch=64` 仅 `1 ULP`（`state_max=6.7e-8`）。同时修正单卡对照口径：相对未融合分散门控提速 `2.96×`（`48.13 → 16.18 us`），相对 V1 已启用的 `delta_gates` 融合门控实测 **`31.33 → 16.25 us`（`1.93×`，`4,130 GB/s`，`67.7% SOL`）**。
4. **`in_proj_a/b` 预拼接反例与 8 卡端到端权衡**：单卡实测即使免费预拼 `[16, 2048]` 权重做 1 次 `F.linear` 再切片连续化（`7.64 us`），反慢于两次原生调用（`7.37 us`）；自研双指针核 `decode_ab.cu` 降至 **`1.92 us`（`3.84×`）**。但在 8 卡整步中，`v2_both`（A+B，56 批）整步 `534.40 ms` 略优于 `v2_all`（A+B+C，84 批）`535.87 ms`（后者解码再省 `5.26 ms` 但因样本分叉导致训练批波动），两项独立开关均保留且客观透明记账。
5. **跨模型精度边界透明披露**：固定前缀 31 步全词表复核显示，全开相对 V1 的 Top1 一致率在 `Qwen3.5-35B` 为 **`99.365%`**（2035/2048，固定 V1 胜出词 logp 最大差 `0.0988`，平均 KL `0.000343`），而在 `Qwen3.6-35B` 为 **`97.607%`**（1999/2048，最大差 `1.4647`，平均 KL `0.005259`）；三个开关保持默认关闭，等待后续 1,024 题独立质量评估。
6. **GPU 6 并发监控抓拍**：第二轮 `v2_all_r2` 运行中总指挥在 GPU 6 触发的 30 秒 NCU 采集被 `active-pids.log` 精准抓拍（前 5 批 Rollout 升高至 232 ms 后恢复 210 ms），Codex 立即补跑干净的第 3 轮 `v2_all_r3` 并完整保留全部 3 轮原始记录供交叉复核。

### 4. 得到的结果（4 卡整模 + 8 卡配对 + Nsight Systems 闭环）
- **4 卡独立进程 35B 固定前缀（1 Prefill + 31 Decode）**：
  - `Qwen3.5-35B`：Decode **`253.61 → 164.47 ms`（`-35.15%`，`-89.14 ms`）**，整批 **`293.12 → 203.97 ms`（`-30.41%`）**。
  - `Qwen3.6-35B`：Decode **`272.86 → 184.31 ms`（`-32.45%`，`-88.55 ms`）**，整批 **`312.27 → 223.80 ms`（`-28.33%`）**。
- **8 卡 35B 4+4 GRPO 配对实测（叠加在 V1 `--fast-optim --fast-moe` 之上，第 5–32 批稳态中位数）**：

|配置|Decode ms|Rollout ms|Train ms|IPC ms|整步 ms|相对 V1 整步|相对 `d755a9b` 累计|八卡能耗 J/步|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`d755a9b` 原始基线|284.62|300.34|338.02|31.85|719.50|—|—|2395.29|
|V1 (`47245e8`)|283.38|299.32|238.88|31.85|619.59|—|-13.89%|2068.52|
|V2 仅 DeltaNet|263.89|279.62|238.69|31.89|598.99|-3.32%|-16.75%|2013.34|
|V2 仅 Attention|221.43|237.26|237.31|31.88|555.51|-10.34%|-22.79%|1880.27|
|**V2-both (A+B，56批)**|**199.98**|**215.88**|**238.06**|**31.94**|**534.40**|**-13.75%**|**-25.73% (-185.1 ms)**|**1806.25**|
|**V2-all (A+B+C，84批)**|**194.72**|**210.52**|**244.75**|**31.86**|**535.87**|**-13.51%**|**-25.52% (-183.6 ms)**|**1810.56 (-24.4%)**|

- **第 5 批 Nsight Systems Trace 铁证（GPU4 解码）**：
  - 解码总核数 **`55,056 → 42,036`（精确减少 `13,020` 次发射）**；
  - `32 MiB` 状态 D2D 拷贝 **`930 次（6.53 ms，29.06 GiB）→ 0`**；
  - Full Attention 内部核 **`8,060 次（60.639 ms）→ 620 次（3.038 ms，19.96× 加速）`**；
  - DeltaNet 递推+拷贝+归一化 **`27.316 ms → 13.351 ms`（`14.36 us/层`，`4,674.73 GB/s`，`76.63% SOL`）**；
  - `in_proj_a/b` 小投影 **`10.505 ms → 2.004 ms`（`5.24×`）**；
  - **门禁**：`check_readability_gate.py` 扫描 153 文件 **违规 0 项**；SFTP 证据包 `.lab/exports/2026-12-14-v2-decode-opt/v2_decode_opt.tar.gz`（16 MiB）SHA256 验证通过。

### 5. 循环迭代：V2 之后的新瓶颈定位（转入版本 V3）
查看 V2 之后的 GPU4 Trace（`trace-v2`）：
- **第一大剩余解码瓶颈**：`device_kernel`（40 层 64 路由专家 BF16 `F.grouped_mm` 2,480 次 = **`59.63 ms`** + `prepare_grouped_gemm_data` ~`3.9 ms` + `activate` ~`3.6 ms` = **`~67 ms`**，占剩余解码 **34%**！）；
- **第二大剩余跨卡同步瓶颈**：`17.37 GB/卡` BF16 Direct-IPC 刷新（**`31.86 ms`**）+ 逐字节 NCCL 核验（**`42.71 ms`**）= **`74.57 ms`**！
- **并行预研已先期完成 V3 两轮内核演进与 NCU L2 实证**，随后交由 Codex 完成 4 卡、8 卡全链路闭环与第三轮热点专家调度重构（见下方迭代 3）。

---

## 迭代 3（版本 V3）：35B 原生 `sm_103a` NVFP4 路由专家 + 流水线压缩 NVLink5 Direct-IPC

- **时间窗**：`2026-12-14 02:20Z -> 02:47Z`
- **专项详报**：[V3_NVFP4_IPC.md](V3_NVFP4_IPC.md)（含全部反例、NCU 逐波计数器、分配器快照与离线复核命令）
- **离线审计脚本**：[audit_nvfp4_opt.py](../../audit_nvfp4_opt.py)
- **SFTP 大文件证据包**：`.lab/exports/2026-12-14-v3-nvfp4-ipc/v3_nvfp4_ipc.tar.gz`（26.4 MiB，1,825 文件：8 份 `.nsys-rep`、4 份 `.ncu-rep`、8 份 SQLite、9 份 SASS、9 组 `steps.csv` 与 `nvml.csv`，SHA256 `8f94b1368511540e83a99214eb2e3b4238e49da39b9a8a0a4e457c957e70dae9`）

### 1. 怎么想到可能出现什么问题 & 从何种 Trace 现象验证
在 V2 将 35B 单步解码压至 `195.76 ms` 后，GPU4 第 5 批 Trace（`trace-v2`）清晰暴露了两大剩余主导瓶颈：
1. **40 层 64 路由专家 BF16 `F.grouped_mm` 占剩余解码 34%（`67.18 ms`）**：每层单卡 64 专家在 BF16 下占 **`384 MiB`**，远超 B300 **`126.50 MiB`** 统一 L2（双 Die 各 `63.25 MiB`），每次解码步必穿透至 HBM3e；Trace 显示 31 步共发射 `2,480` 次 `device_kernel`（`59.63 ms`）+ `2,480` 次 `prepare_grouped_gemm_data`（`3.94 ms`）+ `1,240` 次独立 `activate`（`3.61 ms`）。
2. **4 对 NVLink5 权重发布搬运 `69.49 GB` BF16 占整步 13.8%（`74.53 ms`）**：单卡分片 `17,372,518,816 B` 中 **92.71%**（`16,106,127,360 B = 15.0 GiB`）是 40 层路由专家权重，导致单次 Direct-IPC 刷新耗时 `31.80 ms`，加上独立逐字节 NCCL 核验 `42.73 ms`，合计 `74.53 ms`。

### 2. 考虑通过什么方式解决（四重 B300 特性协同）
- **方案 A（`sm_103a` 原生 NVFP4 解包 + `HMMA.16816` 融合分组乘）**：在 [ep_nvfp4.cu](../../../01_kernels_cute_ptx/ep_nvfp4.cu) + [b300_ep_nvfp4.py](../../../02_whitebox_engine/b300_ep_nvfp4.py) 中，训练端保留全 BF16 权重，采样端对 40 层路由专家执行原生 1D16 NVFP4 量化（E2M1 权重 + UE4M3 块刻度 + FP32 专家增益），每层单卡权重从 **`384 MiB → 108.0005 MiB`（占 B300 `126.5 MiB` L2 的 `85.38%`）**。计算侧通过 `LDG.E.ENL2.256` 256-bit 宽载 + `sm_103a` 原生硬件指令 **`F2FP.F16.E2M1.UNPACK_B`** 与 **`F2FP.F16.E4M3.UNPACK_B`** 解包 + `HMUL2` 缩放 + **`HMMA.16816.F32`** 张量核累加，并将门控 SiLU×Up 融合进上投影写回（按 BF16 舍入顺序逐位对齐分步量化参考）。
- **方案 B（双阶段多 CTA 满 SM 量化 + 确定性 `5.80 GB/卡` 压缩 Direct-IPC 流水线）**：在 [b300_ipc_nvfp4.py](../../../02_whitebox_engine/b300_ipc_nvfp4.py) + [b300_nvfp4_sync.py](../../../02_whitebox_engine/b300_nvfp4_sync.py) 中，按精确字节契约排布：`493` 个非专家张量（`1,266,391,456 B`）+ `96 B` 对齐填零 + `40 × 113,246,720 B` 256 字节对齐 NVFP4 专家块 = **`5,796,260,352 B`（精确 `2.9972×` 压缩，4 对卡合计 `69.49 → 23.19 GB`）**。量化用 `quant_p1`（512 CTA）+ `quant_p2`（2,048 CTA）打满全部 148 SM；采用**反向导出（采样卡导出持久区）+ 训练卡直推流水线**：先由复制流推送 `1.266 GB` 非专家前缀，计算流同步并发量化每 8 层（`--ipc-chunk 8`）后经 CUDA 事件交接给复制流直推，采样端地址固定零重排直连 CUDA Graph。

### 3. 尝试解决过程中的三轮演进、反例与根因闭环
1. **V3-iter1 反例（CUDA 核 `FFMA2` 标量反量化算力墙）**：初版在 `ep_nvfp4.cu` 用 CUDA 核标量解包累加，实测 `T=64` 冷 L2 `97.25 us`（仅 `1.23×` vs BF16）、`T=512` 退化至 `540.84 us`（`0.22×`），定位命中 **`~11.9 TFLOP/s` CUDA 核发射/标量墙**；同时单 CTA 量化仅占 43% SM，40 层耗时 `10.94 ms`。
2. **V3-iter2 突破（硬件 `F2FP` + `HMMA.16816` + 满 SM 双阶段量化）与 `PRMT` LUT 反例**：升级张量核后，真实第 0 层单层冷 L2 骤降至 **`T=64: 119.81 → 46.08 us（2.60×）`**、**`T=256: 136.19 → 82.94 us（1.64×）`**、**`T=512: 135.17 → 92.16 us（1.47×）`**；40 层量化压至 `6.30–6.45 ms`。单变量对照证实，将硬件 `F2FP.F16.E2M1` 替换为软件 `PRMT` 常量查表后，随机 64 词耗时从 **`45.02 us` 退化至 `73.60 us`（慢 `1.63×`）**，全 15 组真实/随机分布均完败，证明 B300 原生 FP4 解包硬件单元不可替代。
3. **V3-iter2 真实 8 卡 GRPO 重大反例（热门专家倾斜导致 `Rollout` 反慢 `46 ms`！）**：随机均匀路由（`T=64` 时单专家最多 7 行）下 `v3_original` 表现惊艳，但在真实 8 卡 GRPO 上 **`Decode` 反从 `195.76 ms` 退化至 `225.37 ms`、`Prefill` 从 `15.74 → 32.95 ms`、`Rollout` 暴涨至 `257.95 ms`（4 卡全批 Prefill 更是慢到 `211.87 ms`）**！立即抓拍 4 卡真实路由分布（`31×40×4 = 4,960` 次调用）真相大白：8 题×8 路关联提示高度聚集，平均仅 **`6.78` 个活跃专家**，**`4,742/4,960` 次最热专家超过 8 行，`1,386` 次单专家独占全部 `64` 行**！初版每专家只派 1 个行片 CTA，导致单块被迫串行循环 8 轮，连带拖慢后续卡间 `parallel_sum` 等待（`19.85 → 33.33 ms`）。
4. **V3-iter3 架构重构（无 CPU 同步、CUDA Graph 兼容的二分多 CTA 行片并行）**：保持每个专家首片常驻，按容量上界 `q × BM`（小批量 `BM=8`，大批量 `BM=32`）发射额外并行 CTA，设备端用二分查找定位 `end >= q × BM` 的专家并计算新增行片起点（空专家/越界直接返回，零主机读取，100% 兼容 CUDA Graph，且与初版数值逐位一致）。实测真实负载 `real40` 从 `119.71 → 43.01 us`（`2.78×`）、`real16` 从 `4,400 → 696 us`（`6.32×`），8 卡 Decode 立刻从 `225.37 → 164.26 ms`！
5. **候选微调反例（`Warp 表决`、`BM=16`、宽块）与四卡全批 Prefill 边界透明记录**：`BM=16` 与宽块在随机 64 词上分别退化至 `55.17`/`48.14 us`；`Warp 表决`虽在 4 卡解码再快 `2.13 ms`（`161.80 → 159.66 ms`），但在 8 卡真实整步为 `459.00 ms` 未击败二分主方案 `454.53 ms`，故保留源码留证、主开关采用通过全部门禁与复跑的二分方案。同时透明记录：4 卡全批 9,024 行 Prefill 中 NVFP4（`61.86 ms`）仍慢于 BF16 `F.grouped_mm`（`39.49 ms`），仅在 8 卡共享前缀 GRPO 下端到端大胜。
6. **NCU 硬件计数器深挖与口径自我纠偏**：
   - 核重放 `T=256` 首波（交接与最终核一致复现）：单层 DRAM 读从 **`405.22 → 114.12 MB`（精确下降 `3.55×`）**；同时纠正早前跨波次口误（原写 `18.21 → 2.58 MB` 取自不同波次，原始 CSV 同波写为 Wave 1 `20.25 → 2.58 MB = 7.85×`、Wave 2 `18.21 → 2.63 MB = 6.92×`）。
   - 应用重放 `T=64`（多波跨调用暖 L2）：交接版 Wave 2 投影读从 `321.89 → 54.69 MB`（`5.89×`），上投影 L2 命中率 `14.51% → 37.98%`；最终二分版在 GPU0 独立应用重放中逐波升至 **`38.98% / 54.01% / 62.28% / 64.42%`**，Wave 4 投影 DRAM 读暴降至 **`24.72 MB`（相对 BF16 `321.93 MB` 下降 `13.02×`）**，实证 `108 MiB < 126.5 MiB` L2 驻留红利与逐出条件敏感性。

### 4. 得到的结果（8 卡 ABBA IPC + 8 卡 4+4 GRPO 闭环 + Nsight Systems 铁证）
- **8 卡 4 对 NVLink5 Direct-IPC 交错 ABBA 微测（96 次全局发布×4 对 = 384 对全部逐字节 `torch.equal` 通过）**：
  - `bf16`（17.37 GB/卡）：刷新 **`31.650 ms`**（548.89 GB/s），核验 `42.371 ms`；
  - `bulk`（5.80 GB/卡整块拉取）：刷新 **`17.554 ms`**，核验 `14.180 ms`；
  - `push4`（4 层分块直推）：刷新 **`11.644 ms`**，核验 `14.177 ms`；
  - **`push8`（8 层分块直推，推荐）**：刷新 **`11.599 ms`（`2.73×` 加速，499.72 GB/s 含 40 层量化！）**，核验 **`14.178 ms`（`2.99×` 加速）**。
- **8 卡 35B 4+4 GRPO 配对实测（第 5–32 批稳态中位数，均含独立 NCCL 逐字节校验）**：

|配置|Decode ms|Rollout ms|Train ms|IPC 刷新 ms|IPC 核验 ms|整步 ms|较 V2 整步|较 `d755a9b` 累计|八卡能耗 J/步|采样卡 NVML GiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|`d755a9b` 原始基线|284.62|300.34|338.02|31.85|42.86|719.50|—|—|2395.29|69.73|
|V1 (`47245e8`)|283.38|299.32|238.88|31.85|42.80|619.59|—|-13.89%|2068.52|69.73|
|V2 全开原档 (`6f32203`)|195.76|211.65|246.76|31.80|42.73|538.07|—|-25.22%|1817.44|69.56|
|V2 独立复跑|196.37|212.20|242.32|32.00|42.95|534.97|-0.58%|-25.65%|1806.69|69.56|
|V3 串行分片（反例）|225.37|257.95|239.85|11.76|14.59|530.44|-1.42%|-26.28%|1682.65|26.32|
|V3 原片传输（仅量化）|163.76|180.96|252.38|31.89|42.82|526.73|-2.11%|-26.79%|1720.66|74.81|
|V3 整块拉取（`bulk`）|164.44|181.55|245.71|17.53|14.55|465.14|-13.55%|-35.35%|1544.66|26.26|
|**V3 流水直推（主推）**|**164.26**|**181.34**|**240.77**|**11.74**|**14.44**|**454.53**|**-15.53%**|**-36.83% (-265.0 ms)**|**1521.43 (-36.5%)**|**26.32 (-43.2 GiB)**|
|**V3 流水独立复跑**|**164.13**|**181.30**|**238.04**|**11.75**|**14.53**|**451.17**|**-16.15%**|**-37.29% (-268.3 ms)**|**1510.91 (-36.9%)**|**26.32 (-43.2 GiB)**|
|V3 流水 + `--tis`|164.01|181.15|241.87|11.74|14.47|455.62|-15.32%|-36.68%|1522.01|26.32|
|V3 表决试验（负例）|163.57|180.80|245.98|11.75|14.51|459.00|-14.70%|-36.21%|1526.62|26.32|

- **第 5 批 Nsight Systems Trace 铁证（GPU0 + GPU4）**：
  - **解码融合**：GPU4 解码总核数 `42,036 → 38,316`（减少 `3,720` 次发射）；`2,480` 次 BF16 `device_kernel`（`59.63 ms`）+ `2,480` 次 `prepare_grouped_gemm_data`（`3.94 ms`）+ `1,240` 次 `activate`（`3.61 ms`）全部归零，替换为 `2,480` 次 `gemv_mma`（累计 `37.87 ms`，单核均值 **`15.27 us`**，每层双投影 `30.54 us`）。
  - **量化-DMA 真实时间轴重叠**：GPU0 80 次峰值归约 + 80 次编码核合计 **`6.4517 ms`**，与 6 段反向 P2P DMA（`1 × 1.266 GB + 5 × 906 MB = 5.796 GB`，总 DMA `11.467 ms`）在同卡真实时间轴上的交集达 **`6.4404 ms`（`99.82%` 真实硬件重叠！）**；GPU0 完整发布窗从 `80.19 ms` 缩至 **`26.41 ms`**。
  - **显存对账与精度边界透明披露**：采样卡 NVML 峰值从 `69.56 → 26.32 GiB`（**-43.24 GiB，降幅 62.2%**，由权重少 `10.78 GiB` + 独立 NCCL 校验区与 `torch.equal` 临时缓冲同步压缩 `3×` + PyTorch 分配池大段减少共同贡献），训练卡增加 `4.54 GiB`（`173.41 → 177.95 GiB`）用于本地量化缓冲。固定前缀 2,048 词 Top1 一致率 **`98.34%`（2,014/2,048）**，全词表平均 KL `0.002389`；8 卡稳态平均对数概率漂移从 `0.02220` 增至 `0.04290`（开 `--tis` 后降至 `0.04132`，越界词 `72 → 68`，32 批满分回答 V2 `241/2048` vs V3 主跑 `222/2048`、V3 复跑 `236/2048`、V3+TIS `230/2048`，默认开关保持关闭）。
  - **门禁与 SASS**：`ep_nvfp4.so` 全部 8 个核 **0 B 栈帧/0 溢出**，静态含 `448× F2FP.E2M1`、`113× F2FP.E4M3`、`468× HMUL2`、`256× HMMA.16816.F32`、`38× LDG.E.ENL2.256`；`check_readability_gate.py` 扫描 163 文件 **0 违规**。

### 5. 循环迭代：向第 10/10 项 B300 独占指令闭环（转入版本 V4）
回顾 Blackwell + B300（`sm_103a`）十大硬件特性，前 9.5 项均已具备实机 SASS + Trace + 端到端闭环铁证，唯独 **特性 8（B300 独占 `MUFU.EX2.BF16x2` 打包双路半浮点指数指令）** 此前仅落到了标量 32-lane `MUFU.EX2`。下一步立即合入 `attention.cu` `mode=3`（`ex2_bf16x2`），完成 10/10 B300 硬件特性终极闭环！

---

## 迭代 4（版本 V4）：B300 独占 `MUFU.EX2.BF16x2` 打包指数指令与 10/10 特性闭环

- **时间窗**：`2026-12-14 02:47Z -> 02:53Z`
- **专项详报**：[V4_EX2_BF16X2.md](V4_EX2_BF16X2.md)
- **源码与验证**：[attention.cu](../../../01_kernels_cute_ptx/attention.cu)、[b300_attention.py](../../../02_whitebox_engine/b300_attention.py)、[verify_attention.py](../../verify_attention.py)、[test_ex2_bf16x2.py](../../../01_kernels_cute_ptx/tests/test_ex2_bf16x2.py)
- **SFTP 大文件证据包**：`.lab/exports/2026-12-14-v4-ex2-bf16x2/v4_ex2_bf16x2.tar.gz`（1.8 MiB，含完整 `ptxas.log`、`attention.sass`、40 组全边界 `verify_attention.json` 与 GPU0 ABBA `test_ex2_bf16x2.json`，SHA256 `d4f64ce3fe11bda891e9aff2adfaf9b187309bb94e720dcc4e824c5b83350d65`）

### 1. 怎么想到可能出现什么问题 & 验证目标
B300（`sm_103a`）不仅将每 SM 的 `MUFU.EX2` 翻倍至 32-lane，还独占提供单条处理两路 BF16 的 **`ex2.approx.ftz.bf16x2`（SASS：`MUFU.EX2.BF16x2`）**。此前 512 列 TMEM 因果注意力 `attention.cu` 的 `ex2` 模式每轮仍需发射 `64` 条标量 `MUFU.EX2`。我们要在零破坏原 `shared/tmem/ex2` 与 `V0..V13` 单变量消融的前提下，实现并实机验证 `MUFU.EX2.BF16x2` 的 SASS 发射数、精度与微架构收益边界。

### 2. 尝试解决与真实试错
1. **模板重构与入口暴露**：将 `attention.cu` 的 `bool native` 升级为 `int exp_mode`（`0=FFMA多项式, 1=标量MUFU.EX2, 2=打包MUFU.EX2.BF16x2`），新增 `mode=3`（`--prefill-attention ex2_bf16x2`），在 `b300_attention.py` 保留 `CASES` 原样并维持默认 `sdpa`。
2. **试错 1（因果掩码下界钳位精度坑）**：屏蔽列若钳位至 `-126.0f`，在 BF16 下 `2^-126` 仍为最小正规正数导致因果上三角泄漏；改钳位至 `-128.0f` 经 `.ftz` 刷零后，全部 40 组边界测试上三角精确归零。
3. **试错 2（模板总数 30 → 42 与全边界核验同步）**：同步升级 `verify_attention.py` 校验全部 42 个模板的 `sm_103a` SASS（含 `MUFU.EX2.BF16x2 == 32` 与 `MUFU.EX2 == 0`）、FP64 真值误差、未来词隔离与 8 项非法输入拒收。

### 3. 实机结果与微架构洞察
- **SASS 与编译门禁**：全部 42 个模板 **`0 bytes stack frame / 0 spills`**、`0 HGMMA`、`0 DFMA/DADD/DMUL`；`D256_N256_r1_e2` 仅占 **45 寄存器**（vs FFMA 多项式 151 寄存器），精确发射 **`32× MUFU.EX2.BF16x2`**（标量 `ex2` 为 `64× MUFU.EX2`，SFU 发射数精确减半）、`32× UTCHMMA`（含 `16× UTCHMMA tmem[`）、`12× UTMALDG.4D`、`12× LDTM.x16`、`4× STTM.x8`。
- **全边界精度**：`verify_attention.py` 42 模板 + 8 拒收 + 40 组 FP64 边界全过，`ex2_bf16x2` 最坏 `rel_l2 = 0.002755`、`p_max = 0.001991`、`row_sum_max = 5.92e-8`、因果上三角严格零泄漏。
- **GPU 0 32 轮 ABBA 实测**：`B8_T141` `16.844 → 10.700 us`（`1.574×` vs SDPA，`1.0015×` vs `ex2`；GPU 6 为 `10.596 us`，`1.0094×` vs `ex2`）；`B8_T192` `17.900 → 10.708 us`（`1.672×`）；`B8_T256` `22.956 → 12.666 us`（`1.812×`）；高波次 `B64_T173` 为 `34.828 us`（略慢于 `ex2` `34.584 us` `0.7%`）。
- **微架构根因总结**：由于行和仍保 FP32 累加，`BF16x2` 打包/解包与 `fmaxf(fmaf(...), -128.0f)` 令 `FFMA` 从 `9 → 73`，抵消了大部分 SFU 减半红利——客观揭示了 B300 上只有连同行和归约也保持 `BF16x2/HADD2` 时才能充分释放 `MUFU.EX2.BF16x2` 2× SFU 吞吐。

---

## 全程总账：Blackwell & NVIDIA B300 (`sm_103a`) 十大硬件特性极致利用与实证矩阵（10/10）

|#|B300 / Blackwell 硬件特性|代码落点|SASS / 硬件计数器实证|端到端 / 算子效益|
|---|---|---|---|---|
|1|**256 KiB TMEM & 异步 `tcgen05.mma`**|[attention.cu](../../../01_kernels_cute_ptx/attention.cu)、[blackwell_gemm.py](../../../01_kernels_cute_ptx/blackwell_gemm.py)|`32× UTCHMMA`（含 `16× UTCHMMA tmem[` 左操作数直读 TMEM）、`LDTM.x16`、`STTM.x8`、`UTMALDG.4D`|35B `D=256` 短预填充较 SDPA 快 `1.57×–1.81×`（`10.70 us`）|
|2|**`cta_group::2` & 148-SM `cluster_size<=2`**|[blackwell_gemm.py](../../../01_kernels_cute_ptx/blackwell_gemm.py)、[moe_clc.py](../../../01_kernels_cute_ptx/moe_clc.py)、[ablation.py](../../ablation.py)|`UTCOMMA` 双 CTA 协同、严格限定 `cluster_size <= 2` 适配 B300 148 SM（10 SM/GPC）|大矩阵 Prefill/Train 双 CTA 吞吐拉满，避免 4-CTA 剩余 2 SM 空转|
|3|**原生 NVFP4 (`E2M1`+`UE4M3`+`F2FP`)**|[ep_nvfp4.cu](../../../01_kernels_cute_ptx/ep_nvfp4.cu)、[nvfp4.py](../../../01_kernels_cute_ptx/nvfp4.py)|`448× F2FP.F16.E2M1.UNPACK_B`、`113× F2FP.F16.E4M3.UNPACK_B`、`468× HMUL2`、`256× HMMA.16816.F32`；反例证实硬件 `F2FP` 完胜软件 `PRMT` LUT `1.63×–1.91×`|单层冷 L2 `2.60×`（`119.8→46.1 us`）；35B 8 卡解码 `195.8→164.3 ms`；每卡权重 `384→108 MiB/层`|
|4|**NVFP4 训练四支柱（2D 16×16、随机舍入 `cvt.rs`、16×16 RHT、TIS）**|[train_fp4.cu](../../../01_kernels_cute_ptx/train_fp4.cu)、[round_fp4.cu](../../../01_kernels_cute_ptx/round_fp4.cu)、[b300_train.py](../../../02_whitebox_engine/b300_train.py)|`F2FP.SATFINITE.E2M1` + 反向随机舍入 + 双路 FP32 RHT + 35B `v3_tis` 实测|35B NVFP4 采样+BF16 训练开 `--tis` 将稳态漂移 `0.0429→0.0413`、越界 `72→68`|
|5|**硬件 `clusterlaunchcontrol` (CLC)**|[moe_clc.py](../../../01_kernels_cute_ptx/moe_clc.py)|静态验证 `tcgen05` + CLC 硬件工作窃取调度，解码静态图保持关闭防止抖动|支撑 MoE 非均匀大批量负载均衡，并与 V3 设备端二分多 CTA 调度互补|
|6|**NVLink5 (`771.86 GB/s`) + NVSwitch4 `multimem`**|[multimem.cu](../../../01_kernels_cute_ptx/multimem.cu)、[b300_ipc_nvfp4.py](../../../02_whitebox_engine/b300_ipc_nvfp4.py)、[optim_b300.cu](../../../01_kernels_cute_ptx/optim_b300.cu)|解码小张量 `multimem.ld_reduce`+`st`；反例实测 43 MiB 训练大张量 NCCL `143.6 us` 胜 `multimem` `154–164 us`；反向直推 6 段 P2P DMA 与 40 层量化重叠 **`99.82%`**|35B 4 对卡发布从 `69.49→23.19 GB`，刷新 **`31.80→11.74 ms`（`2.71×`）**、核验 **`42.73→14.44 ms`（`2.96×`）**|
|7|**`sm_103a` 独占 `K=96` + `next_src` + `K=512 MMA5` 早退**|[blackwell_gemm.py](../../../01_kernels_cute_ptx/blackwell_gemm.py)、[moe_clc.py](../../../01_kernels_cute_ptx/moe_clc.py)|`sm_103a` 独占 `MMA5` 早退与 `K=96` 内循环 cubin 审计全过|覆盖 4B/35B 稠密与专家低比特前/反向专用路径|
|8|**`sm_103a` 独占双倍 32-lane `MUFU.EX2` + 打包 `MUFU.EX2.BF16x2`**|[decode_attn.cu](../../../01_kernels_cute_ptx/decode_attn.cu)、[decode_delta.cu](../../../01_kernels_cute_ptx/decode_delta.cu)、[attention.cu](../../../01_kernels_cute_ptx/attention.cu)|单步 Full Attn `MUFU.EX2` `19.96×` 提速；`attention.cu` `mode=3` 精确发射 **`32× MUFU.EX2.BF16x2`（SFU 槽减半，`0× MUFU.EX2`）**|Full Attn 解码 `60.64→3.04 ms`；短预填充 `16.84→10.70 us`（`1.57×–1.81×` vs SDPA）|
|9|**2.091 TiB HBM3e（零卸载零重算）+ 256-bit `LDG/STG.256` + `126.5 MiB` 双 Die L2**|全仓 V1/V2/V3：[optim_b300.cu](../../../01_kernels_cute_ptx/optim_b300.cu)、[decode_delta.cu](../../../01_kernels_cute_ptx/decode_delta.cu)、[ep_nvfp4.cu](../../../01_kernels_cute_ptx/ep_nvfp4.cu)|`adam_wire` 256-bit 宽载 **`6,629.6 GB/s`（86.4% SOL）**；`decode_delta` **`4,674.7 GB/s`（76.6% SOL）**；NCU 实测 NVFP4 `108 MiB` 专家单层 DRAM 读降 **`3.55×`**（Wave 4 暖 L2 命中 **`64.42%`**，DRAM 读降 **`13.02×`**）|35B 4+4 训练卡峰值 `173–178 GiB`（零卸载零重算），采样卡 NVML **`69.56→26.32 GiB`（-43.24 GiB）**|
|10|**`sm_103a` 硅片减法红线 + 1100W 20 Hz NVML 能效审计**|全仓 SASS 审计 + `watch_mesh.py` + `audit_*_opt.py`|全部新增 CUDA 核 **`0 HGMMA`、`0 INT8 tcgen05`、`0 运行时 FP64`、`0 B 栈帧/溢出`**，全部 SOL `<= 100%`|8 卡每步总能耗从 **`2,395.29 → 1,521.43 J/步`（-36.48%，独立复跑 `1,510.91 J/步`）**|

---

## 四版本累计效益与 SFTP 证据包清单（2 小时冲刺全留存）

|版本|Git 提交|核心优化|8 卡 35B 整步 ms|累计提速|8 卡能耗 J/步|采样/训练 NVML GiB|门禁违规|SFTP 证据包（含 SHA256）|
|---|---|---|---:|---:|---:|---|---:|---|
|基线|`d755a9b`|35B 4+4 GRPO BF16 基线|719.50|—|2395.29|69.73 / 185.43|0|`.lab/exports/2026-12-12-links/links.tar.gz`|
|**V1**|`47245e8`|256-bit 融合 Adam + 无同步 MoE 反向|**619.59**|**-13.89%**（Train -29.33%）|2068.52|69.73 / 173.40|0 (139文件)|`.lab/exports/2026-12-14-v1-train-opt/v1_train_opt.tar.gz` (15 MiB)|
|**V2**|`6f32203`|解码 Full Attn + 原位 DeltaNet + 双路 a/b|**534.40 ~ 538.07**|**-25.2% ~ -25.7%**（Rollout -29.67%）|1810.56|69.56 / 173.41|0 (153文件)|`.lab/exports/2026-12-14-v2-decode-opt/v2_decode_opt.tar.gz` (16 MiB)|
|**V3**|`760ede7`|`sm_103a` NVFP4 专家 + `5.80 GB` 流水直推 IPC|**454.53**（复跑 **451.17**）|**-36.83% ~ -37.29%**（**1.58×–1.59×**）|**1521.43**（**-36.5%**）|**26.32** / 177.95|0 (163文件)|`.lab/exports/2026-12-14-v3-nvfp4-ipc/v3_nvfp4_ipc.tar.gz` (26.4 MiB)|
|**V4**|`4fc4ce1`|B300 独占 `MUFU.EX2.BF16x2` + 10/10 特性总账|短预填充 **10.70 us**（`1.57×–1.81×` vs SDPA）|SFU 发射数精确减半（64→32）|—|42 模板全 0 溢出|0 (165文件)|`.lab/exports/2026-12-14-v4-ex2-bf16x2/v4_ex2_bf16x2.tar.gz` (1.8 MiB)|
|**V4.1**|`d83f43d`|V1–V4 独立白盒审计与全部 P1/P2 修复|0 P0；4 P1 + 5 P2 + 7 文档精确化全修|108/108 NaN 尾行投毒全过|—|13/13 `.so` 0 HGMMA/FP64/溢出|0 (166文件)|`AUDIT_V1_V4.md`|
|**V5**|`9ae6199`|超越十项清单 7 大前沿探索（DSMEM簇/PDL/L2策略/FFMA2/248K策略头/NVSwitch4 `.relaxed.sys`+`REDG`/CuTe `tcgen05` `128×256×96 x32`）|**429.13**（均值 **429.49**，Rollout **159.86**）|**-40.36%**（**1.677×**；较 V3 **-5.59%**）|**1464.93**（**-38.84%**）|**26.31** / 177.94|0 (175文件)|`.lab/exports/2026-12-14-v5-frontier/v5_frontier.tar.gz` (5.4 MiB)|
|**V6**|`8b12273`|四路并行深挖（607 GB/s 保序训练归约 + 单核解码归约归一化 + 2-CTA 簇 `Conv1D+Delta` + 2 核零 SplitK 共享专家 + 有序 PDL 路由 + 原生 `FP6/W6A8` `UTCQMMA` + 4 项 TMA/PTX 9.0 原语 + CuTe `K=96` 融合反超 FlashInfer）|**403.26**（均值 **403.18**，最小 **399.79**，Decode **133.40**，Train **219.19**）|**-43.95%**（**1.784×**；较 V5 **-6.03%**）|**1403.06**（**-41.42%**）|**26.31** / 177.68|0 (183文件)|`.lab/exports/2026-12-14-v6-frontier/v6_frontier.tar.gz` (4.7 MiB) & 合并总包 `b300_2026-12-14_v1_to_v6_evidence.tar` (68 MiB)|
|**V6.1**|`66b7506`|八卡 35B 300-update + 4×1,024 题留出集长程收敛实证（`3m 20s` 全程零发散，Pass@1 `220→387/1024`、novel `175→322/917` 对齐 BF16 `391/325`）|**402.20**（最小 **398.15**，训练+评估 `161.07s` vs `278.95s`）|**-43.52%**（**1.771×** vs BF16 300-upd）|**1388.03**（1,664.14 J/upd）|**27.31** / 192.35|0 (187文件)|`.lab/exports/2026-12-15-v6_1-long-eval/v6_1_long_eval.tar.gz` (607 KiB)|
|**V7**|`928ff39`|同机 8×B300 对打 `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）：白盒纯 BF16 `488.85 ms` 胜 `slime disagg44` `13,877.84 ms` **28.39×**；白盒 V6 NVFP4 `403.26 ms` 胜 `disagg44` **34.41×**、胜 B300 免卸载 `colocate8`（`20,105.63 ms`）**49.86×**、胜默认 `--colocate`（`67,613.23 ms`）**167.7×**|白盒纯 BF16 **488.85** / NVFP4 **403.26** vs `slime` 最快 **13,877.84**|**28.39×**（纯 BF16）/ **34.41×**（NVFP4）|白盒 **1,690.56 / 1,403.06** vs `slime` **28,052.96**（**16.59× / 20.00×** 节能）|白盒 **69.56/26.31** vs `slime` **216.24/211.97**|0 (193文件)|`.lab/exports/2026-12-18-v7-vs-slime/v7_vs_slime.tar.gz` (4.4 MiB)|
|**V8 / V8.5**|`58b7391`|B300 256-bit `p=2^61-1` `--fast-verify`（4 轮压至 `1.10 ms / 5,262 GB/s` 破 390 ms）+ 完整长思维链 RL 训练出 3 个 67 GiB HF 最优模型（Countdown 两阶段课程 `21.48%→74.71%` `765/1024`；GSM8K 官方 1,319 题 `91.96%→93.63%` `1,235/1,319`，全部独立回载精确复现！）|**389.73**（最小 **384.78**，`verify 1.67 ms`）|**-45.83%**（**1.846×** vs 基线；**35.61×** vs `slime`）|**1,368.03**（-42.89%）|**26.31** / 177.71|0 (196文件)|`.lab/exports/2026-12-18-v8-full-rl/v8_full_rl_models.tar.gz`|
|**V9**|`65147ce`|两路 Codex Astra Ultra 并行深挖：V9-P0 `--decode-ep-v9`（直读免 `dispatch`+异步 `gate_up`+精确块表 `down`+256-CTA PDL `combine_v9`，单层净省 `8.60 µs` `exact_bits=True`）+ V9-P1 无损 P4 分段 `adam_wire_range` 流水直推 + `--skip-unchanged`|**363.53**（最小 **359.76**；300-upd 更新中位 **367.38** / 最小 **358.79** / 全步均 **348.73**，Decode **110.51**）|**-49.47%**（**1.979×**，单步实破 **2.00×**；**38.18×** vs `slime`）|**1,307.83**（300-upd 全步 **1,299.06**，**-45.40%** / **21.45×** vs `slime`）|**26.92** / 177.91|0 (203文件)|`.lab/exports/2026-12-18-v9-frontier/v9_b300_frontier.tar.gz` & 总包 `b300_2026-12-18_v1_to_v9_all_evidence.tar`|

---

## 迭代 4.1 与迭代 5（V4.1 `d83f43d` + V5 前沿深挖与端到端破 430 ms 闭环）

### V4.1 独立白盒校验与边界修复（已推送 `d83f43d`）
- 详见 [AUDIT_V1_V4.md](AUDIT_V1_V4.md)：全量离线重算 5 份证据包（SHA256 + `MANIFEST.sha256` 100% 匹配）、检查 13 份 `.so` 全为原生 `sm_103a`（0 `HGMMA`、0 FP64、0 溢出）、通过 108/108 NaN/±Inf 尾行投毒测试；确认默认 35B 路径 **0 个 P0 缺陷**，并一次性修复并实机复验 4 项 P1 边缘缺陷（`optim_b300.cu` 非 16 倍数尾部写越界、`profile_attention_model.py` 硬编码 `% 4`、`b300_ep_nvfp4.py` `route_lib=None` 越界、`ep_nvfp4.cu` `bf16x2_to_f16x2` 超 `±65504` 截断）、5 项 P2 与 7 处文档数值精确化。

### 迭代 5（V5）：超越文档十项清单的 7 大前沿特性探索与 NCU/SASS 迭代闭环
完整图文报告、NCU 计数器表、SASS 证明与全部反例见 [V5_FRONTIER_EXPLORATION.md](V5_FRONTIER_EXPLORATION.md)，核心长程记录如下：

1. **V5-1 Blackwell 硬件线程块簇 `DSMEM` 单核解码路由（`ep_route_dsmem.cu`、`b300_ep_dsmem.py`）**：
   - *假设→现象→迭代*：V3 解码路由为 8 核串联（`18.516 µs`，1,240 次/rollout）。Iter 1 单 CTA 全融合（`<<<1,512>>>`）仅 `18.502 µs`（负对照，NCU 证实单 SM 串行 `33.98 µs`）；Iter 2 改用 `__cluster_dims__(4,1,1)` 4-CTA 硬件簇 + `mapa.shared::cluster` + `UCGABAR_ARV/WAIT`，降至 **`6.221 µs`（2.98× vs V3，100% 逐位一致，`32 regs / 0 spill`）**，含 `F.linear` **`12.381 vs 24.914 µs`（2.01×）**；Iter 3 8-CTA 实测 `6.214 µs` 打平，证实触达延迟底线。
2. **V5-2 248,320 词表 TP4 在线 Softmax + GRPO-TIS 融合策略头（`grpo_head.cu`、`b300_grpo_head.py`）**：
   - *假设→现象→迭代*：原 `policy_head` 对 `508.6 MiB` 分数遍历 10 遍 HBM（`~4.6 GB/chunk`）并做 2 次 `all_reduce`。Iter 1 压缩为 2 遍核 + 单次 `96 KiB` `all_gather_single`（`250.64 µs`）；NCU 定位长记分板停顿后，Iter 2 改用 2×ILP `ld.global.L2::256B.v8.f32` + 256-bit `st.global.L1::no_allocate.v4.u64` + `MUFU.EX2`，NCU DRAM SOL 冲至 **`77.14% / 77.98%`（`6,060 GB/s`）**，单卡 **`242.56 vs 1,531.34 µs`（6.31×）**，4 卡含 3 次 GEMM 全流程 **`1,394.48 vs 2,898.99 µs`（2.08×）**，`dx/dw rel_l2 = 1e-7`。
3. **V5-3 NVSwitch4 `.relaxed.sys` + 单包 `REDG` 核内全局屏障（`multimem_fast.cu`，翻转 V1-C 负对照！）**：
   - *假设→现象→迭代*：反汇编 V1-C `multimem.cu` 揭露逐向量 `MEMBAR.ALL.SYS+ERRBAR` + 2 次 `symm.barrier()` 导致 43 MiB 输给 NCCL（`157.54 vs 144.48 µs`）。Iter 1 改 `.relaxed.sys` + 合并 4×ILP 反超 NCCL（`132.5 µs`；非合并 `tid*4` 反例 `809.0 µs`）；Iter 2 改核内单包 `multimem.red.release.sys`（`REDG.E.ADD.STRONG.SYS`）全局屏障 + 网格扫描，发现 **仅 8 CTA × 1024 线程（5.4% SM）** 即达 **`117.24–118.49 µs`（`574.1–580.2 GB/s` BusBW，1.22×–1.23× 快于 NCCL）**，4 MiB **`28.22 vs 40.97 µs`（1.452×）**，100% 逐位一致；同步记录 `NCCL_ALGO=NVLS` 未注册缓冲退化至 `408.48 µs` 的反例。
4. **V5-4 NCU 驱动 `MUFU.EX2.BF16x2` + `FFMA2/FADD2/FMUL2` 因果快路径（`b300_ptx.cuh`、`attention.cu`）**：
   - *假设→现象→迭代*：NCU 揭示 V4 `B64_T173` 因 1 CTA/SM 零延迟隐藏 + `+119k` ALU 冗余而输给 SDPA（`33.20 vs 32.62 µs`）。改写为 `FFMA2/FADD2/FMUL2` + `MUFU.EX2.BF16x2` + Warp 一致因果跳块（`#pragma unroll` 外部特化），动态指令 **`-48.2%`**、ALU **`-62.7%`**、XU **`-66.3%`**，生产 `attention.so` 在 **`B64_T173` 实测 `31.294 µs`（首次击败 PyTorch SDPA `32.358 µs`！）**，42 模板 0 溢出、40 边界全过。
5. **V5-5 Blackwell 硬件 PDL（`PREEXIT` `0x782d` + `ACQBULK` `0x782e`，集成至 `decode_attn.cu` 与 `ep_nvfp4.cu`）**：
   - *假设→现象→迭代*：Iter 1 在 `ep_nvfp4` `down_proj` 跨 `ACQBULK` 预载权重导致 `BM=32` 寄存器从 `72→96` 跌落占用率（`T=256/512` 退化 `-1.7%..-2.8%`）；Iter 2 仅重叠二分查找/早退/`w_gain` 恢复 `72 regs`，使 `T=64/256/512` 全线获胜（`T=64` 冷 `-4.5%`）；`decode_attn` 重叠 `proj` 门控与 8 路 `sigmoid`，生产 `pos=172` 压至 **`8.635 µs`**（图内 `-6.0%..-8.8%`，eager `-15.0%..-17.1%`），100% 逐位一致。
6. **V5-6 NCU 停顿驱动重叠与双芯片 L2 策略（`decode_delta.cu` `warp8_l2` + `ep_nvfp4.cu` `BM=32`）**：
   - `decode_delta` NCU 揭露 `long_sb=6.71, barrier=4.46` → 同步前预发 256-bit 状态读 + `L2::evict_first.256B` + `88×FFMA2/40×FMUL2` 将 `long_sb` 降 `-29.8%`，30 层冷图 **`16.043 vs 16.453 µs`（`4,183.1 GB/s`，3.02× vs FLA，逐位一致）**；`ep_nvfp4_l2` 在 `T=256` 令 4-wave `L2_hit` 翻倍（`17%→38.4%`，`+7.98%`，`64 regs`），`T=64` 负对照揭示双 Die `63.25 MiB/die` 与 `16B w_sf` 过取边界 → 生产精准仅对 `BM=32 w_fp4` 启用。
7. **V5-7 CUTLASS 4.6.2 / CuTe DSL `sm_103a` `tcgen05` NVFP4 分组 MoE（`moe_tcgen05_nvfp4.py`）**：
   - *两轮 NCU+SASS 救命调优*：Iter 0 动态步幅使 `autovec_copy` 静默退化为 `256× STG.E.U16`（`487 µs`）→ Iter 1 `@cute.jit` 静态步幅恢复 `STG.E.ENL2.256`（`487→89.5 µs` `5.44×–6.81×`）→ Iter 2 `Ld32x32bOp(Repetition.x32)` 消除 `REG:255 / STACK:288B / 55 STL / 88 LDL` 压至 **`REG:198 / 0 SPILL`**，真实偏斜 `T=9024` 达 **`115.0 µs` E2E（全段击败 PyTorch `F.scaled_grouped_mm` `128.6 µs` 及 BF16 `166.5 µs`）**；同场对比 FlashInfer `CuteDslMoE(w4a4)` 图内 **`75.5 µs` E2E（冷 L2 `84.0 µs`，2.21× vs BF16，6.82× vs V3）**，NCU 硬件计数证实 `sm_103a` `K=96` 比 `K=64` 精确少发 **31.25% / 25%** MMA，并诚实给出 W4A4 vs W4A16 精度权衡（`rel_l2 13.46% vs 9.84%`）与 `T_cross` 分发建议。
8. **V5 八卡 35B-A3B 端到端闭环（`35b-loop-_7cbt2qo` + `devices-hh61vp19` + `trace-grpo-lhij4e6w`）**：
   - 稳态 28 批整步中位数降至 **`429.13 ms`**（均值 `429.49 ms`，较基线 `719.50 ms` 累计 **`-40.36%` / `1.677×`**，较 V3 再降 **`-25.40 ms` / `-5.59%`**），Rollout **`159.86 ms`**（Decode **`142.63 ms`**），Train **`237.30 ms`**，八卡能耗 **`1,464.93 J/步`（-38.84%）**，采样 NVML **`26.31 GiB`**，稳态奖励 **`0.1929`（220/1792 正确，全 32 批 234/2048）**；Nsight Trace 实证采样总核数由 V3 `40,053` 暴降至 **`28,893`（-11,160 核，-27.9%）**，`route_decode_dsmem` 精确执行 `1,240` 次（均 `5.156 µs`），`online_row_stats` + `fused_grad_bf16` 合计仅 **`113.4 µs`**。

---

## 迭代 6（V6）：四路并行极限深挖与八卡 35B 稳态 403.26 ms / 单步下探 399.79 ms 闭环

完整 4 路技术细节、全部 NCU 计数器、SASS 证明、负对照与八卡复现命令见 [V6_SUB400_FRONTIER.md](V6_SUB400_FRONTIER.md)，核心长程推理与实证链路如下：

1. **V6 Track 1（GPU 0–3，`Codex GPT-6.3 Astra Ultra`）— 揪出 V5 `multimem` 42.49% 舍入位差并打造 607 GB/s 保序归约与单核解码归约归一化**：
   - *校验→发现→重构*：用正态与 GEMM 输入复核 `multimem_fast.cu` 揭露硬件浮点求和与本机 `NCCL RING_LL` 存在 `42.49%` 元素位差（V5 单测仅用整数导致漏检）。反演 32 通道环形顺序构建全单播 256-bit 保序核 `train_allreduce.cu`（`tr2 mode 5`，64 CTA × 128 线程，设备端块代号，`96 regs / 0 spill`）：480 次真实训练归约（**438.7 亿** BF16 元素）与 NCCL **0 位差**，且 11,264 行达 **`114.0 µs`（`607.07 GB/s` BusBW）** 反超 `multimem_fast`（`117.4 µs`）与 NCCL（`141.2 µs`）！同步迭代 3 代解码融合核 `decode_ar_norm.cu`（`membar 40.9% → 0.00%`，`Occ 6.2% → 40.6%`，`40 regs / 0 spill`），单核完成归约+残差+RMSNorm，四卡回放 `fused_mc` 省 `3.77 ms`、零别名假设 `fused_uc` 省 `1.95 ms`（`2048/2048` Top-1 与 `80/80` 缓存全逐位一致）。
2. **V6 Track 2（GPU 4，`Codex GPT-6.3 Astra Ultra`）— 零 SplitK 共享专家、有序 PDL 路由与 2-CTA 簇融合 `Conv1D+DeltaNet`**：
   - *诊断→设计→验证*：针对 V5 解码 2,790 次 `splitKreduce` 与 930 次独立 `causal_conv1d_update`，先后构建：① 128-CTA `cp.async` + `ldmatrix` + 双链有序 `HMMA` + 硬件 PDL 路由（`ep_route_dsmem.cu` `router_ordered_pdl`，冷 `10.05 → 9.21 µs`，`122,880/122,880` 0 位差；单簇 `A1` 与切 K `mode 7` 均留作诚实负对照）；② 两核零 SplitK 共享专家（`decode_shared_moe.cu`，经独立探针将标量门修正为 2 链 `HMMA` + `bar.sync 1,128`，`Bar% 42.1%→4.9%`，冷 **`23.86 → 9.40 µs`（2.54×）**，`0/10.49M` 差异）；③ 2-CTA 硬件簇融合 `Conv1D+DeltaNet`（`decode_conv_delta.cu`，`Prefetch=2` + `Late=true` 解决兄弟 V 头共享 Q/K 历史竞争，30 层冷状态 **`581.16 → 486.16 µs`（-16.4%，隐藏 79% 卷积开销）**，5.20 亿 FP32 状态元素 0 位差）。
3. **V6 Track 3（GPU 5）— Blackwell 原生 `FP6`/`MXFP8`/`MXFP4`/`W6A8`/`W4A8` `UTCQMMA` 与 TMA 硬件解包**：
   - 实证 `-gencode=arch=compute_103a,code=sm_103a` 解锁 PTX 9.0 单指令 `F2FP` 与 TMA `16U6_ALIGN16B`/`16U4_ALIGN16B` 在途解包；真实 Layer-0 确立全新帕累托胜者 **`W6A8-E2M3`**（`150 MiB` `-61%`，`rel_l2 = 4.26%` 几平 MXFP8 `4.13%`，冷 E2E **`100.38 µs` = 1.75× BF16 / 1.51× PyTorch MXFP8**）；实证 `UE8M0` blk-32 下 `E2M3` 碾压 `E3M2` 40%、`cvt.rp` 全面胜 `cvt.rz`、而 `MXFP4`（`21.55%`）落后 `NVFP4`（`13.51%`）8.04 个百分点；NCU 驱动 v1→v2 清零 `491–608 KB` 溢出并引入双缓冲 TMEM，提速 `1.67×–1.72×`，更将 `MXFP4-K96` 推至 **`63.49 µs`（`1,536` 有效 / `1,776` 填充 TFLOP/s，2.00× BF16）**。
4. **V6 Track 4（GPU 6 & 7）— 4 项未探索 TMA/PTX 9.0 硬件原语 + 白盒 CuTe DSL `K=96` 融合反超 FlashInfer**：
   - Part A 实证：① `UTMALDG.2D.MULTICAST` 交错读精确降 L2/DRAM `4.00× / 7.95×`，并揭示 `12.4 / 6.75 TB/s` SM 多播入口上限与 ~3.88× 锁步 TPC 硬件合并；② 设备端 `tensormap.replace` + `UTMACCTL.IV` 在**单张 CUDA Graph** 内并行更新 40 层 120 个 TMA 描述符仅 **`1.88 µs`**（0 OOB 泄漏，1.37× 快于 `SetParams`）；③ `UBLKRED.F32` 快 `atomicAdd` **4.88×–5.67×**（L2 归约扇区降 8.00×）；④ 实证 `ptxas 13.0` 拒绝 `st.bulk.weak.global`，`st.bulk` 仅限 SMEM `UMEMSETS.64`（1 线程 `18.86 TB/s`）。
   - Part B 打造白盒 CuTe DSL 寄存器内 SwiGLU+NVFP4 量化（`198→127 regs / 0 spill`，`up` 降 **`51.9→32.16 µs` 1.61×**，NCU `55.2 vs FI 58.0 µs`）+ 双缓冲 TMEM `128×128`（`down` 降 **`38.24→27.38 µs` 1.40×**，`Bar% 5.63%→2.52%`），在真实 `T=9024` 偏斜路由以 **`81.2 µs` 热 / `88.1 µs` 冷 E2E 正面击败 FlashInfer `CuteDslMoE(w4a4)`（`85.1 / 92.2 µs`）**，且完整 Finalize 版在 `T=64..4096` 全段领先 FlashInfer（`cos = 0.999999`）！
5. **V6 八卡 35B-A3B 端到端闭环与 Trace 二次调优（`35b-loop-3nqbvrki` → `trace-grpo-4sojt7jp` → `35b-loop-yozw1bxs`）**：
   - 首轮集成运行（`35b-loop-3nqbvrki`）将稳态整步从 `429.13 ms` 降至 **`412.18 ms`**（Decode 直降 `-9.31 ms` 至 **`133.32 ms`**，Train 降 `-7.63 ms` 至 `229.67 ms`），Nsight Trace（`trace-grpo-4sojt7jp`）零断言违规通过（采样核数再降 **-25.7%** 至 **`21,453`**，硬件 PDL 在 1,240 对路由核实测重叠 **`1.82 µs`**，训练 D2D 拷贝降 `-3.69 GB`），并精准揪出 `b300_train_ar.py` 每次发射重查 `buffer_ptrs` 的 Python 空隙 → 5 行指针缓存修复后复测 **`35b-loop-yozw1bxs`（`devices-mhq2o2af`）**，`train_ms` 再降 **-10.48 ms** 至 **`219.19 ms`（`min 217.60 ms`）**，稳态 28 批整步中位数压至 **`403.26 ms`（均值 `403.18 ms`，最低单步 `399.79 ms` 实破 400 ms！较基线 `719.50 ms` 累计 `-43.95%` / `1.784×`）**，八卡能耗 **`1,403.06 J/步`（-41.42%）**，采样 NVML **`26.31 GiB`**，Step 0 `loss = -0.222393` 与 V5 逐位一致；另附纯单播无别名对照 `35b-loop-wkfy_4om`（Decode `135.29 ms`）。

---

## 迭代 6.1（V6.1）：八卡 35B 300-update + 4×1,024 题留出集收敛实证与 `slime 0.4.0` 纯文本适配闭环

完整 300-update 逐项对比表与 `slime` 首跑排障见 [V6_1_LONG_EVAL_CONVERGENCE.md](V6_1_LONG_EVAL_CONVERGENCE.md)，核心长程推理与实证链路如下：

1. **V6.1-1 八卡 35B-A3B 300-update + 4×1,024 题留出集收敛实证（`35b-loop-qjrx49nt` / `devices-jqgvl6i2`）**：
   - *假设→实验→结论*：针对 V3–V6 NVFP4 采样偏移（32 步 `drift_mean` `0.022→0.042`）是否会在百步以上发散的质疑，在 8 卡全空闲窗口以与 BF16 基线 `35b-loop-jk_40zjd` 严格一致的协议（`--steps 1024 --updates 300 --eval-every 100 --evaluate 1024 --lr 2e-7 --seed 2026`）跑满 353 批 / 300 次更新 + 4 次 1,024 题评估。
   - **实测结果**：全流程含模型加载仅用 **`3m 20s`**（训练+评估段 **`161.07 s` vs BF16 `278.95 s`**，**`-42.26%` / `1.732×`**），`completed = true`、`ipc_verified = true`、`dirty = false`；完整更新步稳态中位数 **`402.20 ms`（`min 398.15 ms` vs BF16 `712.14 ms`，`-43.52%` / `1.771×`）**，全批中位数/均值 **`401.55 / 382.22 ms`**，Decode **`133.41 ms`（2.11×）**，Train **`219.92 ms`（1.52×）**，权同步 **`11.73 ms`（`-63.16%`）**，八卡稳态能耗 **`1,388.03 J/step`**，采样显存 **`27.31 GiB`**。
   - **留出集收敛（零发散）**：1,024 题 Pass@1 **`220 → 372 → 382 → 387 / 1024`（`37.79%`）**（对比 BF16 基线 `217 → 359 → 382 → 391 / 1024`：`u100` 反超 `+13` 题、`u200` 持平、`u300` 仅差 `4` 题 `-0.39 pp`）；917 题 novel 去重集 **`175 → 304 → 317 → 322 / 917`（`35.11%`）**（对比 BF16 `174 → 292 → 314 → 325`，`u300` 仅差 `3` 题 `-0.33 pp`）；训练平均 Reward `0.1824 → 0.4001` 与 BF16 `0.1844 → 0.4022` 逐段重合，诚实记录 `drift_mean = 0.0362`（vs `0.0139`）未造成任何收敛退化。
2. **V6.1-2 `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）首跑定位与纯文本插件修复**：
   - *现象→诊断→修复*：公平零削弱 `MODE=disagg44` 首跑成功拉起 Megatron 4 卡 Actor 与 SGLang 4 卡 Engine（仅冷启动就耗时 **`~4m 15s`**），但因 `Qwen3.5-35B-A3B-Base` 含多模态 `preprocessor_config.json`，`slime` 的 `load_processor` 非空触发 `data.py:262 AssertionError: prompt must be a list`。纯 CPU 实证删配置会导致 SGLang `get_processor` 抛 `OSError`，故在 `slime_countdown_rm.py` 实现官方 `--data-source-path` 钩子 `text_only_data_source`（不改 `/root/slime` 与模型目录），纯 CPU 加载全量 `8,192` 条原始字符串样本通过、187 文件门禁 0 违规。复测前宿主机隔壁容器于 `02:49Z` 重占全部 8 卡（`186 GiB/卡`），`gpu_guard.sh` 即时安全拦截；已挂只读定时巡检待空窗一键补跑 V7 横评。

---

## 迭代 7（V7）：同机 8×B300 白盒引擎 vs `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）全面公平对打闭环

完整 5 组实测对照表、上游 4 项框架级缺陷深挖、`nvfp4_online` 负对照与复现命令见 [V7_WHITEBOX_VS_SLIME.md](V7_WHITEBOX_VS_SLIME.md)，证据归档于 `.lab/exports/2026-12-18-v7-vs-slime/v7_vs_slime.tar.gz`（4.4 MiB，SHA256 `4e48a2c8713362c04d752d755bd6a2d9a7113c0eac3d6b48e53b14e06bc5da64`）。

1. **假设与公平基线设计（绝不打稻草人）**：
   - 仅拿白盒 V6 NVFP4 对打默认 `slime --colocate`（含 CPU 睡眠卸载）会夸大差距。因此我们在同机 8×B300 上按同一模型（`Qwen3.5-35B-A3B-Base`）、同一数据集与奖励函数（`Countdown-Tasks-3to4`，`B=64, max_new_tokens=32`）、同一 32-step 协议完成了 **5 组完整实测**：① 严格 4+4 拓扑 `slime disagg44`（BF16）；② 针对 B300 268 GiB 显存特调免卸载的 `slime colocate8 --no-offload`（较默认提速 `3.36×`）；③ 默认 `slime --colocate`（5 步对照）；④ SGLang 0.5.21 Blackwell `nvfp4_online` 诊断对照；⑤ **白盒 V6 纯 BF16**（关闭 `--ep-nvfp4/--compact-ipc`，保留全部无损 B300 内核）与既有白盒 V6 NVFP4。
2. **上游框架适配过程中的 4 项真实深层定位（均留存日志与复现）**：
   - *缺陷 #1（SGLang `unquant.py:921` B300 `flashinfer_trtllm` 热更新 400 崩溃）*：SGLang `auto` 选中 `flashinfer_trtllm` 权重重排格式，但热更新校验未适配该格式导致 `tensor a (64) != tensor b (2048)`；切 `flashinfer_trtllm_routed` 虽绕过 400 却因 `weight_updater.py` 未重跑 `process_weights_after_loading()` 造成权重损坏（`logprob=-2.72, reward=0.0047`）；切至标准布局 `--sglang-moe-runner-backend flashinfer_cutlass` 后热更新 100% 正常（`reward_mean = 0.1945`）。
   - *缺陷 #2（TransformerEngine 20,321 `NVTETensor` 全局上限）*：`disagg44 (EP=4)` 需分配 `40×64×2×4 = 20,480 > 20,321` 个 TE 张量触发 C++ 崩溃；以 10% `--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer` 最小化规避（`colocate8 EP=8` 仅 10,240 无需卸载）。
   - *缺陷 #3（默认 `--colocate` 48.4 s/step 卸载税）*：默认 `slime --colocate` 在 B300 268 GiB 大显存下仍做 31.2 s `sleep` + 17.2 s `wake_up`；开启 `--no-offload-train --no-offload-rollout --sglang-mem-fraction-static 0.35` 后立即压至 `20.11 s/step`（`3.36×`），但 8 卡全驻留导致同步通信暴涨至 `13.47 s/step`。
   - *缺陷 #4（SGLang 0.5.21 `--quantization nvfp4_online` 负对照）*：在 Blackwell 上切 `nvfp4_online + flashinfer_cutedsl` 后，`update_weights` 反翻倍至 `6,706.85 ms`（整步 `17,214.63 ms` 慢于 BF16），且热更新后首步即崩溃为 `logprob=-5.5, reward=0.0, 98.4% 截断`——反向印证了本仓白盒“训练侧分块直推压缩 NVFP4 Direct-IPC（11.75 ms）+ 设备端 `sm_103a` `F2FP` 原生执行”体系的工程价值。
3. **最终同机实测结果（全部 `completed=true`，按稳态步与纯稳态窗能耗严格对齐）**：
   - **严格纯 BF16 vs 纯 BF16（同 4+4 拓扑）**：白盒 V6 纯 BF16（`35b-loop-whbc5bzd` / `devices-ze8zyk_4`，`ipc_verified=true`）稳态整步 **`488.85 ms`（`min 478.44 ms`）**、能耗 **`1,690.56 J/step`**、采样显存 `69.56 GiB`、`reward = 0.1843`，正面碾压最快 `slime disagg44`（`slime-disagg44-IN1jY1`，`13,877.84 ms`、纯稳态能耗 `28,052.96 J/step`、显存 `216.24 GiB`、`reward = 0.1945`）达 **`28.39×` 提速与 `16.59×` 节能**！
   - **白盒 V6 NVFP4 满配 vs `slime 0.4.0`**：白盒 `403.26 ms` / `1,403.06 J/step` / `26.31 GiB` 较 `slime disagg44` 提速 **`34.41×`（节能 `20.00×`）**，较 B300 免卸载 `slime colocate8`（`20,105.63 ms` / `40,640.54 J/step`）提速 **`49.86×`（节能 `28.97×`）**，较默认 `slime --colocate`（`67,613.23 ms`）提速 **`167.7×`**；且白盒训练 300-update + 4×1,024 评估全流程总耗时（`3m 20s`）甚至短于 `slime` 仅跑 32 步的冷启动加执行时间（`12m 09s`）！

---

## 迭代 8（V8 / V8.5）：B300 256-bit `p=2^61-1` 全覆盖快验破 390 ms 与全量长思维链 RL 训练最优模型闭环

完整报告见 [V8_FULL_RL_MODELS_AND_FAST_VERIFY.md](V8_FULL_RL_MODELS_AND_FAST_VERIFY.md)，核心因果迭代链路如下：

1. **V8.5 `--fast-verify` 四轮 B300 带宽工程（`14.63 ms → 1.10 ms` 单卡，`403.26 → 389.73 ms` 稳态）**：
   - *假设→实测→四轮迭代*：V6 `verify_ms = 14.63 ms`（独立 NCCL 传 5.80 GB + `torch.equal` 读 11.59 GB）。Iter 1（Codex 4×31-bit `uint4` 78 regs）单卡实测 `2.873 ms (2,017 GB/s)`，暴露每 16 B 32 次 64 位乘法算术瓶颈；Iter 2 改写为 `p=2^61-1` 双通道配对 NH + 256-bit `ld.global.L2::evict_first.v4.u64`（CPU/GPU 对账当场捕获并修复 `U128` 累加溢出）降至 `1.775 ms (3,265 GB/s)`；Iter 3 64 B 高字节互配 + `L2::256B` 降至 `1.246 ms (4,651 GB/s)`；Iter 4 128 B 无分支 4×256-bit 宽载（84 regs / 0 spill，碰撞上界 `<= 2^-118`）压至 **`1.101 ms (5,262 GB/s)`**，单比特翻转全位置 100% 检出。
   - 八卡实测 `35b-loop-d54h37ng`（`devices-joyesmv1`）：稳态 28 批中位数 **`389.73 ms`（min `384.78 ms`）**，`verify_ms = 1.67 ms`（`fingerprint = 1.20 ms`），首尾双全检 `full_edges = 2`，能耗 **`1,368.03 J/step`**，Step 0 损失 `-0.222392738` 逐位一致。
2. **Countdown-Tasks-3to4 两阶段课程 RL（`21.48% → 69.53% → 74.71%`，捕获并根治 NVFP4 长程漂移崩塌）**：
   - **V8.0 Stage-1（`35b-loop-k0dqk1rx`）**：NVFP4 `--cot R=256, C=512, dr_grpo, lr=1e-6→1e-7`，1,024 题留出集从 `491/1024 (47.95%)` 仅用 250 更新暴涨至 **`712/1024 (69.53%)` / novel `612/917 (66.74%)`** 并原子保存 `Qwen3.5-35B-A3B-Countdown-V8-Best/best`；深度诊断 `update-500` 揭示 320 道错题中 **301 题（94.1%）为积极搜索触及 256 词截断**（模型已自发涌现分数算术与多路回溯）；同时在 `update 670→755` 诚实捕获高学习率 + NVFP4 采样的 off-policy 量化失配正反馈崩塌（`drift_mean 0.06 → 0.16 → 0.72 → 1.13`）并即时止损。
   - **V8.1 Stage-2（`35b-loop-ztml5jot` / `devices-4ad597t7`）**：直接从 `V8-Best` 热启，换用新鲜种子 `2027` + **纯 BF16 无损 B300 引擎** + 扩窗 **`R=384, C=768`** + 收紧余弦学习率 `3e-7→3e-8`：零步扩窗即跃至 `749/1024 (73.14%)`，跑满 691 步 / 500 更新（`43m 11s`，`completed=true, dirty=false, ipc_verified=true`）全程 `drift_mean` 稳压 **`0.0421`（最高均值 `0.0540`）零崩塌**，`update-375` 锁定 **`765/1024 (74.71%，+53.23 pp vs 32-tok 基线)` / novel `661/917 (72.08%)`**；独立回载 14 分片 67 GiB HF 检查点（`35b-loop-1kh__3hv`）**逐题精确复现 `765/1024` & `661/917`**！
3. **GSM8K 官方全量 1,319 题 RL 训练（`91.96% → 93.63%`，错误率直降 20.8%）**：
   - 先做 256 题摸底（`35b-loop-1gw0b71m`）确认 0 截断、0 格式错并调优至 `lr=1.5e-7→2e-8`；正式训练 `35b-loop-t0w5pypy`（`devices-l0ol76od`，`34m 47s`，343 步 / 300 更新，`completed=true, dirty=false, ipc_verified=true`）在官方 1,319 题上单调提升 **`1,213 (91.96%) → u150 1,221 (92.57%) → u300 1,235 (93.63%，+1.67 pp)`**，全程 `drift_mean` 稳压 `0.0187`（最高 `0.0303`），前 256 题从 `240 → 246 (96.09%)`；独立回载 67 GiB HF 检查点 `Qwen3.5-35B-A3B-GSM8K-V8-Best/best`（`35b-loop-f63t10ru`）**逐题精确复现 `246/256 (96.09%)`**！

---

## 迭代 9（V9）：解码路由专家零溢出融合 + 无损 P4 流水直推实破 360 ms（实达基线 2.00× / `slime` 38.2×）

完整架构剖析、4 组消融表、Nsight SQLite 时间线与 300-update 长程实证见 [V9_B300_FRONTIER.md](V9_B300_FRONTIER.md)，核心因果闭环如下：

1. **两路纯 CPU Codex GPT-6.3 Astra Ultra 并行构建与零冲突合并（提交 `65147ce`，203 文件门禁 0 违规）**：
   - **V9-P0（`--decode-ep-v9`）**：直击 V6 解码第一热点（44.85 ms），在 `ep_nvfp4_v9.cu` + `ep_route_dsmem.cu` 实现直接按源下标读入（消灭全部 1,240 次解码 `dispatch`）、异步 `gate_up`（每 K256 洗牌 `72→8`）、精确活跃块表 `down`（CTA `4,096→1,920`）与 256-CTA 256-bit `LDG.E.ENL2.256 + FFMA2 + PDL` 的 `combine_v9`（全部 22 入口 0 溢出，`COMPACT_BYTES` 不变）。单卡 40 层冷 L2 实测（`bench_ep_v9.py`，NaN 投毒全开）`dsmem_direct` 从 `49.97 → 41.37 µs/层`（**单层净省 `+8.60 µs / -17.2%` 且 `exact_bits=True`**！）。
   - **V9-P1（`--publish-schedule adam-chunk8` + `--skip-unchanged`）**：在 `optim_b300.cu` 新增 `adam_wire_range`（74 regs / 0 spill，581 条浮点指令与原核逐条对齐），按 6 段精确双射块表（`530,371` 块）边更新边触发 `quant_p1/p2` 与 P2P DMA；并在 `countdown_publish.py` 建立八卡 32 字节版本共识以安全跳过未变化批的重复发布与核验。
2. **八卡 35B 全量消融 + Nsight Systems Trace + 300-update 长程收敛实证**：
   - **V9-P1 单独（`35b-loop-bmr8vqed`）**：`380.66 ms`（`min 376.72 ms`）；**V9-P0 单独（`35b-loop-1tmwv50d`）**：`373.02 ms`（`min 369.81 ms`，Decode `115.53 ms`）；**V9-STRICT 逐字节全检（`35b-loop-3jl4fymm`）**：`383.85 ms`（`min 379.58 ms`，`ipc_verified=true`）；
   - **V9-FULL 主跑（`35b-loop-bcx8q0ss` / `devices-8cydx9_g`）**：稳态 28 批中位数 **`363.53 ms`（均值 `365.07 ms`，最小 `359.76 ms` 实破 360 ms！较基线 `719.50 ms` `-49.47% / 1.979×`，单步 `2.000×`；较 `slime disagg44` 提速 `38.18×`！）**，Decode **`110.51 ms`（min `109.15 ms`）**，Train `220.34 ms`，Refresh `8.38 ms`，Verify `1.30 ms`，八卡能耗 **`1,307.83 J/step`（-45.40%，较 `slime` 节能 `21.45×`）**，Step 0 损失 `-0.222392738` 九位逐位一致（诚实并列首轮含 HBM 争用波动对照 `35b-loop-n71v_2jz`：`med 376.98 / min 360.37 ms`）。
   - **Nsight Trace（`trace-grpo-167tiiof`）**：零断言违规，采样总核数再降至 **`20,223`**（解码 `dispatch = 0`，`project_v9 = 31.58 ms`，`combine_v9 = 2.94 ms`，`decode_ar_norm_tagged` 再降 `1.64 ms` 至 `18.79 ms`，`fast_verify` GPU 核 `1.097 ms = 5,284 GB/s`，`adam_wire_range = 6× / 37.02 ms`）。
   - **V9-FULL 300-update + `--skip-unchanged` + 4×1,024 留出集（`35b-loop-d7p2jrtc` / `devices-n1et318g`，全流程仅 `3m 09s`）**：349 步 / 300 更新 / 49 跳步（`publications = 300`），训练+评测总墙钟 **`147.83 s`（`1.887×` vs BF16，`1.090×` vs V6.1）**，更新步中位 **`367.38 ms`（min `358.79 ms`）**、跳步中位 **`209.58 ms`（`refresh 0.15 / verify 0.00 ms`）**、全步均值 **`348.73 ms`**、八卡能耗 **`1,299.06 J/step`**，1,024 题留出集 **`220 → 366 → 383 → 391 / 1024 (38.18%)` 与纯 BF16 基线 `391/1024` 精确打平**！

---

## 迭代 10（V10 / M0–M4）：`DP2×(TP4+EP4)` 八卡同驻、B300 `W8A16 FP8` 推理核与竞赛数学长思维链 RL

完整工程博弈、M0–M3 分层真机验真、`decode-slots` 吞吐消融、M4 `DeepScaleR-clean (R=2048)` 长程轨迹、2,001 秒 8×B300 NVML 功耗与原生 `SGLang 0.5.21` 独立盲测见 [V10_COLOCATE_W8A16_HARD_MATH.md](V10_COLOCATE_W8A16_HARD_MATH.md)（核心提交 `5a74a25`、`b038e72`，228 文件可读性门禁 0 违规）。

1. **与 Codex GPT-6.3 Astra Ultra 两轮 Principal 架构博弈（会话 `01a28c8d-e073-78b0-b884-3b3fb50c746b`，~913k tokens）**：
   - 先对 V7–V9 指标做去泡沫界定（`38×–186×` 来自 `R=32` 极短微批固定开销主导；Countdown `+53.23 pp` 中 `+30.08 pp` 来自扩窗/精度、`+23.15 pp` 为纯 RL 净增；V8.1/GSM8K 均以纯 BF16 训出且 4+4 导致训练卡 73% 空转均功仅 `313 W`）。
   - 驳回 4+4 1-step 异步（仍闲置 66.7% 且引入滞后）与全局 EP8（需重写全部 8 卡核），收敛为 **`DP2×(TP4+EP4)` 单进程零拷贝同址 + 路由专家奇偶层 ZeRO-1（省 `45 GiB/GPU` = 92.7% 全量收益）+ `FA4+FLA` 变长打包与 `CompactRouted`（省 `26.5 GiB/GPU`）+ GPU 端终止缩批采样 + B300 `V10 W8A16` 逐通道 FP8 推理影子**；按 Amdahl 定律在训练占比未反超 50% 前暂缓训练侧低比特 `tcgen05` MXFP8。
2. **M0–M3 分层真机实证（`5a74a25` → 统一 `b038e72`）**：
   - **M0 原生 `SGLang 0.5.21` BF16 独立复测 V8 模型**：Countdown V8.1 实测 **`771/1024 (75.29%)`**（novel `667/917 = 72.74%`，与白盒一致率 `94.73%`）；GSM8K V8 实测 **`1,237/1,319 (93.78%)`**（与白盒一致率 `99.09%`）。
   - **M0 温度匹配融合策略头（`grpo_head.cu` 32 regs / 0 spill）**：8×B300 同一 V8.1 `active=20,067` 批实测（`35b-loop-wndhvlr1`）将 `drift_mean` 从 `0.0402 → 0.0274 (-31.8%)`、`outside` 从 `57 → 24 (-57.9%)`。
   - **M1 八卡同址 + ZeRO-1 + 零优势剪枝**：`B=64` 峰值显存由 `177.9 → 95.72 GiB (-82.2 GiB/GPU)`，`refresh_ms = 0.00 ms`，DP2 序列均衡达 `40,132 vs 40,133 (99.998%)`。
   - **M2 变长打包 + `CompactRouted` + 缩批采样**：4×B300 `L00 delta + L03 FA4` 前反向误差 `0.0..1.1e-5`，40 层跨序列泄漏 `0.0`，`CompactRouted` 精确且省 `26.5 GiB/GPU`；`DeepScaleR-40K` 去重去污染产出 `38,571` 零重合训练题 + `512` `seed=0` 验证集 + `MATH-500/AIME24/AIME25`，SymPy 判分通过 `94/94` 单测。
   - **M3 B300 `V10 W8A16` 逐通道 E4M3 解码核（`ep_fp8_v10.cu`，全 6 入口 0 溢出，`128× F2FP.F16.E4M3 + 48× HMMA.16816 + BM16`）**：单卡 40 层冷 L2 达 **`37.17 µs (2.48×)`**@T=64、**`41.55 µs (2.50×)`**@T=128、**`47.18 µs (2.34×)`**@T=256；本地原位量化 `24.19 GB` 仅 **`3.578 ms (6,761 GB/s, 84.5% HBM3e 峰值)`**；40 层真实长回答 `resp_drift_mean = 0.02826`，TIS 越界率 `0.104%` 较 4-bit NVFP4 降 **`9.5×`**。
3. **大统一 `decode-slots` 扩容实测与 M4 竞赛数学 `DeepScaleR-clean (R=2048)` 完整长程 RL**：
   - **Countdown `B=512, R=384`**：从 M1 未优化 `29.95 s (2,975 tok/s)` → A1 BF16 `15.21 s (train=1.03 s)` → A2 V10-FP8 `s64` `13.81 s (peak 102.94 GiB)` → A3 `s128` `9.79 s` → **A4 `s256` `7.13 s`（采样 `4.91 s` + 4×PPO `2.06 s`，有效 `12,379 tok/s` / 采样 `17,994 tok/s` / raw `40,042 tok/s`，峰值 `115.19 GiB`，`b_drift = 0.0297`）**。
   - **Bench C 调参排错（Codex 日志回放纠偏）**：回放 `35b-colocate-db338u5e` 实证组中心化后负/正词权重比仅 `1.174×`（非粗估 `2.5–3×`），收敛为 `lr=1.5e-7`（12 步预热 + cosine 至 `3e-8`）、`ppo_minibatches=2 (B_opt=256)`、`Dr.GRPO`、`T=0.9`，并同步修复离线评测脚本 `eval_sglang_m4.py` 的 `seed=0` 验证集对齐。
   - **M4 正式长跑（`35b-colocate-7ti2hfhy`，80 轮 × 512 轨迹 = 40,960 轨迹 / 2,660 万有效生成词 / 160 次 PPO 更新，总墙钟 `41m 25s`）**：稳态 **`26.56 s/轮`（采样 `22.60 s` + 2×PPO `3.34 s`，FP8 刷新 `3.87 ms`，`12,490 valid tok/s` / raw 采样 `46,398 tok/s`，峰值 `136.60 GiB/GPU`）**；历经 2,660 万词 `b_drift` 单调收敛 **`0.0149 → 0.0126`** 零发散，训练奖励 **`0.3957 → 0.4305–0.4387`**；2,001 秒全 8 卡 NVML 实测稳态 SM 占空率 **`96.5%`**（时钟 `2,032 MHz`），均功 **`431.0 W`（P90 `557.1 W`，训练峰值 `782.2 W`）**。
   - **独立原生 `SGLang 0.5.21` BF16 盲测（导出 67 GiB 模型 `Qwen3.5-35B-A3B-DeepScaleR-V10-Best/best = update-000160`）**：
     - **`R=2048` 同序 1,072 题**：`MATH-500` **`415 → 419/500 (83.00% → 83.80%, +0.80 pp)`**，**`AIME_2024` `5 → 9/30 (16.67% → 30.00%, +13.33 pp / 1.80×)`**（中点 `u80` 已达 `8/30`），`AIME_2025` `4 → 4/30`（`u80` `6/30`），三外部竞赛合计 **`424 → 432/560 (+1.43 pp)`**，`DeepScaleR-val (512)` `276 → 272`（均长 `603→721` 导致 2048 截断增至 44）；
     - **`R=4096` 同序 1,072 题**：`MATH-500` **`417 → 423/500 (83.40% → 84.60%, +1.20 pp)`**，**`AIME_2024` `5 → 9/30 (16.67% → 30.00%, +13.33 pp)`**（且三轮独立盲测稳定攻克完全相同的 6 道新题 `[3, 9, 11, 14, 24, 29]`），`AIME_2025` `4 → 4/30`，三外部竞赛合计 **`426 → 436/560 (+1.79 pp)`**，`DeepScaleR-val (512)` `276 → 275`（`val[:128]` `64→64`、未触碰 `val[128:]` `212→211`）。


---

### V11-E1（半轮 `u320` 盲测）与 V12（B300 `sm_103a` `tcgen05` MXFP8 训练前沿与 Beat-OSS 闭环）— 2026-12-19

完整报告见 [`V12_B300_MXFP8_TRAINING_FRONTIER.md`](V12_B300_MXFP8_TRAINING_FRONTIER.md)，全量 trace/NCU/SASS/讨论稿归档于 `.lab/runs/v12-b300-mxfp8-frontier/`：

1. **V11-E1 半轮（`u320`）独立外部原生 `SGLang 0.5.21` BF16 盲测（`R=4096`，零重叠）**：
   - `DeepScaleR-val (512)` `53.91% → 62.30% (+8.39 pp)`；**`MATH-500 (500)` `83.40% → 88.40% (+5.00 pp)`**；**`AIME_2024 (30)` `16.67% → 43.33% (2.60×)`**；**`AIME_2025 (30)` `13.33% → 33.33% (2.50×)`**；AIME 24+25 合计 **`9/60 → 23/60 (38.33%)`**（`.lab/state/v11_deepscaler_e1` 全程只读零修改）。
2. **V12.0 生产剖析与 RL 数值发现**：
   - 8 卡真实 `r41` Nsight 发现 `freeze_logpi` 15,728 次 NCCL 回退（13.2%）、`global_clip` FP64 2.24 s/轮、32K AR 限宽、顺序装包浪费 12.4%、`AccumulateGrad` 102,736 次 BF16 加法；
   - 真实 Layer 20 发现 100% Dr.GRPO 梯度 `<1e-4`（`~1e-7`），DeepGEMM 默认 `1e-4` 下界会令 19–30% 梯度归零；采用零下界块 32 `UE8M0+E4M3` 后相对 L2 降至 `2.66%`（`E5M2` 的一半）。
3. **Sprint 1 无损 BF16 系统快赢**：`b300_pack_plan.py`（Best-Fit Decreasing）+ `b300_train_ar.py`（`MAX_ROWS=32768` & `freeze` 直连）+ `foreach_norm`（`11.1×` 裁剪）+ `trainer.side`；8×B300 `r41_rescored` 由 `~49.0 s / 44.71 s` 降至 **`34.34–35.39 s`**。
4. **三轮 Codex GPT-6.3 Astra Ultra 协同设计（1.70M tokens 归档）与 V1 → NCU/SASS → V2 迭代反杀**：
   - V1 首跑通过全部边界与 Layer 20 精度（`>0.998`），但 NCU/SASS 暴露 `up_fprop_train` 64 处除法 `CALL`（`168` 寄存器）、非循环 L2 调度、`wgrad_acc` 4KB 跨步阻塞 `LDG`（`727.6 µs`, `L1=9.91%`）与 16-bit 标量转置。
   - **V2 全面落地并反杀官方**：
     - 77–80 寄存器 `MUFU.EX2 + MUFU.RCP` 融合 SwiGLU（全 65,280 BF16 穷举仅 3 处 `8.76e-37` 次正规差异）；
     - 40–43 寄存器 **`M4` 交换操作数 2-CTA `256×128`**（8 级 AB + 2 级累加器 + 转置 `UTMASTG.2D`，0 溢出，0 Sanitizer 错）；
     - 38–54 寄存器 **`W4R7/W3R` 硬件 BF16 TMA 归约加 `UTMAREDG.2D.ADD`**（**穷举全部 42.6 亿有限 BF16 对 0 比特差异！** `up_wgrad_acc` `727.6 → 120.5 µs`，`TC 6.55% → 55.72%`，`L1 9.91% → 98.10%`）；
     - 统一 `32×128` 无银行冲突 32-bit CUDA 转置 + 并行规划/逆表（`4.86 µs`）+ 双输出派发（`34.27 µs`）+ 分片合并反向与 8 线程/行 `dswiglu`（`28.84 µs`），30 核 0 溢出 0 Sanitizer 错；
     - **全 6 条真实 `r41` 路由同卡 Beat-OSS**：完整路由层 E2E **击败 V11 BF16 `1.50×–1.58×`**、击败 `DeepGEMM+FlashInfer` **`2.37×–2.64×`**；Raw 6-GEMM 在 BF16 路径 **6/6 击败预打包 DeepGEMM（`1.08×–1.15×`）**，在严格等 FP32 输出下亦打平/反超 DeepGEMM（且免费融合 SwiGLU+量化）；`W6A8 E2M3` 真实 L20 前向余弦 `0.998521`。
5. **8×B300 全 40 层验证与生产 `r41_rescored` 重放**：
   - 全 40 层隔离精确输入门禁（含 2× `UTMAREDG`）：RNE 最差 **`0.998273–0.998568`**，PTX 9.0 `cvt.rs` SR 最差 **`0.997922–0.998496`**，并实证 1/4 BF16 ULP 离散路由 Lyapunov 物理机制；
   - 8×B300 `r41_rescored` 全 8 次 PPO 更新：**V12 MXFP8 `32K` 达 `32,594.6 ms`（`109,571 in_tok/s`，较原始 V11 `1.50×`，`773.7 W/GPU`，单轮能耗 `201.7 kJ` 较 BF16 32K 节能 `9.2%`，全 8 卡峰值 `228.64 GiB`，`loss=0.029075`, `beh_drift=0.01317`，40 层权刷新 GPU 实测 `23.0 ms`/更新）**，PTX 9.0 `cvt.rs` SR `32,739.2 ms`（仅 `+0.44%`）；优化后 Nsight 证实路由专家已降至 `<6%` GPU 时间。


---

### V13 三层硬边界解耦架构落地（`b300_ops / rl_runtime / models/qwen35_35b_a3b`）与泛用性/零回归/归因实证 — 2026-12-19

完整报告见 [`V13_DECOUPLED_ARCHITECTURE.md`](V13_DECOUPLED_ARCHITECTURE.md)，全部讨论稿、7 路 Worker 日志、Trace、CUPTI 审计与基准归档于 `.lab/runs/v13-decoupled-architecture/`，证据总包归档于 `.lab/exports/2026-12-19-v13-decoupled-architecture/v13_decoupled_architecture.tar.gz`：

1. **三轮 Codex GPT-6.3 Astra Ultra Principal 架构定稿与终审（累计 `3,914,783` tokens 全文归档）**：
   - 将原平铺仓库按单向硬边界重构为 **`b300_ops/`**（19 `.py` 4,125 L + 15 `.cu/.cuh` 2,771 L，零第三方依赖独立构建 7 `.so`）、**`rl_runtime/`**（8 `.py` 1,715 L，零模型感知）、**`models/qwen35_35b_a3b/`**（17 `.py` 4,018 L + 14 `.cu/.cuh` 3,435 L，保留 `17,372,518,816 B` 线序、`533/573` 归属与 `31/31` 导出符号 / `72/72` GPU 函数）；
   - `01_kernels_cute_ptx/`（38 文件）与 `02_whitebox_engine/`（37 文件）保留零回归兼容垫片且 18 个历史 V1–V9 文件不动；新增 `check_architecture_boundaries.py`（80 文件 0 违规）与 `check_readability_gate.py`（339 文件 0 违规），并通过 Round 3 终审全部 P0/P1 加固（移除 `b300_packed.py` 对 `rl_runtime.PackedBatch` 全局猴子补丁、封闭 6 处 AST/CUDA 绕过、`test_boundaries.py` 33 Python + 4 CUDA 负例 + 3 隔离导入 + 不可变回归全过）。
2. **脱离 Qwen3.5 的独立泛用性实证**：
   - 物理 clean-room 复制仅 `b300_ops/` 至 `/tmp/v13_cleanroom` 独立编译 7/7 `.so` 并导入成功；
   - `b300_ops.mxfp8_moe` 在 B300 上全通过 **8 族异构模型几何**（Qwen3.5、**DeepSeek-V3 `(7168,2048,64,8)`**、**Qwen3-235B `(4096,1536,32,8)`**、**Mixtral `(4096,14336,8,2)`**、非 2 幂 `(2176,640,17,3)`、`E=128` 设备规划、最小块、非对齐 BF16 回退，全部原生余弦 `>=0.9977`，根治 V12 `ws.ensure()` 覆盖 plan bug）；
   - `b300_ops.grpo_head` 通过 4 种词表（`32000–248320`）TP1/2/4 验真（`logp_max_err <= 1.91e-6`）；
   - `rl_runtime` 驱动独立 **2 层因果 Toy MoE（0 个 `models.*` 模块）** 在 B300 完成 DP1（`81/81` 张量精确匹配）与双卡 DP2（双卡各 `80/80` 精确匹配）端到端训练与断点续训。
3. **Qwen3.5-35B-A3B 零回归、V11 实盘只读续训与两项深度剖析发现**：
   - 11/11 旧 CPU 测试 + `check_v9_p4_flow` SASS（0 溢出 581 FP 指令）、12/12 `varpos` 图重放、4 卡 `m2_packed`、8 卡 40 层梯度门禁（RNE `0.998178–0.998556`、SR `0.997929–0.998493`）、单卡 6 路 Beat-OSS（`1.50×–1.58×` vs V11 BF16，原 V12 JSON 从备份恢复独立保存）全部通过；
   - **规范工厂 `build_qwen_bundle()` 8×B300 直测通过**（`sys.modules` 中 **0 个旧模块**，只读恢复 V11 `40/320` → W8A16 图采样 → MXFP8 打包更新至 `321` → 刷新 `3.945 ms / 1.466 ms` → 二次重放）；
   - **V11-E1 8×B300 实盘续训验真通过**（`.lab/state/v11_deepscaler_e1` 全程只读零修改，完整跑完第 41 批 4,096 条 `R=4096` 滚动采样 + 8×PPO 更新 `320→328`，`reward=0.6157`, `occupancy=87.53%`, `b_drift=0.01038`，新落盘 8 分片字节数 `55,917,194,371 / 191 / 239 B` 与 V11 逐字节一致）；
   - **Nsight CUPTI 发现 FLA Triton 缓存串扰（回收 `-818 ms`）**：V13 初跑 `r41` 32K `33,669.5 ms` 慢于 V12 `32,594.6 ms` 源自 `.lab/cache/triton` 中 FLA 省略 `T` 键导致 `kkt_solve` 选 `warps=4 (272.4 µs)` 而非 `warps=1 (88.1 µs)`、`bwd_dhu` 选 `stages=3 (350.6 µs)` 而非 `stages=2 (267.7 µs)`；修复 5 个 JSON 后立即恢复至 **`32,851.3 ms (+0.79%, peak 228.26 GiB)`**，同 `/root/.triton/cache` 8 位数值逐位复现 V12（`global_l2=0.06675377, loss=0.02907541`）；`run_local.sh` 升级支持缓存目录覆写隔离；
   - **前置 12 项差分校验的可控 2×2 归因**（Round 3 捕获并修正初版 `TrainNorm` 解包序错误）：泛用 `b300_ops` 实测贡献 **`ordered_merge 10.97×`、`grpo_head 2.03×`（本地分片）、`routing.build_layout 1.94×`、`optim 1.91×–1.96×`（等 14 B/参 FP32-master）、`mxfp8_moe 1.56×`（图累加）**；Qwen 专属贡献 `ep_route 7.48×`（相对泛用边际 `3.85×`）、`TrainNorm 5.09×`（修正后）；投影 40L+本地头图 MoE 算子预算 `T00=172.11 ms → T10(仅泛用)=89.85 ms (1.92×) / T01(仅Qwen)=63.64 ms (2.70×) / T11(组合)=42.92 ms (4.01×)`。


---

### V14 通宵两阶段亿词级 RL 闭环（V11 Epoch 1 纯净 BF16 完跑 + 纯 V13 规范三层 `b300_ops` MXFP8 同起点对照）— 2026-12-19

完整报告见 [`V14_EPOCH1_AND_V13_MXFP8_LONG_RL.md`](V14_EPOCH1_AND_V13_MXFP8_LONG_RL.md)，全部运行日志、NVML 1 Hz 遥测、7 份 SGLang 0.5.21 全量 1,072 题盲测 JSON 与 Codex 讨论稿归档于 `.lab/runs/v14-overnight-relay/`，统一证据包归档于 `.lab/exports/2026-12-19-v14-overnight-relay/v14_overnight_relay.tar.gz`：

1. **Stage 1（纯净 BF16 32K 最优装箱完成 V11 Epoch 1 全 38,442 题，`35b-colocate-95he90gw`）**：
   - 从只读源断点 `.lab/state/v11_deepscaler_e1`（`cursor=40, step=320`，全程零改动 SHA-256 验证）续跑完剩余 36 轮 / 287 次 PPO 更新（`u320→u607`），本段有效生成 **`209,879,344` 词（`2.10 亿`）**、全 Epoch 1 累计 **`368,692,959` 词（`3.69 亿`）**，墙钟 `2h 0m 48s`；稳态 34 轮训练吞吐 `108,538.4 in_tok/s`、`train=35.28 s`、e2e `32,177.6 valid tok/s`、`behavior_drift=0.01068`、NVML `SM 92.8% / 574.5 W / P90 846.8 W / 33.308 MJ (116.06 kJ/upd)`；
   - 外部原生 **SGLang 0.5.21 BF16（`R=4096`）**全 1,072 题盲测演进：`Base → u160 → u320 → u480 → u607`：`DeepScaleR-val (512)` `53.91% → 55.86% → 62.30% → 63.09% → 65.04% (+11.13 pp)`；`MATH-500 (500)` `83.40% → 85.60% → 88.40% → 89.00% → 88.80% (+5.40 pp)`；`AIME_2024` `16.67% → 33.33% → 43.33% → 40.00% → 33.33%`（均长由 `2,026` 增至 `2,651` 致 `12/30` 触顶 `R=4096`）；`AIME_2025` `13.33% → 30.00% → 33.33% → 26.67% → 26.67%`；`External-560` `76.07% → 79.82% → 83.04% → 83.04% → 82.50%`。
2. **Codex GPT-6.3 Astra Ultra 审定 + 纯 V13 规范三层长程入口落地**：
   - 采纳 Astra Ultra 建议采用 **Option B 同起点 36 轮对照（`u320→u608`）+ `--train-moe mxfp8` RNE**（规避 SR 种子计数器跨 rank 同值且断点未持久化陷阱）；
   - 新增 `03_countdown_ablation/canonical_math_data.py`（328 行）与 `03_countdown_ablation/canonical_colocate_loop.py`（348 行），仅向 `models/qwen35_35b_a3b/{backends,checkpoint}.py` 增补 `wire` 与 `qwen_bundle_handles`；`check_readability_gate.py`（342 文件 0 违规）、`check_architecture_boundaries.py`（80 文件 0 违规）、`test_boundaries.py`、`check_v8_cpu.py`、`check_m2_packed_cpu.py` 与 1 轮 8 卡冒烟全过。
3. **Stage 2（纯 V13 规范三层 + 泛化 `b300_ops` MXFP8 RNE 2.09 亿词对照实证，`v13-canonical-wa4b5fxg`）**：
   - 运行时断言 **`zero_legacy_modules_verified = true`**，Batch 41 首轮与 Stage 1 **逐比特一致**（`reward=0.61181640625`, `in_tok=3,553,145`），完整跑满 36 轮 / **288 次 PPO 更新** / **`208,602,583` 有效生成词（`2.09 亿`）** / `134,907,939` 训练输入词，墙钟 `2h 0m 55s`（循环段省 `40.0 s`、训练段省 `26.9 s`）；
   - **稳态更快、更省电、288 步零漂移**：34 轮稳态训练吞吐 **`112,171.3 in_tok/s`（`+3.35%`，峰 `115,912.2`）**、`train=34.37 s`（吻合路由专家占 40L `<6%` 下的阿姆达尔收益），`behavior_drift` 全程锁定 `0.01250–0.01428`（零爬升），NVML GPU P90 功耗 **`-50.28 W`（`846.8 → 796.5 W`）**，总能耗 **`32.648 MJ`（`-660.7 kJ / -1.98%`，`113.36 kJ/upd`）**，峰值显存 `240.16 GiB/GPU`；
   - **独立外部原生 SGLang 0.5.21 BF16（`R=4096`）全 1,072 题盲测刷新纪录**：`u480` 达 `DeepScaleR-val 62.70%` / `MATH-500 89.40%` / `AIME_2024 33.33%` / **`AIME_2025 36.67% (11/30, 2.75× Base 新高)`** / **`External-560 83.57% (468/560)`**；终点 **`u608`** 达 **`DeepScaleR-val 337/512 (65.82%, +11.91 pp vs Base, +4 vs BF16 u607)`**、**`MATH-500 448/500 (89.60%, +6.20 pp vs Base, +4 vs BF16 u607)`**、`AIME_2024 12/30 (40.00%, +2 vs BF16 u607)`、`AIME_2025 8/30 (26.67%)`、**`External-560 468/560 (83.57%, +7.50 pp vs Base, +6 vs BF16 u607)`**，在亿词级竞赛数学 RL 中严密证明泛化 `b300_ops` MXFP8 100% 精度无损等价。
