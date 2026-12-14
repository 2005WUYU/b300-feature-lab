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
   - `delta` 解码在 30 层 Gated DeltaNet 上调用 `fused_recurrent_gated_delta_rule` 后执行 `cache[prefix][1].copy_(state)`，31 步×30 层×32 MiB = **29.76 GB** 冗余 D2D 复制。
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
- **实锤发现 #2（DeltaNet 状态拷贝与 5 核串行）**：30 层×31 步 = 930 次调用中，`fused_recurrent` 13.98 ms + **930×32 MiB（29.76 GB）D2D 拷贝 6.53 ms** + `delta_gates` 2.01 ms + `elementwise` 2.74 ms + `layer_norm_gated` 2.07 ms = **~27.3 ms**（在冷 L2 单卡实测中更高达 `48.67 us/层 ≈ 45.27 ms`）！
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
|**V1-A+B (`--fast-optim --fast-moe`)**|**238.88**|**299.32**|**31.85**|**619.59**|**-29.33% (-98.88 ms)**|**-13.89% (-100.78 ms)**|**2068.52 (-13.64%)**|**173.40 (-12.03 GiB)**|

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
- **V2-B（`decode_delta.cu`，64 regs/0 spill，`LDG.E.ENL2.256`/`STG.E.256` + `MUFU.EX2`）**：直击 30 层 DeltaNet 状态 29.76 GB 拷贝与 5 核串行——单卡 30 层冷 L2 实测已率先跑出 **`48.674 → 16.452 us/层`（`2.96×` 提速，`4,079 GB/s` 达 `66.9%` SOL，预计直省 `~30 ms`）**，精度对齐至 1 ULP！
- **V3（`ep_nvfp4.cu`，40/58/84 regs/0 spill，原生 `F2FP.F16.E2M1.UNPACK_B` + `FFMA2`）**：直击 35B 路由专家（单层 384 MiB → `108 MiB` 驻入 `126.5 MiB` 统一 L2）与 4 对卡 Direct-IPC（17.37 GB → `5.80 GB/卡` 压缩 `2.997×`）。

---

## 迭代 2（版本 V2）：35B 单步解码 Full Attention、原位 DeltaNet 与双路小投影融合（01:46Z–02:19Z，已完成审查与推送）

> 详细实验数据与离线复算入口见 [V2_DECODE_OPT.md](V2_DECODE_OPT.md)，原始 16 MiB SFTP 证据包见 `.lab/exports/2026-12-14-v2-decode-opt/v2_decode_opt.tar.gz`（SHA256 `655be0a50c581fac3ed1585510faade58d2d67954e294593ea647cbb076985bc`）。

### 1. 怎么想到可能出现什么问题 & 从何种 Trace 现象验证
在 V1 将 35B 训练压至 `238.88 ms` 后，采样端（`299.32 ms`，其中 31 步解码 `283.38 ms`）成为整步最大瓶颈。逐层解剖基线 `sampler.sqlite` 的第 3 层 Full Attention 与第 1 层 Gated DeltaNet 解码时间线，精准锁定三处高杠杆黑洞：
1. **10 层 Full Attention 退化为 Math FP32 SDPA（`60.64 ms`，8,060 个核）**：`F.scaled_dot_product_attention(..., attn_mask=mask, enable_gqa=True)` 在 `head_dim=256`、`H_q=4`、`H_kv=1`、`CAPACITY=256` 下每层发射 **26 个内部通用核**（KV 4 倍 GQA 复制 `7.62 ms`、KV 转 FP32 `23.65 ms`、缩放 `7.19 ms`、FP32 GEMV `10.34 ms`、掩码与 Softmax `6.80 ms`、KV `index_copy_` `1.92 ms`、门控 `2.07 ms`），而位置 160 时有效 KV 仅 10.55 MB。
2. **30 层 Gated DeltaNet 5 核串行 + 29.76 GB 冗余状态拷贝（`27.32 ms` Trace / 冷 L2 实测 `31.33–48.13 us/层`）**：`delta_gates`（`2.01 ms`）+ `V` 连续化（`2.74 ms`）+ FLA `fused_recurrent`（`13.96 ms`）+ **`930 × 32 MiB = 29.76 GB` `cache[prefix][1].copy_(state)`（`6.53 ms`）** + `layer_norm_gated`（`2.07 ms`）。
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
  - `32 MiB` 状态 D2D 拷贝 **`930 次（6.53 ms，29.76 GB）→ 0`**；
  - Full Attention 内部核 **`8,060 次（60.639 ms）→ 620 次（3.038 ms，19.96× 加速）`**；
  - DeltaNet 递推+拷贝+归一化 **`27.316 ms → 13.351 ms`（`14.36 us/层`，`4,674.73 GB/s`，`76.63% SOL`）**；
  - `in_proj_a/b` 小投影 **`10.505 ms → 2.004 ms`（`5.24×`）**；
  - **门禁**：`check_readability_gate.py` 扫描 153 文件 **违规 0 项**；SFTP 证据包 `.lab/exports/2026-12-14-v2-decode-opt/v2_decode_opt.tar.gz`（16 MiB）SHA256 验证通过。

### 5. 循环迭代：V2 之后的新瓶颈定位（转入版本 V3）
查看 V2 之后的 GPU4 Trace（`trace-v2`）：
- **第一大剩余解码瓶颈**：`device_kernel`（40 层 64 路由专家 BF16 `F.grouped_mm` 2,480 次 = **`59.63 ms`** + `prepare_grouped_gemm_data` ~`3.9 ms` + `activate` ~`3.6 ms` = **`~67 ms`**，占剩余解码 **34%**！）；
- **第二大剩余跨卡同步瓶颈**：`17.37 GB/卡` BF16 Direct-IPC 刷新（**`31.86 ms`**）+ 逐字节 NCCL 核验（**`42.71 ms`**）= **`74.57 ms`**！
- **并行预研已先期完成 V3 两轮内核演进与 NCU L2 实证**：
  - **V3-iter1（CUDA 核 `FFMA2`）** 实测 `T=64` 冷 L2 `97.25 us`（`1.23×` vs BF16）、`T=512` `540.84 us`（`0.22×`），标度律诊断命中 **`11.9 TFLOP/s` CUDA 核反量化墙**；
  - **V3-iter2（`HMMA.16816` W4A16 TensorCore + 原生 `F2FP.F16.E2M1` + 多 CTA 量化）** 突破算力墙：`T=64` 冷 L2 **`119.81 → 46.08 us`（`2.60×`）**、`T=256` 冷 L2 **`136.19 → 82.94 us`（`1.64×`）**、`T=512` 冷 L2 **`135.17 → 92.16 us`（`1.47×`）**，40 层量化从 `10.94 → 6.30 ms`（`1.74×`）；反例实测原生 `F2FP.F16.E2M1`（`37.9 us`）快于软件 `PRMT` LUT（`72.5 us`）`1.91×`；
  - **NCU 硅片实测**：单层 DRAM 读 `405.15 → 114.12 MB`（**`3.55×`**）、写 `18.21 → 2.58 MB`（**`7.06×`**）；`T=64` 跨波次 Wave 2 `L2_hit` 从 BF16 `14.5%` 跃升至 **`37.98%`**（DRAM 读降至 **`54.69 MB`，`5.89×` 降幅**），同时观测到 B300 双 Die `2 × 63.25 MiB` L2 在工作集增至 64 专家（`108 MiB`）时的跨 Die 逐出边界。
- 立即合入 V3 全部预验证模块，发起 **8 卡 35B NVFP4 路由专家 + `5.80 GB/卡` 流水线压缩 Direct-IPC** 终极实测！
