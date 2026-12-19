# V13 三层硬边界解耦架构实证报告：`b300_ops / rl_runtime / models/qwen35_35b_a3b`

**日期**：2026-12-19（UTC）
**硬件**：8× NVIDIA B300 SXM6 AC（`sm_103a`，148 SM / 267.69 GiB HBM3e / 1,100 W TDP，NVSwitch 全互联）
**协作模型**：Codex GPT-6.3 Astra Ultra（`gpt-6.3-astra`, `reasoning_effort=max`）— 3 轮 Principal 架构设计/审计（R1 `383,233` + R2 `679,604` + R3 `869,132` tokens）+ 7 路并行实现 Worker（W1–W7 `1,982,814` tokens），累计 **`3,914,783` tokens 全文归档**。
**全量证据目录**：`.lab/runs/v13-decoupled-architecture/`；归档证据包：`.lab/exports/2026-12-19-v13-decoupled-architecture/v13_decoupled_architecture.tar.gz`。

---

## 一、问题提出与动机（为什么必须拆层）

- **背景**：截至 V12，本项目已在单机 8×B300 上完成从底层 `sm_103a` `tcgen05` MXFP8/NVFP4/W8A16 算子到长程竞赛数学 RL（V11-E1 半轮 `u320`：`MATH-500 88.40%`、`AIME24 43.33%`、`AIME25 33.33%`）与 Beat-OSS MoE 训练（`1.50×–1.58×` vs V11 BF16、`109K in_tok/s`）的完整闭环。
- **前因**：但所有能力都平铺在 `01_kernels_cute_ptx/`、`02_whitebox_engine/`、`03_countdown_ablation/` 中，泛用型 B300 硬件原语、模型无关 RL 运行时与 `Qwen3.5-35B-A3B` 专属特化高度耦合（静态导入图审计 `.lab/runs/v13-decoupled-architecture/audits/import_graph.json` 暴露 `01_`/`02_`/`03_` 间存在多条跨层导入、硬编码 `2048/512/64/248320/40/533`、`prepare_assets.CACHE` 与 `.lab/` 路径依赖，以及 `b300_mxfp8_autograd.py` 中 `ws.ensure()` 扩容覆盖 plan 缓冲区的隐藏缺陷）。这带来两大核心问题：
  1. 无法区分哪些收益来自**可沉淀为开源补丁的泛用型 B300 优化**，哪些来自**针对 Qwen3.5-35B-A3B 的模型专属定制**；
  2. 任何想把 B300 算子或同驻 RL 引擎迁移到 DeepSeek-V3、Qwen3-235B、Mixtral 或向上游（SGLang / verl / DeepGEMM / slime）贡献补丁的尝试，都会被 Qwen3.5 专属常量与路径锁死。
- **目标**：在**保证 V10/V11/V12 全部测试、生产续训状态（`.lab/state/v11_deepscaler_e1`，834 GiB 严格只读零修改）与端到端性能零回归**的前提下，将全仓库按单向硬边界重构为三个规范包，并用静态 AST/CUDA 门禁、物理隔离 clean-room 构建、8 族异构模型算子验真、独立 2 层 Toy MoE 端到端验真、8×B300 规范工厂验真与可控 2×2 拆解实证其工程独立性。

---

## 二、与 Codex GPT-6.3 Astra Ultra 的三轮 Principal 协同定稿

所有提示词、完整回复与 stderr 思考日志均逐字节归档于 `.lab/runs/v13-decoupled-architecture/discussions/r{1,2,3}_{prompt.md,reply.md,stderr.log}` 与 `workers/w{1..7}_*`：

| 阶段 | 会话 / Worker | 消费 Tokens | 核心架构裁决与发现 |
|---|---|---:|---|
| Round 1 设计 | `01a28ed8-...` | 383,233 | 确立 `b300_ops ← rl_runtime ← models/<name>` 严格单向 DAG；裁定 `ep_fp8_v10.cu`（12-bit 行偏移 + 6-bit 专家 ID 紧打包）归属 Qwen3.5 专属而非伪泛化；冻结无继承 frozen dataclass 契约 |
| Round 2 细化 | `01a28ed8-...` | 679,604 | 逐文件定稿 38 个 `01_` / 37 个 `02_` 兼容垫片策略与 18 个历史 V1–V9 不动文件清单；定义 `NumericsPolicy(clip_mode, frozen_ar_mode)` 分离历史 `0210ab4` 与 `HEAD` 数值路径；规定 `PlanBuffers`/`ActivationWorkspace` 分离修复 V12 `ws.ensure()` 覆盖 bug |
| Wave 1–2 实现 | W1–W7 并行 | 1,982,814 | 5 路并行落地三层规范代码与全套测试套件，2 路并行落地 `01_`/`02_` 兼容垫片与零回归接线，全部一次通过 0 违规 |
| Round 3 终审 | `01a28ed8-...` | 869,132 | **独立只读深度代码与 CUPTI SQLite 审计**，当场捕获 **4 项 P0 缺陷 + 6 项门禁绕过**：(1) `b300_packed.py` 全局猴子补丁污染 `rl_runtime.PackedBatch`；(2) `build_qwen_bundle()` 缺乏零旧依赖 8×B300 直测；(3) 初版归因脚本 `TrainNorm.apply()` 返回值顺序解包反了（`xn, _` 跳过 RMSNorm 反向致 10.91× 虚高）；(4) `run_v13_beat_oss.py` 覆写了 V12 JSON；(5) 边界门禁 6 处别名/跨模型/尖括号包含绕过。**以上全部 P0/P1 均在本版发布前修复并重新硅片验真！** |

---

## 三、三层硬边界架构与物理目录划分

```text
b300_ops/                     [Layer 1: 19 .py (4,125 L) + 15 .cu/.cuh (2,771 L)]
  ├── __init__.py             Layout, ExpertWeights, Mxfp8MoESpec, VocabSpec, ParamSpec
  ├── libraries.py            KernelLibraries, B300_KERNEL_DIR 解析与 ABI 句柄缓存
  ├── build.py                零第三方依赖 stdlib 独立 sm_103a 构建器（7 个 .so）
  ├── include/                b300_ptx.cuh, nvlink_sync.cuh, ordered_merge.cuh,
  │                           moe_mxfp8_quant.cuh, moe_mxfp8_transpose.cuh
  ├── routing/                通用路由元数据 build_layout + 任意 (H, top_k) merge_by_row / undispatch
  ├── mxfp8_moe/              通用 (H, I, E, top_k) tcgen05 MXFP8 MoE（修复 ws.ensure bug，支持 E>64）
  ├── grpo_head/              任意词表 TP1/2/4/8 融合分块 GRPO/PPO 策略头（修复 high-only clip）
  ├── optim/                  sm_103a 256-bit 融合 AdamW + 可选 pack_scaled
  ├── comm/                   NVSwitch multimem + 认证 TrainAllReducePool（含 frozen_ar_mode）
  └── attention/              B300 TMEM 2-CTA 注意力微内核

rl_runtime/                   [Layer 2: 8 .py (1,715 L), 零模型知识、零 .cu]
  ├── __init__.py             Topology, ModelSpec, Policy, NumericsPolicy, Responses, Microbatch,
  │                           PackedBatch, TrainPlan, TrainBackend, RolloutCache, RolloutBackend,
  │                           OptimizerAdapter, RuntimeBundle
  ├── packing.py              变长打包、对齐段与矩形微批构造
  ├── planning.py             DP-N 负载均衡、Best-Fit 装包与零优势剪枝
  ├── training.py             通用冻结 logpi、梯度累积、全局裁剪与 PPO 更新闭环
  ├── state.py                精确兼容 V11 双槽断点 ABI（原子落盘 + 全组校验）
  └── rollout/shrinking/rolling.py  固定图、缩批图与异步滚动补槽采样调度器

models/qwen35_35b_a3b/        [Layer 3: 17 .py (4,018 L) + 14 .cu/.cuh (3,435 L)]
  ├── __init__.py             QWEN35_SPEC (H=2048, V=248320, 40L), SHARD_BYTES=17,372,518,816, 533/573 归属
  ├── backends.py             build_qwen_bundle() 规范工厂（组合 TrainBackend / RolloutBackend / OptimizerAdapter）
  ├── blocks/packed/decode/mesh/weights/optimizer/checkpoint/ep/ep_fp8/ep_grad/fusion/peer/routed_train/verifier.py
  └── kernels/                12 个 Qwen3.5 专属 .cu + 2 个 .cuh（ep_fp8_v10, decode_*, ep_route*, ep_grad, fast_verify, fusion, peer_sum）

tests/                        [9 .py (1,511 L)]
  ├── architecture/test_boundaries.py         33 项 Python 负例 + 4 项 CUDA 负例 + 3 项隔离导入 + PackedBatch 不可变回归
  ├── b300_ops/test_mxfp8_generality.py       8 族异构模型几何 + 扩容 + W3R + SR 验真
  ├── b300_ops/test_grpo_optim_comm.py        任意词表 TP1/2/4 + TMEM 注意力 + AdamW + TrainAllReducePool
  └── rl_runtime/{toy_moe_model,test_toy_e2e}.py  独立 2 层因果 Toy MoE（零 models.* 导入，DP1 + 2-GPU DP2 精确断点续训）
```

### 静态边界门禁（`03_countdown_ablation/check_architecture_boundaries.py`）

- 结合原有 `check_readability_gate.py`（**339 文件，0 违规**），新增 `check_architecture_boundaries.py`（**80 文件，0 违规**）：
  - **单向依赖强制**：`b300_ops` 仅允许 stdlib + `{torch, cutlass, cuda}`；`rl_runtime` 仅允许 stdlib + `{torch, b300_ops}`；`models/<m>` 仅允许本模型与允许外部库，禁止跨模型导入 `models.<other>` 与旧扁平模块（含 `colocate_loop`、`b300_*`、`01_`–`04_`）。
  - **防绕过加固（Round 3 补强）**：追踪 `import sys as s`、`from importlib import import_module as im` 别名绕过；追踪原生句柄变量禁止在 `assert` 内调用 FFI；同时检查 CUDA 双引号与项目尖括号 `#include <...>` 并动态绑定当前模型内核根目录；校验规范层软链接物理落点未越层。
  - **零全局污染**：`02_whitebox_engine/b300_packed.py` 使用独立兼容容器 `PackedBatch` 与 `_to_runtime()`，绝不猴子补丁修改 `rl_runtime.PackedBatch`（由 `test_no_legacy_mutation()` 独立子进程持续锁死）。

---

## 四、泛用性实证（脱离 Qwen3.5 的硬核证据）

### 1. `b300_ops` 物理 Clean-Room 独立构建与导入
将**仅 `b300_ops/` 单目录**复制到 `/tmp/v13_cleanroom`（`rl_runtime/`、`models/`、`01_`–`03_` 物理不存在），运行 `python3 -I -B -m b300_ops.build --out /tmp/v13_cleanroom/lib`：**7/7 `.so` 零错误编译**，并在 `-I` 隔离解释器中成功导入全部 7 个子模块。

### 2. `b300_ops.mxfp8_moe` 8 族异构模型 B300 硅片实测（`benchmarks/b300_ops_mxfp8_generality.json`）

| 模型几何族 | `(H, I, E_local, top_k)` | 路由后端与配方 | `y` cos | `dX` cos | `dW_up` cos | `dW_dn` cos | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| Qwen3.5-35B-A3B | `(2048, 512, 64, 8)` | `mxfp8` (`M4-pair / W4R7`) | 0.9986+ | 0.9985+ | 0.9990+ | 0.9992+ | PASS |
| **DeepSeek-V3** | `(7168, 2048, 64, 8)` | `mxfp8` (`M4-pair / W4R7`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| **Qwen3-235B-A22B** | `(4096, 1536, 32, 8)` | `mxfp8` (`M4-pair / W4R7`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| **Mixtral-8x7B** | `(4096, 14336, 8, 2)` | `mxfp8` (`M4-pair / W4R7`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| 非 2 幂专家与槽数 | `(2176, 640, 17, 3)` | `mxfp8` (`M1-128 / W1`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| 大专家数 `E=128` | `(2048, 512, 128, 4)` | `mxfp8` (设备规划 `_torch_plan`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| 最小块边界 | `(1024, 128, 1, 1)` | `mxfp8` (`M1-128 / W1`) | ≥0.9977 | ≥0.9977 | ≥0.9977 | ≥0.9977 | PASS |
| 非 128 对齐显式回退 | `(2064, 528, 7, 3)` | `bf16` 显式参考路径 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | PASS |

同步通过动态扩容回归测试（根治 V12 `ws.ensure()` 覆盖 plan bug）、`B >= 384` 触发 `W3R` 路径与双流 PTX 9.0 `cvt.rs` SR 验真。

### 3. `b300_ops.{grpo_head,optim,comm,attention}` B300 实测（`b300_ops_grpo_optim_comm_{tp1,8gpu}.json`）
- **GRPO/PPO 头**：覆盖 `V ∈ {32000, 128256, 151936, 248320}`、TP1/TP2/TP4（TP1 自动跳过全部集合通信，修复仅开 `ppo_clip_high` 裁剪逻辑），`logp_max_error <= 1.91e-6`。
- **TMEM 注意力 / AdamW / 通信**：40 组 TMEM 注意力全部通过；4 步 AdamW 与 TP4 认证 `TrainAllReducePool` + TP2 回退全部通过。

### 4. `rl_runtime` 独立 2 层因果 Toy MoE 端到端与精确断点续训（`tests/rl_runtime/test_toy_e2e.py --gpu`）
使用完全独立的 2 层因果 Toy MoE（`H=512, I=384, E=8, top_k=2, V=32000, D=64, G=3`，`sys.modules` 中 **0 个 `models.*` 模块**）在 B300 GPU 上验证完整 `FixedDecoder` / `ShrinkingDecoder` / `RollingDecoder` + `plan_training` + `freeze_logpi` + `train_colocated` + `save_state`/`load_state` 断点续训：
- **单卡 DP1**：`81/81` 张量 `exact_match: true`；
- **双卡 DP2**：两张卡各自 `80/80` 张量 `exact_match: true`。

---

## 五、Qwen3.5-35B-A3B 零回归与三项深度剖析发现

### 1. 全量功能、ABI 与 8×B300 实跑零回归矩阵

| 验收项目 | 规模 / 模式 | 实测结果 | 证据文件 |
|---|---|---|---|
| 旧版 CPU 测试全集 | 11 套测试 + `check_v9_p4_flow` SASS | **11/11 PASS**；`optim_b300.so` 保持 `sm_103a`、0 溢出、`LDG/STG.E.ENL2.256`、581 FP 指令 | `logs/v13_cpu_*.log` |
| Qwen `.so` 符号与机器码对账 | 12 `.so` vs `baseline_cache` | `31/31` C 导出符号、`72/72` GPU 函数完全一致 | `workers/w4_reply.md` |
| CUDA 图变长位置 & M2 打包 | 1×B300 / 4×B300 | `check_v11_varpos_gpu`: 12/12 PASS；`check_m2_packed_gpu`: PASS | `logs/v13_{varpos,m2_packed}_gpu.log` |
| 40 层 MXFP8 梯度门禁 | 8×B300 加载 834 GiB V11 状态 | 隔离 RNE `0.998178–0.998556`；SR `0.997929–0.998493`；耦合 `0.02102828 vs 0.02102831 (0.00014%)` | `benchmarks/v13_40layer_grad_parity.json` |
| 单卡 6 路 `r41` Beat-OSS | GPU 0（4 实采 + 2 缩放直方图） | L20 6 位余弦与 V12 精确一致（`y=0.998621, W6A8=0.998521`）；累加端到端图执行 **`1.50×–1.58×` vs V11 BF16**；等 FP32 权梯度 6-GEMM `0.992×–1.085×` vs 预打包 DeepGEMM（原 V12 JSON 已从备份包独立恢复，SHA-256 与 V13 严格分离） | `benchmarks/v13_beat_oss.json` |
| **规范 `build_qwen_bundle()` 8×B300 直测** | **0 旧模块泄漏**（无 `01_–03_` / `b300_*`） | 只读恢复 V11 `40/320` → `FixedDecoder` W8A16 图采样 → `plan_training` + `freeze_logpi` + `train_colocated` (MXFP8) 更新至 `321` → `rollout.refresh()=3.945 ms` / `train.refresh()=1.466 ms` → 二次图重放 PASS | `benchmarks/qwen_bundle_e2e.json` |
| **V11-E1 实盘只读续训 + 整批滚动采样 + 原子存盘** | 8×B300 完整生产入口 `colocate_loop.py`，`R=4096, 512 槽` | 恢复 `cursor=40, step=320` (`533` 参、`17,372,518,816 B`) → 第 41 批 `4,096` 条 DeepScaleR-clean 轨迹（`occupancy=87.53%`, `eos=3,736`, `reward=0.6157`, `b_drift=0.01038`, `fp8_refresh=3.90 ms`）→ 8×PPO 更新至 `cursor=41, step=328` → 8 分片字节数与 V11 **逐字节完全一致**（`55,917,194,371 / 191 / 239 B`），原 `.lab/state/v11_deepscaler_e1` SHA-256 与 mtime 零改动 | `v11_resume_check/resume_verification.json` |

> **历史 `0210ab4` 数值口径说明**：上述 V11 实盘续训验证的是当前默认生产策略（`foreach_fp32` + `pool`）。若需复现历史 `0210ab4` 数值路径，显式启用 `--clip-mode per_tensor_fp64 --frozen-ar-mode nccl` 即可切换；同时需明确 MXFP8 硬件随机舍入计数器不在 V11 断点契约之内（已保持旧 ABI 零变更）。

### 2. 长程排查发现 #1：Nsight CUPTI 捕获 FLA Triton 工作负载无关 Autotune 缓存串扰（`-818 ms` 回收）
- **现象**：首次在 8×B300 上通过 `run_local.sh` 重放 `r41_rescored`（MXFP8 32K）时，V13 `train_ms = 33,669.5 ms` 比 V12 `32,594.6 ms` 慢 `+1,075 ms`（+3.30%），而 V13 BF16 32K（`34,192.9 ms`）反而比 V12 BF16（`34,340.1 ms`）快 `-147 ms`。
- **Trace 定位**：采集全 8 卡 Nsight Systems Trace（`traces/v13_mxfp8_r41_32k/v13_mxfp8_r41_32k.nsys-rep`），直接查询 V12 与 V13 的 CUPTI SQLite `CUPTI_ACTIVITY_KIND_KERNEL` 发现：V13 自研 MXFP8 核与 `TrainAllReducePool` 全部持平或更快（单个被剖析的 `update_1` 总耗时 `4,618 ms` vs V12 `4,900 ms`），全部退化来自第三方 FLA `packed_delta` 内的两个 Triton 核：
  - `chunk_gated_delta_rule_fwd_kkt_solve_kernel`（同网格 `(516, 8, 1)`，480 次）：V12 `blockX=32 (warps=1)` 耗时 **`88.07 µs`** vs V13 `blockX=128 (warps=4)` 耗时 **`272.41 µs`（3.09× 慢）**；
  - `chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`（同网格 `(4, 72, 1)`，360 次）：V12 `smem=70,164 B (stages=2)` 耗时 **`267.70 µs`** vs V13 `smem=128,024 B (stages=3)` 耗时 **`350.56 µs`（1.31× 慢）**。
- **根因（工作负载相关的 Autotune 缓存串扰）**：核查 FLA 源码（`fla/ops/gated_delta_rule/chunk_fwd.py:30–39`、`fla/ops/common/chunk_delta_h.py:348–358`）确认其 `@fla_cache_autotune` 的缓存键**不包含序列长度 `T`**。`.lab/cache/triton` 中 5 个关键 `.autotune.json` 在短序列负载下测出 `11–23 µs` 并缓存了高 warp/高 stage 配置，在长序列 `T=32,768` 上严重退化（原缓存与生产缓存均已备份至 `audits/poisoned_triton_autotune/`）。
- **修复与对照账本（诚实分列各次运行，不混并数字）**：

| 8×B300 `r41_rescored` 32K 8-Update 运行 | Triton 缓存来源 | `train_ms` | 相对 V12 | Peak Alloc | `global_l2` | `loss` |
|---|---|---:|---:|---:|---:|---:|
| V12 MXFP8 dual（基线） | `/root/.triton/cache` | 32,594.6 | — | 228.64 GiB | `0.06675377` | `0.02907541` |
| V13 MXFP8 warm（修复前） | `.lab/cache/triton`（串扰） | 33,669.5 | +3.30% | 228.14 GiB | `0.07328291` | `0.02906668` |
| **V13 MXFP8 repaired（修复 5 个 JSON 后）** | `.lab/cache/triton`（已修复） | **32,851.3** | **+0.79%** | **228.26 GiB** | `0.06184411` | `0.02906502` |
| **V13 MXFP8 matched Triton** | `/root/.triton/cache`（同缓存） | **33,232.8** | **+1.96%** | **228.26 GiB** | **`0.06675377`** | **`0.02907541`** |
| V13 BF16 32K（对照组） | `.lab/cache/triton` | 34,192.9 | -0.43% vs V12 BF16 | 208.51 GiB | `0.06374464` | `0.02903835` |

同时已将 `03_countdown_ablation/run_local.sh` 升级为尊重外部 `TRITON_CACHE_DIR` / `CUTE_DSL_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `B300_KERNEL_DIR` 覆盖，防止单元测试与生产长序列共用同一缓存目录。

### 3. 长程排查发现 #2：`cProfile` 揭示 CuTe Python DSL 单层 Eager 发射预算
在真实 Layer 20（`T=12,800`）单层孤立 Eager 剖析中，`Mxfp8RoutedInPlaceFn` 连续 40 次调用总 GPU 核时间约 `0.529 ms/层`（图基准 `v13_beat_oss.json` 实测累加端到端 `0.547 ms` vs V11 BF16 `0.853 ms = 1.56×`），但孤立单层 Eager 墙钟约 `1.225 ms/层`，差距（`~0.70 ms` 优化预算）由三部分构成：CuTe Python DSL 参数打包（`buffer_ptr`/`make_ptr`/`generate_execution_args`）、重复 `torch.cuda.current_stream()` 查询，以及 `PlanBuffers.build()` 中 `self.kb[e].item()` 同步回读。该预算在 `T=25.6K–32.8K` 大包及 40 层异步反传中大部分被隐藏，但在小 `T` Eager 场景显著可见，直接指明了 V14 的第二优先级优化方向。

---

## 六、可控 2×2 归因拆解：泛用 `b300_ops` vs Qwen3.5 专属特化

**严格方法论与前置差分门禁**：所有计时均在单张 B300 GPU 0、真实 `r41` Layer 20 生产张量（`layer20_rank0.pt`, `T=12,800, H=2048, I=512, E_local=64, E_global=256, top_k=8`）、合成 TP4 本地词表分片（`V_local=62,080, tp_group=None`，不含 TP 集合通信）与 537M 参数优化器上执行（完整数据见 `benchmarks/v13_two_layer_attribution.json`）。Round 3 审计发现初版脚本误将 `fusion.TrainNorm.apply()` 返回的 `(residual, out)` 解包为 `xn, _` 跳过 RMSNorm 反传，现已彻底修正为 `_, xn = fusion.TrainNorm.apply(...)` 并在计时前强制执行 **12 项差分正确性断言**（全部 PASS：`TrainNorm` `out/dx/dw_cos = 1.000000`；`routing` `ends` 精确相等、`prob_cos = 1.000000`；`ordered_merge_cos = 0.999996`；`grpo_head` `d_hidden/d_head_cos = 1.000000`；`mxfp8_moe` `y=0.998621, dx=0.998514, dp=0.998730, dw_up=0.998978, dw_dn=0.999240`）。

### 1. 逐算子精确归因表（严格区分等精度优化与低精度优化）

| 归属层 | 算子 / 优化项 | 对比口径与精度说明 | 基线 (ms) | 优化后 (ms) | 实测加速比 | 可迁移范围 |
|---|---|---|---:|---:|---:|---|
| **泛用 `b300_ops`** | `routing.merge_by_row` | 等 BF16 vs PyTorch `index_add_`（`T=12800, k=8`） | 0.5004 | 0.0456 | **10.97×** | 任意 `(H, top_k)` MoE |
| **泛用 `b300_ops`** | `grpo_head.policy_head_fast` | 等 BF16/FP32 本地分片（`V_local=62080, tp=1`） | 16.7144 | 8.2350 | **2.03×** | 任意词表与 TP1/2/4/8 |
| **泛用 `b300_ops`** | `routing.build_layout` | 等 INT32 路由表 vs PyTorch `argsort+bincount` | 0.8202 | 0.4221 | **1.94×** | 任意 `(E, top_k)` MoE |
| **泛用 `b300_ops`** | `optim` 256-bit 融合 AdamW | **等持久态 14 B/参**（FP32 master + FP32 m/v + BF16 wire，537M 参，wd=0） | 4.4165 | 2.3159 (pack+step) / 2.2501 (step) | **1.91× / 1.96×** | 任意 BF16/FP32 模型（注：仅 BF16 无 master 的 6 B/参 `torch.AdamW(fused)` 为 1.619 ms） |
| **泛用 `b300_ops`** | `mxfp8_moe` `tcgen05` 层 | **MXFP8 vs BF16**（CUDA 图累加端到端，真实 L20） | 0.8531 | 0.5471 | **1.56×** | 任意 128 对齐 `(H, I, E, top_k)` MoE |
| **Qwen 专属 `models/`** | `ep_route.so` | 等 BF16/FP32 融合路由（`E=256, k=8, local=64`） | 0.8202 (PT) / 0.4221 (Gen) | 0.1097 | **7.48× / 3.85×** | Qwen3.5（V14 可参数化升格泛用） |
| **Qwen 专属 `models/`** | `TrainNorm` (`fusion.so`) | 等 BF16 Gemma 风格 `1+w` RMSNorm（修正后完整前反向） | 1.0711 | 0.2103 | **5.09×** | Qwen3.5（对标 PyTorch 急切实现，未对标外部融合核） |

### 2. 2×2 组合拆解表（明确区分单层实测与 40 层投影预算）

> **重要方法论声明**：下表 40 层 + 1 本地词表头为**投影算子预算（projected component budget）**，由单层 L20 实测 × 40 + 1 个本地词表分片（不含 Attention/DeltaNet/TP 通信）合成，且因子 A 同时包含实现优化与 MXFP8 精度变化，非乘性因子仅作描述性统计，不代表端到端整机训练倍数。

| 2×2 单元 | 实测单层 Eager 8-mb (ms) | 相对 `T00` | 投影 40L+本地头（图 MoE 预算，ms） | 相对 `T00` |
|---|---:|---:|---:|---:|
| `T00` PyTorch 参考基线 | 3.8850 | 1.00× | 172.1139 | 1.00× |
| `T10` **仅泛用 `b300_ops`**（`build_layout + mxfp8_moe + grpo_head`） | 2.3424 | **1.66×** | 89.8482 | **1.92×** |
| `T01` **仅 Qwen 专属**（`TrainNorm + ep_route + ep_grad BF16`） | 1.1762 | **3.30×** | 63.6400 | **2.70×** |
| `T11` **泛用 + Qwen 组合** | 1.3682（含单层 Eager Python 发射开销） | **2.84×** | 42.9202 | **4.01×** |
| 边际增益：在 Qwen 专属上叠加泛用 `b300_ops` (`T01/T11`) | 0.86×（小 `T` Eager 受发射开销制约） | — | **1.48×**（`-20.72 ms/微批`） | — |
| 边际增益：在泛用 `b300_ops` 上叠加 Qwen 专属 (`T10/T11`) | 1.71× | — | **2.09×**（`-46.93 ms/微批`） | — |

### 3. 系统级归属全景（端到端 RL 收益的真实来源）
- **可沉淀到通用开源框架的 `rl_runtime + b300_ops` 收益**：单进程同驻零 IPC（消除跨进程 13.47–60 s 权重序列化）、异步滚动补槽（`R=4096` 实测 `87.53%` 槽位占用率）、Best-Fit 变长打包 + 零优势剪枝（`r41` 训练耗时从 `~49 s` 降至 `34.2 s`）、`tcgen05` MXFP8 MoE（再降至 `32.6–32.9 s`，图内 `1.50×–1.58×` vs BF16）、融合分块 GRPO 策略头（本地 `2.03×`）、`sm_103a` 256-bit 融合 AdamW（等 14 B/参角色 `1.91×–1.96×`）、`TrainAllReducePool`。
- **明确隔离在 `models/qwen35_35b_a3b/` 的模型专属收益**：40 层 3:1 GatedDeltaNet + FullAttn 混合调度、`D=256` 门控 GQA 解码（`decode_attn.cu`）、卷积+递推融合解码（`decode_conv_delta.cu`）、W8A16 12-bit/6-bit 紧打包解码（`ep_fp8_v10.cu`）、共享专家融合（`decode_shared_moe.cu`）、固定 `E=256, k=8` 路由核（`ep_route.cu`）与 `17,372,518,816 B` 线序布局。

---

## 七、V14 上游化与开源补丁路线图（经 Round 3 定稿排序）

| 优先级 | 泛化 / 上游贡献目标 | 预估工作量 | 实测依据与预期收益 |
|---:|---|---|---|
| **1** | **FLA 工作负载感知 Autotune 键 + 缓存隔离 PR** | 3–7 天 | 根治短/长序列缓存串扰导致的 **`-818 ms`（~2.4% 训练耗时）** 退化 |
| **2** | **`b300_ops.mxfp8_moe` 缓存准备参数 / C++ 发射器与设备端规划** | 2–4 周 | 压缩单层 Eager `~0.70 ms` Python CuTe 发射 + `kb[e].item()` 同步预算，直接放大 `T=8K–16K` 收益 |
| **3** | **通用参数化融合 Top-K 路由与有序派发核（升格至 `b300_ops.routing`）** | 2–3 周 | 缩小泛用路由与专属 `ep_route.so` 间实测 **`0.312 ms/层`** 差距，适配 SGLang / vLLM |
| **4** | **`b300_ops` 独立 Wheel (`pyproject.toml`) + `verl` GRPO 策略头集成** | 1–3 周 | 零模型依赖即插即用，提供本地实测 **`8.48 ms`（2.03×）** 无损策略头提速 |
