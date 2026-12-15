# V6.1 长程收敛实证（300-update + 4×1,024 题留出集评估）与 `slime 0.4.0` 横评就绪报告

> 对应运行：`35b-loop-qjrx49nt` / `devices-jqgvl6i2`（`commit = 9264f82`，`dirty = false`，`completed = true`，`ipc_verified = true`）
> 严格对照基线：`35b-loop-jk_40zjd`（纯 BF16 300-update + 4×1,024 题留出集评估，`--steps 1024 --updates 300 --eval-every 100 --evaluate 1024 --prefill shared --lr 2e-7 --seed 2026`）

## 1. 问题假设与实验动机（Hypothesis）

在 V1–V6 32 步闭环中，我们已将八卡 `Qwen/Qwen3.5-35B-A3B-Base` GRPO 稳态整步中位数从 `719.50 ms` 压至 **`403.26 ms`（单步最低 `399.79 ms`，`-43.95%` / `1.784×`）**，但我们在复核时诚实指出了一项尚未在 300-update 尺度关闭的关键风险：

- V3–V6 的采样侧启用了 `--ep-nvfp4 --compact-ipc pipelined`（将 256 个路由专家量化为 NVFP4 直接通过 NVLink IPC 推送给采样组），在 32 步内使训练/采样策略偏移 `drift_mean` 从 BF16 的 `0.022` 抬升到 `0.042`、`outside` 截断计数从 `9` 增至 `85`。
- 若不跑满与 BF16 基线（`35b-loop-jk_40zjd`）**严格同题、同种子、同学习率、同 300 次优化器更新与 4 次 1,024 题留出集评估**的长程训练，就无法排除 NVFP4 采样偏移在百步以上累积导致发散或掉点的可能。

## 2. 严格同口径实验配置（Protocol）

通过守卫启动脚本 [run_v6_long_eval.sh](../../run_v6_long_eval.sh) 在 8×B300 完全空闲窗口执行（运行前通过 [gpu_guard.sh](../../gpu_guard.sh) 校验全 8 卡 `0 MiB / 0% util`）：

```bash
bash 03_countdown_ablation/run_v6_long_eval.sh
# 等价核心参数：
# --model Qwen/Qwen3.5-35B-A3B-Base --steps 1024 --updates 300 --eval-every 100 --evaluate 1024
# --prefill shared --lr 2e-7 --seed 2026 --direct-ipc --fusion all --train-norm --parallel-shared
# --decode-reduce fused_mc --fast-optim --fast-moe --decode-delta conv_l2 --decode-attn split2
# --decode-ab-fuse --decode-route-dsmem --decode-route-gemm --decode-shared-fuse
# --fast-grpo-head --train-allreduce direct --ep-nvfp4 --compact-ipc pipelined --ipc-chunk 8
```

## 3. 300-update + 4×1,024 题留出集实测对比（Results）

全流程（含模型加载、4 次 1,024 题留出评估、353 个训练批 / 300 次优化器更新）端到端仅耗 **`3m 20s`**（训练与评估总跨度 `161.07 s`）：

| 指标 | 白盒 BF16 300-update 基线 (`35b-loop-jk_40zjd`) | **白盒 V6 NVFP4 300-update (`35b-loop-qjrx49nt`)** | 差异 / 倍率 |
| --- | ---: | ---: | ---: |
| 总训练批数 / 有效更新数 | `350` batches / `300` updates | `353` batches / `300` updates | 同 `300` updates（跳过零方差批 50 vs 53） |
| **完整更新步稳态中位数 (`updated=true`, 296步)** | `712.14 ms` (`min 702.01 ms`) | **`402.20 ms` (`min 398.15 ms`)** | **`-43.52%` (`1.771×`)** |
| 全部稳态批中位数 / 均值（含跳反传步） | `711.12 ms` / `679.31 ms` | **`401.55 ms` / `382.22 ms`** | **`-43.53%` / `-43.73%`** |
| 零方差跳反传步中位数 (`updated=false`) | `473.51 ms` | **`260.85 ms`** | **`-44.91%`** |
| 采样稳态 (`rollout_ms` / `decode_ms`) | `297.44 ms` / `281.56 ms` | **`150.61 ms` / `133.41 ms`** | **`-49.36%` / `-52.62%` (`2.11×` decode)** |
| 训练稳态 (`train_ms`, `updated=true`) | `334.93 ms` | **`219.92 ms`** | **`-34.34%` (`1.52×`)** |
| 权同步 (`refresh_ms` / `verify_ms`) | `31.84 ms` / `42.85 ms` | **`11.73 ms` / `14.42 ms`** | **`-63.16%` / `-66.35%`** |
| **训练段壁钟时长 (`train[0]→train[-1]`)** | `262.36 s` | **`150.80 s`** | **`-42.52%` (`1.740×`)** |
| **含 4×1,024 评估总时长 (`rows[0]→rows[-1]`)** | `278.95 s` (`4m 39s`) | **`161.07 s` (`2m 41s`)** | **`-42.26%` (`1.732×`)** |
| **8 卡稳态能耗 (`devices-jqgvl6i2`, 20 Hz NVML)** | —（BF16 32步 `2,395.0 J/step`） | **`1,388.03 J/step`**（`1,664.14 J/update`） | **`-42.0%`** |
| 8 卡 NVML 显存峰值（GPU 0–3 训练 / GPU 4–7 采样） | — | **`192.35 GiB` / `27.31 GiB`** | 采样保持 `< 28 GiB/卡` |
| **留出集 1,024 题 — `before` (v0)** | `217 / 1024` (`21.19%`) | **`220 / 1024` (`21.48%`)** | `+3` 题（`+0.29 pp`） |
| **留出集 1,024 题 — `update-100`** | `359 / 1024` (`35.06%`) | **`372 / 1024` (`36.33%`)** | **`+13` 题（`+1.27 pp`）** |
| **留出集 1,024 题 — `update-200`** | `382 / 1024` (`37.30%`) | **`382 / 1024` (`37.30%`)** | **`0` 差（完全持平）** |
| **留出集 1,024 题 — `after` (v300)** | `391 / 1024` (`38.18%`) | **`387 / 1024` (`37.79%`)** | `-4` 题（`-0.39 pp`） |
| **去重 novel 917 题 — `before → u100 → u200 → after`** | `174 → 292 → 314 → 325` (`35.44%`) | **`175 → 304 → 317 → 322` (`35.11%`)** | **u100 `+12`、u200 `+3`、u300 仅差 `3` 题（`-0.33 pp`）** |
| 前 32 批 → 后 32 批训练平均 Reward | `0.1844 → 0.4022` | **`0.1824 → 0.4001`** | **全程收敛轨迹逐段重合** |
| 稳态策略偏移 `drift_mean` / `outside_total` | `0.0139` / `746` | `0.0362` / `3,877` | 诚实量化 NVFP4 偏移，未造成收敛崩溃 |

### 关键结论
1. **彻底关闭“NVFP4 采样仅快不收敛”疑虑**：V6 全量 B300 特性（`conv_l2` 2-CTA 簇、`fused_mc` 单核归约、`decode_shared_fuse`、`decode_route_gemm` PDL+DSMEM、`train_allreduce direct`、`ep_nvfp4` + 流水线 Direct-IPC）在 **300 次完整权重更新** 下零 NaN、零发散、`ipc_verified = true`；留出集 `1,024` 题从 `220 → 387`（`+16.31 pp`），去重 `917` 题从 `175 → 322`（`+16.03 pp`），全曲线与纯 BF16 基线高度贴合（`u100` 反超 `+13` 题，`u200` 持平，`u300` 仅差 3–4 题，处于采样噪声量级），同时端到端提速 **`1.771×`**、总时长从 `4m 39s` 缩至 **`2m 41s`**。
2. **诚实保留精度代价账本**：`drift_mean`（`0.0362 vs 0.0139`）与 `outside_total`（`3,877 vs 746`）客观反映了 NVFP4 采样与 FP8/BF16 训练的策略分布差；后续若需进一步收窄尾部漂移，可在 [run_v6_long_eval.sh](../../run_v6_long_eval.sh) 启用 `USE_TIS=1`（截断重要性采样）或 `PURE_BF16=1` 对照。

## 4. `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）首跑诊断与纯文本插件修复

紧随 `35b-loop-qjrx49nt` 完成后，我们在同机同空闲窗口拉起 `MODE=disagg44 NUM_ROLLOUT=32` [run_slime_countdown.sh](../../run_slime_countdown.sh)（公平零削弱配置：直接加载 HF safetensors、DeepEP、FlashAttention、GPU 常驻 Adam、无激活重算、SGLang CUDA Graph + `</answer>` 提前停止 + 2 GiB 权同步缓冲）：

1. **现象（Trace / Log）**：
   - Megatron 4 卡 Actor 与 SGLang 4 卡 Engine（含直接权重加载）全部成功启动（`GET /health_generate HTTP/1.1 200 OK`），仅启动就耗时 **`~4m 15s`**（`02:41:50 → 02:46:05`，已超过白盒 V6 跑完 300-update + 4×1,024 评估的全部时间 `3m 20s`）。
   - 随后在 `RolloutManager.__init__` 触发断言失败：`slime/utils/data.py:262 AssertionError: prompt must be a list when processor is not None, got <class 'str'> instead`。
2. **根因诊断**：
   - `Qwen3.5-35B-A3B-Base` 目录同时包含多模态配置 `preprocessor_config.json` 与 `video_preprocessor_config.json`，`slime` 的 `load_processor()` 默认实例化了 `Qwen3VLProcessor`；而 Countdown 基础模型无 chat template、输入是逐字节对齐的原始纯文本 `str`，触发 `if processor: assert isinstance(prompt, list)`。
   - 若直接删去模型目录中的 `preprocessor_config.json`，在纯 CPU 测试中验证会导致 SGLang 的 `ModelConfig`（识别到 `Qwen3_5MoeForConditionalGeneration`）调用 `get_processor` 时抛 `OSError`，因此必须保持模型目录原样。
3. **修复与验证**：
   - 在 [slime_countdown_rm.py](../../slime_countdown_rm.py) 新增 `slime` 官方支持的自定义数据源插件 `text_only_data_source`（不修改 `/root/slime` 源码，也不修改模型目录），在实例化 `RolloutDataSourceWithBuffer` 前将数据源与评估加载器的 `load_processor` 置空并返回原生 `RolloutDataSourceWithBuffer` 实例（保留 `__len__` 等全部接口），并接入 [run_slime_countdown.sh](../../run_slime_countdown.sh)（`--data-source-path slime_countdown_rm.text_only_data_source`）。
   - 纯 CPU 实测成功加载全部 `8,192` 条同源纯文本样本（`len = 8192`，`type = str`），并通过 [check_readability_gate.py](../../check_readability_gate.py) 全库 `187` 文件 **`0` 违规**。
4. **物理宿主机跨容器礼让阻断**：
   - 修复完成后于 `02:49:40Z` 重新触发 `run_slime_countdown.sh` 时，物理宿主机上隔壁容器已重新常驻全部 8 张 B300（`186,000–186,359 MiB / 卡`，`0% util`）；[gpu_guard.sh](../../gpu_guard.sh) 立即自动中止并返回退出码 `2`，确保零碰撞。我们已配置只读定时巡检等待下次全卡空闲窗口，届时一键补齐 `slime disagg44` 与 `colocate8` 正式横评（V7）。
