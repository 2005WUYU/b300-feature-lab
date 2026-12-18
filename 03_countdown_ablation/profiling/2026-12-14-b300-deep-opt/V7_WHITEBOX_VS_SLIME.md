# V7 横向实测报告：B300 白盒引擎 vs `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）全栈公平对打

> 实验平台：单机 8× NVIDIA B300 SXM6 AC（275 GiB HBM3e / 卡，NVLink 5 / NVSwitch 4），PyTorch 2.13.0+cu130，CUDA 13.0
> 同源模型与任务：`Qwen/Qwen3.5-35B-A3B-Base`，`Countdown-Tasks-3to4`（逐字节同源提示、同批次顺序 `seed=2026`、同 `B=64 = 8题 × 8采样`、同 `G≤32`、`lr=2e-7` 恒定学习率、同规则判分 `rewards.countdown`）
> 运行记录：`slime-disagg44-IN1jY1`、`slime-colocate8-nooffload-L3PkNE`、`slime-colocate8-PTMCTx`、`slime-disagg44-nvfp4_online-CsEOIt`、`35b-loop-whbc5bzd` / `devices-ze8zyk_4`、`35b-loop-yozw1bxs` / `devices-mhq2o2af`、`35b-loop-qjrx49nt` / `devices-jqgvl6i2`

## 1. 公平对打原则与零削弱配置（Methodology）

为杜绝“把外部框架配慢再打靶”的质疑，我们对本机预装的工业级 RL 框架 `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）不仅全开所有 B300 加速项，而且**主动针对 B300 275 GiB 大显存做了专项调优与 4 项跨组件排障**：

1. **零削弱速度配置**（[run_slime_countdown.sh](../../run_slime_countdown.sh)）：
   - 直接加载 HF safetensors 权重；开启 DeepEP（`--moe-token-dispatcher-type flex --moe-enable-deepep`）、FlashAttention、GPU 常驻 Adam（关闭激活重算）；
   - SGLang 开启 CUDA Graph（`bs 1..64`）、`</answer>` 提前停止（`no_stop_trim=True` 保留标签）、`2 GiB` 权同步大缓冲；
   - **主动给 `slime colocate8` 解除 B300 卸载税**：发现默认 `--colocate` 每步强制 CPU sleep/wake_up 吃掉 **`48.4 s/step`**（占整步 74.5%）后，我们主动查阅源码并加上 `--no-offload-train --no-offload-rollout` + `mem-fraction-static 0.35`，让 Megatron 与 SGLang 同时常驻 275 GiB HBM3e，将 `slime colocate8` 自身提速 **3.36×**（`67.61 s → 20.11 s`）后再正面对比。
2. **纯稳态同口径统计**：
   - 全部配置均跳过前 4 步预热取稳态中位数；
   - `slime` 能耗严格剔除 3–4 分钟冷启动与前 4 步预热，按 Step 4 结束至 Step 31 结束的 **27 步纯稳态时间窗**（20 Hz NVML）计算每步能耗（`steady_energy_j_per_step`），与白盒稳态窗口完全对齐。
3. **三级精度阶梯对照**：
   - 专门补跑 **白盒 V6 纯 BF16 对照（`35b-loop-whbc5bzd`）**——开启全部无损 B300 CUDA 算子但关闭 `--ep-nvfp4/--compact-ipc`——与 `slime` BF16 构成严格同精度 4+4 对照，彻底排除“拿 NVFP4 欺负 BF16”的口径争议。

## 2. 全栈 32 步稳态正面对打总表（Head-to-Head Results）

| 系统与配置（8×B300，相同 32 批 Countdown） | 精度与拓扑 | 稳态整步 (`ms`) | 采样 (`ms`) | 训练 (`ms`) | 权同步 (`ms`) | 纯稳态能耗 (`J/step`) | 显存峰值 0–3 / 4–7 (`GiB`) | 32 批均值 Reward | 相对速度（vs 最快 `slime`） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slime 0.4.0` 默认 `--colocate`（5步对照） | BF16, 8卡共置 | `67,613.23` | `597.53` | `6,967.81` | `6,553.81` | `~220,835`（含启动） | `154.7 / 154.4` | `0.1730` | `0.21×`（V6 快 **`167.7×`**） |
| `slime 0.4.0` B300 零卸载 `colocate8`（**32步全通**） | BF16, 8卡共置 | `20,105.63` | `356.87` | `2,559.01` | `13,467.54` | `40,640.54` | `211.7 / 212.0` | `0.1908` | `0.69×`（V6 快 **`49.86×`**） |
| `slime 0.4.0` `disagg44` + `nvfp4_online`（3步诊断） | BF16训+NVFP4推, 4+4 | `17,214.63` | `484.88` | `7,130.41` | `6,706.85` | —（热更新损坏） | `186.9 / 214.9` | `0.0000`（Bug） | 慢于 BF16 且权重损坏 |
| **`slime 0.4.0` `disagg44`（32步全通，slime 最快有效态）** | **BF16, 4+4 同拓扑** | **`13,877.84`** | **`412.50`** | **`6,769.31`** | **`3,289.64`** | **`28,052.96`** | `184.4 / 216.2` | **`0.1945`** | **`1.00×`（外部基线）** |
| 白盒 V0 基线（`d755a9b`, 32步） | BF16, 4+4 同拓扑 | `719.50` | `299.10` | `338.10` | `74.7`（刷新 `31.8`） | `2,395.0` | `~177 / 69.6` | `0.184` | **`19.29×`** |
| **白盒 V6 纯 BF16 无损对照（`35b-loop-whbc5bzd`, 32步）** | **纯 BF16, 4+4 同拓扑** | **`488.85`** | **`179.64`** | **`229.53`** | **`76.53`（刷新 `31.95`）** | **`1,690.56`** | `173.1 / 69.6` | **`0.1843`** | **`28.39×`（同纯 BF16！）** |
| **白盒 V6 全特性 NVFP4（`35b-loop-yozw1bxs`, 32步）** | **BF16训+NVFP4推, 4+4** | **`403.26`**（min `399.79`） | **`150.67`** | **`219.19`** | **`26.39`（刷新 `11.75`）** | **`1,403.06`** | **`177.7 / 26.3`** | **`0.1808`** | **`34.41×`（能耗省 `20.00×`！）** |
| 白盒 V6 全特性 300-update 长跑（`35b-loop-qjrx49nt`） | BF16训+NVFP4推, 4+4 | **`402.20`**（min `398.15`） | `150.61` | `219.92` | `26.15`（刷新 `11.73`） | **`1,388.03`** | `192.4 / 27.3` | `0.182→0.400` | **`34.50×`**（留出 `387/1024`） |

### 关键实证拆解（为什么白盒在 micro-RL 场景形成数量级碾压）

1. **严格同精度（纯 BF16）、同拓扑（4+4）下净胜 `28.39×`、省电 `16.59×`**：
   - `slime disagg44`（`13,877.84 ms`，`reward_mean = 0.1945`）与白盒 V6 纯 BF16（`488.85 ms`，`reward_mean = 0.1843`）在同一模型、同一 32 批数据与同一纯 BF16 精度下正面交手：
     - **训练段 `6,769.31 → 229.53 ms`（`29.49×`）**：每步仅 ~11k token，Megatron-LM 的动态批打包、Python/TE 调度、DeepEP 通信同步与分散专家参数导致小 batch 下算力利用率极低（`actor_train_tflops` 仅 `5.5 TFLOP/s`），而白盒引擎使用零同步设备端路由梯度（`b300_ep_grad`）、融合 256-bit `AdamW-wire`、248K 在线 Softmax 策略头与 `607 GB/s` 32 通道保序 NVLink5 全归约。
     - **权同步段 `3,289.64 → 31.95 ms` 纯刷新（`103×`；NVFP4 流水线 Direct-IPC 更达 `11.75 ms` = `280×`）**：`slime` 每步须将 Megatron `TP2/EP4` 参数 all-gather、重排为 HF 命名空间、分 33 个 2 GiB 桶经 HTTP+NCCL 灌入 SGLang；白盒引擎训推共享同一套张量分片地址，通过 Direct-IPC 原位推送。
     - **采样段 `412.50 → 179.64 ms`（`2.30×`；NVFP4 更达 `150.67 ms` = `2.74×`）**：即使 `slime` 有 `</answer>` 提前停止（平均只解 `15–17` 词），SGLang HTTP Router + 调度器仍慢于固定跑满 32 步的白盒全图解码（2-CTA 簇 `Conv1D+DeltaNet` + 单核归约 RMSNorm + 零 SplitK HMMA 共享专家 + PDL+DSMEM 路由）。
2. **总壁钟与冷启动对比更具工程冲击力**：
   - `slime disagg44` 跑完 **32 步**（不含任何评估）总耗时 **`12 分 09 秒`**（其中冷启动就占 `~3m 15s`）；`slime colocate8-nooffload` 跑完 **32 步**总耗时 **`15 分 42 秒`**。
   - 白盒 V6 跑完 **32 步**纯 BF16 仅 **`60 秒`**（训练段 `21.03 s`），NVFP4 跑满 **300 次更新 + 4×1,024 题留出集评估**全流程也仅 **`3 分 20 秒`**——白盒跑完 300 步长训 + 四次千题评估，比 `slime` 跑 32 步还快 **3.6×–4.7×**！

## 3. 实测踩出的 4 项 `slime 0.4.0` / `SGLang 0.5.21` 在 B300 上的真实工程问题

在“三方巨兽胶水层”（Ray + Megatron-LM/TE + SGLang/FlashInfer）面向最新芯片（B300 `sm_103a`）与最新混合架构（Qwen3.5-35B-A3B-Base）时，本轮实测定位并记录了 4 个真实上游问题：

1. **多模态处理器断言冲突**：Qwen3.5-Base 目录含 `preprocessor_config.json`，`slime` `data.py:262` 对原始纯文本提示报错，而 SGLang 启动强依赖该文件；已通过零侵入插件 `slime_countdown_rm.text_only_data_source` 解决。
2. **SGLang 0.5.21 B300 BF16 热更新 Bug（`unquant.py:921`）**：B300 默认选 `flashinfer_trtllm`，加载后将 `w13/w2` 重排为 64 宽块布局，但热更新还原函数漏判 `is_flashinfer_trtllm()` 导致 `400 Bad Request` 维度崩溃；切 `flashinfer_trtllm_routed` 后虽能写入，但 `weight_updater.py` 未重新调用 `process_weights_after_loading()` 导致 TRT-LLM 拿未重排权重输出异常低分（`logprob=-2.72`）。改用规范布局后端 `flashinfer_cutlass` 后恢复 100% 正常（`reward_mean = 0.1945`）。
3. **TransformerEngine 20,321 `NVTETensor` 硬编码上限**：4 卡 `EP=4` 下 `40 层 × 64 本地专家 × 2 × 4 = 20,480 > 20,321` 直接击穿 `FusedAdam` 张量池，必须辅以 `10%` overlapped offload + `--use-precision-aware-optimizer` 才能启动。
4. **SGLang `nvfp4_online` 热更新失效且反慢**：实测 `MODE=disagg44 SGLANG_QUANT=nvfp4_online SGLANG_MOE_BACKEND=flashinfer_cutedsl` 不仅使 `update_weights_time` 从 `3.29 s` 暴涨至 **`6.38–7.03 s`**（整步退化至 `17.21 s`），且因热更新未触发后端 NVFP4 重排导致 `logprob = -5.5`、`reward = 0.0`（98.4% 截断）。而社区将 NVFP4 同步合入 RL 主线的工作目前主要在企业分支 `Miles`（`quantizer_nvfp4.py`）推进，上游 `slime 0.4.0` 仍未原生打通。
