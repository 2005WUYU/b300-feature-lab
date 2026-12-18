# 八卡B300深度优化实验记忆台账（2026-12-14 2小时冲刺）

## 1. 当前最优检查点
- `best_exp_id`: `V9-35b-sub360-frontier-and-V8-full-rl-models`
- `v1_commit`: `47245e8`
- `v2_commit`: `6f32203`
- `v3_commit`: `760ede7`
- `v4_commit`: `4fc4ce1`
- `v4_1_audit_commit`: `d83f43d`
- `v5_commit`: `9ae6199`
- `v6_commit`: `8b12273`
- `v6_1_commit`: `66b7506`
- `v7_v8_commit`: `928ff39`
- `v8_5_commit`: `58b7391`
- `v9_commit`: `65147ce`
- `v9_35b_step_ms`: `363.53`（最小 `359.76`；300-upd 更新中位 `367.38` / 最小 `358.79` / 全步均 `348.73`，Decode=`110.51ms`, Rollout=`127.29ms`, Train=`220.34ms`, Refresh=`8.38ms`, Verify=`1.30ms`, Energy=`1307.83J/步` [-45.40%], 较d755a9b累计 `-49.47%` / `1.979×`，较 `slime disagg44` `38.18×`）
- `v8_best_models`: `Countdown 765/1024 (74.71%, novel 661/917=72.08%)` + `GSM8K 1235/1319 (93.63%, -20.8% err)`（均已导出 67 GiB HF safetensors 并独立回载精确复现）
- `b300_feature_coverage`: `10/10` + 7 项超越文档清单前沿硬件/PTX9.0/CuTe-DSL/训推协同特性全闭环
- `v5_35b_step_ms`: `429.13`（均值 `429.49`, Rollout=159.86ms, Decode=142.63ms, Prefill=17.03ms, Train=237.30ms, IPC刷新=11.72ms, Energy=1464.93J/步 [-38.84%], SamplerNVML=26.31GiB, 采样核数 40053→28893 [-27.9%], 较d755a9b累计 `-40.36%` / `1.677×`）
- `baseline_35b_step_ms`: `719.50`（Decode=284.62ms, Rollout=300.34ms, Train=338.02ms, IPC=31.85ms, Energy=2395.29J/步, SamplerNVML=69.73GiB）
- `v1_35b_step_ms`: `619.59`（Train=238.88ms [-29.33%], Rollout=299.32ms, Energy=2068.52J/步, TrainerNVML=173.40GiB）
- `v2_35b_step_ms`: `534.40`（A+B 56批）/ `535.87`（A+B+C 84批）/ `538.07`（原档单轮配对参照, Decode=195.76ms, Rollout=211.65ms, Energy=1817.44J/步）
- `v3_35b_step_ms`: `454.53`（流水直推主跑, 独立复跑 `451.17`, Decode=164.26ms, Rollout=181.34ms, IPC刷新=11.74ms, 核验=14.44ms, Energy=1521.43J/步 [-36.5%], SamplerNVML=26.32GiB [-43.24GiB], 较d755a9b累计 `-36.83% ~ -37.29%`）
- `window_utc`: `2026-12-14 00:57Z -> 02:57Z`

## 2. 已验证的硬件与系统规律（严禁重犯）
1. 35B的191个复制参数中81个残差与末层归一化已有完整梯度，只有90个局部贡献做TP4归约、20个KV做KV2归约；打包进TP4桶前须对81个完整梯度预乘0.25。
2. `F.grouped_mm`支持固定`8T`容量加设备端`offs=layout.ends`，尾行填NaN亦零污染且空专家严格零梯度；反向重建一次`rows`省13.75GiB显存。
3. 前向MoE合并按本地专家行号定序累加后40层全模型梯度差1.089%、路由器0.988%（接近原版自身乱序波动0.966%）；按槽序会放大至2.18%。
4. 四卡43MiB BF16大张量归约中旧`multimem.cu`因逐向量`MEMBAR.ALL.SYS+ERRBAR`与2×`symm.barrier()`慢于NCCL（157.54 vs 144.48us）；V5 `multimem_fast.cu`改用`.relaxed.sys`+核内单包`REDG.E.ADD.STRONG.SYS`屏障+8CTA×1024线程（5.4% SM）翻转超越NCCL至117.24–118.49us（574–580 GB/s BusBW，1.22×–1.23×）。
5. Full Attention单步解码（`D=256, H_q=4, H_kv=1`）在PyTorch SDPA下退回26核Math FP32（60.64ms）；自研256-bit共享KV+`ex2`+V5硬件PDL核需复现`__hmul2_rn`双BF16舍入，实测pos=172再降至8.635us（-6%..-8.8%）。
6. DeltaNet单步解码原位更新核（`decode_delta.cu`）消灭930×32MiB（29.06GiB/31.21GB）D2D拷贝；V5 `warp8_l2`叠加同步前加载+`L2::evict_first.256B`+`88×FFMA2`再降`long_scoreboard` 29.8%至16.043us/层（4,183.1 GB/s）。
7. 35B NVFP4路由专家：小批量解码保留W4A16+硬件PDL；大批量`T≥512..9024`需走5代`tcgen05` NVFP4（自研CuTe DSL `128×256×96 x32`经静态步幅+`x32`零溢出调优达115.0us E2E击败PyTorch原生128.6us，FlashInfer CUDA-Graph达75.5us E2E），并注意CuTe `mark_layout_dynamic`会使`autovec_copy`退化为`STG.E.U16`及FlashInfer Eager含260us CPU气泡。
8. Blackwell硬件PDL（`PREEXIT`/`ACQBULK`）不得跨`ACQBULK`预载大寄存器向量以免触发`72→96`寄存器占用率悬崖；仅重叠轻序言即可全尺寸逐位无损获胜。
9. B300双Die L2为`2 × 63.25 MiB/die`：`L2::evict_last + L2::256B`在`BM=32`使L2命中率翻倍（+8%），但`BM=8`下16B `w_sf`会因过取而冷态退化，须按块选择性启用。

## 3. 逐轮推进时间线
- `[00:57Z-01:06Z]` 迭代0：解析历史`links.tar.gz` Nsight SQLite，定位四大瓶颈。
- `[01:06Z-01:45Z]` 迭代1（V1，已推送 `47245e8`）：Train `338→239ms`（-29.33%），整步 `720→620ms`（-13.89%），SFTP包 `v1_train_opt.tar.gz`（15 MiB）。
- `[01:46Z-02:20Z]` 迭代2（V2，已推送 `6f32203`）：Rollout `299→211ms`（-29.67%），整步 `620→534~538ms`（累计-25.2%~-25.7%），SFTP包 `v2_decode_opt.tar.gz`（16 MiB）。
- `[02:20Z-02:49Z]` 迭代3（V3，已推送 `760ede7`）：Rollout `212→181ms`，IPC刷新 `31.80→11.74ms`，整步 `538→454.53ms`（复跑 `451.17ms`，累计-36.8%~-37.3%），Sampler NVML `69.56→26.32GiB`，SFTP包 `v3_nvfp4_ipc.tar.gz`（26.4 MiB）。
- `[02:49Z-02:53Z]` 迭代4（V4，已推送 `4fc4ce1`）：`MUFU.EX2.BF16x2` 打包指数指令合入 `attention.cu` + `b300_attention.py` + `verify_attention.py`（42 模板 0 溢出，SFU 发射减半 64→32，SFTP包 `v4_ex2_bf16x2.tar.gz` 1.8 MiB）。
- `[03:00Z-03:25Z]` 迭代4.1（V4.1，已推送 `d83f43d`）：V1–V4 独立白盒校验，0 P0；全修 4 P1 + 5 P2 + 7 文档精确化，108/108 NaN 尾行投毒全过。
- `[03:00Z-03:59Z]` 迭代5（V5，已推送 `9ae6199`）：7 大前沿探索（4-CTA DSMEM 簇路由、248K 在线 Softmax 策略头、NVSwitch4 `.relaxed.sys`+单包 `REDG` 屏障、NCU 驱动 `FFMA2+MUFU.EX2.BF16x2` 击败 SDPA、硬件 PDL `PREEXIT`/`ACQBULK`、双芯片 L2 驱逐策略 + `decode_delta warp8_l2`、CuTe DSL `sm_103a` `128×256×96 x32` 零溢出 `tcgen05` NVFP4 MoE），8 卡 35B GRPO 整步压至 **429.13 ms**（较基线 **-40.36%**），SFTP 包 `v5_frontier.tar.gz`（5.4 MiB）。
- `[04:00Z-04:55Z]` 迭代6（V6，已推送 `8b12273`）：四路硬件隔离并行（2 路 `Codex GPT-6.3 Astra Ultra` + 2 路子代理，全程 `nvidia-smi` 礼让检查）完成 607 GB/s 32 通道保序 NVLink5 训练归约（修复 V5 `multimem` 42.49% 随机 BF16 舍入位差）、单核解码归约+残差+RMSNorm（`fused_mc`/`fused_uc`）、零 SplitK 2 核共享专家（`2.54×`）、128-CTA 有序 PDL 路由（实机重叠 `1.82 µs`）、2-CTA 硬件簇融合 `Conv1D+DeltaNet`（-16.4%）、原生 `FP6/W6A8` `UTCQMMA`（`W6A8-E2M3` `4.26% rel_l2 @ 150 MiB @ 1.75× BF16`）、4 项未探索 TMA/PTX 9.0 原语与白盒 CuTe DSL `K=96` 寄存器内融合 SwiGLU+NVFP4 + 双缓冲 TMEM（`81.2 / 88.1 µs` 正面击败 FlashInfer `85.1 / 92.2 µs`）。8 卡 35B 稳态整步经 Trace 定位并缓存指针元组后由 `429.13 → 412.18 →` **`403.26 ms`**（最小 **`399.79 ms`** 实破 400 ms，较基线 **-43.95% / 1.784×**，Decode `133.40 ms`，Train `219.19 ms`，能耗 `1403.06 J/步`，采样核数降至 `21,453`）；183 文件可读性门禁 0 违规；打包 `v6_frontier.tar.gz`（4.7 MiB）与单总包 `b300_2026-12-14_v1_to_v6_evidence.tar`（68 MiB）。
- `[2026-12-15 02:37Z-02:55Z]` 迭代6.1（V6.1，已推送 `66b7506`）：抢占全机空闲窗口完成 V6 300-update + 4×1,024 题留出集长程收敛实证（`35b-loop-qjrx49nt` / `devices-jqgvl6i2`，全流程仅 `3m 20s`，训练+评估段 `161.07 s` vs BF16 基线 `278.95 s`，完整更新步中位数 **`402.20 ms` / `min 398.15 ms`** `-43.52% / 1.771×`，能耗 **`1,388.03 J/step`**，1,024 题留出集 `220 → 372 → 382 → 387 / 1024`，917 题 novel `175 → 304 → 317 → 322 / 917` 与 BF16 `391 / 325` 几乎重合且全程零发散）；同步在 `slime 0.4.0` 首跑中定位 Qwen3.5 多模态 `load_processor` 对纯文本字符串提示的断言崩溃并实现原生插件 `text_only_data_source` 修复（0 门禁违规），打包 `v6_1_long_eval.tar.gz` 与总包 `b300_2026-12-14_v1_to_v6_1_evidence.tar`。
- `[2026-12-18]` 迭代7（V7，本地 `928ff39`）：完成 5 组同机 32-step 全面横评，纯 BF16 白盒 `488.85 ms` 胜 `slime disagg44` `28.39×`（16.59× 节能），满配 NVFP4 `403.26 ms` 胜 `disagg44` `34.41×` / `colocate8 --no-offload` `49.86×` / 默认 `--colocate` `167.7×`；报告 `V7_WHITEBOX_VS_SLIME.md`，证据包 `v7_vs_slime.tar.gz`（4.4 MiB）。
- `[2026-12-18]` 迭代8（V8 / V8.5，本地 `58b7391`）：① B300 256-bit `p=2^61-1` `--fast-verify` 经 4 轮压至 `1.10 ms (5,262 GB/s)` 0 溢出，8 卡 35B 稳态突破 390 ms 至 **`389.73 ms`（min `384.78 ms`）**；② Countdown 两阶段课程 RL（V8.0 NVFP4 `R=256` 冲至 `712/1024` 后诚实捕获高 LR 失配崩塌 → V8.1 纯 BF16 `R=384` 全程 `drift_mean 0.042` 零崩塌锁定 **`765/1024 = 74.71%` / novel `661/917 = 72.08%`**，独立回载 `35b-loop-1kh__3hv` 逐题复现）；③ GSM8K 官方 1,319 题纯 BF16 RL 从 `1,213 (91.96%)` 单调升至 **`1,235/1,319 (93.63%，错误率 -20.8%)`**（独立回载 `35b-loop-f63t10ru` 逐题复现前 256 题 `246/256`）；3 个 67 GiB HF safetensors 检查点全落盘于 `.lab/models/`，报告 `V8_FULL_RL_MODELS_AND_FAST_VERIFY.md`。
- `[2026-12-18]` 迭代9（V9，本地 `65147ce`）：两路纯 CPU Codex Astra Ultra 并行交付并合并 `v9_combined.patch`（203 文件门禁 0 违规）：V9-P0 `--decode-ep-v9`（单卡 40 层冷 L2 净省 **`+8.60 µs/层` `exact_bits=True`**，消灭 1,240 次解码 `dispatch`）+ V9-P1 无损 P4 分段 `adam_wire_range` 流水直推 + `--skip-unchanged`。8 卡 35B V9-FULL 稳态整步压至 **`363.53 ms`（min `359.76 ms`；300-upd 更新中位 `367.38 ms` / 最小 `358.79 ms` / 全步均 `348.73 ms`，Decode `110.51 ms`，能耗 `1,307.83 / 1,299.06 J/step`，较基线 `-49.47% / 1.979×`，较 `slime disagg44` `38.18×`）**，Nsight Trace `trace-grpo-167tiiof` 0 违规通过（采样核数 `20,223`），300-update 1,024 题留出集达 **`391/1024`** 与纯 BF16 精确打平（总墙钟 `147.83 s`）；报告 `V9_B300_FRONTIER.md`。
