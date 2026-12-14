# 八卡B300深度优化实验记忆台账（2026-12-14 2小时冲刺）

## 1. 当前最优检查点
- `best_exp_id`: `V3-35b-nvfp4-ipc`
- `v1_commit`: `47245e8`
- `v2_commit`: `6f32203`
- `v3_commit`: `760ede7`
- `v4_feature_close`: `MUFU.EX2.BF16x2`（`attention.cu` `mode=3`，`32× MUFU.EX2.BF16x2`、`0× MUFU.EX2`、45 regs、42 模板全 0 溢出、40 边界全过）
- `b300_feature_coverage`: `10/10` 全部具备实机 `sm_103a` SASS + Trace/NCU 闭环铁证
- `baseline_35b_step_ms`: `719.50`（Decode=284.62ms, Rollout=300.34ms, Train=338.02ms, IPC=31.85ms, Energy=2395.29J/步, SamplerNVML=69.73GiB）
- `v1_35b_step_ms`: `619.59`（Train=238.88ms [-29.33%], Rollout=299.32ms, Energy=2068.52J/步, TrainerNVML=173.40GiB）
- `v2_35b_step_ms`: `534.40`（A+B 56批）/ `535.87`（A+B+C 84批）/ `538.07`（原档单轮配对参照, Decode=195.76ms, Rollout=211.65ms, Energy=1817.44J/步）
- `v3_35b_step_ms`: `454.53`（流水直推主跑, 独立复跑 `451.17`, Decode=164.26ms, Rollout=181.34ms, IPC刷新=11.74ms, 核验=14.44ms, Energy=1521.43J/步 [-36.5%], SamplerNVML=26.32GiB [-43.24GiB], 较d755a9b累计 `-36.83% ~ -37.29%`）
- `window_utc`: `2026-12-14 00:57Z -> 02:57Z`

## 2. 已验证的硬件与系统规律（严禁重犯）
1. 35B的191个复制参数中81个残差与末层归一化已有完整梯度，只有90个局部贡献做TP4归约、20个KV做KV2归约；打包进TP4桶前须对81个完整梯度预乘0.25。
2. `F.grouped_mm`支持固定`8T`容量加设备端`offs=layout.ends`，尾行填NaN亦零污染且空专家严格零梯度；反向重建一次`rows`省13.75GiB显存。
3. 前向MoE合并按本地专家行号定序累加后40层全模型梯度差1.089%、路由器0.988%（接近原版自身乱序波动0.966%）；按槽序会放大至2.18%。
4. 四卡43MiB BF16大张量归约中NCCL（143.60us）快于`multimem`（154–164us）；`multimem`仅用于解码小张量。
5. Full Attention单步解码（`D=256, H_q=4, H_kv=1`）在PyTorch SDPA下退回26核Math FP32（60.64ms）；自研256-bit共享KV+`ex2`核需复现`__hmul2_rn`双BF16舍入（`rel_l2`降100x至`6.4e-5`），实测降为3.04ms（19.96x）。
6. DeltaNet单步解码原位更新核（`decode_delta.cu`）消灭930×32MiB（29.06GiB/31.21GB）D2D拷贝，实测14.36us/层（4,675GB/s，76.6% SOL）。
7. 35B NVFP4路由专家三轮演进：CUDA标量核受11.9 TFLOP/s墙限制；`F2FP.F16.E2M1`+`HMMA.16816`冷L2提速2.60x且完胜PRMT查表（45.02 vs 73.60us）；真实GRPO因关联提示出现4742/4960次>8行、1386次满64行热门专家倾斜，必须改二分多CTA行片并行才能将Decode从225.37压至164.26ms；反向导出+8层分块直推实现99.82%量化-DMA重叠（6.4404/6.4517ms），刷新11.60ms、Sampler NVML降43.24GiB。

## 3. 逐轮推进时间线
- `[00:57Z-01:06Z]` 迭代0：解析历史`links.tar.gz` Nsight SQLite，定位四大瓶颈。
- `[01:06Z-01:45Z]` 迭代1（V1，已推送 `47245e8`）：Train `338→239ms`（-29.33%），整步 `720→620ms`（-13.89%），SFTP包 `v1_train_opt.tar.gz`（15 MiB）。
- `[01:46Z-02:20Z]` 迭代2（V2，已推送 `6f32203`）：Rollout `299→211ms`（-29.67%），整步 `620→534~538ms`（累计-25.2%~-25.7%），SFTP包 `v2_decode_opt.tar.gz`（16 MiB）。
- `[02:20Z-02:49Z]` 迭代3（V3，已推送 `760ede7`）：Rollout `212→181ms`，IPC刷新 `31.80→11.74ms`，整步 `538→454.53ms`（复跑 `451.17ms`，累计-36.8%~-37.3%），Sampler NVML `69.56→26.32GiB`，SFTP包 `v3_nvfp4_ipc.tar.gz`（26.4 MiB）。
- `[02:49Z-02:53Z]` 迭代4（V4，即将推送）：`MUFU.EX2.BF16x2` 打包指数指令合入 `attention.cu` + `b300_attention.py` + `verify_attention.py`（42 模板 0 溢出，SFU 发射减半 64→32，SFTP包 `v4_ex2_bf16x2.tar.gz` 1.8 MiB）+ 10/10 B300 硬件特性全覆盖总账收官！
