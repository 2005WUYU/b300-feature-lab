# 八卡B300深度优化实验记忆台账（2026-12-14 2小时冲刺）

## 1. 当前最优检查点
- `best_exp_id`: `V2-35b-decode-opt`
- `v1_commit`: `47245e8`
- `baseline_35b_step_ms`: `719.50`（Decode=284.62ms, Rollout=300.34ms, Train=338.02ms, IPC=31.85ms, Energy=2395.29J/步）
- `v1_35b_step_ms`: `619.59`（Train=238.88ms [-29.33%], Rollout=299.32ms, Energy=2068.52J/步, NVML=173.40GiB）
- `v2_35b_step_ms`: `534.40`（A+B 56批）/ `535.87`（A+B+C 84批，Decode=194.72ms, Rollout=210.52ms [-29.67%], Energy=1810.56J/步，较基线累计-25.5%~-25.7%）
- `window_utc`: `2026-12-14 00:57Z -> 02:57Z`

## 2. 已验证的硬件与系统规律（严禁重犯）
1. 35B的191个复制参数中81个残差与末层归一化已有完整梯度，只有90个局部贡献做TP4归约、20个KV做KV2归约；打包进TP4桶前须对81个完整梯度预乘0.25。
2. `F.grouped_mm`支持固定`8T`容量加设备端`offs=layout.ends`，尾行填NaN亦零污染且空专家严格零梯度；反向重建一次`rows`省13.75GiB显存。
3. 前向MoE合并按本地专家行号定序累加后40层全模型梯度差1.089%、路由器0.988%（接近原版自身乱序波动0.966%）；按槽序会放大至2.18%。
4. 四卡43MiB BF16大张量归约中NCCL（143.60us）快于`multimem`（154–164us）；`multimem`仅用于解码小张量。
5. Full Attention单步解码（`D=256, H_q=4, H_kv=1`）在PyTorch SDPA下退回26核Math FP32（60.64ms）；自研256-bit共享KV+`ex2`核需复现`__hmul2_rn`双BF16舍入（`rel_l2`降100x至`6.4e-5`），实测降为3.04ms（19.96x）。
6. DeltaNet单步解码原位更新核（`decode_delta.cu`）消灭930×32MiB（29.76GB）D2D拷贝，实测14.36us/层（4,675GB/s，76.6% SOL）。
7. 35B NVFP4路由专家在`T=64`解码中CUDA核（11.9 TFLOP/s）受算力限制（86us）；升级为`F2FP.F16.E2M1`+`HMMA.16816` TensorCore后冷L2压至46.08us（较BF16 119.81us快2.60x），单层DRAM读降3.55x–5.89x，40层多CTA量化仅6.30ms，4对卡压缩IPC为精确`5,796,260,352 B`（2.997x压缩）。

## 3. 逐轮推进时间线
- `[00:57Z-01:06Z]` 迭代0：解析历史`links.tar.gz` Nsight SQLite，定位四大瓶颈。
- `[01:06Z-01:45Z]` 迭代1（V1，已推送 `47245e8`）：Train `338→239ms`（-29.33%），整步 `720→620ms`（-13.89%），SFTP包 `v1_train_opt.tar.gz`（15 MiB）。
- `[01:46Z-02:19Z]` 迭代2（V2，即将推送）：Rollout `299→211ms`（-29.67%），整步 `620→534~536ms`（累计-25.5%~-25.7%），SFTP包 `v2_decode_opt.tar.gz`（16 MiB）。
- `[02:20Z-02:53Z]` 迭代3（V3，即将启动）：35B原生`sm_103a` NVFP4路由专家（`HMMA.16816`，108MiB驻L2）+ `5.80GB/卡`流水线压缩NVLink5 Direct-IPC 8卡全链路实测与最终推送打包！
