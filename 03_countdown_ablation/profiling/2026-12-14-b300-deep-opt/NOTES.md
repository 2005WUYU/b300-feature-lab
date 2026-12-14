# 八卡B300深度优化实验记忆台账（2026-12-14 2小时冲刺）

## 1. 当前最优检查点
- `best_exp_id`: `V1-35b-train-optim-moe`
- `base_commit`: `d755a9b`（V1即将提交推送）
- `baseline_35b_step_ms`: `719.50`（Train=338.02ms, Rollout=300.34ms, IPC=31.85ms, Verify=42.86ms, NVML=185.43GiB）
- `v1_35b_step_ms`: `619.59`（Train=238.88ms [-29.33%], Rollout=299.32ms, IPC=31.85ms, Energy=-13.64%, NVML=173.40GiB）
- `window_utc`: `2026-12-14 00:57Z -> 02:57Z`（2小时，每小时SFTP归档一次）

## 2. 已验证的硬件与系统规律（严禁重犯）
1. 35B的191个复制参数中81个残差与末层归一化已有完整梯度，只有90个局部贡献做TP4归约、20个KV做KV2归约；打包进TP4桶前须对81个完整梯度预乘0.25。
2. `F.grouped_mm`在当前PyTorch+B300下支持固定`8T`容量加设备端`offs=layout.ends`，尾行填NaN亦零污染且空专家严格零梯度；但不保存`rows`而反向重建一次可省13.75GiB显存。
3. 前向MoE合并按概率槽序累加在单层可通过但40层会放大路由器梯度误差至2.18%；按本地专家行号定序累加后40层全模型差降为1.089%、路由器0.988%（接近原版自身乱序波动0.966%）。
4. 四卡43MiB（45,088,768B）BF16大张量归约中，NCCL（143.60us）快于单向量`multimem`（154.04us）与四向量`multimem`（163.74us）；`multimem`仅用于解码小张量。
5. `decode_delta.cu`须在寄存器中对`beta`与`y`做BF16舍入以精确匹配`b300_infer.py`的FLA+`rms_norm_gated`契约，实测冷L2提速2.96x（48.67→16.45us/层，4,079GB/s）。

## 3. 逐轮推进时间线
- `[00:57Z-01:06Z]` 迭代0：解析历史`links.tar.gz`的GPU0与GPU4 Nsight SQLite，定位Train（apply_tp 89.5ms + routed_grad 75-95ms）、Decode Attention Math-SDPA回退（~59.5ms）、DeltaNet 29.76GB状态拷贝（~27-45ms）与BF16 MoE/IPC四大瓶颈。
- `[01:06Z-01:44Z]` 迭代1（V1）：Codex完成V1-A（`optim_b300.cu`）与V1-B（`ep_grad.cu`）+ V1-C反例，Train降29.33%（338→239ms），整步降13.89%（720→620ms），打包`.lab/exports/2026-12-14-v1-train-opt/v1_train_opt.tar.gz`。同时3个并行子Agent完成V2-A/V2-B/V3内核预编译与SASS零溢出验真。
- `[01:45Z-02:20Z]` 迭代2（V2，即将启动）：集成`decode_attn.cu`（V2-A）与`decode_delta.cu`（V2-B），直击35B采样解码299ms -> ~210ms区间！
- `[02:20Z-02:53Z]` 迭代3（V3）：集成`ep_nvfp4.cu`（35B路由专家NVFP4 108MiB驻L2 + 5.80GB/卡压缩NVLink5 IPC）+ NCU L2命中率实证 + 最终8卡全链路闭环推送与SFTP归档。
