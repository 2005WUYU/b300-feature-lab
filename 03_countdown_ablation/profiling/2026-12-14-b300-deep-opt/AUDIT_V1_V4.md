# V1–V4 独立白盒审计与缺陷修复记录（V4.1）

2026-12-14 UTC，基于主仓 `4fc4ce1`，在独占 GPU 7 与离线归档解压环境中执行零容忍排雷，随后在主干逐项修复并复测通过。

## 1. 离线归档与静态 SASS 核验（全部通过）
- **5 份归档完整性**：`v1_train_opt.tar.gz`、`v2_decode_opt.tar.gz`、`v3_nvfp4_ipc.tar.gz`、`v4_ex2_bf16x2.tar.gz` 与合并包 `b300_2026-12-14_v1_to_v4_evidence.tar` 的 `SHA256`、`MANIFEST.sha256` 全部通过；V1/V2/V3 离线审计脚本重算结果与 `final.json` 逐字节一致；7 份历史 `verify_*_evidence.py` 全部通过。
- **13 份自研 `.lab/cache/*.so` SASS 审计**：全部原生 `sm_103a`，**0 `HGMMA`、0 FP64（`DFMA/DADD/DMUL`）、0 栈帧、0 `STL/LDL` 溢出**；`audit_elf.py --cubins` 0 报错。
- **对抗压测直接通过项**：`ep_nvfp4.cu` 经受 108 组 NaN/+Inf/-Inf 尾行毒化与错位 `ends` 压测 **0 泄漏、100% 逐位一致**；`ep_grad.cu`、`decode_attn.cu`、`decode_delta.cu`、`decode_ab.cu` 及 `attention.cu`（42 模板、40 边界）均全数通过。

## 2. 检出的真实代码缺陷与已落盘修复（4 项 P1 + 5 项 P2 代码 + 7 项文档口径）

| 编号 | 级别 | 位置 | 审计复现问题 | 已落盘修复与 GPU 0 复测结果 |
|---|---|---|---|---|
| **P1-1** | 高 | [optim_b300.cu](../../../01_kernels_cute_ptx/optim_b300.cu)、[b300_optim.py](../../../02_whitebox_engine/b300_optim.py) | 尾块写死 `k < 8` 无边界检查，非 8 倍数长度发生越界写（`n=1,7,17` 越界写 1–7 元素）或漏更（`n=9,15,1023`）；`pack()` 写死 `573` 块（35B 因全部参数为 8/16 倍数且恰 573 个未触发） | 改为按 `col < p.size` 直读更新并向 `pack` 传入 `len(opt.params)`；重编 0 溢出（74 regs），实测 `n∈{1,7,8,9,15,16,17,1023,1024}` **0 越界且与 PyTorch `AdamW(fused=True)` 逐位一致** |
| **P1-2** | 高 | [profile_attention_model.py](../../profile_attention_model.py) | V4 将 `b300_attention.MODES` 从 4 扩至 5 后，脚本仍硬编码 `% 4` 轮转，导致第 5 档永远排不到首位且默认 16 轮不整除 | 改为按 `len(MODES)` 动态轮转并将默认轮数改为 `4 * len(MODES)` |
| **P1-3** | 高 | [b300_ep_nvfp4.py](../../../02_whitebox_engine/b300_ep_nvfp4.py) | 默认 `route_lib=None` 搭配 `count_layout`（尾段未初始化）直接 `index_select` 触发 CUDA 设备端断言崩溃 | `index_select` 前对 `>= ends[-1]` 无效槽掩码置 0；毒化显存池后 GPU 0 实测通过 |
| **P1-4** | 高 | [ep_nvfp4.cu](../../../01_kernels_cute_ptx/ep_nvfp4.cu) | `bf16x2_to_f16x2` 未钳位，有限 BF16 `|x|>65504` 溢为 FP16 `±Inf` 后经 `HMMA.16816` 乘零出 `NaN` | 增加 `[-65504, 65504]` 钳位；0 溢出，`test_ep_nvfp4.py` 速度零回退（`T=64` 暖 `36.78µs` / 冷 `45.06µs`），`|x|=100000` 实测有限 |
| **P2-1** | 中 | [profile_attention.py](../../profile_attention.py)、[check_dense_tp.py](../../check_dense_tp.py) | V4 新增 `ex2_bf16x2` 未纳入上述两脚本候选与 4B TP4 校验 | 改为遍历 `MODES` 除 `sdpa` 外全部自定义模式 |
| **P2-2** | 中 | [countdown_loop.py](../../countdown_loop.py) | V3 `pipelined` 反向导出退出前未先在采样端显式释放 `ExportView` 引用 | 在 `nvfp4.close()` 前同步 `del` 采样端视图引用 |
| **P2-3** | 中 | [b300_optim.py](../../../02_whitebox_engine/b300_optim.py) | 硬编码 `.lab/cache/optim_b300.so` 忽略 `B300_KERNEL_DIR` | 统一支持 `B300_KERNEL_DIR` 环境变量 |
| **P2-5** | 低 | [verify_attention.py](../../verify_attention.py) | 注释仍写旧版 `18个正式实例及12个诊断实例`（实际 42 个） | 更新为 `24个正式实例及18个诊断实例` |
| **P2-6a..g** | 文档 | `OPTIMIZATION_LOG.md`、`V4_EX2_BF16X2.md`、`NOTES.md`、`README.md`、`experiments.jsonl` | 7 处精确笔误：`N192` UTCHMMA 应为 `28/12` 而非 `32/16`；基线与 V1 采样 NVML 应为 `69.73 GiB`、V1 核验应为 `42.80 ms`；`930×32 MiB` 应为 `29.06 GiB (31.21 GB)` 而非 `29.76 GB`；V1 差值注明中位差与逐差中位口径；V4 门禁文件数为 `165`；补全 V3 主跑 32 批满分 `222/2048` | 已全部逐项修正并核对无误 |
