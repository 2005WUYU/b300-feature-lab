# NVIDIA B300 校准器

在 B300 上采集逐卡微基准、检查生成的机器码，并把有效测量写入 HardwareProfile。目标为 `sm_103a`。CPU 端的结果校验与 GPU 端的重新采样可独立使用。

| 任务 | 入口 | 需要 GPU |
|---|---|---|
| 检查已解压的校准数据 | `python3 scripts/check_calibration.py 结果目录 --raw` | 否 |
| 检查编译器实际生成的指令 | `bash run_b300_calibration.sh --verify-only` | 否，需 CUDA 工具链 |
| 检查机器与驱动 | `bash probe_b300.sh` | 是 |
| 运行单卡套件 | `bash run_b300_calibration.sh --quick --device 0` | 是，部分通信需要对端 |
| 复测八卡节点 | [分阶段脚本](scripts/README.md) | 8 张 |
| 复查 NVFP4、原子、地址翻译、NCCL | [专项探针](extras/audit/README.md) | 按专项选择 |

## 离线核对

使用 Python 3.12 标准库即可。只读命令支持 1051 版交付根目录、单轮目录或独立的 `model/`。只拿到轻量模型时省略 `--raw`。输入路径必须指向已解压的目录。

```bash
python3 scripts/check_calibration.py /path/to/B300_ALL_20261212 --raw
python3 scripts/check_calibration.py /path/to/model
make test
```

按 UUID 选择 `model/node_audit.json` 中的卡，读取对应的 `gpuN_audit.json`。检查器验证索引、哈希、设备身份、八卡共 1,960 项长时序和查表一致性。原始模式还从二进制计时记录及原子样本复算。包内 SHA-256 清单用于检查其余文件。旧批次需用各自的清单和当时的复算脚本。

## 在 B300 上采集

本仓库在 Linux、CUDA 13、GNU Make、Python 3.12 上验证。需要支持 `compute_103a` 的 nvcc，以及匹配的 cuobjdump。检测到 B300 时不会回退到其他架构。八卡流程另需 pynvml、NCCL 等依赖，见[脚本说明](scripts/README.md)。

```bash
git clone --branch b300-calibrator https://github.com/2005WUYU/b300-feature-lab.git
cd b300-feature-lab
bash probe_b300.sh
bash run_b300_calibration.sh --verify-only
PROFILE_DIR=/workspace/calibrator_out/new_run bash run_b300_calibration.sh --device 0
```

直接使用已编译的程序可避免重复构建。每次选择新输出目录。原子完整模式单独需要 4 GiB 工作区，大跨度显存实验另有容量要求。

```bash
bash scripts/run_recorded.sh ./build/gpu_calibrator /workspace/calibrator_out/tensor01 0 tensor
python3 fitters/b300_profile_fitter.py \
  --input /workspace/calibrator_out/tensor01/gpu0_tensor.json \
  --output /workspace/calibrator_out/tensor01/model.json
```

脚本以非零退出状态报告失败。只完成部分套件时，缺失量会保留为空。完整原始 JSON 拟合得到基础模型，专门校准的八卡模型另含历史快照与逐卡修订。

## 从哪里改代码

| 路径 | 职责 |
|---|---|
| `runner/`、`probes/01_compute` 至 `05_consistency_atomics` | 命令行、计算、存储、搬运、互联、一致性 |
| `include/core/`、`include/hal/` | 采样、统计、硬件封装和 PTX |
| `scripts/isa_checks/` | 反汇编、解析、分类规则、覆盖率和自测。原 verify_isa 与 verify_sass 命令继续可用 |
| `scripts/calibration_checks/` | 离线校验、原始时钟与原子记录复算 |
| `fitters/_b300/` | 分模块拟合计算、带宽、原子和功率等字段。入口保留在 fitters/b300_profile_fitter.py |
| `extras/extended/`、`extras/verification/`、`extras/recheck/` | 历次专项实验。部分脚本需要上一轮导出表，依赖见各目录说明 |
| `extras/audit/` | 最新独立校验核及复现命令 |

## 结果解释

- NVFP4 K64 的 N256 变体需要完整写入 B 的 8 个缩放列。旧版缺列的时序只能作为历史观察。
- 原子拟合要求地址方案版本 2。独占地址、热点与编译器合并后的逻辑操作分别解释。
- 区分片上 MMA 斜率、带等待的串行时间和整卡事件吞吐。稀疏逻辑速率包含结构零。不要用这些量直接代替端到端服务性能。
- 物理芯粒归属、硬件 FIFO 深度、真实 UAR 信用及跨机 RDMA 等缺乏直接测量的量不作确定结论。NVML 按 PCI 总线地址关联物理卡，记录 UUID 供交叉核验。
