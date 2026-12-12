# B300 采集脚本

## 选择入口

完整节点流程需要八张空闲的 B300 按 PCI 顺序可见。脚本不会停止已有服务或设置时钟。新结果默认写到 `/workspace/calibrator_out/` 下带 UTC 时间和随机后缀的新目录。显式指定路径时父目录应已存在，目标目录本身必须不存在。Makefile 的构建路径仅支持字母、数字、点、下划线、斜杠和连字符。

| 入口 | 用途 |
|---|---|
| `bash scripts/replay_isolated.sh [新目录]` | 构建、审计并按原顺序执行八卡分阶段复测，验证 40 次校准记录及 8 个拟合结果，补测 IPC、SMID 与 PyTorch 派发 |
| `bash scripts/retest_node.sh [新目录]` | 沿用早期对照流程，先在 GPU 0、1、0 做三次全套校准，再采集逐卡 ISA、Tensor、通信与专项数据 |
| `bash scripts/run_recorded.sh BIN DIR GPU SUITE [其他参数]` | 单次记录，保留调用者的可见设备设置。GPU 是当前进程中的设备序号 |

节点入口共用 [common.sh](common.sh)，需要完整仓库、GNU 命令行工具、CUDA 13 工具链、Python 3、pynvml 和 nvidia-nccl。分阶段流程还需要 taskset 可用 CPU 8–11、72–75 以及 CUDA PyTorch。默认使用仓库 extras/b300_roofline.cu，也兼容旧包的相邻 extras 目录和原机 /workspace/b300_bench 目录。可用 ROOFLINE_SOURCE 显式选择源文件。JOBS 控制编译并行度，默认 18。

`eight_card.sh`、`finish_node.sh`、`remaining_full.sh` 依次接收同一个已构建的运行根目录，由 replay_isolated.sh 自动调用。分阶段脚本不会重新编译，也不负责全局遥测。移动测试各卡同时工作，包含主机通道竞争。其他专项实验仍需单独运行。

## 日志与失败处理

单次调用示例

```bash
SUITE_TIMEOUT=300 bash scripts/run_recorded.sh ./build/gpu_calibrator /workspace/calibrator_out/check01 0 memory --quick
```

记录前缀为 `gpu0_memory`。日志包含时间、可执行文件 SHA-256、可见设备设置及完整命令。校准器写 JSON 并在有采样记录时生成 samples.csv。脚本检查设备序号、架构、测试套件及逐探针遥测，退出码写入 .exit。默认超时 240 秒，超时通常返回 124。任一同前缀输出已存在时拒绝重跑。失败文件留作排查，请换新目录复测。

节点运行的 env 保存设备与环境快照、构建摘要和时序数据。并行阶段等待所有已启动的工作进程，任一卡失败会使阶段失败。只有主流程与遥测检查都成功才写 COMPLETE。复现旧包时请连同 scripts/common.sh、scripts/isa_checks/、fitters 和 extras 等依赖一起复制。run_recorded.sh 与下面两个 Python 工具均可独立使用。

## 独立工具

- `python3 scripts/monitor_b300.py /path/telemetry.csv 0.05` 按 NVML 编号记录所有可查询设备。间隔以秒计，缺失字段留空，实际采样间隔以 unix_ns 为准。创建同目录的 `telemetry.stop` 后等待进程退出。已有停止文件会阻止启动。
- `python3 scripts/audit_backedges.py full.sass backedges.json` 从 cuobjdump 的 SASS 文本中统计直接后向分支覆盖的指令，写入新 JSON 文件。规则面向 sm_103a 与 CUDA 13.0，逐条比较匹配循环中的最大指令数。寄存器间接跳转不会当作直接分支。静态检查无法证明动态执行次数或数据依赖。
