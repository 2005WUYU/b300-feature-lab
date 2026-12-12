# B300 专项复测

在仓库根目录运行。选择未使用的输出目录。所有数据写在指定位置，默认按 PCI 顺序编 GPU 号。以下命令中 `base` 应位于容量足够的数据盘。

## 片上时序、NVFP4 标度与原子操作

```bash
base=$(mktemp -d /workspace/calibrator_out/audit.XXXXXXXX)
bash extras/audit/build.sh "$base/build"
bash extras/audit/run.sh "$base/build" "$base/long" long 0 1 2 3 4 5 6 7
bash extras/audit/run.sh "$base/build" "$base/scale" scale 0 1
bash extras/audit/run.sh "$base/build" "$base/atomics" unique 0 1 2 3 4 5 6 7
```

- `long` 读取由 cases.py 生成的 245 项，逐次检查输出区、空区和首组二进制计数。每项 21 次，long.csv 以完成时钟差除以 3840，整卡吞吐分母用 CUDA event 时间差。二进制记录按 CSV顺序，每组为三个小端 uint32，分别是发射、完成、SMID。
- `scale` 仅在 GPU 0、1 上执行。先给缩放区填入不同初值，分别重放旧序列与补齐高四列后的序列，逐元素匹配预期。故障注入组有意产生相对统一标度的差异，check_scale.py 会检查差异的位置和数值。依赖 NumPy。
- `unique` 为每卡分配 4 GiB，逐轮清零，检查独占写地址和可观察的返回值。热点组刻意共享地址。每张卡 23 组测试，每组含 3 次预热和 21 次正式调用。
- 虚拟地址别名、真实大分配和按 SM 位置的依赖链见 [memory](memory/README.md)，每张卡约需 252 GiB 空闲。

## NCCL 求和

使用支持 FP8 的 NCCL 和对应 CUDA、CUPTI。默认从 Python 包 nvidia.nccl 解析安装位置，也可设置 NCCL_HOME、CUDA_HOME。先创建上面的 base 目录。

```bash
bash extras/audit/nccl.sh "$base/nccl" build
bash extras/audit/nccl.sh "$base/nccl" full_auto 0,1,2,3,4,5,6,7 auto 8 64
bash extras/audit/nccl.sh "$base/nccl" ring8 0,1,2,3,4,5,6,7 Ring 8 64
bash extras/audit/nccl.sh "$base/nccl" forced8 0,1,2,3,4,5,6,7 NVLS 8 64 wide
bash extras/audit/random.sh "$base/random"
python3 extras/audit/analyze_random.py "$base/random"
```

均匀实验依次执行原输入、单元素干预、恢复。运行名之后依次传入可见卡、算法、卡数、最大消息 MiB、可选格式和首个非零 rank。wide 包含 BF16、FP16、FP32；all 还含 E4M3、E5M2。以 NCCL 的 TUNING 日志确认实际算法。内核符号可能由多条路径共用。某些强制组合没有可用路径，失败的调用不可计入成功样本。

随机实验对同一组正有限数运行自动和 Ring，两个 rank 非零，每 256 B 改一个位置。CPU 脚本用整数精确求和及最近偶数舍入作参考。分别看 summary.csv 的舍入差异和 neighbors.csv 的未改位置变化。差异率适用于该输入分布。CUPTI 干预计时，不用这里的轨迹比较算法性能。
