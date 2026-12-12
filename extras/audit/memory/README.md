# I11　地址跨度与 SM 位置对照

这组探针测量 B300 单线程依赖加载在不同虚拟地址布局下的延迟。四个随机链实验共用一份编译产物，原始布局编号、种子、计时单位与离线表头保持兼容。另一个计时函数保留自然调度与指定 SM 的对照。

## 构建和执行

需要 CUDA 13、支持 sm_103a 和 VMM 的驱动、GNU coreutils、Python 3、NumPy 和 pandas。运行时按 PCI 顺序分别使用 GPU 0 与 1，每卡需要约 252 GiB 空闲显存。两张卡独立工作，每个阶段分别启动进程，等待两卡退出后再进行下一阶段。不会调整卡配置。

在本目录执行以下命令，构建目录和结果目录都需要是新路径。

```bash
bash build.sh /workspace/calibrator_out/tlb_build
bash run.sh /workspace/calibrator_out/tlb_build /workspace/calibrator_out/tlb_run
```

构建目录保留源文件副本、二进制、SASS、版本信息和 SHA-256 清单。运行前验证清单。可在 run.sh 末尾增加第三个参数，指向外部历史 archive.csv。脚本只复制该表用于旧值对照，仓库中不带任何实测数据。

## 离线复核

```bash
python3 analyze.py /path/to/results /path/to/new_analysis
python3 analyze.py /path/to/results /path/to/new_analysis_with_history --archive /path/to/archive.csv
```

支持原版四份 SASS 或新版本 memory.sass。默认查找结果目录下的 archive.csv。如果缺少历史数据，placement.csv 中旧值和相对偏差留空。传入历史表时需要 gpu、pages_touched、l2_hot_pchase_ns 三列，每个对照点包含 GPU 0–7 各一条。离线脚本新建分析目录，保留已有文件。

| 阶段 | 原始目录 | 测量方式 |
|---|---|---|
| span | gpu0_0、gpu1_0 | kind 0 为 2 MiB 步长变长链，kind 1 在 250 GiB 直接分配上固定 128,000 个节点 |
| alias | gpu0_1、gpu1_1 | kind 2 将同一个 16 MiB 本地分配重复映射 16,000 次，固定物理节点、顺序和发起 SM |
| pairs | pairs0、pairs1 | kind 3 比较同一物理分配上的四种片段排布 |
| placement | placement0、placement1 | 复测四档单线程随机链，并与每隔八个活动 SM 选择一处的结果比较 |
| direct | direct0、direct1 | kind 4 使用新种子、实际 250 GiB 分配和五种片段排布，另查起始地址 32 MiB 对齐 |

## 如何读表

- 每个目录的 raw.csv 与 run.log 含逐圈计时、实际 SM 和分配记录。固定 SM 的实验先扫无关的 512 MiB，在一个内核内走六整圈。首圈单列，后五圈取中位数。placement 每次启动走一圈，每组弃首轮。读者需注意首圈并不保证所有缓存都未命中。
- 对 kind 1、2，spread 0 为密排，1 表示拉开至约 250 GiB。对 kind 3、4，以 16 MiB 为片段，spread 1 至 5 分别取一跳一、取二跳二、整体错开一个片段的取二跳二、取四跳四、取三跳三。order 0 为随机单环，1 为逻辑顺序，2 为按 2 MiB 区间聚集。
- runs.csv、summary.csv 报告逐排列与分组延迟，integrity.csv 核对时钟和事件时间。sass_check.csv 中首列沿用历史阶段名称，合并版的三个布局实验共用 chase 内核。
- model_check.csv 根据密排 64、128 GiB 两点拟合，比较按 16、32、64 MiB 对齐虚拟区间分组的经验误差。prediction.csv 保留 32 MiB 分组逐点结果。实验未直接取得 TLB 命中或页表遍历计数，不能据此断定硬件页大小、TLB 层数或容量。
