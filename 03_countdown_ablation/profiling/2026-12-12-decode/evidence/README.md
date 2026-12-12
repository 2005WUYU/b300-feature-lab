# 4B解码实测证据

按[实验记录](../README.md)复查时，可从下表定位单次测量。时间单位为微秒，八卡摘要中的 `*_ms` 为毫秒。

|问题|记录|如何核对|
|---|---|---|
|哪一段较慢|[拆分初测](pilots/record.md)和[25组时间](pilots/time.json)，来源 `profile-layer-r4d7nf18`|各段分别采图，取各自中位数。各段不可直接相加。|
|布局修改是否省去两次拷贝|[连续化拷贝版](pilots/concat.txt)与[连续写回版](pilots/testmlp.txt)|同一组参数依次表示打包方式、合并投影、核内增益。两份均为合成矩阵试跑。|
|真实权重整层性能|[K=64](k64/record.md)及[逐轮事件](k64/timing.json)，[K=96](k96/record.md)及[逐轮事件](k96/timing.json)|对应 `profile-decode-qegqojhx` 与 `profile-decode-101rme9r`。各目录下 `run.json` 含输入摘要、源码摘要、核数和误差。|
|内核与屏障成本|[Nsight Compute命令](k96/ncu.json)、[采集日志](k96/profiler.txt)、[导出表](k96/raw.csv)、[逐核指标](k96/counters.csv)|41个内核。按NVTX范围及出现顺序可逐项核对。导出表第2行为单位。分析器重放耗时不参与排序。|
|独立投影的原生算法选择|[首次失败栈](pilots/tuned.txt)、[分进程复测](native/record.md)、[gate](native/gate/result.json)、[down](native/down/result.json)|成功运行目录为 `profile-decode-822jovjx`。每个投影的 `lt*.json.gz` 保存全部搜索候选，`_pad` 表示补至128行。用 `gzip -dc` 直接读取。|
|八卡各自计时口径|[BF16](loop/bf-4b-loop-oiz4o8c5.json)、[原NVFP4](loop/base-4b-loop-fzfh5knx.json)、[分步](loop/opt-4b-loop-g5eo41xw.json)、[协作](loop/grid-4b-loop-3zs18rhn.json)|原始摘要的 `mean_after_first` 含跳过更新的批次。配对均值需另按[逐步记录](../steps.csv)筛选。|

公开版保留原始事件、计数和失败栈。已移除设备UUID，替换本机绝对路径与进程号。导出表保留全部41行和322列，省略进程、主机、NVTX线程编号及部分拓扑字段。逐核指标的数值均已与原始导出核对。不同轮次的 `commit` 是运行时基线，`dirty` 与源码SHA256标识当时工作区。

## 直接查看指令

[压缩指令文件](instructions/)选取联合投影 `gate-up` 和 `down` 的核内增益版本，保留生成的PTX及对应SASS。两种步长使用同一份打包SASS。以下命令在本目录执行。

```bash
sha256sum -c SHA256SUMS
gzip -dc instructions/k96-gate-up.ptx.gz | grep -c 'tcgen05.mma'
gzip -dc instructions/k96-gate-up.sass.gz | grep -c 'UTCOMMA.BLOCK16'
gzip -dc instructions/k64-gate-up.sass.gz | grep -c 'UTCOMMA.4X'
gzip -dc instructions/pack.sass.gz | grep -E 'Function :|CREDUX.MAX|MEMBAR.ALL.GPU'
```

## 打开本机原始采集

完整包保存在本仓库数据盘 `.lab/exports/2026-12-12-decode/decode-raw.tar.gz`，共7,146,270字节。包含原版 `kernels.ncu-rep`、未裁列的CSV、打包SASS和两种步长的PTX、SASS及分块计数。[压缩包校验值](archive.sha256)与[包内49个文件的校验值](archive-files.sha256)分别可供下载后核对。从仓库根目录执行下列命令。复制到其他机器时请保留相对路径。

```bash
set -e
e=03_countdown_ablation/profiling/2026-12-12-decode/evidence
dir=.lab/exports/2026-12-12-decode
sha256sum -c "$e/archive.sha256"
out=$(mktemp -d "$dir/review.XXXXXXXX")
tar -xzf "$dir/decode-raw.tar.gz" -C "$out"
cmp "$e/archive-files.sha256" "$out/SHA256SUMS"
(cd "$out" && sha256sum -c SHA256SUMS)
ncu-ui "$out/k96/kernels.ncu-rep"
```

仅使用命令行时，末行可换为 `ncu --import "$out/k96/kernels.ncu-rep" --page raw --csv --print-nvtx-rename kernel --print-units base`。
