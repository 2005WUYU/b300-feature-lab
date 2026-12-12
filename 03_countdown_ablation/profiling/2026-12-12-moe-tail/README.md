# 35B专家尾块与B300固定跨步的访存等待

2026-12-12 UTC。Qwen3.5-35B-A3B-Base第0层，单卡B300 SXM6 AC依次执行4个EP4分片。**这批真实路由上，最快的方案是单CTA固定跨步，同时提前读下一行块的专家索引和当前专家的增益。** 比本轮原生NVFP4分组投影的较快配置少用16.61%至26.29%的时间，比免补行的原生BF16少用15.33%至24.23%。混合CTA减少了双CTA补行，但在4片上都慢于优化后的单CTA。

本次只计已路由和打包后的分组down投影，K=512、N=2048。排除分词、路由、排序、BF16门控、量化、建表、跨卡通信和其他层。BF16与FP4计算精度不同，结果不衡量模型质量或端到端速度。原生参照为本机PyTorch的`grouped_mm`和`scaled_grouped_mm`，未遍历其他推理引擎。

## 同轮结果

[计时入口](../../profile_moe_tail.py)使用[上一轮路由](../2026-12-12-moe/README.md#真实负载与最初判断)的9024个词与72192次Top8专家分派。每个分片比较20个方案，每图64次完整分组投影，预热12轮，轮换起始顺序测40轮。记录CUDA事件的单次中位数，单位为微秒。混合方案已经计入两次发射。原生FP4列中的128和256表示每位专家的输入补齐粒度。

|分片|有效行|BF16|原生FP4补128|原生FP4补256|原单CTA跨步|原双CTA跨步|混合跨步|单CTA提前两项|对原生FP4补128减少|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0|15499|47.486|48.813|50.261|45.764|48.491|44.141|35.980|26.29%|
|1|15806|47.810|49.258|50.897|46.638|49.063|44.967|37.420|24.03%|
|2|19752|51.619|52.390|55.499|54.311|53.638|53.730|43.686|16.61%|
|3|21135|55.312|56.701|58.121|57.300|57.713|56.045|46.835|17.40%|

[完整中位数与P90](evidence/final/record.md)也列出单CTA、双CTA、混合CTA的CLC与各项消融。4片优化单CTA的P90依次为36.057、37.637、43.841、46.959微秒。保留全部原始样本，包括[分片0](evidence/final/ep0/timing.json)第21轮`cta1-both`的64.85微秒异常值。没有证据确认异常的原因。各片同地址重复执行，NVML整组平均SM频率均为2032MHz。不能把这4个时间相加作为并行耗时。

## 尾块优化与反例

[工作表](../../moe_tail.py)以128行为基本单位。每位专家内部相邻的两个完整物理块交给双CTA，最后落单的块交给单CTA。一份32位表项保存起始块号×64加分片内专家号。原单CTA和两张新表共用相同的激活、块缩放、权重、FP32专家增益与输出。原双CTA及原生补256对照仅为奇数个块的专家追加零块，权重沿用同一地址。两张表不需要重新量化或移动输出。

|分片|双CTA主体数|其中奇数起点|单CTA尾块数|全双CTA行数|混合行数|
|---:|---:|---:|---:|---:|---:|
|0|52|23|36|22528|17920|
|1|55|37|35|23040|18560|
|2|72|40|29|25856|22144|
|3|81|35|25|27136|23936|
|合计|260|135|125|98560|82560|

[分片2的映射](evidence/final/ep2/layout.json)里第一条主体索引为65。它表示分片内第1号专家从第1号128行块开始。此时两个CTA负责A的第1、2号块，直接用行块号取余会把B的两个半块交换。[CuTe内核](../../../01_kernels_cute_ptx/moe_clc.py)在Warp5通过`domain_offset`给B的TMA坐标加上`(lane - bx % 2) * 128`，抵消[公共搬运函数](../../../01_kernels_cute_ptx/blackwell_gemm.py)按行号取余的偏移。Warp4的MMA发起者始终取物理簇首。SFB仍按整个列块寻址。

[第一次编译失败](evidence/first.txt)出现在运行时Warp分支内重写TMA参数元组，CuTe报告跨分支容器结构改变。改为在Warp5的编译期分支中构造局部`src`，保留原元组。[重试](evidence/retry.txt)通过，主体与尾部分别保留6条`UTCOMMA.2CTA.BLOCK16`和6条`UTCOMMA.BLOCK16`，块缩放搬运分别为27和18条`UTCCP.T.S`。

[首轮采集](evidence/before/record.md)在分片2给出了两个反例。

- 混合跨步的实际FP4操作由全双CTA的61,001,957,376降至52,244,250,624，减少14.36%。实际耗时却由53.628变成53.723微秒。两核合计的显存读取由38.173升至46.617MB，同时多一次发射。[逐核计数器](evidence/before/counters.csv)支持额外读取这一观察，尚不能分别量化发射和读取对用时的贡献。分片0、1和3则在后续同轮比较中都观察到了混合跨步优于两条原跨步路径。
- 单CTA初始网格从148加到296，活跃Warp占比仅由9.34%升至9.47%，耗时54.297变为55.270微秒。网格加倍没有带来相应的常驻并行度增幅。保留`cta1-stride-2x`和只增大尾部网格的`mix-stride-2x`作为对照。

## 从索引依赖到B300指令

首轮单CTA跨步的`long_scoreboard`占87.05%。原先每轮先从全局表取专家编号，再定位B、SFB和增益，回写Warp等到累加完成后才读取增益。固定跨步在本轮开始时即可确定下一任务。利用这一点，分别改变两处加载时机，保留原TMA描述符预取与SM103的K96乘加。

1. `ahead`在循环外取首个表项，每轮使用寄存器中留存的当前表项，并在计算前发出下一次表读取。末轮索引折回表内，多读的值随退出丢弃。CLC的下一编号由异步取消回复决定，编译入口阻止在CLC上启用这项优化。
2. `early`让Warp0至3在等待累加完成前把当前专家增益取到寄存器，之后按原顺序读TMEM、乘增益和写回BF16。两项开关都可独立关闭，旧调用默认维持原策略。

[分片2第二轮NCU](evidence/final/counters.csv)与[无分析器时延](evidence/final/ep2/result.json)对齐。各行的实际FP4操作数均为52,244,250,624，TMA指令均为17,200，活跃Warp占比均为9.34%，显存读取均约37.09MB。

|单CTA跨步开关|时间/μs|每线程寄存器|长计分板等待/%|指令发射活跃/%|Tensor管线活跃/%|
|---|---:|---:|---:|---:|---:|
|全关|54.311|144|86.59|5.29|6.76|
|仅提前增益|52.922|144|86.75|5.43|7.11|
|仅预读索引|45.179|148|79.35|7.15|8.39|
|两项都开|43.686|148|81.58|7.23|9.07|

[原版SASS](evidence/final/ep2/cta1-stride-cta1.sass.gz)在`0x1140`读当前表项，回写端`0x1ec0`的`SYNCS.PHASECHK`之后才在`0x1f00`发`LDG.E`读取增益。[新版SASS](evidence/final/ep2/cta1-both-cta1.sass.gz)在`0x0660`读取初始索引、`0x1340`读取下一索引，增益读取提前到`0x21d0`，位于`0x21e0`的屏障检查之前。[PTX](evidence/final/ep2/cta1-both-cta1.ptx.gz)保留`tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16`。每任务6条乘加覆盖物理K=576，尾部由零刻度屏蔽。

结果与提前发出依赖读取、让等待与当前工作重叠的预期一致。仅预读索引比两项全开的长计分板等待占比更低，却慢1.493微秒。计数器是活跃周期中的比例，不能直接换算成节省的时间。双CTA与混合CTA同样开启两项后分别为50.784和50.735微秒，收益幅度受分块影响。

## 正确性与复跑

[结构测试](evidence/final/run.json)覆盖空表、纯主体、纯尾块及127至257行边界，主动拒绝缺块、重复、跨专家和越界索引。正式核、独立审计核与图重放前均清空输出。审计记录每个任务只写一次并存储所有者，见[分片2任务归属](evidence/final/ep2/owners.json.gz)。白盒各路径在相同布局下逐位一致，剔除原双CTA专有零块后也逐位相同。对同字节逐专家`scaled_mm`的FP32参考，BF16写回相对L2不超过0.001666。此误差不含BF16转FP4的损失。[旧入口复核](evidence/compatibility.json)对4个分片的原单CTA、双CTA跨步与CLC逐一比较，16份cubin和SASS均与上次原生对照轮逐字节相同。

按[上一轮准备步骤](../2026-12-12-moe/README.md#复跑)备好模型、`round_fp4.so`与路由。在仓库根目录运行，示例使用本机第6号卡，路由目录替换为本机对应的输出。单独采集NCU时应在计时完成后执行第二条命令。采集子进程重建同一路由、权重与工作表，逐个比对正式cubin，采集分片列表中的第一片。两份报告均使用Nsight Compute 2025.4.0，不清缓存，不锁频。第一轮采集17个核，第二轮29个核。

```bash
set -euo pipefail
run=(03_countdown_ablation/run_local.sh env HOME="$PWD/.lab/cache" XDG_CONFIG_HOME="$PWD/.lab/cache/config" XDG_DATA_HOME="$PWD/.lab/cache/share" CUDA_VISIBLE_DEVICES=6)
bench=("${run[@]}" python3 03_countdown_ablation/profile_moe_tail.py --routes .lab/runs/moe-routes-wmc3ciq1)
out=$("${bench[@]}")
measured=$(printf '%s\n' "$out" | head -n 1)
"${bench[@]}" --measured "$measured" --ncu /opt/ncu/ncu
```

[目录索引](evidence/runs.json)对应本机`.lab/runs/`。每片保留`timing.json`原始事件与NVML采样、`result.json`误差与指令数、`layout.json`工作表和压缩任务归属。公开的`raw.csv`仅保留核名、网格、设备型号和请求的指标。原始报告与完整PTX、SASS、cubin及两个阶段的源码快照在数据盘`.lab/exports/2026-12-12-moe-tail/moe-tail.tar.gz`，共12,781,436字节，不含权重与激活。

```bash
e=03_countdown_ablation/profiling/2026-12-12-moe-tail/evidence
(cd "$e" && sha256sum --quiet -c SHA256SUMS)
sha256sum -c "$e/archive.sha256"
gzip -dc "$e/final/ep2/cta1-both-cta1.sass.gz" | grep -E 'LDG.E|SYNCS.PHASECHK|UTCOMMA'
dir=.lab/exports/2026-12-12-moe-tail
out=$(mktemp -d "$dir/review.XXXXXXXX")
tar -xzf "$dir/moe-tail.tar.gz" -C "$out"
cmp "$e/archive-files.sha256" "$out/SHA256SUMS"
(cd "$out" && sha256sum --quiet -c SHA256SUMS)
ncu-ui "$out/final/kernels.ncu-rep"
```
