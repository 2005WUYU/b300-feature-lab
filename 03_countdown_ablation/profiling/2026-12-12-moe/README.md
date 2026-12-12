# 35B真实专家路由上的B300簇启动控制实验

2026-12-12 UTC。Qwen3.5-35B-A3B-Base，单卡B300 SXM6 AC，148个SM，驱动590.44.01，PyTorch 2.13.0+cu130，CUDA 13.0，CUTLASS 4.6.2。**单卡依次执行EP4的四个权重分片**，只计第0层已路由专家的down投影。未运行后续39层、共享专家、跨卡分发与归并或35B反向。此处把CLC与NVFP4组合用于定位成本，不能作为完整v2训练结果。

## 真实负载与最初判断

[路由入口](../../moe_routes.py)从Countdown训练集前512条中选前64条不同且长度为141的真实提示。执行第0层嵌入、DeltaNet、残差、归一化与Top8。路由前隐藏值、路由分数、专家编号与权重逐元素匹配本机Transformers 5.12.1。两边共用底层FLA。完整激活与路由文件仅存本机。[逐专家行数和来源摘要](evidence/routing.json)保留了输入与代码哈希。

9024个词产生72192次专家分派。256个专家中205个非空。最忙的152号专家接收1884行，均值282行，最大值是均值的6.68倍。最初的问题是硬件动态领取任务能否降低这种偏斜带来的尾部等待。

|分片|专家编号|非空专家|有效行|每专家补至128的倍数|每专家补至256的倍数|
|---|---|---:|---:|---:|---:|
|0|0–63|49|15499|17920|22528|
|1|64–127|51|15806|18560|23040|
|2|128–191|52|19752|22144|25856|
|3|192–255|53|21135|23936|27136|
|合计|0–255|205|72192|82560|98560|

即使调度完全均衡，两种分块仍分别额外计算14.36%和36.52%的行。CLC在本次实现中只改变已有任务的归属。它无法消除块内填充，也无法把分片3的工作交给另一张卡。

## 实现、验证与三条调度路径

[分组内核](../../../01_kernels_cute_ptx/moe_clc.py)按实际路由顺序把每位专家的BF16门控乘积补齐并量化，沿用每16个值共享一个块刻度和每专家独立FP32增益。先构造行块到专家的表，再将权重和刻度按专家顺序连续排列。一次分组调用处理本片全部非空专家。三种策略使用相同输入字节、工作表、TMA描述符、MMA和TMEM回写。

|调度|实现|可检验的预期|
|---|---|---|
|grid 普通网格|每簇只执行一个任务|每个任务的所有者等于自身编号|
|stride 固定跨步|单CTA启动148个簇，双CTA启动74个簇，循环增加初始簇数|任务所有者等于任务编号对初始簇数取余|
|clc 硬件动态领取|初始网格覆盖所有任务，每个正在执行的簇异步申请一个尚未启动的簇的工作|只有成功取消后才接手任务，失败后退出|

[NVIDIA对CLC取消语义的说明](https://docs.nvidia.com/cuda/archive/13.0.3/pdf/CUDA_C_Programming_Guide.pdf#page=326)区分了尚未启动的任务与正在执行的任务。这里直接使用CuTe的`issue_clc_query`与`clc_response`。双CTA由簇首发出一次请求，16字节响应经mbarrier和簇内同步后共同消费。对应PTX为`clusterlaunchcontrol.try_cancel.async`与`query_cancel`，双CTA在SASS中出现`UGETNEXTWORKID.BROADCAST`。普通网格和固定跨步都须无这条指令。CUTLASS流水线分开管理两次数据搬运、一次缩放表搬运和累加完成。K=512的双CTA在K=96下发出6条`UTCOMMA.2CTA.BLOCK16`，另核对`UTCBAR.2CTA.MULTICAST`和27条`UTCCP.T.S.2CTA`。

[计时脚本](../../profile_moe.py)另编译带原子计数的审计核。每个任务恰好写一次，记录所有者并核对任务边界。无计数的正式内核在单次运行和CUDA图重放前均用NaN覆盖输出。三种调度在同一分块下输出逐位一致。相对同字节的逐专家原生FP32结果，全部白盒BF16写回的相对L2误差不超过0.001666，包含所有补行。此误差不包含从BF16量化到FP4的损失。

## 第一次性能测试与反例

[首次四分片实测](evidence/k96/record.md)使用K=96。以包含最忙专家的分片2为例，单CTA的2768个任务由148个初始簇完成，双CTA的808个任务由74个初始簇完成。审计轮中分别有2620与734个任务通过CLC接手，每簇最多执行19和11个任务。[逐任务所有者](evidence/k96/ep2/cta2-clc-owners.json)中的数组下标是任务号，值是执行者初始簇号。计时轮关闭原子统计。

下表关联[独立采集的6个核](evidence/k96/counters.csv)。时间取无分析器事件的单次中位数。barrier列取`smsp__warp_issue_stalled_barrier_per_warp_active.pct`，TMA列取`sm__inst_executed_pipe_tma.sum`。原版报告使用Nsight Compute 2025.4.0，按NVTX分组，每核13遍采集，未清缓存、未锁频。计数器采集前检查正式cubin与重编译cubin字节相同。

|分块与调度|时间/μs|TMA指令|barrier/%|实际FP4操作/有效操作|
|---|---:|---:|---:|---:|
|单CTA grid|65.141|27680|8.67|1.2612|
|单CTA stride|54.629|17200|2.30|1.2612|
|单CTA clc|54.214|17200|1.59|1.2612|
|双CTA grid|62.607|16160|16.69|1.4727|
|双CTA stride|53.498|10288|12.88|1.4727|
|双CTA clc|53.515|10288|11.37|1.4727|

双CTA下CLC比普通网格少14.5%时间，却比固定跨步多0.017μs。实际路由很偏，但已经展开成尺寸固定的任务，固定跨步也能分摊工作。两种常驻方案都复用了描述符与TMEM分配。上述比较不能把普通网格到CLC的全部收益归给动态领取。

## 改动与复测

**关掉描述符预取。** 单CTA普通网格有2768次初始启动，常驻方案只启动148次。每次启动的Warp5预取4份描述符，两者差值正好是`(2768−148)×4=10480`。只切换`--no-prefetch`，反汇编核对`UTMACCTL.PF`由4条变为0，并做[关闭](evidence/prefetch-off/counters.csv)与[重新开启](evidence/prefetch-on/counters.csv)两轮。分片2单CTA的三种调度在关闭后都只执行16608条TMA指令，普通网格和CLC仍分别耗时64.543和54.307μs。重新开启后分别为65.184和54.283μs。计数差确由预取产生，单独删去预取无法复现常驻调度的收益。

**验证K尾块。** [K=64复测](evidence/k64/record.md)每任务8条乘加刚好覆盖512，K=96的6条覆盖576，尾部64个元素由零刻度屏蔽。分片2单CTA与双CTA实际操作数分别由46,439,333,888和54,223,962,112升到52,244,250,624和61,001,957,376，均上升12.5%。单CTA的CLC为53.833→54.214μs，双CTA为54.926→53.515μs。仅凭静态MMA条数无法判断哪种方案更快。

**修正原生分组接口。** [首次失败](evidence/shape-failure.txt)沿用了单投影的一维缩放表，随后尝试与权重同维的三维表也被拒绝。[修正](../../moe_reference.py)保留交错字节，只把视图改为激活`[M,32]`与权重`[64,65536]`。[原生复测](evidence/shape-retry.txt)通过。原生NVFP4使用一次`scaled_grouped_mm`，和白盒各自共用128或256行补齐后的数据与增益。BF16使用免补行的`grouped_mm`，与逐专家线性层核对一致。

## 同轮原生对照

[四分片复测](evidence/native/record.md)采用K=96。每张图64次调用，预热12轮，轮换起始顺序，每种方案40轮，单位为微秒。仅计算分组down投影，路由、排序、BF16门控、打包、编译与跨卡通信全部在计时外。表中128和256表示输入补行单位，不代表原生内部的CTA形状。

|分片|BF16|原生FP4补128|单CTA跨步|单CTA CLC|原生FP4补256|双CTA跨步|双CTA CLC|
|---|---:|---:|---:|---:|---:|---:|---:|
|0|47.893|48.697|45.757|46.199|50.956|48.452|48.446|
|1|47.968|48.083|46.514|46.029|50.421|49.481|49.588|
|2|51.433|53.287|54.794|54.310|54.410|53.343|53.728|
|3|55.445|55.762|57.133|58.031|58.642|57.480|57.606|

分片0和1分别由单CTA固定跨步和单CTA CLC最快。分片2和3由免补行原生BF16最快。原生NVFP4的两种行数在分片2都发射3个内核，[实测FP4操作数](evidence/native/counters.csv)均为54,223,962,112。原生可以自行选择分块。这里没有枚举所有外部MoE库或给所有模型选定默认策略。后续更值得先比较不等长尾块处理和跨分片负载，再决定是否扩大CLC使用范围。

## 复跑与原始文件

先按[4B构建步骤](../2026-12-12-4b/README.md#复跑)编译本版`round_fp4.so`，按[仓库入口](../../../README.md)准备Qwen3.5-35B-A3B-Base与Countdown。本次范围只需要模型配置、分词器、索引和首层涉及的分片。使用共享目录时，为两个入口传同一`--model-dir`，另给路由入口指定`--countdown-dir`。从仓库根目录在空闲B300上顺序运行。

```bash
set -euo pipefail
run=(03_countdown_ablation/run_local.sh env HOME="$PWD/.lab/cache" XDG_CONFIG_HOME="$PWD/.lab/cache/config" XDG_DATA_HOME="$PWD/.lab/cache/share")
out=$("${run[@]}" python3 03_countdown_ablation/moe_routes.py)
routes=$(printf '%s\n' "$out" | grep -m1 '^/.*/\.lab/runs/moe-routes-')
bench=("${run[@]}" python3 03_countdown_ablation/profile_moe.py --routes "$routes" --ncu /opt/ncu/ncu)
"${bench[@]}" --step 96
"${bench[@]}" --step 64 --shards 2
"${bench[@]}" --step 96 --shards 2 --no-prefetch
"${bench[@]}" --step 96 --shards 2
"${bench[@]}" --step 96 --native-fp4 --shards 2 0 1 3
```

[目录索引](evidence/runs.json)列出每轮在`.lab/runs/`下的名字。单轮的`record.md`是摘要，`ep2/timing.json`保留事件与整组NVML采样，`ep2/result.json`含输入摘要、误差和SASS计数。分片2另有完整NVTX范围的`raw.csv`与`counters.csv`。公开导出表省去进程、主机和部分设备拓扑字段。早期实验在增加开关与拆分原生对照代码之前完成，各轮记录基线提交与源码摘要。原始报告含设备和本机路径信息，完整包留在数据盘。该包共6,221,753字节，含5份原版Nsight Compute报告及配套PTX、SASS、cubin与计时记录。它不包含模型和隐藏值。

```bash
e=03_countdown_ablation/profiling/2026-12-12-moe/evidence
(cd "$e" && sha256sum --quiet -c SHA256SUMS)
gzip -dc "$e/k96/ep2/cta2-clc.sass.gz" | grep -E 'UGETNEXTWORKID|UTCOMMA.2CTA.BLOCK16'
dir=.lab/exports/2026-12-12-moe
sha256sum -c "$e/archive.sha256"
out=$(mktemp -d "$dir/review.XXXXXXXX")
tar -xzf "$dir/moe-complete.tar.gz" -C "$out"
cmp "$e/archive-files.sha256" "$out/SHA256SUMS"
(cd "$out" && sha256sum --quiet -c SHA256SUMS)
ncu-ui "$out/native/kernels.ncu-rep"
```
