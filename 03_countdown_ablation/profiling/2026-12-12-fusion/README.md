# 一行残差怎样影响八卡 35B 训推

[下载离线交互回放](report.html)　·　[逐批数据](evidence/long/steps.csv)　·　[独立评估](evidence/long/eval.csv)　·　[标准库校验](../../verify_fusion_evidence.py)　·　[复跑命令](#复跑命令)

2026-12-12，8 张 NVIDIA B300 SXM6 AC。Qwen3.5-35B-A3B-Base 的 40 层以 BF16、TP4、EP4 运行。四卡生成，四卡做全参数策略更新，独立 IPC 区直接导出，每轮刷新采样权重。3.6-35B-A3B 仅参加前向验证。训练及采样的融合各有独立开关，默认都关闭。

**相同题序的 28 个已热身更新批中，整步中位数从 954.75 降到 782.72 毫秒，缩短 18.0%。** 先优化采样，训练就成了更慢的一段。加入有序反传后，两段都比初始值低。整窗设备能量下降 17.4%。本次完整 300 次更新的成绩和上轮有出入，见[长跑对照](#长跑对照)。

## 三次短测

|每组 32 批，均实际更新 32 次|采样 ms|训练 ms|整步 ms|整窗 kJ|最高单卡 GiB|后测全部 / 去等价|
|---|---:|---:|---:|---:|---:|---:|
|[原表达式](evidence/base/steps.csv)|479.06|396.78|954.75|175.58|196.18|254 / 202|
|[只开采样](evidence/fused/steps.csv)|364.36|397.42|841.14|151.48|195.68|256 / 208|
|[同时开反向](evidence/train/steps.csv)|363.81|338.72|782.72|145.06|185.43|257 / 208|

- 固定种子 2026、学习率 2e-7、共享提示、Warp Top8、NCCL、直接 IPC。按每批 8 题的编号摘要配对，每题采 8 条，最多 32 词元。三组各自重新加载权重。前测均为 217/1024，去掉训练等价题后均为 174/917。
- 对应批次都更新且图准备耗时为零才计入中位数，共 28 批。采样与训练双侧融合的整步、采样段、训练段均在这 28 批逐批低于基线。整步还包括判分、刷新与校验，各列中位数不直接相加。
- [基线](evidence/base/devices.csv)、[采样](evidence/fused/devices.csv)、[双侧](evidence/train/devices.csv)使用 20 Hz NVML。取训练第 0 卡首批到末批的统一窗口，含前后评估、编译及等待，汇总八卡累计能量计差。显存取八卡中最高的设备采样值，短峰可能未采到。未计主机耗电。
- 此处训练后的回答各自生成。逐样本一致性另用固定输入测量。小幅得分变化不能据此解释为精度提升。

## 从慢核到一次真实更新

### 1. 先拆开原生路径和舍入位置

每行 2048 个 BF16，普通权重是零中心增益。项目先将残差相加并舍入到 BF16，随后升到 FP32，按行求均方及倒数平方根，乘以 1 加权重，最后回写 BF16。首层没有第二个加数。每个前向共有 1 + 40 × 2 = 81 处。

[对照代码](../../profile_fusion.py)比较 PyTorch 2.13.0+cu130、FlashInfer 0.6.18 的 CuTe 与 CUDA 入口、SGLang kernel 0.4.7，以及本轮的 CUDA C++ 与 PTX 实现。各自尝试开关 PDL，另测拆分残差。每个 CUDA Graph 包含 16 个不同地址的调用，计时外恢复输入，先热身 3 轮，再交错 24 轮。下表为每次调用的微秒中位数。**最快原生列只涵盖这台机器上实际测试的实现。**

|行数|项目表达式|PyTorch RMSNorm|最快库融合核|本轮选择|较最快库缩短|
|---:|---:|---:|---|---|---:|
|64|21.616|11.768|CUDA + PDL 2.044|stripe 1.910|6.6%|
|1160|38.397|19.455|CuTe + PDL 4.986|tile 4.598|7.8%|
|9024|215.107|105.722|CuTe + PDL 24.224|tile 23.760|1.9%|

[完整 16 路样本](evidence/finalnorm.json)同时存两种舍入参考。64 行共 131072 个元素，最快 CUDA + PDL 跟先舍入参考相差 26305 个，跟保留 FP32 残差低位的参考相差 1 个。CuTe + PDL 分别为 26308 和 2 个。残差本身输出相同。这个差别会改变归一化结果，库速度只用来给出性能坐标。所选路径三种形状跟项目表达式均无数值差异。

### 2. 用计数器分清访存、并行度和屏障

[第一次测量](evidence/micro.json)中的单 Warp 每行反复保留 64 个值，64 行约 10.10 微秒。换成每行 128 线程，用 4096 字节共享内存暂存整行，第一个 Warp 仍按原列序读取并发布同一个倒数，降到 2.04 微秒。随后把四个独立累加槽分到四个 Warp，发布 128 个 FP32 部分和，每个 Warp 复现相同的末级加法与五次降序洗牌。只对 64 行启用该布局，其余行选择 tile。

|64 行，第二轮 NCU|寄存器/线程|活跃 Warp 占峰值|长记分板等待|屏障等待|短记分板等待|
|---|---:|---:|---:|---:|---:|
|warp|48|1.56%|80.94%|0%|2.74%|
|tile|40|6.16%|20.80%|37.80%|14.44%|
|stripe|32|6.14%|24.27%|1.90%|33.04%|
|narrow|40|6.21%|21.62%|37.89%|21.04%|
|ptx|39|6.16%|21.26%|37.80%|23.94%|

[共享实现](../../../01_kernels_cute_ptx/fusion_norm.cuh)　·　[计数器原列](evidence/counters.csv)　·　[SASS 静态计数与摘要](evidence/sass.json)

- 在 sm_103a 上，CUDA C++ 的 32 字节对齐向量和手写 `ld.global.v8.u32` 都生成 3 条 `LDG.E.ENL2.256`，搭配 2 条 256 位写回。128 位对照为 6 读、4 写，窄读同时改变列映射。64 行手写 PTX 2.037 微秒，编译器宽读 2.040，窄读 1.918。不能仅凭指令数决定胜负。
- [异或布局补丁](swizzle.patch)在每段后半交换相邻的 32 位字，读取做逆变换，保持归约次序。[同一库交错实测](evidence/swnorm.json)中，64 行共享加载冲突从 4096 到 0，短记分板等待从 34.74% 到 25.40%，两者均为 1.927 微秒。1160 行从 4.735 到 4.610，原 tile 已是 4.609。保留补丁，不进入自动选择。
- 等待项分母为活跃 Warp，不能当作整步耗时占比。Nsight Compute 2025.3.1 单独采集，保持现有缓存和频率，重放时长不参加微测排序。上述现象包含 CTA 内并行度和列映射的共同影响。宽向量在此 GPU 的生成结果可从 SASS 核对。Warp 洗牌与共享内存的原则也适用于其它架构。

### 3. 在两套权重上淘汰错误的快速路径

先让每个 Warp 各自完成归约再合并四个结果，64 行微测碰巧零差异，1160 行和 9024 行分别改变 7 和 54 个元素。[逐层复查](../../verify_fusion.py)固定官方参考的 64 条 141 词元提示，再强制输入三个后续词，记录四个位置。每卡比较 252 个张量、403603456 个标量，包含层状态、隐藏输出、40 层缓存与本卡末词词表分数。

|相对项目四卡基线|六组保序方案|异序方案 Top1 一致|异序最坏位置的平均 KL|
|---|---|---:|---:|
|[3.5](evidence/verify35.json)|四卡逐位一致|254/256|0.00378|
|[3.6](evidence/verify36.json)|四卡逐位一致|245/256|0.10622|

3.6 第二个位置的单行最大 KL 达 1.5355。异序实现仅留在实验入口。上述逐位比较的对照是项目自身未融合的 TP4/EP4。上轮发现的[项目与官方整模差距](../2026-12-12-mesh/README.md)仍需独立定位。

### 4. 让优化穿过整模

[两个采样核](../../../01_kernels_cute_ptx/fusion.cu)分别针对十层完整注意力和三十层线性注意力。前者在每个 Warp 中读取交错 Q 与门，取 Q/K 归一化，用两次 `SHFL.BFLY` 交换部分旋转的半区，两次乘积按 BF16 舍入后相加。后者一次宽读把 Q/K 复制到相邻的值头，合并 FP32 衰减和 BF16 更新门。V 仍引用原卷积结果。

[四卡测试](../../profile_mesh.py)各自预热后轮转首位，每轮全部执行 8 个模式，16 轮。每组用 64 条独立提示，1 次预填充与 31 次单步，强制相同前缀，取四卡事件时间最大值。每组均核对 2048 个预测词及其对数概率与原表达式相同。表中为整批毫秒中位数。

|选项|[3.5](evidence/time35.json)|[3.6](evidence/time36.json)|
|---|---:|---:|
|off|456.30|475.30|
|tile|382.90|401.04|
|auto，仅按行数调归一化|382.55|400.55|
|phase，仅头部|435.54|454.48|
|gates，仅线性门控|439.43|458.36|
|both，归一化与头部|361.35|379.54|
|tile_all，三项固定布局|344.47|362.40|
|all，三项按行数选布局|343.91|362.04|

两套模型均在 16/16 轮胜过 off，缩短 24.6% 和 23.8%。相对三项固定布局的增益小于 1 毫秒。主要收益来自把多次逐元素发射合为一次。训练循环采用共享提示，故另测八卡循环，并独立采集两条时间线。

### 5. 显式一阶反传

[CUDA 实现](../../../01_kernels_cute_ptx/fusion_grad.cu)　·　[自动求导接入](../../../02_whitebox_engine/b300_norm_grad.py)　·　[逐元素与图重放](../../check_norm_grad.py)　·　[原样本](evidence/finalgrad.json)

前向保留 BF16 残差、权重和每行一个 FP32 倒数。反向每线程读取 16 个元素，128 线程一行。共享内存发布 2048 个 FP32 点积项，第一 Warp 复现四槽求和。输入梯度先转成 BF16 再合并跳路梯度。每行的权重梯度贡献仍写 FP32 临时区，沿批与时间维用 PyTorch 原生列归约收尾。

一次独立探针中，把倒数的三次乘法依次乘在上游梯度上，11008 行中有 5120 行均方导数发生变化。先算 `(inv × inv) × inv` 再和上游相乘，恢复该探针的全部中间值。另一个实际成本是 11008 行要暂存 90177536 字节权重梯度贡献。该处仍有进一步优化空间。

- 64、10944、11008、11200、11264 行分别测首层、中间层、末层两种分支。合计 1002076160 个 BF16 输出与梯度元素逐位一致。此项用固定随机张量对比项目 PyTorch 表达式，限一阶导数。
- 11008 行中间层，预热后交替重放 24 轮，完整一次前反向中位数 832.99 → 119.10 微秒。独立急切执行时分配器额外峰值 698412544 → 383831552 字节。与真实训练段 396.78 → 338.72 毫秒分别报告。
- 该形状反传静态占用 62 寄存器、8196 字节共享内存，无寄存器溢出。四次 256 位全局读，一次 256 位梯度写及四次 128 位贡献写。NCU 测得 DRAM 吞吐占持续峰值 64.77%，长记分板 45.64%，屏障等待 26.09%。

### 6. 回到真实图和 CUTLASS

[Nsight Systems 对照](evidence/control.json)　·　[双侧融合](evidence/trace.json)　·　[采集器和计数断言](../../trace_grpo.py)

Nsight Systems 2026.4.1 对独立六批进程的第 5 批按节点采集。提示宽 145，有效词分别为 1132 与 1133。表中时长为各类核的时间求和，仅用于定位。训练与采样各记录一张代表卡。

|观测|基线|双侧融合|
|---|---:|---:|
|采样图节点|100298|56810|
|采样通用逐元素核|56321 次 / 141.51 ms|13473 次 / 62.99 ms|
|采样残差 / 头部 / 门控|0 / 0 / 0|2592 / 320 / 960|
|训练通用逐元素核|6122 次 / 139.39 ms|4180 次 / 81.06 ms|
|训练新前向 / 新反向|0 / 0|81 / 81|
|采样 NCCL 核|2626 次 / 78.70 ms|2626 次 / 78.02 ms|
|采样单 SM / 双 SM 分组乘法|2480 / 80|2480 / 80|
|训练双 SM 分组乘法|240|240|

逐一查验 CUTLASS 分组乘法的 CuTe 模板符号。31 次解码每层 2 次乘法使用 `SM100_MMA_F16BF16_SS` 和 `SM90_TMA_LOAD_MULTICAST`。一次预填充和训练前反向使用 `SM100_MMA_F16BF16_2x1SM_SS` 和 `SM100_TMA_2SM_LOAD`。两种路径都观测到 cluster X 为 2，单看簇维度不能判定双 SM MMA。前向没有删层。训练与采样角色之间依旧每对卡一次 17372518816 字节传输。

融合之后，采样代表卡上 NCCL 核累计时间已经高于通用逐元素核。后续应把通信等待、专家负载与解码的单 SM 矩阵乘法一起观察。单个 64 行归一化继续省下百分之几，对整步的价值有限。

## 长跑对照

[本轮 345 批](evidence/long/steps.csv)　·　[本轮重判](evidence/long/eval.csv)　·　[设备窗口](evidence/long/devices.csv)　·　[上轮重判](../2026-12-12-mesh/evidence/long/eval.csv)

|实际更新|全部 1024 题|排除等价题后 917 题|上轮全部|上轮排除后|
|---:|---:|---:|---:|---:|
|0|217|174|217|174|
|100|355|289|361|293|
|200|373|305|390|322|
|300|380|317|376|313|

345 批中完成 300 次全参数更新，45 批组内同分。跳步仍有采样、判分、训练前向与刷新。去掉图准备后，292 个实际更新批整步中位 774.95 毫秒，45 个跳步批 537.15 毫秒。四次独立评估各覆盖 1024 题。第 0 卡定义的整窗 301.95 秒，八卡合计 919.61 千焦。训练结束核验 171 个 TP4 副本和 20 个 KV 双卡副本。

本轮第 200 次更新少答对 17 题，最终多 4 题。初始权重相同，训练会重新采样，且跳步后两轮到达同一版本经历的题目数不同。上轮还使用中转 IPC 及串行设备采集，不能把长跑的全部差距归因于融合。当前最终得分 37.11%，离 75% 的展示目标仍远。下一轮应在多种子和固定轨迹下分别验证策略质量、吞吐与数值漂移。

## 复跑命令

先在本仓库根目录执行 `python3 -B 03_countdown_ablation/verify_fusion_evidence.py`。这条命令只使用标准库，校验公开摘要、回放和分组。实机命令假设已备好仓库指定的两个模型、Countdown、GPU 依赖和空闲 B300。使用 CUDA 13.0.88，未开启 fast math。为避免与项目里的同名 Python 模块冲突，把动态库放到不在 PYTHONPATH 中的独立目录。

```bash
set -euo pipefail
s=03_countdown_ablation
model=Qwen/Qwen3.5-35B-A3B-Base
"$s/run_local.sh" true
lib=$(mktemp -d "$PWD/.lab/tmp/fusion-lib-XXXXXXXX")
run=("$s/run_local.sh" env "HOME=$PWD/.lab/cache" "XDG_CONFIG_HOME=$PWD/.lab/cache/config" "XDG_DATA_HOME=$PWD/.lab/cache/share" "B300_KERNEL_DIR=$lib")
for k in ep_route multimem fusion fusion_grad; do
  "${run[@]}" nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Xptxas=-v --shared -Xcompiler=-fPIC "01_kernels_cute_ptx/$k.cu" -o "$lib/$k.so"
  "${run[@]}" cuobjdump --dump-sass "$lib/$k.so" > "$lib/$k.sass"
done
one=("${run[@]}" CUDA_VISIBLE_DEVICES=0)
four=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4)
eight=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
"${one[@]}" python3 "$s/profile_fusion.py"
"${one[@]}" python3 "$s/check_norm_grad.py"
for repo in "$model" Qwen/Qwen3.6-35B-A3B; do
  "${one[@]}" python3 "$s/mesh_reference.py" --model "$repo" | tee "$lib/ref.txt"
  ref=$(head -1 "$lib/ref.txt")
  "${four[@]}" "$s/verify_fusion.py" --reference "$ref"
  "${four[@]}" "$s/profile_mesh.py" --fusion --reference "$ref"
done
opts=(--model "$model" --prefill shared --seed 2026 --lr 2e-7 --direct-ipc --evaluate 1024)
watch=("${eight[@]}" python3 "$s/watch_mesh.py" "${opts[@]}")
"${watch[@]}" --steps 32
"${watch[@]}" --steps 32 --fusion all
"${watch[@]}" --steps 32 --fusion all --train-norm
"${watch[@]}" --steps 1024 --updates 300 --eval-every 100 --fusion all --train-norm
"${eight[@]}" python3 "$s/trace_grpo.py" --backend mesh --direct-ipc
"${eight[@]}" python3 "$s/trace_grpo.py" --backend mesh --direct-ipc --fusion all --train-norm
```

[计数器表](evidence/counters.csv)首行第 5 列起保留 NCU 指标全名。沿用上面的命令环境，可单独采集当前两个实现。异或布局仅在临时副本中编译，原目录保持不变。

```bash
p="$s/profiling/2026-12-12-fusion"
metrics=$(head -1 "$p/evidence/counters.csv" | cut -d, -f5-)
prof=("${one[@]}" ncu --cache-control none --clock-control none --target-processes application-only --devices 0 --metrics "$metrics")
"${prof[@]}" --kernel-name 'regex:.*(warp_norm|tile_norm).*' --export "$lib/norm" python3 "$s/profile_fusion.py" --counters
"${prof[@]}" --kernel-name 'regex:.*(tile_norm|rms_grad).*' --export "$lib/grad" python3 "$s/check_norm_grad.py" --counters
alt=$(mktemp -d "$PWD/.lab/tmp/fusion-layout-XXXXXXXX")
mkdir -p "$alt/01_kernels_cute_ptx" "$alt/02_whitebox_engine"
cp 01_kernels_cute_ptx/fusion{.cu,_norm.cuh} "$alt/01_kernels_cute_ptx/"
cp 02_whitebox_engine/b300_fusion.py "$alt/02_whitebox_engine/"
patch -d "$alt" -p1 < "$p/swizzle.patch"
"${run[@]}" nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler=-fPIC "$alt/01_kernels_cute_ptx/fusion.cu" -o "$alt/fusion.so"
alt_env=(env "B300_KERNEL_DIR=$alt" "PYTHONPATH=$alt/02_whitebox_engine:$PWD/02_whitebox_engine:$PWD/03_countdown_ablation:$PWD/01_kernels_cute_ptx")
"${one[@]}" "${alt_env[@]}" python3 "$s/profile_fusion.py"
"${one[@]}" "${alt_env[@]}" ncu --cache-control none --clock-control none --target-processes application-only --devices 0 --metrics "$metrics" --kernel-name 'regex:.*tile_norm.*' --export "$alt/sw" python3 "$s/profile_fusion.py" --counters
```

## 证据边界与归档

- 仓库有[公开文件摘要](evidence/SHA256SUMS)、[私有原件清单](evidence/archive-files.sha256)和[压缩包摘要](evidence/archive.sha256)。原件位于本机仓库内 `.lab/exports/2026-12-12-fusion/fusion.tar.gz`，权限 0600，包含逐条回答、逐卡 NVML、原始 NCU / Nsight Systems 报告、编译日志、反汇编、失败探针、动态库与各阶段源码。未上传原始回答、二进制或模型。解压前可在仓库根目录执行 `sha256sum -c 03_countdown_ablation/profiling/2026-12-12-fusion/evidence/archive.sha256`。
- 本轮复用了上轮归档 `.lab/exports/2026-12-12-mesh/mesh.tar.gz` 的两份官方参考，记录文件和提示 SHA-256。重新运行参考生成脚本也可准备输入。
- 实验中途提取了采样和训练共用的头文件。两套前向精度、3.5 整模计时使用提取前的库，3.6 计时和最终微测使用新库。对比了两版采样 SASS 的全部带地址指令行，摘要相同。历史短测摘要记录当时的基提交及未提交状态，精确源码快照随每次跑次归档。
- 早期脚本把 SGLang 内核的发行包写成 `sgl-kernel`，读取版本时报错，本机实际包名为 `sglang-kernel`。另一次库与 Python 模块同名导致导入失败。这些尝试均未纳入性能统计。
