# 35B 的 40 层怎样在八张 B300 上完成 300 次更新

[下载后离线回放 338 批](report.html)　·　[逐批表](evidence/long/steps.csv)　·　[评估表](evidence/long/eval.csv)　·　[免 GPU 复核](../../verify_mesh_evidence.py)　·　[复跑命令](#复跑命令)

2026-12-12，单机 8 张 NVIDIA B300 SXM6 AC，PyTorch 2.13.0+cu130，CUDA 13.0。Qwen3.5-35B-A3B-Base 的 40 层已完成真实采样、判分、全参数反向、AdamW 和权重热更新。Qwen3.6-35B-A3B 只验证整模型推理。另有一组 4B 生成长度对照。

## 先看策略实际学到了多少

|真实更新数|完整测试集|排除训练等价题|相对初始新增正确 / 原有正确转错|
|---:|---:|---:|---:|
|0|217/1024 · 21.19%|174/917 · 18.97%|0 / 0|
|100|361/1024 · 35.25%|293/917 · 31.95%|198 / 54|
|200|390/1024 · 38.09%|322/917 · 35.11%|216 / 43|
|300|376/1024 · 36.72%|313/917 · 34.13%|218 / 59|

第 200 次是四个评估点中最高的一次。到第 300 次，新增正确相对初始多 2 题，转错多 16 题，净少 14 题。一次轨迹无法区分过拟合与训练波动。固定测试集反复用于观察，不能据此声称第 200 次是最优停止点。未达 75% 目标。

[训练参数与原始摘要](evidence/long/summary.json)采用与[上一轮 4B](../2026-12-12-grpo/README.md)相同的短答模板、种子 2026、学习率 2e-7、每批 8 题各 8 条、32 词元、无 TIS。Countdown 前 327680 题用作训练切分，紧随的 1024 题贪心评估。按目标数与排序后的输入多重集排除 107 道训练等价题。单种子、单任务，不保存更新后的权重或优化器快照，仅在显存中连续更新。可回放实验记录，无法从第 200 步恢复训练。

## 读一批代码

1. [分片](../../../02_whitebox_engine/b300_mesh.py)只从映射文件取本卡部分。每个角色占四卡，每卡每层 64 个完整专家。第 i 层仅由 i 模 4 对应的卡加入共享专家。共 30 层 DeltaNet 和 10 层完整注意力，四卡均持有全路由器。每卡 573 个权重张量，字节区 17,372,518,816 字节。A_log 和门控归一化用 FP32。
2. [采样](../../../02_whitebox_engine/b300_rollout.py)在卡 4 至 7 上完成。各题预填充一次，缓存复制到八条独立轨迹。单词 CUDA Graph 覆盖全部 40 层及词表抽样。路由从 256 个专家选 8 个，卡上直方图和稳定排列找本地行。各卡输入已复制，归约注意力及专家的部分和，全程无专家行 All-to-All。词表每卡 62080 行，只交换获胜候选和分母统计。
3. [判分](../../countdown_data.py)截到首个结束标签或 EOS。正确得 1，合法但结果错得 0.1，其余为 0。每题独立标准化，组内全同分的优势为零。[训练](../../../02_whitebox_engine/b300_train.py)在卡 0 至 3 上用有效位置重算策略概率。输出头独立于输入词表，分块计算两路梯度。每卡 FP32 主权重与两份动量常驻，反向无需重新运行整个前向。
4. 两个 KV 头分别由卡 0/1、2/3 持有，各对内只合并本头的 K、V 投影梯度。源权重的 `k_norm` 是单条跨头共享的 256 维向量，和 Q 归一化、DeltaNet 门控归一化、路由器一样需合并四卡梯度。输入归一化在输入梯度归约之后求导，无需再求一次和。结束时 171 个全组复制张量和 20 个双卡复制张量逐字节相同。
5. [同步](../../../02_whitebox_engine/b300_micro_rl.py)按 0→4、1→5、2→6、3→7 四对进行。CUDA IPC 只交换一次句柄，采样侧固定地址原位更新。启动及每批都经独立 NCCL 发送再逐字节核对，下一批复用已捕获的图。

### 哪些批次最花时间

|批次范围|批数|采样含广播|判分及分发|训练|刷新|独立校验等|整步均值|
|---|---:|---:|---:|---:|---:|---:|---:|
|全部|338|472.45|8.05|386.48|37.16|43.18|947.33|
|有更新且提示长度已预热|292|473.15|5.45|396.01|37.16|42.72|954.48|
|同分跳步|38|469.29|5.68|121.05|37.14|42.41|675.56|

单位毫秒。各项按同一批均值，保留同步与微小的计时边界开销。首行包含另两行和 8 批新长度更新。338 批整步合计 320.20 秒，另有 3.00 秒按长度准备和四次评估等开销。292 批中预填充平均 21.50 毫秒，31 次解码平均 451.54 毫秒。38 批虽跳过反向，仍计算策略漂移和同步校验。

326603 个有效词中，658 个的训练与采样概率比超出 0.5 至 2，逐批平均绝对对数概率差再平均为 0.01465，单词最大 4.34869。需继续观察尾部漂移。无 TIS 的结果不回答开启裁剪能否提升准确率。

## 先把梯度、缓存与分片误差分开

[首层反向对照](evidence/grad.json)固定随机输入和上游梯度，在四个逻辑分片分别跑 23 行和 257 行。逐专家 `F.linear` 独立扫描词号、槽号对照紧凑分组乘法。8 例输出、路由器梯度、下投影梯度逐值相同，输入梯度最大相对 L2 为 0.002895，上投影为 0.0000948。未命中专家的权重梯度全部为零。此项覆盖首层局部计算，全模型另以真实反向与复制一致性验证。

[官方单卡](../../mesh_reference.py)用 Transformers 5.12.1 的 SDPA、grouped_mm，恢复 60 份敏感参数。两套模型分别取同样的 64 条 141 词元提示。对齐嵌入和 40 层末位置，再按官方整段重算的最高分词强制推进 3 次，每位置核对 248320 列 FP32 分数。KL 方向从参考到候选。

|[四卡缓存](../../verify_mesh.py)与官方重算对照|四个位置的 Top1 一致数|共 256 行|最末隐状态相对 L2，预填充|
|---|---|---:|---:|
|[3.5](evidence/ctrl35.json)|64 / 64 / 64 / 61|253|0.06663|
|[3.6](evidence/ctrl36.json)|64 / 61 / 63 / 59|247|0.09428|

3.6 生成第 2 词的位置，官方缓存对官方重算的平均 KL 为 0.08955，四卡缓存对四卡重算为 0.27246，四卡重算对官方重算为 0.18094，四卡缓存对官方重算为 0.22214，最差一行 5.52。差异在整段重算时仍存在，单卡自身也有缓存差异。BF16 加法顺序、递推和专家选择都可能影响后续层，现有证据不足以认定单一原因。两套模型将原生 Top8 换成 Warp 后，四个位置的全部分数均逐位相同。这个结论限于本批、当前软件栈和相同的 NCCL 路径。

## 在整模型上复测 B300 特性

### Warp、分组 Tensor Core 与 NVSwitch

[计时脚本](../../profile_mesh.py)固定 3.5 权重，先按原生 Top8 和 NCCL 生成，再让每套图都逐行读相同的 31 个后续输入。全批独立预填充，区别于训练采样中每题只算一次。每种图预热后轮换顺序，12 轮各测四种配置。对每一项先取四卡较慢的 CUDA Event 时间，再取 12 轮中位数。[逐轮值](evidence/time35.json)可复算。原生仅指 Torch Top8，其余共用相同的 GPU 派发、合并和 CUTLASS 分组乘法。

|Top8 与归约|预填充 ms|31 次解码 ms|整批 ms|与首行预测一致|
|---|---:|---:|---:|---:|
|原生 Top8，NCCL|65.11|411.41|476.53|2048/2048|
|Warp，NCCL|60.11|394.16|454.23|2048/2048|
|Warp，预填充多播|59.28|394.67|453.96|2033/2048|
|Warp，全程多播|59.38|407.22|466.58|2032/2048|

[CUDA C++](../../../01_kernels_cute_ptx/ep_route.cu)的 Warp Top8 保留同分槽序，12 轮都比原生选择更快。整批中位数缩短 4.68%，对应的最高分词与其对数概率一致。只在预填充使用[多播 PTX](../../../01_kernels_cute_ptx/multimem.cu)只再省 0.27 毫秒，还改变预测。全程多播把解码拖慢了，64 行只有 256 KiB 的残差，屏障和发射代价值得单独测。本轮保留 Warp + NCCL 为 35B 默认选项。

[混合通信短轮](evidence/hybrid/summary.json)还接入四卡采样、四卡训练及直接 IPC。16 次更新从 217/1024 到 235/1024。初始 917 题子集得分 171，默认 NCCL 为 174。完整集初分相同也可能答对了不同的题。此轮同时改变多个因素，只验组合能运行。

### 为什么要看 CUTLASS 的完整符号

Nsight Systems 2026.4.1 在第 5 批只采集卡 0 和卡 4，重放图按节点跟踪。[原始暂存路径](evidence/stagedTrace.json)与[直接导出](evidence/directTrace.json)计数一致，以下核耗时取前者。各类按符号累计 GPU 时间，可能重叠，不能相加作墙钟。先前只按名字里的 grouped 与 gemm 归类会把指针准备误记为实际乘法。已保留首次归类和修正后的聚合。

|卡与范围|实际节点或调用|累计 ms|对应的硬件或代码|
|---|---:|---:|---|
|卡 4，Warp 选 8|1280|2.59|32 个位置各 40 层，直方图、定位、派发、激活和合并也各 1280 次|
|卡 4，分组指针准备|2560|3.65|`prepare_grouped_gemm_data`，尚未做矩阵乘法|
|卡 4，预填充分组投影|80|2.90|`SM100_MMA_F16BF16_2x1SM_SS` 与 `SM100_TMA_2SM_LOAD`|
|卡 4，解码分组投影|2480|62.76|`SM100_MMA_F16BF16_SS` 与 `SM90_TMA_LOAD_MULTICAST`|
|卡 0，双 SM 分组投影|240|20.61|40 层 × 两个矩阵 × 前向、输入梯度和权重梯度|
|卡 0，按索引搬运|120|26.20|`indexFuncLargeIndex`，训练紧凑行与局部梯度|
|卡 4，三个逐元素核族|56321|141.68|含向量化与展开实现，见 `elementwise`|
|卡 4，NCCL|2626|78.53|包括残差归约、词表与广播等通信|

上表两种 MMA 的 `clusterX` 都是 2。簇宽描述 CTA 编组，具体有几个 SM 协作一条 MMA 要查实例化的 CuTe 类型。这里依据运行时 CUTLASS 符号及计数，未将其写成 SASS 指令计数。Tensor Core 上跑的是原生 BF16 分组乘法，尚未把此前的 NVFP4 K96 算子接入 35B 全模型。

训练侧为了保留可导的紧凑行，每层读取最后一个分组结束偏移，代码有 40 次标量同步，时间线该区间共见 50 次 4 字节设备回读。解码图的路由完全在 GPU 上。优先继续定位逐元素核的输入输出与通信边界，再评估融合和去同步，避免仅凭一个快核推断整步收益。

### IPC 的暂存到底花多少时间

基线每卡将权重复制到独立 `cudaMalloc` 区，采样端通过跨进程映射拉取。改成在这块独立显存上直接建立 Torch 权重视图后，优化器回写即发布所需的分片。保持导出区的生命周期、采样图地址和独立校验不变。

[20 对计时与 16 次真实更新](evidence/direct/summary.json)使用相同初始权重交替先后次序，各预热两次。四对卡并行刷新中位数 **37.14 → 31.77 毫秒**，20 对全部缩短，省 14.46%。训练卡每步少做一次 17,372,518,816 字节本卡复制，采样卡仍有一次等长 P2P 读取。两份时间线的 `ipc.copies` 分别记录了这个差别。独立 NCCL 校验另计。300 次更新使用原始暂存，不能将刷新收益扩展到全程。

## 测量失败与修正

### NVML 串行轮询丢失采样点

[长轮实测](evidence/long/devices.csv)使用每 50 毫秒一次的串行查询，首个测试批到最后一批共约 372 秒。八卡实际约 16.66 Hz，最大间隔 150.00 毫秒。分卡累计能量计数器差值共 1,090,692 J，约 0.303 kWh，仅计 GPU，包含该窗口内评估及等待。采样观察到训练卡峰值 212.7 GiB，采样卡峰值 70.6 GiB，最高温度 55°C。框架对应已分配峰值 162.3 和 51.9 GiB，不含独立 IPC 区、缓存池保留区等全部设备占用。

[并行采集](../../watch_mesh.py)改为每卡独立查询、用单调时钟对齐。相同字段的[短轮复测](evidence/hybrid/devices.csv)约 47.25 秒，每卡实测 20.00 Hz，最大间隔 50.18 毫秒。两轮分别记录，避免用复测频率重标原数据。卡号按 NVML 编号，本机已核对进程设备与 NVML 顺序一致。窗口两端分别选取首个不早于目标时间的样本。短轮不能替代长轮的能耗估计。

### 4B 更换提示后，32 词元把多数答案截断

[等式提示](../../countdown_data.py)要求先给中间等式再提交表达式。初始模型三轮的 1024 条贪心文本全部满足短版是长版前缀。[96 词元回放](evidence/lengths.json)按 32、40、48、56、64、96 的完成位置分别得 1、223、225、278、278、278 题。64 是看到这组结果后追加的实测，测试集参与了长度选择。

|上限|初始答对|到上限仍无结束标签|16 批真实更新|末测答对|已预热共同更新批解码 / 整步均值 ms|
|---:|---:|---:|---:|---:|---:|
|[32](evidence/e32/)|1|1002|9|1|278.79 / 539.04|
|[64](evidence/e64/)|278|156|16|286|566.57 / 868.85|
|[96](evidence/e96/)|278|18|16|292|854.22 / 1190.09|

三组同题、已预热、均更新的交集为 8 批。64 对 96 平均少用 287.65 毫秒解码和 321.24 毫秒整步。不同长度会改变采样序列和更新轨迹，初始得分相同不能保证最终得分相同。默认短答提示仍可用，见[4B 兼容回归](evidence/legacy/summary.json)。

## 复跑命令

仓库根目录执行。免 GPU 验证只用 Python 标准库。

```bash
python3 -B 03_countdown_ablation/verify_mesh_evidence.py
```

以下命令使用已准备好的模型与数据集。每次运行创建自己的目录。四卡命令在 0 至 3 卡执行，八卡实验按顺序独立运行。`watch_mesh.py` 通过标准错误打印 NVML 目录，训练脚本通过标准输出打印训练目录。

```bash
set -euo pipefail
s=03_countdown_ablation
model=Qwen/Qwen3.5-35B-A3B-Base
"$s/run_local.sh" true
lib=$(mktemp -d "$PWD/.lab/tmp/mesh-lib-XXXXXXXX")
run=("$s/run_local.sh" env "HOME=$PWD/.lab/cache" "XDG_CONFIG_HOME=$PWD/.lab/cache/config" "XDG_DATA_HOME=$PWD/.lab/cache/share" "B300_KERNEL_DIR=$lib")
for k in ep_route multimem; do
  "${run[@]}" nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler=-fPIC "01_kernels_cute_ptx/$k.cu" -o "$lib/$k.so"
done
four=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4)
eight=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
loop=("${eight[@]}" torchrun --standalone --nproc-per-node=8 "$s/countdown_loop.py")
"${run[@]}" CUDA_VISIBLE_DEVICES=0 python3 "$s/check_mesh_grad.py"
for repo in "$model" Qwen/Qwen3.6-35B-A3B; do
  "${run[@]}" CUDA_VISIBLE_DEVICES=0 python3 "$s/mesh_reference.py" --model "$repo" | tee "$lib/ref.txt"
  ref=$(head -1 "$lib/ref.txt")
  "${four[@]}" "$s/verify_mesh.py" --reference "$ref"
  if test "$repo" = "$model"; then
    "${four[@]}" "$s/profile_mesh.py" --reference "$ref"
  fi
done
opts=(--prefill shared --seed 2026 --lr 2e-7)
for limit in 32 64 96; do
  "${loop[@]}" "${opts[@]}" --steps 16 --evaluate 1024 --equations --response "$limit" | tee "$lib/e$limit.txt"
done
"${eight[@]}" python3 "$s/watch_mesh.py" --serial-nvml --model "$model" "${opts[@]}" --steps 1024 --updates 300 --eval-every 100 --evaluate 1024 2>"$lib/devices.txt" | tee "$lib/long.txt"
"${loop[@]}" "${opts[@]}" --model "$model" --steps 16 --direct-ipc --compare-ipc
"${eight[@]}" python3 "$s/watch_mesh.py" --model "$model" "${opts[@]}" --steps 16 --evaluate 1024 --transport hybrid --direct-ipc
"${eight[@]}" python3 "$s/trace_grpo.py" --backend mesh
"${eight[@]}" python3 "$s/trace_grpo.py" --backend mesh --direct-ipc
long=$(head -1 "$lib/long.txt")
"${run[@]}" python3 "$s/audit_grpo.py" "$long/batches.jsonl"
"${run[@]}" python3 "$s/audit_mesh.py" --run "$long" --nvml "$(head -1 "$lib/devices.txt")/devices.csv" --lengths "$(head -1 "$lib/e32.txt")" "$(head -1 "$lib/e64.txt")" "$(head -1 "$lib/e96.txt")"
```

## 原始记录与边界

[公开摘要清单](evidence/SHA256SUMS)可离线校验。实验运行时基于 `77fbcb0` 的工作区继续开发，启动时逐文件归档实际代码并记录摘要。长轮早于直接 IPC 开关，未出现该字段即原始暂存。`mean_after_first` 排除首批，和上文按是否更新及是否预热筛选的口径不同。

本机 `.lab/exports/2026-12-12-mesh/mesh.tar.gz` 共 964,027,338 字节，权限 0600。内有四份原始 `.nsys-rep`、NVML 全量读数、启动源码、原始轨迹和两套官方参考张量。包含本机路径和原始回答，未上传 GitHub。用[整包 SHA256](evidence/archive.sha256)核验下载，再用[逐文件清单](evidence/archive-files.sha256)复核。原始 SQLite 可由 Nsight Systems 从报告重新导出。

```bash
sha256sum -c 03_countdown_ablation/profiling/2026-12-12-mesh/evidence/archive.sha256
```
