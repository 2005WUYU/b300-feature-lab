# B300 上的短序列因果注意力

[离线交互报告](report.html) · [CUDA C++ 与 CuTe](../../../01_kernels_cute_ptx/attention.cu) · [接入引擎](../../../02_whitebox_engine/b300_attention.py) · [离线核验](../../verify_attention_evidence.py)

## 结论和范围

**真实 8 题共享预填充，手写核比同输入下最快可用对照缩短约 36%。64 条独立提示，手写核慢约 9%。** 继续执行门控和合并多头后，两种批量都能受益于直接输出词优先布局。在增强后的原生对照上，35B 完整 32 词回放的中位数差距小于 0.2 毫秒。保留默认 SDPA。

验证的是计划中 v10 和 v11 对应的两个局部开关。使用单 SM 的 BF16 矩阵乘、FP32 累加和 512 列 TMEM。每个头只处理 2 至 256 个无填充的因果输入词元。只改采样预填充，单步 KV 缓存与训练前反向沿用原生 SDPA。这里没有做双 SM FP8、长序列在线归约、BF16 双元素指数、跨代 B200 对照或完整版本阶梯验收。

每条自研路径均用同一网格、同一 TMA 布局、同一行归约和输出。先只换左操作数来源，再只换指数。

|采样参数 `--prefill-attention`|概率分子供给第二次乘法|逐元素指数|
|---|---|---|
|sdpa|PyTorch 自选后端|由后端决定|
|shared|复用 Q 的共享内存，CuTe SS|整数分段加三次多项式|
|tmem|从第 256 列起写入 TMEM，CuTe TS|同一多项式|
|ex2|同一 TMEM 位置与 TS|PTX `ex2.approx.ftz.f32`|

## 从机器码读数据流

1. **输入。** 128 个线程负责一个头的 128 行查询。同组查询头共用同一 KV 头。一个线程向 TMA 提交四维映射，保留真实字节步长，按 64 个连续 BF16 分区和 SW128 写入共享内存。序列上界 N 取 128、192 或 256。超界位置零填充，因果掩码另行屏蔽。
2. **分数。** 首个 Warp 等待 Q 和 K 的字节屏障。CuTe 发出 D/16 次矩阵乘，FP32 分数占据 TMEM 低 N 列。第一批乘法完成再让 V 覆盖 K。TMA 读 V 与行归约可重叠。每线程管一行，分两次读取，先找最大值，再求指数及 FP32 行和。
3. **概率。** 每 16 个指数合成 8 个 BF16 对。驻留路径用 `STTM.x8` 写入第 256 至 256+N/2−1 列，第二级 `UTCHMMA tmem[…]` 直接取左操作数。共享内存路径用相同舍入、同样的 512 列分配，第二级为 `UTCHMMA gdesc[…]`。两条路径都没有把概率写到全局内存，因而不能将两者的差值归为节省 HBM 往返。
4. **输出。** 等 V 与概率发布后，将第二级累加结果写回低 D 列。每行在寄存器中乘行和倒数，再一次写 16 个 BF16。未归一化的 BF16 概率分子与 FP32 分母分开处理，输出为物理连续的 B,T,H,D。引擎拿到 B,H,T,D 视图。

以 D=256、N=192 为例，三条核均有 12 条四维 TMA 加载，16 条 QK 和 12 条 PV。只有后两条路径包含 12 条 TMEM 左操作数乘法，只有最后一条有 `MUFU.EX2`。[PTX 与 SASS 片段](evidence/assembly.json)和[逐实例检查](evidence/accuracy.json)涵盖 18 个正式实例及 12 个诊断实例，编译时均无寄存器溢出。静态指令数包含循环体，动态执行量另看 Nsight Compute。

## 从慢核到可测对照

[探索记录](evidence/development.json)保留 12 个可执行草稿的源码摘要、寄存器数和短测。输入是 B=64、T=173、4 个查询头、1 个 KV 头、D=256 的合成数据。每个草稿在同一进程对照默认 SDPA，12 轮预热，48 轮每组 4 次重放。下表为中位微秒。早期短测用于定位方向，最终数字使用独立脚本重测。

|草稿|改动及观察|共享|驻留|硬件指数|SDPA|
|---|---|---:|---:|---:|---:|
|a2|逐 BF16 写回，访存请求过多|173.00|172.97|140.58|33.07|
|a3|打包成 256 位写回|76.82|76.65|42.17|32.96|
|a4|八路行归约，放宽 QK 异步复制等待|76.83|76.69|41.85|32.82|
|a5|首块只计算 128 列，收益未覆盖额外分支|75.91|75.58|42.78|32.90|
|a6|缓存 128 列并展开，寄存器升到 241–254 个|75.52|75.03|44.57|32.86|
|a7|屏蔽值在指数之前选取，分组展开|56.68|50.32|42.19|32.88|
|a8|张量映射和字节屏障替代逐线程复制|43.83|41.81|35.50|32.80|
|a9|只让发射 Warp 等首批 TMA，加大输出展开|43.83|41.85|34.52|32.72|
|a10|完全展开指数循环，多项式路径显著退化|69.72|69.65|35.94|32.83|
|a11 / a12|上界收至 176 列，再跳过无输出 Warp|41.84 / 41.88|40.25 / 40.12|35.70 / 35.56|33.04 / 33.00|
|a13|回到 a9，以 FP32 偏置提取整数部分，强化多项式对照|41.80|41.50|34.42|32.87|

首个草稿因无穷值及 BF16 对转换名称不可用而编译失败，改为显式位表示及原始 BF16 对。a5、a6、a10、a11 和 a12 的硬件指数路径均未保留。一次改动涉及多个参数的行只作组合观察。

[原始计数摘要](evidence/ncu.json)用相同的[指标集](evidence/metrics.txt)，保持设备时钟及缓存策略不变。以下为每次启动的量，采集重放耗时不进入速度表。

- **写回。** `early` 到 `packed`，全局写扇区 11,337,728 → 708,608，恰好减少到 1/16。输出有效载荷为 22,675,456 字节，按每扇区 32 字节正好 708,608 个。这里计的是 L1TEX 请求，实际 HBM 字节取决于缓存。
- **搬运。** `mask` 到 `tma`，硬件指数路径每次启动由 512 个 CTA 发出 6,144 次 TMA，动态 Warp 指令从 11,751,424 降到 8,017,920。张量管线活跃比例从 12.81% 到 15.47%，长记分牌等待占比从 25.59% 升到 32.63%。比例上升与总指令减少同时发生。
- **指数。** 正式 `d256` 驻留多项式到硬件指数，寄存器 151 → 47，动态指令 11,892,736 → 7,907,840，XU 指令 5,120 → 398,336。在这个形状中 512 × 4 × 192 = 393,216，与 XU 增量一致。两个版本共享相同的矩阵乘和概率地址。该实验能比较上述两种实现，不能推出代际吞吐翻倍或指数计算已被完全隐藏。
- **剩余差距。** 真实 `real64` 中 PyTorch 和自研硬件指数的张量管线活跃比例分别为 33.79% 与 15.85%，长记分牌等待占比为 8.87% 与 33.13%。自研实例每个 CTA 需要 160 KiB 动态共享内存和 512 列 TMEM。下一步优先检查块间并发与 V 预取时机。仅凭等待类别还无法定位到某一条加载。

## 和本机可用的原生后端比较

[单核脚本](../../profile_attention.py)在同一批 BF16 输入上测试默认 SDPA、单独指定 Flash、cuDNN、Efficient、零步长展开单 KV 头的 Flash 与 Efficient，以及本机 FlashAttention 4 的默认、请求打包、请求分开三种入口。256 维专用路径内部关闭 GQA 打包，三个入口可能落到同一内核。强制 cuDNN 在本机拒绝 D=256，直接 Efficient 拒绝不等头数，单列失败原因。最快对照只从通过精度检查的实测候选中选取。

合成输入为种子 55 的随机 BF16。模型输入取自 35B 四卡 TP4+EP4 第 0 秩第 3 层，经过归一化和部分旋转，4 个查询头、1 个 KV 头、D=256。T=141 时分别运行 64 条不同提示和前 8 题各 8 份的共享提示。两种批量各自在实际图预热时取样。只采集第一处完整注意力，不能替代所有层的分布。

每个后端捕获独立 CUDA 图，随机轮换，12 轮预热，48 轮每组连续重放 8 次取均值，再报告中位微秒。排除编译、CPU 构造描述符与图捕获。两次独立进程的顺序种子分别为 2026 和 2027。表中每格按两轮排列。

|输入|最快对照|shared|tmem|ex2|
|---|---:|---:|---:|---:|
|合成 64×173，D=128|FA4 12.772 / 12.818|31.196 / 31.196|31.170 / 31.168|23.174 / 23.182|
|合成 64×173，D=256|Flash 展开 32.642 / 32.612|41.414 / 41.440|41.396 / 41.384|34.786 / 34.738|
|模型 64×141|Flash 31.678 / 31.684|41.412 / 41.382|41.388 / 41.334|34.518 / 34.474|
|模型 8×141|Efficient 展开 16.844 / 16.794|12.754 / 12.758|12.754 / 12.738|10.716 / 10.712|

[第一轮](evidence/events1.json)与[第二轮](evidence/events2.json)均含全部事件和精度。**只把概率从共享内存移到 TMEM，收益很小。** 切换硬件指数后，两轮合成 D=128 均缩短约 25.6%，合成 D=256 约 16%。真实 8 题时手写核只有 64 个 CTA，单核就能完成。NCU 看到默认 PyTorch 启动分段 Flash 和归并两个核，FA4 路径还需布局转换。这个观察只覆盖当前规模。

### 一次原生对照失效

[布局复现](evidence/layout.json)固定 64 条真实输入。FA4 4.0.0b19 接到转置后的 B,T,H,D，Q 的元素步长为 144384、256、36096、1。首次调用相对 FP64 输出误差 0.001707，再次调用变为 0.935723。随后依次使用连续副本、原视图、连续副本，分别得到 0.001707、0.935723、0.001707。第一次混合形状的基准因此中止，结果未计入正式表。

本机安装的 `flash_attn/cute/interface.py` 在编译缓存未命中分支内执行 256 维输入连续化，专用前向代码在 `sm100_hd256_2cta_fmha_forward.py` 按形状构造连续步长。两份本机文件的摘要附在复现记录中。正式脚本对 256 维 FA4 每次调用显式保证连续，计入图内复制，未更改已安装库。

另做[预排第一轮](evidence/prepared1.json)与[预排第二轮](evidence/prepared2.json)。所有后端在图外都拿到词优先连续副本，输入值摘要相同。真实 8 题下最快 FA4 为 12.78 / 13.50 微秒，手写 EX2 为 10.69 / 10.70。真实 64 题下 SDPA 为 31.74 / 31.56，手写 EX2 为 33.52 / 33.49。预排只说明输入已满足布局的情形。

### 精度边界

[独立 FP64 参考](../../verify_attention.py)展开 GQA 并显式构造因果掩码。诊断实例在转 BF16 前返回 FP32 分子和行和倒数，以 FP64 相乘恢复概率，须逐元素复现正式实例的 BF16 输出。下表为相对 FP64 的最大绝对误差，含 QK 累加和行归约影响。最后两列先将分子舍入到 BF16，再乘同一倒数。

|输入|多项式|硬件指数|多项式舍入后|硬件指数舍入后|
|---|---:|---:|---:|---:|
|合成 D=128|1.786e-4|2.280e-7|1.271e-3|1.271e-3|
|合成 D=256|1.829e-4|4.203e-7|1.112e-3|1.104e-3|
|模型 64 条|1.820e-4|1.712e-6|1.042e-3|1.086e-3|
|模型 8 题|1.820e-4|1.253e-6|1.026e-3|1.013e-3|

真实 64 条的最终输出相对二范数误差，SDPA 为 0.001702，驻留多项式为 0.001707，硬件指数为 0.001707。硬件指数改善了分子舍入前的误差，BF16 概率舍入会掩盖这部分收益。

40 组边界覆盖两个头维、两种布局和十个长度，含 128、192 两个分界的两侧。检查分组首行、未来词隔离、行和、共享与驻留结果一致，另有 8 项拒绝用例。对专用模板运行 Compute Sanitizer 的 memcheck 和 synccheck，均为 0 错误。这些测试无法证明所有并行时序。

## 35B 中的归因

Qwen3.5-35B-A3B-Base 的 40 层包含 30 层 DeltaNet 与 10 层完整注意力。四卡 TP4+EP4，使用 BF16、Warp 路由、已有头部和残差融合、共享专家侧流及 NCCL。预填充含 KV、递推状态、首词选择和共享提示的状态展开。解码图沿用原生单步。每个进程用同批量 SDPA 产生 32 个强制输入，预热一轮后轮转 16 轮，每轮先取四卡最慢 CUDA 事件，再统计中位数。下一进程反向构建四张图。只用同一行的实现作配对比较。

### 核慢，整层为什么可能更快

[常规时间线](evidence/timeline.json)和[交换乘数的时间线](evidence/gate-timeline.json)各用独立进程跟踪第 0 秩，64 条不同提示。下表为十层节点时间之和，单位微秒。只列从注意力到合并头的片段，包含 Sigmoid 和乘法。节点和不能代替全模型关键路径。

|实现|注意力|Sigmoid|门乘法|重排|合计|
|---|---:|---:|---:|---:|---:|
|SDPA|296.74|258.85|252.42|203.49|1011.49|
|shared|392.45|257.25|63.97|0|713.67|
|tmem|383.84|256.58|60.45|0|700.87|
|ex2|323.90|256.29|62.46|0|642.66|
|SDPA 加门优先|295.04|257.86|251.81|0|804.71|
|ex2 加门优先|324.99|257.12|62.56|0|644.67|

[引擎中的门控](../../../02_whitebox_engine/b300_infer.py)原先执行 `output * gate.sigmoid()`。以本轮输入，SDPA 输出转置后，逐元素乘法沿用头优先的物理顺序，合并多头时触发一次复制。交换为 `gate.sigmoid() * output` 后，乘法结果直接按词优先写回。每层减少一个复制节点，图从 1,663 个核降为 1,653 个。手写核从一开始就输出词优先，两侧布局相同，乘法命中向量化实现。四个模式均验证交换顺序之后末词隐藏状态完全相等。

### 从首词到整批

表内为「首词 / 32 词整步」中位毫秒。完整的解码时间、每次事件、预测和输入摘要见[常规第一轮](evidence/tp1.json)、[常规第二轮](evidence/tp2.json)、[门优先第一轮](evidence/gate1.json)、[门优先第二轮](evidence/gate2.json)。

|提示与进程|SDPA|shared|tmem|ex2|
|---|---:|---:|---:|---:|
|64，正序|39.421 / 320.982|39.115 / 320.619|39.137 / 320.655|39.096 / 320.617|
|64，逆序|39.444 / 321.069|39.123 / 320.712|39.151 / 320.732|39.138 / 320.732|
|8，正序|15.057 / 294.203|14.910 / 294.051|14.943 / 294.079|14.962 / 294.109|
|8，逆序|15.057 / 294.250|14.958 / 294.093|14.909 / 294.037|14.968 / 294.123|
|64，门优先正序|39.197 / 320.458|39.136 / 320.340|39.127 / 320.350|39.142 / 320.364|
|64，门优先逆序|39.243 / 320.653|39.152 / 320.531|39.127 / 320.482|39.058 / 320.476|
|8，门优先正序|14.990 / 293.775|14.927 / 293.702|14.932 / 293.688|14.949 / 293.717|
|8，门优先逆序|15.009 / 293.964|14.939 / 293.864|14.932 / 293.839|14.949 / 293.891|

同一次运行中，tmem 和 shared 的全词表分数、所有位置的预测与对数概率相等。与 SDPA 相比，三者的首位最高分词在 64/64 和 8/8 条独立提示上一致。64 条独立提示下三者在 2,048 个位置均有 2,033 个最高分词相同。共享提示下多项式两组为 2,028，硬件指数为 2,040。共享组每题的 8 条重复轨迹不宜当作 8 个独立样本。

**决策。** 原生和自研都开放独立的 `--gate-first` 预填充控制。单核中硬件指数的收益到整步已很小，甚至会在不同进程中换序。下一轮更值得研究的方向是利用词优先布局融合门控，并优先看占主要时延的解码。

## 八卡训推展示

四张训练卡加四张采样卡，仍为 35B BF16。共享预填充、直接 IPC、共享专家并行、训练归一化和解码多播保持一致，沿用原门乘顺序。每批 8 题，每题 8 条回答，最多 32 词元，种子 2026，学习率 2e−7。四组分别从源权重启动。每组 32 批均做了 32 次实际更新，通过 IPC 与副本校验。[逐批记录](evidence/training)已逐条重判。

|模式|预填充 ms|后 31 词 ms|训练 ms|整批 ms|八卡 kJ|全部 1,024 题|去重后 917 题|
|---|---:|---:|---:|---:|---:|---:|---:|
|sdpa|15.742|284.287|338.384|718.372|66.703|217 → 259|174 → 210|
|shared|15.586|284.858|337.168|716.444|66.542|218 → 263|174 → 213|
|tmem|15.562|283.925|338.053|718.388|66.613|218 → 257|174 → 208|
|ex2|15.569|283.383|337.578|717.961|66.271|221 → 265|176 → 213|

同题、同宽、同版本对齐第 5 至 32 批。前 4 批有建图开销。各项取独立中位数，整批还含判分、同步与校验。能耗为这 28 批连续窗口的八卡 NVML 能量计差值。采样时钟与功率未锁定。训练结果仅作链路检查，不能证明某个开关提高正确率。

[轨迹对照](evidence/trajectories.json)中，shared 与 tmem 的初始 1,024 条贪心文本和第 1 批 64 条采样文本完全一致。第 2 批有 12 条文本改变，其中 3 条奖励改变。首次可见差异位于更新 1 之后，缺少逐参数和逐步采样随机状态快照，不能把后测差异单独归因于概率驻留。SDPA 与硬件指数的训练前文本已相差 130 条。

[4B 四卡](evidence/dense.json)另用随机词号检查 32 层预填充、原生单词解码和默认训练梯度。相对同卡组 SDPA 的预填充隐藏状态误差，shared 和 tmem 同为 1.234%，ex2 为 1.104%。两个多项式路径的最终隐藏状态和下一步隐藏状态一致。这里的 426 份梯度来自原生训练路径。

## 复跑与原件

实验跨 2026-12-12 至 13 日 UTC。NVIDIA B300 SXM6 AC，PyTorch 2.13.0+cu130，NVCC 13.0.88，FlashInfer 随附 CUTLASS 4.5.0 C++ 头文件，FlashAttention 4.0.0b19，NCU 2025.4，Nsight Systems 2026.4.1。常规单核两轮用 GPU4，预排两轮分别用 GPU5 和 GPU0。四卡计时用 GPU0–3，系统时间线用 GPU4–7 的第 0 秩。部分独立任务在不同卡组并行，八卡训练均串行。没有修改时钟、功率、共享模型和外部包。

从仓库根目录运行。默认核验只需 Python 标准库。以下 GPU 命令复用本机已准备的只读模型、训练集及本地缓存。先确认卡组空闲。完整验收会新建目录、重编所有内核并检查 4B 和多卡路径。

```bash
set -euo pipefail
s=03_countdown_ablation
p="$s/profiling/2026-12-13-attention"
python3 -B "$s/verify_attention_evidence.py"
run=("$s/run_local.sh" env HOME="$PWD/.lab/cache" XDG_CONFIG_HOME="$PWD/.lab/cache/config" XDG_DATA_HOME="$PWD/.lab/cache/share")
work=$(mktemp -d "$PWD/.lab/tmp/attention.XXXXXXXX")
"${run[@]}" python3 -u "$s/verify_prep.py" --gpu | tee "$work/verify.log"
export B300_KERNEL_DIR=$(head -1 "$work/verify.log")
one=("${run[@]}" CUDA_VISIBLE_DEVICES=0)
four=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4)
eight=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
model=Qwen/Qwen3.5-35B-A3B-Base
for tool in memcheck synccheck; do
  "${one[@]}" compute-sanitizer --tool "$tool" --error-exitcode 6 --kernel-name kns=_Z9attention python3 "$s/verify_attention.py" > "$work/$tool.json"
done
"${one[@]}" python3 -u "$s/mesh_reference.py" --model "$model" | tee "$work/ref.log"
ref=$(head -1 "$work/ref.log")
for runid in tp1 tp2 gate1 gate2; do
  flags=()
  if [[ $runid == *2 ]]; then flags+=(--reverse); fi
  if [[ $runid == gate* ]]; then flags+=(--gate-first); fi
  "${four[@]}" "$s/profile_attention_model.py" --reference "$ref" "${flags[@]}" | tee "$work/$runid.log"
done
inputs=$(head -1 "$work/tp1.log")
bench=(python3 -u "$s/profile_attention.py" --model-input "$inputs")
"${one[@]}" "${bench[@]}" --layout-check
for seed in 2026 2027; do
  "${one[@]}" "${bench[@]}" --seed "$seed"
  "${one[@]}" "${bench[@]}" --seed "$seed" --prepared
done
for shape in 128 256 model64 model8; do
  "${one[@]}" /opt/ncu/ncu --clock-control none --cache-control none --profile-from-start off \
    --metrics "$(cat "$p/evidence/metrics.txt")" --export "$work/$shape" "${bench[@]}" --profile "$shape"
  "${run[@]}" /opt/ncu/ncu --import "$work/$shape.ncu-rep" --csv --page raw --print-units base > "$work/$shape.csv"
done
for order in model gate; do
  flags=()
  if [[ $order == gate ]]; then flags+=(--gate-first); fi
  "${four[@]}" --no-python bash -c '
    dest=$1
    shift
    if [[ $LOCAL_RANK == 0 ]]; then
      exec nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none -o "$dest" python3 -u "$@"
    fi
    exec python3 -u "$@"' trace "$work/$order" "$s/profile_attention_model.py" --reference "$ref" --trace "${flags[@]}"
done
for mode in ex2 sdpa tmem shared; do
  "${eight[@]}" python3 -u "$s/watch_mesh.py" --model "$model" --prefill shared --steps 32 --evaluate 1024 \
    --seed 2026 --lr 2e-7 --direct-ipc --fusion all --train-norm --parallel-shared --decode-reduce multicast \
    --prefill-attention "$mode" 2>&1 | tee "$work/$mode.log"
  loop=$(grep -m1 '^/.*/35b-loop-' "$work/$mode.log")
  devices=$(grep -m1 '^/.*/devices-' "$work/$mode.log")
  "${run[@]}" python3 "$s/audit_grpo.py" "$loop/batches.jsonl"
  "${run[@]}" python3 "$s/audit_mesh.py" --run "$loop" --nvml "$devices/devices.csv" --steady
done
```

[公开清单](evidence/SHA256SUMS)覆盖脱敏表与摘要。实验在本版提交前运行，训练元数据指向上版提交并标记工作区有变更。为缩短内核函数曾尝试拆出写回，寄存器分配随之变化，弃用该重构。最终只提取同步和分配函数。[重编译核验](evidence/rebuild.json)记录了动态库文件摘要变化、完整 SASS 相同及 40 组逐例数值一致。

本地原件在 `.lab/exports/2026-12-13-attention/attention.tar.gz`，权限 0600，约 124 MiB。[内容清单](evidence/archive-files.sha256)含 575 个文件，包括 8 份 NCU、2 份 Nsight Systems、探索草稿及故障日志、PTX/SASS、真值与计时脚本、四次训练的源码快照、逐条回答和能耗。真实激活与训练回答只留在本机。归档不含模型权重。要复核已归档的两个时间窗，使用上面创建的临时目录和下列命令。新采集的时间戳会变化。

```bash
bundle=.lab/exports/2026-12-13-attention/attention.tar.gz
sha256sum -c "$p/evidence/archive.sha256"
for order in model gate; do
  tar -xOf "$bundle" "experiments/$order.nsys-rep" > "$work/original-$order.nsys-rep"
  "${run[@]}" nsys export -t sqlite -o "$work/original-$order.sqlite" "$work/original-$order.nsys-rep"
done
python3 -B "$s/verify_attention_evidence.py" --timeline "$work/original-model.sqlite" "$work/original-gate.sqlite"
```
