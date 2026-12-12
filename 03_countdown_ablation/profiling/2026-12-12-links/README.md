# 四卡专家归约为什么慢，怎样让八卡训推受益

[逐层回放](timeline.html) · [核对全部公开证据](../../verify_links_evidence.py) · [上轮融合基线](../2026-12-12-fusion/README.md)

在八张 B300 SXM6 AC 上，训练用 GPU 0–3，采样用 GPU 4–7。先把共享专家从主流拆出去，再改解码的两处 256 KiB 归约。两步分别针对**四卡开始通信的时间差**和**末卡进入后的剩余时间**。前者单独启用也有收益。新归约仅供这台机器做实验，默认保留串行和 NCCL。

## 1. 先从真实图分出两个问题

[采集脚本](../../trace_grpo.py)在第 5 个训练批用 Nsight Systems 2026.4.1 追踪四个采样进程和一张训练卡。提示宽 145，64 行，每次生成 32 词。对每个进程用 SQLite 的 `TARGET_INFO_SESSION_START_TIME.systemClockNs` 加上核起止时间，按词序、层号、归约位置配出 2,592 组记录。[对齐脚本](../../audit_links.py)还核验每组专家归约前恰好出现一次合并核。

表中每个位置有 31 × 40 = 1,240 次解码归约，时间为中位数，单位微秒。到达差等于最晚开始减最早开始，末到至末出等于最晚结束减最晚开始，仍包含同步、计算与通信。跨流重叠只统计共享卡上两次归约之间至少两条流同时有核在执行的时间并集。表中的中位数逐项计算，不宜相加换算成整批收益。

|采样配置|专家到达差|专家末到至末出|共享卡跨流重叠|共享卡末到次数|注意力到达差|注意力末到至末出|
|---|---:|---:|---:|---:|---:|---:|
|[串行 + NCCL](evidence/serial/spans.csv)|31.19|17.68|0|1236|2.48|17.98|
|[双流 + NCCL](evidence/parallel/spans.csv)|12.57|17.81|19.65|672|2.38|18.02|
|[双流 + 多播](evidence/quick/spans.csv)|11.08|4.13|20.13|662|2.06|4.68|

**第一步**，共享专家由 `layer % 4` 所在卡执行。串行时这张卡几乎总是最后到达。让[共享分支](../../../02_whitebox_engine/b300_ep.py)在侧流等到当前层输入就绪后立即开始，同时主流做 Warp Top8、分桶和 CUTLASS 分组乘法。合并前主流等侧流，输出记录主流使用关系。注意力后的到达差几乎不变，专家后的差明显收窄。仍有一部分路由负载和调度差异。

**第二步**，密集重复的小归约值得单独优化。[模型入口](../../../02_whitebox_engine/b300_mesh.py)只替换单步解码时的注意力输出和专家输出。每卡 31 × 40 × 2 = 2,480 次。预填充的 80 次和 32 次词嵌入保留原路径，训练的可导通信也不动。三个采集分别有 [1141](evidence/serial/trace.json)、[1131](evidence/parallel/trace.json)、[1125](evidence/quick/trace.json) 个有效回答词。它们是独立采样，不能视作逐词相同的输入。采集开头的词嵌入受进程启动先后影响，原始记录保留，统计排除。解码分组均有非负的四卡共同时间，跨设备时间仍受时钟校准误差影响。

[最终时间线](evidence/quick/trace.json)中，四卡每卡恰好发射 2,480 个 `parallel_sum`。专家矩阵乘仍有 2,480 个 1SM 核、80 个 2SM 核，训练代表卡有 240 个 2SM 核。这轮没有把 CUTLASS 工作量的减少算作通信收益。多卡相互等待的核单独在一张卡做重放会破坏进度条件，因此本轮使用完整组的 Nsight Systems、CUDA Event、编译资源和静态 SASS，未使用单卡 NCU 重放。

## 2. 先定数值约束，再比较原生实现

本机驱动 590.44.01、CUDA 13.0.88、PyTorch 2.13.0+cu130、NCCL 2.29.7、FlashInfer 0.6.18，目标 `sm_103a`。解码时间线中原生核为 `ncclDevKernel_AllReduce_Sum_bf16_RING_LL`。四项 BF16 求和改变括号或中间精度就可能改变结果。交换机直接做加法在[上轮多播测试](../2026-12-12-mesh/README.md)中已经暴露过这一问题。

[第一轮探针](evidence/probe.txt)对 19 份输入枚举 12 种顺序累加和 3 种两两相加。对于行号 r，本机 64 × 2048 的结果均可由组内编号 `r+1, r+2, r+3, r` 分别模 4 后顺次相加解释，每次加法舍入到 BF16。首对交换视为同一种次序。部分标量有多解，不能从这些样本推断 NCCL 对其他尺寸和机器的约定。

[可复跑探针](../../profile_order.py)按位筛选每一行，再用真正的[启动自检](../../../02_whitebox_engine/b300_peer.py)交叉确认。默认算法下，[64 行](evidence/chain/order.json)每行都只有一种顺序能解释全部 2,048 列，候选编号 7、10、4、0 各占 16 行。有 1,924 个单独标量仍有多解。第一次全局指定 `NCCL_ALGO=Tree` 同时限制了 AllGather，导致采集失败。改成仅给 AllReduce 指定 `NCCL_ALGO=allreduce:tree` 后，[行顺序](evidence/tree/order.json)改变为 11、5、1、6 四种，启动自检拒绝启用。这个负例没有使用训练数据。自检独立播种，比较两次立即执行和八次图重放，差异在组内合计，失败时整个采样组退出。

[通信微测](../../profile_peer.py)在同一组 GPU 0–3 比较 32 个路径，所有输入相同且在对称显存中，每张图 16 个独立输入，输入恢复和组间屏障在图外。预热 4 轮后随机轮转 24 轮，取四卡较慢的事件时间，除以 16 后取中位数。差异列是单卡 2,097,152 个标量中的位差数，四卡统计相同。FP32 参考在高精度求和后舍入为 BF16。[全部原始读数](evidence/micro/timing.json)含原位和异位结果、单阶段和双阶段、PDL 开关及累加精度。

|实现|每次微秒|与 NCCL 位差|与 FP32 参考位差|
|---|---:|---:|---:|
|NCCL 默认|20.248|0|691091|
|PyTorch 对称显存最快的多播原位|14.129|891665|463311|
|TRT-LLM 单阶段 PDL，BF16 累加|5.584|672857|689839|
|TRT-LLM 单阶段 PDL，FP32 累加|**5.535**|691091|0|
|CTA 信号，多播 1 行|19.080|0|691091|
|逐字检查，多播 1 行|7.492|0|691091|
|三路并发读，单播 128 CTA|**6.930**|0|691091|
|三路并发读，单播 64 CTA|6.949|0|691091|
|三路并发读，多播 64 CTA|7.038|0|691091|

**原生最快的是 TRT-LLM 的单阶段 FP32 路径。** 它在这里与 FP32 参考相同，精度目标很有意义。以本项目 NCCL 为逐位对照时，自研最快路径相对 NCCL 为 2.92 倍，仍比该 TRT-LLM 路径多花 25.2% 时间。若允许改变舍入，需另立整模和训练基线。单播 128 CTA 与 64 CTA 的微测只差 0.019 微秒。模型集成固定 64 CTA，比较单播和多播，未做全模型 CTA 穷举。

## 3. 四次改核保留了什么

[CUDA C++ 与内联 PTX](../../../01_kernels_cute_ptx/peer_sum.cu) · [进程组和显存映射](../../../02_whitebox_engine/b300_peer.py) · [逐次编译与静态指令直方图](evidence/tuning.json)

1. **首版慢于 NCCL。** 每个 CTA 先写 1、2、4 或 8 行，再在系统域用 release / acquire 交接页信号。首轮单卡粗筛多播 1 行为 31.38 微秒。动态下标访问传值的四指针表，编译器分配 32 字节栈，反汇编可见 `STL.64` 与 `LDL.64`，却没有寄存器溢写。只看 spill 数会漏掉这次局部访存。
2. **栈消失，屏障还在。** 指针表改为 `const __grid_constant__`，合并重复别名栅栏，保留发布前的 `fence.proxy.alias`。粗筛降到 18.66 微秒。两处一起改过，无法单独给每处归因。正式 24 轮的同类实现为 19.08 微秒，优势有限。
3. **用链路载荷换同步。** 每个对齐的 64 位字低半存两个 BF16，高半存本轮代号。接收端只使用同一次读取得到的值，不以一个地址的信号担保另一个地址。按来源分槽，页号按代号奇偶轮换。应用层载荷从 256 KiB 扩到 512 KiB，实际链路字节数未测。多播逐字检查粗筛为 7.36 微秒。把每线程的字数从 1 增至 4 反而变慢。
4. **把串行等待拆开。** 64 × 1024 和 128 × 512 两种协作网格。每线程先读三个来源，再核对三个代号，按行轮换本地相加。多播 64 CTA 的静态 SASS 有 1 条 `STG.E.64.STRONG.SYS` 和 3 条 `LDG.E.64.STRONG.SYS`，每线程 24 个寄存器，三个 BF16 运算为两条 `HFMA2.BF16_V2` 和一条 `HADD2.BF16_V2`。这些是静态计数，重试循环可能执行多次。多播由 PTX 的 `multimem.st.relaxed.sys.global.u64` 和多播地址选择，不能单凭 SASS 的 `STG` 拼写区分。四轮粗筛只用于提出下一次实验，排名采用上面的四卡数据。

每个对象持有独立对称区，绑定单一发射流和固定 CTA 划分。所有参与者按相同顺序调用，某卡读完这一代才会发下一代，其他卡要覆盖同一页需先收齐下一代。内核设时钟上限，进程失联须终止本轮。压力测试对每个自研变体做 33 次重放，每次 15 个变化的输入，轮换一张卡延迟 90,000 周期，首轮含大数相消。每条路径比较 259,522,560 个标量，18 条路径均无差异。

**适用边界。** 这是在本机 NVLink 和 NVSwitch 拓扑下的实验结果。对齐的 64 位读写和代号检查不能独自证明多播地址与本地别名之间有跨代理的原子性与可见性保证。快速版本没有独立的跨别名发布屏障。参见 [PTX 的代理与别名规则](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#proxies)、[强操作之间的关系](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#morally-strong-operations) 和 [multimem 的地址约束](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem-ld-reduce-multimem-st-multimem-red)。自检和延迟压力测试仅能发现已触发的问题。常规运行保留 NCCL。共享专家侧流可单独启用。

## 4. 把组图造成的偏差单独留下

[六组消融](../../profile_links.py)对 64 条宽 141 的提示做预填充，再输入三个来自固定参考的词。每卡比较 252 个张量，合计 403,603,456 个标量，包含四个位置的全层状态、末词分片分数和最终缓存。两套模型各六组、四张卡逐位差异均为零，见 [3.5](evidence/final35/precision.json) 和 [3.6](evidence/final36/precision.json)。参考词来自官方模型，位比较的对照是项目自身已融合的串行 NCCL 路径。此前[与官方整模的分布差异](../2026-12-12-mesh/README.md)仍是独立问题。

**测量反例。** [第三版 3.5](evidence/time35/timing.json) 和 [3.6](evidence/time36/timing.json) 同进程六图给出 367.04 和 385.13 毫秒的串行基线。[复跑原脚本](evidence/repro/timing.json)的 3.5 却只有 343.91 毫秒。[先捕获再校验](evidence/order35/timing.json)仍为 366.75 毫秒。[逐步加图](evidence/order.json)时，旧串行图在准备第二个通信实例前后从约 344 变为 367 毫秒，只重复分配映射和做小图自检却没有复现。最终把映射全部提前分配，仍在添加第二套大图后看到偏移。根因未定位，不能把它归因于通信算法、显存容量或某个特定驱动行为。

|同进程，16 轮整批中位毫秒，**只作诊断**|串行 NCCL|双流 NCCL|串行单播|双流单播|串行多播|双流多播|
|---|---:|---:|---:|---:|---:|---:|
|[3.5](evidence/final35/timing.json)|366.75|341.00|331.71|302.67|328.51|300.13|
|[3.6](evidence/final36/timing.json)|385.03|360.50|349.71|322.12|346.33|319.53|

**正式对照每次重启四个进程，只建一种配置。** 预热后 16 轮，各卡 CUDA 事件取最大值。每批 1 次预填充和 31 次解码，沿同样的前缀执行。每轮都比较 2,048 个 Top1 和相应的对数概率，跨进程还检查两份 SHA-256。3.5 先跑基线，3.6 先跑候选。这是固定批的重放，未估计跨天方差。

|独立进程|预填充毫秒|解码毫秒|整批中位毫秒|整批最小至最大|
|---|---:|---:|---:|---:|
|[3.5 串行 NCCL](evidence/35-serial/timing.json)|40.30|303.81|344.10|344.04–344.22|
|[3.5 双流 NCCL](evidence/35-parallel/timing.json)|39.42|281.71|321.13|321.04–321.33|
|[3.5 双流单播](evidence/35-both/timing.json)|39.46|256.84|296.32|295.94–296.61|
|[3.5 双流多播](evidence/35-both_mc/timing.json)|39.44|253.98|293.40|292.90–293.63|
|[3.6 串行 NCCL](evidence/36-serial/timing.json)|40.24|322.11|362.35|362.27–362.48|
|[3.6 双流多播](evidence/36-both_mc/timing.json)|39.43|273.29|312.71|312.57–313.13|

3.5 的双流单独缩短 6.7%，在双流基础上多播再缩短 8.6%，相对串行共缩短 **14.7%**。单播在微测中略快，整模双流时多播更快 2.92 毫秒。3.6 整批缩短 **13.7%**，本轮只测推理。

## 5. 八卡 4+4 训练和推理

在 Qwen3.5-35B-A3B-Base 上分三次启动八卡，均为 BF16、TP4、EP4、直接 IPC、共享提示、Warp Top8、`--fusion all --train-norm`。Countdown 每批 8 题，每题生成 8 条回答，每条上限 32 词元。种子 2026，学习率 2e-7。三组均完成 32 次实际更新，前四批分别建立宽 144、145、141、140 的图。按问题摘要、宽度和策略版本对齐第 5–32 批，每组 28 批，时间为中位毫秒。

|配置|解码|采样|训练|刷新|传输核验|整步|独立评估|排除等价题|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|[串行 NCCL](evidence/base/steps.csv)|346.69|363.38|338.34|31.86|42.74|783.13|[263/1024](evidence/base/eval.csv)|214/917|
|[双流 NCCL](evidence/side/steps.csv)|323.89|339.74|339.38|31.85|42.76|759.51|[264/1024](evidence/side/eval.csv)|214/917|
|[双流多播](evidence/fast/steps.csv)|284.62|300.48|337.56|31.83|42.65|717.43|[265/1024](evidence/fast/eval.csv)|215/917|

与串行相比，双流多播使采样时间缩短 **17.3%**，整步缩短 **8.4%**。每个配对批次的整步都更短，节省 54.56–71.79 毫秒，配对差的中位数 65.41 毫秒。解码包含在采样内，整步也包含判分、刷新、传输核验和重打包。真实训练的共享提示与第 4 节的 64 条独立提示不同。当前训练阶段本身已经比采样长，下一轮值得拆训练侧分组乘法和跨卡梯度同步。

[逐条对照摘要](evidence/paired.json)显示，初始贪心评估的 1,024 条回答在三组完全一致。真实训练中，侧流组和多播组与基线的前 69 条回答相同，2,048 条中分别有 1,697 和 1,715 条相同。独立更新后轨迹已分开，不能把后测差一两题归因于通信实现。

**启动与能耗分开看。** 三次首批的训练阶段分别为 15.56、6.65、5.61 秒。NVML 每 50 毫秒读一次八卡累计能耗。含前测、图准备、启动和后测的整窗分别是 168.55、143.89、136.73 千焦。这三者包含启动差异。只计第 5 批开始到第 32 批结束，按不早于端点的首个样本截取，单边有约一帧采样误差。

|稳态窗口|每卡平均覆盖秒数|八卡均功率之和，瓦|八卡能量，千焦|每次更新，焦|
|---|---:|---:|---:|---:|
|[串行 NCCL](evidence/base/devices.csv)|22.00|3171|69.77|2492|
|[双流 NCCL](evidence/side/devices.csv)|21.35|3219|68.72|2454|
|[双流多播](evidence/fast/devices.csv)|20.20|3306|66.79|2385|

双流多播的平均功率升高，运行时间缩短，这个窗口内的能耗降低约 **4.3%**。三个整窗中单卡最高采样显存均为 185.43 GiB。采样峰值是下界，能耗只覆盖 GPU。

## 6. 反复更新后的表现

双流多播单独跑到第 300 次实际更新，每 100 次在 1,024 道固定题上独立贪心评估。另列排除训练等价题的 917 道。所有回答仍限长 32 词元，不用评估奖励参与训练。

|更新次数|本轮全部|本轮排除等价题|上轮全部|上轮排除等价题|
|---:|---:|---:|---:|---:|
|0|217|174|217|174|
|100|359|292|355|289|
|200|382|314|373|305|
|300|391|325|380|317|

本轮共 [350 个训练批](evidence/long/steps.csv)，50 个同分批未更新。每次更新后核对 IPC，结束时复核 TP4 和 KV2 副本。去掉准备和跳步后 292 批的整步中位数为 712.05 毫秒，采样为 297.42 毫秒。[整窗能耗](evidence/long/devices.csv)为 883.55 千焦。

[本轮重判](evidence/long/eval.csv)与[上一轮](../2026-12-12-fusion/evidence/long/eval.csv)是同一种子启动的独立训练。采样轨迹、跳步和实际消耗的题数都可能不同。分数只作运行健康检查，无法证明通信优化会提高正确率。这一轮仍是 BF16 的 35B 短答展示，完整 NVFP4 训推、长回答、多种子和 GSM8K 需单独验收。

## 复跑

在仓库根目录启动，沿用已准备的本机模型、FlashInfer 通信模块、PyTorch 对称内存、CUDA 工具和 Nsight Systems。四卡和八卡测量顺序执行，避免相互干扰。先运行 `python3 -B 03_countdown_ablation/verify_links_evidence.py` 即可离线核验已发布记录，打开 [timeline.html](timeline.html) 可在浏览器切换层和解码步。运行新实验的命令如下。

```bash
set -euo pipefail
s=03_countdown_ablation
model=Qwen/Qwen3.5-35B-A3B-Base
"$s/run_local.sh" true
lib=$(mktemp -d "$PWD/.lab/tmp/links-lib-XXXXXXXX")
run=("$s/run_local.sh" env "HOME=$PWD/.lab/cache" "XDG_CONFIG_HOME=$PWD/.lab/cache/config" "XDG_DATA_HOME=$PWD/.lab/cache/share" "B300_KERNEL_DIR=$lib")
for k in ep_route multimem fusion fusion_grad peer_sum; do
  "${run[@]}" nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -Xptxas=-v --shared -Xcompiler=-fPIC "01_kernels_cute_ptx/$k.cu" -o "$lib/$k.so" 2>"$lib/$k.txt"
  "${run[@]}" cuobjdump --dump-sass "$lib/$k.so" > "$lib/$k.sass"
done
one=("${run[@]}" CUDA_VISIBLE_DEVICES=0)
four=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4)
eight=("${run[@]}" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7)
"${four[@]}" "$s/profile_order.py"
NCCL_ALGO=allreduce:tree "${four[@]}" "$s/profile_order.py"
"${four[@]}" "$s/profile_peer.py"
for repo in "$model" Qwen/Qwen3.6-35B-A3B; do
  "${one[@]}" python3 "$s/mesh_reference.py" --model "$repo" | tee "$lib/ref.txt"
  ref=$(head -1 "$lib/ref.txt")
  "${four[@]}" "$s/profile_links.py" --reference "$ref"
  modes=(both_mc serial)
  if [[ "$repo" == "$model" ]]; then modes=(serial both_mc parallel both); fi
  for path in "${modes[@]}"; do
    "${four[@]}" "$s/profile_links.py" --reference "$ref" --only "$path"
  done
done
opts=(--direct-ipc --fusion all --train-norm)
watch=("${eight[@]}" python3 "$s/watch_mesh.py" --model "$model" --prefill shared --seed 2026 --lr 2e-7 --evaluate 1024 "${opts[@]}")
for mode in base side fast; do
  flags=()
  if [[ "$mode" != base ]]; then flags+=(--parallel-shared); fi
  if [[ "$mode" == fast ]]; then flags+=(--decode-reduce multicast); fi
  "${eight[@]}" python3 "$s/trace_grpo.py" --backend mesh --trace-group "${opts[@]}" "${flags[@]}" | tee "$lib/$mode.log"
  "${run[@]}" python3 "$s/audit_links.py" "$(head -1 "$lib/$mode.log")"
  "${watch[@]}" --steps 32 "${flags[@]}" | tee "$lib/$mode-run.log"
  nvml=$(head -1 "$lib/$mode-run.log")
  loop=$(grep -m1 '^/.*/35b-loop-' "$lib/$mode-run.log")
  "${run[@]}" python3 "$s/audit_grpo.py" "$loop/batches.jsonl"
  "${run[@]}" python3 "$s/audit_mesh.py" --run "$loop" --nvml "$nvml/devices.csv" --steady
done
"${watch[@]}" --steps 1024 --updates 300 --eval-every 100 --parallel-shared --decode-reduce multicast
```

## 归档

- [公开摘要清单](evidence/SHA256SUMS)覆盖四卡时间线、单次读数、位差、编译资源、按批指标和八卡能耗。页面内嵌的 7,440 个位置由核验脚本逐项对照 CSV。
- [原件清单](evidence/archive-files.sha256)及[压缩包摘要](evidence/archive.sha256)对应仓库内 `.lab/exports/2026-12-12-links/links.tar.gz`，权限 0600。内含 15 份原始 Nsight Systems 报告、各次核源码及库、编译与反汇编日志、训练时源码快照、逐条回答与 NVML 采样。SQLite 可从原报告重新导出，权重和参考张量均未重复打包。参考输入复用[前轮归档](../2026-12-12-mesh/README.md)。在仓库根目录执行 `sha256sum -c 03_countdown_ablation/profiling/2026-12-12-links/evidence/archive.sha256` 可验原件。
- 各实验在本轮提交前运行，摘要中的提交号指向上一版，`dirty` 为真。归档保留了运行时源码摘要与副本。早期诊断脚本一度取名 `resource.py`，遮蔽 Python 同名模块导致循环导入。改名复跑后才采数，失败日志保留。
