# B300双CTA训练投影的TMA与刻度流水线

2026-12-12，单张B300 SXM6 AC。**保留原有默认调度。** 预打包的Y、dX、dW分别缩短3.45%、4.13%、1.16%，加入双向打包后整个投影的中位数反而增加0.74%和1.00%。原生组合两轮都最快。没有把预打包胜者接到八卡主线。

## 固定输入与判据

沿用[首层下投影实验](../2026-12-12-fp4-train/README.md)的4B单卡采集、TP4第0分片和998个有效目标。X为11008×2304，W为2560×2304，dY为11008×2560。投影分别为X Wᵀ、dY W、dYᵀ X。固定已有批次的SHA256，v7双向NVFP4打包，权重16×16共享刻度，激活和梯度按1D16分组，梯度PTX随机舍入。每两个E2M1装入一字节，非负E4M3块刻度加FP32张量增益，BF16输出。

[热乘法入口](../../profile_pipeline.py)从上轮1946个去重候选中各方向实测最快的配置恢复原生13.11.0，逐项匹配10个算法字段，工作区上限256MiB。数据使用上轮原始随机字表路径。对每个方向的所有实现固定同一组地址与增益。白盒覆盖14种调度，先筛选再锁定胜者独立复测。每图64次发射，预热12轮，然后轮换各图顺序，每轮用同流事件计时，共40轮。附[初筛](evidence/sweep)、[独立复测](evidence/confirm)的所有候选、事件、时钟和功率采样。

|方向|默认中位数/μs|选中调度|复测中位数/μs|默认与选中P90/μs|原生复测/μs|
|---|---:|---|---:|---:|---:|
|[Y](evidence/confirm/y.json)|38.077|warp_sf3|36.764|38.111 / 36.819|21.624|
|[dX](evidence/confirm/dx.json)|38.743|sf3_lead2|37.143|38.798 / 37.190|23.267|
|[dW](evidence/confirm/dw.json)|29.072|warp|28.735|29.161 / 28.771|22.640|

核对了默认调用与上轮三个原始cubin的SHA256，均相同。每个白盒变体在计时前后都与默认BF16输出逐位相等。热乘法的三组原生胜者也与默认结果逐位相等。对同一组FP4字节先独立解码再做FP32乘法，全部正式方案最大相对L2为0.1691%。该误差只衡量乘法与输出舍入，原始输入量化损失见上轮记录。

## 哪些等待发生了变化

[CuTe实现](../../../01_kernels_cute_ptx/blackwell_gemm.py)按256个K元素加载一份A/B，按768个K元素加载一份刻度。默认每CTA有5个32KiB数据槽和2个18KiB刻度槽，Warp5处理两种TMA。保留原始步长、K96跨256边界的下一阶段地址、双CTA提交与短尾补零。新增编译期开关只改环形队列深度、向TMEM复制刻度的时机和生产Warp分工。

- `sf3`把刻度槽增至3份。每CTA动态共享内存从201728增至220160字节。Y单独改这项已从38.077降到36.943μs，dX从38.743降到37.231μs，dW却从29.072增至29.681μs。dW单线程寄存器从168增到255，Tensor管线活跃度从18.95%降至18.11%。不能把同一配额套到三个方向。
- `lead2`在首次等A/B之前把两组刻度送入TMEM，每组覆盖64个K元素，最后一组用完即可提交刻度槽归还。[SASS](evidence/instructions.txt)显示dX首个768周期中，每条UTCOMMA前对应的UTCCP由6、3、6、3、6、3、6、3改成12、3、6、3、6、3、3、0，总量仍为36。单独使用时dX为38.503μs，与三份刻度槽合用为37.143μs。把12组全部提前则初筛退至40.056μs。
- `warp`由Warp5只搬A/B，Warp6独立搬刻度。每CTA线程数由192增至224，TMEM分配屏障仍只包含5个消费Warp。Y配三份刻度槽时较默认快3.45%，dW单独拆分时快1.16%。单独提前两组的dW为28.742μs，与拆分生产Warp只差0.007μs，不能据此判定稳定优劣。
- **失败对照**。A/B减少到3槽时Y退到42.501μs。双CTA的6份数据与2份刻度合计228KiB，尚未包含屏障和对齐。为装下6份数据，把刻度槽减至1份，拆分生产Warp并提前两组。dX退到46.526μs，dW退到37.525μs。单刻度槽要等上一轮复制结束才能再次写入。这个组合同时改变多个因素，无法仅凭时间将损失归到某一条指令。另测的行分组宽度1也未成为三组正式胜者。

[NCU原始指标摘录](evidence/ncu/counters.csv)来自单独进程，每组恢复相同原生配置、匹配复测cubin，每个范围恰好1个核，合计23个核，每核13次重放。缓存和时钟均不强制控制。表中百分数取自Tensor管线活跃度、每活跃Warp的屏障停顿及长记分牌停顿。NCU重放耗时不参与排名。

|方向|Tensor活跃度，默认→选中→原生|屏障停顿，默认→选中→原生|长记分牌停顿，默认→选中|
|---|---|---|---|
|Y|22.36→23.16→57.52|16.62→19.30→5.35|61.32→59.03|
|dX|22.69→23.82→54.28|15.95→17.15→4.44|60.62→59.36|
|dW|18.95→19.26→35.50|12.90→10.74→0.47|68.32→69.46|

每个方向内，白盒的FP4操作量、TMA指令数和UTCCP写入计数都不变。Y和dX的屏障停顿占比反而上升，拆分生产Warp还会改变活跃Warp分母。dW的六槽慢例屏障占比降到10.17%，长记分牌停顿却升到76.87%。本次能确认的是部分调度下Tensor活跃度上升、热乘法中位数缩短，不能从单一停顿占比推断总等待时间已下降。

## 加回转置与随机数的反例

[完整投影入口](../../verify_pipeline.py)以BF16输入开始，同图包含三份张量增益、六个方向的打包、共享内存转置、缩放表交错、Philox供熵和三次乘法。所有输出均为BF16。用同一随机种子核对新旧白盒三个输出逐元素一致，随机梯度必须随图重放变化。原生组合用本机13.1.1和PyTorch原生FP4接口。每图一次完整投影，交错预热20轮后记录80轮。数值为中位数 / P90，单位μs。

|轮次|原生BF16|原白盒|按方向选择新调度|双向打包＋原生FP4|
|---|---:|---:|---:|---:|
|[第一轮](evidence/projection-1.json)|228.288 / 229.888|242.704 / 248.000|244.496 / 246.912|205.648 / 207.456|
|[第二轮](evidence/projection-2.json)|228.816 / 230.880|242.368 / 248.896|244.800 / 246.976|206.096 / 207.392|

新调度P90略降，中位数两轮均未获益。连续64次读相同输入与刚打包完便消费所处的缓存环境不同，且完整投影沿用寄存器Philox随机流。当前证据不支持将反转归因于某一个缓存层级。两轮另用常量E2M1和刻度1验证分组专家的原调用接口，K为512时单CTA、双CTA均输出整张512。未运行完整训练步、跨卡归约或优化器。

## 复现和本地原件

从上轮私有包恢复`batch.safetensors`到`.lab/runs/fp4-train/capture2/`，核对输入摘要。沿用[上轮两个库的环境](../2026-12-12-fp4-train/README.md)，以下在仓库根目录同一Bash会话执行。采集需独占NCU时段。

```bash
run=(03_countdown_ablation/run_local.sh env HOME="$PWD/.lab/cache"
     XDG_CONFIG_HOME="$PWD/.lab/cache/config" XDG_DATA_HOME="$PWD/.lab/cache/share"
     CUDA_VISIBLE_DEVICES=7)
dual=("${run[@]}" LD_PRELOAD="$PWD/.lab/tools/cublas-13.11.0.59/libcublasLt.so.13")
bench=(python3 -u 03_countdown_ablation/profile_pipeline.py)
a=$("${dual[@]}" "${bench[@]}" --mode sweep)
b=$("${dual[@]}" "${bench[@]}" --mode confirm --source "$(head -n 1 <<<"$a")")
confirmed=$(head -n 1 <<<"$b")
"${run[@]}" python3 -u 03_countdown_ablation/verify_pipeline.py --source "$confirmed"
out=$(mktemp -d "$PWD/.lab/runs/fp4-pipeline/counter-XXXXXXXX")
metrics=$("${run[@]}" python3 -c 'from profile_gemm import METRICS; print(",".join(METRICS))')
"${dual[@]}" /opt/ncu/ncu --cache-control none --clock-control none --nvtx \
  --profile-from-start off --target-processes application-only --devices 0 \
  --metrics "$metrics" --export "$out/kernels" "${bench[@]}" --mode ncu --source "$confirmed"
```

[运行索引](evidence/runs.json)列出原始目录、源码摘要、计数器和选中调度。私有包`.lab/exports/2026-12-12-pipeline/pipeline.tar.gz`包含筛选与复测机器码、PTX、完整SASS、NCU报告、逐轮事件、投影验证和源码。按形状与调度名整理内核文件，省略动态库和上轮已归档的输入。见[包摘要](evidence/archive.sha256)和[逐文件摘要](evidence/archive-files.sha256)。
