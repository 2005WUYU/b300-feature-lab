# 八卡B300全特性白盒推理+训练+垂类Micro-RL主仓库

## 一、项目目标

用约4,000至4,600行零工程外壳的纯白盒代码——4处约280行内联PTX配合`cutlass`4.6.2的CuTeDSL，完整跑通B卡与B300全部10项硬件新特性的推理引擎、全链路NVFP4训练框架与同机4+4常驻GRPO强化学习系统；在最新最强同构基座组合`Qwen/Qwen3.5-4B-Base`与`Qwen/Qwen3.5-35B-A3B-Base`及同架构`Qwen/Qwen3.6-35B-A3B`上完成`v0 -> v13`共14档严格单变量消融，使全链路NVFP4强化学习在社区公认基准`TinyZero Countdown`与`GSM8K`上的收敛准确率追平纯BF16基线，同时产出4张H200必物理OOM的346.61亿参数256专家MoE零卸载零重算闭环数据与容器内置`THUDM/slime`0.4.0双配置离线Trace资产包。

## 二、仓库目录职责

- **信息出处**：本仓库`00_chat_and_architecture`核心架构总纲与逐行人工Review代码可读性硬性规范。
- **底层作用机制**：
  - **背景**：本仓库`main`分支专用于承载全特性白盒推理引擎、全链路NVFP4训练框架及垂类Micro-RL闭环，不包含任何底层硬件微探针探测任务；且本仓库全部代码最终均由人类开发者从头到尾逐行人工Review。
  - **前因**：若远端AI在未阅读架构契约与可读性规范的情况下直接生成代码，极易引入多层面向对象黑盒封装、未标注真实数字维度的张量变换、多动作捆绑的消融分支或静默数值错误。
  - **过程**：**远端AI在编写或修改本仓库任何一行代码前，必须按顺序完整通读以下两份顶层规范文件**，并严格按5个子目录组织代码产出：
    1. `00_chat_and_architecture`：存放全项目唯二顶层指导规范——架构与14档单变量消融总方案[01_b300_features_and_micro_rl_master_plan.md](00_chat_and_architecture/01_b300_features_and_micro_rl_master_plan.md)，以及专为人类逐行Review制定的代码可读性、注释与结构化硬性规范[02_code_readability_and_review_spec.md](00_chat_and_architecture/02_code_readability_and_review_spec.md)。
    2. `01_kernels_cute_ptx`：存放基于`cutlass`4.6.2的CuTeDSL算子与4处精炼内联PTX核函数。
    3. `02_whitebox_engine`：存放极简零工程外壳的白盒推理引擎`b300_infer.py`、全链路NVFP4白盒训练框架`b300_train.py`与4+4同驻GRPO强化学习主循环`b300_micro_rl.py`，原生驱动`Qwen3.5-4B-Base`、`Qwen3.5-35B-A3B-Base`与同架构`Qwen3.6-35B-A3B`。
    4. `03_countdown_ablation`：存放`TinyZero Countdown`与`GSM8K`规则判分器、`v0`至`v13`共14档单变量消融驱动脚本与五维验收对账表生成工具。
    5. `04_slime_traces`：存放容器`slimerl/slime:latest-cu130`内置工业级框架`slime`0.4.0在八卡B300运行`Qwen3.5-35B-A3B-Base`与`Qwen3.6-35B-A3B`时的机器码审计脚本与双配置离线Trace打包脚本。
  - **后果**：此目录结构与必读门禁专用于保障跨环境协作一致性与人类逐行Review效率，无GPU运行性能收益。
- **实测数据对账**：`main`分支旧杂碎草稿已全部清理完毕，硬件探测类任务数量严格为0。

## 三、预处理与本机准备

`prep-01`至`prep-10`合称预处理。后续按硬件问题组织Review，将同一问题的实现、调试、正确性和测量结果放在一起。实验档位`v0`至`v13`只表示消融配置。上文列出的性能、收敛和硬件命中均为验收目标，须由独立实测结果确认。

### prep-01　只读盘点与可续传下载

在仓库根目录运行。使用容器自带的Python、requests、safetensors。只读盘点缺文件时返回1，下载需加`--fetch`。依次检查`/infra/hjb`、`/infra`及各自的`models`或`datasets`子目录，匹配仓库名或短名称。只对本地`.lab/`加锁写入，拒绝系统盘、软链接跳转和剩余不足64GiB的写入。后续脚本通过`run_local.sh`将常用缓存和临时文件定位到同一数据盘。

```bash
python3 -B 03_countdown_ablation/check_readability_gate.py
python3 -B 03_countdown_ablation/prepare_assets.py Qwen/Qwen3.5-4B-Base
run=03_countdown_ablation/run_local.sh
for repo in Jiayi-Pan/Countdown-Tasks-3to4 openai/gsm8k Qwen/Qwen3.5-4B-Base Qwen/Qwen3.5-35B-A3B-Base Qwen/Qwen3.6-35B-A3B
do
  "$run" python3 03_countdown_ablation/prepare_assets.py "$repo" --fetch || break
done
```

仅准备配置与分词器时对模型加`--metadata-only`。可加`--source modelscope`从Qwen的ModelScope仓库拉取大文件。两个下载源统一核验固定HuggingFace提交的LFS SHA-256或Git对象摘要。中断后重跑同一命令，已通过校验的文件不会重写。共享副本只核对配置、索引和分片头，不在共享目录执行修复。

审查脚本扫描Git跟踪与未忽略的新源码。自动检查Python函数签名、注释、变形标注、同文件直接调用深度、部分消融分支以及CUDA汇编注释。Markdown只检查行末空白，规范内的反例保留原文。跨文件调用、张量维度真值与硬件时序仍需逐行核实。

### prep-02　核对消融计划

```bash
run=03_countdown_ablation/run_local.sh
"$run" python3 03_countdown_ablation/ablation.py --model Qwen/Qwen3.5-4B-Base
"$run" python3 03_countdown_ablation/ablation.py --model Qwen/Qwen3.5-35B-A3B-Base --stage v4 --tokens 256
```

`ablation.py`导入时检查基线和全部13次单字段变化。4B跳过v2并始终关闭CLC，3.5稀疏基座保留14档，3.6后训练模型当前只列推理对照。JSON中的`planned`记录目标配置。K=64与K=96分别对应采样精度开关和采样内核切换，v5才改变训练精度。64行Decode固定单CTA，Prefill和训练按实际矩阵行数选择。运行计划不代表相应内核已实现或已实测。

### prep-03　八卡4+4连通性

```bash
03_countdown_ablation/run_local.sh torchrun --standalone --nproc-per-node 8 02_whitebox_engine/b300_micro_rl.py
```

仅在8张空闲B300上运行。先按0..3与4..7分组。每对训推卡通过NCCL批量交换一次64字节CUDA句柄，复用同一映射校验两轮4096字节数据，再校验两个TP4组各自的求和、相邻卡读取和多播指针。JSON记录实际软件版本、各卡强制功耗上限和工作区状态。检查失败时退出，禁止把取得多播地址当作NVSwitch归约命中或把小缓冲区连通当作21GB权重带宽实测。

### prep-04　NVSwitch四卡原地求和

```bash
03_countdown_ablation/run_local.sh nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler=-fPIC 01_kernels_cute_ptx/multimem.cu -o .lab/cache/multimem.so
03_countdown_ablation/run_local.sh torchrun --standalone --nproc-per-node 8 01_kernels_cute_ptx/multimem.py
```

编译时显式限定原生目标，避免额外生成不支持这条FP8指令的通用代码。按[NVIDIA多播指令定义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-multimem-ld-reduce-multimem-st-multimem-red)区分两种合法的中间累加格式。BF16走`acc::f32`，E4M3走`acc::f16`。生产残差默认BF16。FP8调用方必须提供4卡共同的量化刻度和已核实的全组幅值上界。

脚本分别扫描两个内核的`LDGMC`和128位写回。在两组TP4上以64行、2048列的输入执行三轮，BF16对照NCCL，FP8对照FP32求和并核对四路112相加的边界。刻度不一致和单卡120在发射前拒绝。当前使用对称内存屏障保护原位读写，未测逐层延迟或完整v12收益。

### prep-05　4B真实权重单卡Prefill对账

```bash
03_countdown_ablation/run_local.sh python3 02_whitebox_engine/b300_infer.py
```

可用`--model-dir`指定只读盘点返回的模型目录，用多个`--prompt`逐条核对。代码直接读取文本权重并复用4B词表，按24层DeltaNet和8层门控注意力展开。卷积、分块状态递推和门控归一化使用本机causal-conv1d与FLA，注意力使用PyTorch SDPA。

检查点中24层的`A_log`和`linear_attn.norm.weight`共48个张量保存为FP32。脚本先保留Transformers统一BF16加载的结果，再从独立文件句柄为参考模型恢复原始FP32张量。输出同时列出统一降精度时的差值和原始精度下的实现误差，后者须小于1e-3。每条输入仅在最后位置计算完整词表。当前对账范围为4B单卡、无填充、无缓存的Prefill，尚未验证多卡Decode、35B专家路径或300步收敛。

### prep-06　NVFP4打包与缩放验收

```bash
03_countdown_ablation/run_local.sh nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler=-fPIC 01_kernels_cute_ptx/round_fp4.cu -o .lab/cache/round_fp4.so
03_countdown_ablation/run_local.sh python3 01_kernels_cute_ptx/nvfp4.py
```

前向使用确定性最近舍入，反向梯度按v7的字段选择硬件随机舍入。脚本核对16×16权重双向结果、37行尾部补零和128×4物理字节地址。对9216、2560、2048、1024、512五种K，用`scaled_mm`接收实际打包数据与两级缩放，并与相同量化值显式解码后的FP32乘积比较。此误差不包含量化前后的损失。JSON中`planned`仅列K=64与96的理论指令数和缩放列数。该脚本尚不证明自研CuTeDSL的K=96、next_src或MMA5提前退出。

### prep-07　预编译库审计与本地Trace归档

```bash
03_countdown_ablation/run_local.sh python3 04_slime_traces/audit_elf.py --cubins
```

按包分别统计包含各架构的文件数和ELF条目数。省略`--cubins`只扫共享库。分母排除明确无设备代码的库，异常列入`errors`并以非零状态退出。只有`sm_103a`计入原生专用目标，`sm_103`与`sm_100f`另统计。静态覆盖率不代表运行时分派或指令执行比例。

已有同模型成对采集时可追加`--pack 运行名`。在`.lab/runs/运行名/`下，`default/`与`resident/`各放一组`.nsys-rep`、Kineto的`.json`或`.json.gz`、显存`.pickle`或`.pickle.gz`、`.sass`。`ablation/`可附带JSON账本。工具检查非空和扩展名，生成不覆盖旧文件的`traces.tar.gz`，不校验事件内容，也不上传。

### prep-08　判分与测试集切分

```bash
03_countdown_ablation/run_local.sh python3 03_countdown_ablation/rewards.py
03_countdown_ablation/run_local.sh python3 03_countdown_ablation/rewards.py --task countdown --predictions .lab/runs/countdown.jsonl
```

第一条只盘点数据。第二条要求每个测试索引各有一行，例如`{"index":0,"completion":"<answer>79+17-60</answer>"}`。索引从0开始，回答中只放生成的文本。Countdown要求最后一对答案标签内是使用各个输入恰好一次的四则算式。合法算错得0.1，Pass@1只计得1的回答。GSM8K接受末尾答案标签或单个`####`后的数字。

按[TinyZero数据预处理脚本](https://github.com/Jiayi-Pan/TinyZero/blob/main/examples/data_preprocess/countdown.py)的默认行号保留前327680题训练和随后的1024题测试。另按目标和含重复次数的数字集合匹配训练题，单独报告未重合子集分数。固定数据版本中有107题重合，未重合子集为917题。[GSM8K](https://huggingface.co/datasets/openai/gsm8k)使用main测试集1319题。

### prep-09　四卡词表分块与策略梯度

```bash
03_countdown_ablation/run_local.sh torchrun --standalone --nproc-per-node 4 02_whitebox_engine/b300_train.py
```

测试使用本地4B共享词表，构造2049行输入和两端策略比率，分别验证开启与关闭TIS。每张训练卡负责62080个词，先归约每行最大值，再合并指数和与目标词分数。每块最多2048行，直接得到隐藏状态梯度和本地词表梯度。TIS系数在对数域截断后停止梯度，组内优势使用总体标准差。

只有对照测试读全量词表并使用FP32自动微分。要求对数概率最大绝对误差小于1e-3，两路梯度相对范数误差均小于0.005。该测试不做参数更新，也未合并共享词表的输入嵌入梯度。

### prep-10　一键复核

```bash
03_countdown_ablation/run_local.sh python3 03_countdown_ablation/verify_prep.py
03_countdown_ablation/run_local.sh python3 03_countdown_ablation/verify_prep.py --gpu --elf
```

第一条只核对代码、磁盘保护、配置、数据与判分。第二条在8张可用B300上从源码重新编译，按顺序执行连通性、多播、NVFP4、4B前向、四卡策略梯度、TP4缓存与两种步长的分片投影测试，并审计全部独立cubin。均只读已准备好的模型和数据集。每次在`.lab/runs/`新建含UTC时间与提交号的目录，保存输入路径、代码状态、独立二进制及各步输出。只有选定项目全部通过才写入`passed.json`。查看其中的`gpu`、`elf`、`dirty`确定检查范围及工作区状态。

## 四、B300的K=96在什么形状下更快

先看[白盒CuTeDSL矩阵乘](01_kernels_cute_ptx/blackwell_gemm.py)的`dot`与`blackwell`，再看[同输入对照](03_countdown_ablation/compare_gemm.py)的`verify_edges`与`compare`。实测表见[各形状计时和数值误差](03_countdown_ablation/b300_nvfp4.csv)。

### 单卡实测结论

本机B300 SXM6 AC有148个SM，功率上限1100W。测试覆盖5种投影、7种行数、65组分块配置，共182个独立编译并执行的内核。下表固定8192行和双CTA，时间单位为微秒。末列表示K=64耗时除以K=96短尾耗时。

| 投影 | N | K | K=64 | K=96固定周期 | K=96短尾 | 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.6专家down | 2048 | 512 | 17.893 | 19.675 | 17.445 | 1.026 |
| 3.6线性注意力out分片 | 2048 | 1024 | 21.729 | 21.776 | 20.580 | 1.056 |
| 3.6专家gate_up | 1024 | 2048 | 13.613 | 12.864 | 12.258 | 1.111 |
| 4B稠密gate | 9216 | 2560 | 112.663 | 111.613 | 105.026 | 1.073 |
| 4B稠密down | 2560 | 9216 | 85.572 | 75.034 | 75.034 | 1.140 |

1. 35B专家down在1024行时单CTA的K=64用4.073微秒，2048行时双CTA的K=96以5.292微秒领先同形状的其他方案。专家gate_up的输出只有1024列，2048行时单CTA仍更快，到8192行才观测到双CTA领先。调度要同时考虑M、N和K。消融驱动仍保留固定分块对照，未按计时结果改写对照组。
2. 4B稠密down的双CTA在8192行时达到本轮最高有效吞吐5.152PFLOP/s。增至32768行，同分块的步长加速比降至1.020，交错运行的平均主频从1812MHz降至1489MHz。工作集和主频均有变化，不能仅凭耗时比推断硬件峰值。
3. 全部内核对照量化值显式解码后的FP32乘积，含BF16回写的相对L2误差最大为0.1665%。量化损失另算，同一批矩阵约为12.66%至13.50%。3.6第0层专家0的down权重有些列量化后全零，要求这些参考行逐项相等。另在原地址写入单位输入和单位缩放，验证每个跨界和末尾位置恰好贡献1。

### 从K=512的专家输出投影看跨界

- 每个SM的每个阶段各存128行A和128行B，每行128字节，合计32KiB。双CTA分别取256行B权重的前后两半。两个SM各持有完整B缩放和本地A缩放，双份缩放表共36KiB。因此此实现至多保留5个数据阶段，合计196KiB外加屏障。Warp5预取TMA描述符并开始传输，另5个Warp在TMEM分配屏障会合。
- NVIDIA的[UMMA描述符接口](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_tcgen05.html#cutlass.cute.nvgpu.tcgen05.make_umma_smem_desc)允许指定`next_src`。从0计数，MMA2消费第0阶段的最后64个元素与下一阶段的前32个元素。该指令入队后提交归还屏障，TMA要等硬件读完才能复用第0阶段。每次96个元素消耗6个缩放字节，分两次各新增2组、1组4字节缩放。
- 到MMA5时，只剩第1阶段的最后32个元素。此时把两个`next_src`指回各自尚未归还的当前块首地址。缩放表TMA在真实K边界外填0，多读的64个有限E2M1值乘0。这样省掉额外零页和第3阶段数据传输。第2个完整周期起，先前的TMEM缩放列会被新周期的复制指令按序覆盖。

双CTA处理K=512时，下面是每个完整展开内核的静态SASS条数。每项都实际执行数值对账和CUDA图重放。单独的机器码计数无法证明每条指令的动态执行次数。

| 编译目标与路径 | UTCOMMA | A/B的UTMALDG | 缩放表UTMALDG | UTCCP |
| --- | ---: | ---: | ---: | ---: |
| sm_100f，K=64 | 8 | 4 | 2 | 24 |
| sm_103a，K=96固定周期 | 8 | 6 | 2 | 36 |
| sm_103a，K=96短尾 | 6 | 4 | 2 | 27 |

### 复现

在空闲B300上运行，使用本机CUDA13.0与CUTLASS4.6.2。默认只读本地4B和3.6模型目录，也可用`--dense-dir`和`--moe-dir`分别指定路径。仅需4B第1分片和3.6第1、2分片及两个索引。

```bash
run=03_countdown_ablation/run_local.sh
"$run" nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a --shared -Xcompiler=-fPIC 01_kernels_cute_ptx/round_fp4.cu -o .lab/cache/round_fp4.so
"$run" python3 03_countdown_ablation/compare_gemm.py --rows 256 2048 --k 512
"$run" python3 03_countdown_ablation/compare_gemm.py --rows 64 256 512 1024 2048 8192 32768 --k 512 1024 2048 2560 9216
```

每轮新建`.lab/runs/gemm-*`，保留PTX、cubin、SASS、权重摘要、CUDA事件原始计时、20Hz的NVML功率、温度、主频与毫焦耳计数。汇总表中`K64_over_K96`为同一分块下两条路径的延迟比，大于1表示K=96更快。K=9216无尾块，固定周期和短尾共用同一次测量。

`nvml_sample_W`是同组功率读数均值，`energy_window_W`是同组首末累计毫焦耳差除以实际间隔换算的瓦数。8192行4B稠密down的双CTA组分别为462.8W与1043.6W，短时间窗口内两者可能相差很大。主频取整组平均，单SM每周期操作数同样使用这一平均值估算。不能把整组功率归到单条内核路径上。

计时采用真实第0层权重和固定种子BF16合成激活。4B取稠密MLP，3.6取第0个专家和DeltaNet输出投影的第0个TP分片。先做相同的1D16确定性量化。每个图含64次同地址矩阵乘和全局缩放融合回写，各图交错轮换，报告每次矩阵乘的中位耗时。输入地址和输出地址复用，超过L2的工作集仍需访问HBM。64行补至128行，只测单CTA，有效吞吐以64行计算。

对照两种步长时保持CTA分块不变。比较单CTA与双CTA时，输出块由128×128变为256×256，测到的是两种分块方案的总差异。两条路径都在同一张B300上运行，不能据此推断B200实机结果。计时不含打包、路由、通信或训练，尚未完成v3与v4的端到端消融。

## 五、B300投影的原生对照与性能记录

[2026-12-12的cuBLASLt对照、Nsight采集和行分组实验](03_countdown_ablation/profiling/2026-12-12-nvfp4/README.md)覆盖5个真实投影、7种行数和两版原生库。4B稠密down在32768行时，固定K=96双CTA，组宽4的独立复测从416.475降至293.665微秒，原生为214.805微秒。35B专家gate_up的相同行数出现退化，行分组默认关闭。逐形状数据、复跑命令与记录格式见链接。

## 六、4B从真实采样到单步更新

[Countdown单步检查](03_countdown_ablation/countdown_step.py)使用4张空闲B300。第0卡读取本地Qwen3.5-4B-Base、采样和执行32层主干。4张卡共同计算词表分块概率与梯度。输入嵌入梯度和按行收回的输出梯度以FP32相加，426个独立参数各更新一次。更新只在显存生效，原模型文件不变。

```bash
03_countdown_ablation/run_local.sh torchrun --standalone --nproc-per-node=4 03_countdown_ablation/countdown_step.py --row 0 --seed 2026
```

只读Countdown训练切分。每题用3个固定示例提示，按原分布独立采8条，每条最多32个Token。计算奖励和梯度时只保留至首个答案结束标记或EOS的前缀，提示及后续词不参与。每题按组内总体标准差归一化优势，同分组检查零梯度并跳过更新。学习率为1e-6，使用FP32主权重和融合AdamW，关闭权重衰减及TIS。

第0题实测110个有效回答Token。更新前，采样与训练的最大对数概率差为9.54×10⁻⁷，TP4与相同隐藏状态下全词表的最大差也为9.54×10⁻⁷。一次更新后，固定同批回答和优势重算的负加权平均对数概率从−0.5966降至−0.6592。每次在`.lab/runs/countdown-step-*/step.json`记录回复、奖励、有效长度、标签、逐词概率及梯度统计。

本节的单步检查覆盖真实的BF16单步数据流。生成按完整前缀重算，主干在单卡驻留，四卡仅切分输出头。下面的独立入口另测4+4权重同步、缓存Decode和NVFP4投影。单题结果不能推断收敛、测试集准确率或端到端提速。

## 七、八卡4B常驻对照

[分片与TP4归约](02_whitebox_engine/b300_tp.py)按4B的实际头数切分，训练组和采样组各4卡。[解码图](02_whitebox_engine/b300_rollout.py)保留24层卷积与递推状态、8层KV缓存。[采样侧MLP](02_whitebox_engine/b300_mlp.py)可在BF16、NVFP4的K=64与K=96之间切换。每次更新用CUDA IPC原位刷新权重，另以NCCL逐字节核对。本节早期对照使用BF16主干和FP32主权重，完整投影的训练见第十五节。

[4B对照记录与复跑命令](03_countdown_ablation/profiling/2026-12-12-4b/README.md)覆盖CUDA C++的256位读取与融合打包、CUTLASS和CuTe的双CTA与K=96、PTX的NVSwitch归约。[八卡入口](03_countdown_ablation/countdown_loop.py)默认使用BF16和NCCL。只运行短回答对照，尚未验收全链路NVFP4或300步收敛。

## 八、4B单词解码与完整计数器

[逐项实验与复跑命令](03_countdown_ablation/profiling/2026-12-12-decode/README.md)覆盖CUDA C++半行归约与协作网格、CuTe联合投影、TMEM连续回写和核内增益。4B的14个共同更新批次中，K=96的31次解码从326.25降到273.90毫秒，整步仍比BF16慢5.1%。[证据目录](03_countdown_ablation/profiling/2026-12-12-decode/evidence/README.md)保留失败、逐核计数、两版cuBLASLt调优及原版Nsight报告的本地位置。

## 九、35B真实路由与Blackwell簇启动控制

[35B第0层记录与复跑入口](03_countdown_ablation/profiling/2026-12-12-moe/README.md)从9024个真实提示词恢复72192次专家分派，单卡分别测量四个EP4分片的分组down投影。对照普通网格、固定跨步、硬件CLC及原生BF16和NVFP4。分片2的双CTA确实接手734个任务，耗时仍接近固定跨步。包含描述符预取的反例、原生缩放形状失败与复测、逐任务检查及5轮原版报告的位置。[实验索引](03_countdown_ablation/profiling/README.md)按硬件、代码和训推范围列出证据。

## 十、35B专家下投影的访存与调度

[混合分块、索引提前读取与两轮Nsight实测](03_countdown_ablation/profiling/2026-12-12-moe-tail/README.md)沿用第0层的72192次专家分派。按专家拆出双CTA主体和单CTA尾块可省16000行填充。四个分片各自最快的实现都是固定跨步单CTA，同时提前读取下一行块的索引和当前增益，比同轮原生NVFP4分组下投影少用16.61%至26.29%的时间。只计单卡已路由、已打包的分组计算。

## 十一、4B下投影的NVFP4前向和反向

[真实训练分片的采集、量化与计数器](03_countdown_ablation/profiling/2026-12-12-fp4-train/README.md)覆盖16×16权重刻度、PTX随机舍入、双向打包和寄存器Philox。单卡第0层下投影从BF16输入到Y、dX、dW的中位耗时，原生BF16为228.10微秒，自写打包加原生FP4为203.49微秒，同一打包加白盒K96为246.66微秒。仅覆盖这一个投影和分片，未将低精度反向接入默认训练。

## 十二、4B权重刷新与预填充图

[PTX加载宽度、整批刷新与七轮八卡对照](03_countdown_ablation/profiling/2026-12-12-prefill/README.md)从96个真实分片测到整步采样和更新。14个共同更新批次中，K96的预填充图、按题共享和批量刷新使整步从591.97降到520.07毫秒，采用相同提示共享的BF16为519.36毫秒。计入按长度准备后，16批K96共享方案反而多用0.96秒。缩批会改变浮点结果，训练轨迹存在差异，默认仍为BF16逐层预填充。

## 十三、4B双CTA训练投影的流水线对照

[14种CuTe调度与原生复测](03_countdown_ablation/profiling/2026-12-12-pipeline/README.md)分别改变A/B和刻度缓冲深度、TMA生产Warp及送往TMEM的时机。三种预打包乘法缩短1.16%至4.13%，含双向打包和随机舍入的投影却在两次复测中增加0.74%和1.00%。保留默认调度，三份默认cubin均与上一轮相同。

## 十四、两套35B的四卡首层MoE

[真实路由、Top8同分、NVSwitch和双流共享专家](03_countdown_ablation/profiling/2026-12-12-ep4/README.md)覆盖同批9024个词。B300上用Warp归约、有效行派发和单向量多播，再按3∶3∶1∶1分配共享专家，实测3.5两轮为417.15和416.80微秒，3.6为409.77和410.26微秒。共享分支调度相对同轮串行版本再缩短8.42%至10.01%。仅覆盖第0层的BF16专家前向。保留小消息多播退化、图地址复用失败和[无需GPU的复核脚本](03_countdown_ablation/verify_ep_evidence.py)。

## 十五、4B的4+4训推闭环与300次更新

[逐批回放，下载后离线打开](03_countdown_ablation/profiling/2026-12-12-grpo/report.html)　·　[复跑和失败记录](03_countdown_ablation/profiling/2026-12-12-grpo/README.md)　·　[免GPU复核](03_countdown_ablation/verify_grpo_evidence.py)

32层每卡200个主投影接入NVFP4采样、训练前向和两路反传。四组各完成300次实际更新，Countdown的1024题中，BF16答对340题，原生FP4乘法339题，白盒K96为335题，复用输入打包后346题。四组共有177个同题、已预热且实际更新的批次，平均整步依次为515.73、660.67、686.27和659.11毫秒。复用让采样卡每批激活打包从6400降到4096次，整步仍慢于BF16。

只测了32词元短答和单个种子，独立训练会产生不同回答。当前分数离75%目标还有明显差距。默认仍使用BF16，指数增益、采样打包复用及TIS各自独立开关。

## 十六、35B 整模型推理与 300 次更新

[离线回放 338 批](03_countdown_ablation/profiling/2026-12-12-mesh/report.html)　·　[分片、反向、时间线与复跑](03_countdown_ablation/profiling/2026-12-12-mesh/README.md)　·　[逐批指标](03_countdown_ablation/profiling/2026-12-12-mesh/evidence/long/steps.csv)

Qwen3.5-35B-A3B-Base 的 40 层在八张 B300 上按 4+4 运行，使用 BF16、TP4 和 EP4。Countdown 短答初始 217/1024，第 200 次更新 390/1024，第 300 次 376/1024。单种子，排除训练等价题后的最终得分为 313/917。

固定前缀时，Warp Top8 相对原生 Top8 将 32 词元整批推理中位数从 476.53 降至 454.23 毫秒，2048 个预测词和对应概率一致。全程 NVSwitch 多播回退到 466.58 毫秒。另测直接 IPC 导出，将四对卡并行刷新从 37.14 降至 31.77 毫秒。3.6 只验证推理，部分位置的分布偏差仍待定位。

## 十七、B300 上的 35B 残差、注意力和训练反传融合

[离线回放 345 批](03_countdown_ablation/profiling/2026-12-12-fusion/report.html)　·　[原生对照、失败案例、计数器与复跑](03_countdown_ablation/profiling/2026-12-12-fusion/README.md)　·　[免 GPU 核验](03_countdown_ablation/verify_fusion_evidence.py)

相同前缀下，3.5 和 3.6 的 32 词元整批推理中位时间分别缩短 24.6% 和 23.8%。八卡短测中，固定直接 IPC 和 Warp Top8，启用 `--fusion all --train-norm` 后，28 个配对更新批的整步中位数从 954.75 降到 782.72 毫秒。默认保留原路径。

新一轮 3.5 长跑完成 300 次更新，独立评估从 217/1024 到 380/1024，排除训练等价题后从 174/917 到 317/917。第 200 次比上轮少 17 题，第 300 次多 4 题。单种子重新采样，得分差异仍需复验。

## 十八、35B 共享专家并行与解码归约

[四卡时间线与逐批回放](03_countdown_ablation/profiling/2026-12-12-links/timeline.html)　·　[原生对照、失败案例与复跑](03_countdown_ablation/profiling/2026-12-12-links/README.md)　·　[免 GPU 核验](03_countdown_ablation/verify_links_evidence.py)

共享专家放到侧流后，解码专家归约的四卡到达差中位数从 31.19 降到 12.57 微秒。再改用 NVSwitch 多播和本地 BF16 顺序求和，最后一张卡进入到全组结束的中位时间从 17.81 降到 4.13 微秒。独立进程复测，3.5 和 3.6 整批推理分别缩短 14.7% 和 13.7%。

八卡 3.5 短测中，沿用上轮融合和直接 IPC，28 个配对更新批的整步中位数从 783.13 降到 717.43 毫秒，稳态 GPU 能耗降低 4.3%。`--parallel-shared` 可单独开启。`--decode-reduce multicast` 仅供本机实验，跨映射的原子性仍需验证，默认保留 NCCL。

新路径在 3.5 上用 350 批完成 300 次实际更新。第 0、100、200、300 次更新的 Countdown 正确数分别为 217、359、382、391，总计 1,024 题。排除训练等价题后，最终为 325/917。仅测单种子 BF16 短答。

## 十九、B300 的 NVFP4 权重梯度与 4B 训推

[离线交互报告](03_countdown_ablation/profiling/2026-12-12-hadamard/report.html)　·　[原生调优、反例、计数器与复跑](03_countdown_ablation/profiling/2026-12-12-hadamard/README.md)　·　[免 GPU 复核](03_countdown_ablation/verify_hadamard_evidence.py)

16×16 随机 Hadamard 只作用于权重梯度的两个输入。转置后复用寄存器，用 PTX 双路 FP32 加减并合并归一化，两轮打包相对 Warp 洗牌缩短 34.3% 和 33.6%。固定输入重复量化 32 次，平均梯度的相对误差从 7.67% 降到 3.19%。变换后单独执行 dW 乘法，CuTe K96 双 CTA 为 30.19 微秒，调优后的 cuBLASLt 为 24.44 微秒。

八张 B300 上五组各跑 300 次更新。Countdown 的 1024 题中，一维刻度、二维刻度、再加随机舍入、再加正交变换、再加 TIS 依次答对 329、340、344、331、335 题。单种子、32 词元短答，未达到 75% 目标。正交变换未提高本轮最终得分，保留可选开关 `--projections rht`。

## 二十、B300 短序列注意力与输出门

[离线交互报告](03_countdown_ablation/profiling/2026-12-13-attention/report.html)　·　[硬件、原生对照与复跑](03_countdown_ablation/profiling/2026-12-13-attention/README.md)　·　[免 GPU 核验](03_countdown_ablation/verify_attention_evidence.py)

单 SM 用 512 列 TMEM，TMA 搬运 QKV，CuTe 的第二次矩阵乘直接从 TMEM 读取概率分子。单独改变概率位置的收益很小。切换到硬件指数后，在 35B 第一处完整注意力的 8 题共享输入上约 10.7 微秒，同布局最快对照约 16.8 微秒。64 条独立输入仍慢于 PyTorch。

词优先输出还能减少门控乘法和重排开销。增强原生对照后，35B 的 32 词整步中位差距小于 0.2 毫秒。四组八卡各完成 32 次实际更新。默认沿用 SDPA，可通过 `--prefill-attention shared|tmem|ex2` 和 `--gate-first` 独立验证采样预填充。训练和单步解码保持原生。

## 二十一、35B训练的融合更新与专家反向

[8卡配对、固定梯度复核与反例](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V1_TRAIN_OPT.md)　·　[离线核验](03_countdown_ablation/audit_train_opt.py)

在八张B300上，35B-A3B每档完成32次真实更新。末28个配对批次的训练中位数从338.02ms降到238.88ms，整步从719.50ms降到619.59ms。用同一批真实梯度更新时，FP32主权重最大绝对差为9.31e-10，导出权重逐位相同。单种子短测，未做独立评估。

`--fast-optim`与`--fast-moe`独立开启，默认关闭。四卡训练归约微测中两种多播均慢于NCCL，训练仍使用NCCL。

## 二十二、35B单步解码的融合注意力、原位DeltaNet与双路小投影

[8卡配对、全词表复核与Trace](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V2_DECODE_OPT.md)　·　[离线核验](03_countdown_ablation/audit_decode_opt.py)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

在V1最优配置上，35B-A3B单步解码通过`--decode-attn split2`、`--decode-delta warp8`与`--decode-ab-fuse`消除Math FP32 SDPA回退（8060核60.64ms降至620核3.04ms）、930次32MiB状态拷贝（29.06GiB归零，14.36us/层达4674.73GB/s）及1860次小投影splitK归约。八卡稳态Rollout从299.32ms降至210.52ms（缩短29.67%），A+B整步534.40ms、A+B+C整步535.87ms（较d755a9b累计缩短25.52%至25.73%），能耗降12.47%。

独立四卡固定前缀对照中，Qwen3.5与Qwen3.6解码分别缩短35.15%和32.45%，Top1一致率99.365%和97.607%。三项开关均默认关闭，长程策略质量需另做独立评估。

## 二十三、35B路由专家NVFP4量化与流水线压缩Direct-IPC

[8卡闭环、NCU计数器、反例与复现](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V3_NVFP4_IPC.md)　·　[离线核验](03_countdown_ablation/audit_nvfp4_opt.py)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

保留BF16训练，采样端对40层路由专家启用`--ep-nvfp4 --compact-ipc pipelined --ipc-chunk 8`。利用`sm_103a`原生`F2FP.F16.E2M1.UNPACK_B`与`HMMA.16816`融合分组乘及二分多CTA热门专家行片并行，每层单卡权重从384MiB压至108.00MiB，单卡IPC传输从17.37GB压缩2.997倍至5.80GB，8层分块反向直推实现99.82%的量化与DMA硬件重叠。八卡稳态整步从538.07ms降至454.53ms（独立复跑451.17ms，较V2缩短15.53%，较`d755a9b`累计缩短36.83%至37.29%），八卡能耗1521.43J/步，采样卡NVML峰值从69.56GiB降至26.32GiB。固定前缀Top1一致率98.34%，默认保持关闭。

## 二十四、B300独占`MUFU.EX2.BF16x2`打包指数指令与十大特性闭环

[SASS与ABBA实证](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V4_EX2_BF16X2.md)　·　[全边界验证](03_countdown_ablation/verify_attention.py)　·　[十大特性总账与完整长程记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

在512列TMEM短因果注意力中新增`--prefill-attention ex2_bf16x2`（`mode=3`），通过`ex2.approx.ftz.bf16x2`将每行循环的64条标量`MUFU.EX2`压半为32条打包`MUFU.EX2.BF16x2`（0条标量`MUFU.EX2`、45寄存器、42模板全0溢出）。通过40组FP64边界与因果零泄漏测试，35B短预填充较SDPA快1.57×至1.81×（10.70µs），并客观揭示FP32行和解包使高波次收益受限的微架构边界。至此Blackwell与B300（`sm_103a`）全部10项硬件特性均已实现白盒源码与实机铁证闭环，默认保持SDPA不变。

## 二十五、超越十项清单的Blackwell/B300全栈前沿探索与八卡35B突破430ms

[完整NCU/SASS迭代闭环报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V5_FRONTIER_EXPLORATION.md)　·　[V1–V4独立白盒审计](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/AUDIT_V1_V4.md)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

在V4.1（`d83f43d`）完成全量白盒校验并清零4项边缘P1缺陷后，V5围绕硬件微架构、PTX 9.0、CUTLASS 4.6.2/CuTe DSL与训推协同完成7项前沿深挖并全部通过NCU/SASS实证：4-CTA硬件簇DSMEM单核解码路由（`--decode-route-dsmem`，6.22µs、2.98× vs V3、100%逐位一致）；248K词表在线Softmax策略头（`--fast-grpo-head`，单卡6.31×达6,060GB/s、四卡含GEMM 2.08×、`dx/dw rel_l2=1e-7`）；NVSwitch4 `.relaxed.sys`+核内单包`REDG`全局屏障（`multimem_fast.cu`，仅8 SM达580.2GB/s BusBW，1.22×–1.23×反超NCCL，翻转V1-C负对照）；NCU驱动`FFMA2/FADD2/FMUL2+MUFU.EX2.BF16x2`使`attention.cu`在`B64_T173`降至31.29µs首次击败PyTorch SDPA；硬件PDL（`PREEXIT`/`ACQBULK`）接入`decode_attn.cu`与`ep_nvfp4.cu`；`decode_delta.cu`新增`warp8_l2`（16.04µs/层、4,183GB/s）；白盒CuTe DSL `moe_tcgen05_nvfp4.py`（`128×256×96 x32`零溢出198 regs）两轮调优提速5.44×–6.81×，在`T=64..9024`全段击败PyTorch原生`F.scaled_grouped_mm`。

八卡35B-A3B 32步真实更新中，V5稳态整步中位数压至**429.13ms**（较`d755a9b` 719.50ms累计缩短**40.36% / 1.677×**，较V3再降25.40ms / 5.59%），Rollout降至**159.86ms**（Decode 142.63ms），八卡能耗**1464.93J/步**（-38.84%），采样NVML **26.31GiB**，Nsight Trace证实单步采样核数从40,053暴降至**28,893**（-27.9%）。全部新增开关默认保持关闭，证据归档于`.lab/exports/2026-12-14-v5-frontier/v5_frontier.tar.gz`。

## 二十六、V6四路并行深度挖掘：607GB/s保序归约、零SplitK融合、原生FP6/TMA原语与八卡35B下探399.79ms

[四路NCU/SASS实证与八卡闭环报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V6_SUB400_FRONTIER.md)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

V6采用四路硬件隔离并行探索（2路`Codex GPT-6.3 Astra Ultra`+2路独立子代理）深挖B300(`sm_103a`)特性：
1. **607GB/s保序训练全归约与单核解码归约归一化**：揭露V5`multimem_fast`在正态BF16上存在42.49%舍入位差后，反演32通道环形顺序构建全单播256位保序核`train_allreduce.cu`（`--train-allreduce direct`，438.7亿元素与NCCL 0位差、114.0µs达607.07GB/s BusBW）及单核解码带代号保序归约加RMSNorm`decode_ar_norm.cu`（`--decode-reduce fused_mc|fused_uc`）。
2. **解码SplitK与因果卷积全融合**：128块有序`cp.async+ldmatrix+HMMA`硬件PDL路由（`--decode-route-gemm`，实机图内重叠1.82µs、跨度10.94→9.57µs）、零SplitK两核共享专家（`--decode-shared-fuse`，2.54×提速、0/10.49M位差）及2-CTA硬件簇融合4抽头卷积与DeltaNet（`--decode-delta conv_l2`，消除930次独立卷积核、30层冷态-16.4%、5.20亿状态0位差）。
3. **Blackwell原生FP6/MXFP `UTCQMMA`与4项未探索TMA/PTX 9.0原语 + 白盒CuTe DSL反超FlashInfer**：实证`W6A8-E2M3`（150MiB、4.26% `rel_l2`、1.75× BF16）为精度与带宽全新帕累托胜者，量化`E2M3`胜`E3M2` 40%与`NVFP4`胜`MXFP4` 8.04个百分点；实证`UTMALDG.2D.MULTICAST`（4×–8× L2/DRAM削减及12.4/6.75TB/s入口边界）、设备端`tensormap.replace`+`UTMACCTL.IV`（单CUDA图1.88µs并行更新40层120个TMA描述符）、`UBLKRED.F32`（4.88×–5.67× vs `atomicAdd`）与`st.bulk`严格SMEM专用（`UMEMSETS.64` 18.86TB/s）；白盒CuTe DSL `K=96`寄存器内融合SwiGLU+NVFP4与双缓冲TMEM在真实偏斜`T=9024`（81.2/88.1µs）与`T=64..4096`全段正面击败FlashInfer `CuteDslMoE(w4a4)`（85.1/92.2µs，`cos=0.999999`）。

八卡35B-A3B 32步真实更新经Trace定位并缓存指针元组后，稳态整步中位数由V5 429.13ms压至**403.26ms**（均值403.18ms，最低单步**399.79ms**，较基线719.50ms累计缩短**43.95% / 1.784×**），Decode降至**133.40ms**（纯单播对照135.29ms），Train降至**219.19ms**，八卡能耗**1403.06J/步**（-41.42%），采样NVML **26.31GiB**，单步采样核数再降至**21,453**（较V3累计降46.4%）。全部新增开关默认关闭，183文件可读性门禁0违规；V6独立包`.lab/exports/2026-12-14-v6-frontier/v6_frontier.tar.gz`（4.7MiB）与V1–V6单总包`.lab/exports/2026-12-14-all-evidence/b300_2026-12-14_v1_to_v6_evidence.tar`（68MiB）。

## 二十七、V6.1八卡35B 300-update长程收敛实证与`slime 0.4.0`横评就绪

[300-update长程收敛实证与slime排障报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V6_1_LONG_EVAL_CONVERGENCE.md)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

为彻底验证NVFP4采样在百步级训练下的真实收敛性，V6.1在八卡B300上按与纯BF16 300-update基线（`35b-loop-jk_40zjd`）完全一致的协议跑通353批/300次权重更新与4次1,024题留出集评估（`35b-loop-qjrx49nt` / `devices-jqgvl6i2`，`ipc_verified=true`、`dirty=false`）：全流程含模型加载仅耗**3分20秒**（训练+评估段**161.07s** vs BF16 **278.95s**，缩短**42.26% / 1.732×**），完整更新步稳态中位数**402.20ms**（最低单步**398.15ms**，较BF16 712.14ms提速**1.771×**），八卡稳态能耗**1,388.03J/步**（采样NVML 27.31GiB）；1,024题留出集Pass@1由**220→372→382→387**（去重917题novel由**175→304→317→322**，对比BF16基线`217→359→382→391` / novel `174→292→314→325`，update-100反超13题、update-200持平、update-300仅差3–4题，全程零发散），同时诚实量化`drift_mean=0.0362`的NVFP4偏移账本。外部横评方面，首跑`slime 0.4.0`（Megatron-LM + SGLang 0.5.21）已定位并修复Qwen3.5多模态`load_processor`对原始纯文本提示的断言兼容问题（通过`slime_countdown_rm.text_only_data_source`原生插件零改源码通过187文件门禁），待宿主机全卡空闲窗口即自动补齐V7对打实测。

## 二十八、V7 同机 8×B300 对打 `slime 0.4.0` 全面横评

[V7 对打全量实测与根因拆解报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V7_WHITEBOX_VS_SLIME.md)　·　[长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

在同机 8×B300、同一模型（`Qwen3.5-35B-A3B-Base`）、同一数据集与奖励函数（`Countdown-Tasks-3to4`，`B=64, max_new_tokens=32`）下，完成 5 组白盒引擎 vs `slime 0.4.0`（Megatron-LM + SGLang 0.5.21）全量实测：
- **严格纯 BF16 4+4 对打**：白盒 V6 纯 BF16（`35b-loop-whbc5bzd` / `devices-ze8zyk_4`，`ipc_verified=true`）稳态整步 **`488.85 ms`**（能耗 **`1,690.56 J/step`**，采样显存 `69.56 GiB`），正面击败同拓扑最快 `slime disagg44`（`slime-disagg44-IN1jY1`，`13,877.84 ms`、纯稳态能耗 `28,052.96 J/step`、显存 `216.24 GiB`）达 **`28.39×` 提速与 `16.59×` 节能**。
- **满配白盒 V6 NVFP4 vs `slime` 全档位**：白盒 `403.26 ms` / `1,403.06 J/step` / `26.31 GiB` 较 `slime disagg44` 提速 **`34.41×`（节能 `20.00×`）**，较 B300 免卸载特调 `slime colocate8 --no-offload`（`20,105.63 ms` / `40,640.54 J/step`）提速 **`49.86×`（节能 `28.97×`）**，较默认 `slime --colocate`（`67,613.23 ms`）提速 **`167.7×`**；同步实证并记录了 SGLang 0.5.21 `flashinfer_trtllm` 热更新 400、TE `20,321` 张量上限及 `nvfp4_online` 热更新崩溃负对照（`17,214.63 ms, reward=0.0`），证据包归档于 `.lab/exports/2026-12-18-v7-vs-slime/v7_vs_slime.tar.gz`。

## 二十九、V8 / V8.5 全量长思维链 RL 模型训练、HF 导出与 B300 256-bit 全覆盖快验

[V8/V8.5 长程模型与快验实证报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V8_FULL_RL_MODELS_AND_FAST_VERIFY.md) · [闭环入口](03_countdown_ablation/countdown_loop.py) · [命令行选项](03_countdown_ablation/countdown_options.py) · [导出实现](02_whitebox_engine/b300_checkpoint.py) · [快验实现](02_whitebox_engine/b300_fast_verify.py)

V8/V8.5 已在单机 8×B300 上完成全量长思维链 RL 训练、最优 Hugging Face Safetensors 模型落盘、独立回载核验以及 256-bit `p=2^61-1` 全覆盖快验（`--fast-verify`，单卡 `1.10 ms / 5,262 GB/s`，0 溢出，`<= 2^-118` 碰撞界，八卡稳态突破 390 ms 至 **`389.73 ms` / min `384.78 ms`**）：
- **Countdown 两阶段课程 RL 最优模型**（`.lab/models/Qwen3.5-35B-A3B-Countdown-V8.1-Stage2-Best/best`）：先经 V8.0 NVFP4 `R=256` 在 250 更新拉升至 `712/1024 (69.53%)`（同时诚实记录并止损 `u670+` 高 LR 失配崩塌），再经 V8.1 纯 BF16 无损引擎 + `R=384` 500 更新零崩塌推进至 **`765/1024 (74.71%，+53.23 pp vs 32 词基线)`**、去重 novel **`661/917 (72.08%)`**；14 分片 67 GiB 模型独立回载（`35b-loop-1kh__3hv`）精确逐题复现 **`765/1024`**。
- **GSM8K 官方全量 1,319 题最优模型**（`.lab/models/Qwen3.5-35B-A3B-GSM8K-V8-Best/best`）：纯 BF16 300 更新将官方 1,319 题 Pass@1 由 `1,213 (91.96%)` 单调升至 **`1,235/1,319 (93.63%，+1.67 pp，错题减少 20.8%)`**，独立回载（`35b-loop-f63t10ru`）精确复现前 256 题 **`246/256 (96.09%)`**。

原命令仍使用 Countdown 短答、256 词缓存、32 词回答、GRPO、温度 1 和恒定学习率，全部 V8/V8.5 开关默认保持关闭。

## 三十、V9 八卡 B300 硬件前沿：解码路由专家融合 + 无损 P4 流水直推实破 360 ms

[V9 硬件前沿实证与 Trace 报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V9_B300_FRONTIER.md) · [解码 V9 核](01_kernels_cute_ptx/ep_nvfp4_v9.cu) · [分段优化器核](01_kernels_cute_ptx/optim_b300.cu) · [版本共识发布](03_countdown_ablation/countdown_publish.py) · [长程优化记录](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/OPTIMIZATION_LOG.md)

通过两路纯 CPU Codex GPT-6.3 Astra Ultra 并行构建并零冲突合并（提交 `65147ce`，203 文件门禁 0 违规，全部开关默认关闭）：
1. **V9-P0（`--decode-ep-v9`）**：消除全部 1,240 次解码 `dispatch`、异步 `gate_up`（每 K256 洗牌 `72→8`）、精确活跃块表 `down`（CTA `4,096→1,920`）与 256-CTA 256-bit `LDG.E.ENL2.256 + FFMA2 + PDL` 的 `combine_v9`（全部 22 入口 0 溢出）。单卡 40 层冷 L2 实测单层净省 **`+8.60 µs`（`49.97 → 41.37 µs`，`exact_bits=True`）**。
2. **V9-P1（`--publish-schedule adam-chunk8` + `--skip-unchanged`）**：6 段精确双射只读块表（`530,371` 块）分段发射 `adam_wire_range`（74 regs / 0 spill）并与侧流 NVFP4 量化及 P2P DMA 流水重叠；跳步通过八卡 32 字节共识零代价复复用已核验分片。

八卡 35B 实测：V9-FULL 主跑（`35b-loop-bcx8q0ss` / `devices-8cydx9_g`）稳态整步中位数压至 **`363.53 ms`（最低 `359.76 ms` 实破 360 ms！较基线 `719.50 ms` 缩短 `-49.47% / 1.979×`，单步实达 `2.000×`，较 `slime disagg44` 提速 `38.18×`！）**，Decode **`110.51 ms`（min `109.15 ms`）**，能耗 **`1,307.83 J/step`（-45.40%，较 `slime` 节能 `21.45×`）**，Step 0 损失 `-0.222392738` 九位逐位一致；Nsight Trace（`trace-grpo-167tiiof`）零断言违规，采样核数降至 **`20,223`**；V9-FULL 300-update + 4×1,024 留出集（`35b-loop-d7p2jrtc`，全流程仅 **`3m 09s`**，训练+评测 `147.83 s`，更新中位 `367.38 ms` / 最小 `358.79 ms` / 跳步 `209.58 ms` / 全步均 `348.73 ms`，能耗 **`1,299.06 J/step`**）收敛至 **`391/1024 (38.18%)`** 与纯 BF16 基线精确打平。

### V8 命令行与长回答使用说明

```bash
bash 03_countdown_ablation/run_local.sh python3 03_countdown_ablation/watch_mesh.py \
  --model Qwen/Qwen3.5-35B-A3B-Base --task countdown --cot --capacity 512 --response 256 \
  --steps 12000 --updates 6000 --eval-every 500 --evaluate 1024 \
  --lr 2e-7 --lr-schedule cosine --warmup-updates 200 --min-lr 2e-8 \
  --grad-clip 1 --adv-mode dr_grpo --temperature 0.9 --save-dir .lab/runs/v8-countdown

bash 03_countdown_ablation/run_local.sh python3 03_countdown_ablation/watch_mesh.py \
  --model Qwen/Qwen3.5-35B-A3B-Base --task gsm8k --capacity 768 --response 384 \
  --steps 12000 --updates 6000 --eval-every 500 --evaluate 1319 \
  --lr 2e-7 --lr-schedule cosine --warmup-updates 200 --min-lr 2e-8 \
  --grad-clip 1 --adv-mode dr_grpo --temperature 0.9 --save-dir .lab/runs/v8-gsm8k
```

- 提示与回答上限之和须放进缓存。Countdown 的 `--cot` 与 `--equations` 互斥。GSM8K 每轮重新打乱 7,473 条训练样本，保留未满的等长桶。放不下示例时保留完整题干和答案格式。超过 256 词的提示使用原生 SDPA。GSM8K 的 `--prefill graph` 最多常驻 32 种全批图，其余长度用同批量逐层预填充。
- 35B 长序列按轨迹拆成微批，用整批有效回答词数归一化，梯度累计后只更新一次。同分批跳过反传和调度。余弦终点取 `--updates`，未指定时用 `--steps` 作为更新上限。若指定更新目标，需留足跳步余量。两种 AdamW 都在副本梯度同步后按去重的全局二范数裁剪。
- `--max-eval-prompts N` 可独立启用或限制每轮评估题数。每个题号只计一次，满分才算命中。各阶段的 `pass_at_1` 和 `novel_score` 见 `summary.json`。用测试集择优时应注明模型选择也使用了该切分。
- 为每次运行指定新的 `--save-dir`。首次有真实更新的评估和之后每次严格提高的 Pass@1 会发布完整模型，平分保留较早版本。默认仅保留最佳版本，`--no-save-best-only` 保留每个已评估的不同更新版本。关闭评估时只导出最终更新，分数为 null。没有更新时不导出。
- 加载时将 `--model-dir` 或服务端的模型路径指向 `<save-dir>/best`。它是指向 `update-XXXXXX` 的相对链接。复制到别处时请复制实际目录。每版约 72 GB，切换最佳版本时会短暂保留两版。模型包含训练组 BF16 与 FP32 权重、原视觉和 MTP 参数、配置、分词器及 `checkpoint_meta.json`，不包含优化器动量或续跑状态。

仅 CPU 检查可从仓库根目录执行，覆盖真实分片切片往返、四进程 Gloo 小模型导出、长缓存、训练控制、题集和评分。

```bash
CUDA_VISIBLE_DEVICES="" python3 -B 03_countdown_ablation/check_v8_cpu.py
python3 -B 03_countdown_ablation/check_readability_gate.py
```

## 三十一、V10（M0–M4）单进程八卡同驻、B300 `W8A16 FP8` 与竞赛数学长思维链 RL

[V10 完整架构博弈与实证报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V10_COLOCATE_W8A16_HARD_MATH.md) · [八卡同址入口](03_countdown_ablation/colocate_loop.py) · [W8A16 FP8 解码核](01_kernels_cute_ptx/ep_fp8_v10.cu) · [变长打包训练](02_whitebox_engine/b300_packed.py) · [缩批采样器](02_whitebox_engine/b300_shrink_rollout.py) · [竞赛数学语料与判分](03_countdown_ablation/hard_math_data.py)

经与 Codex GPT-6.3 Astra Ultra 两轮 Principal 级方案审定并分 M0–M4 逐层真机验真（提交 `5a74a25`、`b038e72`，228 文件门禁 0 违规，全部新开关默认关闭）：
- **架构跃迁（`DP2×(TP4+EP4)` + 路由专家奇偶层 ZeRO-1 + `FA4+FLA` 变长打包 + `CompactRouted` + GPU 缩批 + B300 `V10 W8A16` 逐通道 FP8）**：消灭 4+4 拓扑训练卡 73% 空等与 23 GB 跨卡权同步（`refresh_ms = 0.00 ms`），`B=64` 单卡显存由 `177.9 → 95.72 GiB`，`V10 W8A16 FP8` 单层 40L 解码达 **`37.17–47.18 µs (2.34×–2.50×)`**，本地原位量化 `24.19 GB` 仅 **`3.58 ms (6,761 GB/s)`**；Countdown `B=512, R=384, s256` 稳态压至 **`7.13 s`（4×PPO，有效 `12,379 tok/s` / raw 采样 `40,042 tok/s`，峰值 `115.19 GiB`）**。
- **M4 竞赛数学 `DeepScaleR-clean (R=2048)` 8×B300 完整长程 RL（`35b-colocate-7ti2hfhy`，41m 25s）**：跑满 80 轮 × 512 轨迹（**160 次 PPO 更新 / 2,660 万有效生成词**），稳态 **`26.56 s/轮`**（`12,490 valid tok/s` / raw 采样 `46,398 tok/s`，峰值 `136.60 GiB/GPU`），`b_drift` 单调收敛 **`0.0149 → 0.0126`** 零崩塌；全 8 卡 NVML 稳态 SM 利用率 **`96.5%`**（均功 `431.0 W`，训练峰值 `782.2 W`）。
- **独立外部原生 `SGLang 0.5.21` BF16 盲测（`.lab/models/Qwen3.5-35B-A3B-DeepScaleR-V10-Best/best`）**：
  - `R=2048`：`MATH-500` `415 → 419/500 (83.80%, +0.80 pp)`、**`AIME_2024` `5 → 9/30 (30.00%, +13.33 pp)`**、三大外部竞赛合计 `424 → 432/560 (+1.43 pp)`；
  - `R=4096`：`MATH-500` **`417 → 423/500 (84.60%, +1.20 pp)`**、**`AIME_2024` `5 → 9/30 (30.00%, +13.33 pp)`**、三大外部竞赛合计 `426 → 436/560 (+1.79 pp)`，`DeepScaleR-val (512)` `276 → 275`（零过拟合）；同期原生 SGLang 复测 V8 导出模型亦独立证实 Countdown **`771/1024 (75.29%)`** 与 GSM8K **`1,237/1,319 (93.78%)`**。


## 三十二、V11-E1 竞赛数学跃升与 V12 B300 `sm_103a` `tcgen05` MXFP8 训练前沿（超越官方 DeepGEMM 与 V11 BF16）

[V12 完整架构博弈、NCU/SASS 迭代与实证报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V12_B300_MXFP8_TRAINING_FRONTIER.md) · [M4 2-CTA 交换操作数核](01_kernels_cute_ptx/moe_tcgen05_mxfp8_pair.py) · [硬件 `UTMAREDG` 权梯度核](01_kernels_cute_ptx/moe_tcgen05_mxfp8_wgrad.py) · [77 寄存器融合 SwiGLU 核](01_kernels_cute_ptx/moe_tcgen05_mxfp8.py) · [无冲突 32-bit 融合生产者](01_kernels_cute_ptx/moe_mxfp8_transpose.cuh) · [40 层梯度门禁](03_countdown_ablation/check_mxfp8_grad.py)

1. **V11-E1 半轮（`u320`）独立外部原生 `SGLang 0.5.21` BF16 盲测（`R=4096`，严格零污染）**：`DeepScaleR-val (512)` **`53.91% → 62.30% (+8.39 pp)`**、`MATH-500 (500)` **`83.40% → 88.40% (+5.00 pp)`**、**`AIME_2024 (30)` `16.67% → 43.33% (2.60×)`**、**`AIME_2025 (30)` `13.33% → 33.33% (2.50×)`**（AIME 24+25 合计 **`9/60 → 23/60 = 38.33%`**）。
2. **三轮 Codex GPT-6.3 Astra Ultra 协同（1.70M tokens 全文归档）+ V1 → NCU/SASS → V2 全栈自研 `sm_103a` `tcgen05` MXFP8 训练套核**：
   - 发现真实 Dr.GRPO 梯度 100% `<1e-4`（`~1e-7`），用零下界块 32 `UE8M0+E4M3`（及 PTX 9.0 硬件随机舍入 `cvt.rs.satfinite.e4m3x4.f32`）消除 DeepGEMM `1e-4` 截断导致的 19–30% 梯度归零；
   - 实现 **77–80 寄存器 `MUFU.EX2+MUFU.RCP` 融合 SwiGLU**（消除 64 处除法 `CALL`，`TC 17.5% → 56.8%`）、**40–43 寄存器 `M4` 交换操作数 2-CTA `256×128` 8 级流水核**、**38–54 寄存器 `W4R7/W3R` 硬件 BF16 TMA 归约加 `UTMAREDG.2D.ADD`（穷举全部 `4,261,478,400` 有限 BF16 对 0 比特差异！）**，以及 **32×128 0 银行冲突 32-bit 融合双输出生产者**（30 CUDA 核 + 76 CuTe 核全部 0 溢出 0 Sanitizer 错）；
   - **同卡（GPU 0）全 6 条真实 `r41` 路由 Beat-OSS**：完整端到端路由层 **击败生产 BF16-V11 `1.50×–1.58×`**、击败官方 `DeepGEMM+FlashInfer` **`2.37×–2.64×`**；Raw 6-GEMM 在 BF16 路径 **6/6 击败预打包 DeepGEMM（`1.08×–1.15×`）**，在严格等 FP32 权重梯度下亦打平/反超 DeepGEMM；`W6A8 E2M3` 真实 L20 前向余弦 `0.998521`。
3. **8×B300 40 层验证与真实 `r41_rescored` 全 8 次 PPO 重放（`--train-moe mxfp8|mxfp8-sr --best-fit-pack --trainer-side`）**：
   - 全 40 层隔离精确输入门禁（含 2× `UTMAREDG`）RNE 最差 **`0.998273`**、SR 最差 **`0.997922`**；
   - 8×B300 真实 `r41` 全 8 次更新由原始 V11 `~49 s`（`s1_16k_seq 44.71 s`）压至 **`32.59 s`（`109,571 in_tok/s`，`1.50×` 加速，全 8 卡峰值 `228.64 GiB`，NVML 均功 `773.7 W/GPU`、集群峰值 `6,859 W`，单轮节能 `9.2%`，40 层权刷新 GPU 实测 `23.0 ms`/更新）**，PTX 9.0 `cvt.rs` SR `32.74 s`，路由专家占 GPU 总时间降至 `<6%`。

## 三十三、V13 三层硬边界解耦架构：`b300_ops / rl_runtime / models/qwen35_35b_a3b`

[V13 解耦架构与归因实证报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V13_DECOUPLED_ARCHITECTURE.md) · [通用 B300 算子库](b300_ops/build.py) · [模型无关 RL 运行时](rl_runtime/__init__.py) · [Qwen3.5 规范模型插件](models/qwen35_35b_a3b/backends.py) · [三层静态架构门禁](03_countdown_ablation/check_architecture_boundaries.py)

经与 Codex GPT-6.3 Astra Ultra 三轮 Principal 级架构定稿/代码与 CUPTI 终审及 7 路并行落地（累计 `3,914,783` tokens 全文归档），在不破坏 V10/V11/V12 一切测试、性能与 834 GiB 生产续训状态的前提下，将仓库按严格单向 DAG 解耦为三个硬边界规范包，彻底分离**可沉淀为开源补丁的泛用 B300 优化**与**Qwen3.5-35B-A3B 专属特化**：
- **三层硬边界与双门禁**：`b300_ops/`（19 `.py` + 15 `.cu/.cuh`，零第三方依赖独立构建 7 `.so`）← `rl_runtime/`（8 `.py`，零模型感知）← `models/qwen35_35b_a3b/`（17 `.py` + 14 `.cu/.cuh`，12 `.so`）；`check_readability_gate.py`（**339 文件 0 违规**）、`check_architecture_boundaries.py`（**80 文件 0 违规**）、`tests/architecture/test_boundaries.py`（33 Python + 4 CUDA 负例 + 3 隔离导入 + `PackedBatch` 零全局污染回归全过）。
- **脱离 Qwen3.5 的泛用性硬证据**：仅复制 `b300_ops/` 至物理 clean-room 独立编译 7/7 `.so` 并导入成功；`b300_ops.mxfp8_moe` 在 B300 实测通过 **8 族异构模型几何**（Qwen3.5、DeepSeek-V3、Qwen3-235B、Mixtral、非 2 幂、`E=128`、最小块、非对齐 BF16 回退，原生余弦 `>=0.9977`，根治 V12 `ws.ensure()` 覆盖 plan bug）；`b300_ops.grpo_head` 覆盖 4 词表 TP1/2/4（`logp_max_err <= 1.91e-6`）；`rl_runtime` 驱动独立 **2 层因果 Toy MoE（0 个 `models.*`）** 完成 B300 DP1（`81/81`）与 2-GPU DP2（各 `80/80`）精确续训。
- **Qwen3.5 零回归、规范工厂直测与 FLA 缓存串扰排查**：11/11 旧 CPU 测试 + `optim_b300.so` SASS、8 卡 40 层梯度门禁、单卡 Beat-OSS（`1.50×–1.58×`）全过；**`build_qwen_bundle()` 8×B300 直测 0 旧模块泄漏通过**；**V11-E1 8×B300 实盘只读续训完整跑完第 41 批 4,096 条 `R=4096` 滚动采样 + 8×PPO（`320→328`, `reward=0.6157`, 8 分片字节数与 V11 逐字节一致，原 `.lab/state/v11_deepscaler_e1` 零改动）**；Nsight CUPTI 定位并修复 `.lab/cache/triton` 中 FLA 省略 `T` 键导致的 `kkt_solve` 3.09× 退化，立即回收 **`-818 ms`**（`33,669.5 → 32,851.3 ms`，同缓存 8 位复现 V12）；经 12 项差分校验修正后的归因表确认泛用 `b300_ops` 独立贡献 `ordered_merge 10.97×`、`grpo_head 2.03×`、`routing 1.94×`、`optim (14 B/参) 1.91×–1.96×`、`mxfp8_moe (图累加) 1.56×`（投影 40L+本地头图 MoE 预算：仅泛用 `1.92×`、仅 Qwen `2.70×`、组合 `4.01×`）。

## 三十四、V14 通宵两阶段亿词级 RL 闭环：V11 Epoch 1 完跑与纯 V13 规范三层 `b300_ops` MXFP8 对照实证

[V14 完整两阶段闭环与配对盲测报告](03_countdown_ablation/profiling/2026-12-14-b300-deep-opt/V14_EPOCH1_AND_V13_MXFP8_LONG_RL.md) · [纯 V13 规范三层长程入口](03_countdown_ablation/canonical_colocate_loop.py) · [纯规范竞赛数学数据适配](03_countdown_ablation/canonical_math_data.py) · [Qwen3.5 规范检查点句柄](models/qwen35_35b_a3b/checkpoint.py)

在 8×B300 上连续全自动完成两阶段 **4.18 亿有效生成词（575 次 PPO 更新）** 竞赛数学 `R=4096` 长思维链 RL 实证与外部原生 `SGLang 0.5.21` BF16 全 1,072 题独立盲测（原 `.lab/state/v11_deepscaler_e1` 全程只读零修改，342 文件可读性门禁与 80 文件三层架构边界门禁均 0 违规）：
- **Stage 1（纯净 BF16 32K 最优装箱完跑 V11 Epoch 1 全 38,442 题，`35b-colocate-95he90gw`，`2h 0m 48s`）**：从 `u320` 续跑 36 轮 / 287 次 PPO 更新（`u320→u607`），本段有效生成 `2.10 亿` 词（全 Epoch 1 累计 **`3.69 亿`** 词），稳态训练吞吐 `108,538.4 in_tok/s`（`35.28 s/轮`）、e2e `32,177.6 valid tok/s`、`behavior_drift=0.01068`、NVML `SM 92.8% / 574.5 W / P90 846.8 W / 33.308 MJ (116.06 kJ/upd)`。
- **Stage 2（纯 V13 规范三层入口 + 泛化 `b300_ops` MXFP8 RNE 同起点对照，`v13-canonical-wa4b5fxg`，`2h 0m 55s`）**：经 Codex GPT-6.3 Astra Ultra 审定采用 Option B 同起点 36 轮 / **288 次 PPO 更新**（`u320→u608`）与 `--train-moe mxfp8` RNE，运行时断言 **`zero_legacy_modules_verified=true`**，Batch 41 首轮与 Stage 1 **逐比特一致**（`reward=0.61181640625`），本段有效生成 **`2.09 亿` 词**（全 Epoch 1 累计 **`3.67 亿`** 词）：
  - **稳态更快、更省电、288 步零漂移**：34 轮稳态训练输入吞吐达 **`112,171.3 in_tok/s`（`+3.35%`，峰 `115,912.2`）**，`train_s` 由 `35.28 → 34.37 s`（吻合路由专家占 40L `<6%` 下的阿姆达尔收益），`behavior_drift` 全程锁定 `0.01250–0.01428`（零爬升），NVML GPU P90 功耗 **`-50.28 W`（`846.8 → 796.5 W`）**，总能耗 **`32.648 MJ`（`-660.7 kJ / -1.98%`，`113.36 kJ/upd`）**，峰值显存 `240.16 GiB/GPU`；
  - **外部原生 `SGLang 0.5.21` BF16（`R=4096`）全 1,072 题盲测总表（严格分离 512 题同分布与 560 题外部竞赛）**：

| 检查点 | 训练精度 / 路径 | `DeepScaleR-val` (512) | `MATH-500` (500) | `AIME_2024` (30) | `AIME_2025` (30) | **External-560** |
|---|---|---:|---:|---:|---:|---:|
| **`Base`** | 原始权重 | `276/512 (53.91%)` | `417/500 (83.40%)` | `5/30 (16.67%)` | `4/30 (13.33%)` | `426/560 (76.07%)` |
| **V11 BF16 `u160`** | Legacy BF16 | `286/512 (55.86%)` | `428/500 (85.60%)` | `10/30 (33.33%)` | `9/30 (30.00%)` | `447/560 (79.82%)` |
| **V11 BF16 `u320`** | Legacy BF16（起点） | `319/512 (62.30%)` | `442/500 (88.40%)` | **`13/30 (43.33%)`** | `10/30 (33.33%)` | `465/560 (83.04%)` |
| **Stage 1 BF16 `u480`** | Legacy BF16 32K | `323/512 (63.09%)` | `445/500 (89.00%)` | `12/30 (40.00%)` | `8/30 (26.67%)` | `465/560 (83.04%)` |
| **Stage 1 BF16 `u607`** | Legacy BF16 32K (E1 终) | `333/512 (65.04%)` | `444/500 (88.80%)` | `10/30 (33.33%)` | `8/30 (26.67%)` | `462/560 (82.50%)` |
| **Stage 2 V13 MXFP8 `u480`** | **Pure V13 `b300_ops` MXFP8** | `321/512 (62.70%)` | `447/500 (89.40%)` | `10/30 (33.33%)` | **`11/30 (36.67%)`** | **`468/560 (83.57%)`** |
| **Stage 2 V13 MXFP8 `u608`** | **Pure V13 `b300_ops` MXFP8 (E1 终)** | **`337/512 (65.82%)`** | **`448/500 (89.60%)`** | `12/30 (40.00%)` | `8/30 (26.67%)` | **`468/560 (83.57%)`** |

### 全周期主线演进速查总表（V1 → V14）

| 版本 | 核心突破 | 关键实证指标 |
|---|---|---|
| **V1–V6 / V9** | B300 4+4 白盒极致压榨（`optim_b300`, `warp8/conv_l2`, `split2/4`, `NVFP4 IPC`, `DSMEM`, `multimem`, `ex2_bf16x2`, `direct AR`, `fast_verify`） | 微批步时 `719.50 → 363.53 ms (1.98×)`，较 `slime 0.4.0` 快 `38.18×–186.0×`（短微批固定开销主导）；能耗降 `45.4%` |
| **V8 / V8.1** | 全量 Countdown & GSM8K 端到端 RL 训模（外部 SGLang 复核） | Countdown `771/1024 (75.29%)`，GSM8K `1,237/1,319 (93.78%)` |
| **V10 (M0–M4)** | 单进程 8 卡同驻 `DP2×(TP4+EP4)` + 奇偶 ZeRO-1 + `FA4+FLA` 打包 + `W8A16 FP8` 解码 | 消除 23 GB 跨卡同步与 73% 训练空等，`W8A16` 40L 提速 `2.34×–2.50×`，`DeepScaleR` `R=2048` 稳跑 160 步零崩塌 |
| **V11 + V12** | 滚动补槽 `R=4096` + 自研 `sm_103a tcgen05` MXFP8 训练套核（`M4 2-CTA` + `UTMAREDG` 42.6 亿 BF16 0 差 + 77 寄存器融合 SwiGLU） | 路由层 E2E 击败生产 BF16 `1.50×–1.58×`、击败 DeepGEMM+FlashInfer `2.37×–2.64×`；8 卡 `r41` 压至 `32.59 s (109.6k in_tok/s)` |
| **V13** | 三层硬边界解耦：`b300_ops / rl_runtime / models/qwen35_35b_a3b`（AST+CUDA 静态门禁 + 8 族异构 MoE + Toy MoE + CUPTI 修 FLA 缓存） | 339/80 门禁 0 违规；`b300_ops` clean-room 独立编 7 `.so`；8 族模型余弦 `>=0.9977`；泛用层独立投影提速 `1.92×` |
| **V14** | Epoch 1 纯 BF16 完跑（`3.69 亿` 词）+ 纯 V13 规范三层 `b300_ops` MXFP8 同起点 `2.09 亿` 词长跑闭环 | `zero_legacy_modules_verified=true`；稳态训练 **`112.2k in_tok/s (+3.35%)`**，P90 功耗 **`-50.3 W`**，省电 `660.7 kJ`；SGLang 盲测 **`MATH-500 89.60%` / `DeepScaleR-val 65.82%` / `External-560 83.57%`**（全部打平/领先纯 BF16） |
