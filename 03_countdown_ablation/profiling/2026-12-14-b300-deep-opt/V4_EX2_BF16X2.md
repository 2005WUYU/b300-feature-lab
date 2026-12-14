# V4 · B300独占`MUFU.EX2.BF16x2`打包指数指令与十大特性闭环

2026-12-14 UTC，基于主仓`760ede7`。NVIDIA B300 SXM6 AC，CUDA 13.0，PyTorch 2.13.0+cu130，目标`sm_103a`。

## 1. 问题假设与硬件定位

B300（`sm_103a`）相对早期Blackwell架构（`sm_100a`）不仅将每SM的`MUFU.EX2`吞吐翻倍至32-lane，还新增了**`sm_103a`独占的打包双路BF16指数指令`ex2.approx.ftz.bf16x2`（SASS：`MUFU.EX2.BF16x2`）**。此前[attention.cu](../../../01_kernels_cute_ptx/attention.cu)的`ex2`模式已启用512列TMEM、`UTCHMMA tmem[...]`左操作数驻留及标量`MUFU.EX2`（64条/行循环），但尚未发射`MUFU.EX2.BF16x2`。

## 2. 方案设计与试错记录

1. **模板与入口扩展**：将`attention.cu`的`bool native`重构为`int exp_mode`（`0`为FFMA多项式，`1`为标量`MUFU.EX2`，`2`为打包`MUFU.EX2.BF16x2`），新增`mode=3`（`--prefill-attention ex2_bf16x2`），在[b300_attention.py](../../../02_whitebox_engine/b300_attention.py)中保持`CASES`和`V0..V13`单变量消融表零破坏，默认路径仍为`sdpa`。
2. **试错1（因果掩码下界钳位精度坑）**：初期若将上三角屏蔽列钳位至`-126.0f`，在BF16下`2^-126`为正规最小正数而非零，导致因果上三角泄漏非零概率；改为钳位至`-128.0f`配合`.ftz`后缀后，`MUFU.EX2.BF16x2`严格刷零，40组边界测试全部实现上三角精确零泄漏。
3. **试错2（`verify_attention.py`模板签名兼容）**：`bool native`改为`int exp_mode`后，NVCC将模板总数从30个扩展至42个（增加12个`ex2_bf16x2`正式与诊断实例），同步更新[verify_attention.py](../../verify_attention.py)覆盖全部42个模板的SASS核验、FP64参考精度、未来词隔离和8项非法输入拒收。

## 3. SASS、寄存器与实机ABBA结果

编译产物`.lab/cache/attention.so`（`ptxas -v`与完整反汇编已归档至`.lab/exports/2026-12-14-v4-ex2-bf16x2/v4_ex2_bf16x2.tar.gz`）：
- **零溢出验证**：全部42个核函数均满足`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`，`0 HGMMA`，`0 DFMA/DADD/DMUL`；`D256_N256_r1_e2`仅占**45个寄存器**（多项式版需151个）。
- **SFU指令减半铁证**：`D256_N256_r1_e2`精确发射**`32× MUFU.EX2.BF16x2`**、`0× MUFU.EX2`、`32× UTCHMMA`（含`16× UTCHMMA tmem[`），`D256_N192_r1_e2`精确发射**`32× MUFU.EX2.BF16x2`**、`0× MUFU.EX2`、`28× UTCHMMA`（含`12× UTCHMMA tmem[`），二者均含`12× UTMALDG.4D`、`12× LDTM.x16`、`4× STTM.x8`，SFU发射槽精确压缩为标量`ex2`（`64× MUFU.EX2`）的一半。
- **全边界精度**：[verify_attention.py](../../verify_attention.py)通过全部40组`D∈{128,256}`、`T∈{2,127,128,129,141,173,192,193,255,256}`的紧凑与跨步GQA测试，`ex2_bf16x2`最坏相对L2为`0.002755`，最大概率绝对误差`0.001991`，最大行和误差`5.92e-8`，因果上三角全零。

GPU 0与GPU 6独立运行[test_ex2_bf16x2.py](../../../01_kernels_cute_ptx/tests/test_ex2_bf16x2.py)（32轮正逆序ABBA，8次CUDAGraph重放，单位微秒）：

|形状|SDPA|shared|tmem|ex2|ex2_bf16x2 (GPU0)|相对ex2|相对SDPA|ex2_bf16x2 rel_l2|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B8_T141|16.844|12.760|12.764|10.716|**10.700**|1.0015×|1.5742×|0.002630|
|B8_T192|17.900|12.814|12.758|10.728|**10.708**|1.0019×|1.6716×|0.002680|
|B8_T256|22.956|14.804|14.768|12.708|**12.666**|1.0033×|1.8124×|0.002729|
|B64_T173|32.436|41.436|41.378|34.584|34.828|0.9930×|0.9313×|0.002657|

（GPU 6同脚本测得`B8_T141` `10.596µs`（`1.0094×` vs `ex2`）、`B8_T192` `10.704µs`、`B8_T256` `12.576µs`、`B64_T173` `34.958µs`，趋势完全一致。）

## 4. 硬件微架构洞察（为何SFU减半仅换来0.2%~0.9%净提速）

白盒SASS对比揭示了关键根因：`ex2_bf16x2`将`MUFU.EX2`从64条压半为32条`MUFU.EX2.BF16x2`，但因输出行和仍按FP32累加，需将BF16x2解包并对输入做`fmaxf(fmaf(...), -128.0f)`，使`FFMA`从9条增至73条。在B300上32-lane标量`MUFU.EX2`已将SFU吞吐翻倍，低波次`B=8`下`ex2_bf16x2`仅小幅快于`ex2`（`0.2%~0.9%`，相对SDPA快`1.57×~1.81×`），而在高波次`B=64`（1,024块占满148 SM）时轻微慢`0.7%`。这一实证准确刻画了B300上`MUFU.EX2.BF16x2`的真实收益边界：只有当归约链也保持`BF16x2/HADD2`时才能完全释放其2× SFU吞吐。
