# 八卡B300全特性白盒推理+训练+垂类Micro-RL主仓库

## 一、项目一句话终极目标

在48小时八卡B300独占窗口与长期独占八卡H200协同下，用约4,000至4,600行零工程外壳的纯白盒代码——4处约280行内联PTX配合`cutlass`4.6.2的CuTeDSL，完整跑通B卡与B300全部10项硬件新特性的推理引擎、全链路NVFP4训练框架与同机4+4常驻GRPO强化学习系统；在最新最强同构基座组合`Qwen/Qwen3.5-4B-Base`与`Qwen/Qwen3.5-35B-A3B-Base`及同架构`Qwen/Qwen3.6-35B-A3B`上完成`v0 -> v13`共14档严格单变量消融，使全链路NVFP4强化学习在社区公认基准`TinyZero Countdown`与`GSM8K`上的收敛准确率追平纯BF16基线，同时产出4张H200必物理OOM的346.61亿参数256专家MoE零卸载零重算闭环数据与容器内置`THUDM/slime`0.4.0双配置离线Trace资产包。

## 二、远端AI开工必读红线与仓库目录职责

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
