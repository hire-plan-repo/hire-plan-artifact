# ICSE 风格论文提纲中文版草稿

本文档是给 `ICSE 2027 Research Track` 风格准备的中文提纲草稿，重点突出：

- benchmark 构建
- 可复现评测
- LLM 规划能力
- 异构硬件泛化

## 1. 论文暂定标题

### 中文题目候选

- 面向异构硬件模型层性能优化的 LLM 序列规划 Benchmark
- 用于评测 LLM 自动优化序列决策能力的跨硬件模型层 Benchmark
- 单优化证据是否帮助 LLM 做出更优的模型层优化序列决策

### 英文题目候选

- Benchmarking LLM-Guided Optimization Sequence Planning for Model-Level Performance Tuning across Heterogeneous Hardware
- Do Single-Optimization Performance Profiles Help LLMs Plan Better Optimization Sequences
- Towards Reproducible Evaluation of LLM-Based Optimization Sequence Planning at the Model Level

英文解释：

- `LLM-Guided`: LLM 引导的
- `Optimization Sequence Planning`: 优化序列规划
- `Heterogeneous Hardware`: 异构硬件
- `Reproducible Evaluation`: 可复现评测

## 2. 论文主张

建议主张写成 3 条。

### 主张 1

模型层性能优化在异构硬件上具有明显的序列性和平台依赖性，因此不能仅用单优化结果或固定规则替代真正的序列规划。

### 主张 2

通过把问题限制在“从预定义动作空间中选择优化序列”，可以把 LLM 的能力聚焦到规划问题上，从而构造出一个可控、可复现、可比较的 benchmark。

### 主张 3

向 LLM 提供单优化性能证据，可以显著提升其规划质量、合法率和稳定性，但提升幅度会随硬件、模型和任务类型变化。

## 3. Research Questions

### RQ1

相比 `No-Opt`、`Random-Seq`、`Best-Single` 和 `Greedy`，LLM 自动决定的优化序列能否带来显著的性能收益？

### RQ2

`LLM-Direct` 与 `LLM-Augmented` 相比，单优化性能证据是否能帮助 LLM 规划出更优的优化序列？

### RQ3

LLM 规划效果在不同硬件平台、不同模型规模和不同任务类型上是否稳定？

### RQ4

LLM 的收益主要来自哪里：

- 选对动作
- 排对顺序
- 规避无效或高风险动作

## 4. 论文结构建议

### 4.1 Introduction

建议写 4 段。

第一段：

- 讲模型层优化在部署侧越来越重要
- 讲异构硬件使经验规则不稳定

第二段：

- 讲 LLM 可能能做优化决策
- 但目前缺 benchmark，导致结论不可比

第三段：

- 讲你提出什么
- 一个 benchmark
- 两种信息条件下的 LLM 规划评测

第四段：

- 列贡献点

建议贡献点写成：

1. 提出首个面向异构硬件模型层优化序列规划的 benchmark。
2. 构建统一的数据模式、动作目录、执行框架和评测协议。
3. 系统比较 `LLM-Direct` 与 `LLM-Augmented`，揭示单优化性能证据对 LLM 规划质量的影响。
4. 总结跨平台、跨模型的经验结论与失败模式。

### 4.2 Problem Formulation

这一节定义：

- `workload`
- `hardware profile`
- `action catalog`
- `budgeted sequence planning`
- `legality constraints`
- `objective`

推荐公式化描述：

给定 workload `w`、硬件 `h`、动作集合 `A`、预算 `K`，规划器输出长度不超过 `K` 的动作序列 `s`，在满足精度约束和动作合法性的条件下，最大化主性能指标。

### 4.3 Benchmark Design

这一节重点写你的 benchmark 架构。

建议小节：

1. 数据模式
2. 动作空间与约束
3. 执行协议
4. prompt 设计
5. 评测指标

这里要明确强调：

- LLM 不生成代码
- LLM 只从预定义动作集合里选动作
- 这样才能 isolate the planning problem

英文解释：

- `isolate the planning problem`: 把规划问题单独抽离出来

### 4.4 Experimental Setup

建议小节：

1. 硬件平台
2. 模型与任务
3. baseline 方法
4. LLM 设置
5. 统计方法

这里要说明：

- 每个实验重复多少次
- 用中位数还是均值
- 是否做显著性检验

英文解释：

- `statistical significance`: 统计显著性
- `median`: 中位数
- `interquartile range`: 四分位距

### 4.5 Results

按 RQ 分 4 小节写。

每节先回答问题，再给图表，再解释原因。

### 4.6 Discussion

建议讨论：

- 单优化证据什么时候最有用
- 哪类硬件更依赖增强信息
- 哪些动作最常被错误组合
- LLM 是否只是学会了偏爱某个动作

### 4.7 Threats to Validity

必须单独成节。

建议分 4 类：

- `Construct Validity`: 你的指标是否真的代表规划质量
- `Internal Validity`: 结果是否受到测量噪声、实现细节影响
- `External Validity`: 是否能推广到别的模型或硬件
- `Conclusion Validity`: 统计结论是否稳健

## 5. 实验矩阵草稿

## 5.1 第一版 MVP

- 硬件平台：2 个
- workload：5 到 8 个
- 动作数：6 个
- 序列预算：3
- 重复次数：3 到 5

### 推荐硬件

- 华为开发板
- Jetson Nano

### 推荐 workload

- `squeezenet1.0-12`
- `resnet50-v1-7`
- `resnet101-v1-7`
- `vgg19-7`
- `deeplabv3_resnet50_bs1`
- `lraspp_mobilenet_bs16`

### 推荐方法

- `No-Opt`
- `Random-Seq`
- `Best-Single`
- `Greedy-Single`
- `LLM-Direct`
- `LLM-Augmented`

### 如果来得及，强烈建议补

- `Oracle-Search`

## 5.2 论文版建议规模

如果要更像 ICSE 正式长文，建议目标是：

- 硬件：3 到 5 个
- workload：20 到 30 个实例
- 动作：6 到 10 个
- 序列预算：3
- 对每个 workload 跑全部单动作
- 对每个 workload 跑全部合法二元组合
- 对每个 workload 跑主要方法的三步序列

## 6. 图表设计草稿

### 图 1：Benchmark 架构图

内容：

- workload registry
- action catalog
- planner
- sequence executor
- metrics collector
- result analyzer

目的：

- 让审稿人一眼看懂系统组成

### 图 2：Direct vs Augmented 工作流对比图

内容：

- Direct 只看描述
- Augmented 额外看单优化性能证据

目的：

- 强调唯一变量是信息条件不同

### 图 3：各方法平均 speedup 柱状图

横轴：

- `No-Opt`
- `Random-Seq`
- `Best-Single`
- `Greedy`
- `LLM-Direct`
- `LLM-Augmented`

纵轴：

- 相对 baseline 的 speedup

### 图 4：每个 workload 的 win/loss 散点图

横轴：

- `LLM-Direct` 提升

纵轴：

- `LLM-Augmented` 提升

目的：

- 看增强信息是否普遍更优

### 图 5：按硬件分组的箱线图

目的：

- 看不同平台上的稳定性和分布

### 图 6：动作位置热图

内容：

- 不同方法在第 1/2/3 步最常选哪些动作

目的：

- 看 LLM 是否只会偏爱某一个动作

### 图 7：序列轨迹图

内容：

- baseline -> step1 -> step2 -> step3 的性能变化

目的：

- 分析收益来自哪里

### 图 8：合法率 / 成功率 / 精度通过率对比图

目的：

- 强化软件工程式评测，而不只是性能表

## 7. 结果表设计草稿

### 表 1：硬件与 workload 总览

列建议：

- hardware
- model
- task
- scenario
- batch size
- primary metric
- accuracy metric

### 表 2：动作目录

列建议：

- action
- category
- preconditions
- conflicts
- quality risk

### 表 3：主结果表

列建议：

- method
- avg speedup over no-opt
- avg gain over best-single
- legal rate
- success rate
- accuracy pass rate

### 表 4：按硬件分组结果

列建议：

- hardware
- best baseline method
- best llm method
- avg improvement

### 表 5：按任务类型分组结果

列建议：

- task type
- direct
- augmented
- delta

## 8. 论文里最容易打动审稿人的结果点

建议重点追这几类结论：

1. `LLM-Augmented` 是否稳定优于 `LLM-Direct`
2. 是否经常优于 `Best-Single`
3. 哪些 workload 上序列优化收益最明显
4. 哪些硬件上动作交互更强
5. 哪些失败是因为精度约束，哪些是因为动作排序错误

## 9. 你后面可以直接用的英文句型

### 贡献句型

```text
We present a benchmark for evaluating LLM-guided optimization sequence planning at the model level across heterogeneous hardware platforms.
```

中文：

我们提出了一个 benchmark，用于评测 LLM 在异构硬件平台上进行模型层优化序列规划的能力。

### 设计句型

```text
Our benchmark isolates the planning problem by constraining the model to select from a predefined optimization action space.
```

中文：

我们的 benchmark 通过把模型限制在预定义动作空间中进行选择，从而把规划问题单独抽离出来。

### 结果句型

```text
Providing single-optimization performance profiles consistently improves planning quality, legality, and robustness.
```

中文：

提供单优化性能画像可以稳定提升规划质量、合法率和鲁棒性。

## 10. 现在最值得你优先补的数据

如果你接下来要往论文方向推进，优先级建议是：

1. 先补 workload schema
2. 再补全部单动作标准化表
3. 再补 pairwise 组合
4. 最后补三步序列主实验

不要反过来先大量堆 prompt 实验，因为没有标准 bench，后面很难写成 ICSE 风格的实证论文。
