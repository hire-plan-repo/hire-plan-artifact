# seed_v1 数据说明

这个目录存的是基于你当前聊天里那张原始大表手工整理出的第一版 seed 数据。

文件包括：

- [baseline.csv](/path/to/transferable_llm_seq_opt/data/seed_v1/baseline.csv)
- [single_action_results.csv](/path/to/transferable_llm_seq_opt/data/seed_v1/single_action_results.csv)

## 1. 这版 seed 数据的定位

这不是最终论文数据，也不是完整 benchmark 数据，而是：

- 第一版可提交的结构化 seed
- 可直接用于 prompt 构造
- 可直接用于 `Best-Single` baseline
- 可直接作为后续 pairwise / sequence bench 的输入底座

## 2. 当前已纳入的 workload

### 华为开发板

- `densenet-12`
- `squeezenet1.0-12`
- `mobilenetv2-12`
- `vgg19-7`
- `resnet50-v1-7`
- `resnet101-v1-7`
- `deeplabv3_resnet50_bs1`
- `lraspp_mobilenet_bs16`
- `fcn_resnet101_bs1`
- `fcn-resnet50-12_bs1`

### Jetson Nano

- `densenet-12`
- `resnet101-v1-7`
- `resnet50-v1-7`
- `vgg19-7`

## 3. 为什么没有把所有 nano 行都先放进来

你原始表里的 nano 数据其实有两种来源格式：

- 一种是比较完整的分类模型表
- 一种是更简化的分割模型表

为了先保证字段一致、动作命名一致、行语义一致，我这版 seed_v1 先优先纳入字段更完整、动作更完整的一组 nano 数据。

如果你愿意，下一步可以继续补：

- `nano_deeplabv3_resnet50`
- `nano_fcn_resnet50`
- `nano_fcn_resnet101`
- `nano_lraspp_mobilenet`

## 4. 这版数据的几个注意点

### 精度字段

- 华为开发板分类模型原始值大多已经是小数，例如 `0.715`
- nano 分类模型原始值看起来是百分数，例如 `71.6`
- 这里统一把 nano 分类精度手工归一成了小数，例如 `0.716`

### scenario 字段

因为原始大表同一行同时提供了单流和离线指标，所以这版 seed 暂时用了：

- `single_and_offline`

后面真正做 benchmark 时，建议你把一个 workload 拆成两个实例：

- `single_stream`
- `offline`

这样更符合严格 benchmark 设计。

### quality_pass 字段

这版是 seed 级人工标注，原则是：

- 明显精度异常或测试未完成的，记为 `false`
- 能看出与参考精度差距明显超预算的，记为 `false`
- 其余先按 `true` 存，后面建议用统一脚本重新计算

也就是说，`quality_pass` 在这版里可以当先验标签，但不要当最终论文结论。

## 5. 接下来最值得做的两件事

1. 把这版 seed 数据再拆成真正的 `single_stream workload` 和 `offline workload`
2. 基于这版 seed 继续补 `pair_action_results.csv` 和真实 `sequence_results.jsonl`

## 6. 和模板文件的关系

如果你只是想看字段设计，优先看：

- [baseline.csv](/path/to/transferable_llm_seq_opt/data/templates/baseline.csv)
- [single_action_results.csv](/path/to/transferable_llm_seq_opt/data/templates/single_action_results.csv)
- [pair_action_results.csv](/path/to/transferable_llm_seq_opt/data/templates/pair_action_results.csv)
- [sequence_results.jsonl](/path/to/transferable_llm_seq_opt/data/templates/sequence_results.jsonl)

如果你想直接开始接 bench 或 prompt，优先看这个目录下的 seed 文件。
