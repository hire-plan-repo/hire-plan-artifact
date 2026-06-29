# Bench 数据模板说明

这份说明文档对应 4 个标准模板文件：

- `data/templates/baseline.csv`
- `data/templates/single_action_results.csv`
- `data/templates/workloads.jsonl`
- `data/templates/action_catalog.json`

后续 sequence bench 直接相关的补充模板：

- `data/templates/pair_action_results.csv`
- `data/templates/sequence_results.jsonl`

## 1. 这 4 个文件分别管什么

### `baseline.csv`

用途：

- 存每个 workload 在某个硬件上的无优化结果
- 作为 `No-Opt` baseline
- 作为后续 speedup 计算的参照

英文解释：

- `baseline`: 基线，也就是不做任何优化时的标准参考结果
- `primary_metric`: 主指标，是这个 workload 评判好坏时最重要的指标

### `single_action_results.csv`

用途：

- 存每个 workload 上每个单优化动作独立执行后的结果
- 用于 `Best-Single`
- 用于 `LLM-Augmented` prompt
- 用于分析哪个动作最常成为强先验

英文解释：

- `single action`: 单优化动作
- `quality_pass`: 是否通过精度约束
- `legal`: 从规则上是否允许该动作在该 workload 上执行

### `workloads.jsonl`

用途：

- 定义 benchmark item
- 把“模型名”升级成“可重复的 workload 实例”
- 告诉 planner 目标、场景和允许动作集合

英文解释：

- `workload`: 工作负载，可以理解为一个标准化测试实例
- `scenario`: 场景，比如 `single_stream` 或 `offline`
- `preferred_direction`: 指标优化方向，通常是 `maximize`

### `action_catalog.json`

用途：

- 统一动作空间
- 定义动作语义、前置条件、冲突关系、风险等级
- 作为 planner 的合法性约束来源

英文解释：

- `preconditions`: 前置条件
- `conflicts`: 冲突动作
- `quality_risk`: 精度风险
- `repeatable`: 是否允许重复执行

## 2. 你原始大表到标准模板的映射

| 原始列 | 新模板字段 | 说明 |
|---|---|---|
| 平台 | `platform_name`, `hardware_id` | 中文展示名和规范 ID 分开存 |
| 模型名称 | `model_name` | 尽量保持原始名称 |
| 参数规模 | `parameter_scale` | 保留原字段，便于论文表格展示 |
| 优化手段 | `baseline_action` 或 `action_id` | baseline 用 `no_opt`，单优化用标准动作 ID |
| 量化类型 | `quantization_type` | 如 `none`, `mixed_fp16_fp32` |
| 模型精度 | `accuracy_value` | 分类可填 top1，分割可填 mIoU |
| 英伟达板子上的精度 | `nvidia_reference_accuracy` | 作为参考精度 |
| 准确率损失（%） | `accuracy_drop_pct` | 建议统一为相对损失百分比 |
| 单流吞吐量 | `single_fps` | 单流主吞吐指标 |
| 单流时延 | `single_p90_ms` | 单流时延辅助指标 |
| 离线吞吐量 | `offline_fps` | 离线主吞吐指标 |
| 离线时延 | `offline_p99_ms` | 离线时延辅助指标 |
| 内存占用 | `memory_mb` | 单位尽量统一为 MB |
| CPU 占用 | `cpu_util_pct` | 百分比 |
| NPU 占用 | `accelerator_util_pct` | 不要把 NPU/GPU 分开命名，统一成 accelerator |
| 功耗 | `power_w` | 单位 W |
| 单流能效比 | `single_fps_per_w` | 直接保留 |
| 离线能效比 | `offline_fps_per_w` | 直接保留 |
| 温度 | `temperature_c` | 单位摄氏度 |

## 3. 建议补充的列

虽然原始表没有，但建议你后续补这些字段：

- `repeat`: 第几次重复实验
- `aggregation`: 聚合方式，比如 `median`
- `legal`: 是否满足动作约束
- `success`: 是否执行成功
- `quality_pass`: 是否满足精度预算
- `source_type`: 数据来源，比如 `baseline`, `single_action`, `sequence`

## 4. 关于 workload_id 的命名规范

建议统一用：

```text
<platform>_<model>_<task>_<scenario>_bs<batch>
```

例如：

- `huawei_resnet50_cls_single_bs1`
- `huawei_lraspp_seg_offline_bs16`
- `nano_vgg19_cls_single_bs1`

这样有几个好处：

- 文件名排序更整齐
- 结果表更容易 join
- 论文里截图也清楚

## 5. 关于动作 ID 的命名规范

动作 ID 尽量固定为英文 snake_case：

- `mixed_precision`
- `operator_fusion`
- `memory_reuse`
- `single_stream_tuning`
- `small_channel_opt`
- `buffer_optimization`

这样做是为了：

- prompt 稳定
- 代码里字段稳定
- 后续做统计脚本时少踩坑

## 6. 这 4 个模板在后续实验里的角色

它们和你的 bench 流程对应关系如下：

1. `workloads.jsonl`：定义要测什么
2. `action_catalog.json`：定义能选什么
3. `baseline.csv`：定义零优化起点
4. `single_action_results.csv`：定义单动作先验

后面你要新增的真正关键文件会是：

- `pair_action_results.csv`
- `sequence_results.jsonl`
- `planner_outputs.jsonl`

也就是说，当前这 4 个模板主要解决的是：

- benchmark 输入标准化
- prompt 证据标准化
- baseline 可复用化

## 7. 给你一个最实用的填表顺序

建议你先这样填：

1. 先把所有 baseline 行抽到 `baseline.csv`
2. 再把所有非 baseline 行抽到 `single_action_results.csv`
3. 再根据唯一的 `workload_id` 去生成 `workloads.jsonl`
4. 最后统一动作名，完善 `action_catalog.json`

这样工作量最小，也最不容易填乱。
