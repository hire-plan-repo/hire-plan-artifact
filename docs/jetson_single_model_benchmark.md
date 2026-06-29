# Jetson 单模型全流程 Benchmark

这份文档对应你的第一阶段目标：

- 先只用一块英伟达开发板
- 先只跑一个模型
- 先把 `baseline -> single-action -> pair-action -> LLM sequence` 的全流程跑通
- 指标对齐你论文里那张单板实验表

当前默认选择的是：

- 板子：一台可通过 SSH 访问的 Jetson 设备
- 模型：`resnet50-v1-7`
- 任务：`classification`
- 场景：`single_stream`
- batch size：`1`

这样选的原因很简单：

- `ResNet50` 是中等规模经典基线，论文里最好解释
- 它比 `VGG19` 更稳，比分割模型更容易先闭环
- 这块 8GB Jetson 跑它的风险低，指标也比较完整

## 1. 这套脚本会产出什么

脚本入口：

```bash
python3 -m src.bench_vision.jetson_single_model_benchmark \
  --workload configs/vision_workloads/jetson_resnet50_cls_bs1.json \
  --action-catalog configs/vision_actions/jetson_action_catalog.json \
  --output-dir outputs/jetson_resnet50_full \
  --budget 3
```

输出目录结构：

```text
outputs/jetson_resnet50_full/
  manifest.json
  raw/
    baseline.jsonl
    single_action.jsonl
    pair_action.jsonl
    sequence_results.jsonl
  summary/
    baseline.csv
    single_action.csv
    pair_action.csv
    sequence_results.csv
  planning/
    baseline_plans.json
    llm_direct_plan.json
    llm_augmented_plan.json
  tegrastats/
    *.log
```

## 2. 数据字段如何对应你的论文指标

你关心的字段已经直接写进结果表：

- `platform`
- `model_name`
- `parameter_scale`
- `action`
- `quantization_type`
- `accuracy_value`
- `nvidia_reference_accuracy`
- `accuracy_drop_pct`
- `single_fps`
- `single_p90_ms`
- `memory_mb`
- `cpu_util_pct`
- `accelerator_util_pct`
- `power_w`
- `single_fps_per_w`
- `temperature_c`

如果你后面想扩到 `offline`，可以在同一套框架里再加：

- `offline_fps`
- `offline_p99_ms`

## 3. 建议的第一阶段实验顺序

### 第一步：准备板上资源

你需要先在 Jetson 上准备：

- ONNX 模型
- 小型验证数据集
- 标签文件

建议目录：

```text
/path/to/benchmark_assets/
  models/
    resnet50-v1-7.onnx
  datasets/
    imagenet100-mini/
      labels.txt
      val/
        0_classname/*.jpg
        1_classname/*.jpg
```

这里不要求一开始就放完整 ImageNet。

第一版建议：

- 先放 `100` 类的小验证集
- 每类 `5` 到 `20` 张图
- 先把流程跑通

如果你现在设备上还没有这些资源，最简单的做法是：

1. 在电脑上准备好 `resnet50-v1-7.onnx`
2. 准备一个小型验证集目录
3. 用 `scp` 传到设备：

```bash
scp -r ./benchmark_assets <device-user>@<device-host>:/path/to/
```

传完以后，保证设备上存在：

- `/path/to/benchmark_assets/models/resnet50-v1-7.onnx`
- `/path/to/benchmark_assets/datasets/imagenet100-mini/val`

## 4. 六个动作在 Jetson 上怎么理解

这六个动作不是“改模型结构”，而是“同一个模型在部署层的不同运行策略”。

### `mixed_precision`

- 优先使用 TensorRT EP
- 开启 `FP16`

### `operator_fusion`

- 提高 ONNX Runtime 图优化等级

### `memory_reuse`

- 开启 arena 和 memory pattern

### `single_stream_tuning`

- 限制线程数
- 使用顺序执行模式
- 针对 batch=1 低时延优化

### `small_channel_opt`

- 在轻量 CNN 上优先选择 CUDA EP
- 避开可能对小模型不划算的 TensorRT 路径

### `buffer_optimization`

- 复用输入缓冲区
- 降低重复分配开销

## 5. LLM 要怎么配置

你这个项目里，LLM 不应该放在板子上跑。

正确架构是：

- 电脑上调用 LLM planner
- 板子只负责执行和测量

### 推荐配置

环境变量：

```bash
export OPENAI_API_KEY=你的key
```

如果你用的是兼容 OpenAI 的第三方网关，还要额外设置：

```bash
export OPENAI_API_BASE="https://你的域名/v1/responses"
```

`LLM-Direct`：

```bash
python3 -m src.bench_vision.jetson_single_model_benchmark \
  --workload configs/vision_workloads/jetson_resnet50_cls_bs1.json \
  --action-catalog configs/vision_actions/jetson_action_catalog.json \
  --output-dir outputs/jetson_resnet50_full_openai \
  --direct-planner-mode openai_direct \
  --augmented-planner-mode openai_augmented \
  --llm-model gpt-5
```

如果你是从本机一键发起并让 Jetson 真正执行，推荐直接用：

```bash
cd /path/to/transferable_llm_seq_opt
export OPENAI_API_KEY="你的API Key"
export OPENAI_API_BASE="https://api.openai.com/v1/responses"
bash src/bench_vision/run_jetson_benchmark_openai.sh
```

如果你使用第三方兼容接口，例如某个网关把 OpenAI 格式代理出来，则只需要把 `OPENAI_API_BASE` 改成它的 `/v1/responses` 地址。

### 为什么推荐 `gpt-5`

- 它更适合做结构化规划
- 你这里只需要返回动作序列 JSON
- 不需要它生成代码

### prompt 输入内容

脚本里已经自动组织这些信息：

- 硬件画像
- workload 描述
- 合法动作集
- baseline 结果
- 单动作性能证据

其中：

- `LLM-Direct` 不含单动作证据
- `LLM-Augmented` 含单动作证据

## 6. 你真正要做的实验

对于这个单模型第一版，建议完整跑下面五类：

### A. baseline

目的：

- 给出无优化基线
- 给出参考精度

### B. single-action

6 个动作分别单独跑：

- `mixed_precision`
- `operator_fusion`
- `memory_reuse`
- `single_stream_tuning`
- `small_channel_opt`
- `buffer_optimization`

目的：

- 构造 `Best-Single`
- 构造 `LLM-Augmented` 的证据输入
- 分析哪些动作在 Jetson 上最有效

### C. pair-action

对所有合法二元组合跑 `repeat=3`

目的：

- 观察动作交互
- 看最强单动作和第二个动作是否有协同
- 为后面解释 LLM 收益来源提供证据

### D. sequence planning

脚本现在会自动跑 6 类 planner：

- `No-Opt`
- `Random-Seq`
- `Best-Single`
- `Greedy`
- `LLM-Direct`
- `LLM-Augmented`

其中：

- `No-Opt / Random-Seq / Best-Single / Greedy` 不依赖外部 LLM
- `LLM-Direct / LLM-Augmented` 可以先用 mock 模式跑通，再切 OpenAI 真规划

### E. planner 日志

你后面写论文时，还要保留：

- planner 输出的原始序列
- planner 延迟
- planner token 用量
- 非法序列说明

这些字段现在也已经写进了结果结构。

## 7. 论文里这个单模型能回答什么

这个单模型实验可以回答：

- 在 Jetson 上最有效的单动作是什么
- 两个动作是否存在明显协同或冲突
- `LLM-Augmented` 是否比 `LLM-Direct` 更稳
- LLM 收益是来自动作选择还是动作顺序

但它还不能单独支撑整篇论文。

它的定位应该是：

- 第一阶段可运行验证
- benchmark 执行器原型
- 后续扩展到华为板 / 瑞芯微板的模板

## 8. 你下一步应该怎么做

最推荐的顺序：

1. 先准备一个 `resnet50-v1-7.onnx`
2. 先准备一个小型验证集目录
3. 先登录板子确认 `onnxruntime` 能加载模型
4. 先用 `mock_direct + mock_augmented` 跑通整条链
5. 确认结果 CSV 字段符合你的论文表头
6. 再打开 OpenAI planner，切成 `openai_direct + openai_augmented`
7. 跑真 LLM 版本

## 9. 如果你要扩展到第二个模型

下一步建议顺序：

1. `mobilenetv2-12`
2. `squeezenet1.0-12`
3. `deeplabv3_resnet50`

原因是：

- 先补一个轻量分类模型
- 再补一个更偏小通道的分类模型
- 最后再补分割模型

这样你的 action interaction 解释会更完整。
