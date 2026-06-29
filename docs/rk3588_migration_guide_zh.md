# RK3588 平台迁移说明

本文档说明如何把当前 Jetson 视觉 benchmark 扩展到 RK3588 平台，并保持实验设计对齐。

## 对齐目标

- workload 集合对齐
- 模型集合对齐
- 指标口径对齐
- 动作空间对齐
- planner / LLM 配置对齐
- 输出目录和 summary/raw 结构对齐

注意：

- 不要求数值与 Jetson 一致
- 要求实验流程、结构和结论口径可对照

## 当前新增内容

- `src/bench_vision/rk3588_single_model_benchmark.py`
  - RK3588 专用 runner
  - 复用 Jetson 的结果 schema、planner、quality 校验和 sequence 语义
  - 已改为 RK3588 资源监控语义
  - 已显式区分 `onnxruntime` 和 `rknn` backend
- `configs/vision_actions/rk3588_action_catalog_risky.json`
  - 与 Jetson 保持相同 `action_id`
  - 用 RK3588 / RKNN 语义解释动作
- `src/analysis/generate_rk3588_workloads.py`
  - 从 Jetson 30-workload registry 自动生成 RK3588 workload 和 registry
- `src/analysis/run_rk3588_registry_full_refresh.py`
- `src/analysis/run_rk3588_oracle_and_repeats.py`

## 当前能力边界

当前版本已经支持：

- 在项目层面完成 RK3588 平台迁移骨架
- 自动生成 RK3588 workload 配置
- 沿用统一的 baseline / single_action / pair_action / llm_direct / llm_augmented 输出结构
- 在 `model_path=.onnx` 且板上具备可用 `onnxruntime` 时尝试走 ONNX Runtime 路径

当前版本尚未完成：

- RKNN Lite 真正执行链
- `.onnx -> .rknn` 转换流水线
- 板上 `rknnlite` Python 环境与真实模型资产部署

因此：

- 现在可以完成“项目迁移”和“实验定义对齐”
- 要完成“RK3588 真机全量实跑”，还需要补齐 RKNN 运行环境

## 生成 RK3588 workload

在项目根目录运行：

```bash
python3 -m src.analysis.generate_rk3588_workloads \
  --assets-root /path/to/benchmark_assets \
  --model-ext .rknn \
  --platform-name rk3588_firefly
```

如果先想用 ONNX 路径做冒烟验证：

```bash
python3 -m src.analysis.generate_rk3588_workloads \
  --assets-root /path/to/benchmark_assets \
  --model-ext .onnx \
  --platform-name rk3588_firefly
```

## 运行入口

单 workload：

```bash
python3 -m src.bench_vision.rk3588_single_model_benchmark \
  --workload configs/vision_workloads/rk3588_mobilenetv2_cls_bs1_risky_v2.json \
  --action-catalog configs/vision_actions/rk3588_action_catalog_risky.json \
  --output-dir outputs/rk3588_mobilenetv2_two_workloads/single_stream
```

全 registry：

```bash
python3 -m src.analysis.run_rk3588_registry_full_refresh \
  --registry configs/vision_workloads/rk3588_workload_registry_risky_v2_30workloads_main15_20260514.json \
  --action-catalog configs/vision_actions/rk3588_action_catalog_risky.json \
  --outputs-root outputs \
  --benchmark-output outputs/rk3588_main15_benchmark \
  --llm-model gpt-5
```

## 真机跑通前还要补的内容

板上至少需要确认：

- `python3`
- `numpy`
- `opencv-python` 或系统 `cv2`
- `rknnlite`
- 对应模型 `.rknn`
- 数据集和标签目录

推荐后续顺序：

1. 先在 RK3588 上装齐 Python 依赖
2. 先拿 2 到 4 个 workload 做最小冒烟
3. 确认 raw/summary 输出结构正确
4. 再扩到 30 workload 全量
