# transferable_llm_seq_opt

一个面向 LLM 推理优化序列研究的最小可运行 bench 项目骨架。

当前版本目标：

- 第一版先支持 NVIDIA 配置与本地冒烟验证
- 提供 baseline、single-action、pair-action、planning 的统一执行链路
- 提供可迁移到 SSH 远程硬件设备的执行入口
- 在没有真实模型和真实硬件后端时，支持 `mock` 模式完成流程验证

## 快速开始

```bash
cd transferable_llm_seq_opt
python3 -m src.scripts.run_env_snapshot --out outputs/env
python3 -m src.scripts.run_baseline \
  --hardware configs/hardware/nvidia_a100_80g.json \
  --workload configs/workloads/prefill_short_bs1.json \
  --prompt-set configs/prompts/short_prompts.jsonl \
  --warmup 1 \
  --repeat 2
```

## 运行模式

- `mock`：默认模式，用于验证实验流程、结果落盘、planner 逻辑
- `local`：本地执行模式，后续可接入真实 NVIDIA 推理实现
- `ssh`：通过 SSH 将命令下发到远程设备执行，适合连接实际硬件

## 当前实现边界

- 已实现统一配置读取、结果结构、基础 runner、baseline planner、闭环 planner 骨架
- 已实现 mock 性能模型，可跑通端到端流程
- 已实现 SSH 执行封装，但是否能真实连接取决于你本机 SSH 配置与目标设备可达性
- 真实模型加载、真实 fused attention / quantization 等具体平台实现仍需按你的实际栈补充

## 目录说明

- `configs/`：实验定义
- `outputs/`：实验输出
- `src/`：源码
- `data/`：中间数据和缓存

