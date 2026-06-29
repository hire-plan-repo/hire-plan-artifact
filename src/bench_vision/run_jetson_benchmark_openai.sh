#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

export DIRECT_PLANNER_MODE="${DIRECT_PLANNER_MODE:-openai_direct}"
export AUGMENTED_PLANNER_MODE="${AUGMENTED_PLANNER_MODE:-openai_augmented}"
export LLM_MODEL="${LLM_MODEL:-gpt-5}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://api.openai.com/v1/responses}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "错误: 未设置 OPENAI_API_KEY"
  echo "请先执行:"
  echo "  export OPENAI_API_KEY='你的API Key'"
  echo "如果你使用兼容 OpenAI 的第三方网关，也请设置:"
  echo "  export OPENAI_API_BASE='你的/v1/responses 地址'"
  exit 1
fi

OUTPUT_DIR="${1:-$ROOT_DIR/outputs/jetson_resnet50_remote_run_openai}"
bash "$ROOT_DIR/src/bench_vision/launch_jetson_benchmark.sh" "$OUTPUT_DIR"
