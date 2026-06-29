#!/usr/bin/env bash
set -euo pipefail

HOST="${JETSON_HOST:-<device-host>}"
USER_NAME="${JETSON_USER:-zyf}"
REMOTE_BASE="${JETSON_REMOTE_BASE:-/path/to}"
REMOTE_ASSETS="${JETSON_REMOTE_ASSETS:-/path/to/benchmark_assets}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_PROJECT_DIR="$REMOTE_BASE/transferable_llm_seq_opt"
LOCAL_OUTPUT_DIR="${1:-$LOCAL_ROOT/outputs/jetson_resnet50_two_workloads}"
REMOTE_OUTPUT_ROOT="$REMOTE_PROJECT_DIR/outputs/jetson_resnet50_two_workloads"
REMOTE_SINGLE_OUTPUT="$REMOTE_OUTPUT_ROOT/single_stream"
REMOTE_OFFLINE_OUTPUT="$REMOTE_OUTPUT_ROOT/offline"
REMOTE_MERGED_OUTPUT="$REMOTE_OUTPUT_ROOT/merged"
SINGLE_WORKLOAD_PATH="${SINGLE_WORKLOAD_PATH:-$REMOTE_PROJECT_DIR/configs/vision_workloads/jetson_resnet50_cls_bs1.json}"
OFFLINE_WORKLOAD_PATH="${OFFLINE_WORKLOAD_PATH:-$REMOTE_PROJECT_DIR/configs/vision_workloads/jetson_resnet50_cls_offline_bs8.json}"
DIRECT_PLANNER_MODE="${DIRECT_PLANNER_MODE:-openai_direct}"
AUGMENTED_PLANNER_MODE="${AUGMENTED_PLANNER_MODE:-openai_augmented}"
LLM_MODEL="${LLM_MODEL:-claude-haiku-4-5-20251001}"
OPENAI_API_BASE="${OPENAI_API_BASE:-https://your-api-base.example/v1/chat/completions}"

echo "[1/6] 检查本地资源"
test -f "$LOCAL_ROOT/configs/vision_actions/jetson_action_catalog.json"
test -f "$LOCAL_ROOT/src/bench_vision/run_two_workloads_jetson.py"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "错误: 未设置 OPENAI_API_KEY"
  exit 1
fi

echo "[2/6] 检查远端数据资源"
cat <<EOF
需要确保远端存在：
1. $REMOTE_ASSETS/models/resnet50-v1-7.onnx
2. $REMOTE_ASSETS/datasets/imagenette10-mini/val
3. $REMOTE_ASSETS/datasets/imagenette10-mini/labels.txt
EOF

echo "[3/6] 同步代码到 Jetson"
ssh "$USER_NAME@$HOST" "mkdir -p '$REMOTE_BASE'"
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude 'outputs' \
  --exclude '*.pyc' \
  "$LOCAL_ROOT/" "$USER_NAME@$HOST:$REMOTE_PROJECT_DIR/"

echo "[4/6] 远端前置检查"
ssh "$USER_NAME@$HOST" "bash -lc '
set -e
test -f \"$REMOTE_ASSETS/models/resnet50-v1-7.onnx\"
test -d \"$REMOTE_ASSETS/datasets/imagenette10-mini/val\"
test -f \"$REMOTE_ASSETS/datasets/imagenette10-mini/labels.txt\"
cd \"$REMOTE_PROJECT_DIR\"
python3 --version
'"

echo "[5/6] 远端运行两个 workload 并合并"
ssh "$USER_NAME@$HOST" "bash -lc '
set -e
cd \"$REMOTE_PROJECT_DIR\"
rm -rf \"$REMOTE_OUTPUT_ROOT\"
export OPENAI_API_KEY=\"${OPENAI_API_KEY:-}\"
python3 -m src.bench_vision.run_two_workloads_jetson \
  --root-dir \"$REMOTE_PROJECT_DIR\" \
  --single-workload \"$SINGLE_WORKLOAD_PATH\" \
  --offline-workload \"$OFFLINE_WORKLOAD_PATH\" \
  --single-output \"$REMOTE_SINGLE_OUTPUT\" \
  --offline-output \"$REMOTE_OFFLINE_OUTPUT\" \
  --merged-output \"$REMOTE_MERGED_OUTPUT\" \
  --llm-model \"$LLM_MODEL\" \
  --openai-api-base \"$OPENAI_API_BASE\" \
  --openai-api-key \"$OPENAI_API_KEY\" \
  --direct-planner-mode \"$DIRECT_PLANNER_MODE\" \
  --augmented-planner-mode \"$AUGMENTED_PLANNER_MODE\"
'"

echo "[6/6] 拉回结果"
mkdir -p "$LOCAL_OUTPUT_DIR"
rsync -az "$USER_NAME@$HOST:$REMOTE_OUTPUT_ROOT/" "$LOCAL_OUTPUT_DIR/"

echo
echo "两个 workload 实验已完成。"
echo "本地目录: $LOCAL_OUTPUT_DIR"
echo "合并汇总目录: $LOCAL_OUTPUT_DIR/merged/summary"
