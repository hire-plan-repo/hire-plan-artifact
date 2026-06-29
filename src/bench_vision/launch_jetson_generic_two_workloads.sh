#!/usr/bin/env bash
set -euo pipefail

HOST="${JETSON_HOST:-<device-host>}"
USER_NAME="${JETSON_USER:-zyf}"
REMOTE_BASE="${JETSON_REMOTE_BASE:-/path/to}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_PROJECT_DIR="$REMOTE_BASE/transferable_llm_seq_opt"
SUITE_NAME="${SUITE_NAME:-jetson_generic_two_workloads}"
LOCAL_OUTPUT_DIR="${1:-$LOCAL_ROOT/outputs/$SUITE_NAME}"
REMOTE_OUTPUT_ROOT="${REMOTE_OUTPUT_ROOT:-$REMOTE_PROJECT_DIR/outputs/$SUITE_NAME}"
REMOTE_SINGLE_OUTPUT="$REMOTE_OUTPUT_ROOT/single_stream"
REMOTE_OFFLINE_OUTPUT="$REMOTE_OUTPUT_ROOT/offline"
REMOTE_MERGED_OUTPUT="$REMOTE_OUTPUT_ROOT/merged"
SINGLE_WORKLOAD_PATH="${SINGLE_WORKLOAD_PATH:-$REMOTE_PROJECT_DIR/configs/vision_workloads/jetson_resnet50_cls_bs1.json}"
OFFLINE_WORKLOAD_PATH="${OFFLINE_WORKLOAD_PATH:-$REMOTE_PROJECT_DIR/configs/vision_workloads/jetson_resnet50_cls_offline_bs8.json}"
DIRECT_PLANNER_MODE="${DIRECT_PLANNER_MODE:-openai_direct}"
AUGMENTED_PLANNER_MODE="${AUGMENTED_PLANNER_MODE:-openai_augmented}"
LLM_MODEL="${LLM_MODEL:-claude-haiku-4-5-20251001}"
OPENAI_API_BASE="${OPENAI_API_BASE:-https://your-api-base.example/v1/chat/completions}"

echo "[1/5] 检查本地项目"
test -f "$LOCAL_ROOT/src/bench_vision/run_two_workloads_jetson.py"
test -f "$LOCAL_ROOT/configs/vision_actions/jetson_action_catalog.json"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "错误: 未设置 OPENAI_API_KEY"
  exit 1
fi

echo "[2/5] 同步代码到 Jetson"
ssh "$USER_NAME@$HOST" "mkdir -p '$REMOTE_BASE'"
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude 'outputs' \
  --exclude '*.pyc' \
  "$LOCAL_ROOT/" "$USER_NAME@$HOST:$REMOTE_PROJECT_DIR/"

echo "[3/5] 远端检查两个 workload 资源"
ssh "$USER_NAME@$HOST" "bash -lc '
set -e
cd \"$REMOTE_PROJECT_DIR\"
python3 - <<\"PY\"
import json, os
from pathlib import Path
for workload_path_str in [\"$SINGLE_WORKLOAD_PATH\", \"$OFFLINE_WORKLOAD_PATH\"]:
    workload_path = Path(workload_path_str)
    workload = json.loads(workload_path.read_text(encoding=\"utf-8\"))
    required_keys = [\"model_path\", \"dataset_dir\", \"calibration_image_dir\"]
    optional_keys = [\"labels_path\", \"mask_dir\", \"label_dir\", \"annotation_path\"]
    for key in required_keys + optional_keys:
        value = workload.get(key)
        if value and not os.path.exists(value):
            raise SystemExit(f\"missing {key}: {value}\")
    print(\"workload ok:\", workload[\"workload_id\"])
PY
'"

echo "[4/5] 远端运行两个 workload"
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

echo "[5/5] 拉回结果"
mkdir -p "$LOCAL_OUTPUT_DIR"
rsync -az "$USER_NAME@$HOST:$REMOTE_OUTPUT_ROOT/" "$LOCAL_OUTPUT_DIR/"

echo "本地结果目录: $LOCAL_OUTPUT_DIR"
