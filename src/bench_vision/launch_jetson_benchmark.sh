#!/usr/bin/env bash
set -euo pipefail

HOST="${JETSON_HOST:-<device-host>}"
USER_NAME="${JETSON_USER:-zyf}"
REMOTE_BASE="${JETSON_REMOTE_BASE:-/path/to}"
REMOTE_ASSETS="${JETSON_REMOTE_ASSETS:-/path/to/benchmark_assets}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_PROJECT_DIR="$REMOTE_BASE/transferable_llm_seq_opt"
LOCAL_OUTPUT_DIR="${1:-$LOCAL_ROOT/outputs/jetson_resnet50_remote_run}"
REMOTE_OUTPUT_DIR="$REMOTE_PROJECT_DIR/outputs/jetson_resnet50_remote_run"
DIRECT_PLANNER_MODE="${DIRECT_PLANNER_MODE:-mock_direct}"
AUGMENTED_PLANNER_MODE="${AUGMENTED_PLANNER_MODE:-mock_augmented}"
LLM_MODEL="${LLM_MODEL:-gpt-5}"
OPENAI_API_BASE="${OPENAI_API_BASE:-https://api.openai.com/v1/responses}"

echo "[1/6] 检查本地资源"
test -f "$LOCAL_ROOT/configs/vision_workloads/jetson_resnet50_cls_bs1.json"
test -f "$LOCAL_ROOT/configs/vision_actions/jetson_action_catalog.json"
test -f "$LOCAL_ROOT/src/bench_vision/jetson_single_model_benchmark.py"

if [[ "$DIRECT_PLANNER_MODE" == openai_direct || "$AUGMENTED_PLANNER_MODE" == openai_augmented ]]; then
  if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "错误: 当前启用了真实 LLM planner，但本机没有设置 OPENAI_API_KEY。"
    echo "请先执行: export OPENAI_API_KEY='你的API Key'"
    exit 1
  fi
fi

echo "[2/6] 提示需要准备的数据资源"
cat <<EOF
请确认以下资源已经准备好，否则远端实验无法真正开始：

1. ONNX 模型：
   $REMOTE_ASSETS/models/resnet50-v1-7.onnx

2. 小型验证集：
   $REMOTE_ASSETS/datasets/imagenette10-mini/val

3. 标签文件：
   $REMOTE_ASSETS/datasets/imagenette10-mini/labels.txt

如果这些资源目前只在本地，请先执行文档里的 scp 命令上传。
EOF

echo "[3/6] 同步代码到 Jetson"
ssh "$USER_NAME@$HOST" "mkdir -p '$REMOTE_BASE'"
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude 'outputs' \
  --exclude '*.pyc' \
  "$LOCAL_ROOT/" "$USER_NAME@$HOST:$REMOTE_PROJECT_DIR/"

echo "[4/6] 检查远端资源是否齐备"
ssh "$USER_NAME@$HOST" "bash -lc '
set -e
echo REMOTE_PROJECT_DIR=$REMOTE_PROJECT_DIR
echo REMOTE_ASSETS=$REMOTE_ASSETS
test -d \"$REMOTE_PROJECT_DIR\"
test -f \"$REMOTE_ASSETS/models/resnet50-v1-7.onnx\"
test -d \"$REMOTE_ASSETS/datasets/imagenette10-mini/val\"
test -f \"$REMOTE_ASSETS/datasets/imagenette10-mini/labels.txt\"
python3 --version
python3 - <<\"PY\"
import onnxruntime as ort
print(\"onnxruntime\", ort.__version__)
print(\"providers\", ort.get_available_providers())
PY
'"

echo "[5/6] 远端启动完整实验"
ssh "$USER_NAME@$HOST" "bash -lc '
set -e
cd \"$REMOTE_PROJECT_DIR\"
export OPENAI_API_KEY=\"${OPENAI_API_KEY:-}\"
python3 -m src.bench_vision.jetson_single_model_benchmark \
  --workload configs/vision_workloads/jetson_resnet50_cls_bs1.json \
  --action-catalog configs/vision_actions/jetson_action_catalog.json \
  --output-dir \"$REMOTE_OUTPUT_DIR\" \
  --budget 3 \
  --direct-planner-mode \"$DIRECT_PLANNER_MODE\" \
  --augmented-planner-mode \"$AUGMENTED_PLANNER_MODE\" \
  --llm-model \"$LLM_MODEL\" \
  --openai-api-base \"$OPENAI_API_BASE\"
'"

echo "[6/6] 拉回实验结果"
mkdir -p "$LOCAL_OUTPUT_DIR"
rsync -az "$USER_NAME@$HOST:$REMOTE_OUTPUT_DIR/" "$LOCAL_OUTPUT_DIR/"

echo
echo "实验已完成。"
echo "远端结果目录: $REMOTE_OUTPUT_DIR"
echo "本地结果目录:  $LOCAL_OUTPUT_DIR"
echo "关键汇总文件:"
echo "  $LOCAL_OUTPUT_DIR/summary/baseline.csv"
echo "  $LOCAL_OUTPUT_DIR/summary/single_action.csv"
echo "  $LOCAL_OUTPUT_DIR/summary/pair_action.csv"
echo "  $LOCAL_OUTPUT_DIR/summary/sequence_results.csv"
