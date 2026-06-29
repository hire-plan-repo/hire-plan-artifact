#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"

export OPENAI_API_KEY="${OPENAI_API_KEY:-YOUR_API_KEY}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://your-api-base.example/v1/chat/completions}"
export LLM_MODEL="${LLM_MODEL:-gpt-5}"

OUT_ROOT="$ROOT_DIR/outputs"
LOG_PATH="$OUT_ROOT/rk3588_main15_full_run.log"
MARKER_STEP1="$OUT_ROOT/rk3588_step1_deleted.ok"
MARKER_STEP2="$OUT_ROOT/rk3588_step2_started.ok"
MARKER_STEP3="$OUT_ROOT/rk3588_step3_checked.ok"

mkdir -p "$OUT_ROOT"

cleanup_old() {
  pkill -f "rk3588_single_model_benchmark|run_rk3588_registry_full_refresh|run_rk3588_oracle_and_repeats" || true
  rm -rf \
    "$OUT_ROOT/rk3588_main15_benchmark" \
    "$OUT_ROOT"/rk3588_v2_* \
    "$OUT_ROOT"/rk3588_*_onnx_smoke \
    "$OUT_ROOT/rk3588_workload_checks.jsonl" \
    "$OUT_ROOT/rk3588_workload_anomalies.jsonl" \
    "$LOG_PATH" \
    "$MARKER_STEP2" \
    "$MARKER_STEP3"
  echo "ok" > "$MARKER_STEP1"
}

start_full_run() {
  nohup python3 -m src.analysis.run_rk3588_registry_full_refresh \
    --registry configs/vision_workloads/rk3588_workload_registry_risky_v2_30workloads_main15_20260514.json \
    --action-catalog configs/vision_actions/rk3588_action_catalog_risky.json \
    --outputs-root outputs \
    --benchmark-output outputs/rk3588_main15_benchmark \
    --llm-model "$LLM_MODEL" \
    --openai-api-base "$OPENAI_API_BASE" \
    --openai-api-key "$OPENAI_API_KEY" \
    --budget 3 \
    --planner-timeout-s 300 \
    --planner-connect-timeout-s 30 \
    --planner-max-retries 4 \
    --planner-retry-backoff-s 15 \
    --oracle-budget-cap 4 \
    --pair-repeat 3 \
    --oracle-repeat 3 \
    --llm-repeat 3 \
    > "$LOG_PATH" 2>&1 < /dev/null &
  echo "started" > "$MARKER_STEP2"
}

check_started() {
  {
    echo "checked_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "log_exists=$(test -f "$LOG_PATH" && echo yes || echo no)"
    echo "proc_count=$(ps -eo cmd | grep -E 'run_rk3588_registry_full_refresh|rk3588_single_model_benchmark' | grep -v grep | wc -l)"
  } > "$MARKER_STEP3"
}

case "${1:-}" in
  cleanup)
    cleanup_old
    ;;
  start)
    start_full_run
    ;;
  check)
    check_started
    ;;
  all)
    cleanup_old
    start_full_run
    sleep 3
    check_started
    ;;
  *)
    echo "Usage: $0 {cleanup|start|check|all}" >&2
    exit 1
    ;;
esac
