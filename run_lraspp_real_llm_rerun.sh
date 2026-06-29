#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"

export OPENAI_API_KEY="${OPENAI_API_KEY:-YOUR_API_KEY}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://your-api-base.example/v1/chat/completions}"

BASE_OUT="outputs/jetson_v2_lraspp_mobilenet_two_workloads"
LOG="$BASE_OUT/real_llm_rerun.log"
mkdir -p "$BASE_OUT"
: > "$LOG"

run_one() {
  local workload_path="$1"
  local out_dir="$2"
  echo "=== START $(date '+%F %T') $workload_path -> $out_dir ===" | tee -a "$LOG"
  rm -rf "$out_dir"
  python3 -m src.bench_vision.jetson_single_model_benchmark \
    --workload "$workload_path" \
    --action-catalog configs/vision_actions/jetson_action_catalog_risky.json \
    --hardware-profile configs/hardware/hardware_profiles.jsonl \
    --output-dir "$out_dir" \
    --budget 0 \
    --pair-repeat 3 \
    --direct-planner-mode openai_direct \
    --augmented-planner-mode openai_augmented \
    --llm-model claude-haiku-4-5-20251001 \
    --openai-api-base "$OPENAI_API_BASE" \
    --openai-api-key "$OPENAI_API_KEY" \
    --planner-timeout-s 360 \
    --planner-connect-timeout-s 120 \
    --planner-max-retries 6 \
    --planner-retry-backoff-s 20 >> "$LOG" 2>&1
  echo "=== END $(date '+%F %T') $workload_path ===" | tee -a "$LOG"
}

run_one \
  configs/vision_workloads/jetson_lraspp_mobilenet_seg_bs1_risky_v2.json \
  outputs/jetson_v2_lraspp_mobilenet_two_workloads/single_stream

run_one \
  configs/vision_workloads/jetson_lraspp_mobilenet_seg_offline_bs1_risky_v2.json \
  outputs/jetson_v2_lraspp_mobilenet_two_workloads/offline
