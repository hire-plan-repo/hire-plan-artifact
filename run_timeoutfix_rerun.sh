#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$ROOT_DIR"

export OPENAI_API_KEY="${OPENAI_API_KEY:-YOUR_API_KEY}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://your-api-base.example/v1/chat/completions}"

BASE_OUT="outputs/jetson_timeoutfix_rerun_20260514"
mkdir -p "$BASE_OUT"
LOG="$BASE_OUT/rerun.log"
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
    --planner-timeout-s 300 \
    --planner-connect-timeout-s 30 \
    --planner-max-retries 4 \
    --planner-retry-backoff-s 15 >> "$LOG" 2>&1
  echo "=== END $(date '+%F %T') $workload_path ===" | tee -a "$LOG"
}

run_one configs/vision_workloads/jetson_deeplabv3_plus_mobilenet_seg_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_deeplabv3_plus_mobilenet_seg_single_bs1
run_one configs/vision_workloads/jetson_deeplabv3_plus_mobilenet_seg_offline_bs4_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_deeplabv3_plus_mobilenet_seg_offline_bs4
run_one configs/vision_workloads/jetson_deeplabv3_resnet50_seg_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_deeplabv3_resnet50_seg_single_bs1
run_one configs/vision_workloads/jetson_deeplabv3_resnet50_seg_offline_bs4_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_deeplabv3_resnet50_seg_offline_bs4
run_one configs/vision_workloads/jetson_detr_resnet50_det_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_detr_resnet50_det_single_bs1
run_one configs/vision_workloads/jetson_fcn_resnet101_seg_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_fcn_resnet101_seg_single_bs1
run_one configs/vision_workloads/jetson_fcn_resnet101_seg_offline_bs4_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_fcn_resnet101_seg_offline_bs4
run_one configs/vision_workloads/jetson_fcn_resnet50_seg_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_fcn_resnet50_seg_single_bs1
run_one configs/vision_workloads/jetson_fcn_resnet50_seg_offline_bs4_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_fcn_resnet50_seg_offline_bs4
run_one configs/vision_workloads/jetson_mobilenetv2_cls_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_mobilenetv2_cls_single_bs1
run_one configs/vision_workloads/jetson_mobilenetv2_cls_offline_bs8_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_mobilenetv2_cls_offline_bs8
run_one configs/vision_workloads/jetson_yolov3_det_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_yolov3_det_single_bs1
run_one configs/vision_workloads/jetson_yolos_tiny_det_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_yolos_tiny_det_single_bs1
run_one configs/vision_workloads/jetson_yolos_small_300_det_bs1_risky_v2.json outputs/jetson_timeoutfix_rerun_20260514/jetson_yolos_small_300_det_single_bs1
