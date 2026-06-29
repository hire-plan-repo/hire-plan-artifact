from __future__ import annotations

import json
import os

from src.bench_vision.jetson_single_model_benchmark import (
    LLMPlanner,
    legal_actions_for_workload,
    load_action_specs,
    load_json,
)


def main() -> None:
    workload = load_json("configs/vision_workloads/jetson_lraspp_mobilenet_seg_bs1_risky_v2.json")
    action_catalog = load_json("configs/vision_actions/jetson_action_catalog_risky.json")
    action_specs = load_action_specs("configs/vision_actions/jetson_action_catalog_risky.json")
    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)

    baseline = {
        "single_fps": 0.0,
        "single_p90_ms": 0.0,
        "power_w": 0.0,
        "accuracy_value": 0.0,
    }
    single_rows = [
        {
            "action": action["action_id"],
            "single_fps": 0.0,
            "single_p90_ms": 0.0,
            "power_w": 0.0,
            "accuracy_drop_pct": 0.0,
            "quality_pass": True,
        }
        for action in legal_actions
    ]
    pair_rows = []

    hardware = None
    with open("configs/hardware/hardware_profiles.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("hardware_id") == "nvidia_devboard":
                hardware = item
                break
    if hardware is None:
        raise RuntimeError("could not find nvidia_devboard profile")

    results = {}
    for mode in ["openai_direct", "openai_augmented", "openai_hire_plan"]:
        planner = LLMPlanner(
            planner_mode=mode,
            budget=0,
            model_name="claude-haiku-4-5-20251001",
            api_base=os.environ.get("OPENAI_API_BASE", "https://your-api-base.example/v1/chat/completions"),
            api_key=os.environ.get("OPENAI_API_KEY", "YOUR_API_KEY"),
            request_timeout_s=360,
            max_retries=3,
            retry_backoff_s=10,
            connect_timeout_s=120,
        )
        try:
            plan = planner.plan(workload, hardware, legal_actions, baseline, single_rows, pair_rows, action_specs)
            results[mode] = {
                "ok": True,
                "sequence": plan.get("sequence", []),
                "reason": plan.get("reason", ""),
                "planner_tokens": plan.get("planner_tokens", 0),
                "planner_latency_ms": plan.get("planner_latency_ms", 0.0),
            }
        except Exception as exc:
            results[mode] = {
                "ok": False,
                "error": str(exc),
            }
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
