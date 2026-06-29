from __future__ import annotations

from src.common.io_utils import append_jsonl, write_csv
from src.common.metrics import compute_speedup
from src.common.schema import EpisodeTrace
from src.runtime.model_runtime import run_generation


def run_episode(workload, hardware, prompts, adapter, planner, raw_out: str, summary_out: str, budget: int) -> list[dict]:
    rows = []
    for prompt in prompts:
        model_ctx = adapter.load_model(workload)
        adapter.reset_model()
        adapter.reset_runtime_state(model_ctx)
        base = run_generation(model_ctx, prompt["text"], workload, adapter)
        baseline_tps = base["decode_tps"]
        state = {"selected_actions": [], "baseline": base, "observations": []}
        trace = [{"step": 0, "state": "baseline", "decode_tps": baseline_tps, "ttft_ms": base["ttft_ms"]}]
        best_result = {"decode_tps": baseline_tps, "ttft_ms": base["ttft_ms"], "step": 0, "sequence": []}

        for step in range(1, budget + 1):
            action, score_detail = planner.select_next_action(workload, hardware, state)
            if not action:
                break
            adapter.apply_action(action, model_ctx, workload)
            result = run_generation(model_ctx, prompt["text"], workload, adapter)
            state["selected_actions"].append(action)
            state["observations"].append({"action": action, "result": result, "score_detail": score_detail})
            trace.append({"step": step, "action": action, "decode_tps": result["decode_tps"], "ttft_ms": result["ttft_ms"], "score": score_detail})
            if result["decode_tps"] >= best_result["decode_tps"]:
                best_result = {
                    "decode_tps": result["decode_tps"],
                    "ttft_ms": result["ttft_ms"],
                    "step": step,
                    "sequence": list(state["selected_actions"]),
                }

        episode = EpisodeTrace(
            planner=planner.name,
            hardware_id=hardware.hardware_id,
            workload_id=workload.workload_id,
            budget=budget,
            sequence=[item["action"] for item in trace[1:] if "action" in item],
            best_sequence=best_result["sequence"],
            best_step=best_result["step"],
            best_decode_tps=best_result["decode_tps"],
            best_ttft_ms=best_result["ttft_ms"],
            trace=trace,
            final_speedup=compute_speedup(baseline_tps, best_result["decode_tps"], higher_is_better=True),
            success=True,
            quality_ok=True,
        ).to_dict()
        episode["prompt_id"] = prompt["id"]
        append_jsonl(raw_out, episode)
        rows.append(episode)
    write_csv(summary_out, rows)
    return rows
