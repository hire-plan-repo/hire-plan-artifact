from __future__ import annotations

from src.common.io_utils import append_jsonl, write_csv
from src.common.metrics import median_of
from src.common.schema import RunResult
from src.runtime.model_runtime import run_generation


def run_pair_action(workload, hardware, prompts, adapter, action_a: str, action_b: str, raw_out: str, summary_out: str, repeat: int = 1) -> list[dict]:
    model_ctx = adapter.load_model(workload)
    rows = []
    for prompt in prompts:
        for _ in range(repeat):
            adapter.reset_model()
            adapter.reset_runtime_state(model_ctx)
            adapter.apply_action(action_a, model_ctx, workload)
            adapter.apply_action(action_b, model_ctx, workload)
            metrics = run_generation(model_ctx, prompt["text"], workload, adapter)
            row = RunResult(
                run_type="pair_action",
                hardware_id=hardware.hardware_id,
                workload_id=workload.workload_id,
                prompt_id=prompt["id"],
                actions=[action_a, action_b],
                ttft_ms=metrics["ttft_ms"],
                e2e_ms=metrics["e2e_ms"],
                decode_tps=metrics["decode_tps"],
                peak_mem_mb=metrics["peak_mem_mb"],
                quality_ok=metrics["quality_ok"],
                success=True,
            ).to_dict()
            append_jsonl(raw_out, row)
            rows.append(row)
    write_csv(summary_out, [summarize_rows(rows, workload.workload_id, action_a, action_b)])
    return rows


def summarize_rows(rows: list[dict], workload_id: str, action_a: str, action_b: str) -> dict:
    return {
        "workload_id": workload_id,
        "action_a": action_a,
        "action_b": action_b,
        "median_ttft_ms": median_of([r["ttft_ms"] for r in rows]),
        "median_e2e_ms": median_of([r["e2e_ms"] for r in rows]),
        "median_decode_tps": median_of([r["decode_tps"] for r in rows]),
        "median_peak_mem_mb": median_of([r["peak_mem_mb"] for r in rows]),
        "quality_pass_rate": sum(1 for r in rows if r["quality_ok"]) / len(rows) if rows else 0.0,
        "success_rate": sum(1 for r in rows if r["success"]) / len(rows) if rows else 0.0,
    }
