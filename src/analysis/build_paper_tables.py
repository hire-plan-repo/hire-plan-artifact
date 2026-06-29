from __future__ import annotations

import ast
import csv
from collections import defaultdict
from pathlib import Path

from src.common.io_utils import write_csv
from src.common.metrics import budget_efficiency, gain_over_best_single


def _load_csv(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _to_float(value) -> float:
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return 0.0


def _normalize_suite_dir(path: str | Path) -> Path:
    path = Path(path)
    if path.exists():
        return path
    nested = Path("outputs") / path
    if nested.exists():
        return nested
    raise FileNotFoundError(f"suite dir not found: {path}")


def _collect_baseline_map(suite_dir: Path) -> dict[str, float]:
    baseline = {}
    for path in sorted((suite_dir / "baseline").glob("*.csv")):
        for row in _load_csv(path):
            baseline[row["workload_id"]] = _to_float(row["median_decode_tps"])
    return baseline


def build_baseline_table(suite_dir: str | Path, out_path: str | Path) -> list[dict]:
    suite_dir = _normalize_suite_dir(suite_dir)
    rows = []
    for path in sorted((suite_dir / "baseline").glob("*.csv")):
        rows.extend(_load_csv(path))
    write_csv(out_path, rows)
    return rows


def build_single_action_table(suite_dir: str | Path, out_path: str | Path) -> list[dict]:
    suite_dir = _normalize_suite_dir(suite_dir)
    rows = _load_csv(suite_dir / "single" / "all_summary.csv")
    write_csv(out_path, rows)
    return rows


def build_pair_synergy_table(suite_dir: str | Path, out_path: str | Path) -> list[dict]:
    suite_dir = _normalize_suite_dir(suite_dir)
    baseline_map = _collect_baseline_map(suite_dir)
    single_rows = _load_csv(suite_dir / "single" / "all_summary.csv")
    pair_rows = _load_csv(suite_dir / "pair" / "all_summary.csv")
    single_map = {(row["workload_id"], row["action"]): _to_float(row["median_decode_tps"]) for row in single_rows}

    rows = []
    for row in pair_rows:
        workload_id = row["workload_id"]
        action_a = row["action_a"]
        action_b = row["action_b"]
        baseline = baseline_map[workload_id]
        pair_tps = _to_float(row["median_decode_tps"])
        single_a = single_map[(workload_id, action_a)]
        single_b = single_map[(workload_id, action_b)]
        synergy = pair_tps - single_a - single_b + baseline
        rows.append(
            {
                "workload_id": workload_id,
                "action_pair": f"{action_a}+{action_b}",
                "baseline_decode_tps": round(baseline, 4),
                "single_a_decode_tps": round(single_a, 4),
                "single_b_decode_tps": round(single_b, 4),
                "pair_decode_tps": round(pair_tps, 4),
                "synergy_decode_tps": round(synergy, 4),
            }
        )
    rows.sort(key=lambda item: (item["workload_id"], -item["synergy_decode_tps"]))
    write_csv(out_path, rows)
    return rows


def build_planner_detail_table(suite_dir: str | Path, out_path: str | Path) -> list[dict]:
    suite_dir = _normalize_suite_dir(suite_dir)
    rows = []
    for path in sorted((suite_dir / "planning").glob("*.csv")):
        if path.name.endswith("_raw.jsonl"):
            continue
        for row in _load_csv(path):
            trace = ast.literal_eval(row["trace"])
            sequence = ast.literal_eval(row["sequence"])
            best_sequence = ast.literal_eval(row["best_sequence"]) if row.get("best_sequence") else sequence
            baseline_tps = _to_float(trace[0]["decode_tps"])
            final_tps = _to_float(row.get("best_decode_tps", trace[-1]["decode_tps"]))
            rows.append(
                {
                    "planner": row["planner"],
                    "workload_id": row["workload_id"],
                    "budget": int(row["budget"]),
                    "sequence": " -> ".join(sequence),
                    "best_sequence": " -> ".join(best_sequence),
                    "sequence_len": len(sequence),
                    "best_step": int(row.get("best_step", len(sequence))),
                    "baseline_decode_tps": round(baseline_tps, 4),
                    "final_decode_tps": round(final_tps, 4),
                    "final_speedup": round(_to_float(row["final_speedup"]), 4),
                    "success": row["success"],
                    "quality_ok": row["quality_ok"],
                    "prompt_id": row.get("prompt_id", ""),
                }
            )
    write_csv(out_path, rows)
    return rows


def build_planner_aggregate_table(detail_rows: list[dict], out_path: str | Path) -> list[dict]:
    best_single_by_workload = {
        row["workload_id"]: _to_float(row["final_speedup"])
        for row in detail_rows
        if row["planner"] == "best_single"
    }
    winners_by_workload = defaultdict(list)
    for row in detail_rows:
        winners_by_workload[row["workload_id"]].append(row)

    planner_rows = defaultdict(list)
    for row in detail_rows:
        planner_rows[row["planner"]].append(row)

    result = []
    workload_win_count = defaultdict(int)
    for workload_id, rows in winners_by_workload.items():
        best_speedup = max(_to_float(row["final_speedup"]) for row in rows)
        for row in rows:
            if abs(_to_float(row["final_speedup"]) - best_speedup) < 1e-9:
                workload_win_count[row["planner"]] += 1

    total_workloads = len(winners_by_workload)
    for planner, rows in sorted(planner_rows.items()):
        mean_speedup = sum(_to_float(row["final_speedup"]) for row in rows) / len(rows)
        mean_final_tps = sum(_to_float(row["final_decode_tps"]) for row in rows) / len(rows)
        mean_gain_over_best_single = sum(
            gain_over_best_single(best_single_by_workload[row["workload_id"]], _to_float(row["final_speedup"]))
            for row in rows
        ) / len(rows)
        mean_budget_efficiency = sum(budget_efficiency(_to_float(row["final_speedup"]), int(row["budget"])) for row in rows) / len(rows)
        result.append(
            {
                "planner": planner,
                "mean_final_speedup": round(mean_speedup, 4),
                "mean_final_decode_tps": round(mean_final_tps, 4),
                "mean_gain_over_best_single": round(mean_gain_over_best_single, 4),
                "win_rate": round(workload_win_count[planner] / total_workloads if total_workloads else 0.0, 4),
                "budget_efficiency": round(mean_budget_efficiency, 4),
            }
        )
    write_csv(out_path, result)
    return result


def build_budget_table(budget_dir: str | Path, out_path: str | Path) -> list[dict]:
    budget_dir = _normalize_suite_dir(budget_dir)
    detail_rows = build_planner_detail_table(budget_dir, Path(out_path).with_suffix(".detail.csv"))
    grouped = defaultdict(list)
    for row in detail_rows:
        grouped[(row["planner"], row["budget"])].append(row)
    result = []
    for (planner, budget), rows in sorted(grouped.items()):
        result.append(
            {
                "planner": planner,
                "budget": budget,
                "mean_final_speedup": round(sum(_to_float(row["final_speedup"]) for row in rows) / len(rows), 4),
            }
        )
    write_csv(out_path, result)
    return result


def build_ablation_table(ablation_dir: str | Path, out_path: str | Path) -> list[dict]:
    ablation_dir = _normalize_suite_dir(ablation_dir)
    detail_rows = build_planner_detail_table(ablation_dir, Path(out_path).with_suffix(".detail.csv"))
    grouped = defaultdict(list)
    for row in detail_rows:
        grouped[row["planner"]].append(row)
    result = []
    for planner, rows in sorted(grouped.items()):
        result.append(
            {
                "variant": planner,
                "mean_final_speedup": round(sum(_to_float(row["final_speedup"]) for row in rows) / len(rows), 4),
                "mean_final_decode_tps": round(sum(_to_float(row["final_decode_tps"]) for row in rows) / len(rows), 4),
            }
        )
    write_csv(out_path, result)
    return result
