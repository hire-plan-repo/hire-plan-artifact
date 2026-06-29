from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_workload_meta(registry_path: Path, item: dict) -> dict:
    if "workload_id" in item and "scenario" in item:
        return item
    workload_file = item.get("workload_file")
    if not workload_file:
        raise KeyError("registry item missing both workload_id/scenario and workload_file")
    workload_path = Path(workload_file)
    if not workload_path.is_absolute():
        repo_root = registry_path.parents[2]
        candidate = repo_root / workload_file
        workload_path = candidate if candidate.exists() else (registry_path.parent / workload_file)
    workload = load_json(workload_path)
    merged = dict(item)
    merged["workload_id"] = workload["workload_id"]
    merged["scenario"] = workload["scenario"]
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild a clean Jetson summary directly from per-workload output dirs.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--root-dir", required=True, help="Expanded result root, e.g. a clean backup directory.")
    parser.add_argument("--output-dir", required=True, help="Where to write rebuilt summary/tables.")
    args = parser.parse_args()

    registry_path = Path(args.registry)
    registry = load_json(registry_path)
    root_dir = Path(args.root_dir)
    output_dir = Path(args.output_dir)
    summary_dir = output_dir / "summary"

    baseline_rows: list[dict] = []
    single_rows: list[dict] = []
    pair_rows: list[dict] = []
    sequence_rows: list[dict] = []
    oracle_rows: list[dict] = []
    repeat_rows: list[dict] = []

    for raw_item in registry["workloads"]:
        item = resolve_workload_meta(registry_path, raw_item)
        rel_dir = item["output_dir"].replace("outputs/", "", 1)
        workload_dir = root_dir / rel_dir
        summary = workload_dir / "summary"
        if not summary.exists():
            continue
        baseline_rows.extend(load_csv(summary / "baseline.csv"))
        single_rows.extend(load_csv(summary / "single_action.csv"))
        pair_rows.extend(load_csv(summary / "pair_action.csv"))
        sequence_rows.extend(load_csv(summary / "sequence_results.csv"))

        oracle_csv = load_csv(summary / "oracle_candidates.csv")
        oracle_plan_path = workload_dir / "planning" / "oracle_plan.json"
        if oracle_csv:
            metric_name = "offline_fps" if item["scenario"] == "offline" else "single_fps"
            best = max(oracle_csv, key=lambda r: float(r.get(metric_name, 0.0)))
            oracle_rows.append(
                {
                    "workload_id": item["workload_id"],
                    "oracle_best_sequence": best["sequence"],
                    "oracle_best_metric_name": metric_name,
                    "oracle_best_metric_value": best[metric_name],
                    "oracle_num_length3_candidates": len(oracle_csv),
                }
            )
        elif oracle_plan_path.exists():
            oracle_plan = load_json(oracle_plan_path)
            oracle_rows.append(
                {
                    "workload_id": item["workload_id"],
                    "oracle_best_sequence": json.dumps(oracle_plan.get("best_sequence", []), ensure_ascii=False),
                    "oracle_best_metric_name": oracle_plan.get("best_metric_name", ""),
                    "oracle_best_metric_value": oracle_plan.get("best_metric_value", ""),
                    "oracle_num_length3_candidates": oracle_plan.get("num_length3_candidates", 0),
                }
            )

        repeat_csv = load_csv(summary / "llm_repeated_sequence_results.csv")
        if repeat_csv:
            for planner_name in ["llm_direct", "llm_augmented"]:
                sub = [r for r in repeat_csv if r.get("planner_name") == planner_name]
                if not sub:
                    continue
                metric_name = "offline_fps" if item["scenario"] == "offline" else "single_fps"
                sequences = [r["sequence"] for r in sub]
                most_common = max(set(sequences), key=sequences.count)
                metric_values = [float(r[metric_name]) for r in sub]
                repeat_rows.append(
                    {
                        "workload_id": item["workload_id"],
                        "planner_name": planner_name,
                        "num_replans": len(sub),
                        "unique_sequence_count": len(set(sequences)),
                        "most_common_sequence": most_common,
                        "most_common_ratio": round(sequences.count(most_common) / len(sequences), 4),
                        "metric_name": metric_name,
                        "metric_min": round(min(metric_values), 4),
                        "metric_max": round(max(metric_values), 4),
                        "metric_range": round(max(metric_values) - min(metric_values), 4),
                    }
                )

    write_csv(summary_dir / "baseline.csv", baseline_rows)
    write_csv(summary_dir / "single_action.csv", single_rows)
    write_csv(summary_dir / "pair_action.csv", pair_rows)
    write_csv(summary_dir / "sequence_results.csv", sequence_rows)
    write_csv(summary_dir / "oracle_summary.csv", oracle_rows)
    write_csv(summary_dir / "llm_repeat_consistency.csv", repeat_rows)


if __name__ == "__main__":
    main()
