from __future__ import annotations

import csv
from pathlib import Path


def load_csv(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def metric_name(workload_id: str) -> str:
    return "offline_fps" if "offline" in workload_id else "single_fps"


def latency_metric_name(workload_id: str) -> str:
    return "offline_p99_ms" if "offline" in workload_id else "single_p90_ms"


def build_main_table(merged_dir: str | Path, out_path: str | Path) -> list[dict]:
    merged_dir = Path(merged_dir)
    baseline_rows = load_csv(merged_dir / "summary" / "baseline.csv")
    sequence_rows = load_csv(merged_dir / "summary" / "sequence_results.csv")
    baseline_map = {row["workload_id"]: row for row in baseline_rows}

    result = []
    for row in sequence_rows:
        workload_id = row["workload_id"]
        metric = metric_name(workload_id)
        latency_metric = latency_metric_name(workload_id)
        baseline_metric = to_float(baseline_map[workload_id][metric])
        baseline_latency = to_float(baseline_map[workload_id][latency_metric])
        value = to_float(row[metric])
        latency_value = to_float(row[latency_metric])
        speedup = value / baseline_metric if baseline_metric > 0 else 0.0
        latency_ratio = latency_value / baseline_latency if baseline_latency > 0 else 0.0
        result.append(
            {
                "workload_id": workload_id,
                "scenario": "offline" if "offline" in workload_id else "single_stream",
                "run_type": row["run_type"],
                "platform": row["platform"],
                "model_name": row["model_name"],
                "task_family": row.get("task_family", ""),
                "task_type": row.get("task_type", ""),
                "task_subtype": row.get("task_subtype", ""),
                "sequence": row["sequence"],
                "accuracy_value": row["accuracy_value"],
                "accuracy_drop_pct": row.get("accuracy_drop_pct", ""),
                "legal_rate": row.get("legal_rate", ""),
                "execution_success_rate": row.get("execution_success_rate", ""),
                "quality_pass_rate": row["quality_pass_rate"],
                metric: row[metric],
                latency_metric: row[latency_metric],
                "baseline_" + metric: baseline_map[workload_id][metric],
                "baseline_" + latency_metric: baseline_map[workload_id][latency_metric],
                "speedup_over_no_opt": round(speedup, 4),
                "latency_ratio_over_no_opt": round(latency_ratio, 4),
                "memory_mb": row.get("memory_mb", ""),
                "cpu_util_pct": row.get("cpu_util_pct", ""),
                "accelerator_util_pct": row.get("accelerator_util_pct", ""),
                "power_w": row["power_w"],
                "single_fps_per_w": row.get("single_fps_per_w", ""),
                "offline_fps_per_w": row.get("offline_fps_per_w", ""),
                "temperature_c": row["temperature_c"],
            }
        )
    write_csv(out_path, result)
    return result


def build_workload_summary_table(main_rows: list[dict], out_path: str | Path) -> list[dict]:
    grouped = {}
    for row in main_rows:
        grouped.setdefault(row["workload_id"], []).append(row)

    result = []
    for workload_id, rows in grouped.items():
        scenario = rows[0]["scenario"]
        metric = metric_name(workload_id)
        best_row = max(rows, key=lambda item: to_float(item[metric]))
        llm_direct = next(r for r in rows if r["run_type"] == "llm_direct")
        llm_augmented = next(r for r in rows if r["run_type"] == "llm_augmented")
        hire_plan = next((r for r in rows if r["run_type"] == "hire_plan"), None)
        result.append(
            {
                "workload_id": workload_id,
                "scenario": scenario,
                "task_family": rows[0].get("task_family", ""),
                "task_type": rows[0].get("task_type", ""),
                "task_subtype": rows[0].get("task_subtype", ""),
                "best_method": best_row["run_type"],
                "best_metric": best_row[metric],
                "best_latency_metric": best_row[latency_metric_name(workload_id)],
                "llm_direct_metric": llm_direct[metric],
                "llm_direct_latency_metric": llm_direct[latency_metric_name(workload_id)],
                "llm_augmented_metric": llm_augmented[metric],
                "llm_augmented_latency_metric": llm_augmented[latency_metric_name(workload_id)],
                "hire_plan_metric": hire_plan[metric] if hire_plan else "",
                "hire_plan_latency_metric": hire_plan[latency_metric_name(workload_id)] if hire_plan else "",
                "llm_augmented_minus_direct": round(to_float(llm_augmented[metric]) - to_float(llm_direct[metric]), 4),
                "hire_plan_minus_direct": round(to_float(hire_plan[metric]) - to_float(llm_direct[metric]), 4) if hire_plan else "",
                "hire_plan_minus_augmented": round(to_float(hire_plan[metric]) - to_float(llm_augmented[metric]), 4) if hire_plan else "",
                "llm_augmented_latency_minus_direct": round(
                    to_float(llm_augmented[latency_metric_name(workload_id)]) - to_float(llm_direct[latency_metric_name(workload_id)]),
                    4,
                ),
                "best_power_w": best_row["power_w"],
                "best_temperature_c": best_row["temperature_c"],
                "llm_direct_power_w": llm_direct["power_w"],
                "llm_augmented_power_w": llm_augmented["power_w"],
                "hire_plan_power_w": hire_plan["power_w"] if hire_plan else "",
                "llm_direct_temperature_c": llm_direct["temperature_c"],
                "llm_augmented_temperature_c": llm_augmented["temperature_c"],
                "hire_plan_temperature_c": hire_plan["temperature_c"] if hire_plan else "",
                "llm_direct_memory_mb": llm_direct.get("memory_mb", ""),
                "llm_augmented_memory_mb": llm_augmented.get("memory_mb", ""),
                "hire_plan_memory_mb": hire_plan.get("memory_mb", "") if hire_plan else "",
                "llm_direct_cpu_util_pct": llm_direct.get("cpu_util_pct", ""),
                "llm_augmented_cpu_util_pct": llm_augmented.get("cpu_util_pct", ""),
                "hire_plan_cpu_util_pct": hire_plan.get("cpu_util_pct", "") if hire_plan else "",
                "llm_direct_accelerator_util_pct": llm_direct.get("accelerator_util_pct", ""),
                "llm_augmented_accelerator_util_pct": llm_augmented.get("accelerator_util_pct", ""),
                "hire_plan_accelerator_util_pct": hire_plan.get("accelerator_util_pct", "") if hire_plan else "",
            }
        )
    write_csv(out_path, result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build paper-ready tables for merged Jetson workloads.")
    parser.add_argument("--merged-dir", default="outputs/jetson_resnet50_two_workloads/merged")
    args = parser.parse_args()

    merged_dir = Path(args.merged_dir)
    tables_dir = merged_dir / "paper_tables"
    main_rows = build_main_table(merged_dir, tables_dir / "table_main_results.csv")
    build_workload_summary_table(main_rows, tables_dir / "table_workload_summary.csv")
