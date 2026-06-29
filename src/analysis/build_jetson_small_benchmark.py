from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.analysis.build_jetson_two_workload_report import build_main_table, build_workload_summary_table


def load_csv(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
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
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def infer_task_type(workload_id: str) -> str:
    workload_id = workload_id.lower()
    if "_cls_" in workload_id:
        return "classification"
    if "_seg_" in workload_id:
        return "segmentation"
    if "_det_" in workload_id:
        return "detection"
    return "unknown"


def resolve_task_fields(row: dict) -> tuple[str, str, str]:
    task_family = row.get("task_family", "") or infer_task_type(row.get("workload_id", ""))
    task_type = row.get("task_type", "") or task_family
    task_subtype = row.get("task_subtype", "") or ""
    return task_family, task_type, task_subtype


def merge_suite_dirs(input_dirs: list[Path], output_dir: Path) -> None:
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    for name in ["baseline.csv", "single_action.csv", "pair_action.csv", "sequence_results.csv"]:
        merged_rows: list[dict] = []
        for suite_dir in input_dirs:
            merged_rows.extend(load_csv(suite_dir / "merged" / "summary" / name))
        write_csv(summary_dir / name, merged_rows)


def build_model_summary(main_rows: list[dict], out_path: Path) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in main_rows:
        grouped.setdefault(row["model_name"], []).append(row)

    result = []
    for model_name, rows in sorted(grouped.items()):
        per_method: dict[str, list[dict]] = {}
        for row in rows:
            per_method.setdefault(row["run_type"], []).append(row)
        for run_type, method_rows in sorted(per_method.items()):
            mean_speedup = sum(float(r["speedup_over_no_opt"]) for r in method_rows) / len(method_rows)
            mean_latency_ratio = sum(float(r["latency_ratio_over_no_opt"]) for r in method_rows) / len(method_rows)
            mean_memory = sum(float(r.get("memory_mb", 0.0)) for r in method_rows) / len(method_rows)
            mean_cpu = sum(float(r.get("cpu_util_pct", 0.0)) for r in method_rows) / len(method_rows)
            mean_acc = sum(float(r.get("accelerator_util_pct", 0.0)) for r in method_rows) / len(method_rows)
            mean_power = sum(float(r["power_w"]) for r in method_rows) / len(method_rows)
            mean_single_eff = sum(float(r.get("single_fps_per_w", 0.0)) for r in method_rows) / len(method_rows)
            mean_offline_eff = sum(float(r.get("offline_fps_per_w", 0.0)) for r in method_rows) / len(method_rows)
            mean_temp = sum(float(r["temperature_c"]) for r in method_rows) / len(method_rows)
            mean_quality = sum(float(r["quality_pass_rate"]) for r in method_rows) / len(method_rows)
            result.append(
                {
                    "model_name": model_name,
                    "run_type": run_type,
                    "num_workloads": len(method_rows),
                    "mean_speedup_over_no_opt": round(mean_speedup, 4),
                    "mean_latency_ratio_over_no_opt": round(mean_latency_ratio, 4),
                    "mean_memory_mb": round(mean_memory, 4),
                    "mean_cpu_util_pct": round(mean_cpu, 4),
                    "mean_accelerator_util_pct": round(mean_acc, 4),
                    "mean_power_w": round(mean_power, 4),
                    "mean_single_fps_per_w": round(mean_single_eff, 4),
                    "mean_offline_fps_per_w": round(mean_offline_eff, 4),
                    "mean_temperature_c": round(mean_temp, 4),
                    "mean_quality_pass_rate": round(mean_quality, 4),
                }
            )
    write_csv(out_path, result)
    return result


def build_task_summary(main_rows: list[dict], out_path: Path) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in main_rows:
        task_fields = resolve_task_fields(row)
        grouped.setdefault(task_fields, []).append(row)

    result = []
    for (task_family, task_type, task_subtype), rows in sorted(grouped.items()):
        per_method: dict[str, list[dict]] = {}
        for row in rows:
            per_method.setdefault(row["run_type"], []).append(row)
        for run_type, method_rows in sorted(per_method.items()):
            mean_speedup = sum(float(r["speedup_over_no_opt"]) for r in method_rows) / len(method_rows)
            mean_latency_ratio = sum(float(r["latency_ratio_over_no_opt"]) for r in method_rows) / len(method_rows)
            mean_memory = sum(float(r.get("memory_mb", 0.0)) for r in method_rows) / len(method_rows)
            mean_cpu = sum(float(r.get("cpu_util_pct", 0.0)) for r in method_rows) / len(method_rows)
            mean_acc = sum(float(r.get("accelerator_util_pct", 0.0)) for r in method_rows) / len(method_rows)
            mean_power = sum(float(r["power_w"]) for r in method_rows) / len(method_rows)
            mean_single_eff = sum(float(r.get("single_fps_per_w", 0.0)) for r in method_rows) / len(method_rows)
            mean_offline_eff = sum(float(r.get("offline_fps_per_w", 0.0)) for r in method_rows) / len(method_rows)
            mean_temp = sum(float(r["temperature_c"]) for r in method_rows) / len(method_rows)
            mean_quality = sum(float(r["quality_pass_rate"]) for r in method_rows) / len(method_rows)
            result.append(
                {
                    "task_family": task_family,
                    "task_type": task_type,
                    "task_subtype": task_subtype,
                    "run_type": run_type,
                    "num_workloads": len(method_rows),
                    "mean_speedup_over_no_opt": round(mean_speedup, 4),
                    "mean_latency_ratio_over_no_opt": round(mean_latency_ratio, 4),
                    "mean_memory_mb": round(mean_memory, 4),
                    "mean_cpu_util_pct": round(mean_cpu, 4),
                    "mean_accelerator_util_pct": round(mean_acc, 4),
                    "mean_power_w": round(mean_power, 4),
                    "mean_single_fps_per_w": round(mean_single_eff, 4),
                    "mean_offline_fps_per_w": round(mean_offline_eff, 4),
                    "mean_temperature_c": round(mean_temp, 4),
                    "mean_quality_pass_rate": round(mean_quality, 4),
                }
            )
    write_csv(out_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multiple Jetson two-workload suites into a small benchmark.")
    parser.add_argument("--input-suite", action="append", required=True, help="A suite root like outputs/jetson_resnet50_two_workloads")
    parser.add_argument("--output-dir", required=True, help="Merged benchmark output directory")
    args = parser.parse_args()

    input_dirs = [Path(p) for p in args.input_suite]
    output_dir = Path(args.output_dir)

    merge_suite_dirs(input_dirs, output_dir)
    paper_tables_dir = output_dir / "paper_tables"
    main_rows = build_main_table(output_dir, paper_tables_dir / "table_main_results.csv")
    build_workload_summary_table(main_rows, paper_tables_dir / "table_workload_summary.csv")
    build_model_summary(main_rows, paper_tables_dir / "table_model_summary.csv")
    build_task_summary(main_rows, paper_tables_dir / "table_task_summary.csv")


if __name__ == "__main__":
    main()
