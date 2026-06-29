from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def primary_metric(summary_row: dict) -> tuple[str, float]:
    offline = to_float(summary_row.get("offline_fps"))
    single = to_float(summary_row.get("single_fps"))
    if offline > 0:
        return "offline_fps", offline
    return "single_fps", single


def check_output_dir(output_dir: Path) -> dict:
    summary_dir = output_dir / "summary"
    raw_dir = output_dir / "raw"
    planning_dir = output_dir / "planning"
    findings: list[str] = []
    warnings: list[str] = []

    baseline_rows = load_csv(summary_dir / "baseline.csv")
    single_rows = load_csv(summary_dir / "single_action.csv")
    pair_rows = load_csv(summary_dir / "pair_action.csv")
    seq_rows = load_csv(summary_dir / "sequence_results.csv")
    seq_raw_rows = load_jsonl(raw_dir / "sequence_results.jsonl")

    if not baseline_rows:
        findings.append("missing_baseline_summary")
    else:
        metric_name, metric_value = primary_metric(baseline_rows[0])
        if metric_value <= 0:
            findings.append(f"baseline_{metric_name}_le_0")
        if to_float(baseline_rows[0].get("execution_success_rate"), 1.0) <= 0:
            findings.append("baseline_execution_success_rate_le_0")
        if to_float(baseline_rows[0].get("quality_pass_rate"), 1.0) <= 0:
            findings.append("baseline_quality_pass_rate_le_0")

    for name, rows in (
        ("single_action", single_rows),
        ("pair_action", pair_rows),
        ("sequence_results", seq_rows),
    ):
        if not rows:
            warnings.append(f"missing_{name}_summary")
            continue
        bad_success = [r for r in rows if to_float(r.get("execution_success_rate"), 1.0) <= 0]
        if bad_success:
            findings.append(f"{name}_has_execution_success_rate_le_0")
        bad_quality = [r for r in rows if to_float(r.get("quality_pass_rate"), 1.0) <= 0]
        if bad_quality:
            findings.append(f"{name}_has_quality_pass_rate_le_0")
        zero_metric_rows = []
        for row in rows:
            metric_name, metric_value = primary_metric(row)
            if metric_value <= 0:
                zero_metric_rows.append((row, metric_name))
        if zero_metric_rows and name != "sequence_results":
            findings.append(f"{name}_has_metric_le_0")

    if seq_rows:
        run_types = {row.get("run_type", "") for row in seq_rows}
        if "hire_plan" not in run_types:
            findings.append("sequence_results_missing_hire_plan")
        hire_plan_path = planning_dir / "hire_plan_plan.json"
        if not hire_plan_path.exists():
            findings.append("missing_hire_plan_plan_json")
        zero_sequence_rows = []
        for row in seq_rows:
            metric_name, metric_value = primary_metric(row)
            if (
                metric_value <= 0
                and to_float(row.get("execution_success_rate"), 1.0) <= 0
                and to_float(row.get("quality_pass_rate"), 1.0) <= 0
            ):
                zero_sequence_rows.append((row.get("run_type", ""), metric_name))
        if zero_sequence_rows:
            findings.append("sequence_results_has_all_zero_failed_rows")

    fallback_rows = [
        row for row in seq_raw_rows if "planner_error_fallback" in str(row.get("notes", "")) or "planner_error_fallback" in str(row.get("error_message", ""))
    ]
    if fallback_rows:
        findings.append("planner_error_fallback_detected")

    return {
        "output_dir": str(output_dir),
        "ok": not findings,
        "findings": findings,
        "warnings": warnings,
        "baseline_rows": len(baseline_rows),
        "single_rows": len(single_rows),
        "pair_rows": len(pair_rows),
        "sequence_rows": len(seq_rows),
        "planner_error_fallback_count": len(fallback_rows),
    }


def resolve_output_dirs(registry_path: Path | None, outputs: list[str]) -> list[Path]:
    result: list[Path] = []
    if registry_path:
        registry = load_json(registry_path)
        base_dir = registry_path.resolve().parents[2]
        for item in registry["workloads"]:
            result.append(base_dir / item["output_dir"])
    for item in outputs:
        result.append(Path(item).resolve())
    dedup = []
    seen = set()
    for path in result:
        if path not in seen:
            dedup.append(path)
            seen.add(path)
    return dedup


def main() -> None:
    parser = argparse.ArgumentParser(description="Check RK3588 workload outputs for obvious anomalies.")
    parser.add_argument("--registry", help="Registry json path. If set, check every workload output_dir in the registry.")
    parser.add_argument("--output", action="append", default=[], help="Specific output dir to inspect. Can be repeated.")
    parser.add_argument("--fail-on-warning", action="store_true")
    args = parser.parse_args()

    output_dirs = resolve_output_dirs(Path(args.registry).resolve() if args.registry else None, args.output)
    if not output_dirs:
        raise SystemExit("no outputs to inspect")

    reports = [check_output_dir(path) for path in output_dirs]
    print(json.dumps(reports, ensure_ascii=False, indent=2))

    bad = any(not report["ok"] for report in reports)
    warn = any(report["warnings"] for report in reports)
    if bad or (args.fail_on_warning and warn):
        sys.exit(2)


if __name__ == "__main__":
    main()
