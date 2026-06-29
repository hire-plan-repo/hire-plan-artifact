from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.huawei_single_model_benchmark import load_json
from src.analysis.check_huawei_outputs import check_output_dir


def has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def run_cmd(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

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


def preflight_registry_runtime(registry: dict) -> None:
    missing_ascend_acl_models: list[str] = []
    missing_onnx_models: list[str] = []
    missing_workload_files: list[str] = []
    need_ascend_acl = False
    need_onnx = False

    for item in registry["workloads"]:
        workload_file = ROOT_DIR / item["workload_file"]
        if not workload_file.exists():
            missing_workload_files.append(str(workload_file))
            continue
        workload = load_json(workload_file)
        model_path = Path(str(workload.get("model_path", "")))
        runtime_backend = str(workload.get("runtime_backend", "")).lower()
        if runtime_backend in {"ascend_acl", "acl", "om_runtime", "ais_bench"} or model_path.suffix.lower() == ".om":
            need_ascend_acl = True
            if not model_path.exists():
                missing_ascend_acl_models.append(str(model_path))
        else:
            need_onnx = True
            if not model_path.exists():
                missing_onnx_models.append(str(model_path))

    failures: list[str] = []
    if missing_workload_files:
        failures.append(f"missing workload files: {len(missing_workload_files)}")
    if need_ascend_acl and not has_module("aclruntime") and not has_module("ais_bench.infer.interface"):
        if shutil.which("msame") is None:
            failures.append("missing Python package aclruntime or ais_bench.infer.interface, and msame is not installed")
    if need_onnx and not has_module("onnxruntime"):
        failures.append("missing Python package onnxruntime")
    if missing_ascend_acl_models:
        failures.append(f"missing .om model files: {len(set(missing_ascend_acl_models))}")
    if missing_onnx_models:
        failures.append(f"missing .onnx model files: {len(set(missing_onnx_models))}")

    if failures:
        details = {
            "failures": failures,
            "missing_workload_files": sorted(set(missing_workload_files))[:10],
            "missing_ascend_acl_models": sorted(set(missing_ascend_acl_models))[:10],
            "missing_onnx_models": sorted(set(missing_onnx_models))[:10],
        }
        raise RuntimeError(f"Huawei registry preflight failed: {json.dumps(details, ensure_ascii=False)}")


def suite_dir_for_workload(output_dir: str) -> str | None:
    parts = Path(output_dir).parts
    if len(parts) < 2:
        return None
    if parts[0] != "outputs":
        return None
    if len(parts) == 2:
        return None
    return str(Path(*parts[:2]))


def read_csv(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_suite_merged_summary(suite_dir: Path) -> None:
    merged_summary_dir = suite_dir / "merged" / "summary"
    merged_summary_dir.mkdir(parents=True, exist_ok=True)
    child_dirs = [p for p in sorted(suite_dir.iterdir()) if p.is_dir() and p.name != "merged"]
    for name in ["baseline.csv", "single_action.csv", "pair_action.csv", "sequence_results.csv"]:
        merged_rows: list[dict] = []
        for child in child_dirs:
            merged_rows.extend(read_csv(child / "summary" / name))
        write_csv(merged_summary_dir / name, merged_rows)


def classify_anomaly(report: dict) -> dict:
    findings = set(report.get("findings", []))
    warnings = set(report.get("warnings", []))
    program_link_flags = {
        "planner_error_fallback_detected",
        "missing_baseline_summary",
        "missing_single_action_summary",
        "missing_pair_action_summary",
        "missing_sequence_results_summary",
    }
    real_experiment_flags = {
        "baseline_execution_success_rate_le_0",
        "baseline_quality_pass_rate_le_0",
        "baseline_offline_fps_le_0",
        "baseline_single_fps_le_0",
        "single_action_has_execution_success_rate_le_0",
        "pair_action_has_execution_success_rate_le_0",
        "sequence_results_has_execution_success_rate_le_0",
        "single_action_has_quality_pass_rate_le_0",
        "pair_action_has_quality_pass_rate_le_0",
        "sequence_results_has_quality_pass_rate_le_0",
        "single_action_has_metric_le_0",
        "pair_action_has_metric_le_0",
    }
    program_link_findings = sorted((findings | warnings) & program_link_flags)
    real_findings = sorted(findings & real_experiment_flags)
    unknown = sorted((findings | warnings) - set(program_link_findings) - set(real_findings))
    return {
        "program_or_link_anomalies": program_link_findings,
        "real_experiment_anomalies": real_findings,
        "unclassified_anomalies": unknown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Huawei registry refresh under ordered sequence semantics.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--outputs-root", required=True)
    parser.add_argument("--benchmark-output", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", required=True)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--hire-planner-mode", default="openai_hire_plan")
    parser.add_argument("--oracle-budget-cap", type=int, default=4)
    parser.add_argument("--pair-repeat", type=int, default=3)
    parser.add_argument("--oracle-repeat", type=int, default=3)
    parser.add_argument("--llm-repeat", type=int, default=3)
    parser.add_argument("--continue-on-anomaly", action="store_true", default=True)
    args = parser.parse_args()

    registry = load_json(args.registry)
    preflight_registry_runtime(registry)
    outputs_root = Path(args.outputs_root)
    benchmark_output = Path(args.benchmark_output)
    outputs_root.mkdir(parents=True, exist_ok=True)
    benchmark_output.mkdir(parents=True, exist_ok=True)
    workload_check_log = outputs_root / "huawei_workload_checks.jsonl"
    anomaly_log = outputs_root / "huawei_workload_anomalies.jsonl"

    suite_dirs: set[str] = set()
    for item in registry["workloads"]:
        workload_file = item["workload_file"]
        output_dir = item["output_dir"]
        workload_id = item.get("workload_id")
        if not workload_id:
            workload_meta = load_json(ROOT_DIR / workload_file)
            workload_id = workload_meta.get("workload_id", Path(workload_file).stem)
        output_path = ROOT_DIR / output_dir
        if output_path.exists():
            shutil.rmtree(output_path)
        suite_dir = suite_dir_for_workload(output_dir)
        if suite_dir:
            suite_dirs.add(suite_dir)
        run_cmd(
            [
                "python3",
                "-m",
                "src.bench_vision.huawei_single_model_benchmark",
                "--workload",
                workload_file,
                "--action-catalog",
                args.action_catalog,
                "--hardware-profile",
                args.hardware_profile,
                "--output-dir",
                output_dir,
                "--budget",
                str(args.budget),
                "--pair-repeat",
                str(args.pair_repeat),
                "--direct-planner-mode",
                "openai_direct",
                "--augmented-planner-mode",
                "openai_augmented",
                "--hire-planner-mode",
                args.hire_planner_mode,
                "--llm-model",
                args.llm_model,
                "--openai-api-base",
                args.openai_api_base,
                "--openai-api-key",
                args.openai_api_key,
                "--planner-timeout-s",
                str(args.planner_timeout_s),
                "--planner-connect-timeout-s",
                str(args.planner_connect_timeout_s),
                "--planner-max-retries",
                str(args.planner_max_retries),
                "--planner-retry-backoff-s",
                str(args.planner_retry_backoff_s),
            ],
            cwd=ROOT_DIR,
        )
        report = check_output_dir(output_path)
        report["workload_id"] = workload_id
        report["output_dir"] = str(output_path)
        append_jsonl(workload_check_log, report)
        if not report["ok"]:
            anomaly_groups = classify_anomaly(report)
            append_jsonl(
                anomaly_log,
                {
                    "workload_id": workload_id,
                    "output_dir": str(output_path),
                    "findings": report["findings"],
                    "warnings": report["warnings"],
                    **anomaly_groups,
                },
            )
            if not args.continue_on_anomaly:
                raise RuntimeError(
                    f"abnormal workload output detected for {workload_id}: findings={report['findings']}"
                )

    for suite_dir in sorted(suite_dirs):
        build_suite_merged_summary(ROOT_DIR / suite_dir)

    suite_inputs = [str(ROOT_DIR / suite_dir) for suite_dir in sorted(suite_dirs)]
    cmd = [
        "python3",
        "-m",
        "src.analysis.build_jetson_small_benchmark",
        "--output-dir",
        str(benchmark_output),
    ]
    for suite in suite_inputs:
        cmd.extend(["--input-suite", suite])
    run_cmd(cmd, cwd=ROOT_DIR)

    run_cmd(
        [
            "python3",
            "-m",
            "src.analysis.plot_jetson_small_benchmark",
            "--benchmark-dir",
            str(benchmark_output),
        ],
        cwd=ROOT_DIR,
    )

    run_cmd(
        [
            "python3",
            "-m",
            "src.analysis.run_huawei_oracle_and_repeats",
            "--registry",
            args.registry,
            "--action-catalog",
            args.action_catalog,
            "--outputs-root",
            str(outputs_root),
            "--hardware-profile",
            args.hardware_profile,
            "--budget",
            str(args.budget),
            "--oracle-budget-cap",
            str(args.oracle_budget_cap),
            "--oracle-repeat",
            str(args.oracle_repeat),
            "--llm-repeat",
            str(args.llm_repeat),
            "--llm-model",
            args.llm_model,
            "--openai-api-base",
            args.openai_api_base,
            "--openai-api-key",
            args.openai_api_key,
            "--planner-timeout-s",
            str(args.planner_timeout_s),
            "--planner-connect-timeout-s",
            str(args.planner_connect_timeout_s),
            "--planner-max-retries",
            str(args.planner_max_retries),
            "--planner-retry-backoff-s",
            str(args.planner_retry_backoff_s),
        ],
        cwd=ROOT_DIR,
    )


if __name__ == "__main__":
    main()
