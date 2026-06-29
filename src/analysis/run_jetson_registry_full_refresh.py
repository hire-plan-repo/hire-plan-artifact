from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.jetson_single_model_benchmark import load_json


def run_cmd(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def suite_dir_for_workload(output_dir: str) -> str | None:
    parts = Path(output_dir).parts
    if len(parts) < 2:
        return None
    if parts[0] != "outputs":
        return None
    if len(parts) == 2:
        return None
    return str(Path(*parts[:2]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Full Jetson registry refresh under ordered sequence semantics.")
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
    parser.add_argument("--oracle-budget-cap", type=int, default=4)
    parser.add_argument("--pair-repeat", type=int, default=3)
    parser.add_argument("--oracle-repeat", type=int, default=3)
    parser.add_argument("--llm-repeat", type=int, default=3)
    args = parser.parse_args()

    registry = load_json(args.registry)
    outputs_root = Path(args.outputs_root)
    benchmark_output = Path(args.benchmark_output)

    suite_dirs: set[str] = set()
    for item in registry["workloads"]:
        workload_file = item["workload_file"]
        output_dir = item["output_dir"]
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
                "src.bench_vision.jetson_single_model_benchmark",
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
                "openai_hire_plan",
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
            "src/analysis/run_jetson_oracle_and_repeats.py",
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
