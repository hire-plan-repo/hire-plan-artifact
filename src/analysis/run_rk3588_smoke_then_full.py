from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_cmd(cmd: list[str]) -> int:
    proc = subprocess.run(cmd, cwd=ROOT_DIR)
    return proc.returncode


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RK3588 smoke checks, then launch full 30-workload registry with periodic anomaly checks.")
    parser.add_argument("--smoke-output", action="append", required=True, help="Smoke output dir to verify before full run. Can be repeated.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--outputs-root", required=True)
    parser.add_argument("--benchmark-output", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", required=True)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--pair-repeat", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--oracle-budget-cap", type=int, default=4)
    parser.add_argument("--oracle-repeat", type=int, default=3)
    parser.add_argument("--llm-repeat", type=int, default=3)
    parser.add_argument("--monitor-interval-s", type=int, default=120)
    args = parser.parse_args()

    smoke_check = [
        "python3",
        "-m",
        "src.analysis.check_rk3588_outputs",
    ]
    for output_dir in args.smoke_output:
        smoke_check.extend(["--output", output_dir])
    if run_cmd(smoke_check) != 0:
        raise SystemExit("smoke outputs still have anomalies; refusing to start full run")

    full_cmd = [
        "python3",
        "-m",
        "src.analysis.run_rk3588_registry_full_refresh",
        "--registry",
        args.registry,
        "--action-catalog",
        args.action_catalog,
        "--outputs-root",
        args.outputs_root,
        "--benchmark-output",
        args.benchmark_output,
        "--llm-model",
        args.llm_model,
        "--openai-api-base",
        args.openai_api_base,
        "--openai-api-key",
        args.openai_api_key,
        "--budget",
        str(args.budget),
        "--pair-repeat",
        str(args.pair_repeat),
        "--planner-timeout-s",
        str(args.planner_timeout_s),
        "--planner-connect-timeout-s",
        str(args.planner_connect_timeout_s),
        "--planner-max-retries",
        str(args.planner_max_retries),
        "--planner-retry-backoff-s",
        str(args.planner_retry_backoff_s),
        "--oracle-budget-cap",
        str(args.oracle_budget_cap),
        "--oracle-repeat",
        str(args.oracle_repeat),
        "--llm-repeat",
        str(args.llm_repeat),
    ]

    proc = subprocess.Popen(full_cmd, cwd=ROOT_DIR)
    try:
        while True:
            if proc.poll() is not None:
                if proc.returncode != 0:
                    raise SystemExit(proc.returncode)
                break
            code = run_cmd(
                [
                    "python3",
                    "-m",
                    "src.analysis.check_rk3588_outputs",
                    "--registry",
                    args.registry,
                ]
            )
            if code != 0:
                append_jsonl(
                    Path(args.outputs_root) / "rk3588_monitor_findings.jsonl",
                    {
                        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "status": "anomaly_detected",
                        "registry": args.registry,
                    },
                )
            time.sleep(args.monitor_interval_s)
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    main()
