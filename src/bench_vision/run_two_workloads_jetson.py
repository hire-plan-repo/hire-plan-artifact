from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two Jetson workloads and merge summaries.")
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--single-workload", required=True)
    parser.add_argument("--offline-workload", required=True)
    parser.add_argument("--single-output", required=True)
    parser.add_argument("--offline-output", required=True)
    parser.add_argument("--merged-output", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", default="")
    parser.add_argument("--direct-planner-mode", default="openai_direct")
    parser.add_argument("--augmented-planner-mode", default="openai_augmented")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    action_catalog = root_dir / "configs/vision_actions/jetson_action_catalog.json"
    workloads = [
        (Path(args.single_workload), Path(args.single_output)),
        (Path(args.offline_workload), Path(args.offline_output)),
    ]

    for workload_path, output_dir in workloads:
        cmd = [
            "python3",
            "-m",
            "src.bench_vision.jetson_single_model_benchmark",
            "--workload",
            str(workload_path),
            "--action-catalog",
            str(action_catalog),
            "--output-dir",
            str(output_dir),
            "--budget",
            "3",
            "--direct-planner-mode",
            args.direct_planner_mode,
            "--augmented-planner-mode",
            args.augmented_planner_mode,
            "--llm-model",
            args.llm_model,
            "--openai-api-base",
            args.openai_api_base,
        ]
        if args.openai_api_key:
            cmd.extend(["--openai-api-key", args.openai_api_key])
        subprocess.run(cmd, cwd=root_dir, check=True)

    merged_output = Path(args.merged_output)
    merged_summary = merged_output / "summary"
    merged_summary.mkdir(parents=True, exist_ok=True)

    for name in ["baseline.csv", "single_action.csv", "pair_action.csv", "sequence_results.csv"]:
        rows = []
        rows.extend(load_csv(Path(args.single_output) / "summary" / name))
        rows.extend(load_csv(Path(args.offline_output) / "summary" / name))
        write_csv(merged_summary / name, rows)


if __name__ == "__main__":
    main()
