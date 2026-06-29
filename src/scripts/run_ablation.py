from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def prompt_for_workload(workload_path: str, prompt_short: str, prompt_long: str, prompt_qa: str) -> str:
    workload_name = Path(workload_path).stem
    if "prefill_long" in workload_name:
        return prompt_long
    if "decode" in workload_name:
        return prompt_qa
    return prompt_short


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def rewrite_planner_name(path: Path, planner_name: str) -> None:
    import csv

    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    for row in rows:
        row["planner"] = planner_name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--workloads", nargs="+", required=True)
    parser.add_argument("--prompt-short", required=True)
    parser.add_argument("--prompt-long", required=True)
    parser.add_argument("--prompt-qa", required=True)
    parser.add_argument("--single-summary", required=True)
    parser.add_argument("--pair-summary", required=True)
    parser.add_argument("--gain-model-path", required=True)
    parser.add_argument("--interaction-model-path", required=True)
    parser.add_argument("--zero-interaction-model-path")
    parser.add_argument("--planner-config", required=True)
    parser.add_argument("--no-llm-config")
    parser.add_argument("--no-exploration-config")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    variants = [("full", args.planner_config, args.interaction_model_path)]
    if args.no_llm_config:
        variants.append(("no_llm_prior", args.no_llm_config, args.interaction_model_path))
    if args.no_exploration_config:
        variants.append(("no_exploration", args.no_exploration_config, args.interaction_model_path))
    if args.zero_interaction_model_path:
        variants.append(("no_interaction", args.planner_config, args.zero_interaction_model_path))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for variant_name, planner_config, interaction_model in variants:
        for workload in args.workloads:
            workload_stem = Path(workload).stem
            prompt_set = prompt_for_workload(workload, args.prompt_short, args.prompt_long, args.prompt_qa)
            summary_out = out_dir / f"{variant_name}__{workload_stem}.csv"
            raw_out = out_dir / f"{variant_name}_raw.jsonl"
            cmd = [
                sys.executable,
                "-m",
                "src.scripts.run_planner",
                "--planner",
                "taco_closed_loop",
                "--hardware",
                args.hardware,
                "--workload",
                workload,
                "--prompt-set",
                prompt_set,
                "--action-catalog",
                args.action_catalog,
                "--planner-config",
                planner_config,
                "--single-summary",
                args.single_summary,
                "--pair-summary",
                args.pair_summary,
                "--gain-model-path",
                args.gain_model_path,
                "--interaction-model-path",
                interaction_model,
                "--budget",
                "3",
                "--raw-out",
                str(raw_out),
                "--summary-out",
                str(summary_out),
            ]
            run(cmd)
            rewrite_planner_name(summary_out, variant_name)


if __name__ == "__main__":
    main()
