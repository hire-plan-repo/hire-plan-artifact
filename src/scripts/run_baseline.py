from __future__ import annotations

import argparse

from src.runners.baseline_runner import run_baseline
from src.runners.utils import build_adapter, load_hardware, load_prompts, load_workload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--prompt-set", required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    hardware = load_hardware(args.hardware)
    workload = load_workload(args.workload)
    prompts = load_prompts(args.prompt_set)
    adapter = build_adapter(hardware)
    run_baseline(
        workload,
        hardware,
        prompts,
        adapter,
        "outputs/baseline/raw.jsonl",
        "outputs/baseline/summary.csv",
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()

