from __future__ import annotations

import argparse
from itertools import combinations

from src.common.io_utils import write_csv
from src.runners.pair_action_runner import run_pair_action
from src.runners.utils import build_adapter, list_json_files, list_jsonl_files, load_action_specs, load_hardware, load_prompts, load_workload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--workload")
    parser.add_argument("--workload-dir")
    parser.add_argument("--action-a")
    parser.add_argument("--action-b")
    parser.add_argument("--action-catalog")
    parser.add_argument("--prompt-set")
    parser.add_argument("--prompt-dir")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--raw-out", default="outputs/pair_action/raw.jsonl")
    parser.add_argument("--summary-out", default="outputs/pair_action/summary.csv")
    args = parser.parse_args()
    hardware = load_hardware(args.hardware)
    workload_paths = [args.workload] if args.workload else list_json_files(args.workload_dir)
    if args.action_a and args.action_b:
        pairs = [(args.action_a, args.action_b)]
    else:
        actions = list(load_action_specs(args.action_catalog).keys())
        pairs = list(combinations(actions, 2))
    if args.prompt_set:
        prompt_paths = [args.prompt_set]
    else:
        prompt_paths = list_jsonl_files(args.prompt_dir)
    summaries = []
    for workload_path in workload_paths:
        workload = load_workload(workload_path)
        prompt_path = prompt_paths[0]
        if args.prompt_dir:
            phase = "long" if "long" in workload.workload_id else "short"
            matched = [p for p in prompt_paths if phase in p or "qa" in p]
            if matched:
                prompt_path = matched[0]
        prompts = load_prompts(prompt_path)
        for action_a, action_b in pairs:
            adapter = build_adapter(hardware)
            rows = run_pair_action(
                workload,
                hardware,
                prompts,
                adapter,
                action_a,
                action_b,
                args.raw_out,
                "/tmp/ignore_pair.csv",
                repeat=args.repeat,
            )
            summaries.append(
                {
                    "workload_id": workload.workload_id,
                    "action_a": action_a,
                    "action_b": action_b,
                    "median_ttft_ms": sorted(r["ttft_ms"] for r in rows)[len(rows) // 2],
                    "median_e2e_ms": sorted(r["e2e_ms"] for r in rows)[len(rows) // 2],
                    "median_decode_tps": sorted(r["decode_tps"] for r in rows)[len(rows) // 2],
                    "median_peak_mem_mb": sorted(r["peak_mem_mb"] for r in rows)[len(rows) // 2],
                    "quality_pass_rate": sum(1 for r in rows if r["quality_ok"]) / len(rows),
                    "success_rate": sum(1 for r in rows if r["success"]) / len(rows),
                }
            )
    write_csv(args.summary_out, summaries)


if __name__ == "__main__":
    main()
