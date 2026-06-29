from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.jetson_single_model_benchmark import (
    LLMPlanner,
    collect_images,
    clip_sequence_to_budget,
    evaluate_sequence,
    legal_actions_for_workload,
    legal_sequence,
    load_action_specs,
    load_json,
    summarize_rows,
    write_csv,
    write_json,
)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_registry_workloads(registry_path: Path) -> list[dict]:
    registry = load_json(registry_path)
    items = []
    for item in registry["workloads"]:
        workload_file = Path(item["workload_file"])
        if workload_file.is_absolute():
            resolved = workload_file
        else:
            direct = ROOT_DIR / workload_file
            resolved = direct if direct.exists() else (registry_path.parent / workload_file)
        workload = load_json(resolved)
        items.append(
            {
                "workload": workload,
                "output_dir": item["output_dir"],
            }
        )
    return items


def print_progress(message: str) -> None:
    print(message, flush=True)


def ensure_hardware_profile(path: str) -> dict:
    profile_path = Path(path)
    if profile_path.suffix == ".json":
        return load_json(profile_path)
    rows = []
    for line in profile_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    matched = [r for r in rows if r.get("hardware_id") == "nvidia_devboard"]
    if not matched:
        raise RuntimeError("could not find nvidia_devboard in hardware profile jsonl")
    return matched[0]


def build_hire_plan_and_measure(
    workload: dict,
    suite_output_dir: Path,
    action_catalog: list[dict],
    action_specs: dict,
    hardware_profile: dict,
    args,
) -> tuple[dict, dict]:
    source_summary_dir = suite_output_dir / "summary"
    baseline_summary = read_csv_rows(source_summary_dir / "baseline.csv")[0]
    single_summary = read_csv_rows(source_summary_dir / "single_action.csv")
    pair_summary = read_csv_rows(source_summary_dir / "pair_action.csv")
    reference_accuracy = float(baseline_summary["accuracy_value"])

    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)
    planner = LLMPlanner(
        planner_mode="openai_hire_plan",
        budget=args.budget,
        model_name=args.llm_model,
        api_base=args.openai_api_base,
        api_key=args.openai_api_key,
        request_timeout_s=args.planner_timeout_s,
        max_retries=args.planner_max_retries,
        retry_backoff_s=args.planner_retry_backoff_s,
        connect_timeout_s=args.planner_connect_timeout_s,
    )
    plan = planner.plan(
        workload,
        hardware_profile,
        legal_actions,
        baseline_summary,
        single_summary,
        pair_summary,
        action_specs,
    )
    sequence = clip_sequence_to_budget(plan["sequence"], args.budget)
    legal, legal_msg = legal_sequence(sequence, workload, action_specs, args.budget)

    rerun_root = Path(args.output_root) / "jetson_hire_plan_actual_full30_20260522" / workload["workload_id"]
    raw_dir = rerun_root / "raw"
    summary_dir = rerun_root / "summary"
    tegra_dir = rerun_root / "tegrastats"
    plan_dir = rerun_root / "planning"
    for d in (raw_dir, summary_dir, tegra_dir, plan_dir):
        d.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(
        workload["dataset_dir"],
        limit=max(
            32,
            workload["measure_runs"],
            int(workload.get("quality_eval_num_images", 32)),
        ),
    )
    if not image_paths:
        raise RuntimeError(f"no images found under dataset_dir={workload['dataset_dir']}")

    rows = []
    for repeat_idx in range(1, workload["repeat_runs"] + 1):
        row = evaluate_sequence(
            run_type="hire_plan",
            workload=workload,
            sequence=sequence,
            legal=legal,
            legal_msg=legal_msg,
            image_paths=image_paths,
            tegra_dir=tegra_dir,
            reference_accuracy=reference_accuracy,
            repeat_idx=repeat_idx,
            notes=plan.get("reason", ""),
            action_name="",
        )
        row["planner_tokens"] = plan.get("planner_tokens", 0)
        row["planner_latency_ms"] = plan.get("planner_latency_ms", 0.0)
        row["policy_name"] = plan.get("policy_name", "")
        row["candidate_source"] = plan.get("candidate_source", "")
        rows.append(row)
        append_jsonl(raw_dir / "hire_plan_sequence_results.jsonl", row)

    summary = summarize_rows(rows, ["run_type", "workload_id", "platform", "model_name", "sequence"])[0]
    summary["planner_tokens"] = plan.get("planner_tokens", 0)
    summary["planner_latency_ms"] = plan.get("planner_latency_ms", 0.0)
    summary["policy_name"] = plan.get("policy_name", "")
    summary["candidate_source"] = plan.get("candidate_source", "")
    write_csv(summary_dir / "hire_plan_sequence_results.csv", [summary])
    write_json(plan_dir / "hire_plan_plan.json", plan)

    manifest = {
        "workload_id": workload["workload_id"],
        "source_suite_output_dir": str(suite_output_dir),
        "rerun_output_dir": str(rerun_root),
        "sequence": sequence,
        "policy_name": plan.get("policy_name", ""),
        "candidate_source": plan.get("candidate_source", ""),
    }
    write_json(rerun_root / "manifest.json", manifest)
    return plan, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Actual Jetson re-measurement for HiRE-Plan on full 30 workloads.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", required=True)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    args = parser.parse_args()

    registry_items = load_registry_workloads(Path(args.registry))
    action_catalog = load_json(args.action_catalog)
    action_specs = load_action_specs(args.action_catalog)
    hardware_profile = ensure_hardware_profile(args.hardware_profile)

    out_rows = []
    total = len(registry_items)
    for idx, item in enumerate(registry_items, start=1):
        workload = item["workload"]
        suite_output_dir = ROOT_DIR / item["output_dir"]
        print_progress(
            f"[HiRE-Actual][{idx}/{total}] planning+measuring workload_id={workload['workload_id']} "
            f"scenario={workload['scenario']} task={workload['task_type']}"
        )
        plan, summary = build_hire_plan_and_measure(
            workload=workload,
            suite_output_dir=suite_output_dir,
            action_catalog=action_catalog,
            action_specs=action_specs,
            hardware_profile=hardware_profile,
            args=args,
        )
        out_rows.append(summary)
        print_progress(
            f"[HiRE-Actual][{idx}/{total}] done workload_id={workload['workload_id']} "
            f"sequence={json.loads(summary['sequence'])} "
            f"legal={summary['legal_rate']} exec={summary['execution_success_rate']} "
            f"quality={summary['quality_pass_rate']} policy={plan.get('policy_name','')}"
        )

    merged_dir = ROOT_DIR / args.output_root / "jetson_hire_plan_actual_full30_20260522" / "summary"
    merged_dir.mkdir(parents=True, exist_ok=True)
    write_csv(merged_dir / "hire_plan_actual_full30_summary.csv", out_rows)
    print_progress(f"[HiRE-Actual] finished all workloads merged_summary={merged_dir / 'hire_plan_actual_full30_summary.csv'}")


if __name__ == "__main__":
    main()
