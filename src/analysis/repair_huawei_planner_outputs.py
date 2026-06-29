from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.huawei_single_model_benchmark import (
    LLMPlanner,
    collect_images,
    clip_sequence_to_budget,
    evaluate_sequence,
    finalize_sequence_for_workload,
    legal_actions_for_workload,
    load_action_specs,
    load_json,
    summarize_rows,
    write_csv,
    write_json,
)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_hardware_profile(path: Path, hardware_id: str) -> dict:
    if path.suffix == ".json":
        return load_json(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("hardware_id") == hardware_id:
            return row
    raise RuntimeError(f"could not find hardware_id={hardware_id} in {path}")


def output_map_from_registry(registry_path: Path) -> dict[str, tuple[dict, Path]]:
    registry = load_json(registry_path)
    result = {}
    for item in registry["workloads"]:
        workload_ref = item.get("workload_path") or item.get("config_path") or item.get("workload_file")
        if not workload_ref:
            raise RuntimeError(f"registry item missing workload path field: {item}")
        workload_path = ROOT_DIR / workload_ref
        workload = load_json(workload_path)
        result[workload["workload_id"]] = (workload, ROOT_DIR / item["output_dir"])
    return result


def has_planner_fallback(output_dir: Path) -> bool:
    raw_rows = read_jsonl(output_dir / "raw" / "sequence_results.jsonl")
    return any("planner_error_fallback" in str(row.get("notes", "")) for row in raw_rows)


def repair_one(
    workload: dict,
    output_dir: Path,
    action_catalog: list[dict],
    action_specs: dict,
    hardware_profile: dict,
    args: argparse.Namespace,
) -> dict:
    summary_dir = output_dir / "summary"
    raw_dir = output_dir / "raw"
    plan_dir = output_dir / "planning"
    tegra_dir = output_dir / "tegrastats"

    baseline_summary = read_csv_rows(summary_dir / "baseline.csv")[0]
    single_summary = read_csv_rows(summary_dir / "single_action.csv")
    pair_summary = read_csv_rows(summary_dir / "pair_action.csv")
    existing_raw_rows = read_jsonl(raw_dir / "sequence_results.jsonl")

    reference_accuracy = float(baseline_summary.get("accuracy_value", 0.0))
    if reference_accuracy <= 0:
        reference_accuracy = float(workload.get("reference_accuracy", 0.0))
    image_paths = collect_images(
        workload["dataset_dir"],
        limit=max(32, int(workload.get("measure_runs", 1)), int(workload.get("quality_eval_num_images", 32))),
    )
    if not image_paths:
        raise RuntimeError(f"no images found under dataset_dir={workload['dataset_dir']}")

    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)
    repaired_rows = []
    repaired_plans = {}
    for planner_name, planner_mode in [
        ("llm_direct", "openai_direct"),
        ("llm_augmented", "openai_augmented"),
        ("hire_plan", "openai_hire_plan"),
    ]:
        planner = LLMPlanner(
            planner_mode=planner_mode,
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
        raw_sequence = clip_sequence_to_budget(plan["sequence"], args.budget)
        sequence, legal, legal_msg, sanitize_notes = finalize_sequence_for_workload(
            raw_sequence,
            workload,
            action_specs,
            args.budget,
        )
        if sanitize_notes:
            plan["raw_sequence"] = raw_sequence
            plan["sanitized_sequence"] = sequence
            plan["sequence_sanitized"] = True
            prior_reason = str(plan.get("reason", "")).strip()
            plan["reason"] = f"{prior_reason} [sanitized: {' | '.join(sanitize_notes)}]".strip()
        else:
            plan["sequence_sanitized"] = False

        row = evaluate_sequence(
            run_type=planner_name,
            workload=workload,
            sequence=sequence,
            legal=legal,
            legal_msg=legal_msg,
            image_paths=image_paths,
            tegra_dir=tegra_dir,
            reference_accuracy=reference_accuracy,
            repeat_idx=1,
            notes=plan.get("reason", ""),
            action_name="",
        )
        row["planner_tokens"] = plan.get("planner_tokens", 0)
        row["planner_latency_ms"] = plan.get("planner_latency_ms", 0.0)
        repaired_rows.append(row)
        repaired_plans[planner_name] = plan

    kept_raw_rows = [row for row in existing_raw_rows if row.get("run_type") not in {"llm_direct", "llm_augmented", "hire_plan"}]
    all_raw_rows = kept_raw_rows + repaired_rows
    sequence_summary = summarize_rows(
        all_raw_rows,
        ["run_type", "workload_id", "platform", "model_name", "task_family", "task_type", "task_subtype", "sequence"],
    )
    write_jsonl(raw_dir / "sequence_results.jsonl", all_raw_rows)
    write_csv(summary_dir / "sequence_results.csv", sequence_summary)
    for planner_name, plan in repaired_plans.items():
        write_json(plan_dir / f"{planner_name}_plan.json", plan)

    return {
        "workload_id": workload["workload_id"],
        "output_dir": str(output_dir),
        "repaired_planners": sorted(repaired_plans),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair Huawei LLM planner fallback rows without rerunning baseline/single/pair tables.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--workload-id", action="append", default=[])
    parser.add_argument("--only-fallback", action="store_true")
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--llm-model", default="claude-haiku-4-5-20251001")
    parser.add_argument("--openai-api-base", default="http://127.0.0.1:18094/v1/chat/completions")
    parser.add_argument("--openai-api-key", default="dummy")
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--status-jsonl", default="")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    action_catalog = load_json(Path(args.action_catalog))
    action_specs = load_action_specs(args.action_catalog)
    mapping = output_map_from_registry(Path(args.registry))
    selected = set(args.workload_id)
    hardware_profile = load_hardware_profile(Path(args.hardware_profile), "huawei_devboard")
    status_path = Path(args.status_jsonl) if args.status_jsonl else None

    for workload_id, (workload, output_dir) in mapping.items():
        if selected and workload_id not in selected:
            continue
        if args.only_fallback and not has_planner_fallback(output_dir):
            continue
        try:
            result = repair_one(workload, output_dir, action_catalog, action_specs, hardware_profile, args)
        except Exception as exc:
            result = {
                "workload_id": workload_id,
                "output_dir": str(output_dir),
                "repair_failed": True,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            if not args.continue_on_error:
                print(json.dumps(result, ensure_ascii=False), flush=True)
                raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if status_path:
            with status_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
