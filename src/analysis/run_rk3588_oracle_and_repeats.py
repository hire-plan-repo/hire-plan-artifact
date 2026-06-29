from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.rk3588_single_model_benchmark import (
    LLMPlanner,
    collect_images,
    clip_sequence_to_budget,
    effective_budget_limit,
    evaluate_sequence,
    evaluate_sequence_cached,
    legal_actions_for_workload,
    legal_sequence,
    load_action_specs,
    load_json,
    primary_metric_name,
    quality_eval_image_paths,
    summarize_rows,
)


def infer_hardware_profile(output_dir: Path, fallback_profile: str) -> dict:
    expanded = output_dir / "hardware_profile_expanded.json"
    if expanded.exists():
        return load_json(expanded)
    profile_path = Path(fallback_profile)
    if profile_path.suffix == ".json":
        return load_json(profile_path)
    rows = []
    for line in profile_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    matched = [r for r in rows if r.get("hardware_id") == "rockchip_devboard"]
    if not matched:
        raise RuntimeError("could not find rockchip_devboard in hardware profile jsonl")
    return matched[0]


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return read_csv_rows(path)


def already_completed_oracle(summary_dir: Path) -> bool:
    oracle_csv = summary_dir / "oracle_candidates.csv"
    oracle_plan = summary_dir.parent / "planning" / "oracle_plan.json"
    return oracle_csv.exists() and oracle_plan.exists()


def already_completed_repeats(summary_dir: Path) -> bool:
    repeat_csv = summary_dir / "llm_repeated_sequence_results.csv"
    repeat_plan = summary_dir.parent / "planning" / "llm_repeat_plans.json"
    return repeat_csv.exists() and repeat_plan.exists()


def find_existing_output_map(outputs_root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for manifest in outputs_root.glob("**/manifest.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            continue
        wid = data.get("workload_id")
        if wid and wid not in mapping:
            mapping[wid] = manifest.parent
    return mapping


def normalize_existing_pair_sequences(rows: list[dict]) -> set[tuple[str, ...]]:
    existing = set()
    for row in rows:
        seq = tuple(a for a in [row.get("action_a", ""), row.get("action_b", "")] if a)
        if seq:
            existing.add(seq)
    return existing


def run_oracle_for_workload(
    workload: dict,
    output_dir: Path,
    action_catalog: list[dict],
    action_specs: dict,
    hardware_profile: dict,
    budget: int,
    oracle_budget_cap: int,
    oracle_repeat: int,
) -> tuple[dict, list[dict]]:
    del hardware_profile
    summary_dir = output_dir / "summary"
    raw_dir = output_dir / "raw"
    tegra_dir = output_dir / "tegrastats"
    plan_dir = output_dir / "planning"

    baseline_summary = read_csv_rows(summary_dir / "baseline.csv")[0]
    single_summary = read_csv_rows(summary_dir / "single_action.csv")
    pair_summary = read_csv_rows(summary_dir / "pair_action.csv")
    metric_name = primary_metric_name(workload)
    reference_accuracy = float(baseline_summary["accuracy_value"])

    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)
    legal_ids = [a["action_id"] for a in legal_actions]
    oracle_depth = effective_budget_limit(oracle_budget_cap if oracle_budget_cap > 0 else budget, len(legal_ids))
    existing_pairs = normalize_existing_pair_sequences(pair_summary)
    image_paths = collect_images(
        workload["dataset_dir"],
        limit=max(32, workload["measure_runs"], int(workload.get("quality_eval_num_images", 32))),
    )
    if not image_paths:
        raise RuntimeError(f"no images found under dataset_dir={workload['dataset_dir']}")

    oracle_rows = []
    oracle_eval_cache: dict[str, dict] = {}
    oracle_candidates = []
    if oracle_depth > 0 and len(legal_ids) >= oracle_depth:
        for combo in itertools.permutations(legal_ids, oracle_depth):
            ok, _ = legal_sequence(list(combo), workload, action_specs, budget)
            if ok:
                oracle_candidates.append(combo)

    for combo in oracle_candidates:
        for repeat_idx in range(1, oracle_repeat + 1):
            row = evaluate_sequence_cached(
                cache=oracle_eval_cache,
                run_type="oracle_candidate",
                workload=workload,
                sequence=list(combo),
                legal=True,
                legal_msg="",
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=repeat_idx,
                notes=f"oracle length-{oracle_depth} measurement",
                action_name="",
            )
            oracle_rows.append(row)
            append_jsonl(raw_dir / "oracle_candidates.jsonl", row)

    oracle_summary = summarize_rows(
        oracle_rows,
        ["run_type", "workload_id", "platform", "model_name", "sequence"],
    )
    candidate_rows = [
        {
            "source": "baseline",
            "sequence": "[]",
            metric_name: float(baseline_summary[metric_name]),
            "accuracy_value": float(baseline_summary["accuracy_value"]),
        }
    ]
    for row in single_summary:
        candidate_rows.append(
            {
                "source": "single_action",
                "sequence": json.dumps([row["action"]], ensure_ascii=False),
                metric_name: float(row[metric_name]),
                "accuracy_value": float(row["accuracy_value"]),
            }
        )
    for row in pair_summary:
        candidate_rows.append(
            {
                "source": "pair_action",
                "sequence": json.dumps([row["action_a"], row["action_b"]], ensure_ascii=False),
                metric_name: float(row[metric_name]),
                "accuracy_value": float(row["accuracy_value"]),
            }
        )
    for row in oracle_summary:
        candidate_rows.append(
            {
                "source": "oracle_candidate",
                "sequence": row["sequence"],
                metric_name: float(row[metric_name]),
                "accuracy_value": float(row["accuracy_value"]),
            }
        )
    oracle_best = max(candidate_rows, key=lambda r: float(r[metric_name]))

    oracle_plan = {
        "planner": "oracle_search",
        "budget": budget,
        "oracle_budget_cap": oracle_budget_cap,
        "oracle_search_depth": oracle_depth,
        "num_length3_candidates": len(oracle_candidates),
        "num_existing_pair_entries": len(existing_pairs),
        "best_source": oracle_best["source"],
        "best_sequence": json.loads(oracle_best["sequence"]),
        "best_metric_name": metric_name,
        "best_metric_value": float(oracle_best[metric_name]),
    }
    write_csv(summary_dir / "oracle_candidates.csv", oracle_summary)
    write_json(plan_dir / "oracle_plan.json", oracle_plan)
    return oracle_plan, oracle_summary


def run_repeated_llm_for_workload(
    workload: dict,
    output_dir: Path,
    action_catalog: list[dict],
    action_specs: dict,
    hardware_profile: dict,
    budget: int,
    llm_model: str,
    api_base: str,
    api_key: str,
    repeats: int,
    planner_timeout_s: int,
    planner_connect_timeout_s: int,
    planner_max_retries: int,
    planner_retry_backoff_s: float,
) -> tuple[list[dict], list[dict]]:
    summary_dir = output_dir / "summary"
    raw_dir = output_dir / "raw"
    tegra_dir = output_dir / "tegrastats"
    plan_dir = output_dir / "planning"

    baseline_summary = read_csv_rows(summary_dir / "baseline.csv")[0]
    single_summary = read_csv_rows(summary_dir / "single_action.csv")
    pair_summary = read_csv_rows(summary_dir / "pair_action.csv")
    image_paths = collect_images(
        workload["dataset_dir"],
        limit=max(32, workload["measure_runs"], int(workload.get("quality_eval_num_images", 32))),
    )
    reference_accuracy = float(baseline_summary["accuracy_value"])
    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)

    repeated_rows = []
    plan_records = []
    repeat_eval_cache: dict[str, dict] = {}
    for planner_name, planner_mode in [
        ("llm_direct", "openai_direct"),
        ("llm_augmented", "openai_augmented"),
        ("hire_plan", "openai_hire_plan"),
    ]:
        for rep_idx in range(1, repeats + 1):
            planner = LLMPlanner(
                planner_mode=planner_mode,
                budget=budget,
                model_name=llm_model,
                api_base=api_base,
                api_key=api_key,
                request_timeout_s=planner_timeout_s,
                max_retries=planner_max_retries,
                retry_backoff_s=planner_retry_backoff_s,
                connect_timeout_s=planner_connect_timeout_s,
            )
            try:
                plan = planner.plan(
                    workload,
                    hardware_profile,
                    legal_actions,
                    baseline_summary,
                    single_summary,
                    pair_summary,
                    action_specs,
                )
            except Exception as exc:
                plan = {
                    "sequence": [],
                    "reason": f"planner_error: {exc}",
                    "planner_tokens": 0,
                    "planner_latency_ms": 0.0,
                    "planner_error": str(exc),
                }
            sequence = clip_sequence_to_budget(plan["sequence"], budget)
            legal, legal_msg = legal_sequence(sequence, workload, action_specs, budget)
            row = evaluate_sequence_cached(
                cache=repeat_eval_cache,
                run_type=f"{planner_name}_repeat",
                workload=workload,
                sequence=sequence,
                legal=legal,
                legal_msg=legal_msg,
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=rep_idx,
                notes=plan.get("reason", ""),
                action_name="",
            )
            quality_pass = row["quality_pass"]
            row["planner_name"] = planner_name
            row["plan_repeat_idx"] = rep_idx
            row["planner_tokens"] = plan.get("planner_tokens", 0)
            row["planner_latency_ms"] = plan.get("planner_latency_ms", 0.0)
            repeated_rows.append(row)
            append_jsonl(raw_dir / "llm_repeated_sequence_results.jsonl", row)
            plan_records.append(
                {
                    "planner_name": planner_name,
                    "plan_repeat_idx": rep_idx,
                    "sequence": sequence,
                    "legal": legal,
                    "quality_pass": quality_pass,
                    "metric_name": primary_metric_name(workload),
                    "metric_value": row[primary_metric_name(workload)],
                    "reason": plan.get("reason", "") if legal else legal_msg,
                    "policy_name": plan.get("policy_name", ""),
                    "candidate_source": plan.get("candidate_source", ""),
                }
            )

    repeated_summary = summarize_rows(
        repeated_rows,
        ["run_type", "workload_id", "platform", "model_name", "planner_name", "sequence"],
    )
    write_csv(summary_dir / "llm_repeated_sequence_results.csv", repeated_summary)
    write_json(plan_dir / "llm_repeat_plans.json", plan_records)
    return repeated_rows, repeated_summary


def summarize_repeat_consistency(workload_id: str, repeated_rows: list[dict]) -> list[dict]:
    metric_name = primary_metric_name({"scenario": "offline" if "offline" in workload_id else "single_stream"})
    grouped = {}
    for row in repeated_rows:
        grouped.setdefault(row["planner_name"], []).append(row)

    summary = []
    for planner_name, rows in grouped.items():
        sequences = [row["sequence"] for row in rows]
        most_common = max(set(sequences), key=sequences.count) if sequences else "[]"
        metrics = [float(row[metric_name]) for row in rows]
        summary.append(
            {
                "workload_id": workload_id,
                "planner_name": planner_name,
                "num_replans": len(rows),
                "unique_sequence_count": len(set(sequences)),
                "most_common_sequence": most_common,
                "most_common_ratio": round(sequences.count(most_common) / len(sequences), 4) if sequences else 0.0,
                "metric_name": metric_name,
                "metric_min": round(min(metrics), 4) if metrics else 0.0,
                "metric_max": round(max(metrics), 4) if metrics else 0.0,
                "metric_range": round(max(metrics) - min(metrics), 4) if metrics else 0.0,
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RK3588 Oracle search and repeated LLM planning experiments.")
    parser.add_argument("--registry", required=True, help="Path to canonical RK3588 workload registry JSON.")
    parser.add_argument("--action-catalog", required=True, help="Path to RK3588 action catalog JSON.")
    parser.add_argument("--outputs-root", required=True, help="Path to outputs root containing workload manifests.")
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--oracle-budget-cap", type=int, default=4, help="Cap Oracle search depth for tractability. Use 0 to fall back to --budget.")
    parser.add_argument("--oracle-repeat", type=int, default=3)
    parser.add_argument("--llm-repeat", type=int, default=3)
    parser.add_argument("--llm-model", default="gpt-5")
    parser.add_argument("--openai-api-base", default="https://api.openai.com/v1/responses")
    parser.add_argument("--openai-api-key", default="")
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Skip per-workload steps whose output files already exist.")
    args = parser.parse_args()

    random.seed(args.seed)
    registry = load_json(args.registry)
    action_catalog = load_json(args.action_catalog)
    action_specs = load_action_specs(args.action_catalog)
    outputs_root = Path(args.outputs_root)
    output_map = find_existing_output_map(outputs_root)

    master_oracle_rows = []
    master_repeat_summary = []
    problems = []

    for item in registry["workloads"]:
        workload = load_json(item["workload_file"])
        workload_id = workload["workload_id"]
        output_dir = ROOT_DIR / item["output_dir"] if item.get("output_dir") else output_map.get(workload_id)
        if output_dir is None:
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "missing_output_dir",
                    "severity": "high",
                    "details": f"Could not locate output manifest for {workload_id}",
                }
            )
            continue
        hardware_profile = infer_hardware_profile(output_dir, args.hardware_profile)
        summary_dir = output_dir / "summary"
        try:
            if args.resume and already_completed_oracle(summary_dir):
                oracle_plan = json.loads((output_dir / "planning" / "oracle_plan.json").read_text(encoding="utf-8"))
            else:
                oracle_plan, _ = run_oracle_for_workload(
                    workload,
                    output_dir,
                    action_catalog,
                    action_specs,
                    hardware_profile,
                    args.budget,
                    args.oracle_budget_cap,
                    args.oracle_repeat,
                )
            master_oracle_rows.append(
                {
                    "workload_id": workload_id,
                    "oracle_best_sequence": json.dumps(oracle_plan["best_sequence"], ensure_ascii=False),
                    "oracle_best_metric_name": oracle_plan["best_metric_name"],
                    "oracle_best_metric_value": oracle_plan["best_metric_value"],
                    "oracle_num_length3_candidates": oracle_plan["num_length3_candidates"],
                }
            )
        except Exception as exc:
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "oracle_failed",
                    "severity": "high",
                    "details": f"{exc.__class__.__name__}: {exc}",
                }
            )
            continue

        try:
            if args.resume and already_completed_repeats(summary_dir):
                repeated_rows = safe_read_csv_rows(summary_dir / "llm_repeated_sequence_results.csv")
            else:
                repeated_rows, _ = run_repeated_llm_for_workload(
                    workload,
                    output_dir,
                    action_catalog,
                    action_specs,
                    hardware_profile,
                    args.budget,
                    args.llm_model,
                    args.openai_api_base,
                    args.openai_api_key,
                    args.llm_repeat,
                    args.planner_timeout_s,
                    args.planner_connect_timeout_s,
                    args.planner_max_retries,
                    args.planner_retry_backoff_s,
                )
            master_repeat_summary.extend(summarize_repeat_consistency(workload_id, repeated_rows))
        except Exception as exc:
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "llm_repeat_failed",
                    "severity": "high",
                    "details": f"{exc.__class__.__name__}: {exc}",
                }
            )

        registry_status = item.get("status", "ready")
        if "renamed_from" in registry_status:
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "workload_renamed",
                    "severity": "medium",
                    "details": registry_status,
                }
            )
        if workload["scenario"] == "offline" and workload["batch_size"] == 1 and ("offline_bs8" in item["workload_file"] or "offline_bs4" in item["workload_file"]):
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "batch_filename_mismatch",
                    "severity": "high",
                    "details": f"Original filename implied larger batch than actual batch_size={workload['batch_size']}",
                }
            )
        if workload["scenario"] == "offline" and workload["batch_size"] == 1:
            problems.append(
                {
                    "workload_id": workload_id,
                    "issue_type": "offline_batch1_interpretation",
                    "severity": "low",
                    "details": "Offline throughput measured with repeated single-item batching; note this explicitly in paper tables.",
                }
            )

    problems.insert(
        0,
        {
            "workload_id": "__global__",
            "issue_type": "execution_semantics",
            "severity": "info",
            "details": "Ordered stateful sequence execution is enabled; Oracle and repeated planning now evaluate order-sensitive sequences rather than unordered action subsets.",
        },
    )

    analysis_dir = outputs_root / "rk3588_registry_analysis"
    write_csv(analysis_dir / "oracle_summary.csv", master_oracle_rows)
    write_csv(analysis_dir / "llm_repeat_consistency.csv", master_repeat_summary)
    write_csv(analysis_dir / "workload_issues.csv", problems)
    write_json(
        analysis_dir / "registry_run_manifest.json",
        {
            "registry": args.registry,
            "budget": args.budget,
            "oracle_repeat": args.oracle_repeat,
            "llm_repeat": args.llm_repeat,
            "num_workloads": len(registry["workloads"]),
            "outputs_root": str(outputs_root),
        },
    )


if __name__ == "__main__":
    main()
