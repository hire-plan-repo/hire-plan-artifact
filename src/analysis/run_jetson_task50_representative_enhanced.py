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
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def load_plan(plan_path: Path) -> list[dict]:
    data = load_json(plan_path)
    return data.get("representative_workloads", [])


def is_safe_row(row: dict) -> bool:
    return (
        float(row.get("legal_rate", 0.0) or 0.0) >= 1.0
        and float(row.get("execution_success_rate", 0.0) or 0.0) >= 1.0
        and float(row.get("quality_pass_rate", 0.0) or 0.0) >= 1.0
    )


def primary_metric_name(workload: dict) -> str:
    return "offline_fps" if workload.get("scenario") == "offline" else "single_fps"


def known_risk_flags(workload: dict, seq: list[str]) -> list[str]:
    flags = []
    if "det_postprocess_tuning" in seq and workload.get("task_type") == "detection" and workload.get("scenario") == "offline":
        flags.append("offline_detection_postprocess_failure")
    if "aggressive_fp16_calib" in seq and workload.get("task_type") == "segmentation" and "provider_stability_guard" not in seq:
        flags.append("segmentation_fp16_instability")
    if (
        "workspace_expansion" in seq
        and "buffer_optimization" in seq
        and workload.get("scenario") == "offline"
        and int(workload.get("batch_size", 0) or 0) >= 8
    ):
        flags.append("offline_workspace_buffer_pressure")
    if "aggressive_fp16_calib" in seq and "small_channel_opt" in seq:
        flags.append("fp16_small_channel_conflict")
    return flags


def choose_best_row(rows: list[dict], metric: str) -> dict | None:
    if not rows:
        return None
    return max(rows, key=lambda r: float(r.get(metric, 0.0) or 0.0))


def choose_rule_based_sequence(workload: dict, safe_single: list[dict], safe_pair: list[dict]) -> tuple[list[str], str]:
    metric = primary_metric_name(workload)
    best_single = choose_best_row(safe_single, metric)
    riskless_pairs = []
    for row in safe_pair:
        seq = [row["action_a"], row["action_b"]]
        if known_risk_flags(workload, seq):
            continue
        riskless_pairs.append(row)
    best_pair = choose_best_row(riskless_pairs, metric)
    best_single_metric = float(best_single.get(metric, 0.0) or 0.0) if best_single else 0.0
    best_pair_metric = float(best_pair.get(metric, 0.0) or 0.0) if best_pair else 0.0
    pair_gain = 0.0 if best_single_metric <= 0.0 else (best_pair_metric - best_single_metric) / best_single_metric

    if workload.get("task_type") == "detection" and workload.get("scenario") == "offline":
        filtered_single = [r for r in safe_single if r.get("action") != "det_postprocess_tuning"]
        pick = choose_best_row(filtered_single, metric) or best_single
        if pick:
            return [pick["action"]], "offline_detection_risk_aware"
        return [], "offline_detection_risk_aware"

    if best_pair and pair_gain >= 0.01:
        return [best_pair["action_a"], best_pair["action_b"]], "pair_refinement"
    if best_single:
        return [best_single["action"]], "single_action_dominant"
    return [], "single_action_dominant"


def choose_safe_best_pair_sequence(workload: dict, safe_single: list[dict], safe_pair: list[dict]) -> list[str]:
    metric = primary_metric_name(workload)
    riskless_pairs = []
    for row in safe_pair:
        seq = [row["action_a"], row["action_b"]]
        if known_risk_flags(workload, seq):
            continue
        riskless_pairs.append(row)
    best_pair = choose_best_row(riskless_pairs, metric)
    if best_pair:
        return [best_pair["action_a"], best_pair["action_b"]]
    best_single = choose_best_row(safe_single, metric)
    return [best_single["action"]] if best_single else []


def load_existing_hire_full_row(source_summary_dir: Path, workload_id: str) -> dict | None:
    sequence_rows = read_csv_rows(source_summary_dir / "sequence_results.csv")
    for row in sequence_rows:
        if row.get("workload_id") == workload_id and row.get("run_type") == "hire_plan":
            return row
    return None


def plan_hire_variant(
    planner: LLMPlanner,
    variant: str,
    workload: dict,
    hardware_profile: dict,
    legal_actions: list[dict],
    baseline_summary: dict,
    single_summary: list[dict],
    pair_summary: list[dict],
    action_specs: dict,
) -> dict:
    metric = primary_metric_name(workload)
    safe_single = [row for row in single_summary if is_safe_row(row)]
    safe_pair = [row for row in pair_summary if is_safe_row(row)]
    ranked_single_safe = sorted(safe_single, key=lambda r: float(r.get(metric, 0.0) or 0.0), reverse=True)
    ranked_pair_safe = sorted(safe_pair, key=lambda r: float(r.get(metric, 0.0) or 0.0), reverse=True)
    ranked_single_all = sorted(single_summary, key=lambda r: float(r.get(metric, 0.0) or 0.0), reverse=True)
    ranked_pair_all = sorted(pair_summary, key=lambda r: float(r.get(metric, 0.0) or 0.0), reverse=True)

    if variant == "safe_best_pair":
        sequence = choose_safe_best_pair_sequence(workload, safe_single, safe_pair)
        return {
            "variant": variant,
            "sequence": sequence,
            "policy_name": "safe_best_pair",
            "candidate_source": "safe_pair_or_single",
            "planner_tokens": 0,
            "planner_latency_ms": 0.0,
            "reason": "actual_safe_best_pair",
        }

    if variant == "rule_based_hierarchical":
        sequence, policy_name = choose_rule_based_sequence(workload, safe_single, safe_pair)
        return {
            "variant": variant,
            "sequence": sequence,
            "policy_name": policy_name,
            "candidate_source": "rule_based_hierarchical",
            "planner_tokens": 0,
            "planner_latency_ms": 0.0,
            "reason": "actual_rule_based_hierarchical",
        }

    if variant == "hire_plan_wo_llm":
        heuristic_sequence, heuristic_policy = choose_rule_based_sequence(workload, safe_single, safe_pair)
        best_single_metric = float(ranked_single_safe[0].get(metric, 0.0) or 0.0) if ranked_single_safe else 0.0
        best_pair_metric = float(ranked_pair_safe[0].get(metric, 0.0) or 0.0) if ranked_pair_safe else 0.0
        pair_gain = 0.0 if best_single_metric <= 0.0 else (best_pair_metric - best_single_metric) / best_single_metric
        preferred = heuristic_sequence[:1]
        risk_avoidance = []
        if workload.get("task_type") == "detection" and workload.get("scenario") == "offline":
            risk_avoidance.append("det_postprocess_tuning")
        candidate = planner._select_hire_candidate(
            workload=workload,
            actions=legal_actions,
            action_specs=action_specs,
            ranked_single=ranked_single_safe,
            ranked_pair=ranked_pair_safe,
            policy_name=heuristic_policy,
            preferred_actions=preferred,
            risk_avoidance=risk_avoidance,
            pair_gain=pair_gain,
        )
        return {
            "variant": variant,
            "sequence": candidate["sequence"],
            "policy_name": heuristic_policy,
            "candidate_source": candidate["source"],
            "planner_tokens": 0,
            "planner_latency_ms": 0.0,
            "reason": json.dumps(
                {
                    "policy_name": heuristic_policy,
                    "preferred_actions": preferred,
                    "risk_avoidance": risk_avoidance,
                    "feedback_trace": candidate["feedback_trace"],
                },
                ensure_ascii=False,
            ),
        }

    prompt_single = ranked_single_safe
    prompt_pair = ranked_pair_safe
    select_single = ranked_single_safe
    select_pair = ranked_pair_safe
    ignore_risk_avoidance = False

    if variant == "hire_plan_wo_safe_filtering":
        prompt_single = ranked_single_all
        prompt_pair = ranked_pair_all
        select_single = ranked_single_all
        select_pair = ranked_pair_all
    elif variant == "hire_plan_wo_pair_evidence":
        prompt_pair = []
        select_pair = []
    elif variant == "hire_plan_wo_risk_avoidance":
        ignore_risk_avoidance = True
    else:
        raise ValueError(f"unsupported variant={variant}")

    best_single_metric = float(prompt_single[0].get(metric, 0.0) or 0.0) if prompt_single else 0.0
    second_single_metric = float(prompt_single[1].get(metric, 0.0) or 0.0) if len(prompt_single) > 1 else best_single_metric
    best_pair_metric = float(prompt_pair[0].get(metric, 0.0) or 0.0) if prompt_pair else 0.0
    single_margin = 0.0 if second_single_metric <= 0.0 else (best_single_metric - second_single_metric) / second_single_metric
    pair_gain = 0.0 if best_single_metric <= 0.0 else (best_pair_metric - best_single_metric) / best_single_metric

    prompt = planner._build_hire_prompt(
        workload=workload,
        hardware=hardware_profile,
        actions=legal_actions,
        baseline_row=baseline_summary,
        single_rows=prompt_single,
        pair_rows=prompt_pair,
        single_margin=single_margin,
        pair_gain=pair_gain,
    )
    controller = planner._call_hire_controller(prompt)
    risk_avoidance = [] if ignore_risk_avoidance else controller.get("risk_avoidance", [])
    candidate = planner._select_hire_candidate(
        workload=workload,
        actions=legal_actions,
        action_specs=action_specs,
        ranked_single=select_single,
        ranked_pair=select_pair,
        policy_name=controller.get("policy_name", "single_action_dominant"),
        preferred_actions=controller.get("preferred_actions", []),
        risk_avoidance=risk_avoidance,
        pair_gain=pair_gain,
    )
    return {
        "variant": variant,
        "sequence": candidate["sequence"],
        "policy_name": controller.get("policy_name", "single_action_dominant"),
        "candidate_source": candidate["source"],
        "planner_tokens": controller.get("planner_tokens", 0),
        "planner_latency_ms": controller.get("planner_latency_ms", 0.0),
        "reason": json.dumps(
            {
                "policy_name": controller.get("policy_name", "single_action_dominant"),
                "preferred_actions": controller.get("preferred_actions", []),
                "risk_avoidance": risk_avoidance,
                "feedback_trace": candidate["feedback_trace"],
                "controller_reason": controller.get("reason", ""),
            },
            ensure_ascii=False,
        ),
    }


def evaluate_variant(
    variant_plan: dict,
    workload: dict,
    action_specs: dict,
    image_paths: list[Path],
    tegra_dir: Path,
    reference_accuracy: float,
) -> tuple[dict, list[dict]]:
    sequence = clip_sequence_to_budget(variant_plan["sequence"], 3)
    legal, legal_msg = legal_sequence(sequence, workload, action_specs, 3)
    rows = []
    for repeat_idx in range(1, workload["repeat_runs"] + 1):
        row = evaluate_sequence(
            run_type=variant_plan["variant"],
            workload=workload,
            sequence=sequence,
            legal=legal,
            legal_msg=legal_msg,
            image_paths=image_paths,
            tegra_dir=tegra_dir,
            reference_accuracy=reference_accuracy,
            repeat_idx=repeat_idx,
            notes=variant_plan["reason"],
            action_name="",
        )
        row["planner_tokens"] = variant_plan.get("planner_tokens", 0)
        row["planner_latency_ms"] = variant_plan.get("planner_latency_ms", 0.0)
        row["policy_name"] = variant_plan.get("policy_name", "")
        row["candidate_source"] = variant_plan.get("candidate_source", "")
        rows.append(row)

    summary = summarize_rows(rows, ["run_type", "workload_id", "platform", "model_name", "sequence"])[0]
    summary["variant"] = variant_plan["variant"]
    summary["planner_tokens"] = variant_plan.get("planner_tokens", 0)
    summary["planner_latency_ms"] = variant_plan.get("planner_latency_ms", 0.0)
    summary["policy_name"] = variant_plan.get("policy_name", "")
    summary["candidate_source"] = variant_plan.get("candidate_source", "")
    return summary, rows


def copy_full_hire_plan_summary(
    existing: dict,
    workload: dict,
) -> dict:
    out = dict(existing)
    out["variant"] = "hire_plan_full"
    out["run_type"] = "hire_plan_full"
    out["policy_name"] = ""
    out["candidate_source"] = "reuse_main_actual"
    out["planner_tokens"] = existing.get("planner_tokens", 0)
    out["planner_latency_ms"] = existing.get("planner_latency_ms", 0.0)
    if "sequence" not in out:
        out["sequence"] = "[]"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run representative Jetson task50 enhanced actual experiments.")
    parser.add_argument("--plan-json", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", required=True)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    args = parser.parse_args()

    plan_items = load_plan(Path(args.plan_json))
    action_catalog = load_json(args.action_catalog)
    action_specs = load_action_specs(args.action_catalog)
    hardware_profile = ensure_hardware_profile(args.hardware_profile)
    output_root = ROOT_DIR / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    variants = [
        "hire_plan_wo_safe_filtering",
        "hire_plan_wo_pair_evidence",
        "hire_plan_wo_risk_avoidance",
        "hire_plan_wo_llm",
        "safe_best_pair",
        "rule_based_hierarchical",
    ]
    merged_rows = []

    for idx, item in enumerate(plan_items, start=1):
        workload_file = Path(item["workload_file"])
        if not workload_file.is_absolute():
            workload_file = ROOT_DIR / workload_file
        workload = load_json(workload_file)
        workload_id = workload["workload_id"]
        suite_output_dir = ROOT_DIR / item["output_dir"]
        summary_dir = suite_output_dir / "summary"
        planning_dir = suite_output_dir / "planning"

        baseline_rows = read_csv_rows(summary_dir / "baseline.csv")
        single_rows = read_csv_rows(summary_dir / "single_action.csv")
        pair_rows = read_csv_rows(summary_dir / "pair_action.csv")
        if not baseline_rows:
            raise RuntimeError(f"missing baseline summary for workload_id={workload_id} dir={summary_dir}")
        baseline_summary = baseline_rows[0]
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

        rerun_root = output_root / workload_id
        raw_dir = rerun_root / "raw"
        rerun_summary_dir = rerun_root / "summary"
        tegra_dir = rerun_root / "tegrastats"
        rerun_planning_dir = rerun_root / "planning"
        for d in (raw_dir, rerun_summary_dir, tegra_dir, rerun_planning_dir):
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

        print_progress(
            f"[Enhanced-Actual][{idx}/{len(plan_items)}] workload_id={workload_id} "
            f"scenario={workload['scenario']} task={workload['task_type']}"
        )

        existing_full = load_existing_hire_full_row(summary_dir, workload_id)
        if existing_full:
            merged_rows.append(copy_full_hire_plan_summary(existing_full, workload))

        per_workload_rows = []
        for variant in variants:
            print_progress(f"[Enhanced-Actual][{idx}/{len(plan_items)}] planning variant={variant} workload_id={workload_id}")
            variant_plan = plan_hire_variant(
                planner=planner,
                variant=variant,
                workload=workload,
                hardware_profile=hardware_profile,
                legal_actions=legal_actions,
                baseline_summary=baseline_summary,
                single_summary=single_rows,
                pair_summary=pair_rows,
                action_specs=action_specs,
            )
            summary, repeat_rows = evaluate_variant(
                variant_plan=variant_plan,
                workload=workload,
                action_specs=action_specs,
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
            )
            write_json(rerun_planning_dir / f"{variant}_plan.json", variant_plan)
            for row in repeat_rows:
                append_jsonl(raw_dir / f"{variant}_sequence_results.jsonl", row)
            per_workload_rows.append(summary)
            merged_rows.append(summary)
            print_progress(
                f"[Enhanced-Actual][{idx}/{len(plan_items)}] done variant={variant} workload_id={workload_id} "
                f"sequence={json.loads(summary['sequence'])} exec={summary['execution_success_rate']} "
                f"quality={summary['quality_pass_rate']}"
            )

        write_csv(rerun_summary_dir / "representative_enhanced_sequence_results.csv", per_workload_rows)
        write_json(
            rerun_root / "manifest.json",
            {
                "workload_id": workload_id,
                "source_suite_output_dir": str(suite_output_dir),
                "planning_dir": str(planning_dir),
                "variants": variants,
            },
        )

    merged_dir = output_root / "summary"
    merged_dir.mkdir(parents=True, exist_ok=True)
    write_csv(merged_dir / "representative_enhanced_summary.csv", merged_rows)
    print_progress(f"[Enhanced-Actual] finished merged_summary={merged_dir / 'representative_enhanced_summary.csv'}")


if __name__ == "__main__":
    main()
