from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from src.bench_vision.jetson_single_model_benchmark import LLMPlanner, legal_actions_for_workload, load_action_specs, load_json


def to_float(value) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rank_abs_values(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and abs(indexed[j][1] - indexed[i][1]) < 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilcoxon_signed_rank(x: list[float], y: list[float]) -> tuple[float, float, int]:
    diffs = [a - b for a, b in zip(x, y) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0, 0
    abs_diffs = [abs(v) for v in diffs]
    ranks = rank_abs_values(abs_diffs)
    w_plus = sum(rank for rank, diff in zip(ranks, diffs) if diff > 0)
    total_rank = sum(ranks)
    w_stat = min(w_plus, total_rank - w_plus)
    if n <= 25:
        scaled_ranks = [int(round(rank * 2)) for rank in ranks]
        total_scaled = sum(scaled_ranks)
        observed_pos = sum(rank for rank, diff in zip(scaled_ranks, diffs) if diff > 0)
        observed = min(observed_pos, total_scaled - observed_pos)
        dist = {0: 1}
        for rank in scaled_ranks:
            updated = dict(dist)
            for current_sum, count in list(dist.items()):
                updated[current_sum + rank] = updated.get(current_sum + rank, 0) + count
            dist = updated
        total_states = 2**n
        extreme = 0
        for pos_sum, count in dist.items():
            if min(pos_sum, total_scaled - pos_sum) <= observed:
                extreme += count
        p_value = min(1.0, extreme / total_states)
        return w_stat, p_value, n
    mean = total_rank / 2.0
    variance = sum(rank * rank for rank in ranks) / 4.0
    if variance <= 0:
        return w_stat, 1.0, n
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(variance)
    p_value = min(1.0, 2.0 * (1.0 - normal_cdf(z)))
    return w_stat, p_value, n


def cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    if not x or not y:
        return 0.0, "negligible"
    gt = 0
    lt = 0
    for a in x:
        for b in y:
            if a > b:
                gt += 1
            elif a < b:
                lt += 1
    delta = (gt - lt) / (len(x) * len(y))
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def metric_name(workload: dict) -> str:
    return "offline_fps" if workload["scenario"] == "offline" else "single_fps"


def latency_name(workload: dict) -> str:
    return "offline_p99_ms" if workload["scenario"] == "offline" else "single_p90_ms"


def load_registry_workloads(registry_path: Path) -> tuple[list[dict], dict[str, dict]]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    root = registry_path.parent.parent.parent
    items = []
    loaded = {}
    for item in registry["workloads"]:
        workload = load_json(root / item["workload_file"])
        items.append(workload)
        loaded[workload["workload_id"]] = workload
    return items, loaded


def find_first(rows: list[dict], **conditions: str) -> dict | None:
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in conditions.items()):
            return row
    return None


def print_progress(message: str) -> None:
    print(message, flush=True)


def build_hire_rows(
    workloads: list[dict],
    hardware: dict,
    action_catalog: list[dict],
    action_specs: dict,
    baseline_rows: list[dict],
    single_rows_all: list[dict],
    pair_rows_all: list[dict],
    seq_rows_all: list[dict],
    planner: LLMPlanner,
    budget: int,
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    baseline_index = {row["workload_id"]: row for row in baseline_rows}
    seq_index = {(row["workload_id"], row["run_type"]): row for row in seq_rows_all}
    rows: list[dict] = []
    plans: list[dict] = []
    total = len(workloads)

    print_progress(f"[HiRE-Plan] total_workloads={total}, budget={budget}")

    for idx, workload in enumerate(workloads, start=1):
        wid = workload["workload_id"]
        print_progress(
            f"[HiRE-Plan][{idx}/{total}] planning workload_id={wid} "
            f"task={workload['task_type']} scenario={workload['scenario']} model={workload['model_name']}"
        )
        legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)
        baseline_row = baseline_index[wid]
        single_rows = [row for row in single_rows_all if row["workload_id"] == wid]
        pair_rows = [row for row in pair_rows_all if row["workload_id"] == wid]
        plan = planner.plan(workload, hardware, legal_actions, baseline_row, single_rows, pair_rows, action_specs)
        plans.append(
            {
                "workload_id": wid,
                "sequence": json.dumps(plan.get("sequence", []), ensure_ascii=False),
                "reason": plan.get("reason", ""),
                "planner_tokens": plan.get("planner_tokens", 0),
                "planner_latency_ms": plan.get("planner_latency_ms", 0.0),
                "policy_name": plan.get("policy_name", ""),
                "candidate_source": plan.get("candidate_source", ""),
                "feedback_trace": json.dumps(plan.get("feedback_trace", []), ensure_ascii=False),
            }
        )

        sequence = plan.get("sequence", [])
        matched_row = None
        if len(sequence) == 0:
            matched_row = seq_index[(wid, "no_opt")]
        elif len(sequence) == 1:
            matched_row = find_first(single_rows_all, workload_id=wid, action=sequence[0])
        elif len(sequence) == 2:
            matched_row = find_first(pair_rows_all, workload_id=wid, action_a=sequence[0], action_b=sequence[1])

        if matched_row is None:
            matched_row = seq_index[(wid, "best_single")]
            sequence = json.loads(matched_row["sequence"])
            plan["reason"] = f"fallback_to_best_single_proxy: {plan.get('reason', '')}"
            print_progress(
                f"[HiRE-Plan][{idx}/{total}] fallback workload_id={wid} "
                f"to best_single proxy sequence={sequence}"
            )

        metric = metric_name(workload)
        latency = latency_name(workload)
        baseline_metric = to_float(baseline_index[wid][metric])
        metric_value = to_float(matched_row[metric])
        row = {
            "run_type": "hire_plan",
            "workload_id": wid,
            "platform": workload["platform_name"],
            "model_name": workload["model_name"],
            "task_type": workload["task_type"],
            "scenario": workload["scenario"],
            "sequence": json.dumps(sequence, ensure_ascii=False),
            "metric_name": metric,
            "metric_value": round(metric_value, 4),
            "latency_value": round(to_float(matched_row[latency]), 4),
            "baseline_metric_value": round(baseline_metric, 4),
            "speedup_over_no_opt": round(metric_value / baseline_metric if baseline_metric > 0 else 0.0, 6),
            "accuracy_value": round(to_float(matched_row["accuracy_value"]), 6),
            "accuracy_drop_pct": round(to_float(matched_row["accuracy_drop_pct"]), 4),
            "legal_rate": round(to_float(matched_row["legal_rate"]), 4),
            "quality_pass_rate": round(to_float(matched_row["quality_pass_rate"]), 4),
            "execution_success_rate": round(to_float(matched_row["execution_success_rate"]), 4),
            "memory_mb": matched_row.get("memory_mb", ""),
            "cpu_util_pct": matched_row.get("cpu_util_pct", ""),
            "accelerator_util_pct": matched_row.get("accelerator_util_pct", ""),
            "power_w": matched_row.get("power_w", ""),
            "single_fps_per_w": matched_row.get("single_fps_per_w", ""),
            "offline_fps_per_w": matched_row.get("offline_fps_per_w", ""),
            "temperature_c": matched_row.get("temperature_c", ""),
            "planner_tokens": plan.get("planner_tokens", 0),
            "planner_latency_ms": plan.get("planner_latency_ms", 0.0),
            "planner_reason": plan.get("reason", ""),
            "policy_name": plan.get("policy_name", ""),
            "candidate_source": plan.get("candidate_source", ""),
        }
        rows.append(row)

        write_csv(output_dir / "hire_plan_full30_plans.partial.csv", plans)
        write_csv(output_dir / "hire_plan_full30_results.partial.csv", rows)
        print_progress(
            f"[HiRE-Plan][{idx}/{total}] done workload_id={wid} "
            f"sequence={sequence} speedup={row['speedup_over_no_opt']:.4f} "
            f"legal={row['legal_rate']:.2f} exec={row['execution_success_rate']:.2f} "
            f"quality={row['quality_pass_rate']:.2f} policy={row['policy_name'] or 'n/a'}"
        )

    return rows, plans


def build_all_methods_table(seq_rows: list[dict], workloads: dict[str, dict], baseline_rows: list[dict], hire_rows: list[dict]) -> list[dict]:
    baseline_index = {row["workload_id"]: row for row in baseline_rows}
    out = []
    for row in seq_rows:
        workload = workloads[row["workload_id"]]
        metric = metric_name(workload)
        latency = latency_name(workload)
        baseline_metric = to_float(baseline_index[row["workload_id"]][metric])
        metric_value = to_float(row[metric])
        out.append(
            {
                "run_type": row["run_type"],
                "workload_id": row["workload_id"],
                "platform": row["platform"],
                "model_name": row["model_name"],
                "task_type": workload["task_type"],
                "scenario": workload["scenario"],
                "sequence": row["sequence"],
                "metric_name": metric,
                "metric_value": round(metric_value, 4),
                "latency_value": round(to_float(row[latency]), 4),
                "baseline_metric_value": round(baseline_metric, 4),
                "speedup_over_no_opt": round(metric_value / baseline_metric if baseline_metric > 0 else 0.0, 6),
                "accuracy_value": round(to_float(row["accuracy_value"]), 6),
                "accuracy_drop_pct": round(to_float(row["accuracy_drop_pct"]), 4),
                "legal_rate": round(to_float(row["legal_rate"]), 4),
                "quality_pass_rate": round(to_float(row["quality_pass_rate"]), 4),
                "execution_success_rate": round(to_float(row["execution_success_rate"]), 4),
                "memory_mb": row.get("memory_mb", ""),
                "cpu_util_pct": row.get("cpu_util_pct", ""),
                "accelerator_util_pct": row.get("accelerator_util_pct", ""),
                "power_w": row.get("power_w", ""),
                "single_fps_per_w": row.get("single_fps_per_w", ""),
                "offline_fps_per_w": row.get("offline_fps_per_w", ""),
                "temperature_c": row.get("temperature_c", ""),
            }
        )
    out.extend(hire_rows)
    return out


def build_summary(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        grouped.setdefault(row["run_type"], []).append(row)
    out = []
    for run_type, items in sorted(grouped.items()):
        speedups = [to_float(x["speedup_over_no_opt"]) for x in items]
        out.append(
            {
                "run_type": run_type,
                "num_workloads": len(items),
                "mean_speedup_over_no_opt": round(sum(speedups) / len(speedups), 6),
                "median_speedup_over_no_opt": round(median(speedups), 6),
                "legal_rate_mean": round(sum(to_float(x["legal_rate"]) for x in items) / len(items), 6),
                "quality_pass_rate_mean": round(sum(to_float(x["quality_pass_rate"]) for x in items) / len(items), 6),
                "execution_success_rate_mean": round(sum(to_float(x["execution_success_rate"]) for x in items) / len(items), 6),
            }
        )
    return out


def build_comparisons(rows: list[dict], target: str) -> list[dict]:
    by_key = {(r["workload_id"], r["run_type"]): r for r in rows}
    result = []
    for other in ["llm_direct", "llm_augmented", "greedy", "best_single", "random_seq"]:
        keys = sorted({wid for wid, rt in by_key if rt == target and (wid, other) in by_key})
        a = [to_float(by_key[(wid, target)]["speedup_over_no_opt"]) for wid in keys]
        b = [to_float(by_key[(wid, other)]["speedup_over_no_opt"]) for wid in keys]
        diffs = [x - y for x, y in zip(a, b)]
        wins_a = sum(1 for d in diffs if d > 1e-12)
        wins_b = sum(1 for d in diffs if d < -1e-12)
        ties = len(diffs) - wins_a - wins_b
        w_stat, p_value, n_nonzero = wilcoxon_signed_rank(a, b)
        delta, magnitude = cliffs_delta(a, b)
        result.append(
            {
                "planner_a": target,
                "planner_b": other,
                "n_workloads": len(keys),
                "wins_a": wins_a,
                "wins_b": wins_b,
                "ties": ties,
                "mean_speedup_a": round(sum(a) / len(a), 6) if a else 0.0,
                "mean_speedup_b": round(sum(b) / len(b), 6) if b else 0.0,
                "mean_delta_a_minus_b": round(sum(diffs) / len(diffs), 6) if diffs else 0.0,
                "wilcoxon_w": round(w_stat, 6),
                "wilcoxon_p": round(p_value, 6),
                "n_nonzero_diffs": n_nonzero,
                "cliffs_delta": round(delta, 6),
                "cliffs_magnitude": magnitude,
            }
        )
    return result


def build_task_summaries(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task_type"], row["run_type"]), []).append(row)
    out = []
    for (task_type, run_type), items in sorted(grouped.items()):
        speedups = [to_float(x["speedup_over_no_opt"]) for x in items]
        out.append(
            {
                "task_type": task_type,
                "run_type": run_type,
                "num_workloads": len(items),
                "mean_speedup_over_no_opt": round(sum(speedups) / len(speedups), 6),
                "median_speedup_over_no_opt": round(median(speedups), 6),
                "legal_rate_mean": round(sum(to_float(x["legal_rate"]) for x in items) / len(items), 6),
                "quality_pass_rate_mean": round(sum(to_float(x["quality_pass_rate"]) for x in items) / len(items), 6),
                "execution_success_rate_mean": round(sum(to_float(x["execution_success_rate"]) for x in items) / len(items), 6),
            }
        )
    return out


def build_scenario_summaries(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["run_type"]), []).append(row)
    out = []
    for (scenario, run_type), items in sorted(grouped.items()):
        speedups = [to_float(x["speedup_over_no_opt"]) for x in items]
        out.append(
            {
                "scenario": scenario,
                "run_type": run_type,
                "num_workloads": len(items),
                "mean_speedup_over_no_opt": round(sum(speedups) / len(speedups), 6),
                "median_speedup_over_no_opt": round(median(speedups), 6),
                "legal_rate_mean": round(sum(to_float(x["legal_rate"]) for x in items) / len(items), 6),
                "quality_pass_rate_mean": round(sum(to_float(x["quality_pass_rate"]) for x in items) / len(items), 6),
                "execution_success_rate_mean": round(sum(to_float(x["execution_success_rate"]) for x in items) / len(items), 6),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay full 30-workload HiRE-Plan with real LLM control and measured Jetson evidence.")
    parser.add_argument("--summary-dir", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--hardware-profile-json", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--openai-api-base", required=True)
    parser.add_argument("--openai-api-key", required=True)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    summary_dir = Path(args.summary_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = read_csv_rows(summary_dir / "baseline.csv")
    single_rows_all = read_csv_rows(summary_dir / "single_action.csv")
    pair_rows_all = read_csv_rows(summary_dir / "pair_action.csv")
    seq_rows_all = read_csv_rows(summary_dir / "sequence_results.csv")

    workloads_list, workloads = load_registry_workloads(Path(args.registry))
    hardware = load_json(args.hardware_profile_json)
    action_catalog = load_json(args.action_catalog)
    action_specs = load_action_specs(args.action_catalog)
    planner = LLMPlanner(
        planner_mode="openai_hire_plan",
        budget=args.budget,
        model_name=args.llm_model,
        api_base=args.openai_api_base,
        api_key=args.openai_api_key,
        request_timeout_s=args.planner_timeout_s,
        connect_timeout_s=args.planner_connect_timeout_s,
        max_retries=args.planner_max_retries,
        retry_backoff_s=args.planner_retry_backoff_s,
    )

    print_progress(
        "[HiRE-Plan] start full replay "
        f"summary_dir={summary_dir} registry={args.registry} output_dir={output_dir}"
    )

    hire_rows, plan_rows = build_hire_rows(
        workloads=workloads_list,
        hardware=hardware,
        action_catalog=action_catalog,
        action_specs=action_specs,
        baseline_rows=baseline_rows,
        single_rows_all=single_rows_all,
        pair_rows_all=pair_rows_all,
        seq_rows_all=seq_rows_all,
        planner=planner,
        budget=args.budget,
        output_dir=output_dir,
    )
    all_rows = build_all_methods_table(seq_rows_all, workloads, baseline_rows, hire_rows)
    summary_rows = build_summary(all_rows)
    comparison_rows = build_comparisons(all_rows, "hire_plan")
    task_rows = build_task_summaries(all_rows)
    scenario_rows = build_scenario_summaries(all_rows)

    write_csv(output_dir / "hire_plan_full30_plans.csv", plan_rows)
    write_csv(output_dir / "hire_plan_full30_results.csv", hire_rows)
    write_csv(output_dir / "all_methods_with_hire_plan_full30.csv", all_rows)
    write_csv(output_dir / "summary_with_hire_plan_full30.csv", summary_rows)
    write_csv(output_dir / "hire_plan_full30_vs_baselines.csv", comparison_rows)
    write_csv(output_dir / "hire_plan_full30_by_task.csv", task_rows)
    write_csv(output_dir / "hire_plan_full30_by_scenario.csv", scenario_rows)
    print_progress(f"[HiRE-Plan] finished full replay output_dir={output_dir}")


if __name__ == "__main__":
    main()
