from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def to_float(value) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except Exception:  # noqa: BLE001
        return 0.0


def infer_scenario(workload_id: str) -> str:
    if "_offline_" in workload_id:
        return "offline"
    if "_single_" in workload_id:
        return "single_stream"
    return "unknown"


def infer_task_type(workload_id: str) -> str:
    if "_cls_" in workload_id:
        return "classification"
    if "_seg_" in workload_id:
        return "segmentation"
    if "_det_" in workload_id:
        return "detection"
    return "unknown"


def normalize_task_family(task_family: str, task_type: str) -> str:
    if task_family:
        return task_family
    return task_type or "unknown"


def metric_name_for_workload(workload_id: str) -> str:
    return "offline_fps" if infer_scenario(workload_id) == "offline" else "single_fps"


def normalize_workload_id(workload_id: str) -> str:
    known_prefixes = (
        "jetson_",
        "huawei_",
        "rk3588_",
        "rockchip_",
        "rk_",
        "nvidia_",
        "orin_",
    )
    for prefix in known_prefixes:
        if workload_id.startswith(prefix):
            return workload_id[len(prefix) :]
    return workload_id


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
        observed = min(sum(rank for rank, diff in zip(scaled_ranks, diffs) if diff > 0), total_scaled - sum(rank for rank, diff in zip(scaled_ranks, diffs) if diff > 0))
        dist = Counter({0: 1})
        for rank in scaled_ranks:
            updated = Counter(dist)
            for current_sum, count in dist.items():
                updated[current_sum + rank] += count
            dist = updated
        total_states = 2 ** n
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
    abs_delta = abs(delta)
    if abs_delta < 0.147:
        magnitude = "negligible"
    elif abs_delta < 0.33:
        magnitude = "small"
    elif abs_delta < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"
    return delta, magnitude


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def parse_summary_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"summary arg must be alias=path: {value}")
    alias, path = value.split("=", 1)
    return alias.strip(), Path(path.strip())


def load_normalized_rows(summary_specs: list[tuple[str, Path]]) -> list[dict]:
    rows: list[dict] = []
    for alias, summary_dir in summary_specs:
        source_path = summary_dir / "sequence_results.csv"
        sequence_rows = load_csv(source_path)
        if not sequence_rows:
            continue
        baseline_by_workload: dict[str, float] = {}
        for row in sequence_rows:
            if row.get("run_type") != "no_opt":
                continue
            workload_id = row["workload_id"]
            metric_name = metric_name_for_workload(workload_id)
            baseline_by_workload[workload_id] = to_float(row.get(metric_name))

        for row in sequence_rows:
            workload_id = row["workload_id"]
            metric_name = metric_name_for_workload(workload_id)
            metric_value = to_float(row.get(metric_name))
            baseline_value = baseline_by_workload.get(workload_id, 0.0)
            speedup = metric_value / baseline_value if baseline_value > 0 else 0.0
            rows.append(
                {
                    "summary_alias": alias,
                    "summary_dir": str(summary_dir),
                    "platform": row.get("platform", alias),
                    "workload_id": workload_id,
                    "logical_workload_id": normalize_workload_id(workload_id),
                    "task_family": normalize_task_family(row.get("task_family", ""), row.get("task_type", "")) or infer_task_type(workload_id),
                    "task_type": row.get("task_type", "") or infer_task_type(workload_id),
                    "task_subtype": row.get("task_subtype", ""),
                    "scenario": infer_scenario(workload_id),
                    "run_type": row.get("run_type", ""),
                    "metric_name": metric_name,
                    "metric_value": round(metric_value, 4),
                    "baseline_value": round(baseline_value, 4),
                    "speedup_over_no_opt": round(speedup, 6),
                    "legal_rate": to_float(row.get("legal_rate")),
                    "quality_pass_rate": to_float(row.get("quality_pass_rate")),
                    "execution_success_rate": to_float(row.get("execution_success_rate")),
                    "sequence": row.get("sequence", ""),
                }
            )
    return rows


def comparison_rows(
    normalized_rows: list[dict],
    comparisons: list[tuple[str, str]],
    group_key: str | None = None,
) -> list[dict]:
    grouped: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    for row in normalized_rows:
        group_value = "overall" if group_key is None else row.get(group_key, "unknown")
        obs_key = (row["summary_alias"], row["logical_workload_id"])
        grouped[group_value][(obs_key[0] + "::" + obs_key[1], row["run_type"])] = row

    out: list[dict] = []
    for group_value, row_index in sorted(grouped.items()):
        for planner_a, planner_b in comparisons:
            matched_keys = sorted(
                {
                    key
                    for key, run_type in row_index.keys()
                    if run_type == planner_a and (key, planner_b) in row_index
                }
            )
            values_a = [to_float(row_index[(key, planner_a)]["speedup_over_no_opt"]) for key in matched_keys]
            values_b = [to_float(row_index[(key, planner_b)]["speedup_over_no_opt"]) for key in matched_keys]
            if not values_a:
                continue
            diffs = [a - b for a, b in zip(values_a, values_b)]
            wins_a = sum(1 for diff in diffs if diff > 1e-12)
            wins_b = sum(1 for diff in diffs if diff < -1e-12)
            ties = len(diffs) - wins_a - wins_b
            w_stat, p_value, n_nonzero = wilcoxon_signed_rank(values_a, values_b)
            delta, magnitude = cliffs_delta(values_a, values_b)
            out.append(
                {
                    "group_name": group_value,
                    "group_key": group_key or "overall",
                    "planner_a": planner_a,
                    "planner_b": planner_b,
                    "num_pairs": len(values_a),
                    "num_nonzero_diffs": n_nonzero,
                    "median_speedup_a": round(median(values_a), 4),
                    "median_speedup_b": round(median(values_b), 4),
                    "median_diff_a_minus_b": round(median(diffs), 4),
                    "mean_diff_a_minus_b": round(sum(diffs) / len(diffs), 4),
                    "wins_a": wins_a,
                    "wins_b": wins_b,
                    "ties": ties,
                    "wilcoxon_w": round(w_stat, 4),
                    "wilcoxon_p_two_sided": round(p_value, 6),
                    "cliffs_delta": round(delta, 6),
                    "cliffs_delta_magnitude": magnitude,
                }
            )
    return out


def reliability_rows(normalized_rows: list[dict], group_key: str | None = None) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in normalized_rows:
        group_value = "overall" if group_key is None else row.get(group_key, "unknown")
        grouped[(group_value, row["run_type"])].append(row)

    out: list[dict] = []
    for (group_value, run_type), rows in sorted(grouped.items()):
        out.append(
            {
                "group_name": group_value,
                "group_key": group_key or "overall",
                "run_type": run_type,
                "num_rows": len(rows),
                "mean_speedup_over_no_opt": round(sum(to_float(r["speedup_over_no_opt"]) for r in rows) / len(rows), 4),
                "mean_legal_rate": round(sum(to_float(r["legal_rate"]) for r in rows) / len(rows), 4),
                "mean_quality_pass_rate": round(sum(to_float(r["quality_pass_rate"]) for r in rows) / len(rows), 4),
                "mean_execution_success_rate": round(sum(to_float(r["execution_success_rate"]) for r in rows) / len(rows), 4),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cross-hardware paired statistics for benchmark summaries.")
    parser.add_argument(
        "--summary",
        action="append",
        required=True,
        help="Alias and summary directory in alias=/path/to/summary format. Repeat for each hardware.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--comparison",
        action="append",
        default=[
            "llm_augmented:llm_direct",
            "llm_augmented:greedy",
            "llm_augmented:best_single",
            "llm_direct:greedy",
            "greedy:best_single",
        ],
        help="Planner comparison in planner_a:planner_b format.",
    )
    args = parser.parse_args()

    summary_specs = [parse_summary_arg(item) for item in args.summary]
    comparisons = [tuple(item.split(":", 1)) for item in args.comparison]
    output_dir = Path(args.output_dir)

    normalized = load_normalized_rows(summary_specs)
    write_csv(output_dir / "normalized_sequence_rows.csv", normalized)

    overall_stats = comparison_rows(normalized, comparisons, group_key=None)
    by_platform = comparison_rows(normalized, comparisons, group_key="platform")
    by_task_type = comparison_rows(normalized, comparisons, group_key="task_type")
    by_scenario = comparison_rows(normalized, comparisons, group_key="scenario")
    overall_reliability = reliability_rows(normalized, group_key=None)
    reliability_by_platform = reliability_rows(normalized, group_key="platform")
    reliability_by_task_type = reliability_rows(normalized, group_key="task_type")
    reliability_by_scenario = reliability_rows(normalized, group_key="scenario")

    write_csv(output_dir / "overall_stats.csv", overall_stats)
    write_csv(output_dir / "stats_by_platform.csv", by_platform)
    write_csv(output_dir / "stats_by_task_type.csv", by_task_type)
    write_csv(output_dir / "stats_by_scenario.csv", by_scenario)
    write_csv(output_dir / "overall_reliability.csv", overall_reliability)
    write_csv(output_dir / "reliability_by_platform.csv", reliability_by_platform)
    write_csv(output_dir / "reliability_by_task_type.csv", reliability_by_task_type)
    write_csv(output_dir / "reliability_by_scenario.csv", reliability_by_scenario)


if __name__ == "__main__":
    main()
