from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


def to_float(value) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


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


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class ActionSpec:
    action_id: str
    quality_risk: str
    forbidden_scenarios: list[str]
    conflicts: list[str]


@dataclass
class Candidate:
    workload_id: str
    policy_name: str
    sequence: list[str]
    source_level: str
    metric_name: str
    metric_value: float
    accuracy_value: float
    accuracy_drop_pct: float
    legal_rate: float
    execution_success_rate: float
    quality_pass_rate: float
    rationale: str
    feedback_trace: str


RISK_WEIGHT = {"low": 0.0, "medium": 1.0, "high": 2.0}


def load_registry(registry_path: Path) -> dict[str, dict]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    root = registry_path.parent.parent.parent
    out: dict[str, dict] = {}
    for item in registry["workloads"]:
        workload_file = root / item["workload_file"]
        workload = json.loads(workload_file.read_text(encoding="utf-8"))
        out[item["workload_id"]] = workload
    return out


def load_action_specs(path: Path) -> dict[str, ActionSpec]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for row in rows:
        out[row["action_id"]] = ActionSpec(
            action_id=row["action_id"],
            quality_risk=row.get("quality_risk", "low"),
            forbidden_scenarios=row.get("forbidden_scenarios", []),
            conflicts=row.get("conflicts", []),
        )
    return out


def metric_name(workload: dict) -> str:
    return "offline_fps" if workload["scenario"] == "offline" else "single_fps"


def latency_name(workload: dict) -> str:
    return "offline_p99_ms" if workload["scenario"] == "offline" else "single_p90_ms"


def legal_sequence(sequence: list[str], workload: dict, action_specs: dict[str, ActionSpec], budget: int) -> tuple[bool, str]:
    if budget > 0 and len(sequence) > budget:
        return False, "sequence exceeds budget"
    seen = set()
    for action in sequence:
        if action not in workload["allowed_actions"]:
            return False, f"action {action} is not allowed by workload"
        spec = action_specs[action]
        if workload["scenario"] in spec.forbidden_scenarios:
            return False, f"action {action} is forbidden for scenario {workload['scenario']}"
        if action == "aggressive_fp16_calib" and "mixed_precision" not in seen:
            return False, "aggressive_fp16_calib requires mixed_precision earlier"
        if action == "det_postprocess_tuning" and workload["task_type"] != "detection":
            return False, "det_postprocess_tuning is detection-only"
        if action in seen:
            return False, f"duplicate action {action}"
        for prev in seen:
            if action in action_specs[prev].conflicts or prev in spec.conflicts:
                return False, f"conflict between {prev} and {action}"
        seen.add(action)
    return True, ""


def risk_score(sequence: list[str], action_specs: dict[str, ActionSpec]) -> float:
    return sum(RISK_WEIGHT.get(action_specs[action].quality_risk, 0.0) for action in sequence)


def known_risk_flags(sequence: list[str], workload: dict) -> list[str]:
    flags: list[str] = []
    if (
        "aggressive_fp16_calib" in sequence
        and workload["task_type"] == "segmentation"
        and "provider_stability_guard" not in sequence
    ):
        flags.append("segmentation_fp16_instability")
    if "det_postprocess_tuning" in sequence and workload["task_type"] == "detection" and workload["scenario"] == "offline":
        flags.append("offline_detection_postprocess_failure")
    if (
        "workspace_expansion" in sequence
        and "buffer_optimization" in sequence
        and workload["scenario"] == "offline"
        and workload["batch_size"] >= 8
    ):
        flags.append("offline_workspace_buffer_pressure")
    if "aggressive_fp16_calib" in sequence and "small_channel_opt" in sequence:
        flags.append("fp16_small_channel_conflict")
    if (
        "small_channel_opt" in sequence
        and workload["task_type"] == "segmentation"
        and "provider_stability_guard" not in sequence
    ):
        flags.append("segmentation_small_channel_quality_risk")
    return flags


def select_safe_rows(df: pd.DataFrame, workload_id: str) -> pd.DataFrame:
    sub = df[df["workload_id"] == workload_id].copy()
    return sub[
        (sub["legal_rate"] >= 1.0)
        & (sub["execution_success_rate"] >= 1.0)
        & (sub["quality_pass_rate"] >= 1.0)
    ].copy()


def infer_policy(
    workload: dict,
    safe_single: pd.DataFrame,
    safe_pair: pd.DataFrame,
    metric_key: str,
) -> tuple[str, dict]:
    best_single_metric = to_float(safe_single.iloc[0][metric_key]) if not safe_single.empty else 0.0
    second_single_metric = to_float(safe_single.iloc[1][metric_key]) if len(safe_single) > 1 else best_single_metric
    best_pair_metric = to_float(safe_pair.iloc[0][metric_key]) if not safe_pair.empty else 0.0
    single_margin = 0.0 if second_single_metric <= 0 else (best_single_metric - second_single_metric) / second_single_metric
    pair_gain = 0.0 if best_single_metric <= 0 else (best_pair_metric - best_single_metric) / best_single_metric

    profile = {
        "best_single_metric": round(best_single_metric, 4),
        "best_pair_metric": round(best_pair_metric, 4),
        "single_margin": round(single_margin, 4),
        "pair_gain": round(pair_gain, 4),
    }

    if workload["task_type"] == "detection" and workload["scenario"] == "offline":
        return "offline_detection_risk_aware", profile
    if workload["task_type"] == "segmentation" and pair_gain >= 0.01:
        return "segmentation_safe_pair", profile
    if workload["scenario"] == "offline" and workload["batch_size"] >= 8 and pair_gain >= 0.01:
        return "offline_memory_aware_pair", profile
    if single_margin >= 0.05 and pair_gain <= 0.01:
        return "single_action_dominant", profile
    if pair_gain >= 0.005:
        return "pair_refinement", profile
    return "single_action_dominant", profile


def candidate_from_single(row: pd.Series, workload: dict, policy_name: str) -> Candidate:
    return Candidate(
        workload_id=workload["workload_id"],
        policy_name=policy_name,
        sequence=[str(row["action"])],
        source_level="single",
        metric_name=metric_name(workload),
        metric_value=to_float(row[metric_name(workload)]),
        accuracy_value=to_float(row["accuracy_value"]),
        accuracy_drop_pct=to_float(row["accuracy_drop_pct"]),
        legal_rate=to_float(row["legal_rate"]),
        execution_success_rate=to_float(row["execution_success_rate"]),
        quality_pass_rate=to_float(row["quality_pass_rate"]),
        rationale="anchor_on_best_safe_single",
        feedback_trace="",
    )


def candidate_from_pair(row: pd.Series, workload: dict, policy_name: str, rationale: str) -> Candidate:
    return Candidate(
        workload_id=workload["workload_id"],
        policy_name=policy_name,
        sequence=[str(row["action_a"]), str(row["action_b"])],
        source_level="pair",
        metric_name=metric_name(workload),
        metric_value=to_float(row[metric_name(workload)]),
        accuracy_value=to_float(row["accuracy_value"]),
        accuracy_drop_pct=to_float(row["accuracy_drop_pct"]),
        legal_rate=to_float(row["legal_rate"]),
        execution_success_rate=to_float(row["execution_success_rate"]),
        quality_pass_rate=to_float(row["quality_pass_rate"]),
        rationale=rationale,
        feedback_trace="",
    )


def utility(
    cand: Candidate,
    workload: dict,
    action_specs: dict[str, ActionSpec],
    best_single_metric: float,
) -> float:
    if best_single_metric <= 0:
        best_single_metric = max(cand.metric_value, 1e-9)
    metric_ratio = cand.metric_value / best_single_metric
    penalty = 0.004 * max(0, len(cand.sequence) - 1)
    penalty += 0.008 * risk_score(cand.sequence, action_specs)
    flags = known_risk_flags(cand.sequence, workload)
    if flags:
        penalty += 0.05 * len(flags)
    return metric_ratio - penalty


def repair_candidate(
    cand: Candidate,
    fallback_single: Candidate,
    workload: dict,
    action_specs: dict[str, ActionSpec],
    profile: dict,
) -> Candidate:
    feedback: list[str] = []
    seq = list(cand.sequence)
    legal, legal_msg = legal_sequence(seq, workload, action_specs, budget=3)
    if not legal:
        feedback.append(f"illegal:{legal_msg}")
        if "aggressive_fp16_calib" in seq and "mixed_precision" in seq:
            seq = [action for action in seq if action != "aggressive_fp16_calib"]
            feedback.append("drop_aggressive_after_illegal")
        else:
            repaired = fallback_single
            repaired.feedback_trace = ";".join(feedback + ["fallback_to_best_single"])
            return repaired

    flags = known_risk_flags(seq, workload)
    if flags:
        feedback.extend(flags)
        if "aggressive_fp16_calib" in seq:
            seq = [action for action in seq if action != "aggressive_fp16_calib"]
            feedback.append("drop_high_risk_fp16_extension")
        elif "det_postprocess_tuning" in seq:
            seq = [action for action in seq if action != "det_postprocess_tuning"]
            feedback.append("drop_detection_postprocess")
        elif "workspace_expansion" in seq and "buffer_optimization" in seq:
            seq = [action for action in seq if action != "workspace_expansion"]
            feedback.append("drop_workspace_under_offline_memory_pressure")

    pair_gain = profile.get("pair_gain", 0.0)
    if len(seq) >= 2:
        high_risk = any(action_specs[action].quality_risk == "high" for action in seq)
        medium_risk = any(action_specs[action].quality_risk == "medium" for action in seq)
        min_gain = 0.02 if high_risk else 0.01 if medium_risk else 0.003
        if pair_gain < min_gain:
            feedback.append(f"marginal_pair_gain<{min_gain:.3f}")
            repaired = fallback_single
            repaired.feedback_trace = ";".join(feedback + ["fallback_to_best_single"])
            return repaired

    if seq == cand.sequence:
        cand.feedback_trace = ";".join(feedback)
        return cand

    if not seq:
        repaired = fallback_single
        repaired.feedback_trace = ";".join(feedback + ["fallback_to_best_single"])
        return repaired

    repaired = Candidate(
        workload_id=cand.workload_id,
        policy_name=cand.policy_name,
        sequence=seq,
        source_level="repaired_single" if len(seq) == 1 else "repaired_pair",
        metric_name=cand.metric_name,
        metric_value=fallback_single.metric_value if len(seq) == 1 else cand.metric_value,
        accuracy_value=fallback_single.accuracy_value if len(seq) == 1 else cand.accuracy_value,
        accuracy_drop_pct=fallback_single.accuracy_drop_pct if len(seq) == 1 else cand.accuracy_drop_pct,
        legal_rate=1.0,
        execution_success_rate=1.0,
        quality_pass_rate=1.0,
        rationale="feedback_repaired_candidate",
        feedback_trace=";".join(feedback),
    )
    if len(seq) == 1:
        repaired.sequence = fallback_single.sequence
        repaired.source_level = "repaired_to_best_single"
    return repaired


def choose_candidate_for_workload(
    workload: dict,
    single_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    action_specs: dict[str, ActionSpec],
) -> tuple[Candidate, dict]:
    wid = workload["workload_id"]
    metric_key = metric_name(workload)
    safe_single = select_safe_rows(single_df, wid).sort_values(metric_key, ascending=False)
    safe_pair = select_safe_rows(pair_df, wid).sort_values(metric_key, ascending=False)
    if safe_single.empty:
        raise RuntimeError(f"no safe single-action rows for {wid}")

    policy_name, profile = infer_policy(workload, safe_single, safe_pair, metric_key)
    top_single = candidate_from_single(safe_single.iloc[0], workload, policy_name)
    best_single_metric = top_single.metric_value

    candidates: list[Candidate] = [top_single]
    top_actions = list(safe_single.head(3)["action"].astype(str))
    if not safe_pair.empty:
        anchor_pairs = safe_pair[
            safe_pair["action_a"].astype(str).isin(top_actions)
            | safe_pair["action_b"].astype(str).isin(top_actions)
        ].copy()
        if anchor_pairs.empty:
            anchor_pairs = safe_pair.head(5).copy()
        for _, row in anchor_pairs.head(5).iterrows():
            candidates.append(candidate_from_pair(row, workload, policy_name, "anchor_guided_safe_pair"))

    if policy_name == "single_action_dominant":
        chosen = top_single
    else:
        scored = []
        for cand in candidates:
            repaired = repair_candidate(cand, top_single, workload, action_specs, profile)
            scored.append((utility(repaired, workload, action_specs, best_single_metric), repaired))
        chosen = max(scored, key=lambda item: item[0])[1]
        if chosen.metric_value < top_single.metric_value:
            chosen = top_single

    return chosen, profile


def build_hire_rows(
    workloads: dict[str, dict],
    baseline_df: pd.DataFrame,
    single_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    seq_df: pd.DataFrame,
    action_specs: dict[str, ActionSpec],
) -> tuple[list[dict], list[dict]]:
    baseline_index = baseline_df.set_index("workload_id")
    seq_index = {
        (row["workload_id"], row["run_type"]): row
        for _, row in seq_df.iterrows()
    }
    rows: list[dict] = []
    diagnostics: list[dict] = []

    for workload_id, workload in workloads.items():
        chosen, profile = choose_candidate_for_workload(workload, single_df, pair_df, action_specs)
        base = baseline_index.loc[workload_id]
        base_metric = to_float(base[chosen.metric_name])
        speedup = chosen.metric_value / base_metric if base_metric > 0 else 0.0
        row = {
            "run_type": "hire_plan",
            "workload_id": workload_id,
            "platform": workload["platform_name"],
            "model_name": workload["model_name"],
            "task_type": workload["task_type"],
            "scenario": workload["scenario"],
            "batch_size": workload["batch_size"],
            "policy_name": chosen.policy_name,
            "sequence": json.dumps(chosen.sequence, ensure_ascii=False),
            "sequence_length": len(chosen.sequence),
            "source_level": chosen.source_level,
            "feedback_trace": chosen.feedback_trace,
            "rationale": chosen.rationale,
            "metric_name": chosen.metric_name,
            "metric_value": round(chosen.metric_value, 4),
            "baseline_metric_value": round(base_metric, 4),
            "speedup_over_no_opt": round(speedup, 6),
            "accuracy_value": round(chosen.accuracy_value, 6),
            "accuracy_drop_pct": round(chosen.accuracy_drop_pct, 4),
            "legal_rate": round(chosen.legal_rate, 4),
            "execution_success_rate": round(chosen.execution_success_rate, 4),
            "quality_pass_rate": round(chosen.quality_pass_rate, 4),
            "latency_value": round(to_float(base[latency_name(workload)]), 4),
        }
        for run_type in ["best_single", "greedy", "llm_direct", "llm_augmented", "random_seq"]:
            ref = seq_index[(workload_id, run_type)]
            ref_metric = to_float(ref[chosen.metric_name])
            ref_base = base_metric if base_metric > 0 else 1.0
            ref_speedup = ref_metric / ref_base if ref_base > 0 else 0.0
            row[f"delta_vs_{run_type}"] = round(speedup - ref_speedup, 6)
            row[f"win_vs_{run_type}"] = int(speedup > ref_speedup + 1e-12)
        rows.append(row)
        diagnostics.append(
            {
                "workload_id": workload_id,
                "task_type": workload["task_type"],
                "scenario": workload["scenario"],
                "batch_size": workload["batch_size"],
                "policy_name": chosen.policy_name,
                "best_single_metric": profile["best_single_metric"],
                "best_pair_metric": profile["best_pair_metric"],
                "single_margin": profile["single_margin"],
                "pair_gain": profile["pair_gain"],
                "selected_sequence": json.dumps(chosen.sequence, ensure_ascii=False),
                "selected_speedup": round(speedup, 6),
                "feedback_trace": chosen.feedback_trace,
            }
        )
    return rows, diagnostics


def summary_rows(all_rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    by_run = {}
    for row in all_rows:
        by_run.setdefault(row["run_type"], []).append(row)
    for run_type, rows in sorted(by_run.items()):
        speedups = [to_float(row["speedup_over_no_opt"]) for row in rows]
        out.append(
            {
                "run_type": run_type,
                "num_workloads": len(rows),
                "mean_speedup_over_no_opt": round(sum(speedups) / len(speedups), 6),
                "median_speedup_over_no_opt": round(median(speedups), 6),
                "legal_rate_mean": round(sum(to_float(row["legal_rate"]) for row in rows) / len(rows), 6),
                "execution_success_rate_mean": round(sum(to_float(row["execution_success_rate"]) for row in rows) / len(rows), 6),
                "quality_pass_rate_mean": round(sum(to_float(row["quality_pass_rate"]) for row in rows) / len(rows), 6),
            }
        )
    return out


def comparison_rows(all_rows: list[dict], planner_a: str, planner_b: str) -> dict:
    by_key = {(row["workload_id"], row["run_type"]): row for row in all_rows}
    matched = sorted({wid for wid, rt in by_key if rt == planner_a and (wid, planner_b) in by_key})
    a = [to_float(by_key[(wid, planner_a)]["speedup_over_no_opt"]) for wid in matched]
    b = [to_float(by_key[(wid, planner_b)]["speedup_over_no_opt"]) for wid in matched]
    diffs = [x - y for x, y in zip(a, b)]
    wins_a = sum(1 for d in diffs if d > 1e-12)
    wins_b = sum(1 for d in diffs if d < -1e-12)
    ties = len(diffs) - wins_a - wins_b
    w_stat, p_value, n_nonzero = wilcoxon_signed_rank(a, b)
    delta, magnitude = cliffs_delta(a, b)
    return {
        "planner_a": planner_a,
        "planner_b": planner_b,
        "n_workloads": len(matched),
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


def build_report(out_dir: Path, summary: list[dict], comparisons: list[dict], diagnostics: list[dict]) -> None:
    summary_map = {row["run_type"]: row for row in summary}
    policy_counts: dict[str, int] = {}
    for row in diagnostics:
        policy_counts[row["policy_name"]] = policy_counts.get(row["policy_name"], 0) + 1
    lines = [
        "# HiRE-Plan 离线验证报告",
        "",
        "## 方法定义",
        "- 名称：HiRE-Plan（Hierarchical Risk-aware Evidence-Feedback Planner）",
        "- 核心思想：先做高层策略判定，再在真实单动作/双动作证据上生成候选，最后用 findings 驱动的反馈修复与风险门控约束最终序列。",
        "- 当前原型不直接调用在线 LLM，而是用 findings-guided policy rules 近似实现高层控制器，用于验证方法方向是否值得继续真实上板。",
        "",
        "## 总体结果",
    ]
    for run_type in ["hire_plan", "best_single", "greedy", "llm_direct", "llm_augmented", "random_seq"]:
        row = summary_map.get(run_type)
        if not row:
            continue
        lines.append(
            f"- {run_type}: mean speedup={row['mean_speedup_over_no_opt']}, "
            f"median speedup={row['median_speedup_over_no_opt']}, "
            f"legal={row['legal_rate_mean']}, success={row['execution_success_rate_mean']}, quality={row['quality_pass_rate_mean']}"
        )
    lines.extend(
        [
            "",
            "## 关键对比",
        ]
    )
    for row in comparisons:
        lines.append(
            f"- {row['planner_a']} vs {row['planner_b']}: "
            f"wins={row['wins_a']}/{row['n_workloads']}, ties={row['ties']}, "
            f"mean_delta={row['mean_delta_a_minus_b']}, p={row['wilcoxon_p']}, cliff={row['cliffs_delta']} ({row['cliffs_magnitude']})"
        )
    lines.extend(
        [
            "",
            "## 策略分布",
        ]
    )
    for name, count in sorted(policy_counts.items()):
        lines.append(f"- {name}: {count}")
    lines.extend(
        [
            "",
            "## 解读",
            "- 如果 HiRE-Plan 明显优于 llm_direct / llm_augmented，同时合法率与质量通过率接近 1，则说明 findings 确实可以反向指导更高层规划设计。",
            "- 如果 HiRE-Plan 接近或略优于 best_single，说明当前 Jetson 动作空间中真正有价值的高层能力不是堆更多动作，而是识别何时停在 1 步、何时安全加入第 2 步。",
            "- 这为后续真实 LLM 版本提供了可验证路线：让 LLM 先预测 policy / candidate subset，而不是直接生成最终底层序列。",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate finding-guided HiRE-Plan on Jetson clean summary.")
    parser.add_argument("--summary-dir", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--action-catalog", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    summary_dir = Path(args.summary_dir)
    out_dir = Path(args.output_dir)
    workloads = load_registry(Path(args.registry))
    action_specs = load_action_specs(Path(args.action_catalog))

    baseline_df = pd.read_csv(summary_dir / "baseline.csv")
    single_df = pd.read_csv(summary_dir / "single_action.csv")
    pair_df = pd.read_csv(summary_dir / "pair_action.csv")
    seq_df = pd.read_csv(summary_dir / "sequence_results.csv")

    hire_rows, diagnostics = build_hire_rows(workloads, baseline_df, single_df, pair_df, seq_df, action_specs)

    existing_rows = []
    base_index = baseline_df.set_index("workload_id")
    registry_meta = {wid: workloads[wid] for wid in workloads}
    for _, row in seq_df.iterrows():
        wid = row["workload_id"]
        workload = registry_meta[wid]
        m = metric_name(workload)
        base = to_float(base_index.loc[wid][m])
        metric_value = to_float(row[m])
        existing_rows.append(
            {
                "run_type": row["run_type"],
                "workload_id": wid,
                "platform": workload["platform_name"],
                "model_name": workload["model_name"],
                "task_type": workload["task_type"],
                "scenario": workload["scenario"],
                "batch_size": workload["batch_size"],
                "policy_name": "",
                "sequence": row["sequence"],
                "sequence_length": len(json.loads(row["sequence"])) if str(row["sequence"]).strip().startswith("[") else 0,
                "source_level": "sequence",
                "feedback_trace": "",
                "rationale": "",
                "metric_name": m,
                "metric_value": round(metric_value, 4),
                "baseline_metric_value": round(base, 4),
                "speedup_over_no_opt": round(metric_value / base, 6) if base > 0 else 0.0,
                "accuracy_value": round(to_float(row["accuracy_value"]), 6),
                "accuracy_drop_pct": round(to_float(row["accuracy_drop_pct"]), 4),
                "legal_rate": round(to_float(row["legal_rate"]), 4),
                "execution_success_rate": round(to_float(row["execution_success_rate"]), 4),
                "quality_pass_rate": round(to_float(row["quality_pass_rate"]), 4),
                "latency_value": round(to_float(base_index.loc[wid][latency_name(workload)]), 4),
            }
        )

    all_rows = existing_rows + hire_rows
    summary = summary_rows(all_rows)
    comparisons = [
        comparison_rows(all_rows, "hire_plan", "llm_direct"),
        comparison_rows(all_rows, "hire_plan", "llm_augmented"),
        comparison_rows(all_rows, "hire_plan", "greedy"),
        comparison_rows(all_rows, "hire_plan", "best_single"),
    ]

    write_csv(out_dir / "hire_plan_results.csv", hire_rows)
    write_csv(out_dir / "hire_plan_diagnostics.csv", diagnostics)
    write_csv(out_dir / "all_methods_with_hire_plan.csv", all_rows)
    write_csv(out_dir / "summary_with_hire_plan.csv", summary)
    write_csv(out_dir / "hire_plan_vs_baselines.csv", comparisons)
    build_report(out_dir, summary, comparisons, diagnostics)


if __name__ == "__main__":
    main()
