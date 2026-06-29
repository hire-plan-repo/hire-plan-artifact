from __future__ import annotations

import argparse
import ast
import csv
import json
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
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(value) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def parse_sequence(text: str) -> list[str]:
    try:
        data = ast.literal_eval(text)
        if isinstance(data, list):
            return [str(x) for x in data]
    except Exception:
        pass
    return []


def primary_metric_for_row(row: dict) -> str:
    return "offline_fps" if row.get("scenario") == "offline" else "single_fps"


def build_method_index(main_rows: list[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for row in main_rows:
        out[(row["workload_id"], row["run_type"])] = row
    return out


def build_sequence_index(sequence_rows: list[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for row in sequence_rows:
        out[(row["workload_id"], row["run_type"])] = row
    return out


def detect_planner_fallback(notes_text: str) -> int:
    return int("planner_error_fallback" in (notes_text or ""))


def build_reliability_plus(main_rows: list[dict], sequence_index: dict[tuple[str, str], dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in main_rows:
        grouped[row["run_type"]].append(row)

    rows = []
    for run_type, items in sorted(grouped.items()):
        fallback_hits = 0
        for item in items:
            detail = sequence_index.get((item["workload_id"], item["run_type"]), {})
            fallback_hits += detect_planner_fallback(detail.get("notes", ""))
        n = len(items)
        rows.append(
            {
                "run_type": run_type,
                "num_workloads": n,
                "mean_speedup_over_no_opt": round(sum(to_float(i["speedup_over_no_opt"]) for i in items) / n, 4),
                "mean_legal_rate": round(sum(to_float(i["legal_rate"]) for i in items) / n, 4),
                "mean_execution_success_rate": round(sum(to_float(i["execution_success_rate"]) for i in items) / n, 4),
                "mean_quality_pass_rate": round(sum(to_float(i["quality_pass_rate"]) for i in items) / n, 4),
                "planner_fallback_count": fallback_hits,
                "planner_fallback_rate": round(fallback_hits / n if n else 0.0, 4),
            }
        )
    return rows


def build_failure_modes(main_rows: list[dict], sequence_index: dict[tuple[str, str], dict]) -> list[dict]:
    target_methods = {"llm_direct", "llm_augmented", "hire_plan"}
    rows = []
    for run_type in sorted(target_methods):
        items = [r for r in main_rows if r["run_type"] == run_type]
        if not items:
            continue
        invalid = 0
        exec_fail = 0
        quality_fail = 0
        budget_exceed = 0
        conflict_or_dep = 0
        fallback = 0
        for item in items:
            seq = parse_sequence(item.get("sequence", ""))
            detail = sequence_index.get((item["workload_id"], run_type), {})
            notes = detail.get("notes", "")
            if to_float(item["legal_rate"]) < 1.0:
                invalid += 1
            if to_float(item["execution_success_rate"]) < 1.0:
                exec_fail += 1
            if to_float(item["quality_pass_rate"]) < 1.0:
                quality_fail += 1
            if len(seq) > 3:
                budget_exceed += 1
            if "requires mixed_precision earlier" in notes or "conflict" in notes or "forbidden" in notes:
                conflict_or_dep += 1
            if detect_planner_fallback(notes):
                fallback += 1
        n = len(items)
        rows.append(
            {
                "run_type": run_type,
                "num_workloads": n,
                "invalid_sequence_count": invalid,
                "invalid_sequence_rate": round(invalid / n if n else 0.0, 4),
                "budget_violation_count": budget_exceed,
                "budget_violation_rate": round(budget_exceed / n if n else 0.0, 4),
                "dependency_or_conflict_count": conflict_or_dep,
                "dependency_or_conflict_rate": round(conflict_or_dep / n if n else 0.0, 4),
                "execution_failure_count": exec_fail,
                "execution_failure_rate": round(exec_fail / n if n else 0.0, 4),
                "quality_failure_count": quality_fail,
                "quality_failure_rate": round(quality_fail / n if n else 0.0, 4),
                "planner_fallback_count": fallback,
                "planner_fallback_rate": round(fallback / n if n else 0.0, 4),
            }
        )
    return rows


def build_planning_cost(main_rows: list[dict], sequence_index: dict[tuple[str, str], dict], plan_roots: list[Path]) -> list[dict]:
    target_methods = {"llm_direct", "llm_augmented", "hire_plan"}
    plan_cache: dict[tuple[str, str], dict] = {}
    for root in plan_roots:
        for manifest_path in root.glob("*/planning/*_plan.json"):
            try:
                data = load_json(manifest_path)
            except Exception:
                continue
            workload_id = manifest_path.parent.parent.name
            planner_name = manifest_path.name.replace("_plan.json", "")
            run_type = {
                "llm_direct": "llm_direct",
                "llm_augmented": "llm_augmented",
                "hire_plan": "hire_plan",
            }.get(planner_name)
            if run_type:
                plan_cache[(workload_id, run_type)] = data

    rows = []
    for run_type in sorted(target_methods):
        items = [r for r in main_rows if r["run_type"] == run_type]
        if not items:
            continue
        latencies = []
        tokens = []
        for item in items:
            plan = plan_cache.get((item["workload_id"], run_type), {})
            detail = sequence_index.get((item["workload_id"], run_type), {})
            lat = to_float(plan.get("planner_latency_ms", detail.get("planner_latency_ms", 0.0)))
            tok = to_float(plan.get("planner_tokens", detail.get("planner_tokens", 0.0)))
            latencies.append(lat)
            tokens.append(tok)
        n = len(items)
        rows.append(
            {
                "run_type": run_type,
                "num_workloads": n,
                "avg_planner_latency_ms": round(sum(latencies) / n if n else 0.0, 4),
                "median_like_planner_latency_ms": round(sorted(latencies)[n // 2] if n else 0.0, 4),
                "avg_planner_tokens": round(sum(tokens) / n if n else 0.0, 4),
                "avg_llm_calls": 1.0,
            }
        )
    return rows


def build_gain_source(main_rows: list[dict]) -> list[dict]:
    target_methods = {"llm_direct", "llm_augmented", "hire_plan"}
    rows = []
    risky_actions = {"aggressive_fp16_calib", "det_postprocess_tuning", "workspace_expansion"}
    for run_type in sorted(target_methods):
        items = [r for r in main_rows if r["run_type"] == run_type]
        if not items:
            continue
        first_actions = Counter()
        seq_len_hist = Counter()
        risky_use = 0
        det_post_use = 0
        det_post_fail = 0
        for item in items:
            seq = parse_sequence(item.get("sequence", ""))
            seq_len_hist[len(seq)] += 1
            if seq:
                first_actions[seq[0]] += 1
            if any(a in risky_actions for a in seq):
                risky_use += 1
            if "det_postprocess_tuning" in seq:
                det_post_use += 1
                if to_float(item["execution_success_rate"]) < 1.0 or to_float(item["quality_pass_rate"]) < 1.0:
                    det_post_fail += 1
        n = len(items)
        top_first_action, top_first_count = ("", 0)
        if first_actions:
            top_first_action, top_first_count = first_actions.most_common(1)[0]
        rows.append(
            {
                "run_type": run_type,
                "num_workloads": n,
                "top_first_action": top_first_action,
                "top_first_action_ratio": round(top_first_count / n if n else 0.0, 4),
                "len1_ratio": round(seq_len_hist[1] / n if n else 0.0, 4),
                "len2_ratio": round(seq_len_hist[2] / n if n else 0.0, 4),
                "len3_ratio": round(seq_len_hist[3] / n if n else 0.0, 4),
                "risky_action_usage_rate": round(risky_use / n if n else 0.0, 4),
                "det_postprocess_usage_rate": round(det_post_use / n if n else 0.0, 4),
                "det_postprocess_failure_rate": round(det_post_fail / det_post_use if det_post_use else 0.0, 4),
            }
        )
    return rows


def build_case_studies(main_rows: list[dict], sequence_index: dict[tuple[str, str], dict]) -> list[dict]:
    method_index = build_method_index(main_rows)
    workloads = sorted({r["workload_id"] for r in main_rows})
    scored = []
    for wid in workloads:
        base = method_index.get((wid, "best_single"))
        direct = method_index.get((wid, "llm_direct"))
        aug = method_index.get((wid, "llm_augmented"))
        hire = method_index.get((wid, "hire_plan"))
        if not (base and direct and aug and hire):
            continue
        metric = primary_metric_for_row(base)
        diffs = {
            "hire_minus_direct": to_float(hire[metric]) - to_float(direct[metric]),
            "hire_minus_aug": to_float(hire[metric]) - to_float(aug[metric]),
            "hire_minus_best_single": to_float(hire[metric]) - to_float(base[metric]),
        }
        risk = int(to_float(direct["execution_success_rate"]) < 1.0 or to_float(aug["execution_success_rate"]) < 1.0)
        scored.append((wid, diffs, risk, hire.get("scenario", "")))

    best_improve = sorted(scored, key=lambda x: (x[1]["hire_minus_direct"] + x[1]["hire_minus_aug"]), reverse=True)
    worst_gap = sorted(scored, key=lambda x: x[1]["hire_minus_best_single"])
    risky = [x for x in scored if x[2] == 1]

    selected = []
    for group in (best_improve[:2], worst_gap[:2], risky[:2]):
        for item in group:
            if item[0] not in selected:
                selected.append(item[0])

    rows = []
    for wid in selected[:6]:
        row_base = method_index.get((wid, "best_single"), {})
        row_direct = method_index.get((wid, "llm_direct"), {})
        row_aug = method_index.get((wid, "llm_augmented"), {})
        row_hire = method_index.get((wid, "hire_plan"), {})
        metric = primary_metric_for_row(row_base or row_direct or row_aug or row_hire)
        detail_hire = sequence_index.get((wid, "hire_plan"), {})
        rows.append(
            {
                "workload_id": wid,
                "scenario": row_hire.get("scenario", row_direct.get("scenario", "")),
                "task_type": row_hire.get("task_type", row_direct.get("task_type", "")),
                "best_single_metric": row_base.get(metric, ""),
                "best_single_sequence": row_base.get("sequence", ""),
                "llm_direct_metric": row_direct.get(metric, ""),
                "llm_direct_sequence": row_direct.get("sequence", ""),
                "llm_augmented_metric": row_aug.get(metric, ""),
                "llm_augmented_sequence": row_aug.get("sequence", ""),
                "hire_plan_metric": row_hire.get(metric, ""),
                "hire_plan_sequence": row_hire.get("sequence", ""),
                "hire_plan_policy_name": detail_hire.get("policy_name", ""),
                "hire_plan_notes": detail_hire.get("notes", ""),
            }
        )
    return rows


def build_stats_plus(main_rows: list[dict]) -> list[dict]:
    method_index = build_method_index(main_rows)
    comparisons = [
        ("hire_plan", "llm_direct"),
        ("hire_plan", "llm_augmented"),
        ("hire_plan", "greedy"),
        ("hire_plan", "best_single"),
    ]
    rows = []
    for a, b in comparisons:
        diffs = []
        wins_a = wins_b = ties = 0
        for wid in sorted({r["workload_id"] for r in main_rows}):
            ra = method_index.get((wid, a))
            rb = method_index.get((wid, b))
            if not (ra and rb):
                continue
            metric = primary_metric_for_row(ra)
            diff = to_float(ra.get(metric, 0.0)) - to_float(rb.get(metric, 0.0))
            diffs.append(diff)
            if diff > 1e-12:
                wins_a += 1
            elif diff < -1e-12:
                wins_b += 1
            else:
                ties += 1
        if not diffs:
            continue
        rows.append(
            {
                "planner_a": a,
                "planner_b": b,
                "num_pairs": len(diffs),
                "mean_diff_a_minus_b": round(sum(diffs) / len(diffs), 4),
                "wins_a": wins_a,
                "wins_b": wins_b,
                "ties": ties,
            }
        )
    return rows


def group_rows_by_workload(rows: list[dict], key_field: str = "workload_id") -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row[key_field]].append(row)
    return grouped


def choose_best_row(candidates: list[dict], metric: str) -> dict | None:
    if not candidates:
        return None
    return max(candidates, key=lambda r: to_float(r.get(metric, 0.0)))


def is_safe_row(row: dict) -> bool:
    return (
        to_float(row.get("legal_rate", 0.0)) >= 1.0
        and to_float(row.get("execution_success_rate", 0.0)) >= 1.0
        and to_float(row.get("quality_pass_rate", 0.0)) >= 1.0
    )


def build_sequence_lookup(baseline_rows: list[dict], single_rows: list[dict], pair_rows: list[dict]) -> dict[tuple[str, tuple[str, ...]], dict]:
    lookup: dict[tuple[str, tuple[str, ...]], dict] = {}
    for row in baseline_rows:
        lookup[(row["workload_id"], tuple())] = {"source": "baseline", **row}
    for row in single_rows:
        lookup[(row["workload_id"], (row["action"],))] = {"source": "single", **row}
    for row in pair_rows:
        lookup[(row["workload_id"], (row["action_a"], row["action_b"]))] = {"source": "pair", **row}
    return lookup


def load_hire_plan_cache(raw_root: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    for plan_path in raw_root.glob("**/planning/hire_plan_plan.json"):
        try:
            data = load_json(plan_path)
        except Exception:
            continue
        workload_id = plan_path.parent.parent.name
        reason_data = {}
        reason = data.get("reason", "")
        if isinstance(reason, str) and reason.strip().startswith("{"):
            try:
                reason_data = json.loads(reason)
            except Exception:
                reason_data = {}
        merged = dict(data)
        merged["reason_data"] = reason_data
        cache[workload_id] = merged
    return cache


def derive_variant_rows(
    main_rows: list[dict],
    baseline_rows: list[dict],
    single_rows: list[dict],
    pair_rows: list[dict],
    hire_plan_cache: dict[str, dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    by_workload_main = group_rows_by_workload(main_rows)
    by_workload_single = group_rows_by_workload(single_rows)
    by_workload_pair = group_rows_by_workload(pair_rows)
    seq_lookup = build_sequence_lookup(baseline_rows, single_rows, pair_rows)

    derived_rows: list[dict] = []
    representative_meta: list[dict] = []
    baseline_compare_rows: list[dict] = []

    for workload_id, items in sorted(by_workload_main.items()):
        sample = items[0]
        metric = primary_metric_for_row(sample)
        singles = by_workload_single.get(workload_id, [])
        pairs = by_workload_pair.get(workload_id, [])
        safe_singles = [r for r in singles if is_safe_row(r)]
        safe_pairs = [r for r in pairs if is_safe_row(r)]
        best_safe_single = choose_best_row(safe_singles, metric) or choose_best_row(singles, metric)
        best_safe_pair = choose_best_row(safe_pairs, metric)
        best_pair_any = choose_best_row(pairs, metric)

        hire_plan = hire_plan_cache.get(workload_id, {})
        reason_data = hire_plan.get("reason_data", {})
        policy_name = hire_plan.get("policy_name", reason_data.get("policy_name", "single_action_dominant"))

        best_single_metric = to_float(best_safe_single.get(metric, 0.0)) if best_safe_single else 0.0
        best_pair_metric = to_float(best_safe_pair.get(metric, 0.0)) if best_safe_pair else 0.0
        pair_gain = 0.0 if best_single_metric <= 0 else (best_pair_metric - best_single_metric) / best_single_metric

        variant_to_seq: dict[str, tuple[str, ...]] = {}

        if best_safe_pair and best_pair_metric >= best_single_metric:
            variant_to_seq["safe_best_pair"] = (best_safe_pair["action_a"], best_safe_pair["action_b"])
        elif best_safe_single:
            variant_to_seq["safe_best_pair"] = (best_safe_single["action"],)
        else:
            variant_to_seq["safe_best_pair"] = tuple()

        if sample.get("task_type") == "detection" and sample.get("scenario") == "offline":
            det_safe_singles = [r for r in safe_singles if r.get("action") != "det_postprocess_tuning"]
            rule_pick = choose_best_row(det_safe_singles, metric) or best_safe_single
            variant_to_seq["rule_based_hierarchical"] = (rule_pick["action"],) if rule_pick else tuple()
        elif best_safe_pair and pair_gain >= 0.01:
            variant_to_seq["rule_based_hierarchical"] = (best_safe_pair["action_a"], best_safe_pair["action_b"])
        elif best_safe_single:
            variant_to_seq["rule_based_hierarchical"] = (best_safe_single["action"],)
        else:
            variant_to_seq["rule_based_hierarchical"] = tuple()

        variant_to_seq["hire_plan_wo_pair_evidence"] = (best_safe_single["action"],) if best_safe_single else tuple()

        risky_pairs_any = [r for r in pairs if "det_postprocess_tuning" in (r.get("action_a", ""), r.get("action_b", "")) or "aggressive_fp16_calib" in (r.get("action_a", ""), r.get("action_b", ""))]
        best_riskless_pair = choose_best_row(
            [r for r in pairs if "det_postprocess_tuning" not in (r.get("action_a", ""), r.get("action_b", ""))],
            metric,
        )
        no_risk_avoid_choice = best_pair_any if best_pair_any else best_safe_single
        if policy_name == "single_action_dominant" and best_safe_single:
            no_risk_avoid_choice = best_safe_single
        if no_risk_avoid_choice and "action_a" in no_risk_avoid_choice:
            variant_to_seq["hire_plan_wo_risk_avoidance"] = (no_risk_avoid_choice["action_a"], no_risk_avoid_choice["action_b"])
        elif no_risk_avoid_choice and "action" in no_risk_avoid_choice:
            variant_to_seq["hire_plan_wo_risk_avoidance"] = (no_risk_avoid_choice["action"],)
        else:
            variant_to_seq["hire_plan_wo_risk_avoidance"] = tuple()

        no_safe_filter_choice = best_pair_any or choose_best_row(singles, metric)
        if no_safe_filter_choice and "action_a" in no_safe_filter_choice and (best_single_metric <= 0 or pair_gain >= 0.005):
            variant_to_seq["hire_plan_wo_safe_filtering"] = (no_safe_filter_choice["action_a"], no_safe_filter_choice["action_b"])
        elif no_safe_filter_choice and "action" in no_safe_filter_choice:
            variant_to_seq["hire_plan_wo_safe_filtering"] = (no_safe_filter_choice["action"],)
        else:
            variant_to_seq["hire_plan_wo_safe_filtering"] = tuple()

        if best_safe_pair and sample.get("task_type") != "detection" and pair_gain >= 0.005:
            variant_to_seq["hire_plan_wo_llm"] = (best_safe_pair["action_a"], best_safe_pair["action_b"])
        elif best_safe_single:
            variant_to_seq["hire_plan_wo_llm"] = (best_safe_single["action"],)
        else:
            variant_to_seq["hire_plan_wo_llm"] = tuple()

        representative_meta.append(
            {
                "workload_id": workload_id,
                "scenario": sample.get("scenario", ""),
                "task_type": sample.get("task_type", ""),
                "policy_name": policy_name,
                "best_safe_single_metric": round(best_single_metric, 4),
                "best_safe_pair_metric": round(best_pair_metric, 4),
                "pair_gain_over_best_single": round(pair_gain, 4),
                "has_risky_pair_candidate": int(bool(risky_pairs_any)),
                "best_riskless_pair_metric": round(to_float(best_riskless_pair.get(metric, 0.0)) if best_riskless_pair else 0.0, 4),
            }
        )

        for variant, seq in variant_to_seq.items():
            src = seq_lookup.get((workload_id, tuple(seq)))
            if not src:
                continue
            derived_rows.append(
                {
                    "workload_id": workload_id,
                    "scenario": sample.get("scenario", ""),
                    "task_type": sample.get("task_type", ""),
                    "variant": variant,
                    "sequence": json.dumps(list(seq), ensure_ascii=False),
                    metric: src.get(metric, ""),
                    "accuracy_value": src.get("accuracy_value", ""),
                    "accuracy_drop_pct": src.get("accuracy_drop_pct", ""),
                    "legal_rate": src.get("legal_rate", ""),
                    "execution_success_rate": src.get("execution_success_rate", ""),
                    "quality_pass_rate": src.get("quality_pass_rate", ""),
                    "power_w": src.get("power_w", ""),
                    "source_level": src.get("source", ""),
                }
            )
            if variant in {"safe_best_pair", "rule_based_hierarchical"}:
                baseline_compare_rows.append(derived_rows[-1])
    return derived_rows, representative_meta, baseline_compare_rows


def select_representative_workloads(main_rows: list[dict], representative_meta: list[dict]) -> list[dict]:
    method_index = build_method_index(main_rows)
    meta_index = {r["workload_id"]: r for r in representative_meta}
    scored = []
    for wid in sorted({r["workload_id"] for r in main_rows}):
        direct = method_index.get((wid, "llm_direct"))
        aug = method_index.get((wid, "llm_augmented"))
        hire = method_index.get((wid, "hire_plan"))
        best_single = method_index.get((wid, "best_single"))
        if not (direct and aug and hire and best_single):
            continue
        metric = primary_metric_for_row(hire)
        score = {
            "workload_id": wid,
            "scenario": hire.get("scenario", ""),
            "task_type": hire.get("task_type", ""),
            "hire_minus_direct": round(to_float(hire.get(metric, 0.0)) - to_float(direct.get(metric, 0.0)), 4),
            "hire_minus_augmented": round(to_float(hire.get(metric, 0.0)) - to_float(aug.get(metric, 0.0)), 4),
            "hire_minus_best_single": round(to_float(hire.get(metric, 0.0)) - to_float(best_single.get(metric, 0.0)), 4),
            "direct_exec_fail": int(to_float(direct.get("execution_success_rate", 0.0)) < 1.0),
            "aug_exec_fail": int(to_float(aug.get("execution_success_rate", 0.0)) < 1.0),
            "hire_exec_fail": int(to_float(hire.get("execution_success_rate", 0.0)) < 1.0),
        }
        score.update(meta_index.get(wid, {}))
        scored.append(score)

    selected: list[str] = []

    def add(items: list[dict], limit: int) -> None:
        for item in items:
            if item["workload_id"] not in selected:
                selected.append(item["workload_id"])
            if len(selected) >= limit:
                return

    add(sorted(scored, key=lambda r: r["hire_minus_direct"] + r["hire_minus_augmented"], reverse=True), 2)
    add(sorted(scored, key=lambda r: r["hire_minus_best_single"]), 4)
    add([r for r in scored if r["direct_exec_fail"] or r["aug_exec_fail"]], 6)
    add([r for r in scored if r.get("scenario") == "offline" and r.get("task_type") == "detection"], 8)
    add(sorted(scored, key=lambda r: abs(r["hire_minus_direct"]) + abs(r["hire_minus_augmented"])), 10)

    return [next(r for r in scored if r["workload_id"] == wid) for wid in selected[:10]]


def build_ablation_summary(derived_rows: list[dict], representative_rows: list[dict]) -> list[dict]:
    rep_ids = {r["workload_id"] for r in representative_rows}
    target = [r for r in derived_rows if r["workload_id"] in rep_ids and r["variant"].startswith("hire_plan_wo_")]
    grouped = defaultdict(list)
    for row in target:
        grouped[row["variant"]].append(row)
    out = []
    for variant, rows in sorted(grouped.items()):
        n = len(rows)
        metrics = [to_float(r.get("offline_fps", r.get("single_fps", 0.0))) for r in rows]
        out.append(
            {
                "variant": variant,
                "num_workloads": n,
                "mean_metric_value": round(sum(metrics) / n if n else 0.0, 4),
                "mean_legal_rate": round(sum(to_float(r["legal_rate"]) for r in rows) / n if n else 0.0, 4),
                "mean_execution_success_rate": round(sum(to_float(r["execution_success_rate"]) for r in rows) / n if n else 0.0, 4),
                "mean_quality_pass_rate": round(sum(to_float(r["quality_pass_rate"]) for r in rows) / n if n else 0.0, 4),
            }
        )
    return out


def build_stronger_baselines_summary(baseline_compare_rows: list[dict], representative_rows: list[dict]) -> list[dict]:
    rep_ids = {r["workload_id"] for r in representative_rows}
    target = [r for r in baseline_compare_rows if r["workload_id"] in rep_ids]
    grouped = defaultdict(list)
    for row in target:
        grouped[row["variant"]].append(row)
    out = []
    for variant, rows in sorted(grouped.items()):
        n = len(rows)
        metrics = [to_float(r.get("offline_fps", r.get("single_fps", 0.0))) for r in rows]
        out.append(
            {
                "variant": variant,
                "num_workloads": n,
                "mean_metric_value": round(sum(metrics) / n if n else 0.0, 4),
                "mean_legal_rate": round(sum(to_float(r["legal_rate"]) for r in rows) / n if n else 0.0, 4),
                "mean_execution_success_rate": round(sum(to_float(r["execution_success_rate"]) for r in rows) / n if n else 0.0, 4),
                "mean_quality_pass_rate": round(sum(to_float(r["quality_pass_rate"]) for r in rows) / n if n else 0.0, 4),
            }
        )
    return out


def build_actual_variant_summary(actual_rows: list[dict], representative_rows: list[dict], variants: list[str]) -> list[dict]:
    rep_ids = {r["workload_id"] for r in representative_rows}
    target = [r for r in actual_rows if r.get("workload_id") in rep_ids and r.get("variant") in variants]
    grouped = defaultdict(list)
    for row in target:
        grouped[row["variant"]].append(row)
    out = []
    for variant in variants:
        rows = grouped.get(variant, [])
        if not rows:
            continue
        sample = rows[0]
        metric_field = primary_metric_for_row(sample)
        metric_values = [to_float(r.get(metric_field, 0.0)) for r in rows]
        out.append(
            {
                "variant": variant,
                "num_workloads": len(rows),
                "mean_metric_value": round(sum(metric_values) / len(rows) if rows else 0.0, 4),
                "mean_legal_rate": round(sum(to_float(r.get("legal_rate", 0.0)) for r in rows) / len(rows) if rows else 0.0, 4),
                "mean_execution_success_rate": round(sum(to_float(r.get("execution_success_rate", 0.0)) for r in rows) / len(rows) if rows else 0.0, 4),
                "mean_quality_pass_rate": round(sum(to_float(r.get("quality_pass_rate", 0.0)) for r in rows) / len(rows) if rows else 0.0, 4),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build enhanced Jetson task50 tables from rebuilt clean outputs.")
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hire-root", required=True)
    parser.add_argument("--enhanced-root", default="")
    args = parser.parse_args()

    clean_root = Path(args.clean_root)
    output_dir = Path(args.output_dir)
    hire_root = Path(args.hire_root)
    enhanced_root = Path(args.enhanced_root) if args.enhanced_root else None

    main_rows = load_csv(output_dir / "01_主结果总表.csv")
    sequence_rows = load_csv(clean_root / "summary" / "sequence_results.csv")
    baseline_rows = load_csv(clean_root / "summary" / "baseline.csv")
    single_rows = load_csv(clean_root / "summary" / "single_action.csv")
    pair_rows = load_csv(clean_root / "summary" / "pair_action.csv")
    sequence_index = build_sequence_index(sequence_rows)
    hire_plan_cache = load_hire_plan_cache(hire_root)
    actual_variant_rows = []
    if enhanced_root:
        actual_variant_rows = load_csv(enhanced_root / "summary" / "representative_enhanced_summary.csv")

    derived_rows, representative_meta, baseline_compare_rows = derive_variant_rows(
        main_rows, baseline_rows, single_rows, pair_rows, hire_plan_cache
    )
    representative_rows = select_representative_workloads(main_rows, representative_meta)

    ablation_rows = build_ablation_summary(derived_rows, representative_rows)
    stronger_rows = build_stronger_baselines_summary(baseline_compare_rows, representative_rows)
    detail_rows = derived_rows
    if actual_variant_rows:
        ablation_rows = build_actual_variant_summary(
            actual_variant_rows,
            representative_rows,
            [
                "hire_plan_full",
                "hire_plan_wo_safe_filtering",
                "hire_plan_wo_pair_evidence",
                "hire_plan_wo_risk_avoidance",
                "hire_plan_wo_llm",
            ],
        )
        stronger_rows = build_actual_variant_summary(
            actual_variant_rows,
            representative_rows,
            ["safe_best_pair", "rule_based_hierarchical"],
        )
        detail_rows = actual_variant_rows

    write_csv(output_dir / "16_总体可靠性增强表.csv", build_reliability_plus(main_rows, sequence_index))
    write_csv(output_dir / "17_失败模式统计表.csv", build_failure_modes(main_rows, sequence_index))
    write_csv(output_dir / "18_收益来源分析表.csv", build_gain_source(main_rows))
    write_csv(output_dir / "19_规划成本表.csv", build_planning_cost(main_rows, sequence_index, [hire_root, clean_root]))
    write_csv(output_dir / "20_代表性CaseStudy表.csv", build_case_studies(main_rows, sequence_index))
    write_csv(output_dir / "21_总体显著性增强表.csv", build_stats_plus(main_rows))
    write_csv(output_dir / "22_HiRE-Plan消融表.csv", ablation_rows)
    write_csv(output_dir / "23_更强规则基线比较表.csv", stronger_rows)
    write_csv(output_dir / "24_代表Workload选择表.csv", representative_rows)
    write_csv(output_dir / "25_代表Workload元数据表.csv", representative_meta)
    write_csv(output_dir / "26_派生变体逐Workload明细表.csv", detail_rows)


if __name__ == "__main__":
    main()
