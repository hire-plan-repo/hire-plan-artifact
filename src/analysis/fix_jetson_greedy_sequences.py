from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import pandas as pd


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_sequence(value):
    if isinstance(value, list):
        return value
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return []
    return parsed if isinstance(parsed, list) else []


def greedy_sequence_for_workload(workload_id: str, scenario: str, single_df: pd.DataFrame, pair_df: pd.DataFrame, budget: int) -> list[str]:
    metric_name = "offline_fps" if scenario == "offline" else "single_fps"
    ranked = single_df.sort_values(metric_name, ascending=False)
    pair_scores = {}
    for _, row in pair_df.iterrows():
        a = row.get("action_a", "")
        b = row.get("action_b", "")
        pair_scores[(a, b)] = float(row.get(metric_name, 0.0))

    greedy_seq: list[str] = []
    used: set[str] = set()
    limit = budget if budget > 0 else len(ranked)
    while len(greedy_seq) < limit:
        best_action = None
        best_score = float("-inf")
        for _, row in ranked.iterrows():
            action = row.get("action", "")
            if not action or action in used:
                continue
            score = float(row.get(metric_name, 0.0))
            if greedy_seq:
                score += 0.1 * pair_scores.get((greedy_seq[-1], action), 0.0)
            if score > best_score:
                best_score = score
                best_action = action
        if best_action is None:
            break
        greedy_seq.append(best_action)
        used.add(best_action)
    return greedy_seq


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild greedy sequences for Jetson summary tables.")
    parser.add_argument("--xlsx", required=True)
    parser.add_argument("--single-action", required=True)
    parser.add_argument("--pair-action", required=True)
    parser.add_argument("--main-results", required=True)
    parser.add_argument("--budget", type=int, default=3)
    args = parser.parse_args()

    xlsx_path = Path(args.xlsx)
    single_df = pd.read_csv(args.single_action)
    pair_df = pd.read_csv(args.pair_action)
    main_df = pd.read_csv(args.main_results)

    greedy_rows = []
    for _, row in main_df.iterrows():
        if row.get("run_type") != "greedy":
            continue
        workload_id = row["workload_id"]
        scenario = row["scenario"]
        sub_single = single_df[single_df["workload_id"] == workload_id].copy()
        sub_pair = pair_df[pair_df["workload_id"] == workload_id].copy()
        seq = greedy_sequence_for_workload(workload_id, scenario, sub_single, sub_pair, args.budget)
        if not seq:
            # fallback to best single action if greedy still cannot produce anything
            metric_name = "offline_fps" if scenario == "offline" else "single_fps"
            if not sub_single.empty:
                seq = [sub_single.sort_values(metric_name, ascending=False).iloc[0]["action"]]
        greedy_rows.append((workload_id, json.dumps(seq, ensure_ascii=False)))

    greedy_map = dict(greedy_rows)
    if not greedy_map:
        raise RuntimeError("no greedy rows could be reconstructed")

    # update workbook sheets
    xl = pd.ExcelFile(xlsx_path)
    out = {}
    for sheet in xl.sheet_names:
        df = pd.read_excel(xlsx_path, sheet_name=sheet)
        workload_col = "workload_id" if "workload_id" in df.columns else None
        if workload_col is None and "logical_workload_id" in df.columns:
            workload_col = "logical_workload_id"
        if "run_type" in df.columns and workload_col and "sequence" in df.columns:
            mask = df["run_type"] == "greedy"
            if mask.any():
                df.loc[mask, "sequence"] = df.loc[mask, workload_col].map(greedy_map).fillna(df.loc[mask, "sequence"])
                if "resolved_effective_sequence" in df.columns:
                    df.loc[mask, "resolved_effective_sequence"] = df.loc[mask, workload_col].map(greedy_map).fillna(df.loc[mask, "resolved_effective_sequence"])
        out[sheet] = df

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet, df in out.items():
            df.to_excel(writer, sheet_name=sheet, index=False)

    # also patch the CSV view if present alongside the workbook
    csv_candidates = [xlsx_path.with_name("table_main_results.csv"), xlsx_path.with_name("table_workload_summary.csv")]
    for csv_path in csv_candidates:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if "run_type" in df.columns:
                mask = df["run_type"] == "greedy"
                if mask.any():
                    df.loc[mask, "sequence"] = df.loc[mask, "workload_id"].map(greedy_map).fillna(df.loc[mask, "sequence"])
                    df.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
