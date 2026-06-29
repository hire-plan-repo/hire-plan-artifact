from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.build_paper_tables import (
    build_ablation_table,
    build_baseline_table,
    build_budget_table,
    build_pair_synergy_table,
    build_planner_aggregate_table,
    build_planner_detail_table,
    build_single_action_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-dir", default="outputs/real_suite")
    parser.add_argument("--budget-dir")
    parser.add_argument("--ablation-dir")
    parser.add_argument("--out-dir", default="outputs/tables/real_suite")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    build_baseline_table(args.suite_dir, out_dir / "baseline.csv")
    build_single_action_table(args.suite_dir, out_dir / "single_action.csv")
    build_pair_synergy_table(args.suite_dir, out_dir / "pair_synergy.csv")
    detail_rows = build_planner_detail_table(args.suite_dir, out_dir / "planner_detail.csv")
    build_planner_aggregate_table(detail_rows, out_dir / "planner_main.csv")

    if args.budget_dir:
        build_budget_table(args.budget_dir, out_dir / "budget_curve.csv")
    if args.ablation_dir:
        build_ablation_table(args.ablation_dir, out_dir / "ablation.csv")


if __name__ == "__main__":
    main()
