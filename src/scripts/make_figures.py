from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.plot_figures import plot_budget_curve, plot_main_results, plot_synergy_heatmap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-dir", default="outputs/tables/real_suite")
    parser.add_argument("--out-dir", default="outputs/figures/real_suite")
    args = parser.parse_args()

    table_dir = Path(args.table_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_main_results(table_dir / "planner_main.csv", out_dir / "planner_main.png")
    if (table_dir / "budget_curve.csv").exists():
        plot_budget_curve(table_dir / "budget_curve.csv", out_dir / "budget_curve.png")
    plot_synergy_heatmap(table_dir / "pair_synergy.csv", out_dir / "pair_synergy.png")


if __name__ == "__main__":
    main()
