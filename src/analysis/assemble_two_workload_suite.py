from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from src.analysis.build_jetson_two_workload_report import build_main_table, build_workload_summary_table
from src.analysis.plot_jetson_two_workload_figures import plot_llm_compare, plot_speedup


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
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
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def maybe_copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def merge_summary(single_dir: Path, offline_dir: Path, merged_dir: Path) -> None:
    merged_summary = merged_dir / "summary"
    merged_summary.mkdir(parents=True, exist_ok=True)
    for name in ["baseline.csv", "single_action.csv", "pair_action.csv", "sequence_results.csv"]:
        rows = []
        rows.extend(load_csv(single_dir / "summary" / name))
        rows.extend(load_csv(offline_dir / "summary" / name))
        write_csv(merged_summary / name, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble one model's single/offline outputs into a standard two-workload suite.")
    parser.add_argument("--single-dir", required=True)
    parser.add_argument("--offline-dir", required=True)
    parser.add_argument("--suite-dir", required=True)
    args = parser.parse_args()

    single_dir = Path(args.single_dir)
    offline_dir = Path(args.offline_dir)
    suite_dir = Path(args.suite_dir)

    maybe_copy_tree(single_dir, suite_dir / "single_stream")
    maybe_copy_tree(offline_dir, suite_dir / "offline")
    merge_summary(suite_dir / "single_stream", suite_dir / "offline", suite_dir / "merged")

    paper_tables_dir = suite_dir / "merged" / "paper_tables"
    main_rows = build_main_table(suite_dir / "merged", paper_tables_dir / "table_main_results.csv")
    build_workload_summary_table(main_rows, paper_tables_dir / "table_workload_summary.csv")

    paper_figures_dir = suite_dir / "merged" / "paper_figures"
    plot_speedup(paper_tables_dir / "table_main_results.csv", paper_figures_dir / "fig_speedup_by_workload.png")
    plot_llm_compare(paper_tables_dir / "table_workload_summary.csv", paper_figures_dir / "fig_llm_direct_vs_augmented.png")


if __name__ == "__main__":
    main()
