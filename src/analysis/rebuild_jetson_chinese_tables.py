from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.analysis.build_cross_hardware_stats import (
    load_normalized_rows,
    parse_summary_arg,
    write_csv,
)
from src.analysis.build_jetson_two_workload_report import build_main_table, build_workload_summary_table
from src.analysis.build_jetson_small_benchmark import build_model_summary, build_task_summary


def copy_csv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the Chinese Jetson tables from a clean summary.")
    parser.add_argument("--clean-root", required=True, help="Clean result root, e.g. outputs/jetson_main15_full_20260514_clean")
    parser.add_argument("--output-dir", required=True, help="Target Chinese table directory")
    parser.add_argument("--summary-alias", default="jetson", help="Alias used by normalized summary rows")
    args = parser.parse_args()

    clean_root = Path(args.clean_root)
    output_dir = Path(args.output_dir)

    summary_dir = clean_root / "summary"
    analysis_dir = clean_root / "jetson_registry_analysis"

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1-4: rebuild main tables directly from the clean summary to avoid stale paper_tables.
    main_rows = build_main_table(clean_root, output_dir / "01_主结果总表.csv")
    build_workload_summary_table(main_rows, output_dir / "02_按Workload汇总表.csv")
    build_model_summary(main_rows, output_dir / "03_按模型汇总表.csv")
    build_task_summary(main_rows, output_dir / "04_按任务类型汇总表.csv")

    # 5-8: raw summaries
    copy_csv(summary_dir / "baseline.csv", output_dir / "05_Baseline原始汇总表.csv")
    copy_csv(summary_dir / "single_action.csv", output_dir / "06_单动作结果汇总表.csv")
    copy_csv(summary_dir / "pair_action.csv", output_dir / "07_双动作结果汇总表.csv")
    copy_csv(summary_dir / "sequence_results.csv", output_dir / "08_多步序列结果汇总表.csv")

    # 9-14: statistical / reliability tables
    copy_csv(analysis_dir / "overall_stats.csv", output_dir / "09_总体显著性比较表.csv")
    copy_csv(analysis_dir / "overall_reliability.csv", output_dir / "10_总体可靠性汇总表.csv")
    copy_csv(analysis_dir / "stats_by_task_type.csv", output_dir / "11_按任务类型显著性比较表.csv")
    copy_csv(analysis_dir / "reliability_by_task_type.csv", output_dir / "12_按任务类型可靠性汇总表.csv")
    copy_csv(analysis_dir / "stats_by_scenario.csv", output_dir / "13_按场景显著性比较表.csv")
    copy_csv(analysis_dir / "reliability_by_scenario.csv", output_dir / "14_按场景可靠性汇总表.csv")

    # 15: normalized long table
    normalized_rows = load_normalized_rows([parse_summary_arg(f"{args.summary_alias}={summary_dir}")])
    write_csv(output_dir / "15_标准化序列明细表.csv", normalized_rows)


if __name__ == "__main__":
    main()
