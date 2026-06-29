from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from src.analysis.build_cross_hardware_stats import (
    comparison_rows,
    load_normalized_rows,
    parse_summary_arg,
    reliability_rows,
    write_csv as write_stats_csv,
)
from src.analysis.build_jetson_small_benchmark import build_model_summary, build_task_summary
from src.analysis.build_jetson_task50_enhanced_tables import (
    build_ablation_summary,
    build_actual_variant_summary,
    build_case_studies,
    build_failure_modes,
    build_gain_source,
    build_planning_cost,
    build_reliability_plus,
    build_sequence_index,
    build_stats_plus,
    build_stronger_baselines_summary,
    derive_variant_rows,
    load_csv,
    load_hire_plan_cache,
    select_representative_workloads,
    write_csv,
)
from src.analysis.build_jetson_two_workload_report import build_main_table, build_workload_summary_table


def copy_csv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        dst.write_text("", encoding="utf-8")
        return
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def build_base_tables(clean_root: Path, output_dir: Path, summary_alias: str = "rk3588") -> list[dict]:
    summary_dir = clean_root / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    main_rows = build_main_table(clean_root, output_dir / "01_主结果总表.csv")
    build_workload_summary_table(main_rows, output_dir / "02_按Workload汇总表.csv")
    build_model_summary(main_rows, output_dir / "03_按模型汇总表.csv")
    build_task_summary(main_rows, output_dir / "04_按任务类型汇总表.csv")

    copy_csv(summary_dir / "baseline.csv", output_dir / "05_Baseline原始汇总表.csv")
    copy_csv(summary_dir / "single_action.csv", output_dir / "06_单动作结果汇总表.csv")
    copy_csv(summary_dir / "pair_action.csv", output_dir / "07_双动作结果汇总表.csv")
    copy_csv(summary_dir / "sequence_results.csv", output_dir / "08_多步序列结果汇总表.csv")

    normalized_rows = load_normalized_rows([parse_summary_arg(f"{summary_alias}={summary_dir}")])
    write_stats_csv(output_dir / "15_标准化序列明细表.csv", normalized_rows)

    comparisons = [
        ("hire_plan", "llm_direct"),
        ("hire_plan", "llm_augmented"),
        ("hire_plan", "greedy"),
        ("hire_plan", "best_single"),
        ("llm_augmented", "llm_direct"),
        ("llm_direct", "greedy"),
        ("greedy", "best_single"),
    ]
    write_stats_csv(output_dir / "09_总体显著性比较表.csv", comparison_rows(normalized_rows, comparisons, group_key=None))
    write_stats_csv(output_dir / "10_总体可靠性汇总表.csv", reliability_rows(normalized_rows, group_key=None))
    write_stats_csv(output_dir / "11_按任务类型显著性比较表.csv", comparison_rows(normalized_rows, comparisons, group_key="task_type"))
    write_stats_csv(output_dir / "12_按任务类型可靠性汇总表.csv", reliability_rows(normalized_rows, group_key="task_type"))
    write_stats_csv(output_dir / "13_按场景显著性比较表.csv", comparison_rows(normalized_rows, comparisons, group_key="scenario"))
    write_stats_csv(output_dir / "14_按场景可靠性汇总表.csv", reliability_rows(normalized_rows, group_key="scenario"))
    return main_rows


def build_tables(clean_root: Path, hire_root: Path, enhanced_root: Path | None, output_dir: Path) -> None:
    main_rows = build_base_tables(clean_root, output_dir)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RK3588 task50 enhanced Chinese tables from clean outputs.")
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--hire-root", required=True)
    parser.add_argument("--enhanced-root", default="")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    enhanced_root = Path(args.enhanced_root) if args.enhanced_root else None
    build_tables(
        clean_root=Path(args.clean_root),
        hire_root=Path(args.hire_root),
        enhanced_root=enhanced_root,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
