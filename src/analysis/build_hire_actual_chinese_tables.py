from __future__ import annotations

import csv
import shutil
from pathlib import Path


ROOT = Path("/path/to/transferable_llm_seq_opt")
SRC = ROOT / "outputs" / "jetson_hire_plan_actual_full30_20260522_rawpull"
OUT = ROOT / "outputs" / "Jetson_HiRE_Plan实测版最终表格包_20260522"


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def copy(src_name: str, dst_name: str) -> None:
    shutil.copy2(SRC / src_name, OUT / dst_name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    copy("summary_with_hire_plan_actual_full30.csv", "01_HiRE-Plan实测总体汇总表.csv")
    copy("hire_plan_actual_full30_vs_baselines.csv", "02_HiRE-Plan实测对基线比较表.csv")
    copy("hire_plan_actual_full30_by_task.csv", "03_HiRE-Plan实测按任务类型汇总表.csv")
    copy("hire_plan_actual_full30_by_scenario.csv", "04_HiRE-Plan实测按场景汇总表.csv")
    shutil.copy2(SRC / "summary" / "hire_plan_actual_full30_summary.csv", OUT / "05_HiRE-Plan实测30个Workload明细表.csv")

    # 提取更适合论文直接看的轻量长表
    long_rows = []
    for manifest_path in sorted(SRC.glob("*/manifest.json")):
        workload_id = manifest_path.parent.name
        summary_path = manifest_path.parent / "summary" / "hire_plan_sequence_results.csv"
        plan_path = manifest_path.parent / "planning" / "hire_plan_plan.json"
        if not summary_path.exists() or not plan_path.exists():
            continue
        summary = read_csv_rows(summary_path)[0]
        import json
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        long_rows.append(
            {
                "workload_id": workload_id,
                "sequence": summary.get("sequence", ""),
                "policy_name": summary.get("policy_name", ""),
                "candidate_source": summary.get("candidate_source", ""),
                "planner_tokens": summary.get("planner_tokens", ""),
                "planner_latency_ms": summary.get("planner_latency_ms", ""),
                "single_fps": summary.get("single_fps", ""),
                "single_p90_ms": summary.get("single_p90_ms", ""),
                "offline_fps": summary.get("offline_fps", ""),
                "offline_p99_ms": summary.get("offline_p99_ms", ""),
                "accuracy_value": summary.get("accuracy_value", ""),
                "accuracy_drop_pct": summary.get("accuracy_drop_pct", ""),
                "legal_rate": summary.get("legal_rate", ""),
                "execution_success_rate": summary.get("execution_success_rate", ""),
                "quality_pass_rate": summary.get("quality_pass_rate", ""),
                "reason": plan.get("reason", ""),
            }
        )
    write_csv(OUT / "06_HiRE-Plan实测规划与结果明细表.csv", long_rows)

    readme = OUT / "表格说明.txt"
    readme.write_text(
        "\n".join(
            [
                "Jetson HiRE-Plan 实测版最终表格包说明",
                "",
                "01_HiRE-Plan实测总体汇总表.csv",
                "说明：30个workload真实板测后的总体结果，直接看HiRE-Plan actual与原各基线的平均speedup、合法率、执行成功率和质量通过率。",
                "",
                "02_HiRE-Plan实测对基线比较表.csv",
                "说明：看HiRE-Plan actual相对llm_direct、llm_augmented、greedy、best_single、random_seq的胜负次数和平均差值。",
                "",
                "03_HiRE-Plan实测按任务类型汇总表.csv",
                "说明：分类、检测、分割三类任务上的真实板测表现。",
                "",
                "04_HiRE-Plan实测按场景汇总表.csv",
                "说明：single_stream与offline两种场景上的真实板测表现。",
                "",
                "05_HiRE-Plan实测30个Workload明细表.csv",
                "说明：30个workload逐项真实板测结果，每个workload一行。",
                "",
                "06_HiRE-Plan实测规划与结果明细表.csv",
                "说明：包含sequence、policy_name、candidate_source、planner latency、性能结果和planner原因，适合写方法分析和case study。",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
