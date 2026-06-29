from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path("/path/to/transferable_llm_seq_opt/outputs")
OLD_DIR = ROOT / "Jetson最终可用中文表格_20260521_修正版"
HIRE_DIR = ROOT / "Jetson_HiRE_Plan实测版最终表格包_20260522"
OUT_DIR = ROOT / "Jetson最终合并表格包_含HiRE_Plan实测_20260522"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 保留旧主表
    shutil.copy2(
        OLD_DIR / "Jetson全部表格汇总_20260521_修正版.xlsx",
        OUT_DIR / "01_Jetson原始总表_20260521_修正版.xlsx",
    )
    shutil.copy2(
        OLD_DIR / "说明.txt",
        OUT_DIR / "02_原始总表说明.txt",
    )

    # 放入 HiRE-Plan 实测版表
    for src_name, dst_name in [
        ("01_HiRE-Plan实测总体汇总表.csv", "11_HiRE-Plan实测总体汇总表.csv"),
        ("02_HiRE-Plan实测对基线比较表.csv", "12_HiRE-Plan实测对基线比较表.csv"),
        ("03_HiRE-Plan实测按任务类型汇总表.csv", "13_HiRE-Plan实测按任务类型汇总表.csv"),
        ("04_HiRE-Plan实测按场景汇总表.csv", "14_HiRE-Plan实测按场景汇总表.csv"),
        ("05_HiRE-Plan实测30个Workload明细表.csv", "15_HiRE-Plan实测30个Workload明细表.csv"),
        ("06_HiRE-Plan实测规划与结果明细表.csv", "16_HiRE-Plan实测规划与结果明细表.csv"),
        ("表格说明.txt", "17_HiRE-Plan实测表格说明.txt"),
    ]:
        shutil.copy2(HIRE_DIR / src_name, OUT_DIR / dst_name)

    (OUT_DIR / "00_总说明.txt").write_text(
        "\n".join(
            [
                "Jetson 最终合并表格包说明",
                "",
                "这个目录把你原来的 Jetson 总表和新增的 HiRE-Plan 真实板测结果放在一起。",
                "",
                "01_Jetson原始总表_20260521_修正版.xlsx",
                "说明：这是你之前整理好的 Jetson 原始总表，包含 No-Opt、Random-Seq、Best-Single、Greedy、LLM-Direct、LLM-Augmented 等原始实验结果。",
                "",
                "11-16 开头的 CSV",
                "说明：这是新增的 HiRE-Plan 真实板测结果，30 个 workload 全部在 Jetson 板子上重新实际测量得到。",
                "",
                "最建议优先看的文件：",
                "01_Jetson原始总表_20260521_修正版.xlsx",
                "11_HiRE-Plan实测总体汇总表.csv",
                "12_HiRE-Plan实测对基线比较表.csv",
                "13_HiRE-Plan实测按任务类型汇总表.csv",
                "14_HiRE-Plan实测按场景汇总表.csv",
                "",
                "如何理解：",
                "原始总表负责呈现 benchmark 第一阶段的结果与 findings。",
                "HiRE-Plan 实测表负责呈现基于 findings 逆向设计的方法改进结果。",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
