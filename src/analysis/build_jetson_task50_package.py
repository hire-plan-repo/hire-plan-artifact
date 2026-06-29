from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path("/path/to/transferable_llm_seq_opt")
OLD_MERGED_DIR = ROOT / "outputs" / "Jetson最终合并表格包_含HiRE_Plan实测_20260522"
OUT_DIR = ROOT / "outputs" / "Jetson任务扩展50最终表格包_20260522"


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in sorted(OLD_MERGED_DIR.iterdir()):
        if path.is_file():
            copy_if_exists(path, OUT_DIR / path.name)

    (OUT_DIR / "90_任务扩展说明.txt").write_text(
        "\n".join(
            [
                "Jetson 任务扩展 50-workload 表格包说明",
                "",
                "这个目录在原有 Jetson 最终合并表格包基础上，预留给新的 task50 扩展实验结果。",
                "",
                "当前已完成：",
                "1. 任务体系升级：主执行器已支持 task_family / task_type / task_subtype。",
                "2. 50-workload registry 已生成：configs/vision_workloads/jetson_workload_registry_task50_20260522.json。",
                "3. 新增 20 个 task-extended workload 配置已生成，可直接同步到 Jetson 运行。",
                "",
                "新增任务方向包括：",
                "- scene_parsing",
                "- lightweight_segmentation",
                "- vision_transformer_classification",
                "- hybrid_vit_classification",
                "- cnn_classification",
                "- transformer_detection",
                "- anchor_based_detection",
                "",
                "后续当 task50 全量实验跑完后，建议把新的 clean summary、paper tables、HiRE-Plan actual tables 一并放入本目录。",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
