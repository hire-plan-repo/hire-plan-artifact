from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble final RK3588 task50 Chinese package directory.")
    parser.add_argument("--source-dir", default="", help="Existing Chinese table dir to copy from. If omitted, use latest RK3588 package dir.")
    parser.add_argument("--output-dir", default="", help="Target final package dir. Defaults to outputs/RK3588任务扩展50最终表格包_latest")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    outputs = root / "outputs"
    if args.source_dir:
        source_dir = Path(args.source_dir)
    else:
        candidates = [p for p in outputs.glob("RK3588任务扩展50最终表格包_*") if p.is_dir()]
        source_dir = sorted(candidates, key=lambda p: p.stat().st_mtime)[-1] if candidates else None
    if source_dir is None or not source_dir.exists():
        raise RuntimeError("could not resolve source RK3588 task50 package directory")

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = outputs / "RK3588任务扩展50最终表格包_latest"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(source_dir.iterdir()):
        if path.is_file():
            copy_if_exists(path, out_dir / path.name)

    (out_dir / "中文说明.txt").write_text(
        "\n".join(
            [
                "RK3588 任务扩展 50-workload 最终表格包说明",
                "",
                "本目录汇总 RK3588 与 Jetson 同口径的 task50 完整实验链结果。",
                "包含：主结果、按 workload/模型/任务类型汇总、显著性与可靠性表、oracle/repeat 表、16~23 增强表，以及 24/25/26 代表 workload 与派生变体表。",
                "",
                f"源目录：{source_dir}",
            ]
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
