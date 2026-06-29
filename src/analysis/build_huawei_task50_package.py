from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from src.analysis.build_huawei_task50_enhanced_tables import build_tables


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or [])
        if fieldnames:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames or []})


def read_csv_header(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.reader(f), [])


def ensure_csv_header(path: Path, header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8").strip():
        return
    write_csv(path, [], fieldnames=header)


def merge_csv_files(paths: list[Path], output_path: Path) -> None:
    fieldnames: list[str] = []
    seen = set()
    rows: list[dict] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                for key in reader.fieldnames:
                    if key not in seen:
                        seen.add(key)
                        fieldnames.append(key)
            rows.extend(reader)
    write_csv(output_path, rows, fieldnames=fieldnames)


def resolve_workload_meta(entry: dict, root: Path) -> dict:
    workload_file = root / entry["workload_file"]
    workload = json.loads(workload_file.read_text(encoding="utf-8")) if workload_file.exists() else {}
    task_type = workload.get("task_type") or entry.get("task_type", "")
    task_family = workload.get("task_family") or entry.get("task_family", "") or task_type
    return {
        "workload_id": entry.get("workload_id", workload.get("workload_id", "")),
        "scenario": entry.get("scenario", workload.get("scenario", "")),
        "task_family": task_family,
        "task_type": task_type,
        "task_subtype": workload.get("task_subtype", entry.get("task_subtype", "")),
        "model_name": entry.get("model_name", workload.get("model_name", "")),
        "workload_file": entry.get("workload_file", ""),
        "output_dir": entry.get("output_dir", ""),
    }


def build_partial_workspace(root: Path, fetched_root: Path, usable_entries: list[dict], workspace_root: Path) -> None:
    if workspace_root.exists():
        shutil.rmtree(workspace_root)
    (workspace_root / "summary").mkdir(parents=True, exist_ok=True)

    for summary_name in ("baseline.csv", "single_action.csv", "pair_action.csv", "sequence_results.csv"):
        paths = [fetched_root / entry["output_dir"] / "summary" / summary_name for entry in usable_entries]
        merge_csv_files(paths, workspace_root / "summary" / summary_name)

    for entry in usable_entries:
        planning_src = fetched_root / entry["output_dir"] / "planning"
        if not planning_src.exists():
            continue
        planning_dst = workspace_root / entry["workload_id"] / "planning"
        if planning_dst.exists():
            shutil.rmtree(planning_dst)
        planning_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(planning_src, planning_dst)


def rewrite_workload_table(output_dir: Path, registry_entries: list[dict], root: Path) -> None:
    path = output_dir / "02_按Workload汇总表.csv"
    header = read_csv_header(path)
    existing = {row["workload_id"]: row for row in load_csv(path)}
    rows = []
    for entry in registry_entries:
        meta = resolve_workload_meta(entry, root)
        row = {key: "" for key in header}
        row.update(
            {
                "workload_id": meta["workload_id"],
                "scenario": meta["scenario"],
                "task_family": meta["task_family"],
                "task_type": meta["task_type"],
                "task_subtype": meta["task_subtype"],
            }
        )
        if meta["workload_id"] in existing:
            row.update(existing[meta["workload_id"]])
        rows.append(row)
    write_csv(path, rows, fieldnames=header)


def rewrite_representative_tables(output_dir: Path, registry_entries: list[dict], root: Path) -> None:
    for name in ("24_代表Workload选择表.csv", "25_代表Workload元数据表.csv"):
        path = output_dir / name
        header = read_csv_header(path)
        existing = {row["workload_id"]: row for row in load_csv(path)}
        rows = []
        for entry in registry_entries:
            meta = resolve_workload_meta(entry, root)
            row = {key: "" for key in header}
            row.update(
                {
                    "workload_id": meta["workload_id"],
                    "scenario": meta["scenario"],
                    "task_type": meta["task_type"],
                }
            )
            if meta["workload_id"] in existing:
                row.update(existing[meta["workload_id"]])
            rows.append(row)
        write_csv(path, rows, fieldnames=header)


def ensure_template_headers(output_dir: Path, template_dir: Path) -> None:
    for template_path in sorted(template_dir.iterdir()):
        if template_path.suffix == ".csv":
            ensure_csv_header(output_dir / template_path.name, read_csv_header(template_path))


def write_partial_notes(
    output_dir: Path,
    registry_entries: list[dict],
    usable_entries: list[dict],
    registry_path: Path,
    fetched_root: Path,
) -> None:
    usable_ids = {entry["workload_id"] for entry in usable_entries}
    pending_ids = [entry["workload_id"] for entry in registry_entries if entry["workload_id"] not in usable_ids]
    payload = {
        "package_type": "huawei_task50_partial_current",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "registry": str(registry_path),
        "fetched_root": str(fetched_root),
        "num_usable_workloads": len(usable_entries),
        "num_pending_workloads": len(pending_ids),
        "usable_workloads": sorted(usable_ids),
        "pending_workloads": pending_ids,
        "note": f"当前可用子集版：仅 {len(usable_entries)} 条已确认链路干净且严格检查通过，其余 workload 在表格中保留空白，待全量继续补齐。",
    }
    (output_dir / "24_代表Workload自动执行计划.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    note_lines = [
        "Huawei 任务扩展 50-workload 临时表格包说明",
        "",
        "这是当前可用子集版。",
        f"已填入完整结果的 workload 数：{len(usable_entries)}",
        f"留空待补的 workload 数：{len(pending_ids)}",
        "",
        f"来源 registry：{registry_path}",
        f"来源临时抓取目录：{fetched_root}",
        "",
        "说明：",
        f"1. 01/03/04/05/06/07/08/09~23 基于当前 {len(usable_entries)} 条链路干净结果构建。",
        "2. 02/24/25 中已把全部 50 条 workload 列出，未完成项保留空白。",
        "3. 26 为当前已能派生出的明细；剩余 workload 待后续全量实验补齐。",
    ]
    (output_dir / "00_当前说明.txt").write_text("\n".join(note_lines), encoding="utf-8")
    (output_dir / "中文说明.txt").write_text("\n".join(note_lines), encoding="utf-8")


def build_partial_package(
    root: Path,
    registry_path: Path,
    usable_json_path: Path,
    fetched_root: Path,
    output_dir: Path,
    template_dir: Path,
) -> None:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_entries = registry.get("workloads", [])
    usable_payload = json.loads(usable_json_path.read_text(encoding="utf-8"))
    usable_entries = usable_payload.get("usable_workloads", [])

    workspace_root = root / "outputs" / "_huawei_task50_current_workspace"
    build_partial_workspace(root, fetched_root, usable_entries, workspace_root)
    build_tables(clean_root=workspace_root, hire_root=workspace_root, enhanced_root=None, output_dir=output_dir)
    rewrite_workload_table(output_dir, registry_entries, root)
    rewrite_representative_tables(output_dir, registry_entries, root)
    ensure_template_headers(output_dir, template_dir)
    write_partial_notes(output_dir, registry_entries, usable_entries, registry_path, fetched_root)


def copy_existing_package(outputs: Path, source_dir: Path | None, out_dir: Path) -> None:
    if source_dir is None:
        candidates = [p for p in outputs.glob("Huawei任务扩展50最终表格包_*") if p.is_dir()]
        source_dir = sorted(candidates, key=lambda p: p.stat().st_mtime)[-1] if candidates else None
    if source_dir is None or not source_dir.exists():
        raise RuntimeError("could not resolve source Huawei task50 package directory")

    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(source_dir.iterdir()):
        if path.is_file():
            copy_if_exists(path, out_dir / path.name)

    (out_dir / "中文说明.txt").write_text(
        "\n".join(
            [
                "Huawei 任务扩展 50-workload 最终表格包说明",
                "",
                "本目录汇总 Huawei 与 Jetson 同口径的 task50 完整实验链结果。",
                "包含：主结果、按 workload/模型/任务类型汇总、显著性与可靠性表、oracle/repeat 表、16~23 增强表，以及 24/25/26 代表 workload 与派生变体表。",
                "",
                f"源目录：{source_dir}",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble Huawei task50 Chinese package directory.")
    parser.add_argument("--source-dir", default="", help="Existing Chinese table dir to copy from.")
    parser.add_argument("--output-dir", default="", help="Target package dir.")
    parser.add_argument("--registry", default="", help="Task50 registry path for partial package generation.")
    parser.add_argument("--usable-json", default="", help="Usable workload JSON for partial package generation.")
    parser.add_argument("--fetched-root", default="", help="Fetched partial outputs root for partial package generation.")
    parser.add_argument(
        "--jetson-template-dir",
        default="outputs/Jetson任务扩展50最终表格包_20260524",
        help="Jetson template directory used to keep identical file/header layout.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    outputs = root / "outputs"
    output_dir = Path(args.output_dir) if args.output_dir else outputs / "Huawei任务扩展50最终表格包_latest"

    if args.registry and args.usable_json and args.fetched_root:
        build_partial_package(
            root=root,
            registry_path=Path(args.registry),
            usable_json_path=Path(args.usable_json),
            fetched_root=Path(args.fetched_root),
            output_dir=output_dir,
            template_dir=Path(args.jetson_template_dir),
        )
        return

    source_dir = Path(args.source_dir) if args.source_dir else None
    copy_existing_package(outputs=outputs, source_dir=source_dir, out_dir=output_dir)


if __name__ == "__main__":
    main()
