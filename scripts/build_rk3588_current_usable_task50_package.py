from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analysis.build_rk3588_task50_package import build_partial_package


REQUIRED_SUMMARIES = (
    "baseline.csv",
    "single_action.csv",
    "pair_action.csv",
    "sequence_results.csv",
)
REQUIRED_PLANS = (
    "llm_direct_plan.json",
    "llm_augmented_plan.json",
    "hire_plan_plan.json",
)
EXPECTED_RUN_TYPES = {
    "no_opt",
    "random_seq",
    "best_single",
    "greedy",
    "llm_direct",
    "llm_augmented",
    "hire_plan",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def has_planner_fallback(output_dir: Path) -> bool:
    raw = output_dir / "raw" / "sequence_results.jsonl"
    if not raw.exists():
        return False
    text = raw.read_text(encoding="utf-8", errors="ignore")
    return "planner_error_fallback" in text


def valid_entry(entry: dict[str, Any], fetched_root: Path) -> tuple[bool, list[str]]:
    output_dir = fetched_root / entry["output_dir"]
    reasons: list[str] = []
    if not output_dir.exists():
        return False, ["missing_output_dir"]

    for name in REQUIRED_SUMMARIES:
        path = output_dir / "summary" / name
        if not path.exists() or path.stat().st_size <= 0:
            reasons.append(f"missing_summary:{name}")

    for name in REQUIRED_PLANS:
        path = output_dir / "planning" / name
        if not path.exists() or path.stat().st_size <= 0:
            reasons.append(f"missing_plan:{name}")

    sequence_rows = read_csv(output_dir / "summary" / "sequence_results.csv")
    run_types = {row.get("run_type", "") for row in sequence_rows}
    if run_types != EXPECTED_RUN_TYPES:
        reasons.append(f"bad_sequence_run_types:{','.join(sorted(run_types))}")

    if any(str(row.get("execution_success", row.get("execution_success_rate", "1"))).strip() in {"0", "0.0", "False", "false"} for row in sequence_rows):
        reasons.append("sequence_execution_success_zero")

    if has_planner_fallback(output_dir):
        reasons.append("planner_error_fallback_detected")

    return not reasons, reasons


def copy_valid_outputs(fetched_root: Path, workspace_fetch_root: Path, usable_entries: list[dict[str, Any]]) -> None:
    if workspace_fetch_root.exists():
        shutil.rmtree(workspace_fetch_root)
    for entry in usable_entries:
        src = fetched_root / entry["output_dir"]
        dst = workspace_fetch_root / entry["output_dir"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build current-usable RK3588 task50 package with Jetson-compatible layout.")
    parser.add_argument("--registry", default="configs/vision_workloads/rk3588_workload_registry_task50_20260525.json")
    parser.add_argument("--fetched-root", default="outputs/_rk3588_task50_current_pull_20260610")
    parser.add_argument("--output-dir", default="outputs/RK3588任务扩展50最终表格包_20260610_当前可用版")
    parser.add_argument("--usable-json", default="outputs/rk3588_task50_current_usable_20260610.json")
    parser.add_argument("--usable-csv", default="outputs/rk3588_task50_current_usable_20260610.csv")
    parser.add_argument("--workspace-fetch-root", default="outputs/_rk3588_task50_current_usable_fetch_20260610")
    parser.add_argument("--jetson-template-dir", default="outputs/Jetson任务扩展50最终表格包_20260524")
    args = parser.parse_args()

    root = Path.cwd()
    registry_path = Path(args.registry)
    fetched_root = Path(args.fetched_root)
    output_dir = Path(args.output_dir)
    usable_json = Path(args.usable_json)
    usable_csv = Path(args.usable_csv)
    workspace_fetch_root = Path(args.workspace_fetch_root)

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    usable_entries: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(registry.get("workloads", []), start=1):
        ok, reasons = valid_entry(entry, fetched_root)
        row = {
            "index": idx,
            "workload_id": entry.get("workload_id", ""),
            "workload_file": entry.get("workload_file", ""),
            "output_dir": entry.get("output_dir", ""),
            "usable": int(ok),
            "reason": ";".join(reasons),
        }
        audit_rows.append(row)
        if ok:
            usable_entries.append(
                {
                    "index": idx,
                    "workload_id": entry["workload_id"],
                    "workload_file": entry["workload_file"],
                    "output_dir": entry["output_dir"],
                }
            )

    payload = {
        "saved_at": "2026-06-10",
        "source_registry": str(registry_path),
        "fetched_root": str(fetched_root),
        "description": "RK3588 task50 当前已拉回且通过完整性/链路异常检查的可用 workload。",
        "num_usable_workloads": len(usable_entries),
        "usable_workloads": usable_entries,
        "audit": audit_rows,
    }
    usable_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(usable_csv, audit_rows, ["index", "workload_id", "workload_file", "output_dir", "usable", "reason"])

    copy_valid_outputs(fetched_root, workspace_fetch_root, usable_entries)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    build_partial_package(
        root=root,
        registry_path=registry_path,
        usable_json_path=usable_json,
        fetched_root=workspace_fetch_root,
        output_dir=output_dir,
        template_dir=Path(args.jetson_template_dir),
    )

    note = output_dir / "00_当前说明.txt"
    existing = note.read_text(encoding="utf-8") if note.exists() else ""
    note.write_text(
        existing
        + "\n\n2026-06-10 追加说明：\n"
        + f"本版按严格完整性检查纳入 {len(usable_entries)} 条 workload；"
        + "未纳入项不是实验结论缺失就是链路/产物不完整，已在可用清单 CSV 中标注原因。\n"
        + f"可用清单：{usable_csv}\n",
        encoding="utf-8",
    )
    shutil.copy2(note, output_dir / "中文说明.txt")
    print(json.dumps({"output_dir": str(output_dir), "num_usable": len(usable_entries), "usable_json": str(usable_json), "usable_csv": str(usable_csv)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
