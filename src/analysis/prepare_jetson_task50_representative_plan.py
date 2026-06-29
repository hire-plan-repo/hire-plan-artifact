from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.build_jetson_task50_enhanced_tables import (
    load_csv,
    derive_variant_rows,
    select_representative_workloads,
    load_hire_plan_cache,
)

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_registry(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare representative workload plan for Jetson task50 enhanced actual runs.")
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--chinese-dir", required=True)
    parser.add_argument("--hire-root", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    clean_root = Path(args.clean_root)
    chinese_dir = Path(args.chinese_dir)
    hire_root = Path(args.hire_root)
    registry = load_registry(Path(args.registry))

    main_rows = load_csv(chinese_dir / "01_主结果总表.csv")
    baseline_rows = load_csv(clean_root / "summary" / "baseline.csv")
    single_rows = load_csv(clean_root / "summary" / "single_action.csv")
    pair_rows = load_csv(clean_root / "summary" / "pair_action.csv")
    hire_plan_cache = load_hire_plan_cache(hire_root)

    derived_rows, representative_meta, _ = derive_variant_rows(
        main_rows=main_rows,
        baseline_rows=baseline_rows,
        single_rows=single_rows,
        pair_rows=pair_rows,
        hire_plan_cache=hire_plan_cache,
    )
    representative_rows = select_representative_workloads(main_rows, representative_meta)
    selected_ids = {row["workload_id"] for row in representative_rows}

    workload_index = {}
    for item in registry["workloads"]:
        workload_file = item["workload_file"]
        output_dir = item["output_dir"]
        resolved_file = Path(workload_file)
        if not resolved_file.is_absolute():
            resolved_file = ROOT_DIR / workload_file
        workload = json.loads(resolved_file.read_text(encoding="utf-8"))
        workload_index[workload["workload_id"]] = {
            "workload_id": workload["workload_id"],
            "workload_file": workload_file,
            "output_dir": output_dir,
            "scenario": workload.get("scenario", ""),
            "task_type": workload.get("task_type", ""),
            "model_name": workload.get("model_name", ""),
        }

    selected_items = []
    for row in representative_rows:
        workload_id = row["workload_id"]
        item = workload_index.get(workload_id)
        if item:
            merged = dict(item)
            merged.update(row)
            selected_items.append(merged)

    output = {
        "selected_count": len(selected_items),
        "representative_workloads": selected_items,
        "derived_variant_rows_count": len([r for r in derived_rows if r["workload_id"] in selected_ids]),
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
