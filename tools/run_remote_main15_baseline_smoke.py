from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/path/to/transferable_llm_seq_opt")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bench_vision import jetson_single_model_benchmark as bench


REGISTRY = ROOT / "configs/vision_workloads/jetson_workload_registry_risky_v2_30workloads_main15_20260513.json"
OUTPUT_ROOT = ROOT / "outputs/jetson_main15_baseline_smoke_20260513"
NEW_MODEL_KEYS = (
    "convnext_tiny",
    "detr_resnet50",
    "yolos_tiny",
    "yolos_small_300",
    "fcn_resnet50",
    "deeplabv3_resnet50",
    "deeplabv3_plus_mobilenet",
)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    workloads = [
        row
        for row in registry["workloads"]
        if any(key in row["workload_file"] for key in NEW_MODEL_KEYS)
    ]
    results = []
    for row in workloads:
        workload = bench.load_json(ROOT / row["workload_file"])
        output_dir = OUTPUT_ROOT / row["workload_id"]
        tegra_dir = output_dir / "tegrastats"
        summary_dir = output_dir / "summary"
        raw_dir = output_dir / "raw"
        for d in (output_dir, tegra_dir, summary_dir, raw_dir):
            d.mkdir(parents=True, exist_ok=True)

        image_paths = bench.collect_images(
            workload["dataset_dir"],
            limit=max(
                8,
                int(workload.get("quality_eval_num_images", 8)),
                workload.get("measure_runs", 1),
            ),
        )
        if not image_paths:
            result = {
                "workload_id": row["workload_id"],
                "workload_file": row["workload_file"],
                "returncode": 2,
                "error": f"no images found under {workload['dataset_dir']}",
            }
            results.append(result)
            print(f"=== {row['workload_id']} rc=2 ===")
            print(result["error"])
            continue

        try:
            baseline_row = bench.evaluate_sequence(
                run_type="baseline_smoke",
                workload=workload,
                sequence=[],
                legal=True,
                legal_msg="",
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=workload["reference_accuracy"],
                repeat_idx=1,
                notes="baseline smoke",
                action_name=None,
            )
            bench.append_jsonl(raw_dir / "baseline_smoke.jsonl", baseline_row)
            summary = bench.summarize_rows(
                [baseline_row],
                ["run_type", "workload_id", "platform", "model_name"],
            )
            bench.write_csv(summary_dir / "baseline_smoke.csv", summary)
            result = {
                "workload_id": row["workload_id"],
                "workload_file": row["workload_file"],
                "returncode": 0,
                "summary": summary[0],
            }
            results.append(result)
            print(f"=== {row['workload_id']} rc=0 ===")
            print(json.dumps(summary[0], ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            result = {
                "workload_id": row["workload_id"],
                "workload_file": row["workload_file"],
                "returncode": 1,
                "error": f"{exc.__class__.__name__}: {exc}",
            }
            results.append(result)
            print(f"=== {row['workload_id']} rc=1 ===")
            print(result["error"])

    (OUTPUT_ROOT / "baseline_smoke_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("__BASELINE_SMOKE_DONE__")


if __name__ == "__main__":
    main()
