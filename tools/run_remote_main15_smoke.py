from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path("/path/to/transferable_llm_seq_opt")
REGISTRY = ROOT / "configs/vision_workloads/jetson_workload_registry_risky_v2_30workloads_main15_20260513.json"
OUTPUT_ROOT = ROOT / "outputs/jetson_main15_smoke_20260513"
ACTION_CATALOG = ROOT / "configs/vision_actions/jetson_action_catalog_risky.json"
HARDWARE_PROFILE = ROOT / "configs/hardware/hardware_profiles.jsonl"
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
    obj = json.loads(REGISTRY.read_text(encoding="utf-8"))
    workloads = [
        row
        for row in obj["workloads"]
        if any(key in row["workload_file"] for key in NEW_MODEL_KEYS)
    ]
    results = []
    for row in workloads:
        workload_path = ROOT / row["workload_file"]
        output_dir = OUTPUT_ROOT / row["workload_id"]
        cmd = [
            sys.executable,
            "-m",
            "src.bench_vision.jetson_single_model_benchmark",
            "--workload",
            str(workload_path),
            "--action-catalog",
            str(ACTION_CATALOG),
            "--hardware-profile",
            str(HARDWARE_PROFILE),
            "--output-dir",
            str(output_dir),
            "--budget",
            "0",
            "--pair-repeat",
            "1",
            "--direct-planner-mode",
            "mock_direct",
            "--augmented-planner-mode",
            "mock_augmented",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tail = proc.stdout[-3000:]
        results.append(
            {
                "workload_id": row["workload_id"],
                "workload_file": row["workload_file"],
                "returncode": proc.returncode,
                "tail": tail,
            }
        )
        print(f"=== {row['workload_id']} rc={proc.returncode} ===")
        print(tail[-1200:])
    (OUTPUT_ROOT / "smoke_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("__SMOKE_DONE__")


if __name__ == "__main__":
    main()
