from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.generate_huawei_workloads import remap_workload, load_json, write_json


WORKLOAD_DIR = ROOT / "configs" / "vision_workloads"
JETSON_REGISTRY = WORKLOAD_DIR / "jetson_workload_registry_task50_20260522.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Huawei task50 registry and workload files from Jetson task50 templates.")
    parser.add_argument("--source-registry", default=str(JETSON_REGISTRY))
    parser.add_argument("--assets-root", default="/home/HwHiAiUser/benchmark_assets")
    parser.add_argument("--model-ext", default=".om", choices=[".om", ".onnx"])
    parser.add_argument("--platform-name", default="huawei_ascend_devboard")
    parser.add_argument("--runtime-backend", default="ascend_acl", choices=["ascend_acl", "acl", "om_runtime", "ais_bench", "onnxruntime"])
    parser.add_argument("--registry-date", default="20260604")
    args = parser.parse_args()

    source_registry = load_json(Path(args.source_registry))
    generated_entries = []

    for entry in source_registry["workloads"]:
        src_path = ROOT / entry["workload_file"]
        raw_workload = load_json(src_path)
        mapped = remap_workload(
            raw_workload,
            assets_root=args.assets_root,
            model_ext=args.model_ext,
            platform_name=args.platform_name,
            runtime_backend=args.runtime_backend if args.model_ext == ".om" else "onnxruntime",
        )
        out_name = src_path.name.replace("jetson_", "huawei_", 1)
        write_json(WORKLOAD_DIR / out_name, mapped)

        output_dir = entry["output_dir"].replace("outputs/jetson_", "outputs/huawei_", 1)
        generated_entries.append(
            {
                "workload_file": str(Path("configs/vision_workloads") / out_name),
                "output_dir": output_dir,
                "workload_id": mapped["workload_id"],
                "platform_name": mapped["platform_name"],
                "model_name": mapped["model_name"],
                "scenario": mapped["scenario"],
                "task_type": mapped["task_type"],
            }
        )

    registry = {
        "registry_name": f"huawei_workload_registry_task50_{args.registry_date}.json",
        "description": "50-workload Huawei registry aligned to Jetson task50 with identical method semantics and Huawei runtime/model paths.",
        "runtime_backend": args.runtime_backend if args.model_ext == ".om" else "onnxruntime",
        "hardware_id": "huawei_devboard",
        "platform_name": args.platform_name,
        "workloads": generated_entries,
    }
    write_json(WORKLOAD_DIR / registry["registry_name"], registry)


if __name__ == "__main__":
    main()
