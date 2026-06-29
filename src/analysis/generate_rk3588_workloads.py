from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
JETSON_REGISTRY = ROOT_DIR / "configs/vision_workloads/jetson_workload_registry_risky_v2_30workloads_main15_20260513.json"
DEFAULT_OUT_DIR = ROOT_DIR / "configs/vision_workloads"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def replace_path_prefix(value: str, src_prefix: str, dst_prefix: str) -> str:
    if value.startswith(src_prefix):
        return dst_prefix + value[len(src_prefix):]
    return value


def remap_workload(raw: dict, assets_root: str, model_ext: str, platform_name: str) -> dict:
    item = deepcopy(raw)
    item["workload_id"] = item["workload_id"].replace("jetson_", "rk3588_", 1)
    item["platform_name"] = platform_name
    item["hardware_id"] = "rockchip_devboard"
    item["runtime_backend"] = "rknn" if model_ext == ".rknn" else "onnxruntime"
    item["model_path"] = replace_path_prefix(item["model_path"], "/path/to/benchmark_assets", assets_root)
    if model_ext != ".onnx":
        item["model_path"] = str(Path(item["model_path"]).with_suffix(model_ext))
    for key in [
        "dataset_dir",
        "calibration_image_dir",
        "labels_path",
        "mask_dir",
        "annotation_path",
        "label_dir",
    ]:
        if key in item and isinstance(item[key], str):
            item[key] = replace_path_prefix(item[key], "/path/to/benchmark_assets", assets_root)
    if item.get("scenario") == "offline":
        item["offline_emulated_batch_size"] = int(item.get("batch_size", 1))
        item["runtime_batch_size"] = 1
    else:
        item["runtime_batch_size"] = 1
    item["notes"] = f"RK3588 migrated workload aligned with Jetson definition. Original note: {item.get('notes', '')}".strip()
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RK3588 workload configs from the Jetson 30-workload registry.")
    parser.add_argument("--source-registry", default=str(JETSON_REGISTRY))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--assets-root", default="/path/to/benchmark_assets")
    parser.add_argument("--model-ext", default=".rknn", choices=[".rknn", ".onnx"])
    parser.add_argument("--platform-name", default="rk3588_firefly")
    args = parser.parse_args()

    source_registry = load_json(Path(args.source_registry))
    out_dir = Path(args.out_dir)

    generated_entries = []
    for entry in source_registry["workloads"]:
        src_path = ROOT_DIR / entry["workload_file"]
        raw_workload = load_json(src_path)
        mapped = remap_workload(
            raw_workload,
            assets_root=args.assets_root,
            model_ext=args.model_ext,
            platform_name=args.platform_name,
        )
        out_name = src_path.name.replace("jetson_", "rk3588_", 1)
        out_path = out_dir / out_name
        write_json(out_path, mapped)

        suite_dir = Path(entry["output_dir"])
        suite_dir_str = str(suite_dir).replace("jetson_v2_", "rk3588_v2_", 1)
        generated_entries.append(
            {
                "workload_file": str(Path("configs/vision_workloads") / out_name),
                "output_dir": suite_dir_str,
                "workload_id": mapped["workload_id"],
                "platform_name": mapped["platform_name"],
                "model_name": mapped["model_name"],
                "scenario": mapped["scenario"],
                "task_type": mapped["task_type"],
            }
        )

    registry = {
        "registry_name": "rk3588_workload_registry_risky_v2_30workloads_main15_20260514.json",
        "source_registry_name": source_registry.get("registry_name", ""),
        "num_models": source_registry.get("num_models", 0),
        "num_workloads": len(generated_entries),
        "runtime_backend": "rknn" if args.model_ext == ".rknn" else "onnxruntime",
        "workloads": generated_entries,
    }
    write_json(out_dir / registry["registry_name"], registry)


if __name__ == "__main__":
    main()
