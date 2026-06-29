from __future__ import annotations

import json
from pathlib import Path


MODELS = [
    "convnext_tiny.onnx",
    "convnext_tiny.data",
    "deit-tiny-distilled-patch16-224.onnx",
    "deeplabv3_plus_mobilenet.onnx",
    "deeplabv3_resnet50.onnx",
    "detr-resnet-50.onnx",
    "fcn_resnet50.onnx",
    "fcn_resnet50.data",
    "fcn-resnet101-11.onnx",
    "lraspp_mobilenet.onnx",
    "mobilenetv2-12.onnx",
    "mobilevit-small.onnx",
    "resnet101-v1-7.onnx",
    "resnet50-v1-7.onnx",
    "model.data",
    "yolos-small-300.onnx",
    "yolos-tiny.onnx",
    "yolov3-12.onnx",
]

DATASETS = [
    "imagenette10-mini",
    "coco2017-mini",
    "voc2012-mini",
]


def main() -> None:
    model_root = Path("/path/to/benchmark_assets/models")
    dataset_root = Path("/path/to/benchmark_assets/datasets")
    result = {
        "models": [],
        "datasets": [],
    }
    for name in MODELS:
        path = model_root / name
        status = {
            "name": name,
            "exists": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
        }
        result["models"].append(status)
    for name in DATASETS:
        path = dataset_root / name
        result["datasets"].append(
            {
                "name": name,
                "exists": path.exists(),
                "type": "dir" if path.is_dir() else "missing",
            }
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
