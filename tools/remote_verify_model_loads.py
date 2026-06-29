from __future__ import annotations

import json
from pathlib import Path

import onnxruntime as ort


MODEL_DIR = Path("/path/to/benchmark_assets/models")

MODELS = [
    "resnet50-v1-7.onnx",
    "resnet101-v1-7.onnx",
    "mobilenetv2-12.onnx",
    "deit-tiny-distilled-patch16-224.onnx",
    "mobilevit-small.onnx",
    "convnext_tiny.onnx",
    "yolov3-12.onnx",
    "detr-resnet-50.onnx",
    "yolos-tiny.onnx",
    "yolos-small-300.onnx",
    "fcn-resnet101-11.onnx",
    "lraspp_mobilenet.onnx",
    "fcn_resnet50.onnx",
    "deeplabv3_resnet50.onnx",
    "deeplabv3_plus_mobilenet.onnx",
]


def main() -> None:
    results = []
    for model_name in MODELS:
        model_path = MODEL_DIR / model_name
        row = {
            "model_name": model_name,
            "exists": model_path.exists(),
            "size": model_path.stat().st_size if model_path.exists() else 0,
            "loaded": False,
            "inputs": [],
            "outputs": [],
            "error": "",
        }
        if not model_path.exists():
            results.append(row)
            continue
        try:
            sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            row["loaded"] = True
            row["inputs"] = [
                {"name": item.name, "shape": item.shape, "type": item.type}
                for item in sess.get_inputs()
            ]
            row["outputs"] = [
                {"name": item.name, "shape": item.shape, "type": item.type}
                for item in sess.get_outputs()
            ]
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{exc.__class__.__name__}: {exc}"
        results.append(row)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
