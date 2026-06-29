from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
WORKLOAD_DIR = ROOT_DIR / "configs" / "vision_workloads"


CLASSIFICATION_ACTIONS_SINGLE = [
    "mixed_precision",
    "operator_fusion",
    "memory_reuse",
    "workspace_expansion",
    "single_stream_tuning",
    "small_channel_opt",
    "buffer_optimization",
    "provider_stability_guard",
    "aggressive_fp16_calib",
]

CLASSIFICATION_ACTIONS_OFFLINE = [
    "mixed_precision",
    "operator_fusion",
    "memory_reuse",
    "workspace_expansion",
    "small_channel_opt",
    "buffer_optimization",
    "provider_stability_guard",
    "aggressive_fp16_calib",
]

DETECTION_ACTIONS_SINGLE = [
    "memory_reuse",
    "workspace_expansion",
    "single_stream_tuning",
    "buffer_optimization",
    "provider_stability_guard",
    "det_postprocess_tuning",
]

DETECTION_ACTIONS_OFFLINE = [
    "memory_reuse",
    "workspace_expansion",
    "buffer_optimization",
    "provider_stability_guard",
    "det_postprocess_tuning",
]

SEG_ACTIONS_SINGLE = [
    "memory_reuse",
    "workspace_expansion",
    "single_stream_tuning",
    "buffer_optimization",
    "small_channel_opt",
    "provider_stability_guard",
]

SEG_ACTIONS_OFFLINE = [
    "memory_reuse",
    "workspace_expansion",
    "buffer_optimization",
    "small_channel_opt",
    "provider_stability_guard",
]


MODELS = [
    {
        "family": "resnet50",
        "task_type": "classification",
        "single_template": "jetson_resnet50_cls_bs1_risky.json",
        "offline_template": "jetson_resnet50_cls_offline_bs8_risky.json",
        "model_name": "resnet50-v1-7",
        "model_path": "/path/to/benchmark_assets/models/resnet50-v1-7.onnx",
        "parameter_scale": "25.6M",
        "input_name": "data",
        "output_name": "resnetv17_dense0_fwd",
        "input_shape_single": [1, 3, 224, 224],
        "input_shape_offline": [8, 3, 224, 224],
        "batch_single": 1,
        "batch_offline": 8,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "resnet101",
        "task_type": "classification",
        "single_template": "jetson_resnet101_cls_bs1_risky.json",
        "offline_template": "jetson_resnet101_cls_offline_bs8_risky.json",
        "model_name": "resnet101-v1-7",
        "model_path": "/path/to/benchmark_assets/models/resnet101-v1-7.onnx",
        "parameter_scale": "44.5M",
        "input_name": "data",
        "output_name": "resnetv18_dense0_fwd",
        "input_shape_single": [1, 3, 224, 224],
        "input_shape_offline": [8, 3, 224, 224],
        "batch_single": 1,
        "batch_offline": 8,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "mobilenetv2",
        "task_type": "classification",
        "single_template": "jetson_mobilenetv2_cls_bs1_risky.json",
        "offline_template": "jetson_mobilenetv2_cls_offline_bs8_risky.json",
        "model_name": "mobilenetv2-12",
        "model_path": "/path/to/benchmark_assets/models/mobilenetv2-12.onnx",
        "parameter_scale": "3.5M",
        "input_name": "input",
        "output_name": "output",
        "input_shape_single": [1, 3, 224, 224],
        "input_shape_offline": [8, 3, 224, 224],
        "batch_single": 1,
        "batch_offline": 8,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "deit_tiny",
        "task_type": "classification",
        "single_template": "jetson_deit_tiny_cls_bs1_risky.json",
        "offline_template": "jetson_deit_tiny_cls_offline_bs8_risky.json",
        "model_name": "deit-tiny-distilled-patch16-224",
        "model_path": "/path/to/benchmark_assets/models/deit-tiny-distilled-patch16-224.onnx",
        "parameter_scale": "5.7M",
        "input_name": "pixel_values",
        "output_name": "logits",
        "input_shape_single": [1, 3, 224, 224],
        "input_shape_offline": [8, 3, 224, 224],
        "batch_single": 1,
        "batch_offline": 8,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "mobilevit_small",
        "task_type": "classification",
        "single_template": "jetson_mobilevit_small_cls_bs1_risky.json",
        "offline_template": "jetson_mobilevit_small_cls_offline_bs8_risky.json",
        "model_name": "mobilevit-small",
        "model_path": "/path/to/benchmark_assets/models/mobilevit-small.onnx",
        "parameter_scale": "5.6M",
        "input_name": "pixel_values",
        "output_name": "logits",
        "input_shape_single": [1, 3, 256, 256],
        "input_shape_offline": [8, 3, 256, 256],
        "batch_single": 1,
        "batch_offline": 8,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "convnext_tiny",
        "task_type": "classification",
        "single_template": "jetson_resnet50_cls_bs1_risky.json",
        "offline_template": "jetson_resnet50_cls_offline_bs8_risky.json",
        "model_name": "convnext_tiny",
        "model_path": "/path/to/benchmark_assets/models/convnext_tiny.onnx",
        "parameter_scale": "28.6M",
        "input_name": "image_tensor",
        "output_name": "class_logits",
        "input_shape_single": [1, 3, 224, 224],
        "input_shape_offline": [8, 3, 224, 224],
        "batch_single": 1,
        "batch_offline": 8,
        "runtime_batch_single": 1,
        "runtime_batch_offline": 1,
        "offline_emulated_batch_size": 8,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "yolov3",
        "task_type": "detection",
        "single_template": "jetson_yolov3_det_bs1_risky.json",
        "offline_template": "jetson_yolov3_det_offline_bs1_risky.json",
        "model_name": "yolov3-12",
        "model_path": "/path/to/benchmark_assets/models/yolov3-12.onnx",
        "parameter_scale": "61.9M",
        "input_shape_single": [1, 3, 416, 416],
        "input_shape_offline": [1, 3, 416, 416],
        "batch_single": 1,
        "batch_offline": 1,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "detr_resnet50",
        "task_type": "detection",
        "single_template": "jetson_yolov3_det_bs1_risky.json",
        "offline_template": "jetson_yolov3_det_offline_bs1_risky.json",
        "model_name": "detr-resnet-50",
        "model_path": "/path/to/benchmark_assets/models/detr-resnet-50.onnx",
        "parameter_scale": "41.3M",
        "input_name": "pixel_values",
        "output_name": ["logits", "pred_boxes"],
        "aux_inputs": [],
        "input_shape_single": [1, 3, 800, 1066],
        "input_shape_offline": [1, 3, 800, 1066],
        "batch_single": 1,
        "batch_offline": 1,
        "aux_inputs": [{"name": "pixel_mask", "kind": "ones", "shape": [1, 64, 64], "dtype": "int64"}],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": 91,
        "annotation_format": "coco_json",
        "detection_decoder": "detr",
        "bbox_coordinate_format": "cxcywh_normalized",
        "score_threshold": 0.05,
        "max_detections_per_image": 100,
        "quality_eval_num_images": 200,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "yolos_tiny",
        "task_type": "detection",
        "single_template": "jetson_yolov3_det_bs1_risky.json",
        "offline_template": "jetson_yolov3_det_offline_bs1_risky.json",
        "model_name": "yolos-tiny",
        "model_path": "/path/to/benchmark_assets/models/yolos-tiny.onnx",
        "parameter_scale": "6.5M",
        "input_name": "pixel_values",
        "output_name": ["logits", "pred_boxes"],
        "aux_inputs": [],
        "input_shape_single": [1, 3, 512, 864],
        "input_shape_offline": [1, 3, 512, 864],
        "batch_single": 1,
        "batch_offline": 1,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": 91,
        "annotation_format": "coco_json",
        "detection_decoder": "detr",
        "bbox_coordinate_format": "cxcywh_normalized",
        "score_threshold": 0.05,
        "max_detections_per_image": 100,
        "quality_eval_num_images": 200,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "yolos_small_300",
        "task_type": "detection",
        "single_template": "jetson_yolov3_det_bs1_risky.json",
        "offline_template": "jetson_yolov3_det_offline_bs1_risky.json",
        "model_name": "yolos-small-300",
        "model_path": "/path/to/benchmark_assets/models/yolos-small-300.onnx",
        "parameter_scale": "30.7M",
        "input_name": "pixel_values",
        "output_name": ["logits", "pred_boxes"],
        "aux_inputs": [],
        "input_shape_single": [1, 3, 512, 864],
        "input_shape_offline": [1, 3, 512, 864],
        "batch_single": 1,
        "batch_offline": 1,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_classes": 91,
        "annotation_format": "coco_json",
        "detection_decoder": "detr",
        "bbox_coordinate_format": "cxcywh_normalized",
        "score_threshold": 0.05,
        "max_detections_per_image": 100,
        "quality_eval_num_images": 200,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "fcn_resnet101",
        "task_type": "segmentation",
        "single_template": "jetson_fcn_resnet101_seg_bs1_risky.json",
        "offline_template": "jetson_fcn_resnet101_seg_offline_bs4_risky.json",
        "model_name": "fcn-resnet101-11",
        "model_path": "/path/to/benchmark_assets/models/fcn-resnet101-11.onnx",
        "parameter_scale": "54.3M",
        "input_shape_single": [1, 3, 320, 320],
        "input_shape_offline": [4, 3, 320, 320],
        "batch_single": 1,
        "batch_offline": 4,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "lraspp_mobilenet",
        "task_type": "segmentation",
        "single_template": "jetson_lraspp_mobilenet_seg_bs1_risky.json",
        "offline_template": "jetson_lraspp_mobilenet_seg_offline_bs1_risky.json",
        "model_name": "lraspp_mobilenet",
        "model_path": "/path/to/benchmark_assets/models/lraspp_mobilenet.onnx",
        "parameter_scale": "3.2M",
        "input_shape_single": [1, 3, 520, 520],
        "input_shape_offline": [1, 3, 520, 520],
        "batch_single": 1,
        "batch_offline": 1,
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "fcn_resnet50",
        "task_type": "segmentation",
        "single_template": "jetson_fcn_resnet50_seg_bs1_risky_v2.json",
        "offline_template": "jetson_fcn_resnet50_seg_offline_bs4_risky_v2.json",
        "model_name": "fcn_resnet50",
        "model_path": "/path/to/benchmark_assets/models/fcn_resnet50.onnx",
        "parameter_scale": "35.0M",
        "input_name": "image",
        "output_name": "mask",
        "input_shape_single": [1, 3, 520, 520],
        "input_shape_offline": [4, 3, 520, 520],
        "batch_single": 1,
        "batch_offline": 4,
        "runtime_batch_single": 1,
        "runtime_batch_offline": 1,
        "offline_emulated_batch_size": 4,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "deeplabv3_resnet50",
        "task_type": "segmentation",
        "single_template": "jetson_deeplabv3_resnet50_seg_bs1_risky_v2.json",
        "offline_template": "jetson_deeplabv3_resnet50_seg_offline_bs4_risky_v2.json",
        "model_name": "deeplabv3_resnet50",
        "model_path": "/path/to/benchmark_assets/models/deeplabv3_resnet50.onnx",
        "parameter_scale": "39.6M",
        "input_name": "image",
        "output_name": "mask",
        "input_shape_single": [1, 3, 520, 520],
        "input_shape_offline": [4, 3, 520, 520],
        "batch_single": 1,
        "batch_offline": 4,
        "runtime_batch_single": 1,
        "runtime_batch_offline": 1,
        "offline_emulated_batch_size": 4,
        "input_dtype": "uint8",
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
    {
        "family": "deeplabv3_plus_mobilenet",
        "task_type": "segmentation",
        "single_template": "jetson_deeplabv3_resnet50_seg_bs1_risky_v2.json",
        "offline_template": "jetson_deeplabv3_resnet50_seg_offline_bs4_risky_v2.json",
        "model_name": "deeplabv3_plus_mobilenet",
        "model_path": "/path/to/benchmark_assets/models/deeplabv3_plus_mobilenet.onnx",
        "parameter_scale": "11.0M",
        "input_name": "image",
        "output_name": "mask",
        "input_shape_single": [1, 3, 520, 520],
        "input_shape_offline": [4, 3, 520, 520],
        "batch_single": 1,
        "batch_offline": 4,
        "runtime_batch_single": 1,
        "runtime_batch_offline": 1,
        "offline_emulated_batch_size": 4,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "secondary_single": ["single_p90_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "single_fps_per_w", "temperature_c"],
        "secondary_offline": ["offline_p99_ms", "memory_mb", "cpu_util_pct", "accelerator_util_pct", "power_w", "offline_fps_per_w", "temperature_c"],
    },
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def single_filename(family: str, task_type: str) -> str:
    suffix = {"classification": "cls", "detection": "det", "segmentation": "seg"}[task_type]
    return f"jetson_{family}_{suffix}_bs1_risky_v2.json"


def offline_filename(family: str, task_type: str, batch_size: int) -> str:
    suffix = {"classification": "cls", "detection": "det", "segmentation": "seg"}[task_type]
    return f"jetson_{family}_{suffix}_offline_bs{batch_size}_risky_v2.json"


def scenario_tag(task_type: str) -> str:
    return {"classification": "cls", "detection": "det", "segmentation": "seg"}[task_type]


def build_workload(model: dict, scenario: str) -> tuple[str, dict]:
    template_name = model["single_template"] if scenario == "single_stream" else model["offline_template"]
    template = load_json(WORKLOAD_DIR / template_name)
    row = deepcopy(template)
    batch_size = model["batch_single"] if scenario == "single_stream" else model["batch_offline"]
    input_shape = deepcopy(model["input_shape_single"] if scenario == "single_stream" else model["input_shape_offline"])
    row["model_name"] = model["model_name"]
    row["model_path"] = model["model_path"]
    row["parameter_scale"] = model["parameter_scale"]
    row["batch_size"] = batch_size
    row["input_shape"] = input_shape
    row["runtime_batch_size"] = model.get("runtime_batch_single", batch_size) if scenario == "single_stream" else model.get("runtime_batch_offline", batch_size)
    if scenario == "offline" and "offline_emulated_batch_size" in model:
        row["offline_emulated_batch_size"] = model["offline_emulated_batch_size"]
    row["scenario"] = scenario
    row["primary_metric"] = "single_fps" if scenario == "single_stream" else "offline_fps"
    row["secondary_metrics"] = deepcopy(model["secondary_single"] if scenario == "single_stream" else model["secondary_offline"])
    row["workload_id"] = (
        f"jetson_{model['family']}_{scenario_tag(model['task_type'])}_single_bs{batch_size}"
        if scenario == "single_stream"
        else f"jetson_{model['family']}_{scenario_tag(model['task_type'])}_offline_bs{batch_size}"
    )
    row["_family"] = model["family"]
    if "input_name" in model:
        row["input_name"] = model["input_name"]
    if "output_name" in model:
        row["output_name"] = model["output_name"]
    if "aux_inputs" in model:
        if model["aux_inputs"]:
            row["aux_inputs"] = deepcopy(model["aux_inputs"])
        else:
            row.pop("aux_inputs", None)
    if "mean" in model:
        row["mean"] = deepcopy(model["mean"])
    if "std" in model:
        row["std"] = deepcopy(model["std"])
    if "input_dtype" in model:
        row["input_dtype"] = model["input_dtype"]
    if "preprocess_mode" in model:
        row["preprocess_mode"] = model["preprocess_mode"]
    if "letterbox_pad_value" in model:
        row["letterbox_pad_value"] = model["letterbox_pad_value"]
    if "quality_eval_num_images" in model:
        row["quality_eval_num_images"] = model["quality_eval_num_images"]
    if "num_classes" in model:
        row["num_classes"] = model["num_classes"]
    if "annotation_format" in model:
        row["annotation_format"] = model["annotation_format"]
    if "detection_decoder" in model:
        row["detection_decoder"] = model["detection_decoder"]
    if "bbox_coordinate_format" in model:
        row["bbox_coordinate_format"] = model["bbox_coordinate_format"]
    if "score_threshold" in model:
        row["score_threshold"] = model["score_threshold"]
    if "max_detections_per_image" in model:
        row["max_detections_per_image"] = model["max_detections_per_image"]
    if model["task_type"] == "classification":
        row["allowed_actions"] = deepcopy(CLASSIFICATION_ACTIONS_SINGLE if scenario == "single_stream" else CLASSIFICATION_ACTIONS_OFFLINE)
    elif model["task_type"] == "detection":
        row["allowed_actions"] = deepcopy(DETECTION_ACTIONS_SINGLE if scenario == "single_stream" else DETECTION_ACTIONS_OFFLINE)
    else:
        row["allowed_actions"] = deepcopy(SEG_ACTIONS_SINGLE if scenario == "single_stream" else SEG_ACTIONS_OFFLINE)
    filename = single_filename(model["family"], model["task_type"]) if scenario == "single_stream" else offline_filename(model["family"], model["task_type"], batch_size)
    return filename, row


def build_registry(workloads: list[tuple[str, dict]], registry_filename: str) -> dict:
    items = []
    for filename, row in workloads:
        model_family = row.pop("_family")
        suite_dir = f"outputs/jetson_v2_{model_family}_two_workloads"
        subdir = "single_stream" if row["scenario"] == "single_stream" else "offline"
        items.append(
            {
                "workload_file": f"configs/vision_workloads/{filename}",
                "output_dir": f"{suite_dir}/{subdir}",
                "workload_id": row["workload_id"],
                "platform_name": row["platform_name"],
                "model_name": row["model_name"],
                "scenario": row["scenario"],
                "task_type": row["task_type"],
            }
        )
    return {
        "registry_name": registry_filename,
        "num_models": len(MODELS),
        "num_workloads": len(items),
        "workloads": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the expanded Jetson 15-model / 30-workload risky suite.")
    parser.add_argument("--registry-name", default="jetson_workload_registry_risky_v2_30workloads_20260513.json")
    args = parser.parse_args()

    workloads: list[tuple[str, dict]] = []
    for model in MODELS:
        for scenario in ["single_stream", "offline"]:
            workloads.append(build_workload(model, scenario))

    for filename, row in workloads:
        row_to_write = deepcopy(row)
        row_to_write.pop("_family", None)
        write_json(WORKLOAD_DIR / filename, row_to_write)

    registry_filename = Path(args.registry_name).name
    registry = build_registry(workloads, registry_filename)
    write_json(WORKLOAD_DIR / registry_filename, registry)
    print(json.dumps({"registry": str(WORKLOAD_DIR / registry_filename), "num_workloads": len(workloads)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
