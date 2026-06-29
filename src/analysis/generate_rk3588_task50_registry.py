from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKLOAD_DIR = ROOT / "configs" / "vision_workloads"

BASE_REGISTRY = WORKLOAD_DIR / "rk3588_workload_registry_risky_v2_30workloads_main15_20260514.json"
OUT_REGISTRY = WORKLOAD_DIR / "rk3588_workload_registry_task50_20260525.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_workload(name: str, data: dict) -> None:
    write_json(WORKLOAD_DIR / name, data)


def remap_jetson_workload_to_rk3588(raw: dict) -> dict:
    row = deepcopy(raw)
    row["workload_id"] = row["workload_id"].replace("jetson_", "rk3588_", 1)
    row["platform_name"] = "rk3588_firefly"
    row["hardware_id"] = "rockchip_devboard"
    row["runtime_backend"] = "rknn"
    for key in [
        "model_path",
        "dataset_dir",
        "calibration_image_dir",
        "labels_path",
        "mask_dir",
        "annotation_path",
        "label_dir",
    ]:
        if key in row and isinstance(row[key], str):
            row[key] = row[key].replace("/path/to/benchmark_assets", "/path/to/benchmark_assets")
    if "model_path" in row:
        row["model_path"] = str(Path(str(row["model_path"])).with_suffix(".rknn"))
    if row.get("scenario") == "offline":
        row["offline_emulated_batch_size"] = int(row.get("batch_size", 1))
        row["runtime_batch_size"] = 1
    else:
        row["runtime_batch_size"] = 1
    return row


def with_task_fields(
    base: dict,
    *,
    workload_id: str,
    task_family: str,
    task_type: str,
    task_subtype: str,
    notes: str,
) -> dict:
    row = deepcopy(base)
    row["workload_id"] = workload_id
    row["task_family"] = task_family
    row["task_type"] = task_type
    row["task_subtype"] = task_subtype
    row["notes"] = notes
    return row


def load_template(name: str) -> dict:
    direct = WORKLOAD_DIR / name
    if direct.exists():
        return load_json(direct)
    if name.startswith("rk3588_"):
        jetson_name = name.replace("rk3588_", "jetson_", 1)
        jetson_path = WORKLOAD_DIR / jetson_name
        if jetson_path.exists():
            return remap_jetson_workload_to_rk3588(load_json(jetson_path))
    raise FileNotFoundError(f"template not found: {name}")


def rk3588_model_path(base_row: dict, target_name: str | None = None) -> str:
    current = Path(str(base_row["model_path"]))
    if target_name:
        return str(current.with_name(target_name))
    return str(current)


def build_new_entries() -> list[dict]:
    specs = [
        {
            "template": "rk3588_segformer_b0_seg_bs1_risky_v2.json",
            "file": "rk3588_segformer_b0_scene_parsing_bs1_task50.json",
            "workload_id": "rk3588_segformer_b0_scene_parsing_single_bs1",
            "task_family": "segmentation",
            "task_type": "scene_parsing",
            "task_subtype": "ade20k_scene_parsing",
            "output_dir": "outputs/rk3588_task50_segformer_scene_parsing_two_workloads/single_stream",
            "notes": "Task-extended scene parsing workload for SegFormer-B0 on ADE20K mini.",
            "updates": {
                "model_path": "/path/to/benchmark_assets/models/segformer-b0-finetuned-ade-512-512.rknn",
            },
        },
        {
            "template": "rk3588_segformer_b0_seg_offline_bs1_risky_v2.json",
            "file": "rk3588_segformer_b0_scene_parsing_offline_bs1_task50.json",
            "workload_id": "rk3588_segformer_b0_scene_parsing_offline_bs1",
            "task_family": "segmentation",
            "task_type": "scene_parsing",
            "task_subtype": "ade20k_scene_parsing",
            "output_dir": "outputs/rk3588_task50_segformer_scene_parsing_two_workloads/offline",
            "notes": "Task-extended offline scene parsing workload for SegFormer-B0 on ADE20K mini.",
            "updates": {
                "model_path": "/path/to/benchmark_assets/models/segformer-b0-finetuned-ade-512-512.rknn",
            },
        },
        {
            "template": "rk3588_resnet50_cls_bs1_risky_v2.json",
            "file": "rk3588_resnet50_v12_cnn_cls_bs1_task50.json",
            "workload_id": "rk3588_resnet50_v12_cnn_classification_single_bs1",
            "task_family": "classification",
            "task_type": "cnn_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_resnet50_v12_cnn_two_workloads/single_stream",
            "notes": "Task-extended CNN classification workload for ResNet50-v1-12.",
            "updates": {
                "model_name": "resnet50-v1-12",
                "model_path": "/path/to/benchmark_assets/models/resnet50-v1-12.rknn",
            },
        },
        {
            "template": "rk3588_resnet50_cls_offline_bs8_risky_v2.json",
            "file": "rk3588_resnet50_v12_cnn_cls_offline_bs8_task50.json",
            "workload_id": "rk3588_resnet50_v12_cnn_classification_offline_bs8",
            "task_family": "classification",
            "task_type": "cnn_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_resnet50_v12_cnn_two_workloads/offline",
            "notes": "Task-extended offline CNN classification workload for ResNet50-v1-12.",
            "updates": {
                "model_name": "resnet50-v1-12",
                "model_path": "/path/to/benchmark_assets/models/resnet50-v1-12_bs8.rknn",
            },
        },
        {
            "template": "rk3588_deit_tiny_cls_bs1_risky_v2.json",
            "file": "rk3588_deit_tiny_vit_cls_bs1_task50.json",
            "workload_id": "rk3588_deit_tiny_vit_classification_single_bs1",
            "task_family": "classification",
            "task_type": "vision_transformer_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_deit_tiny_vit_two_workloads/single_stream",
            "notes": "Task-extended ViT classification workload for DeiT-Tiny.",
            "updates": {},
        },
        {
            "template": "rk3588_deit_tiny_cls_offline_bs8_risky_v2.json",
            "file": "rk3588_deit_tiny_vit_cls_offline_bs16_task50.json",
            "workload_id": "rk3588_deit_tiny_vit_classification_offline_bs16",
            "task_family": "classification",
            "task_type": "vision_transformer_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_deit_tiny_vit_two_workloads/offline",
            "notes": "Task-extended offline ViT classification workload for DeiT-Tiny with static batch size 16.",
            "updates": {
                "batch_size": 16,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 16,
                "input_shape": [16, 3, 224, 224],
                "model_path": "/path/to/benchmark_assets/models/deit-tiny-distilled-patch16-224_bs16.rknn",
            },
        },
        {
            "template": "rk3588_mobilevit_small_cls_bs1_risky_v2.json",
            "file": "rk3588_mobilevit_small_hybrid_cls_bs1_task50.json",
            "workload_id": "rk3588_mobilevit_small_hybrid_vit_classification_single_bs1",
            "task_family": "classification",
            "task_type": "hybrid_vit_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_mobilevit_hybrid_two_workloads/single_stream",
            "notes": "Task-extended hybrid ViT classification workload for MobileViT-Small.",
            "updates": {},
        },
        {
            "template": "rk3588_mobilevit_small_cls_offline_bs8_risky_v2.json",
            "file": "rk3588_mobilevit_small_hybrid_cls_offline_bs16_task50.json",
            "workload_id": "rk3588_mobilevit_small_hybrid_vit_classification_offline_bs16",
            "task_family": "classification",
            "task_type": "hybrid_vit_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/rk3588_task50_mobilevit_hybrid_two_workloads/offline",
            "notes": "Task-extended offline hybrid ViT classification workload for MobileViT-Small with static batch size 16.",
            "updates": {
                "batch_size": 16,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 16,
                "input_shape": [16, 3, 256, 256],
                "model_path": "/path/to/benchmark_assets/models/mobilevit-small_bs16.rknn",
            },
        },
        {
            "template": "rk3588_detr_resnet50_det_bs1_risky_v2.json",
            "file": "rk3588_detr_resnet50_transformer_det_bs1_task50.json",
            "workload_id": "rk3588_detr_resnet50_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_detr_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for DETR-ResNet50.",
            "updates": {},
        },
        {
            "template": "rk3588_detr_resnet50_det_offline_bs1_risky_v2.json",
            "file": "rk3588_detr_resnet50_transformer_det_offline_bs4_task50.json",
            "workload_id": "rk3588_detr_resnet50_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_detr_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for DETR-ResNet50 with static batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 800, 1066],
                "aux_inputs": [{"name": "pixel_mask", "kind": "ones", "shape": [1, 64, 64], "dtype": "int64"}],
                "model_path": "/path/to/benchmark_assets/models/detr-resnet-50_bs4.rknn",
            },
        },
        {
            "template": "rk3588_yolos_tiny_det_bs1_risky_v2.json",
            "file": "rk3588_yolos_tiny_transformer_det_bs1_task50.json",
            "workload_id": "rk3588_yolos_tiny_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolos_tiny_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for YOLOS-Tiny.",
            "updates": {},
        },
        {
            "template": "rk3588_yolos_tiny_det_offline_bs1_risky_v2.json",
            "file": "rk3588_yolos_tiny_transformer_det_offline_bs4_task50.json",
            "workload_id": "rk3588_yolos_tiny_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolos_tiny_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for YOLOS-Tiny with static batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 512, 864],
                "model_path": "/path/to/benchmark_assets/models/yolos-tiny_bs4.rknn",
            },
        },
        {
            "template": "rk3588_yolos_small_300_det_bs1_risky_v2.json",
            "file": "rk3588_yolos_small_transformer_det_bs1_task50.json",
            "workload_id": "rk3588_yolos_small_300_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolos_small_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for YOLOS-Small-300.",
            "updates": {},
        },
        {
            "template": "rk3588_yolos_small_300_det_offline_bs1_risky_v2.json",
            "file": "rk3588_yolos_small_transformer_det_offline_bs4_task50.json",
            "workload_id": "rk3588_yolos_small_300_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolos_small_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for YOLOS-Small-300 with static batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 512, 864],
                "model_path": "/path/to/benchmark_assets/models/yolos-small-300_bs4.rknn",
            },
        },
        {
            "template": "rk3588_yolov3_det_bs1_risky_v2.json",
            "file": "rk3588_yolov3_anchor_det_bs1_task50.json",
            "workload_id": "rk3588_yolov3_anchor_detection_single_bs1",
            "task_family": "detection",
            "task_type": "anchor_based_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolov3_anchor_two_workloads/single_stream",
            "notes": "Task-extended anchor-based detection workload for YOLOv3.",
            "updates": {},
        },
        {
            "template": "rk3588_yolov3_det_offline_bs1_risky_v2.json",
            "file": "rk3588_yolov3_anchor_det_offline_bs4_task50.json",
            "workload_id": "rk3588_yolov3_anchor_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "anchor_based_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/rk3588_task50_yolov3_anchor_two_workloads/offline",
            "notes": "Task-extended offline anchor-based detection workload for YOLOv3 with static batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 416, 416],
                "model_path": "/path/to/benchmark_assets/models/yolov3-12_bs4.rknn",
            },
        },
        {
            "template": "rk3588_lraspp_mobilenet_seg_bs1_risky_v2.json",
            "file": "rk3588_lraspp_mobilenet_lightweight_seg_bs1_task50.json",
            "workload_id": "rk3588_lraspp_mobilenet_lightweight_segmentation_single_bs1",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/rk3588_task50_lraspp_lightweight_two_workloads/single_stream",
            "notes": "Task-extended lightweight segmentation workload for LRASPP-MobileNet.",
            "updates": {},
        },
        {
            "template": "rk3588_lraspp_mobilenet_seg_offline_bs1_risky_v2.json",
            "file": "rk3588_lraspp_mobilenet_lightweight_seg_offline_bs2_task50.json",
            "workload_id": "rk3588_lraspp_mobilenet_lightweight_segmentation_offline_bs2",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/rk3588_task50_lraspp_lightweight_two_workloads/offline",
            "notes": "Task-extended offline lightweight segmentation workload for LRASPP-MobileNet with static batch size 2.",
            "updates": {
                "batch_size": 2,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 2,
                "input_shape": [2, 3, 224, 224],
                "model_path": "/path/to/benchmark_assets/models/lraspp_mobilenet_bs2.rknn",
            },
        },
        {
            "template": "rk3588_deeplabv3_plus_mobilenet_seg_bs1_risky_v2.json",
            "file": "rk3588_deeplabv3_plus_mobilenet_lightweight_seg_bs1_task50.json",
            "workload_id": "rk3588_deeplabv3_plus_mobilenet_lightweight_segmentation_single_bs1",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/rk3588_task50_deeplabv3_plus_lightweight_two_workloads/single_stream",
            "notes": "Task-extended lightweight segmentation workload for DeepLabV3+ MobileNet.",
            "updates": {},
        },
        {
            "template": "rk3588_deeplabv3_plus_mobilenet_seg_offline_bs4_risky_v2.json",
            "file": "rk3588_deeplabv3_plus_mobilenet_lightweight_seg_offline_bs2_task50.json",
            "workload_id": "rk3588_deeplabv3_plus_mobilenet_lightweight_segmentation_offline_bs2",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/rk3588_task50_deeplabv3_plus_lightweight_two_workloads/offline",
            "notes": "Task-extended offline lightweight segmentation workload for DeepLabV3+ MobileNet with static batch size 2.",
            "updates": {
                "batch_size": 2,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 2,
                "input_shape": [2, 3, 520, 520],
                "model_path": "/path/to/benchmark_assets/models/deeplabv3_plus_mobilenet_bs2.rknn",
            },
        },
    ]

    entries: list[dict] = []
    for spec in specs:
        template = load_template(spec["template"])
        row = with_task_fields(
            template,
            workload_id=spec["workload_id"],
            task_family=spec["task_family"],
            task_type=spec["task_type"],
            task_subtype=spec["task_subtype"],
            notes=spec["notes"],
        )
        for key, value in spec["updates"].items():
            row[key] = value
        write_workload(spec["file"], row)
        entries.append(
            {
                "workload_file": f"configs/vision_workloads/{spec['file']}",
                "output_dir": spec["output_dir"],
                "workload_id": row["workload_id"],
                "platform_name": row["platform_name"],
                "model_name": row["model_name"],
                "scenario": row["scenario"],
                "task_family": row["task_family"],
                "task_type": row["task_type"],
                "task_subtype": row["task_subtype"],
            }
        )
    return entries


def main() -> None:
    base_registry = load_json(BASE_REGISTRY)
    workloads = []
    for item in base_registry["workloads"]:
        workloads.append(dict(item))
    workloads.extend(build_new_entries())
    registry = {
        "registry_name": OUT_REGISTRY.name,
        "description": "50-workload RK3588 registry aligned to Jetson task50 with task-family/task-type extensions and static-shape RKNN targets.",
        "num_models": 25,
        "num_workloads": len(workloads),
        "runtime_backend": "rknn",
        "workloads": workloads,
    }
    write_json(OUT_REGISTRY, registry)
    print(f"Wrote registry: {OUT_REGISTRY}")
    print(f"Total workloads: {len(workloads)}")


if __name__ == "__main__":
    main()
