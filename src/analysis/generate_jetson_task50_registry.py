from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKLOAD_DIR = ROOT / "configs" / "vision_workloads"

BASE_REGISTRY = WORKLOAD_DIR / "jetson_workload_registry_risky_v2_30workloads_main15_20260513.json"
OUT_REGISTRY = WORKLOAD_DIR / "jetson_workload_registry_task50_20260522.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_workload(name: str, data: dict) -> None:
    write_json(WORKLOAD_DIR / name, data)


def with_task_fields(base: dict, *, workload_id: str, task_family: str, task_type: str, task_subtype: str, notes: str) -> dict:
    row = deepcopy(base)
    row["workload_id"] = workload_id
    row["task_family"] = task_family
    row["task_type"] = task_type
    row["task_subtype"] = task_subtype
    row["notes"] = notes
    return row


def remap_output_dir(old_output_dir: str) -> str:
    return old_output_dir.replace("outputs/jetson_v2_", "outputs/jetson_task50_main_")


def build_new_entries() -> list[dict]:
    specs = [
        {
            "template": "jetson_segformer_b0_seg_bs1_risky_v2.json",
            "file": "jetson_segformer_b0_scene_parsing_bs1_task50.json",
            "workload_id": "jetson_segformer_b0_scene_parsing_single_bs1",
            "task_family": "segmentation",
            "task_type": "scene_parsing",
            "task_subtype": "ade20k_scene_parsing",
            "output_dir": "outputs/jetson_task50_segformer_scene_parsing_two_workloads/single_stream",
            "notes": "Task-extended scene parsing workload for SegFormer-B0 on ADE20K mini.",
            "updates": {},
        },
        {
            "template": "jetson_segformer_b0_seg_offline_bs1_risky_v2.json",
            "file": "jetson_segformer_b0_scene_parsing_offline_bs1_task50.json",
            "workload_id": "jetson_segformer_b0_scene_parsing_offline_bs1",
            "task_family": "segmentation",
            "task_type": "scene_parsing",
            "task_subtype": "ade20k_scene_parsing",
            "output_dir": "outputs/jetson_task50_segformer_scene_parsing_two_workloads/offline",
            "notes": "Task-extended offline scene parsing workload for SegFormer-B0 on ADE20K mini.",
            "updates": {},
        },
        {
            "template": "jetson_resnet50_v12_cls_bs1_risky_v2.json",
            "file": "jetson_resnet50_v12_cnn_cls_bs1_task50.json",
            "workload_id": "jetson_resnet50_v12_cnn_classification_single_bs1",
            "task_family": "classification",
            "task_type": "cnn_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_resnet50_v12_cnn_two_workloads/single_stream",
            "notes": "Task-extended CNN classification workload for ResNet50-v1-12.",
            "updates": {},
        },
        {
            "template": "jetson_resnet50_v12_cls_offline_bs8_risky_v2.json",
            "file": "jetson_resnet50_v12_cnn_cls_offline_bs8_task50.json",
            "workload_id": "jetson_resnet50_v12_cnn_classification_offline_bs8",
            "task_family": "classification",
            "task_type": "cnn_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_resnet50_v12_cnn_two_workloads/offline",
            "notes": "Task-extended offline CNN classification workload for ResNet50-v1-12.",
            "updates": {},
        },
        {
            "template": "jetson_deit_tiny_cls_bs1_risky_v2.json",
            "file": "jetson_deit_tiny_vit_cls_bs1_task50.json",
            "workload_id": "jetson_deit_tiny_vit_classification_single_bs1",
            "task_family": "classification",
            "task_type": "vision_transformer_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_deit_tiny_vit_two_workloads/single_stream",
            "notes": "Task-extended ViT classification workload for DeiT-Tiny.",
            "updates": {},
        },
        {
            "template": "jetson_deit_tiny_cls_offline_bs8_risky_v2.json",
            "file": "jetson_deit_tiny_vit_cls_offline_bs16_task50.json",
            "workload_id": "jetson_deit_tiny_vit_classification_offline_bs16",
            "task_family": "classification",
            "task_type": "vision_transformer_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_deit_tiny_vit_two_workloads/offline",
            "notes": "Task-extended offline ViT classification workload for DeiT-Tiny with emulated batch size 16.",
            "updates": {
                "batch_size": 16,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 16,
                "input_shape": [16, 3, 224, 224],
            },
        },
        {
            "template": "jetson_mobilevit_small_cls_bs1_risky_v2.json",
            "file": "jetson_mobilevit_small_hybrid_cls_bs1_task50.json",
            "workload_id": "jetson_mobilevit_small_hybrid_vit_classification_single_bs1",
            "task_family": "classification",
            "task_type": "hybrid_vit_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_mobilevit_hybrid_two_workloads/single_stream",
            "notes": "Task-extended hybrid ViT classification workload for MobileViT-Small.",
            "updates": {},
        },
        {
            "template": "jetson_mobilevit_small_cls_offline_bs8_risky_v2.json",
            "file": "jetson_mobilevit_small_hybrid_cls_offline_bs16_task50.json",
            "workload_id": "jetson_mobilevit_small_hybrid_vit_classification_offline_bs16",
            "task_family": "classification",
            "task_type": "hybrid_vit_classification",
            "task_subtype": "imagenette_top1",
            "output_dir": "outputs/jetson_task50_mobilevit_hybrid_two_workloads/offline",
            "notes": "Task-extended offline hybrid ViT classification workload for MobileViT-Small with emulated batch size 16.",
            "updates": {
                "batch_size": 16,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 16,
                "input_shape": [16, 3, 256, 256],
            },
        },
        {
            "template": "jetson_detr_resnet50_det_bs1_risky_v2.json",
            "file": "jetson_detr_resnet50_transformer_det_bs1_task50.json",
            "workload_id": "jetson_detr_resnet50_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_detr_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for DETR-ResNet50.",
            "updates": {},
        },
        {
            "template": "jetson_detr_resnet50_det_offline_bs1_risky_v2.json",
            "file": "jetson_detr_resnet50_transformer_det_offline_bs4_task50.json",
            "workload_id": "jetson_detr_resnet50_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_detr_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for DETR-ResNet50 with emulated batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 800, 1066],
                "aux_inputs": [{"name": "pixel_mask", "kind": "ones", "shape": [1, 64, 64], "dtype": "int64"}],
            },
        },
        {
            "template": "jetson_yolos_tiny_det_bs1_risky_v2.json",
            "file": "jetson_yolos_tiny_transformer_det_bs1_task50.json",
            "workload_id": "jetson_yolos_tiny_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolos_tiny_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for YOLOS-Tiny.",
            "updates": {},
        },
        {
            "template": "jetson_yolos_tiny_det_offline_bs1_risky_v2.json",
            "file": "jetson_yolos_tiny_transformer_det_offline_bs4_task50.json",
            "workload_id": "jetson_yolos_tiny_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolos_tiny_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for YOLOS-Tiny with emulated batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 512, 864],
            },
        },
        {
            "template": "jetson_yolos_small_300_det_bs1_risky_v2.json",
            "file": "jetson_yolos_small_transformer_det_bs1_task50.json",
            "workload_id": "jetson_yolos_small_300_transformer_detection_single_bs1",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolos_small_transformer_two_workloads/single_stream",
            "notes": "Task-extended transformer detection workload for YOLOS-Small-300.",
            "updates": {},
        },
        {
            "template": "jetson_yolos_small_300_det_offline_bs1_risky_v2.json",
            "file": "jetson_yolos_small_transformer_det_offline_bs4_task50.json",
            "workload_id": "jetson_yolos_small_300_transformer_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "transformer_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolos_small_transformer_two_workloads/offline",
            "notes": "Task-extended offline transformer detection workload for YOLOS-Small-300 with emulated batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 512, 864],
            },
        },
        {
            "template": "jetson_yolov3_det_bs1_risky_v2.json",
            "file": "jetson_yolov3_anchor_det_bs1_task50.json",
            "workload_id": "jetson_yolov3_anchor_detection_single_bs1",
            "task_family": "detection",
            "task_type": "anchor_based_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolov3_anchor_two_workloads/single_stream",
            "notes": "Task-extended anchor-based detection workload for YOLOv3.",
            "updates": {},
        },
        {
            "template": "jetson_yolov3_det_offline_bs1_risky_v2.json",
            "file": "jetson_yolov3_anchor_det_offline_bs4_task50.json",
            "workload_id": "jetson_yolov3_anchor_detection_offline_bs4",
            "task_family": "detection",
            "task_type": "anchor_based_detection",
            "task_subtype": "coco_map50",
            "output_dir": "outputs/jetson_task50_yolov3_anchor_two_workloads/offline",
            "notes": "Task-extended offline anchor-based detection workload for YOLOv3 with emulated batch size 4.",
            "updates": {
                "batch_size": 4,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 4,
                "input_shape": [4, 3, 416, 416],
            },
        },
        {
            "template": "jetson_lraspp_mobilenet_seg_bs1_risky_v2.json",
            "file": "jetson_lraspp_mobilenet_lightweight_seg_bs1_task50.json",
            "workload_id": "jetson_lraspp_mobilenet_lightweight_segmentation_single_bs1",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/jetson_task50_lraspp_lightweight_two_workloads/single_stream",
            "notes": "Task-extended lightweight segmentation workload for LRASPP-MobileNet.",
            "updates": {},
        },
        {
            "template": "jetson_lraspp_mobilenet_seg_offline_bs1_risky_v2.json",
            "file": "jetson_lraspp_mobilenet_lightweight_seg_offline_bs2_task50.json",
            "workload_id": "jetson_lraspp_mobilenet_lightweight_segmentation_offline_bs2",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/jetson_task50_lraspp_lightweight_two_workloads/offline",
            "notes": "Task-extended offline lightweight segmentation workload for LRASPP-MobileNet with emulated batch size 2.",
            "updates": {
                "batch_size": 2,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 2,
                "input_shape": [2, 3, 224, 224],
            },
        },
        {
            "template": "jetson_deeplabv3_plus_mobilenet_seg_bs1_risky_v2.json",
            "file": "jetson_deeplabv3_plus_mobilenet_lightweight_seg_bs1_task50.json",
            "workload_id": "jetson_deeplabv3_plus_mobilenet_lightweight_segmentation_single_bs1",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/jetson_task50_deeplabv3_plus_lightweight_two_workloads/single_stream",
            "notes": "Task-extended lightweight segmentation workload for DeepLabV3+ MobileNet.",
            "updates": {},
        },
        {
            "template": "jetson_deeplabv3_plus_mobilenet_seg_offline_bs4_risky_v2.json",
            "file": "jetson_deeplabv3_plus_mobilenet_lightweight_seg_offline_bs2_task50.json",
            "workload_id": "jetson_deeplabv3_plus_mobilenet_lightweight_segmentation_offline_bs2",
            "task_family": "segmentation",
            "task_type": "lightweight_segmentation",
            "task_subtype": "voc_miou",
            "output_dir": "outputs/jetson_task50_deeplabv3_plus_lightweight_two_workloads/offline",
            "notes": "Task-extended offline lightweight segmentation workload for DeepLabV3+ MobileNet with emulated batch size 2.",
            "updates": {
                "batch_size": 2,
                "runtime_batch_size": 1,
                "offline_emulated_batch_size": 2,
                "input_shape": [2, 3, 520, 520],
            },
        },
    ]

    entries: list[dict] = []
    for spec in specs:
        template = load_json(WORKLOAD_DIR / spec["template"])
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
            }
        )
    return entries


def main() -> None:
    base_registry = load_json(BASE_REGISTRY)
    workloads = []
    for item in base_registry["workloads"]:
        workloads.append(
            {
                "workload_file": item["workload_file"],
                "output_dir": remap_output_dir(item["output_dir"]),
            }
        )
    workloads.extend(build_new_entries())
    registry = {
        "registry_name": OUT_REGISTRY.name,
        "description": "50-workload Jetson registry with task-family/task-type extensions and new representative task variants.",
        "workloads": workloads,
    }
    write_json(OUT_REGISTRY, registry)
    print(f"Wrote registry: {OUT_REGISTRY}")
    print(f"Total workloads: {len(workloads)}")


if __name__ == "__main__":
    main()
