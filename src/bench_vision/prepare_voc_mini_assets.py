from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(VOC_CLASSES)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a tiny VOC2012 subset for Jetson segmentation and detection benchmark.")
    parser.add_argument("--voc-root", required=True, help="Local VOC2012 root directory.")
    parser.add_argument("--output-dir", default="benchmark_assets_local/datasets/voc2012-mini", help="Output asset directory.")
    parser.add_argument("--num-images", type=int, default=40, help="How many images to keep.")
    parser.add_argument("--all-images", action="store_true", help="Use all valid validation images instead of truncating to num-images.")
    return parser.parse_args()


def load_candidate_ids(voc_root: Path) -> list[str]:
    seg_val = voc_root / "ImageSets" / "Segmentation" / "val.txt"
    ids = []
    for line in seg_val.read_text(encoding="utf-8").splitlines():
        sample_id = line.strip()
        if sample_id:
            ids.append(sample_id)
    return ids


def has_required_files(voc_root: Path, sample_id: str) -> bool:
    return all(
        [
            (voc_root / "JPEGImages" / f"{sample_id}.jpg").exists(),
            (voc_root / "SegmentationClass" / f"{sample_id}.png").exists(),
            (voc_root / "Annotations" / f"{sample_id}.xml").exists(),
        ]
    )


def load_boxes(xml_path: Path) -> tuple[int, int, list[dict]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise RuntimeError(f"missing size in {xml_path}")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    objects = []
    for obj in root.findall("object"):
        cls_name = obj.findtext("name", "").strip()
        difficult = int(obj.findtext("difficult", "0"))
        bbox = obj.find("bndbox")
        if cls_name not in CLASS_TO_ID or bbox is None or difficult == 1:
            continue
        xmin = float(bbox.findtext("xmin", "0"))
        ymin = float(bbox.findtext("ymin", "0"))
        xmax = float(bbox.findtext("xmax", "0"))
        ymax = float(bbox.findtext("ymax", "0"))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append(
            {
                "class_name": cls_name,
                "class_id": CLASS_TO_ID[cls_name],
                "bbox": [xmin, ymin, xmax, ymax],
            }
        )
    return width, height, objects


def to_yolo_line(class_id: int, bbox: list[float], width: int, height: int) -> str:
    xmin, ymin, xmax, ymax = bbox
    xc = ((xmin + xmax) / 2.0) / width
    yc = ((ymin + ymax) / 2.0) / height
    bw = (xmax - xmin) / width
    bh = (ymax - ymin) / height
    return f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    args = parse_args()
    voc_root = Path(args.voc_root).resolve()
    out_root = Path(args.output_dir).resolve()
    images_dir = out_root / "images"
    masks_dir = out_root / "segmentation_masks"
    labels_dir = out_root / "detection_labels"
    meta_dir = out_root / "meta"
    for directory in [images_dir, masks_dir, labels_dir, meta_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    selected = []
    for sample_id in load_candidate_ids(voc_root):
        if not has_required_files(voc_root, sample_id):
            continue
        width, height, boxes = load_boxes(voc_root / "Annotations" / f"{sample_id}.xml")
        if width <= 0 or height <= 0 or not boxes:
            continue
        selected.append(
            {
                "sample_id": sample_id,
                "width": width,
                "height": height,
                "num_boxes": len(boxes),
            }
        )
        if not args.all_images and len(selected) >= args.num_images:
            break

    if len(selected) < max(32, min(args.num_images, 32)):
        raise RuntimeError(f"not enough valid VOC samples, only found {len(selected)}")

    manifest_samples = []
    for item in selected:
        sample_id = item["sample_id"]
        image_src = voc_root / "JPEGImages" / f"{sample_id}.jpg"
        mask_src = voc_root / "SegmentationClass" / f"{sample_id}.png"
        xml_path = voc_root / "Annotations" / f"{sample_id}.xml"
        shutil.copy2(image_src, images_dir / image_src.name)
        shutil.copy2(mask_src, masks_dir / mask_src.name)

        width, height, boxes = load_boxes(xml_path)
        yolo_lines = [to_yolo_line(box["class_id"], box["bbox"], width, height) for box in boxes]
        (labels_dir / f"{sample_id}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        manifest_samples.append(
            {
                "sample_id": sample_id,
                "width": width,
                "height": height,
                "num_boxes": len(boxes),
                "classes": sorted({box["class_name"] for box in boxes}),
            }
        )

    (meta_dir / "voc_detection_classes.txt").write_text("\n".join(VOC_CLASSES) + "\n", encoding="utf-8")
    (meta_dir / "selected_ids.txt").write_text("\n".join(item["sample_id"] for item in selected) + "\n", encoding="utf-8")

    manifest = {
        "voc_root": str(voc_root),
        "output_dir": str(out_root),
        "num_images": len(selected),
        "image_dir": str(images_dir),
        "mask_dir": str(masks_dir),
        "label_dir": str(labels_dir),
        "num_segmentation_classes": 21,
        "num_detection_classes": len(VOC_CLASSES),
        "samples": manifest_samples,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
