from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download COCO val2017 and build a small detection subset for Jetson benchmark.")
    parser.add_argument("--output-dir", default="benchmark_assets_local/datasets/coco2017-mini", help="Output subset root.")
    parser.add_argument("--cache-dir", default="benchmark_assets_local/downloads/coco2017", help="Download/extract cache directory.")
    parser.add_argument("--num-images", type=int, default=200, help="How many validation images to keep.")
    return parser.parse_args()


def ensure_download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return
    urlretrieve(url, target)


def ensure_unzip(zip_path: Path, extract_dir: Path, expected_path: Path | None = None) -> None:
    if expected_path is not None and expected_path.exists():
        return
    if expected_path is None and extract_dir.exists():
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_dir).resolve()
    cache_root = Path(args.cache_dir).resolve()
    downloads_dir = cache_root / "archives"
    extracts_dir = cache_root / "extracts"

    val_zip = downloads_dir / "val2017.zip"
    ann_zip = downloads_dir / "annotations_trainval2017.zip"
    ensure_download(VAL2017_URL, val_zip)
    ensure_download(ANNOTATIONS_URL, ann_zip)

    ensure_unzip(val_zip, extracts_dir, extracts_dir / "val2017")
    ensure_unzip(ann_zip, extracts_dir, extracts_dir / "annotations" / "instances_val2017.json")

    src_images_dir = extracts_dir / "val2017"
    src_ann_path = extracts_dir / "annotations" / "instances_val2017.json"
    if not src_images_dir.exists():
        raise RuntimeError(f"missing extracted images dir: {src_images_dir}")
    if not src_ann_path.exists():
        raise RuntimeError(f"missing extracted annotation file: {src_ann_path}")

    ann = json.loads(src_ann_path.read_text(encoding="utf-8"))
    images = sorted(ann["images"], key=lambda item: item["file_name"])
    selected_images = images[: args.num_images]
    selected_ids = {int(item["id"]) for item in selected_images}
    selected_annotations = [item for item in ann["annotations"] if int(item["image_id"]) in selected_ids]

    dst_images_dir = out_root / "val2017"
    dst_ann_dir = out_root / "annotations"
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_ann_dir.mkdir(parents=True, exist_ok=True)

    for image_info in selected_images:
        src = src_images_dir / image_info["file_name"]
        dst = dst_images_dir / image_info["file_name"]
        if not dst.exists():
            shutil.copy2(src, dst)

    subset_ann = {
        "info": ann.get("info", {}),
        "licenses": ann.get("licenses", []),
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": ann.get("categories", []),
    }
    dst_ann_path = dst_ann_dir / "instances_val2017.json"
    dst_ann_path.write_text(json.dumps(subset_ann, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "output_dir": str(out_root),
        "num_images": len(selected_images),
        "image_dir": str(dst_images_dir),
        "annotation_path": str(dst_ann_path),
        "sample_files": [item["file_name"] for item in selected_images[:10]],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
