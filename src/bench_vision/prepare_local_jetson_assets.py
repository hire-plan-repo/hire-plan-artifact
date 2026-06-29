from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path


MODEL_URL = "https://github.com/onnx/models/raw/main/vision/classification/resnet/model/resnet50-v1-12.onnx"
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENET_CLASS_INDEX_URL = "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"

IMAGENETTE_WNIDS = [
    "n01440764",
    "n02102040",
    "n02979186",
    "n03000684",
    "n03028079",
    "n03394916",
    "n03417042",
    "n03425413",
    "n03445777",
    "n03888257",
]


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return
    cmd = ["curl", "-L", url, "-o", str(target)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"download failed for {url}: {proc.stderr.strip()}")


def build_wnid_to_index(class_index_path: Path) -> dict[str, tuple[int, str]]:
    raw = json.loads(class_index_path.read_text(encoding="utf-8"))
    mapping = {}
    for key, value in raw.items():
        mapping[value[0]] = (int(key), value[1])
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ONNX model and a tiny Imagenette validation subset for Jetson benchmark.")
    parser.add_argument("--output-dir", default="benchmark_assets_local", help="Local asset root directory.")
    parser.add_argument("--images-per-class", type=int, default=8, help="How many validation images to keep for each Imagenette class.")
    args = parser.parse_args()

    root = Path(args.output_dir).resolve()
    downloads = root / "downloads"
    model_dir = root / "models"
    dataset_root = root / "datasets" / "imagenette10-mini"
    val_dir = dataset_root / "val"
    model_path = model_dir / "resnet50-v1-12.onnx"
    archive_path = downloads / "imagenette2-160.tgz"
    class_index_path = downloads / "imagenet_class_index.json"

    print(f"Downloading model to {model_path}")
    download(MODEL_URL, model_path)

    print(f"Downloading Imagenette archive to {archive_path}")
    download(IMAGENETTE_URL, archive_path)

    print(f"Downloading ImageNet class index to {class_index_path}")
    download(IMAGENET_CLASS_INDEX_URL, class_index_path)

    extract_root = downloads / "imagenette2-160"
    if not extract_root.exists():
        print("Extracting Imagenette archive")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(downloads)

    wnid_to_index = build_wnid_to_index(class_index_path)
    val_dir.mkdir(parents=True, exist_ok=True)

    print("Building reduced validation subset")
    labels = []
    for wnid in IMAGENETTE_WNIDS:
        if wnid not in wnid_to_index:
            raise RuntimeError(f"missing WNID in class index: {wnid}")
        class_idx, class_name = wnid_to_index[wnid]
        src_dir = extract_root / "val" / wnid
        dst_dir = val_dir / f"{class_idx}_{wnid}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        images = sorted(src_dir.glob("*"))[: args.images_per_class]
        if not images:
            raise RuntimeError(f"no validation images found for {wnid}")
        for img in images:
            shutil.copy2(img, dst_dir / img.name)
        labels.append((class_idx, wnid, class_name))

    labels_txt = dataset_root / "labels.txt"
    labels_txt.write_text("\n".join(f"{idx}\t{wnid}\t{name}" for idx, wnid, name in labels) + "\n", encoding="utf-8")

    manifest = {
        "model_path": str(model_path),
        "dataset_root": str(dataset_root),
        "labels_path": str(labels_txt),
        "images_per_class": args.images_per_class,
        "classes": [{"class_idx": idx, "wnid": wnid, "name": name} for idx, wnid, name in labels],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
