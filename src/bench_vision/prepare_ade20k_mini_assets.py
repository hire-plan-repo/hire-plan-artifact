from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ADE20K mini parquet into image/mask asset folders.")
    parser.add_argument(
        "--parquet",
        default="benchmark_assets_local/downloads/ade20k-mini/validation-00000-of-00001.parquet",
        help="Path to the ADE20K mini parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_assets_local/datasets/ade20k-mini",
        help="Output directory containing images/ and segmentation_masks/.",
    )
    args = parser.parse_args()

    parquet_path = Path(args.parquet)
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    mask_dir = output_dir / "segmentation_masks"
    meta_dir = output_dir / "meta"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)
    ensure_dir(meta_dir)

    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    if not rows:
        raise RuntimeError(f"no rows found in {parquet_path}")

    class_map = rows[0].get("semantic_class_to_id", {}) or {}
    class_items = sorted(class_map.items(), key=lambda kv: int(kv[1]))
    labels_txt = "\n".join(name for name, _ in class_items) + "\n"
    (meta_dir / "labels.txt").write_text(labels_txt, encoding="utf-8")

    manifest_lines: list[str] = []
    for idx, row in enumerate(rows):
        stem = f"ade20k_{idx:04d}"
        image_bytes = row["image"]["bytes"]
        mask_bytes = row["annotation"]["bytes"]
        image_path = image_dir / f"{stem}.jpg"
        mask_path = mask_dir / f"{stem}.png"
        image_path.write_bytes(image_bytes)
        mask_path.write_bytes(mask_bytes)
        manifest_lines.append(f"{stem}.jpg,{stem}.png")

    (meta_dir / "pairs.csv").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} ADE20K mini samples to {output_dir}")


if __name__ == "__main__":
    main()
