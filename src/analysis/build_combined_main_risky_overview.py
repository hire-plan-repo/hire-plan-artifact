from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def index_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["workload_id"], row["run_type"]): row for row in rows}


def infer_metric_name(workload_id: str) -> str:
    return "offline_fps" if "offline" in workload_id else "single_fps"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a combined overview over main and risky Jetson results.")
    parser.add_argument("--main-sequence", required=True)
    parser.add_argument("--risky-sequence", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    main_rows = load_csv(Path(args.main_sequence))
    risky_rows = load_csv(Path(args.risky_sequence))

    main_index = index_rows(main_rows)
    risky_index = index_rows(risky_rows)
    keys = sorted(set(main_index) | set(risky_index))

    out_rows: list[dict] = []
    for workload_id, run_type in keys:
        metric_name = infer_metric_name(workload_id)
        main_row = main_index.get((workload_id, run_type), {})
        risky_row = risky_index.get((workload_id, run_type), {})
        out_rows.append(
            {
                "workload_id": workload_id,
                "run_type": run_type,
                "metric_name": metric_name,
                "main_sequence": main_row.get("sequence", ""),
                "main_metric": main_row.get(metric_name, ""),
                "main_legal_rate": main_row.get("legal_rate", ""),
                "main_quality_pass_rate": main_row.get("quality_pass_rate", ""),
                "risky_sequence": risky_row.get("sequence", ""),
                "risky_metric": risky_row.get(metric_name, ""),
                "risky_legal_rate": risky_row.get("legal_rate", ""),
                "risky_quality_pass_rate": risky_row.get("quality_pass_rate", ""),
            }
        )

    write_csv(Path(args.output_csv), out_rows)


if __name__ == "__main__":
    main()
