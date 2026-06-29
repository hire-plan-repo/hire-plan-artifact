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


def index_main_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["workload_id"], row["run_type"]): row for row in rows}


def _to_float(value: str | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def metric_name_for_row(row: dict) -> str:
    workload_id = row.get("workload_id", "")
    if "_offline_" in workload_id:
        return "offline_fps"
    if "_single_" in workload_id:
        return "single_fps"
    if _to_float(row.get("offline_fps")) > 0:
        return "offline_fps"
    return "single_fps"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build main-vs-risky comparison table.")
    parser.add_argument("--main-sequence-results", required=True)
    parser.add_argument("--risky-sequence-results", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    main_rows = load_csv(Path(args.main_sequence_results))
    risky_rows = load_csv(Path(args.risky_sequence_results))
    main_index = index_main_rows(main_rows)

    out_rows: list[dict] = []
    for risky in risky_rows:
        key = (risky["workload_id"], risky["run_type"])
        main = main_index.get(key)
        if not main:
            continue
        metric_name = metric_name_for_row(risky)
        main_metric = _to_float(main.get(metric_name))
        risky_metric = _to_float(risky.get(metric_name))
        out_rows.append(
            {
                "workload_id": risky["workload_id"],
                "run_type": risky["run_type"],
                "metric_name": metric_name,
                "main_metric": round(main_metric, 4),
                "risky_metric": round(risky_metric, 4),
                "delta_metric": round(risky_metric - main_metric, 4),
                "main_speedup_over_no_opt": main.get("speedup_over_no_opt", ""),
                "risky_speedup_over_no_opt": risky.get("speedup_over_no_opt", ""),
                "main_legal_rate": main.get("legal_rate", ""),
                "risky_legal_rate": risky.get("legal_rate", ""),
                "main_quality_pass_rate": main.get("quality_pass_rate", ""),
                "risky_quality_pass_rate": risky.get("quality_pass_rate", ""),
                "main_execution_success_rate": main.get("execution_success_rate", ""),
                "risky_execution_success_rate": risky.get("execution_success_rate", ""),
                "main_sequence": main.get("sequence", ""),
                "risky_sequence": risky.get("sequence", ""),
            }
        )

    write_csv(Path(args.output_csv), out_rows)


if __name__ == "__main__":
    main()
