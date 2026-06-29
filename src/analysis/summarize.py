from __future__ import annotations

from src.common.io_utils import load_jsonl, write_csv


def summarize_jsonl(path: str, out_csv: str) -> None:
    rows = load_jsonl(path)
    write_csv(out_csv, rows)

