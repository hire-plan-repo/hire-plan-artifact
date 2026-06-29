from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except Exception:  # noqa: BLE001
    plt = None


def _load_csv(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _to_float(value) -> float:
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return 0.0


def _save_empty(out_path: str | Path, reason: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(reason + "\n", encoding="utf-8")


def plot_main_results(table_path: str | Path, out_path: str | Path) -> None:
    if plt is None:
        _save_empty(out_path, "matplotlib not installed")
        return
    rows = _load_csv(table_path)
    if not rows:
        _save_empty(out_path, "no data")
        return
    planners = [row["planner"] for row in rows]
    speedups = [_to_float(row["mean_final_speedup"]) for row in rows]
    plt.figure(figsize=(9, 4.5))
    plt.bar(planners, speedups, color="#3264a8")
    plt.ylabel("Mean Final Speedup")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_budget_curve(table_path: str | Path, out_path: str | Path) -> None:
    if plt is None:
        _save_empty(out_path, "matplotlib not installed")
        return
    rows = _load_csv(table_path)
    if not rows:
        _save_empty(out_path, "no data")
        return
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["planner"]].append((_to_float(row["budget"]), _to_float(row["mean_final_speedup"])))
    plt.figure(figsize=(7, 4.5))
    for planner, points in sorted(grouped.items()):
        points.sort()
        plt.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=planner)
    plt.xlabel("Budget")
    plt.ylabel("Mean Final Speedup")
    plt.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_synergy_heatmap(table_path: str | Path, out_path: str | Path) -> None:
    if plt is None:
        _save_empty(out_path, "matplotlib not installed")
        return
    rows = _load_csv(table_path)
    if not rows:
        _save_empty(out_path, "no data")
        return
    workloads = sorted({row["workload_id"] for row in rows})
    pairs = sorted({row["action_pair"] for row in rows})
    matrix = []
    for workload in workloads:
        line = []
        for pair in pairs:
            value = 0.0
            for row in rows:
                if row["workload_id"] == workload and row["action_pair"] == pair:
                    value = _to_float(row["synergy_decode_tps"])
                    break
            line.append(value)
        matrix.append(line)
    plt.figure(figsize=(8, 4.8))
    plt.imshow(matrix, cmap="coolwarm", aspect="auto")
    plt.colorbar(label="Synergy (decode_tps)")
    plt.yticks(range(len(workloads)), workloads)
    plt.xticks(range(len(pairs)), pairs, rotation=30, ha="right")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
