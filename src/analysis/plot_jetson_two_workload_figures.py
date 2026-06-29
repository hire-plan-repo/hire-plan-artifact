from __future__ import annotations

import csv
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def load_csv(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def save_empty(path: str | Path, reason: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reason + "\n", encoding="utf-8")


def plot_speedup(main_table_path: str | Path, out_path: str | Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(main_table_path)
    workloads = sorted({row["workload_id"] for row in rows})
    methods = ["no_opt", "best_single", "greedy", "llm_direct", "llm_augmented"]
    fig, axes = plt.subplots(1, len(workloads), figsize=(12, 4), constrained_layout=True)
    if len(workloads) == 1:
        axes = [axes]
    colors = {
        "no_opt": "#999999",
        "best_single": "#1b9e77",
        "greedy": "#d95f02",
        "llm_direct": "#7570b3",
        "llm_augmented": "#e7298a",
    }
    for ax, workload in zip(axes, workloads):
        subset = {row["run_type"]: row for row in rows if row["workload_id"] == workload}
        xs = list(range(len(methods)))
        ys = [to_float(subset[m]["speedup_over_no_opt"]) for m in methods]
        ax.bar(xs, ys, color=[colors[m] for m in methods])
        ax.set_xticks(xs, methods, rotation=25, ha="right")
        ax.set_title(workload.replace("jetson_", "").replace("_", "\n"))
        ax.set_ylabel("Speedup over No-Opt")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_llm_compare(summary_table_path: str | Path, out_path: str | Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(summary_table_path)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    labels = [row["scenario"] for row in rows]
    direct = [to_float(row["llm_direct_metric"]) for row in rows]
    augmented = [to_float(row["llm_augmented_metric"]) for row in rows]
    xs = range(len(rows))
    ax.scatter(direct, augmented, color="#3264a8", s=60)
    for i, label in enumerate(labels):
        ax.annotate(label, (direct[i], augmented[i]), textcoords="offset points", xytext=(6, 4))
    min_v = min(direct + augmented)
    max_v = max(direct + augmented)
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="#999999")
    ax.set_xlabel("LLM-Direct")
    ax.set_ylabel("LLM-Augmented")
    ax.set_title("Direct vs Augmented")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Plot paper-ready figures for merged Jetson workloads.")
    parser.add_argument("--merged-dir", default="outputs/jetson_resnet50_two_workloads/merged")
    args = parser.parse_args()

    merged_dir = Path(args.merged_dir)
    tables_dir = merged_dir / "paper_tables"
    figures_dir = merged_dir / "paper_figures"
    plot_speedup(tables_dir / "table_main_results.csv", figures_dir / "fig_speedup_by_workload.png")
    plot_llm_compare(tables_dir / "table_workload_summary.csv", figures_dir / "fig_llm_direct_vs_augmented.png")
