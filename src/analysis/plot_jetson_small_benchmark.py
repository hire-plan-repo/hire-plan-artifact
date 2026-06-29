from __future__ import annotations

import argparse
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


def plot_speedup_by_workload(main_table_path: Path, out_path: Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(main_table_path)
    workloads = sorted({row["workload_id"] for row in rows})
    methods = ["no_opt", "best_single", "greedy", "llm_direct", "llm_augmented", "hire_plan"]
    colors = {
        "no_opt": "#9e9e9e",
        "best_single": "#2a9d8f",
        "greedy": "#e76f51",
        "llm_direct": "#457b9d",
        "llm_augmented": "#f4a261",
        "hire_plan": "#6a4c93",
    }
    fig, axes = plt.subplots(1, len(workloads), figsize=(4 * len(workloads), 4), constrained_layout=True)
    if len(workloads) == 1:
        axes = [axes]
    for ax, workload in zip(axes, workloads):
        subset = {row["run_type"]: row for row in rows if row["workload_id"] == workload}
        xs = list(range(len(methods)))
        ys = [to_float(subset[m]["speedup_over_no_opt"]) if m in subset else 0.0 for m in methods]
        ax.bar(xs, ys, color=[colors[m] for m in methods])
        ax.set_xticks(xs, methods, rotation=30, ha="right")
        ax.set_title(workload.replace("jetson_", "").replace("_", "\n"))
        ax.set_ylabel("Speedup over No-Opt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_direct_vs_augmented(summary_table_path: Path, out_path: Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(summary_table_path)
    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    direct = [to_float(row["llm_direct_metric"]) for row in rows]
    augmented = [to_float(row["llm_augmented_metric"]) for row in rows]
    hire = [to_float(row.get("hire_plan_metric", 0.0)) for row in rows]
    labels = [row["workload_id"].replace("jetson_", "") for row in rows]
    ax.scatter(direct, augmented, color="#1d3557", s=70)
    ax.scatter(direct, hire, color="#6a4c93", s=55, marker="^")
    for x, y, label in zip(direct, augmented, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8)
    min_v = min(direct + augmented + hire)
    max_v = max(direct + augmented + hire)
    ax.plot([min_v, max_v], [min_v, max_v], "--", color="#999999")
    ax.set_xlabel("LLM-Direct")
    ax.set_ylabel("LLM-Augmented / HiRE-Plan")
    ax.set_title("Direct vs Augmented / HiRE-Plan across Workloads")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_model_summary(model_table_path: Path, out_path: Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(model_table_path)
    model_names = sorted({row["model_name"] for row in rows})
    methods = ["best_single", "greedy", "llm_direct", "llm_augmented", "hire_plan"]
    color_map = {
        "best_single": "#2a9d8f",
        "greedy": "#e76f51",
        "llm_direct": "#457b9d",
        "llm_augmented": "#f4a261",
        "hire_plan": "#6a4c93",
    }
    width = 0.15
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    x_positions = list(range(len(model_names)))
    for idx, method in enumerate(methods):
        vals = []
        for model_name in model_names:
            match = next((row for row in rows if row["model_name"] == model_name and row["run_type"] == method), None)
            vals.append(to_float(match["mean_speedup_over_no_opt"]) if match else 0.0)
        xs = [x + (idx - 2.0) * width for x in x_positions]
        ax.bar(xs, vals, width=width, label=method, color=color_map[method])
    ax.set_xticks(x_positions, model_names)
    ax.set_ylabel("Mean Speedup over No-Opt")
    ax.set_title("Per-Model Mean Speedup")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_task_summary(task_table_path: Path, out_path: Path) -> None:
    if plt is None:
        save_empty(out_path, "matplotlib not installed")
        return
    rows = load_csv(task_table_path)
    task_names = sorted({row["task_type"] for row in rows})
    methods = ["best_single", "greedy", "llm_direct", "llm_augmented", "hire_plan"]
    color_map = {
        "best_single": "#2a9d8f",
        "greedy": "#e76f51",
        "llm_direct": "#457b9d",
        "llm_augmented": "#f4a261",
        "hire_plan": "#6a4c93",
    }
    width = 0.15
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    x_positions = list(range(len(task_names)))
    for idx, method in enumerate(methods):
        vals = []
        for task_name in task_names:
            match = next((row for row in rows if row["task_type"] == task_name and row["run_type"] == method), None)
            vals.append(to_float(match["mean_speedup_over_no_opt"]) if match else 0.0)
        xs = [x + (idx - 2.0) * width for x in x_positions]
        ax.bar(xs, vals, width=width, label=method, color=color_map[method])
    ax.set_xticks(x_positions, task_names)
    ax.set_ylabel("Mean Speedup over No-Opt")
    ax.set_title("Per-Task Mean Speedup")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot figures for the Jetson small benchmark.")
    parser.add_argument("--benchmark-dir", required=True)
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    tables_dir = benchmark_dir / "paper_tables"
    figures_dir = benchmark_dir / "paper_figures"
    plot_speedup_by_workload(tables_dir / "table_main_results.csv", figures_dir / "fig_speedup_by_workload.png")
    plot_direct_vs_augmented(tables_dir / "table_workload_summary.csv", figures_dir / "fig_llm_direct_vs_augmented.png")
    plot_model_summary(tables_dir / "table_model_summary.csv", figures_dir / "fig_model_mean_speedup.png")
    plot_task_summary(tables_dir / "table_task_summary.csv", figures_dir / "fig_task_mean_speedup.png")


if __name__ == "__main__":
    main()
