from __future__ import annotations

from statistics import median


def median_of(values: list[float]) -> float:
    return float(median(values)) if values else 0.0


def compute_speedup(baseline: float, optimized: float, higher_is_better: bool = True) -> float:
    if baseline <= 0 or optimized <= 0:
        return 0.0
    if higher_is_better:
        return optimized / baseline
    return baseline / optimized


def gain_over_best_single(best_single: float, final_value: float, higher_is_better: bool = True) -> float:
    if best_single <= 0 or final_value <= 0:
        return 0.0
    if higher_is_better:
        return (final_value - best_single) / best_single
    return (best_single - final_value) / best_single


def budget_efficiency(speedup: float, budget: int) -> float:
    return speedup / budget if budget > 0 else 0.0

