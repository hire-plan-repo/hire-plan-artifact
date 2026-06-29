from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.common.io_utils import load_json
from src.models.gain_model import GainModel
from src.models.interaction_model import InteractionModel
from src.planners.best_single_planner import BestSinglePlanner
from src.planners.greedy_static_planner import GreedyStaticPlanner
from src.planners.llm_augmented_oneshot_planner import LLMAugmentedOneShotPlanner
from src.planners.llm_oneshot_planner import LLMOneShotPlanner
from src.planners.random_planner import RandomPlanner
from src.planners.taco_closed_loop_planner import TacoClosedLoopPlanner
from src.runners.episode_runner import run_episode
from src.runners.utils import build_adapter, load_action_specs, load_hardware, load_prompts, load_workload


def load_single_stats(path: str) -> dict:
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stats = {}
    for row in rows:
        workload_id = row["workload_id"]
        stats.setdefault(workload_id, {})
        stats[workload_id][row["action"]] = float(row["median_decode_tps"])
    return stats


def load_pair_stats(path: str) -> dict:
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stats = {}
    for row in rows:
        workload_id = row["workload_id"]
        stats.setdefault(workload_id, {})
        stats[workload_id][tuple(sorted((row["action_a"], row["action_b"])))] = float(row["median_decode_tps"])
    return stats


def build_planner(name: str, action_specs: dict, planner_cfg: dict, single_stats: dict, pair_stats: dict, gain_model_path: str, interaction_model_path: str):
    budget = planner_cfg["budget"]
    if name == "random":
        return RandomPlanner(action_specs, budget)
    if name == "best_single":
        return BestSinglePlanner(single_stats)
    if name == "greedy_static":
        return GreedyStaticPlanner(single_stats, pair_stats, budget)
    if name == "llm_oneshot":
        return LLMOneShotPlanner(action_specs, budget)
    if name == "llm_augmented_oneshot":
        return LLMAugmentedOneShotPlanner(single_stats, budget)
    if name == "taco_closed_loop":
        gain_model = GainModel.load(gain_model_path)
        interaction_model = InteractionModel.load(interaction_model_path)
        return TacoClosedLoopPlanner(
            action_specs,
            gain_model,
            interaction_model,
            single_stats,
            pair_stats,
            budget,
            exploration_weight=planner_cfg["exploration_weight"],
            llm_prior_weight=planner_cfg["llm_prior_weight"],
            risk_penalty=planner_cfg["risk_penalty"],
            early_stop_threshold=planner_cfg.get("early_stop_threshold", 0.005),
        )
    raise ValueError(f"unknown planner: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--prompt-set", required=True)
    parser.add_argument("--action-catalog", default="configs/actions/action_catalog.json")
    parser.add_argument("--planner-config", default="configs/planners/default.json")
    parser.add_argument("--single-summary", default="outputs/single_action/summary.csv")
    parser.add_argument("--pair-summary", default="outputs/pair_action/summary.csv")
    parser.add_argument("--gain-model-path", default="outputs/checkpoints/gain_model.pkl")
    parser.add_argument("--interaction-model-path", default="outputs/checkpoints/interaction_model.pkl")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--raw-out")
    parser.add_argument("--summary-out")
    args = parser.parse_args()

    hardware = load_hardware(args.hardware)
    workload = load_workload(args.workload)
    prompts = load_prompts(args.prompt_set)
    action_specs = load_action_specs(args.action_catalog)
    planner_cfg = load_json(args.planner_config)
    if args.budget is not None:
        planner_cfg["budget"] = args.budget
    single_stats = load_single_stats(args.single_summary)
    pair_stats = load_pair_stats(args.pair_summary)
    planner = build_planner(
        args.planner,
        action_specs,
        planner_cfg,
        single_stats,
        pair_stats,
        args.gain_model_path,
        args.interaction_model_path,
    )
    adapter = build_adapter(hardware)
    run_episode(
        workload,
        hardware,
        prompts,
        adapter,
        planner,
        args.raw_out or f"outputs/planning/{args.planner}_raw.jsonl",
        args.summary_out or f"outputs/planning/{args.planner}_summary.csv",
        budget=planner_cfg["budget"],
    )


if __name__ == "__main__":
    main()
