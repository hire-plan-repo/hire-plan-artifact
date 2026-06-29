from __future__ import annotations


class GreedyStaticPlanner:
    name = "greedy_static"

    def __init__(self, single_action_stats: dict, pair_stats: dict, budget: int):
        self.single_action_stats = single_action_stats
        self.pair_stats = pair_stats
        self.budget = budget

    def select_next_action(self, workload, hardware, state: dict):
        if len(state["selected_actions"]) >= self.budget:
            return None, {}
        workload_single = self.single_action_stats.get(workload.workload_id, {})
        workload_pair = self.pair_stats.get(workload.workload_id, {})
        best_action = None
        best_score = -1e9
        for action, prior in workload_single.items():
            if action in state["selected_actions"] or action not in hardware.capabilities:
                continue
            pair_bonus = 0.0
            for selected in state["selected_actions"]:
                pair_bonus += workload_pair.get(tuple(sorted((action, selected))), 0.0)
            score = prior + pair_bonus
            if score > best_score:
                best_action = action
                best_score = score
        return best_action, {"strategy": "greedy_static", "score": best_score}
