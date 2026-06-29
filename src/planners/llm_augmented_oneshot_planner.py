from __future__ import annotations


class LLMAugmentedOneShotPlanner:
    name = "llm_augmented_oneshot"

    def __init__(self, single_action_stats: dict, budget: int):
        self.single_action_stats = single_action_stats
        self.budget = budget

    def select_next_action(self, workload, hardware, state: dict):
        if len(state["selected_actions"]) >= self.budget:
            return None, {}
        workload_stats = self.single_action_stats.get(workload.workload_id, {})
        legal = [(k, v) for k, v in workload_stats.items() if k in hardware.capabilities and k not in state["selected_actions"]]
        if not legal:
            return None, {}
        legal.sort(key=lambda x: x[1], reverse=True)
        return legal[0][0], {"strategy": "llm_augmented_mock", "prior": legal[0][1]}
