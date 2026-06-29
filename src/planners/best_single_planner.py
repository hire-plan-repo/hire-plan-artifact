from __future__ import annotations


class BestSinglePlanner:
    name = "best_single"

    def __init__(self, single_action_stats: dict):
        self.single_action_stats = single_action_stats

    def select_next_action(self, workload, hardware, state: dict):
        if state["selected_actions"]:
            return None, {}
        workload_stats = self.single_action_stats.get(workload.workload_id, {})
        legal = {k: v for k, v in workload_stats.items() if k in hardware.capabilities}
        if not legal:
            return None, {}
        best = max(legal.items(), key=lambda x: x[1])[0]
        return best, {"strategy": "best_single", "prior": legal[best]}
