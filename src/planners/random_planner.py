from __future__ import annotations

import random


class RandomPlanner:
    name = "random"

    def __init__(self, action_specs: dict, budget: int):
        self.actions = list(action_specs.keys())
        self.budget = budget

    def select_next_action(self, workload, hardware, state: dict):
        candidates = [a for a in self.actions if a not in state["selected_actions"] and a in hardware.capabilities]
        if not candidates or len(state["selected_actions"]) >= self.budget:
            return None, {}
        action = random.choice(candidates)
        return action, {"strategy": "random"}

