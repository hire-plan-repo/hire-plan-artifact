from __future__ import annotations


class LLMOneShotPlanner:
    name = "llm_oneshot"

    def __init__(self, action_specs: dict, budget: int):
        self.actions = list(action_specs.keys())
        self.budget = budget

    def select_next_action(self, workload, hardware, state: dict):
        if len(state["selected_actions"]) >= self.budget:
            return None, {}
        preferred = []
        if workload.phase_type == "prefill":
            preferred = ["prefill_chunking_512", "kv_cache", "sdpa_attention", "static_padding_128"]
        else:
            preferred = ["sdpa_attention", "kv_cache", "static_padding_256", "inference_mode", "static_padding_128"]
        for action in preferred + self.actions:
            if action in hardware.capabilities and action not in state["selected_actions"]:
                return action, {"strategy": "llm_oneshot_mock"}
        return None, {}
