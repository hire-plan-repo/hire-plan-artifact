from __future__ import annotations

import pickle


class InteractionModel:
    def __init__(self, pair_synergy: dict | None = None):
        self.pair_synergy = pair_synergy or {}

    def predict(self, workload_id: str, selected_actions: list[str], candidate_action: str) -> float:
        workload_pairs = self.pair_synergy.get(workload_id, self.pair_synergy)
        score = 0.0
        for action in selected_actions:
            key = tuple(sorted((action, candidate_action)))
            score += workload_pairs.get(key, 0.0)
        return score

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.pair_synergy, f)

    @classmethod
    def load(cls, path: str) -> "InteractionModel":
        with open(path, "rb") as f:
            return cls(pickle.load(f))
