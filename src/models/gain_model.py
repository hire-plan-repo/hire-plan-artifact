from __future__ import annotations

import pickle


class GainModel:
    def __init__(self, priors: dict | None = None):
        self.priors = priors or {}

    def predict(self, workload_id: str, candidate_action: str, features: dict) -> tuple[float, float]:
        workload_priors = self.priors.get(workload_id, self.priors)
        base = workload_priors.get(candidate_action, 1.0)
        pair_bonus = features.get("pair_bonus_sum", 0.0)
        uncertainty = max(0.02, 0.12 - 0.02 * features.get("selected_count", 0))
        return base + pair_bonus, uncertainty

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.priors, f)

    @classmethod
    def load(cls, path: str) -> "GainModel":
        with open(path, "rb") as f:
            return cls(pickle.load(f))
