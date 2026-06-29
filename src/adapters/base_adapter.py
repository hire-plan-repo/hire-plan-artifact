from __future__ import annotations

from src.common.schema import HardwareProfile, WorkloadConfig


class BaseAdapter:
    def __init__(self, hardware: HardwareProfile):
        self.hardware = hardware
        self.active_actions: list[str] = []

    def load_model(self, workload: WorkloadConfig) -> dict:
        return {"model_name": workload.model_name, "loaded": True}

    def reset_model(self) -> None:
        self.active_actions = []

    def reset_runtime_state(self, model_ctx: dict) -> None:
        model_ctx["actions"] = []

    def supports(self, action_name: str) -> bool:
        return action_name in self.hardware.capabilities

    def apply_action(self, action_name: str, model_ctx: dict, workload: WorkloadConfig) -> None:
        if not self.supports(action_name):
            raise ValueError(f"unsupported action: {action_name}")
        if action_name not in self.active_actions:
            self.active_actions.append(action_name)

    def get_peak_memory_mb(self) -> float:
        return 0.0

    def get_runtime_info(self) -> dict:
        return {"mode": self.hardware.execution_mode}
