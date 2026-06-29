from __future__ import annotations

from pathlib import Path

from src.adapters.nvidia_adapter import NvidiaAdapter
from src.common.io_utils import load_json, load_jsonl
from src.common.schema import ActionSpec, HardwareProfile, WorkloadConfig


def load_workload(path: str) -> WorkloadConfig:
    return WorkloadConfig(**load_json(path))


def load_hardware(path: str) -> HardwareProfile:
    return HardwareProfile(**load_json(path))


def load_action_specs(path: str) -> dict[str, ActionSpec]:
    return {item["name"]: ActionSpec(**item) for item in load_json(path)}


def load_prompts(path: str) -> list[dict]:
    return load_jsonl(path)


def build_adapter(hardware: HardwareProfile):
    if hardware.vendor == "nvidia":
        return NvidiaAdapter(hardware)
    raise ValueError(f"unsupported vendor: {hardware.vendor}")


def list_json_files(dir_path: str) -> list[str]:
    return sorted(str(p) for p in Path(dir_path).glob("*.json"))


def list_jsonl_files(dir_path: str) -> list[str]:
    return sorted(str(p) for p in Path(dir_path).glob("*.jsonl"))

