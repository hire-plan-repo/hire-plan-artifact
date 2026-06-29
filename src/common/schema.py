from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class WorkloadConfig:
    workload_id: str
    model_name: str
    phase_type: str
    batch_size: int
    prompt_len: int
    gen_len: int
    temperature: float
    top_p: float
    do_sample: bool
    primary_metric: str
    quality_check: str
    model_path: str | None = None
    pad_to_multiple_of: int | None = None


@dataclass
class HardwareProfile:
    hardware_id: str
    vendor: str
    device_count: int
    memory_gb: int
    capabilities: list[str]
    execution_mode: str = "mock"
    device: str = "cuda:0"
    ssh_host: str | None = None
    ssh_user: str | None = None
    ssh_port: int = 22
    remote_python: str = "python3"


@dataclass
class ActionSpec:
    name: str
    category: str
    required_capabilities: list[str]
    preconditions: list[str]
    conflicts: list[str]
    quality_risk: str


@dataclass
class RunResult:
    run_type: str
    hardware_id: str
    workload_id: str
    prompt_id: str
    actions: list[str] = field(default_factory=list)
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    decode_tps: float = 0.0
    peak_mem_mb: float = 0.0
    quality_ok: bool = True
    success: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeTrace:
    planner: str
    hardware_id: str
    workload_id: str
    budget: int
    sequence: list[str]
    best_sequence: list[str]
    best_step: int
    best_decode_tps: float
    best_ttft_ms: float
    trace: list[dict[str, Any]]
    final_speedup: float
    success: bool
    quality_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
