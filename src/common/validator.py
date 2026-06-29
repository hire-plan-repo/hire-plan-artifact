from __future__ import annotations

from src.common.schema import ActionSpec, HardwareProfile


def validate_action(action: str, action_specs: dict[str, ActionSpec], hardware: HardwareProfile) -> tuple[bool, str]:
    if action not in action_specs:
        return False, f"unknown action: {action}"
    spec = action_specs[action]
    for cap in spec.required_capabilities:
        if cap not in hardware.capabilities:
            return False, f"hardware missing capability: {cap}"
    return True, ""


def validate_sequence(sequence: list[str], action_specs: dict[str, ActionSpec], hardware: HardwareProfile, budget: int) -> tuple[bool, str]:
    if len(sequence) > budget:
        return False, "sequence exceeds budget"
    seen = set()
    for action in sequence:
        ok, msg = validate_action(action, action_specs, hardware)
        if not ok:
            return ok, msg
        if action in seen:
            return False, f"duplicate action: {action}"
        for prev in seen:
            if action in action_specs[prev].conflicts or prev in action_specs[action].conflicts:
                return False, f"conflict between {prev} and {action}"
        seen.add(action)
    return True, ""

