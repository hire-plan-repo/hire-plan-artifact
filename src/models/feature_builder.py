from __future__ import annotations


def build_features(
    workload,
    hardware,
    selected_actions: list[str],
    candidate_action: str,
    single_action_stats: dict | None = None,
    pair_stats: dict | None = None,
) -> dict:
    single_action_stats = single_action_stats or {}
    pair_stats = pair_stats or {}
    feat = {
        "prompt_len": workload.prompt_len,
        "gen_len": workload.gen_len,
        "batch_size": workload.batch_size,
        "selected_count": len(selected_actions),
        "candidate_action": candidate_action,
        "single_gain_prior": single_action_stats.get(candidate_action, 1.0),
    }
    for cap in hardware.capabilities:
        feat[f"cap_{cap}"] = 1
    feat["pair_bonus_sum"] = 0.0
    for action in selected_actions:
        key = tuple(sorted((action, candidate_action)))
        feat["pair_bonus_sum"] += pair_stats.get(key, 0.0)
    return feat
