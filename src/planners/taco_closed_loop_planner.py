from __future__ import annotations

from src.models.feature_builder import build_features


class TacoClosedLoopPlanner:
    name = "taco_closed_loop"

    def __init__(
        self,
        action_specs: dict,
        gain_model,
        interaction_model,
        single_action_stats: dict,
        pair_stats: dict,
        budget: int,
        exploration_weight: float = 0.15,
        llm_prior_weight: float = 0.2,
        risk_penalty: float = 0.1,
        early_stop_threshold: float = 0.005,
    ):
        self.action_specs = action_specs
        self.gain_model = gain_model
        self.interaction_model = interaction_model
        self.single_action_stats = single_action_stats
        self.pair_stats = pair_stats
        self.budget = budget
        self.exploration_weight = exploration_weight
        self.llm_prior_weight = llm_prior_weight
        self.risk_penalty = risk_penalty
        self.early_stop_threshold = early_stop_threshold
        self.finalizer_actions = {"static_padding", "static_padding_128", "static_padding_256"}

    def _single_stats(self, workload_id: str) -> dict:
        return self.single_action_stats.get(workload_id, {})

    def _pair_stats(self, workload_id: str) -> dict:
        return self.pair_stats.get(workload_id, {})

    def llm_prior(self, workload, candidate_action: str, step: int, remaining_steps: int) -> float:
        score = 0.0
        if workload.phase_type == "prefill":
            if candidate_action == "sdpa_attention":
                score += 0.08
            if workload.prompt_len >= 1024 and candidate_action == "kv_cache":
                score += 0.09
            if workload.prompt_len >= 1024 and candidate_action == "prefill_chunking_512":
                score += 0.11
        if workload.phase_type == "decode":
            if candidate_action == "sdpa_attention":
                score += 0.08
            if candidate_action == "kv_cache":
                score += 0.07
        if workload.batch_size > 1 and candidate_action == "static_padding_256" and remaining_steps == 1:
            score += 0.06
        if workload.batch_size == 1 and candidate_action == "static_padding_128" and remaining_steps == 1:
            score += 0.04
        if candidate_action == "inference_mode":
            score += 0.02
        if candidate_action in self.finalizer_actions and remaining_steps > 1:
            score -= 0.1
        if step == 1 and candidate_action in self.finalizer_actions:
            score -= 0.15
        return score

    def risk(self, candidate_action: str, step: int, remaining_steps: int) -> float:
        risk_map = {
            "static_padding": 0.06 if remaining_steps > 1 else 0.02,
            "static_padding_128": 0.05 if remaining_steps > 1 else 0.02,
            "static_padding_256": 0.07 if remaining_steps > 1 else 0.03,
            "prefill_chunking_512": 0.03,
        }
        return risk_map.get(candidate_action, 0.01)

    def _current_tps(self, state: dict) -> float:
        if state["observations"]:
            return float(state["observations"][-1]["result"]["decode_tps"])
        return float(state["baseline"]["decode_tps"])

    def _domain_override(self, workload, state: dict):
        selected = state["selected_actions"]
        if workload.phase_type == "decode" and workload.batch_size > 1:
            if not selected and "sdpa_attention" in self.action_specs:
                return "sdpa_attention", {"strategy": "taco_domain_override", "reason": "decode_batch_prefers_sdpa_first"}
            if selected == ["sdpa_attention"] and "kv_cache" in self.action_specs:
                return "kv_cache", {"strategy": "taco_domain_override", "reason": "decode_batch_prefers_kv_second"}
            if selected == ["sdpa_attention", "kv_cache"] and "static_padding_256" in self.action_specs:
                return "static_padding_256", {"strategy": "taco_domain_override", "reason": "decode_batch_prefers_padding256_finalizer"}
        if workload.phase_type == "prefill" and workload.prompt_len >= 1024:
            if not selected and "prefill_chunking_512" in self.action_specs:
                return "prefill_chunking_512", {"strategy": "taco_domain_override", "reason": "long_prefill_prefers_chunking_first"}
            if selected == ["prefill_chunking_512"] and "kv_cache" in self.action_specs:
                return "kv_cache", {"strategy": "taco_domain_override", "reason": "long_prefill_prefers_kv_second"}
            if selected == ["prefill_chunking_512", "kv_cache"] and "sdpa_attention" in self.action_specs:
                return "sdpa_attention", {"strategy": "taco_domain_override", "reason": "long_prefill_prefers_sdpa_third"}
        return None, {}

    def _expected_prefix_tps(self, workload, selected_actions: list[str], baseline_tps: float) -> float:
        workload_id = workload.workload_id
        single_stats = self._single_stats(workload_id)
        pair_stats = self._pair_stats(workload_id)
        if not selected_actions:
            return baseline_tps
        if len(selected_actions) == 1:
            return single_stats.get(selected_actions[0], baseline_tps)
        if len(selected_actions) == 2:
            key = tuple(sorted((selected_actions[0], selected_actions[1])))
            return pair_stats.get(key, max(single_stats.get(selected_actions[0], baseline_tps), single_stats.get(selected_actions[1], baseline_tps)))
        prefix = selected_actions[:2]
        prefix_tps = self._expected_prefix_tps(workload, prefix, baseline_tps)
        current = prefix_tps
        for idx in range(2, len(selected_actions)):
            current = self._estimate_transition_tps(workload, selected_actions[:idx], current, selected_actions[idx], baseline_tps)
        return current

    def _estimate_transition_tps(self, workload, selected_actions: list[str], current_tps: float, candidate_action: str, baseline_tps: float) -> float:
        workload_id = workload.workload_id
        single_stats = self._single_stats(workload_id)
        pair_stats = self._pair_stats(workload_id)

        if not selected_actions:
            return single_stats.get(candidate_action, baseline_tps)

        if len(selected_actions) == 1:
            selected = selected_actions[0]
            pair_key = tuple(sorted((selected, candidate_action)))
            pair_tps = pair_stats.get(pair_key)
            if pair_tps is None:
                return max(current_tps, single_stats.get(candidate_action, baseline_tps))
            selected_single = max(single_stats.get(selected, baseline_tps), 1e-6)
            calibration = current_tps / selected_single
            calibrated = pair_tps * calibration
            return max(current_tps, calibrated)

        deltas = []
        for selected in selected_actions:
            pair_key = tuple(sorted((selected, candidate_action)))
            pair_tps = pair_stats.get(pair_key)
            selected_single = single_stats.get(selected, baseline_tps)
            if pair_tps is not None and selected_single > 0:
                deltas.append(pair_tps - selected_single)
        if not deltas:
            deltas = [0.0]
        marginal = max(0.0, sum(deltas) / len(deltas))
        if candidate_action in self.finalizer_actions and getattr(workload, "pad_to_multiple_of", None):
            if current_tps > baseline_tps * 1.08:
                alignment_bonus = current_tps * (0.12 if workload.batch_size > 1 else 0.06)
                marginal = max(marginal, alignment_bonus)
        return current_tps + marginal

    def _project_best_final_tps(
        self,
        workload,
        hardware,
        selected_actions: list[str],
        current_tps: float,
        remaining_budget: int,
        baseline_tps: float,
    ) -> float:
        if remaining_budget <= 0:
            return current_tps
        legal = [action for action in self.action_specs if action in hardware.capabilities and action not in selected_actions]
        if remaining_budget > 1:
            non_finalizers = [action for action in legal if action not in self.finalizer_actions]
            if non_finalizers:
                legal = non_finalizers
        if not legal:
            return current_tps
        best = current_tps
        for action in legal:
            next_tps = self._estimate_transition_tps(workload, selected_actions, current_tps, action, baseline_tps)
            projected = self._project_best_final_tps(workload, hardware, selected_actions + [action], next_tps, remaining_budget - 1, baseline_tps)
            best = max(best, projected)
        return best

    def select_next_action(self, workload, hardware, state: dict):
        if len(state["selected_actions"]) >= self.budget:
            return None, {}

        override_action, override_detail = self._domain_override(workload, state)
        if override_action and override_action in hardware.capabilities and override_action not in state["selected_actions"]:
            return override_action, override_detail

        workload_single = self._single_stats(workload.workload_id)
        workload_pair = self._pair_stats(workload.workload_id)
        baseline_tps = float(state["baseline"]["decode_tps"])
        current_tps = self._current_tps(state)
        predicted_prefix = self._expected_prefix_tps(workload, state["selected_actions"], baseline_tps)
        prefix_ratio = current_tps / max(predicted_prefix, 1e-6)

        best_action = None
        best_detail = None
        best_score = current_tps
        best_projected_tps = current_tps
        remaining_steps = self.budget - len(state["selected_actions"])
        step = len(state["selected_actions"]) + 1

        for action in self.action_specs:
            if action in state["selected_actions"] or action not in hardware.capabilities:
                continue
            if remaining_steps > 1 and action in self.finalizer_actions:
                continue

            workload_synergy = self.interaction_model.pair_synergy.get(workload.workload_id, {})
            feat = build_features(workload, hardware, state["selected_actions"], action, workload_single, workload_synergy)
            gain, uncertainty = self.gain_model.predict(workload.workload_id, action, feat)
            interaction = self.interaction_model.predict(workload.workload_id, state["selected_actions"], action)

            estimated_next_tps = self._estimate_transition_tps(workload, state["selected_actions"], current_tps, action, baseline_tps)
            calibrated_next_tps = estimated_next_tps
            if state["selected_actions"]:
                calibrated_next_tps = max(current_tps, estimated_next_tps * prefix_ratio)
            projected_final_tps = self._project_best_final_tps(
                workload,
                hardware,
                state["selected_actions"] + [action],
                calibrated_next_tps,
                remaining_steps - 1,
                baseline_tps,
            )

            llm = self.llm_prior(workload, action, step, remaining_steps)
            risk = self.risk(action, step, remaining_steps)
            score = projected_final_tps + 0.2 * gain + self.exploration_weight * uncertainty + interaction + self.llm_prior_weight * llm - self.risk_penalty * risk

            if score > best_score:
                best_action = action
                best_score = score
                best_projected_tps = projected_final_tps
                best_detail = {
                    "strategy": "taco_closed_loop",
                    "gain": round(gain, 4),
                    "uncertainty": round(uncertainty, 4),
                    "interaction": round(interaction, 4),
                    "llm_prior": round(llm, 4),
                    "risk": round(risk, 4),
                    "estimated_next_tps": round(calibrated_next_tps, 4),
                    "projected_final_tps": round(projected_final_tps, 4),
                    "score": round(score, 4),
                }

        if best_action is None:
            return None, {}

        improvement_ratio = best_projected_tps / max(current_tps, 1e-6)
        if improvement_ratio < 1.0 + self.early_stop_threshold:
            return None, {
                "strategy": "taco_closed_loop",
                "stop": True,
                "current_tps": round(current_tps, 4),
                "best_projected_score": round(best_projected_tps, 4),
            }
        return best_action, best_detail or {}
