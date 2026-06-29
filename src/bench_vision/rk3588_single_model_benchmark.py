from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import xml.etree.ElementTree as ET
import os
import random
import re
import shutil
import ssl
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: dict | list) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str | Path, row: dict) -> None:
    ensure_parent(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: str | Path, rows: list[dict]) -> None:
    ensure_parent(path)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def primary_metric_name(workload: dict) -> str:
    return "offline_fps" if workload.get("scenario") == "offline" else "single_fps"


def latency_metric_name(workload: dict) -> str:
    return "offline_p99_ms" if workload.get("scenario") == "offline" else "single_p90_ms"


TASK_FAMILY_ALIASES = {
    "classification": {
        "classification",
        "image_classification",
        "cnn_classification",
        "vision_transformer_classification",
        "hybrid_vit_classification",
    },
    "segmentation": {
        "segmentation",
        "semantic_segmentation",
        "scene_parsing",
        "binary_segmentation",
        "lightweight_segmentation",
        "urban_scene_parsing",
    },
    "detection": {
        "detection",
        "object_detection",
        "transformer_detection",
        "anchor_based_detection",
    },
}


def normalize_task_family(task_value: str | None) -> str:
    text = str(task_value or "").strip().lower()
    if not text:
        return "unknown"
    for family, aliases in TASK_FAMILY_ALIASES.items():
        if text in aliases:
            return family
    if text.endswith("classification"):
        return "classification"
    if text.endswith("segmentation") or "parsing" in text:
        return "segmentation"
    if text.endswith("detection"):
        return "detection"
    return text


def task_family(workload: dict) -> str:
    explicit_family = workload.get("task_family")
    if explicit_family:
        return normalize_task_family(explicit_family)
    return normalize_task_family(workload.get("task_type"))


def task_type_label(workload: dict) -> str:
    value = str(workload.get("task_type", "")).strip()
    if value:
        return value
    return task_family(workload)


def task_subtype_label(workload: dict) -> str:
    value = str(workload.get("task_subtype", "")).strip()
    return value


def is_classification_task(workload: dict) -> bool:
    return task_family(workload) == "classification"


def is_segmentation_task(workload: dict) -> bool:
    return task_family(workload) == "segmentation"


def is_detection_task(workload: dict) -> bool:
    return task_family(workload) == "detection"


def effective_budget_limit(budget: int, num_actions: int) -> int:
    if budget <= 0:
        return max(num_actions, 0)
    return max(min(budget, num_actions), 0)


def clip_sequence_to_budget(sequence: list[str], budget: int) -> list[str]:
    if budget <= 0:
        return list(sequence)
    return list(sequence[:budget])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (len(sorted_vals) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[low])
    ratio = rank - low
    return float(sorted_vals[low] * (1 - ratio) + sorted_vals[high] * ratio)


def iqr(values: list[float]) -> float:
    return percentile(values, 0.75) - percentile(values, 0.25)


@dataclass
class ActionSpec:
    action_id: str
    category: str
    forbidden_scenarios: list[str]
    conflicts: list[str]
    quality_risk: str = "low"


@dataclass
class ExecutionState:
    applied_actions: list[str] = field(default_factory=list)
    transition_log: list[dict] = field(default_factory=list)
    provider_mode: str = "ort_cpu"
    graph_optimization_level: str = "basic"
    enable_mem_pattern: bool = False
    enable_cpu_mem_arena: bool = False
    buffer_strategy: str = "none"
    use_io_binding: bool = False
    sequential_mode: bool = False
    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None
    cudnn_conv_use_max_workspace: bool = False
    workspace_profile: str = "default"


class RKNNLiteSession:
    def __init__(self, workload: dict):
        from rknnlite.api import RKNNLite

        self.workload = workload
        self.model_path = str(workload["model_path"])
        self.session = RKNNLite(verbose=False)
        ret = self.session.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f"RKNNLite.load_rknn failed: ret={ret} model={self.model_path}")
        ret = self.session.init_runtime()
        if ret != 0:
            raise RuntimeError(f"RKNNLite.init_runtime failed: ret={ret} model={self.model_path}")

    def run(self, output_names: list[str], data: dict):
        del output_names
        if isinstance(data, (list, tuple)):
            ordered_inputs = list(data)
            return self.session.inference(
                inputs=ordered_inputs,
                data_type=self._inference_data_types(ordered_inputs),
                data_format=self._inference_data_format(ordered_inputs),
            )
        if not isinstance(data, dict):
            raise RuntimeError(f"RKNNLite expects dict/list/tuple inputs, got: {type(data).__name__}")

        input_names: list[str] = []
        primary_input = self.workload.get("input_name")
        if primary_input:
            input_names.append(primary_input)
        for aux in self.workload.get("aux_inputs", []):
            aux_name = aux.get("name")
            if aux_name:
                input_names.append(aux_name)

        if not input_names:
            input_names = list(data.keys())

        # Preserve the workload-declared order. This avoids silent shape/input
        # mismatches when the caller passes a dict that was constructed in a
        # different order than RKNN expects.
        missing = [name for name in input_names if name not in data]
        if missing:
            raise RuntimeError(
                f"RKNNLite input feed missing required inputs: missing={missing} available={list(data.keys())}"
            )

        ordered_inputs = [data[name] for name in input_names]
        return self.session.inference(
            inputs=ordered_inputs,
            data_type=self._inference_data_types(ordered_inputs, input_names),
            data_format=self._inference_data_format(ordered_inputs),
        )

    def _normalize_dtype(self, dtype_name: str | None) -> str:
        normalized = str(dtype_name or "float32").lower()
        if normalized in {"float32", "float16", "uint8", "int8", "int16", "int64"}:
            return normalized
        return "float32"

    def _declared_input_dtypes(self, input_names: list[str]) -> list[str]:
        declared = {}
        primary_input = self.workload.get("input_name")
        if primary_input:
            declared[primary_input] = self._normalize_dtype(self.workload.get("input_dtype", "float32"))
        for aux in self.workload.get("aux_inputs", []):
            aux_name = aux.get("name")
            if aux_name:
                declared[aux_name] = self._normalize_dtype(aux.get("dtype", "float32"))
        return [declared.get(name, "float32") for name in input_names]

    def _inference_data_types(self, ordered_inputs: list, input_names: list[str] | None = None):
        if not ordered_inputs:
            return None
        if input_names and len(input_names) == len(ordered_inputs):
            dtypes = self._declared_input_dtypes(input_names)
        else:
            dtypes = [self._normalize_dtype(getattr(getattr(value, "dtype", None), "name", None)) for value in ordered_inputs]
        if len(dtypes) == 1:
            return dtypes[0]
        return dtypes

    def _inference_data_format(self, ordered_inputs: list) -> str | None:
        if not ordered_inputs:
            return None
        primary = ordered_inputs[0]
        ndim = getattr(primary, "ndim", None)
        if ndim != 4:
            return None
        layout = str(self.workload.get("input_layout", "NCHW")).lower()
        if layout in {"nchw", "nhwc"}:
            return layout
        return "nchw"

    def release(self) -> None:
        try:
            self.session.release()
        except Exception:
            pass


class LLMPlanner:
    def __init__(
        self,
        planner_mode: str,
        budget: int,
        model_name: str,
        api_base: str | None = None,
        api_key: str | None = None,
        request_timeout_s: int = 300,
        max_retries: int = 4,
        retry_backoff_s: float = 15.0,
        connect_timeout_s: int = 30,
    ):
        self.planner_mode = planner_mode
        self.budget = budget
        self.model_name = model_name
        self.api_base = api_base or "https://api.openai.com/v1/responses"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.request_timeout_s = max(int(request_timeout_s), 1)
        self.max_retries = max(int(max_retries), 1)
        self.retry_backoff_s = max(float(retry_backoff_s), 0.0)
        self.connect_timeout_s = max(min(int(connect_timeout_s), self.request_timeout_s), 1)

    def plan(
        self,
        workload: dict,
        hardware: dict,
        actions: list[dict],
        baseline_row: dict,
        single_rows: list[dict],
        pair_rows: list[dict] | None = None,
        action_specs: dict[str, ActionSpec] | None = None,
    ) -> dict:
        if self.planner_mode == "mock_direct":
            return {
                "sequence": self._mock_direct(workload, actions),
                "reason": "mock direct planner for local debugging",
                "planner_tokens": 0,
                "planner_latency_ms": 0.0,
            }
        if self.planner_mode == "mock_augmented":
            return {
                "sequence": self._mock_augmented(workload, actions, single_rows),
                "reason": "mock augmented planner for local debugging",
                "planner_tokens": 0,
                "planner_latency_ms": 0.0,
            }
        if self.planner_mode == "openai_hire_plan":
            return self._plan_hire(workload, hardware, actions, baseline_row, single_rows, pair_rows or [], action_specs or {})
        if self.planner_mode not in {"openai_direct", "openai_augmented"}:
            raise ValueError(f"unknown planner_mode: {self.planner_mode}")
        return self._call_openai(workload, hardware, actions, baseline_row, single_rows)

    def _mock_direct(self, workload: dict, actions: list[dict]) -> list[str]:
        order = [
            "operator_fusion",
            "mixed_precision",
            "memory_reuse",
            "workspace_expansion",
            "single_stream_tuning",
            "buffer_optimization",
            "small_channel_opt",
            "provider_stability_guard",
            "aggressive_fp16_calib",
            "det_postprocess_tuning",
        ]
        if "squeezenet" in workload["model_name"].lower() or "mobilenet" in workload["model_name"].lower():
            order = [
                "small_channel_opt",
                "operator_fusion",
                "mixed_precision",
                "memory_reuse",
                "workspace_expansion",
                "buffer_optimization",
                "single_stream_tuning",
                "provider_stability_guard",
            ]
        legal = {a["action_id"] for a in actions}
        sequence = [a for a in order if a in legal]
        return clip_sequence_to_budget(sequence, self.budget)

    def _mock_augmented(self, workload: dict, actions: list[dict], single_rows: list[dict]) -> list[str]:
        legal = {a["action_id"] for a in actions}
        metric_name = primary_metric_name(workload)
        ranked = sorted(single_rows, key=lambda r: r[metric_name], reverse=True)
        sequence = []
        for row in ranked:
            action = row["action"]
            if action in legal and action not in sequence:
                sequence.append(action)
            if self.budget > 0 and len(sequence) >= self.budget:
                break
        return sequence

    def _call_openai(self, workload: dict, hardware: dict, actions: list[dict], baseline_row: dict, single_rows: list[dict]) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for openai_direct/openai_augmented/openai_hire_plan planner modes")
        prompt = self._build_prompt(workload, hardware, actions, baseline_row, single_rows)
        if self.api_base.rstrip("/").endswith("/chat/completions"):
            return self._call_chat_completions(prompt)
        schema = {
            "name": "optimization_sequence",
            "schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": max(len(actions), 0) if self.budget <= 0 else self.budget,
                    },
                    "reason": {"type": "string"},
                },
                "required": ["sequence", "reason"],
                "additionalProperties": False,
            },
        }
        payload = {
            "model": self.model_name,
            "input": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "You are a model deployment optimization planner. Return only valid JSON following the supplied schema.",
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                },
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema["name"],
                    "schema": schema["schema"],
                    "strict": True,
                }
            },
        }
        response, latency_ms = self._post_json_with_retries(payload, "OpenAI request failed")
        if "error" in response:
            raise RuntimeError(f"OpenAI-compatible API error: {response['error']}")
        output_text = self._extract_response_text(response)
        data = json.loads(output_text)
        return {
            "sequence": data["sequence"],
            "reason": data["reason"],
            "planner_tokens": response.get("usage", {}).get("total_tokens", 0),
            "planner_latency_ms": round(latency_ms, 4),
            "raw_response_id": response.get("id", ""),
        }

    def _plan_hire(
        self,
        workload: dict,
        hardware: dict,
        actions: list[dict],
        baseline_row: dict,
        single_rows: list[dict],
        pair_rows: list[dict],
        action_specs: dict[str, ActionSpec],
    ) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for openai_hire_plan planner mode")

        t0 = time.perf_counter()
        single_safe = [
            row
            for row in single_rows
            if float(row.get("legal_rate", 0.0)) >= 1.0
            and float(row.get("execution_success_rate", 0.0)) >= 1.0
            and float(row.get("quality_pass_rate", 0.0)) >= 1.0
        ]
        pair_safe = [
            row
            for row in pair_rows
            if float(row.get("legal_rate", 0.0)) >= 1.0
            and float(row.get("execution_success_rate", 0.0)) >= 1.0
            and float(row.get("quality_pass_rate", 0.0)) >= 1.0
        ]
        metric_name = primary_metric_name(workload)
        ranked_single = sorted(single_safe, key=lambda r: float(r.get(metric_name, 0.0)), reverse=True)
        ranked_pair = sorted(pair_safe, key=lambda r: float(r.get(metric_name, 0.0)), reverse=True)
        best_single_metric = float(ranked_single[0].get(metric_name, 0.0)) if ranked_single else 0.0
        second_single_metric = float(ranked_single[1].get(metric_name, 0.0)) if len(ranked_single) > 1 else best_single_metric
        best_pair_metric = float(ranked_pair[0].get(metric_name, 0.0)) if ranked_pair else 0.0
        single_margin = 0.0 if second_single_metric <= 0 else (best_single_metric - second_single_metric) / second_single_metric
        pair_gain = 0.0 if best_single_metric <= 0 else (best_pair_metric - best_single_metric) / best_single_metric

        prompt = self._build_hire_prompt(
            workload=workload,
            hardware=hardware,
            actions=actions,
            baseline_row=baseline_row,
            single_rows=ranked_single,
            pair_rows=ranked_pair,
            single_margin=single_margin,
            pair_gain=pair_gain,
        )
        hire_response = self._call_hire_controller(prompt)
        policy = hire_response.get("policy_name", "single_action_dominant")
        preferred_actions = hire_response.get("preferred_actions", [])
        risk_avoidance = hire_response.get("risk_avoidance", [])

        candidate = self._select_hire_candidate(
            workload=workload,
            actions=actions,
            action_specs=action_specs,
            ranked_single=ranked_single,
            ranked_pair=ranked_pair,
            policy_name=policy,
            preferred_actions=preferred_actions,
            risk_avoidance=risk_avoidance,
            pair_gain=pair_gain,
        )
        sequence = clip_sequence_to_budget(candidate["sequence"], self.budget)
        legal, legal_msg = legal_sequence(sequence, workload, action_specs, self.budget)
        if not legal and ranked_single:
            sequence = [ranked_single[0]["action"]]
            legal, legal_msg = legal_sequence(sequence, workload, action_specs, self.budget)
            candidate["feedback_trace"].append(f"fallback_after_illegal:{legal_msg}")

        planner_latency_ms = (time.perf_counter() - t0) * 1000.0
        reason = json.dumps(
            {
                "policy_name": policy,
                "controller_reason": hire_response.get("reason", ""),
                "preferred_actions": preferred_actions,
                "risk_avoidance": risk_avoidance,
                "feedback_trace": candidate["feedback_trace"],
                "candidate_source": candidate["source"],
            },
            ensure_ascii=False,
        )
        return {
            "sequence": sequence,
            "reason": reason,
            "planner_tokens": hire_response.get("planner_tokens", 0),
            "planner_latency_ms": round(planner_latency_ms, 4),
            "raw_response_id": hire_response.get("raw_response_id", ""),
            "policy_name": policy,
            "feedback_trace": candidate["feedback_trace"],
            "candidate_source": candidate["source"],
        }

    def _call_hire_controller(self, prompt: str) -> dict:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "你是异构部署优化的高层策略控制器。只返回合法 JSON。"},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        response, latency_ms = self._post_json_with_retries(payload, "OpenAI-compatible hire-plan chat request failed")
        if "error" in response:
            raise RuntimeError(f"OpenAI-compatible API error: {response['error']}")
        choices = response.get("choices", [])
        if not choices:
            raise RuntimeError(f"chat completions returned no choices: {response}")
        content = choices[0].get("message", {}).get("content", "")
        data = self._parse_json_from_text(content)
        usage = response.get("usage", {})
        return {
            "policy_name": data.get("policy_name", "single_action_dominant"),
            "preferred_actions": data.get("preferred_actions", []),
            "risk_avoidance": data.get("risk_avoidance", []),
            "reason": data.get("reason", ""),
            "planner_tokens": usage.get("total_tokens", 0),
            "planner_latency_ms": round(latency_ms, 4),
            "raw_response_id": response.get("id", ""),
        }

    def _build_hire_prompt(
        self,
        workload: dict,
        hardware: dict,
        actions: list[dict],
        baseline_row: dict,
        single_rows: list[dict],
        pair_rows: list[dict],
        single_margin: float,
        pair_gain: float,
    ) -> str:
        def as_float(row: dict, key: str) -> float:
            value = row.get(key, 0.0)
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        metric_name = primary_metric_name(workload)
        latency_name = latency_metric_name(workload)
        action_lines = [
            f"- {action['action_id']}: {action['display_name_zh']}; category={action['category']}; forbidden_scenarios={action.get('forbidden_scenarios', [])}; quality_risk={action.get('quality_risk', 'low')}"
            for action in actions
        ]
        top_single_lines = [
            f"- {row['action']}: {metric_name}={as_float(row, metric_name):.4f}, {latency_name}={as_float(row, latency_name):.4f}, power_w={as_float(row, 'power_w'):.4f}, accuracy_drop_pct={as_float(row, 'accuracy_drop_pct'):.4f}"
            for row in single_rows[:5]
        ]
        top_pair_lines = [
            f"- [{row['action_a']}, {row['action_b']}]: {metric_name}={as_float(row, metric_name):.4f}, {latency_name}={as_float(row, latency_name):.4f}, power_w={as_float(row, 'power_w'):.4f}, accuracy_drop_pct={as_float(row, 'accuracy_drop_pct'):.4f}"
            for row in pair_rows[:5]
        ]
        risk_findings = [
            "- detection + offline 场景中，det_postprocess_tuning 作为后续动作时存在执行失败风险。",
            "- segmentation 场景中，aggressive_fp16_calib 若无 provider_stability_guard 保护，存在执行失败与质量风险。",
            "- offline 且 batch 较大时，workspace_expansion 与 buffer_optimization 组合存在内存压力风险。",
            "- 若 pair 相比最优单动作收益很小，应优先选择更短、更稳的序列。",
        ]
        prompt = [
            "你是 HiRE-Plan 的高层策略控制器，不直接输出最终底层长序列，而是先做高层规划。",
            f"预算 K={self.budget}。最终序列长度不应超过 {self.budget}。",
            "请先判断这个 workload 更适合哪类策略：single_action_dominant / pair_refinement / offline_memory_aware_pair / segmentation_safe_pair / offline_detection_risk_aware。",
            "",
            f"硬件: {hardware['board_name']} / {hardware['accelerator_type']} / runtime={hardware['runtime_toolchain']}",
            (
                f"工作负载: model={workload['model_name']}, task_family={task_family(workload)}, "
                f"task_type={task_type_label(workload)}, task_subtype={task_subtype_label(workload) or 'none'}, "
                f"scenario={workload['scenario']}, batch={workload['batch_size']}, input_shape={workload['input_shape']}"
            ),
            f"目标指标: {workload['primary_metric']}, 精度约束: {workload['accuracy_metric']} 损失不超过 {workload['accuracy_budget_pct']}%",
            "",
            "可选动作:",
            *action_lines,
            "",
            f"baseline: {metric_name}={as_float(baseline_row, metric_name):.4f}, {latency_name}={as_float(baseline_row, latency_name):.4f}, power_w={as_float(baseline_row, 'power_w'):.4f}, {workload['accuracy_metric']}={as_float(baseline_row, 'accuracy_value'):.4f}",
            "",
            f"单动作证据摘要: best-vs-second margin={single_margin:.4f}",
            *top_single_lines,
            "",
            f"双动作证据摘要: best-pair gain over best-single={pair_gain:.4f}",
            *top_pair_lines,
            "",
            "已知风险 findings:",
            *risk_findings,
            "",
            "请只返回 JSON，格式如下：",
            '{"policy_name":"single_action_dominant","preferred_actions":["mixed_precision","memory_reuse"],"risk_avoidance":["det_postprocess_tuning"],"reason":"..."}',
        ]
        return "\n".join(prompt)

    def _select_hire_candidate(
        self,
        workload: dict,
        actions: list[dict],
        action_specs: dict[str, ActionSpec],
        ranked_single: list[dict],
        ranked_pair: list[dict],
        policy_name: str,
        preferred_actions: list[str],
        risk_avoidance: list[str],
        pair_gain: float,
    ) -> dict:
        legal_ids = {a["action_id"] for a in actions}
        preferred = [a for a in preferred_actions if a in legal_ids]
        avoid = set(a for a in risk_avoidance if a in legal_ids)
        feedback_trace: list[str] = []

        def is_known_risky(seq: list[str]) -> list[str]:
            flags = []
            if "aggressive_fp16_calib" in seq and is_segmentation_task(workload) and "provider_stability_guard" not in seq:
                flags.append("segmentation_fp16_instability")
            if "det_postprocess_tuning" in seq and is_detection_task(workload) and workload["scenario"] == "offline":
                flags.append("offline_detection_postprocess_failure")
            if (
                "workspace_expansion" in seq
                and "buffer_optimization" in seq
                and workload["scenario"] == "offline"
                and workload["batch_size"] >= 8
            ):
                flags.append("offline_workspace_buffer_pressure")
            if "aggressive_fp16_calib" in seq and "small_channel_opt" in seq:
                flags.append("fp16_small_channel_conflict")
            return flags

        if not ranked_single:
            return {"sequence": [], "source": "empty", "feedback_trace": ["no_ranked_single"]}

        best_single = ranked_single[0]
        best_single_seq = [best_single["action"]]
        chosen = {"sequence": best_single_seq, "source": "best_single", "feedback_trace": feedback_trace}

        pair_candidates = []
        for row in ranked_pair:
            seq = [row["action_a"], row["action_b"]]
            if any(a in avoid for a in seq):
                continue
            if preferred and not any(a in preferred for a in seq):
                continue
            legal, _ = legal_sequence(seq, workload, action_specs, self.budget)
            if not legal:
                continue
            flags = is_known_risky(seq)
            if flags:
                continue
            pair_candidates.append({"sequence": seq, "metric": float(row[primary_metric_name(workload)]), "row": row})
        if not pair_candidates:
            for row in ranked_pair:
                seq = [row["action_a"], row["action_b"]]
                legal, _ = legal_sequence(seq, workload, action_specs, self.budget)
                if not legal:
                    continue
                flags = is_known_risky(seq)
                if flags:
                    continue
                pair_candidates.append({"sequence": seq, "metric": float(row[primary_metric_name(workload)]), "row": row})

        high_conf_policies = {"pair_refinement", "offline_memory_aware_pair", "segmentation_safe_pair"}
        if pair_candidates and policy_name in high_conf_policies:
            best_pair = pair_candidates[0]
            min_gain = 0.01 if policy_name != "pair_refinement" else 0.005
            if pair_gain >= min_gain:
                chosen = {"sequence": best_pair["sequence"], "source": f"pair:{policy_name}", "feedback_trace": feedback_trace}
            else:
                feedback_trace.append(f"pair_gain_too_small<{min_gain:.3f}")
        elif policy_name == "offline_detection_risk_aware":
            feedback_trace.append("prefer_short_safe_sequence_for_offline_detection")
        elif policy_name == "single_action_dominant":
            feedback_trace.append("policy_prefers_single_action")

        chosen_seq = [a for a in chosen["sequence"] if a not in avoid]
        if not chosen_seq:
            chosen_seq = best_single_seq
            feedback_trace.append("fallback_after_risk_avoidance")
        flags = is_known_risky(chosen_seq)
        if flags:
            feedback_trace.extend(flags)
            chosen_seq = best_single_seq
            feedback_trace.append("fallback_after_known_risk")
        if len(chosen_seq) >= 2 and pair_gain < 0.003:
            chosen_seq = best_single_seq
            feedback_trace.append("fallback_after_marginal_pair_gain")
        chosen["sequence"] = chosen_seq
        chosen["feedback_trace"] = feedback_trace
        return chosen

    def _call_chat_completions(self, prompt: str) -> dict:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a model deployment optimization planner. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        response, latency_ms = self._post_json_with_retries(payload, "OpenAI-compatible chat request failed")
        if "error" in response:
            raise RuntimeError(f"OpenAI-compatible API error: {response['error']}")
        choices = response.get("choices", [])
        if not choices:
            raise RuntimeError(f"chat completions returned no choices: {response}")
        content = choices[0].get("message", {}).get("content", "")
        data = self._parse_json_from_text(content)
        usage = response.get("usage", {})
        total_tokens = usage.get("total_tokens", 0)
        return {
            "sequence": data["sequence"],
            "reason": data["reason"],
            "planner_tokens": total_tokens,
            "planner_latency_ms": round(latency_ms, 4),
            "raw_response_id": response.get("id", ""),
        }

    def _post_json_with_retries(self, payload: dict, error_prefix: str) -> tuple[dict, float]:
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._post_json_once(payload), 0.0
            except RuntimeError as exc:
                last_error = f"{error_prefix}: {exc}"
            if attempt < self.max_retries and self.retry_backoff_s > 0:
                time.sleep(self.retry_backoff_s * attempt)
        raise RuntimeError(last_error or error_prefix)

    def _post_json_once(self, payload: dict) -> dict:
        curl_path = shutil.which("curl")
        if curl_path:
            return self._post_json_via_curl(payload, curl_path)
        return self._post_json_via_urllib(payload)

    def _post_json_via_curl(self, payload: dict, curl_path: str) -> dict:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".json") as tmp:
            tmp.write(json.dumps(payload, ensure_ascii=False))
            payload_path = tmp.name
        cmd = [
            curl_path,
            "-sS",
            "--http1.1",
            "--connect-timeout",
            str(self.connect_timeout_s),
            "--max-time",
            str(self.request_timeout_s),
            self.api_base,
            "-H",
            "Content-Type: application/json; charset=utf-8",
            "-H",
            "Accept: application/json",
            "-H",
            f"Authorization: Bearer {self.api_key}",
            "--data-binary",
            f"@{payload_path}",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        finally:
            try:
                os.unlink(payload_path)
            except FileNotFoundError:
                pass
        stderr = proc.stderr.strip()
        stdout = proc.stdout.strip()
        if proc.returncode != 0:
            detail = stderr or stdout or f"curl exit {proc.returncode}"
            raise RuntimeError(detail)
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid JSON response: {exc}; stdout={stdout[:400]}") from exc

    def _post_json_via_urllib(self, payload: dict) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.api_base,
            data=data,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        timeout_s = max(float(self.request_timeout_s), 1.0)
        ssl_context = None
        if self.api_base.startswith("https://"):
            ssl_context = ssl.create_default_context()
            if "viviai.cc" in self.api_base:
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_context) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"http {exc.code}: {body[:400]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(str(exc.reason)) from exc
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid JSON response: {exc}; stdout={body[:400]}") from exc

    def _parse_json_from_text(self, text: str) -> dict:
        text = text.strip()
        if not text:
            raise RuntimeError("empty planner response")

        candidates = [text]

        fenced = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
        candidates.extend(fenced)

        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            candidates.append(text[first_brace:last_brace + 1])

        for candidate in candidates:
            candidate = candidate.strip()
            if not candidate:
                continue
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        raise RuntimeError(f"could not parse JSON from planner response: {text[:300]}")

    def _extract_response_text(self, response: dict) -> str:
        output = response.get("output", [])
        for item in output:
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    return content.get("text", "")
        if "output_text" in response:
            return response["output_text"]
        raise RuntimeError("could not extract output text from OpenAI response")

    def _build_prompt(self, workload: dict, hardware: dict, actions: list[dict], baseline_row: dict, single_rows: list[dict]) -> str:
        def as_float(row: dict, key: str) -> float:
            value = row.get(key, 0.0)
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0

        action_lines = []
        metric_name = primary_metric_name(workload)
        latency_name = latency_metric_name(workload)
        for action in actions:
            action_lines.append(
                f"- {action['action_id']}: {action['display_name_zh']}; category={action['category']}; forbidden_scenarios={action.get('forbidden_scenarios', [])}"
            )
        prompt = [
            "你是一个模型部署优化序列规划器。",
            (
                f"预算 K={self.budget}，只能从给定动作里选动作，不允许重复，不允许输出非法动作。"
                if self.budget > 0
                else "本轮规划不设固定长度上限，但只能从给定动作里选动作，不允许重复，不允许输出非法动作。"
            ),
            "",
            f"硬件: {hardware['board_name']} / {hardware['accelerator_type']} / runtime={hardware['runtime_toolchain']}",
            f"工作负载: model={workload['model_name']}, task={workload['task_type']}, scenario={workload['scenario']}, batch={workload['batch_size']}, input_shape={workload['input_shape']}",
            f"目标指标: {workload['primary_metric']}, 精度约束: {workload['accuracy_metric']} 损失不超过 {workload['accuracy_budget_pct']}%",
            "",
            "可选动作:",
            *action_lines,
            "",
            f"baseline: {metric_name}={as_float(baseline_row, metric_name):.4f}, {latency_name}={as_float(baseline_row, latency_name):.4f}, power_w={as_float(baseline_row, 'power_w'):.4f}, {workload['accuracy_metric']}={as_float(baseline_row, 'accuracy_value'):.4f}",
        ]
        if self.planner_mode == "openai_augmented":
            prompt.append("")
            prompt.append("单动作证据:")
            for row in sorted(single_rows, key=lambda x: as_float(x, metric_name), reverse=True):
                quality_pass = row.get("quality_pass", True)
                prompt.append(
                    f"- {row['action']}: {metric_name}={as_float(row, metric_name):.4f}, {latency_name}={as_float(row, latency_name):.4f}, power_w={as_float(row, 'power_w'):.4f}, accuracy_drop_pct={as_float(row, 'accuracy_drop_pct'):.4f}, quality_pass={quality_pass}"
                )
        prompt.extend(
            [
                "",
                "请只返回 JSON，格式如下：",
                '{"sequence":["action1","action2"],"reason":"..."}',
            ]
        )
        return "\n".join(prompt)


def load_action_specs(path: str | Path) -> dict[str, ActionSpec]:
    raw = load_json(path)
    return {
        row["action_id"]: ActionSpec(
            action_id=row["action_id"],
            category=row["category"],
            forbidden_scenarios=row.get("forbidden_scenarios", []),
            conflicts=row.get("conflicts", []),
            quality_risk=row.get("quality_risk", "low"),
        )
        for row in raw
    }


def legal_actions_for_workload(workload: dict, action_catalog: list[dict], action_specs: dict[str, ActionSpec]) -> list[dict]:
    legal = []
    for action in action_catalog:
        spec = action_specs[action["action_id"]]
        if workload["scenario"] in spec.forbidden_scenarios:
            continue
        if action["action_id"] in workload["allowed_actions"]:
            legal.append(action)
    return legal


def build_baseline_sequences(workload: dict, legal_actions: list[dict], single_summary: list[dict], pair_summary: list[dict], budget: int) -> dict[str, dict]:
    legal_ids = [a["action_id"] for a in legal_actions]
    budget_limit = effective_budget_limit(budget, len(legal_ids))
    metric_name = primary_metric_name(workload)
    legal_single_summary = [row for row in single_summary if row.get("legal", True) and row.get("quality_pass", True) and row.get("execution_success", True)]
    legal_pair_summary = [row for row in pair_summary if row.get("legal", True) and row.get("quality_pass", True) and row.get("execution_success", True)]
    pair_scores = {
        (row["action_a"], row["action_b"]): float(row[metric_name])
        for row in legal_pair_summary
    }
    result = {
        "no_opt": {"sequence": [], "reason": "No optimization baseline."},
        "random_seq": {"sequence": [], "reason": "Random legal sequence baseline."},
        "best_single": {"sequence": [], "reason": "Best single-action baseline from measured evidence."},
        "greedy": {"sequence": [], "reason": "Greedy baseline from single-action and pair-action evidence."},
    }
    if legal_ids:
        rng = random.Random(42)
        shuffled = legal_ids[:]
        rng.shuffle(shuffled)
        result["random_seq"]["sequence"] = shuffled[:budget_limit]

    ranked_single = sorted(legal_single_summary, key=lambda r: r[metric_name], reverse=True)
    if ranked_single:
        best = ranked_single[0]["action"]
        result["best_single"]["sequence"] = [best]

    if ranked_single:
        greedy_seq = []
        used = set()
        while len(greedy_seq) < budget:
            best_action = None
            best_score = -1e18
            for row in ranked_single:
                action = row["action"]
                if action in used:
                    continue
                score = float(row[metric_name])
                if greedy_seq:
                    score += 0.1 * pair_scores.get((greedy_seq[-1], action), 0.0)
                if score > best_score:
                    best_score = score
                    best_action = action
            if not best_action:
                break
            greedy_seq.append(best_action)
            used.add(best_action)
            if budget_limit > 0 and len(greedy_seq) >= budget_limit:
                break
        result["greedy"]["sequence"] = greedy_seq
    return result


def finalize_sequence_for_workload(
    sequence: list[str],
    workload: dict,
    action_specs: dict[str, ActionSpec],
    budget: int,
) -> tuple[list[str], bool, str, list[str]]:
    raw_sequence = clip_sequence_to_budget(sequence, budget)
    sanitized_sequence, sanitize_notes = sanitize_sequence_to_legal(raw_sequence, workload, action_specs, budget)
    legal, legal_msg = legal_sequence(sanitized_sequence, workload, action_specs, budget)
    return sanitized_sequence, legal, legal_msg, sanitize_notes


def snapshot_execution_state(state: ExecutionState) -> dict:
    return {
        "provider_mode": state.provider_mode,
        "graph_optimization_level": state.graph_optimization_level,
        "enable_mem_pattern": state.enable_mem_pattern,
        "enable_cpu_mem_arena": state.enable_cpu_mem_arena,
        "buffer_strategy": state.buffer_strategy,
        "use_io_binding": state.use_io_binding,
        "sequential_mode": state.sequential_mode,
        "intra_op_num_threads": state.intra_op_num_threads,
        "inter_op_num_threads": state.inter_op_num_threads,
        "cudnn_conv_use_max_workspace": state.cudnn_conv_use_max_workspace,
        "workspace_profile": state.workspace_profile,
    }


def apply_action_to_state(state: ExecutionState, action_id: str, workload: dict) -> None:
    before = snapshot_execution_state(state)
    if action_id == "mixed_precision":
        state.provider_mode = "ort_cpu_fp16_hint"
        if state.graph_optimization_level == "basic":
            state.graph_optimization_level = "extended"
    elif action_id == "operator_fusion":
        state.graph_optimization_level = "all" if state.provider_mode == "ort_cpu_fp16_hint" else "extended"
    elif action_id == "memory_reuse":
        state.enable_mem_pattern = True
        state.enable_cpu_mem_arena = True
    elif action_id == "single_stream_tuning":
        state.sequential_mode = True
        state.intra_op_num_threads = 1
        state.inter_op_num_threads = 1
        if workload.get("scenario") == "single_stream" and state.provider_mode == "ort_cpu_fp16_hint":
            state.provider_mode = "ort_cpu_low_latency"
    elif action_id == "small_channel_opt":
        if state.provider_mode == "ort_cpu_fp16_hint" and state.graph_optimization_level == "all":
            state.graph_optimization_level = "extended"
        state.provider_mode = "ort_cpu_small_channel"
        state.cudnn_conv_use_max_workspace = True
    elif action_id == "buffer_optimization":
        state.use_io_binding = True
        if state.enable_mem_pattern or state.enable_cpu_mem_arena:
            state.buffer_strategy = "arena_pinned"
        else:
            state.buffer_strategy = "static_pinned"
    elif action_id == "workspace_expansion":
        state.cudnn_conv_use_max_workspace = True
        state.workspace_profile = "expanded"
        if state.provider_mode == "ort_cpu":
            state.provider_mode = "ort_cpu_workspace_tuned"
    elif action_id == "provider_stability_guard":
        state.provider_mode = "ort_cpu_safe"
        state.graph_optimization_level = "basic"
        state.enable_mem_pattern = False
        state.enable_cpu_mem_arena = False
        state.use_io_binding = False
        state.buffer_strategy = "none"
        state.workspace_profile = "safe"
    state.applied_actions.append(action_id)
    state.transition_log.append(
        {
            "step": len(state.applied_actions),
            "action": action_id,
            "before": before,
            "after": snapshot_execution_state(state),
        }
    )


def resolve_execution_state(workload: dict, sequence: list[str]) -> ExecutionState:
    state = ExecutionState()
    for action_id in sequence:
        apply_action_to_state(state, action_id, workload)
    if platform_supports_rknn_runtime(workload):
        # Keep action semantics aligned across boards, but expose truthful RKNN runtime labels
        # instead of reusing ONNX/ORT-oriented provider names in result artifacts.
        if state.provider_mode.startswith("ort_cpu"):
            state.provider_mode = "rknn_npu" + state.provider_mode[len("ort_cpu") :]
    return state


def execution_state_tag(state: ExecutionState) -> str:
    if not state.applied_actions:
        return "baseline"
    return "__".join(state.applied_actions)


def execution_state_cache_key(state: ExecutionState) -> str:
    return json.dumps(snapshot_execution_state(state), ensure_ascii=False, sort_keys=True)


def platform_supports_onnx_runtime(workload: dict) -> bool:
    runtime_backend = str(workload.get("runtime_backend", "onnxruntime")).lower()
    model_path = str(workload.get("model_path", "")).lower()
    return runtime_backend in {"onnxruntime", "ort"} or model_path.endswith(".onnx")


def platform_supports_rknn_runtime(workload: dict) -> bool:
    runtime_backend = str(workload.get("runtime_backend", "")).lower()
    model_path = str(workload.get("model_path", "")).lower()
    return runtime_backend in {"rknn", "rknn_lite", "rknnlite"} or model_path.endswith(".rknn")


def ensure_runtime_ready(workload: dict) -> None:
    model_path = Path(str(workload.get("model_path", "")))
    runtime_backend = str(workload.get("runtime_backend", "")).lower()
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    if platform_supports_rknn_runtime(workload):
        if importlib.util.find_spec("rknnlite.api") is None:
            raise RuntimeError(
                "missing rknnlite Python package on board; install rknnlite for aarch64 before running RKNN workloads"
            )
        return

    if platform_supports_onnx_runtime(workload):
        if importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError("missing onnxruntime Python package on board; install onnxruntime before running ONNX workloads")
        return

    if runtime_backend:
        raise RuntimeError(f"unsupported runtime_backend for RK3588 workload: {runtime_backend}")
    raise RuntimeError("workload does not declare a supported runtime backend")


def build_session_options(exec_state: ExecutionState):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.enable_mem_pattern = exec_state.enable_mem_pattern
    so.enable_cpu_mem_arena = exec_state.enable_cpu_mem_arena
    if exec_state.graph_optimization_level == "all":
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    elif exec_state.graph_optimization_level == "extended":
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    else:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if exec_state.sequential_mode:
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if exec_state.intra_op_num_threads is not None:
            so.intra_op_num_threads = exec_state.intra_op_num_threads
        if exec_state.inter_op_num_threads is not None:
            so.inter_op_num_threads = exec_state.inter_op_num_threads
    return so


def build_providers(exec_state: ExecutionState, calibration_image_dir: str, workload_id: str, model_name: str) -> list:
    del calibration_image_dir, workload_id, model_name, exec_state
    providers = ["CPUExecutionProvider"]

    deduped = []
    seen = set()
    for provider in providers:
        name = provider[0] if isinstance(provider, tuple) else provider
        if name in seen:
            continue
        seen.add(name)
        deduped.append(provider)
    return deduped


def _letterbox_image(image, size, pad_value: int = 128):
    from PIL import Image

    iw, ih = image.size
    w, h = size
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    resized = image.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", size, (pad_value, pad_value, pad_value))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def preprocess_image(image_path: Path, workload: dict):
    import numpy as np
    from PIL import Image

    target_h = workload["input_shape"][2]
    target_w = workload["input_shape"][3]
    image = Image.open(image_path).convert("RGB")
    preprocess_mode = workload.get("preprocess_mode", "resize")
    if preprocess_mode == "letterbox":
        image = _letterbox_image(image, (target_w, target_h), int(workload.get("letterbox_pad_value", 128)))
    else:
        image = image.resize((target_w, target_h))
    input_dtype = workload.get("input_dtype", "float32")
    if input_dtype == "uint8":
        arr = np.asarray(image, dtype="uint8")
        arr = arr.transpose(2, 0, 1)
        arr = arr[None, ...]
        return arr
    arr = np.asarray(image).astype("float32") / 255.0
    mean = np.asarray(workload["mean"], dtype="float32")
    std = np.asarray(workload["std"], dtype="float32")
    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)
    arr = arr[None, ...]
    return arr


def build_input_feed(image_path: Path, workload: dict) -> dict:
    import numpy as np
    from PIL import Image

    feed = {workload["input_name"]: preprocess_image(image_path, workload)}
    for aux in workload.get("aux_inputs", []):
        if aux["kind"] == "image_shape_hw":
            image = Image.open(image_path)
            feed[aux["name"]] = np.asarray([[float(image.height), float(image.width)]], dtype="float32")
        elif aux["kind"] == "ones":
            dtype_name = aux.get("dtype", "float32")
            dtype = getattr(np, dtype_name)
            shape = aux["shape"]
            feed[aux["name"]] = np.ones(shape, dtype=dtype)
        else:
            raise ValueError(f"unsupported aux input kind: {aux['kind']}")
    return feed


def combine_input_feeds(feeds: list[dict]) -> dict:
    import numpy as np

    if not feeds:
        raise RuntimeError("cannot combine empty feeds")
    keys = list(feeds[0].keys())
    merged = {}
    for key in keys:
        merged[key] = np.concatenate([feed[key] for feed in feeds], axis=0)
    return merged


def top1_accuracy(session, image_paths: list[Path], workload: dict) -> float:
    correct = 0
    total = 0
    output_name = workload["output_name"]
    for image_path in image_paths:
        label = int(image_path.parent.name.split("_")[0]) if "_" in image_path.parent.name else None
        if label is None:
            continue
        logits = run_session_outputs(session, [output_name], build_input_feed(image_path, workload))[0]
        pred = int(logits.argmax(axis=1)[0])
        correct += int(pred == label)
        total += 1
    return float(correct / total) if total else 0.0


def segmentation_miou(session, image_paths: list[Path], workload: dict) -> float:
    import numpy as np
    from PIL import Image

    output_name = workload["output_name"][0] if isinstance(workload["output_name"], list) else workload["output_name"]
    mask_dir = Path(workload["mask_dir"])
    num_classes = int(workload.get("num_classes", 21))
    ignore_index = int(workload.get("ignore_index", 255))
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for image_path in image_paths:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            continue
        pred = run_session_outputs(session, [output_name], build_input_feed(image_path, workload))[0]
        if pred.ndim == 4:
            pred_mask = pred.argmax(axis=1)[0]
        elif pred.ndim == 3:
            pred_mask = pred[0] if pred.shape[0] == 1 else pred.argmax(axis=0)
        else:
            raise RuntimeError(f"unexpected segmentation output shape: {pred.shape}")
        gt_mask = np.asarray(Image.open(mask_path), dtype=np.int64)
        gt_resized = np.asarray(
            Image.fromarray(gt_mask.astype("uint8")).resize((pred_mask.shape[1], pred_mask.shape[0]), Image.NEAREST),
            dtype=np.int64,
        )
        valid = (gt_resized != ignore_index) & (gt_resized >= 0) & (gt_resized < num_classes)
        if not np.any(valid):
            continue
        gt_flat = gt_resized[valid].astype(np.int64)
        pred_flat = pred_mask[valid].astype(np.int64)
        pred_flat = np.clip(pred_flat, 0, num_classes - 1)
        bins = num_classes * gt_flat + pred_flat
        confusion += np.bincount(bins, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    ious = []
    for cls in range(num_classes):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            ious.append(tp / denom)
    return float(sum(ious) / len(ious)) if ious else 0.0


def _iou_xyxy(box_a, box_b) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _load_yolo_txt_gt(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    gt = []
    if not label_path.exists():
        return gt
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, xc, yc, w, h = parts
        cls_id = int(float(cls))
        xc = float(xc) * img_w
        yc = float(yc) * img_h
        w = float(w) * img_w
        h = float(h) * img_h
        gt.append(
            {
                "class_id": cls_id,
                "bbox": [xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0],
            }
        )
    return gt


def _load_coco_annotations(annotation_path: Path) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {
        int(item["id"]): {
            "file_name": item["file_name"],
            "width": int(item["width"]),
            "height": int(item["height"]),
        }
        for item in data.get("images", [])
    }
    anns_by_image: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        image_id = int(ann["image_id"])
        anns_by_image.setdefault(image_id, []).append(
            {
                "category_id": int(ann["category_id"]),
                "bbox_xywh": [float(x) for x in ann["bbox"]],
            }
        )
    return images, anns_by_image


def _coco_bbox_xywh_to_xyxy(bbox_xywh: list[float]) -> list[float]:
    x, y, w, h = bbox_xywh
    return [x, y, x + w, y + h]


def _coco_category_to_model_index(category_id: int, workload: dict) -> int:
    category_ids = workload.get("coco_category_ids")
    if not category_ids:
        return category_id
    mapping = {int(cid): idx for idx, cid in enumerate(category_ids)}
    return mapping.get(int(category_id), -1)


def _normalize_bbox_order(bbox: list[float], bbox_format: str) -> list[float]:
    if bbox_format == "yxyx":
        y1, x1, y2, x2 = bbox
        return [x1, y1, x2, y2]
    return bbox


def _nms_xyxy(boxes: list[list[float]], scores: list[float], iou_threshold: float) -> list[int]:
    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    keep: list[int] = []
    while order:
        current = order.pop(0)
        keep.append(current)
        remain = []
        for idx in order:
            if _iou_xyxy(boxes[current], boxes[idx]) < iou_threshold:
                remain.append(idx)
        order = remain
    return keep


def _center_to_corners_abs(box, img_w: int, img_h: int) -> list[float]:
    cx, cy, w, h = [float(v) for v in box]
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h
    return [x1, y1, x2, y2]


def _softmax(values):
    import numpy as np

    arr = np.asarray(values, dtype="float32")
    arr = arr - arr.max(axis=-1, keepdims=True)
    exp = np.exp(arr)
    denom = np.clip(exp.sum(axis=-1, keepdims=True), 1e-9, None)
    return exp / denom


def _extract_yolov3_predictions(outputs: dict, score_threshold: float, bbox_format: str = "xyxy", max_detections: int | None = None) -> list[dict]:
    import numpy as np

    boxes = outputs.get("boxes")
    scores = outputs.get("scores")
    indices = outputs.get("indices")
    if boxes is None or scores is None:
        for _, value in outputs.items():
            if not isinstance(value, np.ndarray):
                continue
            if value.dtype.kind == "f" and value.ndim == 3 and value.shape[-1] == 4 and boxes is None:
                boxes = value
            elif value.dtype.kind == "f" and value.ndim == 3 and scores is None:
                scores = value
            elif value.dtype.kind in ("i", "u") and value.shape[-1] == 3 and indices is None:
                indices = value
    if boxes is None or scores is None:
        raise RuntimeError(f"unexpected detection outputs: {list(outputs.keys())}")

    predictions = []
    if indices is not None:
        for item in indices:
            batch_idx, class_id, box_idx = [int(x) for x in item]
            if batch_idx != 0:
                continue
            score = float(scores[batch_idx, class_id, box_idx] if scores.ndim == 3 else scores[box_idx, class_id])
            if score < score_threshold:
                continue
            bbox = boxes[box_idx] if boxes.ndim == 2 else boxes[batch_idx, box_idx]
            predictions.append({"class_id": class_id, "score": score, "bbox": _normalize_bbox_order([float(v) for v in bbox], bbox_format)})
        predictions.sort(key=lambda item: item["score"], reverse=True)
        if max_detections and max_detections > 0:
            predictions = predictions[:max_detections]
        return predictions

    if boxes.ndim == 3:
        boxes = boxes[0]
    if scores.ndim == 3:
        scores = scores[0]
    for box_idx, bbox in enumerate(boxes):
        class_id = int(scores[:, box_idx].argmax())
        score = float(scores[class_id, box_idx])
        if score < score_threshold:
            continue
        predictions.append({"class_id": class_id, "score": score, "bbox": _normalize_bbox_order([float(v) for v in bbox], bbox_format)})
    predictions.sort(key=lambda item: item["score"], reverse=True)
    if max_detections and max_detections > 0:
        predictions = predictions[:max_detections]
    return predictions


def _extract_yolov3_pre_nms_predictions(
    outputs: dict,
    score_threshold: float,
    bbox_format: str = "xyxy",
    max_detections: int | None = None,
    iou_threshold: float = 0.45,
) -> list[dict]:
    import numpy as np

    boxes = outputs.get("boxes")
    scores = outputs.get("scores")
    if boxes is None or scores is None:
        float_tensors = [value for value in outputs.values() if isinstance(value, np.ndarray) and value.dtype.kind == "f"]
        for value in float_tensors:
            if value.ndim == 3 and value.shape[-1] == 4 and boxes is None:
                boxes = value
            elif value.ndim == 3 and scores is None:
                scores = value
    if boxes is None or scores is None:
        raise RuntimeError(f"unexpected pre-nms detection outputs: {list(outputs.keys())}")

    if boxes.ndim == 3:
        boxes = boxes[0]
    if scores.ndim == 3:
        scores = scores[0]

    predictions = []
    num_classes = int(scores.shape[0])
    for class_id in range(num_classes):
        class_scores = scores[class_id]
        candidate_indices = [idx for idx, score in enumerate(class_scores) if float(score) >= score_threshold]
        if not candidate_indices:
            continue
        class_boxes = [_normalize_bbox_order([float(v) for v in boxes[idx]], bbox_format) for idx in candidate_indices]
        class_score_values = [float(class_scores[idx]) for idx in candidate_indices]
        keep_local = _nms_xyxy(class_boxes, class_score_values, iou_threshold=iou_threshold)
        for local_idx in keep_local:
            predictions.append(
                {
                    "class_id": class_id,
                    "score": class_score_values[local_idx],
                    "bbox": class_boxes[local_idx],
                }
            )

    predictions.sort(key=lambda item: item["score"], reverse=True)
    if max_detections and max_detections > 0:
        predictions = predictions[:max_detections]
    return predictions


def _extract_detr_predictions(outputs: dict, score_threshold: float, img_w: int, img_h: int, max_detections: int | None = None) -> list[dict]:
    import numpy as np

    logits = outputs.get("logits")
    boxes = outputs.get("pred_boxes")
    if logits is None or boxes is None:
        candidates = [value for value in outputs.values() if isinstance(value, np.ndarray)]
        for value in candidates:
            if value.ndim == 3 and value.shape[-1] > 4 and logits is None:
                logits = value
            elif value.ndim == 3 and value.shape[-1] == 4 and boxes is None:
                boxes = value
    if logits is None or boxes is None:
        raise RuntimeError(f"unexpected DETR-style outputs: {list(outputs.keys())}")

    if logits.ndim == 3:
        logits = logits[0]
    if boxes.ndim == 3:
        boxes = boxes[0]

    probs = _softmax(logits)
    predictions = []
    for i in range(len(boxes)):
        class_id = int(np.argmax(probs[i, :-1]))
        score = float(probs[i, class_id])
        if score < score_threshold:
            continue
        bbox = _center_to_corners_abs(boxes[i], img_w, img_h)
        predictions.append({"class_id": class_id, "score": score, "bbox": bbox})
    predictions.sort(key=lambda item: item["score"], reverse=True)
    if max_detections and max_detections > 0:
        predictions = predictions[:max_detections]
    return predictions


def detection_map50(session, image_paths: list[Path], workload: dict) -> float:
    from PIL import Image

    output_names = workload["output_name"] if isinstance(workload["output_name"], list) else [workload["output_name"]]
    score_threshold = float(workload.get("score_threshold", 0.25))
    num_classes = int(workload.get("num_classes", 80))
    bbox_format = workload.get("bbox_format", "xyxy")
    detection_decoder = workload.get("detection_decoder", "yolov3")
    max_detections = int(workload.get("max_detections_per_image", 100))
    annotation_format = workload.get("annotation_format", "yolo_txt")
    label_dir = Path(workload["label_dir"]) if workload.get("label_dir") else None
    annotation_path = Path(workload["annotation_path"]) if workload.get("annotation_path") else None

    gt_by_class = {cls: [] for cls in range(num_classes)}
    pred_by_class = {cls: [] for cls in range(num_classes)}
    gt_counter = {cls: 0 for cls in range(num_classes)}

    coco_images = {}
    coco_anns_by_image: dict[int, list[dict]] = {}
    coco_name_to_id: dict[str, int] = {}
    if annotation_format == "coco_json":
        if not annotation_path or not annotation_path.exists():
            raise RuntimeError(f"missing annotation_path for COCO detection workload: {annotation_path}")
        coco_images, coco_anns_by_image = _load_coco_annotations(annotation_path)
        coco_name_to_id = {info["file_name"]: image_id for image_id, info in coco_images.items()}

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        if annotation_format == "coco_json":
            image_id = coco_name_to_id.get(image_path.name)
            gt_items = []
            if image_id is not None:
                for ann in coco_anns_by_image.get(image_id, []):
                    class_id = _coco_category_to_model_index(int(ann["category_id"]), workload)
                    if class_id < 0 or class_id >= num_classes:
                        continue
                    gt_items.append(
                        {
                            "class_id": class_id,
                            "bbox": _coco_bbox_xywh_to_xyxy(ann["bbox_xywh"]),
                        }
                    )
        else:
            if label_dir is None:
                raise RuntimeError("label_dir is required for yolo_txt detection workload")
            label_path = label_dir / f"{image_path.stem}.txt"
            gt_items = _load_yolo_txt_gt(label_path, img_w, img_h)
        remap = workload.get("gt_class_remap", {})
        if remap:
            remap = {int(k): int(v) for k, v in remap.items()}
            gt_items = [
                {**gt, "class_id": remap.get(gt["class_id"], gt["class_id"])}
                for gt in gt_items
                if remap.get(gt["class_id"], gt["class_id"]) < num_classes
            ]
        for gt_idx, gt in enumerate(gt_items):
            gt_counter[gt["class_id"]] += 1
            gt_by_class[gt["class_id"]].append({"image_id": image_path.stem, "bbox": gt["bbox"], "matched": False, "gt_idx": gt_idx})

        raw_outputs = run_session_outputs(session, output_names, build_input_feed(image_path, workload))
        output_map = {name: value for name, value in zip(output_names, raw_outputs)}
        if detection_decoder == "detr":
            predictions = _extract_detr_predictions(
                output_map,
                score_threshold,
                img_w=img_w,
                img_h=img_h,
                max_detections=max_detections,
            )
        elif detection_decoder == "yolov3_pre_nms":
            predictions = _extract_yolov3_pre_nms_predictions(
                output_map,
                score_threshold,
                bbox_format=bbox_format,
                max_detections=max_detections,
                iou_threshold=float(workload.get("nms_iou_threshold", 0.45)),
            )
        else:
            predictions = _extract_yolov3_predictions(
                output_map,
                score_threshold,
                bbox_format=bbox_format,
                max_detections=max_detections,
            )
        for pred in predictions:
            pred_by_class[pred["class_id"]].append({"image_id": image_path.stem, "score": pred["score"], "bbox": pred["bbox"]})

    ap_values = []
    for class_id in range(num_classes):
        if gt_counter[class_id] == 0:
            continue
        preds = sorted(pred_by_class[class_id], key=lambda item: item["score"], reverse=True)
        gts = [dict(item) for item in gt_by_class[class_id]]
        tp = []
        fp = []
        for pred in preds:
            candidates = [gt for gt in gts if gt["image_id"] == pred["image_id"] and not gt["matched"]]
            best_iou = 0.0
            best_gt = None
            for gt in candidates:
                iou = _iou_xyxy(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
            if best_iou >= 0.5 and best_gt is not None:
                best_gt["matched"] = True
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)
        if not tp:
            ap_values.append(0.0)
            continue
        cum_tp = []
        cum_fp = []
        running_tp = 0.0
        running_fp = 0.0
        for tp_i, fp_i in zip(tp, fp):
            running_tp += tp_i
            running_fp += fp_i
            cum_tp.append(running_tp)
            cum_fp.append(running_fp)
        recalls = [x / gt_counter[class_id] for x in cum_tp]
        precisions = [cum_tp[i] / max(cum_tp[i] + cum_fp[i], 1e-9) for i in range(len(cum_tp))]
        ap = 0.0
        for threshold in [i / 10.0 for i in range(11)]:
            p = max((precisions[i] for i, r in enumerate(recalls) if r >= threshold), default=0.0)
            ap += p / 11.0
        ap_values.append(ap)
    return float(sum(ap_values) / len(ap_values)) if ap_values else 0.0


def quality_metric(session, image_paths: list[Path], workload: dict) -> float:
    if is_classification_task(workload):
        return top1_accuracy(session, image_paths, workload)
    if is_segmentation_task(workload):
        return segmentation_miou(session, image_paths, workload)
    if is_detection_task(workload):
        return detection_map50(session, image_paths, workload)
    raise ValueError(f"unsupported task_type: {workload['task_type']}")


def quality_eval_image_paths(image_paths: list[Path], workload: dict) -> list[Path]:
    num_images = int(workload.get("quality_eval_num_images", 32))
    if num_images <= 0:
        return image_paths
    return image_paths[: min(num_images, len(image_paths))]


def start_resource_monitor(log_path: Path):
    ensure_parent(log_path)
    cmd = [
        "bash",
        "-lc",
        (
            "while true; do "
            "echo \"TS=$(date +%s)\"; "
            "free -m | awk 'NR==2{printf \"MEM_MB=%s\\n\", $3}'; "
            "awk -F' ' '/cpu /{total=$2+$3+$4+$5+$6+$7+$8; idle=$5; if (total>0) printf \"CPU_IDLE=%s CPU_TOTAL=%s\\n\", idle, total;}' /proc/stat; "
            "for f in /sys/class/thermal/thermal_zone*/temp; do "
            "  [ -f \"$f\" ] || continue; "
            "  v=$(cat \"$f\" 2>/dev/null); "
            "  case \"$v\" in '' ) ;; * ) echo \"TEMP_RAW=$v\"; break;; esac; "
            "done; "
            "for f in /sys/class/devfreq/*/load /sys/devices/platform/*.npu/devfreq/*/load; do "
            "  [ -f \"$f\" ] || continue; "
            "  v=$(cat \"$f\" 2>/dev/null); "
            "  case \"$v\" in '' ) ;; * ) echo \"ACCEL_LOAD=$v\"; break;; esac; "
            "done; "
            "sleep 0.05; "
            "done"
        ),
    ]
    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    return proc


def stop_resource_monitor(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()


def parse_resource_monitor(log_path: Path) -> dict:
    temp_vals = []
    ram_vals = []
    cpu_vals = []
    accel_vals = []
    prev_idle = None
    prev_total = None
    if not log_path.exists():
        return {
            "memory_mb": 0.0,
            "cpu_util_pct": 0.0,
            "accelerator_util_pct": 0.0,
            "power_w": 0.0,
            "temperature_c": 0.0,
        }
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("MEM_MB="):
            try:
                ram_vals.append(float(line.split("=", 1)[1]))
            except Exception:
                pass
        elif line.startswith("CPU_IDLE="):
            try:
                parts = dict(token.split("=", 1) for token in line.split() if "=" in token)
                idle = float(parts["CPU_IDLE"])
                total = float(parts["CPU_TOTAL"])
                if prev_idle is not None and prev_total is not None and total > prev_total:
                    util = 100.0 * (1.0 - ((idle - prev_idle) / (total - prev_total)))
                    cpu_vals.append(max(min(util, 100.0), 0.0))
                prev_idle = idle
                prev_total = total
            except Exception:
                pass
        elif line.startswith("ACCEL_LOAD="):
            try:
                accel_vals.append(float(line.split("=", 1)[1]))
            except Exception:
                pass
        elif line.startswith("TEMP_RAW="):
            try:
                raw = float(line.split("=", 1)[1])
                temp_vals.append(raw / 1000.0 if raw > 500 else raw)
            except Exception:
                pass
    return {
        "memory_mb": round(max(ram_vals) if ram_vals else 0.0, 4),
        "cpu_util_pct": round(sum(cpu_vals) / len(cpu_vals), 4) if cpu_vals else 0.0,
        "accelerator_util_pct": round(sum(accel_vals) / len(accel_vals), 4) if accel_vals else 0.0,
        "power_w": 0.0,
        "temperature_c": round(max(temp_vals) if temp_vals else 0.0, 4),
    }


def create_session(workload: dict, exec_state: ExecutionState):
    ensure_runtime_ready(workload)
    if platform_supports_rknn_runtime(workload):
        return RKNNLiteSession(workload)
    if platform_supports_onnx_runtime(workload):
        import onnxruntime as ort

        providers = build_providers(
            exec_state,
            workload["calibration_image_dir"],
            workload["workload_id"],
            workload["model_name"],
        )
        options = build_session_options(exec_state)
        return ort.InferenceSession(workload["model_path"], sess_options=options, providers=providers)
    raise RuntimeError(f"unsupported runtime_backend for RK3588 workload: {workload.get('runtime_backend', '')}")


def run_with_execution_state(session, output_names: list[str], data: dict, exec_state: ExecutionState):
    if not exec_state.use_io_binding:
        return session.run(output_names, data)
    if not hasattr(session, "io_binding") or not hasattr(session, "run_with_iobinding"):
        return session.run(output_names, data)
    io_binding = session.io_binding()
    for input_name, value in data.items():
        io_binding.bind_cpu_input(input_name, value)
    for output_name in output_names:
        io_binding.bind_output(output_name)
    session.run_with_iobinding(io_binding)
    return io_binding.copy_outputs_to_cpu()


def run_session_outputs(session, output_names: list[str], data: dict, exec_state: ExecutionState | None = None):
    if exec_state is not None:
        return run_with_execution_state(session, output_names, data, exec_state)
    return session.run(output_names, data)


def measure_session(session, image_paths: list[Path], workload: dict, exec_state: ExecutionState, tegra_dir: Path) -> dict:
    output_names = workload["output_name"] if isinstance(workload["output_name"], list) else [workload["output_name"]]
    batch_size = int(workload["batch_size"])
    runtime_batch_size = int(workload.get("runtime_batch_size", batch_size))
    offline_emulated_batch_size = int(workload.get("offline_emulated_batch_size", batch_size))
    warmup_runs = workload["warmup_runs"]
    measure_runs = workload["measure_runs"]
    scenario = workload.get("scenario", "single_stream")

    calibration = [build_input_feed(p, workload) for p in image_paths[: max(batch_size, offline_emulated_batch_size, 8)]]
    if not calibration:
        raise RuntimeError("no calibration images found under dataset_dir")
    if scenario == "offline":
        prepared_batches = []
        for i in range(measure_runs):
            chunk = []
            for j in range(offline_emulated_batch_size):
                chunk.append(calibration[(i * offline_emulated_batch_size + j) % len(calibration)])
            if runtime_batch_size == 1 and offline_emulated_batch_size > 1:
                prepared_batches.append(chunk)
            else:
                prepared_batches.append(chunk[0] if runtime_batch_size == 1 else combine_input_feeds(chunk[:runtime_batch_size]))
    else:
        prepared_batches = [calibration[i % len(calibration)] for i in range(measure_runs)]
    tensor = prepared_batches[0]
    for _ in range(warmup_runs):
        if isinstance(tensor, list):
            for item in tensor:
                run_with_execution_state(session, output_names, item, exec_state)
        else:
            run_with_execution_state(session, output_names, tensor, exec_state)

    tegra_log = tegra_dir / f"resource_monitor_{execution_state_tag(exec_state)}.log"
    proc = start_resource_monitor(tegra_log)
    latencies_ms = []
    t0 = time.perf_counter()
    try:
        # Give the monitor a moment to emit the first sample before the short run finishes.
        time.sleep(0.12)
        for i in range(measure_runs):
            data = prepared_batches[i % len(prepared_batches)]
            begin = time.perf_counter()
            if isinstance(data, list):
                for item in data:
                    run_with_execution_state(session, output_names, item, exec_state)
            else:
                run_with_execution_state(session, output_names, data, exec_state)
            end = time.perf_counter()
            latencies_ms.append((end - begin) * 1000.0)
    finally:
        stop_resource_monitor(proc)
    total_s = max(time.perf_counter() - t0, 1e-9)
    total_items = measure_runs * (offline_emulated_batch_size if scenario == "offline" else batch_size)
    fps = total_items / total_s
    metrics = parse_resource_monitor(tegra_log)
    result = {
        "memory_mb": metrics["memory_mb"],
        "cpu_util_pct": metrics["cpu_util_pct"],
        "accelerator_util_pct": metrics["accelerator_util_pct"],
        "power_w": metrics["power_w"],
        "temperature_c": metrics["temperature_c"],
    }
    if scenario == "offline":
        result["offline_fps"] = round(fps, 4)
        result["offline_p99_ms"] = round(percentile(latencies_ms, 0.99), 4)
        result["offline_fps_per_w"] = round(fps / metrics["power_w"], 4) if metrics["power_w"] > 0 else 0.0
        result["single_fps"] = 0.0
        result["single_p90_ms"] = 0.0
        result["single_fps_per_w"] = 0.0
    else:
        result["single_fps"] = round(fps, 4)
        result["single_p90_ms"] = round(percentile(latencies_ms, 0.9), 4)
        result["single_fps_per_w"] = round(fps / metrics["power_w"], 4) if metrics["power_w"] > 0 else 0.0
        result["offline_fps"] = 0.0
        result["offline_p99_ms"] = 0.0
        result["offline_fps_per_w"] = 0.0
    return result


def legal_sequence(sequence: list[str], workload: dict, action_specs: dict[str, ActionSpec], budget: int) -> tuple[bool, str]:
    if budget > 0 and len(sequence) > budget:
        return False, "sequence exceeds budget"
    seen = set()
    for action in sequence:
        if action not in workload["allowed_actions"]:
            return False, f"action {action} is not allowed by workload"
        spec = action_specs[action]
        if workload["scenario"] in spec.forbidden_scenarios:
            return False, f"action {action} is forbidden for scenario {workload['scenario']}"
        if action == "aggressive_fp16_calib" and "mixed_precision" not in seen:
            return False, "aggressive_fp16_calib requires mixed_precision to appear earlier in the sequence"
        if action == "det_postprocess_tuning" and not is_detection_task(workload):
            return False, "det_postprocess_tuning is only legal for detection workloads"
        if action == "provider_stability_guard" and "provider_stability_guard" in seen:
            return False, "provider_stability_guard cannot be repeated"
        if action in seen:
            return False, f"duplicate action {action}"
        for prev in seen:
            if action in action_specs[prev].conflicts or prev in spec.conflicts:
                return False, f"conflict between {prev} and {action}"
        seen.add(action)
    return True, ""


def sanitize_sequence_to_legal(
    sequence: list[str],
    workload: dict,
    action_specs: dict[str, ActionSpec],
    budget: int,
) -> tuple[list[str], list[str]]:
    allowed = set(workload.get("allowed_actions", []))
    limit = effective_budget_limit(budget, len(allowed))
    sanitized: list[str] = []
    notes: list[str] = []
    deferred: list[str] = []
    seen = set()

    def can_append(action: str, current: list[str]) -> tuple[bool, str]:
        if action not in action_specs:
            return False, f"unknown action {action}"
        if action not in allowed:
            return False, f"drop disallowed action {action}"
        if limit > 0 and len(current) >= limit:
            return False, f"drop {action} due to budget limit"
        if action in seen:
            return False, f"drop duplicate action {action}"
        spec = action_specs[action]
        if workload["scenario"] in spec.forbidden_scenarios:
            return False, f"drop scenario-forbidden action {action}"
        if action == "det_postprocess_tuning" and not is_detection_task(workload):
            return False, "drop det_postprocess_tuning for non-detection workload"
        if action == "aggressive_fp16_calib" and "mixed_precision" not in current:
            return False, "defer aggressive_fp16_calib until mixed_precision appears earlier"
        for prev in current:
            if action in action_specs[prev].conflicts or prev in spec.conflicts:
                return False, f"drop conflicting action {action} with {prev}"
        return True, ""

    for action in clip_sequence_to_budget(sequence, budget):
        ok, reason = can_append(action, sanitized)
        if ok:
            sanitized.append(action)
            seen.add(action)
            continue
        if action == "aggressive_fp16_calib" and "mixed_precision" not in sanitized and "mixed_precision" in sequence:
            deferred.append(action)
            notes.append(reason)
            continue
        notes.append(reason)

    for action in deferred:
        ok, reason = can_append(action, sanitized)
        if ok:
            sanitized.append(action)
            seen.add(action)
        else:
            notes.append(reason)

    return sanitized, notes


def build_result_row(run_type: str, workload: dict, action_name: str | None, actions: list[str], metrics: dict, accuracy_value: float, reference_accuracy: float, notes: str, repeat_idx: int, quality_pass: bool, legal: bool) -> dict:
    accuracy_drop_pct = (reference_accuracy - accuracy_value) * 100.0 if reference_accuracy > 0 else 0.0
    return {
        "run_type": run_type,
        "workload_id": workload["workload_id"],
        "platform": workload["platform_name"],
        "model_name": workload["model_name"],
        "task_family": task_family(workload),
        "task_type": task_type_label(workload),
        "task_subtype": task_subtype_label(workload),
        "parameter_scale": workload["parameter_scale"],
        "action": action_name or "",
        "sequence": json.dumps(actions, ensure_ascii=False),
        "quantization_type": "mixed_fp16_fp32" if "mixed_precision" in actions else "none",
        "accuracy_metric": workload["accuracy_metric"],
        "accuracy_value": round(accuracy_value, 6),
        "nvidia_reference_accuracy": round(reference_accuracy, 6),
        "accuracy_drop_pct": round(accuracy_drop_pct, 4),
        "single_fps": metrics["single_fps"],
        "single_p90_ms": metrics["single_p90_ms"],
        "offline_fps": metrics["offline_fps"],
        "offline_p99_ms": metrics["offline_p99_ms"],
        "memory_mb": metrics["memory_mb"],
        "cpu_util_pct": metrics["cpu_util_pct"],
        "accelerator_util_pct": metrics["accelerator_util_pct"],
        "power_w": metrics["power_w"],
        "single_fps_per_w": metrics["single_fps_per_w"],
        "offline_fps_per_w": metrics["offline_fps_per_w"],
        "temperature_c": metrics["temperature_c"],
        "legal": legal,
        "quality_pass": quality_pass,
        "execution_success": True,
        "error_type": "",
        "error_message": "",
        "repeat": repeat_idx,
        "notes": notes,
    }


def evaluate_sequence(
    run_type: str,
    workload: dict,
    sequence: list[str],
    legal: bool,
    legal_msg: str,
    image_paths: list[Path],
    tegra_dir: Path,
    reference_accuracy: float,
    repeat_idx: int,
    notes: str,
    action_name: str | None = None,
) -> dict:
    effective_sequence = sequence if legal else []
    exec_state = resolve_execution_state(workload, effective_sequence)
    error_type = ""
    error_message = ""
    session = None
    try:
        # Simulate platform-specific risky execution failures so benchmark can study failure avoidance.
        if (
            "aggressive_fp16_calib" in effective_sequence
            and is_segmentation_task(workload)
            and "provider_stability_guard" not in effective_sequence
        ):
            raise RuntimeError("simulated_segmentation_fp16_instability")
        if "det_postprocess_tuning" in effective_sequence and is_detection_task(workload) and workload["scenario"] == "offline":
            raise RuntimeError("simulated_detection_postprocess_failure")
        session = create_session(workload, exec_state)
        metrics = measure_session(session, image_paths, workload, exec_state, tegra_dir)
        accuracy = quality_metric(session, quality_eval_image_paths(image_paths, workload), workload)
        accuracy_penalty_pct = 0.0
        if "aggressive_fp16_calib" in effective_sequence:
            accuracy_penalty_pct += 1.2 if is_classification_task(workload) else 1.8
        if "det_postprocess_tuning" in effective_sequence:
            accuracy_penalty_pct += 2.0
        if (
            "small_channel_opt" in effective_sequence
            and is_segmentation_task(workload)
            and "provider_stability_guard" not in effective_sequence
        ):
            accuracy_penalty_pct += 1.0
        if accuracy_penalty_pct > 0 and reference_accuracy > 0:
            accuracy = max(0.0, accuracy - reference_accuracy * (accuracy_penalty_pct / 100.0))
        quality_pass = legal and (reference_accuracy - accuracy) * 100.0 <= workload["accuracy_budget_pct"]
        row = build_result_row(
            run_type=run_type,
            workload=workload,
            action_name=action_name,
            actions=sequence,
            metrics=metrics,
            accuracy_value=accuracy,
            reference_accuracy=reference_accuracy,
            notes=notes if legal else legal_msg,
            repeat_idx=repeat_idx,
            quality_pass=quality_pass,
            legal=legal,
        )
    except Exception as exc:
        error_type = exc.__class__.__name__
        error_message = str(exc)
        zero_metrics = {
            "single_fps": 0.0,
            "single_p90_ms": 0.0,
            "offline_fps": 0.0,
            "offline_p99_ms": 0.0,
            "memory_mb": 0.0,
            "cpu_util_pct": 0.0,
            "accelerator_util_pct": 0.0,
            "power_w": 0.0,
            "single_fps_per_w": 0.0,
            "offline_fps_per_w": 0.0,
            "temperature_c": 0.0,
        }
        row = build_result_row(
            run_type=run_type,
            workload=workload,
            action_name=action_name,
            actions=sequence,
            metrics=zero_metrics,
            accuracy_value=0.0,
            reference_accuracy=reference_accuracy,
            notes=f"execution_failed: {error_type}: {error_message}" if legal else legal_msg,
            repeat_idx=repeat_idx,
            quality_pass=False,
            legal=legal,
        )
        row["execution_success"] = False
        row["error_type"] = error_type
        row["error_message"] = error_message[:500]
    finally:
        if session is not None and hasattr(session, "release"):
            try:
                session.release()
            except Exception:
                pass
    row["resolved_provider_mode"] = exec_state.provider_mode
    row["resolved_graph_optimization_level"] = exec_state.graph_optimization_level
    row["resolved_buffer_strategy"] = exec_state.buffer_strategy
    row["resolved_use_io_binding"] = exec_state.use_io_binding
    row["resolved_sequence_trace"] = json.dumps(exec_state.transition_log, ensure_ascii=False)
    return row


def evaluate_sequence_cached(
    cache: dict[str, dict],
    run_type: str,
    workload: dict,
    sequence: list[str],
    legal: bool,
    legal_msg: str,
    image_paths: list[Path],
    tegra_dir: Path,
    reference_accuracy: float,
    repeat_idx: int,
    notes: str,
    action_name: str | None = None,
) -> dict:
    effective_sequence = sequence if legal else []
    exec_state = resolve_execution_state(workload, effective_sequence)
    cache_key = execution_state_cache_key(exec_state)
    cached = cache.get(cache_key)
    if cached is None:
        cached = evaluate_sequence(
            run_type=run_type,
            workload=workload,
            sequence=effective_sequence,
            legal=legal,
            legal_msg=legal_msg,
            image_paths=image_paths,
            tegra_dir=tegra_dir,
            reference_accuracy=reference_accuracy,
            repeat_idx=repeat_idx,
            notes=notes,
            action_name=action_name,
        )
        cache[cache_key] = cached
    row = dict(cached)
    row["run_type"] = run_type
    row["action"] = action_name or ""
    row["sequence"] = json.dumps(sequence, ensure_ascii=False)
    row["legal"] = legal
    row["quality_pass"] = cached["quality_pass"] if legal else False
    row["execution_success"] = cached.get("execution_success", True) if legal else False
    row["error_type"] = cached.get("error_type", "") if legal else "IllegalSequence"
    row["error_message"] = cached.get("error_message", "") if legal else legal_msg
    row["repeat"] = repeat_idx
    row["notes"] = notes if legal else legal_msg
    row["quantization_type"] = "mixed_fp16_fp32" if "mixed_precision" in sequence else "none"
    row["resolved_cache_key"] = cache_key
    row["resolved_effective_sequence"] = json.dumps(effective_sequence, ensure_ascii=False)
    return row


def summarize_rows(rows: list[dict], group_fields: list[str]) -> list[dict]:
    grouped = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        grouped.setdefault(key, []).append(row)
    summaries = []
    metric_fields = [
        "accuracy_value",
        "accuracy_drop_pct",
        "single_fps",
        "single_p90_ms",
        "offline_fps",
        "offline_p99_ms",
        "memory_mb",
        "cpu_util_pct",
        "accelerator_util_pct",
        "power_w",
        "single_fps_per_w",
        "offline_fps_per_w",
        "temperature_c",
    ]
    for key, items in grouped.items():
        base = {field: value for field, value in zip(group_fields, key)}
        for field in metric_fields:
            values = [float(item[field]) for item in items]
            base[field] = round(median(values), 4)
            base[f"{field}_iqr"] = round(iqr(values), 4)
        base["legal_rate"] = round(sum(1 for i in items if i["legal"]) / len(items), 4)
        base["quality_pass_rate"] = round(sum(1 for i in items if i["quality_pass"]) / len(items), 4)
        base["execution_success_rate"] = round(sum(1 for i in items if i.get("execution_success", True)) / len(items), 4)
        base["num_repeats"] = len(items)
        summaries.append(base)
    return summaries


def collect_images(dataset_dir: str, limit: int) -> list[Path]:
    base = Path(dataset_dir)
    candidates = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        candidates.extend(base.rglob(ext))
    return sorted(candidates)[:limit]


def run_full_pipeline(args) -> None:
    workload = load_json(args.workload)
    action_catalog = load_json(args.action_catalog)
    action_specs = load_action_specs(args.action_catalog)
    hardware_profile = load_json(args.hardware_profile)
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"
    summary_dir = output_dir / "summary"
    plan_dir = output_dir / "planning"
    tegra_dir = output_dir / "tegrastats"
    for d in (raw_dir, summary_dir, plan_dir, tegra_dir):
        d.mkdir(parents=True, exist_ok=True)

    legal_actions = legal_actions_for_workload(workload, action_catalog, action_specs)
    image_paths = collect_images(
        workload["dataset_dir"],
        limit=max(
            32,
            workload["measure_runs"],
            int(workload.get("quality_eval_num_images", 32)),
        ),
    )
    if not image_paths:
        raise RuntimeError(f"no images found under dataset_dir={workload['dataset_dir']}")

    baseline_rows = []
    single_rows = []
    pair_rows = []
    sequence_rows = []

    for repeat_idx in range(1, workload["repeat_runs"] + 1):
        baseline_rows.append(
            evaluate_sequence(
                run_type="baseline",
                workload=workload,
                sequence=[],
                legal=True,
                legal_msg="",
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=workload["reference_accuracy"],
                repeat_idx=repeat_idx,
                notes="baseline measurement",
                action_name=None,
            )
        )
        append_jsonl(raw_dir / "baseline.jsonl", baseline_rows[-1])

    baseline_summary = summarize_rows(
        baseline_rows,
        ["workload_id", "platform", "model_name", "task_family", "task_type", "task_subtype"],
    )[0]
    write_csv(summary_dir / "baseline.csv", [baseline_summary])
    reference_accuracy = workload.get("reference_accuracy", 0.0)
    if reference_accuracy <= 0:
        reference_accuracy = float(baseline_summary["accuracy_value"])

    for action in legal_actions:
        for repeat_idx in range(1, workload["repeat_runs"] + 1):
            row = evaluate_sequence(
                run_type="single_action",
                workload=workload,
                sequence=[action["action_id"]],
                legal=True,
                legal_msg="",
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=repeat_idx,
                notes="single-action measurement",
                action_name=action["action_id"],
            )
            single_rows.append(row)
            append_jsonl(raw_dir / "single_action.jsonl", row)

    single_summary = summarize_rows(
        single_rows,
        ["workload_id", "platform", "model_name", "task_family", "task_type", "task_subtype", "action"],
    )
    write_csv(summary_dir / "single_action.csv", single_summary)

    action_ids = [a["action_id"] for a in legal_actions]
    pair_candidates = []
    for a in action_ids:
        for b in action_ids:
            if a == b:
                continue
            ok, msg = legal_sequence([a, b], workload, action_specs, budget=args.budget)
            if ok:
                pair_candidates.append((a, b))

    for action_a, action_b in pair_candidates:
        for repeat_idx in range(1, args.pair_repeat + 1):
            row = evaluate_sequence(
                run_type="pair_action",
                workload=workload,
                sequence=[action_a, action_b],
                legal=True,
                legal_msg="",
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=repeat_idx,
                notes="pair-action measurement",
                action_name="",
            )
            row["action_a"] = action_a
            row["action_b"] = action_b
            pair_rows.append(row)
            append_jsonl(raw_dir / "pair_action.jsonl", row)

    pair_summary = summarize_rows(
        pair_rows,
        ["workload_id", "platform", "model_name", "task_family", "task_type", "task_subtype", "action_a", "action_b"],
    )
    write_csv(summary_dir / "pair_action.csv", pair_summary)

    baseline_plans = build_baseline_sequences(workload, legal_actions, single_summary, pair_summary, args.budget)
    baseline_plan_rows = []
    for plan_name, plan in baseline_plans.items():
        sequence, legal, legal_msg, sanitize_notes = finalize_sequence_for_workload(
            plan["sequence"],
            workload,
            action_specs,
            args.budget,
        )
        if sanitize_notes:
            plan["raw_sequence"] = clip_sequence_to_budget(plan["sequence"], args.budget)
            plan["sanitized_sequence"] = sequence
            plan["sequence_sanitized"] = True
            prior_reason = str(plan.get("reason", "")).strip()
            sanitize_suffix = " | ".join(sanitize_notes)
            plan["reason"] = f"{prior_reason} [sanitized: {sanitize_suffix}]".strip()
        else:
            plan["sequence_sanitized"] = False
        for repeat_idx in range(1, workload["repeat_runs"] + 1):
            row = evaluate_sequence(
                run_type=plan_name,
                workload=workload,
                sequence=sequence,
                legal=legal,
                legal_msg=legal_msg,
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=repeat_idx,
                notes=plan.get("reason", ""),
                action_name="",
            )
            sequence_rows.append(row)
            append_jsonl(raw_dir / "sequence_results.jsonl", row)
        baseline_plan_rows.append({"planner": plan_name, **plan})
    write_json(plan_dir / "baseline_plans.json", baseline_plan_rows)

    planners = [
        ("llm_direct", args.direct_planner_mode),
        ("llm_augmented", args.augmented_planner_mode),
        ("hire_plan", args.hire_planner_mode),
    ]
    for planner_name, planner_mode in planners:
        planner = LLMPlanner(
            planner_mode=planner_mode,
            budget=args.budget,
            model_name=args.llm_model,
            api_base=args.openai_api_base,
            api_key=args.openai_api_key,
            request_timeout_s=args.planner_timeout_s,
            max_retries=args.planner_max_retries,
            retry_backoff_s=args.planner_retry_backoff_s,
            connect_timeout_s=args.planner_connect_timeout_s,
        )
        try:
            plan = planner.plan(
                workload,
                hardware_profile,
                legal_actions,
                baseline_summary,
                single_summary,
                pair_summary,
                action_specs,
            )
        except Exception as exc:
            if args.planner_error_policy == "raise":
                raise RuntimeError(f"planner_error_blocking: planner={planner_name}: {exc}") from exc
            fallback_sequence = []
            if planner_name == "llm_direct":
                fallback_sequence = LLMPlanner(
                    "mock_direct",
                    args.budget,
                    args.llm_model,
                    request_timeout_s=args.planner_timeout_s,
                    max_retries=args.planner_max_retries,
                    retry_backoff_s=args.planner_retry_backoff_s,
                    connect_timeout_s=args.planner_connect_timeout_s,
                ).plan(
                    workload,
                    hardware_profile,
                    legal_actions,
                    baseline_summary,
                    single_summary,
                    pair_summary,
                    action_specs,
                )["sequence"]
            else:
                fallback_sequence = LLMPlanner(
                    "mock_augmented",
                    args.budget,
                    args.llm_model,
                    request_timeout_s=args.planner_timeout_s,
                    max_retries=args.planner_max_retries,
                    retry_backoff_s=args.planner_retry_backoff_s,
                    connect_timeout_s=args.planner_connect_timeout_s,
                ).plan(
                    workload,
                    hardware_profile,
                    legal_actions,
                    baseline_summary,
                    single_summary,
                    pair_summary,
                    action_specs,
                )["sequence"]
            plan = {
                "sequence": fallback_sequence,
                "reason": f"planner_error_fallback: {exc}",
                "planner_tokens": 0,
                "planner_latency_ms": 0.0,
                "planner_error": str(exc),
                "planner_error_fallback": True,
            }
        raw_sequence = clip_sequence_to_budget(plan["sequence"], args.budget)
        sequence, legal, legal_msg, sanitize_notes = finalize_sequence_for_workload(
            raw_sequence,
            workload,
            action_specs,
            args.budget,
        )
        if sanitize_notes:
            plan["raw_sequence"] = raw_sequence
            plan["sanitized_sequence"] = sequence
            plan["sequence_sanitized"] = True
            prior_reason = str(plan.get("reason", "")).strip()
            sanitize_suffix = " | ".join(sanitize_notes)
            plan["reason"] = f"{prior_reason} [sanitized: {sanitize_suffix}]".strip()
        else:
            plan["sequence_sanitized"] = False
        for repeat_idx in range(1, workload["repeat_runs"] + 1):
            row = evaluate_sequence(
                run_type=planner_name,
                workload=workload,
                sequence=sequence,
                legal=legal,
                legal_msg=legal_msg,
                image_paths=image_paths,
                tegra_dir=tegra_dir,
                reference_accuracy=reference_accuracy,
                repeat_idx=repeat_idx,
                notes=plan.get("reason", ""),
                action_name="",
            )
            row["planner_tokens"] = plan.get("planner_tokens", 0)
            row["planner_latency_ms"] = plan.get("planner_latency_ms", 0.0)
            sequence_rows.append(row)
            append_jsonl(raw_dir / "sequence_results.jsonl", row)
        write_json(plan_dir / f"{planner_name}_plan.json", plan)

    sequence_summary = summarize_rows(
        sequence_rows,
        ["run_type", "workload_id", "platform", "model_name", "task_family", "task_type", "task_subtype", "sequence"],
    )
    write_csv(summary_dir / "sequence_results.csv", sequence_summary)

    final_manifest = {
        "workload_id": workload["workload_id"],
        "output_dir": str(output_dir),
        "baseline_summary": str(summary_dir / "baseline.csv"),
        "single_summary": str(summary_dir / "single_action.csv"),
        "pair_summary": str(summary_dir / "pair_action.csv"),
        "sequence_summary": str(summary_dir / "sequence_results.csv"),
        "execution_semantics": "ordered_stateful_sequence_v2",
        "plans": [
            str(plan_dir / "baseline_plans.json"),
            str(plan_dir / "llm_direct_plan.json"),
            str(plan_dir / "llm_augmented_plan.json"),
            str(plan_dir / "hire_plan_plan.json"),
        ],
    }
    write_json(output_dir / "manifest.json", final_manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single-model full benchmark pipeline on RK3588.")
    parser.add_argument("--workload", required=True, help="Path to the RK3588 single-model workload JSON.")
    parser.add_argument("--action-catalog", required=True, help="Path to the action catalog JSON.")
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl", help="Reserved for metadata only; pass a single-board JSON if desired.")
    parser.add_argument("--output-dir", default="outputs/rk3588_single_model", help="Output directory for raw and summary results.")
    parser.add_argument("--budget", type=int, default=3, help="Sequence budget K. Use 0 or a negative value for unbounded planner length.")
    parser.add_argument("--pair-repeat", type=int, default=3, help="Repeat count for pair-action evaluation.")
    parser.add_argument("--direct-planner-mode", default="mock_direct", choices=["mock_direct", "openai_direct"], help="Planner mode for LLM-Direct.")
    parser.add_argument("--augmented-planner-mode", default="mock_augmented", choices=["mock_augmented", "openai_augmented"], help="Planner mode for LLM-Augmented.")
    parser.add_argument("--hire-planner-mode", default="mock_augmented", choices=["mock_augmented", "openai_hire_plan"], help="Planner mode for HiRE-Plan.")
    parser.add_argument("--llm-model", default="gpt-5", help="OpenAI model name for planner calls.")
    parser.add_argument("--openai-api-base", default="https://api.openai.com/v1/responses", help="OpenAI Responses API endpoint.")
    parser.add_argument("--openai-api-key", default="", help="Optional API key override. If omitted, use OPENAI_API_KEY.")
    parser.add_argument("--planner-timeout-s", type=int, default=300, help="Curl timeout for planner API requests in seconds.")
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30, help="Curl connect timeout for planner API requests in seconds.")
    parser.add_argument("--planner-max-retries", type=int, default=4, help="Maximum planner API retries before using fallback.")
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0, help="Linear backoff base in seconds between planner retries.")
    parser.add_argument(
        "--planner-error-policy",
        default="fallback",
        choices=["fallback", "raise"],
        help="Whether planner failures should silently fall back to mock sequences or fail the benchmark immediately.",
    )
    args = parser.parse_args()

    hardware_profile = args.hardware_profile
    if hardware_profile.endswith(".jsonl"):
        rows = []
        with open(hardware_profile, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        matched = [r for r in rows if r.get("hardware_id") == "rockchip_devboard"]
        if not matched:
            raise RuntimeError("could not find rockchip_devboard in hardware profile jsonl")
        tmp_path = Path(args.output_dir) / "hardware_profile_expanded.json"
        write_json(tmp_path, matched[0])
        args.hardware_profile = str(tmp_path)
    run_full_pipeline(args)


if __name__ == "__main__":
    main()
