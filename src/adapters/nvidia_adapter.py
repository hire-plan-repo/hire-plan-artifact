from __future__ import annotations

import subprocess

from src.adapters.base_adapter import BaseAdapter
from src.common.schema import WorkloadConfig


class NvidiaAdapter(BaseAdapter):
    ACTION_MEMORY_DELTA = {
        "sdpa_attention": -0.04,
        "kv_cache": -0.08,
        "static_padding_128": -0.03,
        "static_padding_256": -0.02,
        "prefill_chunking_512": -0.06,
        "inference_mode": -0.01,
    }

    def apply_action(self, action_name: str, model_ctx: dict, workload: WorkloadConfig) -> None:
        super().apply_action(action_name, model_ctx, workload)
        model_ctx.setdefault("actions", [])
        if action_name not in model_ctx["actions"]:
            model_ctx["actions"].append(action_name)
        if self.hardware.execution_mode == "transformers_real":
            if action_name == "sdpa_attention":
                model_ctx["attn_implementation"] = "sdpa"
                if model_ctx.get("model") is not None:
                    model_ctx["model"].config._attn_implementation = "sdpa"
            elif action_name == "kv_cache":
                model_ctx["use_cache"] = True
            elif action_name == "static_padding":
                model_ctx["pad_to_multiple_of_override"] = workload.pad_to_multiple_of or 128
            elif action_name == "static_padding_128":
                model_ctx["pad_to_multiple_of_override"] = 128
            elif action_name == "static_padding_256":
                model_ctx["pad_to_multiple_of_override"] = 256
            elif action_name == "prefill_chunking_512":
                model_ctx["prefill_chunk_size"] = 512
                model_ctx["use_cache"] = True
            elif action_name == "inference_mode":
                model_ctx["inference_mode"] = True

    def get_peak_memory_mb(self) -> float:
        base = 12000.0
        ratio = 1.0
        for action in self.active_actions:
            ratio += self.ACTION_MEMORY_DELTA.get(action, 0.0)
        return max(base * ratio, 1000.0)

    def get_runtime_info(self) -> dict:
        info = super().get_runtime_info()
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            info["device_name"] = (out.stdout or "").strip()
        except Exception:  # noqa: BLE001
            info["device_name"] = "unknown"
        return info

    def load_model(self, workload: WorkloadConfig) -> dict:
        model_ctx = super().load_model(workload)
        model_ctx["actions"] = []
        if self.hardware.execution_mode != "transformers_real":
            return model_ctx
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = workload.model_path or workload.model_name
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        model.to(self.hardware.device)
        model.eval()
        model_ctx.update(
            {
                "tokenizer": tokenizer,
                "model": model,
                "device": self.hardware.device,
                "use_cache": False,
                "pad_to_multiple_of_override": None,
                "prefill_chunk_size": None,
                "inference_mode": False,
                "attn_implementation": "eager",
            }
        )
        return model_ctx

    def reset_runtime_state(self, model_ctx: dict) -> None:
        super().reset_runtime_state(model_ctx)
        if self.hardware.execution_mode == "transformers_real":
            model_ctx["use_cache"] = False
            model_ctx["pad_to_multiple_of_override"] = None
            model_ctx["prefill_chunk_size"] = None
            model_ctx["inference_mode"] = False
            model_ctx["attn_implementation"] = "eager"
            if model_ctx.get("model") is not None:
                model_ctx["model"].config._attn_implementation = "eager"
