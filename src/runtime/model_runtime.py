from __future__ import annotations

import hashlib

from src.runtime.measure_nvidia import now, peak_memory_mb, synchronize
from src.runtime.quality_check import basic_generation_valid


ACTION_GAIN = {
    "sdpa_attention": {"ttft": 0.91, "decode": 1.10, "mem": 0.96},
    "kv_cache": {"ttft": 0.96, "decode": 1.08, "mem": 0.92},
    "static_padding_128": {"ttft": 0.97, "decode": 1.05, "mem": 0.97},
    "static_padding_256": {"ttft": 0.99, "decode": 1.06, "mem": 0.98},
    "prefill_chunking_512": {"ttft": 0.92, "decode": 1.03, "mem": 0.9},
    "inference_mode": {"ttft": 0.98, "decode": 1.02, "mem": 0.99},
}

PAIR_BONUS = {
    frozenset({"sdpa_attention", "kv_cache"}): 1.025,
    frozenset({"sdpa_attention", "static_padding_256"}): 1.015,
    frozenset({"kv_cache", "static_padding_256"}): 1.02,
    frozenset({"prefill_chunking_512", "kv_cache"}): 1.03,
}


def _noise_from_prompt(prompt_text: str) -> float:
    digest = hashlib.md5(prompt_text.encode("utf-8")).hexdigest()  # noqa: S324
    val = int(digest[:4], 16) / 65535.0
    return 0.98 + val * 0.04


def _base_metrics(workload_cfg) -> tuple[float, float, float]:
    prompt_len = workload_cfg.prompt_len
    batch = workload_cfg.batch_size
    gen_len = workload_cfg.gen_len
    ttft_ms = 70 + 0.06 * prompt_len + 4 * batch
    decode_tps = max(180 - 0.03 * prompt_len - 8 * batch, 15)
    e2e_ms = ttft_ms + (gen_len / decode_tps) * 1000
    return ttft_ms, e2e_ms, decode_tps


def run_generation(model_ctx: dict, prompt_text: str, workload_cfg, adapter) -> dict:
    if model_ctx.get("model") is not None and model_ctx.get("tokenizer") is not None:
        return run_generation_real(model_ctx, prompt_text, workload_cfg, adapter)

    actions = model_ctx.get("actions", [])
    synchronize()
    t0 = now()

    ttft_ms, e2e_ms, decode_tps = _base_metrics(workload_cfg)
    mem_mb = adapter.get_peak_memory_mb() or 12000.0
    prompt_noise = _noise_from_prompt(prompt_text)

    ttft_scale = 1.0
    decode_scale = 1.0
    mem_scale = 1.0
    for action in actions:
        gain = ACTION_GAIN.get(action, {})
        ttft_scale *= gain.get("ttft", 1.0)
        decode_scale *= gain.get("decode", 1.0)
        mem_scale *= gain.get("mem", 1.0)

    for i in range(len(actions)):
        for j in range(i + 1, len(actions)):
            pair_scale = PAIR_BONUS.get(frozenset({actions[i], actions[j]}), 1.0)
            decode_scale *= pair_scale

    ttft_ms = ttft_ms * ttft_scale * prompt_noise
    decode_tps = decode_tps * decode_scale / prompt_noise
    e2e_ms = ttft_ms + (workload_cfg.gen_len / max(decode_tps, 1e-6)) * 1000
    peak_mem = mem_mb * mem_scale

    synchronize()
    _ = now() - t0

    generated_text = f"mock output for {workload_cfg.workload_id} with {','.join(actions) or 'baseline'}"
    quality_ok = basic_generation_valid(generated_text, workload_cfg.gen_len)
    return {
        "ttft_ms": round(ttft_ms, 4),
        "e2e_ms": round(e2e_ms, 4),
        "decode_tps": round(decode_tps, 4),
        "peak_mem_mb": round(max(peak_mem, peak_memory_mb()), 4),
        "output_tokens": workload_cfg.gen_len,
        "quality_ok": quality_ok,
        "generated_text": generated_text,
    }


def _pad_inputs(inputs, tokenizer, pad_to_multiple_of: int):
    if pad_to_multiple_of <= 0:
        return inputs
    input_ids = inputs["input_ids"]
    attn = inputs["attention_mask"]
    seq_len = input_ids.shape[1]
    target = ((seq_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    if target == seq_len:
        return inputs
    pad_len = target - seq_len
    import torch

    pad_id = tokenizer.pad_token_id
    input_pad = torch.full((input_ids.shape[0], pad_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
    attn_pad = torch.zeros((attn.shape[0], pad_len), dtype=attn.dtype, device=attn.device)
    return {
        "input_ids": torch.cat([input_pad, input_ids], dim=1),
        "attention_mask": torch.cat([attn_pad, attn], dim=1),
    }


def run_generation_real(model_ctx: dict, prompt_text: str, workload_cfg, adapter) -> dict:
    import torch

    tokenizer = model_ctx["tokenizer"]
    model = model_ctx["model"]
    device = model_ctx["device"]
    use_cache = model_ctx.get("use_cache", False)
    pad_to_multiple = model_ctx.get("pad_to_multiple_of_override")
    prefill_chunk_size = model_ctx.get("prefill_chunk_size")
    inference_mode = model_ctx.get("inference_mode", False)

    tokenize = tokenizer(
        [prompt_text] * workload_cfg.batch_size,
        return_tensors="pt",
        truncation=True,
        max_length=workload_cfg.prompt_len,
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in tokenize.items()}
    if pad_to_multiple:
        inputs = _pad_inputs(inputs, tokenizer, pad_to_multiple)

    def _ctx():
        return torch.inference_mode() if inference_mode else torch.no_grad()

    try:
        torch.cuda.reset_peak_memory_stats(device)
    except Exception:  # noqa: BLE001
        pass
    synchronize()
    t0 = now()
    with _ctx():
        if prefill_chunk_size and inputs["input_ids"].shape[1] > prefill_chunk_size:
            outputs = None
            past = None
            seq_len = inputs["input_ids"].shape[1]
            for end in range(prefill_chunk_size, seq_len + prefill_chunk_size, prefill_chunk_size):
                chunk_end = min(end, seq_len)
                chunk_start = max(0, chunk_end - prefill_chunk_size)
                chunk_ids = inputs["input_ids"][:, chunk_start:chunk_end]
                chunk_mask = inputs["attention_mask"][:, :chunk_end]
                if past is None:
                    outputs = model(input_ids=chunk_ids, attention_mask=chunk_mask, use_cache=True)
                else:
                    outputs = model(input_ids=chunk_ids, attention_mask=chunk_mask, use_cache=True, past_key_values=past)
                past = outputs.past_key_values
        else:
            outputs = model(**inputs, use_cache=use_cache)
            past = outputs.past_key_values if use_cache else None
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    synchronize()
    t1 = now()

    generated = 1
    generated_tokens = [next_token]
    current_ids = inputs["input_ids"]
    current_mask = inputs["attention_mask"]
    while generated < workload_cfg.gen_len:
        with _ctx():
            if use_cache and past is not None:
                step_inputs = {"input_ids": next_token, "use_cache": True, "past_key_values": past}
                outputs = model(**step_inputs)
                past = outputs.past_key_values
            else:
                current_ids = torch.cat([current_ids, next_token], dim=1)
                current_mask = torch.cat(
                    [current_mask, torch.ones((current_mask.shape[0], 1), dtype=current_mask.dtype, device=device)],
                    dim=1,
                )
                outputs = model(input_ids=current_ids, attention_mask=current_mask, use_cache=False)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated_tokens.append(next_token)
        generated += 1
    synchronize()
    t2 = now()

    full_tokens = torch.cat(generated_tokens, dim=1)
    generated_text = tokenizer.batch_decode(full_tokens, skip_special_tokens=True)[0]
    return {
        "ttft_ms": round((t1 - t0) * 1000, 4),
        "e2e_ms": round((t2 - t0) * 1000, 4),
        "decode_tps": round(max((workload_cfg.gen_len - 1) / max(t2 - t1, 1e-6), 0.0), 4),
        "peak_mem_mb": round(max(adapter.get_peak_memory_mb(), peak_memory_mb()), 4),
        "output_tokens": workload_cfg.gen_len,
        "quality_ok": basic_generation_valid(generated_text, workload_cfg.gen_len),
        "generated_text": generated_text,
    }
