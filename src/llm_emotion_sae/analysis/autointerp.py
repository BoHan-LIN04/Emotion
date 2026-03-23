from __future__ import annotations

import json
from typing import Any

import torch

from llm_emotion_sae.analysis.feature_stats import load_samples
from llm_emotion_sae.model.qwen import load_causal_lm_with_fallback, load_tokenizer
from llm_emotion_sae.utils.text import keyword_summary
from llm_emotion_sae.utils.torch_utils import parse_attn_impl, parse_dtype


def build_heuristic_description(label_name: str, examples: list[dict[str, Any]]) -> dict[str, Any]:
    keywords = keyword_summary([example["text"] for example in examples], top_k=10)
    if keywords:
        summary = f"{label_name} related concept around: {', '.join(keywords[:5])}"
    else:
        summary = f"{label_name} related feature with diffuse context"
    return {
        "description": summary,
        "keywords": keywords,
        "rubric_score": None,
        "method": "heuristic",
    }


def judge_with_local_qwen(
    *,
    judge_model_name: str,
    dtype: str,
    attn_impl: str | None,
    label_name: str,
    feature_id: int,
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    tokenizer = load_tokenizer(judge_model_name, trust_remote_code=True)
    model, _ = load_causal_lm_with_fallback(
        judge_model_name,
        dtype=parse_dtype(dtype),
        attn_impl=parse_attn_impl(attn_impl),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    prompt = (
        "You are analyzing an SAE feature for mechanistic interpretability.\n"
        f"Target label: {label_name}\n"
        f"Feature ID: {feature_id}\n"
        "Look at the top activating texts and provide a compact JSON object with keys "
        "`description`, `evidence`, and `rubric_score` where rubric_score is in [0, 3].\n"
        "Top activating examples:\n"
        + "\n".join(f"- {row['text']}" for row in examples[:12])
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=192,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    try:
        parsed = json.loads(text)
        parsed["method"] = "local_qwen_judge"
        return parsed
    except Exception:
        heuristic = build_heuristic_description(label_name, examples)
        heuristic["method"] = "local_qwen_judge_fallback"
        heuristic["raw_text"] = text
        return heuristic


def generate_feature_interpretation(
    *,
    label_name: str,
    feature_id: int,
    examples: list[dict[str, Any]],
    judge_model_name: str | None,
    dtype: str,
    attn_impl: str | None,
) -> dict[str, Any]:
    if not judge_model_name:
        return build_heuristic_description(label_name, examples)
    return judge_with_local_qwen(
        judge_model_name=judge_model_name,
        dtype=dtype,
        attn_impl=attn_impl,
        label_name=label_name,
        feature_id=feature_id,
        examples=examples,
    )

