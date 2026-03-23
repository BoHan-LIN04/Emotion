from __future__ import annotations

from dataclasses import dataclass

import torch

from llm_emotion_sae.model.qwen import QwenHookedModel
from llm_emotion_sae.sae.standard_sae import StandardSAE


def first_token_id(tokenizer, text: str) -> tuple[int, list[int]]:
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise ValueError(f"Could not tokenize target text: {text!r}")
    return int(token_ids[0]), token_ids


@dataclass
class AttributionResult:
    prompt: str
    target_token: str
    baseline_token: str
    target_token_id: int
    baseline_token_id: int
    multi_token_target: bool
    multi_token_baseline: bool
    logit_diff: float
    top_positive: list[dict]
    top_negative: list[dict]


def feature_attribution_scores(
    *,
    sae: StandardSAE,
    hidden_last: torch.Tensor,
    grad_last: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes = sae.encode(hidden_last.unsqueeze(0)).squeeze(0).detach()
    projections = torch.mv(sae.decoder.detach(), grad_last)
    attributions = codes * projections
    return attributions, codes, projections


def compute_feature_attributions(
    *,
    qwen: QwenHookedModel,
    sae: StandardSAE,
    prompt: str,
    target_token: str,
    baseline_token: str,
    top_k: int = 10,
) -> AttributionResult:
    tokenizer = qwen.tokenizer
    target_id, target_ids = first_token_id(tokenizer, target_token)
    baseline_id, baseline_ids = first_token_id(tokenizer, baseline_token)

    prompt_text = qwen.build_chat_prompt(prompt)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(qwen.device)

    qwen.model.zero_grad(set_to_none=True)
    bucket: dict[str, torch.Tensor] = {}

    def _hook(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        bucket["hidden"] = hidden
        hidden.retain_grad()
        return output

    handle = qwen.hooked_layer.register_forward_hook(_hook)
    try:
        outputs = qwen.model(**inputs)
        logits = outputs.logits[:, -1, :]
        scalar = logits[0, target_id] - logits[0, baseline_id]
        scalar.backward()
    finally:
        handle.remove()

    hidden_last = bucket["hidden"][0, -1, :].detach()
    grad_last = bucket["hidden"].grad[0, -1, :].detach()
    attributions, codes, projections = feature_attribution_scores(
        sae=sae,
        hidden_last=hidden_last,
        grad_last=grad_last,
    )

    top_k = min(top_k, attributions.numel())
    pos_values, pos_indices = torch.topk(attributions, k=top_k)
    neg_values, neg_indices = torch.topk(-attributions, k=top_k)

    top_positive = [
        {
            "feature_id": int(fid),
            "attribution": float(value),
            "activation": float(codes[fid]),
            "projection": float(projections[fid]),
        }
        for value, fid in zip(pos_values.tolist(), pos_indices.tolist())
    ]
    top_negative = [
        {
            "feature_id": int(fid),
            "attribution": float(-value),
            "activation": float(codes[fid]),
            "projection": float(projections[fid]),
        }
        for value, fid in zip(neg_values.tolist(), neg_indices.tolist())
    ]

    return AttributionResult(
        prompt=prompt,
        target_token=target_token,
        baseline_token=baseline_token,
        target_token_id=target_id,
        baseline_token_id=baseline_id,
        multi_token_target=len(target_ids) > 1,
        multi_token_baseline=len(baseline_ids) > 1,
        logit_diff=float(scalar.detach().cpu().item()),
        top_positive=top_positive,
        top_negative=top_negative,
    )
