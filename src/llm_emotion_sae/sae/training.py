from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from llm_emotion_sae.sae.standard_sae import StandardSAE


@dataclass
class GhostGradConfig:
    enabled: bool = False
    dead_after_steps: int = 5_000
    coef: float = 1e-2
    warmup_steps: int = 2_000
    max_features: int = 2_048


def reconstruction_loss(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(recon, x)


def explained_variance(x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    residual = x - recon
    var_x = torch.var(x, dim=0, unbiased=False).sum()
    var_residual = torch.var(residual, dim=0, unbiased=False).sum()
    return 1.0 - (var_residual / torch.clamp(var_x, min=1e-8))


def sparsity_loss(codes: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    decoder_norm = torch.norm(decoder, dim=1)
    return (codes * decoder_norm.unsqueeze(0)).mean()


def average_active_features(codes: torch.Tensor) -> torch.Tensor:
    return (codes > 0).float().sum(dim=1).mean()


def update_last_active_from_codes(last_active_step: torch.Tensor, codes: torch.Tensor, step: int) -> None:
    with torch.no_grad():
        active = torch.where(torch.any(codes > 0, dim=0))[0]
        last_active_step[active] = step


def dead_features(last_active_step: torch.Tensor, step: int, dead_after_steps: int) -> torch.Tensor:
    return torch.where(step - last_active_step > dead_after_steps)[0]


def ghost_gradient_loss(
    sae: StandardSAE,
    x: torch.Tensor,
    recon: torch.Tensor,
    pre_activations: torch.Tensor,
    dead_feature_ids: torch.Tensor,
    coef: float,
) -> torch.Tensor:
    if coef <= 0 or dead_feature_ids.numel() == 0:
        return x.new_zeros(())

    ghost_pre = pre_activations[:, dead_feature_ids]
    ghost_act = torch.exp(torch.clamp(ghost_pre, max=12.0))
    ghost_decoder = sae.decoder[dead_feature_ids]
    ghost_recon = ghost_act @ ghost_decoder
    residual_target = x.detach() - recon.detach()
    return coef * F.mse_loss(ghost_recon, residual_target)


def build_optimizer(
    sae: StandardSAE,
    *,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=weight_decay)
