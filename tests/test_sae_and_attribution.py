from __future__ import annotations

import torch

from llm_emotion_sae.causal.attribution import feature_attribution_scores
from llm_emotion_sae.sae.standard_sae import StandardSAE, StandardSAEConfig
from llm_emotion_sae.sae.training import reconstruction_loss, sparsity_loss


def test_sae_forward_and_losses_backward():
    sae = StandardSAE(StandardSAEConfig(input_dim=4, num_features=6))
    x = torch.randn(8, 4, requires_grad=False)
    recon, aux = sae(x)
    loss = reconstruction_loss(x, recon) + 0.1 * sparsity_loss(aux["codes"], sae.decoder)
    loss.backward()
    assert sae.encoder.grad is not None
    assert sae.decoder.grad is not None


def test_feature_attribution_scores_shape():
    sae = StandardSAE(StandardSAEConfig(input_dim=3, num_features=5))
    hidden = torch.randn(3)
    grad = torch.randn(3)
    attributions, codes, projections = feature_attribution_scores(
        sae=sae,
        hidden_last=hidden,
        grad_last=grad,
    )
    assert attributions.shape == (5,)
    assert codes.shape == (5,)
    assert projections.shape == (5,)

