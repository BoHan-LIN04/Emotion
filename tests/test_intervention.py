from __future__ import annotations

import torch
import torch.nn as nn

from llm_emotion_sae.causal.intervention import ResidualFeatureIntervener


def test_residual_feature_intervener_changes_last_token():
    layer = nn.Identity()
    x = torch.zeros(1, 3, 4)
    intervener = ResidualFeatureIntervener(
        layer_module=layer,
        encoder_weight=torch.ones(4),
        encoder_bias=torch.tensor(0.0),
        decoder_feature=torch.ones(4),
        target_activation=2.0,
        apply_to="last_token",
    )

    with intervener.apply():
        y = layer(x)

    assert torch.allclose(y[:, :-1, :], x[:, :-1, :])
    assert not torch.allclose(y[:, -1, :], x[:, -1, :])

