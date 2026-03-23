from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StandardSAEConfig:
    input_dim: int
    num_features: int
    activation: str = "relu"


class StandardSAE(nn.Module):
    def __init__(self, cfg: StandardSAEConfig):
        super().__init__()
        self.cfg = cfg
        self.input_dim = int(cfg.input_dim)
        self.num_features = int(cfg.num_features)
        self.activation_name = cfg.activation

        self.encoder = nn.Parameter(torch.empty(self.num_features, self.input_dim))
        self.encoder_bias = nn.Parameter(torch.zeros(self.num_features))
        self.decoder = nn.Parameter(torch.empty(self.num_features, self.input_dim))
        self.decoder_bias = nn.Parameter(torch.zeros(self.input_dim))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder, a=5**0.5)
        nn.init.kaiming_uniform_(self.decoder, a=5**0.5)

    def pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.encoder, self.encoder_bias)

    def activate(self, pre_activations: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "relu":
            return torch.relu(pre_activations)
        raise ValueError(f"Unsupported activation: {self.activation_name}")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.pre_activations(x))

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return codes @ self.decoder + self.decoder_bias

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pre = self.pre_activations(x)
        codes = self.activate(pre)
        recon = self.decode(codes)
        return recon, {"pre_activations": pre, "codes": codes}

    def feature_activation(self, x: torch.Tensor, feature_id: int) -> torch.Tensor:
        pre = x @ self.encoder[int(feature_id)] + self.encoder_bias[int(feature_id)]
        return self.activate(pre)

    def to_checkpoint(self) -> dict:
        return {
            "cfg": {
                "input_dim": self.input_dim,
                "num_features": self.num_features,
                "activation": self.activation_name,
            },
            "state_dict": self.state_dict(),
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, map_location: str | torch.device = "cpu") -> "StandardSAE":
        model = cls(StandardSAEConfig(**checkpoint["cfg"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return model.to(map_location)

