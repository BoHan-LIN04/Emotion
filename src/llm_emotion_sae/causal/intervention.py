from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


class ResidualFeatureIntervener:
    def __init__(
        self,
        *,
        layer_module,
        encoder_weight: torch.Tensor,
        encoder_bias: torch.Tensor,
        decoder_feature: torch.Tensor,
        target_activation: float,
        apply_to: str = "last_token",
    ) -> None:
        self.layer_module = layer_module
        self.encoder_weight = encoder_weight.detach().cpu()
        self.encoder_bias = encoder_bias.detach().cpu()
        self.decoder_feature = decoder_feature.detach().cpu()
        self.target_activation = float(target_activation)
        self.apply_to = apply_to

        self._w = None
        self._b = None
        self._d = None

    def _ensure_device(self, device: torch.device, dtype: torch.dtype) -> None:
        if self._w is not None and self._w.device == device and self._w.dtype == dtype:
            return
        self._w = self.encoder_weight.to(device=device, dtype=dtype)
        self._b = self.encoder_bias.to(device=device, dtype=dtype)
        self._d = self.decoder_feature.to(device=device, dtype=dtype)

    def _apply_edit(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden.shape
        self._ensure_device(hidden.device, hidden.dtype)
        modified = hidden.clone()

        if hidden.ndim == 3 and self.apply_to == "last_token":
            current = hidden[:, -1, :] @ self._w + self._b
            current = torch.relu(current)
            delta = (torch.full_like(current, self.target_activation) - current).unsqueeze(-1)
            modified[:, -1, :] = hidden[:, -1, :] + delta * self._d
            return modified

        flat = hidden.reshape(-1, orig_shape[-1])
        current = flat @ self._w + self._b
        current = torch.relu(current)
        delta = (torch.full_like(current, self.target_activation) - current).unsqueeze(-1)
        flat_modified = flat + delta * self._d
        return flat_modified.reshape(orig_shape)

    def _hook(self, _module, _args, output):
        if isinstance(output, tuple):
            hidden = output[0]
            tail = output[1:]
            return (self._apply_edit(hidden), *tail)
        return self._apply_edit(output)

    @contextmanager
    def apply(self) -> Iterator[None]:
        handle = self.layer_module.register_forward_hook(self._hook)
        try:
            yield
        finally:
            handle.remove()
