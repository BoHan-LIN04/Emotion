from __future__ import annotations

import torch.nn as nn

from llm_emotion_sae.model.qwen import infer_default_layer, resolve_layer_stack


class FakeModelA(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])


class FakeModelB(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])


def test_resolve_layer_stack_prefers_model_layers():
    model = FakeModelA()
    layers = resolve_layer_stack(model)
    assert len(layers) == 4


def test_resolve_layer_stack_falls_back_to_transformer_h():
    model = FakeModelB()
    layers = resolve_layer_stack(model)
    assert len(layers) == 3


def test_infer_default_layer_uses_middle():
    assert infer_default_layer(28) == 14

