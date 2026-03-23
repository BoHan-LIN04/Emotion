from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

from llm_emotion_sae.utils.torch_utils import parse_attn_impl, parse_dtype


def resolve_layer_stack(model) -> list:
    candidates = [
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "model", None),
        getattr(model, "transformer", None),
        model,
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        layers = getattr(candidate, "layers", None)
        if layers is not None:
            return layers
        layers = getattr(candidate, "h", None)
        if layers is not None:
            return layers
    raise AttributeError("Could not locate transformer layer stack on the loaded model.")


def resolve_input_device(model) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def infer_default_layer(num_layers: int) -> int:
    return max(0, num_layers // 2)


def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm_with_fallback(
    model_name: str,
    *,
    dtype: torch.dtype,
    attn_impl: str | None,
    device_map: str = "auto",
    trust_remote_code: bool = True,
):
    from transformers import AutoModelForCausalLM

    kwargs = {
        "torch_dtype": dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        return model, attn_impl
    except ImportError as exc:
        message = str(exc).lower()
        if attn_impl == "flash_attention_2" and ("flash_attn" in message or "flashattention2" in message):
            fallback = "sdpa" if torch.cuda.is_available() else "eager"
            kwargs["attn_implementation"] = fallback
            print(
                "[QwenHookedModel] flash_attention_2 unavailable, "
                f"falling back to attn_implementation={fallback}",
                flush=True,
            )
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            return model, fallback
        raise


class QwenHookedModel:
    """A lightweight HuggingFace wrapper for residual stream capture on Qwen-style models."""

    def __init__(
        self,
        model_name: str,
        layer_idx: int | None = None,
        dtype: str = "bfloat16",
        attn_impl: str | None = "sdpa",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        use_cache: bool = False,
    ) -> None:
        self.model_name = model_name
        self.dtype = parse_dtype(dtype)
        self.attn_impl = parse_attn_impl(attn_impl)
        self.tokenizer = load_tokenizer(model_name, trust_remote_code=trust_remote_code)

        self.model, self.attn_impl = load_causal_lm_with_fallback(
            model_name=model_name,
            dtype=self.dtype,
            attn_impl=self.attn_impl,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        self.model.config.use_cache = use_cache

        self.layers = resolve_layer_stack(self.model)
        self.num_layers = len(self.layers)
        chosen_layer = infer_default_layer(self.num_layers) if layer_idx is None else int(layer_idx)
        if chosen_layer < 0:
            chosen_layer = self.num_layers + chosen_layer
        if not 0 <= chosen_layer < self.num_layers:
            raise ValueError(f"layer_idx out of range: {chosen_layer}, num_layers={self.num_layers}")
        self.layer_idx = chosen_layer
        self.hidden_size = int(getattr(self.model.config, "hidden_size"))

    @property
    def hooked_layer(self):
        return self.layers[self.layer_idx]

    @property
    def device(self) -> torch.device:
        return resolve_input_device(self.model)

    def encode_batch(self, texts: list[str], max_length: int, device: str | None = None) -> dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        target_device = torch.device(device) if device else self.device
        return {k: v.to(target_device) for k, v in inputs.items()}

    def build_chat_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return rendered
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt

    @contextmanager
    def capture_residual(self) -> Iterator[dict[str, torch.Tensor]]:
        bucket: dict[str, torch.Tensor] = {}

        def _hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            bucket["hidden"] = hidden
            return output

        handle = self.hooked_layer.register_forward_hook(_hook)
        try:
            yield bucket
        finally:
            handle.remove()

    @torch.inference_mode()
    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        with self.capture_residual() as bucket:
            _ = self.model(**inputs)
        return bucket["hidden"]

