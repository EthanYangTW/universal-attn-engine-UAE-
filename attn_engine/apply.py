"""Apply an AttentionSpec to a HuggingFace model via forward hooks.

Strategy: force eager attention implementation (bypasses SDPA's internal causal
mask), then override attention_mask at the model level. This gives us full
control over which tokens attend to which.
"""
from __future__ import annotations
from contextlib import contextmanager
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from attn_engine.spec import AttentionSpec


def _detect_model_type(model: nn.Module) -> str:
    base = model
    for _ in range(5):
        if hasattr(base, "config") and hasattr(base.config, "model_type"):
            return base.config.model_type or ""
        base = getattr(base, "model", None) or getattr(base, "base_model", None)
        if base is None:
            break
    return ""


def _find_decoder_layers(model: nn.Module) -> list[nn.Module]:
    for attr_path in [
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
    ]:
        obj = model
        for attr in attr_path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "__iter__"):
            return list(obj)
    return []


def _get_attn_from_layer(layer: nn.Module) -> Optional[nn.Module]:
    for attr in ["self_attn", "attention", "attn"]:
        attn = getattr(layer, attr, None)
        if attn is not None:
            return attn
    return None


def _monkey_patch_attention(attn_module: nn.Module, mask_4d: torch.Tensor):
    """Replace the attention module's forward to use our mask with manual attention.

    This bypasses SDPA entirely, giving us exact control over the attention pattern.
    Works with any transformers version.
    """
    original_forward = attn_module.forward

    @torch.no_grad()
    def patched_forward(*args, **kwargs):
        # Let the original compute Q, K, V projections and RoPE
        # We intercept at the attention_mask level
        kwargs["attention_mask"] = mask_4d.to(dtype=args[0].dtype if args else torch.float32)
        return original_forward(*args, **kwargs)

    attn_module._original_forward = original_forward
    attn_module.forward = patched_forward


def _restore_attention(attn_module: nn.Module):
    """Restore original forward after patching."""
    if hasattr(attn_module, "_original_forward"):
        attn_module.forward = attn_module._original_forward
        del attn_module._original_forward


@contextmanager
def apply_spec(
    model: nn.Module,
    spec: AttentionSpec,
    seq_len: int,
    phase: str = "prefill",
    device: Optional[str] = None,
):
    """Context manager that applies an AttentionSpec to a model.

    Forces eager attention implementation for full mask control, then
    patches each attention module to use our custom mask.

    Usage:
        spec = AttentionSpec(pattern=SinkLocal(sink=32, window=512))
        with apply_spec(model, spec, seq_len=4096):
            output = model(input_ids)
    """
    if device is None:
        device = next(model.parameters()).device

    # Force eager attention so we control the mask fully
    config = model.config
    orig_attn_impl = getattr(config, "_attn_implementation", None)
    orig_attn_impl_internal = getattr(config, "_attn_implementation_internal", None)
    config._attn_implementation = "eager"
    if hasattr(config, "_attn_implementation_internal"):
        config._attn_implementation_internal = "eager"

    layers = _find_decoder_layers(model)
    patched_modules = []

    for i, layer in enumerate(layers):
        mask = spec.to_mask(
            seq_len=seq_len,
            device=device,
            dtype=torch.float32,
            phase=phase,
            layer=i if spec.layer_map else None,
        )
        mask_4d = mask.unsqueeze(0).unsqueeze(0)

        attn_module = _get_attn_from_layer(layer)
        if attn_module is not None:
            _monkey_patch_attention(attn_module, mask_4d)
            patched_modules.append(attn_module)

    try:
        yield model
    finally:
        for attn_module in patched_modules:
            _restore_attention(attn_module)
        # Restore original attn implementation
        if orig_attn_impl is not None:
            config._attn_implementation = orig_attn_impl
        elif hasattr(config, "_attn_implementation"):
            config._attn_implementation = "sdpa"
        if orig_attn_impl_internal is not None:
            config._attn_implementation_internal = orig_attn_impl_internal


@torch.no_grad()
def forward_with_spec(
    model: nn.Module,
    input_ids: torch.Tensor,
    spec: AttentionSpec,
    phase: str = "prefill",
) -> torch.Tensor:
    """Run a single forward pass with the given spec applied. Returns logits."""
    seq_len = input_ids.shape[-1]
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    with apply_spec(model, spec, seq_len=seq_len, phase=phase, device=device):
        out = model(input_ids=input_ids, use_cache=False, return_dict=True)
    return out.logits
