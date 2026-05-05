"""Decode-phase attention: single query attending to cached KV.

This is the memory-bound path — the whole point of sparse attention in serving.
Instead of loading all KV cache entries, we only load the selected subset.
"""
from __future__ import annotations
from typing import Optional
import math
import torch
import torch.nn.functional as F

from attn_engine.spec import AttentionSpec, Pattern, SinkLocal, SlidingWindow, DynamicRouting, Dense, Compose
from attn_engine.cache import KVCache
from attn_engine.quantize import QuantizedKVCache


def decode_attention(
    query: torch.Tensor,
    cache: KVCache,
    spec: AttentionSpec,
    layer: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step decode attention with sparse KV selection.

    This is the hot path in autoregressive generation. Instead of attending
    to all cached KV entries, we select a subset based on the pattern spec.

    Args:
        query: (batch, heads, 1, head_dim) — single new query
        cache: KVCache with stored keys/values
        spec: AttentionSpec defining which KV entries to attend to
        layer: optional layer index for per-layer patterns

    Returns:
        output: (batch, heads, 1, head_dim)
        attn_weights: (batch, heads, 1, kv_len) — for cache scoring
    """
    pattern = spec.get_pattern(phase="decode", layer=layer)
    B, H, _, D = query.shape
    kv_len = cache.seq_len

    if kv_len == 0:
        return torch.zeros_like(query), torch.zeros(B, H, 1, 0, device=query.device)

    keys = cache.keys    # (B, H, kv_len, D)
    values = cache.values  # (B, H, kv_len, D)

    # Build selection mask for which KV positions to attend to
    select_mask = _decode_selection_mask(pattern, kv_len, query.device)  # (kv_len,) bool

    if select_mask.all():
        # Dense — attend to everything
        return _full_decode_attention(query, keys, values)

    # Sparse path: gather selected KV entries
    selected_indices = select_mask.nonzero(as_tuple=True)[0]  # (n_selected,)
    n_selected = selected_indices.shape[0]

    if n_selected == 0:
        return torch.zeros_like(query), torch.zeros(B, H, 1, kv_len, device=query.device)

    # Gather selected keys/values (optimized for quantized cache)
    if isinstance(cache, QuantizedKVCache):
        k_sel, v_sel = cache.gather_dequant(selected_indices)
    else:
        idx = selected_indices.view(1, 1, -1, 1).expand(B, H, n_selected, D)
        k_sel = keys.gather(2, idx)    # (B, H, n_selected, D)
        v_sel = values.gather(2, idx)  # (B, H, n_selected, D)

    # Attention over selected subset
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(query, k_sel.transpose(-2, -1)) * scale  # (B, H, 1, n_selected)
    attn_weights_sel = F.softmax(scores, dim=-1)  # (B, H, 1, n_selected)
    output = torch.matmul(attn_weights_sel, v_sel)  # (B, H, 1, D)

    # Scatter attention weights back to full kv_len for cache scoring
    attn_weights_full = torch.zeros(B, H, 1, kv_len, device=query.device, dtype=attn_weights_sel.dtype)
    idx_scatter = selected_indices.view(1, 1, 1, -1).expand(B, H, 1, n_selected)
    attn_weights_full.scatter_(3, idx_scatter, attn_weights_sel)

    return output, attn_weights_full


def decode_attention_dynamic(
    query: torch.Tensor,
    cache: KVCache,
    spec: AttentionSpec,
    layer: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode attention with content-dependent dynamic routing.

    Two-phase:
    1. Coarse scoring: Q @ mean(K_blocks) to select top-k blocks
    2. Fine attention: full attention within selected blocks + fallback positions

    Args:
        query: (batch, heads, 1, head_dim)
        cache: KVCache
        spec: AttentionSpec (must have DynamicRouting pattern for decode phase)

    Returns:
        output: (batch, heads, 1, head_dim)
        attn_weights: (batch, heads, 1, kv_len)
    """
    pattern = spec.get_pattern(phase="decode", layer=layer)

    if not isinstance(pattern, DynamicRouting):
        return decode_attention(query, cache, spec, layer=layer)

    B, H, _, D = query.shape
    kv_len = cache.seq_len
    block_size = pattern.block_size
    top_k = pattern.top_k

    keys = cache.keys
    values = cache.values

    # Compute block means for coarse scoring
    n_blocks = (kv_len + block_size - 1) // block_size
    # Pad keys to full blocks
    pad_len = n_blocks * block_size - kv_len
    if pad_len > 0:
        keys_padded = F.pad(keys, (0, 0, 0, pad_len))
    else:
        keys_padded = keys

    # Reshape into blocks and compute means
    k_blocks = keys_padded.reshape(B, H, n_blocks, block_size, D)
    k_means = k_blocks.mean(dim=3)  # (B, H, n_blocks, D)

    # Coarse scoring: Q @ K_block_means^T
    if pattern.score_fn is not None:
        block_scores = pattern.score_fn(query.squeeze(2), k_means)  # user-defined
    else:
        block_scores = torch.matmul(query, k_means.transpose(-2, -1)).squeeze(2)  # (B, H, n_blocks)

    # Select top-k blocks
    actual_k = min(top_k, n_blocks)
    _, top_block_indices = block_scores.topk(actual_k, dim=-1)  # (B, H, actual_k)

    # Also include fallback positions (sink + local from the fallback pattern)
    fallback_mask = _decode_selection_mask(pattern.fallback, kv_len, query.device)

    # Expand top blocks into position indices
    selected_positions = fallback_mask.clone()  # start with fallback
    for bi in range(B):
        for hi in range(H):
            for k_idx in range(actual_k):
                block_id = top_block_indices[bi, hi, k_idx].item()
                start = block_id * block_size
                end = min(start + block_size, kv_len)
                selected_positions[start:end] = True

    # Now do fine-grained attention on selected positions
    selected_indices = selected_positions.nonzero(as_tuple=True)[0]
    n_selected = selected_indices.shape[0]

    idx = selected_indices.view(1, 1, -1, 1).expand(B, H, n_selected, D)
    k_sel = keys.gather(2, idx)
    v_sel = values.gather(2, idx)

    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(query, k_sel.transpose(-2, -1)) * scale
    attn_weights_sel = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights_sel, v_sel)

    # Scatter back
    attn_weights_full = torch.zeros(B, H, 1, kv_len, device=query.device, dtype=attn_weights_sel.dtype)
    idx_scatter = selected_indices.view(1, 1, 1, -1).expand(B, H, 1, n_selected)
    attn_weights_full.scatter_(3, idx_scatter, attn_weights_sel)

    return output, attn_weights_full


def _full_decode_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard full attention for decode."""
    D = query.shape[-1]
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(query, keys.transpose(-2, -1)) * scale
    attn_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, values)
    return output, attn_weights


def _decode_selection_mask(pattern: Pattern, kv_len: int, device) -> torch.Tensor:
    """Build a boolean mask of which KV positions to attend to during decode.

    This is for the current query position (kv_len) attending back to [0, kv_len).
    """
    mask = torch.zeros(kv_len, dtype=torch.bool, device=device)

    if isinstance(pattern, Dense):
        mask[:] = True
        return mask

    if isinstance(pattern, SlidingWindow):
        start = max(0, kv_len - pattern.window)
        mask[start:] = True
        return mask

    if isinstance(pattern, SinkLocal):
        # Sink tokens
        mask[:min(pattern.sink, kv_len)] = True
        # Local window
        start = max(0, kv_len - pattern.window)
        mask[start:] = True
        return mask

    if isinstance(pattern, DynamicRouting):
        # For static selection, use fallback
        return _decode_selection_mask(pattern.fallback, kv_len, device)

    if isinstance(pattern, Compose):
        # Union of sub-patterns
        for p in pattern.patterns:
            sub_mask = _decode_selection_mask(p, kv_len, device)
            mask |= sub_mask
        return mask

    # Unknown pattern — fallback to dense
    mask[:] = True
    return mask
