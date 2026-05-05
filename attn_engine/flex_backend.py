"""FlexAttention backend: compile AttentionSpec → torch flex_attention.

FlexAttention (PyTorch 2.5+) lets you define a score_mod function that gets
compiled by torch.compile into fused CUDA kernels. This gives us portable
GPU acceleration without custom Triton kernels — works on any GPU PyTorch supports.

Our spec DSL maps directly to score_mod functions:
  - Dense → causal score_mod (identity)
  - SlidingWindow → causal + window check
  - SinkLocal → causal + (sink OR window) check
  - Compose → union of sub-pattern checks
"""
from __future__ import annotations
from typing import Optional, Union
import torch

from attn_engine.spec import (
    AttentionSpec, Pattern, Dense, SlidingWindow, SinkLocal,
    BlockSparse, DynamicRouting, Compose,
)

try:
    from torch.nn.attention.flex_attention import (
        flex_attention,
        create_block_mask,
    )
    HAS_FLEX = True
except ImportError:
    HAS_FLEX = False


def pattern_to_score_mod(pattern: Pattern):
    """Convert a Pattern to a FlexAttention score_mod function.

    score_mod(score, b, h, q_idx, kv_idx) -> modified_score
    Returns -inf for blocked positions, unchanged score for allowed.
    """
    if isinstance(pattern, Dense):
        def score_mod(score, b, h, q_idx, kv_idx):
            return torch.where(q_idx >= kv_idx, score, float("-inf"))
        return score_mod

    if isinstance(pattern, SlidingWindow):
        W = pattern.window
        def score_mod(score, b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            in_window = kv_idx >= (q_idx - W + 1)
            return torch.where(causal & in_window, score, float("-inf"))
        return score_mod

    if isinstance(pattern, SinkLocal):
        S = pattern.sink
        W = pattern.window
        def score_mod(score, b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            is_sink = kv_idx < S
            in_window = kv_idx >= (q_idx - W + 1)
            return torch.where(causal & (is_sink | in_window), score, float("-inf"))
        return score_mod

    if isinstance(pattern, Compose):
        sub_mods = [pattern_to_score_mod(p) for p in pattern.patterns]
        def score_mod(score, b, h, q_idx, kv_idx):
            result = torch.tensor(float("-inf"), device=score.device, dtype=score.dtype)
            for mod in sub_mods:
                candidate = mod(score, b, h, q_idx, kv_idx)
                result = torch.maximum(result, candidate)
            return result
        return score_mod

    if isinstance(pattern, DynamicRouting):
        return pattern_to_score_mod(pattern.fallback)

    if isinstance(pattern, BlockSparse):
        return pattern_to_score_mod(Dense())

    raise TypeError(f"Unknown pattern: {type(pattern)}")


def pattern_to_mask_mod(pattern: Pattern):
    """Convert a Pattern to a FlexAttention mask_mod function.

    mask_mod(b, h, q_idx, kv_idx) -> bool (True = attend)
    Used with create_block_mask for block-sparse compilation.
    """
    if isinstance(pattern, Dense):
        def mask_mod(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx
        return mask_mod

    if isinstance(pattern, SlidingWindow):
        W = pattern.window
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (kv_idx >= (q_idx - W + 1))
        return mask_mod

    if isinstance(pattern, SinkLocal):
        S = pattern.sink
        W = pattern.window
        def mask_mod(b, h, q_idx, kv_idx):
            causal = q_idx >= kv_idx
            is_sink = kv_idx < S
            in_window = kv_idx >= (q_idx - W + 1)
            return causal & (is_sink | in_window)
        return mask_mod

    if isinstance(pattern, Compose):
        sub_mods = [pattern_to_mask_mod(p) for p in pattern.patterns]
        def mask_mod(b, h, q_idx, kv_idx):
            result = torch.tensor(False, device=q_idx.device)
            for mod in sub_mods:
                result = result | mod(b, h, q_idx, kv_idx)
            return result
        return mask_mod

    if isinstance(pattern, DynamicRouting):
        return pattern_to_mask_mod(pattern.fallback)

    if isinstance(pattern, BlockSparse):
        return pattern_to_mask_mod(Dense())

    raise TypeError(f"Unknown pattern: {type(pattern)}")


class FlexEngine:
    """Attention engine using PyTorch FlexAttention.

    Compiles a spec into a block_mask + score_mod, then dispatches via
    flex_attention. Portable across all GPUs PyTorch supports.

    Usage:
        engine = FlexEngine.from_spec(spec, seq_len=4096, device="cuda")
        out = engine.forward(q, k, v)  # (B, H, N, D)
    """

    def __init__(
        self,
        block_mask,
        score_mod,
        seq_len: int,
        sparsity: float = 0.0,
    ):
        self._block_mask = block_mask
        self._score_mod = score_mod
        self.seq_len = seq_len
        self.sparsity = sparsity

    @classmethod
    def from_spec(
        cls,
        spec: AttentionSpec,
        seq_len: int,
        batch_size: int = 1,
        num_heads: int = 1,
        phase: str = "prefill",
        layer: Optional[int] = None,
        device: Union[str, torch.device] = "cuda",
    ) -> "FlexEngine":
        assert HAS_FLEX, "FlexAttention requires PyTorch 2.5+"
        pattern = spec.get_pattern(phase=phase, layer=layer)
        return cls.from_pattern(
            pattern, seq_len=seq_len, batch_size=batch_size,
            num_heads=num_heads, device=device,
        )

    @classmethod
    def from_pattern(
        cls,
        pattern: Pattern,
        seq_len: int,
        batch_size: int = 1,
        num_heads: int = 1,
        device: Union[str, torch.device] = "cuda",
    ) -> "FlexEngine":
        assert HAS_FLEX, "FlexAttention requires PyTorch 2.5+"

        mask_mod = pattern_to_mask_mod(pattern)
        score_mod = pattern_to_score_mod(pattern)

        block_mask = create_block_mask(
            mask_mod,
            B=batch_size,
            H=num_heads,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )

        total = seq_len * seq_len
        causal = total // 2 + seq_len // 2
        nnz = block_mask.numel()
        sparsity = 1.0 - nnz / causal if causal > 0 else 0.0

        return cls(
            block_mask=block_mask,
            score_mod=score_mod,
            seq_len=seq_len,
            sparsity=sparsity,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Run FlexAttention.

        Args:
            q, k, v: (batch, heads, seq_len, head_dim)

        Returns:
            out: same shape
        """
        return flex_attention(q, k, v, block_mask=self._block_mask)

    def __repr__(self) -> str:
        return f"FlexEngine(seq_len={self.seq_len}, sparsity={self.sparsity:.1%})"
