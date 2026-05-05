"""Universal Attention Engine — Declarative Spec DSL.

Define attention patterns, KV cache policies, and per-head configurations
in a composable, phase-aware way. Specs compile to masks (eager reference)
or Triton kernels (compiled backend).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional, Union
import torch


# ============================================================
# Cache eviction strategies
# ============================================================

class Eviction(Enum):
    RECENT = auto()       # keep most recent tokens
    HEAVY_HITTER = auto() # keep tokens with highest cumulative attention (H2O)
    SNAP_KV = auto()      # observation window scoring (SnapKV)
    ADAPTIVE = auto()     # per-head budget allocation (Ada-KV style)
    CUSTOM = auto()       # user-provided scoring function


@dataclass(frozen=True)
class CachePolicy:
    """KV cache management spec."""
    budget: Optional[int] = None         # max KV entries per head (None = unlimited)
    eviction: Eviction = Eviction.RECENT
    score_fn: Optional[Callable] = None  # for CUSTOM eviction: (attn_weights, kv_age) -> scores
    quantize: Optional[int] = None       # None | 8 | 4 (bit-width for cached KV)
    sink_protected: int = 0              # first N tokens never evicted

    def __post_init__(self):
        if self.eviction == Eviction.CUSTOM and self.score_fn is None:
            raise ValueError("CUSTOM eviction requires score_fn")


# ============================================================
# Pattern primitives
# ============================================================

@dataclass(frozen=True)
class Dense:
    """Full causal attention."""
    pass


@dataclass(frozen=True)
class SlidingWindow:
    """Local sliding window attention."""
    window: int  # number of past tokens visible

    def __post_init__(self):
        if self.window <= 0:
            raise ValueError("window must be positive")


@dataclass(frozen=True)
class SinkLocal:
    """Sink tokens + local window. The workhorse pattern."""
    sink: int = 32        # number of initial tokens always visible
    window: int = 512     # local window size

    def __post_init__(self):
        if self.sink < 0 or self.window <= 0:
            raise ValueError("sink must be >= 0, window must be > 0")


@dataclass(frozen=True)
class BlockSparse:
    """Static block-sparse pattern with explicit block indices."""
    block_size: int = 64
    active_blocks: Optional[torch.Tensor] = None  # (n_query_blocks, max_kv_blocks) or None = auto

    def __post_init__(self):
        if self.block_size <= 0 or (self.block_size & (self.block_size - 1)):
            raise ValueError("block_size must be a positive power of 2")


@dataclass(frozen=True)
class DynamicRouting:
    """Content-dependent block selection at runtime."""
    block_size: int = 64
    top_k: int = 16                          # blocks selected per query block
    score_fn: Optional[Callable] = None      # (Q_block, K_block_means) -> scores; None = dot product
    fallback: Union[Dense, SinkLocal] = field(default_factory=lambda: SinkLocal())  # guaranteed-attend pattern

    def __post_init__(self):
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


Pattern = Union[Dense, SlidingWindow, SinkLocal, BlockSparse, DynamicRouting, "Compose"]


@dataclass(frozen=True)
class Compose:
    """Union of multiple patterns — a token is visible if ANY sub-pattern includes it."""
    patterns: tuple[Pattern, ...] = ()

    def __post_init__(self):
        if len(self.patterns) < 2:
            raise ValueError("Compose requires at least 2 patterns")


# ============================================================
# Per-head configuration
# ============================================================

class HeadPolicy(Enum):
    UNIFORM = auto()   # same pattern for all heads
    AUTO = auto()      # profile model to assign per-head budgets (DuoAttention-style)
    MANUAL = auto()    # user provides explicit mapping


@dataclass
class PerHead:
    """Per-head pattern/budget assignment."""
    policy: HeadPolicy = HeadPolicy.UNIFORM
    head_map: Optional[dict[int, Pattern]] = None       # head_idx -> pattern (for MANUAL)
    budget_map: Optional[dict[int, int]] = None         # head_idx -> KV budget (for MANUAL)
    retrieval_heads: Optional[list[int]] = None         # auto-detected or user-specified
    streaming_heads: Optional[list[int]] = None         # auto-detected or user-specified


# ============================================================
# Main spec
# ============================================================

@dataclass
class AttentionSpec:
    """Complete attention specification for a model.

    Usage:
        spec = AttentionSpec(
            pattern=SinkLocal(sink=32, window=512),
            cache=CachePolicy(budget=1024, eviction=Eviction.HEAVY_HITTER),
        )
        mask = spec.to_mask(seq_len=4096, device="cuda")
    """
    pattern: Pattern = field(default_factory=Dense)
    cache: CachePolicy = field(default_factory=CachePolicy)
    per_head: PerHead = field(default_factory=PerHead)

    # Phase-specific overrides (None = use self.pattern for both)
    prefill_pattern: Optional[Pattern] = None
    decode_pattern: Optional[Pattern] = None

    # Per-layer overrides
    layer_map: Optional[dict[int, Pattern]] = None  # layer_idx -> pattern

    def get_pattern(self, phase: str = "prefill", layer: Optional[int] = None) -> Pattern:
        """Resolve the active pattern for a given phase and layer."""
        if layer is not None and self.layer_map and layer in self.layer_map:
            return self.layer_map[layer]
        if phase == "prefill" and self.prefill_pattern is not None:
            return self.prefill_pattern
        if phase == "decode" and self.decode_pattern is not None:
            return self.decode_pattern
        return self.pattern

    def to_mask(
        self,
        seq_len: int,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        phase: str = "prefill",
        layer: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate a 2D attention mask [seq_len, seq_len] from this spec."""
        pattern = self.get_pattern(phase=phase, layer=layer)
        return _pattern_to_mask(pattern, seq_len, device, dtype)


# ============================================================
# Mask generation (eager reference implementation)
# ============================================================

def _pattern_to_mask(
    pattern: Pattern,
    L: int,
    device: Union[str, torch.device],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert a pattern to a [L, L] attention mask (0 = attend, -inf = block)."""
    if isinstance(pattern, Dense):
        return _causal_mask(L, device, dtype)

    if isinstance(pattern, SlidingWindow):
        return _sliding_window_mask(L, pattern.window, device, dtype)

    if isinstance(pattern, SinkLocal):
        return _sink_local_mask(L, pattern.sink, pattern.window, device, dtype)

    if isinstance(pattern, BlockSparse):
        return _block_sparse_mask(L, pattern.block_size, pattern.active_blocks, device, dtype)

    if isinstance(pattern, DynamicRouting):
        # Dynamic routing can't produce a static mask — return the fallback pattern mask
        # (actual routing happens at runtime in the compiled kernel)
        return _pattern_to_mask(pattern.fallback, L, device, dtype)

    if isinstance(pattern, Compose):
        # Union: token is visible if ANY sub-pattern allows it
        masks = [_pattern_to_mask(p, L, device, dtype) for p in pattern.patterns]
        # -inf means blocked; take element-wise max (closest to 0 = most permissive)
        combined = masks[0]
        for m in masks[1:]:
            combined = torch.maximum(combined, m)
        return combined

    raise TypeError(f"Unknown pattern type: {type(pattern)}")


def _causal_mask(L: int, device, dtype) -> torch.Tensor:
    return torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=dtype), diagonal=1)


def _sliding_window_mask(L: int, W: int, device, dtype) -> torch.Tensor:
    mask = _causal_mask(L, device, dtype)
    i = torch.arange(L, device=device).unsqueeze(1)
    j = torch.arange(L, device=device).unsqueeze(0)
    out_of_window = j < (i - W + 1)
    mask = mask.masked_fill(out_of_window, float("-inf"))
    return mask


def _sink_local_mask(L: int, S: int, W: int, device, dtype) -> torch.Tensor:
    mask = _causal_mask(L, device, dtype)
    i = torch.arange(L, device=device).unsqueeze(1)
    j = torch.arange(L, device=device).unsqueeze(0)
    out_of_range = (j < (i - W + 1)) & (j >= S)
    mask = mask.masked_fill(out_of_range, float("-inf"))
    return mask


def _block_sparse_mask(
    L: int, block_size: int, active_blocks: Optional[torch.Tensor], device, dtype
) -> torch.Tensor:
    mask = torch.full((L, L), float("-inf"), device=device, dtype=dtype)
    n_blocks = (L + block_size - 1) // block_size

    if active_blocks is None:
        # Default: causal block-sparse (each query block attends to all prior KV blocks)
        return _causal_mask(L, device, dtype)

    # active_blocks: (n_query_blocks, max_kv_blocks) with -1 as padding
    for qb in range(min(n_blocks, active_blocks.shape[0])):
        qs = qb * block_size
        qe = min(qs + block_size, L)
        for idx in range(active_blocks.shape[1]):
            kb = active_blocks[qb, idx].item()
            if kb < 0:
                break
            ks = kb * block_size
            ke = min(ks + block_size, L)
            # Allow attention (set to 0), respecting causality
            for qi in range(qs, qe):
                for ki in range(ks, min(ke, qi + 1)):
                    mask[qi, ki] = 0.0
    return mask


# ============================================================
# Convenience constructors
# ============================================================

def sink_local_spec(
    sink: int = 32,
    window: int = 512,
    budget: Optional[int] = None,
    eviction: Eviction = Eviction.HEAVY_HITTER,
) -> AttentionSpec:
    """Quick constructor for the most common pattern."""
    return AttentionSpec(
        pattern=SinkLocal(sink=sink, window=window),
        cache=CachePolicy(budget=budget, eviction=eviction, sink_protected=sink),
    )


def dynamic_routing_spec(
    block_size: int = 64,
    top_k: int = 16,
    sink: int = 32,
    window: int = 256,
    budget: Optional[int] = None,
) -> AttentionSpec:
    """Quick constructor for content-dependent routing with sink+local fallback."""
    return AttentionSpec(
        pattern=DynamicRouting(
            block_size=block_size,
            top_k=top_k,
            fallback=SinkLocal(sink=sink, window=window),
        ),
        cache=CachePolicy(budget=budget, eviction=Eviction.HEAVY_HITTER, sink_protected=sink),
    )
