"""KV Cache with eviction policies.

Implements the runtime side of CachePolicy — manages stored keys/values
with budget enforcement and scoring-based eviction.
"""
from __future__ import annotations
from typing import Optional, Callable
import torch
import torch.nn.functional as F

from attn_engine.spec import CachePolicy, Eviction
from attn_engine.quantize import quantize, dequantize, QuantizedTensor, QuantizedKVCache


class KVCache:
    """Managed KV cache with configurable eviction.

    Stores (key, value) tensors and evicts entries when budget is exceeded.
    Supports per-head budgets and protected sink tokens.

    Shape convention:
        keys:   (batch, heads, seq, head_dim)
        values: (batch, heads, seq, head_dim)
    """

    def __init__(
        self,
        policy: CachePolicy,
        num_heads: int,
        head_dim: int,
        batch_size: int = 1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.policy = policy
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype

        # Storage
        self._keys: Optional[torch.Tensor] = None    # (B, H, current_len, D)
        self._values: Optional[torch.Tensor] = None  # (B, H, current_len, D)

        # Scoring state for eviction
        self._cumulative_attn: Optional[torch.Tensor] = None  # (B, H, current_len)
        self._age: Optional[torch.Tensor] = None              # (B, H, current_len)
        self._step: int = 0

    @property
    def seq_len(self) -> int:
        return self._keys.shape[2] if self._keys is not None else 0

    @property
    def keys(self) -> Optional[torch.Tensor]:
        return self._keys

    @property
    def values(self) -> Optional[torch.Tensor]:
        return self._values

    def append(
        self,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
        attn_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Append new KV entries to the cache, evicting if over budget.

        Args:
            new_keys: (B, H, new_len, D)
            new_values: (B, H, new_len, D)
            attn_weights: (B, H, q_len, kv_len) — attention weights from this step
                          (used for heavy-hitter scoring)
        """
        new_len = new_keys.shape[2]

        if self._keys is None:
            self._keys = new_keys
            self._values = new_values
            self._cumulative_attn = torch.zeros(
                self.batch_size, self.num_heads, new_len,
                device=self.device, dtype=torch.float32,
            )
            self._age = torch.zeros(
                self.batch_size, self.num_heads, new_len,
                device=self.device, dtype=torch.float32,
            )
        else:
            self._keys = torch.cat([self._keys, new_keys], dim=2)
            self._values = torch.cat([self._values, new_values], dim=2)
            self._cumulative_attn = torch.cat([
                self._cumulative_attn,
                torch.zeros(self.batch_size, self.num_heads, new_len,
                           device=self.device, dtype=torch.float32),
            ], dim=2)
            self._age = torch.cat([
                self._age,
                torch.zeros(self.batch_size, self.num_heads, new_len,
                           device=self.device, dtype=torch.float32),
            ], dim=2)

        # Update scoring: increment age for all existing, assign sequential ages to new
        self._age += new_len
        # New tokens get ages (new_len-1, new_len-2, ..., 0) — earlier in batch = older
        new_ages = torch.arange(new_len - 1, -1, -1, device=self.device, dtype=torch.float32)
        self._age[:, :, -new_len:] = new_ages.unsqueeze(0).unsqueeze(0)
        self._step += 1

        if attn_weights is not None:
            # Sum attention received by each KV position across query positions
            # attn_weights: (B, H, q_len, kv_len)
            attn_received = attn_weights.sum(dim=2)  # (B, H, kv_len)
            # Align with current cache length
            cache_len = self._cumulative_attn.shape[2]
            if attn_received.shape[2] == cache_len:
                self._cumulative_attn += attn_received
            elif attn_received.shape[2] < cache_len:
                # attn_weights only covers a subset (new queries attending to all KV)
                self._cumulative_attn += F.pad(
                    attn_received, (cache_len - attn_received.shape[2], 0)
                )

        # Evict if over budget
        if self.policy.budget is not None and self.seq_len > self.policy.budget:
            self._evict()

    def _evict(self) -> None:
        """Evict entries to bring cache within budget."""
        budget = self.policy.budget
        current_len = self.seq_len
        n_evict = current_len - budget

        if n_evict <= 0:
            return

        scores = self._compute_scores()  # (B, H, current_len) — higher = keep

        # Protect sink tokens
        if self.policy.sink_protected > 0:
            scores[:, :, :self.policy.sink_protected] = float("inf")

        # Find indices to keep (top-budget by score)
        _, keep_indices = scores.topk(budget, dim=2, sorted=True)
        # Sort to maintain position order
        keep_indices, _ = keep_indices.sort(dim=2)

        # Gather kept entries
        B, H, _, D = self._keys.shape
        keep_expanded = keep_indices.unsqueeze(-1).expand(B, H, budget, D)

        self._keys = self._keys.gather(2, keep_expanded)
        self._values = self._values.gather(2, keep_expanded)
        self._cumulative_attn = self._cumulative_attn.gather(2, keep_indices)
        self._age = self._age.gather(2, keep_indices)

    def _compute_scores(self) -> torch.Tensor:
        """Compute retention scores — higher means keep."""
        eviction = self.policy.eviction

        if eviction == Eviction.RECENT:
            # Lower age = higher score (keep recent)
            return -self._age

        if eviction == Eviction.HEAVY_HITTER:
            # H2O: combine cumulative attention with recency
            return self._cumulative_attn

        if eviction == Eviction.SNAP_KV:
            # SnapKV: use cumulative attention (observation window scoring)
            # In practice SnapKV scores from a specific observation window,
            # but cumulative is a reasonable approximation for online use
            return self._cumulative_attn

        if eviction == Eviction.ADAPTIVE:
            # Per-head adaptive: normalize scores within each head
            # Keep heavy hitters but with per-head normalization
            mean = self._cumulative_attn.mean(dim=2, keepdim=True)
            std = self._cumulative_attn.std(dim=2, keepdim=True).clamp(min=1e-6)
            return (self._cumulative_attn - mean) / std

        if eviction == Eviction.CUSTOM:
            return self.policy.score_fn(self._cumulative_attn, self._age)

        return -self._age  # fallback to recency

    def reset(self) -> None:
        """Clear the cache."""
        self._keys = None
        self._values = None
        self._cumulative_attn = None
        self._age = None
        self._step = 0

    def state_dict(self) -> dict:
        """Snapshot for debugging/checkpointing."""
        return {
            "seq_len": self.seq_len,
            "budget": self.policy.budget,
            "eviction": self.policy.eviction.name,
            "step": self._step,
            "occupancy": f"{self.seq_len}/{self.policy.budget}" if self.policy.budget else f"{self.seq_len}/unbounded",
        }


def make_cache(
    policy: CachePolicy,
    num_heads: int,
    head_dim: int,
    batch_size: int = 1,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> "KVCache | QuantizedKVCache":
    """Factory: create the right cache type based on CachePolicy.quantize.

    If policy.quantize is None, returns a standard KVCache with eviction.
    If policy.quantize is 4 or 8, returns a QuantizedKVCache.
    """
    if policy.quantize is not None:
        residual = min(64, policy.budget) if policy.budget else 64
        return QuantizedKVCache(
            bits=policy.quantize,
            group_size=32,
            num_heads=num_heads,
            head_dim=head_dim,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            residual_length=residual,
        )
    return KVCache(
        policy=policy,
        num_heads=num_heads,
        head_dim=head_dim,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
