"""Compiler: AttentionSpec → block indices (for Triton kernels) or mask (for eager).

The compile step converts a declarative spec into the physical representation
needed by the execution backend. For block-sparse Triton kernels, this means
precomputed block index tensors.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Union
import math
import torch

from attn_engine.spec import (
    AttentionSpec,
    Pattern,
    Dense,
    SlidingWindow,
    SinkLocal,
    BlockSparse,
    DynamicRouting,
    Compose,
)


@dataclass
class CompiledAttention:
    """Output of compilation — everything needed to run the kernel."""
    # Block index schedule
    block_idx: torch.Tensor       # (n_query_blocks, max_kv_blocks) int32
    num_blocks: torch.Tensor      # (n_query_blocks,) int32
    max_kv_blocks: int

    # Config
    seq_len: int
    block_size: int
    sparsity: float               # fraction of blocks skipped vs full causal

    # Original spec for reference
    pattern: Pattern

    def to(self, device: Union[str, torch.device]) -> "CompiledAttention":
        return CompiledAttention(
            block_idx=self.block_idx.to(device),
            num_blocks=self.num_blocks.to(device),
            max_kv_blocks=self.max_kv_blocks,
            seq_len=self.seq_len,
            block_size=self.block_size,
            sparsity=self.sparsity,
            pattern=self.pattern,
        )

    @property
    def is_dense(self) -> bool:
        return self.sparsity < 0.01

    def summary(self) -> str:
        n_q = self.block_idx.shape[0]
        avg_kv = self.num_blocks.float().mean().item()
        return (
            f"CompiledAttention(seq_len={self.seq_len}, block_size={self.block_size}, "
            f"q_blocks={n_q}, avg_kv_blocks={avg_kv:.1f}, "
            f"sparsity={self.sparsity:.1%})"
        )


def compile_spec(
    spec: AttentionSpec,
    seq_len: int,
    block_size: int = 64,
    phase: str = "prefill",
    layer: Optional[int] = None,
) -> CompiledAttention:
    """Compile an AttentionSpec into block indices for kernel execution."""
    pattern = spec.get_pattern(phase=phase, layer=layer)
    return compile_pattern(pattern, seq_len, block_size)


def compile_pattern(
    pattern: Pattern,
    seq_len: int,
    block_size: int = 64,
) -> CompiledAttention:
    """Compile a pattern into block indices."""
    if isinstance(pattern, Dense):
        return _compile_dense(seq_len, block_size, pattern)

    if isinstance(pattern, SlidingWindow):
        return _compile_sliding_window(pattern, seq_len, block_size)

    if isinstance(pattern, SinkLocal):
        return _compile_sink_local(pattern, seq_len, block_size)

    if isinstance(pattern, BlockSparse):
        return _compile_block_sparse(pattern, seq_len, block_size)

    if isinstance(pattern, DynamicRouting):
        # Static compilation uses the fallback; runtime routing adds blocks dynamically
        return _compile_dynamic_routing(pattern, seq_len, block_size)

    if isinstance(pattern, Compose):
        return _compile_compose(pattern, seq_len, block_size)

    raise TypeError(f"Cannot compile pattern type: {type(pattern)}")


def _compile_dense(seq_len: int, block_size: int, pattern: Pattern) -> CompiledAttention:
    n_blocks = (seq_len + block_size - 1) // block_size
    all_indices = []
    for qb in range(n_blocks):
        # Full causal: attend to all blocks up to and including self
        active = list(range(qb + 1))
        all_indices.append(active)
    return _pack_indices(all_indices, n_blocks, seq_len, block_size, pattern)


def _compile_sliding_window(
    pattern: SlidingWindow, seq_len: int, block_size: int
) -> CompiledAttention:
    n_blocks = (seq_len + block_size - 1) // block_size
    W = pattern.window
    all_indices = []

    for qb in range(n_blocks):
        q_start = qb * block_size
        active = set()
        # Local window: furthest back position in this query block
        local_start = max(0, q_start - W + 1)
        local_start_block = local_start // block_size
        # Include all blocks from local_start to current block
        for kb in range(local_start_block, qb + 1):
            active.add(kb)
        all_indices.append(sorted(active))

    return _pack_indices(all_indices, n_blocks, seq_len, block_size, pattern)


def _compile_sink_local(
    pattern: SinkLocal, seq_len: int, block_size: int
) -> CompiledAttention:
    n_blocks = (seq_len + block_size - 1) // block_size
    S, W = pattern.sink, pattern.window
    all_indices = []

    n_sink_blocks = (S + block_size - 1) // block_size

    for qb in range(n_blocks):
        q_start = qb * block_size
        q_end = min(q_start + block_size, seq_len)
        active = set()

        # Sink blocks
        for kb in range(min(n_sink_blocks, qb + 1)):
            active.add(kb)

        # Local window (use last position in block for widest window)
        local_start = max(0, q_start - W + 1)
        local_start_block = local_start // block_size
        for kb in range(local_start_block, qb + 1):
            active.add(kb)

        all_indices.append(sorted(active))

    return _pack_indices(all_indices, n_blocks, seq_len, block_size, pattern)


def _compile_block_sparse(
    pattern: BlockSparse, seq_len: int, block_size: int
) -> CompiledAttention:
    if pattern.active_blocks is not None:
        # User provided explicit block indices
        n_blocks = (seq_len + block_size - 1) // block_size
        all_indices = []
        for qb in range(min(n_blocks, pattern.active_blocks.shape[0])):
            active = []
            for idx in range(pattern.active_blocks.shape[1]):
                kb = pattern.active_blocks[qb, idx].item()
                if kb < 0:
                    break
                if kb <= qb:  # respect causality
                    active.append(kb)
            all_indices.append(sorted(active))
        # Pad if fewer query blocks specified than needed
        while len(all_indices) < n_blocks:
            qb = len(all_indices)
            all_indices.append(list(range(qb + 1)))
        return _pack_indices(all_indices, n_blocks, seq_len, block_size, pattern)

    # Default: full causal (same as Dense)
    return _compile_dense(seq_len, block_size, pattern)


def _compile_dynamic_routing(
    pattern: DynamicRouting, seq_len: int, block_size: int
) -> CompiledAttention:
    # Compile the fallback pattern as the static schedule
    # Runtime will add dynamically-selected blocks on top
    fallback_compiled = compile_pattern(pattern.fallback, seq_len, block_size)
    return CompiledAttention(
        block_idx=fallback_compiled.block_idx,
        num_blocks=fallback_compiled.num_blocks,
        max_kv_blocks=fallback_compiled.max_kv_blocks,
        seq_len=seq_len,
        block_size=block_size,
        sparsity=fallback_compiled.sparsity,
        pattern=pattern,
    )


def _compile_compose(
    pattern: Compose, seq_len: int, block_size: int
) -> CompiledAttention:
    n_blocks = (seq_len + block_size - 1) // block_size

    # Compile each sub-pattern independently, then take union of active blocks
    sub_compiled = [compile_pattern(p, seq_len, block_size) for p in pattern.patterns]

    all_indices = []
    for qb in range(n_blocks):
        active = set()
        for sc in sub_compiled:
            n_active = sc.num_blocks[qb].item()
            for idx in range(n_active):
                active.add(sc.block_idx[qb, idx].item())
        all_indices.append(sorted(active))

    return _pack_indices(all_indices, n_blocks, seq_len, block_size, pattern)


def _pack_indices(
    all_indices: list[list[int]],
    n_blocks: int,
    seq_len: int,
    block_size: int,
    pattern: Pattern,
) -> CompiledAttention:
    """Pack variable-length block indices into padded tensors."""
    max_kv = max(len(idx) for idx in all_indices) if all_indices else 1
    block_idx = torch.zeros(n_blocks, max_kv, dtype=torch.int32)
    num_blocks = torch.zeros(n_blocks, dtype=torch.int32)

    for i, idx in enumerate(all_indices):
        num_blocks[i] = len(idx)
        for j, b in enumerate(idx):
            block_idx[i, j] = b

    # Compute sparsity vs full causal
    total_possible = sum(min(qb + 1, n_blocks) for qb in range(n_blocks))
    total_active = sum(len(idx) for idx in all_indices)
    sparsity = 1.0 - total_active / total_possible if total_possible > 0 else 0.0

    return CompiledAttention(
        block_idx=block_idx,
        num_blocks=num_blocks,
        max_kv_blocks=max_kv,
        seq_len=seq_len,
        block_size=block_size,
        sparsity=sparsity,
        pattern=pattern,
    )
