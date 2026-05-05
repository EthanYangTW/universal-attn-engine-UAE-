"""Engine: the main entry point for running attention with a compiled spec.

Engine = compile(spec) + dispatch to best available backend.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Union
import torch

from attn_engine.spec import AttentionSpec, Pattern, SinkLocal, SlidingWindow, DynamicRouting, Compose
from attn_engine.compile import compile_spec, compile_pattern, CompiledAttention
from attn_engine.kernels import HAS_TRITON, triton_block_sparse_attention, eager_masked_attention
from attn_engine.flex_backend import HAS_FLEX


class Engine:
    """Compiled attention engine — call .forward(q, k, v) to run.

    Usage:
        engine = Engine.from_spec(spec, seq_len=4096, device="cuda")
        out = engine.forward(q, k, v)
    """

    def __init__(
        self,
        compiled: CompiledAttention,
        mask: Optional[torch.Tensor] = None,
        backend: str = "auto",
        sink: int = 0,
        window: int = 0,
    ):
        self.compiled = compiled
        self._mask = mask
        self._backend = backend
        self._sink = sink
        self._window = window

    @classmethod
    def from_spec(
        cls,
        spec: AttentionSpec,
        seq_len: int,
        block_size: int = 64,
        phase: str = "prefill",
        layer: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        backend: str = "auto",
    ) -> "Engine":
        """Compile a spec and create an engine ready to execute."""
        compiled = compile_spec(spec, seq_len=seq_len, block_size=block_size, phase=phase, layer=layer)
        compiled = compiled.to(device)

        # Pre-generate mask for eager fallback (match model dtype for SDPA compatibility)
        mask = spec.to_mask(seq_len=seq_len, device=device, dtype=torch.float32, phase=phase, layer=layer)
        # Will be cast to query dtype at forward time if needed

        # Extract sink/window for Triton kernel
        pattern = spec.get_pattern(phase=phase, layer=layer)
        sink, window = _extract_sink_window(pattern)

        return cls(compiled=compiled, mask=mask, backend=backend, sink=sink, window=window)

    @classmethod
    def from_pattern(
        cls,
        pattern: Pattern,
        seq_len: int,
        block_size: int = 64,
        device: Union[str, torch.device] = "cpu",
        backend: str = "auto",
    ) -> "Engine":
        """Compile a single pattern (no cache/per-head config)."""
        spec = AttentionSpec(pattern=pattern)
        return cls.from_spec(spec, seq_len=seq_len, block_size=block_size, device=device, backend=backend)

    @staticmethod
    def _extract_sink_window(pattern: Pattern) -> tuple[int, int]:
        """Extract sink and window params from a pattern for the Triton kernel."""
        return _extract_sink_window(pattern)

    @property
    def backend(self) -> str:
        if self._backend != "auto":
            return self._backend
        if HAS_TRITON and self.compiled.block_idx.is_cuda and not self.compiled.is_dense:
            return "triton"
        if HAS_FLEX and self.compiled.block_idx.is_cuda:
            return "flex"
        return "eager"

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Run attention.

        Args:
            q, k, v: (batch_heads, seq_len, head_dim) or (batch, heads, seq_len, head_dim)

        Returns:
            out: same shape as input
        """
        reshaped = False
        if q.dim() == 4:
            B, H, N, D = q.shape
            q = q.reshape(B * H, N, D)
            k = k.reshape(B * H, N, D)
            v = v.reshape(B * H, N, D)
            reshaped = True

        if self.backend == "triton":
            out = triton_block_sparse_attention(
                q, k, v,
                block_idx=self.compiled.block_idx,
                num_blocks=self.compiled.num_blocks,
                max_kv_blocks=self.compiled.max_kv_blocks,
                block_size=self.compiled.block_size,
                sink=self._sink,
                window=self._window,
            )
        else:
            out = eager_masked_attention(q, k, v, mask=self._mask)

        if reshaped:
            out = out.reshape(B, H, N, D)
        return out

    def __repr__(self) -> str:
        return (
            f"Engine(backend={self.backend!r}, "
            f"seq_len={self.compiled.seq_len}, "
            f"sparsity={self.compiled.sparsity:.1%})"
        )


def _extract_sink_window(pattern: Pattern) -> tuple[int, int]:
    """Extract sink and window parameters from a pattern for kernel dispatch."""
    if isinstance(pattern, SinkLocal):
        return pattern.sink, pattern.window
    if isinstance(pattern, SlidingWindow):
        return 0, pattern.window
    if isinstance(pattern, DynamicRouting):
        return _extract_sink_window(pattern.fallback)
    if isinstance(pattern, Compose):
        # Use the most permissive (largest) sink and window from sub-patterns
        max_sink, max_window = 0, 0
        for p in pattern.patterns:
            s, w = _extract_sink_window(p)
            max_sink = max(max_sink, s)
            max_window = max(max_window, w)
        return max_sink, max_window
    # Dense or unknown — no fine-grained masking needed
    return 0, 0
