"""Model profiler: auto-detect head roles (retrieval vs streaming).

Runs a calibration pass on sample data and classifies each attention head
based on its attention pattern. Retrieval heads attend broadly (need full KV),
streaming heads attend locally (can use compressed KV).

Based on DuoAttention (MIT-HAN, ICLR 2025) methodology.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn.functional as F
import torch.nn as nn

from attn_engine.spec import (
    AttentionSpec,
    Dense,
    SinkLocal,
    PerHead,
    HeadPolicy,
    CachePolicy,
    Eviction,
)


@dataclass
class HeadProfile:
    """Analysis result for a single attention head."""
    layer: int
    head: int
    locality_score: float      # 0 = fully global, 1 = fully local
    sink_concentration: float  # fraction of attention mass on first few tokens
    entropy: float             # attention entropy (higher = more spread out)
    role: str                  # "retrieval" or "streaming"


@dataclass
class ModelProfile:
    """Full model profiling result."""
    heads: list[HeadProfile]
    num_layers: int
    num_heads: int
    retrieval_heads: list[tuple[int, int]]   # (layer, head) pairs
    streaming_heads: list[tuple[int, int]]   # (layer, head) pairs
    locality_threshold: float

    def summary(self) -> str:
        n_ret = len(self.retrieval_heads)
        n_str = len(self.streaming_heads)
        total = n_ret + n_str
        return (
            f"ModelProfile: {self.num_layers} layers × {self.num_heads} heads = {total} total\n"
            f"  Retrieval heads: {n_ret} ({n_ret/total:.0%}) — need full KV\n"
            f"  Streaming heads: {n_str} ({n_str/total:.0%}) — can use sparse KV\n"
            f"  Locality threshold: {self.locality_threshold:.3f}"
        )

    def to_per_head(self, sparse_pattern: SinkLocal = SinkLocal()) -> PerHead:
        """Convert profile to a PerHead configuration."""
        head_map = {}
        for layer, head in self.retrieval_heads:
            head_map[(layer, head)] = Dense()
        for layer, head in self.streaming_heads:
            head_map[(layer, head)] = sparse_pattern
        return PerHead(
            policy=HeadPolicy.MANUAL,
            retrieval_heads=[h for _, h in self.retrieval_heads],
            streaming_heads=[h for _, h in self.streaming_heads],
        )

    def to_spec(
        self,
        streaming_pattern: SinkLocal = SinkLocal(sink=32, window=128),
        budget: Optional[int] = None,
    ) -> AttentionSpec:
        """Generate an AttentionSpec with per-layer patterns based on profile."""
        layer_map = {}
        for layer in range(self.num_layers):
            layer_heads = [(l, h) for l, h in self.retrieval_heads if l == layer]
            # If majority of heads in this layer are retrieval, use dense for whole layer
            retrieval_frac = len(layer_heads) / self.num_heads
            if retrieval_frac > 0.5:
                layer_map[layer] = Dense()
            else:
                layer_map[layer] = streaming_pattern

        return AttentionSpec(
            pattern=streaming_pattern,
            layer_map=layer_map,
            cache=CachePolicy(budget=budget, eviction=Eviction.HEAVY_HITTER),
        )


@torch.no_grad()
def profile_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    sink_window: int = 32,
    local_window: int = 128,
    locality_threshold: float = 0.7,
) -> ModelProfile:
    """Profile a model's attention heads to classify retrieval vs streaming.

    Runs a forward pass and captures attention weights from all layers/heads,
    then classifies each head based on attention pattern statistics.

    Args:
        model: HuggingFace causal LM
        input_ids: (1, seq_len) calibration input (longer = better signal)
        sink_window: number of initial tokens to consider as "sinks"
        local_window: window size for locality scoring
        locality_threshold: heads with locality_score > this are "streaming"

    Returns:
        ModelProfile with per-head classifications
    """
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    seq_len = input_ids.shape[1]

    # Need eager attention to get weights — temporarily switch if needed
    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    model.config._attn_implementation = "eager"

    # Forward pass with attention output
    outputs = model(
        input_ids=input_ids,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )

    # Restore original
    if orig_attn_impl is not None:
        model.config._attn_implementation = orig_attn_impl

    attentions = outputs.attentions  # tuple of (B, H, L, L) per layer
    if not attentions:
        raise RuntimeError(
            "Model returned no attention weights. Ensure model supports output_attentions=True "
            "with eager attention implementation."
        )
    num_layers = len(attentions)
    num_heads = attentions[0].shape[1]

    heads = []
    retrieval_heads = []
    streaming_heads = []

    for layer_idx, attn in enumerate(attentions):
        # attn: (1, num_heads, seq_len, seq_len)
        attn = attn[0]  # (H, L, L)

        for head_idx in range(num_heads):
            weights = attn[head_idx]  # (L, L) — row i shows what position i attends to

            # Only analyze positions beyond the local window (where sparsity matters)
            if seq_len <= local_window + sink_window:
                # Sequence too short to differentiate — default to retrieval
                heads.append(HeadProfile(
                    layer=layer_idx, head=head_idx,
                    locality_score=0.0, sink_concentration=0.0,
                    entropy=0.0, role="retrieval",
                ))
                retrieval_heads.append((layer_idx, head_idx))
                continue

            # Analyze the later positions (beyond sink + local)
            analysis_start = sink_window + local_window
            if analysis_start >= seq_len:
                analysis_start = seq_len // 2

            w = weights[analysis_start:]  # (analysis_len, L)

            # Locality score: fraction of attention mass within local window
            local_mass = torch.zeros(w.shape[0], device=device)
            for i, row in enumerate(w):
                pos = analysis_start + i
                local_start = max(0, pos - local_window)
                local_mass[i] = row[local_start:pos+1].sum()
            locality = local_mass.mean().item()

            # Sink concentration: attention mass on first sink_window tokens
            sink_mass = w[:, :sink_window].sum(dim=1).mean().item()

            # Entropy of attention distribution
            w_safe = w.clamp(min=1e-10)
            ent = -(w_safe * w_safe.log()).sum(dim=1).mean().item()

            # Classification
            role = "streaming" if locality > locality_threshold else "retrieval"

            heads.append(HeadProfile(
                layer=layer_idx, head=head_idx,
                locality_score=locality,
                sink_concentration=sink_mass,
                entropy=ent,
                role=role,
            ))

            if role == "retrieval":
                retrieval_heads.append((layer_idx, head_idx))
            else:
                streaming_heads.append((layer_idx, head_idx))

    return ModelProfile(
        heads=heads,
        num_layers=num_layers,
        num_heads=num_heads,
        retrieval_heads=retrieval_heads,
        streaming_heads=streaming_heads,
        locality_threshold=locality_threshold,
    )
