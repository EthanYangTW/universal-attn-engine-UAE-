"""Content-dependent dynamic routing for prefill attention.

Two-phase coarse-to-fine attention:
  1. Coarse: Q_block @ mean(K_block)^T → block-level relevance scores
  2. Select: top-k blocks per query block (+ guaranteed fallback blocks)
  3. Fine: full attention within selected blocks via Triton kernel

Training-free — works on any pretrained model. The hypothesis is that
content-dependent selection catches important "retrieval" positions that
static sink+local misses, enabling higher sparsity without quality loss.
"""
from __future__ import annotations
from typing import Optional
import math
import torch
import torch.nn.functional as F

from attn_engine.spec import DynamicRouting, SinkLocal, Dense, Pattern
from attn_engine.compile import compile_pattern, CompiledAttention, _pack_indices
from attn_engine.kernels import HAS_TRITON, triton_block_sparse_attention, eager_masked_attention


def _coarse_block_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    routing: DynamicRouting,
    block_size: int,
) -> tuple[torch.Tensor, int, int]:
    """Compute coarse block-level scores. Shared by all routing variants."""
    BH, N, D = q.shape
    n_blocks = (N + block_size - 1) // block_size
    pad_len = n_blocks * block_size - N

    if pad_len > 0:
        k_padded = F.pad(k, (0, 0, 0, pad_len))
        q_padded = F.pad(q, (0, 0, 0, pad_len))
    else:
        k_padded = k
        q_padded = q

    k_blocks = k_padded.reshape(BH, n_blocks, block_size, D)
    q_blocks = q_padded.reshape(BH, n_blocks, block_size, D)

    k_means = k_blocks.mean(dim=2)
    q_means = q_blocks.mean(dim=2)

    if routing.score_fn is not None:
        block_scores = routing.score_fn(q_means, k_means)
    else:
        scale = 1.0 / math.sqrt(D)
        block_scores = torch.matmul(q_means, k_means.transpose(-2, -1)) * scale

    causal_block_mask = torch.triu(
        torch.ones(n_blocks, n_blocks, device=q.device, dtype=torch.bool),
        diagonal=1,
    )
    block_scores.masked_fill_(causal_block_mask.unsqueeze(0), float("-inf"))

    return block_scores, n_blocks, min(routing.top_k, n_blocks)


def _build_block_mask_tensor(
    top_indices: torch.Tensor,
    fallback_compiled: CompiledAttention,
    n_blocks: int,
    device,
) -> torch.Tensor:
    """Build a (n_blocks, n_blocks) bool mask from top-k indices + fallback.

    Pure tensor ops, no Python loops over blocks.
    Returns mask[qb, kb] = True if kb is active for qb.
    """
    # Fallback mask: (n_blocks, n_blocks)
    fb_mask = torch.zeros(n_blocks, n_blocks, device=device, dtype=torch.bool)
    for qb in range(n_blocks):
        n_fb = fallback_compiled.num_blocks[qb].item()
        fb_mask[qb, fallback_compiled.block_idx[qb, :n_fb].long()] = True

    # Dynamic mask: union top-k across specified heads
    # top_indices: (n_heads, n_blocks, actual_k)
    dyn_mask = torch.zeros(n_blocks, n_blocks, device=device, dtype=torch.bool)
    # Scatter: for each (head, qb, ki), set dyn_mask[qb, top_indices[head,qb,ki]] = True
    for qb in range(n_blocks):
        selected = top_indices[:, qb, :].reshape(-1)  # all heads' picks for this qb
        selected = selected[selected <= qb]  # causal
        if selected.numel() > 0:
            dyn_mask[qb].scatter_(0, selected.long(), True)

    return fb_mask | dyn_mask


def dynamic_route_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    routing: DynamicRouting,
    block_size: int = 64,
) -> torch.Tensor:
    """Content-dependent routed attention for prefill.

    Union across all heads (shared block schedule). Fast but low sparsity
    when heads disagree on important blocks.

    Args:
        q, k, v: (batch_heads, seq_len, head_dim)
        routing: DynamicRouting spec
        block_size: block size for coarse scoring

    Returns:
        (output, compiled): output tensor + CompiledAttention with block schedule
    """
    BH, N, D = q.shape
    block_scores, n_blocks, actual_k = _coarse_block_scores(q, k, routing, block_size)

    _, top_indices = block_scores.topk(actual_k, dim=-1)  # (BH, n_blocks, actual_k)

    fallback_compiled = compile_pattern(routing.fallback, N, block_size)
    mask = _build_block_mask_tensor(top_indices, fallback_compiled, n_blocks, q.device)

    # Convert bool mask to packed indices
    all_indices = []
    for qb in range(n_blocks):
        active = mask[qb].nonzero(as_tuple=True)[0].tolist()
        all_indices.append(active)

    compiled = _pack_indices(all_indices, n_blocks, N, block_size, routing)
    compiled = compiled.to(q.device)

    # Causal-only masking: block selection IS the sparsity mechanism
    if HAS_TRITON and q.is_cuda:
        out = triton_block_sparse_attention(
            q, k, v,
            block_idx=compiled.block_idx,
            num_blocks=compiled.num_blocks,
            max_kv_blocks=compiled.max_kv_blocks,
            block_size=block_size,
            sink=0,
            window=0,
        )
    else:
        mask_2d = _build_mask_from_blocks(compiled, N, q.device, q.dtype)
        out = eager_masked_attention(q, k, v, mask=mask_2d)

    return out, compiled


def dynamic_route_prefill_per_head(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    routing: DynamicRouting,
    block_size: int = 64,
) -> torch.Tensor:
    """Per-head dynamic routing — each head gets its own block schedule.

    More expensive (separate kernel launch per head group), but captures
    head-specific attention patterns. Use when heads have very different
    routing needs (retrieval vs streaming).

    Args:
        q, k, v: (batch_heads, seq_len, head_dim)
        routing: DynamicRouting spec

    Returns:
        out: (batch_heads, seq_len, head_dim)
    """
    BH, N, D = q.shape
    top_k = routing.top_k
    n_blocks = (N + block_size - 1) // block_size

    pad_len = n_blocks * block_size - N
    if pad_len > 0:
        k_padded = F.pad(k, (0, 0, 0, pad_len))
        q_padded = F.pad(q, (0, 0, 0, pad_len))
    else:
        k_padded = k
        q_padded = q

    k_blocks = k_padded.reshape(BH, n_blocks, block_size, D)
    q_blocks = q_padded.reshape(BH, n_blocks, block_size, D)

    k_means = k_blocks.mean(dim=2)
    q_means = q_blocks.mean(dim=2)

    scale = 1.0 / math.sqrt(D)
    block_scores = torch.matmul(q_means, k_means.transpose(-2, -1)) * scale

    causal_block_mask = torch.triu(
        torch.ones(n_blocks, n_blocks, device=q.device, dtype=torch.bool),
        diagonal=1,
    )
    block_scores.masked_fill_(causal_block_mask.unsqueeze(0), float("-inf"))

    actual_k = min(top_k, n_blocks)
    _, top_indices = block_scores.topk(actual_k, dim=-1)  # (BH, n_blocks, actual_k)

    fallback_compiled = compile_pattern(routing.fallback, N, block_size)
    sink, window = _extract_routing_params(routing)

    # Process each head independently
    out = torch.empty_like(q)
    sparsities = []

    for bh in range(BH):
        all_indices = []
        for qb in range(n_blocks):
            active = set()
            n_fb = fallback_compiled.num_blocks[qb].item()
            for j in range(n_fb):
                active.add(fallback_compiled.block_idx[qb, j].item())
            for ki in range(actual_k):
                kb = top_indices[bh, qb, ki].item()
                if kb <= qb:
                    active.add(kb)
            all_indices.append(sorted(active))

        compiled = _pack_indices(all_indices, n_blocks, N, block_size, routing)
        compiled = compiled.to(q.device)
        sparsities.append(compiled.sparsity)

        q_h = q[bh:bh+1]
        k_h = k[bh:bh+1]
        v_h = v[bh:bh+1]

        if HAS_TRITON and q.is_cuda:
            out[bh:bh+1] = triton_block_sparse_attention(
                q_h, k_h, v_h,
                block_idx=compiled.block_idx,
                num_blocks=compiled.num_blocks,
                max_kv_blocks=compiled.max_kv_blocks,
                block_size=block_size,
                sink=0,
                window=0,
            )
        else:
            mask = _build_mask_from_blocks(compiled, N, q.device, q.dtype)
            out[bh:bh+1] = eager_masked_attention(q_h, k_h, v_h, mask=mask)

    return out, sum(sparsities) / len(sparsities)


def dynamic_route_prefill_grouped(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    routing: DynamicRouting,
    n_groups: int = 4,
    block_size: int = 64,
) -> tuple[torch.Tensor, float]:
    """Grouped dynamic routing — cluster heads by similarity, one schedule per group.

    Balances sparsity (per-head) with efficiency (shared schedule).
    Groups heads based on which blocks they consider important, then
    takes the union within each group.

    Args:
        q, k, v: (batch_heads, seq_len, head_dim)
        routing: DynamicRouting spec
        n_groups: number of head groups (fewer = faster, more = sparser)
        block_size: block size

    Returns:
        (output, avg_sparsity)
    """
    BH, N, D = q.shape
    block_scores, n_blocks, actual_k = _coarse_block_scores(q, k, routing, block_size)

    _, top_indices = block_scores.topk(actual_k, dim=-1)  # (BH, n_blocks, actual_k)

    # Cluster heads by their top-k block selections
    # Build a (BH, n_blocks * actual_k) feature vector per head
    head_features = top_indices.reshape(BH, -1).float()

    # Simple clustering: k-means-style via cosine similarity
    n_groups = min(n_groups, BH)
    if n_groups >= BH:
        # Per-head (delegate to per_head variant)
        return dynamic_route_prefill_per_head(q, k, v, routing, block_size)

    # Initialize centroids as evenly spaced heads
    centroid_idx = torch.linspace(0, BH - 1, n_groups).long()
    centroids = head_features[centroid_idx]

    # 3 iterations of k-means
    assignments = torch.zeros(BH, dtype=torch.long, device=q.device)
    for _ in range(3):
        # Assign each head to nearest centroid
        dists = torch.cdist(head_features, centroids)
        assignments = dists.argmin(dim=1)
        # Update centroids
        for g in range(n_groups):
            members = (assignments == g).nonzero(as_tuple=True)[0]
            if members.numel() > 0:
                centroids[g] = head_features[members].mean(dim=0)

    fallback_compiled = compile_pattern(routing.fallback, N, block_size)

    # Process each group
    out = torch.empty_like(q)
    sparsities = []

    for g in range(n_groups):
        members = (assignments == g).nonzero(as_tuple=True)[0]
        if members.numel() == 0:
            continue

        # Union top-k across group members only
        group_top = top_indices[members]  # (n_members, n_blocks, actual_k)
        mask = _build_block_mask_tensor(group_top, fallback_compiled, n_blocks, q.device)

        all_indices = []
        for qb in range(n_blocks):
            active = mask[qb].nonzero(as_tuple=True)[0].tolist()
            all_indices.append(active)

        compiled = _pack_indices(all_indices, n_blocks, N, block_size, routing)
        compiled = compiled.to(q.device)
        sparsities.append(compiled.sparsity)

        q_g = q[members]
        k_g = k[members]
        v_g = v[members]

        if HAS_TRITON and q.is_cuda:
            out_g = triton_block_sparse_attention(
                q_g, k_g, v_g,
                block_idx=compiled.block_idx,
                num_blocks=compiled.num_blocks,
                max_kv_blocks=compiled.max_kv_blocks,
                block_size=block_size,
                sink=0, window=0,
            )
        else:
            mask_2d = _build_mask_from_blocks(compiled, N, q.device, q.dtype)
            out_g = eager_masked_attention(q_g, k_g, v_g, mask=mask_2d)

        out[members] = out_g

    avg_sparsity = sum(sparsities) / len(sparsities) if sparsities else 0.0
    return out, avg_sparsity


def score_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int = 64,
    score_fn: str = "dot",
) -> torch.Tensor:
    """Compute block-level relevance scores.

    Utility function for analysis / visualization.

    Args:
        q, k: (batch_heads, seq_len, head_dim)
        block_size: block size
        score_fn: "dot" (Q_mean @ K_mean) or "max" (max over positions)

    Returns:
        scores: (batch_heads, n_q_blocks, n_kv_blocks)
    """
    BH, N, D = q.shape
    n_blocks = (N + block_size - 1) // block_size

    pad_len = n_blocks * block_size - N
    if pad_len > 0:
        k_padded = F.pad(k, (0, 0, 0, pad_len))
        q_padded = F.pad(q, (0, 0, 0, pad_len))
    else:
        k_padded = k
        q_padded = q

    k_blocks = k_padded.reshape(BH, n_blocks, block_size, D)
    q_blocks = q_padded.reshape(BH, n_blocks, block_size, D)

    scale = 1.0 / math.sqrt(D)

    if score_fn == "dot":
        k_means = k_blocks.mean(dim=2)
        q_means = q_blocks.mean(dim=2)
        scores = torch.matmul(q_means, k_means.transpose(-2, -1)) * scale
    elif score_fn == "max":
        # Max over all (qi, kj) pairs between blocks
        scores = torch.zeros(BH, n_blocks, n_blocks, device=q.device)
        for qb in range(n_blocks):
            for kb in range(qb + 1):
                qk = torch.matmul(q_blocks[:, qb], k_blocks[:, kb].transpose(-2, -1)) * scale
                scores[:, qb, kb] = qk.max(dim=-1).values.max(dim=-1).values
    else:
        raise ValueError(f"Unknown score_fn: {score_fn}")

    # Causal mask
    causal = torch.triu(torch.ones(n_blocks, n_blocks, device=q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(causal.unsqueeze(0), float("-inf"))

    return scores


def _extract_routing_params(routing: DynamicRouting) -> tuple[int, int]:
    if isinstance(routing.fallback, SinkLocal):
        return routing.fallback.sink, routing.fallback.window
    return 0, 0


def _build_mask_from_blocks(
    compiled: CompiledAttention,
    seq_len: int,
    device,
    dtype,
) -> torch.Tensor:
    """Build a dense mask from compiled block indices (for eager fallback)."""
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    bs = compiled.block_size
    n_blocks = compiled.block_idx.shape[0]

    for qb in range(n_blocks):
        qs = qb * bs
        qe = min(qs + bs, seq_len)
        n_active = compiled.num_blocks[qb].item()
        for j in range(n_active):
            kb = compiled.block_idx[qb, j].item()
            ks = kb * bs
            ke = min(ks + bs, seq_len)
            for qi in range(qs, qe):
                for ki in range(ks, min(ke, qi + 1)):
                    mask[qi, ki] = 0.0
    return mask
