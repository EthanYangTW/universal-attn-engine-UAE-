"""Decode-phase Triton kernel: single query → sparse KV gather.

This is the memory-bandwidth-bound path that matters for serving throughput.
Instead of loading all KV cache entries from HBM, we gather only the selected
subset (sink + local window), compute attention, and write the output.

Memory savings: load (sink + window) * 2 * D bytes instead of kv_len * 2 * D bytes.
At 4K context with sink=64 + window=512: load 576 entries instead of 4096 = 7.1x less memory traffic.
"""
from __future__ import annotations
import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _decode_sparse_attn_fwd(
        Q,          # (BH, 1, D) flattened to (BH, D)
        K_cache,    # (BH, kv_len, D)
        V_cache,    # (BH, kv_len, D)
        Out,        # (BH, D)
        Indices,    # (n_selected,) int32 — which KV positions to attend to
        n_selected, # scalar int
        sm_scale,
        stride_bh_q, stride_d_q,
        stride_bh_kv, stride_seq_kv, stride_d_kv,
        stride_bh_o, stride_d_o,
        KV_LEN: tl.constexpr,
        N_SELECTED: tl.constexpr,  # compile-time upper bound
        BLOCK_D: tl.constexpr,
    ):
        """Single-query sparse decode attention.

        Each program handles one (batch, head) pair.
        Loads Q once, gathers selected K/V entries, computes attention.
        """
        pid_bh = tl.program_id(0)

        # Load Q vector: (D,)
        d_offs = tl.arange(0, BLOCK_D)
        q = tl.load(Q + pid_bh * stride_bh_q + d_offs * stride_d_q)

        # Online softmax over selected KV positions
        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for idx in range(N_SELECTED):
            if idx < n_selected:
                # Load the KV position index
                kv_pos = tl.load(Indices + idx)

                # Load K at this position
                k = tl.load(K_cache + pid_bh * stride_bh_kv + kv_pos * stride_seq_kv + d_offs * stride_d_kv)

                # Q dot K
                qk = tl.sum(q * k) * sm_scale

                # Online softmax update
                new_m = tl.maximum(m_i, qk)
                alpha = tl.exp(m_i - new_m) if m_i != float("-inf") else 0.0
                p = tl.exp(qk - new_m)

                # Load V
                v = tl.load(V_cache + pid_bh * stride_bh_kv + kv_pos * stride_seq_kv + d_offs * stride_d_kv)

                acc = acc * alpha + p * v
                l_i = l_i * alpha + p
                m_i = new_m

        # Normalize
        acc = acc / l_i

        # Store output
        tl.store(Out + pid_bh * stride_bh_o + d_offs * stride_d_o, acc.to(Out.dtype.element_ty))

    @triton.jit
    def _decode_sparse_attn_fwd_blocked(
        Q,          # (BH, D)
        K_cache,    # (BH, kv_len, D)
        V_cache,    # (BH, kv_len, D)
        Out,        # (BH, D)
        Indices,    # (n_selected,) int32
        n_selected,
        sm_scale,
        stride_bh_q, stride_d_q,
        stride_bh_kv, stride_seq_kv, stride_d_kv,
        stride_bh_o, stride_d_o,
        KV_LEN: tl.constexpr,
        N_SELECTED: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_KV: tl.constexpr,  # process KV in chunks for better memory access
    ):
        """Blocked version: processes multiple KV positions per iteration for better throughput."""
        pid_bh = tl.program_id(0)

        d_offs = tl.arange(0, BLOCK_D)
        q = tl.load(Q + pid_bh * stride_bh_q + d_offs * stride_d_q)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        n_iters = (N_SELECTED + BLOCK_KV - 1) // BLOCK_KV

        for block_idx in range(n_iters):
            kv_start = block_idx * BLOCK_KV
            kv_offs = kv_start + tl.arange(0, BLOCK_KV)
            kv_mask = (kv_offs < n_selected)

            # Load indices for this block
            kv_positions = tl.load(Indices + kv_offs, mask=kv_mask, other=0)

            # Compute QK for all positions in this block
            # We need to process each one individually due to gather pattern
            for local_idx in range(BLOCK_KV):
                global_idx = kv_start + local_idx
                if global_idx < n_selected:
                    kv_pos = tl.load(Indices + global_idx)
                    k = tl.load(K_cache + pid_bh * stride_bh_kv + kv_pos * stride_seq_kv + d_offs * stride_d_kv)
                    qk = tl.sum(q * k) * sm_scale

                    new_m = tl.maximum(m_i, qk)
                    alpha = tl.exp(m_i - new_m) if m_i != float("-inf") else 0.0
                    p = tl.exp(qk - new_m)

                    v = tl.load(V_cache + pid_bh * stride_bh_kv + kv_pos * stride_seq_kv + d_offs * stride_d_kv)
                    acc = acc * alpha + p * v
                    l_i = l_i * alpha + p
                    m_i = new_m

        acc = acc / l_i
        tl.store(Out + pid_bh * stride_bh_o + d_offs * stride_d_o, acc.to(Out.dtype.element_ty))


def triton_decode_sparse_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Decode-phase sparse attention via Triton.

    Single query attends to a subset of cached KV entries specified by indices.

    Args:
        query: (batch_heads, head_dim) — single query per head
        keys: (batch_heads, kv_len, head_dim) — full KV cache
        values: (batch_heads, kv_len, head_dim) — full KV cache
        indices: (n_selected,) int32 — which positions to attend to

    Returns:
        output: (batch_heads, head_dim)
    """
    assert query.is_cuda, "Triton kernel requires CUDA tensors"

    BH, D = query.shape
    kv_len = keys.shape[1]
    n_selected = indices.shape[0]

    sm_scale = 1.0 / math.sqrt(D)
    out = torch.empty(BH, D, device=query.device, dtype=query.dtype)

    if not query.is_contiguous():
        query = query.contiguous()
    if not keys.is_contiguous():
        keys = keys.contiguous()
    if not values.is_contiguous():
        values = values.contiguous()
    indices = indices.to(torch.int32).contiguous()

    # Round up n_selected to next power of 2 for compile-time constant
    N_SELECTED = triton.next_power_of_2(n_selected)

    grid = (BH,)

    _decode_sparse_attn_fwd[grid](
        query, keys, values, out, indices,
        n_selected,
        sm_scale,
        query.stride(0), query.stride(1),
        keys.stride(0), keys.stride(1), keys.stride(2),
        out.stride(0), out.stride(1),
        KV_LEN=kv_len,
        N_SELECTED=N_SELECTED,
        BLOCK_D=D,
    )
    return out


def triton_decode_sink_local_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    sink: int,
    window: int,
) -> torch.Tensor:
    """Decode attention with sink+local pattern — builds indices and dispatches.

    Convenience wrapper that computes the selection indices for sink+local
    pattern and calls the sparse decode kernel.

    Args:
        query: (batch_heads, head_dim)
        keys: (batch_heads, kv_len, head_dim)
        values: (batch_heads, kv_len, head_dim)
        sink: number of initial tokens always attended to
        window: local window size

    Returns:
        output: (batch_heads, head_dim)
    """
    kv_len = keys.shape[1]

    # Build index set: sink positions + local window positions
    sink_indices = torch.arange(min(sink, kv_len), device=query.device, dtype=torch.int32)
    local_start = max(sink, kv_len - window)  # avoid overlap with sinks
    local_indices = torch.arange(local_start, kv_len, device=query.device, dtype=torch.int32)

    # Concatenate and deduplicate (in case of overlap when kv_len is small)
    indices = torch.cat([sink_indices, local_indices]).unique()

    return triton_decode_sparse_attention(query, keys, values, indices)
