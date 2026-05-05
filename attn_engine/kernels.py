"""Triton kernels for sparse attention execution.

Adapted from sparse_attn_kernel.py — block-sparse forward with online softmax.
Applies fine-grained pattern masking within selected blocks.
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
    def _block_sparse_attn_fwd(
        Q, K, V, Out,
        BlockIdx,
        NumBlocks,
        sm_scale,
        stride_bh, stride_seq, stride_d,
        S,  # sink tokens (positions < S always visible)
        W,  # local window size (positions within W of query visible)
        N_CTX: tl.constexpr,
        MAX_KV_BLOCKS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        m_start = pid_m * BLOCK_M
        m_offs = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offs < N_CTX

        q_base = Q + pid_bh * stride_bh
        k_base = K + pid_bh * stride_bh
        v_base = V + pid_bh * stride_bh
        o_base = Out + pid_bh * stride_bh

        # Load Q block
        q_ptrs = q_base + m_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        n_active = tl.load(NumBlocks + pid_m)

        # Online softmax state
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for idx in range(MAX_KV_BLOCKS):
            if idx < n_active:
                block_n = tl.load(BlockIdx + pid_m * MAX_KV_BLOCKS + idx)
                n_start = block_n * BLOCK_N
                n_offs = n_start + tl.arange(0, BLOCK_N)
                n_mask = n_offs < N_CTX

                # Load K^T
                k_ptrs = k_base + n_offs[None, :] * stride_seq + tl.arange(0, BLOCK_D)[:, None] * stride_d
                k = tl.load(k_ptrs, mask=n_mask[None, :], other=0.0)

                # QK^T
                qk = tl.dot(q, k) * sm_scale

                # Fine-grained mask: causal AND (sink OR local)
                causal = m_offs[:, None] >= n_offs[None, :]
                is_sink = n_offs[None, :] < S
                is_local = n_offs[None, :] >= (m_offs[:, None] - W + 1)
                visible = causal & (is_sink | is_local) & m_mask[:, None] & n_mask[None, :]
                qk = tl.where(visible, qk, float("-inf"))

                # Online softmax
                m_ij = tl.max(qk, axis=1)
                new_m = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - new_m))
                p = tl.exp(tl.where(qk == float("-inf"), float("-inf"), qk - new_m[:, None]))

                # Load V
                v_ptrs = v_base + n_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
                v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = new_m

        # Normalize
        acc = acc / l_i[:, None]

        # Store
        o_ptrs = o_base + m_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _block_sparse_attn_dense_fwd(
        Q, K, V, Out,
        BlockIdx,
        NumBlocks,
        sm_scale,
        stride_bh, stride_seq, stride_d,
        N_CTX: tl.constexpr,
        MAX_KV_BLOCKS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Block-sparse kernel with only causal masking (for Dense/SlidingWindow patterns)."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        m_start = pid_m * BLOCK_M
        m_offs = m_start + tl.arange(0, BLOCK_M)
        m_mask = m_offs < N_CTX

        q_base = Q + pid_bh * stride_bh
        k_base = K + pid_bh * stride_bh
        v_base = V + pid_bh * stride_bh
        o_base = Out + pid_bh * stride_bh

        q_ptrs = q_base + m_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        n_active = tl.load(NumBlocks + pid_m)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for idx in range(MAX_KV_BLOCKS):
            if idx < n_active:
                block_n = tl.load(BlockIdx + pid_m * MAX_KV_BLOCKS + idx)
                n_start = block_n * BLOCK_N
                n_offs = n_start + tl.arange(0, BLOCK_N)
                n_mask = n_offs < N_CTX

                k_ptrs = k_base + n_offs[None, :] * stride_seq + tl.arange(0, BLOCK_D)[:, None] * stride_d
                k = tl.load(k_ptrs, mask=n_mask[None, :], other=0.0)

                qk = tl.dot(q, k) * sm_scale

                # Only causal masking
                causal = m_offs[:, None] >= n_offs[None, :]
                qk = tl.where(causal & m_mask[:, None] & n_mask[None, :], qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                new_m = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - new_m))
                p = tl.exp(tl.where(qk == float("-inf"), float("-inf"), qk - new_m[:, None]))

                v_ptrs = v_base + n_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
                v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = new_m

        acc = acc / l_i[:, None]

        o_ptrs = o_base + m_offs[:, None] * stride_seq + tl.arange(0, BLOCK_D)[None, :] * stride_d
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask[:, None])


def triton_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_idx: torch.Tensor,
    num_blocks: torch.Tensor,
    max_kv_blocks: int,
    block_size: int = 64,
    sink: int = 0,
    window: int = 0,
) -> torch.Tensor:
    """Run block-sparse attention via Triton.

    Args:
        q, k, v: (batch_heads, seq_len, head_dim)
        block_idx: (n_query_blocks, max_kv_blocks) int32
        num_blocks: (n_query_blocks,) int32
        max_kv_blocks: max active KV blocks per query block
        block_size: block size (BLOCK_M = BLOCK_N)
        sink: number of sink tokens (fine-grained masking)
        window: local window size (fine-grained masking)
              If both sink=0 and window=0, only causal masking is applied.

    Returns:
        out: same shape as q
    """
    assert q.is_cuda, "Triton kernel requires CUDA tensors"
    BH, N, D = q.shape
    sm_scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    grid = (triton.cdiv(N, block_size), BH)

    if sink > 0 or window > 0:
        # Use fine-grained sink+local masking kernel
        _block_sparse_attn_fwd[grid](
            q, k, v, out,
            block_idx, num_blocks,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2),
            S=sink,
            W=window if window > 0 else N,  # window=0 means full causal within blocks
            N_CTX=N,
            MAX_KV_BLOCKS=max_kv_blocks,
            BLOCK_M=block_size,
            BLOCK_N=block_size,
            BLOCK_D=D,
        )
    else:
        # Dense/causal-only kernel (no pattern masking)
        _block_sparse_attn_dense_fwd[grid](
            q, k, v, out,
            block_idx, num_blocks,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2),
            N_CTX=N,
            MAX_KV_BLOCKS=max_kv_blocks,
            BLOCK_M=block_size,
            BLOCK_N=block_size,
            BLOCK_D=D,
        )
    return out


def eager_masked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Reference attention using PyTorch SDPA with explicit mask.

    Args:
        q, k, v: (batch_heads, seq_len, head_dim) or (batch, heads, seq_len, head_dim)
        mask: (seq_len, seq_len)

    Returns:
        out: same shape as q
    """
    if q.dim() == 3:
        q_4d = q.unsqueeze(1)
        k_4d = k.unsqueeze(1)
        v_4d = v.unsqueeze(1)
    else:
        q_4d = q
        k_4d = k
        v_4d = v

    mask_4d = mask.unsqueeze(0).unsqueeze(0).to(dtype=q_4d.dtype)
    out = torch.nn.functional.scaled_dot_product_attention(
        q_4d, k_4d, v_4d, attn_mask=mask_4d
    )

    if q.dim() == 3:
        return out.squeeze(1)
    return out
