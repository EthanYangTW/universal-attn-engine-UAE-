"""Fused quantized decode kernels.

Load int8/int4 KV directly from HBM, dequantize in registers during attention.
Eliminates the separate dequant pass that materializes full-precision tensors.

Memory traffic comparison (single decode step, N=8192, H=32, D=128):
  - fp16 dense:  8192 * 128 * 2 * 2 = 4MB per head
  - int8 fused:  8192 * 128 * 1 + 8192 * 2 = 1.03MB per head (3.9x less)
  - int4 fused:  8192 * 64 + 8192 * 8 = 0.58MB per head (6.9x less)
  - sparse int8: 576 * 128 * 1 + 576 * 2 = 74KB per head (54x less)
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
    def _decode_quant_int8_splitk_fwd(
        Q,              # (BH, D) float16
        K_quant,        # (BH, kv_len, D) int8
        V_quant,        # (BH, kv_len, D) int8
        K_scales,       # (BH, kv_len) float16
        V_scales,       # (BH, kv_len) float16
        # Partial outputs per split
        M_partial,      # (BH, N_SPLITS) float32 — partial max
        L_partial,      # (BH, N_SPLITS) float32 — partial lse
        Acc_partial,    # (BH, N_SPLITS, D) float32 — partial weighted sum
        sm_scale,
        stride_q_bh, stride_q_d,
        stride_kv_bh, stride_kv_seq, stride_kv_d,
        stride_s_bh, stride_s_seq,
        stride_m_bh, stride_m_split,
        stride_acc_bh, stride_acc_split, stride_acc_d,
        KV_LEN: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        N_SPLITS: tl.constexpr,
    ):
        """Split-K int8 decode: each program handles a chunk of KV positions.

        Grid: (BH, N_SPLITS). Each split processes KV_LEN/N_SPLITS positions.
        Produces partial (max, lse, acc) that get reduced in a second pass.
        """
        pid_bh = tl.program_id(0)
        pid_split = tl.program_id(1)

        # This split handles KV positions [split_start, split_end)
        chunk_size = (KV_LEN + N_SPLITS - 1) // N_SPLITS
        split_start = pid_split * chunk_size
        split_end = tl.minimum(split_start + chunk_size, KV_LEN)

        d_offs = tl.arange(0, BLOCK_D)
        q = tl.load(Q + pid_bh * stride_q_bh + d_offs * stride_q_d).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        # Process this split's chunk in blocks of BLOCK_KV
        n_iters = (chunk_size + BLOCK_KV - 1) // BLOCK_KV
        for block_idx in range(n_iters):
            kv_pos = split_start + block_idx * BLOCK_KV + tl.arange(0, BLOCK_KV)

            for local_idx in range(BLOCK_KV):
                pos = split_start + block_idx * BLOCK_KV + local_idx
                if pos < split_end:
                    # Load int8 K + scale, dequant in registers
                    k_int8 = tl.load(
                        K_quant + pid_bh * stride_kv_bh + pos * stride_kv_seq + d_offs * stride_kv_d
                    ).to(tl.float32)
                    k_scale = tl.load(K_scales + pid_bh * stride_s_bh + pos * stride_s_seq).to(tl.float32)
                    k = k_int8 * k_scale

                    qk = tl.sum(q * k) * sm_scale

                    new_m = tl.maximum(m_i, qk)
                    alpha = tl.exp(m_i - new_m)
                    p = tl.exp(qk - new_m)

                    v_int8 = tl.load(
                        V_quant + pid_bh * stride_kv_bh + pos * stride_kv_seq + d_offs * stride_kv_d
                    ).to(tl.float32)
                    v_scale = tl.load(V_scales + pid_bh * stride_s_bh + pos * stride_s_seq).to(tl.float32)
                    v = v_int8 * v_scale

                    acc = acc * alpha + p * v
                    l_i = l_i * alpha + p
                    m_i = new_m

        # Store partial results
        tl.store(M_partial + pid_bh * stride_m_bh + pid_split * stride_m_split, m_i)
        tl.store(L_partial + pid_bh * stride_m_bh + pid_split * stride_m_split, l_i)
        tl.store(Acc_partial + pid_bh * stride_acc_bh + pid_split * stride_acc_split + d_offs * stride_acc_d, acc)

    @triton.jit
    def _decode_splitk_reduce(
        M_partial,      # (BH, N_SPLITS)
        L_partial,      # (BH, N_SPLITS)
        Acc_partial,    # (BH, N_SPLITS, D)
        Out,            # (BH, D)
        stride_m_bh, stride_m_split,
        stride_acc_bh, stride_acc_split, stride_acc_d,
        stride_o_bh, stride_o_d,
        BLOCK_D: tl.constexpr,
        N_SPLITS: tl.constexpr,
    ):
        """Reduce partial results from split-K into final output."""
        pid_bh = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)

        # Find global max across splits
        global_m = float("-inf")
        for s in range(N_SPLITS):
            m_s = tl.load(M_partial + pid_bh * stride_m_bh + s * stride_m_split)
            global_m = tl.maximum(global_m, m_s)

        # Combine with log-sum-exp correction
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        l_total = 0.0

        for s in range(N_SPLITS):
            m_s = tl.load(M_partial + pid_bh * stride_m_bh + s * stride_m_split)
            l_s = tl.load(L_partial + pid_bh * stride_m_bh + s * stride_m_split)
            acc_s = tl.load(Acc_partial + pid_bh * stride_acc_bh + s * stride_acc_split + d_offs * stride_acc_d)

            # Rescale this split's contribution
            correction = tl.exp(m_s - global_m)
            acc = acc + acc_s * correction
            l_total = l_total + l_s * correction

        # Normalize
        acc = acc / l_total
        tl.store(Out + pid_bh * stride_o_bh + d_offs * stride_o_d, acc.to(Out.dtype.element_ty))

    @triton.jit
    def _decode_quant_int8_sparse_fwd(
        Q,              # (BH, D) float16
        K_quant,        # (BH, kv_len, D) int8
        V_quant,        # (BH, kv_len, D) int8
        K_scales,       # (BH, kv_len, 1) float16
        V_scales,       # (BH, kv_len, 1) float16
        Indices,        # (n_selected,) int32 — positions to attend
        Out,            # (BH, D) float16
        n_selected,
        sm_scale,
        stride_q_bh, stride_q_d,
        stride_kv_bh, stride_kv_seq, stride_kv_d,
        stride_s_bh, stride_s_seq,
        stride_o_bh, stride_o_d,
        N_SELECTED: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused sparse int8 decode — gather + dequant + attention in one pass.

        Combines sparse selection with quantized KV for maximum memory savings.
        """
        pid_bh = tl.program_id(0)

        d_offs = tl.arange(0, BLOCK_D)
        q = tl.load(Q + pid_bh * stride_q_bh + d_offs * stride_q_d).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for idx in range(N_SELECTED):
            if idx < n_selected:
                kv_pos = tl.load(Indices + idx)

                # Load + dequant K
                k_int8 = tl.load(
                    K_quant + pid_bh * stride_kv_bh + kv_pos * stride_kv_seq + d_offs * stride_kv_d
                ).to(tl.float32)
                k_scale = tl.load(K_scales + pid_bh * stride_s_bh + kv_pos * stride_s_seq).to(tl.float32)
                k = k_int8 * k_scale

                qk = tl.sum(q * k) * sm_scale

                new_m = tl.maximum(m_i, qk)
                alpha = tl.exp(m_i - new_m)
                p = tl.exp(qk - new_m)

                # Load + dequant V
                v_int8 = tl.load(
                    V_quant + pid_bh * stride_kv_bh + kv_pos * stride_kv_seq + d_offs * stride_kv_d
                ).to(tl.float32)
                v_scale = tl.load(V_scales + pid_bh * stride_s_bh + kv_pos * stride_s_seq).to(tl.float32)
                v = v_int8 * v_scale

                acc = acc * alpha + p * v
                l_i = l_i * alpha + p
                m_i = new_m

        acc = acc / l_i
        tl.store(Out + pid_bh * stride_o_bh + d_offs * stride_o_d, acc.to(Out.dtype.element_ty))


def triton_decode_quant_int8(
    query: torch.Tensor,
    k_quant: torch.Tensor,
    v_quant: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    n_splits: int = 0,
) -> torch.Tensor:
    """Fused split-K int8 decode attention — dense (all KV positions).

    Split-K parallelizes across KV positions for memory bandwidth utilization.

    Args:
        query: (batch_heads, head_dim) float16/bfloat16
        k_quant: (batch_heads, kv_len, head_dim) int8
        v_quant: (batch_heads, kv_len, head_dim) int8
        k_scales: (batch_heads, kv_len, 1) float16
        v_scales: (batch_heads, kv_len, 1) float16
        n_splits: number of KV splits (0 = auto)

    Returns:
        output: (batch_heads, head_dim)
    """
    BH, D = query.shape
    kv_len = k_quant.shape[1]
    sm_scale = 1.0 / math.sqrt(D)

    # Auto-select splits based on KV length
    if n_splits <= 0:
        if kv_len <= 512:
            n_splits = 4
        elif kv_len <= 2048:
            n_splits = 8
        elif kv_len <= 8192:
            n_splits = 16
        else:
            n_splits = 32

    query = query.contiguous()
    k_quant = k_quant.contiguous()
    v_quant = v_quant.contiguous()
    k_scales = k_scales.squeeze(-1).contiguous()
    v_scales = v_scales.squeeze(-1).contiguous()

    # Allocate partial buffers
    m_partial = torch.empty(BH, n_splits, device=query.device, dtype=torch.float32)
    l_partial = torch.empty(BH, n_splits, device=query.device, dtype=torch.float32)
    acc_partial = torch.empty(BH, n_splits, D, device=query.device, dtype=torch.float32)
    out = torch.empty(BH, D, device=query.device, dtype=query.dtype)

    BLOCK_KV = 16  # positions per inner loop iteration

    # Phase 1: Split-K compute
    grid_phase1 = (BH, n_splits)
    _decode_quant_int8_splitk_fwd[grid_phase1](
        query, k_quant, v_quant, k_scales, v_scales,
        m_partial, l_partial, acc_partial,
        sm_scale,
        query.stride(0), query.stride(1),
        k_quant.stride(0), k_quant.stride(1), k_quant.stride(2),
        k_scales.stride(0), k_scales.stride(1),
        m_partial.stride(0), m_partial.stride(1),
        acc_partial.stride(0), acc_partial.stride(1), acc_partial.stride(2),
        KV_LEN=kv_len,
        BLOCK_D=D,
        BLOCK_KV=BLOCK_KV,
        N_SPLITS=n_splits,
    )

    # Phase 2: Reduce
    grid_phase2 = (BH,)
    _decode_splitk_reduce[grid_phase2](
        m_partial, l_partial, acc_partial, out,
        m_partial.stride(0), m_partial.stride(1),
        acc_partial.stride(0), acc_partial.stride(1), acc_partial.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=D,
        N_SPLITS=n_splits,
    )
    return out


def triton_decode_quant_int8_sparse(
    query: torch.Tensor,
    k_quant: torch.Tensor,
    v_quant: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Fused sparse int8 decode — gather + dequant + attention in one kernel.

    Maximum memory efficiency: loads only selected positions in int8.

    Args:
        query: (batch_heads, head_dim)
        k_quant: (batch_heads, kv_len, head_dim) int8
        v_quant: (batch_heads, kv_len, head_dim) int8
        k_scales: (batch_heads, kv_len, 1) float16
        v_scales: (batch_heads, kv_len, 1) float16
        indices: (n_selected,) int32

    Returns:
        output: (batch_heads, head_dim)
    """
    BH, D = query.shape
    n_selected = indices.shape[0]
    sm_scale = 1.0 / math.sqrt(D)

    out = torch.empty(BH, D, device=query.device, dtype=query.dtype)

    query = query.contiguous()
    k_quant = k_quant.contiguous()
    v_quant = v_quant.contiguous()
    k_scales = k_scales.squeeze(-1).contiguous()
    v_scales = v_scales.squeeze(-1).contiguous()
    indices = indices.to(torch.int32).contiguous()

    N_SELECTED = triton.next_power_of_2(n_selected)

    grid = (BH,)
    _decode_quant_int8_sparse_fwd[grid](
        query, k_quant, v_quant, k_scales, v_scales, indices, out,
        n_selected,
        sm_scale,
        query.stride(0), query.stride(1),
        k_quant.stride(0), k_quant.stride(1), k_quant.stride(2),
        k_scales.stride(0), k_scales.stride(1),
        out.stride(0), out.stride(1),
        N_SELECTED=N_SELECTED,
        BLOCK_D=D,
    )
    return out


def eager_decode_quant_int8(
    query: torch.Tensor,
    k_quant: torch.Tensor,
    v_quant: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    indices: torch.Tensor = None,
) -> torch.Tensor:
    """Eager (CPU/non-Triton) fallback for quantized decode attention."""
    from attn_engine.quantize import QuantizedTensor, dequantize_int8

    qt_k = QuantizedTensor(data=k_quant, scales=k_scales, bits=8, group_size=k_quant.shape[-1])
    qt_v = QuantizedTensor(data=v_quant, scales=v_scales, bits=8, group_size=v_quant.shape[-1])

    k = dequantize_int8(qt_k).to(query.dtype)
    v = dequantize_int8(qt_v).to(query.dtype)

    if indices is not None:
        k = k[:, indices.long()]
        v = v[:, indices.long()]

    BH, kv_len, D = k.shape
    scale = 1.0 / math.sqrt(D)
    q = query.unsqueeze(1)  # (BH, 1, D)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (BH, 1, kv_len)
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, v).squeeze(1)  # (BH, D)
    return out
