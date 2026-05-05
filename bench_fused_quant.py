"""Benchmark: Fused quantized decode kernel vs naive dequant+attention.

Measures the latency win from loading int8 directly in the kernel vs
materializing dequantized tensors in HBM first.
"""
import argparse
import time
import math
import torch
import torch.nn.functional as F

from attn_engine.quantize import quantize_per_token_int8, dequantize_int8, QuantizedTensor


def reference_decode(q, k, v):
    """Standard fp16 decode attention."""
    BH, D = q.shape
    scale = D ** -0.5
    scores = torch.matmul(q.unsqueeze(1), k.transpose(-2, -1)) * scale
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v).squeeze(1)


def naive_dequant_decode(q, k_int8, v_int8, k_scales, v_scales, dtype):
    """Naive: dequant full tensor, then standard attention."""
    qt_k = QuantizedTensor(data=k_int8, scales=k_scales, bits=8, group_size=k_int8.shape[-1])
    qt_v = QuantizedTensor(data=v_int8, scales=v_scales, bits=8, group_size=v_int8.shape[-1])
    k = dequantize_int8(qt_k).to(dtype)
    v = dequantize_int8(qt_v).to(dtype)
    return reference_decode(q, k, v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
    args = parser.parse_args()

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    print(f"Fused Quantized Decode Kernel Benchmark")
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  dtype: {dtype}")

    # Check if Triton available
    try:
        from attn_engine.kernels_quant import (
            triton_decode_quant_int8,
            triton_decode_quant_int8_sparse,
            HAS_TRITON,
        )
        has_triton = HAS_TRITON and device == "cuda"
    except ImportError:
        has_triton = False

    if not has_triton:
        print("  Triton not available — running eager only")

    BH = 32
    D = 128
    n_warmup = 10
    n_iter = 50
    seq_lens = [512, 1024, 2048, 4096, 8192, 16384, 32768]

    sync = torch.cuda.synchronize if device == "cuda" else lambda: None

    # ============================================================
    # Benchmark 1: Dense decode — fp16 vs naive int8 vs fused int8
    # ============================================================
    print(f"\n{'='*75}")
    print(f"Dense Decode: fp16 vs Naive-Dequant-int8 vs Fused-int8")
    print(f"{'='*75}")
    print(f"  BH={BH}, D={D}")
    print(f"\n  {'KV Len':>7} | {'fp16 (us)':>10} | {'naive int8':>11} | {'fused int8':>11} | {'fused speedup':>14}")
    print(f"  {'-'*7}-+-{'-'*10}-+-{'-'*11}-+-{'-'*11}-+-{'-'*14}")

    for kv_len in seq_lens:
        q = torch.randn(BH, D, device=device, dtype=dtype)
        k = torch.randn(BH, kv_len, D, device=device, dtype=dtype)
        v = torch.randn(BH, kv_len, D, device=device, dtype=dtype)

        # Quantize KV
        qt_k = quantize_per_token_int8(k)
        qt_v = quantize_per_token_int8(v)
        k_int8 = qt_k.data.contiguous()
        v_int8 = qt_v.data.contiguous()
        k_scales = qt_k.scales.contiguous()
        v_scales = qt_v.scales.contiguous()

        # Warmup
        for _ in range(n_warmup):
            reference_decode(q, k, v)
            if has_triton:
                triton_decode_quant_int8(q, k_int8, v_int8, k_scales, v_scales)
        sync()

        # fp16 baseline
        t0 = time.perf_counter()
        for _ in range(n_iter):
            reference_decode(q, k, v)
        sync()
        t_fp16 = (time.perf_counter() - t0) / n_iter * 1e6

        # Naive dequant
        t0 = time.perf_counter()
        for _ in range(n_iter):
            naive_dequant_decode(q, k_int8, v_int8, k_scales, v_scales, dtype)
        sync()
        t_naive = (time.perf_counter() - t0) / n_iter * 1e6

        # Fused int8
        if has_triton:
            t0 = time.perf_counter()
            for _ in range(n_iter):
                triton_decode_quant_int8(q, k_int8, v_int8, k_scales, v_scales)
            sync()
            t_fused = (time.perf_counter() - t0) / n_iter * 1e6
            speedup = t_naive / t_fused
            print(f"  {kv_len:>7} | {t_fp16:>9.1f} | {t_naive:>10.1f} | {t_fused:>10.1f} | {speedup:>12.2f}x")
        else:
            print(f"  {kv_len:>7} | {t_fp16:>9.1f} | {t_naive:>10.1f} | {'N/A':>11} | {'N/A':>14}")

    # ============================================================
    # Benchmark 2: Sparse decode — gather+SDPA vs fused sparse int8
    # ============================================================
    if has_triton:
        print(f"\n{'='*75}")
        print(f"Sparse Decode: Gather+fp16 vs Fused-Sparse-int8")
        print(f"{'='*75}")
        print(f"  sink=64, window=512 → budget=576 selected positions")
        print(f"\n  {'KV Len':>7} | {'gather+fp16':>12} | {'fused sparse':>13} | {'speedup':>8} | {'mem ratio':>10}")
        print(f"  {'-'*7}-+-{'-'*12}-+-{'-'*13}-+-{'-'*8}-+-{'-'*10}")

        sink, window = 64, 512
        budget = sink + window

        for kv_len in seq_lens:
            if kv_len < budget:
                continue

            q = torch.randn(BH, D, device=device, dtype=dtype)
            k = torch.randn(BH, kv_len, D, device=device, dtype=dtype)
            v = torch.randn(BH, kv_len, D, device=device, dtype=dtype)

            # Build sparse indices (sink + local window)
            sink_idx = torch.arange(sink, device=device, dtype=torch.int32)
            local_idx = torch.arange(kv_len - window, kv_len, device=device, dtype=torch.int32)
            indices = torch.cat([sink_idx, local_idx]).unique()
            n_sel = indices.shape[0]

            # Quantize
            qt_k = quantize_per_token_int8(k)
            qt_v = quantize_per_token_int8(v)
            k_int8 = qt_k.data.contiguous()
            v_int8 = qt_v.data.contiguous()
            k_scales = qt_k.scales.contiguous()
            v_scales = qt_v.scales.contiguous()

            # Gather + fp16 attention (current best approach)
            k_gathered = k[:, indices.long()].contiguous()
            v_gathered = v[:, indices.long()].contiguous()

            for _ in range(n_warmup):
                reference_decode(q, k_gathered, v_gathered)
                triton_decode_quant_int8_sparse(q, k_int8, v_int8, k_scales, v_scales, indices)
            sync()

            # Gather + fp16
            t0 = time.perf_counter()
            for _ in range(n_iter):
                reference_decode(q, k_gathered, v_gathered)
            sync()
            t_gather = (time.perf_counter() - t0) / n_iter * 1e6

            # Fused sparse int8
            t0 = time.perf_counter()
            for _ in range(n_iter):
                triton_decode_quant_int8_sparse(q, k_int8, v_int8, k_scales, v_scales, indices)
            sync()
            t_fused_sparse = (time.perf_counter() - t0) / n_iter * 1e6

            # Memory ratio: fused reads int8 from full cache (n_sel * D * 1 byte)
            # gather reads fp16 gathered buffer (n_sel * D * 2 bytes) but also stored full fp16 cache
            # The real win: fused int8 stores the cache in int8 (half the total memory)
            fp16_cache_bytes = kv_len * D * 2 * 2  # K + V in fp16
            int8_cache_bytes = kv_len * D * 1 * 2 + kv_len * 2 * 2  # K + V int8 + scales
            mem_ratio = int8_cache_bytes / fp16_cache_bytes

            speedup = t_gather / t_fused_sparse
            print(f"  {kv_len:>7} | {t_gather:>11.1f} | {t_fused_sparse:>12.1f} | {speedup:>7.2f}x | {mem_ratio:>9.1%}")

    # ============================================================
    # Benchmark 3: Quality verification
    # ============================================================
    print(f"\n{'='*75}")
    print(f"Quality: Fused int8 vs Reference fp16")
    print(f"{'='*75}")

    for kv_len in [512, 2048, 8192]:
        q = torch.randn(BH, D, device=device, dtype=dtype)
        k = torch.randn(BH, kv_len, D, device=device, dtype=dtype)
        v = torch.randn(BH, kv_len, D, device=device, dtype=dtype)

        ref = reference_decode(q, k, v)

        qt_k = quantize_per_token_int8(k)
        qt_v = quantize_per_token_int8(v)
        k_int8 = qt_k.data.contiguous()
        v_int8 = qt_v.data.contiguous()
        k_scales = qt_k.scales.contiguous()
        v_scales = qt_v.scales.contiguous()

        # Naive
        out_naive = naive_dequant_decode(q, k_int8, v_int8, k_scales, v_scales, dtype)
        cos_naive = F.cosine_similarity(ref.reshape(-1), out_naive.reshape(-1), dim=0).item()

        if has_triton:
            out_fused = triton_decode_quant_int8(q, k_int8, v_int8, k_scales, v_scales)
            cos_fused = F.cosine_similarity(ref.reshape(-1), out_fused.reshape(-1), dim=0).item()
            max_diff = (out_fused - out_naive).abs().max().item()
            print(f"  KV={kv_len:>5}: naive_cos={cos_naive:.6f}  fused_cos={cos_fused:.6f}  fused_vs_naive_maxdiff={max_diff:.6f}")
        else:
            print(f"  KV={kv_len:>5}: naive_cos={cos_naive:.6f}")


if __name__ == "__main__":
    main()
