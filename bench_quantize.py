"""Benchmark: Quantized KV Cache — quality, memory, latency.

Tests int8 and int4 KV quantization impact on attention quality,
and measures compound savings when combined with sparse eviction.
"""
import argparse
import time
import torch
import torch.nn.functional as F

from attn_engine.quantize import (
    quantize, dequantize, QuantizedKVCache,
    quantize_per_token_int8, quantize_per_group_int4,
)
from attn_engine.spec import CachePolicy, Eviction
from attn_engine.cache import KVCache, make_cache


def reference_attention(q, k, v):
    """Standard scaled dot-product attention."""
    D = q.shape[-1]
    scale = D ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    N_q, N_kv = scores.shape[-2], scores.shape[-1]
    if N_q > 1:
        causal = torch.triu(torch.ones(N_q, N_kv, device=q.device, dtype=torch.bool), diagonal=1)
        scores.masked_fill_(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def quality_metrics(out, ref):
    cos = F.cosine_similarity(out.reshape(-1, out.shape[-1]),
                               ref.reshape(-1, ref.shape[-1]), dim=-1).mean().item()
    rel_err = (out - ref).norm() / ref.norm()
    max_diff = (out - ref).abs().max().item()
    return cos, rel_err.item(), max_diff


def bench_quantization_quality(device, dtype, seq_lens, B=1, H=32, D=128):
    """Measure quality impact of int8/int4 KV quantization on attention output."""
    print(f"\n{'='*75}")
    print(f"Quantized KV Cache — Quality Impact")
    print(f"{'='*75}")
    print(f"  Device: {device}, dtype: {dtype}")
    print(f"  B={B}, H={H}, D={D}")
    print(f"\n  {'SeqLen':>6} | {'Method':<20} | {'CosSim':>8} | {'RelErr':>8} | {'MaxDiff':>8} | {'MemSaved':>8}")
    print(f"  {'-'*6}-+-{'-'*20}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")

    for N in seq_lens:
        q = torch.randn(B, H, 1, D, device=device, dtype=dtype)
        k = torch.randn(B, H, N, D, device=device, dtype=dtype)
        v = torch.randn(B, H, N, D, device=device, dtype=dtype)

        ref = reference_attention(q, k, v)

        # int8
        k8 = dequantize(quantize(k, bits=8)).to(dtype)
        v8 = dequantize(quantize(v, bits=8)).to(dtype)
        out8 = reference_attention(q, k8, v8)
        cos8, rel8, max8 = quality_metrics(out8, ref)
        mem8 = 1.0 - (quantize(k, bits=8).memory_bytes() + quantize(v, bits=8).memory_bytes()) / (k.numel() * k.element_size() + v.numel() * v.element_size())

        # int4 (group_size=32)
        k4 = dequantize(quantize(k, bits=4, group_size=32)).to(dtype)
        v4 = dequantize(quantize(v, bits=4, group_size=32)).to(dtype)
        out4 = reference_attention(q, k4, v4)
        cos4, rel4, max4 = quality_metrics(out4, ref)
        mem4 = 1.0 - (quantize(k, bits=4, group_size=32).memory_bytes() + quantize(v, bits=4, group_size=32).memory_bytes()) / (k.numel() * k.element_size() + v.numel() * v.element_size())

        # int4 (group_size=64)
        k4g = dequantize(quantize(k, bits=4, group_size=64)).to(dtype)
        v4g = dequantize(quantize(v, bits=4, group_size=64)).to(dtype)
        out4g = reference_attention(q, k4g, v4g)
        cos4g, rel4g, max4g = quality_metrics(out4g, ref)
        mem4g = 1.0 - (quantize(k, bits=4, group_size=64).memory_bytes() + quantize(v, bits=4, group_size=64).memory_bytes()) / (k.numel() * k.element_size() + v.numel() * v.element_size())

        print(f"  {N:>6} | {'fp16 (baseline)':<20} | {'1.00000':>8} | {'0.00000':>8} | {'0.00000':>8} | {'0.0%':>8}")
        print(f"  {N:>6} | {'int8 per-token':<20} | {cos8:>8.5f} | {rel8:>8.5f} | {max8:>8.5f} | {mem8:>7.1%}")
        print(f"  {N:>6} | {'int4 group=32':<20} | {cos4:>8.5f} | {rel4:>8.5f} | {max4:>8.5f} | {mem4:>7.1%}")
        print(f"  {N:>6} | {'int4 group=64':<20} | {cos4g:>8.5f} | {rel4g:>8.5f} | {max4g:>8.5f} | {mem4g:>7.1%}")
        if N != seq_lens[-1]:
            print(f"  {'-'*6}-+-{'-'*20}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")


def bench_compound_savings(device, dtype, N=8192, B=1, H=32, D=128):
    """Measure compound savings: sparse eviction + quantization."""
    print(f"\n{'='*75}")
    print(f"Compound Savings: Sparse Eviction + Quantization (N={N})")
    print(f"{'='*75}")
    print(f"  B={B}, H={H}, D={D}, dtype={dtype}")

    q = torch.randn(B, H, 1, D, device=device, dtype=dtype)
    k = torch.randn(B, H, N, D, device=device, dtype=dtype)
    v = torch.randn(B, H, N, D, device=device, dtype=dtype)

    ref = reference_attention(q, k, v)
    fp16_kv_bytes = 2 * k.numel() * k.element_size()

    configs = [
        ("fp16, no eviction", None, None),
        ("fp16, budget=2048", 2048, None),
        ("fp16, budget=1024", 1024, None),
        ("int8, no eviction", None, 8),
        ("int8, budget=2048", 2048, 8),
        ("int8, budget=1024", 1024, 8),
        ("int4, no eviction", None, 4),
        ("int4, budget=2048", 2048, 4),
        ("int4, budget=1024", 1024, 4),
    ]

    print(f"\n  {'Config':<25} | {'CosSim':>8} | {'RelErr':>8} | {'Mem (MB)':>9} | {'vs fp16':>8}")
    print(f"  {'-'*25}-+-{'-'*8}-+-{'-'*8}-+-{'-'*9}-+-{'-'*8}")

    for name, budget, bits in configs:
        if bits is None and budget is None:
            # Full fp16 baseline
            out = ref
            mem_bytes = fp16_kv_bytes
        elif bits is None:
            # fp16 with eviction only
            policy = CachePolicy(budget=budget, eviction=Eviction.RECENT, sink_protected=64)
            cache = KVCache(policy=policy, num_heads=H, head_dim=D, batch_size=B, device=device, dtype=dtype)
            cache.append(k, v)
            k_out = cache.keys
            v_out = cache.values
            out = reference_attention(q, k_out, v_out)
            mem_bytes = k_out.numel() * k_out.element_size() * 2
        else:
            # Quantized (with optional eviction via truncation)
            if budget is not None:
                # Simulate eviction by truncating to budget (keep recent + sink)
                sink = 64
                keep_recent = budget - sink
                indices = list(range(sink)) + list(range(N - keep_recent, N))
                k_kept = k[:, :, indices]
                v_kept = v[:, :, indices]
            else:
                k_kept = k
                v_kept = v

            cache = QuantizedKVCache(
                bits=bits, group_size=32, num_heads=H, head_dim=D,
                batch_size=B, device=str(device), dtype=dtype,
                residual_length=64,
            )
            cache.append(k_kept, v_kept)
            k_dq = cache.keys
            v_dq = cache.values
            out = reference_attention(q, k_dq, v_dq)
            mem_bytes = cache.memory_bytes()

        cos, rel, _ = quality_metrics(out, ref)
        mem_mb = mem_bytes / (1024 * 1024)
        savings = 1.0 - mem_bytes / fp16_kv_bytes

        print(f"  {name:<25} | {cos:>8.5f} | {rel:>8.5f} | {mem_mb:>8.2f}M | {savings:>7.1%}")


def bench_latency(device, dtype, seq_lens, B=1, H=32, D=128, n_warmup=5, n_iter=20):
    """Measure dequantization + attention latency overhead."""
    print(f"\n{'='*75}")
    print(f"Quantized KV — Dequantization Latency Overhead")
    print(f"{'='*75}")
    print(f"  Measuring: quantize + dequantize + attention vs direct attention")
    print(f"  B={B}, H={H}, D={D}, n_iter={n_iter}")

    print(f"\n  {'SeqLen':>6} | {'fp16 (ms)':>10} | {'int8 dq+attn':>13} | {'int4 dq+attn':>13} | {'int8 OH':>7} | {'int4 OH':>7}")
    print(f"  {'-'*6}-+-{'-'*10}-+-{'-'*13}-+-{'-'*13}-+-{'-'*7}-+-{'-'*7}")

    for N in seq_lens:
        q = torch.randn(B, H, 1, D, device=device, dtype=dtype)
        k = torch.randn(B, H, N, D, device=device, dtype=dtype)
        v = torch.randn(B, H, N, D, device=device, dtype=dtype)

        # Pre-quantize
        k8 = quantize(k, bits=8)
        k4 = quantize(k, bits=4, group_size=32)
        v8 = quantize(v, bits=8)
        v4 = quantize(v, bits=4, group_size=32)

        sync = torch.cuda.synchronize if device == "cuda" else lambda: None

        # Warmup
        for _ in range(n_warmup):
            reference_attention(q, k, v)
            _ = reference_attention(q, dequantize(k8).to(dtype), dequantize(v8).to(dtype))

        sync()

        # fp16 baseline
        t0 = time.perf_counter()
        for _ in range(n_iter):
            reference_attention(q, k, v)
        sync()
        t_fp16 = (time.perf_counter() - t0) / n_iter * 1000

        # int8: dequant + attention
        t0 = time.perf_counter()
        for _ in range(n_iter):
            _ = reference_attention(q, dequantize(k8).to(dtype), dequantize(v8).to(dtype))
        sync()
        t_int8 = (time.perf_counter() - t0) / n_iter * 1000

        # int4: dequant + attention
        t0 = time.perf_counter()
        for _ in range(n_iter):
            reference_attention(q, dequantize(k4).to(dtype), dequantize(v4).to(dtype))
        sync()
        t_int4 = (time.perf_counter() - t0) / n_iter * 1000

        oh8 = (t_int8 - t_fp16) / t_fp16 * 100
        oh4 = (t_int4 - t_fp16) / t_fp16 * 100

        print(f"  {N:>6} | {t_fp16:>9.3f} | {t_int8:>12.3f} | {t_int4:>12.3f} | {oh8:>+6.1f}% | {oh4:>+6.1f}%")


def bench_quantize_speed(device, dtype, seq_lens, B=1, H=32, D=128, n_warmup=5, n_iter=20):
    """Measure raw quantization throughput."""
    print(f"\n{'='*75}")
    print(f"Quantization Throughput")
    print(f"{'='*75}")
    print(f"  B={B}, H={H}, D={D}")

    print(f"\n  {'SeqLen':>6} | {'int8 quant':>11} | {'int8 dequant':>12} | {'int4 quant':>11} | {'int4 dequant':>12}")
    print(f"  {'-'*6}-+-{'-'*11}-+-{'-'*12}-+-{'-'*11}-+-{'-'*12}")

    sync = torch.cuda.synchronize if device == "cuda" else lambda: None

    for N in seq_lens:
        x = torch.randn(B, H, N, D, device=device, dtype=dtype)
        qt8 = quantize(x, bits=8)
        qt4 = quantize(x, bits=4, group_size=32)

        for _ in range(n_warmup):
            quantize(x, bits=8)
            dequantize(qt8)

        sync()

        t0 = time.perf_counter()
        for _ in range(n_iter):
            quantize(x, bits=8)
        sync()
        t_q8 = (time.perf_counter() - t0) / n_iter * 1000

        t0 = time.perf_counter()
        for _ in range(n_iter):
            dequantize(qt8)
        sync()
        t_dq8 = (time.perf_counter() - t0) / n_iter * 1000

        t0 = time.perf_counter()
        for _ in range(n_iter):
            quantize(x, bits=4, group_size=32)
        sync()
        t_q4 = (time.perf_counter() - t0) / n_iter * 1000

        t0 = time.perf_counter()
        for _ in range(n_iter):
            dequantize(qt4)
        sync()
        t_dq4 = (time.perf_counter() - t0) / n_iter * 1000

        print(f"  {N:>6} | {t_q8:>9.3f}ms | {t_dq8:>10.3f}ms | {t_q4:>9.3f}ms | {t_dq4:>10.3f}ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = parser.parse_args()

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    print(f"Universal Attention Engine — Quantized KV Cache Benchmark")
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  dtype: {dtype}")

    seq_lens = [512, 1024, 2048, 4096, 8192, 16384]

    bench_quantization_quality(device, dtype, seq_lens)
    bench_compound_savings(device, dtype, N=8192)
    bench_latency(device, dtype, seq_lens)
    bench_quantize_speed(device, dtype, seq_lens)


if __name__ == "__main__":
    main()
