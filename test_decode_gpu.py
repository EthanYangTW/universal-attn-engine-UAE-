"""GPU benchmark: decode-phase sparse attention kernel.

This measures the memory-bandwidth savings of loading only a subset of KV cache.
The decode phase is what dominates serving cost — this is the key metric.
"""
import time
import math
import torch

from attn_engine.kernels_decode import (
    triton_decode_sparse_attention,
    triton_decode_sink_local_attention,
    HAS_TRITON,
)


def reference_decode_attention(query, keys, values):
    """Full dense decode attention (reference)."""
    D = query.shape[-1]
    scale = 1.0 / math.sqrt(D)
    # query: (BH, D), keys: (BH, kv_len, D)
    scores = torch.matmul(query.unsqueeze(1), keys.transpose(-2, -1)).squeeze(1) * scale  # (BH, kv_len)
    weights = torch.softmax(scores, dim=-1)  # (BH, kv_len)
    out = torch.matmul(weights.unsqueeze(1), values).squeeze(1)  # (BH, D)
    return out


def reference_sparse_decode(query, keys, values, indices):
    """Sparse decode: gather + attend (reference)."""
    D = query.shape[-1]
    BH = query.shape[0]
    scale = 1.0 / math.sqrt(D)

    # Gather
    idx = indices.long().view(1, -1, 1).expand(BH, -1, D)
    k_sel = keys.gather(1, idx)    # (BH, n_sel, D)
    v_sel = values.gather(1, idx)  # (BH, n_sel, D)

    scores = torch.matmul(query.unsqueeze(1), k_sel.transpose(-2, -1)).squeeze(1) * scale
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights.unsqueeze(1), v_sel).squeeze(1)
    return out


def test_correctness():
    print("=" * 70)
    print("Decode Sparse Kernel — Correctness Test")
    print("=" * 70)

    device = "cuda"
    configs = [
        # (BH, kv_len, D, n_selected)
        (32, 512, 128, 64),
        (32, 2048, 128, 160),   # sink=32 + window=128
        (32, 4096, 128, 576),   # sink=64 + window=512
        (32, 8192, 128, 576),
        (32, 16384, 128, 1088), # sink=64 + window=1024
        (32, 32768, 128, 1088),
    ]

    print(f"\n{'Config':<30} {'MaxDiff':>10} {'Result':>8}")
    print("-" * 52)

    all_pass = True
    for BH, kv_len, D, n_selected in configs:
        torch.manual_seed(42)
        q = torch.randn(BH, D, device=device, dtype=torch.float32)
        k = torch.randn(BH, kv_len, D, device=device, dtype=torch.float32)
        v = torch.randn(BH, kv_len, D, device=device, dtype=torch.float32)

        # Random indices (sorted for realism)
        indices = torch.randperm(kv_len, device=device)[:n_selected].sort().values.to(torch.int32)

        # Triton
        out_triton = triton_decode_sparse_attention(q, k, v, indices)

        # Reference
        ref = reference_sparse_decode(q, k, v, indices)

        max_diff = (out_triton - ref).abs().max().item()
        ok = max_diff < 0.01
        all_pass = all_pass and ok

        desc = f"BH={BH} kv={kv_len} sel={n_selected}"
        print(f"{desc:<30} {max_diff:>10.6f} {'PASS' if ok else 'FAIL':>8}")

        del q, k, v, out_triton, ref
        torch.cuda.empty_cache()

    # Test convenience function
    print("\nSink+Local convenience:")
    torch.manual_seed(42)
    q = torch.randn(32, 128, device=device, dtype=torch.float32)
    k = torch.randn(32, 4096, 128, device=device, dtype=torch.float32)
    v = torch.randn(32, 4096, 128, device=device, dtype=torch.float32)

    out = triton_decode_sink_local_attention(q, k, v, sink=64, window=512)
    assert out.shape == (32, 128), f"Wrong shape: {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output"
    print(f"  sink=64 window=512: shape={out.shape}, no NaN ✓")

    print(f"\n{'All PASSED!' if all_pass else 'SOME FAILED'}")
    return all_pass


def benchmark():
    print("\n" + "=" * 70)
    print("Decode Sparse Kernel — Bandwidth Benchmark")
    print("=" * 70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Simulates: batch=1, heads=32, head_dim=128 (Llama-7B config)")
    print()

    device = "cuda"
    dtype = torch.bfloat16
    BH = 32
    D = 128

    configs = [
        # (kv_len, sink, window, description)
        (2048, 32, 128, "2K ctx, small budget"),
        (4096, 64, 512, "4K ctx, medium budget"),
        (8192, 64, 512, "8K ctx, medium budget"),
        (8192, 64, 1024, "8K ctx, large budget"),
        (16384, 64, 1024, "16K ctx, large budget"),
        (32768, 64, 1024, "32K ctx, large budget"),
        (32768, 64, 2048, "32K ctx, xl budget"),
        (65536, 128, 2048, "64K ctx, xl budget"),
        (131072, 128, 2048, "128K ctx, xl budget"),
    ]

    print(f"{'Description':<25} {'KV len':>7} {'Budget':>7} {'Dense(us)':>10} "
          f"{'Sparse(us)':>11} {'Speedup':>8} {'BW save':>8}")
    print("-" * 85)

    for kv_len, sink, window, desc in configs:
        torch.manual_seed(42)
        q = torch.randn(BH, D, device=device, dtype=dtype)
        k = torch.randn(BH, kv_len, D, device=device, dtype=dtype)
        v = torch.randn(BH, kv_len, D, device=device, dtype=dtype)

        n_selected = sink + window
        # Build indices
        sink_idx = torch.arange(sink, device=device, dtype=torch.int32)
        local_idx = torch.arange(kv_len - window, kv_len, device=device, dtype=torch.int32)
        indices = torch.cat([sink_idx, local_idx])

        # Warmup
        for _ in range(5):
            triton_decode_sparse_attention(q, k, v, indices)
            reference_decode_attention(q, k, v)
        torch.cuda.synchronize()

        # Benchmark dense
        times = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            reference_decode_attention(q, k, v)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_dense = min(times) * 1e6  # microseconds

        # Benchmark sparse
        times = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            triton_decode_sparse_attention(q, k, v, indices)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_sparse = min(times) * 1e6

        speedup = t_dense / t_sparse if t_sparse > 0 else 0
        bw_save = 1.0 - n_selected / kv_len

        print(f"{desc:<25} {kv_len:>7} {n_selected:>7} {t_dense:>9.1f} "
              f"{t_sparse:>10.1f} {speedup:>7.2f}x {bw_save:>7.1%}")

        del q, k, v
        torch.cuda.empty_cache()


if __name__ == "__main__":
    assert HAS_TRITON, "Triton required for GPU decode kernel"
    ok = test_correctness()
    if ok:
        benchmark()
