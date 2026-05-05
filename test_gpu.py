"""GPU correctness + benchmark: Triton block-sparse kernel vs dense SDPA.

Run on a CUDA machine with Triton installed.
"""
import time
import math
import torch
from attn_engine import (
    AttentionSpec,
    Dense,
    SinkLocal,
    SlidingWindow,
    Compose,
    Engine,
    compile_spec,
    compile_pattern,
)
from attn_engine.kernels import triton_block_sparse_attention, HAS_TRITON


def reference_attention(q, k, v):
    """Dense causal attention via SDPA (FlashAttention backend on GPU)."""
    return torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
    ).squeeze(0)


def test_triton_correctness():
    print("=" * 70)
    print("Triton Block-Sparse Kernel — Correctness Test")
    print("=" * 70)
    assert HAS_TRITON, "Triton not available!"

    device = "cuda"
    configs = [
        # (N, D, sink, window, description)
        (256, 64, 16, 64, "short seq"),
        (512, 64, 32, 128, "medium seq"),
        (1024, 128, 32, 256, "1K"),
        (2048, 128, 32, 512, "2K"),
        (4096, 128, 64, 512, "4K"),
        (8192, 128, 64, 1024, "8K"),
    ]

    print(f"\n{'Config':<20} {'MaxDiff':>10} {'Sparsity':>10} {'Result':>8}")
    print("-" * 52)

    all_pass = True
    for N, D, S, W, desc in configs:
        BH = 8
        torch.manual_seed(42)
        q = torch.randn(BH, N, D, device=device, dtype=torch.float32)
        k = torch.randn(BH, N, D, device=device, dtype=torch.float32)
        v = torch.randn(BH, N, D, device=device, dtype=torch.float32)

        # Compile pattern
        pattern = SinkLocal(sink=S, window=W)
        compiled = compile_pattern(pattern, seq_len=N, block_size=64)
        compiled = compiled.to(device)

        # Triton kernel
        out_triton = triton_block_sparse_attention(
            q, k, v,
            block_idx=compiled.block_idx,
            num_blocks=compiled.num_blocks,
            max_kv_blocks=compiled.max_kv_blocks,
            block_size=64,
            sink=S,
            window=W,
        )

        # Reference: mask-based SDPA
        spec = AttentionSpec(pattern=pattern)
        mask = spec.to_mask(seq_len=N, device=device, dtype=torch.float32)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
        ).squeeze(0)

        max_diff = (out_triton - ref).abs().max().item()
        ok = max_diff < 0.01
        all_pass = all_pass and ok

        print(f"{desc + f' (N={N})':<20} {max_diff:>10.6f} {compiled.sparsity:>9.1%} "
              f"{'PASS' if ok else 'FAIL':>8}")

        del q, k, v, out_triton, ref, mask
        torch.cuda.empty_cache()

    print(f"\n{'All PASSED!' if all_pass else 'SOME FAILED'}")
    return all_pass


def benchmark_kernel():
    print("\n" + "=" * 70)
    print("Triton Block-Sparse Kernel — Performance Benchmark")
    print("=" * 70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    device = "cuda"
    dtype = torch.bfloat16
    BH = 32  # batch*heads (e.g., batch=1, heads=32 for Llama-7B)
    D = 128

    configs = [
        # (N, sink, window)
        (1024, 32, 128),
        (2048, 32, 256),
        (4096, 64, 512),
        (8192, 64, 1024),
        (16384, 64, 1024),
        (32768, 64, 2048),
    ]

    print(f"{'N':>7} {'Sparsity':>9} {'Dense(ms)':>10} {'Sparse(ms)':>11} "
          f"{'Speedup':>8} {'Budget':>8}")
    print("-" * 60)

    for N, S, W in configs:
        torch.manual_seed(42)
        q = torch.randn(BH, N, D, device=device, dtype=dtype)
        k = torch.randn(BH, N, D, device=device, dtype=dtype)
        v = torch.randn(BH, N, D, device=device, dtype=dtype)

        # Compile
        pattern = SinkLocal(sink=S, window=W)
        compiled = compile_pattern(pattern, seq_len=N, block_size=64)
        compiled = compiled.to(device)

        budget_pct = (S + W) / N

        # Warmup
        for _ in range(3):
            triton_block_sparse_attention(q, k, v, compiled.block_idx, compiled.num_blocks,
                                         compiled.max_kv_blocks, block_size=64, sink=S, window=W)
            torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True)
        torch.cuda.synchronize()

        # Benchmark dense (FlashAttention via SDPA)
        times = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_dense = min(times) * 1000

        # Benchmark sparse (our Triton kernel)
        times = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            triton_block_sparse_attention(q, k, v, compiled.block_idx, compiled.num_blocks,
                                         compiled.max_kv_blocks, block_size=64, sink=S, window=W)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_sparse = min(times) * 1000

        speedup = t_dense / t_sparse if t_sparse > 0 else 0

        print(f"{N:>7} {compiled.sparsity:>8.1%} {t_dense:>9.2f} {t_sparse:>10.2f} "
              f"{speedup:>7.2f}x {budget_pct:>7.1%}")

        del q, k, v
        torch.cuda.empty_cache()


def benchmark_engine_api():
    """Benchmark the full Engine.forward() path."""
    print("\n" + "=" * 70)
    print("Engine API — Full Path Benchmark (compile + dispatch)")
    print("=" * 70)

    device = "cuda"
    dtype = torch.bfloat16
    B, H, D = 1, 32, 128
    N = 8192

    q = torch.randn(B, H, N, D, device=device, dtype=dtype)
    k = torch.randn(B, H, N, D, device=device, dtype=dtype)
    v = torch.randn(B, H, N, D, device=device, dtype=dtype)

    specs = {
        "dense": AttentionSpec(pattern=Dense()),
        "sink64_win512": AttentionSpec(pattern=SinkLocal(sink=64, window=512)),
        "sink64_win1024": AttentionSpec(pattern=SinkLocal(sink=64, window=1024)),
        "window_1024": AttentionSpec(pattern=SlidingWindow(window=1024)),
    }

    print(f"\nN={N}, B={B}, H={H}, D={D}")
    print(f"{'Spec':<20} {'Backend':>8} {'Sparsity':>9} {'Time(ms)':>9} {'vs Dense':>9}")
    print("-" * 58)

    t_dense = None
    for name, spec in specs.items():
        engine = Engine.from_spec(spec, seq_len=N, block_size=64, device=device)

        # Warmup
        for _ in range(3):
            engine.forward(q, k, v)
        torch.cuda.synchronize()

        # Benchmark
        times = []
        for _ in range(10):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engine.forward(q, k, v)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t = min(times) * 1000

        if t_dense is None:
            t_dense = t

        speedup = t_dense / t if t > 0 else 0
        print(f"{name:<20} {engine.backend:>8} {engine.compiled.sparsity:>8.1%} "
              f"{t:>8.2f} {speedup:>8.2f}x")


if __name__ == "__main__":
    ok = test_triton_correctness()
    if ok:
        benchmark_kernel()
        benchmark_engine_api()
    else:
        print("\nFix correctness issues before benchmarking!")
