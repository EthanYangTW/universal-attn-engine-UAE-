"""Benchmark: compare all attention backends.

Tests: Triton block-sparse, FlexAttention, eager SDPA, PyTorch SDPA.
Measures latency and correctness across sequence lengths and patterns.

Usage:
    python bench_backends.py          # CPU only
    python bench_backends.py --cuda   # GPU benchmarks
"""
import argparse
import time
import torch
import torch.nn.functional as F

from attn_engine import (
    AttentionSpec,
    Dense,
    SinkLocal,
    SlidingWindow,
    Engine,
    compile_spec,
)
from attn_engine.kernels import eager_masked_attention, HAS_TRITON
from attn_engine.flex_backend import HAS_FLEX


def benchmark_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return min(times) * 1e6  # microseconds


def reference_attention(q, k, v, mask=None):
    """PyTorch native SDPA."""
    if q.dim() == 3:
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
    if mask is not None:
        mask = mask.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.squeeze(1) if out.dim() == 4 else out


def max_diff(a, b):
    if a.shape != b.shape:
        if a.dim() == 4 and b.dim() == 3:
            a = a.squeeze(1)
        elif a.dim() == 3 and b.dim() == 4:
            b = b.squeeze(1)
    return (a.float() - b.float()).abs().max().item()


def run_benchmarks(device: str, dtype: torch.dtype):
    BH = 32
    D = 128

    patterns = {
        "dense": Dense(),
        "sink32_win128": SinkLocal(sink=32, window=128),
        "sink64_win512": SinkLocal(sink=64, window=512),
        "window256": SlidingWindow(window=256),
    }

    seq_lens = [256, 512, 1024, 2048]
    if device == "cuda":
        seq_lens += [4096, 8192]

    backends = ["eager"]
    if HAS_FLEX and device == "cuda":
        backends.append("flex")
    if HAS_TRITON and device == "cuda":
        backends.append("triton")

    print(f"\nBackend Comparison — {device.upper()}, dtype={dtype}, BH={BH}, D={D}")
    print("=" * 90)

    for pat_name, pattern in patterns.items():
        print(f"\n  Pattern: {pat_name}")
        spec = AttentionSpec(pattern=pattern)

        header = f"    {'SeqLen':>7}"
        for backend in backends:
            header += f"  {backend:>12}"
        if len(backends) > 1:
            header += f"  {'max_diff':>10}"
        print(header)
        print("    " + "-" * (len(header) - 4))

        for N in seq_lens:
            torch.manual_seed(42)
            q = torch.randn(BH, N, D, device=device, dtype=dtype)
            k = torch.randn(BH, N, D, device=device, dtype=dtype)
            v = torch.randn(BH, N, D, device=device, dtype=dtype)

            results = {}
            outputs = {}

            for backend in backends:
                engine = Engine.from_spec(
                    spec, seq_len=N, block_size=64,
                    device=device, backend=backend,
                )

                if backend == "flex":
                    from attn_engine.flex_backend import FlexEngine
                    flex_engine = FlexEngine.from_pattern(
                        pattern, seq_len=N, batch_size=BH, num_heads=1, device=device,
                    )
                    q4d = q.unsqueeze(1)
                    k4d = k.unsqueeze(1)
                    v4d = v.unsqueeze(1)
                    t = benchmark_fn(lambda: flex_engine.forward(q4d, k4d, v4d))
                    out = flex_engine.forward(q4d, k4d, v4d).squeeze(1)
                else:
                    t = benchmark_fn(lambda: engine.forward(q, k, v))
                    out = engine.forward(q, k, v)

                results[backend] = t
                outputs[backend] = out

            line = f"    {N:>7}"
            for backend in backends:
                line += f"  {results[backend]:>10.1f}us"

            if len(backends) > 1:
                ref = outputs[backends[0]]
                diffs = [max_diff(ref, outputs[b]) for b in backends[1:]]
                line += f"  {max(diffs):>10.6f}"

            print(line)

            del q, k, v
            for o in outputs.values():
                del o
            if device == "cuda":
                torch.cuda.empty_cache()

    # FlexAttention with torch.compile if available
    if HAS_FLEX and device == "cuda":
        print(f"\n\n  FlexAttention + torch.compile (compiled score_mod)")
        print(f"  {'SeqLen':>7}  {'unfused(us)':>12}  {'compiled(us)':>13}  {'speedup':>8}")
        print("  " + "-" * 55)

        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        from attn_engine.flex_backend import pattern_to_mask_mod

        pattern = SinkLocal(sink=64, window=512)
        mask_mod = pattern_to_mask_mod(pattern)
        compiled_flex = torch.compile(flex_attention)

        for N in [1024, 2048, 4096, 8192]:
            torch.manual_seed(42)
            q = torch.randn(1, BH, N, D, device=device, dtype=dtype)
            k = torch.randn(1, BH, N, D, device=device, dtype=dtype)
            v = torch.randn(1, BH, N, D, device=device, dtype=dtype)

            block_mask = create_block_mask(mask_mod, B=1, H=BH, Q_LEN=N, KV_LEN=N, device=device)

            t_unfused = benchmark_fn(lambda: flex_attention(q, k, v, block_mask=block_mask))

            try:
                # Warmup compile
                for _ in range(3):
                    compiled_flex(q, k, v, block_mask=block_mask)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_compiled = benchmark_fn(lambda: compiled_flex(q, k, v, block_mask=block_mask))
                speedup = t_unfused / t_compiled
                print(f"  {N:>7}  {t_unfused:>10.1f}us  {t_compiled:>11.1f}us  {speedup:>7.2f}x")
            except Exception as e:
                print(f"  {N:>7}  {t_unfused:>10.1f}us  {'compile err':>13}  {'N/A':>8}")

            del q, k, v
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    args = parser.parse_args()

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map[args.dtype]

    print("Universal Attention Engine — Backend Benchmark")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Triton: {'available' if HAS_TRITON else 'not available'}")
    print(f"  FlexAttention: {'available' if HAS_FLEX else 'not available'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    run_benchmarks(device, dtype)


if __name__ == "__main__":
    main()
