"""Benchmark: dynamic routing vs static patterns.

Tests the hypothesis: content-dependent block selection catches retrieval
positions that static sink+local misses, enabling higher sparsity without
quality loss.

Compares:
  1. Dense (baseline)
  2. Static sink+local (various budgets)
  3. Dynamic routing: coarse Q@K_mean → top-k blocks + fallback

Usage:
    python bench_dynamic.py                    # CPU (small model)
    python bench_dynamic.py --cuda             # GPU
    python bench_dynamic.py --cuda --model Qwen/Qwen2.5-0.5B  # with real model
"""
import argparse
import time
import math
import torch
import torch.nn.functional as F

from attn_engine.spec import Dense, SinkLocal, DynamicRouting, AttentionSpec
from attn_engine.compile import compile_pattern
from attn_engine.kernels import HAS_TRITON, triton_block_sparse_attention, eager_masked_attention
from attn_engine.dynamic import (
    dynamic_route_prefill,
    dynamic_route_prefill_per_head,
    dynamic_route_prefill_grouped,
    score_blocks,
)


def reference_attention(q, k, v):
    """Dense causal attention (ground truth)."""
    BH, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal_mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


def static_sparse_attention(q, k, v, pattern, block_size=64):
    """Static pattern attention via compiled blocks + Triton/eager."""
    BH, N, D = q.shape
    compiled = compile_pattern(pattern, N, block_size).to(q.device)
    sink = pattern.sink if isinstance(pattern, SinkLocal) else 0
    window = pattern.window if isinstance(pattern, SinkLocal) else 0

    if HAS_TRITON and q.is_cuda:
        return triton_block_sparse_attention(
            q, k, v,
            block_idx=compiled.block_idx,
            num_blocks=compiled.num_blocks,
            max_kv_blocks=compiled.max_kv_blocks,
            block_size=block_size,
            sink=sink, window=window,
        ), compiled.sparsity
    else:
        mask = pattern_to_mask(pattern, N, q.device, q.dtype)
        return eager_masked_attention(q, k, v, mask=mask), compiled.sparsity


def pattern_to_mask(pattern, N, device, dtype):
    spec = AttentionSpec(pattern=pattern)
    return spec.to_mask(N, device=device, dtype=dtype)


def quality_metrics(out, ref):
    """Compute quality metrics between sparse output and dense reference."""
    cos_sim = F.cosine_similarity(out.reshape(-1, out.shape[-1]),
                                   ref.reshape(-1, ref.shape[-1]), dim=-1).mean().item()
    max_diff = (out - ref).abs().max().item()
    mse = ((out - ref) ** 2).mean().item()
    # Relative error
    rel_err = ((out - ref).norm() / ref.norm()).item()
    return {"cos_sim": cos_sim, "max_diff": max_diff, "mse": mse, "rel_err": rel_err}


def run_synthetic_benchmark(device, dtype, seq_len=2048, BH=32, D=128, block_size=64):
    """Benchmark on synthetic random data."""
    print(f"\n{'='*75}")
    print(f"Dynamic Routing vs Static — Synthetic Data")
    print(f"{'='*75}")
    print(f"  Device: {device}, dtype: {dtype}")
    print(f"  BH={BH}, N={seq_len}, D={D}, block_size={block_size}")
    print()

    torch.manual_seed(42)
    q = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    k = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    v = torch.randn(BH, seq_len, D, device=device, dtype=dtype)

    # Dense reference
    ref = reference_attention(q, k, v)

    configs = [
        ("static sink32+win64", SinkLocal(sink=32, window=64), None),
        ("static sink64+win128", SinkLocal(sink=64, window=128), None),
        ("static sink64+win256", SinkLocal(sink=64, window=256), None),
        ("static sink64+win512", SinkLocal(sink=64, window=512), None),
        ("dynamic top4 +sink32+win64", None, DynamicRouting(block_size=block_size, top_k=4,
            fallback=SinkLocal(sink=32, window=64))),
        ("dynamic top8 +sink32+win64", None, DynamicRouting(block_size=block_size, top_k=8,
            fallback=SinkLocal(sink=32, window=64))),
        ("dynamic top4 +sink64+win128", None, DynamicRouting(block_size=block_size, top_k=4,
            fallback=SinkLocal(sink=64, window=128))),
        ("dynamic top8 +sink64+win128", None, DynamicRouting(block_size=block_size, top_k=8,
            fallback=SinkLocal(sink=64, window=128))),
        ("dynamic top16+sink64+win128", None, DynamicRouting(block_size=block_size, top_k=16,
            fallback=SinkLocal(sink=64, window=128))),
    ]

    header = f"  {'Method':<35} {'Sparsity':>8} {'CosSim':>8} {'MaxDiff':>8} {'RelErr':>8} {'Time(ms)':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name, static_pat, dynamic_pat in configs:
        torch.cuda.synchronize() if device == "cuda" else None

        if static_pat is not None:
            t0 = time.perf_counter()
            out, sparsity = static_sparse_attention(q, k, v, static_pat, block_size)
            torch.cuda.synchronize() if device == "cuda" else None
            t = (time.perf_counter() - t0) * 1000
        else:
            t0 = time.perf_counter()
            out, compiled = dynamic_route_prefill(q, k, v, dynamic_pat, block_size)
            torch.cuda.synchronize() if device == "cuda" else None
            t = (time.perf_counter() - t0) * 1000
            sparsity = compiled.sparsity

        m = quality_metrics(out, ref)
        print(f"  {name:<35} {sparsity:>7.1%} {m['cos_sim']:>8.5f} {m['max_diff']:>8.4f} "
              f"{m['rel_err']:>8.5f} {t:>8.1f}")

    del q, k, v, ref
    if device == "cuda":
        torch.cuda.empty_cache()


def run_scaling_benchmark(device, dtype, BH=32, D=128, block_size=64):
    """Test how dynamic routing scales with sequence length."""
    print(f"\n{'='*75}")
    print(f"Dynamic Routing — Scaling with Sequence Length")
    print(f"{'='*75}")

    seq_lens = [512, 1024, 2048, 4096]
    if device == "cuda":
        seq_lens += [8192]

    # Compare: static sink64+win128 vs dynamic top8+sink64+win128
    static_pat = SinkLocal(sink=64, window=128)
    routing = DynamicRouting(block_size=block_size, top_k=8,
                             fallback=SinkLocal(sink=64, window=128))

    print(f"\n  {'SeqLen':>7} | {'Static sink64+win128':^30} | {'Dynamic top8+sink64+win128':^30}")
    print(f"  {'':>7} | {'Sparsity':>8} {'CosSim':>8} {'RelErr':>8} | {'Sparsity':>8} {'CosSim':>8} {'RelErr':>8}")
    print("  " + "-" * 75)

    for N in seq_lens:
        torch.manual_seed(42)
        q = torch.randn(BH, N, D, device=device, dtype=dtype)
        k = torch.randn(BH, N, D, device=device, dtype=dtype)
        v = torch.randn(BH, N, D, device=device, dtype=dtype)

        ref = reference_attention(q, k, v)

        out_s, sp_s = static_sparse_attention(q, k, v, static_pat, block_size)
        m_s = quality_metrics(out_s, ref)

        out_d, compiled_d = dynamic_route_prefill(q, k, v, routing, block_size)
        m_d = quality_metrics(out_d, ref)
        sp_d = compiled_d.sparsity

        print(f"  {N:>7} | {sp_s:>7.1%} {m_s['cos_sim']:>8.5f} {m_s['rel_err']:>8.5f} "
              f"| {sp_d:>7.1%} {m_d['cos_sim']:>8.5f} {m_d['rel_err']:>8.5f}")

        del q, k, v, ref, out_s, out_d
        if device == "cuda":
            torch.cuda.empty_cache()


def run_topk_sweep(device, dtype, seq_len=2048, BH=32, D=128, block_size=64):
    """Sweep top-k to find the quality/sparsity frontier."""
    print(f"\n{'='*75}")
    print(f"Dynamic Routing — Top-K Sweep (N={seq_len})")
    print(f"{'='*75}")

    torch.manual_seed(42)
    q = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    k = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    v = torch.randn(BH, seq_len, D, device=device, dtype=dtype)

    ref = reference_attention(q, k, v)

    fallback = SinkLocal(sink=64, window=128)

    # Static baseline
    out_s, sp_s = static_sparse_attention(q, k, v, fallback, block_size)
    m_s = quality_metrics(out_s, ref)
    print(f"\n  Static baseline (sink64+win128): sparsity={sp_s:.1%} cos={m_s['cos_sim']:.5f} rel_err={m_s['rel_err']:.5f}")
    print()

    print(f"  {'top_k':>5} {'Sparsity':>8} {'CosSim':>8} {'MaxDiff':>8} {'RelErr':>8} {'Extra blocks':>12}")
    print("  " + "-" * 60)

    n_blocks = (seq_len + block_size - 1) // block_size
    for top_k in [1, 2, 4, 8, 12, 16, 24, 32]:
        if top_k > n_blocks:
            break
        routing = DynamicRouting(block_size=block_size, top_k=top_k, fallback=fallback)
        out_d, compiled_d = dynamic_route_prefill(q, k, v, routing, block_size)
        m = quality_metrics(out_d, ref)

        # Count extra blocks added by routing
        fb_compiled = compile_pattern(fallback, seq_len, block_size)
        fb_total = fb_compiled.num_blocks.sum().item()
        dyn_total = compiled_d.num_blocks.sum().item()
        extra = dyn_total - fb_total

        print(f"  {top_k:>5} {compiled_d.sparsity:>7.1%} {m['cos_sim']:>8.5f} "
              f"{m['max_diff']:>8.4f} {m['rel_err']:>8.5f} {extra:>12}")

    del q, k, v, ref
    if device == "cuda":
        torch.cuda.empty_cache()


def run_routing_modes(device, dtype, seq_len=4096, BH=32, D=128, block_size=64):
    """Compare routing modes: union (all heads), grouped, per-head."""
    print(f"\n{'='*75}")
    print(f"Routing Modes: Union vs Grouped vs Per-Head (N={seq_len})")
    print(f"{'='*75}")

    torch.manual_seed(42)
    q = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    k = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    v = torch.randn(BH, seq_len, D, device=device, dtype=dtype)

    ref = reference_attention(q, k, v)

    routing = DynamicRouting(block_size=block_size, top_k=8,
                             fallback=SinkLocal(sink=64, window=128))

    print(f"\n  {'Mode':<25} {'Sparsity':>8} {'CosSim':>8} {'RelErr':>8} {'Time(ms)':>9}")
    print("  " + "-" * 65)

    # Union (shared schedule)
    t0 = time.perf_counter()
    out_u, compiled_u = dynamic_route_prefill(q, k, v, routing, block_size)
    if device == "cuda":
        torch.cuda.synchronize()
    t_u = (time.perf_counter() - t0) * 1000
    m_u = quality_metrics(out_u, ref)
    print(f"  {'union (all heads)':<25} {compiled_u.sparsity:>7.1%} {m_u['cos_sim']:>8.5f} "
          f"{m_u['rel_err']:>8.5f} {t_u:>8.1f}")

    # Grouped (4 groups)
    for n_groups in [2, 4, 8]:
        t0 = time.perf_counter()
        out_g, sp_g = dynamic_route_prefill_grouped(q, k, v, routing, n_groups=n_groups,
                                                      block_size=block_size)
        if device == "cuda":
            torch.cuda.synchronize()
        t_g = (time.perf_counter() - t0) * 1000
        m_g = quality_metrics(out_g, ref)
        print(f"  {f'grouped ({n_groups} groups)':<25} {sp_g:>7.1%} {m_g['cos_sim']:>8.5f} "
              f"{m_g['rel_err']:>8.5f} {t_g:>8.1f}")

    # Per-head
    t0 = time.perf_counter()
    out_p, sp_p = dynamic_route_prefill_per_head(q, k, v, routing, block_size)
    if device == "cuda":
        torch.cuda.synchronize()
    t_p = (time.perf_counter() - t0) * 1000
    m_p = quality_metrics(out_p, ref)
    print(f"  {'per-head':<25} {sp_p:>7.1%} {m_p['cos_sim']:>8.5f} "
          f"{m_p['rel_err']:>8.5f} {t_p:>8.1f}")

    # Static baseline for context
    from attn_engine.compile import compile_pattern
    static_pat = SinkLocal(sink=64, window=128)
    compiled_s = compile_pattern(static_pat, seq_len, block_size).to(q.device)
    out_s = static_sparse_attention(q, k, v, static_pat, block_size)[0]
    m_s = quality_metrics(out_s, ref)
    print(f"  {'static sink64+win128':<25} {compiled_s.sparsity:>7.1%} {m_s['cos_sim']:>8.5f} "
          f"{m_s['rel_err']:>8.5f} {'N/A':>9}")

    del q, k, v, ref
    if device == "cuda":
        torch.cuda.empty_cache()


def run_block_score_analysis(device, dtype, seq_len=2048, BH=4, D=128, block_size=64):
    """Analyze block-level scores to understand routing decisions."""
    print(f"\n{'='*75}")
    print(f"Block Score Analysis (N={seq_len}, BH={BH})")
    print(f"{'='*75}")

    torch.manual_seed(42)
    q = torch.randn(BH, seq_len, D, device=device, dtype=dtype)
    k = torch.randn(BH, seq_len, D, device=device, dtype=dtype)

    scores = score_blocks(q, k, block_size=block_size, score_fn="dot")
    n_blocks = scores.shape[1]

    # For the last query block, show score distribution
    last_q_scores = scores[:, -1, :]  # (BH, n_blocks)
    # Mask future blocks
    last_q_scores = last_q_scores[:, :n_blocks]

    print(f"\n  Block scores for last query block (head 0):")
    s = last_q_scores[0]
    valid = s[s > float("-inf")]
    print(f"    min={valid.min().item():.4f}  max={valid.max().item():.4f}  "
          f"mean={valid.mean().item():.4f}  std={valid.std().item():.4f}")

    # How concentrated are the top scores?
    for frac in [0.1, 0.25, 0.5]:
        k_val = max(1, int(n_blocks * frac))
        topk_vals, _ = valid.topk(k_val)
        mass = topk_vals.sum() / valid.sum()
        print(f"    top {frac:.0%} blocks ({k_val}/{n_blocks}) hold {mass.item():.1%} of total score mass")

    # Cross-head agreement: do different heads select the same blocks?
    top8_per_head = []
    for bh in range(BH):
        s = last_q_scores[bh]
        valid_s = s.clone()
        valid_s[valid_s == float("-inf")] = float("-inf")
        _, idx = valid_s.topk(min(8, n_blocks))
        top8_per_head.append(set(idx.tolist()))

    avg_overlap = 0
    count = 0
    for i in range(BH):
        for j in range(i + 1, BH):
            overlap = len(top8_per_head[i] & top8_per_head[j]) / 8
            avg_overlap += overlap
            count += 1
    avg_overlap /= count if count > 0 else 1

    print(f"\n  Cross-head agreement (top-8 block overlap): {avg_overlap:.1%}")
    if avg_overlap > 0.5:
        print(f"    → High agreement: shared block schedule is efficient")
    else:
        print(f"    → Low agreement: per-head routing may help")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--model", default=None, help="HF model for real-data test")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    print("Universal Attention Engine — Dynamic Routing Benchmark")
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Triton: {'available' if HAS_TRITON else 'not available'}")

    run_synthetic_benchmark(device, dtype, seq_len=args.seq_len)
    run_topk_sweep(device, dtype, seq_len=args.seq_len)
    run_routing_modes(device, dtype, seq_len=args.seq_len)
    run_scaling_benchmark(device, dtype)
    run_block_score_analysis(device, dtype, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
