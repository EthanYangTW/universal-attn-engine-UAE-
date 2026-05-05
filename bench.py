"""Benchmark harness: measure attention patterns across configs.

Tests correctness and performance of different patterns on a real model.
Runs on CPU or GPU.

Usage:
    python bench.py                          # CPU, quick
    python bench.py --device cuda --seq-len 4096  # GPU, full
"""
from __future__ import annotations
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from attn_engine import (
    AttentionSpec,
    Dense,
    SinkLocal,
    SlidingWindow,
    Compose,
    DynamicRouting,
    CachePolicy,
    Eviction,
    Engine,
    compile_spec,
)
from attn_engine.apply import forward_with_spec
from attn_engine.profile import profile_model


def measure_forward(model, input_ids, spec, n_trials=3):
    """Time a forward pass with given spec."""
    # Warmup
    forward_with_spec(model, input_ids, spec)

    times = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        logits = forward_with_spec(model, input_ids, spec)
        if input_ids.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return min(times), logits


def kl_divergence(logits_ref, logits_test):
    """KL(ref || test) on last position."""
    p = torch.softmax(logits_ref[0, -1].float(), dim=-1)
    q = torch.softmax(logits_test[0, -1].float(), dim=-1)
    return (p * (p.clamp(min=1e-10).log() - q.clamp(min=1e-10).log())).sum().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--profile", action="store_true", help="Run head profiler")
    args = parser.parse_args()

    print(f"{'='*70}")
    print(f"Universal Attention Engine — Benchmark")
    print(f"{'='*70}")
    print(f"Model: {args.model} | Device: {args.device} | Seq: {args.seq_len}")
    print()

    # Load model
    print("Loading model...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
        trust_remote_code=True,
    ).to(args.device).eval()

    # Build input
    text = "The quick brown fox " * (args.seq_len // 5)
    input_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=True)
    input_ids = input_ids[:, :args.seq_len].to(args.device)
    actual_len = input_ids.shape[1]
    print(f"Actual sequence length: {actual_len}\n")

    # Define patterns to benchmark
    specs = {
        "dense": AttentionSpec(pattern=Dense()),
        "sink32_win64": AttentionSpec(pattern=SinkLocal(sink=32, window=64)),
        "sink32_win128": AttentionSpec(pattern=SinkLocal(sink=32, window=128)),
        "sink32_win256": AttentionSpec(pattern=SinkLocal(sink=32, window=256)),
        "sink64_win128": AttentionSpec(pattern=SinkLocal(sink=64, window=128)),
        "window_only_128": AttentionSpec(pattern=SlidingWindow(window=128)),
        "compose_sink+win": AttentionSpec(
            pattern=Compose(patterns=(SinkLocal(sink=32, window=64), SlidingWindow(window=128)))
        ),
    }

    # Run dense baseline
    print("Running dense baseline...", flush=True)
    t_dense, logits_dense = measure_forward(model, input_ids, specs["dense"])
    pred_dense = logits_dense[0, -1].argmax().item()
    print(f"  Dense: {t_dense*1000:.1f}ms, pred='{tokenizer.decode([pred_dense])}'\n")

    # Benchmark all patterns
    print(f"{'Pattern':<20} {'Sparsity':>9} {'Time(ms)':>9} {'Speedup':>8} "
          f"{'KL div':>10} {'Match':>6} {'Pred':>10}")
    print("-" * 78)

    for name, spec in specs.items():
        compiled = compile_spec(spec, seq_len=actual_len, block_size=64)
        t, logits = measure_forward(model, input_ids, spec)
        kl = kl_divergence(logits_dense, logits)
        pred = logits[0, -1].argmax().item()
        match = pred == pred_dense
        speedup = t_dense / t if t > 0 else 0

        print(f"{name:<20} {compiled.sparsity:>8.1%} {t*1000:>8.1f} {speedup:>7.2f}x "
              f"{kl:>10.6f} {'Y' if match else 'N':>5} "
              f"{'\"' + tokenizer.decode([pred]) + '\"':>10}")

    # Optional: head profiling
    if args.profile:
        print(f"\n{'='*70}")
        print("Head Profiling")
        print(f"{'='*70}\n")
        profile = profile_model(model, input_ids)
        print(profile.summary())
        print()

        # Show per-layer breakdown
        print(f"{'Layer':<6} {'Retrieval':>10} {'Streaming':>10} {'Ratio':>8}")
        print("-" * 40)
        for layer in range(profile.num_layers):
            n_ret = sum(1 for l, h in profile.retrieval_heads if l == layer)
            n_str = sum(1 for l, h in profile.streaming_heads if l == layer)
            total = n_ret + n_str
            print(f"{layer:<6} {n_ret:>10} {n_str:>10} {n_str/total:>7.0%}")

        # Generate optimized spec from profile
        optimized = profile.to_spec(streaming_pattern=SinkLocal(sink=32, window=128))
        compiled_opt = compile_spec(optimized, seq_len=actual_len, block_size=64)
        t_opt, logits_opt = measure_forward(model, input_ids, optimized)
        kl_opt = kl_divergence(logits_dense, logits_opt)
        print(f"\nProfile-optimized spec:")
        print(f"  Time: {t_opt*1000:.1f}ms (vs dense {t_dense*1000:.1f}ms)")
        print(f"  KL divergence: {kl_opt:.6f}")
        print(f"  Dense layers: {sum(1 for v in optimized.layer_map.values() if isinstance(v, Dense))}")
        print(f"  Sparse layers: {sum(1 for v in optimized.layer_map.values() if isinstance(v, SinkLocal))}")


if __name__ == "__main__":
    main()
