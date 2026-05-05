"""Test AttnEngine backend across multiple model architectures and sizes.
Compares sparse (FlashInfer-backed) vs dense (FlashAttention) on same prompts.
"""
import sys
sys.path.insert(0, '/workspace/attn-engine')

from attn_engine.vllm_backend import register, configure
configure(sink=64, window=512)
register()

from vllm import LLM, SamplingParams
import time
import torch


def run_benchmark(model_id, model_desc, backend, prompts, params, gpu_util=0.35):
    """Run generation and return results."""
    llm = LLM(
        model=model_id,
        attention_backend=backend,
        gpu_memory_utilization=gpu_util,
        max_model_len=4096,
        enforce_eager=True,
    )

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    t_gen = time.perf_counter() - t0

    results = []
    for out in outputs:
        prompt_toks = len(out.prompt_token_ids)
        gen_toks = len(out.outputs[0].token_ids)
        results.append({
            "prompt_toks": prompt_toks,
            "gen_toks": gen_toks,
            "text": out.outputs[0].text,
            "tok_per_sec": gen_toks / t_gen,
        })

    del llm
    torch.cuda.empty_cache()
    return results


def main():
    long_context = (
        "The Universal Attention Engine is a framework for efficient LLM inference. "
        "It provides sparse attention patterns that reduce memory bandwidth during decoding. "
        "The key insight is that most attention heads concentrate on sink tokens and recent context. "
        "By only loading these positions from the KV cache, we reduce decode latency significantly. "
        "This is especially important for long-context applications like document summarization, "
        "code generation, and multi-turn conversation where context grows unboundedly. "
    ) * 40

    prompts_short = ["The capital of France is"]
    prompts_long = [long_context + "\n\nIn conclusion, the main benefit is"]

    params = SamplingParams(temperature=0, max_tokens=60)

    models = [
        ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
        ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ]

    print("=" * 80)
    print("Universal Attention Engine — FlashInfer Sparse Decode Benchmark")
    print(f"Config: sink=64, window=512 → max 576 KV entries per decode step")
    print("=" * 80)

    for model_id, model_desc in models:
        print(f"\n{'━' * 80}")
        print(f"  {model_desc}")
        print(f"{'━' * 80}")

        # Dense baseline
        print(f"  Running dense (FLASH_ATTN)...")
        try:
            dense_short = run_benchmark(model_id, model_desc, "FLASH_ATTN", prompts_short, params)
            dense_long = run_benchmark(model_id, model_desc, "FLASH_ATTN", prompts_long, params)
        except Exception as e:
            print(f"  Dense failed: {e}")
            dense_short = dense_long = None

        # Sparse (our backend)
        print(f"  Running sparse (AttnEngine)...")
        try:
            sparse_short = run_benchmark(model_id, model_desc, "CUSTOM", prompts_short, params)
            sparse_long = run_benchmark(model_id, model_desc, "CUSTOM", prompts_long, params)
        except Exception as e:
            print(f"  Sparse failed: {e}")
            sparse_short = sparse_long = None

        # Report
        if dense_short and sparse_short:
            d = dense_short[0]
            s = sparse_short[0]
            match = d["text"] == s["text"]
            print(f"\n  Short prompt ({d['prompt_toks']} tok):")
            print(f"    Dense:  {d['tok_per_sec']:.0f} tok/s → {d['text'][:80]}")
            print(f"    Sparse: {s['tok_per_sec']:.0f} tok/s → {s['text'][:80]}")
            print(f"    Match: {'YES ✓' if match else 'NO (expected — numerical diff)'}")

        if dense_long and sparse_long:
            d = dense_long[0]
            s = sparse_long[0]
            budget = min(64 + 512, d["prompt_toks"])
            savings = 1.0 - budget / d["prompt_toks"]
            print(f"\n  Long prompt ({d['prompt_toks']} tok → {savings:.0%} bandwidth savings):")
            print(f"    Dense:  {d['tok_per_sec']:.0f} tok/s → {d['text'][:80]}")
            print(f"    Sparse: {s['tok_per_sec']:.0f} tok/s → {s['text'][:80]}")
            speedup = s['tok_per_sec'] / d['tok_per_sec'] if d['tok_per_sec'] > 0 else 0
            print(f"    Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
