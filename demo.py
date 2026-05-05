"""End-to-end demo: Universal Attention Engine on a real model.

Shows:
1. Define a pattern spec in ~5 lines
2. Apply to a HuggingFace model
3. Compare sparse vs dense accuracy on a retrieval task
4. Print sparsity stats

Usage:
    python demo.py                      # CPU (small seq)
    python demo.py --device cuda        # GPU with Triton kernel
    python demo.py --model Qwen/Qwen2.5-0.5B --seq-len 2048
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
    apply_spec,
    forward_with_spec,
)


def build_retrieval_prompt(tokenizer, seq_len: int, n_facts: int = 5):
    """Build a needle-in-haystack prompt: facts buried in filler, question at end."""
    facts = [
        ("The capital of Zarqonia is Plexavar.", "What is the capital of Zarqonia?", "Plexavar"),
        ("Agent 7's codename is Nightshade.", "What is Agent 7's codename?", "Nightshade"),
        ("The reactor runs at 3.7 gigawatts.", "How many gigawatts does the reactor run at?", "3"),
        ("Project Falcon launches on March 9th.", "When does Project Falcon launch?", "March"),
        ("The vault combination is 4-7-2-9.", "What is the vault combination?", "4"),
    ]

    filler = "The quick brown fox jumps over the lazy dog. " * 20
    parts = []
    for i in range(min(n_facts, len(facts))):
        parts.append(filler)
        parts.append(facts[i][0] + " ")

    # Pad to target length
    current = tokenizer.encode("".join(parts), add_special_tokens=False)
    target_prefix_len = seq_len - 50  # leave room for question
    if len(current) < target_prefix_len:
        extra_filler = filler * ((target_prefix_len - len(current)) // len(tokenizer.encode(filler, add_special_tokens=False)) + 1)
        parts.append(extra_filler)

    # Question at the end (tests retrieval from earlier in context)
    question = facts[0][1]
    answer_keyword = facts[0][2]
    parts.append(f"\n\nQuestion: {question}\nAnswer:")

    text = "".join(parts)
    input_ids = tokenizer.encode(text, add_special_tokens=True, return_tensors="pt")
    # Truncate to seq_len
    if input_ids.shape[1] > seq_len:
        input_ids = input_ids[:, :seq_len]

    return input_ids, answer_keyword


def compare_outputs(logits_dense: torch.Tensor, logits_sparse: torch.Tensor, tokenizer):
    """Compare final token predictions between dense and sparse."""
    # Last position prediction
    pred_dense = logits_dense[0, -1].argmax().item()
    pred_sparse = logits_sparse[0, -1].argmax().item()

    token_dense = tokenizer.decode([pred_dense])
    token_sparse = tokenizer.decode([pred_sparse])

    # Top-5 overlap
    top5_dense = set(logits_dense[0, -1].topk(5).indices.tolist())
    top5_sparse = set(logits_sparse[0, -1].topk(5).indices.tolist())
    overlap = len(top5_dense & top5_sparse)

    # KL divergence on last position
    p = torch.softmax(logits_dense[0, -1].float(), dim=-1)
    q = torch.softmax(logits_sparse[0, -1].float(), dim=-1)
    kl = (p * (p.clamp(min=1e-10).log() - q.clamp(min=1e-10).log())).sum().item()

    return {
        "pred_dense": token_dense,
        "pred_sparse": token_sparse,
        "match": pred_dense == pred_sparse,
        "top5_overlap": overlap,
        "kl_div": kl,
    }


def main():
    parser = argparse.ArgumentParser(description="Universal Attention Engine Demo")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="HuggingFace model")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length")
    parser.add_argument("--sink", type=int, default=32, help="Sink tokens")
    parser.add_argument("--window", type=int, default=128, help="Local window")
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Universal Attention Engine — End-to-End Demo")
    print(f"{'='*60}")
    print(f"Model:    {args.model}")
    print(f"Device:   {args.device}")
    print(f"Seq len:  {args.seq_len}")
    print(f"Pattern:  SinkLocal(sink={args.sink}, window={args.window})")
    print()

    # Load model
    print("Loading model...", end=" ", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
        trust_remote_code=True,
    ).to(args.device).eval()
    print("done.")

    # Build prompt
    print("Building retrieval prompt...", end=" ", flush=True)
    input_ids, answer_keyword = build_retrieval_prompt(tokenizer, args.seq_len)
    input_ids = input_ids.to(args.device)
    actual_len = input_ids.shape[1]
    print(f"done. (actual length: {actual_len} tokens)")
    print()

    # === Define specs ===
    spec_dense = AttentionSpec(pattern=Dense())
    spec_sparse = AttentionSpec(
        pattern=SinkLocal(sink=args.sink, window=args.window),
        cache=CachePolicy(
            budget=args.sink + args.window,
            eviction=Eviction.HEAVY_HITTER,
            sink_protected=args.sink,
        ),
    )

    # === Compile and show stats ===
    compiled = compile_spec(spec_sparse, seq_len=actual_len, block_size=64, phase="prefill")
    print(f"Compiled: {compiled.summary()}")
    print()

    # === Run dense baseline ===
    print("Running dense baseline...", end=" ", flush=True)
    t0 = time.perf_counter()
    logits_dense = forward_with_spec(model, input_ids, spec_dense)
    t_dense = time.perf_counter() - t0
    print(f"done ({t_dense*1000:.0f}ms)")

    # === Run sparse ===
    print("Running sparse (SinkLocal)...", end=" ", flush=True)
    t0 = time.perf_counter()
    logits_sparse = forward_with_spec(model, input_ids, spec_sparse)
    t_sparse = time.perf_counter() - t0
    print(f"done ({t_sparse*1000:.0f}ms)")
    print()

    # === Compare ===
    results = compare_outputs(logits_dense, logits_sparse, tokenizer)
    print(f"{'─'*60}")
    print(f"Results:")
    print(f"  Dense prediction:   '{results['pred_dense']}'")
    print(f"  Sparse prediction:  '{results['pred_sparse']}'")
    print(f"  Predictions match:  {results['match']}")
    print(f"  Top-5 overlap:      {results['top5_overlap']}/5")
    print(f"  KL divergence:      {results['kl_div']:.6f}")
    print(f"  Sparsity:           {compiled.sparsity:.1%}")
    print(f"{'─'*60}")

    # === Engine API demo ===
    print()
    print("Engine API (direct q/k/v):")
    engine = Engine.from_spec(spec_sparse, seq_len=actual_len, device=args.device)
    print(f"  {engine}")

    # Simulate q/k/v
    D = model.config.hidden_size // model.config.num_attention_heads
    H = model.config.num_attention_heads
    q = torch.randn(1, H, actual_len, D, device=args.device)
    k = torch.randn(1, H, actual_len, D, device=args.device)
    v = torch.randn(1, H, actual_len, D, device=args.device)

    t0 = time.perf_counter()
    out = engine.forward(q, k, v)
    t_engine = time.perf_counter() - t0
    print(f"  engine.forward() shape: {out.shape}, time: {t_engine*1000:.0f}ms")

    # === Summary ===
    print()
    print(f"{'='*60}")
    lossless = results["match"] and results["kl_div"] < 0.01
    if lossless:
        print(f"LOSSLESS at {compiled.sparsity:.1%} sparsity")
    else:
        print(f"Quality gap detected (KL={results['kl_div']:.4f}) — tune sink/window")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
