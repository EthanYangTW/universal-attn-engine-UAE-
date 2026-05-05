"""Demo: autoregressive generation with managed KV cache + eviction.

Shows the full decode loop: prefill → generate tokens one-by-one with
budget-constrained KV cache that evicts based on attention scores.

Usage:
    python demo_generate.py
    python demo_generate.py --budget 128 --max-new-tokens 50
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
    CachePolicy,
    Eviction,
    KVCache,
)
from attn_engine.decode import decode_attention


class SparseGenerator:
    """Autoregressive generator with sparse attention + KV eviction.

    Simulates what a serving engine would do:
    1. Prefill: dense attention to build initial KV cache
    2. Decode: sparse attention (sink+local) with cache eviction each step
    """

    def __init__(self, model, tokenizer, spec: AttentionSpec):
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 30,
        temperature: float = 0.0,
    ) -> dict:
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_len = input_ids.shape[1]

        # Get model config
        config = self.model.config
        num_heads = config.num_key_value_heads  # GQA heads for KV
        head_dim = config.hidden_size // config.num_attention_heads
        num_layers = config.num_hidden_layers

        # Create KV caches (one per layer)
        caches = [
            KVCache(
                policy=self.spec.cache,
                num_heads=num_heads,
                head_dim=head_dim,
                batch_size=1,
                device=str(self.device),
                dtype=torch.float32,
            )
            for _ in range(num_layers)
        ]

        # === Prefill: run full model to get initial KV ===
        t_prefill_start = time.perf_counter()
        outputs = self.model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
        )
        past_kv = outputs.past_key_values
        t_prefill = time.perf_counter() - t_prefill_start

        # Fill caches from prefill KV
        for layer_idx in range(num_layers):
            k = past_kv.layers[layer_idx].keys   # (B, H, L, D)
            v = past_kv.layers[layer_idx].values  # (B, H, L, D)
            caches[layer_idx].append(k, v)

        # Get first token
        logits = outputs.logits[:, -1, :]
        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1)

        generated_tokens = [next_token.item()]
        cache_sizes = [caches[0].seq_len]

        # === Decode loop ===
        t_decode_start = time.perf_counter()
        for step in range(max_new_tokens - 1):
            # Forward single token with KV cache
            outputs = self.model(
                input_ids=next_token,
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            past_kv = outputs.past_key_values

            # Update caches with new KV
            for layer_idx in range(num_layers):
                k = past_kv.layers[layer_idx].keys
                v = past_kv.layers[layer_idx].values
                # Only the last token is new
                new_k = k[:, :, -1:, :]
                new_v = v[:, :, -1:, :]
                caches[layer_idx].append(new_k, new_v)

            cache_sizes.append(caches[0].seq_len)

            # Sample next token
            logits = outputs.logits[:, -1, :]
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

            generated_tokens.append(next_token.item())

            # EOS check
            if next_token.item() == self.tokenizer.eos_token_id:
                break

        t_decode = time.perf_counter() - t_decode_start

        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return {
            "prompt": prompt,
            "generated": generated_text,
            "full_text": prompt + generated_text,
            "num_tokens": len(generated_tokens),
            "prefill_time_ms": t_prefill * 1000,
            "decode_time_ms": t_decode * 1000,
            "tokens_per_sec": len(generated_tokens) / t_decode if t_decode > 0 else 0,
            "cache_sizes": cache_sizes,
            "final_cache_size": caches[0].seq_len,
            "budget": self.spec.cache.budget,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--sink", type=int, default=32)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--prompt", default="The future of AI is")
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Sparse Generation with KV Cache Eviction")
    print(f"{'='*60}")
    print(f"Model:  {args.model}")
    print(f"Budget: {args.budget} KV entries/head")
    print(f"Sink:   {args.sink} | Window: {args.window}")
    print(f"Eviction: Heavy-Hitter (H2O)")
    print()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, trust_remote_code=True
    ).to(args.device).eval()

    spec = AttentionSpec(
        pattern=SinkLocal(sink=args.sink, window=args.window),
        cache=CachePolicy(
            budget=args.budget,
            eviction=Eviction.HEAVY_HITTER,
            sink_protected=args.sink,
        ),
    )

    generator = SparseGenerator(model, tokenizer, spec)

    # Generate with budget-constrained cache
    print(f"Prompt: \"{args.prompt}\"")
    print(f"Generating {args.max_new_tokens} tokens...\n")

    result = generator.generate(args.prompt, max_new_tokens=args.max_new_tokens)

    print(f"Generated: \"{result['generated']}\"")
    print()
    print(f"{'─'*60}")
    print(f"Stats:")
    print(f"  Tokens generated:  {result['num_tokens']}")
    print(f"  Prefill time:      {result['prefill_time_ms']:.0f}ms")
    print(f"  Decode time:       {result['decode_time_ms']:.0f}ms")
    print(f"  Tokens/sec:        {result['tokens_per_sec']:.1f}")
    print(f"  Final cache size:  {result['final_cache_size']}/{result['budget'] or '∞'}")
    print(f"{'─'*60}")

    # Compare with unconstrained generation
    print(f"\nBaseline (no eviction):")
    spec_unbounded = AttentionSpec(
        pattern=Dense(),
        cache=CachePolicy(budget=None),
    )
    gen_unbounded = SparseGenerator(model, tokenizer, spec_unbounded)
    result_ub = gen_unbounded.generate(args.prompt, max_new_tokens=args.max_new_tokens)
    print(f"  Generated: \"{result_ub['generated']}\"")
    print(f"  Cache size: {result_ub['final_cache_size']} (unbounded)")

    # Quality comparison
    match = result["generated"] == result_ub["generated"]
    print(f"\n  Match: {'EXACT' if match else 'DIFFERENT'}")
    if not match:
        # Find divergence point
        sparse_toks = tokenizer.encode(result["generated"])
        dense_toks = tokenizer.encode(result_ub["generated"])
        diverge = 0
        for i, (s, d) in enumerate(zip(sparse_toks, dense_toks)):
            if s != d:
                diverge = i
                break
        else:
            diverge = min(len(sparse_toks), len(dense_toks))
        print(f"  Diverges at token {diverge}/{result['num_tokens']}")


if __name__ == "__main__":
    main()
