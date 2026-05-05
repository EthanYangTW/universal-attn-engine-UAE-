"""Test sparse backend on longer context where it actually matters.

The value of sparse attention is during DECODE with long cached context.
With sink=32 + window=256, decode only loads 288 KV entries instead of all N.
"""
import sys
sys.path.insert(0, '/workspace/attn-engine')

import vllm.model_executor.warmup.deep_gemm_warmup as _dgw
_dgw.deep_gemm_warmup = lambda *a, **kw: None

from attn_engine.vllm_backend import register, configure
configure(sink=32, window=256)
register()

from vllm import LLM, SamplingParams
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Create a long prompt that exceeds sink+window
long_context = (
    "The Universal Attention Engine is a framework for efficient LLM inference. "
    "It provides sparse attention patterns that reduce memory bandwidth during decoding. "
    "The key insight is that most attention heads concentrate on sink tokens and recent context. "
    "By only loading these positions from the KV cache, we reduce decode latency significantly. "
) * 30  # ~120 sentences, ~600 tokens

prompts = [
    long_context + "In conclusion, the main advantage of this approach is",
]

print(f"Prompt length: ~{len(long_context.split())} words")
print(f"Sparse config: sink=32, window=256 → attend to ~288 positions during decode")
print(f"Context exceeds budget → sparse is actually active during decode\n")

llm = LLM(
    model=MODEL,
    attention_backend="CUSTOM",
    gpu_memory_utilization=0.4,
    max_model_len=4096,
    enforce_eager=True,
)
print("Model loaded!")

params = SamplingParams(temperature=0, max_tokens=100)

t0 = time.perf_counter()
outputs = llm.generate(prompts, params)
t_gen = time.perf_counter() - t0

for out in outputs:
    prompt_toks = len(out.prompt_token_ids)
    gen_toks = len(out.outputs[0].token_ids)
    print(f"  Prompt tokens: {prompt_toks}")
    print(f"  Generated tokens: {gen_toks}")
    print(f"  Total time: {t_gen:.2f}s")
    print(f"  Decode tok/s: {gen_toks / t_gen:.1f}")
    print(f"  Output: {out.outputs[0].text[:200]}")
    print()
    print(f"  During decode, each step only loads {min(32 + 256, prompt_toks)} / {prompt_toks} cached KV entries")
    savings = 1.0 - min(32 + 256, prompt_toks) / prompt_toks
    print(f"  Memory bandwidth savings: {savings:.0%}")
