"""Compare vLLM outputs: FlashAttention (dense) vs AttnEngine (sparse).

Tests whether our sparse backend produces equivalent quality output.
"""
import sys
sys.path.insert(0, '/workspace/attn-engine')

# Monkeypatch deep_gemm warmup
import vllm.model_executor.warmup.deep_gemm_warmup as _dgw
_dgw.deep_gemm_warmup = lambda *a, **kw: None

from vllm import LLM, SamplingParams
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

prompts = [
    "The capital of France is",
    "If a train travels at 60 mph for 2.5 hours, it covers",
    "Python is a programming language that",
    "The theory of relativity states that",
]

params = SamplingParams(temperature=0, max_tokens=50)

# --- Dense baseline (FlashAttention) ---
print("=" * 70)
print("Loading dense baseline (FLASH_ATTN)...")
llm_dense = LLM(
    model=MODEL,
    attention_backend="FLASH_ATTN",
    gpu_memory_utilization=0.4,
    max_model_len=2048,
    enforce_eager=True,
)

t0 = time.perf_counter()
dense_outputs = llm_dense.generate(prompts, params)
t_dense = time.perf_counter() - t0

print(f"Dense generation: {t_dense:.2f}s")
for out in dense_outputs:
    print(f"  [{out.prompt[:30]}...] → {out.outputs[0].text[:80]}")

del llm_dense
import torch
torch.cuda.empty_cache()

# --- Sparse (AttnEngine) ---
print("\n" + "=" * 70)
print("Loading sparse backend (AttnEngine sink=32, window=256)...")

from attn_engine.vllm_backend import register, configure
configure(sink=32, window=256)
register()

llm_sparse = LLM(
    model=MODEL,
    attention_backend="CUSTOM",
    gpu_memory_utilization=0.4,
    max_model_len=2048,
    enforce_eager=True,
)

t0 = time.perf_counter()
sparse_outputs = llm_sparse.generate(prompts, params)
t_sparse = time.perf_counter() - t0

print(f"Sparse generation: {t_sparse:.2f}s")
for out in sparse_outputs:
    print(f"  [{out.prompt[:30]}...] → {out.outputs[0].text[:80]}")

# --- Compare ---
print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)

total_match = 0
for i, (d, s) in enumerate(zip(dense_outputs, sparse_outputs)):
    d_text = d.outputs[0].text
    s_text = s.outputs[0].text
    match = d_text == s_text
    total_match += int(match)
    status = "MATCH" if match else "DIFF"
    print(f"  Prompt {i}: {status}")
    if not match:
        print(f"    Dense:  {d_text[:100]}")
        print(f"    Sparse: {s_text[:100]}")

print(f"\n  Token-exact match: {total_match}/{len(prompts)}")
print(f"  Dense time:  {t_dense:.2f}s")
print(f"  Sparse time: {t_sparse:.2f}s")

# For short prompts, sparse = dense (everything fits in sink+window)
# The real benefit shows at long contexts where sparse skips middle tokens
