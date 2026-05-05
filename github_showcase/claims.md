# Result Claims

## Performance

The prefill path uses block-sparse Triton kernels for sparse patterns. On the reported H100 benchmark, sink64+window512 reaches 3.98x speedup over dense eager SDPA at 32K sequence length.

The backend comparison shows stronger speedups for more aggressive sparsity. The sink32+window128 pattern reaches 31.1x speedup at 8K sequence length, while sink64+window512 reaches 15.7x.

The decode path shows the clearest serving story: sparse gather plus SDPA stays roughly constant as KV length grows, while dense decode scales with context length. At 128K KV length, the reported decode speedup is 14.14x and memory traffic reduction is 98.3%.

## Quality

Static sink+local sparsity keeps exact prediction match on the Qwen2.5-0.5B retrieval task through the 66.5% sparsity row, with top-5 overlap remaining perfect through 56.2% sparsity.

Dynamic routing substantially improves quality over a static sink+local baseline on synthetic/activation-style evaluation. At 8K, static sink64+window128 reports cosine similarity 0.279, while dynamic top8 plus fallback reports 0.984.

## KV Cache

KV quantization stacks with eviction. Reported single-query quality is effectively unchanged for int8 per-token quantization, while int4 group quantization keeps cosine similarity around 0.988-0.992 with roughly 71-73% memory savings.

## Serving Integration

The repo now includes a vLLM custom attention backend prototype. It implements sink+local masking for prefill and sparse sink+local paged-KV gather for decode. The backend is configured via `configure(sink=..., window=...)` and registered as vLLM `CUSTOM`.

## Caveats

- These are repo-local reported results, not independently reproduced in this folder.
- vLLM scripts are integration tests/demos, not a polished benchmark harness.
- `bench_e2e.py` currently proves generation loop and projected memory math; it explicitly notes that it does not yet replace generation KV with quantized KV for token-match testing.
- Fused quantized decode kernels are experimental.

