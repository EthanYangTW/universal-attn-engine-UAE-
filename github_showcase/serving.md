# Serving And vLLM Notes

## New vLLM Backend

`attn_engine/vllm_backend.py` adds a vLLM `CUSTOM` attention backend prototype.

Core behavior:

- Prefill: applies sink+local causal attention per sequence.
- Decode: gathers paged KV cache entries, then attends only to sink tokens plus the recent local window.
- Config: `configure(sink=32, window=256)` before `register()`.
- Registration: `register()` maps the backend to vLLM `AttentionBackendEnum.CUSTOM`.

## Demo Scripts

| Script | Purpose |
|---|---|
| `test_vllm_backend.py` | Smoke test for loading Qwen2.5-0.5B with the CUSTOM backend |
| `test_vllm_compare.py` | Compares dense FlashAttention output with sparse CUSTOM output on short prompts |
| `test_vllm_long.py` | Long-context demo where sink+window selection is active during decode |
| `bench_e2e.py` | End-to-end generation loop, projected KV memory table, and quantization quality on real model KV activations |

## Important Implementation Note

The current vLLM decode implementation first gathers all paged KV for a sequence into contiguous tensors, then selects sink+local indices. This proves backend semantics, but a production path should gather only selected paged KV blocks/positions to realize the full bandwidth win inside vLLM.

## `bench_e2e.py` Scope

`bench_e2e.py` is useful for GitHub because it shows:

- Model loading and greedy generation loop.
- Projected KV cache memory for fp16, int8, int4, and eviction combinations.
- Actual int8/int4 dequantization quality on real model KV activations.

It does not yet prove sparse/quantized generation equivalence because the script comments state that quantized KV is not swapped into the generation cache for token-match testing.

