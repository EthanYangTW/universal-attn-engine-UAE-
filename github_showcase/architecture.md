# Architecture

```text
AttentionSpec
  -> compile_pattern / compile_spec
  -> CompiledAttention block schedule
  -> Engine dispatch
       - Triton block-sparse prefill
       - FlexAttention where available
       - eager SDPA fallback
       - gather+SDPA decode path

KV Cache
  -> eviction policies
       - recent
       - heavy hitter
       - SnapKV-style cumulative scoring
       - adaptive per-head score normalization
       - custom score function
  -> optional int8/int4 quantized storage

Model Integration
  -> HuggingFace mask patching
  -> SparseModel wrapper
  -> vLLM CUSTOM backend prototype
```

## Module Map

| Module | Role |
|---|---|
| `attn_engine/spec.py` | Declarative DSL for patterns, cache policy, per-head config |
| `attn_engine/compile.py` | Converts patterns into block index schedules |
| `attn_engine/kernels.py` | Triton prefill block-sparse kernels |
| `attn_engine/engine.py` | Runtime dispatch wrapper |
| `attn_engine/decode.py` | Decode attention over selected KV positions |
| `attn_engine/dynamic.py` | Content-dependent coarse-to-fine routing |
| `attn_engine/cache.py` | KV cache with eviction |
| `attn_engine/quantize.py` | int8/int4 KV cache quantization |
| `attn_engine/kernels_quant.py` | Experimental fused quantized decode kernels |
| `attn_engine/profile.py` | Retrieval vs streaming head profiler |
| `attn_engine/apply.py` | HuggingFace attention mask patching |
| `attn_engine/model.py` | SparseModel convenience wrapper |
| `attn_engine/vllm_backend.py` | vLLM CUSTOM attention backend prototype |

