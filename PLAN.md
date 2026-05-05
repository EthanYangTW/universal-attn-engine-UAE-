---
title: Implementation Plan — Universal Attention Engine
date: 2026-05-05
---

# Implementation Plan

## Phase 1: Core DSL + Compiler (Weeks 1-4)

### Week 1: Spec DSL design
- Define `AttentionSpec` dataclass with pattern types
- Support: dense, sliding_window, sink_local_tail, block_sparse, dynamic_routing
- KV cache policy: budget, eviction strategy, quantization
- Per-head/per-layer overrides
- Phase annotations (prefill behavior vs decode behavior)

### Week 2: Reference implementations
- Pure PyTorch eager reference for every pattern (correctness oracle)
- Test suite: verify compiled output matches reference within tolerance
- Benchmark suite: measure what "optimal" performance looks like

### Week 3: Triton kernel generation
- Prefill kernels: block-sparse attention (extend our existing Triton kernel)
- Decode kernels: gather-based sparse KV attention (single query → k cached keys)
- Template-based codegen: pattern spec → Triton source → compiled kernel

### Week 4: Integration test
- End-to-end: spec → compile → run on real model (Qwen2.5-0.5B)
- Compare: compiled kernel vs FlashAttention vs eager
- Validate: lossless at specified pattern, correct speedup

**Deliverable**: A library where you can define a pattern spec, compile it, and run inference on a HuggingFace model with the compiled attention.

## Phase 2: Serving Integration (Weeks 5-8)

### Week 5: vLLM backend plugin
- Implement `AttentionBackend` interface
- Handle PagedAttention memory layout
- Support prefill + decode with different kernel paths

### Week 6: KV cache lifecycle
- Integrate eviction policy with vLLM's cache manager
- Budget enforcement: evict when cache exceeds budget
- Scoring: plug in SnapKV/H2O/custom scoring functions

### Week 7: Continuous batching
- Handle heterogeneous patterns in a batch (different requests may have different specs)
- Pad/align to block boundaries for efficiency
- Dynamic batch splitting if patterns are too different

### Week 8: Benchmarking
- End-to-end throughput: tokens/sec vs vanilla vLLM
- Latency: P50/P95/P99 time-to-first-token and inter-token latency
- Memory: peak GPU memory vs vanilla
- Energy: total watts consumed per 1M generated tokens

**Deliverable**: A vLLM plugin that serves any model with custom attention patterns, measurably improving throughput/memory.

## Phase 3: Advanced Features (Weeks 9-12)

### Content-dependent dynamic routing
- Block-level Q@K_mean scoring at runtime
- Select top-k blocks per query
- Fine-grained attention within selected blocks
- Training-free (works on any pretrained model)

### Per-head auto-configuration
- Analyze model: identify retrieval heads vs local heads (like DuoAttention)
- Assign budgets automatically based on head role
- One-time profiling step, then static assignment

### Quantized KV cache
- 4-bit KV quantization with per-channel scales
- Integrate with pattern (only quantize evicted entries)
- Measure: quality vs memory trade-off

## Tech Stack

- **Language**: Python (DSL) + Triton (kernels) + C++ (vLLM plugin if needed)
- **Dependencies**: PyTorch 2.5+, Triton, transformers, vLLM
- **Testing**: pytest + GPU CI (RunPod)
- **Hardware targets**: H100 (primary), A100 (secondary), 4090 (dev)

## Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Compiled kernels slower than hand-tuned | Use FlexAttention as backend where possible; only custom-generate for unsupported patterns |
| vLLM API changes break plugin | Pin vLLM version; abstract the interface |
| Pattern expressivity too limited | Start with 3 patterns, add more based on demand |
| KV cache integration too complex | Start with simple eviction (recent + top-k), add sophistication later |
| Low adoption | Open-source early, write good docs, target 1-2 models with clear wins |

## Success Criteria

1. **Correctness**: Compiled kernels match eager reference (max diff < 1e-3)
2. **Performance**: Within 90% of hand-tuned kernels for supported patterns
3. **Usability**: Define a new pattern in <10 lines of Python
4. **Integration**: Works with vLLM `--attention-backend` flag
5. **Impact**: Measurable throughput improvement on at least one production model
