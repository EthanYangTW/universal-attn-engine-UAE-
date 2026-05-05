---
title: Prior Art — Universal Attention Engine
date: 2026-05-05
---

# Prior Art Research

## Attention Compilers / Frameworks

### FlexAttention (PyTorch, Dec 2024)
- **Paper**: arXiv 2412.05496
- **What**: User-defined `score_mod` and `mask_mod` → compiled Triton kernels
- **Now**: Has FA4 backend via CuTeDSL (1.2-3.2x over Triton on Hopper/Blackwell)
- **Integration**: Someone wrote "vLLM from scratch with FlexAttention" blog post; Paged Attention Meets FlexAttention paper shows <1% overhead
- **Limitation**: No native vLLM/SGLang integration, no KV cache management, requires CUDA 12.6+ / PyTorch 2.8+
- **URL**: pytorch.org/blog/flexattention/

### FlashInfer (UW, Jan 2025)
- **Paper**: arXiv 2501.01005, MLSys 2025 Best Paper
- **What**: JIT-compiled attention with composable KV cache formats
- **Integration**: Already in SGLang, vLLM, MLC-Engine
- **Strengths**: Block-sparse, ragged, paged formats; load-balanced scheduling; 29-69% latency reduction
- **Limitation**: JIT functor system less ergonomic than FlexAttention; no declarative pattern API
- **URL**: github.com/flashinfer-ai/flashinfer

### Flashlight (Microsoft, Nov 2025)
- **Paper**: arXiv 2511.02043
- **What**: Extends TorchInductor with fusion passes; handles data-dependent attention
- **Limitation**: Research-stage, not in PyTorch mainline
- **URL**: arxiv.org/abs/2511.02043

### AttentionEngine (Microsoft, Feb 2025)
- **Paper**: arXiv 2502.15349
- **What**: Decomposes attention into relevance+aggregation with templates; cross-platform
- **Strengths**: Up to 10.4x on exotic configs; works on A100/H100/MI300X
- **Limitation**: Research artifact, no serving integration, limited adoption
- **URL**: github.com/microsoft/AttentionEngine

### ThunderKittens (Stanford/Hazy, Feb 2026)
- **What**: Tile-primitive DSL for GPU kernels; pre-built attention kernels
- **Adoption**: Cursor (training), Together AI (inference)
- **Cross-vendor**: ThunderMittens (Apple), HipKittens (AMD)
- **Limitation**: Kernel-writing DSL, not declarative attention API
- **URL**: github.com/HazyResearch/ThunderKittens

## Sparse Attention Methods

### DeepSeek NSA (Feb 2025)
- **Paper**: arXiv 2502.11089, ACL 2025
- **What**: Coarse-to-fine — pool KV blocks via learned MLP, select top blocks, fine-grained within
- **Result**: 30-50% FLOP reduction matching full attention
- **Limitation**: Requires training from scratch; not post-hoc applicable
- **Relevance**: Our dynamic routing DSL should be able to express NSA's pattern

### SpargeAttention (Feb 2025)
- **Paper**: arXiv 2502.18137
- **What**: Two-stage online filter. Block-mean importance → softmax-aware pruning
- **Strengths**: Training-free, universal
- **Relevance**: Good candidate as a built-in pattern in our DSL

### MInference (Microsoft, NeurIPS 2024 Spotlight)
- **What**: Classifies heads into 3 pattern types, assigns kernel per head
- **Relevance**: Per-head pattern assignment strategy
- **URL**: github.com/microsoft/MInference

## KV Cache Methods

### SnapKV (Li et al., 2024)
- Observation window attention scoring → top-k KV selection
- Essentially identical to what we built in sparse_kv_v6/v7

### H2O — Heavy-Hitter Oracle (Zhang et al., 2023)
- Online heavy-hitter tracking + recent tokens
- Available in some serving stacks

### Ada-KV (NeurIPS 2025)
- Per-head adaptive budget allocation
- Global top-k with safeguarded minimum
- URL: github.com/FFY0/AdaKV

### DuoAttention (MIT-HAN, ICLR 2025)
- Binary: retrieval heads → full cache, streaming heads → constant cache
- Static offline assignment
- URL: github.com/mit-han-lab/duo-attention

## Serving Stacks (Attention Backends)

### vLLM
- Pluggable `AttentionBackend` abstract class
- Triton backend matches FA3 on H100
- HiSparse integrated for DeepSeek V3.2/GLM-5
- Per-role backend configuration RFC exists

### SGLang
- Separate `--prefill-attention-backend` / `--decode-attention-backend` flags
- HiSparse sparse attention integrated
- FA4 default on Blackwell
- Custom patterns via `--json-model-override-args`

## Speculative Attention (Related)

### SpecAttn (Oct 2025)
- **Paper**: arXiv 2510.27641
- Reuses draft model attention weights to predict target model's important tokens
- 78.4% KV cache loading reduction, 15.29% relative perplexity increase
- Coupled to speculative decoding pipeline

### SpecAttn v2 — Self-Speculative (Feb 2026)
- **Paper**: arXiv 2602.07223
- Removes draft model requirement — uses layer-skipping within same model
- Still uses heuristic thresholds, no formal verification

## Key Insight

The ecosystem has all the PIECES:
- FlexAttention = best pattern→kernel compiler
- FlashInfer = best kernel→serving runtime
- SnapKV/H2O/Ada-KV = best eviction policies
- vLLM/SGLang = best serving schedulers

Nobody has built the BRIDGE that composes these into a single user-facing system.
