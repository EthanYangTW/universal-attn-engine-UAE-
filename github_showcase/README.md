# Universal Attention Engine Showcase

This folder is a GitHub-ready evidence pack for the Universal Attention Engine: figures, raw benchmark tables, and short explanations of what each result proves.

## One-Line Claim

Universal Attention Engine turns declarative sparse attention specs into executable attention paths, showing up to **31.1x prefill backend speedup**, **14.14x decode speedup at 128K KV**, and **98.3% decode KV memory traffic reduction** on the reported H100 benchmarks.

## What Is Included

- `figures/`: PNG charts copied from the repository `figures/` directory.
- `data/`: CSV files containing the numeric values behind the charts.
- `claims.md`: concise result claims with scope and caveats.
- `architecture.md`: module-level architecture map.
- `serving.md`: vLLM backend notes, including the new serving scripts.
- `scripts/README.md`: which scripts generate or validate each result.

## Headline Results

| Area | Best Reported Result | Evidence |
|---|---:|---|
| Prefill, block-sparse Triton vs eager SDPA | 3.98x at 32K | `data/prefill_speedup.csv`, `figures/fig01_prefill_speedup.png` |
| Backend comparison, sink32+win128 | 31.1x at 8K | `data/backend_comparison.csv`, `figures/fig02_backend_comparison.png` |
| Decode latency, gather+SDPA | 14.14x at 128K KV | `data/decode_latency.csv`, `figures/fig03_decode_latency.png` |
| Decode memory traffic | 98.3% saved at 128K KV | `data/decode_latency.csv` |
| Quality, static sparse retrieval task | Dense prediction match up to 66.5% sparsity | `data/quality_vs_sparsity.csv`, `figures/fig05_quality_vs_sparsity.png` |
| Dynamic routing quality | 0.984 cosine similarity at 8K with top8 routing | `data/dynamic_routing_topk.csv`, `figures/fig08_dynamic_routing.png` |
| Quantized KV cache | int8 near-lossless, int4 about 71-73% memory saved | `data/quantized_kv.csv` |

## Architecture

![Universal Attention Engine architecture](figures/fig07_architecture.png)

## Benchmark Graphs

### Backend Speedup

![Triton backend speedup vs eager SDPA](figures/fig02_backend_comparison.png)

Data: `data/backend_comparison.csv`

### Decode Latency And Memory Savings

![Sparse decode latency and memory savings](figures/fig03_decode_latency.png)

Data: `data/decode_latency.csv`

### Prefill Speedup

![Block-sparse prefill speedup](figures/fig01_prefill_speedup.png)

Data: `data/prefill_speedup.csv`

### Dynamic Routing

![Dynamic routing quality frontier](figures/fig08_dynamic_routing.png)

Data: `data/dynamic_routing_topk.csv`, `data/dynamic_routing_scaling.csv`

### Quality Versus Sparsity

![Quality versus sparsity](figures/fig05_quality_vs_sparsity.png)

Data: `data/quality_vs_sparsity.csv`

### Engine API End-To-End

![Engine API end-to-end latency](figures/fig04_engine_api.png)

Data: `data/engine_api.csv`

### Head Profile

![Head profile](figures/fig06_head_profile.png)

Data: `data/head_profile.csv`

## Important Scope Notes

- Benchmark numbers are reported from `RESULTS.md` and `make_figures.py` as H100 runs dated 2026-05-05.
- The vLLM backend is present as an integration prototype in `attn_engine/vllm_backend.py`.
- `bench_e2e.py` includes projected KV cache memory savings and real-activation quantization checks, but its generation loop does not yet swap sparse or quantized KV into model decoding. See `serving.md`.
- Dynamic routing overhead is still Python-loop dominated in the current implementation; the quality frontier is stronger than the runtime path today.
