# Scripts Behind This Showcase

| Script | Result Area |
|---|---|
| `make_figures.py` | Generates the PNG charts from hardcoded H100 benchmark tables |
| `test_gpu.py` | Triton prefill correctness and performance benchmarks |
| `bench_backends.py` | Eager vs Triton/Flex backend comparison |
| `bench_decode.py` | Dense decode vs sparse gather+SDPA latency |
| `bench_dynamic.py` | Dynamic routing quality and sparsity sweeps |
| `bench_dynamic_real.py` | Dynamic routing on real model activations |
| `bench_quantize.py` | Quantized KV quality, memory, and quant/dequant timing |
| `bench_fused_quant.py` | Experimental fused int8 decode kernels |
| `bench_e2e.py` | End-to-end generation loop plus projected KV cache memory and activation quantization quality |
| `test_vllm_backend.py` | vLLM CUSTOM backend smoke test |
| `test_vllm_compare.py` | Dense vLLM vs CUSTOM backend comparison |
| `test_vllm_long.py` | Long-context CUSTOM backend decode demo |

## Rebuild Figures

From the repository root:

```bash
python make_figures.py
```

The generated images are written to `figures/`. This showcase folder contains copied snapshots under `github_showcase/figures/`.

