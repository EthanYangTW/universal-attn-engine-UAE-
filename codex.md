# universal-attn-engine Codex Notes

## Purpose

Working notes for Codex sessions in this repository. Keep this file updated after each completed task.

## Tech Stack

- Python package under `attn_engine/`
- PyTorch-based attention and decoding engine components
- pytest test suite under `tests/`
- Benchmark/demo scripts at the repository root
- Markdown docs and generated PNG figures for results and architecture

## Architecture Structure

- `attn_engine/`: library code for specs, model wrappers, kernels, cache, compile/apply paths, decode, quantization, profiling, and dynamic routing.
- `tests/`: focused pytest coverage for package behavior.
- Root scripts: demos, benchmarks, figure generation, and GPU-oriented checks.
- `figures/`: result and architecture images referenced by docs.
- Root docs: `README.md`, `PLAN.md`, `RESULTS.md`, and `PRIOR_ART.md`.

## Current Code Map

- `spec.py`: declarative attention DSL with dense, sliding window, sink+local, block sparse, dynamic routing, composed patterns, cache policies, and per-head config holders.
- `compile.py`: converts patterns/specs into block index schedules for block-sparse execution.
- `engine.py`: wraps compilation plus runtime backend dispatch. Uses Triton on CUDA sparse schedules when available, FlexAttention availability as a fallback signal, and eager SDPA otherwise.
- `kernels.py`: Triton prefill block-sparse kernels with causal-only and sink+local fine-grained masking variants.
- `decode.py`: CPU/PyTorch decode attention over selected KV positions, including dynamic-routing decode.
- `kernels_decode.py`: experimental Triton sparse decode kernels.
- `dynamic.py`: content-dependent prefill routing using coarse block scores, plus union, grouped, and per-head routing variants.
- `cache.py`: KV cache with recent, heavy-hitter, SnapKV-like, adaptive, and custom scoring eviction.
- `quantize.py`: int8 per-token and int4 per-group quantized KV cache storage with residual full-precision tail.
- `kernels_quant.py`: experimental fused int8 quantized decode Triton kernels.
- `profile.py`: calibration-based head classifier for retrieval vs streaming heads.
- `apply.py`: HuggingFace attention mask integration through eager-attention config changes and attention module patching.
- `model.py`: `SparseModel` convenience wrapper for loading/wrapping HF causal LMs, generation, profiling, and cache reporting.
- `vllm_backend.py`: vLLM `CUSTOM` attention backend prototype with sink+local prefill and decode paged-KV selection.

## Repository Notes

- `RESULTS.md` is more current than `PLAN.md`; the implementation already covers core DSL, kernels, decode, dynamic routing, quantization, profiling, and demos/benchmarks.
- Figures are PNG result assets under `figures/`; there are duplicate older/newer numbering variants for decode latency, architecture, quality, and head profile plots.
- `kernels_quant.py`, `bench_fused_quant.py`, `test_decode_gpu.py`, and `test_gpu.py` were already untracked when reviewed.
- Later scan also found vLLM/e2e additions: `attn_engine/vllm_backend.py`, `bench_e2e.py`, `test_vllm_backend.py`, `test_vllm_compare.py`, and `test_vllm_long.py`.
- `github_showcase/` is a GitHub-ready evidence pack with copied figures, CSV data, claims, architecture, serving notes, and script references.
- No intent-to-word detection logic was found in the source scan.

## Verification

- 2026-05-05: Ran `pytest -q`: 88 passed, 1 warning. Warning: FlexAttention smoke test uses unfused execution unless wrapped with `torch.compile`.
- 2026-05-05: Validated `github_showcase/` CSVs, manifest source references, and key figure files with `python3`; result: `showcase ok`.
- 2026-05-05: Validated root and showcase README image links with `python3`; result: `readme image embeds ok`. Re-ran `pytest -q`: 88 passed, 1 warning.

## Session Log

- 2026-05-05: Created this file because it was missing, per repository instructions. Started broad repository review across docs, source, tests, benchmarks, and figures.
- 2026-05-05: Completed broad repository review across Markdown docs, source modules, tests, benchmark/demo scripts, GPU scripts, and figure assets. Updated architecture notes and verification status.
- 2026-05-05: Prepared `github_showcase/` folder for GitHub with graph PNGs, benchmark CSVs, claims, architecture, serving notes, and script map. Read new vLLM/e2e scripts and reflected their scope/caveats in the showcase docs.
- 2026-05-05: Updated `github_showcase/README.md` to embed the key PNG figures directly for GitHub rendering.
- 2026-05-05: Updated root `README.md` with GitHub-facing headline metrics and embedded benchmark/architecture images.
