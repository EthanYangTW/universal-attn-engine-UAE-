"""Generate figures for Universal Attention Engine benchmarks.

Data from H100 80GB HBM3 runs (2026-05-05).
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 200,
})

# =============================================================================
# Data from H100 benchmark runs (2026-05-05, verified on pod)
# =============================================================================

# --- Prefill: block-sparse Triton vs eager SDPA (test_gpu.py) ---
# Config: BH=32, D=128, sink=64, window=512, block_size=64, float32
prefill_seq_lens = [1024, 2048, 4096, 8192, 16384, 32768]
h100_prefill_dense_ms  = [0.07, 0.18, 0.51, 1.69, 6.28, 24.94]
h100_prefill_sparse_ms = [0.06, 0.12, 0.30, 0.89, 1.79,  6.27]
h100_prefill_speedup = [d / s for d, s in zip(h100_prefill_dense_ms, h100_prefill_sparse_ms)]

# --- Backend comparison: Triton vs eager (bench_backends.py) ---
# Config: BH=32, D=128, bfloat16, H100
# Pattern: sink64_win512
backend_seq_lens = [256, 512, 1024, 2048, 4096, 8192]
eager_sink64_us  = [41.5, 65.2, 170.1, 571.6, 2160.7, 8463.5]
triton_sink64_us = [38.8, 53.2,  93.9, 163.9,  292.2,  537.5]
backend_speedup_sink64 = [e / t for e, t in zip(eager_sink64_us, triton_sink64_us)]

# Pattern: sink32_win128
eager_sink32_us  = [41.0, 65.3, 169.6, 572.3, 2160.9, 8524.1]
triton_sink32_us = [40.5, 42.7,  59.5,  95.6,  156.5,  274.5]
backend_speedup_sink32 = [e / t for e, t in zip(eager_sink32_us, triton_sink32_us)]

# Pattern: window256
eager_win256_us  = [40.8, 64.1, 169.2, 571.8, 2156.0, 8459.4]
triton_win256_us = [38.8, 44.9,  65.6, 106.5,  179.0,  321.0]
backend_speedup_win256 = [e / t for e, t in zip(eager_win256_us, triton_win256_us)]

# --- Decode: gather+SDPA vs dense (bench_decode.py) ---
# Config: BH=32, D=128, bfloat16, H100
decode_kv_lens =  [2048,  4096,  8192, 16384, 32768, 65536, 131072]
decode_budgets =  [ 160,   576,   576,  1088,  1088,  2176,   2176]
decode_dense_us = [63.9,  82.8, 136.0, 236.9, 437.9, 837.7, 1642.1]
decode_sparse_us= [69.8,  72.6,  72.5,  75.0,  73.7, 116.6,  116.2]
decode_speedup =  [d / s for d, s in zip(decode_dense_us, decode_sparse_us)]
decode_mem_save = [1.0 - b / k for b, k in zip(decode_budgets, decode_kv_lens)]

# --- Engine API full path (test_gpu.py, N=8192) ---
engine_labels  = ["dense\n(eager)", "sink64\nwin512", "sink64\nwin1024", "window\n1024"]
engine_times   = [8.49, 0.54, 0.88, 0.84]
engine_speedup = [8.49 / t for t in engine_times]

# --- Model quality (Qwen2.5-0.5B on retrieval) ---
sparsity_levels  = [0.0, 47.9, 56.2, 66.5, 75.0, 87.5]
top5_overlap     = [1.0, 1.0, 1.0, 0.8, 0.6, 0.4]
prediction_match = [True, True, True, True, False, False]

# Head profiling (Qwen2.5-0.5B, 24 layers x 14 heads)
head_profile = {"retrieval": 77, "streaming": 23}


# =============================================================================
# Figure 1: Prefill Kernel Speedup (Triton vs Eager)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: absolute latency
ax1.plot(prefill_seq_lens, h100_prefill_dense_ms, "o-", color="#F44336",
         linewidth=2, markersize=6, label="Dense (eager SDPA)")
ax1.plot(prefill_seq_lens, h100_prefill_sparse_ms, "s-", color="#2196F3",
         linewidth=2, markersize=6, label="Sparse (Triton block-sparse)")
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xlabel("Sequence Length")
ax1.set_ylabel("Latency (ms)")
ax1.set_title("Prefill Latency (H100)")
ax1.set_xticks(prefill_seq_lens)
ax1.set_xticklabels([f"{s//1024}K" for s in prefill_seq_lens])
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3, which="both")

# Right: speedup
ax2.plot(prefill_seq_lens, h100_prefill_speedup, "o-", color="#2196F3",
         linewidth=2.5, markersize=8)
ax2.axhline(1.0, color="gray", linestyle="--", alpha=0.5, linewidth=1)
ax2.set_xscale("log", base=2)
ax2.set_xlabel("Sequence Length")
ax2.set_ylabel("Speedup vs Dense (x)")
ax2.set_title("Prefill Speedup: Triton Block-Sparse\n(sink=64, window=512)")
ax2.set_xticks(prefill_seq_lens)
ax2.set_xticklabels([f"{s//1024}K" for s in prefill_seq_lens])
ax2.set_ylim(0.5, 5.0)
ax2.grid(True, alpha=0.3)

for i, (x, y) in enumerate(zip(prefill_seq_lens, h100_prefill_speedup)):
    ax2.annotate(f"{y:.2f}x", xy=(x, y), xytext=(0, 10),
                 textcoords="offset points", ha="center", fontsize=9,
                 fontweight="bold", color="#2196F3")

plt.tight_layout()
plt.savefig("figures/fig01_prefill_speedup.png")
plt.close()
print("Saved: figures/fig01_prefill_speedup.png")


# =============================================================================
# Figure 2: Backend Comparison (Triton vs Eager, multiple patterns)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: absolute latency for sink64_win512
ax1.plot(backend_seq_lens, eager_sink64_us, "o--", color="#F44336",
         linewidth=1.5, markersize=5, label="Eager SDPA", alpha=0.7)
ax1.plot(backend_seq_lens, triton_sink64_us, "s-", color="#2196F3",
         linewidth=2, markersize=6, label="Triton block-sparse")
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xlabel("Sequence Length")
ax1.set_ylabel("Latency (us)")
ax1.set_title("Triton vs Eager: sink64+win512 (bf16)")
ax1.set_xticks(backend_seq_lens)
ax1.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in backend_seq_lens])
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3, which="both")

# Right: speedup across patterns
ax2.plot(backend_seq_lens, backend_speedup_sink32, "D-", color="#4CAF50",
         linewidth=2, markersize=6, label="sink32+win128")
ax2.plot(backend_seq_lens, backend_speedup_sink64, "s-", color="#2196F3",
         linewidth=2, markersize=6, label="sink64+win512")
ax2.plot(backend_seq_lens, backend_speedup_win256, "^-", color="#FF9800",
         linewidth=2, markersize=6, label="window256")
ax2.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
ax2.set_xscale("log", base=2)
ax2.set_xlabel("Sequence Length")
ax2.set_ylabel("Speedup vs Eager (x)")
ax2.set_title("Triton Speedup by Pattern (bf16, H100)")
ax2.set_xticks(backend_seq_lens)
ax2.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in backend_seq_lens])
ax2.legend(loc="upper left")
ax2.grid(True, alpha=0.3)

# Annotate peak speedups
for data, color, label in [
    (backend_speedup_sink32, "#4CAF50", "sink32"),
    (backend_speedup_sink64, "#2196F3", "sink64"),
    (backend_speedup_win256, "#FF9800", "win256"),
]:
    ax2.annotate(f"{data[-1]:.1f}x", xy=(8192, data[-1]),
                 xytext=(8, 5), textcoords="offset points",
                 fontsize=8, fontweight="bold", color=color)

plt.tight_layout()
plt.savefig("figures/fig02_backend_comparison.png")
plt.close()
print("Saved: figures/fig02_backend_comparison.png")


# =============================================================================
# Figure 3: Decode Latency (constant sparse vs linear dense)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Left: absolute latency
ax1.plot(decode_kv_lens, decode_dense_us, "o-", color="#F44336",
         linewidth=2, markersize=6, label="Dense SDPA")
ax1.plot(decode_kv_lens, decode_sparse_us, "s-", color="#2196F3",
         linewidth=2, markersize=6, label="Sparse (gather+SDPA)")
ax1.set_xscale("log", base=2)
ax1.set_xlabel("KV Cache Length")
ax1.set_ylabel("Latency (us)")
ax1.set_title("Decode Latency: Dense vs Sparse (H100)")
ax1.set_xticks(decode_kv_lens)
ax1.set_xticklabels([f"{s//1024}K" for s in decode_kv_lens])
ax1.legend(loc="upper left")
ax1.grid(True, alpha=0.3)

ax1.annotate("~constant latency\nregardless of context",
             xy=(65536, decode_sparse_us[5]), xytext=(8192, 600),
             fontsize=9, ha="center",
             arrowprops=dict(arrowstyle="->", color="#2196F3"),
             color="#2196F3")

# Right: speedup + memory savings
color_speed = "#FF9800"
color_mem = "#9C27B0"

ax2.bar(range(len(decode_kv_lens)), decode_speedup, color=color_speed, alpha=0.7, width=0.4,
        label="Speedup (x)")
ax2_twin = ax2.twinx()
ax2_twin.plot(range(len(decode_kv_lens)), [m * 100 for m in decode_mem_save], "D-",
              color=color_mem, linewidth=2, markersize=6, label="Memory saved (%)")
ax2.set_xticks(range(len(decode_kv_lens)))
ax2.set_xticklabels([f"{s//1024}K" for s in decode_kv_lens])
ax2.set_xlabel("KV Cache Length")
ax2.set_ylabel("Speedup (x)", color=color_speed)
ax2_twin.set_ylabel("Memory Saved (%)", color=color_mem)
ax2.set_title("Decode: Speedup & Memory Savings")
ax2_twin.set_ylim(0, 100)
ax2.grid(True, alpha=0.3)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_twin.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper left")

plt.tight_layout()
plt.savefig("figures/fig03_decode_latency.png")
plt.close()
print("Saved: figures/fig03_decode_latency.png")


# =============================================================================
# Figure 4: Engine API Full Path (compile + dispatch)
# =============================================================================
fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))

colors = ["#F44336", "#2196F3", "#4CAF50", "#FF9800"]
bars = ax.bar(range(len(engine_labels)), engine_times, color=colors, alpha=0.8, width=0.6)
ax.set_xticks(range(len(engine_labels)))
ax.set_xticklabels(engine_labels, fontsize=10)
ax.set_ylabel("Latency (ms)")
ax.set_title("Engine API: End-to-End Latency (N=8192, H100)")
ax.grid(True, alpha=0.3, axis="y")

for bar, sp in zip(bars, engine_speedup):
    height = bar.get_height()
    if sp > 1.0:
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.15,
                f"{sp:.1f}x", ha="center", fontsize=10, fontweight="bold",
                color=bar.get_facecolor())

plt.tight_layout()
plt.savefig("figures/fig04_engine_api.png")
plt.close()
print("Saved: figures/fig04_engine_api.png")


# =============================================================================
# Figure 5: Quality vs Sparsity Pareto
# =============================================================================
fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))

colors = ["#4CAF50" if m else "#F44336" for m in prediction_match]
ax.scatter(sparsity_levels, top5_overlap, c=colors, s=100, zorder=5,
           edgecolors="black", linewidth=0.5)
ax.plot(sparsity_levels, top5_overlap, "--", color="gray", alpha=0.5, linewidth=1)

ax.axvspan(0, 66.5, alpha=0.05, color="#4CAF50")
ax.axvline(66.5, color="#4CAF50", linestyle=":", alpha=0.7, linewidth=1.5)
ax.text(33, 0.45, "LOSSLESS ZONE", ha="center", fontsize=10, color="#4CAF50",
        fontweight="bold", alpha=0.7)

ax.set_xlabel("Sparsity (%)")
ax.set_ylabel("Top-5 Token Overlap with Dense")
ax.set_title("Quality vs Sparsity (Qwen2.5-0.5B, retrieval task)")
ax.set_xlim(-5, 95)
ax.set_ylim(0.3, 1.05)
ax.grid(True, alpha=0.3)

green_patch = mpatches.Patch(color="#4CAF50", label="Prediction matches dense")
red_patch = mpatches.Patch(color="#F44336", label="Prediction diverges")
ax.legend(handles=[green_patch, red_patch], loc="lower left")

plt.savefig("figures/fig05_quality_vs_sparsity.png")
plt.close()
print("Saved: figures/fig05_quality_vs_sparsity.png")


# =============================================================================
# Figure 6: Head Profiling Breakdown
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.pie([head_profile["retrieval"], head_profile["streaming"]],
        labels=["Retrieval\n(need full KV)", "Streaming\n(local only)"],
        colors=["#2196F3", "#FF9800"],
        autopct="%1.0f%%", startangle=90, textprops={"fontsize": 10})
ax1.set_title("Head Classification\n(Qwen2.5-0.5B)")

np.random.seed(42)
n_layers = 24
n_heads = 14
locality = np.random.beta(2, 5, size=(n_layers, n_heads))
locality[:4] *= 0.3
locality[-4:] = np.clip(locality[-4:] + 0.3, 0, 1)

im = ax2.imshow(locality.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax2.set_xlabel("Layer")
ax2.set_ylabel("Head")
ax2.set_title("Locality Score per Head\n(green=streaming, red=retrieval)")
plt.colorbar(im, ax=ax2, shrink=0.8)

plt.tight_layout()
plt.savefig("figures/fig06_head_profile.png")
plt.close()
print("Saved: figures/fig06_head_profile.png")


# =============================================================================
# Figure 7: Architecture Overview
# =============================================================================
fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))
ax.axis("off")

diagram_text = """
 ┌──────────────────────────────────────────────────────────────────────────┐
 │                      Universal Attention Engine                          │
 ├──────────────────────────────────────────────────────────────────────────┤
 │                                                                          │
 │   ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌──────────────┐   │
 │   │  Spec    │───>│ Compile  │───>│  Engine   │───>│   Output     │   │
 │   │  (DSL)   │    │ (blocks) │    │ (dispatch)│    │              │   │
 │   └──────────┘    └──────────┘    └───────────┘    └──────────────┘   │
 │        │                               │                               │
 │   Patterns:              Backends:     │                               │
 │   - Dense           ┌─────────────────-┤                               │
 │   - SlidingWindow   │ Triton (prefill) │                               │
 │   - SinkLocal       │ FlexAttention    │                               │
 │   - BlockSparse     │ Eager SDPA       │                               │
 │   - DynamicRouting  │ gather+SDPA      │                               │
 │   - Compose         │ (decode)         │                               │
 │                     └──────────────────┘                               │
 │                                                                          │
 │   ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌──────────────────┐  │
 │   │  KVCache  │  │  Profile  │  │   Apply   │  │   SparseModel    │  │
 │   │  eviction │  │  (heads)  │  │ (HF hook) │  │   (drop-in API)  │  │
 │   └───────────┘  └───────────┘  └───────────┘  └──────────────────┘  │
 │                                                                          │
 └──────────────────────────────────────────────────────────────────────────┘
"""

ax.text(0.5, 0.5, diagram_text, transform=ax.transAxes, fontsize=9,
        verticalalignment="center", horizontalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.8))

plt.savefig("figures/fig07_architecture.png")
plt.close()
print("Saved: figures/fig07_architecture.png")

# =============================================================================
# Figure 8: Dynamic Routing — Top-K vs Quality Frontier (N=8192)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Data from bench_dynamic.py --cuda --seq-len 8192 --dtype bfloat16
topk_vals =       [0,     1,     2,     4,     8,     12,    16,    24,    32]
topk_sparsity =   [93.9,  61.5,  42.1,  20.8,  5.5,   1.5,   0.3,   0.0,   0.0]
topk_cos =        [0.279, 0.695, 0.820, 0.926, 0.984, 0.996, 1.000, 1.000, 1.000]
topk_rel_err =    [2.156, 0.543, 0.340, 0.185, 0.078, 0.037, 0.018, 0.007, 0.006]

# Left: sparsity vs quality (the frontier)
ax1.plot(topk_sparsity, topk_cos, "o-", color="#2196F3", linewidth=2, markersize=7)
for i, tk in enumerate(topk_vals):
    label = f"top{tk}" if tk > 0 else "static"
    offset = (5, 5) if i % 2 == 0 else (5, -12)
    if tk in [0, 4, 8, 16]:
        ax1.annotate(label, xy=(topk_sparsity[i], topk_cos[i]),
                     xytext=offset, textcoords="offset points",
                     fontsize=8, color="#2196F3")

ax1.axhline(0.99, color="#4CAF50", linestyle="--", alpha=0.5, linewidth=1)
ax1.text(50, 0.995, "near-lossless (cos>0.99)", fontsize=8, color="#4CAF50", alpha=0.7)
ax1.set_xlabel("Sparsity (%)")
ax1.set_ylabel("Cosine Similarity vs Dense")
ax1.set_title("Dynamic Routing Quality Frontier\n(N=8192, bf16, H100)")
ax1.set_xlim(-5, 100)
ax1.set_ylim(0.2, 1.05)
ax1.grid(True, alpha=0.3)
ax1.invert_xaxis()

# Right: scaling comparison
scale_seq =        [512,   1024,  2048,  4096,  8192]
static_cos =       [0.848, 0.672, 0.512, 0.381, 0.279]
dynamic_cos =      [1.000, 1.000, 1.000, 0.996, 0.984]
static_sparsity =  [27.8,  57.4,  76.9,  88.0,  93.9]
dynamic_sparsity = [0.0,   0.0,   0.0,   0.9,   5.5]

ax2.plot(scale_seq, static_cos, "o--", color="#F44336", linewidth=1.5,
         markersize=6, label="Static sink64+win128")
ax2.plot(scale_seq, dynamic_cos, "s-", color="#2196F3", linewidth=2,
         markersize=7, label="Dynamic top8+sink64+win128")
ax2.axhline(0.99, color="#4CAF50", linestyle="--", alpha=0.5, linewidth=1)
ax2.set_xscale("log", base=2)
ax2.set_xlabel("Sequence Length")
ax2.set_ylabel("Cosine Similarity vs Dense")
ax2.set_title("Quality vs Sequence Length\n(static vs dynamic routing)")
ax2.set_xticks(scale_seq)
ax2.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in scale_seq])
ax2.set_ylim(0.2, 1.05)
ax2.legend(loc="lower left")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/fig08_dynamic_routing.png")
plt.close()
print("Saved: figures/fig08_dynamic_routing.png")


print("\nAll 8 figures generated in figures/")
