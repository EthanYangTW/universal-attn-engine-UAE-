"""Decode benchmark: gather+SDPA vs dense SDPA on H100.

The practical decode approach: pre-gather selected KV into a contiguous buffer,
then run standard SDPA on the smaller buffer.
"""
import torch
import time

device = "cuda"
dtype = torch.bfloat16
BH, D = 32, 128

print("Decode: Pre-gather + SDPA vs Dense SDPA")
print("=" * 70)
print(f"  GPU: {torch.cuda.get_device_name(0)}")
print(f"  Config: BH={BH}, D={D}, dtype=bfloat16")
print()
header = f"  {'KV len':>7}  {'Budget':>6}  {'Dense(us)':>10}  {'Sparse(us)':>11}  {'Speedup':>8}  {'Mem save':>8}"
print(header)
print("  " + "-" * 65)

for kv_len, budget in [
    (2048, 160),
    (4096, 576),
    (8192, 576),
    (16384, 1088),
    (32768, 1088),
    (65536, 2176),
    (131072, 2176),
]:
    torch.manual_seed(42)
    q = torch.randn(BH, 1, D, device=device, dtype=dtype)
    k = torch.randn(BH, kv_len, D, device=device, dtype=dtype)
    v = torch.randn(BH, kv_len, D, device=device, dtype=dtype)

    # Build indices (sink + local)
    sink = 64
    window = budget - sink
    sink_idx = torch.arange(sink, device=device)
    local_idx = torch.arange(kv_len - window, kv_len, device=device)
    indices = torch.cat([sink_idx, local_idx])
    idx_expand = indices.view(1, -1, 1).expand(BH, -1, D)

    # Warmup
    for _ in range(5):
        k_sel = k.gather(1, idx_expand)
        v_sel = v.gather(1, idx_expand)
        torch.nn.functional.scaled_dot_product_attention(q, k_sel, v_sel)
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
    torch.cuda.synchronize()

    # Dense
    times = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t_dense = min(times) * 1e6

    # Sparse: gather + SDPA on subset
    times = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        k_sel = k.gather(1, idx_expand)
        v_sel = v.gather(1, idx_expand)
        torch.nn.functional.scaled_dot_product_attention(q, k_sel, v_sel)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t_sparse = min(times) * 1e6

    speedup = t_dense / t_sparse
    mem_save = 1.0 - budget / kv_len
    print(f"  {kv_len:>7}  {budget:>6}  {t_dense:>9.1f}  {t_sparse:>10.1f}  {speedup:>7.2f}x  {mem_save:>7.1%}")

    del q, k, v, k_sel, v_sel
    torch.cuda.empty_cache()

print()
print("  Note: Real serving win is MEMORY — smaller KV cache = more concurrent")
print("  requests in the same GPU memory = higher total throughput.")
