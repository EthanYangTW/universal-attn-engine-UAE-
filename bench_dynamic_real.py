"""Dynamic routing benchmark on real model activations.

Captures Q, K, V from actual model forward passes and tests whether
content-dependent routing beats static patterns on real data.
"""
import argparse
import time
import math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from attn_engine.spec import SinkLocal, DynamicRouting
from attn_engine.compile import compile_pattern, _pack_indices
from attn_engine.kernels import HAS_TRITON, triton_block_sparse_attention
from attn_engine.dynamic import dynamic_route_prefill, score_blocks


def capture_qkv(model, input_ids, layer_idx=12):
    """Hook a specific layer to capture Q, K, V projections."""
    layers = model.model.layers
    attn = layers[layer_idx].self_attn

    q_out, k_out, v_out = [], [], []

    def q_hook(mod, inp, out):
        q_out.append(out.detach())
    def k_hook(mod, inp, out):
        k_out.append(out.detach())
    def v_hook(mod, inp, out):
        v_out.append(out.detach())

    hq = attn.q_proj.register_forward_hook(q_hook)
    hk = attn.k_proj.register_forward_hook(k_hook)
    hv = attn.v_proj.register_forward_hook(v_hook)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_attentions=True, use_cache=False)

    hq.remove()
    hk.remove()
    hv.remove()

    attn_weights = outputs.attentions[layer_idx][0]  # (H, N, N)

    q = q_out[0][0]  # (N, q_dim)
    k = k_out[0][0]  # (N, kv_dim)
    v = v_out[0][0]  # (N, v_dim)

    num_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_heads)
    head_dim = model.config.hidden_size // num_heads
    N = q.shape[0]

    q = q.view(N, num_heads, head_dim).permute(1, 0, 2)  # (H, N, D)
    k = k.view(N, num_kv_heads, head_dim).permute(1, 0, 2)
    v = v.view(N, num_kv_heads, head_dim).permute(1, 0, 2)

    if num_kv_heads < num_heads:
        repeats = num_heads // num_kv_heads
        k = k.repeat_interleave(repeats, dim=0)
        v = v.repeat_interleave(repeats, dim=0)

    return q, k, v, attn_weights


def reference_attention(q, k, v):
    BH, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(causal.unsqueeze(0), float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v), weights


def quality_metrics(out, ref):
    cos_sim = F.cosine_similarity(out.reshape(-1, out.shape[-1]),
                                   ref.reshape(-1, ref.shape[-1]), dim=-1).mean().item()
    max_diff = (out - ref).abs().max().item()
    rel_err = ((out - ref).norm() / ref.norm()).item()
    return {"cos_sim": cos_sim, "max_diff": max_diff, "rel_err": rel_err}


def run_real_model_test(model_name, device, prompt_text, block_size=64):
    print(f"\n{'='*75}")
    print(f"Dynamic Routing — Real Model Activations")
    print(f"{'='*75}")
    print(f"  Model: {model_name}")
    print(f"  Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, dtype=torch.float32,
    ).to(device).eval()

    model.config._attn_implementation = "eager"

    input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    N = input_ids.shape[1]
    print(f"  Prompt length: {N} tokens")

    num_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_heads)
    head_dim = model.config.hidden_size // num_heads
    num_layers = model.config.num_hidden_layers

    # Test multiple layers
    test_layers = [0, num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1]

    print(f"\n  Testing layers: {test_layers}")
    print(f"  block_size={block_size}, num_heads={num_heads}, head_dim={head_dim}")

    for layer_idx in test_layers:
        print(f"\n  --- Layer {layer_idx} ---")

        q, k, v, attn_weights = capture_qkv(model, input_ids, layer_idx)

        H = q.shape[0]
        ref, ref_weights = reference_attention(q, k, v)

        # Analyze real attention patterns
        # How concentrated is attention? (entropy)
        ent = -(ref_weights * (ref_weights + 1e-10).log()).sum(dim=-1).mean().item()
        # What fraction is on sink + local?
        sink_local_mask = torch.zeros(N, N, device=device, dtype=torch.bool)
        sink_local_mask[:, :64] = True
        for i in range(N):
            sink_local_mask[i, max(0, i-128):i+1] = True
        causal = torch.tril(torch.ones(N, N, device=device, dtype=torch.bool))
        sink_local_mask = sink_local_mask & causal
        sl_mass = (ref_weights * sink_local_mask.unsqueeze(0).float()).sum(dim=-1).mean().item()

        print(f"    Attention entropy: {ent:.2f}")
        print(f"    Mass in sink64+win128: {sl_mass:.1%}")

        # Block score analysis
        scores = score_blocks(q, k, block_size=block_size)
        n_blocks = scores.shape[1]

        # Cross-head agreement on top-8 blocks (last query block)
        last_scores = scores[:, -1, :]
        actual_k = min(8, n_blocks)
        _, top8 = last_scores.topk(actual_k, dim=-1)
        top8_sets = [set(top8[h].tolist()) for h in range(H)]
        overlap_sum = 0
        count = 0
        for i in range(H):
            for j in range(i+1, H):
                overlap_sum += len(top8_sets[i] & top8_sets[j]) / actual_k
                count += 1
        agreement = overlap_sum / count if count > 0 else 0
        print(f"    Cross-head top-8 agreement: {agreement:.1%}")

        # Compare methods
        configs = [
            ("static sink64+win128", SinkLocal(sink=64, window=128)),
            ("static sink64+win256", SinkLocal(sink=64, window=256)),
        ]

        for top_k in [4, 8, 16]:
            routing = DynamicRouting(block_size=block_size, top_k=top_k,
                                     fallback=SinkLocal(sink=64, window=128))
            out_d, compiled_d = dynamic_route_prefill(q, k, v, routing, block_size)
            m_d = quality_metrics(out_d, ref)

            print(f"    dynamic top{top_k:>2}+sink64+win128: "
                  f"sparsity={compiled_d.sparsity:>5.1%}  cos={m_d['cos_sim']:.5f}  "
                  f"rel_err={m_d['rel_err']:.5f}")

        for name, pat in configs:
            compiled_s = compile_pattern(pat, N, block_size).to(device)
            sink = pat.sink if isinstance(pat, SinkLocal) else 0
            window = pat.window if isinstance(pat, SinkLocal) else 0

            if HAS_TRITON and q.is_cuda:
                out_s = triton_block_sparse_attention(
                    q, k, v,
                    block_idx=compiled_s.block_idx,
                    num_blocks=compiled_s.num_blocks,
                    max_kv_blocks=compiled_s.max_kv_blocks,
                    block_size=block_size,
                    sink=sink, window=window,
                )
            else:
                from attn_engine.kernels import eager_masked_attention
                mask = AttentionSpec(pattern=pat).to_mask(N, device=device, dtype=q.dtype)
                out_s = eager_masked_attention(q, k, v, mask=mask)

            m_s = quality_metrics(out_s, ref)
            print(f"    {name:<30}: sparsity={compiled_s.sparsity:>5.1%}  "
                  f"cos={m_s['cos_sim']:.5f}  rel_err={m_s['rel_err']:.5f}")

        del q, k, v, ref, ref_weights, attn_weights
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    args = parser.parse_args()

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    # Long prompt for meaningful attention patterns
    prompt = (
        "The Universal Attention Engine is a framework for efficient LLM inference. "
        "It provides a declarative DSL for specifying attention patterns like sink tokens, "
        "sliding windows, and block-sparse configurations. The key insight is that most "
        "attention heads in large language models only need to attend to a small subset "
        "of the context: the initial tokens (sink tokens) that accumulate attention mass "
        "due to softmax dynamics, and recent tokens within a local window. By exploiting "
        "this sparsity pattern, we can reduce both compute (O(n*k) instead of O(n^2)) "
        "and memory bandwidth (load only selected KV entries from HBM). "
        "The framework consists of several components: a pattern specification DSL with "
        "composable primitives, a compiler that converts specs to block indices, Triton "
        "GPU kernels for both prefill and decode phases, KV cache management with eviction "
        "policies, and hooks for integrating with HuggingFace models. "
        "In our benchmarks on H100 GPUs, the block-sparse Triton kernel achieves up to "
        "4x speedup on prefill at 32K sequence length, and the gather+SDPA decode approach "
        "achieves 14x speedup at 128K context with constant latency regardless of context size. "
        "The real serving win is memory: smaller KV cache means more concurrent requests "
        "can fit in the same GPU memory, directly increasing throughput. "
        "Dynamic routing extends static patterns by selecting blocks based on content: "
        "a coarse scoring phase computes Q_block @ mean(K_block) to identify the most "
        "relevant KV blocks for each query, then fine-grained attention is computed only "
        "within those selected blocks plus the guaranteed fallback (sink + local window). "
        "This is training-free and works on any pretrained model. "
    )
    # Repeat to get longer context
    prompt = prompt * 3

    run_real_model_test(args.model, device, prompt)


if __name__ == "__main__":
    main()
