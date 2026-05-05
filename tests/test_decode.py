"""Tests for decode-phase attention."""
import torch
import pytest
from attn_engine.spec import AttentionSpec, Dense, SinkLocal, SlidingWindow, CachePolicy, Eviction
from attn_engine.cache import KVCache
from attn_engine.decode import decode_attention, _decode_selection_mask


class TestSelectionMask:
    def test_dense_selects_all(self):
        mask = _decode_selection_mask(Dense(), kv_len=100, device="cpu")
        assert mask.all()

    def test_sliding_window(self):
        mask = _decode_selection_mask(SlidingWindow(window=10), kv_len=50, device="cpu")
        # Should select last 10 positions
        assert mask[40:].all()
        assert not mask[:40].any()

    def test_sink_local(self):
        mask = _decode_selection_mask(SinkLocal(sink=4, window=8), kv_len=50, device="cpu")
        # Sinks: 0-3
        assert mask[:4].all()
        # Local: 42-49
        assert mask[42:].all()
        # Gap: 4-41 should be False
        assert not mask[4:42].any()

    def test_budget_calculation(self):
        mask = _decode_selection_mask(SinkLocal(sink=32, window=128), kv_len=4096, device="cpu")
        n_selected = mask.sum().item()
        # Should be sink + window = 160
        assert n_selected == 32 + 128


class TestDecodeAttention:
    def test_dense_matches_reference(self):
        torch.manual_seed(42)
        B, H, D = 1, 4, 64
        kv_len = 32

        # Setup cache
        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=H, head_dim=D, batch_size=B)
        keys = torch.randn(B, H, kv_len, D)
        values = torch.randn(B, H, kv_len, D)
        cache.append(keys, values)

        # Query
        query = torch.randn(B, H, 1, D)

        # Dense spec
        spec = AttentionSpec(pattern=Dense())
        out, weights = decode_attention(query, cache, spec)

        # Reference: manual attention
        scale = D ** -0.5
        scores = torch.matmul(query, keys.transpose(-2, -1)) * scale
        ref_weights = torch.softmax(scores, dim=-1)
        ref_out = torch.matmul(ref_weights, values)

        assert out.shape == (B, H, 1, D)
        assert torch.allclose(out, ref_out, atol=1e-5)

    def test_sparse_fewer_loads(self):
        """Sparse decode should produce valid output from subset of KV."""
        torch.manual_seed(42)
        B, H, D = 1, 4, 64
        kv_len = 128

        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=H, head_dim=D, batch_size=B)
        cache.append(torch.randn(B, H, kv_len, D), torch.randn(B, H, kv_len, D))

        query = torch.randn(B, H, 1, D)
        spec = AttentionSpec(pattern=SinkLocal(sink=8, window=16))
        out, weights = decode_attention(query, cache, spec)

        assert out.shape == (B, H, 1, D)
        # Attention weights should be non-zero only at sink + local positions
        assert weights.shape == (B, H, 1, kv_len)
        # Verify sparsity: only 8+16=24 positions have non-zero weight
        non_zero = (weights > 0).sum(dim=-1).float().mean().item()
        assert non_zero == 24

    def test_sparse_vs_dense_quality(self):
        """Sparse output should be reasonably close to dense for correlated KV."""
        torch.manual_seed(42)
        B, H, D = 1, 4, 64
        kv_len = 64

        # Use structured KV where local tokens are most relevant
        keys = torch.randn(B, H, kv_len, D)
        values = torch.randn(B, H, kv_len, D)
        # Make the query similar to recent keys
        query = keys[:, :, -1:, :] + 0.1 * torch.randn(B, H, 1, D)

        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=H, head_dim=D, batch_size=B)
        cache.append(keys, values)

        spec_dense = AttentionSpec(pattern=Dense())
        spec_sparse = AttentionSpec(pattern=SinkLocal(sink=4, window=16))

        out_dense, _ = decode_attention(query, cache, spec_dense)
        out_sparse, _ = decode_attention(query, cache, spec_sparse)

        # Since query is similar to recent keys, sparse (which includes local)
        # should be close to dense
        cos_sim = torch.nn.functional.cosine_similarity(
            out_dense.flatten(), out_sparse.flatten(), dim=0
        ).item()
        assert cos_sim > 0.9


class TestDecodeWithEviction:
    def test_cache_eviction_during_generation(self):
        """Simulate autoregressive generation with cache eviction."""
        B, H, D = 1, 2, 32
        budget = 16
        policy = CachePolicy(budget=budget, eviction=Eviction.RECENT, sink_protected=4)
        cache = KVCache(policy, num_heads=H, head_dim=D, batch_size=B)
        spec = AttentionSpec(
            pattern=SinkLocal(sink=4, window=12),
            cache=policy,
        )

        # Simulate 50 decode steps
        for step in range(50):
            new_k = torch.randn(B, H, 1, D)
            new_v = torch.randn(B, H, 1, D)
            query = torch.randn(B, H, 1, D)

            cache.append(new_k, new_v)

            # Cache should never exceed budget
            assert cache.seq_len <= budget

            if cache.seq_len > 0:
                out, weights = decode_attention(query, cache, spec)
                assert out.shape == (B, H, 1, D)
                assert not torch.isnan(out).any()
