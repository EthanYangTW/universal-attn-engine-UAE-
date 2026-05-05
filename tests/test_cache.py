"""Tests for KV cache with eviction."""
import torch
import pytest
from attn_engine.spec import CachePolicy, Eviction
from attn_engine.cache import KVCache


class TestBasicAppend:
    def test_append_grows(self):
        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=4, head_dim=64, batch_size=1)
        assert cache.seq_len == 0

        k = torch.randn(1, 4, 10, 64)
        v = torch.randn(1, 4, 10, 64)
        cache.append(k, v)
        assert cache.seq_len == 10

        cache.append(torch.randn(1, 4, 5, 64), torch.randn(1, 4, 5, 64))
        assert cache.seq_len == 15

    def test_keys_values_stored(self):
        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=2, head_dim=32, batch_size=1)
        k = torch.randn(1, 2, 8, 32)
        v = torch.randn(1, 2, 8, 32)
        cache.append(k, v)
        assert torch.equal(cache.keys, k)
        assert torch.equal(cache.values, v)


class TestEvictionRecent:
    def test_evicts_oldest(self):
        policy = CachePolicy(budget=5, eviction=Eviction.RECENT)
        cache = KVCache(policy, num_heads=1, head_dim=16, batch_size=1)

        # Add 10 tokens
        k = torch.arange(10).float().view(1, 1, 10, 1).expand(1, 1, 10, 16)
        v = torch.zeros(1, 1, 10, 16)
        cache.append(k, v)

        # Should have evicted to budget=5, keeping the 5 most recent
        assert cache.seq_len == 5
        # The kept keys should be positions 5-9 (most recent)
        kept_positions = cache.keys[0, 0, :, 0].tolist()
        assert kept_positions == [5.0, 6.0, 7.0, 8.0, 9.0]

    def test_incremental_eviction(self):
        policy = CachePolicy(budget=4, eviction=Eviction.RECENT)
        cache = KVCache(policy, num_heads=1, head_dim=8, batch_size=1)

        # Add 3 (under budget)
        cache.append(torch.randn(1, 1, 3, 8), torch.randn(1, 1, 3, 8))
        assert cache.seq_len == 3

        # Add 3 more (now 6, over budget of 4)
        cache.append(torch.randn(1, 1, 3, 8), torch.randn(1, 1, 3, 8))
        assert cache.seq_len == 4


class TestEvictionHeavyHitter:
    def test_keeps_high_attention(self):
        policy = CachePolicy(budget=3, eviction=Eviction.HEAVY_HITTER)
        cache = KVCache(policy, num_heads=1, head_dim=8, batch_size=1)

        # Add 5 tokens
        k = torch.arange(5).float().view(1, 1, 5, 1).expand(1, 1, 5, 8).clone()
        v = torch.zeros(1, 1, 5, 8)

        # Fake attention weights: position 0 and 2 get lots of attention
        attn_weights = torch.zeros(1, 1, 1, 5)
        attn_weights[0, 0, 0, 0] = 0.5  # position 0 high
        attn_weights[0, 0, 0, 2] = 0.4  # position 2 high
        attn_weights[0, 0, 0, 4] = 0.1  # position 4 (most recent)

        cache.append(k, v, attn_weights=attn_weights)

        # Should keep 3: positions 0, 2 (high attention), and one recent
        assert cache.seq_len == 3
        kept = cache.keys[0, 0, :, 0].tolist()
        assert 0.0 in kept  # heavy hitter
        assert 2.0 in kept  # heavy hitter


class TestSinkProtection:
    def test_sinks_never_evicted(self):
        policy = CachePolicy(budget=4, eviction=Eviction.RECENT, sink_protected=2)
        cache = KVCache(policy, num_heads=1, head_dim=8, batch_size=1)

        # Add 8 tokens — positions 0-7
        k = torch.arange(8).float().view(1, 1, 8, 1).expand(1, 1, 8, 8).clone()
        v = torch.zeros(1, 1, 8, 8)
        cache.append(k, v)

        # Budget=4, sink_protected=2: positions 0,1 always kept + 2 most recent
        assert cache.seq_len == 4
        kept = cache.keys[0, 0, :, 0].tolist()
        assert 0.0 in kept  # protected sink
        assert 1.0 in kept  # protected sink


class TestReset:
    def test_reset_clears(self):
        policy = CachePolicy(budget=None)
        cache = KVCache(policy, num_heads=2, head_dim=16, batch_size=1)
        cache.append(torch.randn(1, 2, 10, 16), torch.randn(1, 2, 10, 16))
        assert cache.seq_len == 10
        cache.reset()
        assert cache.seq_len == 0
        assert cache.keys is None


class TestStateDict:
    def test_state_dict(self):
        policy = CachePolicy(budget=64, eviction=Eviction.HEAVY_HITTER)
        cache = KVCache(policy, num_heads=4, head_dim=32, batch_size=1)
        cache.append(torch.randn(1, 4, 20, 32), torch.randn(1, 4, 20, 32))
        state = cache.state_dict()
        assert state["seq_len"] == 20
        assert state["budget"] == 64
        assert state["eviction"] == "HEAVY_HITTER"
