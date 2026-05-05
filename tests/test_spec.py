"""Tests for AttentionSpec DSL — validate mask generation correctness."""
import torch
import pytest
from attn_engine.spec import (
    AttentionSpec,
    Dense,
    SlidingWindow,
    SinkLocal,
    BlockSparse,
    Compose,
    CachePolicy,
    Eviction,
    DynamicRouting,
    sink_local_spec,
    dynamic_routing_spec,
)


def is_causal(mask: torch.Tensor) -> bool:
    """Check upper triangle is all -inf."""
    L = mask.shape[0]
    upper = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    return (mask[upper] == float("-inf")).all()


class TestDense:
    def test_causal(self):
        spec = AttentionSpec(pattern=Dense())
        mask = spec.to_mask(seq_len=128)
        assert mask.shape == (128, 128)
        assert is_causal(mask)
        # Lower triangle + diagonal should be 0
        lower = torch.tril(torch.ones(128, 128, dtype=torch.bool))
        assert (mask[lower] == 0).all()


class TestSlidingWindow:
    def test_basic(self):
        spec = AttentionSpec(pattern=SlidingWindow(window=4))
        mask = spec.to_mask(seq_len=8)
        assert is_causal(mask)
        # Position 7 should see positions 4,5,6,7 (window=4)
        assert mask[7, 4] == 0
        assert mask[7, 3] == float("-inf")

    def test_first_positions_see_everything_causal(self):
        spec = AttentionSpec(pattern=SlidingWindow(window=4))
        mask = spec.to_mask(seq_len=8)
        # Position 2 should see 0,1,2 (all within window)
        assert mask[2, 0] == 0
        assert mask[2, 1] == 0
        assert mask[2, 2] == 0


class TestSinkLocal:
    def test_basic(self):
        spec = AttentionSpec(pattern=SinkLocal(sink=2, window=3))
        mask = spec.to_mask(seq_len=8)
        assert is_causal(mask)
        # Position 6: sees sinks [0,1], local [4,5,6], NOT [2,3]
        assert mask[6, 0] == 0   # sink
        assert mask[6, 1] == 0   # sink
        assert mask[6, 2] == float("-inf")  # gap
        assert mask[6, 3] == float("-inf")  # gap
        assert mask[6, 4] == 0   # local
        assert mask[6, 5] == 0   # local
        assert mask[6, 6] == 0   # local (self)

    def test_matches_existing_implementation(self):
        """Verify our mask matches the pattern from sink_lossless.py."""
        L, S, W = 32, 4, 8
        spec = AttentionSpec(pattern=SinkLocal(sink=S, window=W))
        mask = spec.to_mask(seq_len=L)

        # Build reference (from sink_lossless.py logic)
        ref = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)
        i = torch.arange(L).unsqueeze(1)
        j = torch.arange(L).unsqueeze(0)
        out_of_range = (j < (i - W + 1)) & (j >= S)
        ref = ref.masked_fill(out_of_range, float("-inf"))

        assert torch.equal(mask, ref)


class TestCompose:
    def test_union_of_patterns(self):
        # Compose sink+local with a sliding window — union should be more permissive
        sink = SinkLocal(sink=4, window=4)
        window = SlidingWindow(window=8)
        composed = Compose(patterns=(sink, window))
        spec = AttentionSpec(pattern=composed)
        mask = spec.to_mask(seq_len=16)
        assert is_causal(mask)

        # Position 10: sink allows [0-3], window allows [3-10], local allows [7-10]
        # Union: [0-3] + [3-10] = [0-10]
        for j in range(11):
            assert mask[10, j] == 0, f"pos 10 should see pos {j}"

    def test_validation(self):
        with pytest.raises(ValueError):
            Compose(patterns=(Dense(),))  # needs at least 2


class TestPhaseAware:
    def test_different_phases(self):
        spec = AttentionSpec(
            pattern=Dense(),
            prefill_pattern=Dense(),
            decode_pattern=SinkLocal(sink=4, window=8),
        )
        prefill_mask = spec.to_mask(seq_len=32, phase="prefill")
        decode_mask = spec.to_mask(seq_len=32, phase="decode")
        # Prefill is dense, decode is sparse — decode should have more -infs
        assert (decode_mask == float("-inf")).sum() > (prefill_mask == float("-inf")).sum()


class TestLayerMap:
    def test_per_layer_override(self):
        spec = AttentionSpec(
            pattern=Dense(),
            layer_map={0: SinkLocal(sink=4, window=4)},
        )
        # Layer 0 uses sparse
        mask_l0 = spec.to_mask(seq_len=16, layer=0)
        # Layer 1 uses dense (default)
        mask_l1 = spec.to_mask(seq_len=16, layer=1)
        assert (mask_l0 == float("-inf")).sum() > (mask_l1 == float("-inf")).sum()


class TestCachePolicy:
    def test_custom_eviction_requires_fn(self):
        with pytest.raises(ValueError):
            CachePolicy(eviction=Eviction.CUSTOM)

    def test_custom_eviction_with_fn(self):
        policy = CachePolicy(
            budget=512,
            eviction=Eviction.CUSTOM,
            score_fn=lambda weights, age: weights.sum(-1),
        )
        assert policy.budget == 512


class TestDynamicRouting:
    def test_fallback_mask(self):
        spec = AttentionSpec(
            pattern=DynamicRouting(top_k=8, fallback=SinkLocal(sink=4, window=8))
        )
        # Static mask should be the fallback
        mask = spec.to_mask(seq_len=32)
        ref_spec = AttentionSpec(pattern=SinkLocal(sink=4, window=8))
        ref_mask = ref_spec.to_mask(seq_len=32)
        assert torch.equal(mask, ref_mask)


class TestConvenienceConstructors:
    def test_sink_local_spec(self):
        spec = sink_local_spec(sink=16, window=256, budget=512)
        assert isinstance(spec.pattern, SinkLocal)
        assert spec.cache.budget == 512
        assert spec.cache.sink_protected == 16

    def test_dynamic_routing_spec(self):
        spec = dynamic_routing_spec(top_k=8, sink=16, window=128)
        assert isinstance(spec.pattern, DynamicRouting)
        assert spec.pattern.top_k == 8


class TestValidation:
    def test_sliding_window_positive(self):
        with pytest.raises(ValueError):
            SlidingWindow(window=0)

    def test_block_sparse_power_of_2(self):
        with pytest.raises(ValueError):
            BlockSparse(block_size=65)

    def test_dynamic_routing_top_k_positive(self):
        with pytest.raises(ValueError):
            DynamicRouting(top_k=0)
