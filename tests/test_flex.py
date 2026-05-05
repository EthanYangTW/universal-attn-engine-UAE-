"""Tests for FlexAttention backend."""
import pytest
import torch

from attn_engine.spec import Dense, SlidingWindow, SinkLocal, Compose
from attn_engine.flex_backend import (
    pattern_to_mask_mod,
    pattern_to_score_mod,
    HAS_FLEX,
)

# Mask mod tests — verify the boolean mask logic is correct

def test_dense_mask_mod():
    mod = pattern_to_mask_mod(Dense())
    b = torch.tensor(0)
    h = torch.tensor(0)
    assert mod(b, h, torch.tensor(5), torch.tensor(3))   # causal: q >= kv
    assert mod(b, h, torch.tensor(5), torch.tensor(5))   # q == kv
    assert not mod(b, h, torch.tensor(3), torch.tensor(5))  # future blocked


def test_sliding_window_mask_mod():
    mod = pattern_to_mask_mod(SlidingWindow(window=4))
    b = torch.tensor(0)
    h = torch.tensor(0)
    # q=10, window=4 → kv must be in [7, 10]
    assert mod(b, h, torch.tensor(10), torch.tensor(10))  # self
    assert mod(b, h, torch.tensor(10), torch.tensor(7))   # window edge
    assert not mod(b, h, torch.tensor(10), torch.tensor(6))  # outside window
    assert not mod(b, h, torch.tensor(10), torch.tensor(0))  # far away


def test_sink_local_mask_mod():
    mod = pattern_to_mask_mod(SinkLocal(sink=4, window=3))
    b = torch.tensor(0)
    h = torch.tensor(0)
    # q=20: sinks [0,3] visible, window [18,20] visible, [4,17] blocked
    assert mod(b, h, torch.tensor(20), torch.tensor(0))   # sink
    assert mod(b, h, torch.tensor(20), torch.tensor(3))   # sink edge
    assert mod(b, h, torch.tensor(20), torch.tensor(20))  # self
    assert mod(b, h, torch.tensor(20), torch.tensor(18))  # window
    assert not mod(b, h, torch.tensor(20), torch.tensor(10))  # blocked middle
    assert not mod(b, h, torch.tensor(20), torch.tensor(17))  # just outside window


def test_compose_mask_mod():
    # Union of window=2 and sink=3 should allow both
    mod = pattern_to_mask_mod(Compose(patterns=(SlidingWindow(window=2), SinkLocal(sink=3, window=1))))
    b = torch.tensor(0)
    h = torch.tensor(0)
    # q=10: window=2 gives [9,10], sink=3 gives [0,2] + [10]
    assert mod(b, h, torch.tensor(10), torch.tensor(0))   # sink from second pattern
    assert mod(b, h, torch.tensor(10), torch.tensor(10))  # self (both)
    assert mod(b, h, torch.tensor(10), torch.tensor(9))   # window from first pattern
    assert not mod(b, h, torch.tensor(10), torch.tensor(5))  # neither


def test_score_mod_dense():
    mod = pattern_to_score_mod(Dense())
    score = torch.tensor(1.5)
    b = torch.tensor(0)
    h = torch.tensor(0)
    result = mod(score, b, h, torch.tensor(5), torch.tensor(3))
    assert result == score  # causal: pass through
    result = mod(score, b, h, torch.tensor(3), torch.tensor(5))
    assert result == float("-inf")  # future: block


def test_score_mod_sink_local():
    mod = pattern_to_score_mod(SinkLocal(sink=4, window=3))
    score = torch.tensor(2.0)
    b = torch.tensor(0)
    h = torch.tensor(0)
    # Sink position — should pass through
    result = mod(score, b, h, torch.tensor(20), torch.tensor(2))
    assert result == score
    # Blocked position
    result = mod(score, b, h, torch.tensor(20), torch.tensor(10))
    assert result == float("-inf")


@pytest.mark.skipif(not HAS_FLEX, reason="FlexAttention not available")
def test_flex_engine_smoke():
    from attn_engine.flex_backend import FlexEngine
    from attn_engine.spec import AttentionSpec

    spec = AttentionSpec(pattern=SinkLocal(sink=4, window=8))
    engine = FlexEngine.from_spec(
        spec, seq_len=32, batch_size=1, num_heads=2, device="cpu",
    )
    assert engine.seq_len == 32

    q = torch.randn(1, 2, 32, 64)
    k = torch.randn(1, 2, 32, 64)
    v = torch.randn(1, 2, 32, 64)
    out = engine.forward(q, k, v)
    assert out.shape == (1, 2, 32, 64)
    assert not torch.isnan(out).any()
