"""Tests for SparseModel wrapper."""
import pytest
import torch

from attn_engine.model import SparseModel, GenerationResult
from attn_engine.spec import AttentionSpec, Dense, SinkLocal, CachePolicy, Eviction


def test_generation_result_summary():
    r = GenerationResult(
        text="hello world",
        full_text="prompt hello world",
        prompt="prompt ",
        num_tokens=5,
        prompt_len=3,
        prefill_ms=10.0,
        decode_ms=50.0,
        tokens_per_sec=100.0,
        cache_sizes=[3, 4, 5, 6, 7],
        final_cache_size=7,
        budget=32,
    )
    s = r.summary()
    assert "5 tokens" in s
    assert "100.0" in s
    assert "7/32" in s


def test_generation_result_no_budget():
    r = GenerationResult(
        text="test", full_text="test", prompt="",
        num_tokens=1, prompt_len=0, prefill_ms=0, decode_ms=1,
        tokens_per_sec=1000, cache_sizes=[1], final_cache_size=10, budget=None,
    )
    assert "10" in r.summary()


def test_sparse_model_wrap():
    """Test wrapping a mock model."""
    class FakeConfig:
        name_or_path = "fake-model"
        num_attention_heads = 4
        num_key_value_heads = 4
        hidden_size = 128
        num_hidden_layers = 2

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = torch.nn.Linear(1, 1)  # just so parameters() works

    model = FakeModel()
    spec = AttentionSpec(
        pattern=SinkLocal(sink=4, window=8),
        cache=CachePolicy(budget=16, eviction=Eviction.RECENT, sink_protected=4),
    )

    sm = SparseModel.wrap(model, tokenizer=None, spec=spec)
    assert "fake-model" in repr(sm)
    assert "16" in repr(sm)


def test_sparse_model_repr_unbounded():
    class FakeConfig:
        name_or_path = "test"
        num_attention_heads = 2
        num_key_value_heads = 2
        hidden_size = 64
        num_hidden_layers = 1

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = FakeConfig()
            self.linear = torch.nn.Linear(1, 1)

    spec = AttentionSpec(pattern=Dense(), cache=CachePolicy(budget=None))
    sm = SparseModel.wrap(FakeModel(), tokenizer=None, spec=spec)
    assert "unbounded" in repr(sm)
