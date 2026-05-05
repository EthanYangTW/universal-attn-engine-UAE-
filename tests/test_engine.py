"""Tests for the Engine — end-to-end correctness."""
import torch
import pytest
from attn_engine import (
    AttentionSpec,
    Dense,
    SinkLocal,
    SlidingWindow,
    Compose,
    Engine,
)


def reference_attention(q, k, v, is_causal=True):
    """Dense causal attention via SDPA."""
    if q.dim() == 3:
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        return out.squeeze(1)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


class TestEngineDense:
    def test_matches_sdpa(self):
        torch.manual_seed(42)
        BH, N, D = 4, 128, 64
        q = torch.randn(BH, N, D)
        k = torch.randn(BH, N, D)
        v = torch.randn(BH, N, D)

        engine = Engine.from_pattern(Dense(), seq_len=N, device="cpu")
        out = engine.forward(q, k, v)
        ref = reference_attention(q, k, v, is_causal=True)

        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-5)

    def test_4d_input(self):
        torch.manual_seed(42)
        B, H, N, D = 2, 4, 64, 32
        q = torch.randn(B, H, N, D)
        k = torch.randn(B, H, N, D)
        v = torch.randn(B, H, N, D)

        engine = Engine.from_pattern(Dense(), seq_len=N, device="cpu")
        out = engine.forward(q, k, v)
        ref = reference_attention(q, k, v, is_causal=True)

        assert out.shape == (B, H, N, D)
        assert torch.allclose(out, ref, atol=1e-5)


class TestEngineSparse:
    def test_sink_local_subset_of_dense(self):
        """Sparse engine output should differ from dense (it's attending to fewer tokens)."""
        torch.manual_seed(42)
        BH, N, D = 4, 256, 64
        q = torch.randn(BH, N, D)
        k = torch.randn(BH, N, D)
        v = torch.randn(BH, N, D)

        engine_dense = Engine.from_pattern(Dense(), seq_len=N, device="cpu")
        engine_sparse = Engine.from_pattern(SinkLocal(sink=16, window=32), seq_len=N, device="cpu")

        out_dense = engine_dense.forward(q, k, v)
        out_sparse = engine_sparse.forward(q, k, v)

        # Should NOT be identical (sparse skips tokens)
        assert not torch.allclose(out_dense, out_sparse, atol=1e-4)
        # But early positions (within sink+window) should match
        # Position 0-15 only see themselves (causal), so output should be close
        assert torch.allclose(out_dense[:, :16], out_sparse[:, :16], atol=1e-5)

    def test_correctness_against_mask(self):
        """Engine output should match manually masked SDPA."""
        torch.manual_seed(42)
        BH, N, D = 2, 128, 64
        q = torch.randn(BH, N, D)
        k = torch.randn(BH, N, D)
        v = torch.randn(BH, N, D)

        pattern = SinkLocal(sink=8, window=16)
        engine = Engine.from_pattern(pattern, seq_len=N, device="cpu", backend="eager")
        out = engine.forward(q, k, v)

        # Manual reference with explicit mask
        spec = AttentionSpec(pattern=pattern)
        mask = spec.to_mask(seq_len=N)
        q4 = q.unsqueeze(1)
        k4 = k.unsqueeze(1)
        v4 = v.unsqueeze(1)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q4, k4, v4, attn_mask=mask.unsqueeze(0).unsqueeze(0)
        ).squeeze(1)

        assert torch.allclose(out, ref, atol=1e-5)


class TestEngineRepr:
    def test_repr(self):
        engine = Engine.from_pattern(SinkLocal(sink=32, window=128), seq_len=512, device="cpu")
        r = repr(engine)
        assert "eager" in r
        assert "sparsity" in r


class TestEnginePhase:
    def test_phase_aware(self):
        spec = AttentionSpec(
            pattern=Dense(),
            decode_pattern=SinkLocal(sink=16, window=32),
        )
        engine_prefill = Engine.from_spec(spec, seq_len=256, phase="prefill", device="cpu")
        engine_decode = Engine.from_spec(spec, seq_len=256, phase="decode", device="cpu")

        assert engine_prefill.compiled.sparsity == 0.0
        assert engine_decode.compiled.sparsity > 0
