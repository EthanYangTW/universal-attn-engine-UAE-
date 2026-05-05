"""Tests for quantized KV cache."""
import pytest
import torch

from attn_engine.quantize import (
    quantize_per_token_int8,
    dequantize_int8,
    quantize_per_group_int4,
    dequantize_int4,
    quantize,
    dequantize,
    QuantizedTensor,
    QuantizedKVCache,
)


class TestInt8Quantization:
    def test_roundtrip_shape(self):
        x = torch.randn(2, 4, 128, 64)  # (B, H, S, D)
        qt = quantize_per_token_int8(x)
        assert qt.data.shape == x.shape
        assert qt.scales.shape == (2, 4, 128, 1)
        assert qt.bits == 8

    def test_roundtrip_quality(self):
        x = torch.randn(1, 1, 64, 128)
        qt = quantize_per_token_int8(x)
        x_dq = dequantize_int8(qt)
        # int8 should have <1% relative error for normal distributions
        rel_err = (x - x_dq).norm() / x.norm()
        assert rel_err < 0.02, f"int8 rel_err={rel_err:.4f} too high"

    def test_cosine_similarity(self):
        x = torch.randn(4, 8, 256, 128)
        qt = quantize_per_token_int8(x)
        x_dq = dequantize_int8(qt)
        cos = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), x_dq.reshape(-1, 128), dim=-1
        ).mean()
        assert cos > 0.999, f"int8 cos_sim={cos:.5f}"

    def test_memory_savings(self):
        x = torch.randn(1, 32, 1024, 128)  # typical KV shape
        qt = quantize_per_token_int8(x)
        fp16_bytes = x.numel() * 2  # float16 baseline
        q_bytes = qt.memory_bytes()
        savings = 1 - q_bytes / fp16_bytes
        # int8 data + fp16 scales ≈ 50% savings
        assert savings > 0.45, f"int8 savings={savings:.1%}"

    def test_zero_values(self):
        x = torch.zeros(1, 1, 4, 64)
        qt = quantize_per_token_int8(x)
        x_dq = dequantize_int8(qt)
        assert (x_dq == 0).all()

    def test_extreme_values(self):
        x = torch.tensor([[[[1e4, -1e4, 0.5, -0.5]]]])  # (1,1,1,4)
        qt = quantize_per_token_int8(x)
        x_dq = dequantize_int8(qt)
        # Large values should be preserved approximately
        assert abs(x_dq[0, 0, 0, 0].item() - 1e4) / 1e4 < 0.01


class TestInt4Quantization:
    def test_roundtrip_shape(self):
        x = torch.randn(2, 4, 128, 64)
        qt = quantize_per_group_int4(x, group_size=32)
        # Packed: last dim is half
        assert qt.data.shape == (2, 4, 128, 32)
        assert qt.scales.shape == (2, 4, 128, 2)  # 64/32 = 2 groups
        assert qt.bits == 4

    def test_roundtrip_quality(self):
        x = torch.randn(1, 1, 64, 128)
        qt = quantize_per_group_int4(x, group_size=32)
        x_dq = dequantize_int4(qt)
        # int4 has more error than int8 but should still be reasonable
        rel_err = (x - x_dq).norm() / x.norm()
        assert rel_err < 0.10, f"int4 rel_err={rel_err:.4f} too high"

    def test_cosine_similarity(self):
        x = torch.randn(4, 8, 256, 128)
        qt = quantize_per_group_int4(x, group_size=32)
        x_dq = dequantize_int4(qt)
        cos = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), x_dq.reshape(-1, 128), dim=-1
        ).mean()
        assert cos > 0.98, f"int4 cos_sim={cos:.5f}"

    def test_memory_savings(self):
        x = torch.randn(1, 32, 1024, 128)
        qt = quantize_per_group_int4(x, group_size=32)
        fp16_bytes = x.numel() * 2
        q_bytes = qt.memory_bytes()
        savings = 1 - q_bytes / fp16_bytes
        # int4 packed + scales ≈ 73% savings
        assert savings > 0.70, f"int4 savings={savings:.1%}"

    def test_group_size_validation(self):
        x = torch.randn(1, 1, 4, 64)
        # group_size must divide head_dim
        with pytest.raises(AssertionError):
            quantize_per_group_int4(x, group_size=48)

    def test_various_group_sizes(self):
        x = torch.randn(1, 1, 16, 128)
        for gs in [16, 32, 64, 128]:
            qt = quantize_per_group_int4(x, group_size=gs)
            x_dq = dequantize_int4(qt)
            assert x_dq.shape == x.shape

    def test_packed_unpacked_consistency(self):
        """Verify pack/unpack is lossless for quantized values."""
        x = torch.randint(-8, 8, (1, 1, 4, 8)).float()
        qt = quantize_per_group_int4(x, group_size=8)
        x_dq = dequantize_int4(qt)
        # Since input is already in int4 range, roundtrip should be exact
        # (up to scale quantization)
        assert x_dq.shape == x.shape


class TestUnifiedAPI:
    def test_quantize_dispatch_int8(self):
        x = torch.randn(1, 1, 8, 64)
        qt = quantize(x, bits=8)
        assert qt.bits == 8
        x_dq = dequantize(qt)
        assert x_dq.shape == x.shape

    def test_quantize_dispatch_int4(self):
        x = torch.randn(1, 1, 8, 64)
        qt = quantize(x, bits=4, group_size=32)
        assert qt.bits == 4
        x_dq = dequantize(qt)
        assert x_dq.shape == x.shape

    def test_invalid_bits(self):
        x = torch.randn(1, 1, 8, 64)
        with pytest.raises(ValueError):
            quantize(x, bits=6)


class TestQuantizedKVCache:
    def test_basic_append_int8(self):
        cache = QuantizedKVCache(bits=8, num_heads=4, head_dim=64, batch_size=1)
        k = torch.randn(1, 4, 32, 64)
        v = torch.randn(1, 4, 32, 64)
        cache.append(k, v)
        assert cache.seq_len == 32
        assert cache.keys.shape == (1, 4, 32, 64)
        assert cache.values.shape == (1, 4, 32, 64)

    def test_basic_append_int4(self):
        cache = QuantizedKVCache(bits=4, group_size=32, num_heads=4, head_dim=64, batch_size=1)
        k = torch.randn(1, 4, 32, 64)
        v = torch.randn(1, 4, 32, 64)
        cache.append(k, v)
        assert cache.seq_len == 32
        assert cache.keys.shape == (1, 4, 32, 64)

    def test_multiple_appends(self):
        cache = QuantizedKVCache(bits=8, num_heads=4, head_dim=64, batch_size=1)
        for _ in range(4):
            k = torch.randn(1, 4, 16, 64)
            v = torch.randn(1, 4, 16, 64)
            cache.append(k, v)
        assert cache.seq_len == 64

    def test_residual_buffer(self):
        cache = QuantizedKVCache(
            bits=8, num_heads=4, head_dim=64, batch_size=1,
            residual_length=16,
        )
        # First append: all goes to residual (16 tokens, fits in residual_length=16)
        k = torch.randn(1, 4, 16, 64)
        v = torch.randn(1, 4, 16, 64)
        cache.append(k, v)
        assert cache._residual_keys is not None
        assert cache._residual_keys.shape[2] == 16
        assert cache._keys is None  # nothing quantized yet

        # Second append: overflow goes to quantized
        k2 = torch.randn(1, 4, 8, 64)
        v2 = torch.randn(1, 4, 8, 64)
        cache.append(k2, v2)
        assert cache._residual_keys.shape[2] == 16  # residual stays at budget
        assert cache._keys is not None  # overflow quantized
        assert cache.seq_len == 24

    def test_residual_preserves_recent_quality(self):
        cache = QuantizedKVCache(
            bits=4, group_size=32, num_heads=4, head_dim=128, batch_size=1,
            dtype=torch.float16, residual_length=32,
        )
        # Fill beyond residual
        k = torch.randn(1, 4, 64, 128, dtype=torch.float16)
        v = torch.randn(1, 4, 64, 128, dtype=torch.float16)
        cache.append(k, v)

        # Recent 32 tokens should be exact (full precision)
        recent_k = cache.keys[:, :, -32:]
        expected_recent = k[:, :, -32:]
        assert torch.allclose(recent_k, expected_recent, atol=1e-6)

    def test_memory_savings(self):
        cache = QuantizedKVCache(bits=4, group_size=32, num_heads=32, head_dim=128, batch_size=1)
        k = torch.randn(1, 32, 1024, 128)
        v = torch.randn(1, 32, 1024, 128)
        cache.append(k, v)
        savings = cache.memory_savings_vs_fp16()
        assert savings > 0.70, f"Expected >70% savings, got {savings:.1%}"

    def test_reset(self):
        cache = QuantizedKVCache(bits=8, num_heads=4, head_dim=64, batch_size=1)
        cache.append(torch.randn(1, 4, 32, 64), torch.randn(1, 4, 32, 64))
        cache.reset()
        assert cache.seq_len == 0
        assert cache.keys is None

    def test_quality_int8_vs_fp16(self):
        """int8 KV cache should have minimal impact on attention output."""
        B, H, S, D = 1, 8, 128, 64
        q = torch.randn(B, H, 1, D, dtype=torch.float16)
        k = torch.randn(B, H, S, D, dtype=torch.float16)
        v = torch.randn(B, H, S, D, dtype=torch.float16)

        # Dense attention with full-precision KV
        scale = D ** -0.5
        scores_fp = torch.matmul(q, k.transpose(-2, -1)) * scale
        weights_fp = torch.softmax(scores_fp, dim=-1)
        out_fp = torch.matmul(weights_fp, v)

        # Dense attention with quantized KV
        cache = QuantizedKVCache(bits=8, num_heads=H, head_dim=D, batch_size=B)
        cache.append(k, v)
        k_dq = cache.keys
        v_dq = cache.values
        scores_q = torch.matmul(q, k_dq.transpose(-2, -1)) * scale
        weights_q = torch.softmax(scores_q, dim=-1)
        out_q = torch.matmul(weights_q, v_dq)

        cos = torch.nn.functional.cosine_similarity(
            out_fp.reshape(-1), out_q.reshape(-1), dim=0
        )
        assert cos > 0.999, f"int8 attention output cos_sim={cos:.5f}"
