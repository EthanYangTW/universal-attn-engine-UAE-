"""Tests for the compiler — spec → block indices."""
import torch
import pytest
from attn_engine import (
    AttentionSpec,
    Dense,
    SlidingWindow,
    SinkLocal,
    Compose,
    DynamicRouting,
    compile_spec,
    compile_pattern,
)


class TestCompileDense:
    def test_full_causal_blocks(self):
        compiled = compile_pattern(Dense(), seq_len=256, block_size=64)
        # 4 query blocks; block 0 has 1 kv block, block 3 has 4
        assert compiled.block_idx.shape[0] == 4
        assert compiled.num_blocks[0] == 1
        assert compiled.num_blocks[3] == 4
        assert compiled.sparsity == 0.0

    def test_summary(self):
        compiled = compile_pattern(Dense(), seq_len=512, block_size=64)
        s = compiled.summary()
        assert "sparsity=0.0%" in s


class TestCompileSlidingWindow:
    def test_sparsity_increases_with_length(self):
        c1 = compile_pattern(SlidingWindow(window=128), seq_len=256, block_size=64)
        c2 = compile_pattern(SlidingWindow(window=128), seq_len=1024, block_size=64)
        assert c2.sparsity > c1.sparsity

    def test_window_respected(self):
        compiled = compile_pattern(SlidingWindow(window=64), seq_len=512, block_size=64)
        # Last query block (qb=7) should only see ~1-2 blocks (its own + maybe one back)
        n_active = compiled.num_blocks[-1].item()
        assert n_active <= 2


class TestCompileSinkLocal:
    def test_basic_structure(self):
        compiled = compile_pattern(SinkLocal(sink=64, window=128), seq_len=1024, block_size=64)
        assert compiled.sparsity > 0
        # First query block always has just 1 active block (itself, which is also the sink)
        assert compiled.num_blocks[0] == 1

    def test_sink_always_included(self):
        compiled = compile_pattern(SinkLocal(sink=64, window=64), seq_len=512, block_size=64)
        # For all query blocks, block 0 (the sink) should be in the active set
        for qb in range(compiled.block_idx.shape[0]):
            active = compiled.block_idx[qb, :compiled.num_blocks[qb]].tolist()
            assert 0 in active, f"Query block {qb} missing sink block"

    def test_matches_old_build_block_indices(self):
        """Verify we match the block indices from sparse_attn_kernel.py."""
        S, W = 32, 512
        seq_len = 2048
        block_size = 64
        compiled = compile_pattern(SinkLocal(sink=S, window=W), seq_len=seq_len, block_size=block_size)

        # Manually compute expected (same logic as sparse_attn_kernel.py without tail)
        n_blocks = (seq_len + block_size - 1) // block_size
        n_sink_blocks = (S + block_size - 1) // block_size

        for qb in range(n_blocks):
            q_start = qb * block_size
            expected = set()
            for kb in range(min(n_sink_blocks, qb + 1)):
                expected.add(kb)
            local_start = max(0, q_start - W + 1)
            local_start_block = local_start // block_size
            for kb in range(local_start_block, qb + 1):
                expected.add(kb)

            actual = set(compiled.block_idx[qb, :compiled.num_blocks[qb]].tolist())
            assert actual == expected, f"Mismatch at query block {qb}"

    def test_sparsity_value(self):
        compiled = compile_pattern(SinkLocal(sink=32, window=512), seq_len=4096, block_size=64)
        # At 4096 with sink=32 + window=512, should have meaningful sparsity
        assert compiled.sparsity > 0.5


class TestCompileCompose:
    def test_union_more_blocks_than_either(self):
        c_sink = compile_pattern(SinkLocal(sink=64, window=64), seq_len=512, block_size=64)
        c_window = compile_pattern(SlidingWindow(window=128), seq_len=512, block_size=64)
        c_composed = compile_pattern(
            Compose(patterns=(SinkLocal(sink=64, window=64), SlidingWindow(window=128))),
            seq_len=512,
            block_size=64,
        )
        # Composed should have <= sparsity than either individual pattern
        assert c_composed.sparsity <= c_sink.sparsity
        assert c_composed.sparsity <= c_window.sparsity


class TestCompileDynamicRouting:
    def test_uses_fallback(self):
        fallback = SinkLocal(sink=32, window=256)
        routing = DynamicRouting(top_k=8, fallback=fallback)
        c_routing = compile_pattern(routing, seq_len=1024, block_size=64)
        c_fallback = compile_pattern(fallback, seq_len=1024, block_size=64)
        # Static schedule should match fallback
        assert torch.equal(c_routing.block_idx, c_fallback.block_idx)
        assert torch.equal(c_routing.num_blocks, c_fallback.num_blocks)


class TestCompileSpec:
    def test_phase_dispatch(self):
        spec = AttentionSpec(
            pattern=Dense(),
            decode_pattern=SinkLocal(sink=32, window=128),
        )
        c_prefill = compile_spec(spec, seq_len=512, phase="prefill")
        c_decode = compile_spec(spec, seq_len=512, phase="decode")
        assert c_prefill.sparsity == 0.0
        assert c_decode.sparsity > 0

    def test_layer_dispatch(self):
        spec = AttentionSpec(
            pattern=Dense(),
            layer_map={0: SinkLocal(sink=32, window=64)},
        )
        c_l0 = compile_spec(spec, seq_len=512, layer=0)
        c_l1 = compile_spec(spec, seq_len=512, layer=1)
        assert c_l0.sparsity > 0
        assert c_l1.sparsity == 0.0

    def test_to_device(self):
        compiled = compile_pattern(SinkLocal(sink=32, window=128), seq_len=256, block_size=64)
        moved = compiled.to("cpu")
        assert moved.block_idx.device.type == "cpu"


class TestBlockIndicesCorrectness:
    def test_compiled_blocks_match_mask(self):
        """Block indices should select exactly the same positions as the mask."""
        pattern = SinkLocal(sink=32, window=128)
        seq_len = 512
        block_size = 64

        # Get mask
        spec = AttentionSpec(pattern=pattern)
        mask = spec.to_mask(seq_len=seq_len)

        # Get compiled blocks
        compiled = compile_pattern(pattern, seq_len=seq_len, block_size=block_size)

        # For each query block, verify that ALL non-masked positions fall within active KV blocks
        n_blocks = (seq_len + block_size - 1) // block_size
        for qb in range(n_blocks):
            qs = qb * block_size
            qe = min(qs + block_size, seq_len)
            active_kv_blocks = set(compiled.block_idx[qb, :compiled.num_blocks[qb]].tolist())

            for qi in range(qs, qe):
                for ki in range(qi + 1):  # causal
                    if mask[qi, ki] == 0:  # visible
                        kb = ki // block_size
                        assert kb in active_kv_blocks, (
                            f"Position ({qi},{ki}) is visible in mask but "
                            f"block {kb} not in active set for query block {qb}"
                        )
