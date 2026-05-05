"""vLLM Attention Backend plugin for the Universal Attention Engine.

Uses FlashInfer kernels with sparse page tables for sink+local attention.
During decode: only loads pages containing sink tokens + local window tokens.
During prefill: full causal (lossless) when short, sparse mask when long.

Usage:
    from attn_engine.vllm_backend import register, configure
    configure(sink=64, window=512)
    register()
    # Then: vllm serve model --attention-backend CUSTOM

Requires: vllm >= 0.20.0
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, ClassVar
import math
import torch
import torch.nn.functional as F

try:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
    )
    HAS_FLASHINFER = True
except ImportError:
    HAS_FLASHINFER = False

try:
    from vllm.v1.attention.backend import (
        AttentionBackend,
        AttentionImpl,
        AttentionLayer,
        AttentionMetadata,
        AttentionMetadataBuilder,
        AttentionType,
        CommonAttentionMetadata,
        AttentionCGSupport,
        MultipleOf,
    )
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import AttentionSpec as KVCacheSpec
    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False
    AttentionBackend = object
    AttentionImpl = object
    AttentionMetadataBuilder = object


_DEFAULT_SINK = 64
_DEFAULT_WINDOW = 512


@dataclass
class AttnEngineMetadata:
    """Metadata for sparse attention backend."""
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    sink: int = _DEFAULT_SINK
    window: int = _DEFAULT_WINDOW

    @property
    def is_prefill(self) -> bool:
        return self.max_query_len > 1


if HAS_VLLM:

    class AttnEngineMetadataBuilder(AttentionMetadataBuilder):
        _cudagraph_support: ClassVar[AttentionCGSupport] = (
            AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        )

        def __init__(
            self,
            kv_cache_spec: "KVCacheSpec",
            layer_names: list[str],
            vllm_config: "VllmConfig",
            device: torch.device,
        ):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self.block_size = kv_cache_spec.block_size
            self.sink = _DEFAULT_SINK
            self.window = _DEFAULT_WINDOW

        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> AttnEngineMetadata:
            cam = common_attn_metadata
            return AttnEngineMetadata(
                num_actual_tokens=cam.num_actual_tokens,
                max_query_len=cam.max_query_len,
                max_seq_len=cam.max_seq_len,
                query_start_loc=cam.query_start_loc,
                seq_lens=cam.seq_lens,
                block_table=cam.block_table_tensor,
                slot_mapping=cam.slot_mapping,
                sink=self.sink,
                window=self.window,
            )

    class AttnEngineBackend(AttentionBackend):
        """Universal Attention Engine backend — FlashInfer with sparse page tables."""

        supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
        forward_includes_kv_cache_update: bool = False

        @staticmethod
        def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
            return [MultipleOf(1)]

        @staticmethod
        def get_name() -> str:
            return "CUSTOM"

        @staticmethod
        def get_impl_cls() -> type["AttnEngineImpl"]:
            return AttnEngineImpl

        @staticmethod
        def get_builder_cls() -> type["AttnEngineMetadataBuilder"]:
            return AttnEngineMetadataBuilder

        @staticmethod
        def get_kv_cache_shape(
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str = "auto",
        ) -> tuple[int, ...]:
            return (num_blocks, 2, block_size, num_kv_heads, head_size)

        @classmethod
        def supports_sink(cls) -> bool:
            return True

    class AttnEngineImpl(AttentionImpl):
        """Sparse attention using FlashInfer with sparse page selection."""

        def __init__(
            self,
            num_heads: int,
            head_size: int,
            scale: float,
            num_kv_heads: int,
            alibi_slopes: list[float] | None,
            sliding_window: int | None,
            kv_cache_dtype: str,
            logits_soft_cap: float | None = None,
            attn_type: str = "decoder",
            kv_sharing_target_layer_name: str | None = None,
            **kwargs,
        ) -> None:
            self.num_heads = num_heads
            self.head_size = head_size
            self.scale = float(scale)
            self.num_kv_heads = num_kv_heads
            self.num_kv_groups = num_heads // num_kv_heads
            self.sliding_window = sliding_window
            self.kv_cache_dtype = kv_cache_dtype
            self.sink = _DEFAULT_SINK
            self.window = sliding_window or _DEFAULT_WINDOW

            # FlashInfer decode wrapper (lazy init on first use)
            self._decode_wrapper = None
            self._workspace = None
            self._use_flashinfer = HAS_FLASHINFER

        def _get_decode_wrapper(self, device):
            if self._decode_wrapper is None:
                self._workspace = torch.zeros(
                    128 * 1024 * 1024, dtype=torch.uint8, device=device
                )
                self._decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(
                    self._workspace, kv_layout="NHD", use_tensor_cores=True
                )
            return self._decode_wrapper

        def do_kv_cache_update(
            self,
            layer: AttentionLayer,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
        ):
            """Write K/V into paged cache."""
            key_cache, value_cache = kv_cache.unbind(1)
            block_size = key_cache.shape[1]
            block_indices = slot_mapping // block_size
            block_offsets = slot_mapping % block_size
            key_cache[block_indices, block_offsets] = key
            value_cache[block_indices, block_offsets] = value

        def forward(
            self,
            layer: AttentionLayer,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: AttnEngineMetadata,
            output: torch.Tensor,
            output_scale: torch.Tensor | None = None,
            output_block_scale: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if attn_metadata is None:
                return output.fill_(0)

            num_actual_tokens = attn_metadata.num_actual_tokens

            if attn_metadata.is_prefill:
                return self._prefill(
                    query[:num_actual_tokens],
                    key[:num_actual_tokens],
                    value[:num_actual_tokens],
                    kv_cache, attn_metadata,
                    output[:num_actual_tokens],
                )
            elif self._use_flashinfer:
                return self._decode_flashinfer(
                    query[:num_actual_tokens],
                    kv_cache, attn_metadata,
                    output[:num_actual_tokens],
                )
            else:
                return self._decode_eager(
                    query[:num_actual_tokens],
                    kv_cache, attn_metadata,
                    output[:num_actual_tokens],
                )

        def _prefill(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            metadata: AttnEngineMetadata,
            output: torch.Tensor,
        ) -> torch.Tensor:
            """Prefill: full causal when short (lossless), sparse when long."""
            num_tokens = query.shape[0]
            q = query.view(num_tokens, self.num_heads, self.head_size)
            k = key.view(num_tokens, self.num_kv_heads, self.head_size)
            v = value.view(num_tokens, self.num_kv_heads, self.head_size)
            out_3d = output.view(num_tokens, self.num_heads, self.head_size)

            num_reqs = metadata.seq_lens.shape[0]
            q_start = 0

            for i in range(num_reqs):
                if i + 1 < metadata.query_start_loc.shape[0]:
                    q_len = (metadata.query_start_loc[i + 1] - metadata.query_start_loc[i]).item()
                else:
                    q_len = num_tokens - q_start

                q_seq = q[q_start:q_start + q_len]
                k_seq = k[q_start:q_start + q_len]
                v_seq = v[q_start:q_start + q_len]

                if self.num_kv_groups > 1:
                    k_seq = k_seq.repeat_interleave(self.num_kv_groups, dim=1)
                    v_seq = v_seq.repeat_interleave(self.num_kv_groups, dim=1)

                # (seq, H, D) → (H, seq, D) for SDPA
                q_t = q_seq.transpose(0, 1).unsqueeze(0)
                k_t = k_seq.transpose(0, 1).unsqueeze(0)
                v_t = v_seq.transpose(0, 1).unsqueeze(0)

                if q_len <= self.sink + self.window:
                    # Short sequence: full causal = lossless (dense parity)
                    out_seq = F.scaled_dot_product_attention(
                        q_t, k_t, v_t, is_causal=True, scale=self.scale
                    )
                else:
                    # Long sequence: sink+local sparse mask
                    mask = _build_sink_local_mask(
                        q_len, self.sink, self.window, query.device, query.dtype
                    )
                    out_seq = F.scaled_dot_product_attention(
                        q_t, k_t, v_t, attn_mask=mask, scale=self.scale
                    )

                # (1, H, seq, D) → (seq, H, D)
                out_3d[q_start:q_start + q_len] = out_seq.squeeze(0).transpose(0, 1)
                q_start += q_len

            return output

        def _decode_flashinfer(
            self,
            query: torch.Tensor,
            kv_cache: torch.Tensor,
            metadata: AttnEngineMetadata,
            output: torch.Tensor,
        ) -> torch.Tensor:
            """Decode using FlashInfer with sparse page tables."""
            num_tokens = query.shape[0]
            q = query.view(num_tokens, self.num_heads, self.head_size)
            out_3d = output.view(num_tokens, self.num_heads, self.head_size)

            # kv_cache: (num_blocks, 2, block_size, num_kv_heads, head_size)
            block_size = kv_cache.shape[2]
            num_reqs = metadata.seq_lens.shape[0]

            # Build sparse page table: only include sink + local window pages
            sparse_indices, sparse_indptr, sparse_last_page_lens = (
                _build_sparse_page_table(
                    metadata.block_table,
                    metadata.seq_lens,
                    block_size,
                    self.sink,
                    self.window,
                )
            )

            wrapper = self._get_decode_wrapper(query.device)
            wrapper.plan(
                indptr=sparse_indptr,
                indices=sparse_indices,
                last_page_len=sparse_last_page_lens,
                num_qo_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_size,
                page_size=block_size,
                data_type=kv_cache.dtype,
                q_data_type=query.dtype,
                sm_scale=self.scale,
            )

            attn_out = wrapper.run(q, paged_kv_cache=kv_cache)
            # attn_out: (num_tokens, num_heads, head_size)
            out_3d[:] = attn_out

            return output

        def _decode_eager(
            self,
            query: torch.Tensor,
            kv_cache: torch.Tensor,
            metadata: AttnEngineMetadata,
            output: torch.Tensor,
        ) -> torch.Tensor:
            """Fallback eager decode (when FlashInfer unavailable)."""
            num_tokens = query.shape[0]
            q = query.view(num_tokens, self.num_heads, self.head_size)
            out_3d = output.view(num_tokens, self.num_heads, self.head_size)

            k_cache = kv_cache[:, 0, :, :, :]
            v_cache = kv_cache[:, 1, :, :, :]
            block_size = k_cache.shape[1]
            num_reqs = metadata.seq_lens.shape[0]

            for i in range(num_reqs):
                seq_len = metadata.seq_lens[i].item()
                block_table_row = metadata.block_table[i]
                num_blocks_needed = (seq_len + block_size - 1) // block_size

                k_all, v_all = _gather_paged_kv(
                    k_cache, v_cache, block_table_row, num_blocks_needed, block_size, seq_len
                )

                indices = _sink_local_indices(seq_len, self.sink, self.window, query.device)
                k_sel = k_all[indices]
                v_sel = v_all[indices]

                if self.num_kv_groups > 1:
                    k_sel = k_sel.repeat_interleave(self.num_kv_groups, dim=1)
                    v_sel = v_sel.repeat_interleave(self.num_kv_groups, dim=1)

                k_t = k_sel.transpose(0, 1).unsqueeze(0)
                v_t = v_sel.transpose(0, 1).unsqueeze(0)
                q_t = q[i].unsqueeze(0).unsqueeze(2)  # (1, H, 1, D)

                out = F.scaled_dot_product_attention(
                    q_t, k_t, v_t, is_causal=False, scale=self.scale
                )
                out_3d[i] = out.squeeze(0).squeeze(1)

            return output


# ============================================================
# Helper functions
# ============================================================

def _build_sparse_page_table(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    sink: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a sparse page table containing only sink + local window pages.

    For FlashInfer's BatchDecodeWithPagedKVCacheWrapper:
    - indices: physical page IDs (flat across all requests)
    - indptr: cumulative page count per request
    - last_page_len: valid tokens in the last page of each request

    When seq_len <= sink + window, includes ALL pages (lossless/dense).
    """
    device = block_table.device
    num_reqs = seq_lens.shape[0]

    all_indices = []
    indptr = [0]
    last_page_lens = []

    for i in range(num_reqs):
        seq_len = seq_lens[i].item()
        total_pages = (seq_len + block_size - 1) // block_size

        if seq_len <= sink + window:
            # Dense: include all pages
            pages = block_table[i, :total_pages]
            last_page_len = seq_len - (total_pages - 1) * block_size
        else:
            # Sparse: sink pages + local window pages
            n_sink_pages = (sink + block_size - 1) // block_size
            n_window_pages = (window + block_size - 1) // block_size

            # Ensure we don't double-count overlapping pages
            local_start_page = total_pages - n_window_pages

            if local_start_page <= n_sink_pages:
                # Overlap: just include all from 0 to end
                pages = block_table[i, :total_pages]
            else:
                sink_pages = block_table[i, :n_sink_pages]
                local_pages = block_table[i, local_start_page:total_pages]
                pages = torch.cat([sink_pages, local_pages])

            last_page_len = seq_len - (total_pages - 1) * block_size

        all_indices.append(pages)
        indptr.append(indptr[-1] + pages.shape[0])
        last_page_lens.append(last_page_len)

    indices = torch.cat(all_indices).to(dtype=torch.int32)
    indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
    last_page_lens = torch.tensor(last_page_lens, dtype=torch.int32, device=device)

    return indices, indptr, last_page_lens


def _build_sink_local_mask(
    seq_len: int, sink: int, window: int, device, dtype
) -> torch.Tensor:
    """Causal sink+local mask for SDPA (True = block, False = attend)."""
    # SDPA attn_mask: additive (0 = attend, -inf = block) or bool (True = attend)
    # For additive mask:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    i = torch.arange(seq_len, device=device)
    j = torch.arange(seq_len, device=device)

    causal = j.unsqueeze(0) <= i.unsqueeze(1)
    is_sink = j.unsqueeze(0) < sink
    is_local = (i.unsqueeze(1) - j.unsqueeze(0)) < window

    visible = causal & (is_sink | is_local)
    mask[visible] = 0.0
    return mask


def _sink_local_indices(
    seq_len: int, sink: int, window: int, device
) -> torch.Tensor:
    """Indices for sink + local window positions."""
    if seq_len <= sink + window:
        return torch.arange(seq_len, device=device)
    sink_idx = torch.arange(sink, device=device)
    local_start = seq_len - window
    local_idx = torch.arange(local_start, seq_len, device=device)
    return torch.cat([sink_idx, local_idx])


def _gather_paged_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    num_blocks: int,
    block_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather KV from paged cache using block table."""
    physical_blocks = block_table[:num_blocks].long()
    k_blocks = k_cache[physical_blocks]
    v_blocks = v_cache[physical_blocks]
    k_flat = k_blocks.reshape(-1, k_blocks.shape[-2], k_blocks.shape[-1])[:seq_len]
    v_flat = v_blocks.reshape(-1, v_blocks.shape[-2], v_blocks.shape[-1])[:seq_len]
    return k_flat, v_flat


def configure(sink: int = 64, window: int = 512):
    """Configure sparse attention parameters before starting vLLM."""
    global _DEFAULT_SINK, _DEFAULT_WINDOW
    _DEFAULT_SINK = sink
    _DEFAULT_WINDOW = window


def register():
    """Register AttnEngineBackend as the CUSTOM backend in vLLM."""
    if not HAS_VLLM:
        raise ImportError("vLLM >= 0.20.0 is required")
    register_backend(
        AttentionBackendEnum.CUSTOM,
        f"{AttnEngineBackend.__module__}.{AttnEngineBackend.__qualname__}",
    )
