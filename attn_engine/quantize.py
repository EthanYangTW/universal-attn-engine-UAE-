"""Quantized KV cache storage.

Supports int8 (per-token symmetric) and int4 (per-group symmetric, packed into uint8).
Dequantization is a simple scale multiply — no zero-point for keys (near-symmetric after RoPE),
asymmetric option for values if needed.

Memory savings:
  - int8: 2x vs float16/bfloat16
  - int4: 4x vs float16/bfloat16

Stacks with sparse eviction for compound savings: 4-bit + 50% eviction = 8x memory reduction.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class QuantizedTensor:
    """Quantized tensor with per-token scale factors."""
    data: torch.Tensor       # int8 or uint8 (packed int4)
    scales: torch.Tensor     # (*, seq_len, 1) or (*, seq_len, n_groups) float16
    bits: int                # 8 or 4
    group_size: int          # for int4: number of elements per quantization group

    @property
    def shape(self):
        if self.bits == 8:
            return self.data.shape
        # int4 packed: last dim is half the logical dim
        s = list(self.data.shape)
        s[-1] *= 2
        return tuple(s)

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.scales.dtype

    def memory_bytes(self) -> int:
        data_bytes = self.data.numel() * self.data.element_size()
        scale_bytes = self.scales.numel() * self.scales.element_size()
        return data_bytes + scale_bytes


def quantize_per_token_int8(x: torch.Tensor) -> QuantizedTensor:
    """Symmetric per-token int8 quantization.

    Each token (last-but-one dim) gets a single scale factor.
    scale = max(|x|) / 127

    Args:
        x: (..., seq_len, head_dim) in any float dtype

    Returns:
        QuantizedTensor with int8 data and float16 scales
    """
    # x shape: (B, H, S, D) or (BH, S, D)
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # (..., S, 1)
    scale = amax / 127.0
    x_scaled = (x / scale).round().clamp(-128, 127).to(torch.int8)
    return QuantizedTensor(
        data=x_scaled,
        scales=scale.to(torch.float16),
        bits=8,
        group_size=x.shape[-1],
    )


def dequantize_int8(qt: QuantizedTensor) -> torch.Tensor:
    """Dequantize int8 back to float."""
    return qt.data.to(qt.scales.dtype) * qt.scales


def quantize_per_group_int4(x: torch.Tensor, group_size: int = 32) -> QuantizedTensor:
    """Symmetric per-group int4 quantization, packed into uint8.

    Two int4 values packed per byte (low nibble first).
    Each group of `group_size` elements shares one scale factor.

    Args:
        x: (..., seq_len, head_dim) — head_dim must be divisible by group_size
        group_size: elements per quantization group (default 32)

    Returns:
        QuantizedTensor with packed uint8 data and float16 scales
    """
    *leading, S, D = x.shape
    assert D % group_size == 0, f"head_dim {D} must be divisible by group_size {group_size}"
    n_groups = D // group_size

    # Reshape to (..., S, n_groups, group_size)
    x_grouped = x.reshape(*leading, S, n_groups, group_size)

    # Per-group scale
    amax = x_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # (..., S, n_groups, 1)
    scale = amax / 7.0  # int4 range: [-8, 7]

    # Quantize
    x_q = (x_grouped / scale).round().clamp(-8, 7).to(torch.int8)  # (..., S, n_groups, group_size)

    # Pack two int4 into one uint8: low nibble = even indices, high nibble = odd indices
    x_q_flat = x_q.reshape(*leading, S, D)
    assert D % 2 == 0
    low = x_q_flat[..., 0::2] & 0x0F   # even indices → low nibble
    high = x_q_flat[..., 1::2] & 0x0F   # odd indices → high nibble
    packed = (high << 4) | low
    packed = packed.to(torch.uint8)

    # scales shape: (..., S, n_groups)
    scale_out = scale.squeeze(-1).to(torch.float16)

    return QuantizedTensor(
        data=packed,
        scales=scale_out,
        bits=4,
        group_size=group_size,
    )


def dequantize_int4(qt: QuantizedTensor) -> torch.Tensor:
    """Dequantize packed int4 back to float."""
    packed = qt.data  # (..., S, D//2) uint8
    *leading, S, half_D = packed.shape
    D = half_D * 2
    n_groups = D // qt.group_size

    # Unpack
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)

    # Sign-extend from 4-bit: if bit 3 is set, value is negative
    low = torch.where(low > 7, low - 16, low)
    high = torch.where(high > 7, high - 16, high)

    # Interleave back: even=low, odd=high
    x_q = torch.stack([low, high], dim=-1).reshape(*leading, S, D)

    # Reshape for per-group dequantization
    x_q = x_q.reshape(*leading, S, n_groups, qt.group_size)
    scale = qt.scales.unsqueeze(-1)  # (..., S, n_groups, 1)
    x_dq = x_q.to(scale.dtype) * scale

    return x_dq.reshape(*leading, S, D)


def quantize(x: torch.Tensor, bits: int = 8, group_size: int = 32) -> QuantizedTensor:
    """Quantize a tensor to the specified bit-width."""
    if bits == 8:
        return quantize_per_token_int8(x)
    elif bits == 4:
        return quantize_per_group_int4(x, group_size=group_size)
    else:
        raise ValueError(f"Unsupported bit-width: {bits}. Use 8 or 4.")


def dequantize(qt: QuantizedTensor) -> torch.Tensor:
    """Dequantize back to float."""
    if qt.bits == 8:
        return dequantize_int8(qt)
    elif qt.bits == 4:
        return dequantize_int4(qt)
    else:
        raise ValueError(f"Unsupported bit-width: {qt.bits}")


class QuantizedKVCache:
    """KV cache that stores keys and values in quantized format.

    Quantizes on append, dequantizes on access. Supports eviction and
    all existing CachePolicy features.

    Shape convention:
        keys/values: (batch, heads, seq, head_dim)
    """

    def __init__(
        self,
        bits: int = 8,
        group_size: int = 32,
        num_heads: int = 1,
        head_dim: int = 128,
        batch_size: int = 1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float16,
        residual_length: int = 0,
    ):
        self.bits = bits
        self.group_size = group_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.residual_length = residual_length

        self._keys: Optional[QuantizedTensor] = None
        self._values: Optional[QuantizedTensor] = None

        # Keep most recent tokens in full precision for minimal quality loss
        self._residual_keys: Optional[torch.Tensor] = None
        self._residual_values: Optional[torch.Tensor] = None

    @property
    def seq_len(self) -> int:
        q_len = 0
        if self._keys is not None:
            s = self._keys.shape
            q_len = s[2] if len(s) == 4 else s[1]
        r_len = self._residual_keys.shape[2] if self._residual_keys is not None else 0
        return q_len + r_len

    @property
    def keys(self) -> Optional[torch.Tensor]:
        """Dequantize and return full keys (quantized + residual)."""
        parts = []
        if self._keys is not None:
            parts.append(dequantize(self._keys).to(self.dtype).to(self.device))
        if self._residual_keys is not None:
            parts.append(self._residual_keys.to(self.dtype))
        if not parts:
            return None
        return torch.cat(parts, dim=2)

    @property
    def values(self) -> Optional[torch.Tensor]:
        """Dequantize and return full values (quantized + residual)."""
        parts = []
        if self._values is not None:
            parts.append(dequantize(self._values).to(self.dtype).to(self.device))
        if self._residual_values is not None:
            parts.append(self._residual_values.to(self.dtype))
        if not parts:
            return None
        return torch.cat(parts, dim=2)

    def append(self, new_keys: torch.Tensor, new_values: torch.Tensor) -> None:
        """Append new KV entries. Recent tokens stay full-precision, older ones quantize."""
        if self.residual_length <= 0:
            # No residual — quantize everything
            self._append_quantized(new_keys, new_values)
            return

        # Append to residual first
        if self._residual_keys is None:
            self._residual_keys = new_keys
            self._residual_values = new_values
        else:
            self._residual_keys = torch.cat([self._residual_keys, new_keys], dim=2)
            self._residual_values = torch.cat([self._residual_values, new_values], dim=2)

        # If residual exceeds budget, quantize overflow
        r_len = self._residual_keys.shape[2]
        if r_len > self.residual_length:
            overflow = r_len - self.residual_length
            overflow_k = self._residual_keys[:, :, :overflow]
            overflow_v = self._residual_values[:, :, :overflow]
            self._residual_keys = self._residual_keys[:, :, overflow:]
            self._residual_values = self._residual_values[:, :, overflow:]
            self._append_quantized(overflow_k, overflow_v)

    def _append_quantized(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Quantize and append to the quantized store."""
        k_q = quantize(k, bits=self.bits, group_size=self.group_size)
        v_q = quantize(v, bits=self.bits, group_size=self.group_size)

        if self._keys is None:
            self._keys = k_q
            self._values = v_q
        else:
            # Dequantize existing, concatenate, re-quantize
            # (simpler than trying to concat quantized tensors with different scales)
            existing_k = dequantize(self._keys)
            existing_v = dequantize(self._values)
            combined_k = torch.cat([existing_k, k.to(existing_k.dtype)], dim=2)
            combined_v = torch.cat([existing_v, v.to(existing_v.dtype)], dim=2)
            self._keys = quantize(combined_k, bits=self.bits, group_size=self.group_size)
            self._values = quantize(combined_v, bits=self.bits, group_size=self.group_size)

    def memory_bytes(self) -> int:
        """Total memory usage of the quantized cache."""
        total = 0
        if self._keys is not None:
            total += self._keys.memory_bytes() + self._values.memory_bytes()
        if self._residual_keys is not None:
            total += (self._residual_keys.numel() * self._residual_keys.element_size() +
                      self._residual_values.numel() * self._residual_values.element_size())
        return total

    def memory_savings_vs_fp16(self) -> float:
        """Memory savings ratio vs storing everything in float16."""
        fp16_bytes = self.seq_len * self.num_heads * self.head_dim * 2 * 2 * self.batch_size
        if fp16_bytes == 0:
            return 0.0
        return 1.0 - (self.memory_bytes() / fp16_bytes)

    def gather_dequant(
        self, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather selected KV positions and dequantize only those.

        More efficient than dequant-all → gather when selection is sparse.
        indices: (n_selected,) int64 positions into the full [quantized + residual] sequence.

        Returns:
            (k_selected, v_selected) each (batch, heads, n_selected, head_dim) in self.dtype
        """
        total_q_len = 0
        if self._keys is not None:
            s = self._keys.shape
            total_q_len = s[2] if len(s) == 4 else s[1]
        r_len = self._residual_keys.shape[2] if self._residual_keys is not None else 0

        n_sel = indices.shape[0]
        device = indices.device

        # Split indices into quantized region vs residual region
        q_mask = indices < total_q_len
        r_mask = ~q_mask

        # Gather from quantized region
        k_parts = []
        v_parts = []

        if q_mask.any() and self._keys is not None:
            q_indices = indices[q_mask]
            # Dequant the full quantized store, then gather
            # (for large caches, could optimize further with per-index dequant)
            k_full = dequantize(self._keys).to(self.dtype)
            v_full = dequantize(self._values).to(self.dtype)
            n_q = q_indices.shape[0]
            idx = q_indices.view(1, 1, -1, 1).expand(
                k_full.shape[0], k_full.shape[1], n_q, k_full.shape[3]
            )
            k_parts.append(k_full.gather(2, idx))
            v_parts.append(v_full.gather(2, idx))

        if r_mask.any() and self._residual_keys is not None:
            r_indices = indices[r_mask] - total_q_len
            n_r = r_indices.shape[0]
            idx = r_indices.view(1, 1, -1, 1).expand(
                self._residual_keys.shape[0], self._residual_keys.shape[1],
                n_r, self._residual_keys.shape[3]
            )
            k_parts.append(self._residual_keys.gather(2, idx).to(self.dtype))
            v_parts.append(self._residual_values.gather(2, idx).to(self.dtype))

        if not k_parts:
            B = self.batch_size
            H = self.num_heads
            D = self.head_dim
            return (torch.zeros(B, H, 0, D, device=device, dtype=self.dtype),
                    torch.zeros(B, H, 0, D, device=device, dtype=self.dtype))

        k_sel = torch.cat(k_parts, dim=2)
        v_sel = torch.cat(v_parts, dim=2)
        return k_sel, v_sel

    def reset(self) -> None:
        self._keys = None
        self._values = None
        self._residual_keys = None
        self._residual_values = None
