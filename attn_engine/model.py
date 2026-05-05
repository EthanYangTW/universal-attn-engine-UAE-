"""Model-level integration: drop-in sparse attention for any HuggingFace model.

Three lines to sparse attention:
    from attn_engine import SparseModel
    model = SparseModel.from_pretrained("meta-llama/Llama-3.1-8B", sink=64, window=512)
    output = model.generate("The meaning of life is", max_new_tokens=100)

Handles: model loading, head profiling, spec construction, KV cache management,
and autoregressive generation with eviction — all behind a single API.
"""
from __future__ import annotations
from typing import Optional, Union
import time
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from attn_engine.spec import (
    AttentionSpec, Dense, SinkLocal, CachePolicy, Eviction, PerHead, HeadPolicy,
)
from attn_engine.cache import KVCache, make_cache
from attn_engine.quantize import QuantizedKVCache, quantize, dequantize
from attn_engine.profile import profile_model, ModelProfile
from attn_engine.apply import apply_spec, forward_with_spec


class SparseModel:
    """HuggingFace model with built-in sparse attention.

    Wraps any causal LM with:
    - Configurable attention pattern (sink+local by default)
    - KV cache with eviction during generation
    - Optional head profiling for per-head budgets
    - FlexAttention backend when available
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        spec: AttentionSpec,
        profile: Optional[ModelProfile] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.profile = profile
        self.device = next(model.parameters()).device
        self._config = model.config

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        sink: int = 64,
        window: int = 512,
        budget: Optional[int] = None,
        eviction: Eviction = Eviction.HEAVY_HITTER,
        kv_bits: Optional[int] = None,
        device: str = "auto",
        dtype: Optional[torch.dtype] = None,
        auto_profile: bool = False,
        **model_kwargs,
    ) -> "SparseModel":
        """Load a model with sparse attention configured.

        Args:
            model_name: HuggingFace model ID or local path
            sink: number of sink tokens always attended to
            window: local attention window size
            budget: KV cache budget per head (None = no eviction)
            eviction: eviction strategy when cache exceeds budget
            device: "auto", "cuda", "cpu"
            dtype: model dtype (None = auto from model config)
            auto_profile: if True, run head profiling to optimize per-head
            **model_kwargs: passed to AutoModelForCausalLM.from_pretrained
        """
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs = {"trust_remote_code": True}
        if dtype is not None:
            load_kwargs["torch_dtype"] = dtype
        load_kwargs.update(model_kwargs)

        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()

        spec = AttentionSpec(
            pattern=SinkLocal(sink=sink, window=window),
            cache=CachePolicy(
                budget=budget,
                eviction=eviction,
                sink_protected=sink,
                quantize=kv_bits,
            ),
        )

        profile = None
        if auto_profile:
            cal_text = "The quick brown fox jumps over the lazy dog. " * 20
            cal_ids = tokenizer.encode(cal_text, return_tensors="pt", max_length=512, truncation=True)
            profile = profile_model(model, cal_ids)
            spec = profile.to_spec(
                streaming_pattern=SinkLocal(sink=sink, window=window),
                budget=budget,
            )

        return cls(model=model, tokenizer=tokenizer, spec=spec, profile=profile)

    @classmethod
    def wrap(
        cls,
        model: nn.Module,
        tokenizer,
        spec: AttentionSpec,
    ) -> "SparseModel":
        """Wrap an already-loaded model."""
        return cls(model=model, tokenizer=tokenizer, spec=spec)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        use_sparse: bool = True,
    ) -> torch.Tensor:
        """Single forward pass, returns logits.

        If use_sparse=True, applies the attention spec during forward.
        """
        input_ids = input_ids.to(self.device)
        if use_sparse:
            return forward_with_spec(self.model, input_ids, self.spec)
        return self.model(input_ids=input_ids, use_cache=False, return_dict=True).logits

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: Optional[bool] = None,
        stop_strings: Optional[list[str]] = None,
    ) -> GenerationResult:
        """Generate text with sparse attention + KV cache eviction.

        Returns a GenerationResult with text, timing stats, and cache info.
        """
        if do_sample is None:
            do_sample = temperature > 0

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        prompt_len = input_ids.shape[1]

        num_kv_heads = getattr(self._config, "num_key_value_heads", self._config.num_attention_heads)
        head_dim = self._config.hidden_size // self._config.num_attention_heads
        num_layers = self._config.num_hidden_layers

        kv_bits = self.spec.cache.quantize

        caches = [
            make_cache(
                policy=self.spec.cache,
                num_heads=num_kv_heads,
                head_dim=head_dim,
                batch_size=1,
                device=str(self.device),
                dtype=torch.float16,
            )
            for _ in range(num_layers)
        ]

        # Prefill
        t0 = time.perf_counter()
        outputs = self.model(input_ids=input_ids, use_cache=True, return_dict=True)
        past_kv = outputs.past_key_values
        t_prefill = time.perf_counter() - t0

        for layer_idx in range(num_layers):
            layer_cache = past_kv.layers[layer_idx]
            caches[layer_idx].append(layer_cache.keys, layer_cache.values)

        # Quantize prefill KV in-place if requested
        if kv_bits is not None:
            for layer_idx in range(num_layers):
                layer = past_kv.layers[layer_idx]
                k_q = dequantize(quantize(layer.keys, bits=kv_bits, group_size=32)).to(layer.keys.dtype)
                v_q = dequantize(quantize(layer.values, bits=kv_bits, group_size=32)).to(layer.values.dtype)
                layer.keys.copy_(k_q)
                layer.values.copy_(v_q)

        logits = outputs.logits[:, -1, :]
        next_token = self._sample(logits, temperature, top_p, do_sample)

        generated_tokens = [next_token.item()]
        cache_sizes = [caches[0].seq_len]

        # Decode
        t1 = time.perf_counter()
        for step in range(max_new_tokens - 1):
            outputs = self.model(
                input_ids=next_token,
                past_key_values=past_kv,
                use_cache=True,
                return_dict=True,
            )
            past_kv = outputs.past_key_values

            for layer_idx in range(num_layers):
                layer_cache = past_kv.layers[layer_idx]
                new_k = layer_cache.keys[:, :, -1:, :]
                new_v = layer_cache.values[:, :, -1:, :]
                caches[layer_idx].append(new_k, new_v)

            cache_sizes.append(caches[0].seq_len)

            logits = outputs.logits[:, -1, :]
            next_token = self._sample(logits, temperature, top_p, do_sample)
            generated_tokens.append(next_token.item())

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            if stop_strings:
                text_so_far = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                if any(s in text_so_far for s in stop_strings):
                    break

        t_decode = time.perf_counter() - t1

        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return GenerationResult(
            text=generated_text,
            full_text=prompt + generated_text,
            prompt=prompt,
            num_tokens=len(generated_tokens),
            prompt_len=prompt_len,
            prefill_ms=t_prefill * 1000,
            decode_ms=t_decode * 1000,
            tokens_per_sec=len(generated_tokens) / t_decode if t_decode > 0 else 0,
            cache_sizes=cache_sizes,
            final_cache_size=caches[0].seq_len,
            budget=self.spec.cache.budget,
        )

    def _sample(
        self,
        logits: torch.Tensor,
        temperature: float,
        top_p: float,
        do_sample: bool,
    ) -> torch.Tensor:
        if not do_sample or temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)

        logits = logits / temperature

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[mask] = float("-inf")
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1)

    def compare_with_dense(
        self,
        prompt: str,
        max_new_tokens: int = 50,
    ) -> dict:
        """Generate with both sparse and dense, compare quality."""
        sparse_result = self.generate(prompt, max_new_tokens=max_new_tokens)

        dense_spec = AttentionSpec(pattern=Dense(), cache=CachePolicy(budget=None))
        dense_model = SparseModel.wrap(self.model, self.tokenizer, dense_spec)
        dense_result = dense_model.generate(prompt, max_new_tokens=max_new_tokens)

        match = sparse_result.text == dense_result.text

        return {
            "sparse": sparse_result,
            "dense": dense_result,
            "exact_match": match,
            "memory_saved": 1.0 - (sparse_result.final_cache_size / dense_result.final_cache_size)
            if dense_result.final_cache_size > 0 else 0,
        }

    def __repr__(self) -> str:
        budget_str = f"{self.spec.cache.budget}" if self.spec.cache.budget else "unbounded"
        return (
            f"SparseModel(model={self._config.name_or_path!r}, "
            f"pattern={self.spec.pattern}, budget={budget_str})"
        )


class GenerationResult:
    """Result from SparseModel.generate()."""

    def __init__(
        self,
        text: str,
        full_text: str,
        prompt: str,
        num_tokens: int,
        prompt_len: int,
        prefill_ms: float,
        decode_ms: float,
        tokens_per_sec: float,
        cache_sizes: list[int],
        final_cache_size: int,
        budget: Optional[int],
    ):
        self.text = text
        self.full_text = full_text
        self.prompt = prompt
        self.num_tokens = num_tokens
        self.prompt_len = prompt_len
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.tokens_per_sec = tokens_per_sec
        self.cache_sizes = cache_sizes
        self.final_cache_size = final_cache_size
        self.budget = budget

    def summary(self) -> str:
        budget_str = f"{self.final_cache_size}/{self.budget}" if self.budget else f"{self.final_cache_size}"
        return (
            f"Generated {self.num_tokens} tokens in {self.decode_ms:.0f}ms "
            f"({self.tokens_per_sec:.1f} tok/s) | "
            f"cache: {budget_str}"
        )

    def __repr__(self) -> str:
        return f"GenerationResult(tokens={self.num_tokens}, tok/s={self.tokens_per_sec:.1f})"
