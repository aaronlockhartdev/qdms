"""DMS attention: training mode (FlexAttention with soft gating), eval mode dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn.attention.flex_attention import flex_attention

try:
    from flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None


MASK_VALUE = -50000.0


@dataclass
class DMSAttentionResult:
    """Result of DMS attention computation."""

    output: torch.Tensor
    dms_frac_closed: torch.Tensor | None = None
    cr: float | None = None


def dms_attention_train_mode(
    q_flash: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decision_logits: torch.Tensor,
    attention_mask: torch.Tensor | None,
    attn_scaling: float,
    window_size: int,
    train_attn_kwargs: dict[str, Any] | None = None,
):
    if train_attn_kwargs is None:
        train_attn_kwargs = {}
    """Perform DMS attention in training mode using FlexAttention with soft gating.

    Eviction decisions are applied as an additive log-sigmoid mask on attention
    scores, shifting the decision logits by 1 (eviction info is right-shifted)
    and clamping to the sliding window boundary.

    Args:
        q_flash: Query tensor in flash layout, shape [batch*num_kv_heads, seq_q, gqa_factor, head_dim].
        k: Key tensor, shape [batch, num_kv_heads, seq_k, head_dim].
        v: Value tensor, same shape as k.
        decision_logits: Eviction decision logits, shape [batch, num_kv_heads, seq_k].
        attention_mask: Boolean attention mask or None.
        attn_scaling: Attention score scaling factor (1 / sqrt(head_dim)).
        window_size: Sliding window size (eviction delay) in tokens.
        train_attn_kwargs: Additional kwargs passed to flex_attention.

    Returns:
        Attention output tensor with shape [batch, num_kv_heads, gqa_factor, seq_q, head_dim].
    """
    page_batch, seq_len_q, gqa_factor, head_dim_q = q_flash.size()
    batch, head_k, seq_len_k, head_dim_k = k.size()

    assert page_batch == batch * head_k
    assert seq_len_q == seq_len_k
    assert head_dim_q == head_dim_k
    assert v.size() == k.size()
    assert decision_logits.size() == (batch, head_k, seq_len_k)

    decision_logits = decision_logits.reshape(page_batch, seq_len_k)
    decision_logits = torch.nn.functional.pad(decision_logits[..., 1:], (0, 1), value=0.0)
    dms_mask_values = torch.nn.functional.logsigmoid(-decision_logits)
    k = k.reshape(page_batch, 1, seq_len_k, head_dim_k)
    v = v.reshape(page_batch, 1, seq_len_k, head_dim_k)
    q_flash = q_flash.transpose(1, 2)

    def score_mod(score: torch.Tensor, b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, k_idx: torch.Tensor):
        causal = q_idx >= k_idx
        within_window = (q_idx - k_idx) <= window_size

        causal_f = causal.to(score.dtype)
        within_window_f = within_window.to(score.dtype)

        modified = within_window_f * score + (1 - within_window_f) * (dms_mask_values[b, k_idx] + score)
        return (1 - causal_f) * MASK_VALUE + causal_f * modified

    attn_output = flex_attention(
        query=q_flash,
        key=k,
        value=v,
        score_mod=score_mod,
        scale=attn_scaling,
        enable_gqa=True,
        **train_attn_kwargs,
    )

    attn_output = attn_output.reshape(batch, head_k, gqa_factor, seq_len_q, head_dim_q).transpose(2, 3)
    return attn_output


def dms_attention_eval_mode(
    new_q_flash: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    decisions: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dms_cache: Any,
    attn_scaling: float,
    flash_attn_fn: Callable[..., Any] | None = None,
):
    """Perform DMS attention in evaluation/inference mode using flash attention + paged cache."""
    from qdms.core.cache import DMSCombinedCacheLayer

    assert decisions.dtype in (torch.int32, torch.long)
    batch, head_k, new_seq_len, head_dim_k = new_k.size()
    page_batch, seq_len_q, gqa_factor, head_dim_q = new_q_flash.size()
    assert page_batch == batch * head_k
    assert seq_len_q == new_seq_len
    assert head_dim_q == head_dim_k
    assert new_v.size() == new_k.size()
    assert decisions.size() == (batch, head_k, new_seq_len)

    layer_cache: DMSCombinedCacheLayer = dms_cache[0]

    if layer_cache.is_inference_mode():
        layer_cache.update(
            key_states=new_k,
            value_states=new_v,
            cache_kwargs={
                "eviction_info": decisions,
                "sequence_lengths": None,
                "cumulative_length": 1,
            },
        )

        if flash_attn_fn is None:
            raise RuntimeError("flash_attn_with_kvcache not available")

        attn_output = flash_attn_fn(
            new_q_flash,
            layer_cache.paged_cache.get_key_blocks(),
            layer_cache.paged_cache.get_value_blocks(),
            k=None,
            v=None,
            cache_seqlens=layer_cache.paged_cache.get_seq_lengths(),
            causal=True,
            softmax_scale=attn_scaling,
            block_table=layer_cache.paged_cache.get_block_table(),
        )

        attn_output = attn_output.reshape(batch, head_k, seq_len_q, gqa_factor, head_dim_q)
        return attn_output
    elif layer_cache.is_prefill_mode():
        raise NotImplementedError("Prefill attention in eval mode requires prefill kernel (see attention_prefill.py)")
    else:
        raise ValueError(f"Invalid cache mode: {layer_cache.current_mode}")
