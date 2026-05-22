"""Qwen3 training adapter: loads a Qwen3 backbone and retrofits it for DMS."""

import os
from typing import Any, cast

import torch
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3RMSNorm,
)

from qdms.core import (
    DMSBaseModelOutputWithPastAndCR,
    DMSCache,
    DMSCausalLMOutputWithPastAndCR,
)
from qdms.core.gating import get_gating_with_noise
from qdms.core.logging import get_logger
from qdms.training.backbone_adapter import BackboneAdapter
from qdms.training.config import ModelConfig, QuantizationConfig

logger = get_logger("Qwen3Adapter")

_DMS_PROJ_ALPHA_PATTERN = "dms_proj_alpha"
_UNFROZEN_DUMMY_PATTERN = "_unfrozen_dummy_param"


def _dtype_from_string(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unknown dtype: {dtype_str}. Available: {list(mapping.keys())}")
    return mapping[dtype_str]


class Qwen3TrainingAdapter(BackboneAdapter):
    """Backbone adapter for Qwen3 models."""

    def load_model(self, model_cfg: ModelConfig, quant_cfg: QuantizationConfig) -> PreTrainedModel:
        dtype = _dtype_from_string(model_cfg.dtype)
        logger.info(f"Loading student model from {model_cfg.name} with dtype {dtype}")

        extra_load_kwargs: dict[str, Any] = {}
        if quant_cfg.enabled:
            logger.info(
                f"Quantization enabled: {quant_cfg.quant_type} "
                f"compute_dtype={quant_cfg.compute_dtype} "
                f"double_quant={quant_cfg.double_quant}"
            )
            extra_load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=_dtype_from_string(quant_cfg.compute_dtype),
                bnb_4bit_use_double_quant=quant_cfg.double_quant,
                bnb_4bit_quant_type=quant_cfg.quant_type,
                bnb_4bit_quant_storage=_dtype_from_string(quant_cfg.compute_dtype),
            )

        model: Qwen3ForCausalLM = Qwen3ForCausalLM.from_pretrained(
            model_cfg.name,
            torch_dtype=dtype,
            **extra_load_kwargs,
        )
        return model

    def is_adapter_param(self, name: str) -> bool:
        return _DMS_PROJ_ALPHA_PATTERN in name or _UNFROZEN_DUMMY_PATTERN in name

    def configure_gradients(self, model: PreTrainedModel) -> tuple[list[str], list[str]]:
        disabled_grad: list[str] = []
        enabled_grad: list[str] = []
        for name, param in model.named_parameters():
            if self.is_adapter_param(name):
                param.requires_grad = True
                enabled_grad.append(name)
            else:
                param.requires_grad = False
                disabled_grad.append(name)
        return disabled_grad, enabled_grad

    def get_tokenizer(self, model_name_or_path: str) -> PreTrainedTokenizerBase:
        logger.info(f"Loading tokenizer from {model_name_or_path}")
        return cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(model_name_or_path))

    def prepare_for_dms(self, model: PreTrainedModel, dms_cfg: Any) -> PreTrainedModel:
        if not isinstance(model, Qwen3ForCausalLM):
            raise TypeError(f"Expected Qwen3ForCausalLM, got {type(model)}")

        config = model.config
        for layer_idx, layer in enumerate(model.model.layers):
            self._add_dms_adapter_to_layer(layer, config, layer_idx, dms_cfg)

            orig_attn_forward = layer.self_attn.forward  # type: ignore
            layer.self_attn.forward = self._make_attention_forward_dms_aware(
                orig_attn_forward, config, dms_cfg, layer_idx
            ).__get__(layer.self_attn, type(layer.self_attn))

            orig_layer_forward = layer.forward
            layer.forward = self._make_decoder_layer_forward_dms_aware(
                orig_layer_forward, config, dms_cfg
            ).__get__(layer, type(layer))

        orig_model_forward = model.model.forward
        model.model.forward = self._make_model_forward_dms_aware(
            orig_model_forward, type(model.model), config, dms_cfg
        ).__get__(model.model, type(model.model))

        orig_lm_forward = model.forward
        model.forward = self._make_causal_lm_forward_dms_aware(
            orig_lm_forward, type(model), config, dms_cfg
        ).__get__(model, type(model))

        disabled_grad, enabled_grad = self.configure_gradients(model)
        logger.info(f"Disabled gradients for {len(disabled_grad)} params (backbone frozen)")
        logger.info(f"Enabled gradients for {len(enabled_grad)} params (DMS adapter)")
        for name in enabled_grad:
            logger.info(f"  Trainable: {name}")

        if dms_cfg.separate_alpha:
            for name, param in model.named_parameters():
                if self.is_adapter_param(name) and f"{_DMS_PROJ_ALPHA_PATTERN}_norm" not in name:
                    logger.info(f"Zeroing out {name}")
                    param.data.zero_()

        return model

    @staticmethod
    def _add_dms_adapter_to_layer(
        layer: Qwen3DecoderLayer,
        config: Qwen3Config,
        layer_idx: int,
        dms_cfg: Any,
    ) -> None:
        num_kv_heads: int = config.num_key_value_heads  # type: ignore
        layer_device = next(layer.parameters()).device

        if dms_cfg.separate_alpha:
            norm_cls = Qwen3RMSNorm
            layer.dms_proj_alpha_norm = norm_cls(config.hidden_size, eps=config.rms_norm_eps).to(layer_device)
            layer.dms_proj_alpha = torch.nn.Linear(
                config.hidden_size, num_kv_heads, bias=config.attention_bias
            ).to(layer_device)
            torch.nn.init.zeros_(layer.dms_proj_alpha.weight)
            if layer.dms_proj_alpha.bias is not None:
                torch.nn.init.zeros_(layer.dms_proj_alpha.bias)
        else:
            layer.dms_proj_alpha_norm = None  # type: ignore
            layer.dms_proj_alpha = None  # type: ignore

        layer.dms_alpha_scale = dms_cfg.alpha_scale
        layer.dms_initial_alpha_offset = dms_cfg.initial_alpha_offset
        layer.dms_window_size = dms_cfg.window_size
        layer.dms_disable_eviction = dms_cfg.disable_eviction
        layer.dms_tau = dms_cfg.tau
        layer.dms_alpha_per = dms_cfg.alpha_per
        layer.layer_idx = layer_idx  # type: ignore

        layer.self_attn.dms_proj_alpha = layer.dms_proj_alpha
        layer.self_attn.dms_proj_alpha_norm = layer.dms_proj_alpha_norm
        layer.self_attn.dms_alpha_scale = dms_cfg.alpha_scale
        layer.self_attn.dms_initial_alpha_offset = dms_cfg.initial_alpha_offset
        layer.self_attn.dms_window_size = dms_cfg.window_size
        layer.self_attn.dms_disable_eviction = dms_cfg.disable_eviction
        layer.self_attn.dms_tau = dms_cfg.tau
        layer.self_attn.dms_alpha_per = dms_cfg.alpha_per

        for name, param in layer.named_parameters():
            if "dms_proj_alpha" in name or "dms_" in name:
                param.requires_grad = True

    @staticmethod
    def _make_causal_lm_forward_dms_aware(orig_forward, layer_cls, config, dms_cfg):
        def new_model_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            cache_position=None,
            logits_to_keep=0,
            dms_state=None,
            **kwargs,
        ):
            from qdms.core import Mode

            if (use_cache and past_key_values is None) or (
                past_key_values is not None and not isinstance(past_key_values, DMSCache)
            ):
                if past_key_values is not None:
                    logger.warning(
                        f"past_key_values is of type {type(past_key_values)}, "
                        "replacing with empty DMSCache!"
                    )
                past_key_values = DMSCache(
                    dms_window_size=dms_cfg.window_size + 1,
                    max_context_length=config.max_position_embeddings,
                    accommodate_min_initial_context_length=dms_cfg.preallocate_for_tokens,
                    disable_eviction=dms_cfg.disable_eviction,
                    block_size=dms_cfg.paged_attention_block_size,
                )

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                dms_state=dms_state,
                **kwargs,
            )

            hidden_states = outputs.last_hidden_state
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            target_dev = torch.device(f"cuda:{local_rank}")
            hidden_states = hidden_states.to(target_dev)
            slice_idx = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            sliced = hidden_states[:, slice_idx, :]
            if self.lm_head.weight.device != target_dev:
                self.lm_head = self.lm_head.to(target_dev)
            logits = self.lm_head(sliced)

            loss = None
            if labels is not None:
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=config.vocab_size, **kwargs)

            dms_frac_closed = outputs.dms_frac_closed
            dms_cr: float | None = None

            if dms_state is not None and dms_state.target_frac_to_close is not None:
                assert self.training, "dms_state.target_frac_to_close only supported in training mode"
                assert dms_frac_closed is not None, "dms_frac_closed is None during training"
                dms_loss = torch.clamp(dms_state.target_frac_to_close - dms_frac_closed, min=0.0).mean()  # type: ignore
                dms_frac_open = 1 - dms_frac_closed.detach().mean()
                dms_cr = (1 / torch.clamp(dms_frac_open, min=1e-6)).item()
            else:
                dms_loss = None

            if past_key_values is not None and past_key_values.current_mode == Mode.INFERENCE:
                dms_cr = past_key_values.get_cr()  # type: ignore

            return DMSCausalLMOutputWithPastAndCR(
                loss=loss,
                dms_loss=dms_loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                cr=dms_cr,
                dms_frac_closed=dms_frac_closed.detach().mean() if dms_frac_closed is not None else None,
            )

        return new_model_forward

    @staticmethod
    def _make_model_forward_dms_aware(orig_forward, layer_cls, config, dms_cfg):
        def new_model_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            cache_position=None,
            dms_state=None,
            **kwargs,
        ):
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)

            if past_key_values is not None and not isinstance(past_key_values, DMSCache):
                raise ValueError(
                    f"past_key_values must be a DMSCache, got {type(past_key_values)}"
                )

            if cache_position is None:
                past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(
                    past_seen_tokens,
                    past_seen_tokens + inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                )

            if position_ids is None:
                position_ids = cache_position.unsqueeze(0)

            hidden_states = inputs_embeds
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            all_dms_frac_closed: torch.Tensor | None = None
            num_layers = 0

            for layer in self.layers:
                layer_output = layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    dms_state=dms_state,
                    **kwargs,
                )
                hidden_states = layer_output[0]
                frac_closed = layer_output[1]
                if frac_closed is not None:
                    num_layers += 1
                    if all_dms_frac_closed is None:
                        all_dms_frac_closed = frac_closed
                    else:
                        all_dms_frac_closed = all_dms_frac_closed + frac_closed

            dms_frac_closed = (all_dms_frac_closed / num_layers) if num_layers > 0 else None  # type: ignore

            hidden_states = self.norm(hidden_states)

            return DMSBaseModelOutputWithPastAndCR(
                last_hidden_state=hidden_states,
                past_key_values=past_key_values if use_cache else None,
                cr=past_key_values.get_cr() if past_key_values is not None else None,
                dms_frac_closed=dms_frac_closed,
            )

        return new_model_forward

    @staticmethod
    def _make_decoder_layer_forward_dms_aware(orig_forward, config, dms_cfg):
        def new_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=None,
            cache_position=None,
            position_embeddings=None,
            dms_state=None,
            **kwargs,
        ):
            residual = hidden_states
            pre_attn_norm_hidden_states = hidden_states
            post_attn_norm_hidden_states = self.input_layernorm(hidden_states)

            attn_output, decisions = self.self_attn(
                pre_attn_norm_hidden_states=pre_attn_norm_hidden_states,
                post_attn_norm_hidden_states=post_attn_norm_hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                dms_state=dms_state,
                **kwargs,
            )
            hidden_states = residual + attn_output

            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states

            if self.training and dms_state is not None and not dms_state.dms_teacher_mode:
                if dms_state.right_padding_size > 0:
                    decisions = decisions[:, :, : -dms_state.right_padding_size]
                dms_frac_closed = decisions.float().mean(dim=(1, 2))
            else:
                dms_frac_closed = None

            return hidden_states, dms_frac_closed

        return new_forward

    @staticmethod
    def _make_attention_forward_dms_aware(orig_forward, config, dms_cfg, layer_idx: int):
        def new_forward(
            self,
            pre_attn_norm_hidden_states: torch.Tensor,
            post_attn_norm_hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            past_key_values=None,
            cache_position=None,
            dms_state=None,
            **kwargs,
        ):
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
            from qdms.core.attention import dms_attention_train_mode

            head_dim = self.head_dim
            batch, seq_len, _ = post_attn_norm_hidden_states.size()
            num_kv_heads = config.num_key_value_heads
            gqa_factor = config.num_attention_heads // num_kv_heads

            q_states = self.q_proj(post_attn_norm_hidden_states).view(
                batch, seq_len, -1, head_dim
            ).transpose(1, 2)
            q_states = self.q_norm(q_states)
            k_states = self.k_proj(post_attn_norm_hidden_states).view(
                batch, seq_len, -1, head_dim
            ).transpose(1, 2)
            k_states = self.k_norm(k_states)
            v_states = self.v_proj(post_attn_norm_hidden_states).view(
                batch, seq_len, -1, head_dim
            ).transpose(1, 2)

            q_states, k_states = apply_rotary_pos_emb(q_states, k_states, position_embeddings[0], position_embeddings[1])

            q_flash = q_states.reshape(batch * num_kv_heads, gqa_factor, seq_len, head_dim).transpose(1, 2)

            if self.dms_proj_alpha is not None:
                decision_logits = (
                    self.dms_proj_alpha(self.dms_proj_alpha_norm(pre_attn_norm_hidden_states))
                    * self.dms_alpha_scale
                    - self.dms_initial_alpha_offset
                )
                decision_logits = decision_logits.transpose(1, 2)
            else:
                decision_logits = (
                    q_states[:, ::gqa_factor, :, -1].clone() * self.dms_alpha_scale
                    - self.dms_initial_alpha_offset
                )
                q_states = q_states.clone()
                q_states[:, ::gqa_factor, :, -1] = 0

            if self.training and dms_state is not None and not dms_state.dms_teacher_mode:
                assert dms_state.noise is not None, "dms_noise is None in training mode"
                layer_noise = dms_state.noise[layer_idx]
                _probs, decisions, decision_logits = get_gating_with_noise(
                    gating_weights=decision_logits,
                    noise=layer_noise,
                    tau=self.dms_tau,
                )
            else:
                decisions = (decision_logits > 0).to(decision_logits.dtype)

            if dms_cfg.alpha_per == "layer":
                decisions = decisions[:, [0], :].broadcast_to(batch, num_kv_heads, seq_len)
                decision_logits = decision_logits[:, [0], :].broadcast_to(batch, num_kv_heads, seq_len)
            else:
                decisions = decisions.broadcast_to(batch, num_kv_heads, seq_len)
                decision_logits = decision_logits.broadcast_to(batch, num_kv_heads, seq_len)

            if dms_cfg.disable_eviction or (dms_state is not None and dms_state.dms_teacher_mode):
                decisions = torch.zeros_like(decisions)
                decision_logits = torch.full_like(decision_logits, fill_value=-1000.0)

            attn_output = dms_attention_train_mode(
                q_flash=q_flash,
                k=k_states,
                v=v_states,
                decision_logits=decision_logits,
                attention_mask=attention_mask,
                attn_scaling=self.scaling,
                window_size=self.dms_window_size,
            )

            attn_output = attn_output.transpose(1, 2)
            attn_output = attn_output.reshape(
                batch, seq_len, num_kv_heads * gqa_factor * head_dim
            ).contiguous()
            attn_output = self.o_proj(attn_output)

            return attn_output, decisions

        return new_forward
