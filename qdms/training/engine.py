"""DMS training engine: model loading, DMS adapter injection, distillation, noise, trainer state."""

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.utils import checkpoint as torch_checkpoint
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProgressCallback,
    Trainer,
    TrainerCallback,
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
    DMSTrainingStateAux,
)
from qdms.core.gating import get_gating_with_noise
from qdms.core.logging import get_logger

logger = get_logger("Engine")

_DMS_PROJ_ALPHA_PATTERN = "dms_proj_alpha"
_UNFROZEN_DUMMY_PATTERN = "_unfrozen_dummy_param"


@dataclass
class ModelArguments:
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"


@dataclass
class DistillationModelArguments:
    student: ModelArguments = field(default_factory=ModelArguments)


def _is_trainable_param(name: str) -> bool:
    return _DMS_PROJ_ALPHA_PATTERN in name or _UNFROZEN_DUMMY_PATTERN in name


def _configure_gradients(model: PreTrainedModel) -> tuple[list[str], list[str]]:
    disabled_grad: list[str] = []
    enabled_grad: list[str] = []
    for name, param in model.named_parameters():
        if _is_trainable_param(name):
            param.requires_grad = True
            enabled_grad.append(name)
        else:
            param.requires_grad = False
            disabled_grad.append(name)
    return disabled_grad, enabled_grad


def _dtype_from_string(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unknown dtype: {dtype_str}. Available: {list(mapping.keys())}")
    return mapping[dtype_str]


def _add_dms_adapter_to_layer(
    layer: Qwen3DecoderLayer,
    config: Qwen3Config,
    layer_idx: int,
    dms_cfg: Any,
) -> None:
    """Add DMS eviction adapter parameters to a Qwen3DecoderLayer."""
    num_kv_heads: int = config.num_key_value_heads  # type: ignore

    # Detect the layer's device so injected adapters land on the same GPU as
    # the backbone weights.  This avoids mixed-device FSDP wrapping errors when
    # device_map has already placed the model on a non-default CUDA device.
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


def _make_causal_lm_forward_dms_aware(orig_forward, layer_cls, config, dms_cfg):
    """Wrap a CausalLM model's forward to support DMS eviction decisions."""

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
        dms_state: DMSTrainingStateAux | None = None,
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
        # FSDP with CPU offloading can leave activations on CPU while the
        # sharded lm_head weight reconstructs on GPU.  Always force
        # hidden_states onto the local compute device before lm_head.
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        target_dev = torch.device(f"cuda:{local_rank}")
        hidden_states = hidden_states.to(target_dev)
        slice_idx = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        sliced = hidden_states[:, slice_idx, :]
        # lm_head is deliberately exempt from FSDP wrapping to avoid a
        # CheckpointWrapper device-mismatch bug.  With cpu_ram_efficient_loading
        # enabled, unwrapped parameters stay on CPU.  Manually move lm_head to
        # the active GPU before use (it is small, so the cost is negligible).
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


def _make_model_forward_dms_aware(orig_forward, layer_cls, config, dms_cfg):
    """Wrap a base Model's forward to support DMS eviction decisions."""

    def new_model_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        dms_state: DMSTrainingStateAux | None = None,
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


def _make_decoder_layer_forward_dms_aware(orig_forward, config, dms_cfg):
    """Wrap a DecoderLayer's forward to inject DMS eviction decisions into attention."""

    def new_forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=None,
        cache_position=None,
        position_embeddings=None,
        dms_state: DMSTrainingStateAux | None = None,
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


def _make_attention_forward_dms_aware(orig_forward, config, dms_cfg, layer_idx: int):
    """Wrap Qwen3Attention forward to add DMS eviction decisions."""

    def new_forward(
        self,
        pre_attn_norm_hidden_states: torch.Tensor,
        post_attn_norm_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        dms_state: DMSTrainingStateAux | None = None,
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


def inject_dms_into_model(
    model: Qwen3ForCausalLM,
    dms_cfg: Any,
) -> Qwen3ForCausalLM:
    """Inject DMS eviction adapter parameters into a Qwen3ForCausalLM model.

    Adds dms_proj_alpha and dms_proj_alpha_norm layers to each attention layer,
    replaces forward methods to support dms_state parameter and DMS loss computation.
    Only DMS adapter parameters receive gradients; all other weights are frozen.

    Args:
        model: Standard HuggingFace Qwen3ForCausalLM model.
        dms_cfg: DMS configuration with separate_alpha, alpha_scale, window_size, etc.

    Returns:
        Modified model with DMS support.
    """
    config = model.config

    for layer_idx, layer in enumerate(model.model.layers):
        _add_dms_adapter_to_layer(layer, config, layer_idx, dms_cfg)  # type: ignore

        orig_attn_forward = layer.self_attn.forward  # type: ignore
        layer.self_attn.forward = _make_attention_forward_dms_aware(  # type: ignore
            orig_attn_forward, config, dms_cfg, layer_idx
        ).__get__(layer.self_attn, type(layer.self_attn))

        orig_layer_forward = layer.forward
        layer.forward = _make_decoder_layer_forward_dms_aware(
            orig_layer_forward, config, dms_cfg
        ).__get__(layer, type(layer))

    orig_model_forward = model.model.forward
    model.model.forward = _make_model_forward_dms_aware(
        orig_model_forward, type(model.model), config, dms_cfg
    ).__get__(model.model, type(model.model))

    orig_lm_forward = model.forward
    model.forward = _make_causal_lm_forward_dms_aware(
        orig_lm_forward, type(model), config, dms_cfg
    ).__get__(model, type(model))

    disabled_grad, enabled_grad = _configure_gradients(model)
    logger.info(f"Disabled gradients for {len(disabled_grad)} params (backbone frozen)")
    logger.info(f"Enabled gradients for {len(enabled_grad)} params (DMS adapter)")
    for name in enabled_grad:
        logger.info(f"  Trainable: {name}")

    return model


def setup_compile_limit(compile_limit: int = 72):
    """Set torch.compile cache size limit for DMS layer compilation."""
    if torch._dynamo.config.cache_size_limit != compile_limit:
        logger.info(f"Setting torch.compile cache_size_limit to {compile_limit}")
        torch._dynamo.config.cache_size_limit = compile_limit


def get_student_model(
    model_args: Any,
    dms_cfg: Any,
    quant_cfg: Any,
) -> Qwen3ForCausalLM:
    """Load and configure a student model for DMS distillation training."""
    dtype = _dtype_from_string(model_args.dtype)
    logger.info(
        f"Loading student model from {model_args.name} "
        f"with dtype {dtype}"
    )

    from transformers import BitsAndBytesConfig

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

    # For FSDP + quantization, do NOT set device_map.  The FSDP-QLoRA pattern
    # (https://huggingface.co/docs/bitsandbytes/en/fsdp_qlora) loads the model
    # without explicit device placement and relies on
    # fsdp_cpu_ram_efficient_loading to load weights on CPU and let FSDP
    # scatter shards across GPUs during wrapping.
    model: Qwen3ForCausalLM = Qwen3ForCausalLM.from_pretrained(
        model_args.name,
        torch_dtype=dtype,
        **extra_load_kwargs,
    )

    if dms_cfg.separate_alpha:
        for name, param in model.named_parameters():
            if _DMS_PROJ_ALPHA_PATTERN in name and f"{_DMS_PROJ_ALPHA_PATTERN}_norm" not in name:
                logger.info(f"Zeroing out {name}")
                param.data.zero_()

    model = inject_dms_into_model(model, dms_cfg)

    # Explicitly place the model on the local rank's GPU so FSDP wrapping sees
    # consistent devices.  accelerate launch sets LOCAL_RANK before the process
    # starts; distributed is not yet initialized here, so we use the env var.
    if torch.cuda.is_available() and os.environ.get("LOCAL_RANK") is not None:
        local_rank = int(os.environ["LOCAL_RANK"])
        target_device = torch.device(f"cuda:{local_rank}")
        logger.info(f"Moving model to {target_device} for local rank {local_rank}")
        model = model.to(target_device)

    # Mark as having adapters attached so transformers Trainer allows fine-tuning
    # a quantized model. Our DMS adapters are trainable parameters injected into
    # the attention layers.
    if quant_cfg.enabled:
        model._hf_peft_config_loaded = True

    model.train()
    return model


def get_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    """Load a tokenizer for the specified model."""
    logger.info(f"Loading tokenizer from {model_name_or_path}")
    return cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(model_name_or_path))


def get_gumbel_dist(dtype, device):
    return torch.distributions.gumbel.Gumbel(
        loc=torch.tensor(0.0, dtype=dtype, device=device),
        scale=torch.tensor(1.0, dtype=dtype, device=device),
        validate_args=None,
    )


def str_to_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32 - 1)


def get_dms_noise(dist, device: torch.device, dms_state: DMSTrainingStateAux):
    """Generate Gumbel noise for DMS training.

    Seeds the RNG from process_index, grad_acc_step, and current_step
    so that noise is deterministic and reproducible across distributed workers.
    """
    with torch.random.fork_rng(devices=[device], enabled=True):
        seed = str_to_seed(
            f"{dms_state.process_index}_{dms_state.grad_acc_step}_{dms_state.current_step}"
        )
        torch.manual_seed(seed)
        a, b = [dist.sample(sample_shape=dms_state.kv_cache_shape).bfloat16() for _ in range(2)]
        return a - b


def dms_schedule(
    step: int,
    dms_initial_cr: float,
    dms_final_cr: float,
    final_step: int | None = None,
    max_steps: int | None = None,
) -> tuple[float, float]:
    """Compute target eviction fraction and compression ratio for the current step.

    The CR increases linearly from initial_cr to final_cr over final_step steps.
    The target eviction fraction is 1 - 1/CR.

    Returns:
        Tuple of (target_frac_to_close, compression_ratio).
    """
    effective_max = final_step if final_step is not None else (max_steps or 1000)
    progress = min(step / effective_max, 1.0)
    cr = dms_initial_cr + (dms_final_cr - dms_initial_cr) * progress
    frac = 1 - (1 / cr)
    return frac, cr


class DMSTrainerState:
    """Encapsulates training state shared between the trainer and the combined model."""

    def __init__(self):
        self.trainer: Trainer | None = None
        self.logs: dict[str, float] = {}
        self.grad_acc_step: int = 0

    def set_trainer(self, trainer: Trainer):
        self.trainer = trainer

    @property
    def step(self) -> int:
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        return self.trainer.state.global_step

    @property
    def process_index(self) -> int:
        assert self.trainer is not None, "Trainer not set. Call set_trainer() first."
        return self.trainer.args.process_index

    def reset_grad_acc_step(self):
        self.grad_acc_step = 0

    def increment_grad_acc_step(self):
        self.grad_acc_step += 1

    def update_logs(self, logs: dict[str, float]):
        self.logs = dict(**logs)


class DMSGradAccCallback(TrainerCallback):
    """Callback to track gradient accumulation steps for DMS noise seeding."""

    def __init__(self, trainer_state: DMSTrainerState):
        self.trainer_state = trainer_state

    def on_step_begin(self, *args, **kwargs):
        self.trainer_state.reset_grad_acc_step()

    def on_substep_end(self, *args, **kwargs):
        self.trainer_state.increment_grad_acc_step()


_HUMAN_LABELS: dict[str, str] = {
    "loss": "loss",
    "grad_norm": "gnorm",
    "learning_rate": "lr",
    "gl_distil_loss": "distil",
    "gl_dms_loss": "dms",
    "gl_dms_target_frac": "t_ev",
    "gl_dms_closed_frac": "ev",
    "gl_dms_target_cr": "tcr",
    "gl_dms_cr": "acr",
    "gl_input_tokens": "len",
    "epoch": "epoch",
}


class HumanReadableProgressCallback(ProgressCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and self.training_bar is not None:
            _ = logs.pop("total_flos", None) if logs else None
            step = state.global_step
            parts = []
            for key, label in _HUMAN_LABELS.items():
                val = logs.get(key) if logs else None
                if val is None:
                    continue
                if isinstance(val, (int, float)):
                    parts.append(f"{label}={val:g}")
            self.training_bar.write(f"[step {step}] {' | '.join(parts)}")


class ModifiedTrainer(Trainer):
    """Modified HuggingFace Trainer that gathers DMS logs across distributed processes."""

    def __init__(
        self,
        trainer_state: DMSTrainerState,
        tokenizer: PreTrainedTokenizerBase,
        dms_schedule_fn: Callable[[int], tuple[float, float]],
        process_vocab_using_chunk: int,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.trainer_state = trainer_state
        self.tokenizer = tokenizer
        self.dms_schedule_fn = dms_schedule_fn
        self.process_vocab_using_chunk = process_vocab_using_chunk
        self.remove_callback(ProgressCallback)
        self.add_callback(HumanReadableProgressCallback())
        self.add_callback(DMSGradAccCallback(trainer_state))

    def create_accelerator_and_postprocess(self) -> None:
        """Create accelerator and configure FSDP to shard both adapters and backbone."""
        super().create_accelerator_and_postprocess()

        if self.is_fsdp_enabled:
            import functools
            from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

            # Grab the unwrapped model so we can recognise lm_head by object identity.
            base_model = self.model_wrapped if hasattr(self, "model_wrapped") else self.model
            lm_head_mod = getattr(base_model, "lm_head", None)

            def _adapter_wrap_policy(module):
                # Wrap all leaf modules that carry a weight tensor.
                # This includes:
                #   - DMS adapter Linear layers (trainable)
                #   - Backbone Linear layers (frozen)
                #   - Backbone Linear4bit layers (frozen)
                #
                # With bnb_4bit_quant_storage=bfloat16, quantized weights are
                # stored as float tensors, so FSDP can shard Linear4bit layers
                # alongside regular Linear layers.
                #
                # We explicitly skip lm_head because FSDP+CheckpointWrapper
                # around the final projection causes a device-mismatch bug where
                # the activation lands on CPU while the reconstructed weight
                # is on GPU.
                if module is lm_head_mod:
                    return False
                is_leaf = len(list(module.named_children())) == 0
                has_weight = getattr(module, "weight", None) is not None
                return is_leaf and has_weight

            fsdp_plugin = self.accelerator.state.fsdp_plugin
            fsdp_plugin.auto_wrap_policy = functools.partial(
                lambda_auto_wrap_policy, lambda_fn=_adapter_wrap_policy
            )
            # Explicitly exclude lm_head from *any* FSDP management so its
            # weight stays a normal 2-D parameter and is not flattened into the
            # root FSDP unit (which would break its shape for F.linear).
            if lm_head_mod is not None:
                fsdp_plugin.ignored_modules = [lm_head_mod]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}

        result = distillation_forward(
            student_model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            tokenizer=self.tokenizer,
            dms_schedule_fn=self.dms_schedule_fn,
            current_step=self.trainer_state.step,
            grad_acc_step=self.trainer_state.grad_acc_step,
            process_index=self.trainer_state.process_index,
            process_vocab_using_chunk=self.process_vocab_using_chunk,
            forward_fn_kwargs_student={},
            forward_fn_kwargs_teacher={},
            **extra,
        )

        self.trainer_state.update_logs(
            {key: value.detach().clone().cpu().item() for key, value in result.items()}
        )

        return (result["loss"], result) if return_outputs else result["loss"]

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        """Save only DMS adapter weights, never the full backbone.

        Unwraps FSDP/DataParallel wrappers first.
        """
        import os

        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        model = self.model
        if hasattr(model, "module"):
            model = model.module

        state_dict = model.state_dict()
        adapter_state_dict = {}
        for key, value in state_dict.items():
            if _is_trainable_param(key):
                adapter_state_dict[key] = value

        save_path = os.path.join(output_dir, "adapter_model.bin")
        torch.save(adapter_state_dict, save_path)
        logger.info(f"Saved adapter weights to {save_path} ({len(adapter_state_dict)} tensors)")

    def log(self, logs: dict[str, float], start_time: float | None = None):
        custom_logs = dict(**self.trainer_state.logs)
        names = list(custom_logs.keys())
        values = [custom_logs[key] for key in names]

        if dist.is_initialized():
            values = torch.tensor(values, dtype=torch.float32, device=torch.cuda.current_device())
            dist.all_reduce(values, op=dist.ReduceOp.AVG)
            values = values.tolist()

        for key, value in zip(names, values, strict=True):
            logs["gl_" + key] = value

        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch
        output = {**logs, "step": self.state.global_step}
        self.state.log_history.append(output)
        self.callback_handler.on_log(self.args, self.state, self.control, logs)


@torch.compile()
def distillation_loss(
    student_raw_logits: torch.Tensor,
    teacher_raw_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    vocab_chunk: int,
):
    """Compute forward KL divergence distillation loss between student and teacher logits.

    Args:
        student_raw_logits: Student logits, shape [batch, seq, vocab].
        teacher_raw_logits: Teacher logits, shape [batch, seq, vocab].
        loss_mask: Boolean mask where True indicates positions to compute loss on.
        vocab_chunk: Chunk size for vocabulary processing (reduces peak memory).

    Returns:
        Scalar distillation loss.
    """
    assert student_raw_logits.ndim == 3
    assert teacher_raw_logits.shape == student_raw_logits.shape
    assert loss_mask.shape == student_raw_logits.shape[:2]
    assert loss_mask.dtype == torch.bool

    s_lse = torch.logsumexp(student_raw_logits.float(), dim=-1)
    t_lse = torch.logsumexp(teacher_raw_logits.float(), dim=-1)

    token_kl = torch.zeros_like(s_lse, dtype=torch.float32)
    vocab_size = student_raw_logits.shape[-1]

    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        s_chunk = student_raw_logits[..., start:end]
        t_chunk = teacher_raw_logits[..., start:end]
        s_logp = s_chunk.float() - s_lse[:, :, None]
        t_logp = t_chunk.float() - t_lse[:, :, None]
        token_kl = token_kl + (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)

    denom = loss_mask.sum().clamp_min(1)
    token_kl = token_kl.masked_fill(~loss_mask, 0.0)
    return token_kl.sum() / denom


@torch.compile()
def calc_lm_loss(
    student_raw_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_mask: torch.Tensor,
):
    """Compute language modeling cross-entropy loss for the student model."""
    assert student_raw_logits.ndim == 3
    assert input_ids.ndim == 2
    assert attention_mask.dtype == torch.bool
    assert eos_mask.dtype == torch.bool

    student_raw_logits = student_raw_logits[:, :-1, :]
    s_lse = torch.logsumexp(student_raw_logits, dim=-1)
    target_ids = input_ids[:, 1:]
    source_raw_logits = student_raw_logits.gather(dim=-1, index=target_ids[:, :, None])[:, :, 0]

    assert source_raw_logits.shape == s_lse.shape
    source_logp = source_raw_logits - s_lse

    neg_loss_mask = torch.logical_or(~attention_mask[:, :-1], ~attention_mask[:, 1:])
    neg_loss_mask = torch.logical_or(neg_loss_mask, ~eos_mask[:, :-1])
    source_logp = source_logp.masked_fill(neg_loss_mask, 0.0)

    return -source_logp.sum() / (~neg_loss_mask).sum().clamp_min(1)


def _prepare_dms_states(
    model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    dms_schedule_fn: Callable[[int], tuple[float, float]],
    process_index: int,
    current_step: int,
    grad_acc_step: int,
) -> tuple[DMSTrainingStateAux, DMSTrainingStateAux, float, float]:
    """Create teacher and student DMS states, plus schedule targets."""
    dms_target_frac, dms_target_cr = dms_schedule_fn(current_step)

    batch_size = input_ids.shape[0]
    num_layers: int = model.config.num_hidden_layers
    num_kv_heads: int = model.config.num_key_value_heads  # type: ignore
    seq_len = input_ids.shape[1]

    kv_cache_shape: tuple[int, int, int, int] = (num_layers, batch_size, num_kv_heads, seq_len)

    dms_state_student = DMSTrainingStateAux(
        target_frac_to_close=dms_target_frac,
        current_step=current_step,
        grad_acc_step=grad_acc_step,
        process_index=process_index,
        noise=None,
        right_padding_size=0,
        kv_cache_shape=kv_cache_shape,
        dms_teacher_mode=False,
    )

    dist_obj = get_gumbel_dist(dtype=torch.bfloat16, device=input_ids.device)
    dms_state_student.noise = get_dms_noise(dist_obj, input_ids.device, dms_state_student)

    dms_state_teacher = DMSTrainingStateAux(
        target_frac_to_close=None,
        current_step=current_step,
        grad_acc_step=grad_acc_step,
        process_index=process_index,
        noise=None,
        right_padding_size=0,
        kv_cache_shape=kv_cache_shape,
        dms_teacher_mode=True,
    )

    return dms_state_teacher, dms_state_student, dms_target_frac, dms_target_cr


def _run_teacher_forward(
    model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    dms_state_teacher: DMSTrainingStateAux,
    **kwargs: Any,
) -> torch.Tensor:
    """Run teacher forward (no eviction) and return logits."""
    with torch.no_grad():
        teacher_output = model(
            input_ids,
            attention_mask,
            dms_state=dms_state_teacher,
            **kwargs,
        )
    return teacher_output.logits


def _run_student_forward(
    model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    dms_state_student: DMSTrainingStateAux,
    **kwargs: Any,
) -> Any:
    """Run student forward (with eviction) and return output object."""
    return model(
        input_ids, attention_mask, dms_state=dms_state_student, **kwargs
    )


def distillation_forward(
    student_model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    dms_schedule_fn: Callable[[int], tuple[float, float]],
    process_index: int,
    tokenizer: PreTrainedTokenizerBase,
    current_step: int,
    grad_acc_step: int,
    process_vocab_using_chunk: int,
    **kwargs: Any,
):
    """Run the distillation forward pass with the student as its own teacher.

    The teacher run uses eviction disabled (dms_state with dms_teacher_mode=True)
    to produce reference logits. The student run uses Gumbel-noise-perturbed eviction
    decisions. Only the student model receives gradients.

    Args:
        student_model: Student model with DMS adapter.
        input_ids: Input token IDs.
        attention_mask: Boolean attention mask (True = not masked).
        dms_schedule_fn: Callable(step) -> (target_frac_to_close, cr).
        process_index: Process index in distributed training (for noise seeding).
        tokenizer: Tokenizer for detecting EOS tokens.
        current_step: Current global training step.
        grad_acc_step: Current gradient accumulation step within this step.
        process_vocab_using_chunk: Chunk size for vocabulary in distillation loss.
        **kwargs: Additional kwargs passed to both models.

    Returns:
        Dict with loss, dms_loss, distil_loss, and training metrics.
    """
    eos_mask = input_ids != tokenizer.eos_token_id
    distill_loss_mask = torch.logical_and(attention_mask, eos_mask)

    dms_state_teacher, dms_state_student, dms_target_frac, dms_target_cr = _prepare_dms_states(
        student_model, input_ids, dms_schedule_fn, process_index, current_step, grad_acc_step
    )

    teacher_logits = _run_teacher_forward(
        student_model, input_ids, attention_mask, dms_state_teacher, **kwargs
    )

    student_output = _run_student_forward(
        student_model, input_ids, attention_mask, dms_state_student, **kwargs
    )

    dms_loss = student_output.dms_loss
    if dms_loss is None:
        dms_loss = torch.tensor(0.0, device=input_ids.device)

    student_logits = student_output.logits

    distil_loss = torch_checkpoint.checkpoint(
        distillation_loss,
        student_logits,
        teacher_logits,
        distill_loss_mask,
        process_vocab_using_chunk,
        use_reentrant=False,
    )

    with torch.no_grad():
        lm_loss_detach = calc_lm_loss(
            student_logits.detach(), input_ids, attention_mask, eos_mask
        )

    loss = distil_loss + dms_loss

    dms_closed_frac_detach = student_output.dms_frac_closed.detach()
    if dms_closed_frac_detach is None:
        dms_closed_frac_detach = torch.tensor(0.0, device=input_ids.device)
    else:
        dms_closed_frac_detach = dms_closed_frac_detach.mean()

    dms_cr = (1 / torch.clamp(1.0 - dms_closed_frac_detach, min=1e-6)).item()
    seq_len = input_ids.shape[1]

    result = {
        "loss": loss,
        "dms_loss": dms_loss.detach(),
        "distil_loss": distil_loss.detach(),
        "dms_target_frac": torch.tensor(dms_target_frac, dtype=torch.float32, device=loss.device),
        "dms_closed_frac": dms_closed_frac_detach,
        "dms_target_cr": torch.tensor(dms_target_cr, dtype=torch.float32, device=loss.device),
        "dms_cr": torch.tensor(dms_cr, dtype=torch.float32, device=loss.device),
        "input_tokens": torch.tensor(seq_len, dtype=torch.int32, device=loss.device),
        "detached_lm_loss": lm_loss_detach,
        "positions_for_loss_calculation": distill_loss_mask.sum(),
        "positions_without_loss_calculation": (~distill_loss_mask).sum(),
        "eos_tokens": (~eos_mask).to(torch.int32).sum(),
        "masked_tokens": (~attention_mask).to(torch.int32).sum(),
    }

    return result
