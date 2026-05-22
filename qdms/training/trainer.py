"""Modified HuggingFace Trainer and DMS training forward pass."""

import os
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from torch.utils import checkpoint as torch_checkpoint
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProgressCallback,
    Trainer,
    TrainerCallback,
)

from qdms.core import DMSTrainingStateAux, DMSCache, Mode
from qdms.core.gating import get_gating_with_noise
from qdms.core.logging import get_logger
from qdms.training.backbone_adapter import BackboneAdapter
from qdms.training.losses import calc_lm_loss, distillation_loss
from qdms.training.schedule import dms_schedule, get_dms_noise, get_gumbel_dist

logger = get_logger("Trainer")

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
        adapter: BackboneAdapter,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.trainer_state = trainer_state
        self.tokenizer = tokenizer
        self.dms_schedule_fn = dms_schedule_fn
        self.process_vocab_using_chunk = process_vocab_using_chunk
        self.adapter = adapter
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
            base_model = (
                self.model_wrapped if hasattr(self, "model_wrapped") else self.model
            )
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

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        extra = {
            k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")
        }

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
        if output_dir is None:
            output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        model = self.model
        if hasattr(model, "module"):
            model = model.module

        state_dict = model.state_dict()
        adapter_state_dict = {}
        for key, value in state_dict.items():
            if self.adapter.is_adapter_param(key):
                adapter_state_dict[key] = value

        save_path = os.path.join(output_dir, "adapter_model.bin")
        torch.save(adapter_state_dict, save_path)
        logger.info(
            f"Saved adapter weights to {save_path} ({len(adapter_state_dict)} tensors)"
        )

    def log(self, logs: dict[str, float], start_time: float | None = None):
        custom_logs = dict(**self.trainer_state.logs)
        names = list(custom_logs.keys())
        values = [custom_logs[key] for key in names]

        if dist.is_initialized():
            values = torch.tensor(
                values, dtype=torch.float32, device=torch.cuda.current_device()
            )
            dist.all_reduce(values, op=dist.ReduceOp.AVG)
            values = values.tolist()

        for key, value in zip(names, values, strict=True):
            logs["gl_" + key] = value

        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch
        output = {**logs, "step": self.state.global_step}
        self.state.log_history.append(output)
        self.callback_handler.on_log(self.args, self.state, self.control, logs)


def _prepare_dms_states(
    model: PreTrainedModel,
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

    kv_cache_shape: tuple[int, int, int, int] = (
        num_layers,
        batch_size,
        num_kv_heads,
        seq_len,
    )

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
    dms_state_student.noise = get_dms_noise(
        dist_obj, input_ids.device, dms_state_student
    )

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


def distillation_forward(
    student_model: PreTrainedModel,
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

    dms_state_teacher, dms_state_student, dms_target_frac, dms_target_cr = (
        _prepare_dms_states(
            student_model,
            input_ids,
            dms_schedule_fn,
            process_index,
            current_step,
            grad_acc_step,
        )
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

    return {
        "loss": loss,
        "dms_loss": dms_loss.detach(),
        "distil_loss": distil_loss.detach(),
        "dms_target_frac": torch.tensor(
            dms_target_frac, dtype=torch.float32, device=loss.device
        ),
        "dms_closed_frac": dms_closed_frac_detach,
        "dms_target_cr": torch.tensor(
            dms_target_cr, dtype=torch.float32, device=loss.device
        ),
        "dms_cr": torch.tensor(dms_cr, dtype=torch.float32, device=loss.device),
        "input_tokens": torch.tensor(seq_len, dtype=torch.int32, device=loss.device),
        "detached_lm_loss": lm_loss_detach,
        "positions_for_loss_calculation": distill_loss_mask.sum(),
        "positions_without_loss_calculation": (~distill_loss_mask).sum(),
        "eos_tokens": (~eos_mask).to(torch.int32).sum(),
        "masked_tokens": (~attention_mask).to(torch.int32).sum(),
    }


def _run_teacher_forward(
    model: PreTrainedModel,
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
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    dms_state_student: DMSTrainingStateAux,
    **kwargs: Any,
) -> Any:
    """Run student forward (with eviction) and return output object."""
    return model(input_ids, attention_mask, dms_state=dms_state_student, **kwargs)
