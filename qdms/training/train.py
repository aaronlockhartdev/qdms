"""Main DMS training script.

Usage:
    python -m qdms.training.train --config configs/qwen3_8b.yaml

Or via the CLI:
    python -m qdms.training --config configs/qwen3_8b.yaml

Resuming from checkpoint:
    python -m qdms.training.train --config configs/qwen3_8b.yaml --resume
"""

from pathlib import Path
from typing import Any

import torch
from transformers import TrainingArguments

from qdms.core.logging import get_logger
from qdms.training.config import TrainingConfig, ModelConfig, DMSConfig
from qdms.training.data import ConfiguredTokenizer, DataBlend, parse_blend_string
from qdms.training.engine import (
    CombinedModel,
    DMSDMSConfig,
    DMSTrainerState,
    DMSGradAccCallback,
    ModifiedTrainer,
    TrainingLogCallback,
    dms_schedule,
    get_student_model,
    get_teacher_model,
    get_tokenizer,
    setup_compile_limit,
)

logger = get_logger("Trainer")


def train(cfg: TrainingConfig, resume_from_checkpoint: str | None = None) -> None:
    """Run DMS retrofitting training.

    Args:
        cfg: Training configuration loaded from YAML.
        resume_from_checkpoint: Checkpoint path to resume from, or None for fresh start.
    """
    model_cfg = cfg.model
    dms_cfg = cfg.dms
    data_cfg = cfg.data
    trainer_cfg = cfg.hf_trainer

    if dms_cfg.compile_limit is not None:
        setup_compile_limit(dms_cfg.compile_limit)

    model_args = ModelConfig(name=model_cfg.name, dtype=model_cfg.dtype)
    teacher_args = ModelConfig(name=model_cfg.name, dtype=model_cfg.dtype)

    from dataclasses import dataclass
    @dataclass
    class DistArgs:
        student: ModelConfig
        teacher: ModelConfig

    dist_args = DistArgs(student=model_args, teacher=teacher_args)

    dms_engine_cfg = DMSDMSConfig(
        separate_alpha=dms_cfg.separate_alpha,
        alpha_scale=dms_cfg.alpha_scale,
        initial_alpha_offset=dms_cfg.initial_alpha_offset,
        window_size=dms_cfg.window_size,
        disable_eviction=dms_cfg.disable_eviction,
        tau=dms_cfg.tau,
        alpha_per=dms_cfg.alpha_per,
        paged_attention_block_size=dms_cfg.paged_attention_block_size,
        preallocate_for_tokens=dms_cfg.preallocate_for_tokens,
    )

    logger.info(f"Loading tokenizer from {model_cfg.name}")
    tokenizer = get_tokenizer(model_args)

    tokenizer_kwargs = data_cfg.tokenizer_kwargs or {}
    chat_template_kwargs = tokenizer_kwargs.get("chat_template", {})
    encode_kwargs = tokenizer_kwargs.get("encode", {})

    configured_tokenizer = ConfiguredTokenizer(
        tokenizer=tokenizer,
        apply_chat_template_kwargs=chat_template_kwargs,
        encode_kwargs=encode_kwargs,
    )

    logger.info("Building data blend")
    blend_elements = parse_blend_string(data_cfg.blend)
    data_blend = DataBlend(
        data_blend_elements=blend_elements,
        configured_tokenizer=configured_tokenizer,
        train_samples=data_cfg.train_samples,
        seed=trainer_cfg.seed,
        concat_up_to=data_cfg.max_length,
        concat_always_start_new=data_cfg.concat_always_start_new,
    )

    def make_dms_schedule(step: int) -> tuple[float, float]:
        return dms_schedule(
            step=step,
            dms_initial_cr=dms_cfg.initial_cr,
            dms_final_cr=dms_cfg.final_cr,
            final_step=dms_cfg.final_step,
        )

    logger.info("Loading student model")
    student_model = get_student_model(dist_args, dms_engine_cfg)

    logger.info("Loading teacher model (eviction disabled)")
    teacher_model = get_teacher_model(dist_args)

    trainer_state = DMSTrainerState()

    combined_model = CombinedModel(
        student_model=student_model,
        teacher_model=teacher_model,
        trainer_state=trainer_state,
        dms_schedule_fn=make_dms_schedule,
        student_is_teacher=True,
        tokenizer=tokenizer,
        process_vocab_using_chunk=data_cfg.process_vocab_using_chunk,
        forward_fn_kwargs_student={},
        forward_fn_kwargs_teacher={},
    )

    hf_args_dict = cfg.to_hf_training_arguments()
    if resume_from_checkpoint is not None:
        hf_args_dict["resume_from_checkpoint"] = resume_from_checkpoint
    elif trainer_cfg.resume_from_checkpoint:
        hf_args_dict["resume_from_checkpoint"] = trainer_cfg.resume_from_checkpoint

    training_args = TrainingArguments(**hf_args_dict)

    compute_dtype = torch.bfloat16 if trainer_cfg.bf16 else torch.float32
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def data_collator(batch):
        input_ids = [x["input_ids"] for x in batch]
        attention_masks = [x["attention_mask"] for x in batch]
        max_len = max(len(ids) for ids in input_ids)

        padded_input_ids = torch.stack([
            torch.cat([torch.tensor(ids, dtype=torch.long), torch.zeros(max_len - len(ids), dtype=torch.long)])
            for ids in input_ids
        ])
        padded_attention_mask = torch.stack([
            torch.cat([torch.tensor(mask, dtype=torch.bool), torch.zeros(max_len - len(mask), dtype=torch.bool)])
            for mask in attention_masks
        ])
        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
        }

    trainer = ModifiedTrainer(
        trainer_state=trainer_state,
        model=combined_model,
        args=training_args,
        train_dataset=data_blend,
        data_collator=data_collator,
        compute_loss_func=None,
    )

    from dataclasses import asdict

    trainer.add_callback(
        TrainingLogCallback(
            output_dir=cfg.hf_trainer.output_dir,
            config_dict=asdict(cfg),
        )
    )

    trainer_state.set_trainer(trainer)

    logger.info("Starting training")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    logger.info("Training complete, saving last checkpoint")
    trainer.save_model()
    trainer.save_state()


def resolve_checkpoint(path: str | None, output_dir: str) -> str | None:
    """Resolve checkpoint path for resume.

    Args:
        path: Explicit checkpoint path, "auto", or None.
        output_dir: Output directory to search for checkpoints.

    Returns:
        Resolved checkpoint path or None.
    """
    if path is None or path == "auto":
        ckpt_dir = Path(output_dir)
        if not ckpt_dir.exists():
            return None
        checkpoints = sorted(ckpt_dir.glob("checkpoint-*"))
        if not checkpoints:
            return None
        return str(checkpoints[-1])
    return path