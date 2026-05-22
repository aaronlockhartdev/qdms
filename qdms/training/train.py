"""Main DMS training script.

Usage:
    python -m qdms.training.train --config configs/qwen3_8b.yaml

Or via the CLI:
    python -m qdms.training --config configs/qwen3_8b.yaml

Resuming from checkpoint:
    python -m qdms.training.train --config configs/qwen3_8b.yaml --resume
"""

import os
from pathlib import Path
from typing import Any

import torch
from transformers import TrainingArguments

from qdms.core.logging import get_logger
from qdms.training.backbone_adapter import BackboneAdapter
from qdms.training.backbones.qwen3 import Qwen3TrainingAdapter
from qdms.training.config import TrainingConfig
from qdms.training.data import ConfiguredTokenizer, DataBlend, DatasetLoader, parse_blend_string
from qdms.training.schedule import dms_schedule
from qdms.training.trainer import DMSTrainerState, ModifiedTrainer

logger = get_logger("Trainer")


def setup_compile_limit(compile_limit: int = 72):
    """Set torch.compile cache size limit for DMS layer compilation."""
    if torch._dynamo.config.cache_size_limit != compile_limit:
        logger.info(f"Setting torch.compile cache_size_limit to {compile_limit}")
        torch._dynamo.config.cache_size_limit = compile_limit


def get_student_model(
    adapter: BackboneAdapter,
    model_cfg: Any,
    dms_cfg: Any,
    quant_cfg: Any,
):
    """Load and configure a student model for DMS distillation training."""
    model = adapter.load_model(model_cfg, quant_cfg)
    model = adapter.prepare_for_dms(model, dms_cfg)

    if torch.cuda.is_available() and os.environ.get("LOCAL_RANK") is not None:
        local_rank = int(os.environ["LOCAL_RANK"])
        target_device = torch.device(f"cuda:{local_rank}")
        logger.info(f"Moving model to {target_device} for local rank {local_rank}")
        model = model.to(target_device)

    if quant_cfg.enabled:
        model._hf_peft_config_loaded = True

    model.train()
    return model


def train(
    cfg: TrainingConfig,
    resume_from_checkpoint: str | None = None,
    dataset_registry: dict[str, Any] | None = None,
) -> None:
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

    adapter = Qwen3TrainingAdapter()

    logger.info(f"Loading tokenizer from {model_cfg.name}")
    tokenizer = adapter.get_tokenizer(model_cfg.name)

    tokenizer_kwargs = data_cfg.tokenizer_kwargs or {}
    chat_template_kwargs = tokenizer_kwargs.get("chat_template", {})
    encode_kwargs = tokenizer_kwargs.get("encode", {})

    configured_tokenizer = ConfiguredTokenizer(
        tokenizer=tokenizer,
        apply_chat_template_kwargs=chat_template_kwargs,
        encode_kwargs=encode_kwargs,
    )

    logger.info("Building data blend")
    blend_elements = parse_blend_string(data_cfg.blend, registry=dataset_registry)
    loader = DatasetLoader(
        configured_tokenizer=configured_tokenizer,
        concat_up_to=data_cfg.max_length,
        shuffle_seed=trainer_cfg.seed,
        concat_always_start_new=data_cfg.concat_always_start_new,
    )
    datasets = [loader.load(element.dataset) for element in blend_elements]
    data_blend = DataBlend(
        datasets=datasets,
        weights=[element.weight for element in blend_elements],
        train_samples=data_cfg.train_samples,
        seed=trainer_cfg.seed,
    )

    def make_dms_schedule(step: int) -> tuple[float, float]:
        return dms_schedule(
            step=step,
            dms_initial_cr=dms_cfg.initial_cr,
            dms_final_cr=dms_cfg.final_cr,
            final_step=dms_cfg.final_step,
        )

    logger.info("Loading student model")
    student_model = get_student_model(adapter, model_cfg, dms_cfg, cfg.quantization)

    trainer_state = DMSTrainerState()

    hf_args_dict = cfg.to_hf_training_arguments()
    if resume_from_checkpoint is not None:
        hf_args_dict["resume_from_checkpoint"] = resume_from_checkpoint
    elif trainer_cfg.resume_from_checkpoint:
        hf_args_dict["resume_from_checkpoint"] = trainer_cfg.resume_from_checkpoint

    training_args = TrainingArguments(**hf_args_dict)

    trainer = ModifiedTrainer(
        trainer_state=trainer_state,
        tokenizer=tokenizer,
        dms_schedule_fn=make_dms_schedule,
        process_vocab_using_chunk=data_cfg.process_vocab_using_chunk,
        adapter=adapter,
        model=student_model,
        args=training_args,
        train_dataset=data_blend,
        data_collator=_dms_data_collator,
    )

    trainer_state.set_trainer(trainer)

    logger.info("Starting training")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    logger.info("Training complete, saving last checkpoint")
    trainer.save_model()
    trainer.save_state()


def _dms_data_collator(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate a batch of tokenized examples by padding to max length."""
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
