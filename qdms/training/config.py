"""YAML config loading for DMS training.

Config file format mirrors NVIDIA's DMS training config:
    model:
      name: Qwen/Qwen3-8B
      dtype: float32
    dms:
      alpha_scale: 100.0
      initial_alpha_offset: 5.0
      window_size: 512
      disable_eviction: false
      separate_alpha: true
      alpha_per: head
      tau: 0.1
      initial_cr: 1.0
      final_cr: 16.0
      final_step: 510
    data:
      blend: "OpenR1Math220k:1.0"
      train_samples: 4000
      max_length: 32768
      concat_always_start_new: true
      process_vocab_using_chunk: 4096
      tokenizer_kwargs:
        enable_thinking: true
    hf_trainer:
      output_dir: outputs/qwen3_8b
      run_name: dms_qwen3_8b
      max_steps: 544
      per_device_train_batch_size: 1
      ...
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"

    @property
    def model_name_or_path(self) -> str:
        return self.name


@dataclass
class DMSConfig:
    alpha_scale: float = 100.0
    initial_alpha_offset: float = 5.0
    window_size: int = 512
    disable_eviction: bool = False
    separate_alpha: bool = True
    alpha_per: str = "head"
    tau: float = 0.1
    initial_cr: float = 1.0
    final_cr: float = 16.0
    final_step: int | None = None
    manual_inference_mode: bool = False
    chunked_prefill: int | None = None
    preallocate_for_tokens: int = 4096
    paged_attention_block_size: int = 256
    compile_limit: int | None = 72


@dataclass
class DataConfig:
    blend: str = "OpenR1Math220k:1.0"
    train_samples: int = 4000
    max_length: int = 32768
    concat_always_start_new: bool = True
    process_vocab_using_chunk: int = 4096
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class QuantizationConfig:
    enabled: bool = False
    compute_dtype: str = "bfloat16"
    double_quant: bool = True
    quant_type: str = "nf4"


@dataclass
class HFTrainerConfig:
    output_dir: str = "outputs/default"
    run_name: str | None = None
    max_steps: int = 100
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-5
    weight_decay: float = 0.0
    warmup_steps: int = 0
    lr_scheduler_type: str = "constant"
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    logging_strategy: str = "steps"
    logging_steps: int = 1
    gradient_checkpointing: bool = False
    tf32: bool = False
    bf16: bool = True
    save_safetensors: bool = False
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    max_grad_norm: float = 1.0
    seed: int = 42
    fsdp: str | None = None
    fsdp_config: dict[str, Any] | None = None
    resume_from_checkpoint: str | None = None
    report_to: str = "none"


@dataclass
class TrainingConfig:
    model: ModelConfig
    dms: DMSConfig
    data: DataConfig
    hf_trainer: HFTrainerConfig
    quantization: QuantizationConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load training config from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            raw = yaml.safe_load(f)

        model_cfg = ModelConfig(**raw.get("model", {}))
        dms_cfg = DMSConfig(**raw.get("dms", {}))
        data_cfg = DataConfig(**raw.get("data", {}))
        hf_cfg = HFTrainerConfig(**raw.get("hf_trainer", {}))
        quant_cfg = QuantizationConfig(**raw.get("quantization", {}))

        return cls(
            model=model_cfg,
            dms=dms_cfg,
            data=data_cfg,
            hf_trainer=hf_cfg,
            quantization=quant_cfg,
        )

    def to_hf_training_arguments(self) -> dict[str, Any]:
        """Convert hf_trainer section to dict suitable for HFTrainingArguments."""
        cfg = self.hf_trainer
        result: dict[str, Any] = {
            "output_dir": cfg.output_dir,
            "max_steps": cfg.max_steps,
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "warmup_steps": cfg.warmup_steps,
            "lr_scheduler_type": cfg.lr_scheduler_type,
            "save_strategy": cfg.save_strategy,
            "save_steps": cfg.save_steps,
            "save_total_limit": cfg.save_total_limit,
            "logging_strategy": cfg.logging_strategy,
            "logging_steps": cfg.logging_steps,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "tf32": cfg.tf32,
            "bf16": cfg.bf16,
            "adam_beta1": cfg.adam_beta1,
            "adam_beta2": cfg.adam_beta2,
            "max_grad_norm": cfg.max_grad_norm,
            "seed": cfg.seed,
            "resume_from_checkpoint": cfg.resume_from_checkpoint,
            "report_to": cfg.report_to,
        }
        if cfg.run_name:
            result["run_name"] = cfg.run_name
        if cfg.fsdp:
            result["fsdp"] = cfg.fsdp
        if cfg.fsdp_config:
            result["fsdp_config"] = cfg.fsdp_config
        return result
