"""QDMS training module — DMS adapter retrofitting pipeline."""

from .config import TrainingConfig, ModelConfig, DMSConfig, DataConfig, HFTrainerConfig
from .data import DataBlend, DatasetInfo, ConfiguredTokenizer
from .engine import (
    CombinedModel,
    DMSTrainerState,
    DMSGradAccCallback,
    ModifiedTrainer,
    distillation_loss,
    dms_schedule,
    get_student_model,
    get_teacher_model,
    get_tokenizer,
    setup_compile_limit,
)

__all__ = [
    "TrainingConfig",
    "ModelConfig",
    "DMSConfig",
    "DataConfig",
    "HFTrainerConfig",
    "DataBlend",
    "DatasetInfo",
    "ConfiguredTokenizer",
    "CombinedModel",
    "DMSTrainerState",
    "DMSGradAccCallback",
    "ModifiedTrainer",
    "distillation_loss",
    "dms_schedule",
    "get_student_model",
    "get_teacher_model",
    "get_tokenizer",
    "setup_compile_limit",
]