"""QDMS training module — DMS adapter retrofitting pipeline."""

from qdms.training.backbone_adapter import BackboneAdapter
from qdms.training.backbones.qwen3 import Qwen3TrainingAdapter
from qdms.training.config import (
    DataConfig,
    DMSConfig,
    HFTrainerConfig,
    ModelConfig,
    QuantizationConfig,
    TrainingConfig,
)
from qdms.training.data import ConfiguredTokenizer, DataBlend, DatasetInfo, DatasetLoader
from qdms.training.losses import calc_lm_loss, distillation_loss
from qdms.training.schedule import dms_schedule
from qdms.training.trainer import (
    DMSGradAccCallback,
    DMSTrainerState,
    ModifiedTrainer,
)
from qdms.training.train import get_student_model, setup_compile_limit

__all__ = [
    "TrainingConfig",
    "ModelConfig",
    "DMSConfig",
    "DataConfig",
    "HFTrainerConfig",
    "QuantizationConfig",
    "BackboneAdapter",
    "Qwen3TrainingAdapter",
    "DataBlend",
    "DatasetInfo",
    "DatasetLoader",
    "ConfiguredTokenizer",
    "DMSTrainerState",
    "DMSGradAccCallback",
    "ModifiedTrainer",
    "distillation_loss",
    "calc_lm_loss",
    "dms_schedule",
    "get_student_model",
    "setup_compile_limit",
]
