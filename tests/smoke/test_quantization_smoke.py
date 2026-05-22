"""Smoke tests for quantization-enabled DMS training.

These tests use minimal mocks and verify the configuration + save/load paths
without downloading model weights or heavy data processing.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest
import torch

from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from qdms.training.backbones.qwen3 import Qwen3TrainingAdapter
from qdms.training.config import ModelConfig, QuantizationConfig, TrainingConfig
from qdms.training.train import get_student_model


@pytest.mark.smoke
def test_quantization_config_loading():
    """Quantization fields round-trip through YAML config."""
    yaml_text = """
model:
  name: test-model
  dtype: bfloat16
dms:
  window_size: 128
data:
  blend: "SyntheticTiny:1.0"
  max_length: 64
hf_trainer:
  output_dir: /tmp/test
quantization:
  enabled: true
  compute_dtype: float16
  double_quant: false
  quant_type: nf4
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_text)
        path = f.name
    try:
        cfg = TrainingConfig.from_yaml(path)
        assert cfg.quantization.enabled is True
        assert cfg.quantization.compute_dtype == "float16"
        assert cfg.quantization.double_quant is False
        assert cfg.quantization.quant_type == "nf4"
    finally:
        os.unlink(path)


@pytest.mark.smoke
@patch("qdms.training.backbones.qwen3.Qwen3ForCausalLM.from_pretrained")
def test_student_model_quantization_bitsandbytes(mock_from_pretrained):
    """get_student_model passes BitsAndBytesConfig when quantization is enabled."""
    mock_model = MagicMock()
    mock_model.__class__ = Qwen3ForCausalLM
    mock_model.named_parameters.return_value = []
    mock_model.model.layers = []
    mock_model.config = MagicMock()
    mock_model.config.num_hidden_layers = 2
    mock_model.config.num_key_value_heads = 2
    mock_from_pretrained.return_value = mock_model

    quant_cfg = QuantizationConfig(
        enabled=True,
        compute_dtype="bfloat16",
        double_quant=True,
        quant_type="nf4",
    )
    dms_cfg = MagicMock()
    dms_cfg.separate_alpha = False
    dms_cfg.alpha_scale = 1.0
    dms_cfg.initial_alpha_offset = 0.0
    dms_cfg.window_size = 32
    dms_cfg.disable_eviction = True
    dms_cfg.tau = 0.1
    dms_cfg.alpha_per = "head"
    dms_cfg.paged_attention_block_size = 64
    dms_cfg.preallocate_for_tokens = 128

    model_cfg = ModelConfig(name="fake/model", dtype="bfloat16")
    adapter = Qwen3TrainingAdapter()

    _ = get_student_model(adapter, model_cfg, dms_cfg, quant_cfg)

    call_kwargs = mock_from_pretrained.call_args.kwargs
    assert "quantization_config" in call_kwargs
    qc = call_kwargs["quantization_config"]
    assert qc.load_in_4bit is True
    assert qc.bnb_4bit_compute_dtype == torch.bfloat16
    assert qc.bnb_4bit_use_double_quant is True
    assert qc.bnb_4bit_quant_type == "nf4"
