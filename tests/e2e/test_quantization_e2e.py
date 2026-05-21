"""End-to-end test: quantization-enabled DMS training with a real model.

Downloads Qwen/Qwen3-0.6B (~1.2 GB) and runs a few training steps to verify
the full pipeline — bitsandbytes quantization, adapter injection,
distillation forward, and checkpoint saving — works end-to-end.
"""

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

# Force single-GPU for this test; bitsandbytes quantized models do not
# play well with DataParallel.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from qdms.training.config import TrainingConfig
from qdms.training.data import DatasetInfo, parse_blend_string
from qdms.training.train import train


def _synthetic_filter_fn(_):
    return True


def _synthetic_extract_fn(ds_elem):
    return {"conversation": ds_elem["conversation"]}


SyntheticTiny = DatasetInfo(
    args=("json",),
    kwargs={"data_files": None, "split": "train"},
    filter_fn=_synthetic_filter_fn,
    extract_fn=_synthetic_extract_fn,
    caching_enabled=False,
)

_SYNTHETIC_REGISTRY = {"SyntheticTiny": SyntheticTiny}


@pytest.fixture(scope="session")
def qwen3_0_6b_model_and_tokenizer():
    """Download the real Qwen3-0.6B model and tokenizer (shared across tests)."""
    model_name = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = Qwen3ForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    return model, tokenizer


@pytest.mark.e2e
@pytest.mark.timeout(600)
def test_quantized_training_e2e(qwen3_0_6b_model_and_tokenizer):
    """Full E2E: quantized student, student-as-teacher, adapter-only checkpoint."""
    model, tokenizer = qwen3_0_6b_model_and_tokenizer

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        model_dir = tmpdir / "model"
        model_dir.mkdir()
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

        # Write a tiny synthetic JSONL dataset
        dataset_json = tmpdir / "data.jsonl"
        samples = []
        for i in range(8):
            samples.append(
                {
                    "conversation": [
                        {"role": "user", "content": f"What is {i} + {i}?"},
                        {"role": "assistant", "content": f"The answer is {i + i}."},
                    ]
                }
            )
        with open(dataset_json, "w") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")

        SyntheticTiny.kwargs["data_files"] = str(dataset_json)

        output_dir = tmpdir / "outputs"
        output_dir.mkdir()

        config_yaml = f"""
model:
  name: {model_dir}
  dtype: bfloat16

dms:
  alpha_scale: 100.0
  initial_alpha_offset: 5.0
  window_size: 32
  disable_eviction: false
  separate_alpha: true
  alpha_per: head
  tau: 0.1
  initial_cr: 1.0
  final_cr: 4.0
  final_step: 4
  preallocate_for_tokens: 256
  paged_attention_block_size: 64

data:
  blend: "SyntheticTiny:1.0"
  train_samples: 8
  max_length: 64
  concat_always_start_new: true
  process_vocab_using_chunk: 128

hf_trainer:
  output_dir: {output_dir}
  run_name: test_quantized_e2e
  max_steps: 3
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 1
  learning_rate: 3.0e-5
  weight_decay: 0.0
  warmup_steps: 0
  lr_scheduler_type: constant
  save_strategy: "no"
  logging_strategy: steps
  logging_steps: 1
  gradient_checkpointing: false
  tf32: false
  bf16: true
  adam_beta1: 0.9
  adam_beta2: 0.95
  max_grad_norm: 1.0
  seed: 42
  report_to: none

quantization:
  enabled: true
  compute_dtype: float32
  double_quant: true
  quant_type: nf4
"""
        config_path = tmpdir / "config.yaml"
        with open(config_path, "w") as f:
            f.write(config_yaml.strip() + "\n")

        cfg = TrainingConfig.from_yaml(config_path)
        assert cfg.quantization.enabled is True

        # Use explicit registry to avoid mutating global state
        blend_elements = parse_blend_string("SyntheticTiny:1.0", registry=_SYNTHETIC_REGISTRY)
        train(cfg, dataset_registry=_SYNTHETIC_REGISTRY)

        # Verify adapter-only checkpoint was saved
        adapter_path = output_dir / "adapter_model.bin"
        assert adapter_path.exists(), "Adapter checkpoint not found"
        adapter_ckpt = torch.load(adapter_path)
        assert any("dms_proj_alpha" in k for k in adapter_ckpt.keys())
        assert all("backbone" not in k for k in adapter_ckpt.keys())

        print("E2E quantized training test passed!")
