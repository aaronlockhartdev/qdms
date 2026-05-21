"""CLI entry point for DMS training.

Usage:
    python -m qdms.training --config configs/qwen3_8b.yaml

    python -m qdms.training --config configs/qwen3_8b.yaml --resume
"""

import argparse
from pathlib import Path

from qdms.training.config import TrainingConfig
from qdms.training.train import train, resolve_checkpoint
from qdms.training.config import HFTrainerConfig


def main():
    parser = argparse.ArgumentParser(
        description="Train a DMS adapter for KV cache compression via logit distillation."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (see docs/adr/0002-clean-room-training.md for format).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in the output directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit checkpoint path to resume from. Overrides --resume.",
    )

    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    cfg: TrainingConfig = TrainingConfig.from_yaml(cfg_path)

    resume_path: str | None = None
    if args.checkpoint:
        resume_path = args.checkpoint
    elif args.resume:
        resume_path = resolve_checkpoint("auto", cfg.hf_trainer.output_dir)
        if resume_path is None:
            print(f"Warning: --resume specified but no checkpoint found in {cfg.hf_trainer.output_dir}. Starting fresh.")
    elif cfg.hf_trainer.resume_from_checkpoint and cfg.hf_trainer.resume_from_checkpoint != "auto":
        resume_path = cfg.hf_trainer.resume_from_checkpoint
    elif cfg.hf_trainer.resume_from_checkpoint == "auto":
        resume_path = resolve_checkpoint("auto", cfg.hf_trainer.output_dir)

    train(cfg, resume_from_checkpoint=resume_path)


if __name__ == "__main__":
    main()