"""Backbone adapter seam for DMS training.

An adapter encapsulates everything that is model-family-specific:
loading, DMS retrofitting, gradient configuration, and checkpoint saving.
"""

from typing import Any, Protocol

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


class BackboneAdapter(Protocol):
    """Load a pre-trained backbone model and retrofit it for DMS training."""

    def load_model(self, model_args: Any, quant_cfg: Any) -> PreTrainedModel:
        """Load the backbone model (optionally quantized) from disk."""
        ...

    def prepare_for_dms(self, model: PreTrainedModel, dms_cfg: Any) -> PreTrainedModel:
        """Inject DMS adapters and replace forward methods.

        Must return the modified model.
        """
        ...

    def is_adapter_param(self, name: str) -> bool:
        """Return True if a parameter name identifies a DMS adapter parameter."""
        ...

    def configure_gradients(self, model: PreTrainedModel) -> tuple[list[str], list[str]]:
        """Freeze backbone weights and enable gradients for adapter parameters.

        Returns two lists: (frozen_param_names, trainable_param_names).
        """
        ...

    def get_tokenizer(self, model_name_or_path: str) -> PreTrainedTokenizerBase:
        """Load a tokenizer for the specified model."""
        ...
