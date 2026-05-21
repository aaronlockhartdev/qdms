"""DMS training state auxiliary data carried through the forward pass."""

from dataclasses import dataclass

import torch


@dataclass
class DMSTrainingStateAux:
    """Auxiliary state for DMS training, passed through the forward pass.

    Attributes:
        dms_teacher_mode: Whether the model is in teacher mode (eviction disabled).
        target_frac_to_close: Target fraction of KV pairs to evict (1 - 1/CR).
        current_step: Current training step.
        grad_acc_step: Gradient accumulation step within the current step.
        process_index: Index of the current process in distributed training.
        noise: Gumbel noise tensor per layer, shape [num_layers, batch, num_kv_heads, seq].
        right_padding_size: Right padding size per batch item.
        kv_cache_shape: Tuple (num_layers, batch, num_kv_heads, seq_len) for noise shape.
    """

    dms_teacher_mode: bool
    target_frac_to_close: float | None
    current_step: int
    grad_acc_step: int
    process_index: int
    noise: torch.Tensor | None
    right_padding_size: int
    kv_cache_shape: tuple[int, int, int, int]
