"""DMS-aware output types extending transformers BaseModelOutput and CausalLMOutput."""

from dataclasses import dataclass

import torch
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)


@dataclass
class DMSBaseModelOutputWithPastAndCR(BaseModelOutputWithPast):
    """DMS base model output with compression ratio info.

    Attributes:
        cr: Compression ratio (cache_without_compression / cache_with_compression).
        dms_frac_closed: Per-head average fraction of tokens soft-evicted by DMS.
    """

    cr: float | None = None
    dms_frac_closed: torch.Tensor | None = None


@dataclass
class DMSCausalLMOutputWithPastAndCR(CausalLMOutputWithPast):
    """DMS causal LM output with compression ratio and DMS loss info.

    Attributes:
        cr: Compression ratio.
        dms_loss: Auxiliary compression loss (L1 penalty encouraging target CR).
        dms_frac_closed: Per-head average fraction of tokens soft-evicted by DMS.
    """

    cr: float | None = None
    dms_loss: torch.Tensor | None = None
    dms_frac_closed: torch.Tensor | None = None
