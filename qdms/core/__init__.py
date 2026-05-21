"""QDMS shared core package — cache, attention, gating, and training state primitives.

Import via `qdms.core` rather than directly from `qdms`.
"""

from qdms.core.attention import DMSAttentionResult
from qdms.core.cache import DMSCache, DMSCombinedCacheLayer, DMSPagedCacheLayer, Mode
from qdms.core.gating import get_gating_with_noise
from qdms.core.logging import get_logger
from qdms.core.output_types import (
    DMSBaseModelOutputWithPastAndCR,
    DMSCausalLMOutputWithPastAndCR,
)
from qdms.core.training_state import DMSTrainingStateAux

__all__ = [
    "get_logger",
    "DMSTrainingStateAux",
    "DMSBaseModelOutputWithPastAndCR",
    "DMSCausalLMOutputWithPastAndCR",
    "get_gating_with_noise",
    "DMSCache",
    "Mode",
    "DMSCombinedCacheLayer",
    "DMSPagedCacheLayer",
    "DMSAttentionResult",
]
