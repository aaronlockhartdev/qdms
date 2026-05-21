"""QDMS — Dynamic Memory Sparsification for inference-time KV cache compression.

The package is split into:
- qdms.core — shared cache, attention, and training state primitives
- qdms.training — DMS adapter retrofitting pipeline
- qdms.inference — DMS-aware inference serving engine
"""

import qdms.core

__all__ = ["core", "training", "inference"]
