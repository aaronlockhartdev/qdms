# Clean-room implementation of DMS training, not code vendoring

The training module (`qdms.training`) is built from scratch with heavy reference to NVIDIA's DMS implementation, rather than vendoring the upstream code directly.

The primary concern is licensing: NVIDIA's `Model-Optimizer/experimental/dms` code is Apache 2.0 licensed. Vendoring it into an MIT-licensed codebase creates a licensing entanglement that complicates redistribution and forces the project to maintain Apache 2.0 compliance for the vendored files.

A secondary benefit is architectural integration: starting from scratch lets us design the training module to share the `qdms` core cache/attention primitives from the beginning, rather than adapting NVIDIA's standalone `dms` package after the fact.

**Considered options:**

1. **Vendor NVIDIA's dms/ directly** — fastest path to a working training module. Rejected due to Apache 2.0 vs MIT license conflict.
2. **Depend on an installed NVIDIA DMS package** — zero code to maintain. Rejected: NVIDIA's package is experimental, not published on PyPI, and tightly coupled to a specific Docker/PyTorch container version.
3. **Clean-room implementation** (chosen) — build from scratch referencing NVIDIA's architecture, algorithms, and config format, but not copying source files.

**What "heavy reference" means in practice:**

- Data structures and algorithms (DMS schedule, Gumbel noise seeding, compression loss) are adopted — these are published in the DMS paper and are not license-encumbered.
- File structure and class names may mirror NVIDIA's for developer familiarity (e.g., `qdms/training/data.py`). The former `engine.py` has been split into deep, single-concern modules: `losses.py`, `schedule.py`, `trainer.py`, `backbone_adapter.py`, and `backbones/qwen3.py`.
- Config file format (YAML with `model:`, `dms:`, `data:`, `hf_trainer:` sections) is adopted — config schemas are interfaces, not copyrightable implementation.
- Actual source lines are not copied from NVIDIA's files. Every line of code is written fresh.

**Consequences:**

- Slower initial development compared to vendoring — estimated 2-4x longer to reach feature parity.
- Guarantees an MIT-clean codebase compatible with the monorepo's license.
- Natural integration with the shared `qdms` core package from the start.
