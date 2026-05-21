# Three-package monorepo: qdms.core, qdms.inference, qdms.training

The DMS monorepo is split into three Python packages: `qdms.core` (shared primitives), `qdms.inference` (serving engine), and `qdms.training` (adapter retrofitting pipeline).

The alternative was a two-package structure where inference and training each maintain their own cache and attention implementations, at the cost of duplication or an awkward cross-dependency.

The shared core holds: combined paged+contiguous KV cache layers, eviction-aware gating (Gumbel-sigmoid), attention dispatch (training/eval/inference modes), and sparse prefill via FlexAttention. Both modules need exactly the same attention mechanics — training uses soft eviction (FlexAttention mask modulation), inference uses hard eviction (in-place overwrite of evicted positions in the paged cache).

**Considered options:**

1. **Two packages, no shared code** — inference and training each own cache/attention. Simple, no coupling, but guarantees drift between the two implementations.
2. **Shared core package** (chosen) — one source of truth for cache and attention. Requires discipline to keep core API stable across both consumers, but prevents drift and enables both modules to benefit from optimizations and bug fixes in the shared implementation.
3. **Monolith** — single package. Rejected because inference and training have different dependency profiles (inference needs Triton/flash-attn; training needs HuggingFace Trainer/datasets/accelerate).

**Dependencies and extras:**

- Core dependencies (`torch`, `transformers`, `xxhash`) are installed by default.
- `uv sync --extra inference` installs `triton` and `flash-attn`.
- `uv sync --extra training` installs `datasets`, `accelerate`, `pyyaml`, `numpy`, `tqdm`.
- The top-level `qdms` package only imports `qdms.core`; users should import from the sub-packages directly.

**Consequences:**

- The `pyproject.toml` defines `module-name = ["qdms"]` with two optional extras.
- The shared core must not depend on inference-specific constructs (CUDA graphs, scheduler IPC) or training-specific constructs (HF Trainer callbacks, data pipeline).
- Backbone model classes (e.g., `Qwen3ForCausalLMDMS`) live in `qdms.inference` with inference-optimized forward passes; training wraps or imports these with training-mode context.
