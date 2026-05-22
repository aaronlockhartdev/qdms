# QDMS

A monorepo for training and serving Dynamic Memory Sparsification (DMS) models — LLMs with learned KV cache eviction policies that compress the cache at inference time while preserving accuracy.

## Language

**DMS (Dynamic Memory Sparsification)**:
A learned KV cache eviction policy that retrofits a pre-trained LLM to sparsify its key-value cache at inference time.
_Avoid_: "token dropping", "attention sparsification" (DMS specifically refers to the trained eviction approach described in Łańcucki et al. 2025)

**Compression Ratio (CR)**:
The factor by which the KV cache is reduced. A CR of 8× means 7/8 of all KV entries are evicted.
_Avoid_: "sparsity ratio" (CR = 1/(1-sparsity))

**Eviction decision (α)**:
A per-token, per-head binary decision that controls whether a key-value pair is discarded from the cache.
_Avoid_: "drop decision", "pruning flag"

**Sliding window / eviction delay (w)**:
The number of tokens between when an eviction decision is made and when the token is actually removed. During this window the model can integrate information from the token before it disappears.
_Avoid_: "retention window" (retention implies keeping; the window delays eviction)

**Backbone model**:
The pre-trained LLM whose weights are frozen during DMS adapter training. The backbone is shared between student and teacher.
_Avoid_: "base model" (ambiguous with "base model class"), "foundation model"

**Adapter**:
The small set of trainable parameters (projection layers + norms) added to each attention layer that predict eviction decisions. All other model weights remain frozen.
_Avoid_: "eviction head", "DMS layer" (the adapter augments existing layers, it doesn't replace them)

**BackboneAdapter**:
The protocol / seam that encapsulates model-family-specific DMS retrofitting logic: backbone loading, adapter injection, forward-method wrapping, gradient configuration, and tokenizer loading. Each supported model family (e.g., Qwen3) implements one concrete `BackboneAdapter`. The generic training engine consumes the adapter through this interface, so adding a new backbone means writing a single adapter, not editing the engine.
_Avoid_: "model builder" (too generic), "model wrapper" (implies a thin wrapper; an adapter may substantially rewrite forward passes)

**Retrofitting**:
The process of post-training a pre-trained LLM to add DMS capability, using logit distillation from the same model with eviction disabled.
_Avoid_: "fine-tuning" (retrofitting adds new capability; fine-tuning adjusts existing behavior)

**Logit distillation**:
Training loss based on forward KL divergence between the student's logits (with DMS eviction active) and the teacher's logits (with eviction disabled, on the same backbone).
_Avoid_: "knowledge distillation" (overloaded term; we use logit distillation specifically)

**Prefill / Decode (inference)**:
Standard LLM inference phases. Prefill processes the prompt in parallel and populates the KV cache. Decode generates tokens autoregressively one at a time.
_Avoid_: "encoding / generation" (use the vLLM-conventional terms)

**Paged KV cache**:
A block-based KV cache where each sequence's cache is stored as a list of fixed-size blocks, enabling memory sharing and prefix caching. Based on vLLM's PagedAttention.
_Avoid_: "block cache" (too generic)

**Per-head compression**:
Each attention head independently decides which tokens to evict, resulting in variable-length KV sequences across heads within the same layer.
_Avoid_: "heterogeneous sparsity" (too vague)

## Relationships

- A **backbone model** undergoes **retrofitting** to become a DMS-capable model
- A **BackboneAdapter** drives **retrofitting** for a specific model family (e.g., Qwen3)
- **Retrofitting** adds an **adapter** to each attention layer of the **backbone**
- Each **adapter** produces per-token **eviction decisions (α)**
- An eviction decision delays execution by the **sliding window (w)** tokens
- The **compression ratio (CR)** is the global target; actual per-head compression varies
- **Logit distillation** (student vs teacher) is the primary training objective, with an auxiliary compression loss
- During **prefill**, the KV cache is populated; during **decode**, new tokens are appended and evicted tokens are overwritten in-place

## Modules

- **`qdms.core`** — Shared DMS primitives used by both modules: combined paged+contiguous cache, eviction-aware gating, attention dispatch (FlexAttention training mode), Gumbel-sigmoid gating, training state types.
- **`qdms.training`** — DMS adapter retrofitting pipeline, split into deep single-concern modules:
  - `config` — YAML schema (`model:`, `dms:`, `data:`, `hf_trainer:` sections).
  - `data` — `DatasetLoader` and `DataBlend` for multi-dataset loading, tokenization, and weighted interleaving.
  - `losses` — Logit distillation (forward KL) and language-modeling cross-entropy.
  - `schedule` — Linear CR ramp and deterministic Gumbel-noise generation.
  - `trainer` — `ModifiedTrainer` (HF Trainer subclass), `DMSTrainerState`, gradient-accumulation callback.
  - `backbone_adapter` — `BackboneAdapter` protocol; `backbones.qwen3` is the first concrete adapter.
  Install with `uv sync --extra training`.
- **`qdms.inference`** — DMS-aware inference serving engine built from nano-vllm. Install with `uv sync --extra inference`.

## Flagged ambiguities

- **Weight quantization scheme**: Training uses `bitsandbytes` 4-bit NF4 (verified working). Inference-side quantization (GPTQ, AWQ, AQUA-KV, or custom) is undecided and deferred until the inference engine implements DMS eviction.
- **AQUA-KV integration order**: DMS eviction + AQUA-KV KV cache quantization is planned but deferred until DMS is mature. The interaction between per-head variable-length KV and AQUA-KV's layer-predictive linear models needs design work.

## Example dialogue

> **Dev:** "When we retrofit a Qwen3 model, does the adapter share the sliding window size across all layers?"
> **Domain expert:** "All attention heads share the same window size `w`, but each head makes independent eviction decisions. So at CR 8×, one head might keep 20% of tokens while another keeps only 5% — the average across all heads and layers meets the target CR."
>
> **Dev:** "And during training, the teacher is the exact same model object as the student?"
> **Domain expert:** "Correct — student_is_teacher. The teacher forward pass runs with eviction disabled (α=0 everywhere), producing reference logits. The student forward pass runs with Gumbel-noise-perturbed eviction decisions. Only the adapter parameters receive gradients."
