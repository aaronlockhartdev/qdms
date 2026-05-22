# Deferred: Unify training and inference backbone representations

## Status
Deferred until `qdms.inference` implements DMS-aware eviction.

## Context
`qdms.training` currently retrofits a `transformers.Qwen3ForCausalLM` by monkey-patching its forward methods at runtime. `qdms.inference` re-implements Qwen3 from scratch in `qdms.inference.models.qwen3` with a vLLM-style execution engine. The two implementations share no code, so cache/attention optimizations in one do not reach the other.

## Decision
Keep the two backbone implementations separate for now. Training uses the HuggingFace `transformers` model directly; inference uses the custom nano-vllm model.

## Rationale
- `qdms.inference` does not yet implement DMS eviction (it only implements standard attention). Unifying the backbones would require building DMS eviction support in the inference engine first.
- The `BackboneAdapter` seam introduced in the training module (`qdms.training.backbone_adapter.BackboneAdapter`) is designed to absorb model-family-specific logic. When inference adds DMS eviction, the next step is to make the inference backbone implement the same attention interface that training uses, so both modules can share a single Qwen3 implementation.

## Consequences
- Duplicate Qwen3 attention and layer logic exists across `qdms.training.backbones.qwen3` and `qdms.inference.models.qwen3`.
- Any bug fix or optimization in attention mechanics must be applied in both places until unification happens.
- When unification is revisited, the plan is to:
  1. Add DMS eviction to the inference backbone.
  2. Extract shared Qwen3 layers into `qdms.core` or a new `qdms.models.qwen3` package.
  3. Make both training and inference consume the shared implementation.
