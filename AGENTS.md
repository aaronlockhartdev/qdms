# AGENTS.md

## Fundamental rules

1. Ask, don't assume. If something is unclear, ask before writing a single line. Never make silent assumptions about intent, architecture, or requirements.

2. Simplest solution first. Always implement the simplest thing that could work. Do not add abstractions or flexibility that weren't explicitly requested.

3. Don't touch unrelated code. If a file or function is not directly part of the current task, do not modify it, even if you think it could be improved.

4. Flag uncertainty explicitly. If you are not confident about an approach or technical detail, say so before proceeding. Confidence without certainty causes more damage than admitting a gap.

## Context initialization

Before doing any work, read these files in order:

1. **`CONTEXT.md`** — domain language, module boundaries, relationships, and flagged ambiguities. Internalize the _Avoid_ notes under each term.
2. **`docs/adr/`** — architectural decisions that explain _why_ the codebase is shaped the way it is. Read all ADRs; they're short by design.
3. **The DMS paper** (`./reference/Inference-Time Hyper-Scaling with KV Cache Compression.md`) — the algorithm this entire project implements. Skim the abstract and Sections 1–3 for the core idea; dig into details when implementing specific components.
4. **NVIDIA's reference implementation** (`./reference/Model-Optimizer/experimental/dms/`) — the clean-room target for `qdms.training`. Read `ARCHITECTURE.md` and skim `dms/*.py` to understand the design before writing anything.
5. **nano-vllm** (`./reference/nano-vllm/`) — the upstream for `qdms.inference`. Read its source to understand the patterns the inference engine follows.

When uncertain about a term, cross-reference `CONTEXT.md` before asking. When `CONTEXT.md` contradicts what you observe in the code, surface it — one of them is wrong.

## Running commands

All commands should be executed inside the devcontainer. If the devcontainer is not running, start it with `devcontainer up`.

Prefix all commands with `devcontainer exec --workspace-folder .`, for example:
- `devcontainer exec --workspace-folder . uv run accelerate launch -m qdms.training --config qdms/training/configs/qwen3_1.7b.yaml`

## Universal practices

### Understand before editing

Read the surrounding code, not just the line you're changing. If a function you're editing calls helpers, read those helpers. If a class inherits from a parent, read the parent. Context determines correctness.

### Follow existing conventions

- Match the code style, naming patterns, and import structure of the file you're editing.
- Do not introduce new patterns or libraries without first checking what's already in use (check `pyproject.toml`, neighboring files, and imports at the top of the module).
- Use the same error handling style, type annotation style, and docstring style (if any) as the surrounding code.

### No unnecessary comments

Code should be self-documenting. Only add comments when the _why_ is not obvious from the code. Never add comments that restate _what_ the code does.

### Minimize duplication

- If the same logic appears in two places, factor it out. The shared `qdms` core package exists precisely to prevent cache/attention code from diverging between inference and training.
- Before writing new utility code, check whether it already exists in the shared core or elsewhere in the module.

### Test after changes

After making changes, verify they work. If the project has tests, run them. If not, run a minimal smoke test (e.g., `python -c "import qdms.inference; ..."` for import checks, or a quick forward pass for model changes).

### Keep the shared core stable

When modifying `qdms/` (core), consider both consumers — `qdms.inference` and `qdms.training`. The core must not depend on inference-specific constructs (CUDA graphs, scheduler IPC) or training-specific constructs (HF Trainer callbacks). If a function only makes sense for one consumer, it doesn't belong in core.

### Training module: reference, don't copy

When building `qdms.training`, implement from scratch referencing NVIDIA's `dms/` code. Adopt its architecture, algorithms, and config schema. Never copy source lines verbatim. See ADR-0002 for rationale.

### Commit hygiene

- Only commit when explicitly asked.
- Before committing, inspect `git status` and `git diff` to ensure only intended files are staged.
- Never commit secrets, API keys, or large binary files.

### When in doubt

- Prefer a smaller, simpler change over a larger one.
- If a change touches more than 3 files without a clear unifying reason, pause and ask whether it should be split.
- If you find yourself fighting the existing architecture, step back — the design decision was probably deliberate. Check ADRs.
