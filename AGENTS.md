# AGENTS.md

## Repository purpose

This repository is a **notebook-first experimental repo** for AI agent patterns.

The main artifact is **Jupyter notebooks** under `notebooks/`, not a reusable Python package.
Each example should be easy to open, read, edit, run, and compare directly in notebook cells.

## Source of truth

Before making changes, read these files first:

1. `README.md`
2. `docs/architecture.md`
3. `docs/ai_agent_architecture.md`

These files define the intended notebook-first direction of the repo.

## Non-negotiable rules

1. **Prefer notebooks first.**
   - New experiments should usually be added as notebooks.
   - If a behavior is only used in one notebook, keep it in that notebook.

2. **Keep orchestration visible.**
   - The important control flow should remain readable in notebook cells.
   - Do not hide the core experiment behind deep wrapper layers.

3. **Keep `shared/` minimal.**
   - `shared/` is only for small repeated helpers.
   - It is a support layer, not a framework.

4. **Optimize for experimentation, not architecture purity.**
   - Prefer readability, editability, and comparison speed.
   - Do not introduce abstractions just because they look cleaner.

5. **Do not rebuild package-first structure unless explicitly asked.**
   - Previous package-style layers were intentionally removed.
   - Do not reintroduce `agents/`, `components/`, `runtime/`, `providers/`, `use_cases/`, `evals/`, or `tests/` as the main structure without explicit user approval.

## Directory responsibilities

### `notebooks/`
Primary experiment surface.

- `01_patterns/`: single-agent, multi-agent pattern demos
- `02_turns/`: single-turn, multi-turn demos
- `03_use_cases/`: concrete use-case walkthroughs
- `04_evals/`: evaluation walkthroughs

### `shared/`
Minimal shared helpers only.

Acceptable examples:

- OpenAI config/client setup
- small pure helper functions
- masking helpers
- synthetic prompt helpers
- toy tool helpers
- tiny eval scoring helpers
- simple session storage

### `data/`
Simple JSON datasets for notebook examples and evals.

### `docs/`
Intent, structure, and usage documentation.

## Extraction rules

Only extract code from notebooks into `shared/` when **all** of the following are true:

1. The same logic is repeated across multiple notebooks.
2. The logic is small and stable.
3. Extracting it does not hide the teaching/demo flow.

If any of those conditions fail, keep the code in the notebook.

## What must not be introduced

Avoid these unless the user explicitly asks for them:

- framework-style base classes
- generalized orchestration layers
- deep reusable agent infrastructure
- package-first repo redesigns
- hidden pipelines replacing notebook walkthroughs
- production deployment structure

## Preferred change patterns

### If adding a new experiment
- Add a new notebook under the right notebook category.

### If reducing duplication
- Add a tiny helper under `shared/`.

### If adding evaluation data
- Add JSON files under `data/`.

### If clarifying intent
- Update `README.md` or docs.

## Anti-pattern warning

Do **not** over-architect this repo back into a framework or package-oriented system.

The intended workflow is:

**open notebook -> tweak cells -> run experiment -> inspect result -> compare patterns**

not:

**design framework -> wrap logic into layers -> expose notebooks as a thin front-end**

## Practical workflow for AI agents

1. Read the docs first.
2. Check whether the requested change can be made directly in a notebook.
3. Only touch `shared/` if the same helper is clearly reused.
4. Keep notebook examples runnable from a fresh kernel.
5. Keep changes simple and easy to inspect.
