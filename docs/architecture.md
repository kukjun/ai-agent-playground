# Architecture

## Goals

- keep the repository use-case first
- keep framework dependence low
- standardize on OpenAI/ChatGPT provider access
- separate reusable agent parts from concrete agent experiments
- evaluate quality before optimizing cost or latency

## Directory responsibilities

- `agents/`: concrete single-agent and multi-agent implementations
- `components/agents/`: reusable orchestration building blocks
- `components/parts/`: tools, routing logic, masking helpers, synthetic-data helpers
- `runtime/`: thin contracts only; no framework-specific graph objects
- `providers/openai/`: OpenAI client and config loading
- `evals/`: datasets, judge logic, and runnable evaluation scenarios
- `tests/`: contract tests plus behavior tests sliced by turn count and agent topology
- `use_cases/`: scenario entrypoints that stitch components together

## Migration principles

1. extract useful logic from notebooks into importable modules
2. keep old framework-first examples out of the new public surface
3. avoid rebuilding a large internal framework
4. normalize provider configuration behind `providers/openai`
5. prefer deterministic tests and contract checks over live API calls
