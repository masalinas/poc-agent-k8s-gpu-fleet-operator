# Proposal

## Why

The repository is currently implemented in TypeScript/Node.js (`LangChain.js` / `LangGraph.js`), whereas the target stack for this project is Python. Refactoring the entire codebase to Python aligns the project with the Python AI/ML and Kubernetes ecosystem while preserving LangChain, LangGraph, and 100% of the existing SRE triage and guarded remediation business logic.

## What Changes

- **BREAKING**: Remove all JavaScript/TypeScript and Node.js project files (`package.json`, `package-lock.json`, `tsconfig.json`, `vitest.config.ts`, `src/**/*.ts`, `tests/**/*.test.ts`, and `node_modules/`).
- Bootstrap a pure Python 3.12+ project managed with `uv` (`pyproject.toml` + `uv.lock`) using `langchain-core`, `langgraph`, `langchain-openai`, `langchain-google-genai`, `pydantic` v2, `pytest`, `pytest-asyncio`, `mypy`, and `ruff`.
- Rewrite all domain models, cluster adapters, diagnostic tools, remediation policy engine, LLM factory + deterministic mock model, LangGraph stateful workflow, and CLI into idiomatic **async** Python using **`snake_case`** naming (`src/gpu_fleet_sre_agent/...`).
- Port all 5 Vitest test suites to `pytest` + `pytest-asyncio` (`tests/test_*.py`) covering all 3 built-in scenarios (`xid-79`, `oom-killed`, `gpu-fragmentation`), read-only tool isolation, blast-radius/unknown-resource policy rejections, HITL approve/reject interrupt/resume, audit trail verification, and provider fail-fast checks.
- Update `README.md` (and keep `.env.example` aligned) to document Python/`uv` setup, CLI commands, `pytest`/`mypy`/`ruff` workflows, and production migration guidance targeting `kubernetes_asyncio` and `langgraph-checkpoint-postgres`.

## Capabilities

### New Capabilities
<!-- None: pure language/runtime refactor; no new behavioral capabilities are introduced. -->

### Modified Capabilities
<!-- None: all existing capabilities (`gpu-fleet-adapter`, `sre-triage-agent`, `guarded-remediation`) preserve their exact observable behavior. `skip_specs: true` is declared in `.openspec.yaml`. -->

## Impact

- **Removed files**: `package.json`, `package-lock.json`, `tsconfig.json`, `vitest.config.ts`, `src/**/*.ts`, `tests/**/*.test.ts`, `node_modules/`.
- **Added files**: `pyproject.toml`, `uv.lock`, `src/gpu_fleet_sre_agent/` (`__init__.py`, `domain/types.py`, `cluster/adapter.py`, `cluster/mock_adapter.py`, `tools/diagnostic_tools.py`, `policy/remediation_policy.py`, `llm/model_factory.py`, `agent/graph.py`, `cli.py`), and `tests/` (`test_mock_adapter.py`, `test_diagnostic_tools.py`, `test_remediation_policy.py`, `test_model_factory.py`, `test_agent_graph.py`).
- **Updated files**: `README.md`, `.gitignore` (if present/needed for `.venv`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`).
- **Runtime & tooling**: Node.js 24+ replaced by Python 3.12+ managed with `uv`; Zod replaced by Pydantic v2; Vitest + `tsc` replaced by `pytest` + `pytest-asyncio` + `mypy` + `ruff`.
- **Behavioral compatibility**: All 3 synced specs in `openspec/specs/` (`gpu-fleet-adapter`, `sre-triage-agent`, `guarded-remediation`) remain satisfied without behavioral changes. Internal Python APIs and JSON serialization fields move to idiomatic Python `snake_case`.
