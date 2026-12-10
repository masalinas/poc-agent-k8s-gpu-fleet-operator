# Tasks

## 1. Python Project Bootstrap

- [x] 1.1 Create `pyproject.toml` (Python `>=3.12`, `uv` src-layout for `gpu_fleet_sre_agent`, CLI script `gpu-fleet-sre-agent`, runtime deps `langchain-core`, `langgraph`, `langchain-openai`, `langchain-google-genai`, `pydantic`, dev deps `pytest`, `pytest-asyncio`, `mypy`, `ruff`) and package `__init__.py` scaffolding; run `uv sync` and verify `.venv` and `uv.lock` resolve cleanly on Python 3.12+
- [x] 1.2 Update `.gitignore` for Python tooling (`.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `dist/`, `.env`, `*.log`) and verify `git status` ignores generated Python caches

## 2. Domain Models & Cluster Adapter

- [x] 2.1 Implement Pydantic v2 domain schemas (`ScenarioName`, `NodeTaint`, `GpuNode`, `GpuNodeFilter`, `K8sEvent`, `GpuPod`, `GpuDeviceTelemetry`, `NodeGpuTelemetry`, discriminated `ProposedAction` union, `TriageDiagnosis`, `DryRunActionPreview`, `PolicyEvaluation`, `HumanApprovalDecision`, `MutationResult`, `AuditEntry`) and `ClusterError` in `src/gpu_fleet_sre_agent/domain/types.py` using `snake_case`; verify `uv run mypy src/gpu_fleet_sre_agent/domain/types.py` passes
- [x] 2.2 Implement async `ReadOnlyClusterAdapter` and `ClusterAdapter` protocols in `src/gpu_fleet_sre_agent/cluster/adapter.py` and stateful async `MockGpuClusterAdapter` with all 3 presets (`xid-79`, `oom-killed`, `gpu-fragmentation`) in `src/gpu_fleet_sre_agent/cluster/mock_adapter.py`; add `tests/test_mock_adapter.py` and verify `uv run pytest tests/test_mock_adapter.py` passes all 7 adapter scenarios

## 3. Read-Only Diagnostic Tools & Remediation Policy

- [x] 3.1 Implement async `create_diagnostic_tools(adapter: ReadOnlyClusterAdapter)` (`list_gpu_nodes`, `get_pod_status`, `get_gpu_telemetry`) with Pydantic `args_schema` and structured `ClusterError` JSON formatting in `src/gpu_fleet_sre_agent/tools/diagnostic_tools.py`; add `tests/test_diagnostic_tools.py` and verify `uv run pytest tests/test_diagnostic_tools.py` and `uv run mypy src/gpu_fleet_sre_agent/tools` pass
- [x] 3.2 Implement async `evaluate_remediation_policy` (`max_cordoned_nodes_per_run = 1`, unknown node/pod checks, dry-run impact previews) and `format_dry_run_preview` in `src/gpu_fleet_sre_agent/policy/remediation_policy.py`; add `tests/test_remediation_policy.py` and verify `uv run pytest tests/test_remediation_policy.py` passes

## 4. LLM Provider Factory & Scripted Mock Chat Model

- [x] 4.1 Implement `resolve_provider`, `create_chat_model` (`mock`, `gemini`, `openai` with fail-fast missing-key errors), and async-capable `ScriptedGpuSreChatModel(BaseChatModel)` with `bind_tools()` and `diagnosis_override` in `src/gpu_fleet_sre_agent/llm/model_factory.py`; add `tests/test_model_factory.py` and verify `uv run pytest tests/test_model_factory.py` passes

## 5. LangGraph SRE Agent Workflow & Async CLI

- [x] 5.1 Implement `create_gpu_fleet_sre_agent` and `create_resume_command` in `src/gpu_fleet_sre_agent/agent/graph.py` using LangGraph `StateGraph`, `ToolNode`, `MemorySaver`, `interrupt()`, `Command`, `add_messages`, and `audit_log` reducer; add `tests/test_agent_graph.py` covering `xid-79` approve & reject, `oom-killed`, `gpu-fragmentation`, and blast-radius policy blocking, and verify `uv run pytest tests/test_agent_graph.py` passes
- [x] 5.2 Implement async `src/gpu_fleet_sre_agent/cli.py` (`argparse`, `--scenario`, `--provider`, `--auto-decision`, `--prompt`, non-blocking `asyncio.to_thread(input, ...)`, formatted diagnosis/preview/audit output) and verify `uv run gpu-fleet-sre-agent --help` and `--scenario xid-79 --auto-decision approve` execute cleanly

## 6. Legacy JavaScript/TypeScript Removal, Documentation & Full Verification

- [x] 6.1 Remove all JavaScript/TypeScript/Node.js files and directories (`package.json`, `package-lock.json`, `tsconfig.json`, `vitest.config.ts`, legacy `src/**/*.ts`, legacy `tests/**/*.test.ts`, and `node_modules/`) and verify no `.ts`, `.js`, or Node config files remain in the repository
- [x] 6.2 Update `README.md` (and verify `.env.example`) for the pure Python + `uv` + LangChain/LangGraph architecture, CLI usage, `pytest`/`mypy`/`ruff` commands, and production migration notes (`kubernetes_asyncio`, `langgraph-checkpoint-postgres`); verify all documented CLI demo commands run as written
- [x] 6.3 Run the full end-to-end verification suite on the clean Python-only repo (`uv run pytest`, `uv run mypy src tests`, `uv run ruff check src tests`, and CLI runs for `xid-79` approve/reject, `oom-killed`, and `gpu-fragmentation`) and confirm zero errors or warnings
