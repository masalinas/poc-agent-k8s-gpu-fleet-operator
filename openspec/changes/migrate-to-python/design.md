# Design

## Context

The repository currently implements the GPU Fleet SRE Agent in TypeScript/Node.js across 8 modules in `src/` and 5 Vitest suites in `tests/` (see `proposal.md` for motivation and `openspec/specs/` for the three language-agnostic behavioral contracts: `gpu-fleet-adapter`, `sre-triage-agent`, and `guarded-remediation`).

Local environment constraints observed during discovery:
- Default system `python3` is `3.8.10` (unsupported by modern LangChain/LangGraph), while `uv 0.11.24` and CPython `3.11`, `3.12`, and `3.13` are already installed.
- All external behavioral contracts (scenarios, read-only triage isolation, blast-radius policy, HITL interrupt/resume, audit trail, provider fail-fast behavior) remain identical and must be verified with full parity.

## Goals / Non-Goals

**Goals:**
- Replace the entire TypeScript/Node.js codebase and tooling with a pure Python 3.12+ package (`src/gpu_fleet_sre_agent/`) managed by `uv`.
- Preserve 100% of existing LangChain + LangGraph architecture and SRE business logic using idiomatic **async** Python (`async def`, `ainvoke()`, `aget_state()`) and **`snake_case`** naming throughout models, tool schemas, state, and JSON payloads.
- Maintain static compile-time enforcement of the read-only tool boundary via `ReadOnlyClusterAdapter(Protocol)` verified by `mypy`.
- Achieve complete automated test parity in `pytest` + `pytest-asyncio`, plus static checks via `mypy` and `ruff`.

**Non-Goals:**
- Changing any behavioral requirement in `openspec/specs/` (`gpu-fleet-adapter`, `sre-triage-agent`, `guarded-remediation`).
- Adding a live Kubernetes/DCGM adapter implementation, web UI, or persistent database checkpointer (`PostgresSaver`) in this migration.
- Maintaining backwards compatibility with TypeScript/Node.js scripts, `package.json`, or `camelCase` JSON keys.

## Architecture & Module Mapping

```text
src/gpu_fleet_sre_agent/
+-- __init__.py
+-- domain/
|   +-- __init__.py
|   +-- types.py               # Pydantic v2 BaseModels, Literal enums, ClusterError
+-- cluster/
|   +-- __init__.py
|   +-- adapter.py             # ClusterAdapter & ReadOnlyClusterAdapter (typing.Protocol)
|   +-- mock_adapter.py        # Async MockGpuClusterAdapter + 3 deterministic scenarios
+-- tools/
|   +-- __init__.py
|   +-- diagnostic_tools.py    # Async StructuredTool/@tool bound ONLY to ReadOnlyClusterAdapter
+-- policy/
|   +-- __init__.py
|   +-- remediation_policy.py  # Async evaluate_remediation_policy + format_dry_run_preview
+-- llm/
|   +-- __init__.py
|   +-- model_factory.py       # ScriptedGpuSreChatModel(BaseChatModel) + resolve_provider/create_chat_model
+-- agent/
|   +-- __init__.py
|   +-- graph.py               # LangGraph StateGraph, interrupt(), Command, MemorySaver, ToolNode
+-- cli.py                     # argparse CLI + asyncio.run + asyncio.to_thread(input, ...)
```

## Decisions

### 1. Project & Dependency Management with `uv` + `pyproject.toml` (Python `>=3.12`)
- **Rationale**: `uv` is already installed locally and discovers CPython 3.12/3.13 cleanly, avoiding the outdated system `python3` (3.8.10). A `src/` layout with `[project.scripts]` (`gpu-fleet-sre-agent = "gpu_fleet_sre_agent.cli:main"`) provides reproducible lockfiles (`uv.lock`), clean imports, and zero-friction CLI runs (`uv run gpu-fleet-sre-agent`).
- **Alternatives considered**: `poetry` or raw `pip` + `requirements.txt`. Rejected because `uv` is already available, faster, standardizes PEP 621 `pyproject.toml`, and pins the Python interpreter cleanly.

### 2. Full `async` Execution Model (`async def` / `ainvoke()` / `aget_state()`)
- **Rationale**: Mirrors the original async architecture and prepares the `ClusterAdapter` contract for production async I/O clients (`kubernetes_asyncio`, `httpx` for Prometheus/DCGM) and async web/webhook servers (e.g., FastAPI Slack/PagerDuty HITL handlers). LangGraph's `MemorySaver`, `ToolNode`, and `StateGraph` support async execution natively.
- **Alternatives considered**: Synchronous Python (`def` / `invoke()`). Rejected per user preference for async parity and production readiness with async K8s/HTTP stacks.
- **Implementation detail**: Interactive stdin approval in `cli.py` uses `await asyncio.to_thread(input, ...)` so the event loop is never blocked.

### 3. Idiomatic `snake_case` with Pydantic v2 Models
- **Rationale**: Pydantic v2 replaces Zod for runtime validation, discriminated unions (`Annotated[CordonNodeAction | ReschedulePodAction, Field(discriminator="type")]`), JSON schema generation for LangChain tools and `with_structured_output(TriageDiagnosis)`, and clean JSON serialization (`model_dump_json()`). Using `snake_case` everywhere (Python attributes, tool arguments, and JSON payloads) keeps the codebase idiomatic and avoids alias-translation complexity across prompts, mock LLM outputs, and tests.
- **Alternatives considered**: Generating `camelCase` aliases (`alias_generator=to_camel`) to match the old TS JSON output. Rejected per user preference for idiomatic Python `snake_case`.

### 4. Static Read-Only Boundary via `typing.Protocol` + `mypy`
- **Rationale**: TypeScript enforced `ReadOnlyClusterAdapter = Pick<ClusterAdapter, "listGpuNodes" | "getPodStatusAndEvents" | "getGpuTelemetry">`. In Python, `ReadOnlyClusterAdapter(Protocol)` exposes only `list_gpu_nodes`, `get_pod_status_and_events`, and `get_gpu_telemetry`, while `ClusterAdapter(ReadOnlyClusterAdapter, Protocol)` extends it with `cordon_node` and `reschedule_pod`. `create_diagnostic_tools(adapter: ReadOnlyClusterAdapter)` and `evaluate_remediation_policy(..., adapter: ReadOnlyClusterAdapter)` accept only the read-only protocol, verified statically by `mypy`.
- **Alternatives considered**: Runtime wrapper proxy only. Rejected as sole mechanism because static type checking (`mypy`) catches accidental calls to mutating methods before runtime, matching the original design guarantee.

### 5. LangGraph Python State & Interrupt Mechanics
- **Rationale**: Define `GpuSreAgentState(TypedDict, total=False)` with:
  - `messages: Annotated[list[AnyMessage], add_messages]`
  - `audit_log: Annotated[list[AuditEntry], operator.add]`
  - Scalar/optional fields (`triage_iterations`, `diagnosis`, `policy_evaluation`, `human_decision`, `mutation_results`, `verification_summary`, `remediation_outcome`) accessed with safe defaults via `state.get(...)` and initialized cleanly by graph nodes.
  - `hitl_approval` calls `langgraph.types.interrupt(payload)` (serializable dict/payload) and parses the resumed value via `HumanApprovalDecision.model_validate(raw_decision)`. `create_resume_command(decision)` returns `Command(resume=decision.model_dump())`.
- **Alternatives considered**: Pydantic `BaseModel` as LangGraph state schema. `TypedDict` with `Annotated` reducers is the canonical LangGraph Python pattern and avoids edge cases with `MemorySaver` msgpack serialization of nested models and `interrupt()` resumption.

### 6. Deterministic Offline `ScriptedGpuSreChatModel(BaseChatModel)`
- **Rationale**: Subclass `langchain_core.language_models.chat_models.BaseChatModel` implementing `_llm_type`, `_generate`, `_agenerate`, and `bind_tools` (returning `self` as a `Runnable`). This drives real `AIMessage(tool_calls=...)` -> `ToolNode` -> `ToolMessage` cycles against `MockGpuClusterAdapter` and emits validated `TriageDiagnosis` JSON offline with zero network calls or API keys.
- **Note**: Remember to set Pydantic field `diagnosis_override: TriageDiagnosis | None = None` on `ScriptedGpuSreChatModel` (since `BaseChatModel` in Python is a Pydantic `BaseModel` subclass, instance attributes must be declared as model fields rather than arbitrary `self._foo` assignments in `__init__`).

### 7. Tool Definition with Async Coroutines & Strict Pydantic Input Validation
- **Rationale**: Each diagnostic tool (`list_gpu_nodes`, `get_pod_status`, `get_gpu_telemetry`) uses `StructuredTool.from_function(coroutine=..., name=..., description=..., args_schema=...)` with Pydantic `args_schema` enforcing non-empty strings (`Field(min_length=1)`) and optional enum/bool filters. Tool execution errors catch `ClusterError` and return structured JSON (`{"error": true, "code": ..., "resource": ..., "message": ...}`) rather than crashing the agent loop, while invalid schema inputs raise `ValidationError` before execution.

## Risks / Trade-offs

- **LangGraph Python `MemorySaver` + Pydantic models in state/interrupt payloads** → Store `TriageDiagnosis` / `PolicyEvaluation` / `AuditEntry` / `HitlInterruptPayload` cleanly and verify `ainvoke` + `aget_state` + `Command(resume=...)` round-trip in `tests/test_agent_graph.py` so any checkpointer serialization issue is caught immediately by tests.
- **`BaseChatModel` Pydantic v2 subclassing gotchas** → Declare `diagnosis_override: TriageDiagnosis | None = None` as a typed Pydantic field on `ScriptedGpuSreChatModel` and ensure `bind_tools()` matches `BaseChatModel`'s signature for `mypy` strictness.
- **Removing Node/TS files before Python parity is verified** → Implement and verify the Python package and `pytest`/`mypy`/`ruff` suite cleanly, then remove all JS/TS/Node artifacts (`package.json`, `package-lock.json`, `tsconfig.json`, `vitest.config.ts`, `src/*.ts`, `tests/*.ts`, `node_modules/`) and re-run the full verification suite on the clean Python-only repository.
- **Provider SDK version compatibility (`langchain-core`, `langgraph`, `langchain-openai`, `langchain-google-genai`)** → Let `uv` resolve a compatible set of latest stable releases into `uv.lock` and verify imports and instantiation paths in `tests/test_model_factory.py`.

## Migration Plan

1. Initialize Python project metadata (`pyproject.toml`) and `.gitignore`, resolve dependencies via `uv sync` targeting Python 3.12+.
2. Implement all 8 modules under `src/gpu_fleet_sre_agent/` in dependency order (`domain` -> `cluster` -> `tools` -> `policy` -> `llm` -> `agent` -> `cli`).
3. Port all 5 test suites under `tests/test_*.py` with `pytest` + `pytest-asyncio`.
4. Remove all legacy JavaScript/TypeScript/Node.js files (`package.json`, `package-lock.json`, `tsconfig.json`, `vitest.config.ts`, old `src/**/*.ts`, old `tests/**/*.test.ts`, `node_modules/`).
5. Update `README.md` and verify `.env.example`.
6. Run full verification: `uv run pytest`, `uv run mypy src tests`, `uv run ruff check src tests`, and CLI end-to-end runs for all 3 scenarios (`xid-79` approve & reject, `oom-killed`, `gpu-fragmentation`).
