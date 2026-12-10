# Design

## Context

This is a greenfield Node.js 24+ TypeScript repository with no existing application code (see `proposal.md` for motivation and `specs/` for behavioral requirements). The goal is a concise, production-patterned reference implementation of a GPU fleet SRE agent using LangChain.js and LangGraph.js that demonstrates senior-level Kubernetes and agentic safety patterns without requiring access to a real multi-GPU cluster.

## Goals / Non-Goals

**Goals:**
- Enforce a hard architectural boundary between autonomous read-only triage and human-approved cluster mutations.
- Keep all cluster and telemetry interactions behind a typed `ClusterAdapter` interface so a real `@kubernetes/client-node` + DCGM implementation can replace the simulator with zero agent changes.
- Support both live LLM providers (OpenAI, Gemini) and a deterministic offline mock LLM that exercises the exact same LangGraph nodes, Zod tool schemas, and HITL interrupts.
- Provide an interactive CLI demo and automated Vitest suite covering all three scenarios (`xid-79`, `oom-killed`, `gpu-fragmentation`), policy rejections, and HITL approve/reject paths.

**Non-Goals:**
- Deploying a real Kubernetes operator, Prometheus/DCGM scraper, or persistent database checkpointer (`PostgresSaver`) in this starter repo.
- Supporting arbitrary free-form `kubectl` execution by the LLM (intentionally excluded for safety).
- Building a web UI; a clean interactive CLI (`readline/promises`) is sufficient to demonstrate interrupt/resume clearly.

## Architecture Overview

```
                         +--------------------+
                         |   Incident Input   |
                         +---------+----------+
                                   |
                                   v
                         +--------------------+
          +------------->|     triage_llm     | (read-only tools bound)
          |              +---------+----------+
          |                        |
   tool calls?                     | no more tool calls
          |                        v
+---------+----------+   +--------------------+
|  read_only_tools   |   | synthesize_report  | (Zod-validated TriageDiagnosis)
+--------------------+   +---------+----------+
                                   |
                  +----------------+----------------+
                  | proposedActions.length == 0     | proposedActions.length > 0
                  v                                 v
               [ END ]                    +--------------------+
                                          |    policy_check    | (blast radius, resource exists)
                                          +---------+----------+
                                                    |
                                     +--------------+--------------+
                                     | blocked                     | allowed
                                     v                             v
                                  [ END ]               +--------------------+
                                                        |   hitl_approval    | (LangGraph interrupt)
                                                        +---------+----------+
                                                                  |
                                                   +--------------+--------------+
                                                   | rejected                    | approved
                                                   v                             v
                                                [ END ]               +--------------------+
                                                                      | execute_remediate  |
                                                                      +---------+----------+
                                                                                |
                                                                                v
                                                                      +--------------------+
                                                                      |   verify_cluster   |
                                                                      +---------+----------+
                                                                                |
                                                                                v
                                                                             [ END ]
```

### Module Layout

- `src/domain/types.ts`: Zod schemas and TypeScript types for `GpuNode`, `GpuPod`, `K8sEvent`, `GpuTelemetry`, `TriageDiagnosis`, `ProposedAction`, `PolicyEvaluation`, and `AuditEntry`.
- `src/cluster/adapter.ts`: `ClusterAdapter` interface (`listGpuNodes`, `getPodStatusAndEvents`, `getGpuTelemetry`, `cordonNode`, `reschedulePod`).
- `src/cluster/mock-adapter.ts`: `MockGpuClusterAdapter` with stateful in-memory cluster state and scenario builders (`xid-79`, `oom-killed`, `gpu-fragmentation`).
- `src/tools/diagnostic-tools.ts`: LangChain `tool()` definitions (`list_gpu_nodes`, `get_pod_status`, `get_gpu_telemetry`) strictly scoped to read-only `ClusterAdapter` methods.
- `src/policy/remediation-policy.ts`: Deterministic policy engine enforcing blast radius (`maxCordonedNodesPerRun = 1`), target existence validation, and dry-run preview formatting.
- `src/llm/model-factory.ts`: Provider factory (`openai`, `gemini`, `mock`) and `ScriptedGpuSreChatModel` (`BaseChatModel` subclass supporting `bindTools`) for deterministic offline runs and tests.
- `src/agent/graph.ts`: LangGraph `StateGraph` (`Annotation.Root`) wiring triage, synthesis, policy check, `interrupt()` HITL approval, execution, verification, and audit logging with `MemorySaver`.
- `src/cli.ts`: Interactive CLI runner allowing scenario selection (`--scenario`), provider selection (`--provider`), and approve/reject prompt handling on interrupt.

## Decisions

### 1. LangGraph.js (`@langchain/langgraph`) with `interrupt()` + `MemorySaver` over a plain ReAct loop
- **Rationale**: GPU fleet mutations require pausing execution mid-workflow, presenting an exact dry-run preview to a human operator, and resuming cleanly with `Command({ resume: { approved: boolean, comment?: string } })`. LangGraph provides native checkpointing and `interrupt()` without splitting state management across ad-hoc callbacks.
- **Alternatives considered**: Plain `createAgent` / custom `while` loop with CLI prompts inside a tool. Rejected because embedding interactive I/O inside a tool couples execution to stdin, breaks headless testing, and loses resumable state semantics.

### 2. Structural isolation of mutating actions from LLM tool bindings
- **Rationale**: During triage, the LLM ONLY has access to read-only tools (`list_gpu_nodes`, `get_pod_status`, `get_gpu_telemetry`). It never directly invokes `cordonNode` or `reschedulePod`. Instead, it produces a Zod-validated `TriageDiagnosis` containing `proposedActions`, which passes through a deterministic TypeScript `policy_check` node and `hitl_approval` interrupt before `execute_remediate` invokes the adapter.
- **Alternatives considered**: Binding mutating tools directly to the LLM and intercepting tool calls via middleware. Rejected because separating diagnosis output from deterministic policy/execution makes the blast-radius boundary explicit, auditable, and impossible for a model to bypass via multi-tool chaining.

### 3. `ClusterAdapter` abstraction with deterministic in-memory simulator
- **Rationale**: Reproducing `Xid 79` GPU hardware faults, 8xH100 fragmentation, and pod `OOMKilled` states on a developer laptop is impractical with a real cluster. A clean `ClusterAdapter` interface lets us run realistic scenarios immediately while demonstrating how `@kubernetes/client-node` and a DCGM metrics client plug in cleanly.
- **Alternatives considered**: Requiring `kind`/`minikube` + fake GPU device plugin. Rejected as overly heavy setup friction for an interview showcase.

### 4. Pluggable LLM factory with a real `BaseChatModel` mock implementation
- **Rationale**: Reviewers and automated CI tests need to run the entire LangGraph graph (including tool-calling loops and HITL interrupts) without API keys or nondeterministic model drift. Implementing a lightweight `BaseChatModel` subclass that inspects conversation/tool messages and emits genuine `AIMessage` `tool_calls` exercises the exact same graph edges and tool parsers as OpenAI or Gemini.
- **Alternatives considered**: Mocking the graph itself in unit tests. Rejected because that skips testing the LangChain tool bindings, message state reducer, and graph transitions.

### 5. Zod version alignment with `@langchain/core`
- **Rationale**: LangChain.js packages have specific peer-dependency ranges for `zod` (v3.25+ / v4 compatibility depending on `@langchain/core` version). Pinning compatible `@langchain/core`, `@langchain/langgraph`, `@langchain/openai`, `@langchain/google-genai`, and `zod` versions avoids runtime schema serialization mismatches.

## Risks / Trade-offs

- **`MemorySaver` checkpointer is ephemeral** -> Acceptable for CLI demo and unit tests; document in `README.md` that production deployments swap `MemorySaver` for a durable checkpointer (e.g., `PostgresSaver`) keyed by incident `thread_id`.
- **Simulated telemetry simplifies real DCGM/K8s edge cases** -> Keep domain types faithful to real K8s (`metadata`, `conditions`, `taints`, `events`) and NVIDIA DCGM fields (`xidErrors`, `eccDoubleBitErrors`, `gpuUtilPct`, `memUsedMiB`) so migrating to `@kubernetes/client-node` is straightforward.
- **Structured diagnosis parsing with live LLMs** -> Use `withStructuredOutput(TriageDiagnosisSchema)` (with a JSON fallback parser in the synthesis node) so live providers return reliably typed `TriageDiagnosis` objects without brittle regex parsing.
- **Mock LLM only models the built-in scenarios** -> Clearly label `mock` mode as deterministic scenario replay for demos/tests, while live `openai`/`gemini` providers handle arbitrary prompts and cluster states.
