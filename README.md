# GPU Fleet SRE Agent (Python + LangChain + LangGraph)

A reference **Senior AI Agent** implementation for Kubernetes GPU fleet operations, built in strict async **Python 3.12+** with **LangChain**, **LangGraph**, and **Pydantic v2**.

It demonstrates how to build safe, auditable operational agents over expensive GPU infrastructure (H100/B200 clusters) by strictly separating **autonomous read-only triage** from **policy-checked, Human-in-the-Loop (HITL) cluster mutations**.

---

## Architecture

```text
                         +--------------------+
                         |   Incident Input   |
                         +---------+----------+
                                   |
                                   v
                         +--------------------+
          +------------->|     triage_llm     | (read-only tools ONLY)
          |              +---------+----------+
          |                        |
   tool calls?                     | evidence gathered
          |                        v
+---------+----------+   +--------------------+
|  read_only_tools   |   | synthesize_report  | (Pydantic TriageDiagnosis)
| - list_gpu_nodes   |   +---------+----------+
| - get_pod_status   |             |
| - get_gpu_telemetry|     +-------+-------+
+--------------------+     | 0 actions     | >=1 proposed_actions
                           v               v
                        [ END ]    +--------------------+
                                   |    policy_check    | (blast radius <=1 node,
                                   +---------+----------+  target resources exist)
                                             |
                                 +-----------+-----------+
                                 | blocked               | allowed
                                 v                       v
                              [ END ]          +--------------------+
                                               |   hitl_approval    | (LangGraph interrupt)
                                               +---------+----------+
                                                         |
                                             +-----------+-----------+
                                             | rejected              | approved
                                             v                       v
                                          [ END ]          +--------------------+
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

### Why Read-Only Triage Is Isolated from HITL-Gated Mutations

On a large GPU fleet, letting an LLM invoke mutating Kubernetes APIs directly is dangerous—one hallucinated `cordon` or `drain` can kill a multi-node training job worth thousands of dollars.

This codebase enforces safety **structurally**:
1. **Static read-only tool boundary (`ReadOnlyClusterAdapter`)**: `create_diagnostic_tools()` accepts only `ReadOnlyClusterAdapter` (`Protocol` exposing `list_gpu_nodes`, `get_pod_status_and_events`, and `get_gpu_telemetry`), verified statically with `mypy --strict`. Mutating methods are never bound to the LLM.
2. **Deterministic policy engine (`src/gpu_fleet_sre_agent/policy/remediation_policy.py`)**: Validates every proposed action against blast-radius bounds (`max_cordoned_nodes_per_run = 1`) and verifies resource existence before human review.
3. **Native LangGraph `interrupt()` HITL gate (`src/gpu_fleet_sre_agent/agent/graph.py`)**: Execution pauses before any cluster mutation, prints a dry-run preview (action type, target, rationale, expected impact), and only proceeds when resumed via `Command(resume={"approved": True, ...})`.
4. **Full audit trail**: Every stage (`triage`, `policy_check`, `hitl_preview`, `hitl_decision`, `remediation`, `verification`) is recorded with UTC timestamps.

---

## Quick Start (Zero API Key Required)

Requires **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**. By default, the CLI runs in deterministic **`mock`** mode using `ScriptedGpuSreChatModel` (a real `BaseChatModel` subclass implementing `bind_tools()` and `_agenerate()`), executing the full async LangGraph graph, Pydantic-validated tools, policy checks, and HITL interrupt/resume locally with zero API keys or network calls.

```bash
uv sync
```

### Run the Built-in Scenarios

**1. GPU Hardware Fault (`xid-79`) — Interactive HITL approval**
Correlates a `CrashLoopBackOff` training pod with an NVIDIA `Xid 79` fault on GPU 3, proposes `cordon_node` + `reschedule_pod`, pauses for approval, and verifies recovery onto a healthy H100 node:

```bash
uv run gpu-fleet-sre-agent --scenario xid-79
```

Non-interactive approve / reject runs:

```bash
uv run gpu-fleet-sre-agent --scenario xid-79 --auto-decision approve
uv run gpu-fleet-sre-agent --scenario xid-79 --auto-decision reject
```

**2. Workload Memory Exhaustion (`oom-killed`) — Advice-only**
Correlates `OOMKilled` pod termination with clean DCGM hardware telemetry (0 Xid/ECC errors) and refuses to cordon a healthy node:

```bash
uv run gpu-fleet-sre-agent --scenario oom-killed
```

**3. Multi-GPU Scheduling Fragmentation (`gpu-fragmentation`) — Advice-only**
Diagnoses why an 8-GPU training job is `Pending` despite 12 free GPUs across the fleet (3 nodes x 4 free GPUs each) and recommends bin-packing / Kueue gang scheduling instead of node mutation:

```bash
uv run gpu-fleet-sre-agent --scenario gpu-fragmentation
```

### Run with a Live LLM Provider (Gemini or OpenAI)

Copy `.env.example` or pass environment variables directly:

```bash
# Google Gemini (Google AI Studio API key)
GOOGLE_API_KEY="your-key" uv run gpu-fleet-sre-agent --provider gemini --scenario xid-79

# OpenAI
OPENAI_API_KEY="your-key" uv run gpu-fleet-sre-agent --provider openai --scenario xid-79
```

---

## Testing, Type-Checking & Linting

```bash
uv run pytest
uv run mypy src tests
uv run ruff check src tests
```

---

## Moving to Production

### 1. Swapping `MockGpuClusterAdapter` for a Real Kubernetes + DCGM Adapter

All agent logic depends solely on the async `ClusterAdapter` protocol ([src/gpu_fleet_sre_agent/cluster/adapter.py](src/gpu_fleet_sre_agent/cluster/adapter.py)). To target a live GPU cluster:
- Implement `ClusterAdapter` using `kubernetes_asyncio` (`CoreV1Api`):
  - `list_gpu_nodes()` -> `list_node()` filtered by `nvidia.com/gpu` allocatable capacity.
  - `get_pod_status_and_events()` -> `read_namespaced_pod()` + `list_namespaced_event()` with `field_selector=f"involvedObject.name={pod_name}"`.
  - `cordon_node()` -> `patch_node()` setting `spec.unschedulable = True` and audit annotations.
  - `reschedule_pod()` -> `create_namespaced_pod_eviction()` (letting the owning Job/StatefulSet/Kueue controller reschedule onto a healthy node).
- Back `get_gpu_telemetry()` with an async `httpx` client querying Prometheus / NVIDIA DCGM Exporter (`DCGM_FI_DEV_XID_ERRORS`, `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`, `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_GPU_TEMP`).
- Pass the live adapter into `create_gpu_fleet_sre_agent(adapter=live_k8s_adapter, model=model)`—no graph, tool, or policy code changes required.

### 2. Swapping `MemorySaver` for a Durable Checkpointer

The demo uses LangGraph's in-memory `MemorySaver` (configured with an explicit msgpack allowlist for domain models) for checkpointing paused HITL runs. In production (e.g., Slack/PagerDuty approval webhooks arriving minutes or hours later via FastAPI), pass a durable async checkpointer such as `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) into `create_gpu_fleet_sre_agent(adapter=adapter, model=model, checkpointer=checkpointer)` keyed by incident `thread_id`.
