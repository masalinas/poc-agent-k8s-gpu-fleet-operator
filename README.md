# GPU Fleet SRE Agent (TypeScript + LangChain.js + LangGraph.js)

A reference **Senior AI Agent** implementation for Kubernetes GPU fleet operations, built in strict **TypeScript** with **LangChain.js**, **LangGraph.js**, and **Zod**.

It demonstrates how to build safe, auditable operational agents over expensive GPU infrastructure (H100/B200 clusters) by strictly separating **autonomous read-only triage** from **policy-checked, Human-in-the-Loop (HITL) cluster mutations**.

---

## Architecture

```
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
|  read_only_tools   |   | synthesize_report  | (Zod TriageDiagnosis)
| - list_gpu_nodes   |   +---------+----------+
| - get_pod_status   |             |
| - get_gpu_telemetry|     +-------+-------+
+--------------------+     | 0 actions     | >=1 proposedActions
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
1. **Compile-time read-only tool boundary (`ReadOnlyClusterAdapter`)**: `createDiagnosticTools()` accepts `Pick<ClusterAdapter, "listGpuNodes" | "getPodStatusAndEvents" | "getGpuTelemetry">`. Mutating methods are never bound to the LLM.
2. **Deterministic policy engine (`src/policy/remediation-policy.ts`)**: Validates every proposed action against blast-radius bounds (`maxCordonedNodesPerRun = 1`) and verifies resource existence before human review.
3. **Native LangGraph `interrupt()` HITL gate (`src/agent/graph.ts`)**: Execution pauses before any cluster mutation, prints a dry-run preview (action type, target, rationale, expected impact), and only proceeds when resumed via `Command({ resume: { approved: true } })`.
4. **Full audit trail**: Every stage (`triage`, `policy_check`, `hitl_preview`, `hitl_decision`, `remediation`, `verification`) is recorded with timestamps.

---

## Quick Start (Zero API Key Required)

Requires **Node.js 24+**. By default, the CLI runs in deterministic **`mock`** mode using `ScriptedGpuSreChatModel` (a real `BaseChatModel` subclass implementing `bindTools()`), executing the full LangGraph graph, Zod-validated tools, policy checks, and HITL interrupt/resume locally with zero API keys or network calls.

```bash
npm install
```

### Run the Built-in Scenarios

**1. GPU Hardware Fault (`xid-79`) — Interactive HITL approval**
Correlates a `CrashLoopBackOff` training pod with an NVIDIA `Xid 79` fault on GPU 3, proposes `cordon_node` + `reschedule_pod`, pauses for approval, and verifies recovery onto a healthy H100 node:

```bash
npm run demo:xid
```

Non-interactive approve / reject runs:

```bash
npx tsx src/cli.ts --scenario xid-79 --auto-decision approve
npx tsx src/cli.ts --scenario xid-79 --auto-decision reject
```

**2. Workload Memory Exhaustion (`oom-killed`) — Advice-only**
Correlates `OOMKilled` pod termination with clean DCGM hardware telemetry (0 Xid/ECC errors) and refuses to cordon a healthy node:

```bash
npm run demo:oom
```

**3. Multi-GPU Scheduling Fragmentation (`gpu-fragmentation`) — Advice-only**
Diagnoses why an 8-GPU training job is `Pending` despite 12 free GPUs across the fleet (3 nodes × 4 free GPUs each) and recommends bin-packing / Kueue gang scheduling instead of node mutation:

```bash
npm run demo:frag
```

### Run with a Live LLM Provider (Gemini or OpenAI)

Copy `.env.example` or pass environment variables directly:

```bash
# Google Gemini (Google AI Studio API key)
GOOGLE_API_KEY="your-key" npx tsx src/cli.ts --provider gemini --scenario xid-79

# OpenAI
OPENAI_API_KEY="your-key" npx tsx src/cli.ts --provider openai --scenario xid-79
```

---

## Testing & Type-Checking

```bash
npm run typecheck
npm test
```

---

## Moving to Production

### 1. Swapping `MockGpuClusterAdapter` for a Real Kubernetes + DCGM Adapter

All agent logic depends solely on `ClusterAdapter` ([src/cluster/adapter.ts](src/cluster/adapter.ts)). To target a live GPU cluster:
- Implement `ClusterAdapter` using `@kubernetes/client-node` (`CoreV1Api`):
  - `listGpuNodes()` -> `listNode()` filtered by `nvidia.com/gpu` allocatable capacity.
  - `getPodStatusAndEvents()` -> `readNamespacedPod()` + `listNamespacedEvent()` with `fieldSelector=involvedObject.name=<pod>`.
  - `cordonNode()` -> `patchNode()` setting `spec.unschedulable = true` and audit annotations.
  - `reschedulePod()` -> `createNamespacedPodEviction()` (letting the owning Job/StatefulSet/Kueue controller reschedule onto a healthy node).
- Back `getGpuTelemetry()` with your Prometheus / NVIDIA DCGM Exporter query client (`DCGM_FI_DEV_XID_ERRORS`, `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`, `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_GPU_TEMP`).
- Pass the live adapter into `createGpuFleetSreAgent({ adapter: liveK8sAdapter, model })`—no graph, tool, or policy code changes required.

### 2. Swapping `MemorySaver` for a Durable Checkpointer

The demo uses LangGraph's in-memory `MemorySaver` for checkpointing paused HITL runs. In production (e.g., Slack/PagerDuty approval webhooks arriving minutes or hours later), pass a durable checkpointer such as `@langchain/langgraph-checkpoint-postgres` (`PostgresSaver`) into `createGpuFleetSreAgent({ adapter, model, checkpointer })` keyed by incident `thread_id`.
