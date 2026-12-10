# Proposal

## Why

Operating a large Kubernetes GPU fleet requires correlating cluster state (pods, node conditions, scheduler events) with hardware-level GPU telemetry (Xid errors, ECC faults, memory pressure, utilization) before taking high-stakes remediation actions. This project builds a concise, interview-ready TypeScript + LangChain.js/LangGraph.js SRE agent that diagnoses GPU training incidents and executes safe, human-approved Kubernetes remediations against a pluggable cluster adapter.

## What Changes

- Bootstrap a clean TypeScript (ESM, Node 24+) project configured with LangChain.js, LangGraph.js, Zod, and Vitest.
- Introduce a strongly typed `ClusterAdapter` interface decoupling agent logic from Kubernetes/DCGM backends, paired with an in-memory simulated GPU fleet containing realistic, deterministic incident scenarios (hardware `Xid 79` GPU fall-off-the-bus, training pod `OOMKilled`, and `Pending` scheduling due to GPU fragmentation).
- Implement read-only diagnostic tools and guarded mutating remediation tools validated with Zod schemas.
- Build a stateful LangGraph.js SRE triage agent that gathers cross-source evidence, produces a structured root-cause diagnosis, and proposes remediation actions.
- Add a safety policy + Human-in-the-Loop (HITL) approval gate using LangGraph interrupts and checkpointing so mutating operations (`cordonNode`, `reschedulePod`) enforce blast-radius limits, display a dry-run preview, and execute only after explicit operator approval.
- Provide an interactive CLI demo supporting pluggable LLM providers (OpenAI, Gemini, Anthropic via environment configuration) plus a deterministic mock/scripted LLM mode for zero-cost local runs and automated tests.

## Capabilities

### New Capabilities
- `gpu-fleet-adapter`: Typed Kubernetes + GPU telemetry abstraction (`ClusterAdapter`) and deterministic in-memory GPU fleet simulator supporting read and guarded mutate operations across realistic failure scenarios.
- `sre-triage-agent`: Stateful LangChain.js + LangGraph.js agent that inspects K8s and GPU telemetry via Zod-typed tools, correlates evidence, and produces structured incident diagnoses with pluggable LLM provider support.
- `guarded-remediation`: Policy enforcement and Human-in-the-Loop (HITL) approval workflow that validates blast-radius constraints, interrupts before mutating cluster state, records operator approval/rejection, and logs an audit trail.

### Modified Capabilities
<!-- None: greenfield repository with no existing specs. -->

## Impact

- **New project files**: `package.json`, `tsconfig.json`, `vitest.config.ts`, `.env.example`, `README.md`, and `src/` + `tests/` modules.
- **Core dependencies**: `@langchain/core`, `@langchain/langgraph`, `@langchain/openai`, `@langchain/google-genai` (optional/pluggable provider factory), `zod`, `tsx`, `typescript`, `vitest`.
- **Assumptions**:
  - Default demo runs against the in-memory `MockGpuClusterAdapter` so anyone can reproduce H100/GPU failures locally without a live GPU cluster; the `ClusterAdapter` interface is designed so a `@kubernetes/client-node` implementation can be swapped in without changing agent code.
  - Because no single LLM provider was mandated, the agent exposes a provider factory (`LLM_PROVIDER=openai|gemini|mock`, defaulting to `mock` when no API key is set) so tests and local demos work immediately with or without API credentials.
