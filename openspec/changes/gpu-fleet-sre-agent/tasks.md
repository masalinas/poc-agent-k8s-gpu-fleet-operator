# Tasks

## 1. Project Scaffolding & Tooling

- [x] 1.1 Initialize `package.json` (ESM, Node 24+), `tsconfig.json` (`strict: true`, `NodeNext`), `vitest.config.ts`, `.env.example`, and `.gitignore` with LangChain.js (`@langchain/core`, `@langchain/langgraph`, `@langchain/openai`, `@langchain/google-genai`), `zod`, `tsx`, `typescript`, and `vitest`, then verify `npm install` and `npx tsc --noEmit` succeed.

## 2. Domain Models & GPU Fleet Cluster Adapter

- [x] 2.1 Implement Zod schemas and TypeScript types in `src/domain/types.ts` for GPU nodes, pods, K8s events, GPU telemetry, triage diagnoses, proposed actions, policy evaluations, and audit entries, and verify strict compilation with `npx tsc --noEmit`.
- [x] 2.2 Define the `ClusterAdapter` interface in `src/cluster/adapter.ts` and implement `MockGpuClusterAdapter` in `src/cluster/mock-adapter.ts` with deterministic `xid-79`, `oom-killed`, and `gpu-fragmentation` scenarios plus `listGpuNodes`, `getPodStatusAndEvents`, `getGpuTelemetry`, `cordonNode`, and `reschedulePod`.
- [x] 2.3 Add unit tests in `tests/mock-adapter.test.ts` covering node inventory/filtering, pod diagnostics and not-found errors, GPU telemetry faults, node cordoning, pod rescheduling (success and capacity-unavailable rejection), and all three built-in scenarios; verify `npx vitest run tests/mock-adapter.test.ts` passes.

## 3. Read-Only Diagnostic Tools & Guarded Remediation Policy

- [x] 3.1 Implement read-only LangChain tools (`list_gpu_nodes`, `get_pod_status`, `get_gpu_telemetry`) in `src/tools/diagnostic-tools.ts` with strict Zod input schemas bound only to read-only `ClusterAdapter` methods, and add unit tests in `tests/diagnostic-tools.test.ts` verifying schema validation and tool outputs via `npx vitest run tests/diagnostic-tools.test.ts`.
- [x] 3.2 Implement the remediation policy engine and dry-run preview builder in `src/policy/remediation-policy.ts` enforcing `maxCordonedNodesPerRun = 1` and verifying target node/pod existence against `ClusterAdapter`, and add unit tests in `tests/remediation-policy.test.ts` covering allowed plans, blast-radius rejections, and unknown-resource rejections via `npx vitest run tests/remediation-policy.test.ts`.

## 4. Pluggable LLM Factory & Stateful LangGraph SRE Agent

- [x] 4.1 Implement `createChatModel` and the deterministic `ScriptedGpuSreChatModel` (`BaseChatModel` with `bindTools` support) in `src/llm/model-factory.ts` supporting `mock`, `openai`, and `gemini` providers with fail-fast missing-key validation, and verify with unit tests in `tests/model-factory.test.ts` via `npx vitest run tests/model-factory.test.ts`.
- [x] 4.2 Build the LangGraph.js `StateGraph` in `src/agent/graph.ts` wiring `triage_llm`, `read_only_tools`, `synthesize_report`, `policy_check`, `hitl_approval` (`interrupt()` + `MemorySaver`), `execute_remediate`, `verify_cluster`, and structured audit logging.
- [x] 4.3 Add workflow tests in `tests/agent-graph.test.ts` exercising the compiled graph end-to-end in `mock` mode across `xid-79` (interrupt preview, approve -> cordon+reschedule+verify, and reject -> zero mutations), `oom-killed` (advice-only, zero mutations), `gpu-fragmentation` (advice-only, zero mutations), policy blast-radius block, and audit trail assertions; verify `npx vitest run tests/agent-graph.test.ts` passes.

## 5. Interactive CLI Demo & Project Documentation

- [x] 5.1 Implement the interactive CLI entrypoint in `src/cli.ts` supporting `--scenario` (`xid-79`, `oom-killed`, `gpu-fragmentation`), `--provider` (`mock`, `openai`, `gemini`), and `--auto-decision` (`approve`, `reject`) for non-interactive runs, displaying the diagnosis, dry-run preview, interactive approval prompt, and final audit trail; verify `npx tsx src/cli.ts --scenario xid-79 --auto-decision approve` and `--auto-decision reject` exit 0 with expected cluster outcomes.
- [x] 5.2 Write `README.md` documenting the architecture diagram, why read-only triage is isolated from HITL-gated mutations, how to run each scenario in mock or live LLM mode, how to swap `MockGpuClusterAdapter` for a real `@kubernetes/client-node` adapter, and how to swap `MemorySaver` for a durable checkpointer; verify every documented command runs cleanly.

## 6. End-to-End Verification

- [x] 6.1 Run the full type-check (`npx tsc --noEmit`), full test suite (`npm test`), and all three CLI scenario smoke runs (`xid-79`, `oom-killed`, `gpu-fragmentation`) and verify all pass cleanly with zero errors.
