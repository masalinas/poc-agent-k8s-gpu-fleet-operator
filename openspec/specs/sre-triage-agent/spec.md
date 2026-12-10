# sre-triage-agent Specification

## Purpose

Runs a stateful GPU fleet SRE triage workflow that correlates Kubernetes workload state with GPU hardware telemetry to diagnose incidents, produce structured findings, and propose targeted remediations without mutating infrastructure during diagnosis.

## Requirements

### Requirement: Multi-source incident investigation
The triage agent SHALL investigate a reported GPU workload incident using read-only inspection operations across Kubernetes nodes, workload pod events, and node GPU telemetry before concluding a root cause.

#### Scenario: Correlate failing pod with GPU Xid hardware fault
- **WHEN** an operator reports a crashing training pod in the `xid-79` scenario
- **THEN** the agent inspects the pod events and its assigned node's GPU telemetry and identifies the Xid 79 GPU hardware fault as the root cause

#### Scenario: Distinguish workload OOM from hardware failure
- **WHEN** an operator reports a crashing training pod in the `oom-killed` scenario
- **THEN** the agent checks pod termination details and node GPU telemetry, confirms the GPU hardware is healthy, and diagnoses a workload memory exhaustion issue rather than a faulty node

#### Scenario: Diagnose scheduling failure caused by GPU fragmentation
- **WHEN** an operator asks why a multi-GPU job is stuck in `Pending` in the `gpu-fragmentation` scenario
- **THEN** the agent inspects pod scheduler events and fleet-wide per-node free GPU counts and identifies GPU fragmentation across nodes as the root cause

### Requirement: Structured triage report output
The triage agent SHALL emit a structured incident diagnosis containing root cause category, affected resources, supporting evidence references, severity level, and zero or more proposed remediation actions.

#### Scenario: Produce structured diagnosis with proposed remediation
- **WHEN** diagnosis completes for a hardware fault requiring node isolation and workload recovery
- **THEN** the output contains a validated diagnosis object with root cause category, evidence from K8s and GPU telemetry, and explicit proposed actions with target resources and rationale

#### Scenario: Produce advice-only diagnosis when mutation is inappropriate
- **WHEN** diagnosis completes for a workload OOM or fragmentation issue where cordoning a node would not fix the root cause
- **THEN** the output contains actionable configuration or scheduling recommendations and proposes zero destructive node-cordon actions

### Requirement: Read-only guarantee during triage phase
The triage phase SHALL NOT invoke any cluster-mutating operation directly; proposed mutations MUST be routed exclusively to the guarded remediation workflow.

#### Scenario: Triage stops before modifying cluster state
- **WHEN** the agent finishes diagnosing an incident that warrants cordoning a node
- **THEN** the cluster remains unmodified until the guarded remediation workflow validates and approves the proposed action

### Requirement: Pluggable language model configuration with deterministic mock mode
The agent SHALL support selecting an external LLM provider through environment configuration and MUST support a deterministic mock mode that executes end-to-end tool calling and triage without external network calls or API keys.

#### Scenario: Run triage in deterministic mock mode
- **WHEN** the agent is executed with the provider configured to `mock` (or with no provider credentials configured)
- **THEN** the agent executes real tool calls against the cluster backend and produces a valid structured triage report offline

#### Scenario: Fail fast on invalid provider configuration
- **WHEN** an operator selects a live LLM provider without supplying its required API key
- **THEN** the system fails fast with a clear configuration error naming the missing environment variable
