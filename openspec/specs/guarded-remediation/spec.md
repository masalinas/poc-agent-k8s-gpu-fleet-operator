# guarded-remediation Specification

## Purpose

Enforces safety policies and a Human-in-the-Loop approval gate around cluster-mutating GPU fleet remediations, ensuring blast-radius bounds, dry-run visibility, explicit operator confirmation, and auditable execution outcomes.

## Requirements

### Requirement: Policy validation and blast-radius limits
The remediation workflow SHALL validate every proposed cluster mutation against safety policies before requesting approval or executing, rejecting plans that exceed the maximum allowed blast radius per run (at most one node cordoned per incident run) or target non-existent resources.

#### Scenario: Reject remediation exceeding node blast-radius limit
- **WHEN** a proposed remediation plan attempts to cordon more than one GPU node in a single incident run
- **THEN** the workflow blocks the plan with a policy-violation reason and executes no cluster mutations

#### Scenario: Reject remediation targeting an unknown resource
- **WHEN** a proposed remediation action references a node or pod that does not exist in the cluster
- **THEN** the workflow blocks the action before requesting human approval and reports the validation error

### Requirement: Human-in-the-Loop approval pause before mutation
The remediation workflow SHALL pause execution before applying any policy-approved mutating action and present a dry-run preview showing the exact action type, target resource, rationale, and expected impact to the operator.

#### Scenario: Pause and await operator decision for valid remediation
- **WHEN** the triage agent proposes a valid node cordon and pod reschedule action
- **THEN** the workflow interrupts execution prior to mutating the cluster and surfaces a dry-run preview awaiting an explicit approve or reject decision

#### Scenario: Execute remediation after operator approval
- **WHEN** the operator resumes the paused workflow with an approval decision
- **THEN** the workflow executes the approved mutations against the cluster backend and returns updated cluster verification state

#### Scenario: Abort remediation after operator rejection
- **WHEN** the operator resumes the paused workflow with a rejection decision
- **THEN** the workflow executes zero cluster mutations and completes with a rejected status while preserving the triage diagnosis

### Requirement: Remediation audit trail
The workflow SHALL record an ordered audit log for every incident run capturing policy checks, dry-run previews, operator approval or rejection decisions, and mutation execution results.

#### Scenario: Audit log captures approved execution
- **WHEN** a proposed remediation passes policy checks, is approved by the operator, and executes successfully
- **THEN** the run output includes timestamped audit entries for policy evaluation, operator decision, and each executed mutation outcome

#### Scenario: Audit log captures rejected or policy-blocked remediation
- **WHEN** a proposed remediation is blocked by policy or rejected by the operator
- **THEN** the run output includes audit entries explaining why execution was prevented and confirming zero mutations were applied
