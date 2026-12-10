# gpu-fleet-adapter Specification

## Purpose

Provides a unified, strongly typed contract for reading Kubernetes GPU node state, workload pod events, and hardware GPU telemetry, as well as applying controlled cluster remediation actions against either a simulated GPU fleet or a live cluster backend.

## Requirements

### Requirement: Inspect GPU nodes and capacity
The system SHALL expose node inventory for GPU-enabled nodes including node readiness, schedulable status, GPU model, total GPU count, allocated GPU count, and node taints or labels.

#### Scenario: List GPU nodes across the fleet
- **WHEN** a caller queries the fleet for GPU nodes
- **THEN** the system returns every GPU node with its readiness state, unschedulable flag, total GPUs, allocated GPUs, and active taints

#### Scenario: Filter GPU nodes by health or schedulability
- **WHEN** a caller queries GPU nodes with a filter for degraded or cordoned nodes
- **THEN** the system returns only nodes matching that filter criteria

### Requirement: Inspect workload pod status and Kubernetes events
The system SHALL return pod phase, restart count, container termination reasons, requested GPU count, assigned node, and recent Kubernetes events for pods in a target namespace.

#### Scenario: Retrieve pod diagnostics for an existing workload
- **WHEN** a caller requests status and events for a pod that exists in the cluster
- **THEN** the system returns the pod phase, termination reason if any, requested GPU count, assigned node, and ordered event entries

#### Scenario: Request diagnostics for an unknown pod
- **WHEN** a caller requests status for a pod name that does not exist in the specified namespace
- **THEN** the system returns a structured not-found error without mutating cluster state

### Requirement: Inspect GPU hardware telemetry
The system SHALL expose per-GPU hardware metrics for a node including GPU index, utilization percentage, memory used and total, temperature, active Xid error codes, and ECC error counts.

#### Scenario: Retrieve telemetry for a node with hardware faults
- **WHEN** a caller queries GPU telemetry for a node experiencing a hardware fault
- **THEN** the system returns per-GPU telemetry containing the active Xid error code and affected GPU index

#### Scenario: Query telemetry for a non-existent node
- **WHEN** a caller requests GPU telemetry for an unknown node name
- **THEN** the system returns a structured not-found error

### Requirement: Apply node cordon and pod rescheduling mutations
The system SHALL support cordoning a GPU node to prevent new scheduling and rescheduling a failing workload pod onto an eligible healthy GPU node with sufficient free capacity.

#### Scenario: Cordon a degraded GPU node
- **WHEN** a caller requests cordoning an existing schedulable GPU node with a reason
- **THEN** the node is marked unschedulable and subsequent node listings reflect the cordoned state and reason annotation

#### Scenario: Reschedule a pod when healthy capacity exists
- **WHEN** a caller requests rescheduling a pod onto a healthy schedulable node
- **THEN** the pod is moved to an eligible node with enough unallocated GPUs and transitions out of its failed state

#### Scenario: Reject rescheduling when no node has sufficient GPU capacity
- **WHEN** a caller requests rescheduling a pod whose GPU request exceeds free GPUs on every schedulable healthy node
- **THEN** the system rejects the mutation with a capacity-unavailable error and leaves existing pod placement unchanged

### Requirement: Deterministic built-in incident scenarios
The simulated fleet backend SHALL provide named, reproducible incident presets covering a GPU hardware Xid fault, a training pod out-of-memory failure, and a pending pod blocked by GPU fragmentation.

#### Scenario: Load the Xid hardware failure scenario
- **WHEN** the simulated fleet is initialized with the `xid-79` scenario
- **THEN** the cluster contains a training pod failing on a GPU node reporting an active Xid 79 error alongside at least one healthy schedulable node with free GPUs

#### Scenario: Load the OOM failure scenario
- **WHEN** the simulated fleet is initialized with the `oom-killed` scenario
- **THEN** the cluster contains a training pod terminated with an `OOMKilled` reason on a node whose GPU hardware reports no Xid errors

#### Scenario: Load the GPU fragmentation scenario
- **WHEN** the simulated fleet is initialized with the `gpu-fragmentation` scenario
- **THEN** the cluster contains a `Pending` multi-GPU pod with an `Insufficient nvidia.com/gpu` scheduler event even though total free GPUs across nodes exceed its request
