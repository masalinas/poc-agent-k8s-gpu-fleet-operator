from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

ScenarioName = Literal["xid-79", "oom-killed", "gpu-fragmentation"]
VALID_SCENARIOS: tuple[ScenarioName, ...] = (
    "xid-79",
    "oom-killed",
    "gpu-fragmentation",
)

NodeHealth = Literal["healthy", "degraded"]
TaintEffect = Literal["NoSchedule", "PreferNoSchedule", "NoExecute"]
K8sEventType = Literal["Normal", "Warning"]
PodPhase = Literal["Running", "Pending", "CrashLoopBackOff", "Failed"]
RootCauseCategory = Literal[
    "gpu_hardware_xid",
    "workload_oom",
    "gpu_fragmentation",
    "unknown",
]
Severity = Literal["critical", "high", "medium", "low"]
AuditStage = Literal[
    "triage",
    "policy_check",
    "hitl_preview",
    "hitl_decision",
    "remediation",
    "verification",
]
AuditStatus = Literal[
    "info",
    "allowed",
    "blocked",
    "approved",
    "rejected",
    "succeeded",
    "failed",
]
ClusterErrorCode = Literal["NOT_FOUND", "CAPACITY_UNAVAILABLE", "INVALID_STATE"]


class NodeTaint(BaseModel):
    key: str
    value: str | None = None
    effect: TaintEffect


class GpuNode(BaseModel):
    name: str
    ready: bool
    unschedulable: bool
    health: NodeHealth
    gpu_model: str
    gpu_total: int = Field(ge=0)
    gpu_allocated: int = Field(ge=0)
    labels: dict[str, str] = Field(default_factory=dict)
    taints: list[NodeTaint] = Field(default_factory=list)
    annotations: dict[str, str] = Field(default_factory=dict)


class GpuNodeFilter(BaseModel):
    health: NodeHealth | None = None
    unschedulable: bool | None = None


class K8sEvent(BaseModel):
    timestamp: str
    type: K8sEventType
    reason: str
    message: str


class GpuPod(BaseModel):
    name: str
    namespace: str
    phase: PodPhase
    node_name: str | None = None
    requested_gpus: int = Field(ge=0)
    restart_count: int = Field(ge=0)
    termination_reason: str | None = None
    events: list[K8sEvent] = Field(default_factory=list)


class GpuDeviceTelemetry(BaseModel):
    gpu_index: int = Field(ge=0)
    uuid: str
    gpu_util_pct: float = Field(ge=0, le=100)
    mem_used_mib: float = Field(ge=0)
    mem_total_mib: float = Field(gt=0)
    temperature_c: float
    xid_errors: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list)
    ecc_double_bit_errors: int = Field(ge=0)


class NodeGpuTelemetry(BaseModel):
    node_name: str
    collected_at: str
    gpus: list[GpuDeviceTelemetry]


class CordonNodeAction(BaseModel):
    type: Literal["cordon_node"] = "cordon_node"
    node_name: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ReschedulePodAction(BaseModel):
    type: Literal["reschedule_pod"] = "reschedule_pod"
    namespace: str = Field(min_length=1)
    pod_name: str = Field(min_length=1)
    reason: str = Field(min_length=1)


ProposedAction = Annotated[
    CordonNodeAction | ReschedulePodAction,
    Field(discriminator="type"),
]


class TriageDiagnosis(BaseModel):
    root_cause_category: RootCauseCategory
    severity: Severity
    summary: str = Field(min_length=1)
    affected_resources: list[str]
    evidence: list[str] = Field(min_length=1)
    recommendations: list[str]
    proposed_actions: list[ProposedAction]


class DryRunActionPreview(BaseModel):
    action: ProposedAction
    expected_impact: str


class PolicyEvaluation(BaseModel):
    allowed: bool
    violations: list[str]
    previews: list[DryRunActionPreview]


class HumanApprovalDecision(BaseModel):
    approved: bool
    operator_comment: str | None = None


class MutationResult(BaseModel):
    action: ProposedAction
    success: bool
    message: str


class AuditEntry(BaseModel):
    timestamp: str
    stage: AuditStage
    status: AuditStatus
    message: str
    details: dict[str, Any] | None = None


class ClusterError(Exception):
    def __init__(
        self,
        code: ClusterErrorCode,
        message: str,
        resource: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code: ClusterErrorCode = code
        self.resource: str | None = resource
