import { z } from "zod";

export const ScenarioNameSchema = z.enum([
  "xid-79",
  "oom-killed",
  "gpu-fragmentation",
]);
export type ScenarioName = z.infer<typeof ScenarioNameSchema>;

export const NodeTaintSchema = z.object({
  key: z.string(),
  value: z.string().optional(),
  effect: z.enum(["NoSchedule", "PreferNoSchedule", "NoExecute"]),
});
export type NodeTaint = z.infer<typeof NodeTaintSchema>;

export const GpuNodeSchema = z.object({
  name: z.string(),
  ready: z.boolean(),
  unschedulable: z.boolean(),
  health: z.enum(["healthy", "degraded"]),
  gpuModel: z.string(),
  gpuTotal: z.number().int().nonnegative(),
  gpuAllocated: z.number().int().nonnegative(),
  labels: z.record(z.string()),
  taints: z.array(NodeTaintSchema),
  annotations: z.record(z.string()),
});
export type GpuNode = z.infer<typeof GpuNodeSchema>;

export const GpuNodeFilterSchema = z.object({
  health: z.enum(["healthy", "degraded"]).optional(),
  unschedulable: z.boolean().optional(),
});
export type GpuNodeFilter = z.infer<typeof GpuNodeFilterSchema>;

export const K8sEventSchema = z.object({
  timestamp: z.string(),
  type: z.enum(["Normal", "Warning"]),
  reason: z.string(),
  message: z.string(),
});
export type K8sEvent = z.infer<typeof K8sEventSchema>;

export const GpuPodSchema = z.object({
  name: z.string(),
  namespace: z.string(),
  phase: z.enum(["Running", "Pending", "CrashLoopBackOff", "Failed"]),
  nodeName: z.string().nullable(),
  requestedGpus: z.number().int().nonnegative(),
  restartCount: z.number().int().nonnegative(),
  terminationReason: z.string().nullable(),
  events: z.array(K8sEventSchema),
});
export type GpuPod = z.infer<typeof GpuPodSchema>;

export const GpuDeviceTelemetrySchema = z.object({
  gpuIndex: z.number().int().nonnegative(),
  uuid: z.string(),
  gpuUtilPct: z.number().min(0).max(100),
  memUsedMiB: z.number().nonnegative(),
  memTotalMiB: z.number().positive(),
  temperatureC: z.number(),
  xidErrors: z.array(z.number().int().positive()),
  eccDoubleBitErrors: z.number().int().nonnegative(),
});
export type GpuDeviceTelemetry = z.infer<typeof GpuDeviceTelemetrySchema>;

export const NodeGpuTelemetrySchema = z.object({
  nodeName: z.string(),
  collectedAt: z.string(),
  gpus: z.array(GpuDeviceTelemetrySchema),
});
export type NodeGpuTelemetry = z.infer<typeof NodeGpuTelemetrySchema>;

export const CordonNodeActionSchema = z.object({
  type: z.literal("cordon_node"),
  nodeName: z.string().min(1),
  reason: z.string().min(1),
});
export type CordonNodeAction = z.infer<typeof CordonNodeActionSchema>;

export const ReschedulePodActionSchema = z.object({
  type: z.literal("reschedule_pod"),
  namespace: z.string().min(1),
  podName: z.string().min(1),
  reason: z.string().min(1),
});
export type ReschedulePodAction = z.infer<typeof ReschedulePodActionSchema>;

export const ProposedActionSchema = z.discriminatedUnion("type", [
  CordonNodeActionSchema,
  ReschedulePodActionSchema,
]);
export type ProposedAction = z.infer<typeof ProposedActionSchema>;

export const TriageDiagnosisSchema = z.object({
  rootCauseCategory: z.enum([
    "gpu_hardware_xid",
    "workload_oom",
    "gpu_fragmentation",
    "unknown",
  ]),
  severity: z.enum(["critical", "high", "medium", "low"]),
  summary: z.string().min(1),
  affectedResources: z.array(z.string()),
  evidence: z.array(z.string()).min(1),
  recommendations: z.array(z.string()),
  proposedActions: z.array(ProposedActionSchema),
});
export type TriageDiagnosis = z.infer<typeof TriageDiagnosisSchema>;

export const DryRunActionPreviewSchema = z.object({
  action: ProposedActionSchema,
  expectedImpact: z.string(),
});
export type DryRunActionPreview = z.infer<typeof DryRunActionPreviewSchema>;

export const PolicyEvaluationSchema = z.object({
  allowed: z.boolean(),
  violations: z.array(z.string()),
  previews: z.array(DryRunActionPreviewSchema),
});
export type PolicyEvaluation = z.infer<typeof PolicyEvaluationSchema>;

export const HumanApprovalDecisionSchema = z.object({
  approved: z.boolean(),
  operatorComment: z.string().optional(),
});
export type HumanApprovalDecision = z.infer<typeof HumanApprovalDecisionSchema>;

export const MutationResultSchema = z.object({
  action: ProposedActionSchema,
  success: z.boolean(),
  message: z.string(),
});
export type MutationResult = z.infer<typeof MutationResultSchema>;

export const AuditEntrySchema = z.object({
  timestamp: z.string(),
  stage: z.enum([
    "triage",
    "policy_check",
    "hitl_preview",
    "hitl_decision",
    "remediation",
    "verification",
  ]),
  status: z.enum([
    "info",
    "allowed",
    "blocked",
    "approved",
    "rejected",
    "succeeded",
    "failed",
  ]),
  message: z.string(),
  details: z.record(z.unknown()).optional(),
});
export type AuditEntry = z.infer<typeof AuditEntrySchema>;

export type ClusterErrorCode =
  | "NOT_FOUND"
  | "CAPACITY_UNAVAILABLE"
  | "INVALID_STATE";

export class ClusterError extends Error {
  readonly code: ClusterErrorCode;
  readonly resource?: string;

  constructor(code: ClusterErrorCode, message: string, resource?: string) {
    super(message);
    this.name = "ClusterError";
    this.code = code;
    this.resource = resource;
  }
}
