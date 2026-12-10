import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import {
  AIMessage,
  type BaseMessage,
  isAIMessage,
  SystemMessage,
} from "@langchain/core/messages";
import {
  Annotation,
  Command,
  END,
  interrupt,
  MemorySaver,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import type { ClusterAdapter } from "../cluster/adapter.js";
import {
  type AuditEntry,
  type DryRunActionPreview,
  type HumanApprovalDecision,
  HumanApprovalDecisionSchema,
  type MutationResult,
  type PolicyEvaluation,
  type TriageDiagnosis,
  TriageDiagnosisSchema,
} from "../domain/types.js";
import {
  evaluateRemediationPolicy,
  formatDryRunPreview,
  type RemediationPolicyConfig,
} from "../policy/remediation-policy.js";
import { createDiagnosticTools } from "../tools/diagnostic-tools.js";

export type RemediationOutcome =
  | "pending"
  | "advice_only"
  | "policy_blocked"
  | "rejected"
  | "executed"
  | "failed";

export interface HitlInterruptPayload {
  diagnosis: TriageDiagnosis;
  previews: DryRunActionPreview[];
  formattedPreview: string;
  prompt: string;
}

export const GpuSreAgentState = Annotation.Root({
  ...MessagesAnnotation.spec,
  triageIterations: Annotation<number>({
    reducer: (_prev, next) => next,
    default: () => 0,
  }),
  diagnosis: Annotation<TriageDiagnosis | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  policyEvaluation: Annotation<PolicyEvaluation | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  humanDecision: Annotation<HumanApprovalDecision | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  mutationResults: Annotation<MutationResult[]>({
    reducer: (_prev, next) => next,
    default: () => [],
  }),
  verificationSummary: Annotation<string | null>({
    reducer: (_prev, next) => next,
    default: () => null,
  }),
  remediationOutcome: Annotation<RemediationOutcome>({
    reducer: (_prev, next) => next,
    default: () => "pending",
  }),
  auditLog: Annotation<AuditEntry[]>({
    reducer: (prev, next) => [...prev, ...next],
    default: () => [],
  }),
});

export type GpuSreAgentStateType = typeof GpuSreAgentState.State;

const SYSTEM_PROMPT = `You are a Senior Kubernetes GPU Fleet SRE Agent.
Investigate reported GPU training incidents using ONLY your read-only diagnostic tools:
1. Inspect the affected pod status and Kubernetes events (get_pod_status).
2. Inspect GPU fleet node inventory and capacity (list_gpu_nodes).
3. If the pod is assigned to a node, inspect that node's NVIDIA DCGM GPU telemetry (get_gpu_telemetry).

Decision rules:
- Correlate Kubernetes events with GPU hardware telemetry before concluding a root cause.
- Only propose "cordon_node" and "reschedule_pod" when hardware telemetry confirms a node-level GPU fault (e.g., Xid errors).
- Never propose cordoning healthy nodes for workload OOMKilled errors or GPU scheduling fragmentation; return advice-only recommendations with proposedActions: [].
- When you have gathered sufficient evidence, return ONLY a valid JSON object matching:
  {
    "rootCauseCategory": "gpu_hardware_xid" | "workload_oom" | "gpu_fragmentation" | "unknown",
    "severity": "critical" | "high" | "medium" | "low",
    "summary": string,
    "affectedResources": string[],
    "evidence": string[],
    "recommendations": string[],
    "proposedActions": Array<
      | { "type": "cordon_node", "nodeName": string, "reason": string }
      | { "type": "reschedule_pod", "namespace": string, "podName": string, "reason": string }
    >
  }`;

function nowIso(): string {
  return new Date().toISOString();
}

function tryParseDiagnosisFromText(content: unknown): TriageDiagnosis | null {
  if (typeof content !== "string") return null;
  const trimmed = content.trim();
  const fencedMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fencedMatch?.[1]?.trim() ?? trimmed;
  try {
    const parsed = JSON.parse(candidate) as unknown;
    const validated = TriageDiagnosisSchema.safeParse(parsed);
    return validated.success ? validated.data : null;
  } catch {
    return null;
  }
}

export interface CreateGpuFleetSreAgentOptions {
  adapter: ClusterAdapter;
  model: BaseChatModel;
  policyConfig?: Partial<RemediationPolicyConfig>;
  checkpointer?: MemorySaver;
  maxTriageIterations?: number;
}

export function createGpuFleetSreAgent(options: CreateGpuFleetSreAgentOptions) {
  const {
    adapter,
    model,
    policyConfig,
    checkpointer = new MemorySaver(),
    maxTriageIterations = 6,
  } = options;

  // Bind ONLY read-only tools to the LLM — mutating adapter methods are structurally unreachable here.
  const readOnlyTools = createDiagnosticTools(adapter);
  if (!model.bindTools) {
    throw new Error("Configured chat model does not support bindTools().");
  }
  const triageModel = model.bindTools([...readOnlyTools]);
  const readOnlyToolNode = new ToolNode([...readOnlyTools]);

  async function triageLlmNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const inputMessages: BaseMessage[] = [
      new SystemMessage(SYSTEM_PROMPT),
      ...state.messages,
    ];
    const response = await triageModel.invoke(inputMessages);
    return {
      messages: [response],
      triageIterations: state.triageIterations + 1,
    };
  }

  function routeAfterTriage(
    state: GpuSreAgentStateType,
  ): "read_only_tools" | "synthesize_report" {
    const lastMessage = state.messages[state.messages.length - 1];
    if (
      lastMessage &&
      isAIMessage(lastMessage) &&
      lastMessage.tool_calls &&
      lastMessage.tool_calls.length > 0 &&
      state.triageIterations < maxTriageIterations
    ) {
      return "read_only_tools";
    }
    return "synthesize_report";
  }

  async function synthesizeReportNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const lastAi = [...state.messages].reverse().find((m) => isAIMessage(m));
    let diagnosis = tryParseDiagnosisFromText(lastAi?.content);

    if (!diagnosis) {
      const structuredModel = model.withStructuredOutput(TriageDiagnosisSchema);
      const result = await structuredModel.invoke([
        new SystemMessage(
          "Synthesize the preceding GPU cluster investigation into the required structured TriageDiagnosis schema.",
        ),
        ...state.messages,
      ]);
      diagnosis = TriageDiagnosisSchema.parse(result);
    }

    const isAdviceOnly = diagnosis.proposedActions.length === 0;
    const auditEntry: AuditEntry = {
      timestamp: nowIso(),
      stage: "triage",
      status: "info",
      message: `Diagnosis complete: category=${diagnosis.rootCauseCategory}, severity=${diagnosis.severity}, proposedActions=${diagnosis.proposedActions.length}.`,
      details: {
        rootCauseCategory: diagnosis.rootCauseCategory,
        severity: diagnosis.severity,
        proposedActionCount: diagnosis.proposedActions.length,
      },
    };

    return {
      diagnosis,
      remediationOutcome: isAdviceOnly ? "advice_only" : "pending",
      auditLog: [auditEntry],
    };
  }

  function routeAfterSynthesize(
    state: GpuSreAgentStateType,
  ): "policy_check" | typeof END {
    if (state.diagnosis && state.diagnosis.proposedActions.length > 0) {
      return "policy_check";
    }
    return END;
  }

  async function policyCheckNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const actions = state.diagnosis?.proposedActions ?? [];
    const evaluation = await evaluateRemediationPolicy(
      actions,
      adapter,
      policyConfig,
    );

    const auditEntry: AuditEntry = evaluation.allowed
      ? {
          timestamp: nowIso(),
          stage: "policy_check",
          status: "allowed",
          message: `Policy check passed for ${actions.length} proposed action(s).`,
          details: { actionCount: actions.length },
        }
      : {
          timestamp: nowIso(),
          stage: "policy_check",
          status: "blocked",
          message: `Policy check blocked remediation; zero cluster mutations applied. Violations: ${evaluation.violations.join("; ")}`,
          details: { violations: evaluation.violations },
        };

    return {
      policyEvaluation: evaluation,
      remediationOutcome: evaluation.allowed ? "pending" : "policy_blocked",
      auditLog: [auditEntry],
    };
  }

  function routeAfterPolicy(
    state: GpuSreAgentStateType,
  ): "hitl_approval" | typeof END {
    if (state.policyEvaluation?.allowed) {
      return "hitl_approval";
    }
    return END;
  }

  async function hitlApprovalNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const diagnosis = state.diagnosis!;
    const previews = state.policyEvaluation?.previews ?? [];
    const formattedPreview = formatDryRunPreview(previews);

    const payload: HitlInterruptPayload = {
      diagnosis,
      previews,
      formattedPreview,
      prompt: "Approve these cluster-mutating GPU remediation actions? (approve/reject)",
    };

    // Pause execution here until the operator resumes with Command({ resume: { approved, operatorComment? } }).
    const rawDecision = interrupt(payload);
    const decision = HumanApprovalDecisionSchema.parse(rawDecision);

    const previewAudit: AuditEntry = {
      timestamp: nowIso(),
      stage: "hitl_preview",
      status: "info",
      message: `Presented dry-run preview for ${previews.length} action(s) to operator.`,
      details: { previews },
    };

    const decisionAudit: AuditEntry = decision.approved
      ? {
          timestamp: nowIso(),
          stage: "hitl_decision",
          status: "approved",
          message: `Operator approved remediation.${decision.operatorComment ? ` Comment: ${decision.operatorComment}` : ""}`,
          details: { approved: true, operatorComment: decision.operatorComment },
        }
      : {
          timestamp: nowIso(),
          stage: "hitl_decision",
          status: "rejected",
          message: `Operator rejected remediation; zero cluster mutations applied.${decision.operatorComment ? ` Comment: ${decision.operatorComment}` : ""}`,
          details: { approved: false, operatorComment: decision.operatorComment },
        };

    return {
      humanDecision: decision,
      remediationOutcome: decision.approved ? "pending" : "rejected",
      auditLog: [previewAudit, decisionAudit],
    };
  }

  function routeAfterApproval(
    state: GpuSreAgentStateType,
  ): "execute_remediate" | typeof END {
    if (state.humanDecision?.approved) {
      return "execute_remediate";
    }
    return END;
  }

  async function executeRemediateNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const actions = state.diagnosis?.proposedActions ?? [];
    const results: MutationResult[] = [];
    const auditEntries: AuditEntry[] = [];

    for (const action of actions) {
      try {
        if (action.type === "cordon_node") {
          const updatedNode = await adapter.cordonNode(
            action.nodeName,
            action.reason,
          );
          const msg = `Cordoned node ${updatedNode.name} (unschedulable=${updatedNode.unschedulable}).`;
          results.push({ action, success: true, message: msg });
          auditEntries.push({
            timestamp: nowIso(),
            stage: "remediation",
            status: "succeeded",
            message: msg,
            details: { action },
          });
        } else if (action.type === "reschedule_pod") {
          const updatedPod = await adapter.reschedulePod(
            action.namespace,
            action.podName,
            action.reason,
          );
          const msg = `Rescheduled pod ${updatedPod.namespace}/${updatedPod.name} onto ${updatedPod.nodeName} (phase=${updatedPod.phase}).`;
          results.push({ action, success: true, message: msg });
          auditEntries.push({
            timestamp: nowIso(),
            stage: "remediation",
            status: "succeeded",
            message: msg,
            details: { action, newNode: updatedPod.nodeName, phase: updatedPod.phase },
          });
        }
      } catch (err) {
        const errMessage = err instanceof Error ? err.message : String(err);
        results.push({ action, success: false, message: errMessage });
        auditEntries.push({
          timestamp: nowIso(),
          stage: "remediation",
          status: "failed",
          message: `Mutation ${action.type} failed: ${errMessage}`,
          details: { action, error: errMessage },
        });
      }
    }

    const allSucceeded = results.every((r) => r.success);
    return {
      mutationResults: results,
      remediationOutcome: allSucceeded ? "executed" : "failed",
      auditLog: auditEntries,
    };
  }

  async function verifyClusterNode(
    state: GpuSreAgentStateType,
  ): Promise<Partial<GpuSreAgentStateType>> {
    const actions = state.diagnosis?.proposedActions ?? [];
    const lines: string[] = [];

    const nodes = await adapter.listGpuNodes();
    for (const action of actions) {
      if (action.type === "cordon_node") {
        const node = nodes.find((n) => n.name === action.nodeName);
        if (node) {
          lines.push(
            `node/${node.name}: unschedulable=${node.unschedulable}, allocated=${node.gpuAllocated}/${node.gpuTotal} GPUs`,
          );
        }
      } else if (action.type === "reschedule_pod") {
        const pod = await adapter.getPodStatusAndEvents(
          action.namespace,
          action.podName,
        );
        lines.push(
          `pod/${pod.namespace}/${pod.name}: phase=${pod.phase}, node=${pod.nodeName ?? "unassigned"}`,
        );
      }
    }

    const summary = lines.join(" | ");
    const auditEntry: AuditEntry = {
      timestamp: nowIso(),
      stage: "verification",
      status: state.remediationOutcome === "executed" ? "succeeded" : "failed",
      message: `Post-remediation cluster verification: ${summary}`,
    };

    return {
      verificationSummary: summary,
      messages: [
        new AIMessage(
          `Remediation ${state.remediationOutcome}. Cluster verification: ${summary}`,
        ),
      ],
      auditLog: [auditEntry],
    };
  }

  const graph = new StateGraph(GpuSreAgentState)
    .addNode("triage_llm", triageLlmNode)
    .addNode("read_only_tools", readOnlyToolNode)
    .addNode("synthesize_report", synthesizeReportNode)
    .addNode("policy_check", policyCheckNode)
    .addNode("hitl_approval", hitlApprovalNode)
    .addNode("execute_remediate", executeRemediateNode)
    .addNode("verify_cluster", verifyClusterNode)
    .addEdge(START, "triage_llm")
    .addConditionalEdges("triage_llm", routeAfterTriage, {
      read_only_tools: "read_only_tools",
      synthesize_report: "synthesize_report",
    })
    .addEdge("read_only_tools", "triage_llm")
    .addConditionalEdges("synthesize_report", routeAfterSynthesize, {
      policy_check: "policy_check",
      [END]: END,
    })
    .addConditionalEdges("policy_check", routeAfterPolicy, {
      hitl_approval: "hitl_approval",
      [END]: END,
    })
    .addConditionalEdges("hitl_approval", routeAfterApproval, {
      execute_remediate: "execute_remediate",
      [END]: END,
    })
    .addEdge("execute_remediate", "verify_cluster")
    .addEdge("verify_cluster", END);

  return graph.compile({ checkpointer });
}

export function createResumeCommand(decision: HumanApprovalDecision): Command {
  return new Command({ resume: decision });
}
