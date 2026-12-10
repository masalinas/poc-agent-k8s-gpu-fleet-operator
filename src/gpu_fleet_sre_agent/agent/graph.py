from __future__ import annotations

import json
import operator
import re
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError

from gpu_fleet_sre_agent.cluster.adapter import ClusterAdapter
from gpu_fleet_sre_agent.domain.types import (
    AuditEntry,
    CordonNodeAction,
    DryRunActionPreview,
    HumanApprovalDecision,
    MutationResult,
    PolicyEvaluation,
    ReschedulePodAction,
    TriageDiagnosis,
)
from gpu_fleet_sre_agent.policy.remediation_policy import (
    RemediationPolicyConfig,
    evaluate_remediation_policy,
    format_dry_run_preview,
)
from gpu_fleet_sre_agent.tools.diagnostic_tools import create_diagnostic_tools

RemediationOutcome = Literal[
    "pending",
    "advice_only",
    "policy_blocked",
    "rejected",
    "executed",
    "failed",
]


class HitlInterruptPayload(BaseModel):
    diagnosis: TriageDiagnosis
    previews: list[DryRunActionPreview]
    formatted_preview: str
    prompt: str


class GpuSreAgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    triage_iterations: int
    diagnosis: TriageDiagnosis | None
    policy_evaluation: PolicyEvaluation | None
    human_decision: HumanApprovalDecision | None
    mutation_results: list[MutationResult]
    verification_summary: str | None
    remediation_outcome: RemediationOutcome
    audit_log: Annotated[list[AuditEntry], operator.add]


SYSTEM_PROMPT = """You are a Senior Kubernetes GPU Fleet SRE Agent.
Investigate reported GPU training incidents using ONLY your read-only diagnostic tools:
1. Inspect the affected pod status and Kubernetes events (get_pod_status).
2. Inspect GPU fleet node inventory and capacity (list_gpu_nodes).
3. If the pod is assigned to a node, inspect its NVIDIA DCGM GPU telemetry (get_gpu_telemetry).

Decision rules:
- Correlate Kubernetes events with GPU hardware telemetry before concluding a root cause.
- Only propose "cordon_node" and "reschedule_pod" when hardware telemetry confirms a
  node-level GPU fault (e.g., Xid errors).
- Never propose cordoning healthy nodes for workload OOMKilled errors or GPU scheduling
  fragmentation; return advice-only recommendations with proposed_actions: [].
- When you have gathered sufficient evidence, return ONLY a valid JSON object matching:
  {
    "root_cause_category": "gpu_hardware_xid" | "workload_oom" | "gpu_fragmentation" | "unknown",
    "severity": "critical" | "high" | "medium" | "low",
    "summary": string,
    "affected_resources": string[],
    "evidence": string[],
    "recommendations": string[],
    "proposed_actions": Array<
      | { "type": "cordon_node", "node_name": string, "reason": string }
      | { "type": "reschedule_pod", "namespace": string, "pod_name": string, "reason": string }
    >
  }"""

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _try_parse_diagnosis_from_text(content: Any) -> TriageDiagnosis | None:
    if not isinstance(content, str):
        return None
    trimmed = content.strip()
    match = _FENCED_JSON_RE.search(trimmed)
    candidate = match.group(1).strip() if match else trimmed
    try:
        parsed = json.loads(candidate)
        return TriageDiagnosis.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError):
        return None


_ALLOWED_CHECKPOINT_TYPES: tuple[tuple[str, str], ...] = (
    ("gpu_fleet_sre_agent.domain.types", "TriageDiagnosis"),
    ("gpu_fleet_sre_agent.domain.types", "CordonNodeAction"),
    ("gpu_fleet_sre_agent.domain.types", "ReschedulePodAction"),
    ("gpu_fleet_sre_agent.domain.types", "DryRunActionPreview"),
    ("gpu_fleet_sre_agent.domain.types", "PolicyEvaluation"),
    ("gpu_fleet_sre_agent.domain.types", "HumanApprovalDecision"),
    ("gpu_fleet_sre_agent.domain.types", "MutationResult"),
    ("gpu_fleet_sre_agent.domain.types", "AuditEntry"),
)


def create_default_checkpointer() -> MemorySaver:
    """Create a MemorySaver with an explicit msgpack allowlist for domain models."""
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_CHECKPOINT_TYPES)
    )


def create_gpu_fleet_sre_agent(
    adapter: ClusterAdapter,
    model: BaseChatModel,
    *,
    policy_config: RemediationPolicyConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    max_triage_iterations: int = 6,
) -> CompiledStateGraph[GpuSreAgentState, Any, GpuSreAgentState, GpuSreAgentState]:
    effective_checkpointer: BaseCheckpointSaver[Any] = (
        checkpointer if checkpointer is not None else create_default_checkpointer()
    )

    # Bind ONLY read-only tools — mutating adapter methods are structurally unreachable here.
    read_only_tools = create_diagnostic_tools(adapter)
    triage_model = model.bind_tools(list(read_only_tools))
    read_only_tool_node = ToolNode(list(read_only_tools))

    async def triage_llm_node(state: GpuSreAgentState) -> GpuSreAgentState:
        input_messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state.get("messages", []),
        ]
        response = await triage_model.ainvoke(input_messages)
        return {
            "messages": [response],
            "triage_iterations": state.get("triage_iterations", 0) + 1,
        }

    def route_after_triage(
        state: GpuSreAgentState,
    ) -> Literal["read_only_tools", "synthesize_report"]:
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        if (
            isinstance(last_message, AIMessage)
            and last_message.tool_calls
            and state.get("triage_iterations", 0) < max_triage_iterations
        ):
            return "read_only_tools"
        return "synthesize_report"

    async def synthesize_report_node(state: GpuSreAgentState) -> GpuSreAgentState:
        messages = state.get("messages", [])
        last_ai = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)),
            None,
        )
        diagnosis = _try_parse_diagnosis_from_text(last_ai.content if last_ai else None)

        if diagnosis is None:
            structured_model = model.with_structured_output(TriageDiagnosis)
            result = await structured_model.ainvoke(
                [
                    SystemMessage(
                        content=(
                            "Synthesize the preceding GPU cluster investigation into the "
                            "required structured TriageDiagnosis schema."
                        )
                    ),
                    *messages,
                ]
            )
            diagnosis = TriageDiagnosis.model_validate(result)

        is_advice_only = len(diagnosis.proposed_actions) == 0
        audit_entry = AuditEntry(
            timestamp=_now_iso(),
            stage="triage",
            status="info",
            message=(
                f"Diagnosis complete: category={diagnosis.root_cause_category}, "
                f"severity={diagnosis.severity}, "
                f"proposed_actions={len(diagnosis.proposed_actions)}."
            ),
            details={
                "root_cause_category": diagnosis.root_cause_category,
                "severity": diagnosis.severity,
                "proposed_action_count": len(diagnosis.proposed_actions),
            },
        )

        return {
            "diagnosis": diagnosis,
            "mutation_results": [],
            "remediation_outcome": "advice_only" if is_advice_only else "pending",
            "audit_log": [audit_entry],
        }

    def route_after_synthesize(state: GpuSreAgentState) -> str:
        diagnosis = state.get("diagnosis")
        if diagnosis is not None and len(diagnosis.proposed_actions) > 0:
            return "policy_check"
        return END

    async def policy_check_node(state: GpuSreAgentState) -> GpuSreAgentState:
        diagnosis = state.get("diagnosis")
        actions = diagnosis.proposed_actions if diagnosis is not None else []
        evaluation = await evaluate_remediation_policy(actions, adapter, policy_config)

        if evaluation.allowed:
            audit_entry = AuditEntry(
                timestamp=_now_iso(),
                stage="policy_check",
                status="allowed",
                message=f"Policy check passed for {len(actions)} proposed action(s).",
                details={"action_count": len(actions)},
            )
        else:
            audit_entry = AuditEntry(
                timestamp=_now_iso(),
                stage="policy_check",
                status="blocked",
                message=(
                    "Policy check blocked remediation; zero cluster mutations applied. "
                    f"Violations: {'; '.join(evaluation.violations)}"
                ),
                details={"violations": evaluation.violations},
            )

        return {
            "policy_evaluation": evaluation,
            "remediation_outcome": "pending" if evaluation.allowed else "policy_blocked",
            "audit_log": [audit_entry],
        }

    def route_after_policy(state: GpuSreAgentState) -> str:
        evaluation = state.get("policy_evaluation")
        if evaluation is not None and evaluation.allowed:
            return "hitl_approval"
        return END

    async def hitl_approval_node(state: GpuSreAgentState) -> GpuSreAgentState:
        diagnosis = state.get("diagnosis")
        if diagnosis is None:
            raise RuntimeError("hitl_approval_node reached without a triage diagnosis.")
        evaluation = state.get("policy_evaluation")
        previews = evaluation.previews if evaluation is not None else []
        formatted_preview = format_dry_run_preview(previews)

        payload = HitlInterruptPayload(
            diagnosis=diagnosis,
            previews=previews,
            formatted_preview=formatted_preview,
            prompt="Approve these cluster-mutating GPU remediation actions? (approve/reject)",
        )

        # Pause execution here until the operator resumes with Command(resume=...).
        raw_decision = interrupt(payload.model_dump())
        decision = HumanApprovalDecision.model_validate(raw_decision)

        preview_audit = AuditEntry(
            timestamp=_now_iso(),
            stage="hitl_preview",
            status="info",
            message=f"Presented dry-run preview for {len(previews)} action(s) to operator.",
            details={"previews": [p.model_dump() for p in previews]},
        )

        comment_suffix = (
            f" Comment: {decision.operator_comment}" if decision.operator_comment else ""
        )
        if decision.approved:
            decision_audit = AuditEntry(
                timestamp=_now_iso(),
                stage="hitl_decision",
                status="approved",
                message=f"Operator approved remediation.{comment_suffix}",
                details={
                    "approved": True,
                    "operator_comment": decision.operator_comment,
                },
            )
        else:
            decision_audit = AuditEntry(
                timestamp=_now_iso(),
                stage="hitl_decision",
                status="rejected",
                message=(
                    "Operator rejected remediation; zero cluster mutations applied."
                    f"{comment_suffix}"
                ),
                details={
                    "approved": False,
                    "operator_comment": decision.operator_comment,
                },
            )

        return {
            "human_decision": decision,
            "remediation_outcome": "pending" if decision.approved else "rejected",
            "audit_log": [preview_audit, decision_audit],
        }

    def route_after_approval(state: GpuSreAgentState) -> str:
        decision = state.get("human_decision")
        if decision is not None and decision.approved:
            return "execute_remediate"
        return END

    async def execute_remediate_node(state: GpuSreAgentState) -> GpuSreAgentState:
        diagnosis = state.get("diagnosis")
        actions = diagnosis.proposed_actions if diagnosis is not None else []
        results: list[MutationResult] = []
        audit_entries: list[AuditEntry] = []

        for action in actions:
            try:
                if isinstance(action, CordonNodeAction):
                    updated_node = await adapter.cordon_node(
                        action.node_name,
                        action.reason,
                    )
                    unsched_str = str(updated_node.unschedulable).lower()
                    msg = f"Cordoned node {updated_node.name} (unschedulable={unsched_str})."
                    results.append(MutationResult(action=action, success=True, message=msg))
                    audit_entries.append(
                        AuditEntry(
                            timestamp=_now_iso(),
                            stage="remediation",
                            status="succeeded",
                            message=msg,
                            details={"action": action.model_dump()},
                        )
                    )
                elif isinstance(action, ReschedulePodAction):
                    updated_pod = await adapter.reschedule_pod(
                        action.namespace,
                        action.pod_name,
                        action.reason,
                    )
                    msg = (
                        f"Rescheduled pod {updated_pod.namespace}/{updated_pod.name} "
                        f"onto {updated_pod.node_name} (phase={updated_pod.phase})."
                    )
                    results.append(MutationResult(action=action, success=True, message=msg))
                    audit_entries.append(
                        AuditEntry(
                            timestamp=_now_iso(),
                            stage="remediation",
                            status="succeeded",
                            message=msg,
                            details={
                                "action": action.model_dump(),
                                "new_node": updated_pod.node_name,
                                "phase": updated_pod.phase,
                            },
                        )
                    )
            except Exception as err:
                err_message = str(err)
                results.append(
                    MutationResult(action=action, success=False, message=err_message)
                )
                audit_entries.append(
                    AuditEntry(
                        timestamp=_now_iso(),
                        stage="remediation",
                        status="failed",
                        message=f"Mutation {action.type} failed: {err_message}",
                        details={"action": action.model_dump(), "error": err_message},
                    )
                )

        all_succeeded = all(r.success for r in results)
        return {
            "mutation_results": results,
            "remediation_outcome": "executed" if all_succeeded else "failed",
            "audit_log": audit_entries,
        }

    async def verify_cluster_node(state: GpuSreAgentState) -> GpuSreAgentState:
        diagnosis = state.get("diagnosis")
        actions = diagnosis.proposed_actions if diagnosis is not None else []
        lines: list[str] = []

        nodes = await adapter.list_gpu_nodes()
        for action in actions:
            if isinstance(action, CordonNodeAction):
                node = next((n for n in nodes if n.name == action.node_name), None)
                if node is not None:
                    unsched_str = str(node.unschedulable).lower()
                    lines.append(
                        f"node/{node.name}: unschedulable={unsched_str}, "
                        f"allocated={node.gpu_allocated}/{node.gpu_total} GPUs"
                    )
            elif isinstance(action, ReschedulePodAction):
                pod = await adapter.get_pod_status_and_events(
                    action.namespace,
                    action.pod_name,
                )
                lines.append(
                    f"pod/{pod.namespace}/{pod.name}: phase={pod.phase}, "
                    f"node={pod.node_name or 'unassigned'}"
                )

        summary = " | ".join(lines)
        outcome = state.get("remediation_outcome", "failed")
        audit_entry = AuditEntry(
            timestamp=_now_iso(),
            stage="verification",
            status="succeeded" if outcome == "executed" else "failed",
            message=f"Post-remediation cluster verification: {summary}",
        )

        return {
            "verification_summary": summary,
            "messages": [
                AIMessage(
                    content=f"Remediation {outcome}. Cluster verification: {summary}"
                )
            ],
            "audit_log": [audit_entry],
        }

    builder: StateGraph[GpuSreAgentState, Any, GpuSreAgentState, GpuSreAgentState] = (
        StateGraph(GpuSreAgentState)
    )
    builder.add_node("triage_llm", triage_llm_node)
    builder.add_node("read_only_tools", read_only_tool_node)
    builder.add_node("synthesize_report", synthesize_report_node)
    builder.add_node("policy_check", policy_check_node)
    builder.add_node("hitl_approval", hitl_approval_node)
    builder.add_node("execute_remediate", execute_remediate_node)
    builder.add_node("verify_cluster", verify_cluster_node)

    builder.add_edge(START, "triage_llm")
    builder.add_conditional_edges(
        "triage_llm",
        route_after_triage,
        {
            "read_only_tools": "read_only_tools",
            "synthesize_report": "synthesize_report",
        },
    )
    builder.add_edge("read_only_tools", "triage_llm")
    builder.add_conditional_edges(
        "synthesize_report",
        route_after_synthesize,
        {
            "policy_check": "policy_check",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "policy_check",
        route_after_policy,
        {
            "hitl_approval": "hitl_approval",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "hitl_approval",
        route_after_approval,
        {
            "execute_remediate": "execute_remediate",
            END: END,
        },
    )
    builder.add_edge("execute_remediate", "verify_cluster")
    builder.add_edge("verify_cluster", END)

    return builder.compile(checkpointer=effective_checkpointer)


def create_resume_command(decision: HumanApprovalDecision) -> Command[Any]:
    return Command(resume=decision.model_dump())
