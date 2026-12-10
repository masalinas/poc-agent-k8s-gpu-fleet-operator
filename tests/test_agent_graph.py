from __future__ import annotations

from typing import cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from gpu_fleet_sre_agent.agent.graph import (
    HitlInterruptPayload,
    create_gpu_fleet_sre_agent,
    create_resume_command,
)
from gpu_fleet_sre_agent.cluster.mock_adapter import MockGpuClusterAdapter
from gpu_fleet_sre_agent.domain.types import (
    CordonNodeAction,
    HumanApprovalDecision,
    TriageDiagnosis,
)
from gpu_fleet_sre_agent.llm.model_factory import (
    ScriptedGpuSreChatModel,
    create_chat_model,
)


async def test_xid_79_pauses_before_mutating_then_executes_and_verifies_after_approval() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    model = create_chat_model(provider="mock", env={})
    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {"configurable": {"thread_id": "incident-xid-approve"}}

    # Phase 1: Run triage -> policy_check -> pause at hitl_approval
    await app.ainvoke(
        {"messages": [HumanMessage(content=adapter.default_incident_prompt)]},
        config,
    )

    paused_state = await app.aget_state(config)
    assert paused_state.next == ("hitl_approval",)

    interrupt_raw = paused_state.tasks[0].interrupts[0].value
    interrupt_payload = HitlInterruptPayload.model_validate(interrupt_raw)
    assert interrupt_payload.diagnosis.root_cause_category == "gpu_hardware_xid"
    assert len(interrupt_payload.previews) == 2
    assert "cordon_node" in interrupt_payload.formatted_preview
    assert "reschedule_pod" in interrupt_payload.formatted_preview

    # Verify read-only guarantee: cluster is completely unmodified while paused!
    nodes_while_paused = await adapter.list_gpu_nodes()
    node_01_paused = next(n for n in nodes_while_paused if n.name == "gpu-node-h100-01")
    assert node_01_paused.unschedulable is False
    pod_while_paused = await adapter.get_pod_status_and_events(
        "ml-training", "llama3-70b-trainer-0"
    )
    assert pod_while_paused.phase == "CrashLoopBackOff"
    assert pod_while_paused.node_name == "gpu-node-h100-01"

    # Phase 2: Operator approves -> execute_remediate -> verify_cluster -> END
    final_state = await app.ainvoke(
        create_resume_command(
            HumanApprovalDecision(
                approved=True,
                operator_comment="Verified Xid 79 in DCGM, go ahead.",
            )
        ),
        config,
    )

    assert final_state["remediation_outcome"] == "executed"
    assert len(final_state["mutation_results"]) == 2
    assert all(r.success for r in final_state["mutation_results"])
    verification_summary = final_state.get("verification_summary") or ""
    assert "unschedulable=true" in verification_summary
    assert "node=gpu-node-h100-02" in verification_summary

    # Verify actual cluster mutations applied
    nodes_after = await adapter.list_gpu_nodes()
    node_01_after = next(n for n in nodes_after if n.name == "gpu-node-h100-01")
    assert node_01_after.unschedulable is True
    pod_after = await adapter.get_pod_status_and_events(
        "ml-training", "llama3-70b-trainer-0"
    )
    assert pod_after.phase == "Running"
    assert pod_after.node_name == "gpu-node-h100-02"

    # Verify complete ordered audit trail
    stages = [entry.stage for entry in final_state["audit_log"]]
    assert stages == [
        "triage",
        "policy_check",
        "hitl_preview",
        "hitl_decision",
        "remediation",
        "remediation",
        "verification",
    ]


async def test_xid_79_aborts_with_zero_mutations_when_rejected() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    model = create_chat_model(provider="mock", env={})
    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {"configurable": {"thread_id": "incident-xid-reject"}}

    await app.ainvoke(
        {"messages": [HumanMessage(content=adapter.default_incident_prompt)]},
        config,
    )

    final_state = await app.ainvoke(
        create_resume_command(
            HumanApprovalDecision(
                approved=False,
                operator_comment="Hold off during checkpoint window.",
            )
        ),
        config,
    )

    assert final_state["remediation_outcome"] == "rejected"
    diagnosis = cast(TriageDiagnosis, final_state["diagnosis"])
    assert diagnosis.root_cause_category == "gpu_hardware_xid"
    assert final_state["mutation_results"] == []

    nodes_after = await adapter.list_gpu_nodes()
    node_01_after = next(n for n in nodes_after if n.name == "gpu-node-h100-01")
    assert node_01_after.unschedulable is False
    pod_after = await adapter.get_pod_status_and_events(
        "ml-training", "llama3-70b-trainer-0"
    )
    assert pod_after.phase == "CrashLoopBackOff"
    assert pod_after.node_name == "gpu-node-h100-01"

    decision_entry = next(
        e for e in final_state["audit_log"] if e.stage == "hitl_decision"
    )
    assert decision_entry.status == "rejected"
    assert "zero cluster mutations" in decision_entry.message


async def test_oom_killed_completes_as_advice_only() -> None:
    adapter = MockGpuClusterAdapter("oom-killed")
    model = create_chat_model(provider="mock", env={})
    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {"configurable": {"thread_id": "incident-oom"}}

    final_state = await app.ainvoke(
        {"messages": [HumanMessage(content=adapter.default_incident_prompt)]},
        config,
    )

    snapshot = await app.aget_state(config)
    assert snapshot.next == ()
    assert final_state["remediation_outcome"] == "advice_only"
    diagnosis = cast(TriageDiagnosis, final_state["diagnosis"])
    assert diagnosis.root_cause_category == "workload_oom"
    assert diagnosis.proposed_actions == []
    assert final_state["mutation_results"] == []

    nodes = await adapter.list_gpu_nodes()
    assert all(not n.unschedulable for n in nodes)


async def test_gpu_fragmentation_completes_as_advice_only() -> None:
    adapter = MockGpuClusterAdapter("gpu-fragmentation")
    model = create_chat_model(provider="mock", env={})
    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {"configurable": {"thread_id": "incident-frag"}}

    final_state = await app.ainvoke(
        {"messages": [HumanMessage(content=adapter.default_incident_prompt)]},
        config,
    )

    snapshot = await app.aget_state(config)
    assert snapshot.next == ()
    assert final_state["remediation_outcome"] == "advice_only"
    diagnosis = cast(TriageDiagnosis, final_state["diagnosis"])
    assert diagnosis.root_cause_category == "gpu_fragmentation"
    assert diagnosis.proposed_actions == []
    assert len(diagnosis.recommendations) > 0

    nodes = await adapter.list_gpu_nodes()
    assert all(not n.unschedulable for n in nodes)


async def test_blocks_remediation_when_plan_violates_blast_radius_policy() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    model = ScriptedGpuSreChatModel(
        diagnosis_override=TriageDiagnosis(
            root_cause_category="gpu_hardware_xid",
            severity="critical",
            summary="Over-aggressive plan trying to cordon two nodes at once.",
            affected_resources=["node/gpu-node-h100-01", "node/gpu-node-h100-02"],
            evidence=["Xid 79 on gpu-node-h100-01"],
            recommendations=["Isolate faulty hardware"],
            proposed_actions=[
                CordonNodeAction(
                    node_name="gpu-node-h100-01",
                    reason="Xid 79 fault",
                ),
                CordonNodeAction(
                    node_name="gpu-node-h100-02",
                    reason="Speculative cordon",
                ),
            ],
        )
    )
    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {"configurable": {"thread_id": "incident-blast-radius"}}

    final_state = await app.ainvoke(
        {"messages": [HumanMessage(content=adapter.default_incident_prompt)]},
        config,
    )

    snapshot = await app.aget_state(config)
    assert snapshot.next == ()
    assert final_state["remediation_outcome"] == "policy_blocked"
    evaluation = final_state["policy_evaluation"]
    assert evaluation is not None
    assert evaluation.allowed is False
    assert "Blast-radius policy violation" in evaluation.violations[0]

    nodes = await adapter.list_gpu_nodes()
    assert all(not n.unschedulable for n in nodes)

    policy_audit = next(
        e for e in final_state["audit_log"] if e.stage == "policy_check"
    )
    assert policy_audit.status == "blocked"
    assert "zero cluster mutations" in policy_audit.message
