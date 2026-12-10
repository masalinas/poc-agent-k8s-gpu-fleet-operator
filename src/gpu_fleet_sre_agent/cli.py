from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from gpu_fleet_sre_agent.agent.graph import (
    GpuSreAgentState,
    HitlInterruptPayload,
    create_gpu_fleet_sre_agent,
    create_resume_command,
)
from gpu_fleet_sre_agent.cluster.mock_adapter import MockGpuClusterAdapter
from gpu_fleet_sre_agent.domain.types import (
    VALID_SCENARIOS,
    HumanApprovalDecision,
    ScenarioName,
    TriageDiagnosis,
)
from gpu_fleet_sre_agent.llm.model_factory import create_chat_model, resolve_provider


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-fleet-sre-agent",
        description="GPU Fleet SRE Agent (Python + LangChain + LangGraph)",
    )
    parser.add_argument(
        "--scenario",
        default="xid-79",
        help=(
            "Built-in incident preset: xid-79 | oom-killed | gpu-fragmentation "
            "(default: xid-79)"
        ),
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="LLM provider: mock | gemini | openai (default: LLM_PROVIDER env or mock)",
    )
    parser.add_argument(
        "--auto-decision",
        choices=["approve", "reject"],
        default=None,
        help="Non-interactive HITL decision: approve | reject",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional custom incident prompt",
    )
    return parser


def _print_diagnosis(diagnosis: TriageDiagnosis) -> None:
    print("\n=== TRIAGE DIAGNOSIS ===")
    print(f"Category : {diagnosis.root_cause_category}")
    print(f"Severity : {diagnosis.severity.upper()}")
    print(f"Summary  : {diagnosis.summary}")
    if diagnosis.affected_resources:
        print(f"Affected : {', '.join(diagnosis.affected_resources)}")
    print("\nEvidence:")
    for item in diagnosis.evidence:
        print(f"  - {item}")
    if diagnosis.recommendations:
        print("\nRecommendations:")
        for rec in diagnosis.recommendations:
            print(f"  - {rec}")


def _print_final_report(state: GpuSreAgentState) -> None:
    print("\n=== OUTCOME ===")
    print(f"Status: {state.get('remediation_outcome', 'pending')}")

    evaluation = state.get("policy_evaluation")
    if evaluation is not None and not evaluation.allowed:
        print("Policy Violations:")
        for violation in evaluation.violations:
            print(f"  - {violation}")

    mutation_results = state.get("mutation_results", [])
    if mutation_results:
        print("\nMutation Results:")
        for res in mutation_results:
            tag = "OK" if res.success else "FAIL"
            print(f"  - [{tag}] {res.message}")

    verification_summary = state.get("verification_summary")
    if verification_summary:
        print(f"\nCluster Verification:\n  {verification_summary}")

    print("\n=== AUDIT TRAIL ===")
    for entry in state.get("audit_log", []):
        print(f"  [{entry.timestamp}] ({entry.stage}/{entry.status}) {entry.message}")


async def _prompt_for_approval(auto_decision: str | None) -> HumanApprovalDecision:
    if auto_decision == "approve":
        print("\n[auto-decision] Approved by CLI flag.")
        return HumanApprovalDecision(
            approved=True,
            operator_comment="Auto-approved via CLI flag",
        )
    if auto_decision == "reject":
        print("\n[auto-decision] Rejected by CLI flag.")
        return HumanApprovalDecision(
            approved=False,
            operator_comment="Auto-rejected via CLI flag",
        )

    raw_answer = await asyncio.to_thread(
        input, "\nApprove these cluster mutations? [y/N]: "
    )
    answer = raw_answer.strip().lower()
    approved = answer in {"y", "yes"}
    return HumanApprovalDecision(
        approved=approved,
        operator_comment=(
            "Approved interactively by operator"
            if approved
            else "Rejected interactively by operator"
        ),
    )


async def _run_async(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.scenario not in VALID_SCENARIOS:
        valid_str = ", ".join(VALID_SCENARIOS)
        raise ValueError(
            f'Invalid --scenario "{args.scenario}". Expected one of: {valid_str}.'
        )
    scenario = cast(ScenarioName, args.scenario)

    provider = resolve_provider(provider=args.provider)
    model = create_chat_model(provider=provider)
    adapter = MockGpuClusterAdapter(scenario)
    incident_prompt = (args.prompt or "").strip() or adapter.default_incident_prompt

    print("=" * 60)
    print("  GPU Fleet SRE Agent (Python + LangChain + LangGraph)")
    print("=" * 60)
    print(f"Scenario : {scenario}")
    print(f"Provider : {provider}")
    print(f"Incident : {incident_prompt}")

    app = create_gpu_fleet_sre_agent(adapter=adapter, model=model)
    config: RunnableConfig = {
        "configurable": {"thread_id": f"cli-{scenario}-{int(time.time() * 1000)}"}
    }

    state = cast(
        GpuSreAgentState,
        await app.ainvoke(
            {"messages": [HumanMessage(content=incident_prompt)]},
            config,
        ),
    )

    snapshot = await app.aget_state(config)
    pending_interrupt: HitlInterruptPayload | None = None
    if snapshot.tasks and snapshot.tasks[0].interrupts:
        pending_interrupt = HitlInterruptPayload.model_validate(
            snapshot.tasks[0].interrupts[0].value
        )

    if pending_interrupt is not None:
        _print_diagnosis(pending_interrupt.diagnosis)
        print("\n=== HUMAN-IN-THE-LOOP APPROVAL REQUIRED (DRY-RUN PREVIEW) ===")
        print(pending_interrupt.formatted_preview)

        decision = await _prompt_for_approval(args.auto_decision)
        state = cast(
            GpuSreAgentState,
            await app.ainvoke(create_resume_command(decision), config),
        )
    else:
        diagnosis = state.get("diagnosis")
        if diagnosis is not None:
            _print_diagnosis(diagnosis)

    _print_final_report(state)


def main(argv: list[str] | None = None) -> None:
    try:
        asyncio.run(_run_async(argv))
    except Exception as err:
        print(f"\nError: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
