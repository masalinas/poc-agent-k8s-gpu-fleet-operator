from __future__ import annotations

from gpu_fleet_sre_agent.cluster.mock_adapter import MockGpuClusterAdapter
from gpu_fleet_sre_agent.domain.types import (
    CordonNodeAction,
    ProposedAction,
    ReschedulePodAction,
)
from gpu_fleet_sre_agent.policy.remediation_policy import (
    evaluate_remediation_policy,
    format_dry_run_preview,
)


async def test_allows_valid_single_node_cordon_and_reschedule_with_previews() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    actions: list[ProposedAction] = [
        CordonNodeAction(
            node_name="gpu-node-h100-01",
            reason="Xid 79 hardware fault on GPU 3",
        ),
        ReschedulePodAction(
            namespace="ml-training",
            pod_name="llama3-70b-trainer-0",
            reason="Move training workload off degraded node",
        ),
    ]

    result = await evaluate_remediation_policy(actions, adapter)
    assert result.allowed is True
    assert result.violations == []
    assert len(result.previews) == 2
    assert "gpu-node-h100-02" in result.previews[1].expected_impact

    rendered = format_dry_run_preview(result.previews)
    assert "cordon_node" in rendered
    assert "reschedule_pod" in rendered


async def test_blocks_plans_exceeding_blast_radius_limit() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    actions: list[ProposedAction] = [
        CordonNodeAction(
            node_name="gpu-node-h100-01",
            reason="Faulty GPU",
        ),
        CordonNodeAction(
            node_name="gpu-node-h100-02",
            reason="Precautionary cordon",
        ),
    ]

    result = await evaluate_remediation_policy(actions, adapter)
    assert result.allowed is False
    assert result.previews == []
    assert "Blast-radius policy violation" in result.violations[0]


async def test_blocks_plans_targeting_unknown_nodes_or_pods() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    actions: list[ProposedAction] = [
        CordonNodeAction(
            node_name="gpu-node-missing-99",
            reason="Invalid target",
        ),
        ReschedulePodAction(
            namespace="ml-training",
            pod_name="ghost-pod",
            reason="Invalid pod",
        ),
    ]

    result = await evaluate_remediation_policy(actions, adapter)
    assert result.allowed is False
    assert len(result.violations) == 2
    joined = "\n".join(result.violations)
    assert "gpu-node-missing-99" in joined
    assert "ml-training/ghost-pod" in joined
