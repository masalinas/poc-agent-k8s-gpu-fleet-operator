from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from gpu_fleet_sre_agent.cluster.adapter import ReadOnlyClusterAdapter
from gpu_fleet_sre_agent.domain.types import (
    ClusterError,
    CordonNodeAction,
    DryRunActionPreview,
    PolicyEvaluation,
    ProposedAction,
    ReschedulePodAction,
)


class RemediationPolicyConfig(BaseModel):
    max_cordoned_nodes_per_run: int = Field(default=1, ge=0)


DEFAULT_POLICY_CONFIG = RemediationPolicyConfig()


async def evaluate_remediation_policy(
    actions: Sequence[ProposedAction],
    adapter: ReadOnlyClusterAdapter,
    config: RemediationPolicyConfig | None = None,
) -> PolicyEvaluation:
    effective_config = config or DEFAULT_POLICY_CONFIG

    violations: list[str] = []
    previews: list[DryRunActionPreview] = []

    nodes = await adapter.list_gpu_nodes()
    nodes_by_name = {node.name: node for node in nodes}

    cordoned_targets: set[str] = set()
    for action in actions:
        if isinstance(action, CordonNodeAction):
            cordoned_targets.add(action.node_name)

    if len(cordoned_targets) > effective_config.max_cordoned_nodes_per_run:
        targets_list = ", ".join(sorted(cordoned_targets))
        violations.append(
            f"Blast-radius policy violation: proposed plan cordons "
            f"{len(cordoned_targets)} nodes ({targets_list}), exceeding the limit "
            f"of {effective_config.max_cordoned_nodes_per_run} node(s) per incident run."
        )

    for action in actions:
        if isinstance(action, CordonNodeAction):
            target_node = nodes_by_name.get(action.node_name)
            if target_node is None:
                violations.append(
                    f'Unknown resource: target node "{action.node_name}" '
                    f"does not exist in the cluster."
                )
                continue

            previews.append(
                DryRunActionPreview(
                    action=action,
                    expected_impact=(
                        f"Mark node {target_node.name} ({target_node.gpu_total}x "
                        f"{target_node.gpu_model}) unschedulable with NoSchedule taint; "
                        "prevents new GPU workloads from landing on this node."
                    ),
                )
            )
        elif isinstance(action, ReschedulePodAction):
            try:
                pod = await adapter.get_pod_status_and_events(
                    action.namespace,
                    action.pod_name,
                )
                candidate_node = next(
                    (
                        node
                        for node in nodes
                        if node.ready
                        and not node.unschedulable
                        and node.name not in cordoned_targets
                        and node.health == "healthy"
                        and node.name != pod.node_name
                        and (node.gpu_total - node.gpu_allocated) >= pod.requested_gpus
                    ),
                    None,
                )

                if candidate_node is not None:
                    free_gpus = candidate_node.gpu_total - candidate_node.gpu_allocated
                    destination_text = f"healthy node {candidate_node.name} ({free_gpus} free GPUs)"
                else:
                    destination_text = (
                        "an eligible healthy node "
                        "(warning: no node currently has enough free GPUs)"
                    )

                source_node = pod.node_name or "unassigned"
                previews.append(
                    DryRunActionPreview(
                        action=action,
                        expected_impact=(
                            f"Evict and reschedule pod {pod.namespace}/{pod.name} "
                            f"({pod.requested_gpus} GPUs) from {source_node} onto "
                            f"{destination_text}."
                        ),
                    )
                )
            except ClusterError as err:
                if err.code == "NOT_FOUND":
                    violations.append(
                        f'Unknown resource: target pod "{action.namespace}/{action.pod_name}" '
                        "does not exist in the cluster."
                    )
                else:
                    raise

    return PolicyEvaluation(
        allowed=len(violations) == 0,
        violations=violations,
        previews=previews if len(violations) == 0 else [],
    )


def format_dry_run_preview(previews: Sequence[DryRunActionPreview]) -> str:
    blocks: list[str] = []
    for idx, preview in enumerate(previews, start=1):
        action = preview.action
        if isinstance(action, CordonNodeAction):
            target = f"node/{action.node_name}"
        else:
            target = f"pod/{action.namespace}/{action.pod_name}"
        blocks.append(
            "\n".join(
                [
                    f"{idx}. [{action.type}] target={target}",
                    f"   Reason : {action.reason}",
                    f"   Impact : {preview.expected_impact}",
                ]
            )
        )
    return "\n".join(blocks)
