from __future__ import annotations

import pytest

from gpu_fleet_sre_agent.cluster.mock_adapter import MockGpuClusterAdapter
from gpu_fleet_sre_agent.domain.types import ClusterError, GpuNodeFilter


async def test_lists_all_gpu_nodes_and_supports_filters() -> None:
    adapter = MockGpuClusterAdapter("xid-79")

    all_nodes = await adapter.list_gpu_nodes()
    assert len(all_nodes) == 3
    assert [n.name for n in all_nodes] == [
        "gpu-node-h100-01",
        "gpu-node-h100-02",
        "gpu-node-h100-03",
    ]

    degraded = await adapter.list_gpu_nodes(GpuNodeFilter(health="degraded"))
    assert len(degraded) == 1
    assert degraded[0].name == "gpu-node-h100-01"

    cordoned_before = await adapter.list_gpu_nodes(GpuNodeFilter(unschedulable=True))
    assert cordoned_before == []


async def test_retrieves_pod_diagnostics_and_raises_not_found() -> None:
    adapter = MockGpuClusterAdapter("xid-79")

    pod = await adapter.get_pod_status_and_events("ml-training", "llama3-70b-trainer-0")
    assert pod.phase == "CrashLoopBackOff"
    assert pod.node_name == "gpu-node-h100-01"
    assert pod.requested_gpus == 8
    assert len(pod.events) >= 2

    with pytest.raises(ClusterError) as exc_info:
        await adapter.get_pod_status_and_events("ml-training", "nonexistent-pod")
    assert exc_info.value.code == "NOT_FOUND"


async def test_retrieves_gpu_telemetry_with_xid_79_and_raises_not_found() -> None:
    adapter = MockGpuClusterAdapter("xid-79")

    telemetry = await adapter.get_gpu_telemetry("gpu-node-h100-01")
    faulty_gpu = next((gpu for gpu in telemetry.gpus if 79 in gpu.xid_errors), None)
    assert faulty_gpu is not None
    assert faulty_gpu.gpu_index == 3

    with pytest.raises(ClusterError) as exc_info:
        await adapter.get_gpu_telemetry("gpu-node-unknown")
    assert exc_info.value.code == "NOT_FOUND"


async def test_cordons_node_and_reschedules_pod_onto_healthy_node() -> None:
    adapter = MockGpuClusterAdapter("xid-79")

    cordoned = await adapter.cordon_node(
        "gpu-node-h100-01",
        "Xid 79 hardware fault on GPU 3",
    )
    assert cordoned.unschedulable is True
    assert (
        cordoned.annotations["sre-agent.gpu-fleet.io/cordon-reason"]
        == "Xid 79 hardware fault on GPU 3"
    )
    assert any(t.key == "node.kubernetes.io/unschedulable" for t in cordoned.taints)

    rescheduled = await adapter.reschedule_pod(
        "ml-training",
        "llama3-70b-trainer-0",
        "Move off faulty node gpu-node-h100-01",
    )
    assert rescheduled.node_name == "gpu-node-h100-02"
    assert rescheduled.phase == "Running"
    assert rescheduled.termination_reason is None

    nodes_after = await adapter.list_gpu_nodes()
    old_node = next(n for n in nodes_after if n.name == "gpu-node-h100-01")
    new_node = next(n for n in nodes_after if n.name == "gpu-node-h100-02")
    assert old_node.gpu_allocated == 0
    assert new_node.gpu_allocated == 8


async def test_rejects_rescheduling_when_capacity_unavailable() -> None:
    adapter = MockGpuClusterAdapter("gpu-fragmentation")

    with pytest.raises(ClusterError) as exc_info:
        await adapter.reschedule_pod(
            "ml-training",
            "deepseek-pretrain-8gpu",
            "Attempt reschedule under fragmentation",
        )
    assert exc_info.value.code == "CAPACITY_UNAVAILABLE"

    pod_after = await adapter.get_pod_status_and_events(
        "ml-training",
        "deepseek-pretrain-8gpu",
    )
    assert pod_after.phase == "Pending"
    assert pod_after.node_name is None


async def test_loads_oom_killed_scenario_with_healthy_hardware() -> None:
    adapter = MockGpuClusterAdapter("oom-killed")

    pod = await adapter.get_pod_status_and_events("ml-training", "mistral-finetune-0")
    assert pod.termination_reason == "OOMKilled"
    assert pod.node_name == "gpu-node-h100-01"

    telemetry = await adapter.get_gpu_telemetry("gpu-node-h100-01")
    assert all(len(gpu.xid_errors) == 0 for gpu in telemetry.gpus)


async def test_loads_gpu_fragmentation_scenario() -> None:
    adapter = MockGpuClusterAdapter("gpu-fragmentation")

    pod = await adapter.get_pod_status_and_events(
        "ml-training",
        "deepseek-pretrain-8gpu",
    )
    assert pod.phase == "Pending"
    assert pod.requested_gpus == 8
    assert any("Insufficient nvidia.com/gpu" in e.message for e in pod.events)

    nodes = await adapter.list_gpu_nodes()
    total_free = sum(node.gpu_total - node.gpu_allocated for node in nodes)
    assert total_free > pod.requested_gpus
    assert all((node.gpu_total - node.gpu_allocated) < pod.requested_gpus for node in nodes)
