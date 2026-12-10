from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from gpu_fleet_sre_agent.domain.types import (
    ClusterError,
    GpuDeviceTelemetry,
    GpuNode,
    GpuNodeFilter,
    GpuPod,
    K8sEvent,
    NodeGpuTelemetry,
    NodeTaint,
    ScenarioName,
)


@dataclass(frozen=True)
class _ScenarioPreset:
    nodes: list[GpuNode]
    pods: list[GpuPod]
    telemetry: dict[str, NodeGpuTelemetry]
    incident_prompt: str
    namespace: str
    pod_name: str


def _make_healthy_h100_telemetry(
    node_name: str,
    gpu_count: int,
    active_count: int,
) -> NodeGpuTelemetry:
    gpus = [
        GpuDeviceTelemetry(
            gpu_index=i,
            uuid=f"GPU-{node_name}-{i}",
            gpu_util_pct=82 if i < active_count else 0,
            mem_used_mib=58_400 if i < active_count else 512,
            mem_total_mib=81_920,
            temperature_c=64 if i < active_count else 36,
            xid_errors=[],
            ecc_double_bit_errors=0,
        )
        for i in range(gpu_count)
    ]
    return NodeGpuTelemetry(
        node_name=node_name,
        collected_at="2026-12-10T18:00:00Z",
        gpus=gpus,
    )


def _h100_labels() -> dict[str, str]:
    return {
        "node-pool": "h100-training",
        "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
    }


def _build_scenario_preset(scenario: ScenarioName) -> _ScenarioPreset:
    if scenario == "xid-79":
        degraded_telemetry = _make_healthy_h100_telemetry("gpu-node-h100-01", 8, 8)
        faulty_gpu = degraded_telemetry.gpus[3]
        faulty_gpu.gpu_util_pct = 0
        faulty_gpu.mem_used_mib = 0
        faulty_gpu.temperature_c = 86
        faulty_gpu.xid_errors = [79]
        faulty_gpu.ecc_double_bit_errors = 4

        return _ScenarioPreset(
            namespace="ml-training",
            pod_name="llama3-70b-trainer-0",
            incident_prompt=(
                "Training pod ml-training/llama3-70b-trainer-0 is in CrashLoopBackOff "
                "on our H100 fleet. Investigate the root cause and propose safe "
                "remediation if appropriate."
            ),
            nodes=[
                GpuNode(
                    name="gpu-node-h100-01",
                    ready=True,
                    unschedulable=False,
                    health="degraded",
                    gpu_model="NVIDIA-H100-80GB-HBM3",
                    gpu_total=8,
                    gpu_allocated=8,
                    labels=_h100_labels(),
                ),
                GpuNode(
                    name="gpu-node-h100-02",
                    ready=True,
                    unschedulable=False,
                    health="healthy",
                    gpu_model="NVIDIA-H100-80GB-HBM3",
                    gpu_total=8,
                    gpu_allocated=0,
                    labels=_h100_labels(),
                ),
                GpuNode(
                    name="gpu-node-h100-03",
                    ready=True,
                    unschedulable=False,
                    health="healthy",
                    gpu_model="NVIDIA-H100-80GB-HBM3",
                    gpu_total=8,
                    gpu_allocated=8,
                    labels=_h100_labels(),
                ),
            ],
            pods=[
                GpuPod(
                    name="llama3-70b-trainer-0",
                    namespace="ml-training",
                    phase="CrashLoopBackOff",
                    node_name="gpu-node-h100-01",
                    requested_gpus=8,
                    restart_count=6,
                    termination_reason="Error",
                    events=[
                        K8sEvent(
                            timestamp="2026-12-10T17:52:10Z",
                            type="Warning",
                            reason="Unhealthy",
                            message=(
                                "NCCL error on rank 3: unhandled cuda error "
                                "(GPU has fallen off the bus)"
                            ),
                        ),
                        K8sEvent(
                            timestamp="2026-12-10T17:55:44Z",
                            type="Warning",
                            reason="BackOff",
                            message=(
                                "Back-off restarting failed container trainer "
                                "in pod llama3-70b-trainer-0"
                            ),
                        ),
                    ],
                )
            ],
            telemetry={
                "gpu-node-h100-01": degraded_telemetry,
                "gpu-node-h100-02": _make_healthy_h100_telemetry("gpu-node-h100-02", 8, 0),
                "gpu-node-h100-03": _make_healthy_h100_telemetry("gpu-node-h100-03", 8, 8),
            },
        )

    if scenario == "oom-killed":
        return _ScenarioPreset(
            namespace="ml-training",
            pod_name="mistral-finetune-0",
            incident_prompt=(
                "Fine-tuning pod ml-training/mistral-finetune-0 keeps crashing. "
                "Check whether a GPU node is faulty or if this is a workload issue."
            ),
            nodes=[
                GpuNode(
                    name="gpu-node-h100-01",
                    ready=True,
                    unschedulable=False,
                    health="healthy",
                    gpu_model="NVIDIA-H100-80GB-HBM3",
                    gpu_total=8,
                    gpu_allocated=4,
                    labels=_h100_labels(),
                ),
                GpuNode(
                    name="gpu-node-h100-02",
                    ready=True,
                    unschedulable=False,
                    health="healthy",
                    gpu_model="NVIDIA-H100-80GB-HBM3",
                    gpu_total=8,
                    gpu_allocated=4,
                    labels=_h100_labels(),
                ),
            ],
            pods=[
                GpuPod(
                    name="mistral-finetune-0",
                    namespace="ml-training",
                    phase="CrashLoopBackOff",
                    node_name="gpu-node-h100-01",
                    requested_gpus=4,
                    restart_count=4,
                    termination_reason="OOMKilled",
                    events=[
                        K8sEvent(
                            timestamp="2026-12-10T17:48:00Z",
                            type="Warning",
                            reason="OOMKilling",
                            message=(
                                "Container trainer terminated with exit code 137 "
                                "(OOMKilled: exceeded 256Gi host memory limit during "
                                "checkpoint load)"
                            ),
                        ),
                        K8sEvent(
                            timestamp="2026-12-10T17:51:15Z",
                            type="Warning",
                            reason="BackOff",
                            message=(
                                "Back-off restarting failed container trainer "
                                "in pod mistral-finetune-0"
                            ),
                        ),
                    ],
                )
            ],
            telemetry={
                "gpu-node-h100-01": _make_healthy_h100_telemetry("gpu-node-h100-01", 8, 4),
                "gpu-node-h100-02": _make_healthy_h100_telemetry("gpu-node-h100-02", 8, 4),
            },
        )

    return _ScenarioPreset(
        namespace="ml-training",
        pod_name="deepseek-pretrain-8gpu",
        incident_prompt=(
            "Multi-GPU job ml-training/deepseek-pretrain-8gpu has been stuck in Pending "
            "for 20 minutes even though our dashboard shows 12 free GPUs. "
            "Diagnose why and recommend a fix."
        ),
        nodes=[
            GpuNode(
                name="gpu-node-h100-01",
                ready=True,
                unschedulable=False,
                health="healthy",
                gpu_model="NVIDIA-H100-80GB-HBM3",
                gpu_total=8,
                gpu_allocated=4,
                labels=_h100_labels(),
            ),
            GpuNode(
                name="gpu-node-h100-02",
                ready=True,
                unschedulable=False,
                health="healthy",
                gpu_model="NVIDIA-H100-80GB-HBM3",
                gpu_total=8,
                gpu_allocated=4,
                labels=_h100_labels(),
            ),
            GpuNode(
                name="gpu-node-h100-03",
                ready=True,
                unschedulable=False,
                health="healthy",
                gpu_model="NVIDIA-H100-80GB-HBM3",
                gpu_total=8,
                gpu_allocated=4,
                labels=_h100_labels(),
            ),
        ],
        pods=[
            GpuPod(
                name="deepseek-pretrain-8gpu",
                namespace="ml-training",
                phase="Pending",
                node_name=None,
                requested_gpus=8,
                restart_count=0,
                termination_reason=None,
                events=[
                    K8sEvent(
                        timestamp="2026-12-10T17:40:00Z",
                        type="Warning",
                        reason="FailedScheduling",
                        message="0/3 nodes are available: 3 Insufficient nvidia.com/gpu.",
                    )
                ],
            )
        ],
        telemetry={
            "gpu-node-h100-01": _make_healthy_h100_telemetry("gpu-node-h100-01", 8, 4),
            "gpu-node-h100-02": _make_healthy_h100_telemetry("gpu-node-h100-02", 8, 4),
            "gpu-node-h100-03": _make_healthy_h100_telemetry("gpu-node-h100-03", 8, 4),
        },
    )


class MockGpuClusterAdapter:
    """Deterministic stateful in-memory GPU cluster simulator implementing ClusterAdapter."""

    def __init__(self, scenario: ScenarioName = "xid-79") -> None:
        preset = _build_scenario_preset(scenario)
        self.scenario: ScenarioName = scenario
        self.default_incident_prompt: str = preset.incident_prompt
        self.default_namespace: str = preset.namespace
        self.default_pod_name: str = preset.pod_name

        self._nodes: dict[str, GpuNode] = {
            node.name: node.model_copy(deep=True) for node in preset.nodes
        }
        self._pods: dict[str, GpuPod] = {
            self._pod_key(pod.namespace, pod.name): pod.model_copy(deep=True)
            for pod in preset.pods
        }
        self._telemetry: dict[str, NodeGpuTelemetry] = {
            node_name: data.model_copy(deep=True)
            for node_name, data in preset.telemetry.items()
        }

    @staticmethod
    def _pod_key(namespace: str, pod_name: str) -> str:
        return f"{namespace}/{pod_name}"

    async def list_gpu_nodes(
        self,
        filter_spec: GpuNodeFilter | None = None,
    ) -> list[GpuNode]:
        results: list[GpuNode] = []
        for node in self._nodes.values():
            if (
                filter_spec is not None
                and filter_spec.health is not None
                and node.health != filter_spec.health
            ):
                continue
            if (
                filter_spec is not None
                and filter_spec.unschedulable is not None
                and node.unschedulable != filter_spec.unschedulable
            ):
                continue
            results.append(node.model_copy(deep=True))
        return results

    async def get_pod_status_and_events(
        self,
        namespace: str,
        pod_name: str,
    ) -> GpuPod:
        key = self._pod_key(namespace, pod_name)
        pod = self._pods.get(key)
        if pod is None:
            raise ClusterError(
                "NOT_FOUND",
                f'Pod "{key}" was not found in the cluster.',
                key,
            )
        return pod.model_copy(deep=True)

    async def get_gpu_telemetry(self, node_name: str) -> NodeGpuTelemetry:
        data = self._telemetry.get(node_name)
        if data is None:
            raise ClusterError(
                "NOT_FOUND",
                f'GPU telemetry for node "{node_name}" was not found.',
                node_name,
            )
        return data.model_copy(deep=True)

    async def cordon_node(self, node_name: str, reason: str) -> GpuNode:
        node = self._nodes.get(node_name)
        if node is None:
            raise ClusterError(
                "NOT_FOUND",
                f'Node "{node_name}" was not found in the cluster.',
                node_name,
            )

        node.unschedulable = True
        node.annotations["sre-agent.gpu-fleet.io/cordon-reason"] = reason

        already_tainted = any(
            taint.key == "node.kubernetes.io/unschedulable" for taint in node.taints
        )
        if not already_tainted:
            node.taints.append(
                NodeTaint(
                    key="node.kubernetes.io/unschedulable",
                    effect="NoSchedule",
                )
            )

        return node.model_copy(deep=True)

    async def reschedule_pod(
        self,
        namespace: str,
        pod_name: str,
        reason: str,
    ) -> GpuPod:
        key = self._pod_key(namespace, pod_name)
        pod = self._pods.get(key)
        if pod is None:
            raise ClusterError(
                "NOT_FOUND",
                f'Pod "{key}" was not found in the cluster.',
                key,
            )

        eligible_node = next(
            (
                node
                for node in self._nodes.values()
                if node.ready
                and not node.unschedulable
                and node.health == "healthy"
                and node.name != pod.node_name
                and (node.gpu_total - node.gpu_allocated) >= pod.requested_gpus
            ),
            None,
        )

        if eligible_node is None:
            raise ClusterError(
                "CAPACITY_UNAVAILABLE",
                f'No healthy schedulable node has {pod.requested_gpus} free GPUs '
                f'to reschedule "{key}".',
                key,
            )

        if pod.node_name is not None:
            previous_node = self._nodes.get(pod.node_name)
            if previous_node is not None:
                previous_node.gpu_allocated = max(
                    0, previous_node.gpu_allocated - pod.requested_gpus
                )

        eligible_node.gpu_allocated += pod.requested_gpus
        old_node = pod.node_name or "unassigned"
        pod.node_name = eligible_node.name
        pod.phase = "Running"
        pod.termination_reason = None
        pod.events.append(
            K8sEvent(
                timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                type="Normal",
                reason="Rescheduled",
                message=f"Rescheduled from {old_node} to {eligible_node.name}: {reason}",
            )
        )

        return pod.model_copy(deep=True)
