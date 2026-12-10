from __future__ import annotations

from typing import Protocol

from gpu_fleet_sre_agent.domain.types import (
    GpuNode,
    GpuNodeFilter,
    GpuPod,
    NodeGpuTelemetry,
)


class ReadOnlyClusterAdapter(Protocol):
    """Static guarantee that diagnostic tools and policy checks can only read cluster state."""

    async def list_gpu_nodes(
        self,
        filter_spec: GpuNodeFilter | None = None,
    ) -> list[GpuNode]: ...

    async def get_pod_status_and_events(
        self,
        namespace: str,
        pod_name: str,
    ) -> GpuPod: ...

    async def get_gpu_telemetry(self, node_name: str) -> NodeGpuTelemetry: ...


class ClusterAdapter(ReadOnlyClusterAdapter, Protocol):
    """Abstraction over Kubernetes + NVIDIA DCGM telemetry backends.

    Production deployments can implement this protocol using `kubernetes_asyncio`
    and a DCGM Prometheus/Exporter client (`httpx`) without changing any agent,
    tool, or policy code.
    """

    async def cordon_node(self, node_name: str, reason: str) -> GpuNode: ...

    async def reschedule_pod(
        self,
        namespace: str,
        pod_name: str,
        reason: str,
    ) -> GpuPod: ...
