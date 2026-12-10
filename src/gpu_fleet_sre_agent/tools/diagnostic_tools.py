from __future__ import annotations

import json

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from gpu_fleet_sre_agent.cluster.adapter import ReadOnlyClusterAdapter
from gpu_fleet_sre_agent.domain.types import ClusterError, GpuNodeFilter, NodeHealth


class ListGpuNodesInput(BaseModel):
    health: NodeHealth | None = Field(
        default=None,
        description="Optional filter by node health state.",
    )
    unschedulable: bool | None = Field(
        default=None,
        description="Optional filter by cordoned/unschedulable status.",
    )


class GetPodStatusInput(BaseModel):
    namespace: str = Field(
        min_length=1,
        description="Kubernetes namespace containing the pod.",
    )
    pod_name: str = Field(
        min_length=1,
        description="Exact name of the pod to inspect.",
    )


class GetGpuTelemetryInput(BaseModel):
    node_name: str = Field(
        min_length=1,
        description="Name of the GPU node to inspect hardware telemetry for.",
    )


def _format_tool_error(err: Exception) -> str:
    if isinstance(err, ClusterError):
        return json.dumps(
            {
                "error": True,
                "code": err.code,
                "resource": err.resource,
                "message": str(err),
            }
        )
    return json.dumps({"error": True, "code": "INTERNAL_ERROR", "message": str(err)})


def create_diagnostic_tools(
    adapter: ReadOnlyClusterAdapter,
) -> tuple[StructuredTool, StructuredTool, StructuredTool]:
    """Create strictly read-only LangChain diagnostic tools bound to ReadOnlyClusterAdapter."""

    async def _list_gpu_nodes(
        health: NodeHealth | None = None,
        unschedulable: bool | None = None,
    ) -> str:
        try:
            nodes = await adapter.list_gpu_nodes(
                GpuNodeFilter(health=health, unschedulable=unschedulable)
            )
            summary = [
                {
                    **node.model_dump(),
                    "gpu_free": node.gpu_total - node.gpu_allocated,
                }
                for node in nodes
            ]
            return json.dumps({"nodes": summary}, indent=2)
        except Exception as err:
            return _format_tool_error(err)

    async def _get_pod_status(namespace: str, pod_name: str) -> str:
        try:
            pod = await adapter.get_pod_status_and_events(namespace, pod_name)
            return pod.model_dump_json(indent=2)
        except Exception as err:
            return _format_tool_error(err)

    async def _get_gpu_telemetry(node_name: str) -> str:
        try:
            telemetry = await adapter.get_gpu_telemetry(node_name)
            return telemetry.model_dump_json(indent=2)
        except Exception as err:
            return _format_tool_error(err)

    list_gpu_nodes_tool = StructuredTool.from_function(
        coroutine=_list_gpu_nodes,
        name="list_gpu_nodes",
        description=(
            "Read-only: List GPU nodes in the Kubernetes fleet with readiness, "
            "schedulability, total/allocated/free GPUs, health status, and taints."
        ),
        args_schema=ListGpuNodesInput,
    )

    get_pod_status_tool = StructuredTool.from_function(
        coroutine=_get_pod_status,
        name="get_pod_status",
        description=(
            "Read-only: Get status, assigned node, requested GPUs, container "
            "termination reason, and Kubernetes events for a specific pod."
        ),
        args_schema=GetPodStatusInput,
    )

    get_gpu_telemetry_tool = StructuredTool.from_function(
        coroutine=_get_gpu_telemetry,
        name="get_gpu_telemetry",
        description=(
            "Read-only: Retrieve per-GPU hardware telemetry (DCGM metrics: Xid "
            "errors, ECC errors, utilization, memory, temperature) for a GPU node."
        ),
        args_schema=GetGpuTelemetryInput,
    )

    return (list_gpu_nodes_tool, get_pod_status_tool, get_gpu_telemetry_tool)
