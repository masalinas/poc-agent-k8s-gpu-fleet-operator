from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from gpu_fleet_sre_agent.cluster.mock_adapter import MockGpuClusterAdapter
from gpu_fleet_sre_agent.tools.diagnostic_tools import create_diagnostic_tools


def test_exposes_strictly_read_only_diagnostic_tools() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    tools = create_diagnostic_tools(adapter)

    assert [tool.name for tool in tools] == [
        "list_gpu_nodes",
        "get_pod_status",
        "get_gpu_telemetry",
    ]


async def test_lists_gpu_nodes_with_computed_gpu_free_and_filters() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    list_nodes, _, _ = create_diagnostic_tools(adapter)

    raw = await list_nodes.ainvoke({"health": "degraded"})
    parsed = json.loads(str(raw))

    assert len(parsed["nodes"]) == 1
    assert parsed["nodes"][0]["name"] == "gpu-node-h100-01"
    assert parsed["nodes"][0]["gpu_free"] == 0


async def test_returns_pod_diagnostics_and_structured_not_found_error() -> None:
    adapter = MockGpuClusterAdapter("oom-killed")
    _, get_pod_status, _ = create_diagnostic_tools(adapter)

    found_raw = await get_pod_status.ainvoke(
        {"namespace": "ml-training", "pod_name": "mistral-finetune-0"}
    )
    found = json.loads(str(found_raw))
    assert found["termination_reason"] == "OOMKilled"

    missing_raw = await get_pod_status.ainvoke(
        {"namespace": "ml-training", "pod_name": "does-not-exist"}
    )
    missing = json.loads(str(missing_raw))
    assert missing["error"] is True
    assert missing["code"] == "NOT_FOUND"


async def test_rejects_invalid_pydantic_inputs_and_retrieves_telemetry() -> None:
    adapter = MockGpuClusterAdapter("xid-79")
    _, _, get_telemetry = create_diagnostic_tools(adapter)

    with pytest.raises(ValidationError):
        await get_telemetry.ainvoke({"node_name": ""})

    telemetry_raw = await get_telemetry.ainvoke({"node_name": "gpu-node-h100-01"})
    telemetry = json.loads(str(telemetry_raw))
    assert 79 in telemetry["gpus"][3]["xid_errors"]
