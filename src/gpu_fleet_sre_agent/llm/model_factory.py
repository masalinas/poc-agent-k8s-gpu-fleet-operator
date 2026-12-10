from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from gpu_fleet_sre_agent.domain.types import (
    CordonNodeAction,
    ReschedulePodAction,
    TriageDiagnosis,
)

LlmProvider = Literal["mock", "openai", "gemini"]

_POD_REF_RE = re.compile(r"\b([a-z0-9-]+)\/([a-z0-9-]+)\b", re.IGNORECASE)


def _extract_pod_reference(text: str) -> tuple[str, str]:
    match = _POD_REF_RE.search(text)
    if match is not None:
        return match.group(1), match.group(2)
    return "ml-training", "llama3-70b-trainer-0"


def _safe_json_parse(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class ScriptedGpuSreChatModel(BaseChatModel):
    """Deterministic offline chat model implementing LangChain's BaseChatModel.

    Drives real tool calls against ClusterAdapter and synthesizes structured
    TriageDiagnosis responses strictly from tool outputs.
    """

    diagnosis_override: TriageDiagnosis | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted-gpu-sre-mock"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        human_msg = next((m for m in messages if isinstance(m, HumanMessage)), None)
        prompt_text = human_msg.content if human_msg and isinstance(human_msg.content, str) else ""
        namespace, pod_name = _extract_pod_reference(prompt_text)

        tool_results: dict[str, dict[str, Any] | None] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.name:
                tool_results[msg.name] = _safe_json_parse(msg.content)

        if "get_pod_status" not in tool_results or "list_gpu_nodes" not in tool_results:
            call_message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_get_pod_status",
                        "name": "get_pod_status",
                        "args": {"namespace": namespace, "pod_name": pod_name},
                        "type": "tool_call",
                    },
                    {
                        "id": "call_list_gpu_nodes",
                        "name": "list_gpu_nodes",
                        "args": {},
                        "type": "tool_call",
                    },
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=call_message)])

        pod = tool_results.get("get_pod_status")
        nodes_payload = tool_results.get("list_gpu_nodes") or {}
        nodes_raw = nodes_payload.get("nodes")
        nodes: list[dict[str, Any]] = nodes_raw if isinstance(nodes_raw, list) else []

        if (
            pod is not None
            and not pod.get("error")
            and pod.get("node_name")
            and "get_gpu_telemetry" not in tool_results
        ):
            telemetry_call = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_get_gpu_telemetry",
                        "name": "get_gpu_telemetry",
                        "args": {"node_name": pod["node_name"]},
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=telemetry_call)])

        telemetry = tool_results.get("get_gpu_telemetry")
        diagnosis = (
            self.diagnosis_override
            if self.diagnosis_override is not None
            else self._derive_diagnosis(pod, nodes, telemetry)
        )

        validated = TriageDiagnosis.model_validate(diagnosis)
        json_text = validated.model_dump_json(indent=2)
        final_message = AIMessage(content=json_text)
        return ChatResult(generations=[ChatGeneration(message=final_message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)

    def _derive_diagnosis(
        self,
        pod: dict[str, Any] | None,
        nodes: list[dict[str, Any]],
        telemetry: dict[str, Any] | None,
    ) -> TriageDiagnosis:
        if pod is None or pod.get("error"):
            return TriageDiagnosis(
                root_cause_category="unknown",
                severity="medium",
                summary="Unable to locate the reported workload pod in the cluster.",
                affected_resources=[],
                evidence=["get_pod_status returned NOT_FOUND."],
                recommendations=[
                    "Verify the namespace and pod name before re-running triage."
                ],
                proposed_actions=[],
            )

        pod_namespace = str(pod["namespace"])
        pod_name = str(pod["name"])
        pod_phase = str(pod["phase"])
        pod_node: str | None = pod.get("node_name")
        requested_gpus = int(pod.get("requested_gpus", 0))
        restart_count = int(pod.get("restart_count", 0))
        termination_reason: str | None = pod.get("termination_reason")
        events: list[dict[str, Any]] = pod.get("events", [])
        events_summary = " | ".join(
            f"{e.get('reason')}: {e.get('message')}" for e in events
        )
        pod_ref = f"pod/{pod_namespace}/{pod_name}"

        # 1. Check for GPU hardware Xid fault on assigned node
        gpus: list[dict[str, Any]] = (
            telemetry.get("gpus", []) if isinstance(telemetry, dict) else []
        )
        faulty_gpu = next(
            (gpu for gpu in gpus if len(gpu.get("xid_errors", [])) > 0),
            None,
        )
        if faulty_gpu is not None and pod_node is not None:
            xid_list = ", ".join(str(x) for x in faulty_gpu["xid_errors"])
            healthy_backup = next(
                (
                    n
                    for n in nodes
                    if n.get("ready")
                    and not n.get("unschedulable")
                    and n.get("health") == "healthy"
                    and n.get("name") != pod_node
                    and (int(n["gpu_total"]) - int(n["gpu_allocated"])) >= requested_gpus
                ),
                None,
            )

            backup_evidence = (
                f"Fleet inventory shows healthy capacity available on {healthy_backup['name']} "
                f"({int(healthy_backup['gpu_total']) - int(healthy_backup['gpu_allocated'])} "
                "free GPUs)."
                if healthy_backup is not None
                else "Fleet inventory checked for healthy fallback capacity."
            )

            return TriageDiagnosis(
                root_cause_category="gpu_hardware_xid",
                severity="critical",
                summary=(
                    f"Pod {pod_namespace}/{pod_name} is crashing due to NVIDIA Xid {xid_list} "
                    f"hardware fault on {pod_node} (GPU {faulty_gpu['gpu_index']}, "
                    f"{faulty_gpu['ecc_double_bit_errors']} double-bit ECC errors)."
                ),
                affected_resources=[pod_ref, f"node/{pod_node}"],
                evidence=[
                    f"K8s pod phase={pod_phase}, restarts={restart_count}, "
                    f"events: {events_summary}",
                    f"DCGM telemetry on {pod_node}: GPU {faulty_gpu['gpu_index']} "
                    f"({faulty_gpu['uuid']}) reports Xid=[{xid_list}], "
                    f"ECC double-bit errors={faulty_gpu['ecc_double_bit_errors']}, "
                    f"temp={faulty_gpu['temperature_c']}C.",
                    backup_evidence,
                ],
                recommendations=[
                    f"Cordon {pod_node} to prevent new GPU jobs from scheduling onto "
                    "faulty hardware.",
                    f"Reschedule {pod_namespace}/{pod_name} onto a healthy H100 node and "
                    f"open a hardware RMA/DCGM diagnostic ticket for {pod_node}.",
                ],
                proposed_actions=[
                    CordonNodeAction(
                        node_name=pod_node,
                        reason=(
                            f"Isolate node with active Xid {xid_list} fault "
                            f"on GPU {faulty_gpu['gpu_index']}"
                        ),
                    ),
                    ReschedulePodAction(
                        namespace=pod_namespace,
                        pod_name=pod_name,
                        reason=f"Recover training job off degraded node {pod_node}",
                    ),
                ],
            )

        # 2. Check for workload OOM on healthy GPU hardware
        if termination_reason == "OOMKilled":
            return TriageDiagnosis(
                root_cause_category="workload_oom",
                severity="high",
                summary=(
                    f"Pod {pod_namespace}/{pod_name} was terminated with OOMKilled on "
                    f"healthy GPU node {pod_node or 'unknown'}; no GPU hardware faults "
                    "were detected."
                ),
                affected_resources=[pod_ref, f"node/{pod_node}"] if pod_node else [pod_ref],
                evidence=[
                    f"K8s pod termination_reason=OOMKilled, restarts={restart_count}, "
                    f"events: {events_summary}",
                    f"DCGM telemetry on {pod_node or 'node'}: 0 Xid errors and 0 "
                    f"double-bit ECC errors across all {len(gpus)} GPUs.",
                ],
                recommendations=[
                    "Do NOT cordon the node—GPU hardware is healthy.",
                    "Increase the pod container host memory limit or optimize checkpoint "
                    "loading / micro-batch size.",
                    "Inspect dataloader worker memory footprint before restarting the "
                    "training job.",
                ],
                proposed_actions=[],
            )

        # 3. Check for Pending multi-GPU pod blocked by GPU fragmentation
        if pod_phase == "Pending":
            total_free_gpus = sum(
                int(n["gpu_total"]) - int(n["gpu_allocated"]) for n in nodes
            )
            max_single_node_free = max(
                (int(n["gpu_total"]) - int(n["gpu_allocated"]) for n in nodes),
                default=0,
            )
            has_insufficient_gpu_event = any(
                "Insufficient nvidia.com/gpu" in str(e.get("message", ""))
                for e in events
            )

            if (
                has_insufficient_gpu_event
                and total_free_gpus >= requested_gpus
                and max_single_node_free < requested_gpus
            ):
                distribution = ", ".join(
                    f"{n['name']}={int(n['gpu_total']) - int(n['gpu_allocated'])}"
                    f"/{n['gpu_total']} free"
                    for n in nodes
                )
                return TriageDiagnosis(
                    root_cause_category="gpu_fragmentation",
                    severity="high",
                    summary=(
                        f"Pod {pod_namespace}/{pod_name} is Pending due to GPU fragmentation: "
                        f"it requests {requested_gpus} contiguous GPUs, and while "
                        f"{total_free_gpus} GPUs are free fleet-wide, the largest contiguous "
                        f"free block on any single node is {max_single_node_free} GPUs."
                    ),
                    affected_resources=[pod_ref, *(f"node/{n['name']}" for n in nodes)],
                    evidence=[
                        f"K8s scheduler event: {events_summary}",
                        f"Fleet GPU distribution: {distribution} "
                        f"(total free={total_free_gpus}, max per node={max_single_node_free}).",
                    ],
                    recommendations=[
                        "Do NOT cordon any nodes—all GPU nodes are healthy.",
                        "Consolidate partial (4-GPU) workloads onto fewer nodes using "
                        "bin-packing scheduling or Kueue/Volcano preemption.",
                        "Enable topology-aware gang scheduling and dedicated node pools for "
                        "8-GPU full-node training jobs.",
                    ],
                    proposed_actions=[],
                )

        return TriageDiagnosis(
            root_cause_category="unknown",
            severity="medium",
            summary=(
                f"Collected diagnostics for {pod_namespace}/{pod_name} "
                f"(phase={pod_phase}), but no known remediation rule matched."
            ),
            affected_resources=[pod_ref],
            evidence=[
                f"Pod phase={pod_phase}, node={pod_node or 'unassigned'}, "
                f"events={len(events)}."
            ],
            recommendations=[
                "Escalate to an on-call GPU platform engineer for manual investigation."
            ],
            proposed_actions=[],
        )


def resolve_provider(
    provider: str | None = None,
    env: Mapping[str, str] | None = None,
) -> LlmProvider:
    effective_env = env if env is not None else os.environ
    raw = (provider or effective_env.get("LLM_PROVIDER") or "mock").strip().lower()

    if raw == "mock":
        return "mock"
    if raw == "openai":
        return "openai"
    if raw == "gemini":
        return "gemini"

    raise ValueError(
        f'Unsupported LLM_PROVIDER "{raw}". Supported providers: mock, gemini, openai.'
    )


def create_chat_model(
    provider: str | None = None,
    env: Mapping[str, str] | None = None,
) -> BaseChatModel:
    effective_env = env if env is not None else os.environ
    resolved = resolve_provider(provider=provider, env=effective_env)

    if resolved == "mock":
        return ScriptedGpuSreChatModel()

    if resolved == "gemini":
        api_key = effective_env.get("GOOGLE_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "Missing required environment variable GOOGLE_API_KEY for LLM_PROVIDER=gemini."
            )
        model_name = effective_env.get("GEMINI_MODEL", "").strip() or "gemini-2.5-flash"
        return ChatGoogleGenerativeAI(
            google_api_key=SecretStr(api_key),
            model=model_name,
            temperature=0,
        )

    api_key = effective_env.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "Missing required environment variable OPENAI_API_KEY for LLM_PROVIDER=openai."
        )
    model_name = effective_env.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
    return ChatOpenAI(
        api_key=SecretStr(api_key),
        model=model_name,
        temperature=0,
    )
