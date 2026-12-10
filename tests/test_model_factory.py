from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from gpu_fleet_sre_agent.llm.model_factory import (
    ScriptedGpuSreChatModel,
    create_chat_model,
    resolve_provider,
)


def test_defaults_to_deterministic_mock_mode_without_credentials() -> None:
    assert resolve_provider(env={}) == "mock"

    model = create_chat_model(env={})
    assert isinstance(model, ScriptedGpuSreChatModel)
    assert model._llm_type == "scripted-gpu-sre-mock"


def test_fails_fast_when_gemini_api_key_is_missing() -> None:
    with pytest.raises(ValueError, match=r"GOOGLE_API_KEY"):
        create_chat_model(provider="gemini", env={})


def test_fails_fast_when_openai_api_key_is_missing() -> None:
    with pytest.raises(ValueError, match=r"OPENAI_API_KEY"):
        create_chat_model(provider="openai", env={})


def test_rejects_unsupported_llm_providers() -> None:
    with pytest.raises(ValueError, match=r"Unsupported LLM_PROVIDER"):
        create_chat_model(provider="unknown-llm", env={})


async def test_emits_tool_calls_on_first_turn_in_scripted_model() -> None:
    model = ScriptedGpuSreChatModel()
    bound = model.bind_tools([])

    response = await bound.ainvoke(
        [HumanMessage(content="Investigate crashing pod ml-training/llama3-70b-trainer-0")]
    )

    assert len(response.tool_calls) == 2
    assert [tc["name"] for tc in response.tool_calls] == [
        "get_pod_status",
        "list_gpu_nodes",
    ]
