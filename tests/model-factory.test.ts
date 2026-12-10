import { HumanMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";
import {
  createChatModel,
  resolveProvider,
  ScriptedGpuSreChatModel,
} from "../src/llm/model-factory.js";

describe("model-factory", () => {
  it("defaults to deterministic mock mode when no provider or API keys are set", () => {
    expect(resolveProvider({ env: {} })).toBe("mock");

    const model = createChatModel({ env: {} });
    expect(model).toBeInstanceOf(ScriptedGpuSreChatModel);
    expect(model._llmType()).toBe("scripted-gpu-sre-mock");
  });

  it("fails fast with clear error naming GOOGLE_API_KEY when gemini key is missing", () => {
    expect(() =>
      createChatModel({ provider: "gemini", env: {} }),
    ).toThrow(/GOOGLE_API_KEY/);
  });

  it("fails fast with clear error naming OPENAI_API_KEY when openai key is missing", () => {
    expect(() =>
      createChatModel({ provider: "openai", env: {} }),
    ).toThrow(/OPENAI_API_KEY/);
  });

  it("rejects unsupported LLM providers", () => {
    expect(() =>
      createChatModel({ provider: "unknown-llm", env: {} }),
    ).toThrow(/Unsupported LLM_PROVIDER/);
  });

  it("emits tool calls on first turn in ScriptedGpuSreChatModel", async () => {
    const model = new ScriptedGpuSreChatModel();
    const bound = model.bindTools([]);

    const response = await bound.invoke([
      new HumanMessage(
        "Investigate crashing pod ml-training/llama3-70b-trainer-0",
      ),
    ]);

    expect(response.tool_calls).toHaveLength(2);
    expect(response.tool_calls?.map((tc) => tc.name)).toEqual([
      "get_pod_status",
      "list_gpu_nodes",
    ]);
  });
});
