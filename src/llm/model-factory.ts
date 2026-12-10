import {
  BaseChatModel,
  type BaseChatModelCallOptions,
  type BindToolsInput,
} from "@langchain/core/language_models/chat_models";
import type { BaseLanguageModelInput } from "@langchain/core/language_models/base";
import {
  AIMessageChunk,
  type BaseMessage,
  isHumanMessage,
  isToolMessage,
} from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";
import type { Runnable } from "@langchain/core/runnables";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { ChatOpenAI } from "@langchain/openai";
import {
  type GpuNode,
  type GpuPod,
  type NodeGpuTelemetry,
  type TriageDiagnosis,
  TriageDiagnosisSchema,
} from "../domain/types.js";

export type LlmProvider = "mock" | "openai" | "gemini";

export interface ModelFactoryOptions {
  provider?: string;
  env?: Record<string, string | undefined>;
}

export interface ScriptedModelOptions {
  diagnosisOverride?: TriageDiagnosis;
}

function extractPodReference(text: string): {
  namespace: string;
  podName: string;
} {
  const match = text.match(/\b([a-z0-9-]+)\/([a-z0-9-]+)\b/i);
  if (match?.[1] && match[2]) {
    return { namespace: match[1], podName: match[2] };
  }
  return { namespace: "ml-training", podName: "llama3-70b-trainer-0" };
}

function safeJsonParse<T>(raw: unknown): T | null {
  if (typeof raw !== "string") return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

/**
 * Deterministic offline chat model implementing LangChain's `BaseChatModel`
 * and `bindTools()`. It drives real tool calls against `ClusterAdapter` and
 * synthesizes structured `TriageDiagnosis` responses strictly from tool outputs.
 */
export class ScriptedGpuSreChatModel extends BaseChatModel {
  private readonly diagnosisOverride?: TriageDiagnosis;

  constructor(options: ScriptedModelOptions = {}) {
    super({});
    this.diagnosisOverride = options.diagnosisOverride;
  }

  _llmType(): string {
    return "scripted-gpu-sre-mock";
  }

  override bindTools(
    _tools: BindToolsInput[],
    _kwargs?: Partial<BaseChatModelCallOptions>,
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, BaseChatModelCallOptions> {
    return this;
  }

  async _generate(messages: BaseMessage[]): Promise<ChatResult> {
    const humanMsg = messages.find((msg) => isHumanMessage(msg));
    const promptText =
      typeof humanMsg?.content === "string" ? humanMsg.content : "";
    const { namespace, podName } = extractPodReference(promptText);

    const toolResults = new Map<string, unknown>();
    for (const msg of messages) {
      if (isToolMessage(msg) && msg.name) {
        toolResults.set(msg.name, safeJsonParse(msg.content));
      }
    }

    if (!toolResults.has("get_pod_status") || !toolResults.has("list_gpu_nodes")) {
      const callMessage = new AIMessageChunk({
        content: "",
        tool_calls: [
          {
            id: "call_get_pod_status",
            name: "get_pod_status",
            args: { namespace, podName },
            type: "tool_call",
          },
          {
            id: "call_list_gpu_nodes",
            name: "list_gpu_nodes",
            args: {},
            type: "tool_call",
          },
        ],
      });

      return {
        generations: [{ text: "", message: callMessage }],
      };
    }

    const pod = toolResults.get("get_pod_status") as
      | (GpuPod & { error?: boolean })
      | null;
    const nodesPayload = toolResults.get("list_gpu_nodes") as {
      nodes?: Array<GpuNode & { gpuFree?: number }>;
    } | null;

    if (
      pod &&
      !pod.error &&
      pod.nodeName &&
      !toolResults.has("get_gpu_telemetry")
    ) {
      const telemetryCall = new AIMessageChunk({
        content: "",
        tool_calls: [
          {
            id: "call_get_gpu_telemetry",
            name: "get_gpu_telemetry",
            args: { nodeName: pod.nodeName },
            type: "tool_call",
          },
        ],
      });
      return {
        generations: [{ text: "", message: telemetryCall }],
      };
    }

    const telemetry = toolResults.get("get_gpu_telemetry") as
      | (NodeGpuTelemetry & { error?: boolean })
      | null;

    const diagnosis =
      this.diagnosisOverride ??
      this.deriveDiagnosis(pod, nodesPayload?.nodes ?? [], telemetry);

    const validated = TriageDiagnosisSchema.parse(diagnosis);
    const jsonText = JSON.stringify(validated, null, 2);
    const finalMessage = new AIMessageChunk({ content: jsonText });

    return {
      generations: [{ text: jsonText, message: finalMessage }],
    };
  }

  private deriveDiagnosis(
    pod: (GpuPod & { error?: boolean }) | null,
    nodes: Array<GpuNode & { gpuFree?: number }>,
    telemetry: (NodeGpuTelemetry & { error?: boolean }) | null,
  ): TriageDiagnosis {
    if (!pod || pod.error) {
      return {
        rootCauseCategory: "unknown",
        severity: "medium",
        summary: "Unable to locate the reported workload pod in the cluster.",
        affectedResources: [],
        evidence: ["get_pod_status returned NOT_FOUND."],
        recommendations: [
          "Verify the namespace and pod name before re-running triage.",
        ],
        proposedActions: [],
      };
    }

    const podRef = `pod/${pod.namespace}/${pod.name}`;

    // 1. Check for GPU hardware Xid fault on assigned node
    const faultyGpu = telemetry?.gpus?.find((gpu) => gpu.xidErrors.length > 0);
    if (faultyGpu && pod.nodeName) {
      const xidList = faultyGpu.xidErrors.join(", ");
      const healthyBackup = nodes.find(
        (n) =>
          n.ready &&
          !n.unschedulable &&
          n.health === "healthy" &&
          n.name !== pod.nodeName &&
          n.gpuTotal - n.gpuAllocated >= pod.requestedGpus,
      );

      return {
        rootCauseCategory: "gpu_hardware_xid",
        severity: "critical",
        summary: `Pod ${pod.namespace}/${pod.name} is crashing due to NVIDIA Xid ${xidList} hardware fault on ${pod.nodeName} (GPU ${faultyGpu.gpuIndex}, ${faultyGpu.eccDoubleBitErrors} double-bit ECC errors).`,
        affectedResources: [podRef, `node/${pod.nodeName}`],
        evidence: [
          `K8s pod phase=${pod.phase}, restarts=${pod.restartCount}, events: ${pod.events.map((e) => `${e.reason}: ${e.message}`).join(" | ")}`,
          `DCGM telemetry on ${pod.nodeName}: GPU ${faultyGpu.gpuIndex} (${faultyGpu.uuid}) reports Xid=[${xidList}], ECC double-bit errors=${faultyGpu.eccDoubleBitErrors}, temp=${faultyGpu.temperatureC}C.`,
          healthyBackup
            ? `Fleet inventory shows healthy capacity available on ${healthyBackup.name} (${healthyBackup.gpuTotal - healthyBackup.gpuAllocated} free GPUs).`
            : "Fleet inventory checked for healthy fallback capacity.",
        ],
        recommendations: [
          `Cordon ${pod.nodeName} to prevent new GPU jobs from scheduling onto faulty hardware.`,
          `Reschedule ${pod.namespace}/${pod.name} onto a healthy H100 node and open a hardware RMA/DCGM diagnostic ticket for ${pod.nodeName}.`,
        ],
        proposedActions: [
          {
            type: "cordon_node",
            nodeName: pod.nodeName,
            reason: `Isolate node with active Xid ${xidList} fault on GPU ${faultyGpu.gpuIndex}`,
          },
          {
            type: "reschedule_pod",
            namespace: pod.namespace,
            podName: pod.name,
            reason: `Recover training job off degraded node ${pod.nodeName}`,
          },
        ],
      };
    }

    // 2. Check for workload OOM on healthy GPU hardware
    if (pod.terminationReason === "OOMKilled") {
      return {
        rootCauseCategory: "workload_oom",
        severity: "high",
        summary: `Pod ${pod.namespace}/${pod.name} was terminated with OOMKilled on healthy GPU node ${pod.nodeName ?? "unknown"}; no GPU hardware faults were detected.`,
        affectedResources: pod.nodeName
          ? [podRef, `node/${pod.nodeName}`]
          : [podRef],
        evidence: [
          `K8s pod terminationReason=OOMKilled, restarts=${pod.restartCount}, events: ${pod.events.map((e) => `${e.reason}: ${e.message}`).join(" | ")}`,
          `DCGM telemetry on ${pod.nodeName ?? "node"}: 0 Xid errors and 0 double-bit ECC errors across all ${telemetry?.gpus?.length ?? 0} GPUs.`,
        ],
        recommendations: [
          "Do NOT cordon the node—GPU hardware is healthy.",
          "Increase the pod container host memory limit or optimize checkpoint loading / micro-batch size.",
          "Inspect dataloader worker memory footprint before restarting the training job.",
        ],
        proposedActions: [],
      };
    }

    // 3. Check for Pending multi-GPU pod blocked by GPU fragmentation
    if (pod.phase === "Pending") {
      const totalFreeGpus = nodes.reduce(
        (sum, node) => sum + (node.gpuTotal - node.gpuAllocated),
        0,
      );
      const maxSingleNodeFree = nodes.reduce(
        (max, node) => Math.max(max, node.gpuTotal - node.gpuAllocated),
        0,
      );
      const hasInsufficientGpuEvent = pod.events.some((e) =>
        e.message.includes("Insufficient nvidia.com/gpu"),
      );

      if (
        hasInsufficientGpuEvent &&
        totalFreeGpus >= pod.requestedGpus &&
        maxSingleNodeFree < pod.requestedGpus
      ) {
        return {
          rootCauseCategory: "gpu_fragmentation",
          severity: "high",
          summary: `Pod ${pod.namespace}/${pod.name} is Pending due to GPU fragmentation: it requests ${pod.requestedGpus} contiguous GPUs, and while ${totalFreeGpus} GPUs are free fleet-wide, the largest contiguous free block on any single node is ${maxSingleNodeFree} GPUs.`,
          affectedResources: [podRef, ...nodes.map((n) => `node/${n.name}`)],
          evidence: [
            `K8s scheduler event: ${pod.events.map((e) => `${e.reason}: ${e.message}`).join(" | ")}`,
            `Fleet GPU distribution: ${nodes.map((n) => `${n.name}=${n.gpuTotal - n.gpuAllocated}/${n.gpuTotal} free`).join(", ")} (total free=${totalFreeGpus}, max per node=${maxSingleNodeFree}).`,
          ],
          recommendations: [
            "Do NOT cordon any nodes—all GPU nodes are healthy.",
            "Consolidate partial (4-GPU) workloads onto fewer nodes using bin-packing scheduling or Kueue/Volcano preemption.",
            "Enable topology-aware gang scheduling and dedicated node pools for 8-GPU full-node training jobs.",
          ],
          proposedActions: [],
        };
      }
    }

    return {
      rootCauseCategory: "unknown",
      severity: "medium",
      summary: `Collected diagnostics for ${pod.namespace}/${pod.name} (phase=${pod.phase}), but no known remediation rule matched.`,
      affectedResources: [podRef],
      evidence: [
        `Pod phase=${pod.phase}, node=${pod.nodeName ?? "unassigned"}, events=${pod.events.length}.`,
      ],
      recommendations: [
        "Escalate to an on-call GPU platform engineer for manual investigation.",
      ],
      proposedActions: [],
    };
  }
}

export function resolveProvider(options: ModelFactoryOptions = {}): LlmProvider {
  const env = options.env ?? process.env;
  const raw = (options.provider ?? env.LLM_PROVIDER ?? "mock")
    .trim()
    .toLowerCase();

  if (raw === "mock" || raw === "openai" || raw === "gemini") {
    return raw;
  }

  throw new Error(
    `Unsupported LLM_PROVIDER "${raw}". Supported providers: mock, gemini, openai.`,
  );
}

export function createChatModel(
  options: ModelFactoryOptions = {},
): BaseChatModel {
  const env = options.env ?? process.env;
  const provider = resolveProvider({ provider: options.provider, env });

  if (provider === "mock") {
    return new ScriptedGpuSreChatModel();
  }

  if (provider === "gemini") {
    const apiKey = env.GOOGLE_API_KEY?.trim();
    if (!apiKey) {
      throw new Error(
        "Missing required environment variable GOOGLE_API_KEY for LLM_PROVIDER=gemini.",
      );
    }
    return new ChatGoogleGenerativeAI({
      apiKey,
      model: env.GEMINI_MODEL?.trim() || "gemini-2.5-flash",
      temperature: 0,
    });
  }

  const apiKey = env.OPENAI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error(
      "Missing required environment variable OPENAI_API_KEY for LLM_PROVIDER=openai.",
    );
  }
  return new ChatOpenAI({
    apiKey,
    model: env.OPENAI_MODEL?.trim() || "gpt-4o-mini",
    temperature: 0,
  });
}
