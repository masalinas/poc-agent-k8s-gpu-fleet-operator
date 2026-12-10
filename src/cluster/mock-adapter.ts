import {
  ClusterError,
  type GpuDeviceTelemetry,
  type GpuNode,
  type GpuNodeFilter,
  type GpuPod,
  type NodeGpuTelemetry,
  type ScenarioName,
} from "../domain/types.js";
import type { ClusterAdapter } from "./adapter.js";

interface ScenarioPreset {
  nodes: GpuNode[];
  pods: GpuPod[];
  telemetry: Record<string, NodeGpuTelemetry>;
  incidentPrompt: string;
  namespace: string;
  podName: string;
}

function makeHealthyH100Telemetry(
  nodeName: string,
  gpuCount: number,
  activeCount: number,
): NodeGpuTelemetry {
  const gpus: GpuDeviceTelemetry[] = Array.from({ length: gpuCount }, (_, i) => ({
    gpuIndex: i,
    uuid: `GPU-${nodeName}-${i}`,
    gpuUtilPct: i < activeCount ? 82 : 0,
    memUsedMiB: i < activeCount ? 58_400 : 512,
    memTotalMiB: 81_920,
    temperatureC: i < activeCount ? 64 : 36,
    xidErrors: [],
    eccDoubleBitErrors: 0,
  }));

  return {
    nodeName,
    collectedAt: "2026-12-10T18:00:00Z",
    gpus,
  };
}

function buildScenarioPreset(scenario: ScenarioName): ScenarioPreset {
  switch (scenario) {
    case "xid-79": {
      const degradedTelemetry = makeHealthyH100Telemetry("gpu-node-h100-01", 8, 8);
      const faultyGpu = degradedTelemetry.gpus[3];
      if (faultyGpu) {
        faultyGpu.gpuUtilPct = 0;
        faultyGpu.memUsedMiB = 0;
        faultyGpu.temperatureC = 86;
        faultyGpu.xidErrors = [79];
        faultyGpu.eccDoubleBitErrors = 4;
      }

      return {
        namespace: "ml-training",
        podName: "llama3-70b-trainer-0",
        incidentPrompt:
          "Training pod ml-training/llama3-70b-trainer-0 is in CrashLoopBackOff on our H100 fleet. Investigate the root cause and propose safe remediation if appropriate.",
        nodes: [
          {
            name: "gpu-node-h100-01",
            ready: true,
            unschedulable: false,
            health: "degraded",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 8,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
          {
            name: "gpu-node-h100-02",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 0,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
          {
            name: "gpu-node-h100-03",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 8,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
        ],
        pods: [
          {
            name: "llama3-70b-trainer-0",
            namespace: "ml-training",
            phase: "CrashLoopBackOff",
            nodeName: "gpu-node-h100-01",
            requestedGpus: 8,
            restartCount: 6,
            terminationReason: "Error",
            events: [
              {
                timestamp: "2026-12-10T17:52:10Z",
                type: "Warning",
                reason: "Unhealthy",
                message:
                  "NCCL error on rank 3: unhandled cuda error (GPU has fallen off the bus)",
              },
              {
                timestamp: "2026-12-10T17:55:44Z",
                type: "Warning",
                reason: "BackOff",
                message: "Back-off restarting failed container trainer in pod llama3-70b-trainer-0",
              },
            ],
          },
        ],
        telemetry: {
          "gpu-node-h100-01": degradedTelemetry,
          "gpu-node-h100-02": makeHealthyH100Telemetry("gpu-node-h100-02", 8, 0),
          "gpu-node-h100-03": makeHealthyH100Telemetry("gpu-node-h100-03", 8, 8),
        },
      };
    }

    case "oom-killed": {
      return {
        namespace: "ml-training",
        podName: "mistral-finetune-0",
        incidentPrompt:
          "Fine-tuning pod ml-training/mistral-finetune-0 keeps crashing. Check whether a GPU node is faulty or if this is a workload issue.",
        nodes: [
          {
            name: "gpu-node-h100-01",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 4,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
          {
            name: "gpu-node-h100-02",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 4,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
        ],
        pods: [
          {
            name: "mistral-finetune-0",
            namespace: "ml-training",
            phase: "CrashLoopBackOff",
            nodeName: "gpu-node-h100-01",
            requestedGpus: 4,
            restartCount: 4,
            terminationReason: "OOMKilled",
            events: [
              {
                timestamp: "2026-12-10T17:48:00Z",
                type: "Warning",
                reason: "OOMKilling",
                message:
                  "Container trainer terminated with exit code 137 (OOMKilled: exceeded 256Gi host memory limit during checkpoint load)",
              },
              {
                timestamp: "2026-12-10T17:51:15Z",
                type: "Warning",
                reason: "BackOff",
                message: "Back-off restarting failed container trainer in pod mistral-finetune-0",
              },
            ],
          },
        ],
        telemetry: {
          "gpu-node-h100-01": makeHealthyH100Telemetry("gpu-node-h100-01", 8, 4),
          "gpu-node-h100-02": makeHealthyH100Telemetry("gpu-node-h100-02", 8, 4),
        },
      };
    }

    case "gpu-fragmentation": {
      return {
        namespace: "ml-training",
        podName: "deepseek-pretrain-8gpu",
        incidentPrompt:
          "Multi-GPU job ml-training/deepseek-pretrain-8gpu has been stuck in Pending for 20 minutes even though our dashboard shows 12 free GPUs. Diagnose why and recommend a fix.",
        nodes: [
          {
            name: "gpu-node-h100-01",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 4,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
          {
            name: "gpu-node-h100-02",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 4,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
          {
            name: "gpu-node-h100-03",
            ready: true,
            unschedulable: false,
            health: "healthy",
            gpuModel: "NVIDIA-H100-80GB-HBM3",
            gpuTotal: 8,
            gpuAllocated: 4,
            labels: {
              "node-pool": "h100-training",
              "nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3",
            },
            taints: [],
            annotations: {},
          },
        ],
        pods: [
          {
            name: "deepseek-pretrain-8gpu",
            namespace: "ml-training",
            phase: "Pending",
            nodeName: null,
            requestedGpus: 8,
            restartCount: 0,
            terminationReason: null,
            events: [
              {
                timestamp: "2026-12-10T17:40:00Z",
                type: "Warning",
                reason: "FailedScheduling",
                message: "0/3 nodes are available: 3 Insufficient nvidia.com/gpu.",
              },
            ],
          },
        ],
        telemetry: {
          "gpu-node-h100-01": makeHealthyH100Telemetry("gpu-node-h100-01", 8, 4),
          "gpu-node-h100-02": makeHealthyH100Telemetry("gpu-node-h100-02", 8, 4),
          "gpu-node-h100-03": makeHealthyH100Telemetry("gpu-node-h100-03", 8, 4),
        },
      };
    }
  }
}

export class MockGpuClusterAdapter implements ClusterAdapter {
  private readonly nodes: Map<string, GpuNode>;
  private readonly pods: Map<string, GpuPod>;
  private readonly telemetry: Map<string, NodeGpuTelemetry>;
  readonly scenario: ScenarioName;
  readonly defaultIncidentPrompt: string;
  readonly defaultNamespace: string;
  readonly defaultPodName: string;

  constructor(scenario: ScenarioName = "xid-79") {
    const preset = buildScenarioPreset(scenario);
    this.scenario = scenario;
    this.defaultIncidentPrompt = preset.incidentPrompt;
    this.defaultNamespace = preset.namespace;
    this.defaultPodName = preset.podName;

    this.nodes = new Map(
      preset.nodes.map((node) => [node.name, structuredClone(node)]),
    );
    this.pods = new Map(
      preset.pods.map((pod) => [
        this.podKey(pod.namespace, pod.name),
        structuredClone(pod),
      ]),
    );
    this.telemetry = new Map(
      Object.entries(preset.telemetry).map(([nodeName, data]) => [
        nodeName,
        structuredClone(data),
      ]),
    );
  }

  private podKey(namespace: string, podName: string): string {
    return `${namespace}/${podName}`;
  }

  async listGpuNodes(filter?: GpuNodeFilter): Promise<GpuNode[]> {
    const results: GpuNode[] = [];
    for (const node of this.nodes.values()) {
      if (filter?.health !== undefined && node.health !== filter.health) {
        continue;
      }
      if (
        filter?.unschedulable !== undefined &&
        node.unschedulable !== filter.unschedulable
      ) {
        continue;
      }
      results.push(structuredClone(node));
    }
    return results;
  }

  async getPodStatusAndEvents(
    namespace: string,
    podName: string,
  ): Promise<GpuPod> {
    const pod = this.pods.get(this.podKey(namespace, podName));
    if (!pod) {
      throw new ClusterError(
        "NOT_FOUND",
        `Pod "${namespace}/${podName}" was not found in the cluster.`,
        `${namespace}/${podName}`,
      );
    }
    return structuredClone(pod);
  }

  async getGpuTelemetry(nodeName: string): Promise<NodeGpuTelemetry> {
    const data = this.telemetry.get(nodeName);
    if (!data) {
      throw new ClusterError(
        "NOT_FOUND",
        `GPU telemetry for node "${nodeName}" was not found.`,
        nodeName,
      );
    }
    return structuredClone(data);
  }

  async cordonNode(nodeName: string, reason: string): Promise<GpuNode> {
    const node = this.nodes.get(nodeName);
    if (!node) {
      throw new ClusterError(
        "NOT_FOUND",
        `Node "${nodeName}" was not found in the cluster.`,
        nodeName,
      );
    }

    node.unschedulable = true;
    node.annotations["sre-agent.gpu-fleet.io/cordon-reason"] = reason;

    const alreadyTainted = node.taints.some(
      (taint) => taint.key === "node.kubernetes.io/unschedulable",
    );
    if (!alreadyTainted) {
      node.taints.push({
        key: "node.kubernetes.io/unschedulable",
        effect: "NoSchedule",
      });
    }

    return structuredClone(node);
  }

  async reschedulePod(
    namespace: string,
    podName: string,
    reason: string,
  ): Promise<GpuPod> {
    const key = this.podKey(namespace, podName);
    const pod = this.pods.get(key);
    if (!pod) {
      throw new ClusterError(
        "NOT_FOUND",
        `Pod "${namespace}/${podName}" was not found in the cluster.`,
        key,
      );
    }

    const eligibleNode = Array.from(this.nodes.values()).find(
      (node) =>
        node.ready &&
        !node.unschedulable &&
        node.health === "healthy" &&
        node.name !== pod.nodeName &&
        node.gpuTotal - node.gpuAllocated >= pod.requestedGpus,
    );

    if (!eligibleNode) {
      throw new ClusterError(
        "CAPACITY_UNAVAILABLE",
        `No healthy schedulable node has ${pod.requestedGpus} free GPUs to reschedule "${key}".`,
        key,
      );
    }

    if (pod.nodeName) {
      const previousNode = this.nodes.get(pod.nodeName);
      if (previousNode) {
        previousNode.gpuAllocated = Math.max(
          0,
          previousNode.gpuAllocated - pod.requestedGpus,
        );
      }
    }

    eligibleNode.gpuAllocated += pod.requestedGpus;
    const oldNode = pod.nodeName ?? "unassigned";
    pod.nodeName = eligibleNode.name;
    pod.phase = "Running";
    pod.terminationReason = null;
    pod.events.push({
      timestamp: new Date().toISOString(),
      type: "Normal",
      reason: "Rescheduled",
      message: `Rescheduled from ${oldNode} to ${eligibleNode.name}: ${reason}`,
    });

    return structuredClone(pod);
  }
}
