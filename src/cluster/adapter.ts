import type {
  GpuNode,
  GpuNodeFilter,
  GpuPod,
  NodeGpuTelemetry,
} from "../domain/types.js";

/**
 * Abstraction over Kubernetes + NVIDIA DCGM telemetry backends.
 *
 * Production deployments can implement this interface using
 * `@kubernetes/client-node` and a DCGM Prometheus/Exporter client
 * without changing any agent, tool, or policy code.
 */
export interface ClusterAdapter {
  listGpuNodes(filter?: GpuNodeFilter): Promise<GpuNode[]>;
  getPodStatusAndEvents(namespace: string, podName: string): Promise<GpuPod>;
  getGpuTelemetry(nodeName: string): Promise<NodeGpuTelemetry>;
  cordonNode(nodeName: string, reason: string): Promise<GpuNode>;
  reschedulePod(
    namespace: string,
    podName: string,
    reason: string,
  ): Promise<GpuPod>;
}
