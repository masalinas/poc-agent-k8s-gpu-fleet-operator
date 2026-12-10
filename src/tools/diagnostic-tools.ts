import { tool } from "@langchain/core/tools";
import { z } from "zod";
import type { ClusterAdapter } from "../cluster/adapter.js";
import { ClusterError } from "../domain/types.js";

/**
 * Compile-time guarantee that diagnostic tools exposed to the LLM
 * can only access read-only cluster inspection operations.
 */
export type ReadOnlyClusterAdapter = Pick<
  ClusterAdapter,
  "listGpuNodes" | "getPodStatusAndEvents" | "getGpuTelemetry"
>;

function formatToolError(err: unknown): string {
  if (err instanceof ClusterError) {
    return JSON.stringify({
      error: true,
      code: err.code,
      resource: err.resource,
      message: err.message,
    });
  }
  const message = err instanceof Error ? err.message : String(err);
  return JSON.stringify({ error: true, code: "INTERNAL_ERROR", message });
}

export function createDiagnosticTools(adapter: ReadOnlyClusterAdapter) {
  const listGpuNodesTool = tool(
    async ({ health, unschedulable }) => {
      try {
        const nodes = await adapter.listGpuNodes({ health, unschedulable });
        const summary = nodes.map((node) => ({
          ...node,
          gpuFree: node.gpuTotal - node.gpuAllocated,
        }));
        return JSON.stringify({ nodes: summary }, null, 2);
      } catch (err) {
        return formatToolError(err);
      }
    },
    {
      name: "list_gpu_nodes",
      description:
        "Read-only: List GPU nodes in the Kubernetes fleet with readiness, schedulability, total/allocated/free GPUs, health status, and taints.",
      schema: z.object({
        health: z
          .enum(["healthy", "degraded"])
          .optional()
          .describe("Optional filter by node health state."),
        unschedulable: z
          .boolean()
          .optional()
          .describe("Optional filter by cordoned/unschedulable status."),
      }),
    },
  );

  const getPodStatusTool = tool(
    async ({ namespace, podName }) => {
      try {
        const pod = await adapter.getPodStatusAndEvents(namespace, podName);
        return JSON.stringify(pod, null, 2);
      } catch (err) {
        return formatToolError(err);
      }
    },
    {
      name: "get_pod_status",
      description:
        "Read-only: Get status, assigned node, requested GPUs, container termination reason, and Kubernetes events for a specific pod.",
      schema: z.object({
        namespace: z
          .string()
          .min(1)
          .describe("Kubernetes namespace containing the pod."),
        podName: z.string().min(1).describe("Exact name of the pod to inspect."),
      }),
    },
  );

  const getGpuTelemetryTool = tool(
    async ({ nodeName }) => {
      try {
        const telemetry = await adapter.getGpuTelemetry(nodeName);
        return JSON.stringify(telemetry, null, 2);
      } catch (err) {
        return formatToolError(err);
      }
    },
    {
      name: "get_gpu_telemetry",
      description:
        "Read-only: Retrieve per-GPU hardware telemetry (DCGM metrics: Xid errors, ECC errors, utilization, memory, temperature) for a GPU node.",
      schema: z.object({
        nodeName: z
          .string()
          .min(1)
          .describe("Name of the GPU node to inspect hardware telemetry for."),
      }),
    },
  );

  return [listGpuNodesTool, getPodStatusTool, getGpuTelemetryTool] as const;
}
