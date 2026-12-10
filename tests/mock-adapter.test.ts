import { describe, expect, it } from "vitest";
import { MockGpuClusterAdapter } from "../src/cluster/mock-adapter.js";
import { ClusterError } from "../src/domain/types.js";

describe("MockGpuClusterAdapter", () => {
  it("lists all GPU nodes and supports health and unschedulable filters", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");

    const allNodes = await adapter.listGpuNodes();
    expect(allNodes).toHaveLength(3);
    expect(allNodes.map((n) => n.name)).toEqual([
      "gpu-node-h100-01",
      "gpu-node-h100-02",
      "gpu-node-h100-03",
    ]);

    const degraded = await adapter.listGpuNodes({ health: "degraded" });
    expect(degraded).toHaveLength(1);
    expect(degraded[0]?.name).toBe("gpu-node-h100-01");

    const cordonedBefore = await adapter.listGpuNodes({ unschedulable: true });
    expect(cordonedBefore).toHaveLength(0);
  });

  it("retrieves pod diagnostics and throws NOT_FOUND for unknown pods", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");

    const pod = await adapter.getPodStatusAndEvents(
      "ml-training",
      "llama3-70b-trainer-0",
    );
    expect(pod.phase).toBe("CrashLoopBackOff");
    expect(pod.nodeName).toBe("gpu-node-h100-01");
    expect(pod.requestedGpus).toBe(8);
    expect(pod.events.length).toBeGreaterThanOrEqual(2);

    await expect(
      adapter.getPodStatusAndEvents("ml-training", "nonexistent-pod"),
    ).rejects.toMatchObject({
      name: "ClusterError",
      code: "NOT_FOUND",
    } satisfies Partial<ClusterError>);
  });

  it("retrieves GPU telemetry with Xid 79 fault and throws NOT_FOUND for unknown nodes", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");

    const telemetry = await adapter.getGpuTelemetry("gpu-node-h100-01");
    const faultyGpu = telemetry.gpus.find((gpu) => gpu.xidErrors.includes(79));
    expect(faultyGpu).toBeDefined();
    expect(faultyGpu?.gpuIndex).toBe(3);

    await expect(
      adapter.getGpuTelemetry("gpu-node-unknown"),
    ).rejects.toMatchObject({
      name: "ClusterError",
      code: "NOT_FOUND",
    } satisfies Partial<ClusterError>);
  });

  it("cordons a node and reschedules a failing pod onto a healthy node with free capacity", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");

    const cordoned = await adapter.cordonNode(
      "gpu-node-h100-01",
      "Xid 79 hardware fault on GPU 3",
    );
    expect(cordoned.unschedulable).toBe(true);
    expect(cordoned.annotations["sre-agent.gpu-fleet.io/cordon-reason"]).toBe(
      "Xid 79 hardware fault on GPU 3",
    );
    expect(
      cordoned.taints.some(
        (t) => t.key === "node.kubernetes.io/unschedulable",
      ),
    ).toBe(true);

    const rescheduled = await adapter.reschedulePod(
      "ml-training",
      "llama3-70b-trainer-0",
      "Move off faulty node gpu-node-h100-01",
    );
    expect(rescheduled.nodeName).toBe("gpu-node-h100-02");
    expect(rescheduled.phase).toBe("Running");
    expect(rescheduled.terminationReason).toBeNull();

    const nodesAfter = await adapter.listGpuNodes();
    const oldNode = nodesAfter.find((n) => n.name === "gpu-node-h100-01");
    const newNode = nodesAfter.find((n) => n.name === "gpu-node-h100-02");
    expect(oldNode?.gpuAllocated).toBe(0);
    expect(newNode?.gpuAllocated).toBe(8);
  });

  it("rejects rescheduling with CAPACITY_UNAVAILABLE when no node has enough contiguous GPUs", async () => {
    const adapter = new MockGpuClusterAdapter("gpu-fragmentation");

    await expect(
      adapter.reschedulePod(
        "ml-training",
        "deepseek-pretrain-8gpu",
        "Attempt reschedule under fragmentation",
      ),
    ).rejects.toMatchObject({
      name: "ClusterError",
      code: "CAPACITY_UNAVAILABLE",
    } satisfies Partial<ClusterError>);

    const podAfter = await adapter.getPodStatusAndEvents(
      "ml-training",
      "deepseek-pretrain-8gpu",
    );
    expect(podAfter.phase).toBe("Pending");
    expect(podAfter.nodeName).toBeNull();
  });

  it("loads the oom-killed scenario with OOMKilled termination and healthy GPU hardware", async () => {
    const adapter = new MockGpuClusterAdapter("oom-killed");

    const pod = await adapter.getPodStatusAndEvents(
      "ml-training",
      "mistral-finetune-0",
    );
    expect(pod.terminationReason).toBe("OOMKilled");
    expect(pod.nodeName).toBe("gpu-node-h100-01");

    const telemetry = await adapter.getGpuTelemetry("gpu-node-h100-01");
    expect(telemetry.gpus.every((gpu) => gpu.xidErrors.length === 0)).toBe(true);
  });

  it("loads the gpu-fragmentation scenario where fleet free GPUs exceed pod request but no single node fits", async () => {
    const adapter = new MockGpuClusterAdapter("gpu-fragmentation");

    const pod = await adapter.getPodStatusAndEvents(
      "ml-training",
      "deepseek-pretrain-8gpu",
    );
    expect(pod.phase).toBe("Pending");
    expect(pod.requestedGpus).toBe(8);
    expect(
      pod.events.some((e) => e.message.includes("Insufficient nvidia.com/gpu")),
    ).toBe(true);

    const nodes = await adapter.listGpuNodes();
    const totalFree = nodes.reduce(
      (sum, node) => sum + (node.gpuTotal - node.gpuAllocated),
      0,
    );
    expect(totalFree).toBeGreaterThan(pod.requestedGpus);
    expect(
      nodes.every((node) => node.gpuTotal - node.gpuAllocated < pod.requestedGpus),
    ).toBe(true);
  });
});
