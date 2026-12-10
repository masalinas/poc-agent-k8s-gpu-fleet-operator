import { describe, expect, it } from "vitest";
import { MockGpuClusterAdapter } from "../src/cluster/mock-adapter.js";
import { createDiagnosticTools } from "../src/tools/diagnostic-tools.js";

describe("createDiagnosticTools", () => {
  it("exposes strictly read-only diagnostic tools with expected names", () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const tools = createDiagnosticTools(adapter);

    expect(tools.map((t) => t.name)).toEqual([
      "list_gpu_nodes",
      "get_pod_status",
      "get_gpu_telemetry",
    ]);
  });

  it("lists GPU nodes with computed gpuFree and respects filters", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const [listNodes] = createDiagnosticTools(adapter);

    const raw = await listNodes.invoke({ health: "degraded" });
    const parsed = JSON.parse(String(raw)) as {
      nodes: Array<{ name: string; gpuFree: number }>;
    };

    expect(parsed.nodes).toHaveLength(1);
    expect(parsed.nodes[0]?.name).toBe("gpu-node-h100-01");
    expect(parsed.nodes[0]?.gpuFree).toBe(0);
  });

  it("returns pod diagnostics and structured not-found error JSON for unknown pods", async () => {
    const adapter = new MockGpuClusterAdapter("oom-killed");
    const [, getPodStatus] = createDiagnosticTools(adapter);

    const foundRaw = await getPodStatus.invoke({
      namespace: "ml-training",
      podName: "mistral-finetune-0",
    });
    const found = JSON.parse(String(foundRaw)) as {
      terminationReason: string;
    };
    expect(found.terminationReason).toBe("OOMKilled");

    const missingRaw = await getPodStatus.invoke({
      namespace: "ml-training",
      podName: "does-not-exist",
    });
    const missing = JSON.parse(String(missingRaw)) as {
      error: boolean;
      code: string;
    };
    expect(missing.error).toBe(true);
    expect(missing.code).toBe("NOT_FOUND");
  });

  it("rejects invalid Zod inputs and retrieves node GPU telemetry", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const [, , getTelemetry] = createDiagnosticTools(adapter);

    await expect(
      getTelemetry.invoke({ nodeName: "" }),
    ).rejects.toThrow();

    const telemetryRaw = await getTelemetry.invoke({
      nodeName: "gpu-node-h100-01",
    });
    const telemetry = JSON.parse(String(telemetryRaw)) as {
      gpus: Array<{ gpuIndex: number; xidErrors: number[] }>;
    };
    expect(telemetry.gpus[3]?.xidErrors).toContain(79);
  });
});
