import { describe, expect, it } from "vitest";
import { MockGpuClusterAdapter } from "../src/cluster/mock-adapter.js";
import type { ProposedAction } from "../src/domain/types.js";
import {
  evaluateRemediationPolicy,
  formatDryRunPreview,
} from "../src/policy/remediation-policy.js";

describe("evaluateRemediationPolicy", () => {
  it("allows a valid single-node cordon and pod reschedule with dry-run previews", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const actions: ProposedAction[] = [
      {
        type: "cordon_node",
        nodeName: "gpu-node-h100-01",
        reason: "Xid 79 hardware fault on GPU 3",
      },
      {
        type: "reschedule_pod",
        namespace: "ml-training",
        podName: "llama3-70b-trainer-0",
        reason: "Move training workload off degraded node",
      },
    ];

    const result = await evaluateRemediationPolicy(actions, adapter);
    expect(result.allowed).toBe(true);
    expect(result.violations).toEqual([]);
    expect(result.previews).toHaveLength(2);
    expect(result.previews[1]?.expectedImpact).toContain("gpu-node-h100-02");

    const rendered = formatDryRunPreview(result.previews);
    expect(rendered).toContain("cordon_node");
    expect(rendered).toContain("reschedule_pod");
  });

  it("blocks plans that exceed the maximum cordoned nodes per run blast-radius limit", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const actions: ProposedAction[] = [
      {
        type: "cordon_node",
        nodeName: "gpu-node-h100-01",
        reason: "Faulty GPU",
      },
      {
        type: "cordon_node",
        nodeName: "gpu-node-h100-02",
        reason: "Precautionary cordon",
      },
    ];

    const result = await evaluateRemediationPolicy(actions, adapter);
    expect(result.allowed).toBe(false);
    expect(result.previews).toEqual([]);
    expect(result.violations[0]).toContain("Blast-radius policy violation");
  });

  it("blocks plans targeting unknown nodes or unknown pods", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const actions: ProposedAction[] = [
      {
        type: "cordon_node",
        nodeName: "gpu-node-missing-99",
        reason: "Invalid target",
      },
      {
        type: "reschedule_pod",
        namespace: "ml-training",
        podName: "ghost-pod",
        reason: "Invalid pod",
      },
    ];

    const result = await evaluateRemediationPolicy(actions, adapter);
    expect(result.allowed).toBe(false);
    expect(result.violations).toHaveLength(2);
    expect(result.violations.join("\n")).toContain("gpu-node-missing-99");
    expect(result.violations.join("\n")).toContain("ml-training/ghost-pod");
  });
});
