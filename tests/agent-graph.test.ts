import { HumanMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";
import {
  createGpuFleetSreAgent,
  createResumeCommand,
  type HitlInterruptPayload,
} from "../src/agent/graph.js";
import { MockGpuClusterAdapter } from "../src/cluster/mock-adapter.js";
import {
  createChatModel,
  ScriptedGpuSreChatModel,
} from "../src/llm/model-factory.js";

describe("createGpuFleetSreAgent (LangGraph workflow)", () => {
  it("pauses before mutating on xid-79, then executes cordon + reschedule + verify after approval", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const model = createChatModel({ provider: "mock", env: {} });
    const app = createGpuFleetSreAgent({ adapter, model });
    const config = { configurable: { thread_id: "incident-xid-approve" } };

    // Phase 1: Run triage -> policy_check -> pause at hitl_approval
    await app.invoke(
      { messages: [new HumanMessage(adapter.defaultIncidentPrompt)] },
      config,
    );

    const pausedState = await app.getState(config);
    expect(pausedState.next).toEqual(["hitl_approval"]);

    const interruptPayload = pausedState.tasks[0]?.interrupts[0]
      ?.value as HitlInterruptPayload;
    expect(interruptPayload).toBeDefined();
    expect(interruptPayload.diagnosis.rootCauseCategory).toBe("gpu_hardware_xid");
    expect(interruptPayload.previews).toHaveLength(2);
    expect(interruptPayload.formattedPreview).toContain("cordon_node");
    expect(interruptPayload.formattedPreview).toContain("reschedule_pod");

    // Verify read-only guarantee: cluster is completely unmodified while paused!
    const nodesWhilePaused = await adapter.listGpuNodes();
    expect(
      nodesWhilePaused.find((n) => n.name === "gpu-node-h100-01")?.unschedulable,
    ).toBe(false);
    const podWhilePaused = await adapter.getPodStatusAndEvents(
      "ml-training",
      "llama3-70b-trainer-0",
    );
    expect(podWhilePaused.phase).toBe("CrashLoopBackOff");
    expect(podWhilePaused.nodeName).toBe("gpu-node-h100-01");

    // Phase 2: Operator approves -> execute_remediate -> verify_cluster -> END
    const finalState = await app.invoke(
      createResumeCommand({
        approved: true,
        operatorComment: "Verified Xid 79 in DCGM, go ahead.",
      }),
      config,
    );

    expect(finalState.remediationOutcome).toBe("executed");
    expect(finalState.mutationResults).toHaveLength(2);
    expect(finalState.mutationResults.every((r) => r.success)).toBe(true);
    expect(finalState.verificationSummary).toContain("unschedulable=true");
    expect(finalState.verificationSummary).toContain("node=gpu-node-h100-02");

    // Verify actual cluster mutations applied
    const nodesAfter = await adapter.listGpuNodes();
    expect(
      nodesAfter.find((n) => n.name === "gpu-node-h100-01")?.unschedulable,
    ).toBe(true);
    const podAfter = await adapter.getPodStatusAndEvents(
      "ml-training",
      "llama3-70b-trainer-0",
    );
    expect(podAfter.phase).toBe("Running");
    expect(podAfter.nodeName).toBe("gpu-node-h100-02");

    // Verify complete ordered audit trail
    const stages = finalState.auditLog.map((entry) => entry.stage);
    expect(stages).toEqual([
      "triage",
      "policy_check",
      "hitl_preview",
      "hitl_decision",
      "remediation",
      "remediation",
      "verification",
    ]);
  });

  it("aborts with zero cluster mutations when operator rejects xid-79 remediation", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const model = createChatModel({ provider: "mock", env: {} });
    const app = createGpuFleetSreAgent({ adapter, model });
    const config = { configurable: { thread_id: "incident-xid-reject" } };

    await app.invoke(
      { messages: [new HumanMessage(adapter.defaultIncidentPrompt)] },
      config,
    );

    const finalState = await app.invoke(
      createResumeCommand({
        approved: false,
        operatorComment: "Hold off during checkpoint window.",
      }),
      config,
    );

    expect(finalState.remediationOutcome).toBe("rejected");
    expect(finalState.diagnosis?.rootCauseCategory).toBe("gpu_hardware_xid");
    expect(finalState.mutationResults).toEqual([]);

    const nodesAfter = await adapter.listGpuNodes();
    expect(
      nodesAfter.find((n) => n.name === "gpu-node-h100-01")?.unschedulable,
    ).toBe(false);
    const podAfter = await adapter.getPodStatusAndEvents(
      "ml-training",
      "llama3-70b-trainer-0",
    );
    expect(podAfter.phase).toBe("CrashLoopBackOff");
    expect(podAfter.nodeName).toBe("gpu-node-h100-01");

    const decisionEntry = finalState.auditLog.find(
      (e) => e.stage === "hitl_decision",
    );
    expect(decisionEntry?.status).toBe("rejected");
    expect(decisionEntry?.message).toContain("zero cluster mutations");
  });

  it("completes oom-killed as advice-only without interrupting or mutating cluster", async () => {
    const adapter = new MockGpuClusterAdapter("oom-killed");
    const model = createChatModel({ provider: "mock", env: {} });
    const app = createGpuFleetSreAgent({ adapter, model });
    const config = { configurable: { thread_id: "incident-oom" } };

    const finalState = await app.invoke(
      { messages: [new HumanMessage(adapter.defaultIncidentPrompt)] },
      config,
    );

    const snapshot = await app.getState(config);
    expect(snapshot.next).toEqual([]);
    expect(finalState.remediationOutcome).toBe("advice_only");
    expect(finalState.diagnosis?.rootCauseCategory).toBe("workload_oom");
    expect(finalState.diagnosis?.proposedActions).toEqual([]);
    expect(finalState.mutationResults).toEqual([]);

    const nodes = await adapter.listGpuNodes();
    expect(nodes.every((n) => !n.unschedulable)).toBe(true);
  });

  it("completes gpu-fragmentation as advice-only without interrupting or mutating cluster", async () => {
    const adapter = new MockGpuClusterAdapter("gpu-fragmentation");
    const model = createChatModel({ provider: "mock", env: {} });
    const app = createGpuFleetSreAgent({ adapter, model });
    const config = { configurable: { thread_id: "incident-frag" } };

    const finalState = await app.invoke(
      { messages: [new HumanMessage(adapter.defaultIncidentPrompt)] },
      config,
    );

    const snapshot = await app.getState(config);
    expect(snapshot.next).toEqual([]);
    expect(finalState.remediationOutcome).toBe("advice_only");
    expect(finalState.diagnosis?.rootCauseCategory).toBe("gpu_fragmentation");
    expect(finalState.diagnosis?.proposedActions).toEqual([]);
    expect(finalState.diagnosis?.recommendations.length).toBeGreaterThan(0);

    const nodes = await adapter.listGpuNodes();
    expect(nodes.every((n) => !n.unschedulable)).toBe(true);
  });

  it("blocks remediation when proposed plan violates blast-radius policy", async () => {
    const adapter = new MockGpuClusterAdapter("xid-79");
    const model = new ScriptedGpuSreChatModel({
      diagnosisOverride: {
        rootCauseCategory: "gpu_hardware_xid",
        severity: "critical",
        summary: "Over-aggressive plan trying to cordon two nodes at once.",
        affectedResources: ["node/gpu-node-h100-01", "node/gpu-node-h100-02"],
        evidence: ["Xid 79 on gpu-node-h100-01"],
        recommendations: ["Isolate faulty hardware"],
        proposedActions: [
          {
            type: "cordon_node",
            nodeName: "gpu-node-h100-01",
            reason: "Xid 79 fault",
          },
          {
            type: "cordon_node",
            nodeName: "gpu-node-h100-02",
            reason: "Speculative cordon",
          },
        ],
      },
    });
    const app = createGpuFleetSreAgent({ adapter, model });
    const config = { configurable: { thread_id: "incident-blast-radius" } };

    const finalState = await app.invoke(
      { messages: [new HumanMessage(adapter.defaultIncidentPrompt)] },
      config,
    );

    const snapshot = await app.getState(config);
    expect(snapshot.next).toEqual([]);
    expect(finalState.remediationOutcome).toBe("policy_blocked");
    expect(finalState.policyEvaluation?.allowed).toBe(false);
    expect(finalState.policyEvaluation?.violations[0]).toContain(
      "Blast-radius policy violation",
    );

    const nodes = await adapter.listGpuNodes();
    expect(nodes.every((n) => !n.unschedulable)).toBe(true);

    const policyAudit = finalState.auditLog.find(
      (e) => e.stage === "policy_check",
    );
    expect(policyAudit?.status).toBe("blocked");
    expect(policyAudit?.message).toContain("zero cluster mutations");
  });
});
