import {
  ClusterError,
  type DryRunActionPreview,
  type PolicyEvaluation,
  type ProposedAction,
} from "../domain/types.js";
import type { ReadOnlyClusterAdapter } from "../tools/diagnostic-tools.js";

export interface RemediationPolicyConfig {
  maxCordonedNodesPerRun: number;
}

export const DEFAULT_POLICY_CONFIG: RemediationPolicyConfig = {
  maxCordonedNodesPerRun: 1,
};

export async function evaluateRemediationPolicy(
  actions: ProposedAction[],
  adapter: ReadOnlyClusterAdapter,
  config: Partial<RemediationPolicyConfig> = {},
): Promise<PolicyEvaluation> {
  const effectiveConfig: RemediationPolicyConfig = {
    ...DEFAULT_POLICY_CONFIG,
    ...config,
  };

  const violations: string[] = [];
  const previews: DryRunActionPreview[] = [];

  const nodes = await adapter.listGpuNodes();
  const nodesByName = new Map(nodes.map((node) => [node.name, node]));

  const cordonedTargets = new Set<string>();
  for (const action of actions) {
    if (action.type === "cordon_node") {
      cordonedTargets.add(action.nodeName);
    }
  }

  if (cordonedTargets.size > effectiveConfig.maxCordonedNodesPerRun) {
    violations.push(
      `Blast-radius policy violation: proposed plan cordons ${cordonedTargets.size} nodes (${Array.from(cordonedTargets).join(", ")}), exceeding the limit of ${effectiveConfig.maxCordonedNodesPerRun} node(s) per incident run.`,
    );
  }

  for (const action of actions) {
    if (action.type === "cordon_node") {
      const targetNode = nodesByName.get(action.nodeName);
      if (!targetNode) {
        violations.push(
          `Unknown resource: target node "${action.nodeName}" does not exist in the cluster.`,
        );
        continue;
      }

      previews.push({
        action,
        expectedImpact: `Mark node ${targetNode.name} (${targetNode.gpuTotal}x ${targetNode.gpuModel}) unschedulable with NoSchedule taint; prevents new GPU workloads from landing on this node.`,
      });
    } else if (action.type === "reschedule_pod") {
      try {
        const pod = await adapter.getPodStatusAndEvents(
          action.namespace,
          action.podName,
        );
        const candidateNode = nodes.find(
          (node) =>
            node.ready &&
            !node.unschedulable &&
            !cordonedTargets.has(node.name) &&
            node.health === "healthy" &&
            node.name !== pod.nodeName &&
            node.gpuTotal - node.gpuAllocated >= pod.requestedGpus,
        );

        const destinationText = candidateNode
          ? `healthy node ${candidateNode.name} (${candidateNode.gpuTotal - candidateNode.gpuAllocated} free GPUs)`
          : "an eligible healthy node (warning: no node currently has enough free GPUs)";

        previews.push({
          action,
          expectedImpact: `Evict and reschedule pod ${pod.namespace}/${pod.name} (${pod.requestedGpus} GPUs) from ${pod.nodeName ?? "unassigned"} onto ${destinationText}.`,
        });
      } catch (err) {
        if (err instanceof ClusterError && err.code === "NOT_FOUND") {
          violations.push(
            `Unknown resource: target pod "${action.namespace}/${action.podName}" does not exist in the cluster.`,
          );
        } else {
          throw err;
        }
      }
    }
  }

  return {
    allowed: violations.length === 0,
    violations,
    previews: violations.length === 0 ? previews : [],
  };
}

export function formatDryRunPreview(previews: DryRunActionPreview[]): string {
  return previews
    .map((preview, idx) => {
      const target =
        preview.action.type === "cordon_node"
          ? `node/${preview.action.nodeName}`
          : `pod/${preview.action.namespace}/${preview.action.podName}`;
      return [
        `${idx + 1}. [${preview.action.type}] target=${target}`,
        `   Reason : ${preview.action.reason}`,
        `   Impact : ${preview.expectedImpact}`,
      ].join("\n");
    })
    .join("\n");
}
