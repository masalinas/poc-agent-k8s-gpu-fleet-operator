import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { parseArgs } from "node:util";
import { HumanMessage } from "@langchain/core/messages";
import {
  createGpuFleetSreAgent,
  createResumeCommand,
  type GpuSreAgentStateType,
  type HitlInterruptPayload,
} from "./agent/graph.js";
import { MockGpuClusterAdapter } from "./cluster/mock-adapter.js";
import {
  type ScenarioName,
  ScenarioNameSchema,
  type TriageDiagnosis,
} from "./domain/types.js";
import { createChatModel, resolveProvider } from "./llm/model-factory.js";

function printHelp(): void {
  console.log(`GPU Fleet SRE Agent (TypeScript + LangChain.js + LangGraph.js)

Usage:
  npx tsx src/cli.ts [options]

Options:
  --scenario <name>        Built-in incident preset: xid-79 | oom-killed | gpu-fragmentation (default: xid-79)
  --provider <name>        LLM provider: mock | gemini | openai (default: LLM_PROVIDER env or mock)
  --auto-decision <mode>   Non-interactive HITL decision: approve | reject
  --prompt <text>          Optional custom incident prompt
  -h, --help               Show this help message
`);
}

function printDiagnosis(diagnosis: TriageDiagnosis): void {
  console.log("\n=== TRIAGE DIAGNOSIS ===");
  console.log(`Category : ${diagnosis.rootCauseCategory}`);
  console.log(`Severity : ${diagnosis.severity.toUpperCase()}`);
  console.log(`Summary  : ${diagnosis.summary}`);
  if (diagnosis.affectedResources.length > 0) {
    console.log(`Affected : ${diagnosis.affectedResources.join(", ")}`);
  }
  console.log("\nEvidence:");
  for (const item of diagnosis.evidence) {
    console.log(`  - ${item}`);
  }
  if (diagnosis.recommendations.length > 0) {
    console.log("\nRecommendations:");
    for (const rec of diagnosis.recommendations) {
      console.log(`  - ${rec}`);
    }
  }
}

function printFinalReport(state: GpuSreAgentStateType): void {
  console.log("\n=== OUTCOME ===");
  console.log(`Status: ${state.remediationOutcome}`);

  if (state.policyEvaluation && !state.policyEvaluation.allowed) {
    console.log("Policy Violations:");
    for (const violation of state.policyEvaluation.violations) {
      console.log(`  - ${violation}`);
    }
  }

  if (state.mutationResults.length > 0) {
    console.log("\nMutation Results:");
    for (const res of state.mutationResults) {
      console.log(`  - [${res.success ? "OK" : "FAIL"}] ${res.message}`);
    }
  }

  if (state.verificationSummary) {
    console.log(`\nCluster Verification:\n  ${state.verificationSummary}`);
  }

  console.log("\n=== AUDIT TRAIL ===");
  for (const entry of state.auditLog) {
    console.log(
      `  [${entry.timestamp}] (${entry.stage}/${entry.status}) ${entry.message}`,
    );
  }
}

async function promptForApproval(
  autoDecision?: string,
): Promise<{ approved: boolean; operatorComment?: string }> {
  if (autoDecision === "approve") {
    console.log("\n[auto-decision] Approved by CLI flag.");
    return { approved: true, operatorComment: "Auto-approved via CLI flag" };
  }
  if (autoDecision === "reject") {
    console.log("\n[auto-decision] Rejected by CLI flag.");
    return { approved: false, operatorComment: "Auto-rejected via CLI flag" };
  }

  const rl = createInterface({ input, output });
  try {
    const answer = (
      await rl.question("\nApprove these cluster mutations? [y/N]: ")
    )
      .trim()
      .toLowerCase();
    const approved = answer === "y" || answer === "yes";
    return {
      approved,
      operatorComment: approved
        ? "Approved interactively by operator"
        : "Rejected interactively by operator",
    };
  } finally {
    rl.close();
  }
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      scenario: { type: "string", default: "xid-79" },
      provider: { type: "string" },
      "auto-decision": { type: "string" },
      prompt: { type: "string" },
      help: { type: "boolean", short: "h", default: false },
    },
  });

  if (values.help) {
    printHelp();
    return;
  }

  const parsedScenario = ScenarioNameSchema.safeParse(values.scenario);
  if (!parsedScenario.success) {
    throw new Error(
      `Invalid --scenario "${values.scenario}". Expected one of: xid-79, oom-killed, gpu-fragmentation.`,
    );
  }
  const scenario: ScenarioName = parsedScenario.data;

  const autoDecision = values["auto-decision"];
  if (
    autoDecision !== undefined &&
    autoDecision !== "approve" &&
    autoDecision !== "reject"
  ) {
    throw new Error(
      `Invalid --auto-decision "${autoDecision}". Expected "approve" or "reject".`,
    );
  }

  const provider = resolveProvider({ provider: values.provider });
  const model = createChatModel({ provider });
  const adapter = new MockGpuClusterAdapter(scenario);
  const incidentPrompt = values.prompt?.trim() || adapter.defaultIncidentPrompt;

  console.log("============================================================");
  console.log("  GPU Fleet SRE Agent (LangChain.js + LangGraph.js)");
  console.log("============================================================");
  console.log(`Scenario : ${scenario}`);
  console.log(`Provider : ${provider}`);
  console.log(`Incident : ${incidentPrompt}`);

  const app = createGpuFleetSreAgent({ adapter, model });
  const config = {
    configurable: { thread_id: `cli-${scenario}-${Date.now()}` },
  };

  let state = (await app.invoke(
    { messages: [new HumanMessage(incidentPrompt)] },
    config,
  )) as GpuSreAgentStateType;

  const snapshot = await app.getState(config);
  const pendingInterrupt = snapshot.tasks[0]?.interrupts[0]?.value as
    | HitlInterruptPayload
    | undefined;

  if (pendingInterrupt) {
    printDiagnosis(pendingInterrupt.diagnosis);
    console.log("\n=== HUMAN-IN-THE-LOOP APPROVAL REQUIRED (DRY-RUN PREVIEW) ===");
    console.log(pendingInterrupt.formattedPreview);

    const decision = await promptForApproval(autoDecision);
    state = (await app.invoke(
      createResumeCommand(decision),
      config,
    )) as GpuSreAgentStateType;
  } else if (state.diagnosis) {
    printDiagnosis(state.diagnosis);
  }

  printFinalReport(state);
}

main().catch((err) => {
  console.error(
    `\nError: ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exitCode = 1;
});
