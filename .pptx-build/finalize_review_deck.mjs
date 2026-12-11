import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { finalizePresentation } = await import(pathToFileURL("C:/Users/Thanmayi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1209.12334/skills/presentations/container_tools/artifact_tool_utils.mjs").href);

const workspaceDir = "C:/Users/Thanmayi/Downloads/AI-Projects/evs";
const candidatePath = path.join(workspaceDir, ".pptx-build", "candidate_review_deck.pptx");
const finalPath = path.join(workspaceDir, ".pptx-build", "EVS_Project_Review2_Completed_Final.pptx");
const templatePath = "C:/Users/Thanmayi/Downloads/EVS Project_Review2_template.pptx";
const skillDir = "C:/Users/Thanmayi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1209.12334/skills/presentations";
const runtimePython = "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1209-1414-0_26.1209.1414.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe";
const templateHash = (await import("node:crypto")).createHash("sha256").update(await fs.readFile(templatePath)).digest("hex");
await fs.copyFile(path.join(workspaceDir, "outputs", "EVS_Project_Review2_Completed.pptx"), candidatePath);
await fs.mkdir(path.join(workspaceDir, ".codex-finalizer"), { recursive: true });

const requirements = {
  requestedSlideCount: 12,
  approvedFixedTemplateSlideCount: 12,
  sourceTemplatePath: templatePath,
  sourcePresentationPath: templatePath,
  layoutArgs: ["--cover-role", "preserve"],
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
};

const result = await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: runtimePython,
  integrityValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skillDir, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry", ...requirements.layoutArgs],
  fontPolicy: { basis: "reference", families: ["Gill Sans MT", "Open Sans", "Times New Roman"], referencePath: templatePath, referenceSha256: templateHash },
  verifyArtifactToolImport: true,
  receiptPath: path.join(workspaceDir, ".codex-finalizer", "EVS_Project_Review2_Completed_Final.validation.json"),
});
console.log(JSON.stringify(result, null, 2));
