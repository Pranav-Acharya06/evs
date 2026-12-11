import fs from "node:fs/promises";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { FileBlob, PresentationFile } = require("@oai/artifact-tool");

const root = process.cwd();
const templatePath = "C:/Users/Thanmayi/Downloads/EVS Project_Review2_template.pptx";
const outDir = `${root}/.pptx-build`;
const outPath = `${root}/outputs/EVS_Project_Review2_Completed.pptx`;

await fs.mkdir(`${root}/outputs`, { recursive: true });

const presentation = await PresentationFile.importPptx(await FileBlob.load(templatePath));

const textById = {
  "sh/ts7md4r2": `Presented By\n\nParikshith S — USN: 1BY24AI100\nPranav A — USN: 1BY24AI110\nAditya Shetkar — USN: 1BY24AI008\nKhushal Sharma — USN: 1BY24AI068\n\nUnder the guidance of\nProf. Pramila`,
  "sh/65g3298r": "BAIP508: EVS Project Review 2\nTitle: Roadside Garbage Detection Using Computer Vision",
  "sh/a10jqpsj": "CONTENT",
  "sh/ozy1ofad": "Introduction\nLiterature Survey\nProblem Statement and Objectives\nProposed Methodology\nImplementation\nResults and Discussion\nConclusion\nSDG Mapping\nReferences",
  "sh/d0jax03i": `• Roadside litter is visible, spatially uneven, and difficult to quantify consistently.\n• Manual inspection is slow and produces limited, non-standardised evidence.\n• EVS combines computer vision with a Bengaluru civic-response workflow.\n• The system detects waste, estimates GDI/CRI, tags incidents with GPS, and routes action to BBMP/NGO teams.\n\nProject focus: a local, demonstrable pipeline that connects evidence → priority → action → cleanup verification.`,
  "sh/0ba143al": `Existing computer-vision work establishes that object detection can identify litter categories, but civic deployment adds operational requirements:\n\n• Public datasets do not fully represent Bengaluru streets, mixed piles, or local lighting.\n• A detector alone does not provide location, severity, ward routing, or accountability.\n• Upload-only systems miss live camera/GPS capture and evidence continuity.\n• Cleanup verification needs a before/after comparison with conservative human review.`,
  "sh/doj29oba": "Key limitations of existing systems",
  "sh/cf2tcr61": `Outcome of the survey:\n\nA useful civic system must combine four layers:\n1. Detection and classification of waste items.\n2. Density and environmental criticality metrics.\n3. GPS-tagged incidents with role-based dispatch.\n4. Verified cleanup closeout without flooding the database.\n\nThis gap defines the EVS architecture and evaluation plan.`,
  "sh/l4bupwny": "Design implication: computer vision must be connected to a closed-loop civic workflow.",
  "sh/zi98nu94": `Problem statement\nBuild a measurable, location-aware roadside waste intelligence platform that supports reliable evidence capture and coordinated cleanup action.\n\nObjectives\n• Detect and classify litter with a fine-tuned YOLO model.\n• Compute GDI for surface density and CRI for environmental priority.\n• Capture GPS/camera evidence from a phone on the same LAN.\n• Create one persistent incident only when the user explicitly submits a frame.\n• Provide BBMP, NGO, and employee workspaces with assignment and resolution controls.\n• Verify cleanup using location, scene similarity, and before/after detections.`,
  "sh/dcbud0ra": `1. Citizen / worker phone\n   Camera + GPS → temporary live preview every 4 seconds\n\n2. FastAPI service\n   YOLO inference → boxes, classes, confidence → GDI + CRI\n\n3. Civic persistence\n   SQLite incident → GPS/ward → priority queue + Bengaluru map\n\n4. Operations\n   BBMP assigns verified worker → worker submits one cleanup proof\n\n5. Closeout\n   Geofence + scene similarity + detection drop → auto-resolution or BBMP review\n\nOnly explicit submissions write incident evidence to the database.`,
  "sh/kzmdova1": "Evidence → Detection → Priority → Dispatch → Verification",
  "sh/g72x4zyd": `Implementation stack\n• Model: active fine-tuned checkpoint ` + "`best_fine.pt`" + `; v1 ` + "`best.pt`" + ` remains fallback/reference.\n• Computer vision: Ultralytics/YOLO, OpenCV, optional IoU tracking.\n• Metrics: GDI, CRI, waste taxonomy, degradability and hazard weights.\n• Backend: FastAPI + SQLite with RBAC, assignments, notifications and audit history.\n• Frontend: unified Streamlit portal for Citizen, BBMP, NGO and EVS Analysis workspaces.\n• Location: browser/phone GPS, EXIF support, Bengaluru map and ward routing.\n• Deployment: local HTTPS for camera/location permissions on a shared Wi-Fi/hotspot.`,
  "sh/0b65obm9": `End-to-end validation completed on five Bengaluru roadside images and one roadside video.\n\nVerified outputs\n• Checkpoint loading, image inference, video sampling and annotated outputs.\n• GDI/CRI calculation, CSV/JSON reporting and SQLite civic persistence.\n• Live preview frames are analyzed temporarily; only the captured frame is persisted.\n• Assignment, role access, cleanup links, GPS checks and resolution workflow are connected.\n• Automated test suite: 106 tests passed.\n\nModel quality note\nThe validation report records under-detection of large garbage piles in several scenes. Current scores are therefore workflow/model-output checks, not final civic severity estimates. More Bengaluru pile/bag examples and calibration are needed.`,
  "sh/cbu58j2h": `EVS demonstrates a complete evidence-to-action loop for roadside waste:\n\n• Fine-tuned detection produces interpretable boxes, classes and confidence values.\n• GDI and CRI turn visual evidence into measurable, priority-aware incidents.\n• GPS-tagged reporting connects citizens and field workers to BBMP/NGO operations.\n• Temporary live previews avoid database flooding; explicit captures create records.\n• Cleanup proof supports automatic resolution when location, scene and cleanliness checks agree; otherwise BBMP reviews.\n\nNext: improve recall on large piles, calibrate thresholds on a larger Bengaluru set, and harden deployment beyond the local demo.`,
  "sh/wbih4b6d": `SDG 11 — Sustainable Cities and Communities\n11.6: Reduces the environmental impact of cities by making roadside waste visible, measurable and actionable.\n\nSDG 12 — Responsible Consumption and Production\n12.5: Supports waste reduction and responsible collection through classification, prioritisation and verified cleanup.\n\nSDG 13 — Climate Action\n13.3: Builds practical data and public-participation capacity for local environmental action.\n\nThe platform contributes through civic monitoring and response; it does not claim to measure city-wide SDG indicators by itself.`,
  "sh/0f2lgnmp": `[1] TACO, “A Dataset for Trash Annotations in Context,” GitHub/Project documentation, accessed Dec. 2026.\n[2] T. F. et al., “pLitterStreet: Street litter detection dataset,” public dataset documentation, accessed Dec. 2026.\n[3] Ultralytics, “YOLO11 Documentation,” https://docs.ultralytics.com/, accessed Dec. 2026.\n[4] OpenStreetMap contributors, “OpenStreetMap,” https://www.openstreetmap.org/, accessed Dec. 2026.\n[5] FastAPI, “FastAPI Documentation,” https://fastapi.tiangolo.com/, accessed Dec. 2026.\n[6] SQLite, “SQLite Documentation,” https://www.sqlite.org/docs.html, accessed Dec. 2026.\n[7] EVS repository, docs/dataset_sources.md, docs/gdi_definition.md, docs/validation_plan.md, 2026.\n[8] EVS repository, output/bengaluru_validation/validation_report.md, 2026.`,
};

const titleById = {
  "sh/cza94vmx": "INTRODUCTION",
  "sh/1cj2d8b6": "LITERATURE SURVEY",
  "sh/dgbulwnm": "LITERATURE SURVEY — OUTCOME",
  "sh/yhg7epsj": "PROBLEM STATEMENT AND OBJECTIVES",
  "sh/cb2tkvap": "PROPOSED METHODOLOGY",
  "sh/18byd4zy": "IMPLEMENTATION",
  "sh/1cfmhgne": "RESULT AND DISCUSSION",
  "sh/xc3mho32": "CONCLUSION",
  "sh/xcryxg7y": "SDG MAPPING",
  "sh/1gbm9s3a": "REFERENCES (IEEE FORMAT)",
};

for (const [id, value] of Object.entries(textById)) {
  const shape = presentation.resolve(id);
  shape.text = value;
}
for (const [id, value] of Object.entries(titleById)) {
  const shape = presentation.resolve(id);
  shape.text = value;
}

// Improve readability while preserving the supplied template's geometry.
for (const id of ["sh/0ba143al", "sh/cf2tcr61", "sh/zi98nu94", "sh/dcbud0ra", "sh/g72x4zyd", "sh/0b65obm9", "sh/cbu58j2h", "sh/wbih4b6d", "sh/0f2lgnmp"]) {
  const shape = presentation.resolve(id);
  shape.text.style = { fontSize: id === "sh/0f2lgnmp" ? "13pt" : "18pt", color: "#111827" };
  shape.text.fontSize = id === "sh/0f2lgnmp" ? 17.333333 : 24;
  shape.text.color = "#111827";
}
for (const id of Object.keys(titleById)) {
  presentation.resolve(id).text.style = { fontSize: "24pt", bold: true, color: "#ffffff" };
  presentation.resolve(id).text.fontSize = 32;
  presentation.resolve(id).text.color = "#ffffff";
}
presentation.resolve("sh/ts7md4r2").text.style = { fontSize: "17pt", color: "#111827" };
presentation.resolve("sh/65g3298r").text.style = { fontSize: "24pt", bold: true, color: "#ffffff" };
presentation.resolve("sh/65g3298r").text.fontSize = 32;
presentation.resolve("sh/65g3298r").text.color = "#ffffff";
presentation.resolve("sh/ozy1ofad").text.style = { fontSize: "20pt", color: "#111827" };
presentation.resolve("sh/kzmdova1").text.style = { fontSize: "18pt", bold: true, color: "#0f3d73" };
presentation.resolve("sh/doj29oba").text.style = { fontSize: "18pt", bold: true, color: "#0f3d73" };
presentation.resolve("sh/l4bupwny").text.style = { fontSize: "18pt", bold: true, color: "#0f3d73" };
presentation.resolve("sh/kzmdova1").text.fontSize = 20;
presentation.resolve("sh/kzmdova1").text.color = "#0f3d73";
presentation.resolve("sh/doj29oba").text.fontSize = 20;
presentation.resolve("sh/l4bupwny").text.fontSize = 20;

// Add a small evidence image to the results slide without disturbing the template layout.
const annotatedPath = `${root}/output/bengaluru_validation/images/waste5_annotated.jpg`;
try {
  const bytes = await fs.readFile(annotatedPath);
  const slide = presentation.slides.getItem(8);
  slide.images.add({
    blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/jpeg",
    alt: "Annotated Bengaluru roadside validation image",
    fit: "contain",
    position: { left: 835, top: 205, width: 330, height: 235 },
  });
} catch (error) {
  console.warn("Could not add annotated validation image:", error.message);
}

const montage = await presentation.export({ format: "webp", montage: true, scale: 1 });
await fs.writeFile(`${outDir}/review-deck-montage.webp`, new Uint8Array(await montage.arrayBuffer()));
const pptx = await PresentationFile.exportPptx(presentation);
await pptx.save(outPath);
console.log(outPath);
