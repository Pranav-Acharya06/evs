import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { FileBlob, PresentationFile } = require("@oai/artifact-tool");
const p = await PresentationFile.importPptx(await FileBlob.load("C:/Users/Thanmayi/Downloads/EVS Project_Review2_template.pptx"));
const x = await p.inspect({ select: "$.slides[*]", include: ["id", "index", "elements.id", "elements.text", "elements.name"] });
for (const s of x.records) {
  console.log(`SLIDE ${s.index} ${s.id}`);
  for (const e of (s.elements || [])) if (e.text) console.log(`${e.id} ${JSON.stringify(e.text.slice(0, 140))}`);
}
