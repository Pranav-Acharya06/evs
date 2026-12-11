import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { FileBlob, PresentationFile } = require("@oai/artifact-tool");
const p = await PresentationFile.importPptx(await FileBlob.load("C:/Users/Thanmayi/Downloads/EVS Project_Review2_template.pptx"));
const x = await p.inspect({ select: "$.slides[*].elements[?(@.kind == 'textbox')]", include: ["id", "text", "style"] });
console.log(JSON.stringify(x.records.slice(0,8), null, 2));
