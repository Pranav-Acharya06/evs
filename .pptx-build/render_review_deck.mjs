import fs from "node:fs/promises";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { FileBlob, PresentationFile } = require("@oai/artifact-tool");
const p = await PresentationFile.importPptx(await FileBlob.load("C:/Users/Thanmayi/Downloads/AI-Projects/evs/outputs/EVS_Project_Review2_Completed.pptx"));
await fs.mkdir("C:/Users/Thanmayi/Downloads/AI-Projects/evs/.pptx-build/final-slides", { recursive: true });
for (const [i, slide] of p.slides.items.entries()) {
  const png = await p.export({ slide, format: "png", scale: 2 });
  await fs.writeFile(`C:/Users/Thanmayi/Downloads/AI-Projects/evs/.pptx-build/final-slides/slide-${String(i+1).padStart(2,"0")}.png`, new Uint8Array(await png.arrayBuffer()));
}
const montage = await p.export({ format: "webp", montage: true, scale: 1 });
await fs.writeFile("C:/Users/Thanmayi/Downloads/AI-Projects/evs/.pptx-build/final-montage.webp", new Uint8Array(await montage.arrayBuffer()));
console.log("rendered", p.slides.items.length, "slides");
