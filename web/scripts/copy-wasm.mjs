// Copy the MediaPipe Tasks WASM runtime from node_modules to public/mediapipe/ so the demo serves it from its own
// origin (no third-party CDN). The .task models themselves are loaded from Google's storage at runtime.
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules", "@mediapipe", "tasks-vision", "wasm");
const dst = join(root, "public", "mediapipe");
mkdirSync(dst, { recursive: true });
for (const f of ["vision_wasm_internal.js", "vision_wasm_internal.wasm"]) {
  if (!existsSync(join(src, f))) throw new Error(`missing ${join(src, f)}: run npm install`);
  copyFileSync(join(src, f), join(dst, f));
}
console.log(`copied MediaPipe WASM to ${dst}`);
