/**
 * End-to-end check of the browser path in Node: features.ts -> onnxruntime-web (WASM) on the exported model,
 * compared with Python (features.py -> ONNX Runtime CPU) probabilities stored in real fixtures.
 * Needs a local model (web/public/models/model.json, gitignored) and PARITY_FIXTURES_DIR with fixtures written
 * by `make_parity_fixtures.py --real ... --sidecar web/public/models/model.json`; skipped otherwise.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { Classifier, type Sidecar } from "../src/classifier";
import { computeFeatures } from "../src/features";
import { loadFixtures, toSequence } from "./fixtures";

const modelDir = join(import.meta.dirname, "..", "public", "models");
const sidecarPath = join(modelDir, "model.json");
const realDir = process.env.PARITY_FIXTURES_DIR;
const fixtures = realDir && existsSync(sidecarPath) ? loadFixtures(realDir).filter((f) => f.model) : [];

describe.skipIf(fixtures.length === 0)("onnxruntime-web vs Python on real fixtures", () => {
  it("probabilities match within 1e-4", async () => {
    const sidecar = JSON.parse(readFileSync(sidecarPath, "utf-8")) as Sidecar;
    const clf = await Classifier.fromBuffers(sidecar, readFileSync(join(modelDir, sidecar.model_file)));
    let overall = 0;
    for (const f of fixtures) {
      if (f.model!.sidecar !== "model.json") continue;
      const pred = await clf.predict(computeFeatures(toSequence(f), clf.config), 3);
      const want = f.model!.probs;
      expect(pred.probs.length).toBe(want.length);
      let m = 0;
      for (let i = 0; i < want.length; i++) m = Math.max(m, Math.abs(pred.probs[i] - want[i]));
      overall = Math.max(overall, m);
      console.log(`[e2e] ${f.name}: max |p_web - p_python| = ${m.toExponential(2)}, inference ${pred.ms.toFixed(2)} ms`);
    }
    console.log(`[e2e] overall max |p_web - p_python| = ${overall.toExponential(3)} over ${fixtures.length} sequences`);
    expect(overall).toBeLessThan(1e-4);
  });
});
