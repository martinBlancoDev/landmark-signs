/**
 * The exported classifier (scripts/export_onnx.py) in onnxruntime-web: `models/model.json` (sidecar) names the
 * `.onnx` file and holds the feature config, labels and the Python-side parity results. The graph includes the
 * standardizer, so the input is the raw output of computeFeatures: features [1, T, D] and frame_mask [1, T].
 */
import * as ort from "onnxruntime-web/wasm";
import { featureLayout, type FeatureConfig, type Features } from "./features";

export interface LabelRecord {
  idx: number;
  name: string;
  label?: string;
  gloss?: string;
  gloss_en?: string;
}

export interface Sidecar {
  format: string;
  model_file: string;
  export_name?: string;
  task: string | null;
  dataset: string | null;
  labels: LabelRecord[];
  feature_config: FeatureConfig;
  features_version: number;
  feature_dim: number;
  feature_names: string[];
  inputs: Record<string, number[]>;
  parity?: Record<string, unknown>;
  model?: Record<string, unknown>;
  versions?: Record<string, unknown>;
  license_note?: string;
}

export interface Prediction {
  probs: Float32Array;
  top: { idx: number; prob: number; label: LabelRecord }[];
  ms: number;
}

export class Classifier {
  private constructor(
    readonly session: ort.InferenceSession,
    readonly sidecar: Sidecar,
  ) {}

  /** Load `${baseUrl}model.json` and its ONNX file. Throws if the sidecar does not match features.ts. */
  static async load(baseUrl: string, sessionOptions: ort.InferenceSession.SessionOptions = {}): Promise<Classifier> {
    ort.env.wasm.numThreads = 1; // multi-threading would need cross-origin isolation (COOP/COEP); the model is tiny
    const res = await fetch(`${baseUrl}model.json`, { cache: "no-cache" });
    if (!res.ok) throw new Error(`no model at ${baseUrl}model.json (HTTP ${res.status}); see docs/browser_demo.md`);
    const sidecar = (await res.json()) as Sidecar;
    checkSidecar(sidecar);
    const session = await ort.InferenceSession.create(`${baseUrl}${sidecar.model_file}`, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      ...sessionOptions,
    });
    const c = new Classifier(session, sidecar);
    await c.warmup();
    return c;
  }

  static async fromBuffers(sidecar: Sidecar, model: Uint8Array): Promise<Classifier> {
    ort.env.wasm.numThreads = 1;
    checkSidecar(sidecar);
    const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    return new Classifier(session, sidecar);
  }

  get config(): FeatureConfig {
    return this.sidecar.feature_config;
  }

  /** One dummy run, so the first real prediction does not pay the WASM/kernel initialization (~200 ms measured). */
  async warmup(): Promise<void> {
    const T = this.sidecar.feature_config.T;
    const D = this.sidecar.feature_dim;
    await this.predict({ X: new Float32Array(T * D), frameMask: new Uint8Array(T).fill(1), T, D }, 1);
  }

  async predict(f: Features, k = 3): Promise<Prediction> {
    const { T, D } = f;
    const mask = Float32Array.from(f.frameMask);
    const feeds = {
      features: new ort.Tensor("float32", f.X, [1, T, D]),
      frame_mask: new ort.Tensor("float32", mask, [1, T]),
    };
    const t0 = performance.now();
    const out = await this.session.run(feeds);
    const ms = performance.now() - t0;
    const probs = out.probs.data as Float32Array;
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, k);
    const labels = this.sidecar.labels;
    return {
      probs,
      ms,
      top: order.map((idx) => ({ idx, prob: probs[idx], label: labels[idx] ?? { idx, name: String(idx) } })),
    };
  }
}

/** The sidecar's channel layout must equal the one features.ts produces for its config. */
export function checkSidecar(s: Sidecar): void {
  if (!s.format?.startsWith("landmark-signs-onnx/")) throw new Error(`unknown model format ${s.format}`);
  const layout = featureLayout(s.feature_config);
  if (layout.dim !== s.feature_dim) throw new Error(`feature dim ${layout.dim} != model ${s.feature_dim}`);
  if (s.feature_names && s.feature_names.some((n, i) => n !== layout.names[i])) {
    throw new Error("feature channel names differ between features.ts and the exported model");
  }
  const T = s.inputs?.features?.[1];
  if (T !== s.feature_config.T) throw new Error(`model expects T=${T}, feature config has T=${s.feature_config.T}`);
}

/** "gloss (English)"; without a verified gloss (e.g. LSA64 027/028, see docs/lsa64_notes.md) the id + "?". */
export function labelText(l: LabelRecord): string {
  if (l.gloss && l.gloss_en) return `${l.gloss} (${l.gloss_en})`;
  if (l.gloss) return l.gloss;
  return l.gloss_en ? `${l.name} (${l.gloss_en}?)` : l.name;
}
