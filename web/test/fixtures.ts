/** Read parity fixtures written by scripts/make_parity_fixtures.py (base64 little-endian arrays). */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import type { FeatureConfig, LandmarkSequence } from "../src/features";

export interface Enc {
  dtype: "float32";
  shape: number[];
  b64: string;
}

export interface FixtureCase {
  config: FeatureConfig;
  feature_names: string[];
  X: Enc;
  frame_mask: number[];
}

export interface Fixture {
  name: string;
  source: string;
  n_frames: number;
  image_wh: [number, number];
  pose: Enc;
  left: Enc;
  right: Enc;
  face: Enc;
  pose_mask: number[];
  left_mask: number[];
  right_mask: number[];
  face_mask: number[];
  cases: FixtureCase[];
  model?: { sidecar: string; probs: number[] };
}

export function decode(e: Enc): Float32Array {
  if (e.dtype !== "float32") throw new Error(`unsupported dtype ${e.dtype}`);
  const buf = Buffer.from(e.b64, "base64");
  const out = new Float32Array(buf.length / 4);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

export function toSequence(f: Fixture): LandmarkSequence {
  return {
    n: f.n_frames,
    pose: decode(f.pose),
    left: decode(f.left),
    right: decode(f.right),
    face: decode(f.face),
    faceCount: f.face.shape[1],
    poseMask: f.pose_mask,
    leftMask: f.left_mask,
    rightMask: f.right_mask,
    faceMask: f.face_mask,
    imageWh: f.image_wh,
  };
}

export const FIXTURES_DIR = join(import.meta.dirname, "fixtures");

export function loadFixtures(dir: string, prefix = ""): Fixture[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir)
    .filter((f) => f.endsWith(".json") && f.startsWith(prefix) && f !== "hand_assignment.json")
    .sort()
    .map((f) => JSON.parse(readFileSync(join(dir, f), "utf-8")) as Fixture);
}
