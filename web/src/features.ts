/**
 * TypeScript port of src/features.py (`compute_features`, `feature_layout`): landmark sequence -> X [T, D] float32,
 * frame mask [T]. Every step mirrors the Python code (same order of floating-point operations, float64 internally,
 * float32 output), so the browser feeds the ONNX model the same features the model was trained on. Parity with
 * Python is tested on fixtures written by scripts/make_parity_fixtures.py (web/test/features.test.ts, tol 1e-5).
 *
 * Input: one contract-format sequence (docs/data_contract.md), flattened row-major:
 *   pose [n*33*4] (x, y, z, visibility), left/right [n*21*3] (signer's anatomical hands), face [n*F*3]
 *   (F = 0, 468, 478 or 21 = the reduced FACE_SUBSET), masks [n] (1 = detected), imageWh = [w, h].
 * Coordinates are MediaPipe-normalized (x / width, y / height); missing parts are zeros with mask 0.
 *
 * If src/features.py changes (FEATURES_VERSION), this file must change too; the parity test catches drift.
 */

export const FEATURES_VERSION = 1;

export interface FeatureConfig {
  T: number;
  normalize: boolean;
  align_rotation: boolean;
  hand_local: boolean;
  palm_scale: "sequence" | "frame";
  use_pose: boolean;
  use_face: boolean;
  use_z: boolean;
  velocities: boolean;
  max_gap_fill: number;
}

/** Defaults of FeatureConfig in src/features.py (= configs/base.yaml `features`). */
export const DEFAULT_FEATURE_CONFIG: FeatureConfig = {
  T: 32,
  normalize: true,
  align_rotation: false,
  hand_local: true,
  palm_scale: "sequence",
  use_pose: true,
  use_face: false,
  use_z: false,
  velocities: true,
  max_gap_fill: 0,
};

type Num = ArrayLike<number>;

export interface LandmarkSequence {
  n: number;
  pose: Num; // [n*33*4]
  left: Num; // [n*21*3]
  right: Num; // [n*21*3]
  face?: Num; // [n*faceCount*3]
  faceCount?: number; // F (0 if absent)
  poseMask: Num; // [n], 0/1 (or booleans coerced to numbers)
  leftMask: Num;
  rightMask: Num;
  faceMask?: Num;
  imageWh: [number, number];
}

export interface Features {
  X: Float32Array; // [T*D] row-major
  frameMask: Uint8Array; // [T]
  T: number;
  D: number;
}

// --- MediaPipe topology (same constants as src/features.py) ---------------------------------------------------
export const POSE_L_SHOULDER = 11;
export const POSE_R_SHOULDER = 12;
export const POSE_UPPER_BODY = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] as const;
const HAND_WRIST = 0;
const HAND_MIDDLE_MCP = 9;
export const FACE_SUBSET_IDX = [
  1, 152, // nose tip, chin
  61, 291, 0, 17, 13, 14, // lips
  70, 105, 107, // brow R
  300, 334, 336, // brow L
  33, 133, 159, 145, // eye R
  263, 362, 386, 374, // eye L
] as const;
const FACE_NOSE_TIP = 1;
const FACE_EYE_OUTER = [33, 263] as const;
const FULL_FACE_SIZES = [468, 478];
export const FALLBACK_SHOULDER_WIDTH = 0.25;
export const PARTS = ["left", "right", "pose", "face"] as const;
export type Part = (typeof PARTS)[number];

// --- layout -----------------------------------------------------------------------------------------------------
export interface FeatureLayout {
  names: string[];
  dim: number;
  maskChannels: Partial<Record<Part, number>>;
}

function coordNames(c: number): string[] {
  return ["x", "y", "z"].slice(0, c);
}

/** Channel names in the same order as `feature_layout(cfg).names` in Python. */
export function featureLayout(cfg: FeatureConfig): FeatureLayout {
  const c = cfg.use_z ? 3 : 2;
  const names: string[] = [];
  for (const hand of ["left", "right"]) {
    if (cfg.hand_local) {
      for (let j = 1; j <= 20; j++) for (const a of coordNames(c)) names.push(`${hand}_loc${j}_${a}`);
      for (const a of coordNames(c)) names.push(`${hand}_wrist_${a}`);
    } else {
      for (let j = 0; j < 21; j++) for (const a of coordNames(c)) names.push(`${hand}_${j}_${a}`);
    }
  }
  if (cfg.use_pose) for (const j of POSE_UPPER_BODY) for (const a of coordNames(c)) names.push(`pose${j}_${a}`);
  if (cfg.use_face) {
    for (const j of FACE_SUBSET_IDX) {
      if (j === FACE_NOSE_TIP) continue;
      for (const a of coordNames(c)) names.push(`face${j}_${a}`);
    }
  }
  const nPos = names.length;
  if (cfg.velocities) for (let i = 0; i < nPos; i++) names.push(`d_${names[i]}`);
  const maskChannels: Partial<Record<Part, number>> = {};
  for (const part of PARTS) {
    if (part === "pose" && !cfg.use_pose) continue;
    if (part === "face" && !cfg.use_face) continue;
    maskChannels[part] = names.length;
    names.push(`mask_${part}`);
  }
  return { names, dim: names.length, maskChannels };
}

// --- small numeric helpers (numpy semantics) --------------------------------------------------------------------
/** np.median of a 1-D array (mean of the two middle values for even length). */
export function median(values: number[]): number {
  const a = values.slice().sort((x, y) => x - y);
  const k = a.length;
  if (k === 0) return NaN;
  const h = k >> 1;
  return k % 2 === 1 ? a[h] : (a[h - 1] + a[h]) / 2;
}

function mean(values: number[]): number {
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

function toBool(m: Num | undefined, n: number): boolean[] {
  const out = new Array<boolean>(n).fill(false);
  if (!m) return out;
  for (let i = 0; i < n; i++) out[i] = Boolean(m[i]);
  return out;
}

export function aspectRatio(imageWh: [number, number] | undefined): number {
  if (!imageWh) return 1.0;
  const [w, h] = imageWh;
  return w > 0 && h > 0 ? h / w : 1.0;
}

// --- geometry ---------------------------------------------------------------------------------------------------
interface Norm {
  origin: [number, number];
  scale: number;
  R: [number, number, number, number]; // row-major 2x2
}

/** shoulder_stats: (robust mean shoulder midpoint, median shoulder width, circular-mean angle) or null. */
function shoulderStats(
  poseXY: (i: number, j: number) => [number, number],
  poseMask: boolean[],
): { origin: [number, number]; width: number; angle: number } | null {
  const ls: [number, number][] = [];
  const rs: [number, number][] = [];
  for (let i = 0; i < poseMask.length; i++) {
    if (!poseMask[i]) continue;
    ls.push(poseXY(i, POSE_L_SHOULDER));
    rs.push(poseXY(i, POSE_R_SHOULDER));
  }
  if (ls.length === 0) return null;
  const keepL: [number, number][] = [];
  const keepR: [number, number][] = [];
  const widths: number[] = [];
  for (let k = 0; k < ls.length; k++) {
    const dx = ls[k][0] - rs[k][0];
    const dy = ls[k][1] - rs[k][1];
    const w = Math.sqrt(dx * dx + dy * dy);
    if (w > 1e-6) {
      keepL.push(ls[k]);
      keepR.push(rs[k]);
      widths.push(w);
    }
  }
  if (widths.length === 0) return null;
  const mid = keepL.map((l, k): [number, number] => [(l[0] + keepR[k][0]) / 2.0, (l[1] + keepR[k][1]) / 2.0]);
  const medW = median(widths);
  const medMid: [number, number] = [median(mid.map((m) => m[0])), median(mid.map((m) => m[1]))];
  const inl = mid.filter((m) => {
    const dx = m[0] - medMid[0];
    const dy = m[1] - medMid[1];
    return Math.sqrt(dx * dx + dy * dy) <= 0.5 * medW;
  });
  let origin: [number, number];
  if (inl.length > 0) {
    let sx = 0;
    let sy = 0;
    for (const m of inl) {
      sx += m[0];
      sy += m[1];
    }
    origin = [sx / inl.length, sy / inl.length];
  } else {
    origin = medMid;
  }
  const ang = keepL.map((l, k) => Math.atan2(l[1] - keepR[k][1], l[0] - keepR[k][0]));
  const angle = Math.atan2(mean(ang.map(Math.sin)), mean(ang.map(Math.cos)));
  return { origin, width: medW, angle };
}

function normalizationParams(seq: LandmarkSequence, alignRotation: boolean, poseMask: boolean[]): Norm {
  const ar = aspectRatio(seq.imageWh);
  const pose = seq.pose;
  const poseXY = (i: number, j: number): [number, number] => {
    const o = (i * 33 + j) * 4;
    return [pose[o], pose[o + 1] * ar];
  };
  const stats = shoulderStats(poseXY, poseMask);
  if (stats === null) return { origin: [0.5, 0.5 * ar], scale: FALLBACK_SHOULDER_WIDTH, R: [1, 0, 0, 1] };
  let R: Norm["R"] = [1, 0, 0, 1];
  if (alignRotation) {
    const c = Math.cos(-stats.angle);
    const s = Math.sin(-stats.angle);
    R = [c, -s, s, c];
  }
  return { origin: stats.origin, scale: stats.width, R };
}

/**
 * _transform: points [n, J, stride] (first 3 = x, y, z) -> [n, J, 3] float64, aspect-corrected and optionally
 * normalized: p_xy = (p_xy - origin) @ R.T / scale, z / scale; rows of missing frames are zeros.
 * `jointIdx` selects joints (e.g. POSE_UPPER_BODY) from `nJoints` stored joints.
 */
function transform(
  points: Num,
  n: number,
  nJoints: number,
  stride: number,
  jointIdx: readonly number[],
  mask: boolean[],
  ar: number,
  norm: Norm,
  normalize: boolean,
): Float64Array {
  const J = jointIdx.length;
  const out = new Float64Array(n * J * 3);
  const [o0, o1] = norm.origin;
  const [r00, r01, r10, r11] = norm.R;
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    for (let k = 0; k < J; k++) {
      const src = (i * nJoints + jointIdx[k]) * stride;
      const dst = (i * J + k) * 3;
      let x = Number(points[src]);
      let y = Number(points[src + 1]) * ar;
      let z = Number(points[src + 2]);
      if (normalize) {
        const dx = x - o0;
        const dy = y - o1;
        x = (dx * r00 + dy * r01) / norm.scale;
        y = (dx * r10 + dy * r11) / norm.scale;
        z = z / norm.scale;
      }
      out[dst] = x;
      out[dst + 1] = y;
      out[dst + 2] = z;
    }
  }
  return out;
}

// --- per-part features (per frame) ------------------------------------------------------------------------------
/** _hand_features: hand [n, 21, 3] (normalized) -> [n, Dh]. */
function handFeatures(hand: Float64Array, n: number, mask: boolean[], cfg: FeatureConfig, c: number): Float64Array {
  if (!cfg.hand_local) {
    const out = new Float64Array(n * 21 * c);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < 21; j++) for (let a = 0; a < c; a++) out[(i * 21 + j) * c + a] = hand[(i * 21 + j) * 3 + a];
    }
    return out;
  }
  const palm = new Float64Array(n);
  const okPalms: number[] = [];
  const ok = new Array<boolean>(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let a = 0; a < c; a++) {
      const d = hand[(i * 21 + HAND_MIDDLE_MCP) * 3 + a] - hand[(i * 21 + HAND_WRIST) * 3 + a];
      s += d * d;
    }
    palm[i] = Math.sqrt(s);
    ok[i] = mask[i] && palm[i] > 1e-9;
    if (ok[i]) okPalms.push(palm[i]);
  }
  let med = okPalms.length > 0 ? median(okPalms) : 1.0;
  if (med <= 1e-9) med = 1.0;
  const Dh = 20 * c + c;
  const out = new Float64Array(n * Dh);
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue; // feats[~mask] = 0
    let s: number;
    if (cfg.palm_scale === "frame") s = ok[i] ? Math.max(palm[i], 0.5 * med) : med;
    else if (cfg.palm_scale === "sequence") s = med;
    else throw new Error(`palm_scale must be 'sequence' or 'frame', got ${String(cfg.palm_scale)}`);
    const w = (i * 21 + HAND_WRIST) * 3;
    for (let j = 1; j < 21; j++) {
      for (let a = 0; a < c; a++) out[i * Dh + (j - 1) * c + a] = (hand[(i * 21 + j) * 3 + a] - hand[w + a]) / s;
    }
    for (let a = 0; a < c; a++) out[i * Dh + 20 * c + a] = hand[w + a];
  }
  return out;
}

/** _face_features: face_n [n, 21, 3] normalized -> relative to the nose tip, in inter-ocular distances. */
function faceFeatures(face: Float64Array, n: number, mask: boolean[], c: number): Float64Array {
  const J = FACE_SUBSET_IDX.length;
  const pos = (j: number) => FACE_SUBSET_IDX.indexOf(j as (typeof FACE_SUBSET_IDX)[number]);
  const nose = pos(FACE_NOSE_TIP);
  const e0 = pos(FACE_EYE_OUTER[0]);
  const e1 = pos(FACE_EYE_OUTER[1]);
  const iods: number[] = [];
  for (let i = 0; i < n; i++) {
    const dx = face[(i * J + e0) * 3] - face[(i * J + e1) * 3];
    const dy = face[(i * J + e0) * 3 + 1] - face[(i * J + e1) * 3 + 1];
    const iod = Math.sqrt(dx * dx + dy * dy);
    if (mask[i] && iod > 1e-9) iods.push(iod);
  }
  const scale = iods.length > 0 ? median(iods) : 1.0;
  const keep: number[] = [];
  for (let k = 0; k < J; k++) if (FACE_SUBSET_IDX[k] !== FACE_NOSE_TIP) keep.push(k);
  const Df = keep.length * c;
  const out = new Float64Array(n * Df);
  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    keep.forEach((k, q) => {
      for (let a = 0; a < c; a++) {
        out[i * Df + q * c + a] = (face[(i * J + k) * 3 + a] - face[(i * J + nose) * 3 + a]) / scale;
      }
    });
  }
  return out;
}

// --- temporal ops -----------------------------------------------------------------------------------------------
/** fill_gaps: linearly interpolate interior gaps of <= maxGap frames. values [n, C]. */
export function fillGaps(values: Float64Array, C: number, mask: boolean[], maxGap: number): [Float64Array, boolean[]] {
  const n = mask.length;
  const all = mask.every(Boolean);
  const any = mask.some(Boolean);
  if (maxGap <= 0 || all || !any) return [values, mask];
  const v = values.slice();
  const m = mask.slice();
  const idx: number[] = [];
  for (let i = 0; i < n; i++) if (mask[i]) idx.push(i);
  for (let q = 0; q + 1 < idx.length; q++) {
    const a = idx[q];
    const b = idx[q + 1];
    const gap = b - a - 1;
    if (gap > 0 && gap <= maxGap) {
      for (let g = 1; g <= gap; g++) {
        const w = g / (gap + 1);
        for (let ch = 0; ch < C; ch++) v[(a + g) * C + ch] = (1 - w) * values[a * C + ch] + w * values[b * C + ch];
        m[a + g] = true;
      }
    }
  }
  return [v, m];
}

/** np.linspace(0, max(n - 1, 0), T) with numpy's formula (i * step, last element = stop). */
export function linspaceTimes(n: number, T: number): Float64Array {
  const stop = Math.max(n - 1, 0);
  const t = new Float64Array(T);
  if (T <= 0) return t;
  if (T === 1) return t; // div = 0: y = [0] * delta = [0]
  const step = stop / (T - 1);
  for (let i = 0; i < T; i++) t[i] = step === 0 ? (i / (T - 1)) * stop : i * step;
  t[T - 1] = stop;
  return t;
}

/** interp_masked + resample_masked: values [n, C] -> [T, C] with mask-aware linear interpolation. */
export function resampleMasked(values: Float64Array, C: number, mask: boolean[], T: number): [Float64Array, boolean[]] {
  const n = mask.length;
  const out = new Float64Array(T * C);
  const valid = new Array<boolean>(T).fill(false);
  if (n === 0) return [out, valid];
  const ts = linspaceTimes(n, T);
  for (let k = 0; k < T; k++) {
    const t = Math.min(Math.max(ts[k], 0), n - 1);
    const i0 = Math.floor(t);
    const i1 = Math.min(i0 + 1, n - 1);
    let w = t - i0;
    const m0 = mask[i0];
    const m1 = mask[i1];
    w = m0 && m1 ? w : m1 ? 1.0 : 0.0;
    valid[k] = m0 || m1;
    if (!valid[k]) continue;
    for (let ch = 0; ch < C; ch++) out[k * C + ch] = (1 - w) * values[i0 * C + ch] + w * values[i1 * C + ch];
  }
  return [out, valid];
}

/** velocities: first differences; zero at t = 0 and where the part is missing at t or t-1. */
export function velocities(P: Float64Array, C: number, mask: boolean[]): Float64Array {
  const T = mask.length;
  const V = new Float64Array(T * C);
  for (let t = 1; t < T; t++) {
    if (!(mask[t] && mask[t - 1])) continue;
    for (let ch = 0; ch < C; ch++) V[t * C + ch] = P[t * C + ch] - P[(t - 1) * C + ch];
  }
  return V;
}

// --- main entry point -------------------------------------------------------------------------------------------
function faceSubset(seq: LandmarkSequence, n: number): { data: Num; joints: number; idx: readonly number[] } {
  const F = seq.faceCount ?? 0;
  const zeros = { data: new Float64Array(n * FACE_SUBSET_IDX.length * 3), joints: FACE_SUBSET_IDX.length, idx: [...FACE_SUBSET_IDX.keys()] };
  if (F === 0 || !seq.face) return zeros;
  if (FULL_FACE_SIZES.includes(F)) return { data: seq.face, joints: F, idx: FACE_SUBSET_IDX };
  if (F === FACE_SUBSET_IDX.length) return { data: seq.face, joints: F, idx: [...FACE_SUBSET_IDX.keys()] };
  throw new Error(`unexpected number of face landmarks: ${F}`);
}

/** compute_features: one sequence -> X [T, D] float32 and frame mask [T] (any hand or the pose present). */
export function computeFeatures(seq: LandmarkSequence, cfg: FeatureConfig = DEFAULT_FEATURE_CONFIG): Features {
  const n = seq.n;
  const c = cfg.use_z ? 3 : 2;
  const ar = aspectRatio(seq.imageWh);
  const masks: Record<Part, boolean[]> = {
    left: toBool(seq.leftMask, n),
    right: toBool(seq.rightMask, n),
    pose: toBool(seq.poseMask, n),
    face: (seq.faceCount ?? 0) === 0 ? new Array<boolean>(n).fill(false) : toBool(seq.faceMask, n),
  };
  const norm: Norm = cfg.normalize
    ? normalizationParams(seq, cfg.align_rotation, masks.pose)
    : { origin: [0, 0], scale: 1.0, R: [1, 0, 0, 1] };

  const perPart: { part: Part; F: Float64Array; C: number }[] = [];
  const hand21 = [...Array(21).keys()];
  for (const hand of ["left", "right"] as const) {
    const h = transform(seq[hand], n, 21, 3, hand21, masks[hand], ar, norm, cfg.normalize);
    perPart.push({ part: hand, F: handFeatures(h, n, masks[hand], cfg, c), C: 21 * c }); // local: 20*c + wrist c
  }
  if (cfg.use_pose) {
    const p = transform(seq.pose, n, 33, 4, POSE_UPPER_BODY, masks.pose, ar, norm, cfg.normalize);
    const J = POSE_UPPER_BODY.length;
    const F = new Float64Array(n * J * c);
    for (let i = 0; i < n; i++) for (let k = 0; k < J; k++) for (let a = 0; a < c; a++) F[(i * J + k) * c + a] = p[(i * J + k) * 3 + a];
    perPart.push({ part: "pose", F, C: J * c });
  }
  if (cfg.use_face) {
    const fs = faceSubset(seq, n);
    const f = transform(fs.data, n, fs.joints, 3, fs.idx, masks.face, ar, norm, cfg.normalize);
    perPart.push({ part: "face", F: faceFeatures(f, n, masks.face, c), C: (FACE_SUBSET_IDX.length - 1) * c });
  }

  const T = cfg.T;
  const pos: { F: Float64Array; C: number }[] = [];
  const vel: { F: Float64Array; C: number }[] = [];
  const maskCols: Partial<Record<Part, boolean[]>> = {};
  for (const { part, F, C } of perPart) {
    const [Fg, mg] = fillGaps(F, C, masks[part], cfg.max_gap_fill);
    const [Fr, mr] = resampleMasked(Fg, C, mg, T);
    pos.push({ F: Fr, C });
    if (cfg.velocities) vel.push({ F: velocities(Fr, C, mr), C });
    maskCols[part] = mr;
  }
  const cols = [...pos, ...vel];
  const maskParts = PARTS.filter((p) => maskCols[p] !== undefined);
  const D = cols.reduce((s, b) => s + b.C, 0) + maskParts.length;
  const X = new Float32Array(T * D); // float64 -> float32 rounding, like .astype(np.float32)
  for (let t = 0; t < T; t++) {
    let off = t * D;
    for (const b of cols) {
      for (let ch = 0; ch < b.C; ch++) X[off + ch] = b.F[t * b.C + ch];
      off += b.C;
    }
    for (const p of maskParts) X[off++] = maskCols[p]![t] ? 1 : 0;
  }
  const frameMask = new Uint8Array(T);
  for (let t = 0; t < T; t++) {
    const any = maskCols.left![t] || maskCols.right![t] || (maskCols.pose ? maskCols.pose[t] : false);
    frameMask[t] = any ? 1 : 0;
  }
  return { X, frameMask, T, D };
}
