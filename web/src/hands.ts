/**
 * TypeScript port of the hand assignment in src/mp_extract.py (`dedupe_hands`, `label_side`, `assign_hands`,
 * `frame_from_results`): MediaPipe HandLandmarker detections -> the signer's anatomical left/right hand.
 *
 * 1. Duplicates: two detections whose mean landmark distance (aspect-corrected, image widths) is < 0.03 are the
 *    same hand; keep the higher-score one.
 * 2. Pose available: assign hands to the pose wrists (15 = signer's left, 16 = signer's right) by the minimum total
 *    wrist distance (one-to-one for two hands).
 * 3. No pose: fall back to the handedness label ("as_is": "Left" = signer's left, measured with mediapipe 1.4.0 on
 *    non-mirrored frames); if both hands get the same side, the lower-score one takes the other side.
 * Frames must be the camera's non-mirrored image (the app only mirrors the *display*).
 * Parity with Python: web/test/hands.test.ts on cases written by scripts/make_parity_fixtures.py.
 */

export const DUP_THRESH = 0.03;
export const POSE_L_WRIST = 15;
export const POSE_R_WRIST = 16;
export type Side = "left" | "right";
export type Convention = "as_is" | "mirrored";
export type AssignMethod = "pose" | "handedness" | "none";
export type XY = [number, number];

/** Indices of the hands to keep after dropping near-identical detections (sorted ascending). */
export function dedupeHands(hands: XY[][], scores: number[], imageWh: [number, number], thresh = DUP_THRESH): number[] {
  const h = hands.length;
  if (h < 2) return [...Array(h).keys()];
  const sy = imageWh[1] / imageWh[0];
  const order = [...Array(h).keys()].sort((a, b) => scores[b] - scores[a]); // stable, like Python's sorted
  const keep: number[] = [];
  for (const i of order) {
    let unique = true;
    for (const j of keep) {
      let s = 0;
      for (let k = 0; k < hands[i].length; k++) {
        const dx = hands[i][k][0] - hands[j][k][0];
        const dy = hands[i][k][1] * sy - hands[j][k][1] * sy;
        s += Math.sqrt(dx * dx + dy * dy);
      }
      if (s / hands[i].length < thresh) {
        unique = false;
        break;
      }
    }
    if (unique) keep.push(i);
  }
  return keep.sort((a, b) => a - b);
}

export function labelSide(label: string, convention: Convention = "as_is"): Side {
  let isLeft = String(label).toLowerCase() === "left";
  if (convention === "mirrored") isLeft = !isLeft;
  return isLeft ? "left" : "right";
}

export interface Assignment {
  mapping: Partial<Record<Side, number>>;
  method: AssignMethod;
}

/**
 * Map the signer's anatomical sides to detected-hand indices.
 * handWrists: normalized xy of each hand's wrist (landmark 0); poseWrists: [pose 15, pose 16] xy or null.
 */
export function assignHands(
  handWrists: XY[],
  labels: string[],
  scores: number[],
  poseWrists: [XY, XY] | null,
  imageWh: [number, number],
  convention: Convention = "as_is",
): Assignment {
  const h = handWrists.length;
  if (h === 0) return { mapping: {}, method: "none" };
  if (h > 2) throw new Error("at most 2 hands are supported");
  const sides: Side[] = ["left", "right"];
  if (poseWrists !== null) {
    const [w, hh] = imageWh;
    const cost = (i: number, s: number) => {
      const dx = handWrists[i][0] * w - poseWrists[s][0] * w;
      const dy = handWrists[i][1] * hh - poseWrists[s][1] * hh;
      return Math.sqrt(dx * dx + dy * dy);
    };
    // itertools.permutations(range(2), h) order: (0,), (1,) or (0, 1), (1, 0)
    const perms = h === 1 ? [[0], [1]] : [[0, 1], [1, 0]];
    let best: number[] = perms[0];
    let bestCost = Infinity;
    for (const perm of perms) {
      let c = 0;
      for (let i = 0; i < h; i++) c += cost(i, perm[i]);
      if (c < bestCost) {
        best = perm;
        bestCost = c;
      }
    }
    const mapping: Partial<Record<Side, number>> = {};
    best.forEach((s, i) => (mapping[sides[s]] = i));
    return { mapping, method: "pose" };
  }
  const mapping: Partial<Record<Side, number>> = {};
  const order = [...Array(h).keys()].sort((a, b) => scores[b] - scores[a]);
  for (const i of order) {
    let side = labelSide(labels[i], convention);
    if (mapping[side] !== undefined) side = side === "right" ? "left" : "right";
    mapping[side] = i;
  }
  return { mapping, method: "handedness" };
}

// --- per-frame conversion of MediaPipe results ----------------------------------------------------------------
export interface Point3 {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface HandDetection {
  landmarks: Point3[]; // 21
  label: string; // "Left" | "Right"
  score: number;
}

/** One frame in the data-contract layout (flattened). */
export interface FrameLandmarks {
  pose: Float32Array; // 33*4: x, y, z, visibility
  left: Float32Array; // 21*3
  right: Float32Array; // 21*3
  poseOk: boolean;
  leftOk: boolean;
  rightOk: boolean;
  nHands: number;
  assign: AssignMethod;
}

/** frame_from_results: pose landmarks (33, or null) + hand detections -> anatomical per-frame landmarks. */
export function frameFromResults(
  pose: Point3[] | null,
  hands: HandDetection[],
  imageWh: [number, number],
  convention: Convention = "as_is",
  dupThresh = DUP_THRESH,
): FrameLandmarks {
  const fr: FrameLandmarks = {
    pose: new Float32Array(33 * 4),
    left: new Float32Array(21 * 3),
    right: new Float32Array(21 * 3),
    poseOk: false,
    leftOk: false,
    rightOk: false,
    nHands: 0,
    assign: "none",
  };
  let poseWrists: [XY, XY] | null = null;
  if (pose && pose.length >= 33) {
    for (let j = 0; j < 33; j++) {
      const p = pose[j];
      fr.pose.set([p.x, p.y, p.z, p.visibility ?? 1.0], j * 4);
    }
    fr.poseOk = true;
    const P = fr.pose; // float32 values, like the numpy array in Python
    poseWrists = [
      [P[POSE_L_WRIST * 4], P[POSE_L_WRIST * 4 + 1]],
      [P[POSE_R_WRIST * 4], P[POSE_R_WRIST * 4 + 1]],
    ];
  }
  if (hands.length === 0) return fr;
  const hf = hands.map((h) => Float32Array.from(h.landmarks.flatMap((p) => [p.x, p.y, p.z])));
  const xy: XY[][] = hf.map((a) => [...Array(21).keys()].map((k): XY => [a[k * 3], a[k * 3 + 1]]));
  const keep = dedupeHands(xy, hands.map((h) => h.score), imageWh, dupThresh);
  const { mapping, method } = assignHands(
    keep.map((k) => xy[k][0]),
    keep.map((k) => hands[k].label),
    keep.map((k) => hands[k].score),
    poseWrists,
    imageWh,
    convention,
  );
  for (const side of ["left", "right"] as const) {
    const i = mapping[side];
    if (i === undefined) continue;
    fr[side].set(hf[keep[i]]);
    if (side === "left") fr.leftOk = true;
    else fr.rightOk = true;
  }
  fr.nHands = keep.length;
  fr.assign = method;
  return fr;
}
