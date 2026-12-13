/** Skeleton overlay: upper-body pose + both hands, coloured by the signer's anatomical side. No face mesh. */
import type { FrameLandmarks } from "./hands";

const POSE_EDGES: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
];
const HAND_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

export const COLORS = { left: "#f59e0b", right: "#38bdf8", pose: "rgba(255,255,255,0.85)" };

function drawPart(
  ctx: CanvasRenderingContext2D,
  pts: Float32Array,
  stride: number,
  edges: [number, number][],
  color: string,
  w: number,
  h: number,
  radius: number,
  only?: Set<number>,
): void {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = Math.max(2, w / 320);
  ctx.beginPath();
  for (const [a, b] of edges) {
    ctx.moveTo(pts[a * stride] * w, pts[a * stride + 1] * h);
    ctx.lineTo(pts[b * stride] * w, pts[b * stride + 1] * h);
  }
  ctx.stroke();
  const n = pts.length / stride;
  for (let j = 0; j < n; j++) {
    if (only && !only.has(j)) continue;
    ctx.beginPath();
    ctx.arc(pts[j * stride] * w, pts[j * stride + 1] * h, radius, 0, 2 * Math.PI);
    ctx.fill();
  }
}

const POSE_POINTS = new Set([11, 12, 13, 14, 15, 16, 23, 24]);

export function drawFrame(ctx: CanvasRenderingContext2D, fr: FrameLandmarks | null): void {
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  if (!fr) return;
  const r = Math.max(2, w / 300);
  if (fr.poseOk) drawPart(ctx, fr.pose, 4, POSE_EDGES, COLORS.pose, w, h, r, POSE_POINTS);
  if (fr.leftOk) drawPart(ctx, fr.left, 3, HAND_EDGES, COLORS.left, w, h, r * 0.8);
  if (fr.rightOk) drawPart(ctx, fr.right, 3, HAND_EDGES, COLORS.right, w, h, r * 0.8);
}
