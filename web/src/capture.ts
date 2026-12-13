/**
 * Capture of one sign: frames recorded between two Space presses ("manual") or during a fixed 2 s window
 * ("fixed"), then turned into a contract-format sequence for computeFeatures. Like the Python webcam demo, the
 * normalization statistics are computed inside the captured window only.
 */
import type { LandmarkSequence } from "./features";
import type { FrameLandmarks } from "./hands";

export type CaptureMode = "manual" | "fixed";
export const FIXED_WINDOW_MS = 2000;
export const MIN_FRAMES = 8; // fewer frames than this: no prediction

export interface TimedFrame {
  t: number; // ms
  frame: FrameLandmarks;
}

/** Stack per-frame landmarks into a LandmarkSequence (face absent: F = 0, like the Tasks extractor). */
export function framesToSequence(frames: FrameLandmarks[], imageWh: [number, number]): LandmarkSequence {
  const n = frames.length;
  const pose = new Float32Array(n * 33 * 4);
  const left = new Float32Array(n * 21 * 3);
  const right = new Float32Array(n * 21 * 3);
  const poseMask = new Uint8Array(n);
  const leftMask = new Uint8Array(n);
  const rightMask = new Uint8Array(n);
  frames.forEach((f, i) => {
    if (f.poseOk) {
      pose.set(f.pose, i * 33 * 4);
      poseMask[i] = 1;
    }
    if (f.leftOk) {
      left.set(f.left, i * 63);
      leftMask[i] = 1;
    }
    if (f.rightOk) {
      right.set(f.right, i * 63);
      rightMask[i] = 1;
    }
  });
  return { n, pose, left, right, poseMask, leftMask, rightMask, faceCount: 0, imageWh };
}

export interface WindowStats {
  frames: number;
  seconds: number;
  pose: number; // fraction of frames with a pose
  left: number;
  right: number;
  anyHand: number;
}

export function windowStats(frames: TimedFrame[]): WindowStats {
  const n = frames.length;
  const frac = (k: (f: FrameLandmarks) => boolean) => (n ? frames.filter((f) => k(f.frame)).length / n : 0);
  return {
    frames: n,
    seconds: n > 1 ? (frames[n - 1].t - frames[0].t) / 1000 : 0,
    pose: frac((f) => f.poseOk),
    left: frac((f) => f.leftOk),
    right: frac((f) => f.rightOk),
    anyHand: frac((f) => f.leftOk || f.rightOk),
  };
}

/** Recording state machine. `toggle()` on Space; `push()` on every processed frame; `onDone` gets the frames. */
export class Capture {
  mode: CaptureMode = "manual";
  private frames: TimedFrame[] = [];
  private startT = 0;
  recording = false;

  constructor(private readonly onDone: (frames: TimedFrame[]) => void) {}

  toggle(now: number): void {
    if (this.recording) {
      if (this.mode === "manual") this.stop();
      return; // fixed mode stops by itself
    }
    this.frames = [];
    this.startT = now;
    this.recording = true;
  }

  push(t: number, frame: FrameLandmarks): void {
    if (!this.recording) return;
    this.frames.push({ t, frame });
    if (this.mode === "fixed" && t - this.startT >= FIXED_WINDOW_MS) this.stop();
  }

  /** Elapsed recording time (ms) for the UI. */
  elapsed(now: number): number {
    return this.recording ? now - this.startT : 0;
  }

  get count(): number {
    return this.frames.length;
  }

  private stop(): void {
    this.recording = false;
    const frames = this.frames;
    this.frames = [];
    this.onDone(frames);
  }
}
