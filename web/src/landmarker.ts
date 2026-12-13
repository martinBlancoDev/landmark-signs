/**
 * MediaPipe Tasks in the browser: PoseLandmarker (full) + HandLandmarker in VIDEO mode, the same `.task` models
 * (same Google storage URLs) and the same confidence thresholds as src/mp_extract.py. The WASM runtime of
 * @mediapipe/tasks-vision is served from this origin (copied to public/mediapipe/ by scripts/copy-wasm.mjs);
 * the two .task models are downloaded from Google's storage at runtime. Video frames never leave the device.
 */
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { frameFromResults, type FrameLandmarks, type HandDetection } from "./hands";

const GCS = "https://storage.googleapis.com/mediapipe-models";
// Same URLs as MODEL_URLS in src/mp_extract.py ("full" pose variant = the one used for LSA64 extraction).
export const MODEL_URLS = {
  pose: `${GCS}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`,
  hand: `${GCS}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`,
};
const CONF = 0.5; // min detection / presence / tracking confidence, as in TasksLandmarker

export type Delegate = "CPU" | "GPU";

export class Landmarker {
  private lastTs = -1;

  private constructor(
    private readonly pose: PoseLandmarker,
    private readonly hand: HandLandmarker,
    readonly delegate: Delegate,
  ) {}

  static async create(wasmBase: string, delegate: Delegate = "GPU"): Promise<Landmarker> {
    const fileset = await FilesetResolver.forVisionTasks(wasmBase);
    const make = (d: Delegate) =>
      Promise.all([
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.pose, delegate: d },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: CONF,
          minPosePresenceConfidence: CONF,
          minTrackingConfidence: CONF,
          outputSegmentationMasks: false,
        }),
        HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URLS.hand, delegate: d },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: CONF,
          minHandPresenceConfidence: CONF,
          minTrackingConfidence: CONF,
        }),
      ]);
    try {
      const [p, h] = await make(delegate);
      return new Landmarker(p, h, delegate);
    } catch (e) {
      if (delegate === "CPU") throw e;
      console.warn("GPU delegate failed, falling back to CPU", e);
      const [p, h] = await make("CPU");
      return new Landmarker(p, h, "CPU");
    }
  }

  /** Run both models on the current (non-mirrored) frame; timestamps are made strictly increasing. */
  detect(source: HTMLVideoElement, timestampMs: number): FrameLandmarks {
    const ts = Math.max(Math.round(timestampMs), this.lastTs + 1);
    this.lastTs = ts;
    const pr = this.pose.detectForVideo(source, ts);
    const hr = this.hand.detectForVideo(source, ts);
    const imageWh: [number, number] = [source.videoWidth, source.videoHeight];
    const handed = hr.handedness ?? hr.handednesses ?? [];
    const hands: HandDetection[] = hr.landmarks.map((lm, i) => ({
      landmarks: lm,
      label: handed[i]?.[0]?.categoryName ?? "",
      score: handed[i]?.[0]?.score ?? 0,
    }));
    return frameFromResults(pr.landmarks[0] ?? null, hands, imageWh);
  }

  close(): void {
    this.pose.close();
    this.hand.close();
  }
}
