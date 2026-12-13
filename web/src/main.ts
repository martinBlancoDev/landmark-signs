/**
 * LandmarkSigns browser demo (local only; deployment pending the user's decision, see docs/browser_demo.md).
 * webcam (or a local video file) -> MediaPipe Pose + Hand landmarks -> anatomical hand assignment (hands.ts)
 * -> features.ts (port of src/features.py) -> onnxruntime-web (WASM) -> top-3 signs.
 * Query parameters: ?delegate=cpu|gpu (MediaPipe, default gpu), ?model=<base url of model.json> (default models/).
 */
import "./style.css";
import { Capture, MIN_FRAMES, framesToSequence, windowStats, type CaptureMode, type TimedFrame } from "./capture";
import { Classifier, labelText } from "./classifier";
import { computeFeatures } from "./features";
import type { FrameLandmarks } from "./hands";
import { Landmarker, type Delegate } from "./landmarker";
import { drawFrame } from "./overlay";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>("video");
const canvas = $<HTMLCanvasElement>("overlay");
const ctx = canvas.getContext("2d")!;
const ui = {
  status: $("status"),
  start: $<HTMLButtonElement>("start"),
  file: $<HTMLInputElement>("file"),
  capture: $<HTMLButtonElement>("capture"),
  rec: $("rec"),
  placeholder: $("placeholder"),
  top: $("top3"),
  windowInfo: $("window-info"),
  fps: $("stat-fps"),
  mpMs: $("stat-mp"),
  featMs: $("stat-feat"),
  inferMs: $("stat-infer"),
  delegate: $("stat-delegate"),
  modelInfo: $("model-info"),
  modelWarn: $("model-warning"),
};

const params = new URLSearchParams(location.search);
const delegate: Delegate = params.get("delegate")?.toLowerCase() === "cpu" ? "CPU" : "GPU";
const modelBase = params.get("model") ?? `${import.meta.env.BASE_URL}models/`;
const wasmBase = `${import.meta.env.BASE_URL}mediapipe`;

let landmarker: Landmarker | null = null;
let classifier: Classifier | null = null;
let running = false;
let lastFrame: FrameLandmarks | null = null;
const stats = { fps: 0, mpMs: 0, featMs: NaN, inferMs: NaN, frames: 0 };
const WINDOW = 30; // rolling window (frames) for the landmark FPS and the MediaPipe time
const recent: { t: number; ms: number }[] = [];

/** Median MediaPipe time (ms) of n back-to-back detections on the current frame (console: await lsDemo.bench()). */
async function bench(n = 30): Promise<{ medianMs: number; delegate?: Delegate; frameWh: number[] }> {
  if (!landmarker || video.readyState < 2) throw new Error("start the camera or a video first");
  const times: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    landmarker.detect(video, t0);
    times.push(performance.now() - t0);
    await new Promise((r) => setTimeout(r, 0));
  }
  times.sort((a, b) => a - b);
  return { medianMs: times[n >> 1], delegate: landmarker.delegate, frameWh: [video.videoWidth, video.videoHeight] };
}

// exposed for debugging / measuring in the browser console
(window as unknown as { lsDemo: unknown }).lsDemo = { stats, bench, get delegate() { return landmarker?.delegate; } };

const capture = new Capture((frames) => void classify(frames));

function setStatus(msg: string, error = false): void {
  ui.status.textContent = msg;
  ui.status.classList.toggle("error", error);
}

function fmt(ms: number): string {
  return Number.isFinite(ms) ? `${ms.toFixed(1)} ms` : "–";
}

function renderStats(): void {
  ui.fps.textContent = stats.fps ? stats.fps.toFixed(1) : "–";
  ui.mpMs.textContent = stats.mpMs ? fmt(stats.mpMs) : "–";
  ui.featMs.textContent = fmt(stats.featMs);
  ui.inferMs.textContent = fmt(stats.inferMs);
  ui.delegate.textContent = landmarker ? `MediaPipe ${landmarker.delegate}, ONNX wasm (1 thread)` : "–";
}

function renderModelInfo(c: Classifier): void {
  const s = c.sidecar;
  const par = s.parity as { random?: { max_abs_diff_probs: number }; synthetic?: { max_abs_diff_probs: number } };
  const parTxt = par?.synthetic ? `ONNX vs PyTorch max |Δp| ${par.synthetic.max_abs_diff_probs.toExponential(1)}` : "";
  ui.modelInfo.textContent =
    `${s.export_name ?? s.model_file}: ${s.dataset ?? "?"}, ${s.labels.length} signs, ` +
    `${String(s.model?.type ?? "?")} (${Number(s.model?.n_params ?? 0).toLocaleString()} params), T=${s.feature_config.T}, ` +
    `D=${s.feature_dim}. ${parTxt}`;
  const synthetic = s.dataset === "synthetic" || s.task === "synthetic";
  ui.modelWarn.hidden = !synthetic;
}

async function init(): Promise<void> {
  setStatus("Loading MediaPipe and the sign model…");
  const [lm, cl] = await Promise.allSettled([Landmarker.create(wasmBase, delegate), Classifier.load(modelBase)]);
  if (lm.status === "fulfilled") landmarker = lm.value;
  if (cl.status === "fulfilled") {
    classifier = cl.value;
    renderModelInfo(classifier);
  }
  const errs = [lm, cl].filter((r): r is PromiseRejectedResult => r.status === "rejected").map((r) => String(r.reason));
  if (errs.length) setStatus(errs.join(" | "), true);
  else setStatus("Ready. Start the camera (or open a video file), then press Space to capture a sign.");
  ui.start.disabled = !landmarker;
  ui.file.disabled = !landmarker;
  renderStats();
}

async function startCamera(): Promise<void> {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    video.classList.add("mirror");
    canvas.classList.add("mirror");
    await startVideo();
  } catch (e) {
    setStatus(`Camera error: ${String(e)}`, true);
  }
}

async function startFile(file: File): Promise<void> {
  if (video.srcObject) (video.srcObject as MediaStream).getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  video.src = URL.createObjectURL(file); // local object URL: the file is not uploaded anywhere
  video.loop = true;
  video.classList.remove("mirror");
  canvas.classList.remove("mirror");
  await startVideo();
}

async function startVideo(): Promise<void> {
  video.muted = true;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  ui.placeholder.hidden = true;
  ui.capture.disabled = false;
  setStatus(
    classifier
      ? "Running. Press Space (or the Capture button) to capture a sign."
      : "Running (landmarks only: no sign model loaded).",
  );
  if (!running) {
    running = true;
    scheduleFrame();
  }
}

function scheduleFrame(): void {
  if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(() => onFrame());
  else requestAnimationFrame(() => onFrame());
}

function onFrame(): void {
  if (!landmarker || video.readyState < 2) {
    scheduleFrame();
    return;
  }
  if (canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const t0 = performance.now();
  try {
    lastFrame = landmarker.detect(video, t0);
  } catch (e) {
    console.error(e);
  }
  const t1 = performance.now();
  recent.push({ t: t0, ms: t1 - t0 });
  if (recent.length > WINDOW) recent.shift();
  if (recent.length > 1) stats.fps = (1000 * (recent.length - 1)) / (recent[recent.length - 1].t - recent[0].t);
  stats.mpMs = recent.reduce((s, r) => s + r.ms, 0) / recent.length;
  stats.frames++;
  drawFrame(ctx, lastFrame);
  if (lastFrame) capture.push(t0, lastFrame);
  updateRec(t0);
  if (stats.frames % 10 === 0) renderStats();
  scheduleFrame();
}

function updateRec(now: number): void {
  ui.rec.hidden = !capture.recording;
  if (capture.recording) {
    const s = (capture.elapsed(now) / 1000).toFixed(1);
    ui.rec.textContent = capture.mode === "fixed" ? `REC ${s} / 2.0 s` : `REC ${s} s (Space to stop)`;
  }
  ui.capture.textContent = capture.recording ? (capture.mode === "manual" ? "Stop (Space)" : "Recording…") : "Capture (Space)";
}

async function classify(frames: TimedFrame[]): Promise<void> {
  const ws = windowStats(frames);
  ui.windowInfo.textContent =
    `${ws.frames} frames, ${ws.seconds.toFixed(1)} s; detected: pose ${(100 * ws.pose).toFixed(0)}%, ` +
    `left hand ${(100 * ws.left).toFixed(0)}%, right hand ${(100 * ws.right).toFixed(0)}%`;
  if (!classifier) {
    ui.top.innerHTML = `<li class="empty">No sign model loaded (see docs/browser_demo.md).</li>`;
    return;
  }
  if (ws.frames < MIN_FRAMES || ws.anyHand === 0) {
    ui.top.innerHTML = `<li class="empty">${ws.frames < MIN_FRAMES ? "Too short" : "No hands detected"}: try again.</li>`;
    return;
  }
  const seq = framesToSequence(frames.map((f) => f.frame), [video.videoWidth, video.videoHeight]);
  const t0 = performance.now();
  const feats = computeFeatures(seq, classifier.config);
  stats.featMs = performance.now() - t0;
  if (!feats.frameMask.some(Boolean)) {
    ui.top.innerHTML = `<li class="empty">No landmarks in the window: try again.</li>`;
    return;
  }
  const pred = await classifier.predict(feats, 3);
  stats.inferMs = pred.ms;
  ui.top.innerHTML = "";
  for (const p of pred.top) {
    const li = document.createElement("li");
    const pct = (100 * p.prob).toFixed(1);
    li.innerHTML = `<span class="label"></span><span class="prob">${pct}%</span><span class="bar"><span style="width:${pct}%"></span></span>`;
    (li.querySelector(".label") as HTMLElement).textContent = labelText(p.label);
    ui.top.appendChild(li);
  }
  renderStats();
}

function toggleCapture(): void {
  if (!running) return;
  capture.toggle(performance.now());
  updateRec(performance.now());
}

ui.start.addEventListener("click", () => void startCamera());
ui.file.addEventListener("change", () => {
  const f = ui.file.files?.[0];
  if (f) void startFile(f);
});
ui.capture.addEventListener("click", toggleCapture);
document.querySelectorAll<HTMLInputElement>('input[name="mode"]').forEach((r) =>
  r.addEventListener("change", () => {
    if (r.checked && !capture.recording) capture.mode = r.value as CaptureMode;
  }),
);
window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat) return;
  const el = e.target;
  if (el instanceof HTMLInputElement && !["radio", "checkbox", "button"].includes(el.type)) return;
  if (el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) return;
  e.preventDefault();
  toggleCapture();
});

void init();
