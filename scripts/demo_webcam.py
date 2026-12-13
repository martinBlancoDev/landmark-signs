"""Local webcam demo: webcam (or a video file) -> MediaPipe Tasks Pose + Hand landmarkers (VIDEO mode) -> the training
feature code (landmark_signs.features) -> a trained checkpoint (PyTorch, CPU) -> overlay with the skeleton (upper-body
pose + hands, never the face), the top-3 signs, landmark FPS and inference ms.

    uv run python scripts/demo_webcam.py                                  # newest checkpoint under <checkpoints_root>/final
    uv run python scripts/demo_webcam.py --checkpoint C:/data/checkpoints/final/final_lsa64/gru_seed0.pt
    uv run python scripts/demo_webcam.py --fixed-window 2.0               # Space records a fixed 2 s window
    uv run python scripts/demo_webcam.py --record demo.mp4                # save the annotated window (-> scripts/make_gif.py)
    uv run python scripts/demo_webcam.py --video clip.mp4 --headless      # replay a file as if it were the webcam

Keys: Space = start / stop a sign (with --fixed-window: start; the window stops by itself), Q or Esc = quit.
The prediction stays on screen for --hold seconds (default 3).

Video files (--video): by default the whole file is one capture (as if Space were pressed at the first and the last
frame); with --fixed-window the file is cut into back-to-back windows. Every frame is processed and timestamped
i / fps (deterministic); --realtime paces the file to the wall clock and skips frames like a live camera.
Headless webcam: back-to-back fixed windows (default 2 s), predictions printed.

Domain check: after each prediction the window's hand-detection rates, duration and standardized feature
magnitudes are compared with the training set (landmark_signs.live.domain_check); differences are logged as
warnings and shown as a badge. See docs/demo.md.
Performance: --width (MediaPipe input width, default 640), --threads (MediaPipe CPU threads per model, default 2),
--parallel / --no-parallel (pose and hand models concurrently, default on). The run summary reports landmark FPS and
inference ms.
"""
from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")       # quieter MediaPipe C++ logging (before mediapipe is imported)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from landmark_signs.features import compute_features, feature_layout  # noqa: E402
from landmark_signs.live import (  # noqa: E402
    CaptureController,
    DomainResult,
    FpsCounter,
    Hud,
    Meter,
    ParallelTasksLandmarker,
    class_display_names,
    domain_check,
    draw_hud,
    draw_skeleton,
    frames_to_sequence,
    reference_from_checkpoint,
    topk,
    window_stats,
)
from landmark_signs.mp_extract import TasksLandmarker, source_tag  # noqa: E402
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402
from landmark_signs.train import load_checkpoint, predict_scores  # noqa: E402

log = logging.getLogger("landmark_signs.demo")
NAN = float("nan")
WINDOW = "LandmarkSigns demo"


# ======================================================================================================= sources ==
class VideoFileSource:
    """Replays a video file as if it were the webcam (frame time = index / fps)."""

    def __init__(self, path: str | Path, realtime: bool = False) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.realtime = realtime
        self.i = -1
        self.skipped = 0
        self.t0: float | None = None
        self.name = Path(path).name

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self.realtime:  # skip the frames a live camera would have delivered while we were busy
            if self.t0 is None:
                self.t0 = time.perf_counter()
            target = int((time.perf_counter() - self.t0) * self.fps)
            while self.i + 1 < target:
                if not self.cap.grab():
                    return False, None, NAN
                self.i += 1
                self.skipped += 1
            wait = (self.i + 1) / self.fps - (time.perf_counter() - self.t0)
            if wait > 0:
                time.sleep(wait)
        ok, frame = self.cap.read()
        if not ok:
            return False, None, NAN
        self.i += 1
        return True, frame, self.i / self.fps

    def close(self) -> None:
        self.cap.release()


class CameraSource:
    """OpenCV webcam; a background thread keeps only the newest frame, so a slow loop never reads stale frames."""

    def __init__(self, index: int, backend: str = "auto", size: tuple[int, int] | None = None) -> None:
        api = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[backend]
        self.cap = cv2.VideoCapture(index, api)
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open webcam {index} (try --camera 1 or --backend dshow)")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.name = f"webcam {index}"
        self.skipped = 0
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = NAN
        self._seq = self._last = 0
        self._failed = self._stop = False
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            t = time.perf_counter() - self._t0
            with self._cond:
                if not ok:
                    self._failed = True
                    self._cond.notify_all()
                    return
                self._frame, self._t = frame, t
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 5.0) -> tuple[bool, np.ndarray | None, float]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._last or self._failed, timeout)
            if self._seq <= self._last:
                return False, None, NAN
            self.skipped += self._seq - self._last - 1
            self._last = self._seq
            return True, self._frame, self._t

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.0)
        self.cap.release()


# ===================================================================================================== predictor ==
@dataclass
class Prediction:
    top: list[tuple[int, str, float]]
    feat_ms: float
    model_ms: float
    stats: dict[str, float]
    domain: DomainResult
    n_frames: int
    t_start: float
    t_end: float
    reason: str

    @property
    def infer_ms(self) -> float:
        return self.feat_ms + self.model_ms

    def to_dict(self) -> dict[str, Any]:
        return {"t_start": round(self.t_start, 3), "t_end": round(self.t_end, 3), "n_frames": self.n_frames,
                "reason": self.reason, "top": [{"idx": i, "name": n, "p": round(p, 4)} for i, n, p in self.top],
                "feat_ms": round(self.feat_ms, 3), "model_ms": round(self.model_ms, 3),
                "stats": {k: (round(v, 4) if math.isfinite(v) else None) for k, v in self.stats.items()},
                "domain_ok": self.domain.ok, "domain_flags": [m for _, m in self.domain.flags],
                "domain_z": {k: round(v, 2) for k, v in self.domain.z.items()}}


class Predictor:
    """Checkpoint + the training feature code. `__call__` runs the three steps of `train.predict_sequence`
    (compute_features -> Standardizer -> predict_scores) and keeps the standardized features for the domain check."""

    def __init__(self, ckpt: str | Path, lang: str = "both", torch_threads: int = 1) -> None:
        torch.set_num_threads(max(1, int(torch_threads)))
        self.path = Path(ckpt)
        self.model, self.fcfg, self.std, self.meta = load_checkpoint(self.path)
        self.layout = feature_layout(self.fcfg)
        self.names, self.names_source = class_display_names(self.meta, lang)
        self.ref = reference_from_checkpoint(self.meta)
        mtype = (self.meta.get("model_cfg") or {}).get("type", "?")
        self.title = f"{self.meta.get('experiment') or self.meta.get('task', '?')} {mtype.upper()}, " \
                     f"{len(self.names)} signs"
        T, D = self.fcfg.T, self.layout.dim
        predict_scores(self.model, np.zeros((1, T, D), np.float32), np.ones((1, T), bool))  # warm-up

    def __call__(self, seq: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
        t0 = time.perf_counter()
        X, M = compute_features(seq, self.fcfg)
        t1 = time.perf_counter()
        Z = self.std.transform(X[None])
        probs = predict_scores(self.model, Z, M[None])[0]
        t2 = time.perf_counter()
        return probs, Z[0], (t1 - t0) * 1000, (t2 - t1) * 1000

    def predict_capture(self, cap, image_wh: tuple[int, int], k: int = 3, z_thresh: float = 3.0) -> Prediction:
        seq = frames_to_sequence(cap.frames, image_wh, cap.fps(), {"source": source_tag()})
        probs, Z, feat_ms, model_ms = self(seq)
        stats = window_stats(seq, Z, self.layout)
        dom = domain_check(stats, self.ref, z_thresh=z_thresh)
        return Prediction(topk(probs, self.names, k), feat_ms, model_ms, stats, dom, cap.n, cap.t_start, cap.t_end,
                          cap.reason)


# ====================================================================================================== recorder ==
class Recorder:
    """Writes the annotated frames to an MP4 (mp4v). Without a known fps, the first ~2 s are buffered to measure
    the loop rate, so playback speed matches real time."""

    def __init__(self, path: str | Path, fps: float | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.writer: cv2.VideoWriter | None = None
        self.buf: list[np.ndarray] = []
        self.times: list[float] = []
        self.n = 0

    def _open(self, size: tuple[int, int]) -> None:
        if not self.fps:
            dt = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
            self.fps = (len(self.times) - 1) / dt if dt > 0 else 15.0
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), float(self.fps), size)
        if not self.writer.isOpened():
            raise SystemExit(f"cannot write {self.path}")
        for f in self.buf:
            self.writer.write(f)
            self.n += 1
        self.buf = []

    def write(self, img: np.ndarray, t: float) -> None:
        if self.writer is None:
            self.buf.append(img.copy())
            self.times.append(t)
            if self.fps or (len(self.buf) >= 10 and self.times[-1] - self.times[0] >= 2.0):
                self._open((img.shape[1], img.shape[0]))
            return
        self.writer.write(img)
        self.n += 1

    def close(self) -> None:
        if self.writer is None and self.buf:
            self._open((self.buf[0].shape[1], self.buf[0].shape[0]))
        if self.writer is not None:
            self.writer.release()


# ========================================================================================================== main ==
def newest_final_checkpoint() -> Path:
    root = get_path("checkpoints_root") / "final"
    cands = sorted(root.rglob("*.pt"), key=lambda p: p.stat().st_mtime) if root.exists() else []
    if not cands:
        raise SystemExit(f"no checkpoint under {root}; train one with scripts/train_final.py or pass --checkpoint")
    return cands[-1]


def _inside(path: str | Path, key: str) -> bool:
    try:
        Path(path).resolve().relative_to(get_path(key).resolve())
        return True
    except (ValueError, KeyError, OSError):
        return False


def _setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)  # predictions are printed; warnings (domain shift) also go to the console
    log.setLevel(logging.INFO)
    log.handlers[:] = [fh, sh]
    log.propagate = False


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("input")
    src.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    src.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto", help="OpenCV webcam backend")
    src.add_argument("--cam-size", default=None, metavar="WxH", help="request a webcam resolution, e.g. 1280x720")
    src.add_argument("--video", default=None, help="replay this file as if it were the webcam")
    src.add_argument("--realtime", action="store_true", help="--video: pace to the wall clock and skip frames")
    src.add_argument("--input-mirrored", action="store_true",
                     help="the camera already delivers a selfie (mirrored) image; it is flipped back for MediaPipe")
    src.add_argument("--max-seconds", type=float, default=None, help="stop after this many seconds of input")
    cap = ap.add_argument_group("capture")
    cap.add_argument("--fixed-window", default=None, metavar="SECONDS|auto",
                     help="fixed capture window instead of Space start/stop ('auto' = median training clip length)")
    cap.add_argument("--continuous", action="store_true", help="back-to-back fixed windows (implied for --video "
                     "with --fixed-window and for --headless webcam)")
    cap.add_argument("--hold", type=float, default=3.0, help="seconds the prediction stays on screen")
    cap.add_argument("--min-frames", type=int, default=8, help="shorter captures are not classified")
    cap.add_argument("--max-duration", type=float, default=10.0, help="Space mode: a capture stops by itself after this")
    mod = ap.add_argument_group("model")
    mod.add_argument("--checkpoint", default=None, help="default: newest .pt under <checkpoints_root>/final")
    mod.add_argument("--topk", type=int, default=3)
    mod.add_argument("--lang", choices=("es", "en", "both"), default="both", help="gloss language")
    mod.add_argument("--torch-threads", type=int, default=1)
    mod.add_argument("--z-thresh", type=float, default=3.0, help="domain check: |z| above this is flagged")
    perf = ap.add_argument_group("performance")
    perf.add_argument("--width", type=int, default=640, help="MediaPipe input width in px (0 = full resolution)")
    perf.add_argument("--threads", type=int, default=2, help="MediaPipe CPU threads per model (0 = MediaPipe default)")
    perf.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=True,
                      help="run the pose and hand models concurrently in two threads (default on; measured faster "
                           "on the i5-1135G7, see docs/demo.md)")
    perf.add_argument("--pose-variant", choices=("lite", "full", "heavy"), default="full",
                      help="pose model (training landmarks for LSA64 used 'full'; 'lite' is downloaded on first use)")
    out = ap.add_argument_group("output")
    out.add_argument("--headless", action="store_true", help="no window: print predictions and timings")
    out.add_argument("--record", default=None, help="save the annotated window to this .mp4")
    out.add_argument("--record-fps", type=float, default=None, help="default: the video's fps / measured loop fps")
    out.add_argument("--display-width", type=int, default=960, help="width of the shown/recorded window")
    mg = out.add_mutually_exclusive_group()
    mg.add_argument("--mirror-display", dest="mirror_display", action="store_true", default=None,
                    help="show a selfie (mirrored) view (default for the webcam)")
    mg.add_argument("--no-mirror-display", dest="mirror_display", action="store_false")
    out.add_argument("--json", default=None, help="write predictions + run summary to this JSON file")
    out.add_argument("--log", default=str(REPO_ROOT / "logs" / "demo_webcam.log"))
    return ap.parse_args(argv)


def resolve_fixed_window(value: str | None, pred: Predictor) -> float | None:
    if value is None:
        return None
    if str(value).lower() == "auto":
        if pred.ref is not None and math.isfinite(pred.ref.q50.get("duration_s", NAN)):
            return round(pred.ref.q50["duration_s"], 2)
        log.warning("--fixed-window auto: the checkpoint has no training durations; using 2.0 s")
        return 2.0
    return float(value)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    a = parse_args(argv)
    _setup_logging(Path(a.log))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.record and a.video and _inside(a.video, "lsu_ds_root"):
        raise SystemExit("refusing --record on an LSU-DS video: the license forbids showing LSU-DS signers "
                         "(docs/lsu_license_notes.md); record yourself with the webcam instead")

    ckpt = Path(a.checkpoint) if a.checkpoint else newest_final_checkpoint()
    pred = Predictor(ckpt, a.lang, a.torch_threads)
    fixed = resolve_fixed_window(a.fixed_window, pred)
    if a.continuous and fixed is None:
        fixed = 2.0
        print("--continuous without --fixed-window: using 2.0 s windows", flush=True)
    is_video = a.video is not None
    continuous = a.continuous or (fixed is not None and (is_video or a.headless))
    if a.headless and not is_video and fixed is None:
        fixed, continuous = 2.0, True
        print("headless webcam: no keyboard, using back-to-back 2.0 s windows", flush=True)
    whole_file = is_video and fixed is None
    ctrl = CaptureController(fixed, a.hold, a.min_frames, a.max_duration if not whole_file else 1e9, continuous)

    size = tuple(int(v) for v in a.cam_size.lower().split("x")) if a.cam_size else None
    source = VideoFileSource(a.video, a.realtime) if is_video else CameraSource(a.camera, a.backend, size)
    mirror_display = a.mirror_display if a.mirror_display is not None else (not is_video and not a.input_mirrored)
    draw_mirror = bool(mirror_display) != bool(a.input_mirrored)
    lm_cls = ParallelTasksLandmarker if a.parallel else TasksLandmarker
    lm = lm_cls(pose_variant=a.pose_variant, running_mode="video", cpu_num_threads=a.threads or None,
                max_width=a.width or None, mirrored=a.input_mirrored)
    recorder = Recorder(a.record, a.record_fps or (source.fps if is_video and not a.realtime else None)) \
        if a.record else None

    settings = {"checkpoint": str(ckpt), "source": source.name, "source_fps": round(source.fps, 3),
                "source_size": list(source.size), "width": a.width, "threads": a.threads, "parallel": a.parallel,
                "pose_variant": a.pose_variant, "mediapipe": source_tag(), "fixed_window": fixed,
                "continuous": continuous, "whole_file": whole_file, "hold": a.hold, "realtime": a.realtime,
                "torch_threads": a.torch_threads, "labels_from": pred.names_source,
                "domain_reference": pred.ref.source if pred.ref else "standardizer-only"}
    print(f"checkpoint {ckpt} | {pred.title} | labels from {pred.names_source} | domain reference: "
          f"{settings['domain_reference']}", flush=True)
    print(f"input {source.name} {source.size[0]}x{source.size[1]} @ {source.fps:.1f} fps | MediaPipe {a.pose_variant} "
          f"pose + hands, width {a.width or 'full'}, threads {a.threads or 'default'}"
          f"{', parallel' if a.parallel else ''} | capture: "
          f"{'whole file' if whole_file else (f'{fixed:.2f} s windows' if fixed else 'Space start/stop')}", flush=True)
    log.info("start %s", json.dumps(settings))

    lm_meter, feat_meter, model_meter, infer_meter = Meter(), Meter(), Meter(), Meter()
    loop_fps = FpsCounter()
    preds: list[Prediction] = []
    hud = Hud(title=pred.title, help=("Space: start (fixed window)" if fixed else "Space: start/stop a sign")
              + "   Q: quit")
    image_wh = source.size
    last_ts, t, n_frames = -1, 0.0, 0
    last_domain: DomainResult | None = None
    msg_until = -1.0
    wall0 = time.perf_counter()

    def handle(capture) -> None:
        nonlocal last_domain, msg_until
        if capture is None:
            return
        if not capture.ok:
            hud.message = f"too short ({capture.n} frames), not classified"
            msg_until = capture.t_end + a.hold
            ctrl.show(None, capture.t_end)
            log.info("capture %.2f-%.2f s too short (%d frames)", capture.t_start, capture.t_end, capture.n)
            return
        p = pred.predict_capture(capture, image_wh, a.topk, a.z_thresh)
        preds.append(p)
        feat_meter.add(p.feat_ms)
        model_meter.add(p.model_ms)
        infer_meter.add(p.infer_ms)
        last_domain = p.domain
        hud.message, msg_until = "", -1.0
        ctrl.show(p, capture.t_end)
        s = p.stats
        tops = " | ".join(f"{n} {pr:.2f}" for _, n, pr in p.top)
        line = (f"[pred {len(preds)}] {p.t_start:6.2f}-{p.t_end:6.2f} s ({p.n_frames} frames, {p.reason}) "
                f"top-{len(p.top)}: {tops} | features {p.feat_ms:.1f} ms + model {p.model_ms:.1f} ms | hands L "
                f"{s['rate_left']:.0%} R {s['rate_right']:.0%} | {p.domain.badge}")
        print(line, flush=True)
        log.info(line)
        for _, msg in p.domain.flags:
            log.warning("domain check: %s", msg)

    try:
        if not a.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        while True:
            ok, frame, t_src = source.read()
            if not ok:
                break
            if a.max_seconds is not None and t_src > a.max_seconds:
                break
            t = float(t_src)
            ts = max(int(round(t * 1000)), last_ts + 1)
            last_ts = ts
            t0 = time.perf_counter()
            fr = lm.process(frame, ts)
            lm_meter.add((time.perf_counter() - t0) * 1000)
            image_wh = tuple(fr.get("proc_wh", image_wh))
            n_frames += 1
            if (whole_file or continuous) and n_frames == 1:  # no key press needed: start at the first frame
                ctrl.press(t)
            handle(ctrl.add(t, fr))
            loop_fps.tick()

            key = -1
            if not a.headless or recorder:
                disp = frame
                if disp.shape[1] > a.display_width > 0:
                    disp = cv2.resize(disp, (a.display_width, int(round(disp.shape[0] * a.display_width
                                                                          / disp.shape[1]))), interpolation=cv2.INTER_AREA)
                else:
                    disp = disp.copy()
                if mirror_display:
                    disp = cv2.flip(disp, 1)
                draw_skeleton(disp, fr, mirror=draw_mirror)
                shown = ctrl.visible(t)
                hud.status, hud.recording = ctrl.status(t), ctrl.recording
                hud.progress = ctrl.elapsed(t) / fixed if (fixed and ctrl.recording) else None
                hud.lm_fps, hud.lm_ms, hud.loop_fps = lm_meter.per_second, lm_meter.ms, loop_fps.fps
                hud.infer_ms = preds[-1].infer_ms if preds else NAN
                hud.left_ok, hud.right_ok = bool(fr["left_ok"]), bool(fr["right_ok"])
                hud.top = [(n, p) for _, n, p in shown.top] if isinstance(shown, Prediction) else None
                if t >= msg_until:
                    hud.message = ""
                hud.domain_ok = None if last_domain is None else last_domain.ok
                hud.domain_text = "" if last_domain is None or last_domain.ok else last_domain.flags[0][1]
                draw_hud(disp, hud)
                if recorder:
                    recorder.write(disp, t if is_video and not a.realtime else time.perf_counter() - wall0)
                if not a.headless:
                    cv2.imshow(WINDOW, disp)
                    key = cv2.waitKey(1) & 0xFF
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == 32:
                handle(ctrl.press(t))
        handle(ctrl.flush(t))
    finally:
        wall = time.perf_counter() - wall0
        source.close()
        lm.close()
        if recorder:
            recorder.close()
        if not a.headless:
            cv2.destroyAllWindows()

    summary = {
        "settings": settings, "frames": n_frames, "wall_s": round(wall, 2),
        "loop_fps": round(n_frames / wall, 2) if wall > 0 else NAN, "skipped_frames": source.skipped,
        "landmarks": lm_meter.summary(), "features": feat_meter.summary(), "model": model_meter.summary(),
        "inference": infer_meter.summary(), "domain_warnings": sum(not p.domain.ok for p in preds),
        "predictions": [p.to_dict() for p in preds],
        "record": {"path": str(recorder.path), "frames": recorder.n, "fps": recorder.fps} if recorder else None,
    }
    lms, inf = summary["landmarks"], summary["inference"]
    msg = (f"summary: {n_frames} frames in {wall:.1f} s (loop {summary['loop_fps']:.1f} FPS"
           f"{f', {source.skipped} skipped' if source.skipped else ''}) | landmarks median {lms['median_ms']:.1f} ms "
           f"(p90 {lms['p90_ms']:.1f}) = {lms['per_second']:.1f} FPS | inference median {inf['median_ms']:.1f} ms "
           f"over {inf['n']} predictions | domain warnings {summary['domain_warnings']}")
    print(msg, flush=True)
    log.info(msg)
    if recorder:
        print(f"recorded {recorder.n} frames at {recorder.fps:.1f} fps -> {recorder.path}", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
