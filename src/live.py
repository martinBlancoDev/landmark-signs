"""Live-inference helpers for the local webcam demo (`scripts/demo_webcam.py`), unit-tested without a webcam.

The demo never re-implements the feature pipeline. A capture window (a list of per-frame dicts from
`mp_extract.TasksLandmarker.process`) becomes a data-contract sequence with `mp_extract.stack_frames` +
`features.make_sequence`, then `features.compute_features` (the training code) and the checkpoint's `Standardizer`
are applied, exactly as `train.predict_sequence` does.

Contents
- `CaptureController`: the Space-toggle / fixed-window capture state machine + "show the prediction for 3 s" timer.
- `frames_to_sequence`: capture frames -> contract sequence dict.
- labels: `class_display_names` (gloss names from the checkpoint or configs/labels_<task>.yaml), `topk`, `ascii_text`.
- domain check: `window_stats` (hand-detection rates, window duration, mean |z| of the standardized features),
  `domain_reference` (the same statistics aggregated over the training sequences, stored in the checkpoint by
  scripts/train_final.py) and `domain_check` (z-score of the live window against that reference).
- timing: `Meter` (rolling + whole-run duration statistics), `FpsCounter`.
- overlay: `skeleton_geometry` / `draw_skeleton` (upper-body pose + hands, never face points) and `draw_hud`.
- `ParallelTasksLandmarker`: TasksLandmarker whose pose and hand models run concurrently in two threads.
"""
from __future__ import annotations

import math
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from landmark_signs.features import FeatureLayout, make_sequence
from landmark_signs.mp_extract import TasksLandmarker, frame_from_results, stack_frames, to_model_input

NAN = float("nan")


# =============================================================================================== capture control ==
@dataclass
class Capture:
    """Frames of one capture window. `ok` = enough frames to classify."""

    frames: list[dict]
    times: list[float]
    t_start: float
    t_end: float
    reason: str                      # "key" | "fixed" | "max" | "eos"
    min_frames: int = 1

    @property
    def n(self) -> int:
        return len(self.frames)

    @property
    def ok(self) -> bool:
        return self.n >= self.min_frames

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start

    def fps(self, default: float = 25.0) -> float:
        """Frame rate measured from the frame times (default if fewer than 2 frames)."""
        if len(self.times) < 2 or self.times[-1] <= self.times[0]:
            return default
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])


class CaptureController:
    """Space-toggle / fixed-window capture of landmark frames, plus the "show the prediction for `hold` s" timer.

    Times are seconds on one monotonic clock (webcam capture time, or video time i / fps for a file).
    - Toggle mode (fixed_window=None): `press()` starts a capture, the next `press()` stops it ("key"). A capture
      that reaches `max_duration` stops by itself ("max").
    - Fixed mode: `press()` starts a window that stops by itself after `fixed_window` seconds ("fixed"); a second
      press stops it early ("key").
    - Continuous (fixed mode only): when a window ends by itself the next one starts at once (headless webcam, video
      replay). A key press stops the loop; the next press restarts it.
    A frame with time t belongs to the window [t_start, t_start + W): the first frame at or after the end closes
    the window (and, when continuous, is the first frame of the next one). `flush()` closes an open capture at the
    end of a stream ("eos"). Finished captures are returned by `press`/`add`/`flush`; captures with fewer than
    `min_frames` frames are returned too, with `ok == False`, so the caller can say "too short".
    """

    def __init__(self, fixed_window: float | None = None, hold: float = 3.0, min_frames: int = 8,
                 max_duration: float = 10.0, continuous: bool = False) -> None:
        if fixed_window is not None and fixed_window <= 0:
            raise ValueError("fixed_window must be > 0 seconds")
        if continuous and fixed_window is None:
            raise ValueError("continuous capture needs a fixed window")
        if max_duration <= 0 or hold < 0:
            raise ValueError("max_duration must be > 0 and hold >= 0")
        self.fixed_window = fixed_window
        self.hold = float(hold)
        self.min_frames = int(min_frames)
        self.max_duration = float(max_duration)
        self.continuous = bool(continuous)
        self._recording = False
        self._frames: list[dict] = []
        self._times: list[float] = []
        self._t_start = NAN
        self._shown: tuple[Any, float] | None = None

    # --- capture ---------------------------------------------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def limit(self) -> float:
        return self.fixed_window if self.fixed_window is not None else self.max_duration

    def elapsed(self, t: float) -> float:
        return t - self._t_start if self._recording else 0.0

    def _start(self, t: float) -> None:
        self._recording, self._frames, self._times, self._t_start = True, [], [], float(t)

    def _finish(self, t: float, reason: str) -> Capture:
        cap = Capture(self._frames, self._times, self._t_start, float(t), reason, self.min_frames)
        self._recording, self._frames, self._times, self._t_start = False, [], [], NAN
        return cap

    def press(self, t: float) -> Capture | None:
        """Space key: start a capture, or stop the running one (returned)."""
        if self._recording:
            return self._finish(t, "key")
        self._start(t)
        return None

    def add(self, t: float, frame: dict) -> Capture | None:
        """Feed one processed frame; returns a capture if this frame closed one (fixed window / max duration)."""
        if not self._recording:
            return None
        done = None
        if t >= self._t_start + self.limit - 1e-9:
            done = self._finish(self._t_start + self.limit, "fixed" if self.fixed_window is not None else "max")
            if not self.continuous:
                return done
            self._start(done.t_end)
        self._frames.append(frame)
        self._times.append(float(t))
        return done

    def flush(self, t: float) -> Capture | None:
        """End of stream: close an open capture."""
        return self._finish(t, "eos") if self._recording else None

    # --- prediction display ------------------------------------------------------------------------------------
    def show(self, result: Any, t: float) -> None:
        self._shown = (result, float(t))

    def visible(self, t: float) -> Any | None:
        """The last shown result while it is younger than `hold` seconds, else None."""
        if self._shown is None:
            return None
        result, t0 = self._shown
        return result if t - t0 < self.hold else None

    def status(self, t: float) -> str:
        if self._recording:
            el = self.elapsed(t)
            if self.fixed_window is not None:
                return f"REC {el:.1f}/{self.fixed_window:.1f} s"
            return f"REC {el:.1f} s - Space to stop"
        if self.fixed_window is not None:
            return f"Space: record a {self.fixed_window:.1f} s window"
        return "Space: start a sign"


# ==================================================================================================== sequences ==
def frames_to_sequence(frames: Sequence[dict], image_wh: tuple[float, float], fps: float,
                       meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Per-frame dicts (TasksLandmarker.process) -> data-contract sequence dict (face empty, F = 0)."""
    arr = stack_frames(list(frames))
    return make_sequence(pose=arr["pose"], left=arr["left"], right=arr["right"], face=arr["face"],
                         pose_mask=arr["pose_mask"], left_mask=arr["left_mask"], right_mask=arr["right_mask"],
                         face_mask=arr["face_mask"], image_wh=image_wh, fps=fps, meta=meta)


# ======================================================================================================= labels ==
def ascii_text(s: Any) -> str:
    """ASCII rendering for OpenCV's Hershey fonts ("Enseñar" -> "Ensenar", "Geometría" -> "Geometria")."""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")


def _display_name(lab: Mapping[str, Any], lang: str) -> str:
    es, en, raw = lab.get("gloss"), lab.get("gloss_en"), str(lab.get("label", lab.get("idx", "?")))
    if lang == "es":
        return str(es or en or raw)
    if lang == "en":
        return str(en or es or raw)
    if es and en and str(es).lower() != str(en).lower():
        es, en = str(es), str(en)
        if en.lower().startswith(es.lower()):        # "Mate" + "mate (infusion)" -> "Mate (infusion)"
            return es + en[len(es):]
        return f"{es} ({en})"
    return str(es or en or raw)


def class_display_names(meta: Mapping[str, Any], lang: str = "both") -> tuple[list[str], str]:
    """Display names of the checkpoint's classes and where they came from.

    Order of preference: `label_info` stored in the checkpoint (scripts/train_final.py); else
    configs/labels_<task>.yaml if its gloss names match the names stored in the checkpoint (`labels`); else the
    stored names as they are. lang: "es" (Spanish gloss), "en" (English), "both" ("Perro (dog)").
    """
    if lang not in ("es", "en", "both"):
        raise ValueError("lang must be es | en | both")
    stored = [str(x) for x in (meta.get("labels") or [])]
    n = int(meta.get("n_classes") or len(stored))
    info = meta.get("label_info")
    if info and len(info) >= n:
        return [_display_name(lab, lang) for lab in list(info)[:n]], "checkpoint label_info"
    task = meta.get("task")
    if task:
        from landmark_signs.data import load_labels

        labels = load_labels(str(task))
        if labels is not None and len(labels) >= n:
            yaml_names = [str(lab.get("gloss") or lab["label"]) for lab in labels][:n]
            if not stored or yaml_names == stored[:n]:
                return [_display_name(lab, lang) for lab in labels[:n]], f"configs/labels_{task}.yaml"
            return stored[:n], f"checkpoint names (they differ from configs/labels_{task}.yaml)"
    return (stored[:n] if stored else [str(i) for i in range(n)]), "checkpoint names"


def topk(probs: np.ndarray, names: Sequence[str], k: int = 3) -> list[tuple[int, str, float]]:
    """[(class index, name, probability)] of the k most probable classes, most probable first (stable for ties)."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    order = np.argsort(-p, kind="stable")[: max(0, int(k))]
    return [(int(i), str(names[i]) if i < len(names) else str(i), float(p[i])) for i in order]


# ================================================================================================= domain check ==
RATE_KEYS = ("rate_left", "rate_right", "rate_any")
STAT_KEYS = RATE_KEYS + ("duration_s", "abs_z", "frac_out")
Z_OUT = 4.0                  # |z| beyond this counts as "out of the training range"
# Bounds used when the checkpoint has no training statistics (only the Standardizer). They hold on the training
# set by construction: every channel has E[z^2] = 1 there, so E|z| <= 1 (Jensen) and P(|z| > 4) <= 1/16 (Chebyshev).
FALLBACK_ABS_Z_MAX = 2.0
FALLBACK_FRAC_OUT_MAX = 1.0 / 16.0
# Floors for the training standard deviations, so a near-constant training statistic does not turn tiny live
# differences into huge z-scores (rates in [0, 1], seconds, |z| units).
STD_FLOORS = {"rate_left": 0.05, "rate_right": 0.05, "rate_any": 0.05, "duration_s": 0.25, "abs_z": 0.05,
              "frac_out": 0.01}


def valid_feature_entries(Z: np.ndarray, layout: FeatureLayout) -> np.ndarray:
    """[..., T, D] bool: position/velocity entries whose part is detected (mask channels and missing parts excluded)."""
    Z = np.asarray(Z)
    gate = layout.channel_mask_index()
    mask_ch = np.zeros(layout.dim, dtype=bool)
    mask_ch[list(layout.mask_channels.values())] = True
    gated = gate >= 0
    present = Z[..., np.where(gated, gate, 0)] > 0.5       # mask channels are 0/1 and untouched by the Standardizer
    return np.where(gated, present, ~mask_ch)


def window_stats(seq: Mapping[str, Any], Z: np.ndarray, layout: FeatureLayout, z_out: float = Z_OUT
                 ) -> dict[str, float]:
    """Statistics of one sequence/window for the domain check.

    seq: contract dict (raw frames: hand-detection rates and duration = frames / meta.fps); Z [T, D]: its
    *standardized* features (`std.transform(compute_features(seq)[0])`). abs_z = mean |z| over valid entries,
    frac_out = fraction of valid entries with |z| > z_out.
    """
    lm = np.asarray(seq["left_mask"], dtype=bool)
    rm = np.asarray(seq["right_mask"], dtype=bool)
    n = int(lm.shape[0])
    fps = float((seq.get("meta") or {}).get("fps") or 0.0)
    az = np.abs(np.asarray(Z, dtype=np.float64)[valid_feature_entries(Z, layout)])
    return {
        "n_frames": float(n),
        "rate_left": float(lm.mean()) if n else NAN,
        "rate_right": float(rm.mean()) if n else NAN,
        "rate_any": float((lm | rm).mean()) if n else NAN,
        "duration_s": n / fps if fps > 0 else NAN,
        "abs_z": float(az.mean()) if az.size else NAN,
        "frac_out": float((az > z_out).mean()) if az.size else NAN,
    }


@dataclass
class DomainReference:
    """Training-set distribution (over sequences) of every `STAT_KEYS` statistic."""

    mean: dict[str, float]
    std: dict[str, float]
    q05: dict[str, float]
    q50: dict[str, float]
    q95: dict[str, float]
    n: int
    source: str = "training-stats"

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "std": self.std, "q05": self.q05, "q50": self.q50, "q95": self.q95, "n": self.n,
                "source": self.source, "keys": list(STAT_KEYS), "z_out": Z_OUT}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DomainReference":
        f = lambda k: {kk: float(v) for kk, v in (d.get(k) or {}).items()}  # noqa: E731
        return cls(f("mean"), f("std"), f("q05"), f("q50"), f("q95"), int(d.get("n", 0)),
                   str(d.get("source", "training-stats")))


def domain_reference(stats: Sequence[Mapping[str, float]], source: str = "training-stats") -> DomainReference:
    """Aggregate per-sequence `window_stats` of the training set (non-finite values are ignored)."""
    out: dict[str, dict[str, float]] = {k: {} for k in ("mean", "std", "q05", "q50", "q95")}
    for key in STAT_KEYS:
        v = np.array([float(s.get(key, NAN)) for s in stats], dtype=np.float64)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        out["mean"][key], out["std"][key] = float(v.mean()), float(v.std())
        out["q05"][key], out["q50"][key], out["q95"][key] = (float(x) for x in np.percentile(v, [5, 50, 95]))
    return DomainReference(**out, n=len(stats), source=source)


def reference_from_checkpoint(meta: Mapping[str, Any]) -> DomainReference | None:
    """The training statistics stored by scripts/train_final.py (None for checkpoints without them)."""
    d = meta.get("domain_stats")
    return DomainReference.from_dict(d) if d else None


@dataclass
class DomainResult:
    ok: bool
    flags: list[tuple[str, str]]          # (category: hands | features | duration, message)
    z: dict[str, float] = field(default_factory=dict)
    mode: str = "training-stats"          # or "standardizer-only"

    @property
    def tags(self) -> list[str]:
        return sorted({c for c, _ in self.flags})

    @property
    def badge(self) -> str:
        return "domain OK" if self.ok else "DOMAIN SHIFT: " + ", ".join(self.tags)


def domain_check(stats: Mapping[str, float], ref: DomainReference | None, z_thresh: float = 3.0,
                 rate_min_diff: float = 0.15) -> DomainResult:
    """Compare one live window with the training distribution (simple z-scores).

    With a reference: z_k = (live_k - mean_k) / max(std_k, floor_k). Flags: a hand-detection rate (left or right)
    with |z| > z_thresh *and* an absolute difference >= rate_min_diff; the window duration with |z| > z_thresh;
    the feature magnitudes (mean |z|, fraction of |z| > 4) with z > z_thresh (only "larger than in training" is a
    shift). Without a reference (checkpoint with only a Standardizer): flag mean |z| > 2 or a fraction of |z| > 4
    above 1/16, bounds that hold on the training set by construction.
    """
    flags: list[tuple[str, str]] = []
    z: dict[str, float] = {}

    def fin(k: str) -> bool:
        return k in stats and math.isfinite(float(stats[k]))

    if ref is None:
        if fin("abs_z") and stats["abs_z"] > FALLBACK_ABS_Z_MAX:
            flags.append(("features", f"mean |z| {stats['abs_z']:.2f} > {FALLBACK_ABS_Z_MAX:.0f} "
                                      "(it is <= 1 on the training set)"))
        if fin("frac_out") and stats["frac_out"] > FALLBACK_FRAC_OUT_MAX:
            flags.append(("features", f"{stats['frac_out']:.0%} of features have |z| > {Z_OUT:.0f} "
                                      f"(at most {FALLBACK_FRAC_OUT_MAX:.0%} on the training set)"))
        return DomainResult(not flags, flags, z, "standardizer-only")

    for k in STAT_KEYS:
        if fin(k) and k in ref.mean and math.isfinite(ref.mean[k]):
            z[k] = (float(stats[k]) - ref.mean[k]) / max(ref.std.get(k, 0.0), STD_FLOORS[k])
    for k, side in (("rate_left", "left"), ("rate_right", "right")):
        if k in z and abs(z[k]) > z_thresh and abs(stats[k] - ref.mean[k]) >= rate_min_diff:
            flags.append(("hands", f"{side} hand detected in {stats[k]:.0%} of frames "
                                   f"(training {ref.mean[k]:.0%} +/- {ref.std[k]:.0%}, z={z[k]:+.1f})"))
    if "duration_s" in z and abs(z["duration_s"]) > z_thresh:
        flags.append(("duration", f"window {stats['duration_s']:.1f} s vs training clips "
                                  f"{ref.mean['duration_s']:.1f} +/- {ref.std['duration_s']:.1f} s "
                                  f"(z={z['duration_s']:+.1f})"))
    if "abs_z" in z and z["abs_z"] > z_thresh:
        flags.append(("features", f"mean |z| {stats['abs_z']:.2f} vs training {ref.mean['abs_z']:.2f} "
                                  f"+/- {ref.std['abs_z']:.2f} (z={z['abs_z']:+.1f})"))
    if "frac_out" in z and z["frac_out"] > z_thresh:
        flags.append(("features", f"{stats['frac_out']:.1%} of features have |z| > {Z_OUT:.0f} "
                                  f"(training {ref.mean['frac_out']:.1%}, z={z['frac_out']:+.1f})"))
    return DomainResult(not flags, flags, z, "training-stats")


# ======================================================================================================= timing ==
class Meter:
    """Durations in ms: rolling median over the last `window` samples and whole-run statistics."""

    def __init__(self, window: int = 30) -> None:
        self.recent: deque[float] = deque(maxlen=window)
        self.all: list[float] = []

    def add(self, ms: float) -> None:
        self.recent.append(float(ms))
        self.all.append(float(ms))

    @property
    def ms(self) -> float:
        return float(np.median(self.recent)) if self.recent else NAN

    @property
    def per_second(self) -> float:
        """Throughput implied by the rolling median (1000 / ms)."""
        m = self.ms
        return 1000.0 / m if m and m > 0 else NAN

    def summary(self) -> dict[str, float]:
        if not self.all:
            return {"n": 0, "median_ms": NAN, "mean_ms": NAN, "p90_ms": NAN, "per_second": NAN}
        a = np.asarray(self.all)
        med = float(np.median(a))
        return {"n": len(a), "median_ms": med, "mean_ms": float(a.mean()), "p90_ms": float(np.percentile(a, 90)),
                "per_second": 1000.0 / med if med > 0 else NAN}


class FpsCounter:
    """Frames per second over the last `window` ticks (wall clock by default)."""

    def __init__(self, window: int = 30) -> None:
        self.ticks: deque[float] = deque(maxlen=window)

    def tick(self, t: float | None = None) -> None:
        self.ticks.append(time.perf_counter() if t is None else float(t))

    @property
    def fps(self) -> float:
        if len(self.ticks) < 2 or self.ticks[-1] <= self.ticks[0]:
            return NAN
        return (len(self.ticks) - 1) / (self.ticks[-1] - self.ticks[0])


# ====================================================================================================== overlay ==
# Upper body only: shoulders, elbows, wrists, hips. Pose landmarks 0-10 (face points) are never drawn, and the demo
# never computes a face mesh.
POSE_DRAW_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
)
POSE_DRAW_POINTS: tuple[int, ...] = tuple(sorted({i for c in POSE_DRAW_CONNECTIONS for i in c}))
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
COLORS = {  # BGR
    "pose": (230, 230, 230), "left": (0, 165, 255), "right": (255, 160, 40), "text": (255, 255, 255),
    "rec": (40, 40, 230), "ok": (80, 200, 80), "warn": (0, 150, 255), "bar": (255, 190, 90), "box": (20, 20, 20),
    "off": (110, 110, 110),
}


def to_pixels(xy: np.ndarray, w: int, h: int, mirror: bool = False) -> np.ndarray:
    """Normalized image coordinates [..., 2] -> integer pixel coordinates; mirror flips x (selfie view)."""
    xy = np.asarray(xy, dtype=np.float64)[..., :2]
    x = 1.0 - xy[..., 0] if mirror else xy[..., 0]
    px = np.stack([x * (w - 1), xy[..., 1] * (h - 1)], axis=-1)
    return np.round(px).astype(np.int64)


def skeleton_geometry(fr: Mapping[str, Any], w: int, h: int, mirror: bool = False, min_visibility: float = 0.5
                      ) -> tuple[list[tuple[str, tuple[int, int], tuple[int, int]]], list[tuple[str, tuple[int, int]]]]:
    """Segments [(part, p, q)] and points [(part, p)] to draw for one per-frame dict (pose upper body + hands).

    Pose points with visibility < min_visibility are skipped (hips are often outside a webcam frame). Parts that
    were not detected produce nothing. Face points are never included.
    """
    segs: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
    pts: list[tuple[str, tuple[int, int]]] = []
    if fr.get("pose_ok"):
        pose = np.asarray(fr["pose"])
        px = to_pixels(pose[:, :2], w, h, mirror)
        vis = pose[:, 3] if pose.shape[1] > 3 else np.ones(len(pose))
        ok = {i for i in POSE_DRAW_POINTS if vis[i] >= min_visibility}
        segs += [("pose", tuple(px[a]), tuple(px[b])) for a, b in POSE_DRAW_CONNECTIONS if a in ok and b in ok]
        pts += [("pose", tuple(px[i])) for i in sorted(ok)]
    for side in ("left", "right"):
        if fr.get(f"{side}_ok"):
            px = to_pixels(np.asarray(fr[side])[:, :2], w, h, mirror)
            segs += [(side, tuple(px[a]), tuple(px[b])) for a, b in HAND_CONNECTIONS]
            pts += [(side, tuple(px[i])) for i in range(len(px))]
    segs = [(p, tuple(int(v) for v in a), tuple(int(v) for v in b)) for p, a, b in segs]
    pts = [(p, tuple(int(v) for v in a)) for p, a in pts]
    return segs, pts


def draw_skeleton(img: np.ndarray, fr: Mapping[str, Any], mirror: bool = False) -> np.ndarray:
    """Draw the skeleton of one frame dict onto img (in place; also returned)."""
    h, w = img.shape[:2]
    s = max(1, int(round(w / 640)))
    segs, pts = skeleton_geometry(fr, w, h, mirror)
    for part, a, b in segs:
        cv2.line(img, a, b, COLORS[part], 2 * s if part == "pose" else s + 1, cv2.LINE_AA)
    for part, p in pts:
        cv2.circle(img, p, 2 * s + (1 if part == "pose" else 0), COLORS[part], -1, cv2.LINE_AA)
    return img


@dataclass
class Hud:
    """Everything the overlay shows besides the skeleton."""

    status: str = ""
    recording: bool = False
    progress: float | None = None                 # 0..1 for fixed windows
    lm_fps: float = NAN                           # landmark throughput (1000 / landmark ms)
    lm_ms: float = NAN
    loop_fps: float = NAN                         # frames shown per second (capture + landmarks + drawing)
    infer_ms: float = NAN                         # features + model of the last prediction
    left_ok: bool = False
    right_ok: bool = False
    top: list[tuple[str, float]] | None = None    # shown prediction (name, probability)
    message: str = ""                             # e.g. "too short"
    domain_ok: bool | None = None
    domain_text: str = ""
    title: str = ""
    help: str = "Space: start/stop a sign   Q: quit"


def _box(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.55) -> None:
    h, w = img.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, COLORS["box"]), alpha, 0)


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float, color=COLORS["text"], thick: int = 1) -> None:
    cv2.putText(img, ascii_text(s), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _fmt(v: float, spec: str) -> str:
    return format(v, spec) if v is not None and math.isfinite(v) else "-"


def draw_hud(img: np.ndarray, hud: Hud) -> np.ndarray:
    """Draw timings, capture status, the top-3 prediction and the domain badge (in place; also returned)."""
    h, w = img.shape[:2]
    k = max(w / 960.0, 0.4)
    fs, lh, pad = 0.55 * k, int(24 * k), int(10 * k)
    th = max(1, int(round(k)))
    # timings + hand indicators (top left)
    lines = [f"landmarks {_fmt(hud.lm_fps, '.1f')} FPS ({_fmt(hud.lm_ms, '.0f')} ms)",
             f"loop {_fmt(hud.loop_fps, '.1f')} FPS   inference {_fmt(hud.infer_ms, '.1f')} ms"]
    _box(img, 0, 0, int(400 * k), pad + lh * (len(lines) + 1))
    for i, s in enumerate(lines):
        _text(img, s, (pad, pad + lh * (i + 1) - int(6 * k)), fs, thick=th)
    y = pad + lh * (len(lines) + 1) - int(6 * k)
    x = pad
    for side, ok in (("L hand", hud.left_ok), ("R hand", hud.right_ok)):
        cv2.circle(img, (x + int(6 * k), y - int(6 * k)), int(6 * k), COLORS["left" if side[0] == "L" else "right"]
                   if ok else COLORS["off"], -1, cv2.LINE_AA)
        _text(img, side, (x + int(16 * k), y), fs, thick=th)
        x += int(110 * k)
    # domain badge (top right)
    if hud.domain_ok is not None:
        label = "domain OK" if hud.domain_ok else "DOMAIN SHIFT"
        bw = int(170 * k)
        color = COLORS["ok"] if hud.domain_ok else COLORS["warn"]
        cv2.rectangle(img, (w - bw - pad, pad), (w - pad, pad + lh + int(4 * k)), color, -1)
        _text(img, label, (w - bw, pad + lh - int(4 * k)), fs, (0, 0, 0), th)
        if hud.domain_text and not hud.domain_ok:  # detail on the left, under the timings (clear of the top-3 box)
            ty = pad + lh * (len(lines) + 2)
            _box(img, 0, ty - lh + int(4 * k), int(560 * k), ty + int(8 * k))
            _text(img, hud.domain_text[:74], (pad, ty), 0.75 * fs, COLORS["warn"], th)
    # status line (+ progress bar for fixed windows)
    y0 = h - pad - 2 * lh
    if hud.status:
        _box(img, 0, y0 - lh, int(560 * k), y0 + int(8 * k))
        x = pad
        if hud.recording:
            cv2.circle(img, (x + int(7 * k), y0 - int(7 * k)), int(7 * k), COLORS["rec"], -1, cv2.LINE_AA)
            x += int(22 * k)
        _text(img, hud.status, (x, y0), fs, thick=th)
        if hud.recording and hud.progress is not None:
            p = float(np.clip(hud.progress, 0.0, 1.0))
            bx0, bx1, by = int(380 * k), int(540 * k), y0 - int(12 * k)
            cv2.rectangle(img, (bx0, by), (bx1, by + int(8 * k)), COLORS["off"], 1)
            cv2.rectangle(img, (bx0, by), (bx0 + int((bx1 - bx0) * p), by + int(8 * k)), COLORS["rec"], -1)
    # prediction (right side, below the badge)
    if hud.top:
        bx0, by0 = w - int(380 * k), pad + 3 * lh
        _box(img, bx0 - pad, by0 - lh, w, by0 + lh * len(hud.top) + pad)
        for i, (name, p) in enumerate(hud.top):
            yy = by0 + i * lh
            bar = int(120 * k * float(np.clip(p, 0, 1)))
            cv2.rectangle(img, (bx0, yy - int(14 * k)), (bx0 + bar, yy + int(2 * k)), COLORS["bar"], -1)
            _text(img, f"{p:4.0%}", (bx0 + int(4 * k), yy), fs, (0, 0, 0) if bar > 40 * k else COLORS["text"], th)
            _text(img, name[:28], (bx0 + int(128 * k), yy), fs * (1.15 if i == 0 else 1.0), thick=th + (i == 0))
    if hud.message:
        _text(img, hud.message[:70], (pad, y0 - lh - int(10 * k)), fs, COLORS["warn"], th)
    # title + help (bottom)
    _box(img, 0, h - lh - pad, w, h)
    _text(img, (hud.title + "   " if hud.title else "") + hud.help, (pad, h - pad), 0.85 * fs, thick=th)
    return img


# ============================================================================================ parallel landmarks ==
class ParallelTasksLandmarker(TasksLandmarker):
    """TasksLandmarker whose pose and hand models run concurrently in two threads (MediaPipe releases the GIL while a
    model runs). Same inputs, outputs and VIDEO-mode timestamp rule as `TasksLandmarker.process`; the
    pre-processing below repeats that method's steps because mp_extract has no hook for only the two detect calls.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from concurrent.futures import ThreadPoolExecutor

        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mp")

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict[str, Any]:
        if self.mirrored:
            frame_bgr = cv2.flip(frame_bgr, 1)
        h, w = frame_bgr.shape[:2]
        if self.max_width and w > self.max_width:
            nh = int(round(h * self.max_width / w))
            frame_bgr = cv2.resize(frame_bgr, (self.max_width, nh), interpolation=cv2.INTER_AREA)
            h, w = nh, self.max_width
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=to_model_input(frame_bgr, self.color))
        if self.running_mode == "video":
            ts = int(timestamp_ms)
            if ts <= self._last_ts:
                raise ValueError(f"timestamps must strictly increase in VIDEO mode ({ts} <= {self._last_ts})")
            self._last_ts = ts
            fp = self._pool.submit(self._pose.detect_for_video, img, ts)
            fh = self._pool.submit(self._hand.detect_for_video, img, ts)
        else:
            fp = self._pool.submit(self._pose.detect, img)
            fh = self._pool.submit(self._hand.detect, img)
        fr = frame_from_results(fp.result(), fh.result(), (w, h), self.dup_thresh, self.label_convention)
        fr["proc_wh"] = (w, h)
        return fr

    def close(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._pool = None
        super().close()
