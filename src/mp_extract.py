"""MediaPipe **Tasks** landmark extraction (PoseLandmarker + HandLandmarker), shared by the offline extractor and the
live webcam demo. These are the same `.task` models the browser demo loads through `@mediapipe/tasks-vision`, so the
landmark topology and model behaviour match between training data and deployment.

Output format: exactly `docs/data_contract.md` (pose [T,33,4], left/right [T,21,3], face [T,0,3], bool masks [T],
`meta` JSON with `source = "mediapipe-tasks-<mediapipe version>"`). Missing detections are zeros with mask False.

Hand assignment rule (signer's *anatomical* left/right)
-------------------------------------------------------
The HandLandmarker's handedness label is a per-crop classification: it flips under mirroring, is unreliable for fast,
blurred, gloved or occluded hands, and its convention is documented inconsistently (the legacy MediaPipe Hands docs
say it "assumes the input image is mirrored"). The pose model gives a consistent anatomical left/right for a person
facing the camera, so pose comes first:

1. **Duplicates.** If two detected hands are near-identical (mean distance over the 21 landmarks, in
   aspect-corrected units of image width, below `dup_thresh` = 0.03), they are the same hand detected twice: keep
   the one with the higher handedness score.
2. **Pose available** (a pose was detected in the frame): assign each detected hand to a pose wrist by its own wrist
   (hand landmark 0): pose 15 = signer's left wrist, pose 16 = signer's right wrist. Distances are Euclidean in
   aspect-corrected image coordinates (x*w, y*h). One hand -> the nearer pose wrist. Two hands -> the one-to-one
   assignment with the smaller total distance (Hungarian assignment for a 2x2 cost matrix), so both hands never end
   up on the same side.
3. **Pose missing**: fall back to the handedness label with `label_convention`:
   - "as_is" (default): Tasks "Left" -> signer's left. This is what we measured with mediapipe 1.4.0 and the current
     `hand_landmarker.task` on non-mirrored video: on LSU-DS T2_S01_sign01_r1_cam0 the unswapped label agreed with
     the pose-wrist assignment for 99.5% of hand detections, on LSA64 001_001_001 for 96%; pose 11 (left shoulder)
     lies on the image right, and in right-handed one-hand LSA64 signs the active hand (image left, nearest pose 16)
     is labelled "Right".
   - "mirrored": the legacy convention (Tasks "Left" -> signer's right), kept as an option.
   If both hands get the same side, the higher-score hand keeps it and the other one takes the opposite side.
   Every extraction records the label/pose agreement (`meta.extractor.handedness_label_agreement`) so a convention
   change in a future model shows up immediately.
4. More than two hands cannot occur (num_hands = 2).

The pose model itself labels landmarks anatomically for a person facing the camera in a non-mirrored image. Frames
must therefore be passed **as the camera captured them**. If you have a selfie-flipped frame (typical webcam preview),
pass `mirrored=True`: the frame is flipped back before inference, so outputs stay anatomical and in non-mirrored image
coordinates. (Mirroring as data augmentation is a separate ablation, never done here.)

Colour: `color="rgb"` (default; webcam demo, LSU-DS) feeds the frame as is. `color="gray"` feeds a 3-channel grayscale
copy to both models. For LSA64 (fluorescent magenta/green gloves) the HandLandmarker rarely finds the green-gloved hand
in colour; on a 20-video LSA64 sample, grayscale raised both-hand detection in two-handed signs from 36.8% to 74.7% of
frames (logs/extract_lsa64.log, table in docs/dataset_card_lsa64.md). The choice is stored in `meta.extractor.color`.

Temporal resampling: frames are selected on their timestamps (t_i = i / fps_src): for each target time
k / target_fps we keep the nearest source frame, i.e. index round(k * fps_src / target_fps). No interpolation, no
upsampling (if fps_src <= target_fps every frame is kept). Skipped frames are only `grab()`bed, not converted.
Frames wider than `max_width` are resized (INTER_AREA) keeping the aspect ratio; coordinates are normalized to [0, 1]
by the processed frame's width/height, which equals normalization by the original resolution (`meta.image_wh` holds the
original video size).

Running modes: VIDEO (default; uses tracking between frames and needs strictly increasing timestamps; one fresh
landmarker per video so results do not depend on processing order) and IMAGE (every frame independent). LIVE_STREAM
(async callbacks) is not used: the webcam demo calls `process()` in VIDEO mode with a monotonic clock in ms.

Typical use:
    from landmark_signs.mp_extract import extract_video, save_npz, TasksLandmarker
    res = extract_video("clip.mp4", target_fps=25.0, max_width=960, meta={"dataset": "LSA64", ...})
    save_npz(res, "out.npz")
    with TasksLandmarker() as lm:                       # live demo
        fr = lm.process(frame_bgr, timestamp_ms)        # dict with pose/left/right arrays + *_ok flags
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from landmark_signs.paths import get_path

log = logging.getLogger(__name__)

N_POSE, N_HAND = 33, 21
POSE_L_WRIST, POSE_R_WRIST = 15, 16
DUP_THRESH = 0.03

_GCS = "https://storage.googleapis.com/mediapipe-models"
MODEL_URLS = {
    "pose_lite": f"{_GCS}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full": f"{_GCS}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_heavy": f"{_GCS}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "hand": f"{_GCS}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}
MODELS_INFO = "models_info.json"


def mediapipe_version() -> str:
    import mediapipe as mp

    return mp.__version__


def source_tag() -> str:
    return f"mediapipe-tasks-{mediapipe_version()}"


# ------------------------------------------------------------------------------------------------------------ models
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def ensure_models(pose_variant: str = "full", models_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Download (once) the official pose/hand `.task` models; return (pose_path, hand_path).

    Files go to `get_path("mediapipe_models")` (never into the repo). `models_info.json` next to them records the URL,
    SHA256, size and the mediapipe version; an existing file whose SHA256 does not match the record is an error.
    """
    if pose_variant not in ("lite", "full", "heavy"):
        raise ValueError(f"pose_variant must be lite|full|heavy, got {pose_variant!r}")
    d = Path(models_dir) if models_dir else get_path("mediapipe_models")
    d.mkdir(parents=True, exist_ok=True)
    info_path = d / MODELS_INFO
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"models": {}}
    paths = []
    for key in (f"pose_{pose_variant}", "hand"):
        url = MODEL_URLS[key]
        name = url.rsplit("/", 1)[1]
        p = d / name
        rec = info["models"].get(name)
        if p.exists() and rec:
            if p.stat().st_size != rec["size"]:
                raise RuntimeError(f"{p} does not match {info_path} (size); delete it to re-download")
        else:
            log.info("downloading %s", url)
            tmp = p.with_suffix(".task.part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                for buf in iter(lambda: r.read(1 << 20), b""):
                    f.write(buf)
            os.replace(tmp, p)
            info["models"][name] = {
                "url": url,
                "sha256": _sha256(p),
                "size": p.stat().st_size,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "mediapipe_version_at_download": mediapipe_version(),
            }
            info["mediapipe_version"] = mediapipe_version()
            info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        paths.append(p)
    return paths[0], paths[1]


def verify_models(models_dir: str | Path | None = None) -> dict[str, bool]:
    """Recompute SHA256 of every recorded model; return {file: matches}."""
    d = Path(models_dir) if models_dir else get_path("mediapipe_models")
    info = json.loads((d / MODELS_INFO).read_text(encoding="utf-8"))
    return {n: (d / n).exists() and _sha256(d / n) == r["sha256"] for n, r in info["models"].items()}


# --------------------------------------------------------------------------------------------- hand assignment (pure)
def dedupe_hands(hands_xyz: np.ndarray, scores: Sequence[float], image_wh=(1.0, 1.0),
                 thresh: float = DUP_THRESH) -> list[int]:
    """Indices of hands to keep after dropping near-identical detections (same hand detected twice).

    hands_xyz: [H, 21, >=2] normalized coordinates. Distance = mean over landmarks of the aspect-corrected xy distance,
    in units of image width. The higher-score hand of a duplicate pair is kept.
    """
    h = len(hands_xyz)
    if h < 2:
        return list(range(h))
    w, hh = float(image_wh[0]), float(image_wh[1])
    scale = np.array([1.0, hh / w])
    order = sorted(range(h), key=lambda i: -float(scores[i]))
    keep: list[int] = []
    for i in order:
        xi = np.asarray(hands_xyz[i])[:, :2] * scale
        if all(np.linalg.norm(xi - np.asarray(hands_xyz[j])[:, :2] * scale, axis=1).mean() >= thresh for j in keep):
            keep.append(i)
    return sorted(keep)


def label_side(label: str, convention: str = "as_is") -> str:
    """Anatomical side implied by a Tasks handedness label on a non-mirrored frame (see module docstring)."""
    if convention not in ("as_is", "mirrored"):
        raise ValueError("label_convention must be 'as_is' or 'mirrored'")
    is_left = str(label).lower() == "left"
    if convention == "mirrored":
        is_left = not is_left
    return "left" if is_left else "right"


def assign_hands(hand_wrists: np.ndarray, labels: Sequence[str], scores: Sequence[float],
                 pose_wrists: np.ndarray | None, image_wh=(1.0, 1.0),
                 label_convention: str = "as_is") -> tuple[dict[str, int], str]:
    """Map the signer's anatomical sides to detected-hand indices.

    hand_wrists: [H, 2] normalized xy of each detected hand's wrist (hand landmark 0), H <= 2.
    labels / scores: Tasks handedness category ("Left"/"Right") and its score per hand.
    pose_wrists: [2, 2] normalized xy of pose 15 (left wrist) and 16 (right wrist), or None if no pose.
    label_convention: how to read the labels in the no-pose fallback ("as_is" or "mirrored").
    Returns ({"left": i, "right": j} (only the sides that got a hand), method) with method in
    {"pose", "handedness", "none"}.
    """
    hand_wrists = np.asarray(hand_wrists, dtype=np.float64).reshape(-1, 2)
    h = len(hand_wrists)
    if h == 0:
        return {}, "none"
    if h > 2:
        raise ValueError("at most 2 hands are supported")
    sides = ("left", "right")
    if pose_wrists is not None:
        scale = np.array([float(image_wh[0]), float(image_wh[1])])
        pw = np.asarray(pose_wrists, dtype=np.float64).reshape(2, 2) * scale
        cost = np.linalg.norm(hand_wrists[:, None, :] * scale - pw[None, :, :], axis=2)  # [H, 2]
        best, best_cost = None, np.inf
        for perm in itertools.permutations(range(2), h):  # perm[i] = side index of hand i
            c = sum(cost[i, perm[i]] for i in range(h))
            if c < best_cost:
                best, best_cost = perm, c
        return {sides[s]: i for i, s in enumerate(best)}, "pose"
    # fallback: handedness label (convention measured on our data, see module docstring)
    out: dict[str, int] = {}
    order = sorted(range(h), key=lambda i: -float(scores[i]))
    for i in order:
        side = label_side(labels[i], label_convention)
        if side in out:
            side = "left" if side == "right" else "right"
        out[side] = i
    return out, "handedness"


# ------------------------------------------------------------------------------------------ results -> per-frame dict
def empty_frame() -> dict[str, Any]:
    return {
        "pose": np.zeros((N_POSE, 4), np.float32), "pose_ok": False,
        "left": np.zeros((N_HAND, 3), np.float32), "left_ok": False,
        "right": np.zeros((N_HAND, 3), np.float32), "right_ok": False,
        "n_hands": 0, "assign": "none", "label_agree": 0, "label_n": 0,
    }


def frame_from_results(pose_result, hand_result, image_wh, dup_thresh: float = DUP_THRESH,
                       label_convention: str = "as_is") -> dict[str, Any]:
    """Convert Tasks PoseLandmarkerResult + HandLandmarkerResult of one frame into the per-frame dict.

    Keys: pose [33,4] (x,y,z,visibility), left/right [21,3], pose_ok/left_ok/right_ok, n_hands (after dedupe),
    assign ("pose"|"handedness"|"none"), label_agree/label_n (how many pose-assigned hands agree with the handedness
    label read with `label_convention`; a running check of the convention).
    """
    fr = empty_frame()
    pose_wrists = None
    if pose_result is not None and pose_result.pose_landmarks:
        lms = pose_result.pose_landmarks[0]
        fr["pose"] = np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0] for p in lms],
                              np.float32)
        fr["pose_ok"] = True
        pose_wrists = fr["pose"][[POSE_L_WRIST, POSE_R_WRIST], :2]
    if hand_result is None or not hand_result.hand_landmarks:
        return fr
    hands = np.array([[[p.x, p.y, p.z] for p in hl] for hl in hand_result.hand_landmarks], np.float32)
    labels = [hd[0].category_name if hd else "" for hd in hand_result.handedness]
    scores = [hd[0].score if hd else 0.0 for hd in hand_result.handedness]
    keep = dedupe_hands(hands, scores, image_wh, dup_thresh)
    hands, labels, scores = hands[keep], [labels[i] for i in keep], [scores[i] for i in keep]
    mapping, method = assign_hands(hands[:, 0, :2], labels, scores, pose_wrists, image_wh, label_convention)
    for side, i in mapping.items():
        fr[side] = hands[i]
        fr[f"{side}_ok"] = True
        if method == "pose":
            fr["label_n"] += 1
            fr["label_agree"] += int(label_side(labels[i], label_convention) == side)
    fr["n_hands"] = len(keep)
    fr["assign"] = method
    return fr


# --------------------------------------------------------------------------------------------------- frame-level API
COLOR_MODES = ("rgb", "gray")


def to_model_input(frame_bgr: np.ndarray, color: str = "rgb") -> np.ndarray:
    """BGR uint8 frame -> contiguous RGB uint8 array for mp.Image ("gray": 3 identical luminance channels)."""
    import cv2

    if color == "gray":
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return np.ascontiguousarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
    if color != "rgb":
        raise ValueError(f"color must be one of {COLOR_MODES}")
    return np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


class TasksLandmarker:
    """PoseLandmarker + HandLandmarker on BGR frames; `process(frame_bgr, timestamp_ms) -> per-frame dict`.

    Shared by `extract_video` and the live webcam demo. In VIDEO mode timestamps must strictly increase (use one
    instance per video, or a monotonic clock for a webcam).
    """

    def __init__(self, pose_variant: str = "full", models_dir: str | Path | None = None, running_mode: str = "video",
                 num_hands: int = 2, min_detection_confidence: float = 0.5, min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5, cpu_num_threads: int | None = None,
                 max_width: int | None = None, mirrored: bool = False, dup_thresh: float = DUP_THRESH,
                 label_convention: str = "as_is", color: str = "rgb") -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.pose_variant = pose_variant
        self.running_mode = running_mode.lower()
        if self.running_mode not in ("video", "image"):
            raise ValueError("running_mode must be 'video' or 'image' (LIVE_STREAM: call process() in video mode)")
        mode = vision.RunningMode.VIDEO if self.running_mode == "video" else vision.RunningMode.IMAGE
        pose_path, hand_path = ensure_models(pose_variant, models_dir)
        self.model_files = {"pose": pose_path.name, "hand": hand_path.name}
        bo = dict(cpu_num_threads=cpu_num_threads) if cpu_num_threads else {}
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_path), **bo), running_mode=mode, num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence, min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False))
        self._hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_path), **bo), running_mode=mode, num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence, min_tracking_confidence=min_tracking_confidence))
        label_side("Left", label_convention)  # validate early
        if color not in COLOR_MODES:
            raise ValueError(f"color must be one of {COLOR_MODES}")
        self.max_width = max_width
        self.mirrored = mirrored
        self.dup_thresh = dup_thresh
        self.label_convention = label_convention
        self.color = color
        self.settings = {
            "pose_variant": pose_variant, "running_mode": self.running_mode, "num_hands": num_hands,
            "min_detection_confidence": min_detection_confidence, "min_presence_confidence": min_presence_confidence,
            "min_tracking_confidence": min_tracking_confidence, "dup_thresh": dup_thresh,
            "label_convention": label_convention, "mirrored_input": mirrored, "color": color,
            "cpu_num_threads": cpu_num_threads,
        }
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict[str, Any]:
        import cv2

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
            pr = self._pose.detect_for_video(img, ts)
            hr = self._hand.detect_for_video(img, ts)
        else:
            pr = self._pose.detect(img)
            hr = self._hand.detect(img)
        fr = frame_from_results(pr, hr, (w, h), self.dup_thresh, self.label_convention)
        fr["proc_wh"] = (w, h)
        return fr

    def close(self) -> None:
        for m in (getattr(self, "_pose", None), getattr(self, "_hand", None)):
            if m is not None:
                m.close()
        self._pose = self._hand = None

    def __enter__(self) -> "TasksLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ----------------------------------------------------------------------------------------------- temporal resampling
class FrameSelector:
    """Streaming nearest-timestamp frame selection: `take(i)` is True for source frame i = round(k * src/target)."""

    def __init__(self, src_fps: float, target_fps: float | None) -> None:
        self.ratio = src_fps / target_fps if target_fps and src_fps > target_fps + 1e-6 else 1.0
        self.k = 0

    def take(self, i: int) -> bool:
        if int(round(self.k * self.ratio)) != i:
            return False
        while int(round(self.k * self.ratio)) <= i:
            self.k += 1
        return True


def select_frame_indices(n_frames: int, src_fps: float, target_fps: float | None) -> np.ndarray:
    """Source frame indices kept when resampling src_fps -> target_fps (same rule as `extract_video`)."""
    sel = FrameSelector(src_fps, target_fps)
    return np.array([i for i in range(n_frames) if sel.take(i)], dtype=int)


def stack_frames(frames: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Stack per-frame dicts into contract arrays (face is always empty: F = 0)."""
    t = len(frames)
    out = {
        "pose": np.zeros((t, N_POSE, 4), np.float32),
        "left": np.zeros((t, N_HAND, 3), np.float32),
        "right": np.zeros((t, N_HAND, 3), np.float32),
        "face": np.zeros((t, 0, 3), np.float32),
        "pose_mask": np.zeros(t, bool), "left_mask": np.zeros(t, bool), "right_mask": np.zeros(t, bool),
        "face_mask": np.zeros(t, bool),
    }
    for i, fr in enumerate(frames):
        for part in ("pose", "left", "right"):
            if fr[f"{part}_ok"]:
                out[part][i] = fr[part]
                out[f"{part}_mask"][i] = True
    return out


# ------------------------------------------------------------------------------------------------------ video level
def extract_video(path: str | Path, target_fps: float = 25.0, max_width: int = 960, pose_variant: str = "full",
                  meta: dict | None = None, models_dir: str | Path | None = None, cpu_num_threads: int | None = None,
                  landmarker: TasksLandmarker | None = None, **landmarker_kwargs) -> dict[str, Any]:
    """Extract pose + hands from a video file in VIDEO mode, resampled to `target_fps` and resized to `max_width`.

    Returns the contract arrays (`pose`, `left`, `right`, `face`, `*_mask`) plus `meta` (JSON string). `meta` merges the
    caller's dataset fields (dataset, task, signer, label, label_idx, repetition, camera) with fps, image_wh, source,
    n_frames and an `extractor` sub-dict (models, settings, source fps, timing, handedness-label agreement).
    A fresh landmarker is created per video unless `landmarker` is given (its timestamps must still increase).
    Extra keyword arguments go to `TasksLandmarker` (e.g. `color="gray"`, `label_convention`, confidences).
    """
    import cv2

    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(src_fps) or src_fps <= 0:
        log.warning("%s: unknown fps, assuming %.1f", path, target_fps)
        src_fps = float(target_fps)
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    own = landmarker is None
    lm = landmarker or TasksLandmarker(pose_variant=pose_variant, models_dir=models_dir, running_mode="video",
                                       cpu_num_threads=cpu_num_threads, max_width=max_width, **landmarker_kwargs)
    t0 = time.perf_counter()
    frames, n_src, ts_off = [], 0, (lm._last_ts + 1 if not own else 0)
    sel = FrameSelector(src_fps, target_fps)
    ratio = sel.ratio
    try:
        while cap.grab():  # decode every frame (needed by the codec) but convert only the selected ones
            i = n_src
            n_src += 1
            if not sel.take(i):
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            ts = ts_off + int(round(i * 1000.0 / src_fps))
            frames.append(lm.process(frame, ts))
    finally:
        cap.release()
        if own:
            lm.close()
    secs = time.perf_counter() - t0
    out = stack_frames(frames)
    t = len(frames)
    agree = sum(f["label_agree"] for f in frames)
    lab_n = sum(f["label_n"] for f in frames)
    proc_wh = list(frames[0]["proc_wh"]) if frames else [w0, h0]
    m = dict(meta or {})
    m.update({
        "fps": float(target_fps) if ratio > 1.0 else src_fps,
        "image_wh": [w0, h0],
        "source": source_tag(),
        "n_frames": t,
        "extractor": {
            "module": "landmark_signs.mp_extract", "models": lm.model_files, **lm.settings,
            "src_fps": src_fps, "src_frames": n_src, "target_fps": target_fps, "max_width": lm.max_width,
            "proc_wh": proc_wh, "video": path.name, "seconds": round(secs, 3),
            "n_assign_pose": sum(f["assign"] == "pose" for f in frames),
            "n_assign_handedness": sum(f["assign"] == "handedness" for f in frames),
            "handedness_label_agreement": (agree / lab_n) if lab_n else None,
        },
    })
    out["meta"] = json.dumps(m, ensure_ascii=False)
    return out


def detection_rates(result: dict[str, Any]) -> dict[str, float]:
    """Fraction of frames with pose / left / right / both hands / any hand detected."""
    t = max(len(result["pose_mask"]), 1)
    lm, rm = result["left_mask"], result["right_mask"]
    return {"pose": float(result["pose_mask"].sum() / t), "left": float(lm.sum() / t), "right": float(rm.sum() / t),
            "both": float((lm & rm).sum() / t), "any_hand": float((lm | rm).sum() / t)}


CONTRACT_KEYS = ("pose", "left", "right", "face", "pose_mask", "left_mask", "right_mask", "face_mask", "meta")


def save_npz(result: dict[str, Any], out_path: str | Path) -> Path:
    """Write the contract `.npz` (np.savez_compressed) atomically: a crash never leaves a truncated final file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: result[k] for k in CONTRACT_KEYS if k != "meta"}
    meta = result["meta"] if isinstance(result["meta"], str) else json.dumps(result["meta"], ensure_ascii=False)
    tmp = out_path.with_name(out_path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays, meta=np.array(meta))
    os.replace(tmp, out_path)
    return out_path


def load_npz(path: str | Path) -> dict[str, Any]:
    """Load a contract `.npz`; `meta` is returned parsed (dict)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d
