"""Landmark features (pure numpy, no torch): shared by training, the baselines and the webcam demo.

Input: one *sequence dict* in the data-contract layout (docs/data_contract.md):
    pose [n, 33, 4], left [n, 21, 3], right [n, 21, 3], face [n, F, 3] (F = 0, 468, 478 or len(FACE_SUBSET_IDX)),
    pose_mask / left_mask / right_mask / face_mask [n] bool, meta (dict with at least image_wh and fps).
Build one from live MediaPipe output with `make_sequence(...)`.

Pipeline of `compute_features(seq, cfg)` (all steps are per sequence, or per window for the demo):
 1. aspect-ratio correction: y *= h / w, so x and y are both in units of image width;
 2. global normalization (cfg.normalize): origin = robust mean shoulder midpoint (pose 11/12), scale = median
    shoulder width, optional rotation that makes the mean shoulder line horizontal (cfg.align_rotation). With
    normalize=False the aspect-corrected image coordinates are used as they are (ablation). If no frame has a
    pose: image centre and FALLBACK_SHOULDER_WIDTH;
 3. per-frame position features, by part:
    - hands (cfg.hand_local): 20 wrist-centred points divided by the palm size (wrist -> middle-finger MCP,
      median over the sequence by default) + the wrist position in body coordinates ("global position");
      hand_local=False: the 21 points in body coordinates;
    - pose (cfg.use_pose): upper-body subset POSE_UPPER_BODY in body coordinates;
    - face (cfg.use_face): FACE_SUBSET points relative to the nose tip, divided by the inter-ocular distance;
 4. mask-aware linear resampling of every part to cfg.T frames (optional short-gap filling before);
 5. velocities (cfg.velocities): first differences of all position channels on the resampled time axis
    (zero where the part is missing at t or t-1, and at t=0);
 6. one mask channel per part (1 = detected). Missing parts are zeros.

Output: X [T, D] float32 and frame_mask [T] bool (True where at least one hand or the pose is present).
The channel layout is described by `feature_layout(cfg)` (names, groups, part of each channel).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

import numpy as np

FEATURES_VERSION = 1  # bump when the feature code changes, so cached feature tensors are invalidated

# --- MediaPipe topology -------------------------------------------------------------------------------------------
POSE_NOSE, POSE_L_SHOULDER, POSE_R_SHOULDER = 0, 11, 12
POSE_L_WRIST, POSE_R_WRIST = 15, 16
# Upper-body subset: nose, eyes, ears, mouth corners, shoulders, elbows, wrists (hips are often out of frame).
POSE_UPPER_BODY: tuple[int, ...] = (0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
# Left/right pairs of the 33 pose landmarks (used by mirroring).
POSE_MIRROR_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
)
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9

# Small face subset of the MediaPipe face mesh (indices valid for both 468 and 478 points). "R"/"L" are the signer's
# anatomical right/left. Indices follow the canonical face-mesh map; check them visually once on a real frame.
FACE_SUBSET: dict[str, tuple[int, ...]] = {
    "nose_chin": (1, 152),                     # nose tip (reference point), chin
    "lips": (61, 291, 0, 17, 13, 14),          # mouth corners R/L, outer upper/lower lip, inner upper/lower lip
    "brow_R": (70, 105, 107),                  # outer -> inner
    "brow_L": (300, 334, 336),                 # outer -> inner
    "eye_R": (33, 133, 159, 145),              # outer corner, inner corner, upper lid, lower lid
    "eye_L": (263, 362, 386, 374),             # outer corner, inner corner, upper lid, lower lid
}
FACE_SUBSET_IDX: tuple[int, ...] = tuple(i for grp in FACE_SUBSET.values() for i in grp)
FACE_NOSE_TIP = 1
FACE_EYE_OUTER = (33, 263)  # inter-ocular distance = face scale
FACE_MIRROR_PAIRS: tuple[tuple[int, int], ...] = (
    (61, 291), (70, 300), (105, 334), (107, 336), (33, 263), (133, 362), (159, 386), (145, 374),
)
FULL_FACE_SIZES = (468, 478)

FALLBACK_SHOULDER_WIDTH = 0.25  # in image widths, used only when no frame of the sequence has a pose
PARTS = ("left", "right", "pose", "face")
PART_NONE = -1  # channel without a part (always valid)

SEQ_ARRAY_KEYS = ("pose", "left", "right", "face", "pose_mask", "left_mask", "right_mask", "face_mask")


# --- configuration ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """Feature switches (the E5 ablations toggle use_pose / use_face / normalize / hand_local)."""

    T: int = 32                      # frames after resampling
    normalize: bool = True           # shoulder-based origin + scale (off = aspect-corrected image coordinates)
    align_rotation: bool = False     # rotate so that the shoulder line is horizontal
    hand_local: bool = True          # wrist-centred, palm-scaled hand shape + wrist position
    palm_scale: str = "sequence"     # "sequence" (median palm size) | "frame" (per frame, floored at 0.5 x median)
    use_pose: bool = True            # upper-body pose subset
    use_face: bool = False           # face subset (zeros + mask 0 when the source has no face, F = 0)
    use_z: bool = False              # include z (depth) channels; x, y only by default
    velocities: bool = True          # first differences on the resampled time axis
    max_gap_fill: int = 0            # linearly fill interior gaps of <= this many frames before resampling

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "FeatureConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown feature options: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        payload = json.dumps({"v": FEATURES_VERSION, **self.to_dict()}, sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()[:10]


@dataclass
class FeatureLayout:
    """Describes the D channels of X: names, part of each channel, mask channels and named groups."""

    names: list[str]
    parts: np.ndarray                  # [D] int: index into PARTS, or PART_NONE
    mask_channels: dict[str, int]      # part name -> channel index of its mask
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # group name -> channel indices

    @property
    def dim(self) -> int:
        return len(self.names)

    def channel_mask_index(self) -> np.ndarray:
        """[D] int: index of the mask channel that gates each channel, or -1 (always valid / mask channels)."""
        out = np.full(self.dim, -1, dtype=np.int64)
        mask_set = set(self.mask_channels.values())
        for c, p in enumerate(self.parts):
            if p != PART_NONE and c not in mask_set:
                out[c] = self.mask_channels[PARTS[p]]
        return out

    def frame_mask(self, X: np.ndarray) -> np.ndarray:
        """Frame validity from the mask channels of X [..., T, D]: any hand or the pose present."""
        idx = [self.mask_channels[p] for p in ("left", "right", "pose") if p in self.mask_channels]
        return (X[..., idx] > 0.5).any(axis=-1)


def _coord_names(c: int) -> tuple[str, ...]:
    return ("x", "y", "z")[:c]


def feature_layout(cfg: FeatureConfig) -> FeatureLayout:
    c = 3 if cfg.use_z else 2
    names: list[str] = []
    parts: list[int] = []
    groups: dict[str, list[int]] = {}

    def add(group: str, part: str, labels: list[str]):
        start = len(names)
        names.extend(labels)
        parts.extend([PARTS.index(part)] * len(labels))
        groups.setdefault(group, []).extend(range(start, len(names)))

    for hand in ("left", "right"):
        if cfg.hand_local:
            add(f"{hand}_local", hand, [f"{hand}_loc{j}_{a}" for j in range(1, 21) for a in _coord_names(c)])
            add(f"{hand}_global", hand, [f"{hand}_wrist_{a}" for a in _coord_names(c)])
        else:
            add(f"{hand}_global", hand, [f"{hand}_{j}_{a}" for j in range(21) for a in _coord_names(c)])
    if cfg.use_pose:
        add("pose", "pose", [f"pose{j}_{a}" for j in POSE_UPPER_BODY for a in _coord_names(c)])
    if cfg.use_face:
        add("face", "face", [f"face{j}_{a}" for j in FACE_SUBSET_IDX if j != FACE_NOSE_TIP for a in _coord_names(c)])
    n_pos = len(names)
    groups["position"] = list(range(n_pos))
    groups["hands"] = [i for g in ("left_local", "left_global", "right_local", "right_global") for i in groups.get(g, [])]
    if cfg.velocities:
        start = len(names)
        names.extend([f"d_{n}" for n in names[:n_pos]])
        parts.extend(parts[:n_pos])
        groups["velocity"] = list(range(start, len(names)))
    mask_channels: dict[str, int] = {}
    for part in PARTS:
        if part == "pose" and not cfg.use_pose:
            continue
        if part == "face" and not cfg.use_face:
            continue
        mask_channels[part] = len(names)
        names.append(f"mask_{part}")
        parts.append(PARTS.index(part))
    groups["mask"] = list(mask_channels.values())
    return FeatureLayout(
        names=names,
        parts=np.asarray(parts, dtype=np.int64),
        mask_channels=mask_channels,
        groups={k: np.asarray(v, dtype=np.int64) for k, v in groups.items()},
    )


# --- sequence helpers ---------------------------------------------------------------------------------------------
def make_sequence(
    pose: np.ndarray | None = None,
    left: np.ndarray | None = None,
    right: np.ndarray | None = None,
    face: np.ndarray | None = None,
    pose_mask: np.ndarray | None = None,
    left_mask: np.ndarray | None = None,
    right_mask: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
    image_wh: tuple[float, float] = (1.0, 1.0),
    fps: float = 25.0,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a contract-format sequence dict (e.g. from live MediaPipe output). Missing parts -> zeros, mask False.

    Masks default to "detected where any coordinate is non-zero". pose may be [n, 33, 3] (visibility set to 1).
    """
    n = next((a.shape[0] for a in (pose, left, right, face) if a is not None), 0)

    def arr(a, shape):
        return np.zeros((n, *shape), np.float32) if a is None else np.asarray(a, dtype=np.float32)

    pose_a = arr(pose, (33, 4))
    if pose_a.shape[-1] == 3:
        pose_a = np.concatenate([pose_a, np.ones((*pose_a.shape[:-1], 1), np.float32)], axis=-1)
    left_a, right_a = arr(left, (21, 3)), arr(right, (21, 3))
    face_a = arr(face, (0, 3))

    def msk(m, a, k=3):
        if m is not None:
            return np.asarray(m, dtype=bool)
        if a.shape[1] == 0:
            return np.zeros(n, dtype=bool)
        return np.abs(a[..., :k]).reshape(n, -1).sum(axis=1) > 0

    m = dict(meta or {})
    m.setdefault("image_wh", [float(image_wh[0]), float(image_wh[1])])
    m.setdefault("fps", float(fps))
    m["n_frames"] = int(n)
    return {
        "pose": pose_a, "left": left_a, "right": right_a, "face": face_a,
        "pose_mask": msk(pose_mask, pose_a, 2), "left_mask": msk(left_mask, left_a),
        "right_mask": msk(right_mask, right_a), "face_mask": msk(face_mask, face_a),
        "meta": m,
    }


def n_frames(seq: Mapping[str, Any]) -> int:
    return int(np.asarray(seq["pose"]).shape[0])


def slice_sequence(seq: Mapping[str, Any], start: int, stop: int) -> dict[str, Any]:
    """Frames [start, stop) of a sequence (used for sliding windows)."""
    out = {k: np.asarray(seq[k])[start:stop] for k in SEQ_ARRAY_KEYS}
    meta = dict(seq.get("meta", {}))
    meta["n_frames"] = int(out["pose"].shape[0])
    out["meta"] = meta
    return out


def copy_sequence(seq: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: np.array(seq[k], copy=True) for k in SEQ_ARRAY_KEYS}
    out["meta"] = dict(seq.get("meta", {}))
    return out


def aspect_ratio(seq: Mapping[str, Any]) -> float:
    """h / w from meta.image_wh (1.0 if unknown)."""
    wh = seq.get("meta", {}).get("image_wh") or (1.0, 1.0)
    w, h = float(wh[0]), float(wh[1])
    return h / w if w > 0 and h > 0 else 1.0


def face_subset(face: np.ndarray) -> np.ndarray:
    """[n, F, 3] -> [n, len(FACE_SUBSET_IDX), 3]. Accepts a full mesh (468/478) or an already-reduced subset."""
    F = face.shape[1]
    if F in FULL_FACE_SIZES:
        return face[:, list(FACE_SUBSET_IDX)]
    if F == len(FACE_SUBSET_IDX):
        return face
    if F == 0:
        return np.zeros((face.shape[0], len(FACE_SUBSET_IDX), 3), dtype=np.float32)
    raise ValueError(f"unexpected number of face landmarks: {F}")


# --- geometry -----------------------------------------------------------------------------------------------------
def shoulder_stats(pose_xy: np.ndarray, pose_mask: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """(robust mean shoulder midpoint [2], median shoulder width, circular-mean shoulder angle) over detected frames.

    pose_xy are aspect-corrected. Returns None when no frame has a usable pose.
    """
    valid = np.asarray(pose_mask, dtype=bool)
    if not valid.any():
        return None
    ls, rs = pose_xy[valid, POSE_L_SHOULDER], pose_xy[valid, POSE_R_SHOULDER]
    width = np.linalg.norm(ls - rs, axis=-1)
    ok = width > 1e-6
    if not ok.any():
        return None
    ls, rs, width = ls[ok], rs[ok], width[ok]
    mid = (ls + rs) / 2.0
    med_w = float(np.median(width))
    # Robust *and* rotation-equivariant origin: mean of the midpoints within 0.5 shoulder widths of the
    # coordinate-wise median (a plain coordinate-wise median is not rotation-equivariant).
    inl = np.linalg.norm(mid - np.median(mid, axis=0), axis=-1) <= 0.5 * med_w
    origin = mid[inl].mean(axis=0) if inl.any() else np.median(mid, axis=0)
    v = ls - rs  # signer's right shoulder -> left shoulder: points to +x in a frontal, non-mirrored image
    ang = np.arctan2(v[:, 1], v[:, 0])
    angle = float(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))
    return origin.astype(np.float64), med_w, angle


def normalization_params(seq: Mapping[str, Any], align_rotation: bool) -> tuple[np.ndarray, float, np.ndarray]:
    """origin [2], scale, rotation R [2, 2] in aspect-corrected coordinates: p_norm = R @ (p - origin) / scale."""
    ar = aspect_ratio(seq)
    pose_xy = np.asarray(seq["pose"], dtype=np.float64)[..., :2] * np.array([1.0, ar])
    stats = shoulder_stats(pose_xy, seq["pose_mask"])
    if stats is None:  # documented fallback: image centre, typical shoulder width, no rotation
        return np.array([0.5, 0.5 * ar]), FALLBACK_SHOULDER_WIDTH, np.eye(2)
    origin, width, angle = stats
    R = np.eye(2)
    if align_rotation:
        c, s = np.cos(-angle), np.sin(-angle)
        R = np.array([[c, -s], [s, c]])
    return origin, width, R


def _transform(points: np.ndarray, mask: np.ndarray, ar: float, origin: np.ndarray, scale: float,
               R: np.ndarray, normalize: bool) -> np.ndarray:
    """[n, J, >=3] contract coordinates -> [n, J, 3] float64 (aspect-corrected, optionally normalized)."""
    p = np.array(points[..., :3], dtype=np.float64)
    p[..., 1] *= ar
    if normalize:
        p[..., :2] = (p[..., :2] - origin) @ R.T / scale
        p[..., 2] /= scale
    p[~np.asarray(mask, dtype=bool)] = 0.0
    return p


# --- temporal ops -------------------------------------------------------------------------------------------------
def fill_gaps(values: np.ndarray, mask: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate interior gaps of at most max_gap frames. values [n, C], mask [n]."""
    mask = np.asarray(mask, dtype=bool)
    if max_gap <= 0 or mask.all() or not mask.any():
        return values, mask
    values, mask = values.copy(), mask.copy()
    idx = np.flatnonzero(mask)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            w = (np.arange(1, gap + 1) / (gap + 1))[:, None]
            values[a + 1:b] = (1 - w) * values[a] + w * values[b]
            mask[a + 1:b] = True
    return values, mask


def interp_masked(values: np.ndarray, mask: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask-aware linear interpolation of values [n, ...] at fractional frame times t [m].

    Both neighbours valid -> linear interpolation; one valid -> that neighbour's value; none -> zeros, mask False.
    """
    values = np.asarray(values)
    mask = np.asarray(mask, dtype=bool)
    n = values.shape[0]
    m = len(t)
    out_shape = (m, *values.shape[1:])
    if n == 0:
        return np.zeros(out_shape, dtype=values.dtype), np.zeros(m, dtype=bool)
    t = np.clip(np.asarray(t, dtype=np.float64), 0, n - 1)
    i0 = np.floor(t).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    w = t - i0
    m0, m1 = mask[i0], mask[i1]
    w = np.where(m0 & m1, w, np.where(m1, 1.0, 0.0))  # only one valid neighbour -> use it
    shape = (m,) + (1,) * (values.ndim - 1)
    out = (1 - w).reshape(shape) * values[i0] + w.reshape(shape) * values[i1]
    valid = m0 | m1
    out[~valid] = 0
    return out.astype(values.dtype, copy=False), valid


def resample_masked(values: np.ndarray, mask: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample [n, ...] to T frames uniformly spanning the sequence (first and last frame kept)."""
    n = np.asarray(values).shape[0]
    t = np.linspace(0, max(n - 1, 0), T)
    return interp_masked(values, mask, t)


def velocities(P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """First differences along time; zero at t = 0 and where the part is missing at t or t-1."""
    V = np.zeros_like(P)
    V[1:] = P[1:] - P[:-1]
    ok = np.zeros(len(mask), dtype=bool)
    ok[1:] = mask[1:] & mask[:-1]
    V[~ok] = 0
    return V


# --- main entry points --------------------------------------------------------------------------------------------
def _hand_features(hand: np.ndarray, mask: np.ndarray, cfg: FeatureConfig, c: int) -> np.ndarray:
    """hand [n, 21, 3] (normalized) -> [n, Dh] per-frame features."""
    n = hand.shape[0]
    if not cfg.hand_local:
        return hand[..., :c].reshape(n, -1)
    wrist = hand[:, HAND_WRIST]
    rel = hand - wrist[:, None]
    palm = np.linalg.norm(rel[:, HAND_MIDDLE_MCP, :c], axis=-1)  # 2D, or 3D with use_z
    ok = mask & (palm > 1e-9)
    med = float(np.median(palm[ok])) if ok.any() else 1.0
    if med <= 1e-9:
        med = 1.0
    if cfg.palm_scale == "frame":
        s = np.where(ok, np.maximum(palm, 0.5 * med), med)
    elif cfg.palm_scale == "sequence":
        s = np.full(n, med)
    else:
        raise ValueError(f"palm_scale must be 'sequence' or 'frame', got {cfg.palm_scale!r}")
    local = rel[:, 1:, :c] / s[:, None, None]
    feats = np.concatenate([local.reshape(n, -1), wrist[:, :c]], axis=1)
    feats[~mask] = 0
    return feats


def _face_features(face_n: np.ndarray, mask: np.ndarray, c: int) -> np.ndarray:
    """face_n [n, len(FACE_SUBSET_IDX), 3] normalized -> relative to the nose tip, in inter-ocular distances."""
    n = face_n.shape[0]
    pos = {j: k for k, j in enumerate(FACE_SUBSET_IDX)}
    rel = face_n - face_n[:, pos[FACE_NOSE_TIP]][:, None]
    iod = np.linalg.norm(face_n[:, pos[FACE_EYE_OUTER[0]], :2] - face_n[:, pos[FACE_EYE_OUTER[1]], :2], axis=-1)
    ok = mask & (iod > 1e-9)
    scale = float(np.median(iod[ok])) if ok.any() else 1.0
    keep = [k for k, j in enumerate(FACE_SUBSET_IDX) if j != FACE_NOSE_TIP]
    feats = (rel[:, keep, :c] / scale).reshape(n, -1)
    feats[~mask] = 0
    return feats


def compute_features(seq: Mapping[str, Any], cfg: FeatureConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One sequence (contract dict) -> X [cfg.T, D] float32, frame_mask [cfg.T] bool. See module docstring."""
    cfg = cfg or FeatureConfig()
    c = 3 if cfg.use_z else 2
    ar = aspect_ratio(seq)
    if cfg.normalize:
        origin, scale, R = normalization_params(seq, cfg.align_rotation)
    else:
        origin, scale, R = np.zeros(2), 1.0, np.eye(2)

    masks = {p: np.asarray(seq[f"{p}_mask"], dtype=bool) for p in PARTS}
    face = np.asarray(seq["face"])
    if face.shape[1] == 0:  # the source has no face landmarks
        masks["face"] = np.zeros(face.shape[0], dtype=bool)
    per_part: list[tuple[str, np.ndarray]] = []  # (part, per-frame features [n, Dp])
    for hand in ("left", "right"):
        h = _transform(seq[hand], masks[hand], ar, origin, scale, R, cfg.normalize)
        per_part.append((hand, _hand_features(h, masks[hand], cfg, c)))
    if cfg.use_pose:
        p = _transform(np.asarray(seq["pose"])[:, list(POSE_UPPER_BODY)], masks["pose"], ar, origin, scale, R,
                       cfg.normalize)
        per_part.append(("pose", p[..., :c].reshape(p.shape[0], -1)))
    if cfg.use_face:
        f = _transform(face_subset(face), masks["face"], ar, origin, scale, R, cfg.normalize)
        per_part.append(("face", _face_features(f, masks["face"], c)))

    pos_blocks, vel_blocks, mask_cols = [], [], {}
    for part, F in per_part:
        F, m = fill_gaps(F, masks[part], cfg.max_gap_fill)
        Fr, mr = resample_masked(F, m, cfg.T)
        pos_blocks.append(Fr)
        if cfg.velocities:
            vel_blocks.append(velocities(Fr, mr))
        mask_cols[part] = mr
    cols = pos_blocks + vel_blocks
    for part in PARTS:
        if part in mask_cols:
            cols.append(mask_cols[part][:, None].astype(np.float64))
    X = np.concatenate(cols, axis=1).astype(np.float32)
    frame_mask = mask_cols["left"] | mask_cols["right"]
    if "pose" in mask_cols:
        frame_mask = frame_mask | mask_cols["pose"]
    return X, frame_mask


def window_features(seq: Mapping[str, Any], cfg: FeatureConfig | None = None, end: int | None = None,
                    length: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Features of the window of `length` frames ending (exclusive) at `end` (defaults: the last frames / all).

    Used by the webcam demo on its ring buffer: normalization statistics are computed inside the window only.
    """
    n = n_frames(seq)
    end = n if end is None else min(int(end), n)
    start = 0 if length is None else max(0, end - int(length))
    return compute_features(slice_sequence(seq, start, end), cfg)


def sliding_window_features(seq: Mapping[str, Any], cfg: FeatureConfig | None, length: int, stride: int
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All windows of `length` frames with step `stride` -> X [W, T, D], M [W, T], start frames [W]."""
    cfg = cfg or FeatureConfig()
    n = n_frames(seq)
    starts = np.arange(0, max(n - length, 0) + 1, max(int(stride), 1))
    Xs, Ms = [], []
    for s in starts:
        X, M = compute_features(slice_sequence(seq, int(s), int(s) + length), cfg)
        Xs.append(X)
        Ms.append(M)
    D = feature_layout(cfg).dim
    if not Xs:
        return np.zeros((0, cfg.T, D), np.float32), np.zeros((0, cfg.T), bool), starts
    return np.stack(Xs), np.stack(Ms), starts


# --- standardization (fit on training features, stored in the checkpoint, reused by the demo) ----------------------
@dataclass
class Standardizer:
    """Per-channel z-score over *valid* entries; missing parts stay exactly 0 after transform; masks untouched."""

    mean: np.ndarray
    std: np.ndarray
    gate: np.ndarray  # [D] index of the gating mask channel, or -1

    @classmethod
    def fit(cls, X: np.ndarray, layout: FeatureLayout, eps: float = 1e-6) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64).reshape(-1, X.shape[-1])
        gate = layout.channel_mask_index()
        mask_ch = set(layout.mask_channels.values())
        D = X.shape[1]
        mean, std = np.zeros(D), np.ones(D)
        for ch in range(D):
            if gate[ch] < 0:
                if ch in mask_ch:
                    continue  # mask channels are left as 0/1
                col = X[:, ch]
            else:
                col = X[X[:, gate[ch]] > 0.5, ch]
            if col.size:
                mean[ch] = col.mean()
                std[ch] = max(col.std(), eps)
        return cls(mean.astype(np.float32), std.astype(np.float32), gate)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Z = (X - self.mean) / self.std
        gated = self.gate >= 0
        valid = X[..., np.where(gated, self.gate, 0)] > 0.5
        Z = np.where(gated & ~valid, 0.0, Z)
        return Z.astype(np.float32)

    def to_dict(self) -> dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "gate": self.gate.tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Standardizer":
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32),
                   np.asarray(d["gate"], np.int64))
