"""Training augmentations and test-time degradations on *raw* contract sequences (pure numpy).

Everything here maps a sequence dict to a new sequence dict *before* `features.compute_features`, so augmented
and degraded inputs go through exactly the same feature code as clean ones.

Notes on what survives the feature pipeline:
- rotation is removed again by features with align_rotation=True (then it only adds interpolation noise);
- an isotropic scale would be removed by the shoulder-width normalization, so `random_scale` scales x and y
  independently (body proportions / camera distortion);
- a uniform speed change would be removed by resampling to T frames, so `temporal_speed` uses a two-segment
  piecewise-linear time warp (different speed in the first and second part of the sign);
- `landmark_dropout` drops whole hands (or the face) in random frames, which is how MediaPipe fails;
  dropping single joints would create hands MediaPipe never outputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np

from landmark_signs.features import (
    FACE_MIRROR_PAIRS,
    FACE_SUBSET_IDX,
    FULL_FACE_SIZES,
    POSE_MIRROR_PAIRS,
    aspect_ratio,
    copy_sequence,
    interp_masked,
    n_frames,
    shoulder_stats,
)

_COORD_PARTS = ("pose", "left", "right", "face")


@dataclass(frozen=True)
class AugmentConfig:
    enabled: bool = True
    bank_size: int = 10            # augmented copies precomputed per training sequence (see train.py)
    bank_min_samples: int = 0      # ... at least this many in total (more copies for tiny training sets)
    rotation_deg: float = 15.0     # uniform in [-r, r] around the shoulder midpoint; 0 disables
    scale: float = 0.10            # x and y scaled independently by U[1 - s, 1 + s]; 0 disables
    speed_min: float = 0.8         # two-segment time warp, each segment speed in [speed_min, speed_max]
    speed_max: float = 1.2
    speed_p: float = 0.8
    hand_dropout: float = 0.10     # per-hand, per-frame drop probability (whole hand: all 21 points at once)
    hand_dropout_p: float = 0.5
    hand_dropout_burst: float = 1.0  # mean length (frames) of a dropped run; 1 = independent frames
    jitter: float = 0.01           # Gaussian sigma in shoulder widths
    jitter_p: float = 0.5
    mirror_p: float = 0.0          # horizontal mirroring + left/right swap (ablation only; OFF by default)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "AugmentConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown augment options: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- helpers ------------------------------------------------------------------------------------------------------
def _centre_and_width(seq: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """Median shoulder midpoint (aspect-corrected) and shoulder width; image centre / 0.25 if no pose."""
    ar = aspect_ratio(seq)
    pose_xy = np.asarray(seq["pose"], dtype=np.float64)[..., :2] * np.array([1.0, ar])
    stats = shoulder_stats(pose_xy, seq["pose_mask"])
    if stats is None:
        return np.array([0.5, 0.5 * ar]), 0.25
    return stats[0], stats[1]


def _apply_xy(seq: dict, fn) -> dict:
    """Apply fn(points_xy_aspect_corrected [..., 2]) to the valid points of every part, in place."""
    ar = aspect_ratio(seq)
    for part in _COORD_PARTS:
        a = seq[part]
        if a.shape[1] == 0:
            continue
        m = np.asarray(seq[f"{part}_mask"], dtype=bool)
        if not m.any():
            continue
        xy = a[m, :, :2].astype(np.float64)
        xy[..., 1] *= ar
        xy = fn(xy)
        xy[..., 1] /= ar
        a[m, :, :2] = xy.astype(a.dtype)
    return seq


def _drop_frames(seq: dict, part: str, drop: np.ndarray) -> None:
    seq[part][drop] = 0
    seq[f"{part}_mask"] = np.asarray(seq[f"{part}_mask"], dtype=bool) & ~drop


# --- geometric augmentations --------------------------------------------------------------------------------------
def rotate(seq: Mapping[str, Any], angle_deg: float) -> dict:
    """In-plane rotation of all landmarks around the shoulder midpoint (aspect-corrected space)."""
    out = copy_sequence(seq)
    c0, _ = _centre_and_width(out)
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return _apply_xy(out, lambda p: (p - c0) @ R.T + c0)


def scale_xy(seq: Mapping[str, Any], sx: float, sy: float) -> dict:
    """Scale x and y around the shoulder midpoint; z is scaled by sx (MediaPipe z follows the x scale)."""
    out = copy_sequence(seq)
    c0, _ = _centre_and_width(out)
    _apply_xy(out, lambda p: (p - c0) * np.array([sx, sy]) + c0)
    for part in ("pose", "left", "right", "face"):
        if out[part].shape[1]:
            out[part][..., 2] *= sx
    return out


def time_warp(seq: Mapping[str, Any], src_times: np.ndarray) -> dict:
    """Resample every array at fractional source frame times (mask-aware linear interpolation)."""
    out: dict[str, Any] = {}
    for part in _COORD_PARTS:
        vals, m = interp_masked(np.asarray(seq[part]), np.asarray(seq[f"{part}_mask"], bool), src_times)
        out[part], out[f"{part}_mask"] = vals.astype(np.float32), m
    if np.asarray(seq["face"]).shape[1] == 0:
        out["face_mask"] = np.zeros(len(src_times), dtype=bool)
    out["meta"] = dict(seq.get("meta", {}))
    out["meta"]["n_frames"] = int(len(src_times))
    return out


def temporal_speed(seq: Mapping[str, Any], rng: np.random.Generator, lo: float = 0.8, hi: float = 1.2) -> dict:
    """Two-segment piecewise-linear time warp: speeds s1, s2 ~ U[lo, hi] before / after a random split point."""
    n = n_frames(seq)
    if n < 4:
        return copy_sequence(seq)
    split = rng.uniform(0.3, 0.7) * (n - 1)
    s1, s2 = rng.uniform(lo, hi, size=2)
    d1, d2 = split / s1, (n - 1 - split) / s2          # output durations of the two segments (in frames)
    m = max(int(round(d1 + d2)) + 1, 2)
    t_out = np.linspace(0, d1 + d2, m)
    src = np.where(t_out <= d1, t_out * s1, split + (t_out - d1) * s2)
    return time_warp(seq, np.clip(src, 0, n - 1))


def jitter(seq: Mapping[str, Any], rng: np.random.Generator, sigma_rel: float) -> dict:
    """Gaussian noise on x, y of every detected landmark, sigma = sigma_rel x shoulder width."""
    out = copy_sequence(seq)
    if sigma_rel <= 0:
        return out
    _, width = _centre_and_width(out)
    sigma = sigma_rel * width
    return _apply_xy(out, lambda p: p + rng.normal(0.0, sigma, p.shape))


def dropout_mask(rng: np.random.Generator, n: int, p: float, burst: float = 1.0) -> np.ndarray:
    """Frames to drop, a fraction p on average. burst = mean length of a dropped run: 1 -> independent Bernoulli
    frames; > 1 -> a two-state Markov chain (P(drop -> keep) = 1 / burst, stationary drop fraction p), which mimics
    a tracker that loses a hand for a while (MediaPipe Tasks in VIDEO mode)."""
    if p <= 0:
        return np.zeros(n, dtype=bool)
    if burst <= 1 or p >= 1:
        return rng.random(n) < p
    b = 1.0 / burst
    a = min(1.0, p * b / (1.0 - p))
    u = rng.random(n + 1)
    out = np.zeros(n, dtype=bool)
    state = bool(u[0] < p)
    for t in range(n):
        out[t] = state
        state = bool(u[t + 1] >= b) if state else bool(u[t + 1] < a)
    return out


def landmark_dropout(seq: Mapping[str, Any], rng: np.random.Generator, p_hand: float, p_face: float = 0.0,
                     burst: float = 1.0) -> dict:
    """Drop each hand (and optionally the face) independently in random frames (see dropout_mask)."""
    out = copy_sequence(seq)
    n = n_frames(out)
    for part in ("left", "right"):
        _drop_frames(out, part, dropout_mask(rng, n, p_hand, burst))
    if p_face > 0 and out["face"].shape[1]:
        _drop_frames(out, "face", dropout_mask(rng, n, p_face, burst))
    return out


def mirror(seq: Mapping[str, Any]) -> dict:
    """Horizontal mirror (x -> 1 - x) + swap of the signer's left/right (hands, pose pairs, face-subset pairs).

    Only the face points of FACE_SUBSET are swapped correctly (the full mesh symmetry table is not needed).
    Ablation only: mirroring changes the dominant hand.
    """
    out = copy_sequence(seq)
    for part in _COORD_PARTS:
        a = out[part]
        if a.shape[1] == 0:
            continue
        m = np.asarray(out[f"{part}_mask"], bool)
        a[m, :, 0] = 1.0 - a[m, :, 0]
    out["left"], out["right"] = out["right"], out["left"]
    out["left_mask"], out["right_mask"] = out["right_mask"], out["left_mask"]
    pose = out["pose"]
    for i, j in POSE_MIRROR_PAIRS:
        pose[:, [i, j]] = pose[:, [j, i]]
    face = out["face"]
    F = face.shape[1]
    if F:
        if F in FULL_FACE_SIZES:
            pos = {k: k for k in FACE_SUBSET_IDX}
        else:  # already reduced to the subset
            pos = {k: i for i, k in enumerate(FACE_SUBSET_IDX)}
        for i, j in FACE_MIRROR_PAIRS:
            a, b = pos[i], pos[j]
            face[:, [a, b]] = face[:, [b, a]]
    return out


def augment_sequence(seq: Mapping[str, Any], rng: np.random.Generator, cfg: AugmentConfig) -> dict:
    """The training augmentation chain (each op drawn from rng)."""
    out = copy_sequence(seq)
    if not cfg.enabled:
        return out
    if cfg.mirror_p > 0 and rng.random() < cfg.mirror_p:
        out = mirror(out)
    if cfg.speed_max > 0 and rng.random() < cfg.speed_p:
        out = temporal_speed(out, rng, cfg.speed_min, cfg.speed_max)
    if cfg.rotation_deg > 0:
        out = rotate(out, rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    if cfg.scale > 0:
        sx, sy = rng.uniform(1 - cfg.scale, 1 + cfg.scale, size=2)
        out = scale_xy(out, sx, sy)
    if cfg.hand_dropout > 0 and rng.random() < cfg.hand_dropout_p:
        out = landmark_dropout(out, rng, cfg.hand_dropout, burst=cfg.hand_dropout_burst)
    if cfg.jitter > 0 and rng.random() < cfg.jitter_p:
        out = jitter(out, rng, cfg.jitter)
    return out


# --- test-time degradations (E3) ----------------------------------------------------------------------------------
def drop_fps(seq: Mapping[str, Any], target_fps: float) -> dict:
    """Simulate a lower camera frame rate by keeping the frames nearest to a target_fps grid (no interpolation)."""
    src_fps = float(seq.get("meta", {}).get("fps", 25.0))
    n = n_frames(seq)
    if target_fps >= src_fps or n == 0:
        return copy_sequence(seq)
    keep = np.unique(np.round(np.arange(0, n - 0.5, src_fps / target_fps)).astype(np.int64))
    keep = keep[keep < n]
    out = {k: np.array(np.asarray(seq[k])[keep]) for k in ("pose", "left", "right", "face", "pose_mask",
                                                              "left_mask", "right_mask", "face_mask")}
    out["meta"] = dict(seq.get("meta", {}))
    out["meta"].update(fps=float(target_fps), n_frames=int(len(keep)))
    return out


def hand_dropout_frames(seq: Mapping[str, Any], rng: np.random.Generator, rate: float) -> dict:
    """Remove each hand's detection in exactly round(rate * n) randomly chosen frames (independently per hand)."""
    out = copy_sequence(seq)
    n = n_frames(out)
    k = int(round(rate * n))
    if k <= 0:
        return out
    for part in ("left", "right"):
        drop = np.zeros(n, dtype=bool)
        drop[rng.choice(n, size=k, replace=False)] = True
        _drop_frames(out, part, drop)
    return out


def degrade(seq: Mapping[str, Any], rng: np.random.Generator, fps: float | None = None, hand_dropout: float = 0.0,
            jitter_rel: float = 0.0) -> dict:
    """E3 test-time degradation: frame dropping -> hand dropout -> jitter (sigma in shoulder widths)."""
    out = copy_sequence(seq)
    if fps:
        out = drop_fps(out, fps)
    if hand_dropout > 0:
        out = hand_dropout_frames(out, rng, hand_dropout)
    if jitter_rel > 0:
        out = jitter(out, rng, jitter_rel)
    return out
