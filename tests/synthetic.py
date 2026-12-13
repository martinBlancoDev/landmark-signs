"""Synthetic LSU-DS-like dataset in the data-contract format (docs/data_contract.md), for tests and smoke runs.

Classes differ by the trajectory of the hands (circle / vertical / horizontal / diagonal, one- or two-handed),
the hand shape (finger curl) and the hand orientation, so a working pipeline separates them easily; signers differ
by body position, size, roll angle, speed and noise, like real signers do.

    uv run python tests/synthetic.py C:/tmp/synth --signers 4 --classes 4 --reps 2 --cameras 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_WH = (1280, 1024)

# Canonical right hand in palm units (wrist -> middle MCP = 1), fingers pointing up (-y).
_MCP = {"thumb": (-0.35, -0.25), "index": (-0.3, -0.95), "middle": (0.0, -1.0), "ring": (0.25, -0.95),
        "pinky": (0.45, -0.85)}
_DIR = {"thumb": (-0.7, -0.7), "index": (-0.1, -1.0), "middle": (0.0, -1.0), "ring": (0.1, -1.0),
        "pinky": (0.2, -1.0)}
_LEN = (0.45, 0.3, 0.25)


def canonical_hand(curl: float) -> np.ndarray:
    pts = [np.zeros(2)]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        base = np.array(_MCP[finger])
        d = np.array(_DIR[finger]) / np.linalg.norm(_DIR[finger])
        f = 1.0 - 0.8 * curl if finger != "thumb" else 1.0 - 0.3 * curl
        pts.append(base)
        cur = base.copy()
        for seg in _LEN:
            cur = cur + d * seg * f
            pts.append(cur.copy())
    hand = np.stack(pts)  # [21, 2]
    z = -0.05 * np.arange(21) / 20.0
    return np.concatenate([hand, z[:, None]], axis=1)


def _rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _trajectory(c: int, u: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Right-hand (and optional left-hand) wrist path in body units (shoulder width 1, y down)."""
    base = np.array([-0.35 + 0.25 * (c % 3), 0.2 - 0.25 * ((c // 3) % 3)])
    kind, freq = c % 4, 1 + (c // 4) % 2
    ph = 2 * np.pi * freq * u
    if kind == 0:
        off = 0.3 * np.stack([np.cos(ph), np.sin(ph)], 1)
    elif kind == 1:
        off = 0.35 * np.stack([np.zeros_like(ph), np.sin(ph)], 1)
    elif kind == 2:
        off = 0.35 * np.stack([np.sin(ph), np.zeros_like(ph)], 1)
    else:
        off = 0.3 * np.stack([np.sin(ph), np.sin(ph)], 1)
    right = base + off
    left = None
    if c % 2 == 1:  # two-handed sign: the left hand mirrors the right one
        left = right * np.array([-1.0, 1.0])
    return right, left


def synth_sequence(rng: np.random.Generator, signer: int, c: int, camera: int = 0, with_face: bool = False,
                   p_miss: float = 0.03) -> dict:
    srng = np.random.default_rng([signer, 7])  # signer-specific body
    sw = 0.22 * srng.uniform(0.85, 1.15)       # shoulder width in image widths
    centre = np.array([0.5 + srng.uniform(-0.05, 0.05), 0.45 + srng.uniform(-0.04, 0.04)])
    roll = np.deg2rad(srng.uniform(-5, 5))
    speed = srng.uniform(0.85, 1.15)
    n = int(rng.integers(40, 70) / speed)
    u = np.linspace(0, 1, n)

    # envelope: rest -> sign (u in [0.2, 0.8]) -> rest
    env = np.clip(np.minimum(u / 0.2, (1 - u) / 0.2), 0, 1)[:, None]
    uu = np.clip((u - 0.2) / 0.6, 0, 1)
    r_path, l_path = _trajectory(c, uu)
    rest_r, rest_l = np.array([-0.4, 1.8]), np.array([0.4, 1.8])
    r_wrist = rest_r + env * (r_path - rest_r)
    l_wrist = rest_l + env * ((l_path if l_path is not None else rest_l) - rest_l)

    body = {0: (0, -0.9), 1: (0.1, -1.0), 2: (0.15, -1.0), 3: (0.2, -1.0), 4: (-0.1, -1.0), 5: (-0.15, -1.0),
            6: (-0.2, -1.0), 7: (0.35, -0.9), 8: (-0.35, -0.9), 9: (0.1, -0.75), 10: (-0.1, -0.75),
            11: (0.5, 0.0), 12: (-0.5, 0.0), 23: (0.35, 2.2), 24: (-0.35, 2.2), 25: (0.35, 3.2), 26: (-0.35, 3.2),
            27: (0.35, 4.2), 28: (-0.35, 4.2), 29: (0.3, 4.3), 30: (-0.3, 4.3), 31: (0.4, 4.4), 32: (-0.4, 4.4)}
    pose = np.zeros((n, 33, 2))
    for j, xy in body.items():
        pose[:, j] = xy
    pose[:, 15], pose[:, 16] = l_wrist, r_wrist
    pose[:, 13] = (pose[:, 11] + l_wrist) / 2 + np.array([0.15, 0.1])
    pose[:, 14] = (pose[:, 12] + r_wrist) / 2 + np.array([-0.15, 0.1])
    for j, w in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):
        pose[:, j] = pose[:, w] + np.array([0.0, -0.15])

    palm = 0.35
    curl = (c * 0.37) % 1.0
    orient = np.deg2rad(-30 + 25 * (c % 3))
    hand_r = canonical_hand(curl)
    hand_l = hand_r * np.array([-1.0, 1.0, 1.0])
    R_r, R_l = _rot(orient), _rot(-orient)

    def place(hand, Rm, wrist):
        xy = (hand[:, :2] @ Rm.T) * palm
        out = np.zeros((n, 21, 3))
        out[..., :2] = wrist[:, None] + xy[None]
        out[..., 2] = hand[None, :, 2] * palm
        return out

    right = place(hand_r, R_r, r_wrist)
    left = place(hand_l, R_l, l_wrist)

    # body units -> aspect-corrected image units -> camera view -> normalized image coordinates
    Rroll = _rot(roll)
    cam_scale_x = {0: 1.0, 1: 0.8, 2: 0.8}.get(camera, 1.0)
    cam_shift = {0: 0.0, 1: 0.05, 2: -0.05}.get(camera, 0.0)

    def to_img(p):
        q = p.copy()
        q[..., :2] = (q[..., :2] @ Rroll.T) * sw
        q[..., 0] *= cam_scale_x
        q[..., :2] += centre + np.array([cam_shift, 0.0])
        q[..., :2] += rng.normal(0, 0.01 * sw, q[..., :2].shape)
        q[..., 2] *= sw
        q[..., 1] *= IMAGE_WH[0] / IMAGE_WH[1]
        return q

    pose3 = np.concatenate([pose, np.zeros((n, 33, 1))], -1)
    pose_img = to_img(pose3)
    pose_out = np.concatenate([pose_img, np.ones((n, 33, 1))], -1).astype(np.float32)
    left_img, right_img = to_img(left).astype(np.float32), to_img(right).astype(np.float32)
    left_mask = rng.random(n) >= p_miss
    right_mask = rng.random(n) >= p_miss
    left_img[~left_mask] = 0
    right_img[~right_mask] = 0
    if with_face:
        tmpl = np.random.default_rng([signer, 11]).normal(0, 0.12, (478, 3))
        tmpl[:, 1] += -0.95
        tmpl[1] = (0, -0.85, 0)
        tmpl[33], tmpl[263] = (-0.18, -1.0, 0), (0.18, -1.0, 0)
        face = to_img(np.repeat(tmpl[None], n, 0)).astype(np.float32)
        face_mask = np.ones(n, bool)
    else:
        face = np.zeros((n, 0, 3), np.float32)
        face_mask = np.zeros(n, bool)
    return {"pose": pose_out, "left": left_img, "right": right_img, "face": face,
            "pose_mask": np.ones(n, bool), "left_mask": left_mask, "right_mask": right_mask, "face_mask": face_mask}


def _labels(task: str) -> list[dict]:
    with open(REPO_ROOT / "configs" / f"labels_{task}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["labels"]


def make_dataset(root: str | Path, n_signers: int = 4, n_classes: int = 4, n_reps: int = 2,
                 cameras: tuple[int, ...] = (0,), task: str = "T2", with_face: bool = False, seed: int = 0,
                 signers: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Write a contract-format dataset under root (one .npz per sequence + index.csv); returns the index."""
    root = Path(root)
    labels = _labels(task)[:n_classes]
    rows = []
    for s in (signers or range(1, n_signers + 1)):
        for lab in labels:
            for r in range(1, n_reps + 1):
                for cam in cameras:
                    rng = np.random.default_rng([seed, s, lab["idx"], r, cam])
                    arrs = synth_sequence(rng, s, lab["idx"], cam, with_face)
                    n = arrs["pose"].shape[0]
                    if task == "LSA64":  # contract naming of LSA64 (single camera)
                        rel, dataset = f"LSA64_S{s:02d}_{lab['label']}_r{r}.npz", "LSA64"
                    else:
                        rel, dataset = f"{task}/cam{cam}/{task}_S{s:02d}_{lab['token']}_r{r}_cam{cam}.npz", "LSU-DS"
                    meta = {"dataset": dataset, "task": task, "signer": s, "label": lab["label"],
                            "label_idx": lab["idx"], "repetition": r, "camera": cam, "fps": 25.0,
                            "image_wh": list(IMAGE_WH), "source": "synthetic", "n_frames": n}
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    np.savez(root / rel, **arrs, meta=np.array(json.dumps(meta)))
                    rows.append({"path": rel, "dataset": dataset, "task": task, "signer": s, "label": lab["label"],
                                 "label_idx": lab["idx"], "repetition": r, "camera": cam, "n_frames": n,
                                 "pct_pose": 100.0, "pct_left": 100 * arrs["left_mask"].mean(),
                                 "pct_right": 100 * arrs["right_mask"].mean(),
                                 "pct_face": 100 * arrs["face_mask"].mean(), "source": "synthetic"})
    df = pd.DataFrame(rows)
    df.to_csv(root / "index.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--signers", type=int, default=4)
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--cameras", type=int, nargs="+", default=[0])
    ap.add_argument("--task", default="T2")
    ap.add_argument("--face", action="store_true")
    a = ap.parse_args()
    df = make_dataset(a.out, a.signers, a.classes, a.reps, tuple(a.cameras), a.task, a.face)
    print(f"wrote {len(df)} sequences to {a.out}")
