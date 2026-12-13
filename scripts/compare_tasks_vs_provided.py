"""Compare MediaPipe Tasks landmarks (src/mp_extract.py, the models the webcam/browser demo uses) with the legacy
MediaPipe Holistic landmarks shipped with LSU-DS, on a few camera-0 videos of T2 (Sprint 1, task 5).

For each video: run `mp_extract.extract_video(video, target_fps=25, max_width=960)` (cached as .npz under
{cache_root}/lsu_tasks_vs_provided/, outside the repo), parse the provided per-frame .txt files with
landmark_signs.lsu_loader, align frames 1:1 (both have one entry per video frame at 25 fps), then measure:
- detection rates per part (pose / left / right) for both sources and the overlap;
- per-keypoint distance (x, y) after the training normalization of src/features.py: aspect-ratio correction, origin =
  robust mean shoulder midpoint, scale = median shoulder width, each source normalized with its own pose (what the
  model would see); units = shoulder widths. Raw pixel distances are reported too;
- hand shape distance in hand-local coordinates (wrist-centred, scaled by wrist-middle-MCP length per frame);
- systematic offsets (mean signed dx, dy per part) and handedness swaps (a Tasks hand whose wrist is nearer to the
  provided opposite hand's wrist);
- z: Pearson correlation between sources per part (the two models define z differently).
Results are appended to results/lsu_tasks_vs_provided.csv (long format, one row per video x part x keypoint x metric,
plus video = "ALL" aggregates; timestamp + git commit on every row).

    uv run python scripts/compare_tasks_vs_provided.py                 # the default 5 videos
    uv run python scripts/compare_tasks_vs_provided.py --no-cache      # force re-extraction
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landmark_signs.features import normalization_params  # noqa: E402
from landmark_signs.lsu_loader import (implausible_hands, load_label_table, load_txt_sequence,  # noqa: E402
                                       probe_video)
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

# 5 different signers and signs (one per category a-e of Stassi et al. 2022, Table 1), repetition 1, camera 0.
# S01 (missing repetitions), S03 (switches dominant hand) and S09 (sign_12 label noise) are avoided on purpose.
DEFAULT_VIDEOS = [(2, "sign_02"), (4, "sign_06"), (6, "sign_09"), (8, "sign_14"), (10, "sign_19")]
UPPER_POSE = list(range(0, 17))  # face, shoulders, elbows, wrists (hips/legs are mostly outside the frame)
COLS = ["timestamp", "git_commit", "mediapipe_version", "tasks_source", "video", "signer", "label", "part",
        "keypoint", "metric", "value", "n"]
log = logging.getLogger("compare_tasks_vs_provided")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "nogit"
    except Exception:  # noqa: BLE001 - no git or no commit yet
        return "nogit"


def tasks_landmarks(video: Path, cache: Path, use_cache: bool, running_mode: str = "video") -> dict:
    """Tasks landmarks of one video (default extract_video settings; `running_mode` "video" or "image")."""
    from landmark_signs.mp_extract import TasksLandmarker, extract_video, load_npz, save_npz

    out = cache / (video.stem + ("_tasks.npz" if running_mode == "video" else f"_tasks_{running_mode}.npz"))
    if use_cache and out.exists():
        return load_npz(out)
    lm = TasksLandmarker(running_mode=running_mode, max_width=960)
    try:
        res = extract_video(video, target_fps=25.0, max_width=960, landmarker=lm,
                            meta={"dataset": "LSU-DS", "video": video.name, "running_mode": running_mode})
    finally:
        lm.close()
    save_npz(res, out)
    return load_npz(out)


def normalized(seq: dict, wh: tuple[int, int]) -> dict:
    """Aspect-corrected, shoulder-normalized xy for pose/left/right (features.py normalization, no rotation)."""
    s = {"pose": seq["pose"], "pose_mask": seq["pose_mask"], "meta": {"image_wh": list(wh)}}
    origin, scale, _ = normalization_params(s, align_rotation=False)
    ar = wh[1] / wh[0]
    out = {}
    for p in ("pose", "left", "right"):
        xy = np.asarray(seq[p][..., :2], np.float64) * np.array([1.0, ar])
        out[p] = (xy - origin) / scale
    out["scale_px"] = scale * wh[0]
    return out


def hand_local(h: np.ndarray) -> np.ndarray:
    """[T, 21, 2] aspect-corrected -> wrist-centred, scaled by wrist-middle-MCP length (per frame)."""
    c = h - h[:, :1]
    palm = np.linalg.norm(c[:, 9], axis=-1, keepdims=True)[..., None]
    return c / np.maximum(palm, 1e-9)


def compare_one(prov: dict, tasks: dict, wh: tuple[int, int]) -> tuple[list[tuple], dict]:
    """Rows (part, keypoint, metric, value, n) and arrays kept for the ALL aggregate."""
    T = min(len(prov["pose_mask"]), len(tasks["pose_mask"]))
    rows = []
    keep = {}
    P, Q = normalized(prov, wh), normalized(tasks, wh)
    px = np.array([wh[0], wh[1]], np.float64)
    for part in ("pose", "left", "right"):
        mp_, mt = prov[f"{part}_mask"][:T].astype(bool), tasks[f"{part}_mask"][:T].astype(bool)
        both = mp_ & mt
        rows += [(part, "all", "det_rate_provided", 100 * mp_.mean(), T),
                 (part, "all", "det_rate_tasks", 100 * mt.mean(), T),
                 (part, "all", "det_both", 100 * both.mean(), T),
                 (part, "all", "det_only_provided", 100 * (mp_ & ~mt).mean(), T),
                 (part, "all", "det_only_tasks", 100 * (~mp_ & mt).mean(), T)]
        keep[part + "_det"] = np.stack([mp_, mt], axis=1)
        if not both.any():
            continue
        kps = UPPER_POSE if part == "pose" else list(range(21))
        a, b = P[part][:T][both][:, kps], Q[part][:T][both][:, kps]
        d = np.linalg.norm(a - b, axis=-1)                                     # [n, K] shoulder widths
        raw = np.linalg.norm((prov[part][:T][both][:, kps, :2] - tasks[part][:T][both][:, kps, :2]) * px, axis=-1)
        diff = b - a                                                           # tasks - provided
        for j, k in enumerate(kps):
            rows += [(part, k, "mean_dist_sw", float(d[:, j].mean()), int(both.sum())),
                     (part, k, "median_dist_sw", float(np.median(d[:, j])), int(both.sum()))]
        rows += [(part, "all", "mean_dist_sw", float(d.mean()), int(both.sum())),
                 (part, "all", "median_dist_sw", float(np.median(d)), int(both.sum())),
                 (part, "all", "p90_dist_sw", float(np.percentile(d, 90)), int(both.sum())),
                 (part, "all", "mean_dist_px", float(raw.mean()), int(both.sum())),
                 # same pixel distance in units of the *provided* shoulder width (one common normalization):
                 # separates landmark disagreement from the shoulder-width difference between the pose models
                 (part, "all", "mean_dist_common_sw", float(raw.mean() / P["scale_px"]), int(both.sum())),
                 (part, "all", "median_dist_common_sw", float(np.median(raw) / P["scale_px"]), int(both.sum())),
                 (part, "all", "mean_dx_sw", float(diff[..., 0].mean()), int(both.sum())),
                 (part, "all", "mean_dy_sw", float(diff[..., 1].mean()), int(both.sum()))]
        za, zb = prov[part][:T][both][:, kps, 2].ravel(), tasks[part][:T][both][:, kps, 2].ravel()
        if za.std() > 0 and zb.std() > 0:
            rows.append((part, "all", "z_pearson_r", float(np.corrcoef(za, zb)[0, 1]), int(both.sum())))
        keep[part] = d
        keep[part + "_common"] = raw / P["scale_px"]
        if part != "pose":
            ar = wh[1] / wh[0]
            ha = hand_local(prov[part][:T][both][..., :2] * np.array([1.0, ar]))
            hb = hand_local(tasks[part][:T][both][..., :2] * np.array([1.0, ar]))
            dl = np.linalg.norm(ha - hb, axis=-1)[:, 1:]                       # wrist is 0 by construction
            rows += [(part, "all", "hand_local_mean_dist_palm", float(dl.mean()), int(both.sum())),
                     (part, "all", "hand_local_median_dist_palm", float(np.median(dl)), int(both.sum()))]
            keep[part + "_local"] = dl
    # per-source quality without ground truth: temporal jitter of the hand shape (hand-local, palm units, consecutive
    # detected frames) and stability of the palm length (coefficient of variation, relative to the shoulder width)
    ar = wh[1] / wh[0]
    for part in ("left", "right"):
        for name, src, N in (("provided", prov, P), ("tasks", tasks, Q)):
            m = src[f"{part}_mask"][:T].astype(bool)
            if m.sum() < 3:
                continue
            hl = hand_local(np.asarray(src[part][:T][..., :2], np.float64) * np.array([1.0, ar]))
            cons = m[1:] & m[:-1]
            if cons.any():
                jit = np.linalg.norm(hl[1:][cons] - hl[:-1][cons], axis=-1)[:, 1:].mean(axis=1)
                rows.append((part, "all", f"jitter_palm_{name}", float(np.median(jit)), int(cons.sum())))
            palm = np.linalg.norm(N[part][:T][m][:, 9] - N[part][:T][m][:, 0], axis=-1)  # shoulder widths
            rows.append((part, "all", f"palm_len_cv_{name}", float(palm.std() / max(palm.mean(), 1e-9)), int(m.sum())))
    # does the simple plausibility rule (lsu_loader.implausible_hands) explain the provided-only detections?
    bad = implausible_hands(prov, wh)
    for part in ("left", "right"):
        mp_, mt = prov[f"{part}_mask"][:T].astype(bool), tasks[f"{part}_mask"][:T].astype(bool)
        b = bad[part][:T]
        for name, sel in (("flagged_of_provided", mp_), ("flagged_of_provided_only", mp_ & ~mt),
                          ("flagged_of_both", mp_ & mt)):
            if sel.any():
                rows.append((part, "all", name, 100 * float(b[sel].mean()), int(sel.sum())))
        keep[part + "_flag_only"] = b[mp_ & ~mt]
        keep[part + "_flag_both"] = b[mp_ & mt]
    # handedness swaps: Tasks hand wrist nearer to the provided *other* hand's wrist (provided has both hands)
    for side, other in (("left", "right"), ("right", "left")):
        m = (tasks[f"{side}_mask"][:T] & prov["left_mask"][:T] & prov["right_mask"][:T]).astype(bool)
        if m.any():
            w = Q[side][:T][m][:, 0]
            d_same = np.linalg.norm(w - P[side][:T][m][:, 0], axis=-1)
            d_oth = np.linalg.norm(w - P[other][:T][m][:, 0], axis=-1)
            rows.append((side, "all", "swap_rate", 100 * float((d_oth < d_same).mean()), int(m.sum())))
            keep[side + "_swap"] = (d_oth < d_same)
    rows.append(("pose", "all", "shoulder_width_px_provided", float(P["scale_px"]), T))
    rows.append(("pose", "all", "shoulder_width_px_tasks", float(Q["scale_px"]), T))
    rows.append(("pose", "all", "shoulder_width_ratio_tasks_over_provided", float(Q["scale_px"] / P["scale_px"]), T))
    rows.append(("meta", "all", "n_frames_provided", len(prov["pose_mask"]), T))
    rows.append(("meta", "all", "n_frames_tasks", len(tasks["pose_mask"]), T))
    return rows, keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(get_path("lsu_ds_root")))
    ap.add_argument("--videos", nargs="*", default=None, help="signer:label pairs, e.g. 2:sign_02 (default: 5 fixed)")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--running-mode", default="video", choices=["video", "image"],
                    help="MediaPipe Tasks running mode (the demo uses video)")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "lsu_tasks_vs_provided.csv"))
    args = ap.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(REPO_ROOT / "logs" / "compare_tasks_vs_provided.log",
                                                      encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    import mediapipe as mp

    from landmark_signs.mp_extract import source_tag

    videos = [(int(v.split(":")[0]), v.split(":")[1]) for v in args.videos] if args.videos else DEFAULT_VIDEOS
    root = Path(args.root)
    cache = get_path("cache_root") / "lsu_tasks_vs_provided"
    cache.mkdir(parents=True, exist_ok=True)
    table = load_label_table("T2")
    tag = source_tag() + ("" if args.running_mode == "video" else f"[{args.running_mode}]")
    stamp, commit = time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit()
    out_rows, agg = [], {}
    for signer, label in videos:
        token = table[label][1]
        seq_dir = root / "LSU-DS_T2" / f"S{signer:02d}" / label / f"rep{args.rep}"
        video = seq_dir / "mp4" / f"T2_S{signer:02d}_{token}_r{args.rep}_cam{args.camera}.mp4"
        vid_name = f"T2_S{signer:02d}_{token}_r{args.rep}_cam{args.camera}"
        t0 = time.time()
        tasks = tasks_landmarks(video, cache, not args.no_cache, args.running_mode)
        prov = load_txt_sequence(seq_dir / "txt" / f"cam{args.camera}", with_face=False)
        pv = probe_video(video)
        wh = (pv["w"], pv["h"])
        rows, keep = compare_one(prov, tasks, wh)
        tm = tasks["meta"] if isinstance(tasks["meta"], dict) else json.loads(str(tasks["meta"]))
        rows.append(("meta", "all", "tasks_handedness_label_agreement",
                     tm.get("extractor", {}).get("handedness_label_agreement"), len(tasks["pose_mask"])))
        for part, k, metric, value, n in rows:
            out_rows.append([stamp, commit, mp.__version__, tag, vid_name, signer, label, part, k, metric,
                             value, n])
        for k, v in keep.items():
            agg.setdefault(k, []).append(v)
        summ = {r[0] + "." + r[2]: round(r[3], 3) for r in rows if r[1] == "all" and r[3] is not None
                and r[2] in ("mean_dist_sw", "det_rate_provided", "det_rate_tasks", "hand_local_mean_dist_palm",
                             "swap_rate")}
        log.info("%s (%d frames provided, %d tasks) in %.1fs: %s", vid_name, len(prov["pose_mask"]),
                 len(tasks["pose_mask"]), time.time() - t0, summ)
    # pooled aggregates over all frames of all videos
    def add(part, kp, metric, value, n):
        out_rows.append([stamp, commit, mp.__version__, tag, "ALL", "", "", part, kp, metric, value, n])

    for k, arrs in agg.items():
        a = np.concatenate(arrs)
        part = k.split("_")[0]
        if k.endswith("_swap"):
            add(part, "all", "swap_rate", 100 * float(a.mean()), a.size)
        elif k.endswith("_flag_only"):
            add(part, "all", "flagged_of_provided_only", 100 * float(a.mean()) if a.size else float("nan"), a.size)
        elif k.endswith("_flag_both"):
            add(part, "all", "flagged_of_both", 100 * float(a.mean()) if a.size else float("nan"), a.size)
        elif k.endswith("_det"):
            pr, ta = a[:, 0], a[:, 1]
            for name, v in (("det_rate_provided", pr.mean()), ("det_rate_tasks", ta.mean()),
                            ("det_both", (pr & ta).mean()), ("det_only_provided", (pr & ~ta).mean()),
                            ("det_only_tasks", (~pr & ta).mean())):
                add(part, "all", name, 100 * float(v), a.shape[0])
        elif k.endswith("_common"):
            for name, v in (("mean_dist_common_sw", a.mean()), ("median_dist_common_sw", np.median(a)),
                            ("p90_dist_common_sw", np.percentile(a, 90))):
                add(part, "all", name, float(v), a.shape[0])
        elif k.endswith("_local"):
            for name, v in (("hand_local_mean_dist_palm", a.mean()), ("hand_local_median_dist_palm", np.median(a)),
                            ("hand_local_p90_dist_palm", np.percentile(a, 90))):
                add(part, "all", name, float(v), a.shape[0])
        else:
            for name, v in (("mean_dist_sw", a.mean()), ("median_dist_sw", np.median(a)),
                            ("p90_dist_sw", np.percentile(a, 90))):
                add(part, "all", name, float(v), a.shape[0])
            kps = UPPER_POSE if part == "pose" else list(range(21))
            for j, kp in enumerate(kps):
                add(part, kp, "mean_dist_sw", float(a[:, j].mean()), a.shape[0])
    out = Path(args.out)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        w.writerows(out_rows)
    log.info("appended %d rows to %s", len(out_rows), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
