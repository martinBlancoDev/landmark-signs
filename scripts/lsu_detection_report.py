"""Detection report and sanity checks for the converted LSU-DS landmarks (Sprint 1, tasks 3 and 4).

Reads {lsu_npz_root}/index.csv and the contract .npz files (masks, pose and hands; the face mesh is never loaded) and
writes:
- results/lsu_detection_report.csv   aggregate detection rates (appended; timestamp + git commit on every row):
  % of frames with 0 / 1 / 2 hands, % pose, % face, % left, % right, and the % of frames whose provided hand is
  flagged implausible (landmark_signs.lsu_loader.implausible_hands), grouped by camera, by signer x camera and by
  label x camera, for T1 and T2. Rates are pooled over frames (sum of frames over sum of frames).
- docs/figures/lsu_detection_hands_by_camera.png, docs/figures/lsu_detection_hands_by_signer.png (aggregates only:
  no video frames, no face points).
- logs/lsu_detection_tables.md and logs/lsu_sanity_report.md: generated markdown tables used by the docs
  (counts vs the paper, missing/extra repetitions, frame counts, camera consistency, hand dominance per sequence).

    uv run python scripts/lsu_detection_report.py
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landmark_signs.lsu_loader import implausible_hands, load_label_table  # noqa: E402
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

log = logging.getLogger("lsu_detection_report")
SEQ_KEYS = ("pose", "left", "right", "pose_mask", "left_mask", "right_mask", "face_mask")
# Expected design from the paper (docs/lsu_paper_facts.md): T2 = 23 signs x 3 reps (signer 10: 4 reps),
# T1 = 28 symbols x 2 reps (signer 5: 4 reps).
EXPECTED = {"T2": {"n_labels": 23, "reps": 3, "special": {10: 4}},
            "T1": {"n_labels": 28, "reps": 2, "special": {5: 4}}}
ONE_HANDED_T2 = [f"sign_{i:02d}" for i in range(1, 14)]  # categories a-c of Table 1 (unimanual)
# Ordinal blue ramp (dataviz reference palette, validated with --ordinal): 0 hands light -> 2 hands dark.
C_HANDS = {"0": "#86b6ef", "1": "#2a78d6", "2": "#104281"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "nogit"
    except Exception:  # noqa: BLE001
        return "nogit"


# ------------------------------------------------------------------------------------------------ per sequence
def sequence_stats(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        s = {k: z[k] for k in SEQ_KEYS}
        meta = json.loads(str(z["meta"].item()))
    T = len(s["pose_mask"])
    nh = s["left_mask"].astype(int) + s["right_mask"].astype(int)
    bad = implausible_hands(s, meta["image_wh"])
    out = {"T": T, "h0": int((nh == 0).sum()), "h1": int((nh == 1).sum()), "h2": int((nh == 2).sum()),
           "pose": int(s["pose_mask"].sum()), "face": int(s["face_mask"].sum()), "left": int(s["left_mask"].sum()),
           "right": int(s["right_mask"].sum()), "left_bad": int(bad["left"].sum()),
           "right_bad": int(bad["right"].sum())}
    # hand activity from the pose wrists (always present when the pose is): path length in shoulder widths
    pm = s["pose_mask"].astype(bool)
    w, h = meta["image_wh"]
    out["video"] = f"{w}x{h}@{meta.get('video_fps')}fps ({meta.get('image_wh_from')})"
    p = s["pose"][..., :2].astype(np.float64) * np.array([1.0, h / w])
    out["shoulder_lr"] = int((p[pm, 11, 0] > p[pm, 12, 0]).sum())  # left shoulder on the image right
    if pm.sum() >= 2:
        sw = float(np.median(np.linalg.norm(p[pm, 11] - p[pm, 12], axis=-1)))
        idx = np.flatnonzero(pm)
        for side, j in (("left", 15), ("right", 16)):
            out[f"path_{side}"] = float(np.linalg.norm(np.diff(p[idx, j], axis=0), axis=-1).sum() / max(sw, 1e-9))
            # highest wrist position above its median (resting) height, in shoulder widths (y grows downwards)
            out[f"rise_{side}"] = float((np.median(p[idx, j, 1]) - p[idx, j, 1].min()) / max(sw, 1e-9))
        # handedness consistency: is a provided hand's wrist nearer to the same-side pose wrist? Counted on frames
        # with a pose, a plausible hand and pose wrists at least 0.3 shoulder widths apart (otherwise ambiguous).
        apart = pm & (np.linalg.norm(p[:, 15] - p[:, 16], axis=-1) / max(sw, 1e-9) >= 0.3)
        for side, own, oth in (("left", 15, 16), ("right", 16, 15)):
            m = apart & s[f"{side}_mask"].astype(bool) & ~bad[side]
            wr = s[side][m, 0, :2].astype(np.float64) * np.array([1.0, h / w])
            near = np.linalg.norm(wr - p[m, own], axis=-1) < np.linalg.norm(wr - p[m, oth], axis=-1)
            out[f"hand_n_{side}"] = int(m.sum())
            out[f"hand_same_{side}"] = int(near.sum())
    return out


# ------------------------------------------------------------------------------------------------ aggregation
def pooled(df: pd.DataFrame) -> dict:
    T = max(int(df["T"].sum()), 1)
    return {"n_sequences": len(df), "n_frames": int(df["T"].sum()),
            "pct_hands0": 100 * df["h0"].sum() / T, "pct_hands1": 100 * df["h1"].sum() / T,
            "pct_hands2": 100 * df["h2"].sum() / T, "pct_pose": 100 * df["pose"].sum() / T,
            "pct_face": 100 * df["face"].sum() / T, "pct_left": 100 * df["left"].sum() / T,
            "pct_right": 100 * df["right"].sum() / T, "pct_left_implausible": 100 * df["left_bad"].sum() / T,
            "pct_right_implausible": 100 * df["right_bad"].sum() / T}


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, dt in df.groupby("task"):
        rows.append({"task": task, "camera": "all", "group_by": "all", "group": "all", **pooled(dt)})
        for cam, dc in dt.groupby("camera"):
            rows.append({"task": task, "camera": cam, "group_by": "camera", "group": f"cam{cam}", **pooled(dc)})
            for sg, ds in dc.groupby("signer"):
                rows.append({"task": task, "camera": cam, "group_by": "signer", "group": f"S{sg:02d}", **pooled(ds)})
            for lab, dl in dc.groupby("label"):
                rows.append({"task": task, "camera": cam, "group_by": "label", "group": lab, **pooled(dl)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ sanity checks
def sanity_report(idx: pd.DataFrame, seq: pd.DataFrame) -> str:
    L = ["# LSU-DS sanity report (generated by scripts/lsu_detection_report.py)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from index.csv ({len(idx)} rows).", ""]
    for task in ("T2", "T1"):
        d = idx[idx.task == task]
        if d.empty:
            continue
        exp = EXPECTED[task]
        table = load_label_table(task)
        L += [f"## {task}", ""]
        L.append(f"- signers: {d.signer.nunique()} ({', '.join(f'S{s:02d}' for s in sorted(d.signer.unique()))}); "
                 f"labels: {d.label.nunique()} (expected {exp['n_labels']}); "
                 f"cameras: {sorted(int(c) for c in d.camera.unique())}")
        per_cam = {int(k): int(v) for k, v in d.groupby("camera").size().items()}
        L.append(f"- sequences per camera: {per_cam}; total .npz: {len(d)}")
        L.append(f"- repetition numbers present: {sorted(int(r) for r in d.repetition.unique())}")
        # sequence sets per camera identical?
        keys = {c: set(map(tuple, d[d.camera == c][["signer", "label", "repetition"]].values)) for c in per_cam}
        ref = keys[min(keys)]
        L.append(f"- same (signer, label, rep) set in every camera: {all(k == ref for k in keys.values())}")
        # frames
        d0 = d[d.camera == 0]
        L.append(f"- frames per sequence (cam0): min {d0.n_frames.min()}, median {d0.n_frames.median():.0f}, "
                 f"max {d0.n_frames.max()}; total frames all cameras {d.n_frames.sum()}")
        piv = d.pivot_table(index=["signer", "label", "repetition"], columns="camera", values="n_frames")
        same = (piv.nunique(axis=1) == 1)
        L.append(f"- n_frames identical across the 3 cameras: {int(same.sum())}/{len(piv)} sequences")
        if (~same).any():
            diffs = piv[~same]
            L.append(f"  - differing (signer, label, rep): cam0/cam1/cam2 frames: "
                     + "; ".join(f"S{k[0]:02d} {k[1]} r{k[2]}: {'/'.join(str(int(v)) if v == v else '-' for v in r)}"
                                 for k, r in list(diffs.iterrows())[:30])
                     + (" ..." if len(diffs) > 30 else ""))
        vm = d.dropna(subset=["video_n_frames"])
        eq = (vm.video_n_frames.astype(int) == vm.n_frames)
        L.append(f"- n_frames (txt files) == video frame count (container metadata): {int(eq.sum())}/{len(vm)}")
        if (~eq).any():
            L.append("  - mismatches: " + "; ".join(f"{r.path}: txt {r.n_frames} vs video {int(r.video_n_frames)}"
                                                    for r in vm[~eq].itertuples()))
        L.append("")
        # per signer counts (cam0)
        L += ["| signer | sequences (cam0) | expected | reps per label (count of labels) | missing | extra |",
              "|---|---|---|---|---|---|"]
        all_missing, all_extra = [], []
        for s in range(1, 11):
            ds = d0[d0.signer == s]
            n_rep = exp["special"].get(s, exp["reps"])
            expected = {(lab, r) for lab in table for r in range(1, n_rep + 1)}
            have = set(zip(ds.label, ds.repetition))
            missing = sorted(expected - have, key=lambda x: (table[x[0]][0], x[1]))
            extra = sorted(have - expected, key=lambda x: (table[x[0]][0], x[1]))
            all_missing += [(s, *m) for m in missing]
            all_extra += [(s, *e) for e in extra]
            rep_hist = ds.groupby("label").size().value_counts().sort_index().to_dict()
            L.append(f"| S{s:02d} | {len(ds)} | {len(expected)} | "
                     + ", ".join(f"{k} reps: {v}" for k, v in rep_hist.items())
                     + f" | {len(missing)} | {len(extra)} |")
        L.append(f"| total | {len(d0)} | "
                 f"{sum(exp['n_labels'] * exp['special'].get(s, exp['reps']) for s in range(1, 11))} | | "
                 f"{len(all_missing)} | {len(all_extra)} |")
        L.append("")
        if all_missing:
            L.append("Missing (signer, label, rep): " + "; ".join(f"S{s:02d} {lab} r{r}" for s, lab, r in all_missing))
            L.append("")
        if all_extra:
            L.append("Extra (signer, label, rep): " + "; ".join(f"S{s:02d} {lab} r{r}" for s, lab, r in all_extra))
            L.append("")
        # per label counts (cam0)
        per_label = d0.groupby("label").size()
        per_label = per_label.reindex(list(table)).fillna(0).astype(int)
        L.append("Sequences per label (cam0): " + ", ".join(f"{k} {v}" for k, v in per_label.items()))
        L.append("")
    # handedness consistency of the provided hand blocks
    L += ["## Handedness consistency of the provided hand blocks", "",
          "Share of hand detections whose wrist (hand landmark 0) is nearer to the same-side pose wrist (LEFT HAND "
          "block vs pose 15, RIGHT HAND block vs pose 16) than to the other one. Frames with a pose, a plausible "
          "hand (lsu_loader.implausible_hands) and pose wrists >= 0.3 shoulder widths apart.", "",
          "| task | camera | LEFT block nearer pose 15 | RIGHT block nearer pose 16 |", "|---|---|---|---|"]
    if "hand_n_left" in seq:
        for (task, cam), g in seq.groupby(["task", "camera"]):
            cells = []
            for side in ("left", "right"):
                n, k = int(g[f"hand_n_{side}"].sum()), int(g[f"hand_same_{side}"].sum())
                cells.append(f"{100 * k / max(n, 1):.2f}% ({k}/{n})")
            L.append(f"| {task} | cam{cam} | {cells[0]} | {cells[1]} |")
    L.append("")
    L += ["Pose orientation: frames whose pose 11 (left shoulder) lies to the image right of pose 12, of all frames "
          "with a pose:", ""]
    for (task, cam), g in seq.groupby(["task", "camera"]):
        L.append(f"- {task} cam{cam}: {int(g.shoulder_lr.sum())}/{int(g.pose.sum())} "
                 f"({100 * g.shoulder_lr.sum() / max(g.pose.sum(), 1):.2f}%)")
    L.append("")
    L.append("Video properties per sequence (from meta: image_wh, video_fps, where image_wh came from): "
             + "; ".join(f"{k}: {v}" for k, v in seq.video.value_counts().items()))
    L.append("")
    # hand dominance (pose wrist activity) per signer
    L += ["## Hand dominance from pose-wrist activity (camera 0)", "",
          "Active hand of a sequence = the side whose pose wrist (15 left, 16 right) travels the longer path "
          "(in shoulder widths). T2 uses only one-handed signs (sign_01..sign_13, categories a-c); T1 uses all "
          "letters.", "",
          "| task | signer | sequences | right-active | left-active | % right-active |", "|---|---|---|---|---|---|"]
    s0 = seq[(seq.camera == 0) & seq.path_left.notna()].copy()
    s0["right_active"] = s0.path_right > s0.path_left
    for task in ("T2", "T1"):
        dt = s0[(s0.task == task) & ((task == "T1") | s0.label.isin(ONE_HANDED_T2))]
        for sg, ds in dt.groupby("signer"):
            r = int(ds.right_active.sum())
            L.append(f"| {task} | S{sg:02d} | {len(ds)} | {r} | {len(ds) - r} | {100 * r / len(ds):.0f} |")
    L.append("")
    for task in ("T2", "T1"):
        dt = s0[(s0.task == task) & (s0.signer == 3) & ((task == "T1") | s0.label.isin(ONE_HANDED_T2))]
        if dt.empty:
            continue
        L.append(f"S03 {task} per repetition (right-active / sequences): "
                 + "; ".join(f"r{rep}: {int(g.right_active.sum())}/{len(g)}" for rep, g in dt.groupby("repetition")))
        left_seqs = dt[~dt.right_active]
        L.append(f"S03 {task} left-active sequences: "
                 + ", ".join(f"{r.label} r{r.repetition}" for r in left_seqs.itertuples()))
        L.append("")
    others = s0[(s0.signer != 3) & (~s0.right_active) & ((s0.task == "T1") | s0.label.isin(ONE_HANDED_T2))]
    L.append(f"Left-active sequences of the other signers (cam0): {len(others)}: "
             + ", ".join(f"{r.task} S{r.signer:02d} {r.label} r{r.repetition}" for r in others.itertuples()))
    L.append("")
    return "\n".join(L)


def detection_tables(agg: pd.DataFrame) -> str:
    L = ["# LSU-DS detection tables (generated by scripts/lsu_detection_report.py)", ""]
    cols = ["pct_hands0", "pct_hands1", "pct_hands2", "pct_pose", "pct_face", "pct_left", "pct_right",
            "pct_left_implausible", "pct_right_implausible"]
    hdr = "| group | seqs | frames | 0 hands | 1 hand | 2 hands | pose | face | left | right | left impl. | right impl. |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"

    def row(r):
        return (f"| {r['group']} | {r['n_sequences']} | {r['n_frames']} | "
                + " | ".join(f"{r[c]:.1f}" for c in cols) + " |")

    for task in ("T2", "T1"):
        a = agg[agg.task == task]
        if a.empty:
            continue
        L += [f"## {task} per camera (all signers, all labels)", "", hdr, sep]
        L += [row(r) for _, r in a[a.group_by.isin(["camera", "all"])].iterrows()]
        L.append("")
        for gb in ("signer", "label"):
            for cam in sorted(a[a.group_by == gb].camera.unique()):
                L += [f"## {task} per {gb}, camera {cam}", "", hdr, sep]
                L += [row(r) for _, r in a[(a.group_by == gb) & (a.camera == cam)].iterrows()]
                L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _stacked(ax, labels, h0, h1, h2):
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for key, vals in (("0", h0), ("1", h1), ("2", h2)):
        ax.barh(y, vals, left=left, height=0.62, color=C_HANDS[key], edgecolor=SURFACE, linewidth=1.0,
                label={"0": "0 hands", "1": "1 hand", "2": "2 hands"}[key])
        left += np.asarray(vals)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of frames", color=INK2, fontsize=8)
    _style(ax)


def figures(agg: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    # 1) per task x camera
    a = agg[agg.group_by == "camera"].sort_values(["task", "camera"], ascending=[False, True])
    labels = [f"{r.task} cam{r.camera}" for r in a.itertuples()]
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=110, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    _stacked(ax, labels, a.pct_hands0.values, a.pct_hands1.values, a.pct_hands2.values)
    for yi, r in zip(np.arange(len(labels))[::-1], a.itertuples()):
        ax.text(r.pct_hands0 + r.pct_hands1 + r.pct_hands2 / 2, yi, f"{r.pct_hands2:.0f}%", ha="center",
                va="center", color="white", fontsize=7)
    ax.set_title("Provided MediaPipe landmarks: hands detected per frame", loc="left", color=INK, fontsize=9, pad=20)
    ax.legend(ncol=3, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.01, 0.99), labelcolor=INK2)
    fig.tight_layout()
    p = out_dir / "lsu_detection_hands_by_camera.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    paths.append(p)
    # 2) per signer, camera 0, T2 and T1
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=110, facecolor=SURFACE, sharey=False)
    for ax, task in zip(axes, ("T2", "T1")):
        ax.set_facecolor(SURFACE)
        s = agg[(agg.group_by == "signer") & (agg.task == task) & (agg.camera == 0)].sort_values("group")
        _stacked(ax, list(s.group), s.pct_hands0.values, s.pct_hands1.values, s.pct_hands2.values)
        ax.set_title(f"{task} ({'isolated signs' if task == 'T2' else 'alphabet'}), camera 0", loc="left",
                     color=INK, fontsize=9, pad=20)
    axes[0].legend(ncol=3, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.01, 0.99),
                   labelcolor=INK2)
    fig.tight_layout()
    p = out_dir / "lsu_detection_hands_by_signer.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(get_path("lsu_npz_root")))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "lsu_detection_report.csv"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(REPO_ROOT / "logs" / "lsu_detection_report.log",
                                                      encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    root = Path(args.root)
    idx = pd.read_csv(root / "index.csv")
    t0 = time.time()
    stats = []
    for i, r in enumerate(idx.itertuples()):
        st = sequence_stats(root / r.path)
        stats.append({"path": r.path, "task": r.task, "signer": r.signer, "label": r.label,
                      "repetition": r.repetition, "camera": r.camera, **st})
        if (i + 1) % 500 == 0:
            log.info("%d/%d sequences read (%.0fs)", i + 1, len(idx), time.time() - t0)
    seq = pd.DataFrame(stats)
    agg = aggregate(seq)
    stamp, commit = time.strftime("%Y-%m-%dT%H:%M:%S"), git_commit()
    agg.insert(0, "git_commit", commit)
    agg.insert(0, "timestamp", stamp)
    out = Path(args.out)
    agg_round = agg.round(3)
    agg_round.to_csv(out, mode="a", header=not out.exists(), index=False, quoting=csv.QUOTE_MINIMAL)
    log.info("appended %d aggregate rows to %s", len(agg), out)
    (REPO_ROOT / "logs" / "lsu_detection_tables.md").write_text(detection_tables(agg), encoding="utf-8")
    (REPO_ROOT / "logs" / "lsu_sanity_report.md").write_text(sanity_report(idx, seq), encoding="utf-8")
    log.info("wrote logs/lsu_detection_tables.md and logs/lsu_sanity_report.md")
    if not args.no_figures:
        for p in figures(agg, REPO_ROOT / "docs" / "figures"):
            log.info("figure: %s (%d KB)", p, p.stat().st_size // 1024)
    return 0


if __name__ == "__main__":
    sys.exit(main())
