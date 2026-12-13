"""Batch MediaPipe Tasks landmark extraction for LSA64 (Sprint 3 E7), using landmark_signs.mp_extract.

PoseLandmarker (full) + HandLandmarker in VIDEO mode, resampled to 25 fps (nearest-timestamp frame selection from the
59.94 fps source) and resized to width 960. Frames are fed to MediaPipe in grayscale by default (`--color gray`): the
signers wear fluorescent magenta (right) and green (left) gloves and in colour the HandLandmarker almost never finds the
green-gloved hand (see docs/dataset_card_lsa64.md for the measured rates). One `.npz` per video in the contract format:
    {lsa64_npz_root}/LSA64_S{ss}_{label:03d}_r{rep}.npz      (+ index.csv, detection_summary.csv)
Input: LSA64 "cut" videos named {sign:03d}_{signer:03d}_{rep:03d}.mp4 under {lsa64_root}/raw (searched recursively).

Resumable: existing .npz files are skipped (outputs are written atomically), so just re-run the same command. The
settings are pinned in {lsa64_npz_root}/extract_settings.json; a re-run with different settings is refused so one
output folder never mixes extraction settings (use another --out for an ablation).
Progress with ETA goes to stdout and logs/extract_lsa64.log. At most 3 worker processes; each worker gives
MediaPipe `--threads` CPU threads (default 2, so 3 x 2 = 6 of the 8 logical CPUs).

Examples (from the repo root):
    uv run python scripts/extract_lsa64.py                                # full run (3200 videos)
    uv run python scripts/extract_lsa64.py --sample-per-signer 2         # 20-video stratified timing sample
    uv run python scripts/extract_lsa64.py --index-only                   # rebuild index.csv + detection summary
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # quieten MediaPipe's C++ logging (inherited by the workers)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python scripts/...` without install
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

NAME_RE = re.compile(r"^(\d{3})_(\d{3})_(\d{3})\.mp4$", re.IGNORECASE)  # sign_signer_repetition
MAX_WORKERS = 3

# Official sign table (https://facundoq.github.io/datasets/lsa64/): id -> (English gloss, hands: R = right only,
# B = both). label_idx = id - 1.
GLOSSES = {
    1: ("Opaque", "R"), 2: ("Red", "R"), 3: ("Green", "R"), 4: ("Yellow", "R"), 5: ("Bright", "R"),
    6: ("Light-blue", "R"), 7: ("Colors", "R"), 8: ("Pink", "R"), 9: ("Women", "R"), 10: ("Enemy", "R"),
    11: ("Son", "R"), 12: ("Man", "R"), 13: ("Away", "R"), 14: ("Drawer", "R"), 15: ("Born", "R"),
    16: ("Learn", "R"), 17: ("Call", "R"), 18: ("Skimmer", "R"), 19: ("Bitter", "R"), 20: ("Sweet milk", "R"),
    21: ("Milk", "R"), 22: ("Water", "R"), 23: ("Food", "R"), 24: ("Argentina", "R"), 25: ("Uruguay", "R"),
    26: ("Country", "R"), 27: ("Last name", "R"), 28: ("Where", "R"), 29: ("Mock", "B"), 30: ("Birthday", "R"),
    31: ("Breakfast", "B"), 32: ("Photo", "B"), 33: ("Hungry", "R"), 34: ("Map", "B"), 35: ("Coin", "B"),
    36: ("Music", "B"), 37: ("Ship", "R"), 38: ("None", "R"), 39: ("Name", "R"), 40: ("Patience", "R"),
    41: ("Perfume", "R"), 42: ("Deaf", "R"), 43: ("Trap", "B"), 44: ("Rice", "B"), 45: ("Barbecue", "B"),
    46: ("Candy", "R"), 47: ("Chewing-gum", "R"), 48: ("Spaghetti", "B"), 49: ("Yogurt", "B"), 50: ("Accept", "B"),
    51: ("Thanks", "B"), 52: ("Shut down", "R"), 53: ("Appear", "B"), 54: ("To land", "B"), 55: ("Catch", "B"),
    56: ("Help", "B"), 57: ("Dance", "B"), 58: ("Bathe", "B"), 59: ("Buy", "R"), 60: ("Copy", "B"),
    61: ("Run", "B"), 62: ("Realize", "R"), 63: ("Give", "B"), 64: ("Find", "R"),
}
INDEX_COLS = ["path", "dataset", "task", "signer", "label", "label_idx", "repetition", "camera", "n_frames",
              "pct_pose", "pct_left", "pct_right", "pct_face", "source"]

log = logging.getLogger("extract_lsa64")


def out_name(signer: int, sign: int, rep: int) -> str:
    return f"LSA64_S{signer:02d}_{sign:03d}_r{rep}.npz"


def load_labels() -> dict[int, dict]:
    """sign id -> {"label": "001", "label_idx": 0, "gloss_en": ...} from configs/labels_LSA64.yaml (checked)."""
    import yaml

    with open(REPO_ROOT / "configs" / "labels_LSA64.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = {}
    for e in cfg["labels"]:
        sign = int(e["label"])
        if e["idx"] != sign - 1 or sign not in GLOSSES:
            raise SystemExit(f"labels_LSA64.yaml entry {e} does not match sign id {sign} (expected idx {sign - 1})")
        if e.get("gloss_en") and e["gloss_en"] != GLOSSES[sign][0]:
            log.warning("gloss_en differs for %03d: yaml %r vs script %r", sign, e["gloss_en"], GLOSSES[sign][0])
        out[sign] = {"label": str(e["label"]), "label_idx": int(e["idx"]), "gloss_en": e.get("gloss_en")}
    if sorted(out) != list(range(1, 65)):
        raise SystemExit("labels_LSA64.yaml must list sign ids 001..064")
    return out


def discover(video_root: Path) -> list[dict]:
    items, skipped = [], []
    for p in sorted(video_root.rglob("*.mp4")):
        m = NAME_RE.match(p.name)
        if not m:
            skipped.append(p.name)
            continue
        sign, signer, rep = (int(g) for g in m.groups())
        items.append({"path": str(p), "sign": sign, "signer": signer, "rep": rep})
    if skipped:
        log.warning("ignored %d files not matching sign_signer_rep.mp4, e.g. %s", len(skipped), skipped[:3])
    return items


def stratified_sample(items: list[dict], per_signer: int, seed: int) -> list[dict]:
    """Per signer: `per_signer` videos of distinct signs, alternating one-handed (R) and two-handed (B) signs."""
    rng = random.Random(seed)
    out = []
    for s in sorted({it["signer"] for it in items}):
        mine = [it for it in items if it["signer"] == s]
        pools = {h: [it for it in mine if GLOSSES[it["sign"]][1] == h] for h in ("R", "B")}
        for h in pools:
            rng.shuffle(pools[h])
        used, picked = set(), []
        while len(picked) < per_signer and (pools["R"] or pools["B"]):
            h = "R" if len(picked) % 2 == 0 else "B"
            pool = pools[h] or pools["B" if h == "R" else "R"]
            it = pool.pop()
            if it["sign"] not in used:
                used.add(it["sign"])
                picked.append(it)
        out += picked
    return out


# ------------------------------------------------------------------------------------------------------------ worker
_CFG: dict = {}


def _init_worker(cfg: dict) -> None:
    _CFG.update(cfg)


def _work(item: dict) -> dict:
    from landmark_signs.mp_extract import detection_rates, extract_video, save_npz

    t0 = time.perf_counter()
    sign, signer, rep = item["sign"], item["signer"], item["rep"]
    lab = _CFG["labels"][sign]
    meta = {"dataset": "LSA64", "task": "LSA64", "signer": signer, "label": lab["label"],
            "label_idx": lab["label_idx"], "repetition": rep, "camera": 0, "gloss_en": lab["gloss_en"],
            "hands": GLOSSES[sign][1], "video": Path(item["path"]).name}
    res = extract_video(item["path"], target_fps=_CFG["fps"], max_width=_CFG["max_width"],
                        pose_variant=_CFG["pose_variant"], cpu_num_threads=_CFG["threads"], meta=meta,
                        color=_CFG["color"])
    out = Path(_CFG["out_root"]) / out_name(signer, sign, rep)
    save_npz(res, out)
    m = json.loads(res["meta"])
    return {"name": out.name, "n_frames": m["n_frames"], "rates": detection_rates(res),
            "seconds": time.perf_counter() - t0, "extract_seconds": m["extractor"]["seconds"],
            "label_agreement": m["extractor"]["handedness_label_agreement"]}


# ------------------------------------------------------------------------------------------------- index + summary
def build_index(out_root: Path) -> list[dict]:
    """(Re)build index.csv from every LSA64_*.npz in out_root; returns rows (with extra in-memory fields)."""
    import numpy as np

    rows = []
    for p in sorted(out_root.glob("LSA64_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            pm, lm, rm, fm = (z[k] for k in ("pose_mask", "left_mask", "right_mask", "face_mask"))
        t = max(len(pm), 1)
        rows.append({
            "path": p.name, "dataset": meta["dataset"], "task": meta["task"], "signer": meta["signer"],
            "label": meta["label"], "label_idx": meta["label_idx"], "repetition": meta["repetition"],
            "camera": meta["camera"], "n_frames": meta["n_frames"],
            "pct_pose": round(100 * pm.sum() / t, 2), "pct_left": round(100 * lm.sum() / t, 2),
            "pct_right": round(100 * rm.sum() / t, 2), "pct_face": round(100 * fm.sum() / t, 2),
            "source": meta["source"],
            "_both": 100 * (lm & rm).sum() / t, "_any": 100 * (lm | rm).sum() / t, "_hands": meta.get("hands", ""),
            "_agree": meta.get("extractor", {}).get("handedness_label_agreement"),
        })
    with open(out_root / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows


def summarize(rows: list[dict], out_root: Path) -> None:
    """Hand-detection rates (mean % of frames per video) per signer and by one-/two-handed sign; logged + CSV."""
    import numpy as np

    def agg(rs: list[dict], key: str, scope: str) -> dict:
        r1 = [r for r in rs if r["_hands"] == "R"]
        r2 = [r for r in rs if r["_hands"] == "B"]
        mean = lambda xs: round(float(np.mean(xs)), 2) if xs else ""  # noqa: E731
        ag = [r["_agree"] for r in rs if r["_agree"] is not None]
        return {"scope": scope, "key": key, "n_videos": len(rs), "frames_mean": mean([r["n_frames"] for r in rs]),
                "pct_pose": mean([r["pct_pose"] for r in rs]), "pct_left": mean([r["pct_left"] for r in rs]),
                "pct_right": mean([r["pct_right"] for r in rs]), "pct_both": mean([r["_both"] for r in rs]),
                "pct_any_hand": mean([r["_any"] for r in rs]),
                "onehand_n": len(r1), "onehand_pct_right": mean([r["pct_right"] for r in r1]),
                "twohand_n": len(r2), "twohand_pct_both": mean([r["_both"] for r in r2]),
                "pct_videos_right_lt50": mean([100.0 * (r["pct_right"] < 50) for r in rs]),
                "handedness_label_agreement": mean(ag)}

    table = [agg(rows, "all", "all")]
    for s in sorted({r["signer"] for r in rows}):
        table.append(agg([r for r in rows if r["signer"] == s], f"S{s:02d}", "signer"))
    with open(out_root / "detection_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    log.info("detection summary (mean %% of frames per video) -> %s", out_root / "detection_summary.csv")
    log.info("%-6s %5s %6s %6s %6s %6s %6s %6s | %s %s | %s %s | %s", "key", "n", "frames", "pose", "left", "right",
             "both", "any", "1h_n", "1h_right", "2h_n", "2h_both", "label_agree")
    for r in table:
        log.info("%-6s %5d %6s %6s %6s %6s %6s %6s | %4d %8s | %4d %7s | %s", r["key"], r["n_videos"],
                 r["frames_mean"], r["pct_pose"], r["pct_left"], r["pct_right"], r["pct_both"], r["pct_any_hand"],
                 r["onehand_n"], r["onehand_pct_right"], r["twohand_n"], r["twohand_pct_both"],
                 r["handedness_label_agreement"])


def _fmt(sec: float) -> str:
    sec = int(max(sec, 0))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=None, help="default: {lsa64_root}/raw")
    ap.add_argument("--out", type=Path, default=None, help="default: {lsa64_npz_root}")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="MediaPipe CPU threads per worker")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--pose-variant", choices=["lite", "full", "heavy"], default="full")
    ap.add_argument("--color", choices=["gray", "rgb"], default="gray", help="frame colour fed to MediaPipe")
    ap.add_argument("--signers", type=str, default=None, help="comma-separated signer ids, e.g. 1,2")
    ap.add_argument("--sample-per-signer", type=int, default=0, help="stratified sample size per signer (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1..{MAX_WORKERS} (project rule)")
    video_root = args.videos or (get_path("lsa64_root") / "raw")
    out_root = args.out or get_path("lsa64_npz_root")
    out_root.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(REPO_ROOT / "logs" / "extract_lsa64.log", encoding="utf-8")])

    if not args.index_only:
        items = discover(video_root)
        if args.signers:
            keep = {int(s) for s in args.signers.split(",")}
            items = [it for it in items if it["signer"] in keep]
        if args.sample_per_signer:
            items = stratified_sample(items, args.sample_per_signer, args.seed)
        if args.limit:
            items = items[: args.limit]
        todo = [it for it in items if not (out_root / out_name(it["signer"], it["sign"], it["rep"])).exists()]
        log.info("LSA64 extraction: %d selected videos under %s, %d already done, %d to do -> %s",
                 len(items), video_root, len(items) - len(todo), len(todo), out_root)
        log.info("settings: workers=%d threads/worker=%d fps=%.1f max_width=%d pose=%s color=%s", args.workers,
                 args.threads, args.fps, args.max_width, args.pose_variant, args.color)
        if todo:
            from landmark_signs.mp_extract import ensure_models, source_tag

            ensure_models(args.pose_variant)  # download once in the parent, never inside the workers
            log.info("source tag: %s", source_tag())
            pinned = {"fps": args.fps, "max_width": args.max_width, "pose_variant": args.pose_variant,
                      "color": args.color, "source": source_tag()}
            sfile = out_root / "extract_settings.json"
            if sfile.exists():
                old = json.loads(sfile.read_text(encoding="utf-8"))
                if old != pinned:
                    raise SystemExit(f"{sfile} has {old}, this run would use {pinned}: refusing to mix settings "
                                     "(use another --out, or delete that folder to start over)")
            else:
                sfile.write_text(json.dumps(pinned, indent=2), encoding="utf-8")
            cfg = {**pinned, "threads": args.threads, "out_root": str(out_root), "labels": load_labels()}
            t0, done, failed, worker_secs = time.time(), 0, [], []
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(cfg,)) as ex:
                futs = {ex.submit(_work, it): it for it in todo}
                for fut in as_completed(futs):
                    it = futs[fut]
                    done += 1
                    el = time.time() - t0
                    eta = el / done * (len(todo) - done)
                    try:
                        r = fut.result()
                    except Exception as e:  # keep going; the file stays missing so a re-run retries it
                        failed.append(Path(it["path"]).name)
                        log.error("[%d/%d] FAILED %s: %r", done, len(todo), Path(it["path"]).name, e)
                        continue
                    worker_secs.append(r["seconds"])
                    rt = r["rates"]
                    log.info("[%d/%d] %s T=%d pose=%.0f%% L=%.0f%% R=%.0f%% %.1fs | elapsed %s, %.2f s/video wall,"
                             " ETA %s", done, len(todo), r["name"], r["n_frames"], 100 * rt["pose"], 100 * rt["left"],
                             100 * rt["right"], r["seconds"], _fmt(el), el / done, _fmt(eta))
            el = time.time() - t0
            n_ok = len(worker_secs)
            if n_ok:
                log.info("finished %d videos (%d failed) in %s: %.2f s/video wall with %d workers, mean %.2f s/video "
                         "per worker (single-video latency incl. model load)", n_ok, len(failed), _fmt(el),
                         el / done, args.workers, sum(worker_secs) / n_ok)
                log.info("projection for all 3200 LSA64 videos at this rate: %s", _fmt(3200 * el / done))
            if failed:
                log.error("failed videos (re-run to retry): %s", ", ".join(failed))
    rows = build_index(out_root)
    log.info("index.csv: %d rows -> %s", len(rows), out_root / "index.csv")
    if rows:
        summarize(rows, out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
