"""Re-extract LSU-DS videos with MediaPipe Tasks (src/mp_extract.py), so models can be trained/tested on the same
landmark extractor as the webcam/browser demo (PoseLandmarker full + HandLandmarker, VIDEO mode, colour input).

Input:  {lsu_ds_root}/LSU-DS_{task}/S??/<sign>/rep?/mp4/*_cam{camera}.mp4   (native 25 fps, 1280x1024)
Output: {lsu_npz_tasks_root}/{task}/cam{camera}/<same file name as in {lsu_npz_root}>.npz  + {lsu_npz_tasks_root}/index.csv
        with the columns of {lsu_npz_root}/index.csv. signer/label/label_idx/repetition/camera are copied from the
        provided index (matched by file name), so both sources share labels exactly; meta.source is
        "mediapipe-tasks-<version>". Videos without a provided index row are reported and skipped.

Resumable (existing .npz are skipped, outputs are written atomically), settings pinned in
{lsu_npz_tasks_root}/extract_settings.json, progress + ETA on stdout and logs/extract_lsu_tasks.log, at most 3 workers.

    uv run python scripts/extract_lsu_tasks.py                          # T2, camera 0 (716 videos)
    uv run python scripts/extract_lsu_tasks.py --limit 6 --spread       # quick check on 6 videos of different signers
    uv run python scripts/extract_lsu_tasks.py --priority idle          # run in the background without slowing the PC
    uv run python scripts/extract_lsu_tasks.py --index-only
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # quieten MediaPipe's C++ logging (inherited by the workers)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python scripts/...` without install
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling script (also when imported by the tests)
from extract_lsa64 import MAX_WORKERS, _fmt  # noqa: E402  (shared helpers, same folder)

from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

# same columns, same order as {lsu_npz_root}/index.csv (written by the provided-landmark converter)
INDEX_COLS = ["path", "dataset", "task", "signer", "label", "label_idx", "repetition", "camera", "n_frames",
              "pct_pose", "pct_left", "pct_right", "pct_face", "source", "pct_hands0", "pct_hands1", "pct_hands2",
              "video_n_frames"]
META_KEYS = {"dataset": str, "task": str, "signer": int, "label": str, "label_idx": int, "repetition": int,
             "camera": int}
NAME_RE = re.compile(r"^(T\d)_S(\d{2})_(.+)_r(\d+)_cam(\d)\.(mp4|npz)$")

log = logging.getLogger("extract_lsu_tasks")


# ------------------------------------------------------------------------------------------------- index matching
def npz_name(video: str | Path) -> str:
    return Path(video).stem + ".npz"


def load_provided_index(path: Path, task: str, camera: int) -> dict[str, dict]:
    """Rows of the provided index for one task/camera, keyed by npz file name, label fields typed."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel = row["path"].replace("\\", "/")
            if rel.startswith(f"{task}/cam{camera}/"):
                out[rel.rsplit("/", 1)[1]] = {k: typ(row[k]) for k, typ in META_KEYS.items()}
    return out


def match_videos(videos: list[Path], provided: dict[str, dict], task: str, camera: int
                 ) -> tuple[list[dict], list[str], list[str]]:
    """Pair each video with its provided index row by file name.

    Returns (items, problems, missing): items = {"video", "rel", "meta"}; problems = videos without a row or whose
    file name disagrees with the row (signer, repetition, camera, task); missing = provided rows without a video.
    """
    items, problems, seen = [], [], set()
    for v in sorted(videos, key=lambda p: Path(p).name):
        name = npz_name(v)
        m = NAME_RE.match(Path(v).name)
        row = provided.get(name)
        if m is None:
            problems.append(f"{Path(v).name}: unexpected file name")
            continue
        if row is None:
            problems.append(f"{Path(v).name}: no row in the provided index")
            continue
        t, s, token, rep, cam = m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
        if (t, s, rep, cam) != (row["task"], row["signer"], row["repetition"], row["camera"]) or cam != camera \
                or t != task:
            problems.append(f"{Path(v).name}: file name disagrees with index row {row}")
            continue
        seen.add(name)
        items.append({"video": str(v), "rel": f"{task}/cam{camera}/{name}",
                      "meta": {**row, "token": token, "video": Path(v).name}})
    missing = sorted(set(provided) - seen - {npz_name(p) for p in videos})
    return items, problems, missing


def index_row(rel: str, meta: dict, masks: dict) -> dict:
    """One index.csv row (provided-index columns) from a Tasks npz's meta and masks; percentages 0-100, 3 decimals."""
    pm, lm, rm, fm = (masks[k] for k in ("pose_mask", "left_mask", "right_mask", "face_mask"))
    t = max(len(pm), 1)
    nh = lm.astype(int) + rm.astype(int)
    pct = lambda x: round(100.0 * float(x) / t, 3)  # noqa: E731
    return {"path": rel, **{k: meta[k] for k in META_KEYS}, "n_frames": meta["n_frames"],
            "pct_pose": pct(pm.sum()), "pct_left": pct(lm.sum()), "pct_right": pct(rm.sum()), "pct_face": pct(fm.sum()),
            "source": meta["source"], "pct_hands0": pct((nh == 0).sum()), "pct_hands1": pct((nh == 1).sum()),
            "pct_hands2": pct((nh == 2).sum()), "video_n_frames": meta.get("video_n_frames", "")}


def build_index(out_root: Path) -> list[dict]:
    import numpy as np

    rows = []
    for p in sorted(out_root.glob("T*/cam*/*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            masks = {k: z[k] for k in ("pose_mask", "left_mask", "right_mask", "face_mask")}
        rows.append(index_row(p.relative_to(out_root).as_posix(), meta, masks))
    with open(out_root / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS)
        w.writeheader()
        w.writerows(rows)
    return rows


def compare_with_provided(rows: list[dict], provided_index: Path) -> None:
    """Log label-field mismatches (must be 0) and detection rates vs the provided landmarks on the same files."""
    prov = {}
    with open(provided_index, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prov[r["path"].replace("\\", "/")] = r
    bad = [r["path"] for r in rows if r["path"] not in prov
           or any(str(r[k]) != str(prov[r["path"]][k]) for k in META_KEYS)]
    log.info("index check: %d rows, %d with label fields differing from the provided index%s", len(rows), len(bad),
             f" (e.g. {bad[:3]})" if bad else "")
    common = [r for r in rows if r["path"] in prov]
    if not common:
        return
    mean = lambda rs, k: sum(float(x[k]) for x in rs) / len(rs)  # noqa: E731
    pr = [prov[r["path"]] for r in common]
    log.info("detection (mean %% of frames per video, %d videos): %-8s pose %6.2f left %6.2f right %6.2f both %6.2f "
             "frames %.1f", len(common), "tasks", mean(common, "pct_pose"), mean(common, "pct_left"),
             mean(common, "pct_right"), mean(common, "pct_hands2"), mean(common, "n_frames"))
    log.info("detection (mean %% of frames per video, %d videos): %-8s pose %6.2f left %6.2f right %6.2f both %6.2f "
             "frames %.1f", len(common), "provided", mean(pr, "pct_pose"), mean(pr, "pct_left"),
             mean(pr, "pct_right"), mean(pr, "pct_hands2"), mean(pr, "n_frames"))


# ------------------------------------------------------------------------------------------------------------ worker
_CFG: dict = {}


def _init_worker(cfg: dict) -> None:
    _CFG.update(cfg)


def _work(item: dict) -> dict:
    from landmark_signs.mp_extract import detection_rates, extract_video, save_npz

    t0 = time.perf_counter()
    res = extract_video(item["video"], target_fps=_CFG["fps"], max_width=_CFG["max_width"],
                        pose_variant=_CFG["pose_variant"], cpu_num_threads=_CFG["threads"], meta=item["meta"],
                        color=_CFG["color"])
    m = json.loads(res["meta"])
    m["video_n_frames"] = m["extractor"]["src_frames"]
    res["meta"] = json.dumps(m, ensure_ascii=False)
    save_npz(res, Path(_CFG["out_root"]) / item["rel"])
    return {"name": Path(item["rel"]).name, "n_frames": m["n_frames"], "rates": detection_rates(res),
            "seconds": time.perf_counter() - t0}


def set_priority(level: str) -> None:
    """Lower this process's priority; on Windows the worker processes inherit idle/below-normal classes."""
    if level == "normal":
        return
    if os.name == "nt":
        import ctypes

        cls = {"below_normal": 0x4000, "idle": 0x40}[level]
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), cls)
    else:
        os.nice(10 if level == "below_normal" else 19)


def spread_sample(items: list[dict], n: int) -> list[dict]:
    """n distinct videos from as many different signers as possible, stepping through different signs (deterministic)."""
    by_signer: dict[int, list[dict]] = {}
    for it in items:
        by_signer.setdefault(it["meta"]["signer"], []).append(it)
    out, used, k = [], set(), 0
    while len(out) < n and len(used) < len(items):
        for i, s in enumerate(sorted(by_signer)):
            vids = by_signer[s]
            j = (i * 11 + k * 17) % len(vids)  # items are in name order, so this varies sign and repetition
            if len(out) < n and vids[j]["rel"] not in used:
                used.add(vids[j]["rel"])
                out.append(vids[j])
        k += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="T2", choices=["T1", "T2"])
    ap.add_argument("--camera", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=None, help="default: get_path('lsu_npz_tasks_root')")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="MediaPipe CPU threads per worker")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--pose-variant", choices=["lite", "full", "heavy"], default="full")
    ap.add_argument("--color", choices=["rgb", "gray"], default="rgb", help="LSU-DS has no gloves: colour")
    ap.add_argument("--priority", choices=["normal", "below_normal", "idle"], default="normal")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--spread", action="store_true", help="with --limit: pick videos across signers")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1..{MAX_WORKERS} (project rule)")
    out_root = args.out or get_path("lsu_npz_tasks_root")
    provided_index = get_path("lsu_npz_root") / "index.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(REPO_ROOT / "logs" / "extract_lsu_tasks.log", encoding="utf-8")])
    set_priority(args.priority)

    if not args.index_only:
        lsu_root = get_path("lsu_ds_root")
        videos = sorted(lsu_root.glob(f"LSU-DS_{args.task}/S??/*/rep*/mp4/*_cam{args.camera}.mp4"))
        provided = load_provided_index(provided_index, args.task, args.camera)
        items, problems, missing = match_videos(videos, provided, args.task, args.camera)
        for p in problems:
            log.warning("skipped: %s", p)
        if missing:
            log.warning("%d provided rows have no video, e.g. %s", len(missing), missing[:3])
        n_matched = len(items)
        if args.limit:
            items = spread_sample(items, args.limit) if args.spread else items[: args.limit]
        todo = [it for it in items if not (out_root / it["rel"]).exists()]
        log.info("LSU-DS %s cam%d Tasks extraction: %d videos found, %d matched to the provided index, %d selected, "
                 "%d to do -> %s", args.task, args.camera, len(videos), n_matched, len(items), len(todo), out_root)
        log.info("settings: workers=%d threads/worker=%d fps=%.1f max_width=%d pose=%s color=%s priority=%s",
                 args.workers, args.threads, args.fps, args.max_width, args.pose_variant, args.color, args.priority)
        if todo:
            from landmark_signs.mp_extract import ensure_models, source_tag

            ensure_models(args.pose_variant)  # download once in the parent, never inside the workers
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
            log.info("source tag: %s", pinned["source"])
            cfg = {**pinned, "threads": args.threads, "out_root": str(out_root)}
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
                        failed.append(Path(it["video"]).name)
                        log.error("[%d/%d] FAILED %s: %r", done, len(todo), Path(it["video"]).name, e)
                        continue
                    worker_secs.append(r["seconds"])
                    rt = r["rates"]
                    log.info("[%d/%d] %s T=%d pose=%.0f%% L=%.0f%% R=%.0f%% %.1fs | elapsed %s, %.2f s/video wall,"
                             " ETA %s", done, len(todo), r["name"], r["n_frames"], 100 * rt["pose"], 100 * rt["left"],
                             100 * rt["right"], r["seconds"], _fmt(el), el / done, _fmt(eta))
            el = time.time() - t0
            if worker_secs:
                log.info("finished %d videos (%d failed) in %s: %.2f s/video wall with %d workers, mean %.2f s/video "
                         "per worker", len(worker_secs), len(failed), _fmt(el), el / done, args.workers,
                         sum(worker_secs) / len(worker_secs))
                log.info("projection for all %d matched videos at this rate: %s", n_matched,
                         _fmt(n_matched * el / done))
            if failed:
                log.error("failed videos (re-run to retry): %s", ", ".join(failed))
    rows = build_index(out_root)
    log.info("index.csv: %d rows -> %s", len(rows), out_root / "index.csv")
    compare_with_provided(rows, provided_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
