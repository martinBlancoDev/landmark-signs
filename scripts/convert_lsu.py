"""Convert the MediaPipe landmarks shipped with LSU-DS (per-frame .txt) into contract .npz files (Sprint 1).

    {lsu_npz_root}/{task}/cam{c}/{task}_S{ss}_{token}_r{rep}_cam{c}.npz      + {lsu_npz_root}/index.csv

One work item = one (task, signer, label, repetition, camera) sequence. Parsing lives in landmark_signs.lsu_loader;
this script adds discovery, 3 worker processes, resumability (existing .npz files are skipped; outputs are written
atomically), progress with ETA (stdout + logs/convert_lsu.log), the index, and a validation mode that re-parses a
random sample of raw frames with an independent regex parser and compares them with the .npz arrays.

The dataset folder is only read (bytes -> numbers); nothing from it is executed or copied into the repo.

Examples (from the repo root):
    uv run python scripts/convert_lsu.py                         # full conversion, T2 then T1, cameras 0/1/2
    uv run python scripts/convert_lsu.py --tasks T2 --cameras 0 --limit 20     # quick partial run
    uv run python scripts/convert_lsu.py --index-only            # rebuild index.csv from existing .npz
    uv run python scripts/convert_lsu.py --validate 60           # check 60 random .npz against the raw text
    uv run python scripts/convert_lsu.py --inventory             # file-type inventory of the raw archive
"""
from __future__ import annotations

import argparse
import collections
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python scripts/...` without install
from landmark_signs.lsu_loader import (PARTS, LSUParseError, SeqRecord, convert_record, discover,  # noqa: E402
                                       index_row_from_npz, list_frames, probe_video)
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

MAX_WORKERS = 3
INDEX_COLS = ["path", "dataset", "task", "signer", "label", "label_idx", "repetition", "camera", "n_frames",
              "pct_pose", "pct_left", "pct_right", "pct_face", "source",
              "pct_hands0", "pct_hands1", "pct_hands2", "video_n_frames"]

log = logging.getLogger("convert_lsu")


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def fmt_s(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


# ------------------------------------------------------------------------------------------------------ worker
def _work(rec: SeqRecord, out_root: str, lsu_root: str) -> tuple[str, dict | None, str | None, int]:
    try:
        row = convert_record(rec, out_root, lsu_root)
        return rec.npz_relpath, row, None, rec.n_txt
    except (LSUParseError, OSError, ValueError) as e:  # logged by the parent; the run continues
        return rec.npz_relpath, None, f"{type(e).__name__}: {e}", rec.n_txt


# ------------------------------------------------------------------------------------------------------ index
def write_index(rows: list[dict], out_root: Path) -> Path:
    rows = sorted(rows, key=lambda r: (r["task"], r["camera"], r["signer"], r["label_idx"], r["repetition"]))
    p = out_root / "index.csv"
    tmp = p.with_suffix(".csv.part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)
    return p


def rebuild_index(out_root: Path) -> list[dict]:
    rows = []
    for p in sorted(out_root.glob("T*/cam*/*.npz")):
        rows.append(index_row_from_npz(p, out_root))
    return rows


# ------------------------------------------------------------------------------------------------------ convert
def run_convert(args) -> int:
    lsu_root, out_root = Path(args.root), Path(args.out)
    t0 = time.time()
    recs, problems = discover(lsu_root, tasks=args.tasks, cameras=args.cameras)
    for p in problems:
        log.warning("discover: %s", p)
    if args.limit:
        recs = recs[: args.limit]
    todo = [r for r in recs if not (out_root / r.npz_relpath).exists()]
    n_files = sum(r.n_txt for r in todo)
    log.info("discovered %d sequences (%d txt files) in %.1fs; %d already converted, %d to do (%d txt files)",
             len(recs), sum(r.n_txt for r in recs), time.time() - t0, len(recs) - len(todo), len(todo), n_files)
    rows: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    t1 = time.time()
    done_files = done_seq = 0
    last_log = 0.0
    if todo:
        with ProcessPoolExecutor(max_workers=min(args.workers, MAX_WORKERS)) as ex:
            futs = [ex.submit(_work, r, str(out_root), str(lsu_root)) for r in todo]
            for fut in as_completed(futs):
                rel, row, err, n = fut.result()
                done_seq += 1
                done_files += n
                if err:
                    failures.append((rel, err))
                    log.error("FAILED %s: %s", rel, err)
                else:
                    rows[rel] = row
                now = time.time()
                if now - last_log > args.log_every or done_seq == len(todo):
                    last_log = now
                    el = now - t1
                    rate = done_files / max(el, 1e-9)
                    eta = (n_files - done_files) / max(rate, 1e-9)
                    log.info("%d/%d sequences, %d/%d files (%.1f%%), %.0f files/s, elapsed %s, ETA %s",
                             done_seq, len(todo), done_files, n_files, 100.0 * done_files / max(n_files, 1), rate,
                             fmt_s(el), fmt_s(eta))
    conv_time = time.time() - t1
    # index over everything present (converted now or before)
    t2 = time.time()
    all_rows = []
    for r in recs:
        rel = r.npz_relpath
        if rel in rows:
            all_rows.append(rows[rel])
        elif (out_root / rel).exists():
            all_rows.append(index_row_from_npz(out_root / rel, out_root))
    if args.limit or set(args.tasks) != {"T1", "T2"} or set(args.cameras) != {0, 1, 2}:
        # partial run: keep rows of other sequences already in the index
        known = {row["path"] for row in all_rows}
        all_rows += [row for row in rebuild_index(out_root) if row["path"] not in known]
    p = write_index(all_rows, out_root)
    log.info("index: %d rows -> %s (%.1fs)", len(all_rows), p, time.time() - t2)
    summary = {
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": list(args.tasks), "cameras": list(args.cameras), "sequences_discovered": len(recs),
        "converted_now": len(rows), "failed": len(failures), "txt_files_converted_now": done_files,
        "conversion_seconds": round(conv_time, 1), "workers": min(args.workers, MAX_WORKERS),
        "per_task_camera": dict(collections.Counter(f"{r['task']}/cam{r['camera']}" for r in all_rows)),
        "failures": failures[:50], "discover_problems": problems[:50],
    }
    (out_root / "convert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("done: converted %d sequences (%d files) in %s; %d failures; per task/camera: %s",
             len(rows), done_files, fmt_s(conv_time), len(failures), summary["per_task_camera"])
    return 1 if failures else 0


# ------------------------------------------------------------------------------------------------------ validate
_HDR = re.compile(rb"(BODY POSE|FACE|RIGHT HAND|LEFT HAND) landmarks")
_KV = re.compile(rb"(x|y|z|visibility): ([^\s]+)")
_PART_OF = {b"BODY POSE": "pose", b"FACE": "face", b"RIGHT HAND": "right", b"LEFT HAND": "left"}


def independent_parse(data: bytes) -> dict:
    """Second, regex-based parser (different code path from lsu_loader) used only for validation."""
    import numpy as np

    out = {}
    hs = list(_HDR.finditer(data))
    for i, h in enumerate(hs):
        body = data[h.end(): hs[i + 1].start() if i + 1 < len(hs) else len(data)]
        part = _PART_OF[h.group(1)]
        kv = _KV.findall(body)
        if not kv:
            out[part] = None
            continue
        keys = ("x", "y", "z", "visibility") if part == "pose" else ("x", "y", "z")
        vals = {k: [float(v) for kk, v in kv if kk.decode() == k] for k in keys}
        out[part] = np.array([vals[k] for k in keys], dtype=np.float32).T
    return out


def run_validate(args) -> int:
    import numpy as np

    lsu_root, out_root = Path(args.root), Path(args.out)
    with open(out_root / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(args.seed)
    sample = rng.sample(rows, min(args.validate, len(rows)))
    n_frames_checked = n_bad = 0
    max_diff = 0.0
    len_mismatch = []
    for row in sample:
        with np.load(out_root / row["path"], allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        meta = json.loads(str(arr["meta"].item()))
        files, gaps = list_frames(lsu_root / meta["source_dir"])
        T = arr["pose"].shape[0]
        if T != len(files) + len(gaps):
            len_mismatch.append((row["path"], T, len(files)))
        vn = meta.get("video_n_frames")
        if vn is not None and vn != T:
            len_mismatch.append((row["path"], T, f"video {vn}"))
        frames = files if args.all_frames else rng.sample(files, min(5, len(files)))
        for fp in frames:
            t = int(re.search(r"_fr(\d+)\.txt$", fp.name).group(1))
            ref = independent_parse(fp.read_bytes())
            n_frames_checked += 1
            ok = True
            for p in PARTS:
                if ref[p] is None:
                    ok &= (not arr[f"{p}_mask"][t]) and not arr[p][t].any()
                else:
                    ok &= bool(arr[f"{p}_mask"][t]) and arr[p][t].shape == ref[p].shape
                    if arr[p][t].shape == ref[p].shape:
                        d = float(np.abs(arr[p][t] - ref[p]).max())
                        max_diff = max(max_diff, d)
                        ok &= d == 0.0
            if not ok:
                n_bad += 1
                log.error("validate: mismatch in %s frame %d", row["path"], t)
    log.info("validate: %d sequences, %d frames re-parsed independently, %d mismatching frames, max |diff| = %g; "
             "length mismatches (npz T vs txt files or video frames): %d %s", len(sample), n_frames_checked, n_bad,
             max_diff, len(len_mismatch), len_mismatch[:10])
    return 1 if (n_bad or len_mismatch) else 0


# ------------------------------------------------------------------------------------------------------ inventory
def run_inventory(args) -> int:
    """Count every file of the raw archive by type/location; list unexpected files; decode a few videos fully."""
    import cv2

    lsu_root = Path(args.root)
    ext = collections.Counter()
    where = collections.Counter()
    unexpected = []
    json_dirs = set()
    known = re.compile(r"^(T\d)_S\d{2}_.+_r\d+_cam\d(_fr\d+\.(txt|json)|\.mp4)$|^T\d_S\d{2}_calibration_matrices\.txt$")
    t0 = time.time()
    for dp, dn, fn in os.walk(lsu_root):
        rel = Path(dp).relative_to(lsu_root)
        kind = "/".join(part for part in rel.parts if part in ("txt", "json", "mp4")) or "other"
        for f in fn:
            ext[Path(f).suffix.lower()] += 1
            where[(rel.parts[0] if rel.parts else ".", kind, Path(f).suffix.lower())] += 1
            if not known.match(f):
                unexpected.append(str(rel / f))
            if kind == "json":
                json_dirs.add(str(rel))
    log.info("inventory walk: %.0fs", time.time() - t0)
    # decode a few videos to compare decoded frame count with container metadata and the txt count
    recs, _ = discover(lsu_root, tasks=("T2", "T1"), cameras=(0, 1, 2), count_files=True)
    rng = random.Random(args.seed)
    decoded = []
    for r in rng.sample(recs, min(args.decode, len(recs))):
        cap = cv2.VideoCapture(str(r.video), cv2.CAP_FFMPEG)
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        pv = probe_video(r.video)
        decoded.append({"seq": r.npz_relpath, "txt": r.n_txt, "decoded": n, "container": pv["n_frames"] if pv else None,
                        "wh": [pv["w"], pv["h"]] if pv else None, "fps": pv["fps"] if pv else None})
    inv = {
        "extensions": dict(ext),
        "by_task_kind_ext": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(where.items())},
        "unexpected_files": unexpected[:200], "n_unexpected": len(unexpected),
        "json_dirs": sorted(json_dirs),
        "decoded_videos": decoded,
    }
    out = REPO_ROOT / "logs" / "lsu_inventory.json"
    out.write_text(json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("inventory: extensions %s; %d unexpected files; json dirs %s; decoded %d videos -> %s",
             dict(ext), len(unexpected), sorted(json_dirs), len(decoded), out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(get_path("lsu_ds_root")))
    ap.add_argument("--out", default=str(get_path("lsu_npz_root")))
    ap.add_argument("--tasks", nargs="+", default=["T2", "T1"], choices=["T1", "T2"])
    ap.add_argument("--cameras", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N sequences (testing)")
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between progress lines")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--validate", type=int, default=0, help="validate N random converted sequences")
    ap.add_argument("--all-frames", action="store_true", help="validate every frame (default: 5 per sequence)")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--decode", type=int, default=24, help="videos to decode fully in --inventory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_logging(REPO_ROOT / "logs" / "convert_lsu.log")
    log.info("args: %s", vars(args))
    if args.inventory:
        return run_inventory(args)
    if args.validate:
        return run_validate(args)
    if args.index_only:
        out_root = Path(args.out)
        rows = rebuild_index(out_root)
        log.info("index rebuilt: %d rows -> %s", len(rows), write_index(rows, out_root))
        return 0
    return run_convert(args)


if __name__ == "__main__":
    sys.exit(main())
