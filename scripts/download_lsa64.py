"""Resumable download of the official LSA64 archive (Ronchetti et al., 2016), verification and safe extraction.

Official page: https://facundoq.github.io/datasets/lsa64/ (CC BY-NC-SA 4.0, cite the CACIC 2016 article).
The page's link labels are partly swapped (checked 2026-12-13 via the served file names and sizes):
  - "cut" (temporally segmented): MEGA link under "Cut", and the Drive link listed under "Pre-processed / Mega"
    (id 18VuWBAx...), both serve lsa64_cut.zip, 1,504,519,604 bytes (identical bytes).
  - "raw": MEGA link under "Raw"; the Drive link listed under both "Raw" and "Cut" (id 1C7k_m2m...) serves
    lsa64_raw.zip, 1,899,156,443 bytes.

MEGA files are AES-128-CTR encrypted; the link fragment holds the key and an 8-byte "meta-MAC" of the plaintext
(chunked CBC-MAC). We download the ciphertext with HTTP Range requests (resumable: re-run the script and it continues
from the partial file), then decrypt and verify the MEGA MAC in one pass using the libcrypto DLL that ships with
CPython (no extra Python dependency). The ZIP members' CRC32s are then checked before a zip-slip-safe extraction.

Usage (from the repo root):
    uv run python scripts/download_lsa64.py                     # cut version from MEGA -> C:/data/LSA64
    uv run python scripts/download_lsa64.py --source gdrive --extract   # same cut zip from Google Drive
    uv run python scripts/download_lsa64.py --version raw --source gdrive
    uv run python scripts/download_lsa64.py --skip-download --extract   # only (re)extract the verified zip

Outputs (outside the repo, `get_path("lsa64_root")`):
    lsa64_<version>.zip, download_info.json (URL, size, SHA256, MAC check), raw/ (extracted videos).
The downloaded data is treated as untrusted: nothing inside it is executed.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import glob
import hashlib
import json
import logging
import os
import struct
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python scripts/...` without install
from landmark_signs.paths import REPO_ROOT, get_path  # noqa: E402

OFFICIAL_PAGE = "https://facundoq.github.io/datasets/lsa64/"
SOURCES = {
    ("cut", "mega"): "https://mega.nz/#!FQJGCYba!uJKGKLW1VlpCpLCrGVu89wyQnm9b4sKquCOEAjW5zMo",
    ("cut", "gdrive"): "https://drive.google.com/file/d/18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ/view?usp=sharing",
    ("raw", "mega"): "https://mega.nz/#!kJBDxLSL!zamibF1KPtgQFHn3RM0L1WBuhcBUvo0N0Uec9hczK_M",
    ("raw", "gdrive"): "https://drive.google.com/file/d/1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh/view?usp=sharing",
}
GDRIVE_DIRECT = "https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
MEGA_API = "https://g.api.mega.co.nz/cs"
USER_AGENT = "Mozilla/5.0 (research dataset downloader)"
BLOCK = 1 << 20

log = logging.getLogger("download_lsa64")


# ----------------------------------------------------------------------------------------------- libcrypto (ctypes)
class _Aes:
    """Minimal AES-128 (CTR / CBC without padding) through CPython's bundled libcrypto."""

    def __init__(self) -> None:
        import _ssl  # noqa: F401  (makes sure the DLL directory is the interpreter's)

        cands = []
        for base in {sys.base_prefix, sys.prefix, os.path.dirname(sys.executable)}:
            cands += glob.glob(os.path.join(base, "DLLs", "libcrypto*.dll"))
            cands += glob.glob(os.path.join(base, "libcrypto*.dll"))
        cands += ["libcrypto.so.3", "libcrypto.so", "libcrypto.dylib"]
        self.lib = None
        for c in cands:
            try:
                self.lib = ctypes.CDLL(c)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError("libcrypto not found; install `cryptography` or use --source gdrive (raw version)")
        L = self.lib
        L.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
        L.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
        L.EVP_aes_128_ctr.restype = ctypes.c_void_p
        L.EVP_aes_128_cbc.restype = ctypes.c_void_p
        L.EVP_EncryptInit_ex.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                         ctypes.c_char_p]
        L.EVP_EncryptUpdate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
                                        ctypes.c_char_p, ctypes.c_int]
        L.EVP_CIPHER_CTX_set_padding.argtypes = [ctypes.c_void_p, ctypes.c_int]

    def new(self, mode: str, key: bytes, iv: bytes) -> "_Ctx":
        cipher = self.lib.EVP_aes_128_ctr() if mode == "ctr" else self.lib.EVP_aes_128_cbc()
        ctx = self.lib.EVP_CIPHER_CTX_new()
        if not ctx or self.lib.EVP_EncryptInit_ex(ctx, cipher, None, key, iv) != 1:
            raise RuntimeError("EVP_EncryptInit_ex failed")
        self.lib.EVP_CIPHER_CTX_set_padding(ctx, 0)
        return _Ctx(self.lib, ctx)


class _Ctx:
    def __init__(self, lib, ctx) -> None:
        self.lib, self.ctx = lib, ctx

    def update(self, data: bytes) -> bytes:
        out = ctypes.create_string_buffer(len(data) + 32)
        n = ctypes.c_int(0)
        if self.lib.EVP_EncryptUpdate(self.ctx, out, ctypes.byref(n), data, len(data)) != 1:
            raise RuntimeError("EVP_EncryptUpdate failed")
        return out.raw[: n.value]

    def __del__(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.EVP_CIPHER_CTX_free(self.ctx)
            self.ctx = None


# ------------------------------------------------------------------------------------------------------- MEGA helpers
def _b64url(s: str) -> bytes:
    s = s.replace("-", "+").replace("_", "/").replace(",", "")
    return base64.b64decode(s + "=" * (-len(s) % 4))


def _a32(b: bytes) -> list[int]:
    return list(struct.unpack(">%dI" % (len(b) // 4), b))


def _s(a: list[int]) -> bytes:
    return struct.pack(">%dI" % len(a), *a)


def parse_mega_link(link: str) -> tuple[str, bytes, bytes, tuple[int, int]]:
    """Return (handle, aes_key16, ctr_iv16, meta_mac) for a public MEGA file link (old `#!h!k` or `/file/h#k`)."""
    if "#!" in link:
        handle, key = link.split("#!", 1)[1].split("!", 1)
    else:
        handle, key = link.rsplit("/file/", 1)[1].split("#", 1)
    k = _a32(_b64url(key))
    if len(k) != 8:
        raise ValueError("unexpected MEGA key length")
    aes_key = _s([k[0] ^ k[4], k[1] ^ k[5], k[2] ^ k[6], k[3] ^ k[7]])
    iv = _s([k[4], k[5], 0, 0])
    return handle, aes_key, iv, (k[6], k[7])


def mega_file_info(handle: str, aes_key: bytes, aes: _Aes) -> dict:
    req = urllib.request.Request(
        MEGA_API + "?id=%d" % int(time.time()),
        data=json.dumps([{"a": "g", "g": 1, "ssl": 1, "p": handle}]).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read())
    info = resp[0] if isinstance(resp, list) else resp
    if isinstance(info, int):
        raise RuntimeError(f"MEGA API error code {info}")
    name = None
    try:  # attributes: AES-CBC(zero IV) of 'MEGA{"n": ...}' (only used to report the remote file name)
        name = _mega_decrypt_attr(_b64url(info["at"]), aes_key, aes)
    except Exception as e:  # cosmetic only
        log.warning("could not decrypt MEGA attributes: %s", e)
    return {"url": info["g"], "size": int(info["s"]), "name": name}


def _mega_decrypt_attr(at: bytes, key: bytes, aes: _Aes) -> str | None:
    """Decrypt MEGA attributes with AES-CBC (zero IV). Uses ECB decryption via libcrypto's EVP_Decrypt*."""
    L = aes.lib
    L.EVP_aes_128_ecb.restype = ctypes.c_void_p
    L.EVP_DecryptInit_ex.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                     ctypes.c_char_p]
    L.EVP_DecryptUpdate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
                                    ctypes.c_char_p, ctypes.c_int]
    ctx = L.EVP_CIPHER_CTX_new()
    try:
        L.EVP_DecryptInit_ex(ctx, L.EVP_aes_128_ecb(), None, key, None)
        L.EVP_CIPHER_CTX_set_padding(ctx, 0)
        out = ctypes.create_string_buffer(len(at) + 32)
        n = ctypes.c_int(0)
        L.EVP_DecryptUpdate(ctx, out, ctypes.byref(n), at, len(at))
        ecb = out.raw[: n.value]
    finally:
        L.EVP_CIPHER_CTX_free(ctx)
    prev, plain = b"\0" * 16, b""
    for i in range(0, len(ecb), 16):  # CBC = ECB-decrypt XOR previous ciphertext block
        plain += bytes(a ^ b for a, b in zip(ecb[i:i + 16], prev))
        prev = at[i:i + 16]
    if not plain.startswith(b"MEGA"):
        return None
    return json.loads(plain[4:].rstrip(b"\0").decode("utf-8", "replace")).get("n")


def mega_chunks(size: int):
    """MEGA MAC chunk boundaries: 128 KiB, 256 KiB, ..., 1 MiB, then 1 MiB each."""
    p, s = 0, 0x20000
    while p + s < size:
        yield p, s
        p += s
        if s < 0x100000:
            s += 0x20000
    yield p, size - p


def decrypt_and_verify(enc_path: Path, out_path: Path, aes_key: bytes, iv: bytes, meta_mac, aes: _Aes) -> dict:
    """AES-CTR decrypt `enc_path` -> `out_path`, computing MEGA's chunk MAC and SHA256 of the plaintext."""
    size = enc_path.stat().st_size
    ctr = aes.new("ctr", aes_key, iv)
    mac_iv = iv[:8] + iv[:8]
    outer = aes.new("cbc", aes_key, b"\0" * 16)
    sha = hashlib.sha256()
    file_mac = b"\0" * 16
    t0 = time.time()
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    with open(enc_path, "rb") as fi, open(tmp, "wb") as fo:
        for i, (_, n) in enumerate(mega_chunks(size)):
            plain = ctr.update(fi.read(n))
            fo.write(plain)
            sha.update(plain)
            padded = plain + b"\0" * (-len(plain) % 16)
            chunk_mac = aes.new("cbc", aes_key, mac_iv).update(padded)[-16:]
            file_mac = outer.update(chunk_mac)
            if i % 300 == 0:
                log.info("decrypt %.0f%%", 100.0 * fo.tell() / max(size, 1))
    m = _a32(file_mac)
    ok = (m[0] ^ m[1], m[2] ^ m[3]) == tuple(meta_mac)
    if not ok:
        raise RuntimeError("MEGA MAC mismatch: download corrupted (delete the .enc file and retry)")
    os.replace(tmp, out_path)
    log.info("decrypted + MEGA MAC verified in %.0f s", time.time() - t0)
    return {"mega_mac_ok": ok, "sha256": sha.hexdigest()}


# ------------------------------------------------------------------------------------------------ resumable download
def ranged_download(url_fn, dest: Path, total: int, max_retries: int = 30) -> None:
    """Download to `dest` with HTTP Range, resuming from its current size. `url_fn()` returns a fresh URL."""
    retries = 0
    while True:
        have = dest.stat().st_size if dest.exists() else 0
        if have == total:
            log.info("download complete: %s (%d bytes)", dest, have)
            return
        if have > total:
            raise RuntimeError(f"{dest} is larger than expected ({have} > {total}); delete it and retry")
        try:
            url = url_fn()
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:
                    raise RuntimeError(f"server ignored Range (HTTP {r.status})")
                t0, got, last = time.time(), 0, 0.0
                with open(dest, "ab") as f:
                    while True:
                        buf = r.read(BLOCK)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                        now = time.time()
                        if now - last > 10:
                            last = now
                            rate = got / max(now - t0, 1e-6)
                            done = have + got
                            eta = (total - done) / max(rate, 1)
                            log.info("%6.2f%%  %7.1f / %.1f MB  %5.2f MB/s  ETA %s", 100 * done / total,
                                     done / 1e6, total / 1e6, rate / 1e6, time.strftime("%H:%M:%S", time.gmtime(eta)))
            retries = 0
        except Exception as e:  # network hiccup: retry with a fresh URL from where we stopped
            retries += 1
            if retries > max_retries:
                raise
            log.warning("download error (%s); retry %d/%d in 15 s", e, retries, max_retries)
            time.sleep(15)


# ------------------------------------------------------------------------------------------------------- extraction
def safe_extract(zip_path: Path, out_dir: Path) -> dict:
    """CRC-check every member, then extract with zip-slip protection. Returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC error in member {bad!r}")
        n_files = 0
        for info in z.infolist():
            target = (out_dir / info.filename).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise RuntimeError(f"unsafe path in archive: {info.filename!r}")
            if info.is_dir():
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                n_files += 1
                continue
            z.extract(info, out_dir)
            n_files += 1
    log.info("extracted %d files into %s (CRC32 of all members OK)", n_files, out_dir)
    return {"n_files": n_files}


def probe_videos(video_dir: Path, out_csv: Path) -> None:
    """Write per-video container specs (OpenCV) and a short summary: the source for docs/lsa64_layout.md numbers."""
    import collections
    import csv

    import cv2

    rows = []
    for p in sorted(video_dir.rglob("*.mp4")):
        cap = cv2.VideoCapture(str(p))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cc = int(cap.get(cv2.CAP_PROP_FOURCC))
        rows.append({"file": p.relative_to(video_dir).as_posix(), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": round(fps, 3), "frame_count": n,
                     "duration_s": round(n / fps, 3) if fps else "", "size_bytes": p.stat().st_size,
                     "fourcc": "".join(chr((cc >> 8 * i) & 0xFF) for i in range(4))})
        cap.release()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fc = sorted(r["frame_count"] for r in rows)
    specs = collections.Counter((r["width"], r["height"], r["fps"], r["fourcc"]) for r in rows)
    log.info("probed %d videos -> %s; specs %s; frames min/median/mean/max %d/%d/%.1f/%d; total %.1f MB",
             len(rows), out_csv, dict(specs), fc[0], fc[len(fc) // 2], sum(fc) / len(fc), fc[-1],
             sum(r["size_bytes"] for r in rows) / 1e6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["cut", "raw"], default="cut")
    ap.add_argument("--source", choices=["mega", "gdrive"], default="mega")
    ap.add_argument("--root", type=Path, default=None, help="default: get_path('lsa64_root')")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--extract", action="store_true", help="extract into <root>/raw after verification")
    ap.add_argument("--keep-encrypted", action="store_true")
    ap.add_argument("--probe", action="store_true", help="write <root>/video_probe.csv (per-video specs)")
    args = ap.parse_args()

    root = args.root or get_path("lsa64_root")
    root.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(REPO_ROOT / "logs" / "download_lsa64.log", encoding="utf-8")])
    key = (args.version, args.source)
    if key not in SOURCES:
        raise SystemExit(f"no official {args.source} link for the {args.version} version (see {OFFICIAL_PAGE})")
    link = SOURCES[key]
    zip_path = root / f"lsa64_{args.version}.zip"
    info_path = root / "download_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}

    if not args.skip_download and not (zip_path.exists() and info.get("zip") == zip_path.name):
        if args.source == "mega":
            aes = _Aes()
            handle, aes_key, iv, meta_mac = parse_mega_link(link)
            meta = mega_file_info(handle, aes_key, aes)
            log.info("MEGA file %s: %d bytes (%s)", meta["name"], meta["size"], link)
            enc = root / f"lsa64_{args.version}.zip.enc"
            ranged_download(lambda: mega_file_info(handle, aes_key, aes)["url"], enc, meta["size"])
            res = decrypt_and_verify(enc, zip_path, aes_key, iv, meta_mac, aes)
            if not args.keep_encrypted:
                enc.unlink()
            info = {"zip": zip_path.name, "official_page": OFFICIAL_PAGE, "url": link, "host": "mega",
                    "remote_name": meta["name"], "size_bytes": meta["size"], **res}
        else:
            fid = link.split("/d/")[1].split("/")[0]
            url = GDRIVE_DIRECT.format(fid=fid)
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers["Content-Range"].split("/")[1])
                remote = r.headers.get("Content-Disposition", "")
            part = zip_path.with_suffix(".zip.part")
            ranged_download(lambda: url, part, total)
            sha = hashlib.sha256()
            with open(part, "rb") as f:
                for buf in iter(lambda: f.read(BLOCK), b""):
                    sha.update(buf)
            os.replace(part, zip_path)
            info = {"zip": zip_path.name, "official_page": OFFICIAL_PAGE, "url": link, "host": "gdrive",
                    "remote_name": remote, "size_bytes": total, "sha256": sha.hexdigest()}
        info["downloaded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        info_path.write_text(json.dumps(info, indent=2))
        log.info("wrote %s", info_path)

    if args.extract:
        res = safe_extract(zip_path, root / "raw")
        info.update({"extracted_to": str(root / "raw"), "n_files_extracted": res["n_files"]})
        info_path.write_text(json.dumps(info, indent=2))
    if args.probe:
        probe_videos(root / "raw", root / "video_probe.csv")


if __name__ == "__main__":
    main()
