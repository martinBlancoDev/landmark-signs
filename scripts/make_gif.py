"""Turn a recorded demo clip (scripts/demo_webcam.py --record) into an optimized GIF for the README with ffmpeg's
two-stage palette method: `palettegen` computes a 256-colour (or fewer) palette for the clip, `paletteuse` maps every
frame onto it (with Bayer dithering and "rectangle" diff mode, which keeps GIFs of mostly static scenes small). The
frame rate and width are reduced first.

    uv run python scripts/make_gif.py demo.mp4 docs/figures/demo.gif --start 2 --duration 25
    uv run python scripts/make_gif.py demo.mp4 demo.gif --fps 8 --width 480 --colors 96      # smaller file

Only clips of yourself: never make a GIF from LSU-DS videos (license: no LSU-DS signers in any figure or GIF; the
script refuses inputs under the LSU-DS root). ffmpeg must be on PATH.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from landmark_signs.paths import get_path

DITHERS = {"bayer": "bayer:bayer_scale=5", "sierra": "sierra2_4a", "none": "none"}


def build_filter(fps: float = 10, width: int = 640, colors: int = 128, dither: str = "bayer") -> str:
    """ffmpeg filter graph: fps + lanczos downscale, then palettegen and paletteuse on the same stream (one pass)."""
    if dither not in DITHERS:
        raise ValueError(f"dither must be one of {sorted(DITHERS)}")
    if not 2 <= int(colors) <= 256:
        raise ValueError("colors must be in [2, 256]")
    return (f"[0:v]fps={fps:g},scale={int(width)}:-1:flags=lanczos,split[a][b];"
            f"[a]palettegen=max_colors={int(colors)}:stats_mode=diff[p];"
            f"[b][p]paletteuse=dither={DITHERS[dither]}:diff_mode=rectangle")


def build_command(src: str | Path, dst: str | Path, start: float | None = None, duration: float | None = None,
                  fps: float = 10, width: int = 640, colors: int = 128, dither: str = "bayer",
                  ffmpeg: str = "ffmpeg") -> list[str]:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if start:
        cmd += ["-ss", f"{float(start):g}"]
    if duration:
        cmd += ["-t", f"{float(duration):g}"]
    cmd += ["-i", str(src), "-filter_complex", build_filter(fps, width, colors, dither), "-loop", "0", str(dst)]
    return cmd


def is_lsu_ds_file(path: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(get_path("lsu_ds_root").resolve())
        return True
    except (ValueError, KeyError, OSError):
        return False


def make_gif(src: str | Path, dst: str | Path, **kw) -> Path:
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)
    if is_lsu_ds_file(src):
        raise SystemExit("refusing to make a GIF from an LSU-DS video (docs/lsu_license_notes.md)")
    ffmpeg = shutil.which(kw.pop("ffmpeg", "ffmpeg"))
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_command(src, dst, ffmpeg=ffmpeg, **kw), check=True)
    return dst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="recorded clip (.mp4)")
    ap.add_argument("dst", help="output .gif")
    ap.add_argument("--start", type=float, default=None, help="start time in s")
    ap.add_argument("--duration", type=float, default=None, help="length in s (20-30 s for the README)")
    ap.add_argument("--fps", type=float, default=10, help="GIF frame rate (default 10)")
    ap.add_argument("--width", type=int, default=640, help="GIF width in px (default 640)")
    ap.add_argument("--colors", type=int, default=128, help="palette size, 2-256 (default 128)")
    ap.add_argument("--dither", choices=sorted(DITHERS), default="bayer")
    a = ap.parse_args(argv)
    out = make_gif(a.src, a.dst, start=a.start, duration=a.duration, fps=a.fps, width=a.width, colors=a.colors,
                   dither=a.dither)
    mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({mb:.1f} MB)")
    if mb > 8:
        print("hint: GitHub READMEs load GIFs above ~8 MB slowly; try --fps 8 --width 480 --colors 96 or a shorter "
              "--duration", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
