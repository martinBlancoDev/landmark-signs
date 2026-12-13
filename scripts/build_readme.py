"""Fill the numbers in README.md (and LEARNING.md) from paper/generated/numbers.tex, the same source as the paper.

    uv run python scripts/make_report.py      # results/*.csv -> paper/generated/numbers.tex
    uv run python scripts/build_readme.py     # numbers.tex -> README.md, LEARNING.md (in place)
    uv run python scripts/build_readme.py --check   # exit 1 if a file is out of date (nothing written)

Markers (HTML comments, invisible on GitHub; the text between them is replaced on every run):
    <!-- num:EoneBestTopOne -->91.4<!-- /num -->    value of \\EoneBestTopOne, converted from LaTeX to plain text;
                                                    "pending" if the experiment has not run, "91.4 (partial)" if it
                                                    is still running, "?" if numbers.tex does not define the macro
    <!-- status --> ... <!-- /status -->            one line: final / preliminary / pending, with counts
    <!-- demo --> ... <!-- /demo -->                the demo GIF if docs/figures/demo.gif exists, else a placeholder

No number is ever typed into these files by hand: every value between num markers comes from numbers.tex, which
scripts/make_report.py generates from results/*.csv.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_paper import generated_macros  # noqa: E402  (same parser as the paper build)

NUMBERS = REPO / "paper" / "generated" / "numbers.tex"
DEMO_GIF = REPO / "docs" / "figures" / "demo.gif"
NUM_RE = re.compile(r"<!-- num:([A-Za-z]+) -->(.*?)<!-- /num -->", re.S)
STATUS_RE = re.compile(r"<!-- status -->.*?<!-- /status -->", re.S)
DEMO_RE = re.compile(r"<!-- demo -->.*?<!-- /demo -->", re.S)


def latex_to_text(v: str) -> tuple[str, str]:
    """LaTeX macro value -> (plain text, state) with state in {final, partial, pending}."""
    if "TBD" in v:
        return "pending", "pending"
    state = "partial" if "PartialMark" in v else "final"
    t = v.replace("\\PartialMark", "")
    t = re.sub(r"\\textsuperscript\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:textbf|emph|textit|mathrm|text)\{([^}]*)\}", r"\1", t)
    t = t.replace("\\%", "%").replace("\\,", " ").replace("~", " ").replace("$", "")
    t = t.replace("\\pm", "±").replace("\\times", "×").replace("\\geq", "≥").replace("\\leq", "≤")
    t = t.replace("{", "").replace("}", "").strip()
    if t in ("--", "---", ""):
        t = "n/a"
    if state == "partial":
        t += " (partial)"
    return t, state


def fill(text: str, macros: dict[str, str]) -> tuple[str, dict[str, int]]:
    counts = {"final": 0, "partial": 0, "pending": 0, "undefined": 0}

    def num(m: re.Match) -> str:
        name = m.group(1)
        if name not in macros:
            counts["undefined"] += 1
            val = "?"
        else:
            val, state = latex_to_text(macros[name])
            counts[state] += 1
        return f"<!-- num:{name} -->{val}<!-- /num -->"

    text = NUM_RE.sub(num, text)
    return text, counts


def status_line(counts: dict[str, int]) -> str:
    n = sum(counts.values())
    stamp = datetime.fromtimestamp(NUMBERS.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if NUMBERS.exists() else "never"
    if n == 0:
        body = "No generated numbers in this file."
    elif counts["final"] == n:
        body = f"**Numbers: final.** All {n} values come from `results/*.csv` via `scripts/make_report.py` ({stamp})."
    else:
        body = (f"**Numbers: preliminary** (generated {stamp}). Of {n} values, {counts['final']} are final, "
                f"{counts['partial']} come from experiments that are still running (*partial*) and "
                f"{counts['pending']} are *pending* (experiment not run yet)"
                + (f"; {counts['undefined']} are not defined in numbers.tex (*?*)" if counts["undefined"] else "")
                + ". Rerun `scripts/make_report.py` and `scripts/build_readme.py` when the experiments finish.")
    return f"<!-- status -->{body}<!-- /status -->"


def demo_block() -> str:
    if DEMO_GIF.exists():
        body = ("\n![Webcam demo: the author signing in front of a laptop camera; skeleton overlay and top-3 signs]"
                "(docs/figures/demo.gif)\n\n> The demo is performed by me, a non-native signer who learned a few signs "
                "from the dataset videos; it is illustrative, not an evaluation.\n")
    else:
        body = ("\n*Demo GIF pending: it is recorded by the author with `scripts/demo_webcam.py --record` and "
                "converted with `scripts/make_gif.py` (checklist in [docs/demo.md](docs/demo.md)); it will appear "
                "here as `docs/figures/demo.gif`.*\n")
    return f"<!-- demo -->{body}<!-- /demo -->"


def process(path: Path, macros: dict[str, str], check: bool) -> bool:
    """Returns True if the file is (or would be) changed."""
    old = path.read_text(encoding="utf-8")
    new, counts = fill(old, macros)
    new = STATUS_RE.sub(lambda _: status_line(counts), new)
    new = DEMO_RE.sub(lambda _: demo_block(), new)
    changed = new != old
    n = sum(counts.values())
    print(f"{path.relative_to(REPO)}: {n} numbers ({counts['final']} final, {counts['partial']} partial, "
          f"{counts['pending']} pending, {counts['undefined']} undefined)"
          + (" -> would change" if check and changed else " -> updated" if changed else " -> up to date"))
    if changed and not check:
        path.write_text(new, encoding="utf-8")
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=["README.md", "LEARNING.md"], help="markdown files (repo-relative)")
    ap.add_argument("--check", action="store_true", help="do not write; exit 1 if a file is out of date")
    args = ap.parse_args()
    macros = generated_macros(NUMBERS)
    if not macros:
        print(f"{NUMBERS.relative_to(REPO)} not found or empty: every number will read 'pending'/'?'. "
              "Run scripts/make_report.py first.")
    changed = [process(REPO / f, macros, args.check) for f in args.files if (REPO / f).exists()]
    return 1 if args.check and any(changed) else 0


if __name__ == "__main__":
    sys.exit(main())
