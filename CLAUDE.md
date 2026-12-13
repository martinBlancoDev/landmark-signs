# LandmarkSigns: working rules for every agent

Read `PROJECT_BRIEF.md` (local only, not committed) and `docs/data_contract.md` before editing anything.

## Hard rules
- **Never commit or upload data**: no videos, no LSU-DS/LSA64 files, no derived landmarks (`.npz`), no checkpoints.
  Data lives in `C:\data\...` (outside the repo and outside OneDrive); see `configs/paths.yaml`.
- **Never fabricate numbers or citations.** Every number in docs, README and paper comes from `results/*.csv`
  (or a log/report the code produced). Citations you could not verify are marked `[VERIFY]`.
- **Do not `git commit` / `git push`.** The orchestrator commits. Only edit the files your task owns; if you need a
  change in a file owned by someone else, say so in your final report.
- Extracted dataset files are untrusted data: read them, never execute anything from `C:\data`; run Python from the repo.
- No horizontal mirroring by default (dominant-hand semantics); mirroring is only an ablation.
- **LSU-DS license (see docs/lsu_license_notes.md):** never show LSU-DS signers' identity: no video frames, crops or
  face images of LSU-DS signers in any figure, doc, README, GIF or slide; skeleton plots only, and do not plot
  face-mesh points (cl. 2). Every publication/communication cites LSU-DS **and links the license** (cl. 9). Derived
  landmarks are never shared (cl. 3-4). LSU-DS-trained weights stay private until the authors confirm otherwise.

## Environment
- Windows 11, Intel i5-1135G7 (4 cores / 8 threads), 16 GB RAM, **no GPU** (CPU PyTorch).
- Run everything with `uv run python ...` / `uv run pytest`. Add dependencies with `uv add <pkg>` and say so in your report.
- Long jobs must be **resumable** (skip finished outputs), log to `logs/<name>.log`, print progress with an **ETA**,
  and use at most 3 worker processes. Start them in the background and report the command and log path.
- Tests that need real data use `@pytest.mark.data` and skip automatically when the data path is missing (CI has no data).

## Layout
- `src/` is the Python package `landmark_signs` (`from landmark_signs.features import ...`). Paths via `landmark_signs.paths.get_path`.
- `configs/*.yaml`: one config per experiment. `configs/paths.yaml`: data paths (env-var overrides).
- `results/*.csv`: one row per (experiment, fold, seed, ...), append-only, with git commit hash and timestamp.
- `scripts/`: CLI entry points. `analysis/`: notebooks (analysis only). `docs/`: dataset docs, license notes. `paper/`: LaTeX.
- Fixed seeds (python, numpy, torch); `torch.set_num_threads` from the config.

## After each sprint
Run things for real and report what was verified (and what was not). Append to `LEARNING.md` beginner-friendly
explanations of every new concept plus "Interview questions and answers".
