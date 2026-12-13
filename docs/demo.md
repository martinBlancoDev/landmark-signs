# Local webcam demo (Sprint 4A)

`scripts/demo_webcam.py` runs the whole pipeline live on a CPU laptop:

```
webcam (OpenCV) -> MediaPipe Tasks PoseLandmarker + HandLandmarker (VIDEO mode, src/mp_extract.py)
  -> capture window (Space start/stop, or a fixed window) -> the training feature code (src/features.py)
  -> the checkpoint's Standardizer + model (PyTorch, CPU) -> overlay: skeleton, top-3 signs, FPS, inference ms
```

Nothing is re-implemented for the demo: a capture window becomes a data-contract sequence
(`mp_extract.stack_frames` + `features.make_sequence`), then `features.compute_features`, the checkpoint's
`Standardizer` and `train.predict_scores` run, the same three steps as `train.predict_sequence` (a unit test checks
that the outputs are identical). Helpers live in `src/live.py`; tests in `tests/test_live.py`.

## Which model

| checkpoint | trained on | use |
|---|---|---|
| `<checkpoints_root>/final/final_lsu_t2/gru_seed0.pt` | LSU-DS T2 (23 signs), camera 0, landmarks **shipped with LSU-DS** (legacy MediaPipe Holistic) | local demo only. LSU-DS-trained weights stay private (`docs/lsu_license_notes.md`) |
| `<checkpoints_root>/final/final_lsa64/gru_seed0.pt` | LSA64 (64 signs), landmarks extracted with MediaPipe **Tasks** (`scripts/extract_lsa64.py`) | the public demo (browser demo, shareable weights) |

Both are *final demo models* (`scripts/train_final.py`): trained on all signers except one validation signer that is
used only for early stopping. There is no test signer, so their validation accuracy is optimistic and is **not** a
result; the paper's numbers come from the LOSO experiments. `checkpoints_root` is `C:/data/checkpoints`
(`configs/paths.yaml`), outside the repo.

```bash
uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml   # ~5 min on the i5-1135G7
uv run python scripts/train_final.py --config configs/final_lsa64.yaml    # once C:/data/lsa64_npz is complete
uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml --set model.type=transformer  # if E1 says so
```

The architecture is the best E1 model (default GRU until E1 is finished). A run with `--set` overrides is saved with
a `__<hash>` suffix, so a quick test model never overwrites the real one. Each checkpoint has a `.json` next to it
with the metadata (labels, signers, validation accuracy, training statistics for the domain check), without weights.

## Run

```bash
uv run python scripts/demo_webcam.py                                       # newest checkpoint under <checkpoints_root>/final
uv run python scripts/demo_webcam.py --checkpoint C:/data/checkpoints/final/final_lsu_t2/gru_seed0.pt
uv run python scripts/demo_webcam.py --fixed-window 2.0                    # Space records a fixed 2 s window
uv run python scripts/demo_webcam.py --fixed-window auto                   # window = median training clip length
uv run python scripts/demo_webcam.py --record C:/data/demo/take1.mp4       # save the annotated window (MP4)
uv run python scripts/demo_webcam.py --video clip.mp4 --headless           # replay a file as if it were the webcam
uv run python scripts/demo_webcam.py --video clip.mp4 --headless --realtime   # ... dropping frames like a webcam
```

**Keys:** `Space` starts a sign and `Space` again stops it (with `--fixed-window`: `Space` starts a window that stops
by itself; a second `Space` stops it early). `Q` or `Esc` quits. The prediction stays on screen for 3 s (`--hold`).
A capture shorter than 8 frames (`--min-frames`) is not classified; a Space capture stops by itself after 10 s
(`--max-duration`).

**Sign like the training clips:** start with the hands at rest, press Space, sign once, return the hands to rest,
press Space. The LSU-DS training clips contain one sign with the hands starting and ending at rest, and last about
5 s (the median training clip length is stored in the checkpoint and used by `--fixed-window auto`). A 2 s fixed window
is much shorter than that; the domain check then flags the duration (see the example below).

| flag | default | meaning |
|---|---|---|
| `--checkpoint` | newest `.pt` under `<checkpoints_root>/final` | the model |
| `--camera`, `--backend`, `--cam-size` | `0`, `auto`, driver default | webcam index, OpenCV backend (`dshow`, `msmf`), e.g. `1280x720` |
| `--video`, `--realtime` | off | replay a file (every frame, timestamps i/fps), or paced to the wall clock with frame skipping |
| `--fixed-window S\|auto`, `--continuous` | Space start/stop | fixed windows; back-to-back windows (implied for `--video` with `--fixed-window` and for `--headless` webcam) |
| `--hold`, `--min-frames`, `--max-duration` | 3 s, 8, 10 s | display time, shortest capture, longest Space capture |
| `--width` | 640 | MediaPipe input width in px (0 = full resolution) |
| `--threads` | 2 | MediaPipe CPU threads per model |
| `--parallel` / `--no-parallel` | on | run the pose and hand models concurrently in two threads |
| `--pose-variant` | `full` | `lite` is faster but differs from the training landmarks (downloaded on first use) |
| `--headless` | off | no window; predictions, timings and the summary are printed |
| `--record`, `--record-fps` | off | annotated MP4; fps = the video's fps or the measured loop rate |
| `--mirror-display` / `--no-mirror-display` | selfie view for the webcam | display only; MediaPipe always gets the unmirrored frame |
| `--input-mirrored` | off | the camera already delivers a mirrored image (flipped back before MediaPipe) |
| `--lang` | `both` | `es` (Spanish gloss), `en`, `both` ("Perro (dog)") |
| `--json`, `--log` | off, `logs/demo_webcam.log` | predictions + run summary as JSON; log file |

Video files: by default the whole file is one capture (as if Space were pressed at the first and last frame); with
`--fixed-window` it is cut into back-to-back windows. Recording an LSU-DS video is refused (license: no LSU-DS
signers in any figure, GIF or video).

**On screen:** the upper-body pose (shoulders, elbows, wrists, hips when visible) and both hands (signer's left
hand orange, right hand blue). Face points are never drawn and no face mesh is computed. Top left: landmark FPS
(1000 / median landmark ms over the last 30 frames), loop FPS, inference ms of the last prediction, and which hands
are detected in the current frame; under them, in orange, the first domain-check reason when there is one. Top
right: the domain badge (result of the last prediction) and the top-3 signs with probabilities. Bottom: the capture
status (a red dot and a progress bar while recording).

## Domain check

The LSU-DS model was trained on the landmarks **shipped with LSU-DS**, produced by an older MediaPipe (Holistic).
The demo runs the current MediaPipe **Tasks** models, as the browser demo will. These are different landmark models.
`docs/lsu_tasks_vs_provided.md` measures the difference on 5 LSU-DS videos. The largest effect is that Tasks detects
the signers' right hand in far fewer frames than the provided landmarks (58.0% vs 97.3% of frames, pooled). The
pose and the left hand match closely, and there is a shoulder-width difference of about 3%. The LSA64 model is
trained on Tasks landmarks, so for it this gap does not exist.

After every prediction the demo compares the window with the training set (`src/live.py`):

1. **Statistics per window**, computed the same way for every training sequence by `scripts/train_final.py` and
   stored in the checkpoint (`domain_stats`): left- and right-hand detection rate (fraction of frames), window
   duration in seconds, mean |z| of the standardized features and the fraction of features with |z| > 4. The
   standardized features are what the model receives: z = (feature - training mean) / training std, per channel,
   with the checkpoint's `Standardizer`, over the entries whose part (hand/pose) is detected.
2. **z-score against the training distribution:** z = (live - training mean) / max(training std, floor), with floors
   of 0.05 for rates and |z|, 0.01 for the |z| > 4 fraction and 0.25 s for the duration, so a statistic that was
   almost constant in training does not turn a tiny difference into a huge z.
3. **Flags** (default `--z-thresh 3`): a hand-detection rate with |z| > 3 *and* at least 15 percentage points
   difference ("hands"); a duration with |z| > 3 ("duration"); a feature magnitude with z > 3 ("features").
4. Each flag is logged as a warning (`logs/demo_webcam.log`, and the console) and the badge turns orange
   (`DOMAIN SHIFT: hands, ...`) with the first reason underneath.

Checkpoints without `domain_stats` (e.g. LOSO fold models) fall back to the Standardizer alone. They flag mean |z| > 2
or more than 1/16 of the features beyond |z| > 4. These bounds hold on the training set by construction: every
channel has E[z²] = 1 there, so E|z| <= 1 (Jensen) and P(|z| > 4) <= 1/16 (Chebyshev).

A flag means "the model sees something unusual, trust the prediction less". It does not mean that the prediction is
wrong, and passing the check does not mean that it is right.

## Measured on this laptop

Setup: i5-1135G7, CPU only, mediapipe 1.4.0, pose `full` + hand models, PyTorch 2.15 CPU (1 thread for the classifier).
All runs were on 2026-12-13, **with other jobs running in the background**, whose load changed during the session (see
the speed table). Re-measure on an idle laptop before quoting any speed. Source: `logs/demo_webcam.log` (one
`start {...}` line with the settings and one `summary:` line per run) and `logs/final_lsu_t2.log`.

**Quick final model used for the tests** (kept as `<checkpoints_root>/final/final_lsu_t2/gru_seed0_partial623.pt`):
`final_lsu_t2`, GRU, 700,695 parameters, trained with the full config on the `index.csv` that existed while the
LSU-DS conversion was still running (623 of the 716 T2 camera-0 sequences). Training signers 1 and 3-10 (549
sequences, after dropping signer 9's sign_12), validation signer 2 (69 sequences). Signer 10 had only 1 sequence
(sign_01 r1) in that index, so **signer 10's videos are almost unseen** by this model. Early stopping chose epoch 21 of
36; validation top-1 0.942, which is optimistic because it is the early-stopping signer (`logs/final_lsu_t2.log`,
16:30:42).

**Demo model on the complete data** (`<checkpoints_root>/final/final_lsu_t2/gru_seed0.pt`, retrained at 17:05 once
the conversion had written the full index): 716 sequences, training signers 1 and 3-10 (642 sequences), validation
signer 2 (69). Best epoch 27 of 42, validation top-1 0.957 (optimistic, as above; `logs/final_lsu_t2.log`, 17:05:26).

### Headless end-to-end test (`--video ... --headless`, default settings, whole file = one capture)

Quick model (signer 10 almost unseen), runs 16:41-16:42 (background load period A in the speed table):

| video (LSU-DS T2, camera 0) | true sign | top-3 (probability) | right hand detected (training 96% +/- 7%) | landmarks: median ms (FPS) | inference ms (features + model) |
|---|---|---|---|---|---|
| S10 sign_06 rep2 | Perro (dog) | **Perro 0.68**, Club 0.05, Sucio 0.05 | 67%, flagged (z = -4.2) | 58.6 (17.1) | 15.7 (5.1 + 10.6) |
| S10 sign_13 rep1 | Playa (beach) | **Playa 0.49**, Sucio 0.15, Campamento 0.06 | 64%, flagged (z = -4.7) | 59.2 (16.9) | 17.4 (5.4 + 12.0) |
| S10 sign_20 rep3 | Mecánico (mechanic) | **Mecánico 0.86**, Estudiar 0.02, Rio 0.01 | 63%, flagged (z = -4.8) | 61.0 (16.4) | 26.2 (6.5 + 19.7) |

These are 3 videos of a smoke test, not an evaluation. The domain check flags the right-hand detection rate in all
three, which matches the Tasks-vs-provided gap measured in `docs/lsu_tasks_vs_provided.md`. In these runs the loop FPS
(including decoding the 1280x1024 video in the same thread) was 12.8-13.5.

The full-data model, a functional check only (signer 10 is now in its training set), at 17:06 gave Perro 0.83,
Playa 0.92 and Mecánico 0.94 (all top-1 correct), with the same right-hand flags. Inference took 13.6-14.5 ms.

Other runs with the quick model (same log):
- `--realtime` (sign_06): only 45 of 118 frames were processed (73 skipped, as a live camera would). Landmarks took
  89.0 ms median (frame skipping breaks VIDEO-mode tracking, so the detectors run more often). Prediction: still Perro 0.57.
- `--fixed-window 2.0` (sign_13, a 4 s clip): two 2 s windows, both wrong (Sucio 0.31, Sucio 0.69), both flagged
  "duration" (2 s vs training clips of about 5 s). `--fixed-window auto` (5.24 s, the median training clip) gives Playa 0.49.

### Landmark speed vs. settings

Every non-realtime replay of the three S10 videos in `logs/demo_webcam.log` is listed below: the median landmark ms
per frame of each run (FPS = 1000 / ms), at width 640 unless noted. The model does not affect landmark time. The runs
are grouped by background-load period:
- **A** (16:32-16:45): `scripts/convert_lsu.py` with 3 worker processes plus `scripts/extract_lsa64.py`
  (3 workers at Idle priority).
- **B** (16:50-16:51): as A, plus four more Python processes that started at 16:49.
- **C** (17:05-17:10): the LSU-DS conversion had finished, and only the idle-priority LSA64 extraction and
  intermittent jobs from other sessions were running.

| settings | A: ms per run | B | C | landmark FPS (all runs) |
|---|---|---|---|---|
| sequential, MediaPipe default threads (`--threads 0 --no-parallel`) | - | 145.4 | - | 6.9 |
| sequential, 2 threads (`--no-parallel`) | 75.0, 69.3, 77.3, 83.4 | 141.7 | 78.0, 73.7 | 7.1-14.4 |
| sequential, 2 threads, width 480 | 83.2 | - | - | 12.0 |
| **parallel, 2 threads (default)** | 69.9, 52.8, 61.1, 53.2, 58.6, 59.2, 61.0, 67.5, 67.1, 73.2 | 102.6 | 56.8, 31.4, 31.5, 58.8, 45.2 | 9.7-31.8 |
| parallel, 2 threads, width 480 | 55.4 | - | 39.1, 118.5 | 8.4-25.6 |
| parallel, 4 threads | 47.4, 49.3, 56.5, 48.8 | - | 38.7, 53.4 | 17.7-25.8 |
| parallel, 4 threads, width 480 | 71.8, 58.6, 65.4 | - | - | 13.9-17.1 |

What this supports:
- Running the pose and hand models in parallel is the main gain. None of the 7 sequential runs reached 15 FPS
  (69.3-83.4 ms in A and C).
- The defaults reached >= 15 landmark FPS in 7 of 10 runs in A, 0 of 1 in B and 5 of 5 in C (17.0-31.8 FPS). All 6
  runs with `--threads 4` reached it. In three interleaved pairs on the same video in A, `--threads 4` was 3.5-4.6 ms
  faster than 2 threads.
- A smaller input (width 480) did not help consistently: MediaPipe resizes to its own model input, so most of the
  cost is the models, not the image.

The defaults stay at 2 threads per model: the windowed demo also needs CPU for the webcam thread and for drawing,
which these headless replays do not measure. **Re-measure on an idle laptop with the webcam.** The overlay shows
the landmark FPS live, and quitting prints the run summary. If it is below 15, try `--threads 4`, close other
programs, or as a last resort `--pose-variant lite`, which changes the landmarks slightly (a small extra domain
shift).

## Record the GIF (checklist for you; the agent cannot record you)

1. **Model.** `C:/data/checkpoints/final/final_lsu_t2/gru_seed0.pt` is the demo model on the complete LSU-DS data.
   Retrain it (`uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml`) if the data changes or E1
   picks the Transformer. Check it with a headless replay of one LSU-DS video (never record that replay). For a
   shareable demo, use `final_lsa64` once LSA64 is extracted.
2. **Setting.** Plain background, light from the front, camera at chest height about 1.5-2 m away. Upper body and both
   hands in the frame, nobody else in view, nothing personal on screen (close notifications, hide the taskbar or
   crop it out).
3. **Practise** 4-6 signs from the dataset videos (watch them locally only; no LSU-DS frame may appear in the GIF or
   anywhere public). Start and end each sign with the hands at rest, like the training clips.
4. **Dry run** without recording: check that the badge says `domain OK` or only `hands` (move closer or add light if
   hands drop out), and that landmarks stay above 15 FPS.
5. **Record** one take of 20-30 s, keeping the raw MP4 outside the repo:
   `uv run python scripts/demo_webcam.py --checkpoint C:/data/checkpoints/final/final_lsu_t2/gru_seed0.pt --record C:/data/demo/take1.mp4`
   For each sign: Space, sign, Space, then wait for the 3 s prediction. Keep the take as it is, including mistakes,
   and note how many takes you recorded (the GIF is illustrative, not an evaluation).
6. **Convert** (ffmpeg palette method, 10 fps, 640 px):
   `uv run python scripts/make_gif.py C:/data/demo/take1.mp4 docs/figures/demo.gif --start 1 --duration 25`
   If it is above ~8 MB, try `--fps 8 --width 480 --colors 96`.
7. **Review** the GIF frame by frame: only you, no dataset frames, no face mesh (the demo never draws one), no
   personal information. Your own face is visible unless you crop the clip, which is your choice.
8. **README:** add the GIF, the note below, the LSU-DS citation and the **license link** (cl. 9). A GIF of you using
   the local LSU-DS model is a research communication; publishing LSU-DS-trained weights is not covered
   (`docs/lsu_license_notes.md`).

## README note (paste as is)

> The demo is performed by me, a non-native signer who learned a few signs from the dataset videos; it is
> illustrative, not an evaluation.

Suggested context for the README demo section: the model was trained on the landmarks shipped with LSU-DS (an older
MediaPipe, Holistic), while the demo extracts landmarks live with the current MediaPipe Tasks models, so the demo
input differs from the training input. The demo's domain check flags this (mostly as fewer right-hand detections);
see [docs/lsu_tasks_vs_provided.md](lsu_tasks_vs_provided.md) for the measured difference. LSU-DS: Stassi et al.,
ICPRAM 2022, used under the
[LSU Dataset Restricted Use License](https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf).

## Troubleshooting

- *Black window or "cannot open webcam"*: try `--camera 1`, or `--backend dshow` (faster start on Windows).
- *MediaPipe prints many `INFO`/`WARNING` lines at start-up*: harmless C++ logging from the model loader.
- *Predictions jump between similar signs*: sign more slowly and fully inside the frame, start and end at rest,
  and check the badge. A `hands` flag means the hand model is missing your hands.
- *The badge always says `duration`*: your captures are much shorter or longer than the training clips; use
  `--fixed-window auto`, or press Space a little earlier and later.
