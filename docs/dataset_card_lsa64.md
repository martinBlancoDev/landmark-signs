# Dataset card: LSA64 (Argentinian Sign Language, 64 signs)

Facts about the dataset come from the official pages and paper (see `docs/lsa64_notes.md`, research date 2026-12-13);
numbers about *our copy* come from `C:/data/LSA64/download_info.json`, `C:/data/LSA64/video_probe.csv` (written by
`scripts/download_lsa64.py --probe`) and `logs/extract_lsa64.log`. File layout details: `docs/lsa64_layout.md`.

## Source
- Official page: https://facundoq.github.io/datasets/lsa64/ (lab page: https://midusi.github.io/lsa64/).
- Authors: Franco Ronchetti, Facundo Quiroga, César Estrebou, Laura Lanzarini, Alejandro Rosete (III-LIDI, Universidad
  Nacional de La Plata, Argentina).
- Version used: **cut** (temporally segmented: idle frames at the start and end removed), `lsa64_cut.zip`,
  1,504,519,604 bytes, SHA256 `0bba209f3f32357233612a374d68da408c7a978e09584ddff834c0c3c96257e3`, downloaded
  2026-12-13 from the page's MEGA "Cut" link (MEGA's embedded MAC verified, every ZIP member's CRC32 verified). The
  Google Drive file `18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ` (labelled "Pre-processed / Mega" on the page) serves the same
  file: same name, same size, identical first KiB. The page's link labels are swapped; see `docs/lsa64_notes.md`.
- No checksum is published by the authors.

## License and citation
- The two official pages disagree: facundoq.github.io says **CC BY-NC-SA 4.0**, midusi.github.io says
  **CC BY-NC-ND 4.0**. We follow the stricter reading: non-commercial only, results with citation are fine, **derived
  landmarks are not redistributed** (they stay in `C:/data/lsa64_npz`, never in the repo), the question of publishing
  an LSA64-trained demo model is open (ask the authors). Details: `docs/lsa64_notes.md`.
- Cite: Ronchetti, F., Quiroga, F., Estrebou, C., Lanzarini, L., Rosete, A. "LSA64: An Argentinian Sign Language
  Dataset". XXII Congreso Argentino de Ciencias de la Computación (CACIC 2016), pp. 794-803. BibTeX key
  `ronchetti2016lsa64` in `paper/references.bib`. Also mention the website when sharing or mentioning the dataset.

## Content
| Item | Value |
|---|---|
| Videos | 3,200 = 64 signs x 10 subjects x 5 repetitions (complete grid in our copy) |
| Signs | 64 (42 one-handed "R", 22 two-handed "B", per the official table) |
| Subjects | 10, all non-signers and right-handed (official page) |
| Video | 1920x1080, 59.94 fps (2997/50), H.264 High, yuv420p, one camera (Sony HDR-CX240), frontal |
| Clip length (cut) | 14-201 source frames (0.23-3.35 s), mean 82.8 frames (1.38 s); about 35 frames at 25 fps |
| Background | white wall, black clothes; sessions outdoors (natural light) and indoors (artificial light) |
| Labels | `configs/labels_LSA64.yaml` (label "001".."064", label_idx = id - 1, English + Spanish glosses) |

The page says "60 frames per second"; the files are 59.94 fps (NTSC rate), as stored in the containers.

## Caveats (ecological validity)
- **Non-native signers.** The subjects were hearing non-signers taught each sign by watching a video of one of the
  authors, then practising a few times. This is imitation, not natural LSA, and says little about recognising native
  signers of LSA or LSU.
- **Gloves.** Subjects wore single-coloured fluorescent gloves, a different colour per hand (magenta on the right and
  green on the left hand in the clips we inspected). MediaPipe's hand model was trained on bare hands, so hand
  detection rates are lower than on bare-hand data and depend on the preprocessing (next section).
- **Subject 10 is two people.** The original subject 10 missed the second recording session and was replaced, so
  "S10" mixes two signers across disjoint sign subsets. A leave-one-signer-out fold on S10 is not a clean single-signer
  fold. Which sign ids belong to which session is not stated **[VERIFY]**.
- **Short clips.** 9 cut clips have fewer than 25 source frames, all of signs 014/015 by subjects 7 and 10 (shortest:
  `015_007_002.mp4`, 14 frames = 6 frames at 25 fps); probably fast signing, not checked visually. See
  `docs/lsa64_layout.md`.
- **Gloss ambiguity.** Signs 027/028 ("Last name" / "Where") are swapped between the official English list and the
  Spanish list used by OpenHands **[VERIFY]**; sign 008 was "Red" (duplicate of 002) on older pages, now "Pink".

## How we process it
- `scripts/download_lsa64.py`: resumable HTTP-Range download, MEGA decryption + MAC check, CRC32 check, zip-slip-safe
  extraction to `C:/data/LSA64/raw/all_cut/`.
- `scripts/extract_lsa64.py` with `src/mp_extract.py`: MediaPipe Tasks PoseLandmarker (full) + HandLandmarker,
  mediapipe 1.4.0, VIDEO mode, resampled to 25 fps by nearest-timestamp frame selection, resized to 960x540,
  **grayscale input**, 3 workers x 2 threads, resumable. Output: one `.npz` per video in the data-contract format
  (`C:/data/lsa64_npz/LSA64_S{ss}_{label:03d}_r{rep}.npz`, `index.csv`, `detection_summary.csv`,
  `extract_settings.json`). `meta.source = "mediapipe-tasks-1.4.0"`, `meta.extractor` records models, settings,
  source fps and the handedness-label agreement. No face landmarks (F = 0).
- Hands are assigned to the signer's anatomical left/right with the pose wrists (rule in `src/mp_extract.py`).
- No horizontal mirroring.

### Why grayscale: hand detection on a 20-video stratified sample
Sample: 2 videos per subject (one one-handed, one two-handed sign; `--sample-per-signer 2 --seed 0`), the same 20
videos in both runs, mean % of frames per video (`logs/extract_lsa64.log`, 2026-12-13 15:20 and 15:30).

| Input | pose | left | right | both | any hand | right, one-handed signs | both, two-handed signs | label agreement |
|---|---|---|---|---|---|---|---|---|
| colour (RGB) | 100.0 | 22.2 | 88.0 | 18.4 | 91.8 | 87.2 | 36.8 | 0.97 |
| grayscale | 100.0 | 45.7 | 90.0 | 37.5 | 98.2 | 96.7 | 74.7 | 0.98 |

"Left" is low partly by design: in one-handed signs the left hand rests at the bottom of the frame or outside it.
Rates vary a lot between videos (both-hand detection 15-100% across the 10 sampled two-handed videos with grayscale,
one per subject), so the full
run's `detection_summary.csv` should be checked before E7. The colour run's files are kept for comparison in
`C:/data/lsa64_npz_sample_rgb/`.

### Cost
20-video sample, 3 workers x 2 MediaPipe threads, while another heavy process shared the CPU: 1.64-2.44 s of wall time
per video (two runs), i.e. a projected **1.5-2.2 hours** for all 3,200 videos (`logs/extract_lsa64.log`).
