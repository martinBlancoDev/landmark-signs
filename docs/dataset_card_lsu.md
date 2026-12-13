# Dataset card: LSU-DS (Uruguayan Sign Language dataset), as used in this project

## Source and citation
- **LSU-DS**: A. E. Stassi, M. Tancredi, R. Aguirre, A. Gómez, B. Carballido, A. Méndez, S. Beheregaray, A. Fojo,
  V. Koleszar, G. Randall, "LSU-DS: An Uruguayan Sign Language Public Dataset for Automatic Recognition", ICPRAM
  2022, pp. 697-705, DOI 10.5220/0010894200003122 (https://www.scitepress.org/Papers/2022/108942/108942.pdf); bib key
  `stassi2022lsuds` in `paper/references.bib` (verified, see `docs/citations_verification.md`).
  Website: https://iie.fing.edu.uy/proyectos/lsu-ds/
- Universidad de la República (UdelaR), Uruguay. Recorded in Montevideo, Nov-Dec 2019.
- **License: "The LSU Dataset Restricted Use License, Version 1.0"**,
  https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf. Restricted use,
  research only. Every publication or communication must cite LSU-DS **and link the license** (clause 9). Our reading
  of what is allowed (results: yes; data or derived landmarks: never shared; trained weights and public demo:
  unclear, kept private) is in **`docs/lsu_license_notes.md`**.

## Content
| | |
|---|---|
| Signers | 10 (S01-S10), 5 female / 5 male, 7 born deaf, 9 right-dominant (paper); identities not given and must not be inferred |
| Cameras | 3 synchronized FLIR cameras, 1280 x 1024, 25 fps, H.264 mp4: cam0 front/centre, cam1 signer's left, cam2 signer's right (side verified from the calibration extrinsics and the landmarks, `docs/lsu_layout.md`) |
| T1 alphabet | 28 symbols (A-Z, LL, Ñ), 2 repetitions per signer (S05: 4); 616 sequences per camera, 61-142 frames |
| T2 isolated signs | 23 signs (`sign_01`..`sign_23`, glosses from the paper's Table 1 in `configs/labels_T2.yaml`), 3 repetitions per signer (S10: 4) with exceptions; 716 sequences per camera, 82-192 frames |
| T3 sentences | 7 sentences; **not downloaded / not used** |
| Landmarks provided | legacy **MediaPipe Holistic** per frame (`.txt`): 33 pose (x, y, z, visibility) + 468 face + 21 right-hand + 21 left-hand (x, y, z), normalized image coordinates; OpenPose BODY_25 + face + hands `.json` (2D pixels + triangulated 3D, metres) |
| Other files | videos (3 per sequence), camera calibration (intrinsics + extrinsics; only two distinct calibrations: S01 and S02-S10) |
| Not in our archive | per-recording metadata files (`Ti_Sxx_rN_metadata.txt` in the paper), OpenPose `.json` except one sample sequence per task, T3 |

Raw file counts (from `scripts/convert_lsu.py --inventory`): T1 164,871 MediaPipe `.txt` and 1,848 videos, T2 277,158
`.txt` and 2,148 videos, equal to the paper's Table 4. Formats and examples: `docs/lsu_layout.md`.

## How we process it
1. `scripts/convert_lsu.py` (parser in `src/lsu_loader.py`) turns the provided MediaPipe `.txt` files of cameras 0/1/2
   of T1 and T2 into one contract `.npz` per (task, signer, label, repetition, camera) in `C:\data\lsu_npz`
   (`docs/data_contract.md`): `pose [T,33,4]`, `left/right [T,21,3]` (signer's anatomical hands; the provided blocks
   are already anatomical, no swap), `face [T,468,3]`, boolean masks, `meta` JSON (`source = "lsu-provided-mediapipe"`,
   fps 25, `image_wh` from the video) and `index.csv`. Missing parts are zeros with mask False; no NaN.
   Full run 2026-12-13: **3,996 `.npz`** (T2: 716 per camera, T1: 616 per camera) from 442,029 frame files in
   1 h 24 min with 3 worker processes (the laptop was shared with another extraction job); the 20 empty S09 folders
   are skipped. A second run skips every existing file and only rebuilds the index (`logs/convert_lsu.log`).
2. Validation (`convert_lsu.py --validate 80 --all-frames --seed 1`): 80 random sequences, **8,990 frames**
   re-parsed with an independent regex parser: 0 mismatching frames, max |difference| = 0 (exact float32 equality),
   0 length mismatches (`.npz` T = number of `.txt` files = video frame count). The video frame count equals the
   `.txt` count for all 3,996 sequences.
3. Sanity checks against the paper: `docs/lsu_sanity_checks.md`. Detection rates: `docs/lsu_detection_report.md`
   (`results/lsu_detection_report.csv`). Comparison with MediaPipe Tasks (the demo's detector):
   `docs/lsu_tasks_vs_provided.md` (`results/lsu_tasks_vs_provided.csv`).
4. Labels: `label_idx` follows `configs/labels_T1.yaml` / `configs/labels_T2.yaml` (token `NY` for Ñ in file names).

## Known issues (details in the linked docs)
- **T2 repetitions differ from the paper's design** for some signers (T1 matches exactly): S01 has only 2
  repetitions of 7 signs; S10 lacks sign_21 r4; S05 (5), S08 (1), S09 (2) and S10 (3) have extra repetitions, up to
  r6. 8 missing and 11 extra in total, so 716 instead of 713 sequences per camera; the total equals the paper's video
  count. T2 S09 has 20 empty repetition folders. Exact lists: `docs/lsu_sanity_checks.md`.
- **Hands are almost always "detected"** in the provided data (two hands in 82% of T2 and 89% of T1 frames, none in
  under 1%), but 7-12% of frames carry a hand flagged as implausible (`docs/lsu_detection_report.md`). Some signers
  often have only one hand (S06 and S10 on camera 0).
- **sign_12 label noise:** the paper says signer 9 performed *olor* (smell) instead of *sucio* (dirty) for sign_12, and
  the website lists *Olor* as the gloss. The metadata files that mark it are not in our archive, so we cannot tell
  which S09 repetitions are affected (S09 has 5 repetitions of sign_12).
- **Signer 3 switches the dominant hand** between repetitions (paper). Our pose-wrist activity check finds 13
  left-hand-dominant one-handed T2 sequences of S03, all in repetitions 2-3 (`docs/lsu_sanity_checks.md`). Relevant
  because we do not mirror by default.
- **Degenerate hands in the provided landmarks:** Holistic often outputs a hand during rest phases even when MediaPipe
  Tasks finds none (tiny palm, wrist far from the pose wrist, frame-to-frame jumps). Provided detection rates therefore
  overstate how often a usable hand is present, and differ from what the webcam demo will see
  (`docs/lsu_tasks_vs_provided.md`).
- Signer 5 used a different resting position in T1 (paper).
- The provided landmarks come from an unnamed MediaPipe version (Holistic, 2021); the face mesh has 468 points
  (no irises).

## What is NOT in this repository
No videos, no `.txt`/`.json` landmark files, no calibration files, no converted `.npz`, no features, no per-sequence
predictions, no LSU-DS-trained weights, no images of signers. The repository holds code, configs, documentation and
aggregate numbers only (`results/*.csv`). Anyone reproducing the work must request LSU-DS access themselves
(license clause 3) and run `uv run python scripts/convert_lsu.py`.
