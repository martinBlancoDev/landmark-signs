# LSU-DS sanity checks against the paper

Generated from `C:\data\lsu_npz\index.csv` (3,996 sequences, after the full conversion of 2026-12-13) by
`scripts/lsu_detection_report.py`, which writes `logs/lsu_sanity_report.md`; the tables below are copied from that
report. Paper facts: `docs/lsu_paper_facts.md` (Stassi et al., ICPRAM 2022). Raw file counts: `logs/lsu_inventory.json`.

## Summary

| item | paper | observed | status |
|---|---|---|---|
| signers | 10 | 10 (S01-S10) in both tasks | match |
| T1 symbols | 28 (A-Z, LL, Ñ) | 28 | match |
| T1 repetitions | 2; signer 5: 4 | 2 for S01-S04, S06-S10; 4 for S05; every letter of every signer | match |
| T1 sequences per camera | 1,848 videos / 3 = 616 | 616 (= 9 x 28 x 2 + 28 x 4) | match |
| T2 signs | 23 | 23 (`sign_01`..`sign_23`) | match |
| T2 repetitions | 3; signer 10: 4; "with some exceptions"; signer 1 did not complete 3 | see per-signer table: 8 missing, 11 extra | **mismatches, explained below** |
| T2 sequences per camera | 2,148 videos / 3 = 716 | 716 (design without exceptions: 9 x 23 x 3 + 23 x 4 = 713) | total matches the paper's file count |
| cameras | 3 | 3; the same (signer, label, repetition) set in all 3 cameras | match |
| MediaPipe `.txt` files | T1 164,871, T2 277,158 (Table 4) | 164,871 and 277,158; all converted | match |
| videos | T1 1,848, T2 2,148 | 1,848 and 2,148; all 1280 x 1024, 25 fps | match |
| frames per sequence | not stated | T1 61-142 (median 89), T2 82-192 (median 130), camera 0 | - |
| frames vs video | one `.txt` per frame | `.txt` count = video frame count for 3,996/3,996 videos; same count in the 3 cameras for every sequence | consistent |
| per-recording metadata files (`Ti_Sxx_rN_metadata.txt`) | yes (Fig. 3) | **none in our archive** | missing (cannot check the paper's annotations) |
| empty folders | - | 20 in T2 S09 (rep4 and rep5 of sign_13 and sign_15-sign_23, all cameras) | not data; skipped |

The "observed" T2 counts per signer also equal the ones the orchestrator listed from the archives (S01 62; S02-S04,
S06, S07 69; S05 74; S08 70; S09 71; S10 94), so nothing was lost in extraction or conversion.

## T2 (isolated signs): repetitions per signer (camera 0; cameras 1 and 2 are identical)

| signer | sequences | expected | repetitions per sign (number of signs) | missing | extra |
|---|---|---|---|---|---|
| S01 | 62 | 69 | 2 reps: 7, 3 reps: 16 | 7 | 0 |
| S02 | 69 | 69 | 3 reps: 23 | 0 | 0 |
| S03 | 69 | 69 | 3 reps: 23 | 0 | 0 |
| S04 | 69 | 69 | 3 reps: 23 | 0 | 0 |
| S05 | 74 | 69 | 3 reps: 19, 4 reps: 3, 5 reps: 1 | 0 | 5 |
| S06 | 69 | 69 | 3 reps: 23 | 0 | 0 |
| S07 | 69 | 69 | 3 reps: 23 | 0 | 0 |
| S08 | 70 | 69 | 3 reps: 22, 4 reps: 1 | 0 | 1 |
| S09 | 71 | 69 | 3 reps: 22, 5 reps: 1 | 0 | 2 |
| S10 | 94 | 92 | 3 reps: 1, 4 reps: 20, 5 reps: 1, 6 reps: 1 | 1 | 3 |
| total | 716 | 713 | | 8 | 11 |

"Expected" = 23 signs x 3 repetitions (S10: x 4), the paper's design. Exact lists (signer, sign, repetition):

- **Missing (8):** S01 sign_02 r3; S01 sign_03 r3; S01 sign_04 r3; S01 sign_08 r3; S01 sign_09 r3; S01 sign_12 r3;
  S01 sign_23 r3; S10 sign_21 r4.
- **Extra (11):** S05 sign_12 r4; S05 sign_12 r5; S05 sign_14 r4; S05 sign_16 r4; S05 sign_18 r4; S08 sign_13 r4;
  S09 sign_12 r4; S09 sign_12 r5; S10 sign_11 r5; S10 sign_11 r6; S10 sign_17 r5.
- Sequences per sign (camera 0): 30-34 (sign_12: 34, sign_11: 33; sign_02, 03, 04, 08, 09, 21, 23: 30).

Explanation: the paper says "with some exceptions, three repetitions of each of 23 isolated signs were recorded for
each signer, except for signer 10, who register four repetitions" and "all the subjects except the signer 1,
performed at least 3 times the complete task". S01's 7 missing third repetitions match the second statement; the
extras of S05, S08, S09 and S10 and the one missing S10 repetition are the unspecified "exceptions". The paper's
video total (2,148 = 716 x 3) matches ours, so these are properties of the dataset, not of our copy.
Consequences: per-signer test sets in LOSO differ in size (62-94 sequences) and classes are slightly unbalanced
(30-34 per sign); report macro-F1 next to accuracy. Repetition numbers go up to r6 (S10 sign_11), so code must not
assume r1-r3 or r1-r4.

## T1 (alphabet)

All 10 signers have every one of the 28 letters, 2 repetitions each, except S05 with 4 (as the paper says): 0 missing,
0 extra, 22 sequences per letter on each camera.

## sign_12 (Sucio / Olor) label noise

The paper says signer 9 performed *olor* (smell) instead of *sucio* (dirty) for sign_12 and that this "is signaled in
the metadata"; the website lists *Olor* as the gloss of that sign (`docs/lsu_paper_facts.md`). Our archive has **no
metadata files**, so we cannot tell which of S09's sign_12 recordings are *olor*. S09 has **5** repetitions of
sign_12 (r4 and r5 are extras), and S05 also has 5. A pose-only nearest-centroid check could not answer the question
(it did not even recognise sign_12 for the other signers), so it was dropped. Recommendation: treat S09 sign_12 (5
sequences per camera) as possibly mislabelled; check by watching the five S09 sign_12 camera-0 videos locally next to
another signer's sign_12, and run the main LOSO evaluation once with and once without them (an ablation, not a fix).

## Signer 3 switches the dominant hand

The paper: "Signer 3 performed LT 1 and 2 changing the dominant hand between repetitions." We flag the active hand of
each camera-0 sequence as the side whose pose wrist travels the longer path (shoulder-width units). T2 uses only the
one-handed signs (sign_01-sign_13, categories a-c); T1 uses all letters.

| task | signer | sequences | right-hand active | left-hand active |
|---|---|---|---|---|
| T2 | S03 | 39 | 26 | **13** |
| T2 | each of S01, S02, S04-S10 | 33-54 | all | 0 |
| T1 | S03 | 56 | 30 | **26** |
| T1 | each of S01, S02, S04-S10 | 56 (S05: 112) | all | 0 |

- **S03 T1:** repetition 1 is left-handed (26 of 28 letters; A and B came out right-active), repetition 2 is
  right-handed (28/28).
- **S03 T2:** repetition 1 right-handed (13/13), repetition 2 partly left (5 of 13 left-active: sign_05, 06, 08,
  11, 12), repetition 3 mostly left (8 of 13: sign_03, 04, 05, 06, 08, 11, 12, 13).
- No other signer has a left-active one-handed sequence, so the paper's "1 [signer] does not show preference for one
  particular hand" is presumably S03.

Implication: with no mirroring (our default), S03's left-handed sequences are hard test cases in the S03 fold and
unusual training samples in the other folds. Report S03's fold separately; mirroring S03's left-handed sequences
(or mirror augmentation) is an ablation. The full per-sequence list is in `logs/lsu_sanity_report.md`.

## Handedness and orientation of the provided landmarks

Pose orientation: in **100%** of the frames with a pose, in every task and camera (T1 54,956 + 54,957 + 54,957; T2
92,386 per camera), the left shoulder (pose 11) lies to the image right of the right shoulder (pose 12). The pose is
therefore anatomical for a signer facing the cameras in non-mirrored video, also in the lateral cameras.

Hand blocks: share of hand detections whose wrist is nearer to the same-side pose wrist (frames with a plausible
hand and pose wrists at least 0.3 shoulder widths apart):

| task | camera | LEFT HAND block nearer pose 15 | RIGHT HAND block nearer pose 16 |
|---|---|---|---|
| T1 | cam0 | 99.74% (47,299/47,424) | 99.37% (48,796/49,103) |
| T1 | cam1 | 99.92% (44,739/44,777) | 98.37% (45,504/46,259) |
| T1 | cam2 | 99.59% (44,412/44,597) | 99.75% (45,245/45,358) |
| T2 | cam0 | 99.56% (64,890/65,179) | 96.59% (70,047/72,523) |
| T2 | cam1 | 99.16% (55,380/55,849) | 96.65% (62,422/64,587) |
| T2 | cam2 | 97.97% (58,842/60,061) | 97.66% (62,522/64,018) |

So `LEFT HAND` = signer's left and `RIGHT HAND` = signer's right; the loader does not swap. The remaining 0.1-3.4% are
frames where a provided hand (or the pose wrist) is wrong for that frame, not a convention issue.

## Other checks

- **Missing pose:** 1 frame in 442,029 (T1_S02_V_r2_cam0). **Missing face:** 819 frames in 124 sequences (T1 cam2: 464,
  T2 cam2: 252, T2 cam1: 67, T2 cam0: 35, T1 cam0: 1).
- **Video properties:** all 3,996 videos are 1280 x 1024 at 25 fps (`meta.image_wh` taken from each video).
- **Conversion validation:** see `docs/dataset_card_lsu.md` (independent re-parse of random sequences).

## What we could not check

- Glosses vs. sign IDs (`sign_NN` = paper's "sign NN"): needs watching a few videos (`docs/lsu_paper_facts.md`).
- Which S09 sign_12 recordings are *olor* (no metadata files).
- Whether the left/right camera naming matches the paper's wording: our calibration and landmark checks say cam1 =
  signer's left, cam2 = signer's right (`docs/lsu_layout.md`); the paper does not say whose left.
