# MediaPipe Tasks vs. the landmarks shipped with LSU-DS

Question: does a model trained on the provided LSU-DS landmarks (legacy MediaPipe Holistic, `.txt` per frame) see
the same kind of input as the webcam/browser demo, which runs the current MediaPipe **Tasks** PoseLandmarker +
HandLandmarker (`src/mp_extract.py`)?

- Script: `scripts/compare_tasks_vs_provided.py` (run 2026-12-13, mediapipe 1.4.0, git `987eb3f`, pose model
  `pose_landmarker_full`, `hand_landmarker`, `extract_video(target_fps=25, max_width=960)`).
- Numbers: `results/lsu_tasks_vs_provided.csv` (long format; `tasks_source = mediapipe-tasks-1.4.0` is VIDEO mode,
  the demo's mode; `...[image]` is IMAGE mode, every frame independent). Log: `logs/compare_tasks_vs_provided.log`.
- Videos: T2, camera 0, repetition 1, five signers and five signs, one per sign category of the paper: S02 sign_02
  (Poco, a), S04 sign_06 (Perro, b), S06 sign_09 (Ambulancia, c), S08 sign_14 (Colores, d), S10 sign_19 (Enseñar,
  e). 660 frames in total. S01 (missing repetitions), S03 (switches hands) and S09 (sign_12 label noise) were avoided.
- Alignment: both sources have one entry per video frame (Tasks at 25 fps keeps every frame of the 25 fps video;
  the frame counts matched for all 5 videos), so frames are compared 1:1.
- Distances are 2D (x, y) after aspect-ratio correction, in **shoulder widths (SW)**. "Own normalization" = each
  source normalized with its own pose (origin = robust mean shoulder midpoint, scale = median shoulder width,
  `features.normalization_params`), which is what the model sees. "Common" = the same pixel distance divided by the
  provided shoulder width, which isolates the landmark disagreement. One SW is about 190-240 px here.
- Caveat: 5 videos of one camera are a small sample; the numbers show the size of the effects, not precise rates.

## Results (VIDEO mode, pooled over the 5 videos)

### Detection rates (% of frames)

| part | provided | Tasks | both | provided only | Tasks only |
|---|---|---|---|---|---|
| pose | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| left hand | 84.4 | 84.4 | 79.8 | 4.5 | 4.5 |
| right hand | 97.3 | 58.0 | 56.1 | **41.2** | 2.0 |

Per video, the right-hand (dominant hand for these signers) rate under Tasks was 50.6, 33.1, 91.7, 59.5 and 62.3%
(provided: 95.8-98.3%). The left hand matched closely in every video.

### Landmark distances on frames where both sources detect the part

| part | own normalization: mean / median (SW) | common: mean / median / p90 (SW) | hand shape (palm lengths): mean / median |
|---|---|---|---|
| pose (keypoints 0-16) | 0.033 / 0.031 | 0.022 / 0.020 / 0.036 | - |
| left hand | 0.071 / 0.062 | 0.027 / 0.013 / 0.061 | 0.180 / 0.076 |
| right hand | 0.078 / 0.057 | 0.053 / 0.022 / 0.166 | 0.430 / 0.122 |

Per pose keypoint (own normalization), the distance is smallest at the shoulders (0.016, 0.012; they define the
normalization) and largest at the wrists (0.056 left, 0.062 right). Per hand keypoint it is flat (left 0.062-0.078,
right 0.062-0.096 SW). Hand shape = wrist-centred hand scaled by its wrist-to-middle-MCP length, mean distance over
the 20 non-wrist points.

### Systematic offsets, handedness, depth

- **Shoulder width:** Tasks places the shoulders 2.3-5.4% farther apart than the provided Holistic pose
  (`shoulder_width_ratio_tasks_over_provided` = 1.031, 1.029, 1.054, 1.023, 1.025). After each source's own
  normalization this rescales every point by ~3% around the shoulder midpoint, so points far from the shoulders move
  the most: resting hands (about 1.5-2 SW below the shoulders) shift by 0.03-0.12 SW, mostly vertically (mean dy of
  the left hand -0.067, -0.056, -0.119, -0.032 and +0.013 SW per video). This is why the hand distances roughly
  double from "common" to "own normalization". It is a smooth scale difference, well inside a ±10% scale
  augmentation.
- **No handedness swap:** a Tasks hand whose wrist lies nearer to the provided *other* hand occurred in 0.98% of
  left-hand frames and 0% of right-hand frames. The Tasks handedness labels agreed with the pose-wrist assignment in
  98.9-100% of frames per video (`tasks_handedness_label_agreement`).
- **z:** pose z correlates well between the two models (Pearson r 0.93-0.97 per video), hand z only moderately
  (0.57-0.87). Prefer x, y for the hands.

### Why the dominant hand is "missing" under Tasks

Frame-by-frame inspection (numbers only, no images) of S04 sign_06 and S10 sign_19 shows two kinds of provided-only
frames:

1. **Degenerate provided hands.** During the resting phases before and after the sign, the provided hand has a tiny
   palm (S04 right hand 10-32 px against 50-68 px while signing; S10 left hand 2-10 px) and its wrist jumps
   30-95 px away from the pose wrist from frame to frame, while the pose wrist itself is inside the image and visible (visibility >= 0.96). Holistic crops
   each hand around the pose wrist and always outputs a hand there, even when there is no clear hand. The provided
   hand-shape jitter shows it: median frame-to-frame change of the right-hand shape 0.49 and 1.50 palm lengths in S02
   and S04 (Tasks: 0.03 and 0.07). A simple plausibility rule (`lsu_loader.implausible_hands`: palm < 0.10 SW or
   wrist > 0.25 SW from the pose wrist) flags 26.8% of the right-hand provided-only frames (67.7% in S04) but only
   4.6% of the frames where both detect.
2. **Plausible provided hands that Tasks does not report** (the other ~73%, e.g. S02 frames 0-63, where the
   provided right hand has a normal palm and stays near the pose wrist). We cannot tell from the numbers whether the
   hand is clearly visible there. It depends on the Tasks running mode: in IMAGE mode the right-hand rate rises to
   66.8% pooled (S04: 84.5% vs 33.1% in VIDEO mode) but falls for S02 (33.8% vs 50.6%), and the extra IMAGE-mode hands
   in S04 are themselves degenerate (hand-shape median distance 1.27 palm lengths). Lowering the detection,
   presence and tracking confidences to 0.3 did not raise the rate (S02 50.6%, S04 25.4%), nor did the heavy pose
   model (diagnostic run in the session scratchpad, not in the CSV).

So the two sources agree well **where both report a hand**, but they disagree on **when** a hand is reported: the
training data say "right hand present" in ~97% of frames, the demo will say so in roughly 60%.

## Verdict

**Transfer is plausible for the geometry, but not for the detection pattern, so the model must be trained for it.**

- Geometry: pose and hands agree to about 0.02 shoulder widths (median, common units; < 1 cm at a typical 40 cm
  shoulder width), hand shapes to about 0.1 palm lengths (median), with no handedness swaps. Under our own
  normalization a 2-5% shoulder-width difference between the pose models adds a smooth scale shift of up to ~0.1 SW
  for points far from the shoulders. These differences are comparable to or smaller than the jitter levels of E3
  (sigma 1-2% SW per coordinate) plus the ±10% scale augmentation.
- Detection: the dominant right hand was reported by Tasks in 58% of frames vs 97% in the provided data (41% of
  frames provided-only). A model that learned "the right hand is almost always present" will see many more missing
  hands in the demo. E3's planned hand dropout (10% and 30%) is below this gap.

Recommendations (for Sprint 2-4; none of them changes the converted files):
1. Train with **hand dropout up to ~40-50%** (whole runs of frames, not only single frames) and the mask channel, and
   scale augmentation ±10%; do not rely on hand z.
2. Consider masking implausible provided hands (`lsu_loader.implausible_hands`) as an ablation: it removes the most
   obviously degenerate Holistic hands and makes the training data look more like Tasks output.
3. Best for the demo model: **re-extract the training videos with MediaPipe Tasks** (`src/mp_extract.py`, VIDEO mode),
   so training and deployment use the same detector. Cost at the measured ~15 s per 100-160-frame video on this
   laptop: about 1 h for the 716 T2 camera-0 videos with 3 workers, about 6 h for all 3,996 videos. Keep the provided
   landmarks for the main LOSO results (closer to what the published baseline used).
4. Measure transfer directly: train on the provided landmarks, test on the Tasks re-extraction of the same held-out
   signer (and vice versa). This is the real answer; this report only predicts it.

Manual check suggested: watch T2_S02_sign02_r1_cam0 frames 0-63 and T2_S04_sign06_r1_cam0 frames 0-51 locally to see
whether the right hand is clearly visible while Tasks reports none (do not publish frames; license clause 2).
