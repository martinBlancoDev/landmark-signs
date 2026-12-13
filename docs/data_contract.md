# Data contract: per-sequence landmark files (`.npz`)

All loaders (LSU-DS provided MediaPipe, MediaPipe Tasks re-extraction, LSA64) write **the same format**, so
`features.py`, the models and the webcam demo never care where landmarks came from.

## Location and naming
- LSU-DS: `{lsu_npz_root}/{task}/cam{c}/{task}_S{ss}_{token}_r{rep}_cam{c}.npz`, e.g. `T2/cam0/T2_S01_sign01_r1_cam0.npz`.
  `token` is ASCII-safe (`sign01`, `A`, `LL`, `NY` for Ñ).
- LSA64: `{lsa64_npz_root}/LSA64_S{ss}_{label:03d}_r{rep}.npz`.
- One `index.csv` per root: `path` (relative), `dataset`, `task`, `signer`, `label`, `label_idx`, `repetition`,
  `camera`, `n_frames`, `pct_pose`, `pct_left`, `pct_right`, `pct_face`, `source`.

## Arrays (T = number of frames)
| key | dtype | shape | content |
|---|---|---|---|
| `pose` | float32 | [T, 33, 4] | x, y, z, visibility (visibility = 1 where detected if the source has none) |
| `left` | float32 | [T, 21, 3] | x, y, z of the **signer's anatomical left hand** |
| `right` | float32 | [T, 21, 3] | x, y, z of the **signer's anatomical right hand** |
| `face` | float32 | [T, F, 3] | face landmarks if the source has them (F = 468 or 478), else F = 0 |
| `pose_mask`, `left_mask`, `right_mask`, `face_mask` | bool | [T] | True where the part was detected |
| `meta` | 0-d str | () | JSON, see below |

- Coordinates: x, y **normalized by image width/height** (MediaPipe convention, [0, 1] inside the image); z as given
  by the source. If a source is in pixels, the loader divides by width/height. `features.py` corrects the aspect ratio
  with `meta.image_wh` before any geometric normalization.
- Missing detections: coordinates are 0 and the mask is False (never NaN in the files).
- Handedness: `left`/`right` are the signer's anatomical hands. The Tasks extractor (`src/mp_extract.py`) assigns
  detected hands to the pose wrists (pose 15 = left wrist, 16 = right wrist) by nearest distance; the HandLandmarker
  handedness label is only a fallback when no pose is found. Measured with mediapipe 1.4.0 on non-mirrored video, the
  label already names the signer's real side (it agrees with the wrist assignment for 99.5% of hand detections on
  LSU-DS cam0 and ~98% on an LSA64 sample), so the fallback convention defaults to `as_is`; every file records the
  agreement rate in `meta`. The LSU-DS loader documents how the provided files encode handedness.
- LSA64 is extracted from **grayscale** frames (the green glove defeats the hand model in colour: both-hand detection
  on two-handed signs 36.8% in colour vs 74.7% in grayscale on a 20-video sample); LSU-DS and the webcam use colour.

## `meta` JSON keys
`dataset` ("LSU-DS" | "LSA64"), `task` ("T1" alphabet | "T2" isolated signs | "LSA64"), `signer` (int, 1-based),
`label` (original name, e.g. "sign_01", "letter_Ñ", or the LSA64 gloss id), `label_idx` (0-based, order defined in
`configs/labels_<task>.yaml`), `repetition` (int, 1-based), `camera` (int), `fps` (float), `image_wh` ([w, h]),
`source` ("lsu-provided-mediapipe" | "mediapipe-tasks-<version>"), `n_frames` (int).
