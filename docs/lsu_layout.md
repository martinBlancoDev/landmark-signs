# LSU-DS: folder layout and file formats (as extracted locally)

Explored 2026-12-13 on the local copy at `C:\data\LSU-DS` (`get_path("lsu_ds_root")`). Only tasks T1 (alphabet) and T2
(isolated signs) were extracted; T3 (sentences) is not on disk. No data is in this repository. Counts below come from
`scripts/convert_lsu.py --inventory` (`logs/lsu_inventory.json`), the conversion log (`logs/convert_lsu.log`) and
`logs/lsu_sanity_report.md`; excerpts were printed by a read-only script with numbers cut to 3 decimals.

## Folder tree (first levels)

```
C:\data\LSU-DS\
  LSU-DS_T1\                                 alphabet: 28 symbols
    S01\ ... S10\                            signer
      T1_S01_calibration_matrices.txt        calibration (one per task and signer, inside the signer folder)
      letter_A\ ... letter_Z\, letter_LL\, letter_Ñ\      (Ñ is UTF-8 on disk and in file names)
        rep1\ rep2\ (S05: rep1..rep4)
          mp4\   T1_S01_A_r1_cam0.mp4  T1_S01_A_r1_cam1.mp4  T1_S01_A_r1_cam2.mp4
          txt\   cam0\ cam1\ cam2\       T1_S01_A_r1_cam0_fr000.txt ... (one MediaPipe file per frame)
          json\  cam0\ cam1\ cam2\       only in S01\letter_A\rep1 (OpenPose sample, see below)
  LSU-DS_T2\                                 isolated signs: 23 signs
    S01\ ... S10\
      T2_S01_calibration_matrices.txt
      sign_01\ ... sign_23\
        rep1\ ... (up to rep6)
          mp4\ txt\cam{0,1,2}\ [json\cam{0,1,2}\ only in S01\sign_01\rep1]
```

Naming scheme: `{task}_S{signer:02d}_{token}_r{rep}_cam{camera}[_fr{frame:03d}].{mp4|txt|json}`, where `token` is
`sign01`..`sign23` for T2 and the letter for T1 (`A`, `LL`, `Ñ`, ...). The folder names are `sign_NN` / `letter_X`.
Frame numbers start at 000 and are contiguous in every converted sequence (no gaps found). Signers are numbered
S01-S10 (identities are not given and must not be inferred; license clause 1).

### File inventory

| item | T1 | T2 |
|---|---|---|
| per-frame MediaPipe `.txt` | 164,871 | 277,158 |
| videos `.mp4` (3 per sequence) | 1,848 | 2,148 |
| sequences (videos / 3) | 616 | 716 |
| OpenPose `.json` (sample sequence only, 3 cameras) | 309 (103 frames x 3) | 375 (125 frames x 3) |
| calibration files | 10 | 10 |
| anything else | none | none |

The txt totals equal the paper's Table 4 (164,871 and 277,158) and the video totals equal its 1,848 and 2,148.
**No per-recording metadata files** (`Ti_S01_r1_metadata.txt` in the paper's Fig. 3) are in the archive: the
inventory found 0 files outside the patterns above. So the sign_12 / signer 9 "olor" annotation and the T3 gloss
files the paper mentions cannot be checked from our copy. **20 empty repetition folders** exist in T2 S09
(`sign_13`, `sign_15` ... `sign_23`, each `rep4` and `rep5`): they contain the `mp4\` and `txt\cam*\` folders but
no files. The converter skips them (logged as "empty folder").

## MediaPipe per-frame `.txt` (the landmarks we use)

Each file is the protobuf text dump of one legacy **MediaPipe Holistic** result: four blocks, always in this order,
each starting with a header line. Every landmark is a `landmark { ... }` record with one value per line.

| block | landmarks | fields | notes |
|---|---|---|---|
| `BODY POSE landmarks` | 33 | x, y, z, visibility | BlazePose topology (0 nose, 11/12 left/right shoulder, 15/16 left/right wrist, ...) |
| `FACE landmarks` | 468 | x, y, z | face mesh without iris refinement (478 would include the irises) |
| `RIGHT HAND landmarks` | 21 | x, y, z | MediaPipe hand topology (0 wrist, 9 middle-finger MCP, 4/8/12/16/20 fingertips) |
| `LEFT HAND landmarks` | 21 | x, y, z | |

33 + 468 + 21 + 21 = 543 keypoints, the number the paper gives for MediaPipe. A complete file has 2,752 lines
(~49 KB). Excerpt of `T2_S01_sign01_r1_cam0_fr000.txt` (first landmark of each block; numbers cut to 3 decimals):

```
BODY POSE landmarks            <- line 1
landmark {
  x: 0.487
  y: 0.410
  z: -0.472
  visibility: 0.999
}
... (33 records)
FACE landmarks                 <- line 200
landmark {
  x: 0.486
  y: 0.431
  z: -0.009
}
... (468 records)
RIGHT HAND landmarks           <- line 2541
landmark {
  x: 0.463
  y: 0.807
  z: -1.374e-05
}
... (21 records)
LEFT HAND landmarks            <- line 2647
landmark {
  x: 0.489
  y: 0.779
  z: -1.776e-05
}
... (21 records; 2,752 lines in total)
```

**Missing detections** are the literal text `None` written **without a newline**, so the next header continues on
the same line. `T1_S05_A_r1_cam0_fr000.txt` (no hand detected; 2,543 lines):

```
... (pose and face blocks as above)
RIGHT HAND landmarks           <- line 2541
NoneLEFT HAND landmarks
None
```

A missing right hand alone gives `RIGHT HAND landmarks` / `NoneLEFT HAND landmarks` / 21 left-hand records; a missing
left hand gives `LEFT HAND landmarks` / `None` at the end of the file. The same encoding is used for the pose and face
blocks, which are almost always present: of the 442,029 frames, the pose is missing in 1 (T1_S02_V_r2_cam0) and the
face in 819 (`docs/lsu_sanity_checks.md`). The parser accepts `None` for every block and rejects any other deviation
(wrong landmark count, missing field, blocks out of order, non-numeric or non-finite values); none occurred.

**Coordinates.** x and y are normalized by the image width and height (MediaPipe convention: [0, 1] inside the
image; values slightly outside occur for off-screen points, e.g. pose hips/legs with y > 1). They are not pixels. z is
MediaPipe's relative depth: for the pose, roughly in the scale of x with the origin at the hip centre; for the hands,
relative to the wrist (the wrist z is ~0, e.g. -1.374e-05 above). Pose `visibility` is the model's in-image
visibility score in [0, 1]. Face and hand records have no visibility. Values are float32 printed with full precision,
so storing float32 is lossless (validated, see below). Since the frames are 1280 x 1024 (not square), x and y units
differ: a step of 0.1 in y is 0.8 times a step of 0.1 in x in pixels; `features.py` corrects this with
`meta.image_wh` (y *= h / w).

**Handedness.** The block names are the **signer's anatomical hands**: `LEFT HAND` = signer's left, `RIGHT HAND` =
signer's right, with no swap needed. Evidence (from the converted data, `logs/lsu_sanity_report.md`):
- the pose is anatomical: pose 11 (left shoulder) lies to the image right of pose 12 in 100% of the frames with a
  pose, in both tasks and all three cameras (the signer faces the cameras, the video is not mirrored);
- the wrist of the `LEFT HAND` block is nearer to pose 15 (left wrist) than to pose 16 in 97.97-99.92% of the frames
  (per task and camera), and the `RIGHT HAND` wrist nearer to pose 16 in 96.59-99.75% (frames with a plausible hand
  and the two pose wrists at least 0.3 shoulder widths apart; table in `docs/lsu_sanity_checks.md`);
- this matches how legacy Holistic works: each hand is cropped around the pose wrist of that side.
The provided data contain no handedness labels or scores. The webcam demo's MediaPipe Tasks HandLandmarker assigns
hands differently (pose-wrist rule in `src/mp_extract.py`); the comparison is in `docs/lsu_tasks_vs_provided.md`.

## OpenPose per-frame `.json` (documentation sample only)

Not used by this project and **not extracted**, except `LSU-DS_T2\S01\sign_01\rep1\json\cam{0,1,2}` (125 frames) and
`LSU-DS_T1\S01\letter_A\rep1\json\cam{0,1,2}` (103 frames). Standard OpenPose output, version 1.3, one person:

```
{"version":1.3,"people":[{"person_id":[-1],
  "pose_keypoints_2d":     [626.085, 416.645, 0.848, 614.971, 545.001, 0.875, ...]   75 = 25 x (x, y, c)
  "face_keypoints_2d":     [575.537, 402.935, 0.798, ...]                            210 = 70 x (x, y, c)
  "hand_left_keypoints_2d": [631.473, 802.705, 0.567, ...]                           63 = 21 x (x, y, c)
  "hand_right_keypoints_2d":[614.347, 809.472, 0.080, ...]                           63
  "pose_keypoints_3d":     [-0.090, -0.173, 2.236, 1, ...]                           100 = 25 x (X, Y, Z, c)
  "face_keypoints_3d":     [-0.172, -0.205, 2.310, 1, ...]                           280 = 70 x 4
  "hand_left_keypoints_3d": [-0.076, 0.358, 2.136, 1, ...]                           84 = 21 x 4
  "hand_right_keypoints_3d":[0, 0, 0, 0, ...]                                         84
}]}
```

2D keypoints are in **pixels** with a confidence c; BODY_25 body model, 70-point face, 21-point hands (25 + 70 + 42 =
137 points per view). Missing keypoints are `0, 0, 0`. The 3D keypoints (metres, Z ~ 2.2 m from camera 0) are
identical in the cam0 and cam1 files of the same frame: they are the triangulated points in camera-0 coordinates,
repeated in each view's file.

## Calibration files

`S{ss}\T{task}_S{ss}_calibration_matrices.txt`, 77 lines of OpenCV output:

```
Intrinsic parameters 'cam_0':
Re-projection error - cv::calibrateCamera vs. calcReprojectionErrors:	0.151 vs. 0.151
Intrinsics_K:
[1586.166, 0, 689.975;
 0, 1584.030, 543.531;
 0, 0, 1]
Intrinsics_distCoeff:
[-0.425; -50.846; -0.006; -0.009; 142.845; -0.018; -51.360; 131.910; 0; 0; 0; 0; 0; 0]   (14 values, one per line)
... same for 'cam_1' and 'cam_2' ...
Extrinsic parameters 'cam_1' versus 'cam_0':
Final projection matrix w.r.t. global origin (meters):
[0.925, -0.026, 0.376, -0.888;
 0.009, 0.998, 0.046, 0.022;
 -0.377, -0.039, 0.925, -0.277]                     3 x 4 [R | t], metres
Extrinsic parameters 'cam_2' versus 'cam_0':
...
```

There are only two distinct files: T1 and T2 of S01 are byte-identical, and the 18 files of S02-S10 (both tasks) are
byte-identical to each other (md5). So the cameras were calibrated twice (once for S01, once for S02-S10), not per
task and signer. Reading `[R | t]` as the OpenCV map from camera-0 to camera-k coordinates, the camera centres
(`-R^T t`) are at x = +0.72 m (cam1) and x = -0.79 m (cam2) in camera-0 coordinates for S01 (+0.73 / -0.90 m for
S02-S10), each turned about 20 degrees towards the signer. Camera 0's +x is the image right, which is the signer's
left, so **cam1 films the signer's left side and cam2 the right side**, as the paper says. The landmarks agree: the
nose lies left of the shoulder midpoint in cam1 (-0.16 and -0.19 shoulder widths in two sampled sequences) and right
of it in cam2 (+0.18, +0.13), and about centred in cam0. We do not use the calibration.

## Videos

Included for T1 and T2: 3 per sequence (cam0 = centre/front, cam1 = signer's left, cam2 = signer's right). Every one
of the 3,996 videos opens with OpenCV 5.1 (FFMPEG backend, including the `Ñ` paths) and reports **1280 x 1024 at 25
fps**. The container frame count equals the number of `.txt` files of that sequence and camera for all 3,996 videos
(`video_n_frames` vs `n_frames` in `index.csv`), and for 24 randomly chosen videos we decoded every frame and got the
same count. So the per-frame MediaPipe files are aligned 1:1 with the video frames (frame `frNNN` = video frame NNN).
The three cameras of a sequence have the same number of frames (camera 0 triggers the others).

Frames per sequence (camera 0): T1 61-142 (median 89), T2 82-192 (median 130); see `docs/lsu_sanity_checks.md`.

## How we convert it

`src/lsu_loader.py` + `scripts/convert_lsu.py` write one contract `.npz` per (task, signer, label, repetition,
camera) to `C:\data\lsu_npz\{task}\cam{c}\` (docs/data_contract.md) and an `index.csv`. The parser reads bytes and
converts numbers only (nothing from the dataset is executed). Validation: `--validate` re-parsed every frame of
random sequences with an independent regex parser; the `.npz` arrays matched bit for bit (numbers in
`docs/dataset_card_lsu.md`).
