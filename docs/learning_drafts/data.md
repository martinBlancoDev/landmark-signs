# Data: from LSU-DS text files to landmark arrays (beginner-friendly notes)

This draft explains the ideas behind `src/lsu_loader.py`, `scripts/convert_lsu.py`, `scripts/lsu_detection_report.py`
and `scripts/compare_tasks_vs_provided.py`. Numbers come from `docs/lsu_*.md`, which cite the CSV files and logs the
code produced.

---

## 1. What are landmarks?
A **landmark** (or keypoint) is a named point on the body that a model finds in an image: "nose", "left wrist", "tip
of the right index finger". A frame of video then becomes a short list of numbers, e.g. 33 body points + 21 points
per hand, each with (x, y, z). For sign language this keeps what matters most (where the hands are, what shape they
make, how they move relative to the body) and drops what does not (clothes, background, lighting). It also makes the
models small and the data less identifying than video, although landmarks are still personal data: the face mesh in
particular describes a face, which is why we never plot it.

## 2. MediaPipe Holistic vs MediaPipe Tasks
Both are Google MediaPipe models, but from two generations:

- **Holistic** (legacy "Solutions" API, used by the LSU-DS authors in 2021): one pipeline that runs the pose model,
  then crops each hand and the face **around the pose** (e.g. the left-hand crop is centred on pose landmark 15, the
  left wrist) and runs hand and face-mesh models inside the crops. Output: 33 pose + 468 face + 21 + 21 hand points
  = 543 per frame. Because the hand crop comes from the pose, Holistic knows which hand is which, and it tends to
  output a hand whenever the wrist is visible, even if the hand itself is unclear.
- **Tasks** (current API, also in the browser through `@mediapipe/tasks-vision`): separate PoseLandmarker and
  HandLandmarker. The hand model first **detects palms** anywhere in the image and then predicts 21 points per palm,
  plus a "Left"/"Right" handedness guess. It reports no hand if no palm is found.

In LSU-DS this difference matters: on 5 test videos the provided Holistic data had the dominant (right) hand in 97%
of frames, Tasks in 58%; where both report a hand they agree to about 0.02 shoulder widths
(`docs/lsu_tasks_vs_provided.md`). Same family of models, different behaviour at the edges.

## 3. Normalized coordinates and the aspect ratio
MediaPipe gives x and y **normalized** by the image size: x = pixel_x / width, y = pixel_y / height, so (0, 0) is the
top-left corner and (1, 1) the bottom-right one, whatever the resolution. y grows downwards. z is a relative depth
with a different convention per model (pose: around the hips; hands: relative to the wrist).

The catch: LSU-DS frames are 1280 x 1024, not square. A step of 0.1 in x is 128 pixels, a step of 0.1 in y only
102.4 pixels. Distances and angles computed on raw normalized coordinates are therefore distorted. The fix is the
**aspect-ratio correction**: multiply y by height / width (1024 / 1280 = 0.8), so x and y are both in units of the
image width. Only then do we apply the body-based normalization (origin = shoulder midpoint, scale = shoulder width),
which makes the features independent of where the signer stands and how big they appear.

## 4. Detection masks
A model does not always find every part: a hand can be out of the image, hidden or blurred. In the LSU-DS text files
a missing part is written as the word `None`. We store missing parts as zeros **plus a boolean mask** (`left_mask[t]`
is True when the left hand was found in frame t). Two rules:
- never store NaN (one NaN poisons every sum and every gradient);
- never let the model mistake a zero for a real position: the mask is passed along (as a feature channel or for
  interpolation), so "missing" and "at the origin" stay different.
Masks are also what the detection report counts (% of frames with 0, 1 or 2 hands).

A mask says "the model returned something", not "the something is correct". In LSU-DS, Holistic sometimes returns a
degenerate hand (tiny palm, far from the wrist) during rest phases; `lsu_loader.implausible_hands` flags those with a
simple geometric rule, as a diagnostic.

## 5. Per-frame files vs per-sequence arrays
LSU-DS ships one text file per frame and camera: 442,029 files of ~49 KB (about 22 GB) for T1 and T2. That is
convenient for the authors' pipeline but slow to train from: the one-off conversion read about 87 files per second
with 3 worker processes, i.e. 1 h 24 min for all of them (`logs/convert_lsu.log`), and much of that is opening
small files rather than parsing numbers. So we convert once into **one `.npz` per sequence**
(per signer, sign, repetition and camera) with arrays shaped [T, 33, 4] (pose), [T, 21, 3] (each hand), [T, 468, 3]
(face) and [T] masks; 3,996 files instead of 442,029. The conversion is:
- **resumable**: an existing `.npz` is skipped, and each file is written to a temporary name and renamed at the end,
  so a crash never leaves a half-written file;
- **parallel** with 3 worker processes (the laptop has 4 cores; one stays free);
- **validated**: a second, independent parser re-reads random frames and must match the `.npz` bit for bit.

## 6. Signer, repetition and camera metadata
Each sequence keeps `meta` (JSON) with the signer (1-10), the label and its index, the repetition number, the camera
(0 = front, 1 = signer's left, 2 = signer's right), fps (25), the image size and the source. These are not
decoration:
- **signer** defines the evaluation: leave-one-signer-out (LOSO) trains on 9 signers and tests on the 10th, which
  measures generalization to *new people*, the realistic case for a sign recognizer;
- **repetition** lets us ask how many repetitions per signer are needed (learning curves);
- **camera** lets us test viewpoint robustness (train on camera 0, test on cameras 1 and 2) and avoids a subtle leak:
  the three cameras film the *same* performance, so they must always fall on the same side of a train/test split.

## 7. Why sanity checks against the paper matter
Before training anything we count what we have and compare it with what the paper says: 10 signers, 23 signs with 3
repetitions (signer 10: 4), 28 letters with 2 repetitions (signer 5: 4). The counts matched in total (716 T2 and 616
T1 sequences per camera, 442,029 frame files) but not per signer in T2: signer 1 has 7 signs with only 2
repetitions, signer 10 misses one repetition, signers 5, 8, 9 and 10 have a few extra repetitions, and there are 20
empty folders (`docs/lsu_sanity_checks.md`). Why bother?
- A mismatch can reveal a broken download or extraction (a missing signer would silently change every result).
- Class balance and per-signer sample counts affect the metrics (macro-F1, per-fold accuracy).
- The paper's own notes explain some oddities (signer 3 switches the dominant hand between repetitions; signer 9 did
  a different sign for sign_12). If we did not know, we would blame the model.
- Comparisons with the published baseline are only fair if we use the same data.

---

## Interview questions and answers

**Q1. Why convert 442,029 small text files into 3,996 `.npz` files instead of reading the text during training?**
Opening many small files is slow (file-system and antivirus overhead per file: reading all of them once took 1 h 24
min with 3 processes) and training reads every sequence many times (folds, seeds, epochs). Converting once gives arrays that load in milliseconds, with masks and
metadata in one place, in one format shared with the other datasets (`docs/data_contract.md`). We kept it resumable,
parallel and validated against an independent parser so the conversion itself cannot silently corrupt the data.

**Q2. The landmarks are normalized to [0, 1]. Why do we still need an aspect-ratio correction?**
Normalization divides x by the width and y by the height. With 1280 x 1024 frames, one unit of x is 1280 pixels and
one unit of y 1024 pixels, so a circle becomes an ellipse in normalized space. Angles, distances and rotations would
be wrong. Multiplying y by h / w puts both axes in units of the image width; then shoulder-based normalization gives
features that do not depend on the camera or the signer's position.

**Q3. How did you check that the "LEFT HAND" block really is the signer's left hand?**
With geometry instead of trust. The pose is anatomical: the left shoulder (pose 11) is on the image right in every
frame of camera 0, as expected for a signer facing a non-mirrored camera. Then I checked, for every frame, whether
the wrist of the LEFT HAND block is closer to the pose's left wrist (15) or right wrist (16), using only frames where
the two wrists are clearly apart. It is closer to the same side in 96.6-99.9% of frames (per task and camera), so
the blocks are anatomical and we must not swap them. The same check guards the webcam pipeline, where MediaPipe Tasks' handedness
labels follow a different convention.

**Q4. Your training landmarks come from MediaPipe Holistic (2021), your demo uses MediaPipe Tasks. Is that a
problem?**
It is a domain shift, so I measured it. On 5 videos the geometry agrees closely (about 0.02 shoulder widths median
where both detect, no left/right swaps), but the detection pattern differs: the dominant hand is present in ~97% of
training frames and ~58% of Tasks frames, partly because Holistic outputs degenerate hands at rest. The fix is in
training (hand dropout, mask channel, scale augmentation) or, better, re-extracting the training videos with Tasks
so training and deployment match; the final answer is a direct test: train on one source, test on the other.

**Q5. What would you do if the counts did not match the paper?**
First make sure it is not my error (wrong folder, failed extraction, a bug in the parser): compare with the archive
listing and the paper's file totals. Then list exactly what differs (signer, sign, repetition), check whether the
paper explains it ("with some exceptions"), and decide per case: keep extra repetitions (more data) but report them;
note missing ones (some classes get fewer samples for that signer); flag known label noise (signer 9's sign_12) and
test its effect. Everything goes into the dataset card, so the paper's numbers can be reproduced and judged.
