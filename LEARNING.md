# LEARNING.md

Beginner-friendly notes on every concept used in LandmarkSigns, with interview questions and answers. The one-page
cheat sheet comes first; the parts after it explain each concept from scratch, in the order the project uses them;
all interview Q&A are collected at the end. The sources are the sprint drafts in `docs/learning_drafts/` (kept as
they are). Measured numbers come from the docs that cite the CSV files and logs. Result numbers are filled in by
`scripts/build_readme.py` from `paper/generated/numbers.tex`, the same file the paper uses.

<!-- status -->**Numbers: preliminary** (generated 2026-12-13 18:14). Of 5 values, 0 are final, 3 come from experiments that are still running (*partial*) and 2 are *pending* (experiment not run yet). Rerun `scripts/make_report.py` and `scripts/build_readme.py` when the experiments finish.<!-- /status -->

## Interview cheat sheet (one page)

### 60-second pitch
Sign languages are full languages, and small ones have almost no data: Uruguayan Sign Language (LSU) has one public
recognition dataset, LSU-DS, with 10 signers and 23 isolated signs. Anyone collecting more data must decide **how many
signers to record**, and a useful recogniser should run on people's own devices without uploading their video. I built a
landmark-only pipeline: MediaPipe turns each frame into body and hand keypoints, and a small CNN+BiGRU or Transformer
(under 1M parameters) classifies the trajectories. It trains on a laptop CPU and runs in a browser. Evaluated
leave-one-signer-out, the best model (<!-- num:EoneBestModel -->GRU (partial)<!-- /num -->) reaches
<!-- num:EoneBestTopOne -->91.4 (partial)<!-- /num -->% top-1 on unseen signers, against 93.43% for the published, much larger video
model. The core result is a learning curve over 1 to 9 training signers that turns "how many signers?" into a number
(90% needs <!-- num:EtwoKatNinety -->pending<!-- /num --> signers). I also measured what breaks in deployment: webcam-like
noise, camera angle and, above all, the switch from the dataset's landmark extractor to the browser's. Every number is
generated from the result files, and I followed the dataset license: code and aggregate results are public, data and
LSU-DS-trained weights are not.

### The 15 most likely questions
1. **Why landmarks instead of raw video?** Small models (under 1M parameters) that train on a CPU and run in a browser,
   robustness to background and clothes, and privacy (no video leaves the device). The price: landmark errors cannot be
   undone and face/mouth cues are only partly captured, so I measure detection rates.
2. **Why leave-one-signer-out instead of a random split?** A random split puts the same person in training and test, so
   the model can learn personal style and overestimates accuracy for new users. LOSO tests on an unseen person in every
   fold and matches the published LSU-DS protocol (1 test, 1 validation, 8 training signers).
3. **How do you compare with the published 93.43%?** Same task, camera and signer-independent 10-fold protocol, but they
   use RGB video + OpenPose with a pretrained video transformer and report one number without variance. Mine: landmarks
   only, mean ± std over folds and 3 seeds. So the comparison is indicative, not controlled.
4. **How many signers should a community record?** Read it off the learning curve: the smallest k reaching the target
   (90%: <!-- num:EtwoKatNinety -->pending<!-- /num --> signers), whether the curve still rises at k = 9, and signers vs.
   repetitions at the same recording budget. Caveat: 23 signs in a studio; cover handedness, age and signing styles.
5. **GRU or Transformer?** The GRU reads steps in order and is robust with little data; the Transformer attends to all
   steps at once, needs positional embeddings and usually more data. Both are under 1M parameters; E1 decides
   (best: <!-- num:EoneBestModel -->GRU (partial)<!-- /num -->).
6. **How do you normalise, and why separate hand shape and position?** Aspect-ratio correction, origin = robust mean
   shoulder midpoint, scale = median shoulder width (unit-tested invariance). Hands: wrist-centred, palm-scaled shape plus
   the wrist position, because the same handshape is produced at different places.
7. **What is the extractor shift?** LSU-DS ships landmarks from legacy MediaPipe Holistic; the browser runs MediaPipe
   Tasks. Geometry agrees (~0.02 shoulder widths) but Tasks found the dominant hand in 58% vs 97% of frames on 5 videos.
   I test on Tasks landmarks of the same recordings and try hand-dropout training; the real fix is re-extraction.
8. **Augmentation vs. the robustness experiment?** Augmentation changes the *training* data (rotation, scale, time warp,
   hand dropout, jitter) to teach invariance; the robustness experiment degrades only the *test* data (lower fps,
   missing hands, jitter) to measure how much accuracy drops.
9. **Why macro-F1 and top-5, not only accuracy?** Macro-F1 gives every sign equal weight and exposes signs that are never
   recognised (classes and folds are slightly unbalanced); top-5 matches an interface that shows a short candidate list.
10. **Why no mirroring, and how do you know "left" is the signer's left?** The dominant hand carries meaning, so mirroring
    is only an ablation. Each detected hand goes to the nearest pose wrist; on the data the LEFT block is nearer the left
    wrist in 96.6-99.9% of frames, so no swap is needed.
11. **What data problems did you find?** Totals match the paper, per-signer repetitions do not (8 missing, 11 extra);
    signer 3 switches the dominant hand; signer 9's sign 12 is a different sign (label noise, metadata missing), so I run
    a sensitivity analysis without it; Holistic outputs degenerate hands at rest.
12. **Why not publish the landmarks or the weights?** The LSU-DS license forbids transferring the data "totally or
    partially", so derived landmarks stay private; weights are not mentioned, so they stay private until the authors
    confirm. I cite LSU-DS and link its license; the public demo would use LSA64 (license to be confirmed too).
13. **How do you make sure the demo and browser compute what training computed?** The webcam demo imports the training
    feature code and standardiser (a test checks identical outputs); the browser uses a TypeScript port with
    bit-identical parity tests and one ONNX graph (standardiser + model) checked against PyTorch.
14. **How do you keep the results honest and reproducible?** One config per experiment, fixed seeds, resumable runs that
    append rows with commit and config hashes; one script turns the CSVs into every number, table and figure (LaTeX
    macros); nothing is typed by hand; unverified citations are marked [VERIFY].
15. **Limitations and next steps?** Small vocabulary, 10 studio signers, isolated signs; LSA64 signers are non-native
    and wore gloves; no evaluation with Deaf users yet. Next: co-design with the Deaf community (e.g. CINDE), re-extract
    with the browser's extractor, record more signers, continuous signing with iLSU-T.

---

1. [Why this project](#part-1-why-this-project)
2. [Landmarks and MediaPipe](#part-2-landmarks-and-mediapipe)
3. [From dataset files to clean arrays](#part-3-from-dataset-files-to-clean-arrays)
4. [From landmarks to features](#part-4-from-landmarks-to-features)
5. [Evaluation](#part-5-evaluation)
6. [Training](#part-6-training)
7. [Models and baselines](#part-7-models-and-baselines)
8. [Augmentation, robustness and transfer](#part-8-augmentation-robustness-and-transfer)
9. [The real-time demo](#part-9-the-real-time-demo)
10. [ONNX and the browser demo](#part-10-onnx-and-the-browser-demo)
11. [Licenses and ethics](#part-11-licenses-and-ethics)
12. [Writing the paper (Sprint 5)](#part-12-writing-the-paper-sprint-5)
13. [All interview questions and answers](#part-13-all-interview-questions-and-answers)

---

## Part 1. Why this project

### 1.1 Why low-resource sign languages matter

There is no single universal sign language: Uruguay has LSU, Argentina has LSA, and they differ. Uruguay recognized
LSU by law in 2001 as "la lengua natural de las personas sordas" (Ley 17.378). But large isolated-sign datasets
exist only for a few languages (e.g., WLASL for American Sign Language, AUTSL for Turkish). For LSU, the first public recognition
dataset (LSU-DS, 2022) has 10 signers and 23 isolated signs. Recording more data is slow and expensive: you need
fluent signers, interpreters, consent, ethics approval and careful annotation.

So a practical question for a small community is: **how many signers should we record?** A learning curve (accuracy
as a function of the number of training signers) answers it with data instead of guesses. And landmark-only models
are small enough to run in a web browser, so video never leaves the user's device, which helps privacy. Technology for
a Deaf community should be built *with* that community (for LSU, e.g., ASUR or CINDE, both partners of LSU-DS), not
only *about* it.

### 1.2 The two datasets in one paragraph each

**LSU-DS** (Stassi et al., ICPRAM 2022, Universidad de la República, Uruguay) is the first public Uruguayan Sign
Language dataset for automatic recognition: 10 signers (no gloves), 3 synchronised cameras (front, signer's left,
signer's right) at 1280 x 1024 pixels and 25 fps, an alphabet of 28 symbols, 23 isolated signs and 7 sentences. It
ships per-frame OpenPose and MediaPipe landmarks. Its published baseline (a pretrained video transformer with pose
flow, VTN-PF) reaches 93.43% top-1 on the 23 signs with signer-independent 10-fold cross-validation. Access requires
accepting a restricted-use license (Part 11).

**LSA64** (Ronchetti et al., CACIC 2016, Universidad Nacional de La Plata, Argentina) has 3,200 videos of 64
Argentinian signs: 10 subjects x 5 repetitions, 1920 x 1080 at 60 fps (59.94 in the files). The subjects were hearing
non-signers who learned each sign during the session, and they wore fluorescent gloves. We use it for pretraining and
for the public demo model, not as a measure of real signing.

## Part 2. Landmarks and MediaPipe

### 2.1 What are landmarks?

A **landmark** (or keypoint) is a named point on the body that a model finds in an image: "nose", "left wrist", "tip
of the right index finger". A frame of video then becomes a short list of numbers, e.g. 33 body points + 21 points per
hand, each with (x, y, z). For sign language this keeps what matters most (where the hands are, what shape they make,
how they move relative to the body) and drops what does not (clothes, background, lighting).

Why this is attractive here:
- **Small models.** A few hundred numbers per frame instead of millions of pixels, so the classifier has under 1M
  parameters, trains on a CPU and runs in a browser.
- **Robustness.** Less sensitive to clothes, background and lighting.
- **Privacy.** The landmarks do not contain the face texture or the room. They are still personal data, though: the
  face mesh in particular describes a face, which is why we never plot it, and body proportions or signing style can
  identify someone in a small community.

The price: anything the landmark model gets wrong (a missed hand, a swapped finger) is lost for good, and fine details
(facial expression, mouth shapes) are only partly captured. That is why the project measures detection rates instead
of assuming the landmarks are fine.

### 2.2 MediaPipe Tasks: PoseLandmarker and HandLandmarker

MediaPipe is Google's library of on-device vision models. The current API is called **MediaPipe Tasks**; each task
is one `.task` file (a bundle of TensorFlow Lite models plus metadata). We use two:

- **PoseLandmarker**: 33 body landmarks (nose, eyes, ears, shoulders 11/12, elbows 13/14, wrists 15/16, a few hand
  points 17-22, hips, knees, ankles, feet). Each has x, y, z and a **visibility** score (how likely the point is visible
  and not occluded). Three sizes: `lite` (fastest), `full` (our default), `heavy` (most accurate, slowest).
- **HandLandmarker**: 21 landmarks per hand (wrist = 0, then 4 points per finger from the knuckle to the tip), up to
  `num_hands` hands, plus a **handedness** label ("Left"/"Right") with a score.

Both run in two stages: a **detector** finds a region (a person, or a palm), then a **landmark model** predicts the
points inside that crop. In video, the crop from the previous frame can be reused ("tracking"), which is faster and
smoother than detecting from scratch every frame.

The same `.task` files run in Python (`mediapipe` package) and in the browser (`@mediapipe/tasks-vision`). Using the
same files for training data and for the demo means the landmarks have the same topology and the same quirks
everywhere. We download them from Google's official storage bucket and record URL + SHA256 in
`C:/data/mediapipe_models/models_info.json`, so we can prove later which exact model produced the data.

### 2.3 MediaPipe Holistic vs. MediaPipe Tasks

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

### 2.4 Running modes: IMAGE, VIDEO, LIVE_STREAM

- **IMAGE**: each call is independent (`detect(image)`). No memory between calls; the detector runs every time.
- **VIDEO**: you pass frames in order with a timestamp in milliseconds (`detect_for_video(image, t_ms)`); timestamps
  must strictly increase. The task tracks hands and the body between frames. This is what we use for files and for
  the webcam demo (with a monotonic clock).
- **LIVE_STREAM**: asynchronous (`detect_async`), results arrive in a callback; frames may be dropped if the model is
  busy. Good for UIs that must never block; harder to reason about for research.

On LSA64, VIDEO mode mattered: on one two-handed clip the HandLandmarker found a hand in 31/31 frames in VIDEO mode but
in only 7/31 in IMAGE mode (the tracking keeps a hand that the palm detector alone misses).

### 2.5 Normalized coordinates and the aspect ratio

MediaPipe gives x and y **normalized** by the image size: x = pixel_x / width, y = pixel_y / height, so (0, 0) is the
top-left corner and (1, 1) the bottom-right one, whatever the resolution; y grows downwards. Consequences:
- Resizing the frame (we shrink LSA64's 1920 x 1080 to 960 x 540 for speed) does not change the coordinates' meaning.
- The units are **not square**. LSU-DS frames are 1280 x 1024: a step of 0.1 in x is 128 pixels, a step of 0.1 in y
  only 102.4 pixels (on a 16:9 image, 192 vs 108 px). Distances and angles computed on raw normalized coordinates are
  therefore distorted: a circle becomes an ellipse.
- The fix is the **aspect-ratio correction**: multiply y by height / width (1024 / 1280 = 0.8 for LSU-DS), so x and y
  are both in units of the image width. Only then do we apply the body-based normalization (origin = shoulder
  midpoint, scale = shoulder width; Part 4). The hand-to-wrist matching does the same correction, and a unit test builds
  a case where skipping it picks the wrong wrist.
- **z** is a relative depth with a different convention per model (pose: roughly relative to the hips; hands: relative
  to the wrist), in about the scale of x. It is much noisier than x and y, so the features use x and y only by default.

### 2.6 Handedness and mirroring

Sign languages care about the **dominant** hand, so we store the signer's *anatomical* left and right hands
(`left`, `right` arrays), never "the hand on the left of the image".

Two traps:
1. **Mirroring.** Webcam previews are usually flipped horizontally (like a mirror). In a mirrored image your right hand
   appears on the right side, in a camera image it appears on the left. A model cannot know which one it got.
2. **The handedness label** is a guess from one hand crop. The legacy MediaPipe Hands documentation says "handedness
   is determined assuming the input image is mirrored" and asks you to swap the labels otherwise
   (https://github.com/google/mediapipe/blob/v0.8.11/docs/solutions/hands.md). We **measured** what the current model does on our non-mirrored videos instead of trusting
   that: with mediapipe 1.4.0 the label matched the pose-based assignment without swapping (99.5% of hand detections on
   one LSU-DS clip, 96% on one LSA64 clip, about 98% on the 20-video LSA64 sample). Lesson: verify conventions on
   your own data.

Our rule therefore uses the **pose** first: the pose model knows the body, so pose 15 is the left wrist and 16 the
right wrist. Each detected hand goes to the nearest pose wrist (by its own wrist point); with two hands we pick the
one-to-one pairing with the smallest total distance, so two hands never land on the same side. Only if no pose was
detected do we fall back to the label. The extractor records the label-vs-pose agreement in every file, so a future
model that changes the convention is noticed immediately. For a mirrored webcam frame, pass `mirrored=True`: the
frame is flipped back before inference.

### 2.7 Frame-rate resampling

LSA64 is filmed at 59.94 fps and LSU-DS at 25 fps. A model trained on 25 fps sequences sees motion at a certain speed
per frame; feeding it 60 fps would make every sign look 2.4 times slower. So we **resample** to 25 fps by **frame
selection**: for each target time k/25 s we keep the source frame closest in time, index round(k x 59.94/25). No new
frames are invented (no interpolation), and when the source is already at or below 25 fps we keep every frame.
Skipped frames are still decoded (video codecs need them) but not converted or analysed, which saves time.

### 2.8 Gloves and domain shift

LSA64 signers wear fluorescent gloves, a different colour on each hand (magenta right, green left in the clips we
inspected). The hand model was trained on
bare hands, so this is a **domain shift**: on a 20-video sample in colour it found the green-gloved hand in few frames
(both hands visible in 36.8% of frames of two-handed signs). Feeding the same frames in **grayscale** removes the
unusual colour and keeps the shape: both-hands detection on two-handed signs rose to 74.7%, and the right hand in
one-handed signs from 87.2% to 96.7% (same 20 videos, `logs/extract_lsa64.log`). This is a dataset-specific
preprocessing choice, stored in each file's metadata; the webcam demo uses colour (no gloves).

## Part 3. From dataset files to clean arrays

### 3.1 Detection masks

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

### 3.2 Per-frame files vs. per-sequence arrays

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

### 3.3 Signer, repetition and camera metadata

Each sequence keeps `meta` (JSON) with the signer (1-10), the label and its index, the repetition number, the camera
(0 = front, 1 = signer's left, 2 = signer's right), fps (25), the image size and the source. These are not
decoration:
- **signer** defines the evaluation: leave-one-signer-out (LOSO) trains on 9 signers and tests on the 10th, which
  measures generalization to *new people*, the realistic case for a sign recognizer;
- **repetition** lets us ask how many repetitions per signer are needed (learning curves);
- **camera** lets us test viewpoint robustness (train on camera 0, test on cameras 1 and 2) and avoids a subtle leak:
  the three cameras film the *same* performance, so they must always fall on the same side of a train/test split.

### 3.4 Why sanity checks against the paper matter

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

### 3.5 Practical engineering notes for long batch jobs

- **Determinism**: rerunning the 20-video sample gave bit-identical detection rates; one fresh landmarker per video
  keeps results independent of processing order.
- **CPU threads**: MediaPipe uses one CPU thread per model by default. Two threads per worker roughly halved the time
  per frame on this laptop (about 115 ms to 60 ms for pose + hands at 960x540); 3 workers x 2 threads use 6 of the 8
  logical CPUs.
- **Resumable batch jobs**: write each output atomically (temporary file, then rename), skip outputs that exist, pin
  the settings in a JSON file so a resumed run cannot silently mix settings.

## Part 4. From landmarks to features

### 4.1 Normalization and invariance

MediaPipe gives each body point as (x, y) in *image* coordinates. The same sign looks different in those numbers if
the signer stands further left, closer to the camera, or tilts their shoulders. We want features that change when
the *sign* changes, not when these nuisances change. A feature is **invariant** to a transformation if applying the
transformation to the input leaves the feature unchanged.

Our pipeline:
1. **Aspect-ratio correction.** MediaPipe divides x by the image width and y by the height. On a 1280×1024 image a
   circle would become an ellipse, so we multiply y by h/w. Now x and y share one unit (the image width).
2. **Origin = shoulder midpoint** (removes *translation*). We use a robust mean over the frames of the sequence, so one
   bad detection cannot move the origin.
3. **Scale = shoulder width** (removes *scale*: distance to the camera, body size). After this, "1.0" means "one
   shoulder width".
4. **Optional rotation alignment**: rotate so the shoulder line is horizontal (removes in-plane *rotation*, e.g. a
   tilted camera). It is optional because a body lean can also be part of a sign.

The unit tests apply a translation, a scale and a rotation to raw landmarks and check that the features do not move
(up to 1e-4). The E5 ablation `no_norm` turns all of this off to measure how much it matters.

### 4.2 Hand-local features

Handshape is a core part of a sign, but in body coordinates the shape is mixed up with *where* the hand is. So for
each hand we split the information into two parts:
- **shape**: the 20 finger points minus the wrist (wrist-centred), divided by the **palm size** (distance wrist to
  middle-finger knuckle, MCP). This is the same for a big or small hand, near or far;
- **position**: the wrist in body coordinates (where the hand is relative to the shoulders).

We divide by the *median* palm size over the sequence (not per frame): when a hand points at the camera the 2D palm
looks short, and per-frame scaling would blow up the noise exactly then (`palm_scale: frame` is available as an
option).

### 4.3 Pose and face subsets

We keep an upper-body subset of the 33 pose points (nose, eyes, ears, mouth corners, shoulders, elbows, wrists):
hips and legs are often outside the frame and say little about signs. The optional face subset (22 face-mesh points:
lips, eyebrows, eye corners and lids, nose tip, chin) captures non-manual markers such as raised eyebrows or mouth
shapes; it is expressed relative to the nose tip in units of the inter-ocular distance.

### 4.4 Velocities

A sign is a movement. The **velocity** is the first difference x[t] − x[t−1] of every position channel. It tells the
model directly how fast and in which direction each point moves, which a model could also learn, but explicit
velocities make learning easier with little data. Velocities are zero when the part is missing at t or t−1.

### 4.5 Missing detections and mask channels

MediaPipe sometimes loses a hand. We never put NaN in the features: missing values become 0, and a separate **mask
channel** per part (left hand, right hand, pose, face) says "this was detected" (1) or not (0). The model can then
tell "hand at the origin" apart from "no hand".

### 4.6 Temporal resampling

Sequences have different lengths (a fast signer, a slow signer). Neural networks with batches like a fixed length,
so we **resample** every sequence to T = 32 frames with linear interpolation: frame k of the output takes the value
at time k·(n−1)/31 of the input, interpolating between the two nearest real frames. It is *mask-aware*: if both
neighbours are missing the output is missing; if one is missing we copy the other.

Side effect: resampling removes the overall speed of a sign. That is good for signer independence, but it means a
uniform "play 20% faster" augmentation does nothing; our speed augmentation therefore warps time *non-uniformly*.

### 4.7 Standardization

Different channels have different ranges (positions vs. velocities). Before the network, each channel is z-scored
with the mean and standard deviation of the *training* set only (never the test signer: that would leak
information). Missing entries stay exactly 0. The statistics are stored in the checkpoint so the webcam demo applies
the same transformation.

## Part 5. Evaluation

### 5.1 Signer-independent evaluation (leave-one-signer-out)

In sign recognition, the same person usually signs every sign several times. If repetitions of one signer appear in
both training and test sets, the model can recognize **the person's style** (body shape, speed, camera position)
instead of the sign. Accuracy then looks great but says little about new users.

**Signer-independent** evaluation keeps every test signer completely out of training. The standard version is
**leave-one-signer-out (LOSO)**: with 10 signers you run 10 folds; in each fold one signer is the test set, the other
9 are used for training (and one of them can be held out for validation and early stopping). You report the mean and
standard deviation over the folds. LSU-DS's published baseline used exactly this scheme (1 test signer, 1 random
validation signer, 8 training signers). Signer-dependent splits (random 80/20 over all videos, as in the original
LSA64 baseline) give higher, non-comparable numbers.

Why the spread across folds matters: with only 10 signers, one unusual person (for example, a signer who switches
the dominant hand between repetitions, as LSU-DS signer 3 did) can move the mean by several points. Always show
per-fold results or a confidence interval.

### 5.2 Validation signer and early stopping

We must decide when to stop training and which hyperparameters to keep, without looking at the test signer. So one of
the 9 training signers is held out as the **validation signer** (chosen at random, deterministically from the seed).
After every epoch we measure accuracy on it; when it has not improved for `patience` epochs we stop and restore the
best weights (**early stopping**). This is the same 8/1/1 design as the published LSU-DS protocol.

### 5.3 Learning curves with confidence intervals

A learning curve plots accuracy against the amount of training data, here the **number of training signers** k
(1, 2, 3, 5, 7, 9) and the number of repetitions per signer (1 or all). It answers "how many signers should we record?".
Because results vary with *which* signers are chosen, each point averages several random draws and test signers; a
**confidence interval** (e.g. 95%, from a t-interval or a bootstrap over the runs) shows how certain the mean is. If
the curve still rises at k = 9, more signers would help; if it is flat, more signers would add little.
Within one draw our training subsets are **nested** (the k = 1 signer is also in k = 2, ...), which reduces noise
between neighbouring points. The learning-curve runs use a fixed step budget instead of early stopping, because at
k = 9 no signer is left for validation.

### 5.4 Metrics

- **Top-1 accuracy**: fraction of test sequences whose highest-scoring class is correct.
- **Top-5 accuracy**: fraction whose correct class is among the 5 highest scores; useful for an interface that shows
  a short list of candidates.
- **Macro-F1**: compute F1 = 2·precision·recall / (precision + recall) for every class, then average with equal
  weight per class. A class the model always misses drags it down even if that class is rare, so it is fairer than
  accuracy for imbalanced test sets. Our convention: it is computed *per fold* over the classes that occur in that
  fold's test set (`labels = np.unique(y_true)`), then averaged over folds. Predicting a sign that does not occur
  in the fold still counts as an error (the true sign loses recall), but the absent sign gets no F1 term of its own;
  this matters when signs are excluded for one signer (label-noise sensitivity run).
- **Confusion matrix**: a C×C table; row = true sign, column = predicted sign; the diagonal holds the correct
  predictions. Off-diagonal peaks show which signs are confused (often signs with the same handshape and a similar
  movement), which guides error analysis.

## Part 6. Training

### 6.1 Cross-entropy and label smoothing

The model outputs one score (logit) per class; softmax turns them into probabilities, and the cross-entropy loss is
−log(probability of the true class). **Label smoothing** (0.1) replaces the one-hot target (1 for the true class, 0
elsewhere) by 0.9 + 0.1/C for the true class and 0.1/C for the others. The model is no longer pushed to infinite
confidence, which reduces over-fitting on small datasets and gives better-calibrated probabilities.

### 6.2 AdamW and the cosine schedule

**Adam** adapts the step size of every parameter using running averages of its gradient and squared gradient.
**AdamW** applies weight decay (shrinking weights towards 0, a regulariser) *separately* from the adaptive step,
which works better than adding an L2 term to the loss. We do not decay biases, normalization parameters and
embeddings.
The **learning-rate schedule** starts with a short linear **warm-up** (large steps on random weights can be
unstable), then follows a **cosine** curve from the base rate down to 1% of it: big steps early to learn fast,
small steps late to settle into a good minimum.

### 6.3 Determinism

Seeds are fixed for Python, NumPy and PyTorch; the augmented copies of each sequence are drawn from a generator
seeded by (seed, file, copy index), so a run gives the same numbers when repeated.

## Part 7. Models and baselines

Both neural models have under 1M parameters.

### 7.1 1D-CNN

A 1D convolution slides a small filter (here 5 frames wide) along time and computes a weighted sum of the features
in that window, at every time step. It detects short local motion patterns (a flick, a tap) wherever they occur.
We stack two convolution blocks with residual connections, then max-pool over time by 2 (32 → 16 steps), which
halves the cost of the recurrent part on the CPU.

### 7.2 GRU and BiGRU

A recurrent network reads the sequence step by step and keeps a hidden state, a summary of what it has seen so far.
A **GRU** (gated recurrent unit) has two gates: the *update gate* decides how much of the old state to keep and the
*reset gate* decides how much of it to use when computing the new candidate. Gates let it remember information over
many steps without the vanishing-gradient problem of a plain RNN.
A **bidirectional** GRU runs one GRU forwards and one backwards and concatenates them, so every time step knows both
the past and the future of the sign (fine for isolated signs, where the whole clip is available). We pool the
outputs over time (masked mean and max) and classify with a linear layer.

### 7.3 Transformer encoder, CLS token and positional embeddings

A Transformer layer lets every time step look at every other step with **self-attention**: each step makes a
*query*, compares it with the *keys* of all steps, and takes a weighted average of their *values*. Several heads do
this in parallel; a small feed-forward network follows; residual connections and layer normalization keep training
stable.
- Attention has no notion of order, so we add a learned **positional embedding** (one vector per position) to the
  input.
- We prepend a learned **CLS token**. It has no input of its own; through attention it gathers information from the
  whole sequence, and its final state is fed to the classifier.
- A **key-padding mask** forbids attending to frames without any detection.
Our tokens are pairs of consecutive frames (`patch: 2`, 16 tokens + CLS), again to halve the CPU cost.

### 7.4 Baseline: logistic regression on summary statistics

Ignore time order: for every feature channel compute the mean, standard deviation, minimum and maximum over the
sequence, giving one fixed-length vector per sequence. A **logistic regression** learns one weight vector per class
and predicts the class with the highest weighted sum (softmax). It is fast, has no notion of order and tells us how
much of the task is solvable from "which poses and ranges occur" alone. Its regularization strength C is chosen on
the validation signer.

### 7.5 Baseline: DTW and kNN

**k-nearest neighbours (kNN)** classifies a test sequence by the labels of the most similar training sequences; with
k = 1 it copies the label of the single closest one. It needs a distance between sequences, and two performances of
a sign are rarely aligned in time. **Dynamic time warping (DTW)** finds the best monotone alignment between the
frames of two sequences (dynamic programming over a T×T cost table) and returns the total cost along it. The
**Sakoe–Chiba band** only allows alignments within ±10% of the diagonal: faster, and it forbids absurd warps. Our DTW
compares the standardized hand features (hand shape + wrist position).

## Part 8. Augmentation, robustness and transfer

### 8.1 Augmentation vs. test-time degradation

**Augmentation** happens during *training*: random rotation (±15°), x/y scaling (±10%), non-uniform time warping
(speeds 0.8–1.2), dropping a hand in random frames, and small Gaussian jitter. It shows the model plausible
variations so it learns to ignore them. It is applied to the raw landmarks *before* feature computation, so features
stay consistent. Horizontal mirroring (with a left/right swap) is only an ablation: it would turn a right-handed sign
into a left-handed one, which changes its meaning for the dominant-hand convention.

**Test-time degradation** (E3) happens during *evaluation* only: we take a model trained normally and feed it test
sequences that we deliberately damaged in webcam-like ways (lower frame rate by dropping frames, missing hands in
10–30% of frames, jitter of 1–2% of the shoulder width). It measures robustness; it does not change the model.

### 8.2 Extractor shift

The landmarks shipped with LSU-DS come from an older MediaPipe (Holistic); the webcam demo uses the newer MediaPipe
Tasks, which (Sprint 1) finds the dominant hand in far fewer frames. A model can be robust to *simulated* noise and
still fail on landmarks from a *different extractor*. So E3/E5 also test on the same recordings re-extracted with
MediaPipe Tasks (`tasks_clean`), compared with the provided landmarks of exactly the same sequences
(`provided_matched`), and E5 trains one variant with strong, bursty hand dropout (each hand missing in about half
of the frames, in runs of ~0.2 s) to see whether training with missing hands closes that gap.

### 8.3 Pretraining and fine-tuning (E7)

**Transfer learning**: first train the model on a larger related dataset (LSA64, 64 Argentinian signs), then
**fine-tune** it on the small target dataset (LSU-DS). Every layer except the last one (the classification head,
whose size depends on the number of classes) starts from the pretrained weights, so the model begins with useful
motion and handshape detectors instead of random ones. The question is whether this helps when only 1–3 training
signers are available; we compare fine-tuned and from-scratch models under exactly the same learning-curve protocol
and step budget.

## Part 9. The real-time demo

### 9.1 The real-time inference loop

A webcam demo is a loop that runs once per camera frame:

```
read frame -> landmarks (MediaPipe) -> buffer -> [when a window is complete] features -> model -> show result
     ^                                                                                              |
     +---------------------------------------- draw overlay, read keys <----------------------------+
```

Two kinds of work happen in it:
- **Per-frame work** (every frame): read the image, run the pose and hand landmark models, draw the skeleton. This
  decides how smooth the demo feels. In our demo it is by far the most expensive part (tens of milliseconds per
  frame on a laptop CPU).
- **Per-window work** (once per sign): turn the buffered landmarks into features and run the classifier. The
  classifier is tiny (under 1M parameters), so this takes milliseconds and happens rarely.

A few practical rules for loops like this:
- **Never let the camera queue up.** If processing is slower than the camera, frames pile up in the driver's buffer
  and the demo shows the past (seconds of lag). The demo reads the webcam in a background thread that keeps only
  the newest frame, and counts the frames it had to skip.
- **Timestamps must be monotonic.** MediaPipe's VIDEO mode tracks hands and the body from one frame to the next and
  requires strictly increasing timestamps. A webcam uses a monotonic clock; a replayed video uses
  `frame index / fps`, which also makes the replay deterministic (the same file always gives the same output).
- **Warm up.** The first call of a model is slower (memory allocation, lazy initialization). The demo runs one dummy
  prediction at start-up so the first real sign is not penalized.

### 9.2 Windows: Space toggle, fixed windows, sliding windows

An isolated-sign classifier needs to know *which frames form the sign*. There are three common answers:

- **Manual start/stop (Space toggle):** the user presses Space before and after the sign. Simple and robust; it
  mimics how the training clips were cut (each LSU-DS clip contains one sign, with the hands starting and ending at
  rest). The demo stops a capture by itself after `--max-duration` seconds in case the user forgets.
- **Fixed window:** Space starts a window of a fixed length (e.g. 2 s) that ends by itself. No second key press,
  but the sign must fit into the window. If the window is much shorter or longer than the training clips, the
  model sees a different "time scale": our features resample every window to T = 32 frames, so a 2 s window turns
  each frame step into 62 ms, while a 5 s training clip turns it into 156 ms. `--fixed-window auto` uses the median
  training clip length stored in the checkpoint.
- **Sliding window (continuous):** classify the last W seconds every S seconds without any key press. This is what a
  "hands-free" demo needs, but the model then also sees windows that contain half a sign or no sign at all, so it
  needs a "no sign" class or a confidence threshold. Our demo offers back-to-back (non-overlapping) fixed windows
  with `--continuous`, mainly for headless tests and video replay.

The demo implements all of this as a small **state machine** (`CaptureController`): states *idle* and *recording*,
events *key press*, *new frame*, *end of stream*. Writing it as a pure class, separate from OpenCV, means it can be
unit-tested with fake timestamps (`tests/test_live.py`) without a camera.

### 9.3 Latency vs. throughput

- **Throughput** = how many frames per second the loop processes (FPS). It decides how smooth the video and the
  skeleton look, and how many frames each sign gets.
- **Latency** = how long the user waits for an answer. For a frame it is the time from capture to display; for a
  prediction it is the time from the end of the sign to the label appearing.

They are related but not the same. Running the pose and hand models in parallel threads (`--parallel`) raises
throughput because the CPU's cores work at the same time. A pipelined design (one thread captures, one runs landmarks,
one draws) can raise throughput further but adds a frame or two of latency. Batching (classifying many windows at
once) raises throughput but adds latency, which is why the demo classifies one window at a time.

How we measure: per-frame **landmark ms** (time inside `TasksLandmarker.process`), **landmark FPS** = 1000 / median
landmark ms (what the landmark models alone could sustain), **loop FPS** = frames actually processed per second
(includes decoding, drawing and waiting for the camera), and **inference ms** = features + model for one window.
Report the median and the 90th percentile: the mean hides the occasional slow frame that users notice as a stutter.

Knobs for a CPU without a GPU: a smaller input image (`--width`; MediaPipe crops and resizes internally anyway, so
640 px wide is usually enough for a person at arm's length), the number of CPU threads per model (`--threads`; more
threads help only while there are free cores), and a lighter pose model (`--pose-variant lite`; faster, but it
changes the landmarks a little, which is itself a small domain shift).

### 9.4 Domain shift and a z-score check

A model learns the statistics of its training data. **Domain shift** means the live input comes from a different
distribution: another camera, lighting, distance, signer, frame rate, or, in our case, another landmark model. The
LSU-DS training landmarks come with the dataset (an older MediaPipe, *Holistic*), while the demo uses the current
MediaPipe *Tasks* models. `docs/lsu_tasks_vs_provided.md` measures the difference: most notably, Tasks finds the
signers' right hand in far fewer frames than the provided landmarks.

A **z-score** says how unusual a value is relative to a reference distribution:
`z = (value - mean) / std`. |z| > 3 is rare for roughly normal data (about 0.3%). The demo computes a few simple
statistics for every captured window and the same statistics for every training sequence (stored in the
checkpoint by `scripts/train_final.py`):

| statistic | what it catches |
|---|---|
| left / right hand-detection rate | the landmark model misses a hand (lighting, gloves, motion blur, another MediaPipe version) |
| window duration | the window is much shorter/longer than the training clips (different time scale) |
| mean \|z\| of the standardized features, fraction of \|z\| > 4 | landmarks in unusual places or very noisy (camera angle, distance, jitter) |

The feature z-scores come for free: the model already standardizes every feature with the training mean and std
(the `Standardizer` saved in the checkpoint), so "how far from the training data is this window" is just the size of
the numbers the model receives. Two small guards make the check practical: a floor on the training std (so a
statistic that was almost constant in training does not turn a tiny difference into a huge z), and for detection
rates an extra minimum absolute difference (15 percentage points).

What the check is *not*: it does not prove the input is in-distribution (a window can pass every check and still be
a sign the model never saw), and a flag does not mean the prediction is wrong. It is a cheap smoke alarm that tells
the user "the model is seeing something unusual; trust the result less".

### 9.5 Why training and inference must share the feature code

The classifier never sees landmarks; it sees *features*: coordinates normalized by the shoulders, hands centred on
the wrist and scaled by the palm, velocities, masks, resampled to 32 frames, then standardized. If the demo
re-implemented any of these steps, the tiniest difference (another resampling rule, x and y swapped in the aspect
correction, a different palm-size definition, forgetting to zero missing hands) would silently shift every input.
This is called **training/serving skew**, and it is one of the most common reasons a model that scored well offline
fails in a demo. It produces no error message, only worse predictions.

So the demo imports the exact functions used for training (`features.compute_features`), the exact standardizer
fitted on the training set (stored in the checkpoint), and the same prediction helper (`train.predict_scores`). A
unit test checks that the demo's prediction equals `train.predict_sequence` on the same input. The browser demo
cannot import Python, so its TypeScript port needs a numeric **parity test** against the Python features instead.

### 9.6 A "final" model vs. evaluation models

The LOSO experiments train one model per held-out signer to *measure* accuracy on unseen people. For a demo we want
one model that has seen as many people as possible, so `train_final.py` trains on all signers except one
validation signer, used only to decide when to stop training (early stopping). Its validation accuracy is
optimistic (the stopping point was chosen on it) and it has no test signer, so it is never reported as a result;
the paper's numbers come from the LOSO runs.

## Part 10. ONNX and the browser demo

### 10.1 What is ONNX?

**ONNX** (Open Neural Network Exchange) is a file format for trained models. An `.onnx` file stores a **graph**:
nodes are operators (`MatMul`, `Conv`, `GRU`, `Softmax`, ...), edges are tensors, and the trained weights are stored
inside as constant tensors ("initializers"). Because the format is framework-neutral, a model trained in PyTorch can
run in other **runtimes**: ONNX Runtime in Python or C++, onnxruntime-web in a browser, on phones, and so on, without
PyTorch installed.

Training code stays in PyTorch; ONNX is only the **deployment artifact**. The checkpoint (`.pt`) is still the source
of truth: we can always re-export.

### 10.2 Opsets

Operators change over time (new inputs, new attributes, new operators such as `LayerNormalization`, added in
**opset 17**). An **opset version** pins the meaning of every operator in the file. The exporter writes the graph for
a target opset; a runtime supports opsets up to some version. We export with opset 18 (the default of the current
exporter) and require at least 17 because our models use LayerNorm.

### 10.3 How PyTorch exports

`torch.onnx.export` has two exporters:
- the **dynamo exporter** (default now): `torch.export` captures the model as a clean graph of ATen operators, then
  `onnxscript` translates each one to ONNX and optimizes the result. It needs the `onnxscript` package.
- the **legacy TorchScript exporter** (`dynamo=False`): traces the model by running it once. Deprecated but still
  works; our test uses it for the Transformer, so both paths stay covered.

Things that make export easy: fixed input shapes (we export batch 1, T = 32), no Python control flow that depends on
tensor values, eval mode (dropout off, BatchNorm uses running statistics). Our bidirectional GRU becomes the native
ONNX `GRU` operator; the Transformer becomes `MatMul`/`Softmax`/`LayerNormalization` nodes.

We put the **Standardizer inside the graph** (a small wrapper module: `(x - mean) / std`, gated to 0 where the hand
or pose is missing, then the model, then softmax). The browser then only has to compute features; there is one less
piece of code to port and keep in sync.

### 10.4 onnxruntime-web and its backends

**onnxruntime-web** runs ONNX models in JavaScript. It has several **execution providers** (backends):
- **WASM** (WebAssembly, CPU): the full set of CPU kernels compiled to WebAssembly, with SIMD; multi-threading needs
  `SharedArrayBuffer`, which browsers only allow on *cross-origin isolated* pages (COOP/COEP headers). Our model is
  tiny (0.7 M parameters), so we use 1 thread and need no special headers. Supports every operator we use, incl. `GRU`.
- **WebGL**: older GPU backend; limited operator coverage (no `GRU`), being phased out.
- **WebGPU**: modern GPU backend, fast for big models (vision transformers, LLMs), but GPU upload/download overhead
  dominates for a model this small, and operator coverage is narrower than WASM.
For a sub-megabyte classifier called once per sign, WASM is the simplest and fastest choice: 10-18 ms here.

The WASM binary is big (about 15 MB, about 4 MB gzipped), larger than the model itself. That is the price of a
general runtime; custom "minimal" builds with only the needed operators can shrink it.

### 10.5 Numerical parity testing

Porting a pipeline (Python → TypeScript, PyTorch → ONNX) creates two implementations that must agree. A
**parity test** feeds both the same inputs and checks the largest absolute difference:
- **Model:** PyTorch vs ONNX Runtime on random and realistic inputs, tolerance 1e-4. Differences of ~1e-6 are
  normal: float32 rounding depends on the order of operations, and runtimes fuse or reorder them.
- **Features:** `features.py` vs `features.ts`, tolerance 1e-5, on fixtures. We got **exactly 0** because the port
  repeats numpy's operations in the same order in float64 and rounds to float32 once at the end. Details that
  matter: `np.linspace` computes `i * step` (not `i * stop / (T-1)`), and a different rounding there could change
  which frame `floor(t)` picks; `np.median` of an even count is the mean of the two middle values.
- **Fixtures:** the inputs are stored as base64 float32 bytes, so both sides read bit-identical numbers (decimal
  text can round). Committed fixtures are **synthetic**; fixtures from real data are derived data and stay outside
  the repository (`C:/data/parity_fixtures`), as the dataset licenses require.
- **End-to-end:** the TS features fed to onnxruntime-web (in Node, inside vitest) agree with Python features fed to
  ONNX Runtime to 1.8e-7: the whole browser path, not just its parts.
Test several configurations, not only the default: a bug in a branch you never ran is invisible otherwise.

### 10.6 MediaPipe in the browser

`@mediapipe/tasks-vision` is the JavaScript version of MediaPipe Tasks. It loads a **WASM runtime** (we serve it
from our own origin) and the same `.task` model files as Python. `detectForVideo(video, timestamp)` processes the
current frame of a `<video>` element; timestamps must strictly increase (VIDEO mode uses tracking between frames).
The **GPU delegate** runs the models through WebGL and was about 12x faster than the CPU delegate on this laptop.

Two details that matter for correctness:
- **Mirroring:** a webcam preview is usually mirrored for the user. We mirror only the *display* (CSS
  `scaleX(-1)`) and give MediaPipe the original frame, because the model was trained on non-mirrored videos and the
  hand assignment (signer's left/right) depends on it.
- **Same versions:** the npm package (1.4.0) matches the Python `mediapipe` (1.4.0) used to extract the training
  landmarks, and the `.task` URLs are the same, so the landmark models are the same.

### 10.7 Privacy by design

Running everything client-side means the video never leaves the device: no server receives frames, landmarks or
predictions. The only downloads are the app, the model files and the MediaPipe runtime. This is also why licenses
matter for a browser demo: shipping a model to the browser *is* distributing the weights to every visitor.

## Part 11. Licenses and ethics

### 11.1 What a sign-language dataset license usually restricts, and why

A sign-language video shows a real person's face, body and hands. That is **personal data**: a face is enough to
identify someone, and in a small Deaf community even a signing style can be recognizable. Datasets are therefore often
released under a **restricted-use license** instead of a fully open one. Typical rules:

- **Research only / no commercial use.** Participants agreed to help research, not a company's product.
- **No redistribution.** You may not pass the data (or parts of it) to others; each person must request access, so
  the owners know who uses it and can enforce the rules. LSU-DS clause 4: "The LICENSEE will not provide or transfer
  the LSU Dataset totally or partially to third parties."
- **No re-identification.** Don't try to find out who the signers are, and don't show their identity in your paper.
- **Cite the dataset**, sometimes also link the license (LSU-DS requires both).
- Sometimes: **share your code** (LSU-DS clause 7) so others can reproduce results.

What is often *not* written down: whether you may publish **derived data** (landmarks, features) or **trained
models**. Landmarks look anonymous, but they are still computed from the restricted videos, and a face mesh can
carry identifying information. Model weights are a grey zone. The safe habit: if the license does not clearly allow
it, don't publish it, and ask the authors in writing.

Open licenses work differently. Creative Commons licenses have building blocks: **BY** (give credit), **NC**
(non-commercial only), **SA** (share derived work under the same license) and **ND** (no derivatives: you may not
share modified versions). LSA64 is CC BY-NC-SA on one official page and CC BY-NC-ND on another, which is a good
example of why you should read the license on every page and ask when they conflict.

### 11.2 What this means for this project

- **LSU-DS** (restricted-use license): we publish code and aggregate results only. No videos, no landmarks (provided
  or re-extracted), no features or per-sequence predictions leave the laptop (clauses 3-4). Figures show aggregates
  only, never video frames, faces or face-mesh points of LSU-DS signers (clause 2). Every publication cites LSU-DS
  **and links the license** (clause 9). The code goes to a public repository (clause 7 makes this an obligation).
  LSU-DS-trained weights stay private, because the license does not say whether they may be shared, until the dataset
  authors confirm otherwise (the questions for them are drafted in `docs/lsu_license_notes.md`).
- **LSA64**: one official page says CC BY-NC-SA 4.0, the other CC BY-NC-ND 4.0. Under the stricter reading we do not
  share derived landmarks, and we ask the authors before publishing an LSA64-trained demo model (non-commercial only).
- **The browser demo** processes the webcam inside the page: no frame, landmark or prediction is sent anywhere. But
  shipping a model to a browser *is* distributing its weights to every visitor, so the license question above decides
  which model a public demo may use.
- **The webcam GIF** shows the author, a non-native signer, not a dataset signer; it is illustrative, not an evaluation.

## Part 12. Writing the paper (Sprint 5)

### 12.1 Every number has exactly one source
A paper with 7 experiments contains well over a hundred numbers. Copying them by hand from a notebook into LaTeX is
where errors creep in, and a rerun silently leaves old numbers behind. The pipeline here:

```
results/<experiment>.csv  (one row per experiment, variant, fold, seed, test condition; commit + config hash)
   -> landmark_signs.aggregate   (seed mean per fold; mean, std and 95% CI over folds; paired differences)
   -> scripts/make_report.py     -> paper/generated/numbers.tex  (one \newcommand per number)
                                 -> paper/tables/*.tex, paper/figures/*.pdf, docs/figures/*.png
   -> paper (\EoneBestTopOne\%), README.md and LEARNING.md (scripts/build_readme.py)
```

The text never contains a typed result, only macros such as `\EoneBestTopOne`. Rerunning one command updates every
number, table and figure at once, and any number can be traced back to CSV rows. Incomplete results stay visible: an
experiment that has not run prints **[TBD]**, one that is still running prints its value with a "[partial]" mark.

### 12.2 Mean ± std, confidence intervals and paired differences
- The **standard deviation over folds** describes how much accuracy varies between test signers. It is a property of
  the data and does not shrink with more folds.
- The **95% confidence interval of the mean** says how precisely we know the average: mean ± t × s / sqrt(n), with the
  t-distribution's quantile for n − 1 degrees of freedom (about 2.26 for 10 folds). It does shrink with more folds.
- Seeds are averaged within each fold first, so seed noise and signer variation are not mixed up.
- A **paired difference** compares two models on the same folds: compute model A − model B per fold, then the mean and
  CI of those differences. Both models find the same signers hard, so the large between-signer variation cancels out.
  A 2-point difference can be clear when paired even if each model's std over folds is much larger, and the reverse
  is also possible.

### 12.3 From a learning curve to a recommendation
Read four things off the curve: (1) the smallest number of signers k whose mean reaches the target accuracy; (2)
whether the curve still rises at the largest k (then more signers would still help); (3) the width of the confidence
intervals (how much to trust 1 and 2); (4) signers vs. repetitions **at the same recording budget**: 9 signers x 1
repetition and 3 signers x 3 repetitions give about the same number of recordings, so comparing them answers "should
we record more people or more takes?". Learning curves often follow a power law (Cortes et al. 1993), which allows
cautious extrapolation a little beyond the measured range, but not far: the review by Viering & Loog (2023) shows that
other shapes occur. Always state the conditions (vocabulary size, studio vs. webcam) under which the advice holds.

### 12.4 Comparing against a published baseline
Match what you can (task, camera, protocol) and state what you cannot (input modality, pretraining, compute, the fact
that they report a single number without variance). Then call the comparison what it is: indicative, not controlled.
Overselling a comparison is the quickest way to lose a reviewer's trust.

### 12.5 LaTeX, the IEEE template, BibTeX and Tectonic
- **LaTeX** is a markup language compiled to PDF; it handles equations, references and float placement (figures and
  tables "float" to the top of a page or column).
- **IEEEtran** is IEEE's document class: two columns, Times, numbered references; `\documentclass[conference]{IEEEtran}`.
- **BibTeX** turns `references.bib` entries and `\cite{key}` into the numbered reference list, with a style
  (`IEEEtran.bst`) that controls the format.
- **Tectonic** is a single executable TeX engine that downloads exactly the packages a document needs, so no multi-GB
  TeX distribution is installed. We verified its download against the SHA-256 digest published with the release
  (a checksum proves the file is the one the maintainers published, byte for byte).
- `\IfFileExists` and `\providecommand` fallbacks let the paper compile while experiments are still running.

### 12.6 Citations you can defend
Every reference is checked against the publisher, DOI/Crossref, arXiv or the original PDF (title, authors, venue, year,
pages). Anything not verified is marked [VERIFY] instead of being cited from memory, because language models and
humans both misremember venues and page numbers. Dataset licenses can add requirements: LSU-DS requires the citation
*and* a link to its license in every publication.

### 12.7 Limitations and ethics are part of the result
A limitations section tells the reader where the numbers stop being valid: a small vocabulary, studio recordings,
non-native gloved signers in LSA64, label noise, a landmark extractor that differs from deployment, no evaluation with
Deaf users. An ethics section says how people's data was protected (license, no frames or faces, no shared landmarks,
private weights, on-device processing) and who should decide whether the technology is useful: the Deaf community.

---

## Part 13. All interview questions and answers

Collected from every sprint, grouped by topic. The one-page cheat sheet at the top has the 15 most likely ones in short form.

### Datasets, licenses and evaluation

**Q1. Why can't you just publish the landmarks you extracted from LSU-DS? They are only numbers.**
The license forbids transferring the dataset "totally or partially", and the provided landmarks are part of it.
Our own landmarks are computed from the restricted videos, so the conservative reading treats them the same way.
They can also carry identifying information (face mesh, body proportions). I publish code and aggregate results only.

**Q2. What is the difference between signer-dependent and signer-independent evaluation, and which one did you use?**
Signer-dependent splits put the same people in train and test; signer-independent splits keep test signers unseen.
I use leave-one-signer-out over the 10 LSU-DS signers, which matches the published LSU-DS baseline protocol, so the
comparison is fair and the numbers reflect performance on new users.

**Q3. LSA64 has 3,200 videos. Why is it not a great proxy for real signing?**
Its 10 subjects were non-signers who learned each sign from a video during the session, and they wore fluorescent
gloves. Real users are fluent and bare-handed, and the gloves change how hands look to MediaPipe, so I measure
hand-detection rates instead of assuming they are fine. So LSA64 is good
for pretraining and for a public demo, but its accuracy says little about native signers.

**Q4. The published LSU-DS baseline is 93.43% top-1. How do you compare a landmark model against it fairly?**
Same task (23 signs), same camera (front, cam0) and the same signer-independent 10-fold protocol. I also report
what differs: their model uses RGB video plus OpenPose with a pretrained network and only a retrained final layer;
mine uses landmarks only and has under 1M parameters. I report mean and standard deviation over folds and seeds,
because they reported a single number.

**Q5. You found that the website says "Olor" but the paper says "Sucio" for sign 12. What do you do?**
I don't silently pick one. I use the paper's table, because it is the only source that maps IDs to glosses, flag
the conflict in the docs, check the per-sequence metadata files, and ask the authors. The paper also says signer 9
performed "olor" instead of "sucio", so those samples are a known source of label noise and I report it.

### Data and conversion

**Q6. Why convert 442,029 small text files into 3,996 `.npz` files instead of reading the text during training?**
Opening many small files is slow (file-system and antivirus overhead per file: reading all of them once took 1 h 24
min with 3 processes) and training reads every sequence many times (folds, seeds, epochs). Converting once gives arrays that load in milliseconds, with masks and
metadata in one place, in one format shared with the other datasets (`docs/data_contract.md`). We kept it resumable,
parallel and validated against an independent parser so the conversion itself cannot silently corrupt the data.

**Q7. The landmarks are normalized to [0, 1]. Why do we still need an aspect-ratio correction?**
Normalization divides x by the width and y by the height. With 1280 x 1024 frames, one unit of x is 1280 pixels and
one unit of y 1024 pixels, so a circle becomes an ellipse in normalized space. Angles, distances and rotations would
be wrong. Multiplying y by h / w puts both axes in units of the image width; then shoulder-based normalization gives
features that do not depend on the camera or the signer's position.

**Q8. How did you check that the "LEFT HAND" block really is the signer's left hand?**
With geometry instead of trust. The pose is anatomical: the left shoulder (pose 11) is on the image right in every
frame of camera 0, as expected for a signer facing a non-mirrored camera. Then I checked, for every frame, whether
the wrist of the LEFT HAND block is closer to the pose's left wrist (15) or right wrist (16), using only frames where
the two wrists are clearly apart. It is closer to the same side in 96.6-99.9% of frames (per task and camera), so
the blocks are anatomical and we must not swap them. The same check guards the webcam pipeline, where MediaPipe Tasks' handedness
labels follow a different convention.

**Q9. Your training landmarks come from MediaPipe Holistic (2021), your demo uses MediaPipe Tasks. Is that a problem?**
It is a domain shift, so I measured it. On 5 videos the geometry agrees closely (about 0.02 shoulder widths median
where both detect, no left/right swaps), but the detection pattern differs: the dominant hand is present in ~97% of
training frames and ~58% of Tasks frames, partly because Holistic outputs degenerate hands at rest. The fix is in
training (hand dropout, mask channel, scale augmentation) or, better, re-extracting the training videos with Tasks
so training and deployment match; the final answer is a direct test: train on one source, test on the other.

**Q10. What would you do if the counts did not match the paper?**
First make sure it is not my error (wrong folder, failed extraction, a bug in the parser): compare with the archive
listing and the paper's file totals. Then list exactly what differs (signer, sign, repetition), check whether the
paper explains it ("with some exceptions"), and decide per case: keep extra repetitions (more data) but report them;
note missing ones (some classes get fewer samples for that signer); flag known label noise (signer 9's sign_12) and
test its effect. Everything goes into the dataset card, so the paper's numbers can be reproduced and judged.

### MediaPipe and landmarks

**Q11. Why landmarks instead of raw video for sign recognition here?**
Small models (under 1M parameters) that train on a CPU and run in a browser, robustness to background and clothing,
and privacy (no face texture leaves the device). The trade-off is that landmark errors are unrecoverable and
non-manual cues are only partly captured; I measure detection rates to know how much is lost.

**Q12. What is the difference between MediaPipe's IMAGE and VIDEO running modes, and which do you use?**
IMAGE treats every frame independently; VIDEO needs increasing timestamps and tracks hands and body between frames,
which is faster and more stable. I use VIDEO for files and for the webcam, with a fresh landmarker per file so results
do not depend on processing order. On a gloved LSA64 clip, VIDEO mode found a hand in 31/31 frames versus 7/31 in
IMAGE mode.

**Q13. How do you make sure "left hand" means the signer's left hand?**
I do not trust the handedness label alone: it depends on whether the image is mirrored and is a per-crop guess. I
assign each detected hand to the nearest pose wrist (pose 15 = left, 16 = right), in aspect-corrected pixels, with a
one-to-one matching for two hands. The label is only a fallback when there is no pose, and I logged how often label
and pose agree (about 98% on non-mirrored video), which also showed that the documented "assumes mirrored" convention
did not hold for the current model.

**Q14. Why can't you compute distances directly on MediaPipe's normalized coordinates?**
x is divided by the width and y by the height, so on a non-square image one unit of x and one unit of y are
different lengths. I multiply by (w, h) first; otherwise nearest-neighbour decisions and shape features are distorted.

**Q15. LSA64 is 60 fps and LSU-DS 25 fps. How do you combine them?**
I resample LSA64 to 25 fps by nearest-timestamp frame selection (no interpolation), so motion per frame matches the
LSU-DS training data. I keep the original fps and frame count in the metadata. Temporal resampling to a fixed
length (T = 32) happens later in `features.py`, the same for both datasets.

### Features, models and training

**Q16. Why leave-one-signer-out instead of a random split?**
A random split puts repetitions of the same person in training and test, so the model can memorise individual styles
and the score overestimates performance for a new user. LOSO tests on an unseen person every time, which is the real
use case.

**Q17. How do you choose hyperparameters and the stopping epoch without touching the test signer?**
One training signer is held out as a validation signer; early stopping and the logistic-regression C use it. The test
signer is used once, at the end.

**Q18. What does "invariant to translation and scale" mean for your features, and how did you test it?**
Moving or resizing the whole signer in the image does not change the features. The tests shift, scale (and with
alignment rotate) raw landmarks and assert that the features are equal to 1e-4.

**Q19. Why separate hand shape from hand position?**
They vary independently: the same handshape can be produced at the chin or at the chest. Wrist-centred, palm-scaled
coordinates describe the shape regardless of where the hand is and how big it looks; the wrist position in body
coordinates describes the location.

**Q20. Why does label smoothing help on a small dataset?**
It stops the model from pushing logits to extreme values to fit every training example perfectly; this acts as a
regulariser and improves calibration.

**Q21. GRU vs. Transformer: what are the trade-offs here?**
The GRU processes steps sequentially and has a built-in notion of order; it is robust with little data. The
Transformer sees all steps at once through attention and needs positional embeddings; it can model long-range
relations but usually needs more data or regularisation. On a CPU both are small (under 1M parameters); the comparison
is an experiment (E1).

**Q22. What is the CLS token for?**
It is a learned input vector whose output summarises the whole sequence through attention; we classify from it instead
of averaging over time.

**Q23. What is the difference between augmentation and the robustness experiment?**
Augmentation changes the training data to make the model invariant to nuisances; the robustness experiment changes
only the test data to measure how performance degrades under webcam-like conditions.

**Q24. Why report macro-F1 and top-5 in addition to top-1?**
Macro-F1 weights every sign equally and exposes signs the model never gets right; top-5 reflects an interface that
offers a short list of candidates.

**Q25. How would you read a learning curve with wide confidence intervals?**
The variation between signer draws is large compared with the effect of adding signers, so conclusions about "how many
signers" are uncertain; more draws or test signers would narrow the intervals. A clearly rising mean at the largest k
still suggests that more signers would help.

### The real-time demo

**Q26. Your offline accuracy is high but the live demo is poor. What do you check first?**
Training/serving skew and domain shift. First make sure inference runs the identical preprocessing (same feature
code, same standardizer, same resampling) by feeding a recorded training sequence through the live path and
comparing outputs with the offline path. Then compare input statistics: landmark detection rates, feature
z-scores, sequence lengths. In this project the live landmark model (MediaPipe Tasks) misses the right hand far
more often than the dataset's landmarks, which the demo's domain check flags.

**Q27. What is the difference between latency and throughput, and how do you improve each on a CPU?**
Throughput is work per second (frames per second); latency is the delay for one item. Throughput improves with
parallelism (pose and hand models on different cores), smaller inputs and lighter models. Latency improves by not
queuing (always process the newest frame, drop stale ones), avoiding batching, and keeping the per-request work small.
Pipelining raises throughput but can add latency.

**Q28. Why not run the classifier on every frame with a sliding window?**
You can, but an isolated-sign classifier is trained on clips that contain exactly one complete sign. Windows that
cut a sign in half or contain no sign produce confident nonsense unless the model has a "no sign" class or the
system thresholds confidence and smooths predictions over time. Manual or fixed windows sidestep this for a demo; a
continuous system needs sign spotting (temporal segmentation) on top.

**Q29. How does a z-score domain check work and what are its limits?**
Compute statistics of the live input (detection rates, durations, standardized feature magnitudes), compute the
same statistics on the training set, and flag values with |z| = |value - mean| / std above a threshold such as 3.
It is cheap and interpretable. Limits: it looks at one statistic at a time (it misses shifts that only show up in
combinations), a tiny training std inflates z (hence a floor), and passing the check does not guarantee the
prediction is right.

**Q30. Why train a separate "final" model for the demo instead of using a cross-validation fold model?**
A fold model leaves one signer out to measure generalization, so it has seen fewer people. The final model uses all
signers except one validation signer for early stopping, so it should generalize at least as well. Its own
validation score is optimistic and is not an evaluation; the reported accuracy comes from the cross-validation
runs, which estimate how the same recipe performs on unseen signers.

### ONNX and the browser

**Q31. Why export to ONNX instead of running PyTorch in the browser?**
PyTorch does not run in browsers. ONNX is a framework-neutral graph format; onnxruntime-web executes it with
WebAssembly or the GPU. The exported file contains only inference (no autograd, no optimizer), it is small (3 MB for
our 0.7 M-parameter GRU), and the same file also runs in Python, C++ or on mobile.

**Q32. What is an opset, and what can go wrong with it?**
The version of the operator set the graph uses; it fixes each operator's semantics. If you export with an opset the
target runtime does not support, loading fails; if an operator is missing in a backend (e.g. GRU on WebGL), the
session cannot be created on that backend. Pin the opset, check the operator list of the exported graph, and test on
the runtime you deploy to.

**Q33. How did you verify that the browser computes the same thing as your training code?**
Three parity tests: PyTorch vs ONNX Runtime (max diff ~1e-6, tolerance 1e-4) on random and realistic inputs; the
TypeScript feature port vs the Python features on synthetic and real sequences (bit-identical, tolerance 1e-5) over
many feature configurations; and an end-to-end test of TS features plus onnxruntime-web vs Python features plus ONNX
Runtime (1.8e-7). The hand-assignment port is checked on 120 random cases.

**Q34. WASM, WebGL or WebGPU for onnxruntime-web: which and why?**
It depends on model size and operators. For a tiny sequence model called once per sign, WASM: full operator support
(including GRU), no GPU transfer overhead, 10-18 ms here. WebGPU pays off for large models with heavy matrix
multiplications; WebGL is legacy with limited coverage. Multi-threaded WASM needs cross-origin isolation headers,
which also complicate loading third-party resources, so we stayed single-threaded.

**Q35. What are the risks of a train/serve mismatch in this demo, and how do you reduce them?**
Different landmark extraction (version, delegate, colour vs grayscale, frame rate, mirroring), different feature code,
or a different standardization. We pin the same MediaPipe version and model files, process non-mirrored frames, port
the feature code with parity tests, bake the standardizer into the ONNX graph, and make the app refuse a model whose
feature channel names differ from what the TypeScript code computes. Remaining gaps (grayscale training frames vs a
colour webcam, GPU vs CPU landmarks) are documented as known limitations.

### Writing the paper and reporting results

**Q36. Why generate every number as a LaTeX macro instead of typing it into the paper?**
One source of truth: a script turns the result CSVs into macros, tables and figures, so a rerun updates everything
and nothing can be mistyped or left stale. Each number is traceable to CSV rows with a commit and config hash, and
unfinished experiments show up as [TBD] or [partial] instead of plausible-looking placeholders.

**Q37. What is a paired difference, and why use it to compare two models evaluated with LOSO?**
For each fold (test signer) I subtract model B's accuracy from model A's, then report the mean and confidence
interval of those differences. Both models struggle on the same hard signers, so pairing removes the shared
between-signer variation, which is much larger than the difference between the models. Comparing two means with their
own wide intervals would hide a consistent difference.

**Q38. Your learning curve uses 5 test signers, 2 random draws per point and one seed. Is that enough?**
It is a CPU budget compromise, and I say so in the paper. The confidence intervals show how precise each point is;
the nested signer subsets within a draw make neighbouring points comparable. If the intervals are too wide to decide
between, say, 5 and 7 signers, the honest answer is "more draws are needed", and the code can add draws or test
signers without rerunning what exists.

**Q39. How would you turn the learning curve into advice for a Deaf association planning a recording?**
Give the number of signers needed for a target accuracy on unseen signers, say whether more signers still help at
the largest k, and compare more signers with more repetitions at the same recording time. Then add the conditions: a
vocabulary of 23 isolated signs in a studio, so a larger vocabulary or real-world video needs more. Recruit for
variety (handedness, age of acquisition, signing speed), keep the raw video under consent so landmarks can be
re-extracted, and decide the vocabulary together with the community.

**Q40. What does a 95% confidence interval over 10 folds mean here, and what does it not mean?**
If we could repeat the study with new sets of 10 signers from the same population, intervals built this way would
contain the true mean accuracy about 95% of the time. It does not mean that 95% of new signers will score inside the
interval: that spread is described by the standard deviation over folds, which is much wider. And with only 10 signers
the t-interval relies on the fold results being roughly normal, so treat it as approximate.
