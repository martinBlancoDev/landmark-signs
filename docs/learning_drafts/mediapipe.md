# MediaPipe and landmarks: a beginner-friendly guide

This draft explains the ideas behind `src/mp_extract.py` and `scripts/extract_lsa64.py`. Numbers quoted here come from
logs the code produced (`logs/extract_lsa64.log`, the module docstring's measured checks); the paper must take its
numbers from `results/*.csv`.

---

## 1. What is a landmark?
A **landmark** (keypoint) is a named point on the body that a model finds in an image: "left wrist", "tip of the right
index finger". Instead of feeding millions of pixels to a sign classifier, we feed a few hundred numbers per frame:
the (x, y, z) of each landmark. That makes the classifier small (it can run in a browser), less sensitive to clothes,
background and lighting, and more private: the landmarks do not contain the signer's face texture or the room.

The price: anything the landmark model gets wrong (a missed hand, a swapped finger) is lost for good, and fine
details (facial expression, mouth shapes) are only partly captured.

## 2. MediaPipe Tasks: PoseLandmarker and HandLandmarker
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

## 3. Running modes: IMAGE, VIDEO, LIVE_STREAM
- **IMAGE**: each call is independent (`detect(image)`). No memory between calls; the detector runs every time.
- **VIDEO**: you pass frames in order with a timestamp in milliseconds (`detect_for_video(image, t_ms)`); timestamps
  must strictly increase. The task tracks hands and the body between frames. This is what we use for files and for
  the webcam demo (with a monotonic clock).
- **LIVE_STREAM**: asynchronous (`detect_async`), results arrive in a callback; frames may be dropped if the model is
  busy. Good for UIs that must never block; harder to reason about for research.

On LSA64, VIDEO mode mattered: on one two-handed clip the HandLandmarker found a hand in 31/31 frames in VIDEO mode but
in only 7/31 in IMAGE mode (the tracking keeps a hand that the palm detector alone misses).

## 4. Normalized coordinates
MediaPipe returns x divided by the image width and y divided by the image height, so (0, 0) is the top-left corner and
(1, 1) the bottom-right, whatever the resolution. Consequences:
- Resizing the frame (we shrink 1920x1080 to 960x540 for speed) does not change the coordinates' meaning.
- The units are **not square**: on a 16:9 image, 0.1 in x is 192 px but 0.1 in y is 108 px. Any distance must first
  be corrected with the aspect ratio (multiply x by w and y by h, or y by h/w). Our hand-to-wrist matching does this,
  and `features.py` does it with `meta.image_wh`. A unit test builds a case where skipping the correction picks the
  wrong wrist.
- **z** is a relative depth: for the pose it is roughly relative to the hips, for a hand relative to its wrist, in about
  the same scale as x. It is much noisier than x and y.

## 5. Handedness and mirroring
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

## 6. Frame-rate resampling
LSA64 is filmed at 59.94 fps and LSU-DS at 25 fps. A model trained on 25 fps sequences sees motion at a certain speed
per frame; feeding it 60 fps would make every sign look 2.4 times slower. So we **resample** to 25 fps by **frame
selection**: for each target time k/25 s we keep the source frame closest in time, index round(k x 59.94/25). No new
frames are invented (no interpolation), and when the source is already at or below 25 fps we keep every frame.
Skipped frames are still decoded (video codecs need them) but not converted or analysed, which saves time.

## 7. Gloves and domain shift
LSA64 signers wear fluorescent gloves, a different colour on each hand (magenta right, green left in the clips we
inspected). The hand model was trained on
bare hands, so this is a **domain shift**: on a 20-video sample in colour it found the green-gloved hand in few frames
(both hands visible in 36.8% of frames of two-handed signs). Feeding the same frames in **grayscale** removes the
unusual colour and keeps the shape: both-hands detection on two-handed signs rose to 74.7%, and the right hand in
one-handed signs from 87.2% to 96.7% (same 20 videos, `logs/extract_lsa64.log`). This is a dataset-specific
preprocessing choice, stored in each file's metadata; the webcam demo uses colour (no gloves).

## 8. Practical engineering notes
- **Determinism**: rerunning the 20-video sample gave bit-identical detection rates; one fresh landmarker per video
  keeps results independent of processing order.
- **CPU threads**: MediaPipe uses one CPU thread per model by default. Two threads per worker roughly halved the time
  per frame on this laptop (about 115 ms to 60 ms for pose + hands at 960x540); 3 workers x 2 threads use 6 of the 8
  logical CPUs.
- **Resumable batch jobs**: write each output atomically (temporary file, then rename), skip outputs that exist, pin
  the settings in a JSON file so a resumed run cannot silently mix settings.

---

## Interview questions and answers

**Q1. Why landmarks instead of raw video for sign recognition here?**
A. Small models (under 1M parameters) that train on a CPU and run in a browser, robustness to background and clothing,
and privacy (no face texture leaves the device). The trade-off is that landmark errors are unrecoverable and
non-manual cues are only partly captured; I measure detection rates to know how much is lost.

**Q2. What is the difference between MediaPipe's IMAGE and VIDEO running modes, and which do you use?**
A. IMAGE treats every frame independently; VIDEO needs increasing timestamps and tracks hands and body between frames,
which is faster and more stable. I use VIDEO for files and for the webcam, with a fresh landmarker per file so results
do not depend on processing order. On a gloved LSA64 clip, VIDEO mode found a hand in 31/31 frames versus 7/31 in
IMAGE mode.

**Q3. How do you make sure "left hand" means the signer's left hand?**
A. I do not trust the handedness label alone: it depends on whether the image is mirrored and is a per-crop guess. I
assign each detected hand to the nearest pose wrist (pose 15 = left, 16 = right), in aspect-corrected pixels, with a
one-to-one matching for two hands. The label is only a fallback when there is no pose, and I logged how often label
and pose agree (about 98% on non-mirrored video), which also showed that the documented "assumes mirrored" convention
did not hold for the current model.

**Q4. Why can't you compute distances directly on MediaPipe's normalized coordinates?**
A. x is divided by the width and y by the height, so on a non-square image one unit of x and one unit of y are
different lengths. I multiply by (w, h) first; otherwise nearest-neighbour decisions and shape features are distorted.

**Q5. LSA64 is 60 fps and LSU-DS 25 fps. How do you combine them?**
A. I resample LSA64 to 25 fps by nearest-timestamp frame selection (no interpolation), so motion per frame matches the
LSU-DS training data. I keep the original fps and frame count in the metadata. Temporal resampling to a fixed
length (T = 32) happens later in `features.py`, the same for both datasets.
