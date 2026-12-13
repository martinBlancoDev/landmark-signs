# Real-time demo: a beginner-friendly guide

This draft explains the ideas behind the local webcam demo (`scripts/demo_webcam.py`, `src/live.py`) and the final
demo model (`scripts/train_final.py`). Measured numbers for this project live in `docs/demo.md` (taken from
`logs/demo_webcam.log` and `logs/final_lsu_t2.log`); this file only explains concepts.

---

## 1. The real-time inference loop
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

## 2. Windows: Space toggle, fixed windows, sliding windows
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

## 3. Latency vs. throughput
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

## 4. Domain shift and a z-score check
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

## 5. Why training and inference must share the feature code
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

## 6. A "final" model vs. evaluation models
The LOSO experiments train one model per held-out signer to *measure* accuracy on unseen people. For a demo we want
one model that has seen as many people as possible, so `train_final.py` trains on all signers except one
validation signer, used only to decide when to stop training (early stopping). Its validation accuracy is
optimistic (the stopping point was chosen on it) and it has no test signer, so it is never reported as a result;
the paper's numbers come from the LOSO runs.

---

## Interview questions and answers

**Q1. Your offline accuracy is high but the live demo is poor. What do you check first?**
Training/serving skew and domain shift. First make sure inference runs the identical preprocessing (same feature
code, same standardizer, same resampling) by feeding a recorded training sequence through the live path and
comparing outputs with the offline path. Then compare input statistics: landmark detection rates, feature
z-scores, sequence lengths. In this project the live landmark model (MediaPipe Tasks) misses the right hand far
more often than the dataset's landmarks, which the demo's domain check flags.

**Q2. What is the difference between latency and throughput, and how do you improve each on a CPU?**
Throughput is work per second (frames per second); latency is the delay for one item. Throughput improves with
parallelism (pose and hand models on different cores), smaller inputs and lighter models. Latency improves by not
queuing (always process the newest frame, drop stale ones), avoiding batching, and keeping the per-request work small.
Pipelining raises throughput but can add latency.

**Q3. Why not run the classifier on every frame with a sliding window?**
You can, but an isolated-sign classifier is trained on clips that contain exactly one complete sign. Windows that
cut a sign in half or contain no sign produce confident nonsense unless the model has a "no sign" class or the
system thresholds confidence and smooths predictions over time. Manual or fixed windows sidestep this for a demo; a
continuous system needs sign spotting (temporal segmentation) on top.

**Q4. How does a z-score domain check work and what are its limits?**
Compute statistics of the live input (detection rates, durations, standardized feature magnitudes), compute the
same statistics on the training set, and flag values with |z| = |value - mean| / std above a threshold such as 3.
It is cheap and interpretable. Limits: it looks at one statistic at a time (it misses shifts that only show up in
combinations), a tiny training std inflates z (hence a floor), and passing the check does not guarantee the
prediction is right.

**Q5. Why train a separate "final" model for the demo instead of using a cross-validation fold model?**
A fold model leaves one signer out to measure generalization, so it has seen fewer people. The final model uses all
signers except one validation signer for early stopping, so it should generalize at least as well. Its own
validation score is optimistic and is not an evaluation; the reported accuracy comes from the cross-validation
runs, which estimate how the same recipe performs on unseen signers.
