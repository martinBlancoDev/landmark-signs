# Modelling concepts (Sprints 2–3): a beginner-friendly guide

This draft explains every idea used in `src/features.py`, `src/augment.py`, `src/splits.py`, `src/models.py`,
`src/baselines.py` and `src/train.py`. It contains no results: every number in the paper must come from
`results/*.csv`.

---

## 1. From landmarks to features

### Normalization and invariance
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

### Hand-local features
Handshape is a core part of a sign, but in body coordinates the shape is mixed up with *where* the hand is. So for
each hand we split the information into two parts:
- **shape**: the 20 finger points minus the wrist (wrist-centred), divided by the **palm size** (distance wrist to
  middle-finger knuckle, MCP). This is the same for a big or small hand, near or far;
- **position**: the wrist in body coordinates (where the hand is relative to the shoulders).

We divide by the *median* palm size over the sequence (not per frame): when a hand points at the camera the 2D palm
looks short, and per-frame scaling would blow up the noise exactly then (`palm_scale: frame` is available as an
option).

### Pose and face subsets
We keep an upper-body subset of the 33 pose points (nose, eyes, ears, mouth corners, shoulders, elbows, wrists):
hips and legs are often outside the frame and say little about signs. The optional face subset (22 face-mesh points:
lips, eyebrows, eye corners and lids, nose tip, chin) captures non-manual markers such as raised eyebrows or mouth
shapes; it is expressed relative to the nose tip in units of the inter-ocular distance.

### Velocities
A sign is a movement. The **velocity** is the first difference x[t] − x[t−1] of every position channel. It tells the
model directly how fast and in which direction each point moves, which a model could also learn, but explicit
velocities make learning easier with little data. Velocities are zero when the part is missing at t or t−1.

### Missing detections and mask channels
MediaPipe sometimes loses a hand. We never put NaN in the features: missing values become 0, and a separate **mask
channel** per part (left hand, right hand, pose, face) says "this was detected" (1) or not (0). The model can then
tell "hand at the origin" apart from "no hand".

### Temporal resampling
Sequences have different lengths (a fast signer, a slow signer). Neural networks with batches like a fixed length,
so we **resample** every sequence to T = 32 frames with linear interpolation: frame k of the output takes the value
at time k·(n−1)/31 of the input, interpolating between the two nearest real frames. It is *mask-aware*: if both
neighbours are missing the output is missing; if one is missing we copy the other.

Side effect: resampling removes the overall speed of a sign. That is good for signer independence, but it means a
uniform "play 20% faster" augmentation does nothing; our speed augmentation therefore warps time *non-uniformly*.

### Standardization
Different channels have different ranges (positions vs. velocities). Before the network, each channel is z-scored
with the mean and standard deviation of the *training* set only (never the test signer: that would leak
information). Missing entries stay exactly 0. The statistics are stored in the checkpoint so the webcam demo applies
the same transformation.

---

## 2. Evaluation protocol

### LOSO: leave-one-signer-out
With 10 signers we train 10 models: each time one signer is the **test signer**, never seen in training. The final
score is the mean ± standard deviation over the 10 folds (and 3 random seeds).

Why it matters: each person signs a little differently (speed, size, handshape details). If repetitions of the same
signer appear in both training and test, a model can recognise *the person's version* of a sign, which inflates the
score and says nothing about a new user. Signer-independent evaluation measures what a real application faces: a
signer the model has never seen.

### Validation signer and early stopping
We must decide when to stop training and which hyperparameters to keep, without looking at the test signer. So one of
the 9 training signers is held out as the **validation signer** (chosen at random, deterministically from the seed).
After every epoch we measure accuracy on it; when it has not improved for `patience` epochs we stop and restore the
best weights (**early stopping**). This is the same 8/1/1 design as the published LSU-DS protocol.

### Learning curves with confidence intervals
A learning curve plots accuracy against the amount of training data, here the **number of training signers** k
(1, 2, 3, 5, 7, 9) and the number of repetitions per signer (1 or all). It answers "how many signers should we record?".
Because results vary with *which* signers are chosen, each point averages several random draws and test signers; a
**confidence interval** (e.g. 95%, from a t-interval or a bootstrap over the runs) shows how certain the mean is. If
the curve still rises at k = 9, more signers would help; if it is flat, more signers would add little.
Within one draw our training subsets are **nested** (the k = 1 signer is also in k = 2, ...), which reduces noise
between neighbouring points. The learning-curve runs use a fixed step budget instead of early stopping, because at
k = 9 no signer is left for validation.

---

## 3. Training

### Cross-entropy and label smoothing
The model outputs one score (logit) per class; softmax turns them into probabilities, and the cross-entropy loss is
−log(probability of the true class). **Label smoothing** (0.1) replaces the one-hot target (1 for the true class, 0
elsewhere) by 0.9 + 0.1/C for the true class and 0.1/C for the others. The model is no longer pushed to infinite
confidence, which reduces over-fitting on small datasets and gives better-calibrated probabilities.

### AdamW and the cosine schedule
**Adam** adapts the step size of every parameter using running averages of its gradient and squared gradient.
**AdamW** applies weight decay (shrinking weights towards 0, a regulariser) *separately* from the adaptive step,
which works better than adding an L2 term to the loss. We do not decay biases, normalization parameters and
embeddings.
The **learning-rate schedule** starts with a short linear **warm-up** (large steps on random weights can be
unstable), then follows a **cosine** curve from the base rate down to 1% of it: big steps early to learn fast,
small steps late to settle into a good minimum.

### Determinism
Seeds are fixed for Python, NumPy and PyTorch; the augmented copies of each sequence are drawn from a generator
seeded by (seed, file, copy index), so a run gives the same numbers when repeated.

---

## 4. Models (both under 1M parameters)

### 1D-CNN
A 1D convolution slides a small filter (here 5 frames wide) along time and computes a weighted sum of the features
in that window, at every time step. It detects short local motion patterns (a flick, a tap) wherever they occur.
We stack two convolution blocks with residual connections, then max-pool over time by 2 (32 → 16 steps), which
halves the cost of the recurrent part on the CPU.

### GRU and BiGRU
A recurrent network reads the sequence step by step and keeps a hidden state, a summary of what it has seen so far.
A **GRU** (gated recurrent unit) has two gates: the *update gate* decides how much of the old state to keep and the
*reset gate* decides how much of it to use when computing the new candidate. Gates let it remember information over
many steps without the vanishing-gradient problem of a plain RNN.
A **bidirectional** GRU runs one GRU forwards and one backwards and concatenates them, so every time step knows both
the past and the future of the sign (fine for isolated signs, where the whole clip is available). We pool the
outputs over time (masked mean and max) and classify with a linear layer.

### Transformer encoder, CLS token and positional embeddings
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

---

## 5. Augmentation vs. test-time degradation
**Augmentation** happens during *training*: random rotation (±15°), x/y scaling (±10%), non-uniform time warping
(speeds 0.8–1.2), dropping a hand in random frames, and small Gaussian jitter. It shows the model plausible
variations so it learns to ignore them. It is applied to the raw landmarks *before* feature computation, so features
stay consistent. Horizontal mirroring (with a left/right swap) is only an ablation: it would turn a right-handed sign
into a left-handed one, which changes its meaning for the dominant-hand convention.

**Test-time degradation** (E3) happens during *evaluation* only: we take a model trained normally and feed it test
sequences that we deliberately damaged in webcam-like ways (lower frame rate by dropping frames, missing hands in
10–30% of frames, jitter of 1–2% of the shoulder width). It measures robustness; it does not change the model.

### Extractor shift
The landmarks shipped with LSU-DS come from an older MediaPipe (Holistic); the webcam demo uses the newer MediaPipe
Tasks, which (Sprint 1) finds the dominant hand in far fewer frames. A model can be robust to *simulated* noise and
still fail on landmarks from a *different extractor*. So E3/E5 also test on the same recordings re-extracted with
MediaPipe Tasks (`tasks_clean`), compared with the provided landmarks of exactly the same sequences
(`provided_matched`), and E5 trains one variant with strong, bursty hand dropout (each hand missing in about half
of the frames, in runs of ~0.2 s) to see whether training with missing hands closes that gap.

---

## 6. Pretraining and fine-tuning (E7)
**Transfer learning**: first train the model on a larger related dataset (LSA64, 64 Argentinian signs), then
**fine-tune** it on the small target dataset (LSU-DS). Every layer except the last one (the classification head,
whose size depends on the number of classes) starts from the pretrained weights, so the model begins with useful
motion and handshape detectors instead of random ones. The question is whether this helps when only 1–3 training
signers are available; we compare fine-tuned and from-scratch models under exactly the same learning-curve protocol
and step budget.

---

## 7. Metrics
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

---

## 8. Baselines

### Logistic regression on summary statistics
Ignore time order: for every feature channel compute the mean, standard deviation, minimum and maximum over the
sequence, giving one fixed-length vector per sequence. A **logistic regression** learns one weight vector per class
and predicts the class with the highest weighted sum (softmax). It is fast, has no notion of order and tells us how
much of the task is solvable from "which poses and ranges occur" alone. Its regularization strength C is chosen on
the validation signer.

### DTW and kNN
**k-nearest neighbours (kNN)** classifies a test sequence by the labels of the most similar training sequences; with
k = 1 it copies the label of the single closest one. It needs a distance between sequences, and two performances of
a sign are rarely aligned in time. **Dynamic time warping (DTW)** finds the best monotone alignment between the
frames of two sequences (dynamic programming over a T×T cost table) and returns the total cost along it. The
**Sakoe–Chiba band** only allows alignments within ±10% of the diagonal: faster, and it forbids absurd warps. Our DTW
compares the standardized hand features (hand shape + wrist position).

---

## 9. Interview questions and answers

1. **Why leave-one-signer-out instead of a random split?** A random split puts repetitions of the same person in
   training and test, so the model can memorise individual styles and the score overestimates performance for a new
   user. LOSO tests on an unseen person every time, which is the real use case.
2. **How do you choose hyperparameters and the stopping epoch without touching the test signer?** One training signer
   is held out as a validation signer; early stopping and the logistic-regression C use it. The test signer is used
   once, at the end.
3. **What does "invariant to translation and scale" mean for your features, and how did you test it?** Moving or
   resizing the whole signer in the image does not change the features. The tests shift, scale (and with alignment
   rotate) raw landmarks and assert that the features are equal to 1e-4.
4. **Why separate hand shape from hand position?** They vary independently: the same handshape can be produced at the
   chin or at the chest. Wrist-centred, palm-scaled coordinates describe the shape regardless of where the hand is
   and how big it looks; the wrist position in body coordinates describes the location.
5. **Why does label smoothing help on a small dataset?** It stops the model from pushing logits to extreme values to
   fit every training example perfectly; this acts as a regulariser and improves calibration.
6. **GRU vs. Transformer: what are the trade-offs here?** The GRU processes steps sequentially and has a built-in
   notion of order; it is robust with little data. The Transformer sees all steps at once through attention and
   needs positional embeddings; it can model long-range relations but usually needs more data or regularisation. On
   a CPU both are small (under 1M parameters); the comparison is an experiment (E1).
7. **What is the CLS token for?** It is a learned input vector whose output summarises the whole sequence through
   attention; we classify from it instead of averaging over time.
8. **What is the difference between augmentation and the robustness experiment?** Augmentation changes the training
   data to make the model invariant to nuisances; the robustness experiment changes only the test data to measure how
   performance degrades under webcam-like conditions.
9. **Why report macro-F1 and top-5 in addition to top-1?** Macro-F1 weights every sign equally and exposes signs the
   model never gets right; top-5 reflects an interface that offers a short list of candidates.
10. **How would you read a learning curve with wide confidence intervals?** The variation between signer draws is
    large compared with the effect of adding signers, so conclusions about "how many signers" are uncertain; more draws
    or test signers would narrow the intervals. A clearly rising mean at the largest k still suggests that more
    signers would help.
