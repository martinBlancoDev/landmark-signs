# Browser demo (Sprint 4B)

> **Status: local only. Deployment (Vercel or anywhere else) is pending the user's decision.** Nothing has been
> deployed. No `.onnx` file is committed (`*.onnx` and `web/public/models/` are gitignored). A model trained on LSU-DS
> must never be shipped to a browser (`docs/lsu_license_notes.md`); `scripts/export_onnx.py --web` refuses LSU-DS
> checkpoints (tasks T1/T2). The intended public model is trained on LSA64, whose own license is ambiguous
> (CC BY-NC-SA 4.0 vs BY-NC-ND 4.0, `docs/lsa64_notes.md`), which is why even that one is not deployed yet.

The demo runs the whole recognition pipeline in the browser: webcam → MediaPipe landmarks → the same features as
training → the trained classifier → top-3 signs. Until the LSA64 model exists, it runs a **stand-in model trained
on synthetic trajectories** (`tests/synthetic.py`); its predictions are meaningless and the UI says so.

## Architecture

```
camera frame (never leaves the page)
  │  getUserMedia, 640x480 ideal; shown mirrored (selfie view), processed NON-mirrored like the training videos
  ▼
@mediapipe/tasks-vision 1.4.0 (same version as Python mediapipe 1.4.0)     web/src/landmarker.ts
  PoseLandmarker (pose_landmarker_full) + HandLandmarker (2 hands), VIDEO mode, confidences 0.5,
  .task files loaded at runtime from storage.googleapis.com (same URLs as src/mp_extract.py), GPU delegate
  ▼
anatomical hand assignment = port of mp_extract.dedupe_hands/assign_hands     web/src/hands.ts
  (pose wrists 15/16 first, handedness label "as_is" only without pose)
  ▼
capture: Space starts/stops, or Space starts a fixed 2 s window                web/src/capture.ts
  ▼
features = port of src/features.py compute_features (float64 inside, float32 out)   web/src/features.ts
  X [32, D] + frame mask [32]   (D = 223 for the default config)
  ▼
onnxruntime-web 1.31.1, WASM backend, 1 thread                                 web/src/classifier.ts
  graph = Standardizer + model + softmax (scripts/export_onnx.py); model.json sidecar = labels, config
  ▼
top-3 signs with probabilities, landmark FPS, MediaPipe ms/frame, feature ms, inference ms   web/src/main.ts
```

Files: `web/src/*.ts` (app), `web/test/*.test.ts` (vitest), `web/test/fixtures/*.json` (synthetic parity
fixtures, committed), `web/scripts/copy-wasm.mjs` (copies the MediaPipe WASM runtime from `node_modules` to
`public/mediapipe/` so it is served from the same origin, no CDN), `scripts/export_onnx.py`,
`scripts/make_parity_fixtures.py`, `tests/test_export_onnx.py`.

Dependencies (exact versions, `web/package.json`): runtime `@mediapipe/tasks-vision`, `onnxruntime-web`; dev
`vite`, `vitest`, `typescript`, `@types/node`. Python: `onnx`, `onnxruntime`, `onnxscript` (the `torch.onnx`
dynamo exporter needs it).

## Run it locally

```bash
# 1. a model for the dev server (gitignored): today the synthetic stand-in, later the LSA64 model (see below)
uv run python scripts/export_onnx.py --train-synthetic C:/data/exports/synthetic/synthetic_gru.pt
uv run python scripts/export_onnx.py C:/data/exports/synthetic/synthetic_gru.pt --name synthetic_gru --web

# 2. the app
cd web
npm install
npm run dev            # http://localhost:5173 ; "Start camera", then Space
npm test               # vitest: TS vs Python parity
npm run build          # tsc --noEmit + vite build -> web/dist (gitignored)
```

- Query parameters: `?delegate=cpu` (MediaPipe CPU instead of GPU; much slower here, see below),
  `?model=<url of a folder with model.json>`.
- "Or a local video file" runs the same pipeline on a video file opened from disk (object URL, nothing uploaded);
  useful for testing without a camera.
- In the console, `await lsDemo.bench()` returns the median MediaPipe time of 30 detections on the current frame.

## Export a model (and swap in the LSA64 model)

`scripts/export_onnx.py CHECKPOINT --name NAME [--web]` loads a checkpoint written by `src/train.py` or
`scripts/train_final.py` (`load_checkpoint`), wraps **Standardizer + model + softmax** in one graph and exports it
with `torch.onnx` (dynamo exporter, opset 18, fixed shapes, batch 1):

| | name | shape | content |
|---|---|---|---|
| input | `features` | float32 [1, 32, D] | raw output of `compute_features` / `computeFeatures` (not standardized) |
| input | `frame_mask` | float32 [1, 32] | 1 = valid frame |
| output | `logits`, `probs` | float32 [1, C] | `probs` = softmax(logits) |

It writes `C:/data/exports/<name>.onnx` + `<name>.json` (sidecar: feature config, `FEATURES_VERSION`, channel names,
standardizer mean/std/gate, labels with glosses from `configs/labels_<task>.yaml`, model hyper-parameters, checkpoint
SHA-256, library versions, git commit, parity results). `--web` also copies them to `web/public/models/model.onnx`
and `model.json`, which the app loads. The app refuses a sidecar whose channel names differ from what
`features.ts` computes for its config.

**Swap in the LSA64 model** (after `uv run python scripts/train_final.py --config configs/final_lsa64.yaml` has
written `C:/data/checkpoints/final/final_lsa64/gru_seed0.pt`): one command,

```bash
uv run python scripts/export_onnx.py C:/data/checkpoints/final/final_lsa64/gru_seed0.pt --name lsa64_gru --web
```

then reload the page. Optional, to re-check the full browser path with that model on real LSA64 sequences:

```bash
uv run python scripts/make_parity_fixtures.py --real C:/data/lsa64_npz --sidecar web/public/models/model.json
cd web && PARITY_FIXTURES_DIR=C:/data/parity_fixtures npm test     # PowerShell: $env:PARITY_FIXTURES_DIR="C:/data/parity_fixtures"; npm test
```

The export format was checked on a checkpoint written by `scripts/train_final.py` (the private LSU-DS T2 model, used
only as a format check: exported to a scratch folder and deleted; `--web` refused it as intended).

## Parity results

All numbers below were produced by the scripts/tests named in the first column on 2026-12-13.

| check | inputs | max abs diff | tolerance |
|---|---|---|---|
| ONNX Runtime CPU vs PyTorch, logits (`export_onnx.py`, synthetic GRU stand-in) | 32 random + 16 synthetic | 1.9e-6 (random), 1.2e-6 (synthetic) | 1e-4 |
| ONNX Runtime CPU vs PyTorch, probabilities | same | 5.4e-7, 3.6e-7; top-1 agreement 100% | 1e-4 |
| same, on a `train_final.py` checkpoint (format check) | same | logits 3.3e-6, probs 1.0e-6 | 1e-4 |
| `features.ts` vs `features.py` (`web/test/features.test.ts`) | 5 synthetic sequences, 14 feature configs | **0** (bit-identical float32) | 1e-5 |
| `features.ts` vs `features.py`, real LSA64 (`PARITY_FIXTURES_DIR`) | 5 sequences (13-57 frames), 5 configs each | **0** (bit-identical) | 1e-5 |
| `features.ts` → onnxruntime-web (WASM, Node) vs `features.py` → ONNX Runtime CPU (`web/test/model.test.ts`) | 5 real LSA64 sequences | 1.8e-7 (probabilities) | 1e-4 |
| `hands.ts` vs `mp_extract.dedupe_hands` + `assign_hands` (`web/test/hands.test.ts`) | 120 random cases (duplicates, no pose, both conventions) | identical outputs | exact |

The synthetic fixtures cover missing hands, a 6-frame pose gap, a hand that is never detected, a 21-point face
subset, a sequence shorter than T (upsampling), and the options `align_rotation`, `palm_scale="frame"`,
`max_gap_fill`, `hand_local=False`, `use_z`, `use_face`, `normalize=False`, `velocities=False`, `use_pose=False`, `T=16`.
The real fixtures are written to `C:/data/parity_fixtures` (outside the repo; the script refuses a path inside it)
and are never committed. Python test: `uv run pytest tests/test_export_onnx.py` (tiny GRU via the dynamo exporter,
tiny Transformer via the legacy exporter, sidecar, web copy, LSU-DS guard).

Why exactly 0 and not ~1e-7: `features.ts` reproduces the Python operations in the same order in float64 (including
numpy's `linspace` formula and `median` of an even count) and rounds to float32 once at the end, as `astype(float32)`
does. The 1e-5 tolerance is still what the test enforces.

## Measured in the browser

Measured with the production build (`vite preview`) and the dev server in Chrome 159 on this laptop (i5-1135G7,
Intel Iris Xe), with a 640x360 grayscale test clip made from three LSA64 videos (local file, not stored in the
repo), **while Windows Defender used about 2.5 cores and other experiments were running**: treat the numbers as
pessimistic. The webcam path was **not measured** (the automated browser has no camera).

| quantity | value |
|---|---|
| MediaPipe Pose (full) + Hand per frame, GPU delegate (`lsDemo.bench`, median of 30) | 72-75 ms |
| landmark FPS, GPU delegate (rolling 30 frames) | 11.5-12.8 |
| MediaPipe per frame, CPU delegate | ~930 ms (not usable; GPU is the default) |
| features of a 2 s window (21-28 frames) | 1.7-5.1 ms |
| ONNX inference, onnxruntime-web WASM, 1 thread | 10-18 ms (195 ms for the first run before a warm-up run was added at load; now done at load) |
| ONNX Runtime CPU in Python, same model, 1 thread | 2.4-3.1 ms median |

Bundle (`npm run build`): JS 249.7 kB (78.5 kB gzip), CSS 3.7 kB, onnxruntime-web WASM 14.8 MB (3.9 MB gzip),
MediaPipe WASM 14.8 MB (4.2 MB gzip) + its loader 337 kB, the stand-in `model.onnx` 3.0 MB; `web/dist` totals 32 MB.
At runtime the two `.task` models are fetched from Google's storage (pose_landmarker_full 9.4 MB, hand_landmarker
7.8 MB, sizes from `C:/data/mediapipe_models/models_info.json`).

## Privacy

- Video frames are processed inside the page (MediaPipe WASM/WebGL, ONNX Runtime WASM). No frame, landmark or
  prediction is sent anywhere; there is no analytics, no backend, no storage. The UI states this.
- Network requests: the app's own files, `model.json` / `model.onnx`, the MediaPipe WASM (same origin), and the two
  `.task` model files from `storage.googleapis.com` (a request to Google that reveals the visitor's IP, as for any
  CDN). To avoid it, the `.task` files could be self-hosted (`MODEL_URLS` in `web/src/landmarker.ts`).
- A video file opened with "Or a local video file" stays local (object URL).

## Known gaps between training and the browser

- **Colour:** LSA64 landmarks were extracted from **grayscale** frames (gloves, `docs/data_contract.md`); the webcam
  is processed in colour, like LSU-DS. Signers without gloves should be fine in colour, but it is a domain shift.
- **Frame rate:** training sequences were resampled to 25 fps; the browser processes every new frame it can
  (about 12 fps measured above). Both are resampled to T = 32 steps, so only temporal detail differs.
- **Delegate:** Python ran MediaPipe on CPU (XNNPACK); the browser uses the GPU delegate. Landmarks may differ
  slightly between the two; not measured.
- **Window:** the user decides the window (Space/2 s); training videos were cut around the sign. Like the Python
  demo, normalization statistics are computed inside the captured window.
- LSA64 signers are non-native and wore gloves (`docs/lsa64_notes.md`): the demo is illustrative, not an evaluation.

## Deployment (later, only if the user decides so)

Not done. If the user decides to publish the LSA64 demo:
1. Get an answer from the LSA64 authors on the license (SA vs ND) and on a public non-commercial demo model
   (`docs/lsa64_notes.md`). Never use an LSU-DS model.
2. Export the LSA64 model with `--web` (above), run `npm test` (with `PARITY_FIXTURES_DIR`) and `npm run build`.
3. Deploy `web/dist` as a static site (e.g. `npx vercel deploy web/dist`, or any static host). No server code and no
   special headers are needed (single-threaded WASM, so no COOP/COEP). HTTPS is required for camera access.
4. On the page and in the README: cite LSA64 (Ronchetti et al., CACIC 2016), state the weights' license
   (CC BY-NC-SA 4.0 if that is confirmed), non-commercial use only, and the limitations above.
