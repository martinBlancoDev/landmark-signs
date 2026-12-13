# ONNX and the browser demo: a beginner-friendly guide

This draft explains the ideas behind `scripts/export_onnx.py`, `scripts/make_parity_fixtures.py` and the web app in
`web/`. Measured numbers are in `docs/browser_demo.md` (they come from the scripts' output and the tests).

---

## 1. What is ONNX?
**ONNX** (Open Neural Network Exchange) is a file format for trained models. An `.onnx` file stores a **graph**:
nodes are operators (`MatMul`, `Conv`, `GRU`, `Softmax`, ...), edges are tensors, and the trained weights are stored
inside as constant tensors ("initializers"). Because the format is framework-neutral, a model trained in PyTorch can
run in other **runtimes**: ONNX Runtime in Python or C++, onnxruntime-web in a browser, on phones, and so on, without
PyTorch installed.

Training code stays in PyTorch; ONNX is only the **deployment artifact**. The checkpoint (`.pt`) is still the source
of truth: we can always re-export.

## 2. Opsets
Operators change over time (new inputs, new attributes, new operators such as `LayerNormalization`, added in
**opset 17**). An **opset version** pins the meaning of every operator in the file. The exporter writes the graph for
a target opset; a runtime supports opsets up to some version. We export with opset 18 (the default of the current
exporter) and require at least 17 because our models use LayerNorm.

## 3. How PyTorch exports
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

## 4. onnxruntime-web and its backends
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

## 5. Numerical parity testing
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

## 6. MediaPipe in the browser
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

## 7. Privacy by design
Running everything client-side means the video never leaves the device: no server receives frames, landmarks or
predictions. The only downloads are the app, the model files and the MediaPipe runtime. This is also why licenses
matter for a browser demo: shipping a model to the browser *is* distributing the weights to every visitor.

## Interview questions and answers

**Q1. Why export to ONNX instead of running PyTorch in the browser?**
PyTorch does not run in browsers. ONNX is a framework-neutral graph format; onnxruntime-web executes it with
WebAssembly or the GPU. The exported file contains only inference (no autograd, no optimizer), it is small (3 MB for
our 0.7 M-parameter GRU), and the same file also runs in Python, C++ or on mobile.

**Q2. What is an opset, and what can go wrong with it?**
The version of the operator set the graph uses; it fixes each operator's semantics. If you export with an opset the
target runtime does not support, loading fails; if an operator is missing in a backend (e.g. GRU on WebGL), the
session cannot be created on that backend. Pin the opset, check the operator list of the exported graph, and test on
the runtime you deploy to.

**Q3. How did you verify that the browser computes the same thing as your training code?**
Three parity tests: PyTorch vs ONNX Runtime (max diff ~1e-6, tolerance 1e-4) on random and realistic inputs; the
TypeScript feature port vs the Python features on synthetic and real sequences (bit-identical, tolerance 1e-5) over
many feature configurations; and an end-to-end test of TS features plus onnxruntime-web vs Python features plus ONNX
Runtime (1.8e-7). The hand-assignment port is checked on 120 random cases.

**Q4. WASM, WebGL or WebGPU for onnxruntime-web: which and why?**
It depends on model size and operators. For a tiny sequence model called once per sign, WASM: full operator support
(including GRU), no GPU transfer overhead, 10-18 ms here. WebGPU pays off for large models with heavy matrix
multiplications; WebGL is legacy with limited coverage. Multi-threaded WASM needs cross-origin isolation headers,
which also complicate loading third-party resources, so we stayed single-threaded.

**Q5. What are the risks of a train/serve mismatch in this demo, and how do you reduce them?**
Different landmark extraction (version, delegate, colour vs grayscale, frame rate, mirroring), different feature code,
or a different standardization. We pin the same MediaPipe version and model files, process non-mirrored frames, port
the feature code with parity tests, bake the standardizer into the ONNX graph, and make the app refuse a model whose
feature channel names differ from what the TypeScript code computes. Remaining gaps (grayscale training frames vs a
colour webcam, GPU vs CPU landmarks) are documented as known limitations.
