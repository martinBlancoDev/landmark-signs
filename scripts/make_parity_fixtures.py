"""Write parity fixtures for the TypeScript port of the feature pipeline (web/src/features.ts, web/src/hands.ts).

    uv run python scripts/make_parity_fixtures.py                      # 5 SYNTHETIC sequences -> web/test/fixtures/
    uv run python scripts/make_parity_fixtures.py --real C:/data/lsa64_npz --real-out C:/data/parity_fixtures
    cd web && PARITY_FIXTURES_DIR=C:/data/parity_fixtures npm test     # TS vs Python on the real sequences

Committed fixtures are synthetic only (tests/synthetic.py), so they contain no dataset data. Fixtures built from real
landmarks (--real) are derived data: they are written outside the repo (the script refuses a path inside it) and are
never committed. Each fixture holds one contract-format sequence (docs/data_contract.md) and, for several feature
configurations ("cases"), the Python output of `compute_features` (X [T, D] float32, frame_mask [T]) and the channel
names. Arrays are stored as little-endian base64 (`{"dtype", "shape", "b64"}`), so the TS test reads bit-identical
float32 inputs. The first case of every fixture is the demo configuration: configs/base.yaml `features`, or the
`feature_config` of an exported model's sidecar given with --sidecar.

`hand_assignment.json` holds random hand/pose configurations and the output of `mp_extract.dedupe_hands` +
`mp_extract.assign_hands` (the wrist-based anatomical hand assignment) for the TS port of that logic.

With --sidecar and --real, the script also stores the probabilities of the exported ONNX model (ONNX Runtime CPU on
the Python features) in each real fixture, so the TS test can check the whole browser path (features.ts ->
onnxruntime-web) against Python.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landmark_signs import mp_extract as mpx
from landmark_signs.data import load_sequence
from landmark_signs.features import FACE_SUBSET_IDX, FEATURES_VERSION, FeatureConfig, compute_features, feature_layout
from landmark_signs.paths import REPO_ROOT
from landmark_signs.train import load_config

sys.path.insert(0, str(REPO_ROOT / "tests"))
import synthetic  # noqa: E402  (tests/synthetic.py)

FIXTURES_DIR = REPO_ROOT / "web" / "test" / "fixtures"


# ------------------------------------------------------------------------------------------------------- encoding
def enc(a: np.ndarray, dtype: str = "float32") -> dict[str, Any]:
    a = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def mask_list(m: np.ndarray) -> list[int]:
    return [int(v) for v in np.asarray(m, dtype=bool)]


def demo_config(sidecar: Path | None) -> dict[str, Any]:
    if sidecar is not None:
        return dict(json.loads(sidecar.read_text(encoding="utf-8"))["feature_config"])
    return FeatureConfig.from_dict(load_config(REPO_ROOT / "configs" / "base.yaml")["features"]).to_dict()


def fixture(name: str, source: str, seq: dict[str, Any], configs: list[dict[str, Any]]) -> dict[str, Any]:
    cases = []
    for cfg_d in configs:
        cfg = FeatureConfig.from_dict(cfg_d)
        X, M = compute_features(seq, cfg)
        cases.append({"config": cfg.to_dict(), "feature_names": feature_layout(cfg).names, "X": enc(X),
                      "frame_mask": mask_list(M)})
    meta = seq["meta"]
    return {
        "name": name, "source": source, "n_frames": int(seq["pose"].shape[0]),
        "image_wh": [float(v) for v in meta["image_wh"]], "fps": float(meta.get("fps", 25.0)),
        "pose": enc(seq["pose"]), "left": enc(seq["left"]), "right": enc(seq["right"]), "face": enc(seq["face"]),
        **{f"{p}_mask": mask_list(seq[f"{p}_mask"]) for p in ("pose", "left", "right", "face")},
        "cases": cases,
        "generator": {"script": "scripts/make_parity_fixtures.py", "features_version": FEATURES_VERSION,
                      "numpy": np.__version__},
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ synthetic data
def synthetic_sequences() -> list[tuple[str, str, dict[str, Any], list[dict[str, Any]]]]:
    """5 synthetic sequences covering missing hands, pose gaps, a face subset, upsampling, and config variants."""
    out = []

    def seq_of(signer, c, camera=0, with_face=False, p_miss=0.03, seed=0, max_len=40):
        rng = np.random.default_rng([seed, signer, c, camera, 99])
        s = synthetic.synth_sequence(rng, signer, c, camera, with_face, p_miss)
        n = min(int(s["pose"].shape[0]), max_len)
        s = {k: np.asarray(v)[:n] for k, v in s.items()}
        s["meta"] = {"image_wh": list(synthetic.IMAGE_WH), "fps": 25.0}
        return s

    s1 = seq_of(1, 0)
    out.append(("synthetic_01", "one-handed circle, 3% missing hands", s1,
                [{"align_rotation": True}]))
    s2 = seq_of(2, 3, camera=1, p_miss=0.25)
    out.append(("synthetic_02", "two-handed, camera 1, 25% missing hands", s2,
                [{"palm_scale": "frame", "max_gap_fill": 3}]))
    s3 = seq_of(3, 5, with_face=True, p_miss=0.1)
    s3["face"] = s3["face"][:, list(FACE_SUBSET_IDX)]  # reduced face subset (accepted by features.face_subset)
    s3["face_mask"][5:9] = False
    s3["face"][5:9] = 0
    out.append(("synthetic_03", "two-handed with a face subset (21 points), face gap", s3,
                [{"use_face": True, "use_z": True}, {"use_face": True, "align_rotation": True, "max_gap_fill": 2}]))
    s4 = seq_of(4, 6, camera=2, p_miss=0.05)
    s4["pose_mask"][10:16] = False      # pose lost for 6 frames
    s4["pose"][10:16] = 0
    s4["left_mask"][:] = False          # left hand never detected
    s4["left"][:] = 0
    out.append(("synthetic_04", "pose gap, left hand never detected", s4,
                [{"hand_local": False, "velocities": False}, {"max_gap_fill": 8}]))
    s5 = seq_of(5, 9, p_miss=0.15, max_len=20)  # shorter than T = 32: upsampling
    out.append(("synthetic_05", "20 frames (< T, upsampled), 15% missing hands", s5,
                [{"normalize": False}, {"T": 16, "use_pose": False, "align_rotation": True},
                 {"palm_scale": "frame", "use_z": True}]))
    return out


def hand_assignment_cases(n: int = 120, seed: int = 0) -> list[dict[str, Any]]:
    """Random detections -> expected dedupe_hands + assign_hands output (as frame_from_results applies them)."""
    rng = np.random.default_rng(seed)
    tmpl = rng.normal(0, 1, (21, 2))
    tmpl[0] = 0
    cases = []
    for i in range(n):
        image_wh = [float(rng.choice([640, 1280, 960])), float(rng.choice([480, 720, 1080]))]
        n_hands = int(rng.choice([0, 1, 2, 2, 2]))
        hands = []
        for _ in range(n_hands):
            w = rng.uniform(0.1, 0.9, 2)
            hands.append(w + tmpl * rng.uniform(0.02, 0.06))
        if n_hands == 2 and rng.random() < 0.25:  # duplicate detection of the same hand (some below the threshold)
            hands[1] = hands[0] + rng.normal(0, rng.choice([0.005, 0.02, 0.04]), (21, 2))
        hands_a = np.round(np.array(hands, dtype=np.float64).reshape(n_hands, 21, 2), 5)
        labels = [str(rng.choice(["Left", "Right"])) for _ in range(n_hands)]
        scores = [float(np.round(rng.uniform(0.5, 1.0), 4)) for _ in range(n_hands)]
        pose_wrists = None if rng.random() < 0.3 else np.round(rng.uniform(0.1, 0.9, (2, 2)), 5)
        convention = "as_is" if rng.random() < 0.8 else "mirrored"
        keep = mpx.dedupe_hands(hands_a, scores, image_wh) if n_hands else []
        kh = hands_a[keep] if n_hands else hands_a
        mapping, method = mpx.assign_hands(kh[:, 0, :2] if len(keep) else np.zeros((0, 2)),
                                           [labels[k] for k in keep], [scores[k] for k in keep],
                                           pose_wrists, image_wh, convention)
        cases.append({
            "hands": hands_a.tolist(), "labels": labels, "scores": scores,
            "pose_wrists": None if pose_wrists is None else pose_wrists.tolist(), "image_wh": image_wh,
            "convention": convention,
            "expected": {"keep": [int(k) for k in keep], "mapping": {k: int(v) for k, v in mapping.items()},
                         "method": method},
        })
    return cases


# ----------------------------------------------------------------------------------------------------- real data
def pick_real(index: pd.DataFrame, n: int) -> pd.DataFrame:
    """n rows spread over the (sorted) index: different signers/signs, deterministic."""
    df = index.sort_values("path").reset_index(drop=True)
    pos = np.unique(np.linspace(0, len(df) - 1, n).round().astype(int))
    return df.iloc[pos]


def onnx_probs(sidecar: Path, X: np.ndarray, M: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    side = json.loads(sidecar.read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(sidecar.parent / side["model_file"]), providers=["CPUExecutionProvider"])
    return sess.run(["probs"], {"features": X[None].astype(np.float32),
                                "frame_mask": M[None].astype(np.float32)})[0][0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(FIXTURES_DIR), help="synthetic fixtures directory (committed)")
    ap.add_argument("--sidecar", default=None, help="exported model sidecar (.json): its feature config is case 0")
    ap.add_argument("--real", default=None, help="contract .npz root with index.csv (e.g. C:/data/lsa64_npz)")
    ap.add_argument("--real-out", default="C:/data/parity_fixtures", help="where real fixtures go (outside the repo)")
    ap.add_argument("--n-real", type=int, default=5)
    a = ap.parse_args(argv)
    sidecar = Path(a.sidecar) if a.sidecar else None
    demo = demo_config(sidecar)

    out = Path(a.out)
    for name, desc, seq, variants in synthetic_sequences():
        configs = [demo] + [{**demo, **v} for v in variants]
        write_json(out / f"{name}.json", fixture(name, f"synthetic (tests/synthetic.py): {desc}", seq, configs))
    cases = hand_assignment_cases()
    write_json(out / "hand_assignment.json", {"source": "random (scripts/make_parity_fixtures.py)",
                                              "dup_thresh": mpx.DUP_THRESH, "cases": cases})
    print(f"wrote 5 synthetic fixtures + hand_assignment.json ({len(cases)} cases) to {out}")

    if a.real:
        real_out = Path(a.real_out).resolve()
        if real_out == REPO_ROOT.resolve() or REPO_ROOT.resolve() in real_out.parents:
            ap.error("--real-out must be outside the repository (real landmarks are never committed)")
        root = Path(a.real)
        index = pd.read_csv(root / "index.csv")
        variants = [{}, {"align_rotation": True}, {"palm_scale": "frame", "max_gap_fill": 3},
                    {"hand_local": False, "use_z": True}, {"normalize": False}]
        for _, row in pick_real(index, a.n_real).iterrows():
            seq = load_sequence(root / row["path"])
            name = Path(str(row["path"])).stem
            configs = [{**demo, **v} for v in variants]
            fx = fixture(name, f"real ({root.name}/{row['path']}); local only, never commit", seq, configs)
            if sidecar is not None:
                X, M = compute_features(seq, FeatureConfig.from_dict(demo))
                fx["model"] = {"sidecar": sidecar.name, "probs": [float(p) for p in onnx_probs(sidecar, X, M)]}
            write_json(real_out / f"{name}.json", fx)
            print(f"  real fixture {real_out / (name + '.json')} ({fx['n_frames']} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
