"""Tests for scripts/export_onnx.py: graph = standardizer + model + softmax, PyTorch vs ONNX Runtime parity,
sidecar contents, the web copy and the LSU-DS guard. Tiny models trained on synthetic data only (no real data)."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest
import torch

from landmark_signs.features import FeatureConfig, Standardizer, feature_layout
from landmark_signs.models import build_model
from landmark_signs.paths import REPO_ROOT

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

_spec = importlib.util.spec_from_file_location("export_onnx", REPO_ROOT / "scripts" / "export_onnx.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

TINY = {
    "gru": {"d": 16, "conv_layers": 1, "gru_hidden": 16, "gru_layers": 1},
    "transformer": {"d": 16, "layers": 1, "heads": 2, "ff": 32},
}


@pytest.fixture(scope="module")
def tiny_ckpts(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    return {kind: ex.train_synthetic_checkpoint(d / f"{kind}.pt", kind, n_classes=3, n_signers=3, n_reps=1, epochs=1,
                                                model_overrides=TINY[kind])
            for kind in ("gru", "transformer")}


def test_wrapper_equals_numpy_standardizer_then_model():
    cfg = FeatureConfig()
    layout = feature_layout(cfg)
    rng = np.random.default_rng(0)
    Xfit = rng.normal(1.0, 3.0, (20, cfg.T, layout.dim)).astype(np.float32)
    for ch in layout.mask_channels.values():
        Xfit[..., ch] = rng.random((20, cfg.T)) < 0.7
    std = Standardizer.fit(Xfit, layout)
    torch.manual_seed(0)
    model = build_model({"type": "gru", **TINY["gru"]}, layout.dim, 5, cfg.T).eval()
    X, M = ex.random_inputs(6, cfg.T, layout.dim, layout, seed=1)
    ref_l, ref_p = ex.reference_outputs(model, std, X, M)
    with torch.inference_mode():
        lg, pr = ex.ExportWrapper(model, std).eval()(torch.from_numpy(X), torch.from_numpy(M.astype(np.float32)))
    np.testing.assert_allclose(lg.numpy(), ref_l, atol=1e-5)
    np.testing.assert_allclose(pr.numpy(), ref_p, atol=1e-6)
    np.testing.assert_allclose(pr.numpy().sum(1), 1.0, atol=1e-5)


@pytest.mark.parametrize("kind,exporter", [("gru", "dynamo"), ("transformer", "legacy")])
def test_export_parity_and_sidecar(tiny_ckpts, tmp_path, monkeypatch, kind, exporter):
    web_dir = tmp_path / "web_models"
    monkeypatch.setattr(ex, "WEB_MODELS_DIR", web_dir)  # never touch the real web/public/models in tests
    side = ex.export_checkpoint(tiny_ckpts[kind], f"tiny_{kind}", tmp_path / "out", web=True, exporter=exporter,
                                n_random=4, n_synthetic=4)
    par = side["parity"]
    assert par["passed"]
    for name in ("random", "synthetic"):
        assert par[name]["max_abs_diff_logits"] < 1e-4 and par[name]["max_abs_diff_probs"] < 1e-4
        assert par[name]["top1_agreement"] == 1.0

    cfg = FeatureConfig.from_dict(side["feature_config"])
    D = feature_layout(cfg).dim
    assert side["feature_dim"] == D and len(side["feature_names"]) == D
    assert side["inputs"] == {"features": [1, cfg.T, D], "frame_mask": [1, cfg.T]}
    assert [r["name"] for r in side["labels"]] == [ex.synthetic_label(c) for c in range(3)]
    assert side["versions"]["opset"] >= 17 and side["standardizer_in_graph"]

    m = onnx.load(str(tmp_path / "out" / f"tiny_{kind}.onnx"))
    assert max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) >= 17
    sess = ort.InferenceSession(str(tmp_path / "out" / f"tiny_{kind}.onnx"), providers=["CPUExecutionProvider"])
    assert [(i.name, i.shape) for i in sess.get_inputs()] == [("features", [1, cfg.T, D]), ("frame_mask", [1, cfg.T])]
    assert [o.name for o in sess.get_outputs()] == ["logits", "probs"]

    web_side = json.loads((web_dir / "model.json").read_text(encoding="utf-8"))
    assert web_side["model_file"] == "model.onnx" and (web_dir / "model.onnx").exists()
    assert web_side["export_name"] == f"tiny_{kind}"


def test_web_export_refuses_lsu_ds_models(tiny_ckpts, tmp_path, monkeypatch):
    ck = torch.load(tiny_ckpts["gru"], map_location="cpu", weights_only=True)
    ck["task"] = "T2"  # an LSU-DS task
    path = tmp_path / "lsu.pt"
    torch.save(ck, path)
    monkeypatch.setattr(ex, "WEB_MODELS_DIR", tmp_path / "web_models")
    with pytest.raises(ValueError, match="LSU-DS"):
        ex.export_checkpoint(path, "lsu", tmp_path / "out", web=True)
    assert not (tmp_path / "web_models").exists() and not (tmp_path / "out").exists()


def test_label_records_use_label_table():
    recs = ex.label_records({"task": "LSA64", "labels": ["Opaco", "Rojo"]}, 2)
    assert recs[0] == {"idx": 0, "name": "Opaco", "label": "001", "gloss": "Opaco", "gloss_en": "Opaque"}
    assert recs[1]["gloss_en"] == "Red"
