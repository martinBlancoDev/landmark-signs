"""Shared fixtures: a small synthetic contract-format dataset and configs that write only to tmp dirs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import IMAGE_WH, make_dataset, synth_sequence  # noqa: E402

from landmark_signs.paths import REPO_ROOT  # noqa: E402


def contract_seq(signer: int = 1, c: int = 0, seed: int = 0, camera: int = 0, with_face: bool = False,
                 p_miss: float = 0.0) -> dict:
    """One synthetic sequence dict with meta (no file I/O)."""
    rng = np.random.default_rng([seed, signer, c, camera])
    seq = synth_sequence(rng, signer, c, camera, with_face, p_miss)
    seq["meta"] = {"image_wh": list(IMAGE_WH), "fps": 25.0, "n_frames": int(seq["pose"].shape[0])}
    return seq


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory) -> Path:
    """4 signers x 4 classes x 2 repetitions x cameras 0/1/2, written once per test session."""
    root = tmp_path_factory.mktemp("synth")
    make_dataset(root, n_signers=4, n_classes=4, n_reps=2, cameras=(0, 1, 2))
    return root


@pytest.fixture
def make_cfg(synth_root, tmp_path):
    """make_cfg("e1_gru.yaml", {"train.epochs": 1}, out=tmp_dir) -> merged config writing only below tmp dirs."""
    from landmark_signs.train import load_config, set_by_path

    def _make(name: str, overrides: dict | None = None, out: Path | None = None) -> dict:
        out = Path(out or tmp_path)
        cfg = load_config(REPO_ROOT / "configs" / name)
        base = {
            "data.root": str(synth_root),
            "output.results_dir": str(out / "results"),
            "output.confusion_dir": str(out / "confusion"),
            "output.logs_dir": str(out / "logs"),
            "output.results_raw": str(out / "raw"),
            "output.cache_root": str(out / "cache"),
            "output.checkpoints_root": str(out / "ckpt"),
            "augment.bank_size": 2,
            "augment.bank_min_samples": 0,
            "train.epochs": 2,
            "seeds": [0],
        }
        for k, v in {**base, **(overrides or {})}.items():
            set_by_path(cfg, k, v)
        return cfg

    return _make
