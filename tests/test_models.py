import pytest
import torch

from landmark_signs.models import build_model, count_params, model_spec, transfer_weights
from landmark_signs.train import load_config
from landmark_signs.paths import REPO_ROOT

BASE = load_config(REPO_ROOT / "configs" / "base.yaml")["model"]


def spec(kind, **kw):
    return {**model_spec({**BASE, "type": kind}), **kw}


@pytest.mark.parametrize("kind", ["gru", "transformer"])
@pytest.mark.parametrize("down", [1, 2])
@pytest.mark.parametrize("T", [32, 31])
def test_forward_shapes(kind, down, T):
    torch.manual_seed(0)
    key = "pool" if kind == "gru" else "patch"
    m = build_model(spec(kind, **{key: down}), in_dim=223, n_classes=23, T=32).eval()
    x = torch.randn(4, T, 223)
    mask = torch.ones(4, T, dtype=torch.bool)
    mask[1, :5] = False
    mask[2] = False  # nothing detected at all
    out = m(x, mask)
    assert out.shape == (4, 23) and torch.isfinite(out).all()


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_param_counts_below_1m(kind):
    m = build_model(spec(kind), in_dim=223, n_classes=23, T=32)
    n = count_params(m)
    print(f"{kind}: {n:,} parameters (D=223, 23 classes)")
    assert 300_000 <= n < 1_000_000
    m_face = build_model(spec(kind), in_dim=308, n_classes=28, T=32)  # +face, alphabet
    assert count_params(m_face) < 1_000_000


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_masked_frames_do_not_matter(kind):
    torch.manual_seed(0)
    m = build_model(spec(kind), in_dim=16, n_classes=5, T=32).eval()
    x = torch.randn(2, 32, 16)
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[:, 20:] = False
    x2 = x.clone()
    x2[:, 20:] = 100 * torch.randn(2, 12, 16)
    with torch.no_grad():
        torch.testing.assert_close(m(x, mask), m(x2, mask))


@pytest.mark.parametrize("kind", ["gru", "transformer"])
def test_transfer_weights_keeps_encoder_and_skips_new_head(kind):
    src = build_model(spec(kind), in_dim=223, n_classes=64, T=32)
    dst = build_model(spec(kind), in_dim=223, n_classes=23, T=32)
    loaded, skipped = transfer_weights(dst, src.state_dict())
    assert len(skipped) == 2 and all(k.startswith("head") for k in skipped)  # final linear weight + bias
    sd_src, sd_dst = src.state_dict(), dst.state_dict()
    for k in loaded:
        torch.testing.assert_close(sd_src[k], sd_dst[k])


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model({"type": "lstm"}, 10, 3, 32)
