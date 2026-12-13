"""Live demo logic without a webcam: capture state machine, frames -> sequence, labels, domain check, overlay helpers,
GIF command, train_final on the synthetic dataset. Tests that need MediaPipe models or real data are marked `data`."""
from __future__ import annotations

import importlib.util
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import contract_seq
from landmark_signs.features import FeatureConfig, Standardizer, compute_features, feature_layout, make_sequence
from landmark_signs.live import (
    FALLBACK_FRAC_OUT_MAX,
    POSE_DRAW_POINTS,
    STAT_KEYS,
    CaptureController,
    DomainReference,
    FpsCounter,
    Hud,
    Meter,
    ascii_text,
    class_display_names,
    domain_check,
    domain_reference,
    draw_hud,
    draw_skeleton,
    frames_to_sequence,
    reference_from_checkpoint,
    skeleton_geometry,
    to_pixels,
    topk,
    valid_feature_entries,
    window_stats,
)
from landmark_signs.mp_extract import empty_frame
from landmark_signs.paths import REPO_ROOT, get_path


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _frame(i: int = 0, left: bool = True, right: bool = True, pose: bool = True) -> dict:
    """A per-frame dict like TasksLandmarker.process returns, with a plausible frontal body."""
    fr = empty_frame()
    if pose:
        p = np.zeros((33, 4), np.float32)
        p[:, 3] = 0.9
        p[11, :2], p[12, :2] = (0.6, 0.4), (0.4, 0.4)          # signer's left shoulder on the image right
        p[13, :2], p[14, :2] = (0.65, 0.55), (0.35, 0.55)
        p[15, :2], p[16, :2] = (0.62, 0.65), (0.38, 0.65 - 0.01 * i)
        p[23, :2], p[24, :2] = (0.57, 0.8), (0.43, 0.8)
        p[0, :2] = (0.5, 0.25)
        fr["pose"], fr["pose_ok"] = p, True
    for side, ok, x in (("left", left, 0.62), ("right", right, 0.38 + 0.002 * i)):
        if ok:
            h = np.zeros((21, 3), np.float32)
            h[:, 0] = x + 0.003 * np.arange(21)
            h[:, 1] = 0.65 - 0.004 * np.arange(21)
            fr[side], fr[f"{side}_ok"] = h, True
    return fr


# ============================================================================================ capture controller ==
def test_toggle_press_start_stop():
    c = CaptureController(hold=3.0, min_frames=5)
    assert not c.recording and c.add(0.0, _frame()) is None          # idle: frames are ignored
    assert c.press(1.0) is None and c.recording
    for i in range(10):
        assert c.add(1.0 + 0.04 * i, _frame(i)) is None
    cap = c.press(1.5)
    assert cap is not None and not c.recording
    assert cap.reason == "key" and cap.n == 10 and cap.ok
    assert cap.t_start == 1.0 and cap.t_end == 1.5 and math.isclose(cap.fps(), 25.0)
    assert c.add(1.6, _frame()) is None                              # idle again


def test_toggle_too_short_and_max_duration():
    c = CaptureController(min_frames=8, max_duration=1.0)
    c.press(0.0)
    for i in range(3):
        c.add(0.04 * i, _frame())
    cap = c.press(0.2)
    assert cap.n == 3 and not cap.ok
    c.press(10.0)
    caps = [c.add(10.0 + 0.1 * i, _frame()) for i in range(15)]
    done = [x for x in caps if x is not None]
    assert len(done) == 1 and done[0].reason == "max" and done[0].n == 10 and not c.recording
    assert math.isclose(done[0].t_end, 11.0)


def test_fixed_window_auto_stop_and_early_stop():
    c = CaptureController(fixed_window=2.0, min_frames=5)
    c.press(0.0)
    out = [c.add(i / 25, _frame()) for i in range(75)]
    done = [x for x in out if x is not None]
    assert len(done) == 1 and done[0].reason == "fixed" and done[0].n == 50     # frames in [0, 2)
    assert math.isclose(done[0].duration, 2.0) and not c.recording
    c.press(5.0)
    c.add(5.0, _frame())
    cap = c.press(5.5)                                               # second press stops a fixed window early
    assert cap.reason == "key" and cap.n == 1


def test_fixed_window_continuous_and_flush():
    c = CaptureController(fixed_window=2.0, continuous=True, min_frames=1)
    c.press(0.0)
    done = [x for x in (c.add(i / 25, _frame()) for i in range(125)) if x is not None]   # 5 s of frames
    assert [d.n for d in done] == [50, 50] and [d.t_start for d in done] == [0.0, 2.0]
    assert c.recording
    last = c.flush(124 / 25)
    assert last.reason == "eos" and last.n == 25 and c.flush(6.0) is None
    c.press(7.0)
    assert c.press(7.5).reason == "key" and not c.recording         # a key press stops the continuous loop


def test_hold_and_status():
    c = CaptureController(fixed_window=2.0, hold=3.0)
    assert c.visible(0.0) is None
    c.show("pred", 10.0)
    assert c.visible(12.99) == "pred" and c.visible(13.0) is None
    assert "Space" in c.status(0.0)
    c.press(1.0)
    assert c.status(1.5).startswith("REC 0.5/2.0") and math.isclose(c.elapsed(1.5), 0.5)
    t = CaptureController()
    t.press(0.0)
    assert "Space to stop" in t.status(1.0)


@pytest.mark.parametrize("kw", [{"fixed_window": 0}, {"continuous": True}, {"max_duration": 0}, {"hold": -1}])
def test_controller_rejects_bad_settings(kw):
    with pytest.raises(ValueError):
        CaptureController(**kw)


# ========================================================================================== frames -> features ==
def test_frames_to_sequence_matches_contract_and_features():
    frames = [_frame(i, left=i % 4 != 0, right=True) for i in range(30)]
    seq = frames_to_sequence(frames, (640, 480), 25.0)
    assert seq["pose"].shape == (30, 33, 4) and seq["left"].shape == (30, 21, 3) and seq["face"].shape == (30, 0, 3)
    assert seq["left_mask"].sum() == 22 and seq["right_mask"].all() and seq["pose_mask"].all()
    assert seq["meta"]["image_wh"] == [640.0, 480.0] and seq["meta"]["fps"] == 25.0
    assert np.all(seq["left"][~seq["left_mask"]] == 0)
    cfg = FeatureConfig()
    X, M = compute_features(seq, cfg)
    assert X.shape == (cfg.T, feature_layout(cfg).dim) and M.all() and np.isfinite(X).all()
    # identical to building the contract dict by hand (the demo adds no feature logic of its own)
    ref = make_sequence(pose=seq["pose"], left=seq["left"], right=seq["right"], left_mask=seq["left_mask"],
                        image_wh=(640, 480), fps=25.0)
    np.testing.assert_array_equal(compute_features(ref, cfg)[0], X)


# ================================================================================================= labels/topk ==
def test_topk_order_and_names():
    p = np.array([0.1, 0.5, 0.05, 0.3, 0.05])
    top = topk(p, ["a", "b", "c", "d", "e"], 3)
    assert [t[0] for t in top] == [1, 3, 0] and [t[1] for t in top] == ["b", "d", "a"]
    assert math.isclose(top[0][2], 0.5) and len(topk(p, ["a"], 10)) == 5


def test_class_display_names_from_yaml_and_checkpoint():
    from landmark_signs.data import label_names

    meta = {"task": "T2", "n_classes": 23, "labels": label_names("T2", 23)}
    names, src = class_display_names(meta)
    assert src == "configs/labels_T2.yaml" and names[5] == "Perro (dog)" and len(names) == 23
    assert class_display_names(meta, "es")[0][5] == "Perro" and class_display_names(meta, "en")[0][5] == "dog"
    assert names[3] == "Mate (infusion)"                                     # gloss_en "mate (infusion)"
    # names that do not match the YAML are kept as stored
    bad = {"task": "T2", "n_classes": 2, "labels": ["x", "y"]}
    assert class_display_names(bad)[0] == ["x", "y"] and "differ" in class_display_names(bad)[1]
    # label_info stored in the checkpoint wins; null gloss falls back to English
    info = {"n_classes": 2, "labels": ["a", "b"],
            "label_info": [{"label": "027", "gloss": None, "gloss_en": "Last name"},
                           {"label": "002", "gloss": "Rojo", "gloss_en": "Red"}]}
    assert class_display_names(info) == (["Last name", "Rojo (Red)"], "checkpoint label_info")
    assert class_display_names({"n_classes": 3})[0] == ["0", "1", "2"]
    with pytest.raises(ValueError):
        class_display_names(meta, "fr")


def test_ascii_text():
    assert ascii_text("Enseñar") == "Ensenar" and ascii_text("Geometría") == "Geometria" and ascii_text("Ñ") == "N"


# ================================================================================================ domain check ==
def _train_set(n: int = 12):
    cfg = FeatureConfig()
    layout = feature_layout(cfg)
    seqs = [contract_seq(signer=1 + i % 3, c=i % 4, seed=i) for i in range(n)]
    X = np.stack([compute_features(s, cfg)[0] for s in seqs])
    std = Standardizer.fit(X, layout)
    Z = std.transform(X)
    ref = domain_reference([window_stats(s, z, layout) for s, z in zip(seqs, Z)])
    return cfg, layout, std, ref


def test_valid_entries_and_window_stats():
    cfg = FeatureConfig()
    layout = feature_layout(cfg)
    seq = contract_seq(p_miss=0.0)
    seq["left_mask"][:] = False
    seq["left"][:] = 0
    X, _ = compute_features(seq, cfg)
    valid = valid_feature_entries(X, layout)
    left_ch = layout.parts == 0
    assert not valid[:, left_ch & (layout.channel_mask_index() >= 0)].any()   # missing hand: excluded
    assert not valid[:, list(layout.mask_channels.values())].any()            # mask channels: excluded
    assert valid[:, layout.groups["right_local"]].all()
    Z = np.zeros_like(X)
    Z[..., list(layout.mask_channels.values())] = X[..., list(layout.mask_channels.values())]
    Z[valid] = 5.0
    st = window_stats(seq, Z, layout)
    assert st["rate_left"] == 0.0 and st["rate_right"] == 1.0 and st["rate_any"] == 1.0
    assert st["abs_z"] == 5.0 and st["frac_out"] == 1.0
    assert math.isclose(st["duration_s"], len(seq["pose"]) / 25.0) and set(STAT_KEYS) <= set(st)


def test_domain_reference_roundtrip():
    stats = [{"rate_left": 0.8, "rate_right": 1.0, "abs_z": 0.7}, {"rate_left": 1.0, "rate_right": 0.9,
                                                                       "abs_z": float("nan")}]
    ref = domain_reference(stats)
    assert ref.n == 2 and math.isclose(ref.mean["rate_left"], 0.9) and math.isclose(ref.std["rate_left"], 0.1)
    assert ref.mean["abs_z"] == 0.7 and "duration_s" not in ref.mean           # NaN and missing keys are skipped
    back = DomainReference.from_dict(ref.to_dict())
    assert back.mean == ref.mean and back.q95 == ref.q95 and back.n == 2
    assert reference_from_checkpoint({"domain_stats": ref.to_dict()}).mean == ref.mean
    assert reference_from_checkpoint({}) is None


def test_domain_check_in_distribution_passes_and_shifts_are_flagged():
    cfg, layout, std, ref = _train_set()
    seq = contract_seq(signer=2, c=1, seed=99)
    Z = std.transform(compute_features(seq, cfg)[0])
    res = domain_check(window_stats(seq, Z, layout), ref)
    assert res.ok and res.badge == "domain OK" and res.mode == "training-stats" and "abs_z" in res.z

    # right hand missing in most frames (like MediaPipe Tasks on some LSU-DS videos)
    low = contract_seq(signer=2, c=1, seed=99)
    low["right_mask"][::4] = True
    low["right_mask"][np.arange(len(low["right_mask"])) % 4 != 0] = False
    low["right"][~low["right_mask"]] = 0
    st = window_stats(low, std.transform(compute_features(low, cfg)[0]), layout)
    res = domain_check(st, ref)
    assert not res.ok and "hands" in res.tags and res.z["rate_right"] < -3 and "DOMAIN SHIFT" in res.badge

    # a window much shorter than the training clips
    short = {k: (v[:12] if isinstance(v, np.ndarray) else v) for k, v in seq.items()}
    st = window_stats(short, std.transform(compute_features(short, cfg)[0]), layout)
    assert "duration" in domain_check(st, ref).tags

    # strong per-point landmark jitter (a noisier landmark model) -> standardized features far out of range
    noisy = contract_seq(signer=2, c=1, seed=99)
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        noisy[side][..., :2] += rng.normal(0, 0.02, noisy[side][..., :2].shape).astype(np.float32)
    st = window_stats(noisy, std.transform(compute_features(noisy, cfg)[0]), layout)
    res = domain_check(st, ref)
    assert "features" in res.tags and res.z["abs_z"] > 3


def test_domain_check_rate_needs_a_large_absolute_difference():
    ref = domain_reference([{"rate_left": 0.95, "rate_right": 0.95}] * 3 + [{"rate_left": 0.96, "rate_right": 0.96}])
    small = {"rate_left": 0.85, "rate_right": 0.95}   # z is huge (tiny training std is floored at 0.05) but diff < 15%
    res = domain_check(small, ref)
    assert res.ok and abs(res.z["rate_left"]) > 1
    assert not domain_check({"rate_left": 0.60, "rate_right": 0.95}, ref).ok


def test_domain_check_without_training_stats_uses_standardizer_bounds():
    ok = domain_check({"abs_z": 0.8, "frac_out": 0.01}, None)
    assert ok.ok and ok.mode == "standardizer-only"
    assert not domain_check({"abs_z": 2.5, "frac_out": 0.0}, None).ok
    assert not domain_check({"abs_z": 0.9, "frac_out": FALLBACK_FRAC_OUT_MAX + 0.01}, None).ok
    assert domain_check({"rate_left": 0.0, "rate_right": 0.0}, None).ok          # no reference for rates


# ======================================================================================================= timing ==
def test_meter_and_fps_counter():
    m = Meter(window=3)
    assert math.isnan(m.ms) and m.summary()["n"] == 0
    for v in (10, 20, 30, 40):
        m.add(v)
    assert m.ms == 30 and math.isclose(m.per_second, 1000 / 30) and m.summary()["median_ms"] == 25
    f = FpsCounter()
    for i in range(11):
        f.tick(i * 0.05)
    assert math.isclose(f.fps, 20.0)


# ====================================================================================================== overlay ==
def test_to_pixels_and_mirror():
    px = to_pixels(np.array([[0.0, 0.0], [1.0, 1.0], [0.25, 0.5]]), 101, 51)
    assert px.tolist() == [[0, 0], [100, 50], [25, 25]]
    assert to_pixels(np.array([[0.25, 0.5]]), 101, 51, mirror=True).tolist() == [[75, 25]]


def test_skeleton_geometry_parts_visibility_and_no_face():
    fr = _frame()
    segs, pts = skeleton_geometry(fr, 640, 480)
    parts = {p for p, *_ in segs}
    assert parts == {"pose", "left", "right"}
    assert sum(p == "left" for p, *_ in segs) == 21 and sum(p == "left" for p, _ in pts) == 21
    face_px = {tuple(v) for v in to_pixels(fr["pose"][:11, :2], 640, 480)}
    assert not any(pt in face_px for p, pt in pts if p == "pose")            # pose points 0-10 never drawn
    assert min(POSE_DRAW_POINTS) >= 11
    fr["pose"][23:25, 3] = 0.1                                                # hips not visible -> no hip lines
    segs2, _ = skeleton_geometry(fr, 640, 480)
    assert sum(p == "pose" for p, *_ in segs2) == 5
    fr2 = _frame(left=False, right=False, pose=False)
    assert skeleton_geometry(fr2, 640, 480) == ([], [])
    m_segs, _ = skeleton_geometry(_frame(), 640, 480, mirror=True)
    a = [s for s in segs if s[0] == "right"][0]
    b = [s for s in m_segs if s[0] == "right"][0]
    assert b[1][0] == 639 - a[1][0] and b[1][1] == a[1][1]


def test_draw_skeleton_and_hud_on_blank_image():
    img = np.zeros((480, 640, 3), np.uint8)
    draw_skeleton(img, _frame())
    assert img.any() and img.shape == (480, 640, 3) and img.dtype == np.uint8
    blank = np.zeros((360, 640, 3), np.uint8)
    draw_hud(blank, Hud())                                                    # all fields empty / NaN
    full = np.zeros((360, 640, 3), np.uint8)
    draw_hud(full, Hud(status="REC 1.0/2.0 s", recording=True, progress=0.5, lm_fps=20.0, lm_ms=50.0, loop_fps=18.0,
                       infer_ms=4.2, left_ok=True, top=[("Perro (dog)", 0.7), ("Enseñar", 0.2), ("Gas", 0.1)],
                       message="too short", domain_ok=False, domain_text="right hand detected in 40% of frames",
                       title="test"))
    assert (full != blank).sum() > 1000 and full.shape == (360, 640, 3)


# =================================================================================================== make_gif ==
def test_gif_command_uses_palette_method():
    mg = _script("make_gif")
    cmd = mg.build_command("in.mp4", "out.gif", start=2, duration=25, fps=10, width=480, colors=96)
    s = " ".join(cmd)
    assert "palettegen=max_colors=96" in s and "paletteuse" in s and "fps=10" in s and "scale=480:-1" in s
    assert cmd[cmd.index("-ss") + 1] == "2" and cmd[cmd.index("-t") + 1] == "25" and cmd[-1] == "out.gif"
    assert "-ss" not in mg.build_command("a", "b")
    with pytest.raises(ValueError):
        mg.build_filter(colors=1)
    assert mg.is_lsu_ds_file(get_path("lsu_ds_root") / "LSU-DS_T2" / "x.mp4")


def _synthetic_video(path: Path, n: int = 30, size=(320, 240), fps: float = 25.0) -> Path:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        img = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.circle(img, (20 + 8 * i, size[1] // 2), 15, (0, 200, 255), -1)
        w.write(img)
    w.release()
    return path


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_make_gif_runs_ffmpeg(tmp_path):
    mg = _script("make_gif")
    src = _synthetic_video(tmp_path / "clip.mp4")
    out = mg.make_gif(src, tmp_path / "clip.gif", fps=8, width=160, colors=32)
    assert out.read_bytes()[:4] == b"GIF8"


# ================================================================================================= train_final ==
@pytest.fixture(scope="module")
def final_ckpt(synth_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("final")
    tf = _script("train_final")
    sets = [f"data.root={synth_root.as_posix()}", f"output.cache_root={(out / 'cache').as_posix()}",
            f"output.logs_dir={(out / 'logs').as_posix()}", "train.epochs=2", "augment.bank_size=2",
            "augment.bank_min_samples=0", "threads=1"]
    argv = ["--config", str(REPO_ROOT / "configs" / "final_lsu_t2.yaml"), "--out", str(out / "final.pt")]
    for s in sets:
        argv += ["--set", s]
    assert tf.main(argv) == 0
    return out / "final.pt"


def test_train_final_checkpoint_has_demo_metadata(final_ckpt):
    from landmark_signs.train import load_checkpoint, predict_sequence

    model, fcfg, std, meta = load_checkpoint(final_ckpt)
    assert meta["final"] is True and meta["task"] == "T2" and meta["n_classes"] == 23
    assert meta["val_signer"] in (1, 2, 3, 4) and len(meta["train_signers"]) == 3
    assert meta["val_signer"] not in meta["train_signers"] and meta["n_val"] == 4 * 2
    assert len(meta["label_info"]) == 23 and meta["label_info"][5]["gloss"] == "Perro"
    ref = reference_from_checkpoint(meta)
    assert ref is not None and ref.n == meta["n_train"] and 0 < ref.mean["rate_right"] <= 1
    assert 0 < ref.mean["abs_z"] < 1.5 and ref.mean["duration_s"] > 0
    assert final_ckpt.with_suffix(".json").exists()
    # the demo's predictor = train.predict_sequence (same three steps), plus the standardized features
    demo = _script("demo_webcam")
    pred = demo.Predictor(final_ckpt)
    seq = contract_seq(signer=1, c=2)
    probs, Z, feat_ms, model_ms = pred(seq)
    np.testing.assert_allclose(probs, predict_sequence(model, fcfg, std, seq), atol=1e-6)
    assert Z.shape == (fcfg.T, len(std.mean)) and feat_ms >= 0 and model_ms >= 0
    assert pred.names[5] == "Perro (dog)" and pred.ref is not None


def test_train_final_val_signer_choice(synth_root):
    import pandas as pd

    tf = _script("train_final")
    df = pd.DataFrame({"signer": [1] * 10 + [2] * 10 + [3] * 10 + [4] * 2})
    for seed in range(5):
        assert tf.pick_val_signer(df, [1, 2, 3, 4], "auto", seed) in (1, 2, 3)   # 4 has too few sequences
    assert tf.pick_val_signer(df, [1, 2, 3, 4], 4, 0) == 4 and tf.pick_val_signer(df, [1, 2], None, 0) is None
    with pytest.raises(ValueError):
        tf.pick_val_signer(df, [1, 2], 7, 0)
    idx = np.arange(len(df))
    df["label_idx"] = 0
    assert len(tf.drop_excluded(df, idx, [{"signer": 4, "label_idx": 0}])) == 30


# ================================================================================ MediaPipe / real data (data) ==
def _models_available() -> bool:
    d = get_path("mediapipe_models")
    return (d / "hand_landmarker.task").exists() and (d / "pose_landmarker_full.task").exists()


@pytest.mark.data
def test_demo_headless_on_synthetic_video_with_record(final_ckpt, tmp_path):
    if not _models_available():
        pytest.skip("MediaPipe models not available")
    demo = _script("demo_webcam")
    vid = _synthetic_video(tmp_path / "clip.mp4", n=40)
    rec, js = tmp_path / "rec.mp4", tmp_path / "out.json"
    s = demo.main(["--video", str(vid), "--headless", "--checkpoint", str(final_ckpt), "--record", str(rec),
                   "--json", str(js), "--log", str(tmp_path / "demo.log"), "--parallel"])
    assert s["frames"] == 40 and len(s["predictions"]) == 1 and s["predictions"][0]["reason"] == "eos"
    assert len(s["predictions"][0]["top"]) == 3 and s["landmarks"]["n"] == 40 and js.exists()
    assert rec.exists() and s["record"]["frames"] == 40
    s2 = demo.main(["--video", str(vid), "--headless", "--checkpoint", str(final_ckpt), "--fixed-window", "0.5",
                    "--log", str(tmp_path / "demo.log")])
    # 40 frames at 25 fps in 0.5 s windows: [0, 0.5) [0.5, 1.0) [1.0, 1.5) -> 13, 12, 13 frames; the last 2 frames
    # (end of file) are too short (< --min-frames 8) and are not classified
    assert [p["n_frames"] for p in s2["predictions"]] == [13, 12, 13]


@pytest.mark.data
def test_demo_refuses_to_record_lsu_ds(final_ckpt, tmp_path):
    demo = _script("demo_webcam")
    vid = get_path("lsu_ds_root") / "LSU-DS_T2" / "S10" / "sign_06" / "rep2" / "mp4" / "T2_S10_sign06_r2_cam0.mp4"
    if not vid.exists():
        pytest.skip("LSU-DS video not available")
    with pytest.raises(SystemExit):
        demo.main(["--video", str(vid), "--headless", "--checkpoint", str(final_ckpt), "--record",
                   str(tmp_path / "x.mp4"), "--log", str(tmp_path / "demo.log")])


@pytest.mark.data
def test_parallel_landmarker_matches_sequential():
    if not _models_available():
        pytest.skip("MediaPipe models not available")
    import cv2

    from landmark_signs.live import ParallelTasksLandmarker
    from landmark_signs.mp_extract import TasksLandmarker

    vid = get_path("lsu_ds_root") / "LSU-DS_T2" / "S10" / "sign_06" / "rep2" / "mp4" / "T2_S10_sign06_r2_cam0.mp4"
    if not vid.exists():
        pytest.skip("LSU-DS video not available")
    cap = cv2.VideoCapture(str(vid))
    frames = [cap.read()[1] for _ in range(15)]
    cap.release()
    with TasksLandmarker(cpu_num_threads=2, max_width=640) as a, ParallelTasksLandmarker(cpu_num_threads=2,
                                                                                          max_width=640) as b:
        for i, f in enumerate(frames):
            fa, fb = a.process(f, 40 * i + 1), b.process(f, 40 * i + 1)
            for k in ("pose_ok", "left_ok", "right_ok"):
                assert fa[k] == fb[k]
            for k in ("pose", "left", "right"):
                np.testing.assert_allclose(fa[k], fb[k], atol=1e-5)
