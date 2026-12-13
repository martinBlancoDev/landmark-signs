from landmark_signs.paths import REPO_ROOT, get_path


def test_paths_resolve(monkeypatch):
    assert (REPO_ROOT / "pyproject.toml").exists()
    monkeypatch.setenv("LSU_NPZ_ROOT", "/tmp/x")
    assert str(get_path("lsu_npz_root")).replace("\\", "/").endswith("/tmp/x")
