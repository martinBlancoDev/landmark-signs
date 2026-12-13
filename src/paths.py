"""Resolve data paths from configs/paths.yaml, overridable with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_PATHS_FILE = REPO_ROOT / "configs" / "paths.yaml"


def get_path(key: str) -> Path:
    """Return the path for `key` (e.g. "lsu_npz_root"); the env var KEY.upper() wins over the YAML."""
    env = os.environ.get(key.upper())
    if env:
        return Path(env)
    with open(_PATHS_FILE, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if key not in cfg:
        raise KeyError(f"{key!r} not in {_PATHS_FILE}")
    return Path(cfg[key])
