"""Where the app keeps its data (settings, replays, bots)."""
from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    d = Path(os.environ.get("CHAINBOT_DATA", _ROOT / "data"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def replays_dir(base: Path | None = None) -> Path:
    d = (base or data_dir()) / "replays"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bots_dir(base: Path | None = None) -> Path:
    d = (base or data_dir()) / "bots"
    d.mkdir(parents=True, exist_ok=True)
    return d
