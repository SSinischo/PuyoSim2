"""Modifier-scoped high-score persistence for Puyo Lab and Tetris Lab.

Every challenge configuration (time limit, target count, board size, colours, hold, gravity, etc.)
produces a canonical deterministic key so records from different modifications never mix.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from ..paths import data_dir

MAX_ENTRIES = 10


def canonical_key(game: str, mode_id: str, mods: dict[str, Any]) -> str:
    """Deterministic key for (game, mode_id, sorted modifiers)."""
    parts = [f"{k}={json.dumps(mods[k], sort_keys=True)}" for k in sorted(mods.keys())]
    return f"{game}:{mode_id}|" + "&".join(parts)


@dataclass
class ScoreEntry:
    value: float
    elapsed_ms: int
    pieces: int
    date: float
    summary: str
    secondary: float | None = None
    secondary_label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScoreEntry":
        return cls(
            value=float(d["value"]),
            elapsed_ms=int(d.get("elapsed_ms", 0)),
            pieces=int(d.get("pieces", 0)),
            date=float(d.get("date", 0)),
            summary=str(d.get("summary", "")),
            secondary=float(d["secondary"]) if d.get("secondary") is not None else None,
            secondary_label=str(d.get("secondary_label", "")),
        )


@dataclass
class ScoreBucket:
    key: str
    game: str
    mode_id: str
    mode_name: str
    mods: dict[str, Any]
    mod_label: str
    metric: str
    lower_is_better: bool
    entries: list[ScoreEntry]

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "game": self.game,
            "mode_id": self.mode_id,
            "mode_name": self.mode_name,
            "mods": dict(self.mods),
            "mod_label": self.mod_label,
            "metric": self.metric,
            "lower_is_better": self.lower_is_better,
            "entries": [e.to_dict() for e in self.entries],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ScoreBucket":
        return cls(
            key=str(d["key"]),
            game=str(d["game"]),
            mode_id=str(d["mode_id"]),
            mode_name=str(d["mode_name"]),
            mods=dict(d.get("mods", {})),
            mod_label=str(d.get("mod_label", "")),
            metric=str(d.get("metric", "score")),
            lower_is_better=bool(d.get("lower_is_better", False)),
            entries=[ScoreEntry.from_dict(e) for e in d.get("entries", [])],
        )


@dataclass
class RecordResult:
    is_new_best: bool
    rank: int  # 1-based, or -1 if outside top MAX_ENTRIES
    previous_best: float | None
    bucket: ScoreBucket


def _sort_key(e: ScoreEntry, lower_is_better: bool) -> tuple:
    sec = e.secondary if e.secondary is not None else 0.0
    if lower_is_better:
        return (e.value, sec, e.date)
    return (-e.value, -sec, e.date)


class HighScoreStore:
    """JSON-persisted modifier-scoped high-score store."""

    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "lab_highscores.json")
        self._buckets: dict[str, ScoreBucket] = {}
        self.load()

    def load(self):
        self._buckets = {}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        self._buckets[k] = ScoreBucket.from_dict(v)
        except Exception:
            self._buckets = {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: b.to_dict() for k, b in self._buckets.items()}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get_bucket(self, key: str) -> ScoreBucket | None:
        return self._buckets.get(key)

    def get_best(self, key: str) -> ScoreEntry | None:
        b = self._buckets.get(key)
        return b.entries[0] if b and b.entries else None

    def list_buckets(self, game: str, mode_id: str | None = None) -> list[ScoreBucket]:
        out = [
            b for b in self._buckets.values()
            if b.game == game and (mode_id is None or b.mode_id == mode_id) and b.entries
        ]
        out.sort(key=lambda b: -(b.entries[0].date if b.entries else 0.0))
        return out

    def record(
        self,
        *,
        game: str,
        mode_id: str,
        mode_name: str,
        mods: dict[str, Any],
        mod_label: str,
        metric: str,
        lower_is_better: bool,
        entry: ScoreEntry,
    ) -> RecordResult:
        key = canonical_key(game, mode_id, mods)
        existing = self._buckets.get(key)
        prev_best = existing.entries[0].value if existing and existing.entries else None
        if existing is None:
            bucket = ScoreBucket(
                key=key, game=game, mode_id=mode_id, mode_name=mode_name,
                mods=dict(mods), mod_label=mod_label, metric=metric,
                lower_is_better=lower_is_better, entries=[],
            )
        else:
            bucket = existing
            bucket.mode_name = mode_name
            bucket.mod_label = mod_label
        bucket.entries.append(entry)
        bucket.entries.sort(key=lambda e: _sort_key(e, lower_is_better))
        idx = bucket.entries.index(entry)
        if len(bucket.entries) > MAX_ENTRIES:
            bucket.entries = bucket.entries[:MAX_ENTRIES]
        self._buckets[key] = bucket
        self.save()
        rank = idx + 1 if 0 <= idx < MAX_ENTRIES else -1
        is_new = prev_best is None or (entry.value < prev_best if lower_is_better else entry.value > prev_best)
        return RecordResult(is_new_best=is_new, rank=rank, previous_best=prev_best, bucket=bucket)

    def clear_bucket(self, key: str):
        if key in self._buckets:
            del self._buckets[key]
            self.save()


def format_time_ms(ms: float) -> str:
    ms = max(0.0, float(ms))
    total_s = int(ms // 1000)
    m = total_s // 60
    s = total_s % 60
    cs = int((ms % 1000) // 10)
    return f"{m}:{s:02d}.{cs:02d}"


def format_duration(seconds: int) -> str:
    s = max(0, int(round(seconds)))
    m, r = divmod(s, 60)
    if m == 0:
        return f"{r}s"
    if r == 0:
        return f"{m}m"
    return f"{m}:{r:02d}"


def format_metric(value: float, metric: str) -> str:
    if metric == "time_ms":
        return format_time_ms(value)
    n = int(round(value))
    if metric == "score":
        return f"{n:,} pts"
    if metric == "chain":
        return f"{n}-chain"
    if metric == "lines":
        return f"{n} {'line' if n == 1 else 'lines'}"
    if metric == "rung":
        return f"Rung {n}"
    if metric == "attack":
        return f"{n} atk"
    if metric == "combo":
        return f"{n} combo"
    if metric == "garbage":
        return f"{n} cleared"
    return str(n)


def now_ts() -> float:
    return time.time()
