"""Bots on disk: metadata, versioned checkpoints, metrics, export/import.

Layout of data/bots/<id>/:
  bot.json          name, architecture, settings, version list, ratings, results against the user
  versions/vNNNN.pt promoted checkpoints (weights only)
  train_state.pt    the candidate being trained + optimiser (lets training resume after a restart)
  buffer.npz        recent self-play samples; expert.npz: search-AI games used for bootstrapping
  metrics.jsonl     learning curves; progress.json: live status written by the training process
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path

from ..paths import bots_dir

DEFAULT_SETTINGS = dict(
    budget_games=3000,      # self-play games per training run
    user_mix=0.3,           # share of each training batch drawn from the user's games
    keep_opening=True,      # keep imitating the user's opening moves during self-play
    play_mode="balanced",   # fast / balanced / strong
    learn_user=True,        # stage 1: learn from the user's replays
    learn_search=True,      # stage 3 bootstrap: learn from search-AI games
    selfplay=True,          # stage 2
    search_opponents=True,  # include search-AI presets as self-play opponents
    tetris_opponents=True,  # Puyo bots: include Tetris search AIs among practice opponents
)


def _write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:      # another process is reading it right now
            time.sleep(0.05)
    os.replace(tmp, path)


def _read_json(path: Path, default=None):
    for _ in range(5):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    return default


def make_any_net(arch):
    """The network of a Puyo bot (chainbot.nn.model) or a falling-block bot (chainbot.tetris.nn)."""
    if isinstance(arch, dict) and arch.get("game") == "tetris":
        from ..tetris.nn import make_net as make_tnet
        return make_tnet(arch)
    from .model import make_net
    return make_net(arch)


class BotStore:
    def __init__(self, base: Path | None = None):
        self.dir = bots_dir(base)

    # ------------------------------------------------------------------ metadata
    def path(self, bot_id: str) -> Path:
        return self.dir / bot_id

    def load_meta(self, bot_id: str) -> dict | None:
        meta = _read_json(self.path(bot_id) / "bot.json")
        if meta is not None:
            meta["settings"] = {**DEFAULT_SETTINGS, **meta.get("settings", {})}
        return meta

    def save_meta(self, meta: dict):
        meta["updated"] = time.time()
        _write_json(self.path(meta["id"]) / "bot.json", meta)

    def update_meta(self, bot_id: str, fn) -> dict:
        """Re-read, modify and write back, so the app and the trainer do not overwrite each other."""
        meta = self.load_meta(bot_id)
        fn(meta)
        self.save_meta(meta)
        return meta

    def list(self) -> list:
        out = []
        for d in sorted(self.dir.iterdir()) if self.dir.exists() else []:
            if d.is_dir():
                meta = self.load_meta(d.name)
                if meta:
                    out.append(meta)
        out.sort(key=lambda m: m.get("created", 0))
        return out

    def create(self, name: str, arch="medium", settings: dict | None = None, game: str = "puyo") -> dict:
        """A new untrained bot. game: "puyo" (chain puzzle) or "tetris" (falling blocks)."""
        from .model import ARCHS, FEAT
        bot_id = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] or "bot"
        bot_id = f"{bot_id}-{uuid.uuid4().hex[:6]}"
        d = self.path(bot_id)
        (d / "versions").mkdir(parents=True)
        if game == "tetris":
            from ..tetris import nn as tnn
            from .options import TETRIS_DEFAULTS
            arch_d = dict(tnn.ARCHS[arch]) if isinstance(arch, str) else dict(arch)
            arch_d["game"] = "tetris"
            settings = {**TETRIS_DEFAULTS, **(settings or {})}
            arch_d.setdefault("feat", tnn.FEAT)
            arch_d.setdefault("fact_preset", settings.get("teacher", "strong"))
        else:
            arch_d = dict(ARCHS[arch]) if isinstance(arch, str) else dict(arch)
            arch_d.setdefault("feat", FEAT)
        meta = dict(id=bot_id, name=name, created=time.time(), arch=arch_d, game=game,
                    settings={**DEFAULT_SETTINGS, **(settings or {})}, best=0, versions=[],
                    games=0, steps=0, rating=0.0, ladder=1000.0, presets={}, vs_user=dict(w=0, l=0))
        self.save_meta(meta)
        net = make_any_net(arch_d)
        self.save_version(bot_id, net.state_dict(), note="new bot (untrained)", rating=0.0)
        return self.load_meta(bot_id)

    def delete(self, bot_id: str):
        shutil.rmtree(self.path(bot_id), ignore_errors=True)

    def rename(self, bot_id: str, name: str):
        self.update_meta(bot_id, lambda m: m.__setitem__("name", name))

    # ------------------------------------------------------------------ versions
    def version_path(self, bot_id: str, v: int) -> Path:
        return self.path(bot_id) / "versions" / f"v{v:04d}.pt"

    def save_version(self, bot_id: str, state_dict, note="", rating=None, make_best=True, extra=None) -> int:
        import torch
        meta = self.load_meta(bot_id)
        v = max([x["v"] for x in meta["versions"]], default=0) + 1
        path = self.version_path(bot_id, v)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": meta["arch"], "model": {k: t.detach().cpu() for k, t in state_dict.items()}}, path)

        def upd(m):
            entry = dict(v=v, time=time.time(), games=m.get("games", 0), steps=m.get("steps", 0),
                         rating=m.get("rating", 0.0) if rating is None else rating, note=note)
            if extra:
                entry.update(extra)
            m["versions"].append(entry)
            if make_best:
                m["best"] = v
        self.update_meta(bot_id, upd)
        return v

    def load_state(self, bot_id: str, version: int | None = None):
        import torch
        meta = self.load_meta(bot_id)
        v = version or meta["best"]
        ck = torch.load(self.version_path(bot_id, v), map_location="cpu", weights_only=True)
        return ck, meta, v

    def load_net(self, bot_id: str, version: int | None = None, device="cpu"):
        ck, meta, v = self.load_state(bot_id, version)
        net = make_any_net(ck["arch"])
        net.load_state_dict(ck["model"])
        net.to(device).eval()
        return net, meta, v

    def rollback(self, bot_id: str, v: int):
        """Make an earlier version the current best. Training will continue from it."""
        if not self.version_path(bot_id, v).exists():
            raise FileNotFoundError(f"version {v} not found")
        import torch
        arch = torch.load(self.version_path(bot_id, v), map_location="cpu", weights_only=True).get("arch")

        def upd(m):
            m["best"] = v
            if arch:
                m["arch"] = dict(arch)       # a version from before a reset may use another feature set
            for e in m["versions"]:
                if e["v"] == v:
                    m["rating"] = e.get("rating", m.get("rating", 0.0))
        self.update_meta(bot_id, upd)
        self._clear_training(bot_id, keep_data=True)

    def reset(self, bot_id: str):
        """Start over with fresh random weights (kept as a new version; old versions remain). The new
        network uses the current feature set, so resetting an older bot upgrades it."""
        from .model import FEAT
        meta = self.load_meta(bot_id)
        if meta.get("game") == "tetris":
            from ..tetris import nn as tnn
            # a falling-block bot's facts (and teacher) come from its teacher setting
            arch = {**meta["arch"], "feat": tnn.FEAT, "fact_preset": meta["settings"].get("teacher", "strong")}
        else:
            arch = {**meta["arch"], "feat": FEAT}
        net = make_any_net(arch)

        def upd(m):
            m["arch"] = arch
            m["games"] = 0
            m["steps"] = 0
            m["rating"] = 0.0
            m["ladder"] = 1000.0
            m["presets"] = {}
        self.update_meta(bot_id, upd)
        self.save_version(bot_id, net.state_dict(), note="reset to untrained", rating=0.0)
        self._clear_training(bot_id, keep_data=False)

    def _clear_training(self, bot_id, keep_data):
        d = self.path(bot_id)
        names = ["train_state.pt", "progress.json"] + ([] if keep_data else ["buffer.npz", "expert.npz", "metrics.jsonl"])
        for n in names:
            try:
                (d / n).unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------------ metrics / progress
    def append_metric(self, bot_id: str, row: dict):
        with open(self.path(bot_id) / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def read_metrics(self, bot_id: str) -> list:
        rows = []
        try:
            with open(self.path(bot_id) / "metrics.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        except FileNotFoundError:
            pass
        return rows

    def write_progress(self, bot_id: str, prog: dict):
        prog["time"] = time.time()
        _write_json(self.path(bot_id) / "progress.json", prog)

    def read_progress(self, bot_id: str) -> dict:
        return _read_json(self.path(bot_id) / "progress.json", {}) or {}

    def record_user_game(self, bot_id: str, bot_won: bool):
        def upd(m):
            vu = m.setdefault("vs_user", dict(w=0, l=0))
            vu["w" if bot_won else "l"] += 1
        try:
            self.update_meta(bot_id, upd)
        except Exception:
            pass

    # ------------------------------------------------------------------ export / import
    def export(self, bot_id: str, zip_path: Path):
        d = self.path(bot_id)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in d.rglob("*"):
                if f.is_file() and f.name not in ("progress.json",) and not f.name.endswith(".tmp"):
                    z.write(f, f.relative_to(d).as_posix())

    def import_(self, zip_path: Path) -> dict:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            if "bot.json" not in names:
                raise ValueError("not a bot archive (bot.json missing)")
            meta = json.loads(z.read("bot.json").decode("utf-8"))
            base = re.sub(r"[^a-z0-9-]+", "-", str(meta.get("id", "bot")).lower())[:32] or "bot"
            bot_id = base
            while self.path(bot_id).exists():
                bot_id = f"{base[:24]}-{uuid.uuid4().hex[:6]}"
            d = self.path(bot_id)
            d.mkdir(parents=True)
            root = d.resolve()
            for n in names:
                target = (d / n).resolve()
                if root not in target.parents and target != root:
                    continue                      # refuse paths that escape the bot folder
                if n.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not (n == "bot.json" or n == "metrics.jsonl" or (n.startswith("versions/") and n.endswith(".pt"))
                        or n in ("expert.npz", "buffer.npz", "train_state.pt")):
                    continue                      # only files a bot folder is known to contain
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        meta["id"] = bot_id
        if any(m["name"] == meta.get("name") for m in self.list() if m["id"] != bot_id):
            meta["name"] = f"{meta.get('name', 'Bot')} (imported)"
        self.save_meta(meta)
        return self.load_meta(bot_id)

    # ------------------------------------------------------------------ players
    def load_agent(self, bot_id: str, mode: str | None = None, device="auto", version: int | None = None):
        """A playable agent for a bot. If the network cannot be loaded, a search AI stands in."""
        meta = self.load_meta(bot_id)
        name = meta["name"] if meta else bot_id
        try:
            from .model import pick_device
            from .agent import NeuralAgent
            dev = pick_device(device)
            v = version or meta["best"]
            key = (bot_id, v, str(dev), self.version_path(bot_id, v).stat().st_mtime)
            cache = self.__dict__.setdefault("_nets", {})
            if key not in cache:              # networks are read-only at play time, so share them
                if len(cache) >= 6:
                    cache.pop(next(iter(cache)))
                cache[key] = self.load_net(bot_id, v, dev)[0]
            if meta.get("game") == "tetris":
                from ..tetris.nn import TNeuralAgent
                ag = TNeuralAgent(cache[key], dev, name=f"{name} v{v}", bot_id=bot_id, version=v)
                ag.openers = bool(meta["settings"].get("openers", False))
                return ag
            return NeuralAgent(cache[key], dev, name=f"{name} v{v}",
                               mode=mode or meta["settings"].get("play_mode", "balanced"), bot_id=bot_id, version=v)
        except Exception as e:
            if meta is not None and meta.get("game") == "tetris":
                from ..tetris.search import TetrisSearchAI
                ag = TetrisSearchAI("normal")
                ag.name = f"{name} (network unavailable: search AI stand-in)"
                ag.fallback_reason = repr(e)
                return ag
            from ..ai.search import SearchAI
            ag = SearchAI("normal")
            ag.name = f"{name} (network unavailable: search AI stand-in)"
            ag.fallback_reason = repr(e)
            return ag
