"""Replays: every placement with the state the player saw when making it.

A replay is both reviewable (step through the moves of either player) and training data (the
human's moves are what a neural bot imitates). Files are gzip-compressed JSON.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np

from .rules import W, H, move_index


def board_to_str(b) -> str:
    return (np.asarray(b, dtype=np.uint8).reshape(-1) + 48).tobytes().decode("ascii")


def board_from_str(s: str) -> np.ndarray:
    return (np.frombuffer(s.encode("ascii"), dtype=np.uint8) - 48).astype(np.int8).reshape(W, H).copy()


def move_record(player, obs, x, rot, decision=None) -> dict:
    r = {"p": int(player), "f": int(obs.frame), "x": int(x), "r": int(rot),
         "b": board_to_str(obs.board), "o": board_to_str(obs.opp_board),
         "q": [[int(a), int(c)] for a, c in obs.pairs[:3]],
         "pd": int(obs.pending), "rd": int(obs.pending_ready), "op": int(obs.opp_pending),
         "sc": int(obs.score), "os": int(obs.opp_score), "ac": int(bool(obs.all_clear)),
         "oa": int(bool(obs.opp_all_clear)), "et": int(obs.opp_eta), "in": int(obs.incoming_final),
         "tp": int(obs.target_points), "mn": int(obs.move_no)}
    if getattr(obs, "opp_tboard", None) is not None:
        r["ot"] = rows_to_str(obs.opp_tboard)
    if decision is not None:
        r["i"] = decision.intent
        r["n"] = decision.summary() + (" - " + decision.note if decision.note else "")
    return r


def rows_to_str(rows) -> str:
    """A falling-block board (uint16 rows) as hex."""
    return np.asarray(rows, dtype="<u2").tobytes().hex()


def rows_from_str(s: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(s), dtype="<u2").astype(np.uint16).copy()


def tmove_record(player, obs, mv, decision=None) -> dict:
    """A falling-block placement with what the player saw at the start of the turn."""
    r = {"p": int(player), "k": "t", "f": int(obs.frame), "m": mv.to_list(), "b": rows_to_str(obs.board),
         "pc": int(obs.piece), "q": [int(v) for v in obs.queue], "h": int(obs.hold), "ch": int(bool(obs.can_hold)),
         "bb": int(obs.b2b), "cb": int(obs.combo), "pd": int(obs.pending), "in": int(obs.incoming),
         "g": int(obs.gauge), "sc": int(obs.score), "mn": int(obs.move_no), "ok": obs.opp_kind or "",
         "op": int(obs.opp_pending), "oh": int(obs.opp_height), "if": int(obs.incoming_final),
         "bl": list(obs.bag_left) if obs.bag_left is not None else None}
    if obs.opp_kind == "tetris":
        r["ob"] = rows_to_str(obs.opp_board)
    elif obs.opp_kind == "puyo":
        r["ob"] = board_to_str(obs.opp_board)
    if decision is not None:
        r["i"] = decision.intent
        r["n"] = decision.summary() + (" - " + decision.note if decision.note else "")
    return r


class Recorder:
    def __init__(self, match, players_info, mode="versus"):
        self.data = {"v": 1, "app": "ChainBot", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode,
                     "rules": match.rules.to_dict(), "trules": match.trules.to_dict(),
                     "kinds": list(match.kinds), "seed": int(match.seed), "players": players_info,
                     "winner": None, "frames": 0, "scores": [], "max_chain": [], "moves": []}

    def add(self, player, obs, x, rot, decision=None):
        self.data["moves"].append(move_record(player, obs, x, rot, decision))

    def add_tetris(self, player, obs, mv, decision=None):
        self.data["moves"].append(tmove_record(player, obs, mv, decision))

    def truncate(self, frame):
        """Drop moves made after a frame (used by undo)."""
        self.data["moves"] = [m for m in self.data["moves"] if m["f"] <= frame]

    def finish(self, match):
        d = self.data
        d["winner"] = match.winner
        d["frames"] = int(match.frame)
        d["scores"] = [int(p.score) for p in match.players]
        d["max_chain"] = [int(p.max_chain) for p in match.players]
        d["chains"] = [[int(c) for c in p.chains] for p in match.players]
        from .gamestats import player_rows
        d["stats"] = [player_rows(p, match.frame) for p in match.players]
        return d

    def save(self, directory: Path) -> Path | None:
        if not self.data["moves"]:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{self.data['seed'] % 10000:04d}"
        path, k = directory / f"{name}.json.gz", 1
        while path.exists():                      # another game with this seed ended in the same second
            k += 1
            path = directory / f"{name}-{k}.json.gz"
        save_replay(self.data, path)
        return path


def save_replay(data: dict, path: Path):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))


def load_replay(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def list_replays(directory: Path) -> list:
    return sorted(directory.glob("*.json.gz"), reverse=True)


class ObsView:
    """Rebuilds the observation of a recorded move (same fields as engine.Obs)."""

    def __init__(self, m: dict, rules: dict, solo: bool):
        self.board = board_from_str(m["b"])
        self.opp_board = board_from_str(m["o"])
        self.pairs = [tuple(p) for p in m["q"]]
        self.opp_pairs = self.pairs
        self.pending = m["pd"]
        self.pending_ready = m["rd"]
        self.opp_pending = m["op"]
        self.score = m["sc"]
        self.opp_score = m["os"]
        self.all_clear = bool(m["ac"])
        self.opp_all_clear = bool(m["oa"])
        self.frame = m["f"]
        self.target_points = m["tp"]
        self.opp_eta = m["et"]
        self.incoming_final = m["in"]
        self.colors = rules.get("colors", 4)
        self.solo = solo
        self.move_no = m["mn"]
        self.score_battle = bool(rules.get("score_battle", False))
        self.score_margin = rules.get("score_battle_margin", 0)
        # replays recorded before the rule existed were all played with Fever-style garbage
        self.fever = bool(rules.get("fever_garbage", True))


def replay_samples(data: dict, kinds=("human",), bot_id=None):
    """Yield (ObsView, move index, result z, move number) for moves made by players of given kinds
    (and, with bot_id, only by that neural bot).

    z is +1/-1 for a win/loss of the mover, 0 for draws, None when there is no result (solo).
    """
    players = data.get("players", [])
    solo = len(players) < 2
    winner = data.get("winner")
    rules = data.get("rules", {})
    for m in data.get("moves", []):
        if m.get("k") == "t":
            continue                      # falling-block moves (see tetris_samples)
        p = m["p"]
        if p >= len(players) or players[p].get("kind") not in kinds:
            continue
        if bot_id is not None and players[p].get("bot_id") != bot_id:
            continue
        mi = move_index(m["x"], m["r"])
        if mi < 0:
            continue
        if solo or winner is None:
            z = None
        elif winner == -1:
            z = 0.0
        else:
            z = 1.0 if winner == p else -1.0
        yield ObsView(m, rules, solo), mi, z, m["mn"]


class TObsView:
    """Rebuilds the observation of a recorded falling-block move (same fields as tetris.engine.TObs)."""

    def __init__(self, m: dict, trules: dict, solo: bool):
        from .tetris.rules import TetrisRules
        self.kind = "tetris"
        self.board = rows_from_str(m["b"])
        self.piece = m["pc"]
        self.queue = list(m["q"])
        self.hold = m["h"]
        self.can_hold = bool(m["ch"])
        self.b2b = m["bb"]
        self.combo = m["cb"]
        self.pending = m["pd"]
        self.incoming = m["in"]
        self.gauge = m.get("g", 0)
        self.score = m["sc"]
        self.frame = m["f"]
        self.move_no = m["mn"]
        self.solo = solo
        self.score_battle = False
        self.opp_kind = m.get("ok") or None
        if self.opp_kind == "tetris":
            self.opp_board = rows_from_str(m["ob"])
        elif self.opp_kind == "puyo":
            self.opp_board = board_from_str(m["ob"])
        else:
            self.opp_board = None
        self.opp_pending = m.get("op", 0)
        self.opp_height = m.get("oh", 0)
        self.opp_b2b = 0
        self.opp_combo = -1
        self.opp_score = 0
        self.opp_eta = 0
        self.opp_gauge = 0
        self.opp_threat = 0
        self.incoming_final = m.get("if", self.pending + self.incoming)
        self.attack_mult = 1.0
        self.rules = TetrisRules.from_dict(trules)
        self.move_frames = 16
        self.link_frames = 82
        self.bag_left = m.get("bl")


def tetris_samples(data: dict, kinds=("human",), bot_id=None):
    """Yield (TObsView, TMove, result z, move number) for falling-block moves of the given player kinds."""
    from .tetris.engine import TMove
    players = data.get("players", [])
    solo = len(players) < 2
    winner = data.get("winner")
    trules = data.get("trules", {})
    for m in data.get("moves", []):
        if m.get("k") != "t":
            continue
        p = m["p"]
        if p >= len(players) or players[p].get("kind") not in kinds:
            continue
        if bot_id is not None and players[p].get("bot_id") != bot_id:
            continue
        if solo or winner is None:
            z = None
        elif winner == -1:
            z = 0.0
        else:
            z = 1.0 if winner == p else -1.0
        yield TObsView(m, trules, solo), TMove.from_list(m["m"]), z, m["mn"]
