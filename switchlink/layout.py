"""Where things are on the (rectified) screen.

All coordinates are fractions of the screen: x of its width, y of its height, y growing downwards.
A layout holds, per player, the rectangle of the visible 6x12 field and the four blobs of the
next-queue display. Board cells are addressed like everywhere else in ChainBot: column 0-5 from the
left, row 0-11 from the bottom.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from chainbot.rules import W, VIS

LAYOUT_DIR = Path(__file__).resolve().parent / "layouts"


class PlayerLayout:
    def __init__(self, d: dict):
        self.field = [float(v) for v in d["field"]]                 # x0, y0, x1, y1
        # next[i] = pair i of the queue; each pair is {"axis": rect, "partner": rect}
        self.next = [{k: [float(v) for v in pair[k]] for k in ("axis", "partner")} for pair in d["next"]]
        self.tray = [float(v) for v in d["tray"]] if d.get("tray") else None     # garbage warning area
        self.score = [float(v) for v in d["score"]] if d.get("score") else None

    def cell_rect(self, x, y):
        x0, y0, x1, y1 = self.field
        cw = (x1 - x0) / W
        ch = (y1 - y0) / VIS
        return [x0 + x * cw, y1 - (y + 1) * ch, x0 + (x + 1) * cw, y1 - y * ch]

    def cell_size(self):
        x0, y0, x1, y1 = self.field
        return (x1 - x0) / W, (y1 - y0) / VIS

    def to_dict(self):
        d = {"field": self.field, "next": self.next}
        if self.tray:
            d["tray"] = self.tray
        if self.score:
            d["score"] = self.score
        return d


class Layout:
    def __init__(self, d: dict):
        self.name = d.get("name", "custom")
        self.verified = bool(d.get("verified", False))
        self.note = d.get("note", "")
        self.players = [PlayerLayout(p) for p in d["players"]]

    def to_dict(self):
        return {"name": self.name, "verified": self.verified, "note": self.note,
                "players": [p.to_dict() for p in self.players]}

    @classmethod
    def load(cls, spec):
        """spec: a layout dict, or the name of a file in switchlink/layouts."""
        if isinstance(spec, dict):
            return cls(copy.deepcopy(spec))
        path = LAYOUT_DIR / f"{spec}.json"
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @staticmethod
    def names():
        return sorted(p.stem for p in LAYOUT_DIR.glob("*.json"))


def square(cx, cy, half_w, aspect=16 / 9):
    """A rect centred on (cx, cy) that is square on screen: half_w is a fraction of the width."""
    return [cx - half_w, cy - half_w * aspect, cx + half_w, cy + half_w * aspect]
