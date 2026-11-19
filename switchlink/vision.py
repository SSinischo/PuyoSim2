"""From a camera frame to what is in every cell.

1. ``Rectifier`` warps the screen (four corners in the raw frame) to a flat CANON_W x CANON_H image.
   With a capture card the corners are the frame corners and this is a plain resize.
2. ``ColorModel`` names the colour of a patch by its nearest prototype in Lab space.
3. ``Reader`` samples the centre of every field cell and of the next-queue blobs.

Cell classes: 0 empty, 1-5 a blob colour (as numbered by the prototypes), 6 garbage, -1 unknown.
"""
from __future__ import annotations

import cv2
import numpy as np

from chainbot.rules import W, VIS

from . import CANON_W, CANON_H
from .layout import Layout

UNKNOWN = -1
SUB = 8                 # pixels per cell after down-sampling a field
CORE = slice(2, 6)      # the centre of a down-sampled cell that is averaged


class Rectifier:
    def __init__(self, corners, size=(CANON_W, CANON_H)):
        self.size = size
        self.set_corners(corners)

    def set_corners(self, corners):
        self.corners = [[float(a), float(b)] for a, b in corners]
        self._m = None
        self._shape = None

    def is_identity(self):
        return self.corners == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    def warp(self, frame):
        h, w = frame.shape[:2]
        cw, ch = self.size
        if self.is_identity():
            return frame if (w, h) == (cw, ch) else cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA)
        if self._m is None or self._shape != (w, h):
            src = np.float32([[x * (w - 1), y * (h - 1)] for x, y in self.corners])
            dst = np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])
            self._m = cv2.getPerspectiveTransform(src, dst)
            self._shape = (w, h)
        return cv2.warpPerspective(frame, self._m, (cw, ch), flags=cv2.INTER_LINEAR)


def bgr_to_lab(bgr):
    """(N, 3) BGR 0-255 -> (N, 3) OpenCV Lab (all channels 0-255)."""
    a = np.asarray(bgr, dtype=np.float32).reshape(-1, 1, 3)
    a = np.clip(a, 0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


class ColorModel:
    def __init__(self, cfg: dict):
        self.protos = [dict(p) for p in cfg["prototypes"]]
        self.wl = float(cfg.get("lightness_weight", 0.3))
        self.max_dist = float(cfg.get("max_distance", 60.0))
        self._build()

    def _build(self):
        self.kinds = np.array([int(p["kind"]) for p in self.protos], dtype=np.int8)
        self.lab = bgr_to_lab([p["bgr"] for p in self.protos]) if self.protos else np.zeros((0, 3), np.float32)

    def classify(self, bgr):
        """bgr (N, 3) -> (kinds (N,) int8, confidence (N,) in 0-1). Unknown where nothing is close."""
        lab = bgr_to_lab(bgr)
        if len(self.protos) == 0:
            return np.full(len(lab), UNKNOWN, np.int8), np.zeros(len(lab), np.float32)
        d = lab[:, None, :] - self.lab[None, :, :]
        dist = np.sqrt(self.wl * d[:, :, 0] ** 2 + d[:, :, 1] ** 2 + d[:, :, 2] ** 2)
        order = np.argsort(dist, axis=1)
        best = order[:, 0]
        d1 = dist[np.arange(len(lab)), best]
        kinds = self.kinds[best].copy()
        # confidence: how much closer the winner is than the nearest prototype of another kind
        d2 = np.full(len(lab), 1e9, np.float32)
        for j in range(1, order.shape[1]):
            other = self.kinds[order[:, j]] != kinds
            dj = dist[np.arange(len(lab)), order[:, j]]
            d2 = np.where(other & (d2 > 1e8), dj, d2)
        conf = np.clip((d2 - d1) / np.maximum(d2 + d1, 1e-6), 0.0, 1.0)
        kinds[d1 > self.max_dist] = UNKNOWN
        return kinds, conf.astype(np.float32)

    def add_sample(self, kind, bgr, name=None):
        names = {0: "empty", 1: "red", 2: "green", 3: "blue", 4: "yellow", 5: "purple", 6: "garbage"}
        self.protos.append({"name": name or names.get(int(kind), "sample"), "kind": int(kind),
                            "bgr": [int(round(float(v))) for v in bgr]})
        self._build()

    def clear_kind(self, kind):
        self.protos = [p for p in self.protos if int(p["kind"]) != int(kind)]
        self._build()

    def to_cfg(self):
        return {"prototypes": self.protos, "lightness_weight": self.wl, "max_distance": self.max_dist}


def _px(rect, w, h):
    x0 = int(round(rect[0] * w))
    y0 = int(round(rect[1] * h))
    x1 = max(x0 + 1, int(round(rect[2] * w)))
    y1 = max(y0 + 1, int(round(rect[3] * h)))
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


class PlayerReading:
    __slots__ = ("cells", "conf", "bgr", "next", "next_bgr")


class Reading:
    __slots__ = ("players", "t")


class Reader:
    def __init__(self, layout: Layout, colors: ColorModel):
        self.layout = layout
        self.colors = colors

    def field_bgr(self, canon, pl):
        """Mean colour of the centre of each cell: array (W, VIS, 3), row 0 at the bottom."""
        h, w = canon.shape[:2]
        x0, y0, x1, y1 = _px(pl.field, w, h)
        roi = canon[y0:y1, x0:x1]
        small = cv2.resize(roi, (W * SUB, VIS * SUB), interpolation=cv2.INTER_AREA).astype(np.float32)
        cells = small.reshape(VIS, SUB, W, SUB, 3)[:, CORE, :, CORE, :].mean(axis=(1, 3))     # (rows from top, W, 3)
        return cells[::-1].transpose(1, 0, 2)

    def patch_bgr(self, canon, rect):
        h, w = canon.shape[:2]
        x0, y0, x1, y1 = _px(rect, w, h)
        return canon[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)

    def read(self, canon, t=0.0) -> Reading:
        r = Reading()
        r.t = t
        r.players = []
        for pl in self.layout.players:
            pr = PlayerReading()
            bgr = self.field_bgr(canon, pl)
            kinds, conf = self.colors.classify(bgr.reshape(-1, 3))
            pr.bgr = bgr
            pr.cells = kinds.reshape(W, VIS)
            pr.conf = conf.reshape(W, VIS)
            nb = np.array([[self.patch_bgr(canon, pair["axis"]), self.patch_bgr(canon, pair["partner"])]
                           for pair in pl.next], dtype=np.float32)
            nk, _ = self.colors.classify(nb.reshape(-1, 3))
            pr.next_bgr = nb
            pr.next = [(int(nk[2 * i]), int(nk[2 * i + 1])) for i in range(len(pl.next))]
            r.players.append(pr)
        return r
