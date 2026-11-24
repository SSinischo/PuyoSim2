"""Tests for board drawing helpers (pop preview detection and smooth glow curve)."""
import numpy as np

from chainbot import core
from chainbot.engine import Piece
from chainbot.rules import VIS
from chainbot.ui.board import pop_preview, pop_preview_glow, POP_PREVIEW_PERIOD


def test_pop_preview_marks_popping_group_and_excludes_garbage():
    b = core.new_board()
    b[2, 0] = 6                         # adjacent garbage: must not flash
    b[3, 0] = 5
    b[3, 1] = 5
    b[4, 0] = 5                         # 3-purple group

    pc = Piece(5, 1)
    pc.x, pc.rot = 4, 0                 # purple axis lands at (4, 1), completing the 4-group
    mark = pop_preview(b, pc)
    assert mark is not None
    assert mark[3, 0] == 1 and mark[3, 1] == 1 and mark[4, 0] == 1 and mark[4, 1] == 1
    assert mark[2, 0] == 0              # adjacent garbage stays unmarked
    assert mark[4, 2] == 0              # non-popping red partner stays unmarked

    # Shifting away so nothing pops returns None
    pc.x = 0
    assert pop_preview(b, pc) is None


def test_pop_preview_handles_split_pair_and_hidden_row():
    b = core.new_board()
    b[1, 0:3] = 1                       # 3 reds in col 1
    b[2, 0:3] = 2                       # 3 greens in col 2
    pc = Piece(1, 2)
    pc.x, pc.rot = 1, 1                 # axis in col 1, partner in col 2 -> both groups pop
    mark = pop_preview(b, pc)
    assert mark is not None
    assert int(mark[1, 0:4].sum()) == 4
    assert int(mark[2, 0:4].sum()) == 4

    # A 4th blob landing in the hidden row (y == VIS) does not pop
    b2 = core.new_board()
    for y in range(VIS - 3):
        b2[0, y] = 3 if y % 2 == 0 else 4
    b2[0, VIS - 3:VIS] = 1              # 3 reds at rows 9, 10, 11
    pc2 = Piece(1, 2)
    pc2.x, pc2.rot = 0, 0               # red lands at row 12 (hidden row)
    assert pop_preview(b2, pc2) is None


def test_pop_preview_glow_is_smooth_and_periodic():
    vals = [pop_preview_glow(f) for f in range(int(POP_PREVIEW_PERIOD) + 1)]
    assert np.isclose(vals[0], vals[-1])
    assert min(vals) > 0.0 and max(vals) <= 1.0
    assert vals[int(POP_PREVIEW_PERIOD // 2)] > vals[0]
    # Smooth step-to-step change (no abrupt binary jump)
    diffs = np.abs(np.diff(vals))
    assert float(diffs.max()) < 0.08


def test_tetris_popup_separates_clear_and_combo_and_tags_effects():
    from chainbot.tetris.rules import TS_NONE, TS_MINI, TS_FULL
    from chainbot.ui.tboard import tetris_popup_parts

    single_combo = tetris_popup_parts(dict(lines=1, spin=TS_NONE, b2b=False, combo=2, pc=False, frame=10))
    assert single_combo["title"] == "SINGLE"
    assert single_combo["combo_text"] == "2 COMBO"
    assert single_combo["effect"] == "normal"

    tetris = tetris_popup_parts(dict(lines=4, spin=TS_NONE, b2b=True, combo=1, pc=False, frame=20))
    assert tetris["title"] == "TETRIS"
    assert tetris["combo_text"] == "1 COMBO"
    assert tetris["b2b"] is True
    assert tetris["effect"] == "tetris"

    tsd = tetris_popup_parts(dict(lines=2, spin=TS_FULL, b2b=True, combo=3, pc=True, frame=30))
    assert tsd["title"] == "T-SPIN DOUBLE"
    assert tsd["combo_text"] == "3 COMBO"
    assert tsd["b2b"] is True and tsd["pc"] is True
    assert tsd["effect"] == "tspin"

    mini = tetris_popup_parts(dict(lines=1, spin=TS_MINI, b2b=False, combo=0, pc=False, frame=40))
    assert mini["title"] == "MINI T-SPIN SINGLE"
    assert mini["combo_text"] == ""
    assert mini["effect"] == "tspin"


def test_puyo_pop_origin_uses_popped_group_location_and_color():
    from chainbot.session import _puyo_pop_origin

    b = core.new_board()
    b[4, 0] = 3
    b[4, 1] = 3
    b[5, 0] = 3
    b[5, 1] = 3
    b[3, 0] = 6                         # adjacent garbage must be ignored
    mark = np.zeros_like(b)
    _, popped = core.find_pops(b, mark, 1)
    assert popped == 4

    col, row, color = _puyo_pop_origin(b, mark)
    assert color == 3
    assert np.isclose(col, 4.5)
    assert np.isclose(row, 0.5)


def test_puyo_and_tetris_popups_position_color_and_render():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from chainbot.tetris.rules import TS_NONE, TS_FULL
    from chainbot.ui import theme
    from chainbot.ui.board import FieldPainter, puyo_popup_state, draw_puyo_popup
    from chainbot.ui.tboard import TFieldPainter, SCALE, draw_tetris_popup

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None

    img = QImage(320, 480, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    fp = FieldPainter(p, 40.0, 20.0, 36.0)

    low_left = {"text": "1-chain", "frame": 100, "chain": 1, "col": 0.5, "row": 1.0, "color": 1}
    high_right = {"text": "2-chain!", "frame": 100, "chain": 2, "col": 4.5, "row": 7.0, "color": 3}

    st_ll_0 = puyo_popup_state(fp, low_left, 100)
    st_ll_20 = puyo_popup_state(fp, low_left, 120)
    st_hr_0 = puyo_popup_state(fp, high_right, 100)

    assert st_ll_0 is not None and st_ll_20 is not None and st_hr_0 is not None
    assert st_ll_0["color"] == theme.BLOB[1]
    assert st_hr_0["color"] == theme.BLOB[3]
    # Moves upward over time and originates at different locations for different pops
    assert st_ll_20["cy"] < st_ll_0["cy"]
    assert st_ll_0["cx"] < st_hr_0["cx"]
    assert st_hr_0["cy"] < st_ll_0["cy"]
    # Clamped within the visible field
    r = fp.rect()
    assert r.left() <= st_ll_0["cx"] <= r.right()
    assert r.top() <= st_ll_20["cy"] <= r.bottom()

    draw_puyo_popup(p, fp, low_left, 105)
    draw_puyo_popup(p, fp, high_right, 110)

    tfp = TFieldPainter(p, 40.0, 56.0, 36.0 * SCALE)
    for popup in (
        dict(lines=1, spin=TS_NONE, b2b=False, combo=2, pc=False, frame=100),
        dict(lines=2, spin=TS_FULL, b2b=True, combo=3, pc=False, frame=100),
        dict(lines=4, spin=TS_NONE, b2b=True, combo=1, pc=True, frame=100),
    ):
        draw_tetris_popup(p, tfp, 36.0, popup, 104)
    p.end()

