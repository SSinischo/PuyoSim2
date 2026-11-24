"""Live game statistics for the play screen: one column per player, Puyo or Tetris."""
from __future__ import annotations

from . import theme
from ..gamestats import player_rows  # noqa: E402


def stats_html(session) -> str:
    m = session.match
    cols = [player_rows(p, m.frame) for p in m.players]
    labels = []
    for c in cols:
        for k in c:
            if k not in labels:
                labels.append(k)
    names = [n if len(n) <= 13 else n[:12] + "…" for n in session.names]
    head = "".join(f"<th align='right' style='padding-left:10px; color:{theme.INK_HEX}'>{n}</th>" for n in names)
    out = [f"<table width='100%' cellspacing='0' cellpadding='2'><tr><th></th>{head}</tr>"]
    for lab in labels:
        cells = "".join(f"<td align='right' style='padding-left:10px'>{c.get(lab, '')}</td>" for c in cols)
        out.append(f"<tr><td style='color:{theme.INK2_HEX}; padding-right:6px'>{lab}</td>{cells}</tr>")
    out.append("</table>")
    return "".join(out)
