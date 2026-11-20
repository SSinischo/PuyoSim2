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
    head = "".join(f"<th align='left' style='padding-right:8px'>{n}</th>" for n in names)
    out = [f"<table cellspacing='0' cellpadding='1'><tr><th></th>{head}</tr>"]
    for lab in labels:
        cells = "".join(f"<td style='padding-right:10px'>{c.get(lab, '')}</td>" for c in cols)
        out.append(f"<tr><td style='color:{theme.INK2_HEX}; padding-right:8px'>{lab}</td>{cells}</tr>")
    out.append("</table>")
    secs = m.frame // 60
    out.append(theme.span(f"{secs // 60}:{secs % 60:02d} of play", theme.INK2))
    return "".join(out)
