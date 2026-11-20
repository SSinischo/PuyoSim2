"""Game statistics of a player (Puyo or Tetris), shared by the play screen, the session log and replays."""
from __future__ import annotations


def _rate(n, frames):
    return n / max(1e-9, frames / 60.0)


def player_rows(p, frame) -> dict:
    """{label: text} for one player (Puyo or Tetris)."""
    secs = max(1e-9, frame / 60.0)
    mins = secs / 60.0
    rows = {}
    if p.kind == "tetris":
        attack = sum(p.chains)
        rows["Pieces"] = f"{p.moves} · {_rate(p.moves, frame):.2f}/s"
        rows["Lines"] = str(p.lines)
        rows["Attack"] = f"{attack} · {attack / mins:.0f}/min · {attack / max(1, p.moves):.2f}/pc" if p.moves else "0"
        rows["T-spins"] = f"{p.tspins}" + (f" · {p.tsts} triple{'s' if p.tsts != 1 else ''}" if p.tsts else "")
        rows["Tetrises"] = str(p.tetrises)
        rows["Back-to-back"] = f"{p.b2b_clears}" + (" · on" if p.b2b else "")
        rows["Best combo"] = str(p.max_chain)
        rows["Perfect clears"] = str(p.pcs)
        opp = p.m.opponent(p)
        unit = "nuisance" if (opp is not None and opp.kind == "puyo") else "lines"
        rows["Sent"] = f"{p.sent} {unit}"
        rows["Received"] = f"{p.received} lines"
    else:
        fired = [c for c in p.chains if c >= 2]
        rows["Pairs"] = f"{p.moves} · {_rate(p.moves, frame):.2f}/s"
        rows["Chains (2+)"] = str(len(fired))
        rows["Best chain"] = str(p.max_chain)
        rows["Average chain"] = f"{sum(fired) / len(fired):.1f}" if fired else "-"
        rows["All clears"] = str(getattr(p, "all_clears", 0))
        rows["Sent"] = f"{p.sent} nuisance"
        rows["Received"] = f"{p.received} nuisance"
        rows["Score"] = f"{p.score:,}"
    return rows
