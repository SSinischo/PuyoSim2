"""Builds chainbot/tetris/openbook.json, the opening book the Tetris AIs follow (see chainbot/tetris/openbook.py),
from the opener boards in chainbot/tetris/openers.json (four.lol and the Hard Drop wiki).

Each board is split into slots (whole pieces of its letters) and kept as a stage when:
- every letter splits into whole pieces and no piece type appears more than three times;
- it starts a game (no X cells, at least five pieces) or continues one (X cells, at least three pieces);
- it can be built: some order places every piece resting where it is drawn and reachable from the spawn
  with the game's movement, the T that completes rows twisting in (a T-spin) unless the board is a
  perfect clear, rows clearing as they fill.
Copies, mirror images and boards that another board of the same opener contains (the steps the pages draw
on the way to the full shape) are dropped. A stage continues into the stages of the same opener whose X
cells are exactly what it leaves.

Run: .venv\\Scripts\\python -m tools.build_openbook [--show]
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chainbot.tetris import openbook as ob  # noqa: E402
from chainbot.tetris.rules import PIECE_NAMES, T  # noqa: E402

SRC = os.path.join(ROOT, "chainbot", "tetris", "openers.json")
OUT = os.path.join(ROOT, "chainbot", "tetris", "openbook.json")
MAX_ROWS = 12

# names players use for some boards (Hard Drop wiki: TKI 3's three ways of placing the J, DT Cannon's bases)
NAMED = {
    "TKI#9": "TKI 3, Fonzie", "TKI#10": "TKI 3, Flat Top", "TKI#11": "TKI 3, Castle Top", "TKI#40": "TKI 3, Flat Top",
    "DT Cannon#0": "LS base", "DT Cannon#1": "JZ base", "DT Cannon#10": "TSZ base",
    "New DT Cannon#0": "LS base", "New DT Cannon#1": "JZ base",
}
# section names of the source pages that say nothing about the board
GENERIC = {"", "Follow-up Variations", "Basic Shape", "Tip", "Notes", "Opening C-Spin"}


def label(opener, sid, section):
    if sid in NAMED:
        return NAMED[sid]
    parts = [p.strip() for p in section.split(">")]
    parts = [p for p in parts if p not in GENERIC and not p.endswith("as an Opener") and p != opener]
    return " · ".join(parts)


def residue(fixed, slots):
    m = fixed
    for _, s in slots:
        m |= s
    while True:
        rows = ob.full_rows(m)
        if not rows:
            return m
        m = ob.drop_rows(m, rows)


def canon(fixed, slots):
    return fixed, tuple(sorted(slots))


def mirrored(fixed, slots):
    return ob.mirror_mask(fixed), [(ob.MIRROR_PIECE[p], ob.mirror_mask(m)) for p, m in slots]


def main():
    show = "--show" in sys.argv
    with open(SRC, encoding="utf-8") as f:
        src = json.load(f)["openers"]
    placer = ob.Placer(True)
    out_stages, report = [], []
    for o in src:
        name = o["name"]
        kept = []
        seen = set()
        why = {}
        for k, b in enumerate(o.get("boards", [])):
            rows = [r[:10].ljust(10, ".") for r in b["rows"]]
            while rows and rows[-1] == "." * 10:
                rows.pop()
            if not rows or len(rows) > MAX_ROWS:
                why["too tall"] = why.get("too tall", 0) + 1
                continue
            dec = ob.decompose(rows)
            if dec is None:
                why["not whole pieces"] = why.get("not whole pieces", 0) + 1
                continue
            fixed, slots = dec
            counts = [sum(1 for p, _ in slots if p == q) for q in range(7)]
            if max(counts) > 3 or len(slots) > 14:
                why["too many of a piece"] = why.get("too many of a piece", 0) + 1
                continue
            if (not fixed and len(slots) < 5) or (fixed and len(slots) < 3):
                why["a step, not a stage"] = why.get("a step, not a stage", 0) + 1
                continue
            key = canon(fixed, slots)
            mkey = canon(*mirrored(fixed, slots))
            if key in seen or mkey in seen:
                why["copy"] = why.get("copy", 0) + 1
                continue
            res = residue(fixed, slots)
            pc = res == 0
            order = ob.build_order(fixed, slots, placer, need_spin=not pc)
            plain_t = pc
            if order is None:
                why["cannot be built"] = why.get("cannot be built", 0) + 1
                continue
            seen.add(key)
            kept.append(dict(fixed=fixed, slots=slots, res=res, label=b.get("section", ""), src=b.get("src", ""),
                             order=order, plain_t=plain_t, k=k))
        # drop the steps: a stage whose slots are all in another stage with the same X cells (either side)
        def contains(big, small):
            for fx, sl in ((big["fixed"], big["slots"]), mirrored(big["fixed"], big["slots"])):
                if fx == small["fixed"] and set(small["slots"]) < set(sl):
                    return True
            return False
        # continuations by leftovers
        for a in kept:
            a["next"] = []
            for j, b in enumerate(kept):
                if b is a or not b["fixed"]:
                    continue
                if b["fixed"] == a["res"] or ob.mirror_mask(b["fixed"]) == a["res"]:
                    a["next"].append(j)
        has_prev = set(j for a in kept for j in a["next"])
        final = []
        for i, a in enumerate(kept):
            if any(b is not a and contains(b, a) for b in kept) and not a["next"] and i not in has_prev:
                why["a step of a bigger board"] = why.get("a step of a bigger board", 0) + 1
                continue
            final.append(i)
        ids = {i: f"{name}#{kept[i]['k']}" for i in final}
        for i in final:
            a = kept[i]
            st = dict(id=ids[i], opener=name, label=label(name, ids[i], a["label"]),
                      rows=ob.rows_text(a["fixed"], a["slots"]),
                      next=[ids[j] for j in a["next"] if j in ids], src=a["src"])
            if a["plain_t"]:
                st["plain_t"] = True
            out_stages.append(st)
        n_first = sum(1 for i in final if not kept[i]["fixed"])
        report.append(f"{name}: {len(final)} stages ({n_first} first-bag), dropped "
                      + ", ".join(f"{v} {k}" for k, v in sorted(why.items())))
        if show:
            for i in final:
                a = kept[i]
                print(f"--- {ids[i]} [{a['label']}] {'first' if not a['fixed'] else 'continues'}"
                      f"{' PC' if a['plain_t'] else ''} -> {[ids[j] for j in a['next'] if j in ids]}")
                order = "".join(PIECE_NAMES[a["slots"][s][0]] for s in a["order"])
                for r in reversed(ob.rows_text(a["fixed"], a["slots"])):
                    print("    " + r)
                print(f"    order {order}")
    openers = [dict(name=o["name"], about=o.get("about", ""), source=o.get("source", "")) for o in src
               if any(s["opener"] == o["name"] for s in out_stages)]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(note="Built by tools/build_openbook.py from openers.json. Rows bottom first; X = cells "
                            "earlier stages left, letters = the pieces this stage places (each group of four "
                            "is one piece).", openers=openers, stages=out_stages), f, ensure_ascii=False, indent=0)
    print("\n".join(report))
    print(f"wrote {OUT}: {len(out_stages)} stages")


if __name__ == "__main__":
    main()
