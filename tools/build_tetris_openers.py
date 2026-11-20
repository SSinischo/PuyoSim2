"""Builds chainbot/tetris/openers.json, the Tetris opener boards the AIs learn from, from the two
community references that publish them as diagrams:

- four.lol (https://four.lol): the fumen codes of each opener page (bags, continuations, PC routes), read
  from the site's page data. Sections showing the opener over garbage or in the middle game are skipped.
- Hard Drop wiki, "Opener" (https://harddrop.com/wiki/Opener): the openers four.lol does not cover, read
  cell by cell from the page's diagrams (12-pixel cells, one 10-wide field per frame).

On every board grey cells are what earlier bags left (they must already be on the field) and coloured cells
are what the stage adds. Run: .venv\\Scripts\\python -m tools.build_tetris_openers
"""
from __future__ import annotations

import colorsys
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chainbot.tetris.fumen import decode  # noqa: E402

OUT = os.path.join(ROOT, "chainbot", "tetris", "openers.json")
UA = {"User-Agent": "Mozilla/5.0"}

# name, four.lol page, sections kept (prefixes of "h2 > h3 > ..."; "*" = all; "" = the top of the page),
# sections skipped, description
FOUR = [
    ("TKI", "openers/tki", ["*"], ["Using TKI"],
     "a T-spin double from the first bag (TKI 3), with the Fonzie, flat-top and castle-top continuations"),
    ("DT Cannon", "methods/dt-cannon", ["DT Cannon as an Opener"], [],
     "a T-spin double straight into a T-spin triple, for an early L+S or J+Z"),
    ("PCO", "perfect-clears/opener", ["", "Solutions", "Recovery"], [],
     "the Perfect Clear Opener: a 4-line perfect clear with I on hold, recoveries when it fails"),
    ("Hachispin", "openers/hachispin", ["*"], [], "T-spin single, T-spin triple, then a perfect clear"),
    ("MKO", "openers/mko", ["*"], [], "stacking that leaves a perfect clear or T-spin doubles"),
    ("C-Spin", "methods/triple-double", ["Opening C-Spin"], [], "a T-spin triple into a T-spin double"),
    ("BT Cannon", "methods/bt-cannon", ["BT Cannon as an Opener"], [],
     "BT Cannon, C-Spin and perfect clear loop"),
    ("Mr. T-Spin's STD", "openers/mr-tspin", ["*"], [],
     "T-spin single, triple, double for an early S or Z (and the Nosomi Cannon variant)"),
    ("Albatross", "openers/albatross", ["*"], [], "an air T-spin double, T-spin triple and T-spin double"),
    ("Gamushiro", "openers/gamushiro", ["*"], [], "T-spin triple, T-spin double or single, perfect clear"),
    ("New DT Cannon", "openers/new-dt-cannon", ["*"], ["Notes"],
     "a 5-bag TSD, TST, TSD, Tetris, perfect clear loop based on DT Cannon"),
    ("Sailboat", "openers/sailboat", ["*"], [], "T-spin single, single, triple"),
    ("SD PC", "openers/sd-pc", ["*"], [], "T-spin single, double, then a perfect clear"),
    ("TT PC", "openers/tt-pc", ["*"], [], "a T-spin triple and a perfect clear"),
    ("Black Tea Cannon", "openers/black-tea-cannon", ["*"], [], "two T-spin doubles, then a 6 or 8-high perfect clear"),
    ("Viper", "openers/viper", ["*"], [], "a T-spin double and an almost certain perfect clear"),
]

# name, Hard Drop section, image file names, description
HARDDROP = [
    ("Ajanba TSD", "Ajanba TSD", ["Opener_ajanbatki_1.png", "Opener_ajanbatki_2.png", "Opener_ajanbatki_3.png"],
     "TKI with the I one column right: two T-spin doubles in two bags, then a perfect clear chance"),
    ("Pokemino's STD", "Pokemino's STD", ["Opener_pokemino_1.png", "Opener_pokemino_2.png", "Opener_pokemino_3.png"],
     "T-spin single, triple, double for an early L or J"),
    ("Number One", "Number One", [f"Opener_numberone_{k}.png" for k in range(1, 9)],
     "an early-O opener with a T-spin double and stacked follow-ups"),
    ("Pelican", "Pelican", ["Opener_pelican_1.png", "Opener_pelican_2.png", "Opener_pelican_3.png"],
     "an early S, Z or T opener: T-spin double then T-spin triple"),
    ("Hummingbird", "Hummingbird", ["Opener_subscriber_5.png", "Opener_subscriber_6.png"],
     "an early S, Z or T opener with a T-spin double and a T-spin triple"),
]
HD_PAGE = "https://harddrop.com/wiki/Opener"


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def four_boards(page, keep, skip):
    url = f"https://four.lol/page-data/{page}/page-data.json"
    body = json.loads(fetch(url))["result"]["data"]["mdx"]["body"]
    tok = re.compile(r'mdx\("(h[2-5])", (?:\{[^}]*\}|null), "([^"]*)"|data: "([vV]115@[^"]+)"')
    head = {}
    out = []
    for m in tok.finditer(body):
        if m.group(1):
            lv = int(m.group(1)[1])
            head = {k: t for k, t in head.items() if k < lv}
            head[lv] = m.group(2)
            continue
        title = " > ".join(head[k] for k in sorted(head))
        if any(title.startswith(s) for s in skip if s):
            continue
        if "*" not in keep and not any((title.startswith(k) if k else title == "") for k in keep):
            continue
        try:
            pages = decode(m.group(3))
        except Exception as e:                     # a code this decoder cannot read: skipped
            print(f"  skipped a fumen in {page} [{title}]: {e}")
            continue
        for p in pages:
            for rows in (p.placed,):
                if rows:
                    out.append(dict(rows=rows, src=f"https://four.lol/{page}", section=title))
    return out


def _classify(c):
    h, s, v = colorsys.rgb_to_hsv(c.redF(), c.greenF(), c.blueF())
    if s < 0.18:
        return "." if v > 0.9 else "X"
    deg = h * 360
    for lim, name in ((15, "Z"), (45, "L"), (70, "O"), (160, "S"), (205, "I"), (255, "J"), (340, "T")):
        if deg < lim:
            return name
    return "Z"


def hd_boards(name, files, html):
    from PySide6.QtGui import QImage
    out = []
    for f in files:
        m = re.search(r'src="(https://cdn\.harddrop\.com/[^"]*/' + re.escape(f) + ')"', html)
        if not m:
            print(f"  {f} not found on the Hard Drop page")
            continue
        data = fetch(m.group(1))
        im = QImage()
        im.loadFromData(data)
        borders = [y for y in range(im.height())
                   if all(abs(im.pixelColor(x, y).red() - 0x99) < 12 and abs(im.pixelColor(x, y).blue() - 0x99) < 12
                          for x in (40, 70, 100))]
        bands = [(a, b) for a, b in zip(borders, borders[1:]) if b - a > 12]
        for k in range((im.width() - 2) // 132):
            x0 = 7 + 132 * k
            for top, bottom in bands:
                y_end = bottom - 3
                rows = (y_end - (top + 4)) // 12
                field = ["".join(_classify(im.pixelColor(x0 + 12 * c + 6, y_end - 12 * r - 6)) for c in range(10))
                         for r in range(rows)]
                while field and field[-1] == "." * 10:
                    field.pop()
                if field:
                    out.append(dict(rows=field, src=m.group(1), section=name))
    return out


def main():
    from PySide6.QtGui import QGuiApplication
    app = QGuiApplication.instance() or QGuiApplication([])   # noqa: F841 (QImage needs an application)
    openers = []
    for name, page, keep, skip, about in FOUR:
        boards = four_boards(page, keep, skip)
        print(f"{name}: {len(boards)} boards from four.lol/{page}")
        openers.append(dict(name=name, about=about, source=f"https://four.lol/{page}", boards=boards))
    html = fetch(HD_PAGE).decode("utf-8", "replace")
    for name, section, files, about in HARDDROP:
        boards = hd_boards(name, files, html)
        print(f"{name}: {len(boards)} boards from the Hard Drop wiki")
        anchor = section.replace(" ", "_").replace("'", "%27")
        openers.append(dict(name=name, about=about, source=f"{HD_PAGE}#{anchor}", boards=boards))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(note="Built by tools/build_tetris_openers.py. Rows bottom first; X = cells earlier bags "
                            "left (required), letters = cells this stage adds.", openers=openers),
                  f, ensure_ascii=False, indent=0)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
