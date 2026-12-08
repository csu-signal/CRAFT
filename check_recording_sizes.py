"""Step 1a: do the recordings' target views mark large blocks (size 2)?

For every game, counts the target-view entries with size 2, and for every wall
cell-layer whose TARGET block is large, what size the director's view shows there.
A large block whose partner cell lies on the same wall should show size 2; one whose
partner is off the wall shows size 1 by design (no director sees both halves).

    python check_recording_sizes.py craft_recordings_games.json
"""
import json
import sys
from collections import Counter

STATED = {"D1": ["(0,0)", "(1,0)", "(2,0)"], "D2": ["(0,0)", "(0,1)", "(0,2)"], "D3": ["(0,2)", "(1,2)", "(2,2)"]}
CNAME = {"r": "red", "b": "blue", "g": "green", "y": "yellow", "o": "orange"}

DATA = json.load(open(sys.argv[1]))


def view_order(g, d):
    """Cell order of d's view rows: the stated order or its reverse, whichever matches the target colours."""
    def hits(cells):
        n = 0
        for k in range(3):
            row = g["views"][d].get(f"row_{k}") or []
            for i, c in enumerate(cells):
                st = g["target"].get(c) or []
                want = CNAME.get(st[k][0]) if k < len(st) else None
                got = (row[i] or {}).get("color") if i < len(row) and row[i] else None
                n += (want or None) == (got or None)
        return n
    s = STATED[d]
    return s if hits(s) >= hits(s[::-1]) else s[::-1]


entries, size2, orders = Counter(), Counter(), Counter()
large = Counter()          # (director, partner on wall?, view size) for target-large cell-layers
for g in DATA["games"]:
    for d in STATED:
        cells = view_order(g, d)
        orders[(d, "stated" if cells == STATED[d] else "reversed")] += 1
        for k in range(3):
            row = g["views"][d].get(f"row_{k}") or []
            for i, c in enumerate(cells):
                e = row[i] if i < len(row) else None
                if not e or not e.get("color"):
                    continue
                entries[d] += 1
                size2[d] += e.get("size", 1) == 2
                st = g["target"].get(c) or []
                if k < len(st) and st[k][1] == "l":
                    nbrs = [cells[j] for j in (i - 1, i + 1) if 0 <= j < 3]
                    on_wall = any(k < len(g["target"].get(n) or []) and (g["target"][n])[k] == st[k] for n in nbrs)
                    large[(d, on_wall, e.get("size", 1))] += 1

print(f"games: {len(DATA['games'])}")
print("view row order (matched by colour):", dict(orders))
print(f"\n{'':<4}{'entries':>9}{'size 2':>9}   target-large cells: partner on wall -> size 2 / size 1"
      f"   partner off wall -> size 2 / size 1")
for d in STATED:
    print(f"{d:<4}{entries[d]:>9}{size2[d]:>9}   {large[(d, True, 2)]:>27} / {large[(d, True, 1)]:<6}"
          f"{large[(d, False, 2)]:>27} / {large[(d, False, 1)]}")
tot2, on_wall = sum(size2.values()), sum(large[(d, True, s)] for d in STATED for s in (1, 2))
print()
if tot2 == 0 and on_wall:
    print("RESULT: no size-2 entries although large blocks lie on the walls -> the recordings have the item 3 bug.")
elif on_wall and sum(large[(d, True, 1)] for d in STATED) == 0:
    print("RESULT: every large block with both halves on one wall shows size 2 -> the recordings are unaffected by item 3.")
else:
    print("RESULT: mixed -- some on-wall large blocks show size 1; inspect the table before using the recordings.")
