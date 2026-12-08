"""Does a public cue identify half-visible small-for-large requests at the shared corners?

For every placement request at a shared corner, (0,0) (D1 and D2) or (0,2) (D2 and D3),
that is small or gives no size, look at what the OTHER corner director said in the same
turn and the --window turns before it (all public at decision time), with the same colour
and layer:
  pair   it requested that colour at the corner AND at its own wall cell next to the corner
         (how a large block looks to a director shown two size-1 entries, as in the recordings)
  large  it requested that colour at the corner as a large block (how it looks once sizes
         are shown, as in fixed-harness games)
The truth comes from the target and its spans (privileged, only to score the cue):
  R3          the target is a large block of that colour whose other half is off the
              requesting director's wall (the small request is wrong)
  own-wall    a large block of that colour with both halves on the requester's wall
  small       a small block of that colour (the small request is right)
  wrong       another colour, or no block at that layer
Directors' cells are read in the frame their colours came from: D2 and D3 reversed in the
recordings (default), none reversed in fixed-harness games (--reversed-dirs "").

    python check_size_signal.py --games craft_recordings_games.json --structures structures_dataset_20.json
    python check_size_signal.py --games <viewer.html> --structures ... --reversed-dirs ""
"""
import argparse
import contextlib
import io
import json
import os
import re
import runpy
import sys
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--games", required=True, nargs="+")
ap.add_argument("--structures", required=True)
ap.add_argument("--window", type=int, default=3)
ap.add_argument("--columns", nargs="*", default=None)
ap.add_argument("--reversed-dirs", default="D2,D3")
ap.add_argument("--frame-check", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frame_check.py"))
args = ap.parse_args()

_argv = sys.argv
sys.argv = [args.frame_check, "--games", args.games[0]]
with contextlib.redirect_stdout(io.StringIO()):
    FC = runpy.run_path(args.frame_check)
sys.argv = _argv
extract, STATED = FC["extract"], FC["STATED"]
REV = {d.strip() for d in args.reversed_dirs.split(",") if d.strip()}
FRAME = {d: (STATED[d][::-1] if d in REV else STATED[d]) for d in STATED}
CORNER = {"(0,0)": ("D1", "D2"), "(0,2)": ("D2", "D3")}
NEXT_TO = {("(0,0)", "D1"): "(1,0)", ("(0,0)", "D2"): "(0,1)",
           ("(0,2)", "D2"): "(0,1)", ("(0,2)", "D3"): "(1,2)"}

STRUCT = {s["id"]: s for s in json.load(open(args.structures))}
PARTNER = {(sid, c, int(L)): o for sid, s in STRUCT.items() for L, pairs in s["spans"].items()
           for a, b in pairs for c, o in ((a, b), (b, a))}


def load(path):
    if path.endswith(".json"):
        return json.load(open(path))
    html = open(path, encoding="utf-8", errors="replace").read()
    script = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)[0]
    i = script.find("const DATA = ") + len("const DATA = ")
    return json.JSONDecoder().raw_decode(script[i:])[0]


tab = Counter()
n_games = n_mismatch = 0
for path in args.games:
    data = load(path)
    for g in data["games"]:
        sid = g["structure_id"]
        if sid not in STRUCT:
            continue
        tgt = STRUCT[sid]["structure"]
        if g.get("target") and g["target"] != tgt:     # game played on another structure set
            n_mismatch += 1
            continue
        for col in (args.columns or data["columns"]):
            x = g["columns"].get(col)
            if not x:
                continue
            n_games += 1
            claims = []                       # (turn, director, cell, layer, colour, size)
            for t in x["turns"]:
                for d in STATED:
                    text = ((t.get("messages") or {}).get(d) or {}).get("text") or ""
                    for m in (extract(text, d) if text.strip() else []):
                        if m["intent"] != "request" or m["layer"] is None:
                            continue
                        cell = m.get("cell_abs") or (FRAME[d][m["pos"]] if m["pos"] is not None else None)
                        if cell:
                            claims.append((int(t["turn"]), d, cell, m["layer"], m["color"], m["size"]))
            for (tn, a, cell, L, colr, size) in claims:
                if cell not in CORNER or a not in CORNER[cell] or size == "l":
                    continue
                b = [o for o in CORNER[cell] if o != a][0]
                near = [c for c in claims if c[1] == b and tn - args.window <= c[0] <= tn and c[3] == L and c[4] == colr]
                pair = any(c[2] == cell for c in near) and any(c[2] == NEXT_TO[(cell, b)] for c in near)
                large = any(c[2] == cell and c[5] == "l" for c in near)
                st = tgt.get(cell) or []
                if L >= len(st) or st[L][0] != colr:
                    truth = "wrong"
                elif st[L][1] == "s":
                    truth = "small"
                else:
                    truth = "own-wall" if PARTNER.get((sid, cell, L)) in STATED[a] else "R3"
                cue = "pair and large" if pair and large else "pair" if pair else "large" if large else "no cue"
                tab[(cue, truth)] += 1

TRUTHS = ("R3", "own-wall", "small", "wrong")
print(f"games scored: {n_games}   skipped (target differs from --structures): {n_mismatch}   "
      f"small or unsized requests at a shared corner: {sum(tab.values())}")
if n_mismatch and not n_games:
    sys.exit("every game's target differs from the structures file: pass the structure set these games used")
print(f"\n{'other director':<16}{'requests':>9}" + "".join(f"{t:>10}" for t in TRUTHS) + f"{'R3 share':>10}")
for cue in ("pair", "large", "pair and large", "no cue"):
    n = sum(tab[(cue, t)] for t in TRUTHS)
    if n:
        print(f"{cue:<16}{n:>9}" + "".join(f"{tab[(cue, t)]:>10}" for t in TRUTHS) + f"{tab[(cue, 'R3')] / n:>10.2f}")
r3 = sum(tab[(c, "R3")] for c in ("pair", "large", "pair and large", "no cue"))
hit = sum(tab[(c, "R3")] for c in ("pair", "large", "pair and large"))
cued = sum(tab[(c, t)] for c in ("pair", "large", "pair and large") for t in TRUTHS)
if r3 and cued:
    print(f"\nany cue: precision for R3 {hit / cued:.2f} ({hit}/{cued}),  recall of R3 {hit / r3:.2f} ({hit}/{r3})")
