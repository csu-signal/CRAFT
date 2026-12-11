"""Backlog item 8, first step: how many recorded requests fall into each row of the
size-aware labelling table?

Every located placement request in the recordings is classed by the target block at the
cell the director MEANT (D2 and D3: the reversed frame their target colours came from;
D1: stated), using the structures file's spans to find each large block's partner:

  R1  large, both halves on the director's wall, right colour, small or size unstated,
      and the partner half (same colour, same layer) requested within --window turns
      by any director                                  -> correct; merge into one large placement
  R2  as R1 but no partner request                     -> correct in intent (recording-era size bug)
  R3  large, partner half off the director's wall, right colour, small or unstated
                                                       -> wrong size (live directors make it too)
  R4  wrong colour                                     -> as now
  ok-large  large, right colour, stated large          -> correct, as now
  small     small target block, right colour           -> as now (correct)
  none      no target block at that layer              -> as now

"placeable" = the request is at the next free layer of the cell where the Builder puts it
(stated frame), i.e. it gets a nonzero label.

    python count_size_rows.py --recordings craft_recordings_games.json \
        --structures structures_dataset_20.json [--window 3] [--frame-check frame_check.py]
"""
import argparse
import contextlib
import io
import json
import os
import runpy
import sys
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--recordings", required=True)
ap.add_argument("--structures", required=True)
ap.add_argument("--window", type=int, default=3)
ap.add_argument("--frame-check", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frame_check.py"))
ap.add_argument("--reversed-dirs", default="D2,D3")
args = ap.parse_args()

_argv = sys.argv
sys.argv = [args.frame_check, "--games", args.recordings]
with contextlib.redirect_stdout(io.StringIO()):
    FC = runpy.run_path(args.frame_check)
sys.argv = _argv
extract, STATED = FC["extract"], FC["STATED"]
REV = {d.strip() for d in args.reversed_dirs.split(",") if d.strip()}
MEANT = {d: (STATED[d][::-1] if d in REV else STATED[d]) for d in STATED}

STRUCT = {s["id"]: s for s in json.load(open(args.structures))}
PARTNER = {}
for sid, s in STRUCT.items():
    for L, pairs in s["spans"].items():
        for a, b in pairs:
            PARTNER[(sid, a, int(L))] = b
            PARTNER[(sid, b, int(L))] = a

rec = json.load(open(args.recordings))
target_mismatch = 0
rows, placeable = Counter(), Counter()
for g in rec["games"]:
    sid = g["structure_id"]
    tgt = g["target"]
    target_mismatch += tgt != STRUCT[sid]["structure"]
    turns = g["columns"][next(iter(g["columns"]))]["turns"]
    # all located placement requests in this game, by meant cell
    reqs = []                     # (turn, director, meant_cell, stated_cell, layer, colour, size)
    for t in turns:
        for d in STATED:
            text = ((t.get("messages") or {}).get(d) or {}).get("text") or ""
            for m in (extract(text, d) if text.strip() else []):
                if m["intent"] != "request" or m["layer"] is None:
                    continue
                if m.get("cell_abs"):
                    meant = stated = m["cell_abs"]
                elif m["pos"] is not None:
                    meant, stated = MEANT[d][m["pos"]], STATED[d][m["pos"]]
                else:
                    continue
                reqs.append((int(t["turn"]), d, meant, stated, m["layer"], m["color"], m["size"]))
    boards, board = {}, turns and (g["columns"][next(iter(g["columns"]))].get("start_board") or {})
    for t in turns:
        boards[int(t["turn"])] = board
        board = t.get("board_after") or board
    for (tn, d, meant, stated, L, col, size) in reqs:
        st = tgt.get(meant) or []
        if L >= len(st):
            row = "none"
        elif st[L][0] != col:
            row = "R4"
        elif st[L][1] == "s":
            row = "small"
        elif size == "l":
            row = "ok-large"
        else:
            partner = PARTNER.get((sid, meant, L))
            if partner in STATED[d]:
                paired = any(abs(tn2 - tn) <= args.window and m2 == partner and L2 == L and c2 == col
                             for (tn2, _, m2, _, L2, c2, _) in reqs)
                row = "R1" if paired else "R2"
            else:
                row = "R3"
        rows[(d, row)] += 1
        stack = [b for b in (boards.get(tn, {}).get(stated) or []) if b and b != "ns"]
        placeable[(d, row)] += len(stack) == L

print(f"games: {len(rec['games'])}   games whose target differs from the structures file: {target_mismatch}")
ORDER = ("R1", "R2", "R3", "R4", "ok-large", "small", "none")
print(f"\n{'row':<10}" + "".join(f"{d + ' all/placeable':>20}" for d in STATED) + f"{'total all/placeable':>22}")
for row in ORDER:
    cells = [f"{rows[(d, row)]}/{placeable[(d, row)]}" for d in STATED]
    tot = f"{sum(rows[(d, row)] for d in STATED)}/{sum(placeable[(d, row)] for d in STATED)}"
    print(f"{row:<10}" + "".join(f"{c:>20}" for c in cells) + f"{tot:>22}")
