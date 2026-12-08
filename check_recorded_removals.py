"""What drives the removals in the CRAFT recordings?

Every removal the recorded Builder made (a block taken off the top of a stack, read from
the board change) is classed by:
  block     correct (the target has that block there) or wrong
  size      large or small
  size      large or small: every director was shown every target block as small (the
            item 3 bug), so a correct LARGE block on the board looked wrong to them
  views     whether a director shown that cell would see the block's COLOUR as wrong
            through its target view (D2 and D3 read their target lists reversed)
  asked     whether a director asked for it, in the same turn or the one before:
            here (a removal request at that cell and layer, stated frame),
            elsewhere (a removal request of that colour at another cell or with no location),
            none

    python check_recorded_removals.py --recordings craft_recordings_games.json [--frame-check frame_check.py]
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
ap.add_argument("--frame-check", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frame_check.py"))
args = ap.parse_args()

_argv = sys.argv
sys.argv = [args.frame_check, "--games", args.recordings]
with contextlib.redirect_stdout(io.StringIO()):
    FC = runpy.run_path(args.frame_check)
sys.argv = _argv
extract, STATED = FC["extract"], FC["STATED"]
REVERSED = {"D2", "D3"}


def stack(board, c):
    return [b for b in (board.get(c) or []) if b and b != "ns"]


def removals(before, after):
    out = []
    for c in set(before) | set(after):
        b, a = stack(before, c), stack(after, c)
        if len(b) == len(a) + 1 and b[:-1] == a:
            out.append((c, len(a), b[-1]))
    return out


def seen_wrong(d, cell, L, blk, tgt):
    """Would director d, through its recorded target view, see blk at (cell, L) as wrong?
    Views show colours only (all size 1); D2/D3 lists are reversed."""
    wall = STATED[d]
    if cell not in wall:
        return None
    src = wall[::-1][wall.index(cell)] if d in REVERSED else cell
    want = (tgt.get(src) or [])
    return not (L < len(want) and want[L][0] == blk[0])


tab = Counter()
n = 0
for g in json.load(open(args.recordings))["games"]:
    tgt = g["target"]
    x = g["columns"][next(iter(g["columns"]))]
    board = x.get("start_board") or {}
    prev_msgs = {}
    for t in x["turns"]:
        after = t["board_after"] if t.get("board_after") is not None else board
        msgs = {d: ((t.get("messages") or {}).get(d) or {}).get("text") or "" for d in STATED}
        rem = removals(board, after)
        if rem:
            cell, L, blk = sorted(rem)[0]                      # a large block: score one half
            n += 1
            st = tgt.get(cell) or []
            correct = L < len(st) and st[L] == blk
            views = [seen_wrong(d, cell, L, blk, tgt) for d in STATED]
            views = [v for v in views if v is not None]
            view_txt = "a view shows it wrong" if any(views) else "views show it right"
            asked = "none"
            for src in (msgs, prev_msgs):
                for d, text in src.items():
                    for m in (extract(text, d) if text.strip() else []):
                        if m["intent"] != "remove" or m["color"] != blk[0]:
                            continue
                        c2 = m.get("cell_abs") or (STATED[d][m["pos"]] if m["pos"] is not None else None)
                        if c2 == cell and m["layer"] == L:
                            asked = "here"
                        elif asked == "none":
                            asked = "elsewhere"
            tab[("correct" if correct else "wrong", "large" if blk[1] == "l" else "small", view_txt, asked)] += 1
        prev_msgs = msgs
        board = after

print(f"removals: {n}")
print(f"\n{'block':<9}{'size':<7}{'director views':<24}" + "".join(f"{a:>11}" for a in ("here", "elsewhere", "none")) + f"{'total':>8}")
for blk in ("correct", "wrong"):
    for size in ("large", "small"):
        for view in ("a view shows it wrong", "views show it right"):
            row = [tab[(blk, size, view, a)] for a in ("here", "elsewhere", "none")]
            if sum(row):
                print(f"{blk:<9}{size:<7}{view:<24}" + "".join(f"{v:>11}" for v in row) + f"{sum(row):>8}")
