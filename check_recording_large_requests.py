"""Did the RECORDED directors see block sizes? (follow-up to check_recording_sizes.py)

The converted recordings show every target-view entry as size 1. If the directors in
the original games saw the same, the size they state in a request cannot track the
target's size. If they saw size 2 for large blocks (and the converted views lost it),
stated sizes follow the target: "large" at large-block cells whose partner is on the
director's own wall, "small" elsewhere.

For every located request with a stated size, the target block is read at the cell
the director MEANT (D2 and D3: the reversed frame their colours came from; D1: stated)
and classed as small, large with the partner on the same wall, or large with the
partner off the wall.

    python check_recording_large_requests.py --recordings craft_recordings_games.json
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

tab = Counter()
for g in json.load(open(args.recordings))["games"]:
    tgt = g["target"]
    for t in g["columns"][next(iter(g["columns"]))]["turns"]:
        for d in STATED:
            text = ((t.get("messages") or {}).get(d) or {}).get("text") or ""
            for m in (extract(text, d) if text.strip() else []):
                if m["intent"] != "request" or m["layer"] is None or m.get("cell_abs") or m["pos"] is None:
                    continue
                wall, i, L = MEANT[d], m["pos"], m["layer"]
                st = tgt.get(wall[i]) or []
                if L >= len(st):
                    continue
                if st[L][1] == "l":
                    on = any(L < len(tgt.get(wall[j]) or []) and tgt[wall[j]][L] == st[L] for j in (i - 1, i + 1) if 0 <= j < 3)
                    kind = "large, partner on wall" if on else "large, partner off wall"
                else:
                    kind = "small"
                tab[(d, kind, m["size"] or "unstated")] += 1

KINDS = ("small", "large, partner on wall", "large, partner off wall")
print(f"{'':<4}{'target block at the meant cell':<26}{'requests':>9}{'stated large':>14}{'stated small':>14}{'unstated':>10}")
for d in STATED:
    for k in KINDS:
        n = sum(tab[(d, k, s)] for s in ("l", "s", "unstated"))
        if n:
            print(f"{d:<4}{k:<26}{n:>9}" + "".join(f"{tab[(d, k, s)] / n:>14.1%}" for s in ("l", "s"))
                  + f"{tab[(d, k, 'unstated')] / n:>10.1%}")
