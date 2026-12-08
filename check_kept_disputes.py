"""Backlog item 2, offline check: in logged live games, does the placed-and-kept record
separate the right side of a place-remove dispute from the wrong one?

A dispute event is an executed placement or removal at a cell-layer that had already been
placed or removed at least twice. The actor is the director the move is attributed to
(the director heard alone; otherwise the logged keyword tag), the opponent is the last
other director a move at that cell-layer was attributed to. The actor is right if the move
agrees with the target (privileged, used only to label): a placement of the target's block,
or the removal of a block the target does not have there. The opponent is taken to be on
the other side. Both directors' slots come from kept_record.kept_slots over the game so
far, exactly as features.py computes them.

    python check_kept_disputes.py --games <games-viewer HTML or JSON> [--columns ...]
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np

from kept_record import board_diff, kept_slots

ap = argparse.ArgumentParser()
ap.add_argument("--games", required=True, nargs="+")
ap.add_argument("--columns", nargs="*", default=None)
args = ap.parse_args()
DIRS = ("D1", "D2", "D3")


def load(path):
    if path.endswith(".json"):
        return json.load(open(path))
    html = open(path, encoding="utf-8", errors="replace").read()
    script = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)[0]
    i = script.find("const DATA = ") + len("const DATA = ")
    return json.JSONDecoder().raw_decode(script[i:])[0]


events = []
n_games = n_attributed = n_moves = 0
for path in args.games:
    data = load(path)
    for g in data["games"]:
        tgt = g["target"]
        for col in (args.columns or data["columns"]):
            x = g["columns"].get(col)
            if not x:
                continue
            n_games += 1
            hist = {d: [] for d in DIRS}
            board = x.get("start_board") or {}
            touches, first_touch, last_actor = defaultdict(int), {}, {}
            for t in x["turns"]:
                after = t.get("board_after") or board
                heard = list(t.get("heard") or [])
                f = heard[0] if len(heard) == 1 else (t.get("tag") or {}).get("tag")
                f = f if f in DIRS else None
                places, removes = board_diff(board, after)
                moves = [("place", m) for m in places] + [("remove", m) for m in removes]
                if moves:
                    n_moves += 1
                    n_attributed += f is not None
                if moves and f is not None:
                    kind, (c, L, blk) = moves[0]
                    st = tgt.get(c) or []
                    right = (L < len(st) and st[L] == blk) if kind == "place" else not (L < len(st) and st[L] == blk)
                    opp = last_actor.get((c, L))
                    if touches[(c, L)] >= 2 and opp is not None and opp != f:
                        a = kept_slots(hist[f], board)
                        o = kept_slots(hist[opp], board)
                        r, w = (a, o) if right else (o, a)
                        events.append({"since": int(t["turn"]) - first_touch[(c, L)], "round": touches[(c, L)],
                                       "right": r, "wrong": w})
                    for _, (c2, L2, _) in moves:
                        touches[(c2, L2)] += 1
                        first_touch.setdefault((c2, L2), int(t["turn"]))
                        last_actor[(c2, L2)] = f
                for d in DIRS:
                    hist[d].append((f == d, board, after))
                board = after

print(f"games: {n_games}   turns with a move: {n_moves}   attributed: {n_attributed}   dispute events: {len(events)}")
if not events:
    raise SystemExit("no dispute events found")
SL = {"removed_by_other": 2, "removed_self": 3, "removals_undone": 5, "kept_rate": 7, "cycled_cells": 6}


def summary(E, label):
    out = [f"{label:<22}{len(E):>7}"]
    for name, i in SL.items():
        r = np.array([e["right"][i] for e in E]); w = np.array([e["wrong"][i] for e in E])
        out.append(f"{(r > w).mean():>8.2f}{(r < w).mean():>7.2f}")
    print("".join(out))


print(f"\nShare of events where the RIGHT side's slot is higher / lower than the wrong side's (rest: ties)")
print(f"{'':<29}" + "".join(f"{n:^15}" for n in SL))
print(f"{'':<22}{'events':>7}" + "".join(f"{'higher':>8}{'lower':>7}" for _ in SL))
summary(events, "all")
for lo, hi, lab in ((0, 5, "turns 0-5 of dispute"), (6, 10, "turns 6-10"), (11, 99, "turns 11+")):
    E = [e for e in events if lo <= e["since"] <= hi]
    if E:
        summary(E, lab)
for rd, lab in ((2, "round 2"), (3, "round 3"), (4, "round 4+")):
    E = [e for e in events if (e["round"] == rd if rd < 4 else e["round"] >= 4)]
    if E:
        summary(E, lab)
