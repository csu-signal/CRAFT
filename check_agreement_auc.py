"""Step 1b (backlog item 1, offline test): do corner-agreement slots separate correct
requests from wrong ones on the recordings?

Claims are TARGET claims only (the extractor's "request" intent), located in the stated
frame (where the Builder puts the block). Each director's latest claim per (cell, layer)
is kept for the whole game; all messages of turn t are public when turn t is decided.
Shared corners: (0,0) seen by D1 and D2, (0,2) seen by D2 and D3.

Per arm and turn:
  n_claims       corner claims made so far (latest per cell-layer)
  n_matched      of those, the other director at that corner claims the same colour
  n_contra       ... claims a different colour
  conflict_rate  (n_contra + 1) / (n_matched + n_contra + 2)
  both_conflict  D2 only: in conflict at both corners
  req_status     the message's primary request: not at a corner / corner, other silent /
                 agrees / disputed

Label: v_exec from simulated_labels.csv (+1 correct, -1 placeable but wrong; 0 and blank
dropped). AUC = P(score of a +1 row > score of a -1 row), with score = -slot, so AUC > 0.5
means more conflict goes with wrong requests.

    python check_agreement_auc.py --recordings craft_recordings_games.json \
        --labels simulated_labels.csv [--frame-check frame_check.py]
"""
import argparse
import contextlib
import io
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--recordings", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--label-column", default="v_exec")
ap.add_argument("--frame-check", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frame_check.py"))
args = ap.parse_args()
DIRS = ("D1", "D2", "D3")
CORNER = {"(0,0)": ("D1", "D2"), "(0,2)": ("D2", "D3")}

_argv = sys.argv
sys.argv = [args.frame_check, "--games", args.recordings]
with contextlib.redirect_stdout(io.StringIO()):
    FC = runpy.run_path(args.frame_check)
sys.argv = _argv
extract, STATED = FC["extract"], FC["STATED"]


def located(m, d):
    return (m.get("cell_abs") or STATED[d][m["pos"]]) if m["layer"] is not None and (m.get("cell_abs") or m["pos"] is not None) else None


rows = []
for g in json.load(open(args.recordings))["games"]:
    x = g["columns"][next(iter(g["columns"]))]
    claims = {d: {} for d in DIRS}
    for t in x["turns"]:
        msgs = {d: ((t.get("messages") or {}).get(d) or {}).get("text") or "" for d in DIRS}
        ments = {d: extract(msgs[d], d) if msgs[d].strip() else [] for d in DIRS}
        for d in DIRS:                                     # update with this turn's public messages first
            for m in ments[d]:
                c = located(m, d)
                if m["intent"] == "request" and c in CORNER and d in CORNER[c]:
                    claims[d][(c, m["layer"])] = m["color"]
        for d in DIRS:
            mt = ct = 0
            contra_at = set()
            for (c, L), col in claims[d].items():
                other = [o for o in CORNER[c] if o != d][0]
                oc = claims[other].get((c, L))
                if oc is None:
                    continue
                if oc == col:
                    mt += 1
                else:
                    ct += 1
                    contra_at.add(c)
            prim = next((m for m in ments[d] if m["intent"] in ("request", "remove") and located(m, d)), None)
            status = "no request"
            if prim is not None and prim["intent"] == "request":
                c = located(prim, d)
                if c in CORNER and d in CORNER[c]:
                    other = [o for o in CORNER[c] if o != d][0]
                    oc = claims[other].get((c, prim["layer"]))
                    status = "corner, other silent" if oc is None else ("agrees" if oc == prim["color"] else "disputed")
                else:
                    status = "not at a corner"
            rows.append({"model_label": g.get("model_label", ""), "structure_id": g["structure_id"],
                         "turn": int(t["turn"]), "director": d, "n_claims": len(claims[d]),
                         "n_matched": mt, "n_contra": ct, "conflict_rate": (ct + 1) / (mt + ct + 2),
                         "both_conflict": int(d == "D2" and len(contra_at) == 2), "req_status": status})

F = pd.DataFrame(rows)
L = pd.read_csv(args.labels)[["model_label", "structure_id", "turn", "director", args.label_column]]
J = F.merge(L, on=["model_label", "structure_id", "turn", "director"], how="left")
print(f"arm-turns: {len(F)}   matched to labels: {J[args.label_column].notna().mean():.1%}")
J = J[J[args.label_column].isin([1, -1])]
print(f"rows with {args.label_column} = +1 or -1: {len(J)}")


def auc(score, y):
    r = pd.Series(score).rank().values
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


print(f"\nAUC (score = -slot; > 0.5 = more conflict goes with wrong requests)")
print(f"{'':<4}{'rows':>7}{'+1 share':>10}" + "".join(f"{s:>15}" for s in ("n_contra", "conflict_rate", "both_conflict")))
for d in (*DIRS, "all"):
    X = J if d == "all" else J[J.director == d]
    y = X[args.label_column].values
    print(f"{d:<4}{len(X):>7}{(y == 1).mean():>10.3f}" + "".join(
        f"{auc(-X[s].values, y):>15.3f}" for s in ("n_contra", "conflict_rate", "both_conflict")))

print(f"\nP({args.label_column} = +1) by the primary request's corner status")
T = J.groupby(["director", "req_status"])[args.label_column].agg(n="size", p_correct=lambda v: (v == 1).mean())
print(T.round(3).to_string())
