#!/usr/bin/env python3
"""
rescore_views.py -- rescore finished CRAFT games against what the directors can see.

run_craft.py ends a game when every director's view matches its target view
(--completion views), but the tracker's continuous metrics (iou_score,
completion_percentage, position_accuracy, overall_progress) are scored against
the FULL target, including the hidden cells (1,1) and (2,1) and the hidden half
of any large block that reaches into them. A game can therefore be complete while
"completion" is below 100%. This script adds scores on the visible standard,
without rerunning anything:

  views   (primary; agrees with the views completion rule)
      Each director's 3 layers x 3 positions, compared by colour and size as that
      director sees them (a large block seen end-on looks like size 1), using the
      true, unmirrored target views built from target_structure + target_spans.
      27 director-view cells; the back corners (0,0) and (0,2) are on two walls
      and are counted once per director that sees them.
        view_completion         matched / target-filled view cells
        view_iou                matched / (target-filled + board-filled - matched)
        view_column_accuracy    director columns (all 3 layers) fully matching / 9
        view_overall            mean of the three (the tracker's overall_progress is
                                the mean of its iou, completion and position accuracy)
        view_match_fraction     cells matching, empty ones included / 27
        view_mismatches         27 - matches;  views_complete: view_mismatches == 0
      view_overall == 1.0 exactly when views_complete.

  visible_cells   (secondary; block codes on the 7 visible cells)
      The tracker's formulas restricted to the 7 cells some director sees, comparing
      block codes slot by slot (cell, layer). Stricter than the views: a large
      block whose other half is hidden must still be the large one here.
        visible_completion, visible_iou, visible_position_accuracy (cells / 7),
        visible_overall (mean of the three)

Every board in the game is scored: the start board, the board after each turn
(the next turn's structure_before, or final_structure), and the final board.

Give it a top-level results folder: it searches every subfolder for game JSONs and,
by default, writes each rescored game next to its original, with a matching name:

    <folder>/.../craft_structure_001_3_<run_id>.json            (original, untouched)
    <folder>/.../craft_structure_001_3_<run_id>_rescored.json   (the new scores only)

A rescored file keeps the game file's shape but only the new scores and what
identifies each game:
    {"experiment_info": {...run settings, + "rescore"},
     "games": [{structure_id, condition, start_state, ..., "rescored": {...},
                "turns": [{"turn_number": n, "rescored": {...}}, ...]}]}
--full writes the whole game file plus the new fields instead.

    experiment_info["rescore"]   what was rescored, when, and how
    game["rescored"]             start / final / best scores, completion turn,
                                 per-director final scores, original metrics
    turn["rescored"]             scores of the board after that turn
and one row per game in <folder>/rescored_summary.csv. Rerunning replaces the
*_rescored.json files (they are never read as input).

    python rescore_views.py craft_results_weakBuilder                    # *_rescored.json next to each game file
    python rescore_views.py craft_results_weakBuilder --overwrite        # add the fields to the originals instead
    python rescore_views.py craft_results_weakBuilder --out rescored_all # mirror the folder tree elsewhere
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime

DIRECTOR_COORDS = {
    "D1": ["(0,0)", "(1,0)", "(2,0)"],
    "D2": ["(0,0)", "(0,1)", "(0,2)"],
    "D3": ["(0,2)", "(1,2)", "(2,2)"],
}
ALL_COORDS = [f"({i},{j})" for i in range(3) for j in range(3)]
HIDDEN = {"(1,1)", "(2,1)"}
VISIBLE = [c for c in ALL_COORDS if c not in HIDDEN]
COLOR_NAMES = {"g": "green", "b": "blue", "r": "red", "y": "yellow", "o": "orange", "n": "none"}
ROWS = ("row_0", "row_1", "row_2")
SCRIPT_VERSION = "1"


# ── views (same rule as structure_generator_v2.get_director_views, with spans) ──

def _norm(pos):
    if isinstance(pos, (list, tuple)) and len(pos) == 2 and all(isinstance(v, int) for v in pos):
        return f"({pos[0]},{pos[1]})"
    return str(pos).replace(" ", "")


def _norm_board(board):
    out = {c: [] for c in ALL_COORDS}
    for k, v in (board or {}).items():
        out[_norm(k)] = list(v or [])
    return out


def _span_partner(spans, coord, layer):
    if not spans:
        return None
    pairs = spans.get(layer, spans.get(str(layer), [])) or []
    for pair in pairs:
        a, b = _norm(pair[0]), _norm(pair[1])
        if coord == a:
            return b
        if coord == b:
            return a
    return None


def director_views(board, spans):
    """{D: {row_l: [{color, size} x 3]}}: a large block is size 2 only if its partner is in view."""
    board = _norm_board(board)
    views = {}
    for d, coords in DIRECTOR_COORDS.items():
        rows = {}
        for layer in range(3):
            cells = []
            for c in coords:
                stack = board.get(c, [])
                if layer >= len(stack):
                    cells.append({"color": "none", "size": 1})
                    continue
                block = stack[layer]
                size = 1
                if str(block).endswith("l"):
                    partner = _span_partner(spans, c, layer)
                    size = 2 if partner in coords else 1
                cells.append({"color": COLOR_NAMES.get(str(block)[:1], "none"), "size": size})
            rows[f"row_{layer}"] = cells
        views[d] = rows
    return views


def _cell(v):
    return (v["color"], v["size"])


def _ratio(n, d):
    return n / d if d else None


def view_scores(cur_views, tgt_views):
    total = matched = tfilled = bfilled = matched_filled = cols_ok = 0
    per_dir = {}
    for d in DIRECTOR_COORDS:
        d_match = d_tf = d_mf = d_bf = 0
        for j in range(3):
            col_ok = True
            for r in ROWS:
                cv, tv = cur_views[d][r][j], tgt_views[d][r][j]
                same = _cell(cv) == _cell(tv)
                t_f, b_f = tv["color"] != "none", cv["color"] != "none"
                total += 1
                matched += same
                tfilled += t_f
                bfilled += b_f
                matched_filled += same and t_f
                d_match += same
                d_tf += t_f
                d_bf += b_f
                d_mf += same and t_f
                col_ok &= same
            cols_ok += col_ok
        per_dir[d] = {
            "matched": d_match, "mismatches": 9 - d_match,
            "completion": _ratio(d_mf, d_tf),
            "iou": _ratio(d_mf, d_tf + d_bf - d_mf) if (d_tf + d_bf - d_mf) else 1.0,
            "complete": d_match == 9,
        }
    completion = _ratio(matched_filled, tfilled)
    iou = _ratio(matched_filled, tfilled + bfilled - matched_filled) if (tfilled + bfilled - matched_filled) else 1.0
    col_acc = cols_ok / 9
    parts = [x for x in (completion, iou, col_acc) if x is not None]
    return {
        "view_completion": completion,
        "view_iou": iou,
        "view_column_accuracy": col_acc,
        "view_overall": sum(parts) / len(parts) if parts else None,
        "view_match_fraction": matched / total,
        "view_mismatches": total - matched,
        "views_complete": matched == total,
        "view_cells_target_filled": tfilled,
        "view_cells_board_filled": bfilled,
        "view_cells_matched_filled": matched_filled,
    }, per_dir


def visible_scores(board, target):
    board, target = _norm_board(board), _norm_board(target)
    ts = {(c, i): b for c in VISIBLE for i, b in enumerate(target[c])}
    bs = {(c, i): b for c in VISIBLE for i, b in enumerate(board[c])}
    correct = sum(1 for k, v in bs.items() if ts.get(k) == v)
    union = len(ts) + len(bs) - correct
    completion = _ratio(correct, len(ts))
    iou = correct / union if union else 1.0
    pos = sum(1 for c in VISIBLE if board[c] == target[c]) / len(VISIBLE)
    parts = [x for x in (completion, iou, pos) if x is not None]
    hidden_t = sum(len(target[c]) for c in HIDDEN)
    hidden_ok = sum(1 for c in HIDDEN for i, b in enumerate(board[c]) if i < len(target[c]) and target[c][i] == b)
    return {
        "visible_completion": completion,
        "visible_iou": iou,
        "visible_position_accuracy": pos,
        "visible_overall": sum(parts) / len(parts) if parts else None,
        "visible_blocks_correct": correct,
        "visible_blocks_target": len(ts),
        "visible_blocks_board": len(bs),
        "hidden_blocks_target": hidden_t,
        "hidden_blocks_correct": hidden_ok,
    }


def score_board(board, spans, target, target_views):
    v, per_dir = view_scores(director_views(board, spans), target_views)
    return {**v, **visible_scores(board, target)}, per_dir


# ── one game ──────────────────────────────────────────────────────────

def _last_metrics(game):
    for t in reversed(game.get("turns") or []):
        m = (t.get("progress_data") or {}).get("metrics")
        if m:
            return m
    return {}


def rescore_game(game):
    target = game.get("target_structure")
    if not target:
        return None
    tspans = game.get("target_spans") or {}
    tviews = director_views(target, tspans)
    turns = game.get("turns") or []

    start_board = game.get("start_structure") or (turns[0].get("structure_before") if turns else None) or {}
    start_spans = game.get("start_spans") or (turns[0].get("spans_before") if turns else None) or {}
    final_board = game.get("final_structure") or (turns[-1].get("structure_before") if turns else start_board)
    final_spans = game.get("final_spans")
    if final_spans is None:
        final_spans = turns[-1].get("spans_before", {}) if turns else start_spans

    start, _ = score_board(start_board, start_spans, target, tviews)
    complete_turn, best, best_turn, overall_series = None, start["view_overall"], 0, []
    for i, t in enumerate(turns):
        if i + 1 < len(turns):
            board, spans = turns[i + 1].get("structure_before"), turns[i + 1].get("spans_before")
        else:
            board, spans = final_board, final_spans
        s, _ = score_board(board, spans, target, tviews)
        t["rescored"] = s
        overall_series.append(s["view_overall"])
        if s["views_complete"] and complete_turn is None:
            complete_turn = t.get("turn_number", i + 1)
        if s["view_overall"] is not None and (best is None or s["view_overall"] > best):
            best, best_turn = s["view_overall"], t.get("turn_number", i + 1)

    final, final_dirs = score_board(final_board, final_spans, target, tviews)
    if start["views_complete"] and complete_turn is None:
        complete_turn = 0
    ps, lm = game.get("progress_summary") or {}, _last_metrics(game)
    return {
        "standard": "views",
        "script_version": SCRIPT_VERSION,
        "start": start,
        "final": final,
        "final_by_director": final_dirs,
        "views_complete": complete_turn is not None,
        "views_complete_turn": complete_turn,          # 0 = already complete at the start
        "best_view_overall": best,
        "best_view_overall_turn": best_turn,
        "mean_view_overall_over_turns": (sum(x for x in overall_series if x is not None) / len(overall_series)
                                         if overall_series else None),
        "view_overall_gain": (final["view_overall"] - start["view_overall"]
                              if None not in (final["view_overall"], start["view_overall"]) else None),
        "original": {   # the tracker's full-target numbers, for comparison
            "final_progress": game.get("final_progress"),
            "completion_percentage": ps.get("completion_percentage", lm.get("completion_percentage")),
            "iou_score": lm.get("iou_score"),
            "position_accuracy": lm.get("position_accuracy"),
            "blocks_correct": ps.get("blocks_correct", lm.get("blocks_placed_correctly")),
            "blocks_total_target": ps.get("blocks_total_needed", lm.get("blocks_total_target")),
            "completed_flag": game.get("completed"),
            "completion_rule": game.get("completion_rule"),
        },
    }


# ── files ─────────────────────────────────────────────────────────────

def is_game_file(data):
    return (isinstance(data, dict) and isinstance(data.get("games"), list)
            and any(isinstance(g, dict) and "target_structure" in g for g in data["games"]))


SUFFIX = "_rescored"


def find_json(paths, skip_dir=None):
    """(file, root) for every .json under the given folders, skipping earlier *_rescored.json outputs."""
    for p in paths:
        if os.path.isfile(p):
            yield os.path.abspath(p), os.path.dirname(os.path.abspath(p))
            continue
        root = os.path.abspath(p)
        for dirpath, dirnames, filenames in os.walk(root):
            if skip_dir and os.path.abspath(dirpath).startswith(skip_dir):
                dirnames[:] = []
                continue
            dirnames.sort()
            for f in sorted(filenames):
                if f.endswith(".json") and not f.endswith(SUFFIX + ".json"):
                    yield os.path.join(dirpath, f), root


def rescored_name(path):
    stem, ext = os.path.splitext(path)
    return stem + SUFFIX + ext


# Game fields copied into the slim rescored file, to identify and group each game.
GAME_ID_FIELDS = ("structure_id", "structure_idx", "complexity", "condition", "flipped_directors",
                  "start_state", "completion_rule", "turns_taken", "stopping_reason")


def slim_copy(data):
    """The rescored file: experiment_info, then per game its identifiers and the new scores."""
    games = []
    for g in data.get("games", []):
        if not isinstance(g, dict) or "rescored" not in g:
            continue
        slim = {k: g[k] for k in GAME_ID_FIELDS if k in g}
        slim["rescored"] = g["rescored"]
        slim["turns"] = [{"turn_number": t.get("turn_number"), "rescored": t["rescored"]}
                         for t in g.get("turns") or [] if "rescored" in t]
        games.append(slim)
    return {"experiment_info": data.get("experiment_info", {}), "games": games}


def _fmt(x):
    return "" if x is None else (round(x, 6) if isinstance(x, float) else x)


def summary_row(path, info, game):
    r, models = game["rescored"], info.get("models") or {}
    f, s, o = r["final"], r["start"], r["original"]
    return {
        "file": path, "structure_id": game.get("structure_id"),
        "condition": game.get("condition", info.get("condition")),
        "start_state": game.get("start_state", info.get("start_state", "empty")),
        "flipped_directors": ",".join(game.get("flipped_directors", info.get("flipped_directors", [])) or []),
        "director_model": models.get("director"), "builder_model": models.get("builder"),
        "policy_filter": info.get("policy_filter"), "run": info.get("run"), "run_id": info.get("run_id"),
        "completion_rule": game.get("completion_rule", info.get("completion_rule")),
        "turns_taken": game.get("turns_taken"), "stopping_reason": game.get("stopping_reason"),
        "views_complete": r["views_complete"], "views_complete_turn": r["views_complete_turn"],
        "final_views_complete": f["views_complete"], "final_view_mismatches": f["view_mismatches"],
        "final_view_completion": _fmt(f["view_completion"]), "final_view_iou": _fmt(f["view_iou"]),
        "final_view_column_accuracy": _fmt(f["view_column_accuracy"]), "final_view_overall": _fmt(f["view_overall"]),
        "start_view_overall": _fmt(s["view_overall"]), "view_overall_gain": _fmt(r["view_overall_gain"]),
        "best_view_overall": _fmt(r["best_view_overall"]),
        "mean_view_overall_over_turns": _fmt(r["mean_view_overall_over_turns"]),
        "final_visible_completion": _fmt(f["visible_completion"]), "final_visible_iou": _fmt(f["visible_iou"]),
        "final_visible_position_accuracy": _fmt(f["visible_position_accuracy"]),
        "final_visible_overall": _fmt(f["visible_overall"]),
        "hidden_blocks_target": f["hidden_blocks_target"], "hidden_blocks_correct": f["hidden_blocks_correct"],
        **{f"final_{d}_view_completion": _fmt(r["final_by_director"][d]["completion"]) for d in DIRECTOR_COORDS},
        "orig_final_progress": _fmt(o["final_progress"]), "orig_completion_percentage": _fmt(o["completion_percentage"]),
        "orig_iou": _fmt(o["iou_score"]), "orig_position_accuracy": _fmt(o["position_accuracy"]),
        "orig_completed_flag": o["completed_flag"],
    }


def main():
    ap = argparse.ArgumentParser(description="Rescore CRAFT game JSONs against the director views.")
    ap.add_argument("paths", nargs="+",
                    help="Top-level results folder(s), searched recursively (or individual game JSON files).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Add the fields to the original files instead of writing *_rescored.json beside them.")
    ap.add_argument("--out", help="Write into this folder instead, mirroring the input tree (same file names).")
    ap.add_argument("--full", action="store_true",
                    help="Rescored files hold the whole game file plus the new fields (default: new scores "
                         "and game identifiers only).")
    ap.add_argument("--csv", help="Summary CSV path (default: rescored_summary.csv in the first folder, "
                                  "or in --out).")
    args = ap.parse_args()
    if args.overwrite and args.out:
        sys.exit("Use either --overwrite or --out, not both.")

    first = os.path.abspath(args.paths[0].rstrip("/"))
    first_dir = first if os.path.isdir(first) else os.path.dirname(first)
    out_root = os.path.abspath(args.out) if args.out else None
    stamp = datetime.now().isoformat(timespec="seconds")

    rows, n_files, n_games, skipped = [], 0, 0, 0
    for path, root in find_json(args.paths, skip_dir=out_root):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue
        if not is_game_file(data):
            continue
        info = data.get("experiment_info") or {}
        for g in data["games"]:
            if isinstance(g, dict) and g.get("target_structure"):
                g["rescored"] = rescore_game(g)
                n_games += 1
                rows.append(summary_row(os.path.relpath(path, first_dir), info, g))
        info["rescore"] = {
            "standard": "views", "script": "rescore_views.py", "script_version": SCRIPT_VERSION,
            "rescored_at": stamp, "source_file": os.path.abspath(path),
            "note": "game['rescored'] / turn['rescored']: scores against the director views and the 7 "
                    "visible cells; the tracker's full-target metrics are unchanged.",
        }
        data["experiment_info"] = info
        if args.overwrite:
            dest = path
        elif out_root:
            dest = os.path.join(out_root, os.path.relpath(path, root))
        else:
            dest = rescored_name(path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as fh:
            json.dump(data if (args.overwrite or args.full) else slim_copy(data), fh, indent=2, default=str)
        n_files += 1

    if not rows:
        sys.exit("No game JSON files found (looking for {'games': [{'target_structure': ...}]}).")
    csv_path = args.csv or os.path.join(out_root or first_dir, "rescored_summary.csv")
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    done = sum(1 for r in rows if r["final_views_complete"])
    print(f"Rescored {n_games} game(s) in {n_files} file(s)"
          + (f"; {skipped} unreadable JSON file(s) skipped" if skipped else ""))
    print(f"  views complete at the end: {done}/{len(rows)}; "
          f"originally flagged completed: {sum(1 for r in rows if r['orig_completed_flag'])}/{len(rows)}")
    print("  output: " + ("added to the original files" if args.overwrite else
                          f"mirrored under {out_root}" if out_root else
                          f"*{SUFFIX}.json next to each game file"))
    print(f"  summary: {csv_path}")


if __name__ == "__main__":
    main()