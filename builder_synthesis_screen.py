#!/usr/bin/env python3
"""
builder_synthesis_screen.py
===========================

Single-turn screen for candidate Builder models. Runs outside the CRAFT game
harness: it reads recorded turns from the results-visualizer HTML exports and
calls the Builder through Ollama.

Question: does this Builder carry out a single clear request well, yet do
worse when it hears all three Directors at once? Only such a Builder leaves
room for a director-selection policy.

For every sampled turn with 2+ speaking directors, the SAME pre-move board is
given to the candidate Builder several times:

  arm A        all speaking directors' messages (what the Builder hears in baseline)
  arm B_<D>    one speaking director's message alone, once per speaking director

From these, per turn:

  B_best   = best outcome over the B_<D> arms  (a perfect selector, this Builder)
  B_mean   = mean outcome over the B_<D> arms  (a random selector, this Builder)
  synthesis gap        = B_best - A     (what hearing everyone costs this Builder)
  selection headroom   = B_best - B_mean (what choosing well is worth over random)

No external labels are needed: "best director" is decided by this Builder's own
outcome on that director's message alone. Every arm branches from an untouched
deep copy of the recorded board.

Nothing in the CRAFT harness is changed. Prompt, parsing and block physics are
imported from run_single_builder / run_single_builder_local, exactly as
run_single_builder_local.py does.

Live-rule check added here
--------------------------
run_single_builder._place_block does not check that the requested layer equals
the current stack height; the live harness rejects such moves ("wrong layer"),
and that is the main failure of Qwen2.5-7B (it places at layer 0 on occupied
cells). `validate_live_rules` applies the live checks BEFORE _place_block, so
those moves count as failures here too.

Outcome per arm
---------------
  executed     move passed the live rules and was applied
  correct      executed AND moves the board toward the target:
                 place  -> block equals the target block at (cell, layer), the
                           cells below are already correct, and for a large
                           block the (position, span_to) pair is a target span
                           at that layer
                 remove -> the removed top block is wrong at that layer
                           (or sits on a wrong block)
  d_iou        whole-board IoU after minus before (calculate_iou_board)
  score        correct (0/1); used for B_best / B_mean. d_iou is reported too.

Reference request (B_ref)
-------------------------
For each turn, the director the recorded builder followed (the export's `tag`),
kept only when that recorded move was itself correct: a known-good request,
chosen without looking at the candidate's outcomes. B_ref is the candidate's
arm for that director; A - B_ref compares hearing all with hearing the
known-good request alone, with no best-of bias.

Screening conditions (summary "verdict")
----------------------------------------
  1) carries out a clear request well:  B_ref_correct high (also B_best_correct)
  2) does worse hearing all three:      A_minus_B_ref < 0  (strong: A_minus_B_mean < 0;
                                        weak: synthesis_gap_B_best_minus_A > 0)

Rescoring an existing run (no model calls):
    python builder_synthesis_screen.py --exports <same exports> \
        --rescore screen_qwen14b/turns.jsonl --out-dir screen_qwen14b

Data rule
---------
Use recordings from the ORIGINAL two sets of 20 structures only. v2 structures
are evaluation-only; the script refuses exports whose dataset_path contains
"v2" unless --allow-v2 is passed.

Usage
-----
    OLLAMA_CONTEXT_LENGTH=8192 ollama serve
    python builder_synthesis_screen.py \
        --exports runA.html runB.html \
        --model qwen2.5:14b-instruct \
        --n-turns 100 --stack-frac 0.5 \
        --out-dir screen_qwen14b

    # check sampling and scoring without any model calls:
    python builder_synthesis_screen.py --exports runA.html --dry-run --out-dir dry
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VISIBLE = {"(0,0)", "(0,1)", "(0,2)", "(1,0)", "(2,0)", "(1,2)", "(2,2)"}
INVISIBLE = {"(1,1)", "(2,1)"}
BLOCKS = ["gs", "gl", "bs", "bl", "rs", "rl", "ys", "yl", "os", "ol"]
DIRECTORS = ("D1", "D2", "D3")


# --------------------------------------------------------------------------- #
# Loading recorded turns from visualizer exports
# --------------------------------------------------------------------------- #
def load_export(path: Path) -> Dict:
    """Accepts the visualizer .html (line starting `const DATA = `) or the extracted .json."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    for line in text.splitlines():
        if line.startswith("const DATA = "):
            payload = line[len("const DATA = "):].rstrip()
            if payload.endswith(";"):
                payload = payload[:-1]
            return json.loads(payload)
    sys.exit(f"[data] {path}: no 'const DATA = ' line found")


def norm_pos(s) -> Optional[str]:
    if s is None:
        return None
    s = str(s).strip()
    if s.lower() in ("none", "null", ""):
        return None
    m = re.match(r"^\(?\s*(\d)\s*,\s*(\d)\s*\)?$", s)
    return f"({m.group(1)},{m.group(2)})" if m else s


def collect_turns(exports: List[Path], allow_v2: bool, builder_filter: Optional[str]) -> List[Dict]:
    items: List[Dict] = []
    for path in exports:
        data = load_export(path)
        for col in data["columns"]:
            meta = data["column_meta"].get(col, {})
            exp = meta.get("experiment", {})
            ds = str(exp.get("dataset_path", ""))
            if "v2" in Path(ds).name and not allow_v2:
                print(f"[data] skip column '{col}' in {path.name}: dataset {Path(ds).name} is v2 (evaluation only)")
                continue
            builder = str(meta.get("builder", ""))
            if builder_filter and builder_filter not in builder:
                continue
            for g in data["games"]:
                G = g["columns"].get(col)
                if not G or not G.get("turns"):
                    continue
                board = copy.deepcopy(G.get("start_board") or {c: [] for c in VISIBLE | INVISIBLE})
                for tr in G["turns"]:
                    speaking = [d for d in tr.get("speaking", []) if d in DIRECTORS]
                    msgs = {d: ((tr.get("messages") or {}).get(d) or {}).get("text", "").strip() for d in speaking}
                    speaking = [d for d in speaking if msgs[d]]
                    rec_move = tr.get("move") or {}
                    pos = norm_pos(rec_move.get("position"))
                    tag = tr.get("tag")
                    tag = tag.get("tag") if isinstance(tag, dict) else tag
                    rec_ok = bool(
                        tr.get("executed") and rec_move.get("action") in ("place", "remove")
                        and validate_live_rules(board, rec_move)[0]
                        and move_correct(board, g["target"], g.get("spans") or {}, rec_move)
                    )
                    items.append({
                        "source": path.name,
                        "column": col,
                        "dataset": Path(ds).name,
                        "recorded_builder": builder,
                        "structure_id": g["structure_id"],
                        "run": g.get("run"),
                        "turn": int(tr["turn"]),
                        "board_before": copy.deepcopy(board),
                        "target": g["target"],
                        "spans": g.get("spans") or {},
                        "speaking": speaking,
                        "messages": msgs,
                        "recorded_action": tr.get("action"),
                        "recorded_executed": bool(tr.get("executed")),
                        # reference request: the director the recorded (strong) builder followed,
                        # kept only when that recorded move was correct, i.e. a known-good request
                        "ref_director": tag if (rec_ok and tag in speaking) else None,
                        "stacking_turn": bool(
                            rec_move.get("action") == "place" and tr.get("executed")
                            and pos and len(board.get(pos) or []) > 0
                        ),
                    })
                    board = copy.deepcopy(tr["board_after"])
    return items


def sample_turns(items: List[Dict], n: int, stack_frac: float, max_per_game: int, seed: int) -> List[Dict]:
    pool = [t for t in items if len(t["speaking"]) >= 2 and len(set(t["messages"].values())) >= 2]
    rng = random.Random(seed)
    rng.shuffle(pool)
    want_stack = int(round(n * stack_frac))
    per_game: Counter = Counter()
    picked: List[Dict] = []
    for want_flag, quota in ((True, want_stack), (False, n - want_stack)):
        got = 0
        for t in pool:
            if got >= quota:
                break
            if t["stacking_turn"] != want_flag or t in picked:
                continue
            key = (t["source"], t["column"], t["structure_id"], t["run"])
            if per_game[key] >= max_per_game:
                continue
            per_game[key] += 1
            picked.append(t)
            got += 1
    rng.shuffle(picked)  # interleave stacking and non-stacking so a partial run is balanced
    print(f"[data] eligible turns (2+ distinct speakers): {len(pool)}; "
          f"sampled {len(picked)} ({sum(t['stacking_turn'] for t in picked)} stacking)")
    return picked


# --------------------------------------------------------------------------- #
# Live rules and scoring
# --------------------------------------------------------------------------- #
def validate_live_rules(board: Dict, move: Dict) -> Tuple[bool, str]:
    """The checks the live harness applies that _place_block does not."""
    act = move.get("action")
    if act not in ("place", "remove"):
        return False, "not a move"
    pos = norm_pos(move.get("position"))
    span = norm_pos(move.get("span_to"))
    if pos not in VISIBLE | INVISIBLE:
        return False, "bad position"
    try:
        layer = int(move.get("layer"))
    except (TypeError, ValueError):
        return False, "bad layer"
    if act == "place":
        block = move.get("block")
        if block not in BLOCKS:
            return False, "unknown block code"
        h = len(board.get(pos) or [])
        if layer != h:
            return False, "wrong layer"
        if block.endswith("l"):
            if span is None or span not in VISIBLE | INVISIBLE:
                return False, "large block without valid span_to"
            (r1, c1), (r2, c2) = [tuple(int(x) for x in p.strip("()").split(",")) for p in (pos, span)]
            if abs(r1 - r2) + abs(c1 - c2) != 1:
                return False, "span endpoints not adjacent"
            if pos in INVISIBLE or span in INVISIBLE:
                return False, "span into invisible cell"
            if len(board.get(span) or []) != h:
                return False, "span endpoints at different heights"
    return True, ""


def span_in_target(spans: Dict, layer: int, a: str, b: str) -> bool:
    for p, q in spans.get(str(layer), []) or []:
        if {norm_pos(p), norm_pos(q)} == {a, b}:
            return True
    return False


def move_correct(board: Dict, target: Dict, spans: Dict, move: Dict) -> bool:
    pos = norm_pos(move.get("position"))
    layer = int(move.get("layer"))
    tgt = target.get(pos) or []
    stack = board.get(pos) or []
    if move["action"] == "place":
        if stack != tgt[:len(stack)] or layer >= len(tgt) or tgt[layer] != move["block"]:
            return False
        if move["block"].endswith("l"):
            span = norm_pos(move.get("span_to"))
            return span_in_target(spans, layer, pos, span) and (board.get(span) or []) == (target.get(span) or [])[:layer]
        return True
    # remove: correct if the top block is wrong at its layer or sits on a wrong block
    top = len(stack) - 1
    return top >= 0 and (top >= len(tgt) or stack[: top + 1] != tgt[: top + 1])


# --------------------------------------------------------------------------- #
# Running one arm
# --------------------------------------------------------------------------- #
def discussion(directors: List[str], msgs: Dict[str, str]) -> str:
    return "\n".join(f"{d}: {msgs[d]}" for d in directors)


def run_arm(agent, item: Dict, directors: List[str], dry_run: bool) -> Dict:
    from run_single_builder import _place_block, _remove_block, calculate_iou_board, normalize_structure

    board0 = item["board_before"]
    board = copy.deepcopy(board0)
    spans_copy = copy.deepcopy(item["spans"])
    text = discussion(directors, item["messages"])
    if dry_run:
        move, raw, attempts = {"action": "clarify", "clarification": "dry run"}, "", 0
    else:
        move = agent.generate_move(director_discussion=text, current_state=copy.deepcopy(board0),
                                   available_blocks=BLOCKS)
        raw, attempts = agent.last_raw_text, agent.last_attempts

    ok, why = validate_live_rules(board, move)
    executed = False
    if ok:
        pos, span = norm_pos(move["position"]), norm_pos(move.get("span_to"))
        if move["action"] == "place":
            executed, board, _ = _place_block(board, spans_copy, pos, move["block"], int(move["layer"]), span)
        else:
            executed, board, _ = _remove_block(board, spans_copy, pos, int(move["layer"]), span)
        if not executed:
            why = "rejected by block physics"
    correct = bool(executed and move_correct(board0, item["target"], item["spans"], move))
    tnorm = normalize_structure(item["target"])
    d_iou = calculate_iou_board(normalize_structure(board), tnorm) - calculate_iou_board(normalize_structure(board0), tnorm)
    occupied = (move.get("action") == "place" and norm_pos(move.get("position")) in board0
                and len(board0.get(norm_pos(move.get("position"))) or []) > 0)
    return {
        "directors": directors,
        "move": move,
        "action": move.get("action"),
        "executed": executed,
        "fail_reason": None if executed else (why or move.get("action")),
        "correct": correct,
        "d_iou": d_iou,
        "place_on_occupied": occupied,
        "raw_model_text": raw,
        "llm_attempts": attempts,
    }


# --------------------------------------------------------------------------- #
# Summary helpers
# --------------------------------------------------------------------------- #
def mean_se(xs: List[float]):
    if not xs:
        return None, None, 0
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None
    return m, se, len(xs)


def fmt(xs: List[float]) -> str:
    m, se, n = mean_se(xs)
    if m is None:
        return "n=0"
    return f"{m:+.3f} ± {se:.3f} (n={n})" if se is not None else f"{m:+.3f} (n={n})"


def summarize(records: List[Dict]) -> Dict:
    out = {}
    for label, sel in (("all", lambda r: True), ("stacking", lambda r: r["stacking_turn"]),
                       ("non-stacking", lambda r: not r["stacking_turn"])):
        rs = [r for r in records if sel(r)]
        if not rs:
            continue
        A = [float(r["A"]["correct"]) for r in rs]
        Bb = [r["B_best"] for r in rs]
        Bm = [r["B_mean"] for r in rs]
        Bex = [float(b["executed"]) for r in rs for b in r["B"].values()]
        occ = [b for r in rs for b in list(r["B"].values()) + [r["A"]] if b["place_on_occupied"]]
        diff = [r for r in rs if r["B_spread"] > 0]
        ref = [r for r in rs if r.get("ref_director") in r["B"]]
        ref_block = {}
        if ref:
            Ar = [float(r["A"]["correct"]) for r in ref]
            Br = [float(r["B"][r["ref_director"]]["correct"]) for r in ref]
            ref_block = {
                "ref_turns": len(ref),
                "B_ref_correct": mean_se(Br)[0],
                "A_correct_on_ref_turns": mean_se(Ar)[0],
                "A_minus_B_ref": fmt([a - b for a, b in zip(Ar, Br)]),
                "B_ref_executed": mean_se([float(r["B"][r["ref_director"]]["executed"]) for r in ref])[0],
                "B_ref_place_on_occupied_executed": "{}/{}".format(
                    sum(r["B"][r["ref_director"]]["executed"] for r in ref if r["B"][r["ref_director"]]["place_on_occupied"]),
                    sum(1 for r in ref if r["B"][r["ref_director"]]["place_on_occupied"])),
                "B_ref_clarify_rate": mean_se([float(r["B"][r["ref_director"]]["action"] == "clarify") for r in ref])[0],
            }
        out[label] = {
            "turns": len(rs),
            "A_correct": mean_se(A)[0],
            "B_best_correct": mean_se(Bb)[0],
            "B_mean_correct": mean_se(Bm)[0],
            "synthesis_gap_B_best_minus_A": fmt([b - a for a, b in zip(A, Bb)]),
            "selection_headroom_B_best_minus_B_mean": fmt([b - m for b, m in zip(Bb, Bm)]),
            "A_minus_B_mean": fmt([a - m for a, m in zip(A, Bm)]),
            "A_executed": mean_se([float(r["A"]["executed"]) for r in rs])[0],
            "B_executed": mean_se(Bex)[0],
            "place_on_occupied_executed": f"{sum(b['executed'] for b in occ)}/{len(occ)}",
            "A_clarify_rate": mean_se([float(r["A"]["action"] == "clarify") for r in rs])[0],
            "turns_where_directors_differ_for_this_builder": len(diff),
            "synthesis_gap_on_those_turns": fmt([r["B_best"] - float(r["A"]["correct"]) for r in diff]),
            "d_iou_A_minus_B_best": fmt([r["A"]["d_iou"] - max(b["d_iou"] for b in r["B"].values()) for r in rs]),
            "fail_reasons_A": dict(Counter(r["A"]["fail_reason"] for r in rs if not r["A"]["executed"]).most_common()),
            **ref_block,
        }
    return out


def verdict(res: Dict) -> Dict:
    """The two screening conditions, read from the 'all' and 'stacking' blocks."""
    out = {}
    for label in ("all", "stacking"):
        b = res.get(label)
        if not b:
            continue
        out[label] = {
            "1_executes_clear_request (B_ref_correct; B_best_correct)": (b.get("B_ref_correct"), b["B_best_correct"]),
            "2_worse_hearing_all (A_minus_B_ref; A_minus_B_mean; B_best_minus_A)": (
                b.get("A_minus_B_ref"), b["A_minus_B_mean"], b["synthesis_gap_B_best_minus_A"]),
        }
    return out


def rescore(jsonl: Path, exports: List[Path], allow_v2: bool, out_dir: Path) -> None:
    """Re-summarize an existing turns.jsonl, adding the reference director from the exports. No model calls."""
    items = collect_turns(exports, allow_v2, None)
    # match on column, structure, run and turn (not file name, so a renamed export still matches)
    key = lambda t: (t["column"], t["structure_id"], t["run"], int(t["turn"]))
    ref = {key(t): t["ref_director"] for t in items}
    records = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    missing = 0
    for r in records:
        k = key(r)
        if k not in ref:
            missing += 1
        r["ref_director"] = ref.get(k)
    res = summarize(records)
    summary = {"rescored_from": str(jsonl), "n_turns": len(records), "unmatched_turns": missing,
               "turns_with_ref_director": sum(r["ref_director"] in r["B"] for r in records),
               "verdict": verdict(res), "results": res}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary_rescored.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Single-turn synthesis screen for candidate Builder models.")
    ap.add_argument("--exports", nargs="+", required=True, type=Path,
                    help="visualizer .html exports (or extracted DATA .json) from original-structure runs")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--model", default="qwen2.5:14b-instruct")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--n-turns", type=int, default=100)
    ap.add_argument("--stack-frac", type=float, default=0.5,
                    help="share of sampled turns where the recorded builder executed a placement on an occupied cell")
    ap.add_argument("--max-per-game", type=int, default=3)
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--recorded-builder", default=None,
                    help="only use columns whose builder name contains this (e.g. 'claude')")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--allow-v2", action="store_true", help="permit v2 structures (evaluation set; off by default)")
    ap.add_argument("--dry-run", action="store_true", help="sample and score without model calls")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--reasoning-effort", default="none",
                    help="sent to Ollama as reasoning_effort; 'none' turns thinking off (default). "
                         "'omit' sends nothing (Ollama then enables thinking on models that support it)")
    ap.add_argument("--abort-empty-after", type=int, default=3,
                    help="stop if every arm of the first N turns returned an empty response (0 disables)")
    ap.add_argument("--rescore", type=Path, default=None,
                    help="existing turns.jsonl to re-summarize with the reference-director scoring (no model calls)")
    args = ap.parse_args()

    if args.rescore:
        rescore(args.rescore, args.exports, args.allow_v2, args.out_dir)
        return

    items = collect_turns(args.exports, args.allow_v2, args.recorded_builder)
    turns = sample_turns(items, args.n_turns, args.stack_frac, args.max_per_game, args.sample_seed)
    if not turns:
        sys.exit("[data] no eligible turns")

    agent = None
    if not args.dry_run:
        from run_single_builder_local import LocalBuilderAgent, preflight_ollama
        if not args.skip_preflight:
            preflight_ollama(args.base_url, args.model)

        effort = None if args.reasoning_effort == "omit" else args.reasoning_effort

        class ScreenAgent(LocalBuilderAgent):
            """Same agent, plus reasoning_effort in each request (subclass; run_single_builder_local is unchanged).
            Ollama otherwise turns thinking on for models that support it and returns the answer in a separate
            reasoning field, leaving `content` empty."""
            def _chat(self, messages):
                kwargs = dict(model=self.model_name, messages=messages,
                              temperature=self.temperature, max_tokens=self.max_tokens)
                if self.seed is not None:
                    kwargs["seed"] = self.seed
                if effort is not None:
                    kwargs["extra_body"] = {"reasoning_effort": effort}
                completion = self.client.chat.completions.create(**kwargs)
                if not completion or not completion.choices:
                    return ""
                return (completion.choices[0].message.content or "").strip()

        agent = ScreenAgent(model_name=args.model, base_url=args.base_url,
                                  temperature=args.temperature, max_tokens=args.max_tokens,
                                  seed=None if args.seed < 0 else args.seed, max_retries=args.max_retries)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = []
    t0 = time.time()
    with open(args.out_dir / "turns.jsonl", "w", encoding="utf-8") as fh:
        for i, it in enumerate(turns, 1):
            A = run_arm(agent, it, it["speaking"], args.dry_run)
            B = {d: run_arm(agent, it, [d], args.dry_run) for d in it["speaking"]}
            scores = [float(b["correct"]) for b in B.values()]
            rec = {k: it[k] for k in ("source", "column", "dataset", "recorded_builder", "structure_id",
                                      "run", "turn", "speaking", "messages", "stacking_turn",
                                      "ref_director")}
            rec.update({"A": A, "B": B, "B_best": max(scores), "B_mean": statistics.fmean(scores),
                        "B_spread": max(scores) - min(scores)})
            records.append(rec)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            if (not args.dry_run and args.abort_empty_after and i == args.abort_empty_after
                    and all(not a["raw_model_text"] for r in records for a in [r["A"]] + list(r["B"].values()))):
                sys.exit(f"[abort] every response in the first {i} turns was empty. The model is probably "
                         f"thinking (answer in a separate reasoning field). Check --reasoning-effort, or run "
                         f"`ollama run {args.model} --think=false` once to confirm it answers.")
            print(f"[{i}/{len(turns)}] {it['structure_id']} t{it['turn']} stack={it['stacking_turn']} "
                  f"A={'ok' if A['correct'] else (A['fail_reason'] or 'wrong')} "
                  f"B={{{', '.join(f'{d}:' + ('ok' if b['correct'] else (b['fail_reason'] or 'wrong')) for d, b in B.items())}}}")

    summary = {
        "model": None if args.dry_run else args.model,
        "dry_run": args.dry_run,
        "exports": [p.name for p in args.exports],
        "n_turns": len(records),
        "model_calls": len(records) + sum(len(r["B"]) for r in records),
        "elapsed_sec": round(time.time() - t0, 1),
        "results": summarize(records),
    }
    summary["verdict"] = verdict(summary["results"])
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
