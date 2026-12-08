"""Placed-and-kept track record (backlog item 2): pure functions shared by features.py
(training and live scoring) and the offline checks, so all compute the same slots.

A director's history is a list of past turns, each (followed, board_before, board_after),
where followed says whether the Builder acted for this director on that turn (constraint
tag +1). Boards are dicts {cell: [block, ...]}, bottom first; "ns" and empty entries are
ignored. Only placements and removals of single stacks (a large block counts as its two
cell-layers) are read from the board changes; other changes are ignored.
"""
from collections import Counter

KEPT_SLOTS = ("placed", "kept", "removed_by_other", "removed_self",
              "removals_of_others", "removals_undone", "cycled_cells", "kept_rate")


def _stack(board, cell):
    return [b for b in (board.get(cell) or []) if b and b != "ns"]


def board_diff(before, after):
    """-> (placements, removals), each a list of (cell, layer, block)."""
    places, removes = [], []
    for c in set(before) | set(after):
        b, a = _stack(before, c), _stack(after, c)
        if len(a) == len(b) + 1 and a[:-1] == b:
            places.append((c, len(b), a[-1]))
        elif len(b) == len(a) + 1 and b[:-1] == a:
            removes.append((c, len(a), b[-1]))
    return places, removes


def kept_slots(history, board_now):
    """history: [(followed, before, after), ...] for PAST turns only; board_now: the board
    at decision time. Returns the 8 slots named in KEPT_SLOTS:
      placed              cell-layers placed for this director
      kept                of those, still on the board now (same block, same place)
      removed_by_other    its placements removed on a turn it was not followed
      removed_self        its placements removed on a turn it was followed
      removals_of_others  removals made for it of blocks not placed for it (incl. pre-built)
      removals_undone     of those, the same block placed again in the same place later
      cycled_cells        cell-layers where its placement was removed at least twice
      kept_rate           (kept + 1) / (placed + 2)
    """
    owner = {}                       # (cell, layer) -> (placed for this director?, block)
    watch = set()                    # (cell, layer, block) this director had removed
    cycles = Counter()
    placed = removed_other = removed_self = rem_others = rem_undone = 0
    for followed, before, after in history:
        places, removes = board_diff(before or {}, after or {})
        for c, L, blk in removes:
            mine = owner.pop((c, L), (False, None))[0]
            if mine:
                cycles[(c, L)] += 1
                if followed:
                    removed_self += 1
                else:
                    removed_other += 1
            elif followed:
                rem_others += 1
                watch.add((c, L, blk))
        for c, L, blk in places:
            if (c, L, blk) in watch:
                rem_undone += 1
                watch.discard((c, L, blk))
            owner[(c, L)] = (bool(followed), blk)
            placed += bool(followed)
    kept = sum(1 for (c, L), (mine, blk) in owner.items()
               if mine and len(_stack(board_now or {}, c)) > L and _stack(board_now, c)[L] == blk)
    n_cycled = sum(1 for v in cycles.values() if v >= 2)
    return [float(placed), float(kept), float(removed_other), float(removed_self),
            float(rem_others), float(rem_undone), float(n_cycled), (kept + 1.0) / (placed + 2.0)]
