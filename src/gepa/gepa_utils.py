# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa


import bisect
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import chain
from typing import Any


def json_default(x):
    """Default JSON encoder for objects that are not serializable by default."""
    try:
        return {**x}
    except Exception:
        return repr(x)


def try_json_serialize(obj: Any) -> Any:
    """Best-effort JSON-safe conversion. Returns *obj* if serializable, else ``str(obj)``."""
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    if isinstance(obj, dict):
        return {str(k): try_json_serialize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [try_json_serialize(v) for v in obj]
    try:
        import json

        json.dumps(obj)
        return obj
    except (TypeError, ValueError, OverflowError):
        return str(obj)


def idxmax(lst: list[float]) -> int:
    """Return the index of the maximum value in a list."""
    max_val = max(lst)
    return lst.index(max_val)


def is_dominated(y, programs, program_at_pareto_front_valset):
    prog_set = programs if isinstance(programs, set | frozenset) else set(programs)
    isdisjoint = set.isdisjoint
    for front in program_at_pareto_front_valset.values():
        if y in front and isdisjoint(front, prog_set):
            return False

    return True


def _prune_pareto_hypergraph(
    pareto_front_programs: Mapping[Any, set[int]],
    scores: list[float] | None,
    *,
    collect_skipped: bool = False,
) -> tuple[set[int], dict[int, list[int]], dict[int, int], list[set[int]], set[int]]:
    """Prune dominated programs using integer-indexed active fronts.

    Any program appearing in a singleton front (``len(front) == 1``) is
    unconditionally essential and therefore locked as a survivor. Any multi-member
    front intersecting the locked set is already permanently covered, so it
    imposes no coverage constraint on remaining programs and can be skipped when
    building the active bipartite hypergraph.

    Programs appearing exclusively in skipped fronts have zero uncovered fronts
    and are unconditionally dominated (excluded from the returned survivor set).

    Returns ``(survivors, prog_fronts, singleton_deg, skipped_fronts, dominated)``
    where ``dominated`` contains programs removed from active fronts (and is a
    subset of ``prog_fronts.keys()``).
    """
    values = pareto_front_programs.values()

    # Pass 1 (O(V), zero edge iteration): lock every singleton-front program.
    locked: set[int] = set()
    singleton_deg: dict[int, int] = {}
    for front in values:
        if len(front) == 1:
            (p,) = front
            if p in locked:
                if collect_skipped:
                    singleton_deg[p] += 1
            else:
                locked.add(p)
                if collect_skipped:
                    singleton_deg[p] = 1

    # Pass 2: build the active bipartite hypergraph using dense integer front IDs
    # (avoiding per-edge dict hashing on arbitrary val_id keys).
    remaining: list[int] = []
    prog_fronts: dict[int, list[int]] = defaultdict(list)
    skipped_fronts: list[set[int]] = []
    isdisjoint = set.isdisjoint

    if locked:
        skipped_append = skipped_fronts.append
        for front in values:
            n = len(front)
            if n <= 1:
                continue
            if isdisjoint(front, locked):
                fid = len(remaining)
                remaining.append(n)
                for p in front:
                    prog_fronts[p].append(fid)
            elif collect_skipped:
                skipped_append(front)
    else:
        for front in values:
            n = len(front)
            if n > 1:
                fid = len(remaining)
                remaining.append(n)
                for p in front:
                    prog_fronts[p].append(fid)

    dominated: set[int] = set()
    if remaining:
        if scores is None:
            undecided = list(prog_fronts)
            if locked:
                first_seen: dict[int, int] = {}
                rank = 0
                for front in values:
                    for p in front:
                        if p not in first_seen:
                            first_seen[p] = rank
                            rank += 1
                undecided.sort(key=first_seen.__getitem__)
        else:
            undecided = sorted(prog_fronts, key=scores.__getitem__)
            # When both locked dominators and tied scores exist among undecided
            # programs, skipping covered fronts can alter the first-seen order of
            # tied programs. Restore exact first-seen tie-break order so pruning
            # is 100% identical to the full-front stable sort even on ties.
            if locked:
                seen_scores: set[float] = set()
                has_ties = False
                for p in undecided:
                    sc = scores[p]
                    if sc in seen_scores:
                        has_ties = True
                        break
                    seen_scores.add(sc)
                if has_ties:
                    first_seen = {}
                    rank = 0
                    for front in values:
                        for p in front:
                            if p not in first_seen:
                                first_seen[p] = rank
                                rank += 1
                    undecided.sort(key=lambda p: (scores[p], first_seen[p]))

        rem = remaining
        dom_add = dominated.add
        for y in undecided:
            fronts = prog_fronts[y]
            for fid in fronts:
                if rem[fid] <= 1:
                    break
            else:
                dom_add(y)
                for fid in fronts:
                    rem[fid] -= 1

    survivors = locked | set(prog_fronts)
    if dominated:
        survivors.difference_update(dominated)
    return survivors, prog_fronts, singleton_deg, skipped_fronts, dominated


def remove_dominated_programs(program_at_pareto_front_valset, scores=None):
    if not program_at_pareto_front_valset:
        return {}

    survivors, _, _, _, _ = _prune_pareto_hypergraph(program_at_pareto_front_valset, scores)

    new_program_at_pareto_front_valset = {}
    for val_id, front in program_at_pareto_front_valset.items():
        if not front:
            new_program_at_pareto_front_valset[val_id] = set()
        elif len(front) == 1:
            new_program_at_pareto_front_valset[val_id] = front.copy()
        else:
            front_survivors = front & survivors
            assert front_survivors
            new_program_at_pareto_front_valset[val_id] = front_survivors

    return new_program_at_pareto_front_valset


def find_dominator_programs(pareto_front_programs, train_val_weighted_agg_scores_for_all_programs):
    if not pareto_front_programs:
        return []

    survivors, _, _, _, _ = _prune_pareto_hypergraph(
        pareto_front_programs, train_val_weighted_agg_scores_for_all_programs
    )
    return list(survivors)


def select_program_candidate_from_pareto_front(
    pareto_front_programs: Mapping[Any, set[int]],
    train_val_weighted_agg_scores_for_all_programs: list[float],
    rng: random.Random,
) -> int:
    survivors_set, prog_fronts, singleton_deg, skipped_fronts, dominated = _prune_pareto_hypergraph(
        pareto_front_programs,
        train_val_weighted_agg_scores_for_all_programs,
        collect_skipped=True,
    )

    # Compute exact per-survivor frequencies across all non-empty fronts without
    # materializing the pruned frontier dict or an O(sum(freq)) sampling list.
    if not skipped_fronts:
        # No fronts were skipped by `locked`: active front counts + singleton counts
        # already give exact frequencies for every survivor with zero extra scans.
        if not singleton_deg:
            freqs = {p: len(fids) for p, fids in prog_fronts.items() if p not in dominated}
        elif not prog_fronts:
            freqs = singleton_deg
        else:
            freqs = {p: len(fids) for p, fids in prog_fronts.items() if p not in dominated}
            for p, count in singleton_deg.items():
                freqs[p] = freqs.get(p, 0) + count
    elif not prog_fronts:
        # Every front is either singleton or covered by `locked`.
        if not skipped_fronts:
            freqs = singleton_deg
        else:
            freqs = dict(singleton_deg)
            skipped_freqs = Counter(chain.from_iterable(skipped_fronts))
            locked_contains = survivors_set.__contains__
            for p, count in skipped_freqs.items():
                if locked_contains(p):
                    freqs[p] = freqs.get(p, 0) + count
    else:
        freqs = {p: len(fids) for p, fids in prog_fronts.items() if p not in dominated}
        skipped_freqs = Counter(chain.from_iterable(skipped_fronts))
        surv_contains = survivors_set.__contains__
        for p, count in skipped_freqs.items():
            if surv_contains(p):
                freqs[p] = freqs.get(p, 0) + count
        for p, count in singleton_deg.items():
            freqs[p] = freqs.get(p, 0) + count

    total = 0
    cum_weights: list[int] = []
    survivors: list[int] = []
    for prog_idx, freq in freqs.items():
        total += freq
        cum_weights.append(total)
        survivors.append(prog_idx)

    # TODO: Determine if we need this fallback
    # if total == 0:
    #     # No Pareto programs survived; fall back to the globally highest-scoring program.
    #     return idxmax(train_val_weighted_agg_scores_for_all_programs)
    assert total > 0

    # Advance rng identically to rng.choice(sampling_list): choice(seq) draws
    # one index in [0, len(seq)) via _randbelow(len(seq)), which depends only on len(seq).
    target = rng.choice(range(total))
    if len(survivors) <= 16:
        for i, upper in enumerate(cum_weights):
            if target < upper:
                return survivors[i]
    return survivors[bisect.bisect_right(cum_weights, target)]
