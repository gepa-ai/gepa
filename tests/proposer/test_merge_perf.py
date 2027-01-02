import random

from gepa.proposer.merge import (
    does_triplet_have_desirable_predictors,
    filter_ancestors,
    find_common_ancestor_pair,
)


def _get_ancestors(parent_list: list[list[int | None]], node: int) -> set[int]:
    seen: set[int] = set()
    stack = list(parent_list[node])
    while stack:
        parent = stack.pop()
        if parent is not None and parent not in seen:
            seen.add(parent)
            stack.extend(parent_list[parent])
    return seen


def test_does_triplet_have_desirable_predictors_short_circuits_and_handles_wide_candidates():
    base = {f"p{k}": f"v0_{k}" for k in range(50)}
    cand1 = dict(base)
    cand2 = dict(base)
    # Ancestor matches cand1 on p49, while cand2 diverges on p49
    cand2["p49"] = "v2"

    assert does_triplet_have_desirable_predictors([base, cand1, cand2], 0, 1, 2) is True
    assert does_triplet_have_desirable_predictors([base, cand1, dict(cand1)], 0, 1, 2) is False


def test_filter_ancestors_large_merge_history():
    n = 300
    candidates = [{"p0": "a" if (i < 100 or i == 200) else f"a{i}", "p1": "a"} for i in range(n)]
    scores = [i / n for i in range(n)]
    # 5,000 prior merges on unrelated pairs + 1 blocking pair (200, 201, 50)
    performed: list[tuple[int, int, int]] = [(900 + k // 100, 900 + k % 100, k % 50) for k in range(5000)]
    performed.append((200, 201, 50))
    common = list(range(100))

    result = filter_ancestors(200, 201, common, (performed, []), scores, candidates)
    assert 50 not in result
    assert result == [k for k in range(100) if k != 50]


def test_find_common_ancestor_pair_deep_chain_exceeding_recursion_limit():
    # Depth 2,500 exceeds Python's default recursion limit (1000) and exercises
    # the >32-bit byte-table extraction path.
    depth = 2500
    parents: list[list[int | None]] = [[None]]
    for k in range(1, depth - 1):
        parents.append([k - 1])
    # Two sibling leaves sharing 2,498 common ancestors
    parents.append([depth - 2])  # idx = depth - 1
    parents.append([depth - 2])  # idx = depth

    candidates = [{"p0": "root", "p1": "root"}]
    for k in range(1, depth - 1):
        candidates.append({"p0": f"v{k}", "p1": "root"})
    candidates.append({"p0": "root", "p1": "root"})  # matches ancestor on p0
    candidates.append({"p0": "mutated", "p1": "root"})  # diverges from ancestor on p0
    scores = [k / depth for k in range(depth + 1)]

    res = find_common_ancestor_pair(
        random.Random(42),
        parents,
        [depth - 1, depth],
        merges_performed=([], []),
        agg_scores=scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res is not None
    i, j, anc = res
    assert (i, j) == (depth - 1, depth)
    assert anc in _get_ancestors(parents, i)
    assert anc in _get_ancestors(parents, j)


def test_find_common_ancestor_pair_skips_identical_descendants():
    parents: list[list[int | None]] = [[None], [0], [0]]
    # Identical descendants -> no ancestor can have desirable predictors
    candidates = [{"p0": "same"}, {"p0": "same"}, {"p0": "same"}]
    scores = [0.1, 0.5, 0.6]
    res = find_common_ancestor_pair(
        random.Random(0),
        parents,
        [1, 2],
        merges_performed=([], []),
        agg_scores=scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res is None


def test_find_common_ancestor_pair_negative_and_nan_scores():
    parents: list[list[int | None]] = [[None], [0], [0]]
    candidates = [{"p0": "base"}, {"p0": "base"}, {"p0": "mutated"}]
    # Negative scores fall back to uniform choice; ancestor score must not exceed either descendant
    neg_scores = [-1.0, -0.5, -0.2]
    res_neg = find_common_ancestor_pair(
        random.Random(1),
        parents,
        [1, 2],
        merges_performed=([], []),
        agg_scores=neg_scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res_neg == (1, 2, 0)

    # Ancestor with higher score than one descendant is rejected
    bad_scores = [-0.1, -0.5, -0.2]
    res_bad = find_common_ancestor_pair(
        random.Random(1),
        parents,
        [1, 2],
        merges_performed=([], []),
        agg_scores=bad_scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res_bad is None

    # NaN descendant score preserves exact comparison semantics
    nan_scores = [-0.4, float("nan"), 0.5]
    res_nan = find_common_ancestor_pair(
        random.Random(1),
        parents,
        [1, 2],
        merges_performed=([], []),
        agg_scores=nan_scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res_nan == (1, 2, 0)


def test_find_common_ancestor_pair_cycle_and_out_of_order_dag():
    # Cycle terminates cleanly without RecursionError or infinite loop
    cyc_res = find_common_ancestor_pair(
        random.Random(1),
        [[1], [0]],
        [0, 1],
        merges_performed=([], []),
        agg_scores=[0.1, 0.2],
        program_candidates=[{"p": "a"}, {"p": "b"}],
        max_attempts=5,
    )
    assert cyc_res is None

    # Out-of-order acyclic DAG: node 0 has parent 2, nodes 1 and 3 have parent 0
    parents: list[list[int | None]] = [[2], [0], [None], [0]]
    candidates = [{"p": "base"}, {"p": "base"}, {"p": "root"}, {"p": "mut"}]
    scores = [0.2, 0.5, 0.1, 0.8]
    res = find_common_ancestor_pair(
        random.Random(2),
        parents,
        [1, 3],
        merges_performed=([], []),
        agg_scores=scores,
        program_candidates=candidates,
        max_attempts=5,
    )
    assert res is not None
    assert res[2] in (_get_ancestors(parents, res[0]) & _get_ancestors(parents, res[1]))
