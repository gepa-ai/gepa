import random
from collections import Counter

import pytest

from gepa.gepa_utils import (
    find_dominator_programs,
    is_dominated,
    remove_dominated_programs,
    select_program_candidate_from_pareto_front,
)


def test_select_program_candidate_respects_frequency_bias():
    pareto_front_programs = {
        "val0": {0, 1},
        "val1": {1},
    }
    scores = [0.3, 0.6]
    rng = random.Random(0)

    selected = select_program_candidate_from_pareto_front(pareto_front_programs, scores, rng)

    assert selected == 1


def test_select_program_candidate_preserves_exact_rng_state_and_distribution():
    # More than 16 survivors to exercise the bisect_right path as well as skipped fronts.
    pareto_front_programs: dict[int, set[int]] = {}
    # Programs 0..19 each own a singleton front (unconditionally surviving).
    # Programs 20..24 only appear alongside locked programs (dominated).
    for v in range(20):
        pareto_front_programs[v] = {v}
        pareto_front_programs[20 + v] = {v, 20 + v}
    # Active multi-member fronts among locked programs 0..4.
    pareto_front_programs[40] = {0, 1}
    pareto_front_programs[41] = {1, 2}
    pareto_front_programs[42] = {2, 3}
    pareto_front_programs[43] = {3, 4}
    pareto_front_programs[44] = {0, 20, 24}
    scores = [0.1 + 0.03 * i for i in range(25)]

    pruned = remove_dominated_programs(pareto_front_programs, scores)
    ref_freqs = Counter(p for front in pruned.values() for p in front)
    assert all(d not in ref_freqs for d in range(20, 25))
    assert len(ref_freqs) == 20

    total = sum(ref_freqs.values())
    for seed in range(10):
        rng_new = random.Random(seed)
        rng_ref = random.Random(seed)
        selected = select_program_candidate_from_pareto_front(pareto_front_programs, scores, rng_new)
        rng_ref.choice(range(total))
        assert rng_new.getstate() == rng_ref.getstate()
        assert selected in ref_freqs

    # Verify empirical sampling frequencies match exact survivor multiplicities.
    rng_stat = random.Random(12345)
    draws = 10000
    counts = Counter(
        select_program_candidate_from_pareto_front(pareto_front_programs, scores, rng_stat) for _ in range(draws)
    )
    assert set(counts) == set(ref_freqs)
    for prog_idx, expected_freq in ref_freqs.items():
        expected_prop = expected_freq / total
        observed_prop = counts[prog_idx] / draws
        assert abs(observed_prop - expected_prop) < 0.015


def test_select_program_candidate_all_fronts_covered_by_singletons():
    # No active (uncovered) multi-member fronts; only singleton owners survive.
    fronts = {
        "a": {0},
        "b": {1},
        "c": {0, 1, 2},
        "d": {1, 2},
    }
    scores = [0.9, 0.8, 0.1]

    assert remove_dominated_programs(fronts, scores) == {"a": {0}, "b": {1}, "c": {0, 1}, "d": {1}}
    assert set(find_dominator_programs(fronts, scores)) == {0, 1}

    rng = random.Random(7)
    picks = {select_program_candidate_from_pareto_front(fronts, scores, rng) for _ in range(50)}
    assert picks == {0, 1}


def test_select_program_candidate_empty_fronts_raises():
    with pytest.raises(AssertionError):
        select_program_candidate_from_pareto_front({"v0": set()}, [0.5], random.Random(0))


def test_is_dominated_handles_sets_and_lists():
    fronts = {"v0": {0, 1}, "v1": {1, 2}, "v2": set()}
    assert is_dominated(1, {1, 2}, fronts) is True
    assert is_dominated(1, [1, 2], fronts) is True
    assert is_dominated(1, {0}, fronts) is False
    assert is_dominated(1, [2], fronts) is False
    assert is_dominated(99, set(), fronts) is True
