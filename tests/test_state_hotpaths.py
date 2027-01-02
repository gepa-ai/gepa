import math

import pytest

from gepa.core.state import GEPAState, ValsetEvaluation


def _make_eval(
    scores: dict[int, float],
    objectives: dict[int, dict[str, float]] | None = None,
) -> ValsetEvaluation:
    return ValsetEvaluation(
        outputs_by_val_id={v: f"out_{v}" for v in scores},
        scores_by_val_id=scores,
        objective_scores_by_val_id=objectives,
    )


class TestStateAggregateObjectiveScores:
    def test_empty_and_none_inputs(self):
        assert GEPAState._aggregate_objective_scores(None) == {}
        assert GEPAState._aggregate_objective_scores({}) == {}
        assert GEPAState._aggregate_objective_scores({0: {}, 1: {}}) == {}

    def test_uniform_single_and_multi_objective(self):
        single = {0: {"acc": 0.2}, 1: {"acc": 0.8}, 2: {"acc": 1.0}}
        assert math.isclose(GEPAState._aggregate_objective_scores(single)["acc"], 2.0 / 3.0)

        multi = {
            0: {"acc": 1.0, "lat": -0.5},
            1: {"acc": 0.0, "lat": 0.5},
            2: {"lat": 1.0, "acc": 0.5},  # different insertion order, same key set
        }
        agg = GEPAState._aggregate_objective_scores(multi)
        assert math.isclose(agg["acc"], 0.5)
        assert math.isclose(agg["lat"], 1.0 / 3.0)

    def test_single_key_superset_does_not_drop_extra_keys(self):
        # First non-empty dict has 1 key, later dicts have additional keys
        data = {
            0: {"a": 1.0},
            1: {"a": 3.0, "b": 5.0},
            2: {"a": 2.0, "b": 1.0, "c": 4.0},
        }
        agg = GEPAState._aggregate_objective_scores(data)
        assert math.isclose(agg["a"], 2.0)
        assert math.isclose(agg["b"], 3.0)
        assert math.isclose(agg["c"], 4.0)

    def test_multi_key_superset_does_not_drop_extra_keys(self):
        data = {
            0: {"a": 1.0, "b": 2.0},
            1: {"a": 3.0, "b": 4.0, "c": 6.0},
        }
        agg = GEPAState._aggregate_objective_scores(data)
        assert math.isclose(agg["a"], 2.0)
        assert math.isclose(agg["b"], 3.0)
        assert math.isclose(agg["c"], 6.0)

    def test_sparse_and_mixed_empty_dicts(self):
        data = {
            0: {},
            1: {"a": 2.0, "b": -1.0},
            2: {},
            3: {"a": 4.0, "c": 3.0},
        }
        agg = GEPAState._aggregate_objective_scores(data)
        assert math.isclose(agg["a"], 3.0)
        assert math.isclose(agg["b"], -1.0)
        assert math.isclose(agg["c"], 3.0)


class TestStateIsConsistent:
    def test_is_consistent_valid_and_invalid_indices(self):
        state = GEPAState({"p": "seed"}, _make_eval({0: 0.5, 1: 0.8}))
        assert state.is_consistent() is True

        # Out-of-range positive index fails
        state.program_at_pareto_front_valset[0].add(99)
        with pytest.raises(AssertionError):
            state.is_consistent()

        # Negative index also fails
        state.program_at_pareto_front_valset[0] = {-1}
        with pytest.raises(AssertionError):
            state.is_consistent()

        # Restore valid index
        state.program_at_pareto_front_valset[0] = {0}
        assert state.is_consistent() is True


class TestStateParetoMappingAndUpdates:
    @pytest.mark.parametrize("frontier_type", ["instance", "objective", "hybrid", "cartesian"])
    def test_get_pareto_front_mapping_values_and_outer_isolation(self, frontier_type):
        base = _make_eval(
            {0: 0.5, 1: 0.7},
            {0: {"acc": 0.5, "cost": 0.2}, 1: {"acc": 0.9, "cost": 0.4}},
        )
        state = GEPAState({"p": "0"}, base, frontier_type=frontier_type)
        state.full_program_trace.append({"i": 0, "iteration_id": "1"})
        ev = _make_eval(
            {0: 0.5, 1: 0.9},
            {0: {"acc": 0.5, "cost": 0.6}, 1: {"acc": 0.9, "cost": 0.4}},
        )
        idx = state.update_state_with_new_program([0], {"p": "1"}, ev, None, 2, "1")
        assert idx == 1

        mapping = state.get_pareto_front_mapping()
        if frontier_type == "instance":
            assert mapping == {0: {0, 1}, 1: {1}}
        elif frontier_type == "objective":
            assert mapping == {"acc": {0, 1}, "cost": {1}}
        elif frontier_type == "hybrid":
            assert mapping == {
                ("val_id", 0): {0, 1},
                ("val_id", 1): {1},
                ("objective", "acc"): {0, 1},
                ("objective", "cost"): {1},
            }
        elif frontier_type == "cartesian":
            assert mapping == {
                ("cartesian", 0, "acc"): {0, 1},
                ("cartesian", 0, "cost"): {1},
                ("cartesian", 1, "acc"): {0, 1},
                ("cartesian", 1, "cost"): {0, 1},
            }

        # Outer dict mutation must not affect internal state
        mapping.clear()
        assert len(state.get_pareto_front_mapping()) > 0

    def test_objective_and_cartesian_tie_handling_and_strict_improvement(self):
        base = _make_eval(
            {0: 0.5},
            {0: {"acc": 0.5, "cost": 0.4}},
        )
        state = GEPAState({"p": "0"}, base, frontier_type="cartesian")
        state.full_program_trace.append({"i": 0, "iteration_id": "1"})

        # Exact tie on both objectives -> both 0 and 1 in fronts
        ev_tie = _make_eval({0: 0.5}, {0: {"acc": 0.5, "cost": 0.4}})
        state.update_state_with_new_program([0], {"p": "1"}, ev_tie, None, 1, "1")
        assert state.program_at_pareto_front_objectives == {"acc": {0, 1}, "cost": {0, 1}}
        assert state.program_at_pareto_front_cartesian == {(0, "acc"): {0, 1}, (0, "cost"): {0, 1}}

        # Strict improvement on acc, worse on cost -> acc resets to {2}, cost stays {0, 1}
        state.full_program_trace.append({"i": 1, "iteration_id": "2"})
        ev_imp = _make_eval({0: 0.5}, {0: {"acc": 0.9, "cost": 0.1}})
        state.update_state_with_new_program([0], {"p": "2"}, ev_imp, None, 1, "2")
        assert state.program_at_pareto_front_objectives == {"acc": {2}, "cost": {0, 1}}
        assert state.program_at_pareto_front_cartesian == {(0, "acc"): {2}, (0, "cost"): {0, 1}}

        # New objective added dynamically
        state.full_program_trace.append({"i": 2, "iteration_id": "3"})
        ev_new_obj = _make_eval({0: 0.5}, {0: {"safety": 0.8}})
        state.update_state_with_new_program([0], {"p": "3"}, ev_new_obj, None, 1, "3")
        assert state.program_at_pareto_front_objectives["safety"] == {3}
        assert state.program_at_pareto_front_cartesian[(0, "safety")] == {3}


class TestStateValsetEvaluationsAndScores:
    def test_valset_evaluations_uniform_prefix_partial_and_empty(self):
        empty_state = GEPAState({"p": "0"}, _make_eval({}))
        assert dict(empty_state.valset_evaluations) == {}

        # Uniform full evaluations
        base = _make_eval({0: 0.5, 1: 0.6, 2: 0.7})
        state = GEPAState({"p": "0"}, base)
        state.full_program_trace.append({"i": 0, "iteration_id": "1"})
        state.update_state_with_new_program([0], {"p": "1"}, _make_eval({0: 0.4, 1: 0.8, 2: 0.1}), None, 3, "1")
        evals = state.valset_evaluations
        assert dict(evals) == {0: [0, 1], 1: [0, 1], 2: [0, 1]}
        assert evals[999] == []  # preserves defaultdict behavior

        # Add partial evaluation candidate
        state.full_program_trace.append({"i": 1, "iteration_id": "2"})
        state.update_state_with_new_program([0], {"p": "2"}, _make_eval({1: 0.9, 3: 0.3}), None, 2, "2")
        assert dict(state.valset_evaluations) == {0: [0, 1], 1: [0, 1, 2], 2: [0, 1], 3: [2]}

    def test_program_full_and_tracked_scores_with_empty_candidate(self):
        state = GEPAState({"p": "0"}, _make_eval({0: 0.2, 1: 0.8}))
        state.full_program_trace.append({"i": 0, "iteration_id": "1"})
        state.update_state_with_new_program([0], {"p": "1"}, _make_eval({}), None, 0, "1")
        expected = [0.5, float("-inf")]
        assert state.program_full_scores_val_set == expected
        assert state.per_program_tracked_scores == expected
