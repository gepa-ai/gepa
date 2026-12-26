"""Regression coverage for JSON round trips of validation example identifiers."""

import json
import random

import pytest

from gepa.core.data_loader import ListDataLoader
from gepa.core.result import GEPAResult


def make_result(scores, frontier, outputs=None):
    return GEPAResult(
        candidates=[{"prompt": "seed"}, {"prompt": "next"}],
        parents=[[None], [0]],
        val_aggregate_scores=[0.5, 0.6],
        val_subscores=scores,
        per_val_instance_best_candidates=frontier,
        best_outputs_valset=outputs,
        discovery_eval_counts=[1, 2],
        val_aggregate_subscores=[{"0": 0.2}, {"0": 0.3}],
        per_objective_best_candidates={"0": {1}},
        objective_pareto_front={"0": 0.3},
    )


def assert_round_trip(result):
    payload = result.to_dict()
    assert payload["validation_schema_version"] == 2
    assert isinstance(payload["per_val_instance_best_candidates"], dict)
    assert all(isinstance(scores, dict) for scores in payload["val_subscores"])
    assert payload["best_outputs_valset"] is None or isinstance(payload["best_outputs_valset"], dict)
    assert GEPAResult.from_dict(payload) == result
    wire = json.loads(json.dumps(payload, ensure_ascii=False))
    assert GEPAResult.from_dict(wire) == result
    assert GEPAResult.from_dict(json.loads(json.dumps(payload, sort_keys=True))) == result
    return wire


def test_default_loader_positional_integer_ids():
    ids = ListDataLoader(["a", "b", "c"]).all_ids()
    scores = {key: key / 3 for key in ids}
    result = make_result([scores, {}], {key: {0} for key in ids})
    assert_round_trip(result)


def test_integer_only_payload_preserves_direct_keys_across_fields():
    result = make_result(
        [{0: 0.25, -7: 0.75}, {2**128: 0.5}],
        {0: {0}, -3: {1}},
        {0: [(0, "out")], 9: [(1, "output only")]},
    )
    payload = result.to_dict()
    assert payload["val_subscores"][0][0] == 0.25
    assert payload["val_subscores"][0][-7] == 0.75
    assert payload["val_subscores"][1][2**128] == 0.5
    assert payload["per_val_instance_best_candidates"][0] == [0]
    assert payload["per_val_instance_best_candidates"][-3] == [1]
    assert payload["best_outputs_valset"][0] == [(0, "out")]
    assert payload["best_outputs_valset"][9] == [(1, "output only")]
    assert payload["validation_ids"] == [[str(key), key] for key in [-7, -3, 0, 9, 2**128]]
    wire = assert_round_trip(result)
    assert wire["val_subscores"][0]["0"] == 0.25
    assert wire["per_val_instance_best_candidates"]["-3"] == [1]
    assert wire["best_outputs_valset"]["9"] == [[1, "output only"]]


def test_mixed_id_and_literal_surrogate_collisions():
    keys = [1, "1", "int:1", "int:1:1", "int:1:2", -1, "-1", "int:-1", "", "☃", 2**128]
    scores = {key: i / 10 for i, key in enumerate(keys)}
    result = make_result(
        [scores, dict.fromkeys(reversed(keys), 1.0)],
        {key: {i % 2} for i, key in enumerate(keys)},
        {key: [(i % 2, {"text": str(key)})] for i, key in enumerate(keys)},
    )
    original = [dict(row) for row in result.val_subscores]
    wire = assert_round_trip(result)
    assert len(wire["val_subscores"][0]) == len(keys)
    assert wire["val_subscores"][0]["int:1"] == scores["int:1"]
    assert result.val_subscores == original


def test_ids_in_disjoint_validation_fields_use_one_mapping():
    result = make_result(
        [{1: 0.25}, {"1": 0.75, "int:1": 0.5}],
        {"int:1:1": {1}, 1: {0}, -3: {1}},
        {"-3": [(1, "literal")], 7: [(0, "output only")]},
    )
    assert_round_trip(result)


@pytest.mark.parametrize("outputs", [None, {}])
def test_disabled_and_empty_outputs_preserved(outputs):
    assert_round_trip(make_result([{0: 0.0}, {}], {0: set()}, outputs))


def test_string_only_and_empty_snapshots_do_not_add_mapping():
    for key in ["", "0", "int:1", "☃"]:
        result = make_result([{key: 0.5}, {}], {key: {0}}, {key: [(0, "out")]})
        assert "validation_ids" not in assert_round_trip(result)
    assert "validation_ids" not in assert_round_trip(make_result([{}, {}], {}, {}))


def test_legacy_v2_does_not_guess_numeric_strings():
    result = make_result([{"1": 0.3}, {}], {"1": {0}}, {"1": [(0, "out")]})
    wire = assert_round_trip(result)
    assert GEPAResult.from_dict(wire).val_subscores == [{"1": 0.3}, {}]


@pytest.mark.parametrize("version", [None, 0, 1])
def test_legacy_array_snapshots_still_load(version):
    payload = {
        "candidates": [{"prompt": "seed"}],
        "parents": [[None]],
        "val_aggregate_scores": [0.5],
        "val_subscores": [[0.25, 0.75]],
        "per_val_instance_best_candidates": [[0], [0]],
        "discovery_eval_counts": [1],
        "best_outputs_valset": [[(0, "a")], [(0, "b")]],
    }
    if version is not None:
        payload["validation_schema_version"] = version
    result = GEPAResult.from_dict(payload)
    assert result.val_subscores == [{0: 0.25, 1: 0.75}]
    assert_round_trip(result)


def test_seeded_randomized_round_trip():
    rng = random.Random(631)
    pool = [
        *range(-8, 9),
        *(str(i) for i in range(-8, 9)),
        *(f"int:{i}" for i in range(-8, 9)),
        "int:1:1",
        "",
        "雪",
        10**80,
    ]
    for _ in range(600):
        scores = [{key: rng.random() for key in rng.sample(pool, rng.randrange(len(pool) + 1))} for _ in range(2)]
        frontier = {key: {rng.randrange(2)} for key in rng.sample(pool, rng.randrange(len(pool) + 1))}
        outputs = (
            None
            if rng.randrange(3) == 0
            else {
                key: [(rng.randrange(2), {"score": rng.random()})]
                for key in rng.sample(pool, rng.randrange(len(pool) + 1))
            }
        )
        assert_round_trip(make_result(scores, frontier, outputs))


@pytest.mark.parametrize(
    "sidecar",
    [
        None,
        {},
        [["1"]],
        [[1, 1]],
        [["1", "1"]],
        [["1", True]],
        [["1", 1], ["1", 2]],
        [["1", 1], ["2", 1]],
    ],
)
def test_malformed_sidecar_rejected(sidecar):
    payload = make_result([{"1": 0.5}, {}], {"1": {0}}).to_dict()
    payload["validation_ids"] = sidecar
    with pytest.raises(ValueError, match="validation_ids"):
        GEPAResult.from_dict(payload)


def test_sidecar_cannot_overwrite_already_typed_id():
    payload = make_result([{"1": 0.5}, {}], {"1": {0}}).to_dict()
    payload["val_subscores"][0][1] = 0.25
    payload["validation_ids"] = [["1", 1]]
    with pytest.raises(ValueError, match="Duplicate GEPAResult validation ID"):
        GEPAResult.from_dict(payload)


def test_other_id_types_keep_legacy_direct_dict_behavior():
    # A float and an equal integer in different fields must not disappear in
    # an intermediate set and accidentally trigger the int-only mapping.
    result = make_result([{1: 0.5}, {1.0: 0.6}], {1.0: {1}})
    payload = result.to_dict()
    assert "validation_ids" not in payload
    assert type(next(iter(payload["val_subscores"][0]))) is int
    assert type(next(iter(payload["val_subscores"][1]))) is float
    assert GEPAResult.from_dict(payload) == result


def test_optimizer_list_backed_validation_result_round_trip():
    from gepa import optimize

    dataset = [{"input": "What is 2+2?", "answer": "4"}, {"input": "What is 1+1?", "answer": "4"}]
    result = optimize(
        seed_candidate={"instructions": "initial"},
        trainset=dataset,
        valset=dataset,
        task_lm=lambda messages: "4",
        reflection_lm=lambda prompt: "```\nupdated instructions\n```",
        max_metric_calls=4,
        reflection_minibatch_size=1,
        track_best_outputs=True,
    )
    assert {0, 1} <= result.val_subscores[0].keys()
    assert result.best_outputs_valset is not None
    assert {0, 1} <= result.best_outputs_valset.keys()
    payload = result.to_dict()
    assert payload["val_subscores"][0][0] == result.val_subscores[0][0]
    assert set(payload["per_val_instance_best_candidates"][0]) == result.per_val_instance_best_candidates[0]
    assert payload["best_outputs_valset"][0] == result.best_outputs_valset[0]
    assert_round_trip(result)
