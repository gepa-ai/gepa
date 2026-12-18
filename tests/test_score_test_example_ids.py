"""The held-out test score must average every test example, whatever its id."""

import pytest

from gepa.oa.budget import BudgetTracker
from gepa.oa.eval_server import EvalServer
from gepa.oa.task import Task
from gepa.optimize_anything import _score_test


def _score(test_set, *, batch: bool):
    """Run ``_score_test`` with each example's ``score`` field as its result."""

    def evaluate(candidate, example):
        if example.get("raise"):
            raise RuntimeError("evaluator failed")
        return example["score"], {}

    def batch_evaluate(pairs):
        return [(example["score"], {}) for _candidate, example in pairs]

    task = Task(name="ids", seed_candidate="seed", test_set=test_set)
    if batch:
        server = EvalServer(task, None, BudgetTracker(), batch_evaluate=batch_evaluate)
    else:
        server = EvalServer(task, evaluate, BudgetTracker())
    try:
        return _score_test(server, task, "candidate")
    finally:
        server.stop()


@pytest.mark.parametrize("batch", [False, True])
def test_repeated_id_equal_to_its_fallback_keeps_both_examples(batch):
    # The second example's fallback id ("test_1") is the id already taken, so
    # without a further suffix the 0.0 result replaced the 1.0 result.
    result = _score(
        [{"id": "test_1", "score": 1.0}, {"id": "test_1", "score": 0.0}],
        batch=batch,
    )
    assert result is not None
    scores, average = result
    assert scores == {"test_1": 1.0, "test_1_1": 0.0}
    assert average == 0.5


@pytest.mark.parametrize("batch", [False, True])
def test_fallback_taken_by_an_earlier_explicit_id_keeps_every_example(batch):
    # "x" repeats at index 2, and index 1 already claimed "test_2".
    result = _score(
        [
            {"id": "x", "score": 1.0},
            {"id": "test_2", "score": 1.0},
            {"id": "x", "score": 0.0},
            {"score": 0.0},
        ],
        batch=batch,
    )
    assert result is not None
    scores, average = result
    assert scores == {"x": 1.0, "test_2": 1.0, "test_2_1": 0.0, "test_3": 0.0}
    assert average == 0.5


@pytest.mark.parametrize("batch", [False, True])
def test_repeated_id_with_free_fallback_is_unchanged(batch):
    result = _score([{"id": "a", "score": 1.0}, {"id": "a", "score": 0.0}], batch=batch)
    assert result == ({"a": 1.0, "test_1": 0.0}, 0.5)


@pytest.mark.parametrize("batch", [False, True])
def test_unique_and_missing_ids_are_unchanged(batch):
    result = _score([{"id": "a", "score": 1.0}, {"score": 0.0}, {"id": "b", "score": 0.5}], batch=batch)
    assert result == ({"a": 1.0, "test_1": 0.0, "b": 0.5}, 0.5)


def test_failed_example_still_counts_as_zero():
    result = _score([{"id": "test_1", "score": 1.0}, {"id": "test_1", "raise": True}], batch=False)
    assert result == ({"test_1": 1.0, "test_1_1": 0.0}, 0.5)


def test_empty_test_set_is_not_scored():
    assert _score([], batch=False) is None
