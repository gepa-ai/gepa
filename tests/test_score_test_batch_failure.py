"""A failed grouped held-out test call must cost only the failing examples.

``_score_test`` scores the test_set in one ``batch_evaluate`` call. When that
call fails, each example is scored on its own instead, so only the examples
that fail on their own get 0.0. This is the rule the per-example path already
follows, and the one ``EvalServer.evaluate_examples`` uses for a failed
grouped call.
"""

import pytest

from gepa.oa.budget import BudgetTracker
from gepa.oa.eval_server import EvalServer
from gepa.oa.task import Task
from gepa.optimize_anything import _score_test

# Hand-set expected scores: "bad" fails on its own, the others score as listed.
TEST_SET = [
    {"id": "a", "score": 0.9},
    {"id": "bad", "score": 0.7, "raise": True},
    {"id": "c", "score": 0.3},
]


class _Calls:
    def __init__(self):
        self.batch_sizes: list[int] = []
        self.single = 0


def _single_result(example):
    if example.get("raise"):
        raise RuntimeError("example failed")
    return example["score"], {}


def _run(batch_evaluate, *, with_evaluator: bool, calls: _Calls, test_set=TEST_SET):
    def evaluate(candidate, example):
        calls.single += 1
        return _single_result(example)

    task = Task(name="batch-failure", seed_candidate="seed", test_set=test_set)
    server = EvalServer(
        task,
        evaluate if with_evaluator else None,
        BudgetTracker(),
        batch_evaluate=batch_evaluate,
    )
    try:
        return _score_test(server, task, "candidate")
    finally:
        server.stop()


def _raising_batch(calls: _Calls):
    """Grouped calls of more than one pair raise; singleton calls score normally."""

    def batch_evaluate(pairs):
        calls.batch_sizes.append(len(pairs))
        if len(pairs) > 1:
            raise RuntimeError("grouped call failed")
        return [_single_result(example) for _candidate, example in pairs]

    return batch_evaluate


def _short_batch(calls: _Calls):
    """Grouped calls of more than one pair return one result too few."""

    def batch_evaluate(pairs):
        calls.batch_sizes.append(len(pairs))
        results = [(example["score"], {}) for _candidate, example in pairs if not example.get("raise")]
        if len(pairs) == 1 and pairs[0][1].get("raise"):
            raise RuntimeError("example failed")
        return results

    return batch_evaluate


@pytest.mark.parametrize("with_evaluator", [False, True])
@pytest.mark.parametrize("make_batch", [_raising_batch, _short_batch], ids=["raises", "short"])
def test_failed_grouped_call_zeroes_only_the_failing_example(make_batch, with_evaluator):
    calls = _Calls()
    result = _run(make_batch(calls), with_evaluator=with_evaluator, calls=calls)

    assert result is not None
    scores, average = result
    assert scores == {"a": 0.9, "bad": 0.0, "c": 0.3}
    assert average == pytest.approx((0.9 + 0.0 + 0.3) / 3)  # 0.4
    # One grouped attempt, then one call per example on the chosen per-pair route.
    if with_evaluator:
        assert calls.batch_sizes == [3]
        assert calls.single == 3
    else:
        assert calls.batch_sizes == [3, 1, 1, 1]
        assert calls.single == 0


@pytest.mark.parametrize("with_evaluator", [False, True])
def test_successful_grouped_call_is_used_as_is(with_evaluator):
    # Control: a grouped call that succeeds is the only call made.
    calls = _Calls()
    ok_set = [{"id": "a", "score": 0.9}, {"id": "b", "score": 0.5}, {"id": "c", "score": 0.3}]

    def batch_evaluate(pairs):
        calls.batch_sizes.append(len(pairs))
        return [(example["score"], {}) for _candidate, example in pairs]

    result = _run(batch_evaluate, with_evaluator=with_evaluator, calls=calls, test_set=ok_set)

    assert result == ({"a": 0.9, "b": 0.5, "c": 0.3}, pytest.approx((0.9 + 0.5 + 0.3) / 3))
    assert calls.batch_sizes == [3]
    assert calls.single == 0


def test_per_example_path_without_batch_evaluator_is_unchanged():
    # Control: with no batch_evaluator, a failing example already costs one 0.0.
    calls = _Calls()

    def evaluate(candidate, example):
        calls.single += 1
        return _single_result(example)

    task = Task(name="single", seed_candidate="seed", test_set=TEST_SET)
    server = EvalServer(task, evaluate, BudgetTracker())
    try:
        result = _score_test(server, task, "candidate")
    finally:
        server.stop()

    assert result == ({"a": 0.9, "bad": 0.0, "c": 0.3}, pytest.approx(0.4))
    assert calls.single == 3
