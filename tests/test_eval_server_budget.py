import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gepa.oa.budget import BudgetExhausted, BudgetTracker
from gepa.oa.eval_server import EvalServer
from gepa.oa.task import Task


@pytest.mark.parametrize("fails", [False, True])
def test_only_one_evaluator_enters_with_one_slot_left(fails):
    entered = threading.Event()
    release = threading.Event()
    calls = []
    error = ValueError("evaluator failed")

    def evaluate(candidate):
        calls.append(candidate)
        if candidate == "first":
            entered.set()
            assert release.wait(timeout=5)
            if fails:
                raise error
        return 1.0

    budget = BudgetTracker(max_evals=1)
    server = EvalServer(Task(name="task"), evaluate, budget, max_concurrency=2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(server.evaluate, "first")
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(BudgetExhausted):
                server.evaluate("second")
        finally:
            release.set()
        if fails:
            with pytest.raises(ValueError) as exc_info:
                first.result(timeout=5)
            assert exc_info.value is error
        else:
            assert first.result(timeout=5)[0] == 1.0

    assert calls == ["first"]
    assert budget.used == 1
    assert [entry["score"] for entry in budget._log] == [0.0 if fails else 1.0]


@pytest.mark.parametrize("limit", [1, 2])
def test_grouped_completion_cannot_take_reserved_scalar_slot(limit):
    group_entered = threading.Event()
    scalar_entered = threading.Event()
    release_group = threading.Event()
    release_scalar = threading.Event()

    def evaluate(candidate):
        scalar_entered.set()
        assert release_scalar.wait(timeout=5)
        return 1.0

    def evaluate_batch(pairs):
        group_entered.set()
        assert release_group.wait(timeout=5)
        return [2.0 for _ in pairs]

    budget = BudgetTracker(max_evals=limit)
    server = EvalServer(Task(name="task"), evaluate, budget, batch_evaluate=evaluate_batch, max_concurrency=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        group = pool.submit(server.evaluate_batch, [("group", None)])
        try:
            assert group_entered.wait(timeout=5)
            scalar = pool.submit(server.evaluate, "scalar")
            assert scalar_entered.wait(timeout=5)
            release_group.set()
            if limit == 1:
                with pytest.raises(BudgetExhausted):
                    group.result(timeout=5)
            else:
                assert group.result(timeout=5)[0][0] == 2.0
        finally:
            release_group.set()
            release_scalar.set()
        assert scalar.result(timeout=5)[0] == 1.0

    assert budget.used == limit
    assert [entry["score"] for entry in budget._log] == ([1.0] if limit == 1 else [2.0, 1.0])


def test_evaluator_can_read_budget_and_reenter_with_capacity():
    budget = BudgetTracker(max_evals=2)

    def evaluate(candidate):
        if candidate == "outer":
            assert budget.status()["remaining_evals"] == 1
            return server.evaluate("inner")[0] + 1.0
        return 1.0

    server = EvalServer(Task(name="task"), evaluate, budget, max_concurrency=2)
    assert server.evaluate("outer")[0] == 2.0
    assert budget.status() == {"exhausted": True, "max_evals": 2, "used": 2, "remaining_evals": 0}


@pytest.mark.parametrize("limit", [1, None])
def test_interrupted_scalar_releases_slot_and_semaphore(limit):
    def evaluate(candidate):
        if candidate == "interrupt":
            raise KeyboardInterrupt
        return 1.0

    budget = BudgetTracker(max_evals=limit)
    server = EvalServer(Task(name="task"), evaluate, budget, max_concurrency=1)
    with pytest.raises(KeyboardInterrupt):
        server.evaluate("interrupt")
    assert budget.used == 0
    assert server.evaluate("next")[0] == 1.0


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_grouped_call_preserves_iteration_boundary_behavior(limit):
    seen = []
    pairs = [("first", None), ("second", None)]

    def evaluate_batch(batch):
        seen.append(batch)
        return [1.0, 2.0]

    budget = BudgetTracker(max_evals=limit)
    server = EvalServer(Task(name="task"), None, budget, batch_evaluate=evaluate_batch)
    if limit == 0:
        with pytest.raises(BudgetExhausted):
            server.evaluate("first")
    if limit == 2:
        assert [score for score, _ in server.evaluate_batch(pairs)] == [1.0, 2.0]
    else:
        with pytest.raises(BudgetExhausted):
            server.evaluate_batch(pairs)
    assert seen == ([pairs] if limit else [])
    assert budget.used == limit


def test_evaluate_examples_counts_grouped_failure_and_scalar_fallback():
    def evaluate(candidate, example):
        if example == "bad":
            raise ValueError("bad example")
        return 1.0

    def evaluate_batch(pairs):
        raise ValueError("grouped evaluator failed")

    budget = BudgetTracker(max_evals=4)
    task = Task(name="task", train_set=["good", "bad"])
    server = EvalServer(task, evaluate, budget, batch_evaluate=evaluate_batch)
    try:
        average, info = server.evaluate_examples("candidate")
    finally:
        server.stop()

    assert average == 0.5
    assert info["scores"] == {"train_0": 1.0, "train_1": 0.0}
    assert info["errors"] == {"train_1": "bad example"}
    assert budget.used == 4
    assert sorted(entry["score"] for entry in budget._log) == [0.0, 0.0, 0.0, 1.0]
