"""Example ID collisions must not replace another example's payload."""

import json
import urllib.request

import pytest

from gepa.oa.budget import BudgetTracker
from gepa.oa.eval_server import EvalServer
from gepa.oa.task import Task


@pytest.mark.parametrize("split", ["train", "val"])
def test_fallback_id_collision_preserves_distinct_examples(split):
    examples = [
        {"id": f"{split}_1", "score": 0.0},
        {"id": f"{split}_1", "score": 1.0},
        {"id": f"{split}_1_1", "score": 2.0},
    ]
    task = Task(name="ids", **{f"{split}_set": examples})
    server = EvalServer(task, lambda candidate, example: (example["score"], {}), BudgetTracker())
    try:
        registered = list(server.iter_split(split))
        assert len({eid for eid, _ in registered}) == len(examples)
        assert all(actual is expected for (_, actual), expected in zip(registered, examples, strict=True))
        score, info = server.evaluate_examples("candidate", split=split)
        assert score == 1.0
        assert sorted(info["scores"].values()) == [0.0, 1.0, 2.0]
    finally:
        server.stop()


def test_cross_split_fallback_collision_preserves_training_payload():
    train = {"id": "val_0", "score": 0.0}
    val = {"id": "val_0", "score": 1.0}
    server = EvalServer(
        Task(name="ids", train_set=[train], val_set=[val]),
        lambda candidate, example: (example["score"], {}),
        BudgetTracker(),
    )
    try:
        assert next(server.iter_split("train"))[1] is train
        assert next(server.iter_split("val"))[1] is val
        assert server.evaluate_examples("candidate", split="train")[0] == 0.0
        assert server.validate("candidate")["val_score"] == 1.0
    finally:
        server.stop()


def test_same_object_across_splits_retains_its_stable_id():
    example = {"id": "shared", "score": 1.0}
    server = EvalServer(
        Task(name="ids", train_set=[example], val_set=[example]),
        lambda candidate, example: (example["score"], {}),
        BudgetTracker(),
    )
    try:
        assert list(server.iter_split("train")) == [("shared", example)]
        assert list(server.iter_split("val")) == [("shared", example)]
    finally:
        server.stop()


@pytest.mark.parametrize("use_explicit_ids", [False, True])
def test_http_evaluates_each_visible_id_once(use_explicit_ids):
    shared = {"id": "shared", "score": 1.0}
    validation = {"id": "validation", "score": 0.0}
    calls = []

    def evaluate(candidate, example):
        calls.append(example["id"])
        return example["score"], {}

    server = EvalServer(
        Task(name="ids", train_set=[shared], val_set=[shared, validation]),
        evaluate,
        BudgetTracker(max_evals=2),
    )
    try:
        body: dict[str, object] = {"candidate": "candidate"}
        if use_explicit_ids:
            body["example_ids"] = ["shared", "shared", "validation"]
        request = urllib.request.Request(
            f"{server.url}/evaluate_examples",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            payload = json.load(response)
        with urllib.request.urlopen(f"{server.url}/task", timeout=5) as response:
            task = json.load(response)

        assert task["train_size"] == 2
        assert payload["scores"] == {"shared": 1.0, "validation": 0.0}
        assert payload["average_score"] == 0.5
        assert payload["num_evaluated"] == payload["budget"]["used"] == 2
        assert sorted(calls) == ["shared", "validation"]
        assert [entry["val_score"] for entry in server.progress_log] == [0.5]
    finally:
        server.stop()


@pytest.mark.parametrize("budget", [1, 2])
def test_all_split_evaluates_shared_example_once(budget):
    shared = {"id": "shared", "score": 1.0}
    batches = []

    def evaluate_batch(pairs):
        batches.append([example["id"] for _, example in pairs])
        return [(example["score"], {}) for _, example in pairs]

    server = EvalServer(
        Task(name="ids", train_set=[shared], val_set=[shared]),
        None,
        BudgetTracker(max_evals=budget),
        batch_evaluate=evaluate_batch,
    )
    try:
        score, info = server.evaluate_examples("candidate", split="all")
        assert score == 1.0
        assert info["scores"] == {"shared": 1.0}
        assert info["num_evaluated"] == server.budget.used == 1
        assert batches == [["shared"]]
    finally:
        server.stop()
