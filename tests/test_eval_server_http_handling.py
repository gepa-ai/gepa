# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Regression tests for EvalServer HTTP request parsing and falsy example IDs."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from gepa.oa.budget import BudgetTracker
from gepa.oa.eval_server import EvalServer
from gepa.oa.task import Task


def _post_raw(url: str, data: bytes, headers: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_handle_evaluate_preserves_empty_string_example_id() -> None:
    """An example whose registered id is '' must be passed to the evaluator, not dropped to None."""
    seen: list[tuple[str, Any]] = []

    def evaluator(candidate: str, example: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        seen.append((candidate, example))
        return float(example["score"]), {"seen_id": example["id"]}

    task = Task(
        name="empty-id-task",
        seed_candidate="seed",
        train_set=[{"id": "", "score": 0.75}],
    )
    server = EvalServer(task, evaluator, BudgetTracker(max_evals=5))
    port = server.start()
    try:
        status, payload = _post_raw(
            f"http://localhost:{port}/evaluate",
            json.dumps({"candidate": "cand", "example_id": ""}).encode(),
        )
        assert status == 200
        assert payload["score"] == 0.75
        assert seen == [("cand", {"id": "", "score": 0.75})]
    finally:
        server.stop()


@pytest.mark.parametrize(
    "endpoint,raw_body",
    [
        ("/evaluate", b"{not valid json"),
        ("/evaluate", b"[]"),
        ("/evaluate", b"null"),
        ("/evaluate", b"123"),
        ("/evaluate_examples", b"{not valid json"),
        ("/evaluate_examples", b"[]"),
        ("/validate", b"{not valid json"),
        ("/validate", b"[]"),
    ],
)
def test_malformed_or_non_object_json_returns_400(endpoint: str, raw_body: bytes) -> None:
    """Malformed or non-object JSON bodies must return HTTP 400 instead of dropping the connection."""
    task = Task(
        name="bad-json-task",
        seed_candidate="seed",
        train_set=[{"id": "ex_0", "score": 1.0}],
        val_set=[{"id": "val_0", "score": 1.0}],
    )
    server = EvalServer(task, lambda c, ex: (1.0, {}), BudgetTracker(max_evals=5))
    port = server.start()
    try:
        status, payload = _post_raw(f"http://localhost:{port}{endpoint}", raw_body)
        assert status == 400
        assert "error" in payload
        assert server.budget.used == 0
    finally:
        server.stop()


def test_invalid_content_length_returns_400() -> None:
    """A non-numeric or negative Content-Length header must return HTTP 400."""
    task = Task(name="bad-header-task", seed_candidate="seed")
    server = EvalServer(task, lambda c: (1.0, {}), BudgetTracker(max_evals=5))
    port = server.start()
    try:
        status, payload = _post_raw(
            f"http://localhost:{port}/evaluate",
            b"{}",
            headers={"Content-Length": "not-a-number"},
        )
        assert status == 400
        assert "error" in payload
        assert server.budget.used == 0
    finally:
        server.stop()


def test_handle_evaluate_examples_rejects_non_list_example_ids() -> None:
    """Passing a string instead of a list for example_ids must be rejected as a type error, not iterated by char."""
    task = Task(
        name="bad-ids-task",
        seed_candidate="seed",
        train_set=[{"id": "a", "score": 1.0}, {"id": "b", "score": 1.0}],
    )
    server = EvalServer(task, lambda c, ex: (1.0, {}), BudgetTracker(max_evals=5))
    port = server.start()
    try:
        status, payload = _post_raw(
            f"http://localhost:{port}/evaluate_examples",
            json.dumps({"candidate": "cand", "example_ids": "ab"}).encode(),
        )
        assert status == 400
        assert "list" in payload["error"]
        assert server.budget.used == 0
    finally:
        server.stop()
