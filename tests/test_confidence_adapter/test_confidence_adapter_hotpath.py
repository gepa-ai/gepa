# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Unit tests for ConfidenceAdapter array path extraction, edge-case safety, and hot-path behavior.

Runs without requiring the optional ``llm_structured_confidence`` package by
injecting a lightweight stub module via ``monkeypatch``.
"""

from __future__ import annotations

import builtins
import json
import math
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gepa.adapters.confidence_adapter import confidence_adapter as ca_mod
from gepa.adapters.confidence_adapter.confidence_adapter import (
    ConfidenceAdapter,
    _build_feedback,
    _extract_answer_from_json,
    _safe_exp_probability,
)


def _install_stub_confidence(monkeypatch: pytest.MonkeyPatch, *, joint_logprob: float = -0.16) -> dict[str, int]:
    counts = {"extract_calls": 0}
    alts = [
        SimpleNamespace(token="Food", probability=0.85, resolved_value="Food & Drinks/Restaurants"),
        SimpleNamespace(token="Bills", probability=0.10, resolved_value="Bills/Electricity"),
        SimpleNamespace(token="Shop", probability=0.05, resolved_value="Shopping/Electronics"),
        SimpleNamespace(token="Travel", probability=0.02, resolved_value="Travel/Transit"),
    ]
    entry = SimpleNamespace(field_logprob=SimpleNamespace(joint_logprob=joint_logprob, top_logprobs=alts))

    stub = ModuleType("llm_structured_confidence")

    def _extract(response: Any, field_path: str, response_schema: Any = None) -> list[Any]:
        counts["extract_calls"] += 1
        return [entry]

    stub.extract_logprobs = _extract  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llm_structured_confidence", stub)
    return counts


class TestArrayFieldPathExtraction:
    def test_array_projection_single_element(self):
        text = json.dumps({"results": [{"category": "Bills/Electricity"}]})
        assert _extract_answer_from_json(text, "results[].category") == "Bills/Electricity"

    def test_array_projection_multiple_elements(self):
        text = json.dumps({"results": [{"category": "Bills"}, {"category": "Food"}]})
        assert _extract_answer_from_json(text, "results[].category") == "Bills, Food"

    def test_array_projection_empty_or_missing(self):
        assert _extract_answer_from_json(json.dumps({"results": []}), "results[].category") is None
        assert _extract_answer_from_json(json.dumps({"results": [{"other": "x"}]}), "results[].category") is None
        assert _extract_answer_from_json(json.dumps({"results": "not_a_list"}), "results[].category") is None

    def test_nested_array_and_numeric_index_paths(self):
        nested = json.dumps({"groups": [{"items": [{"label": "A"}, {"label": "B"}]}]})
        assert _extract_answer_from_json(nested, "groups[].items[].label") == "A, B"

        indexed = json.dumps({"items": [{"name": "First"}, {"name": "Second"}]})
        assert _extract_answer_from_json(indexed, "items.0.name") == "First"
        assert _extract_answer_from_json(indexed, "items.1.name") == "Second"
        assert _extract_answer_from_json(indexed, "items.5.name") is None

    def test_dynamic_answer_field_reassignment_updates_parsed_segments(self, monkeypatch: pytest.MonkeyPatch):
        _install_stub_confidence(monkeypatch)
        adapter = ConfidenceAdapter(model=lambda msgs: None, field_path="category_name")
        assert adapter._answer_path_segments == (("category_name", False),)

        adapter.answer_field = "results[].category"
        assert adapter._answer_path_segments == (("results", True), ("category", False))


class TestEdgeCaseSafety:
    def test_extract_text_handles_none_content_for_object_and_dict(self):
        adapter = ConfidenceAdapter(model=lambda msgs: None, field_path="category")

        obj_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
        assert adapter._extract_text(obj_resp) == ""

        dict_resp = {"choices": [{"message": {"content": None}}]}
        assert adapter._extract_text(dict_resp) == ""

    def test_extract_text_empty_choices_raises_value_error(self):
        adapter = ConfidenceAdapter(model=lambda msgs: None, field_path="category")
        with pytest.raises(ValueError, match="empty"):
            adapter._extract_text(SimpleNamespace(choices=[]))

    def test_safe_exp_probability_guards_overflow_and_non_finite(self):
        assert _safe_exp_probability(None) is None
        assert _safe_exp_probability(float("nan")) is None
        assert _safe_exp_probability(float("inf")) is None
        assert _safe_exp_probability(float("-inf")) is None
        assert _safe_exp_probability(1000.0) == 1.0
        assert _safe_exp_probability(0.0) == 1.0
        assert _safe_exp_probability(-1.0) == pytest.approx(math.exp(-1.0))

    def test_build_feedback_does_not_overflow_on_extreme_logprob(self):
        fb = _build_feedback(
            is_correct=True,
            expected="Food",
            got="Food",
            logprob_score=1000.0,
            top_alternatives=[],
            additional_context={},
            high_confidence_prob=0.99,
            low_confidence_prob=0.90,
        )
        assert fb == "Correct."


class TestEvaluateHotPathAndEquivalence:
    def test_empty_batch_short_circuits(self, monkeypatch: pytest.MonkeyPatch):
        counts = _install_stub_confidence(monkeypatch)
        called = 0

        def model(msgs):
            nonlocal called
            called += 1
            return None

        adapter = ConfidenceAdapter(model=model, field_path="category")
        res_no_trace = adapter.evaluate([], {"p": "Classify."}, capture_traces=False)
        res_trace = adapter.evaluate([], {"p": "Classify."}, capture_traces=True)

        assert res_no_trace.outputs == []
        assert res_no_trace.scores == []
        assert res_no_trace.trajectories is None
        assert res_no_trace.objective_scores == []
        assert res_trace.trajectories == []
        assert called == 0
        assert counts["extract_calls"] == 0

    def test_capture_traces_false_skips_feedback_and_hoists_import(self, monkeypatch: pytest.MonkeyPatch):
        _install_stub_confidence(monkeypatch, joint_logprob=-0.2)

        feedback_calls = 0
        orig_build_fb = ca_mod._build_feedback_with_probability

        def counting_build_fb(**kwargs: Any) -> str:
            nonlocal feedback_calls
            feedback_calls += 1
            return orig_build_fb(**kwargs)

        monkeypatch.setattr(ca_mod, "_build_feedback_with_probability", counting_build_fb)

        import_calls = 0
        orig_import = builtins.__import__

        def counting_import(name: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal import_calls
            if name == "llm_structured_confidence":
                import_calls += 1
            return orig_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", counting_import)

        content = json.dumps({"category_name": "Food & Drinks/Restaurants"})
        resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        batch = [
            {
                "input": f"item {i}",
                "additional_context": {"k": "v"},
                "answer": "Food & Drinks/Restaurants" if i % 2 == 0 else "Bills/Electricity",
            }
            for i in range(25)
        ]

        adapter = ConfidenceAdapter(model=lambda msgs: resp, field_path="category_name")

        res_fast = adapter.evaluate(batch, {"p": "Classify."}, capture_traces=False)
        assert feedback_calls == 0
        assert import_calls == 1
        assert len(res_fast.scores) == 25
        assert len(res_fast.outputs) == 25

        res_traced = adapter.evaluate(batch, {"p": "Classify."}, capture_traces=True)
        assert feedback_calls == 25
        assert import_calls == 2
        assert res_fast.outputs == res_traced.outputs
        assert res_fast.scores == res_traced.scores
        assert res_fast.objective_scores == res_traced.objective_scores
