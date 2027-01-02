# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Tests for DSPy multimodal and tool instruction proposers."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import sys
import types
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest


class _StubBaseType:
    """Minimal stand-in for dspy.adapters.types.base_type.Type."""


class _StubSignature:
    """Minimal stand-in for dspy.Signature supporting dynamic append()."""

    @classmethod
    def append(cls, name: str, field_obj: Any, type_: Any = None) -> type[_StubSignature]:
        attrs = {k: v for k, v in cls.__dict__.items() if not k.startswith("__")}
        attrs[name] = field_obj
        return type(f"{cls.__name__}_{name}", (_StubSignature,), attrs)


@dataclass
class _StubInputField:
    desc: str = ""
    annotation: Any = None


@dataclass
class _StubOutputField:
    desc: str = ""
    default: Any = None


class _StubTool:
    def __init__(self, func: Any, name: str, desc: str = ""):
        self.func = func
        self.name = name
        self.desc = desc
        self.args: dict[str, Any] = {}


class _StubModule:
    def __init__(self):
        pass


class _StubPredict:
    last_result: ClassVar[Any] = None
    last_kwargs: ClassVar[dict[str, Any]] = {}

    def __init__(self, signature: Any):
        self.signature = signature

    def __call__(self, **kwargs: Any) -> Any:
        _StubPredict.last_kwargs = kwargs
        return _StubPredict.last_result


def _import_instruction_proposal(monkeypatch: pytest.MonkeyPatch):
    """Import instruction_proposal using real dspy when installed, or a clean stub otherwise."""
    if importlib.util.find_spec("dspy") is not None:
        import gepa.adapters.dspy_adapter.instruction_proposal as mod

        return mod, mod.dspy.adapters.types.base_type.Type

    dspy_mod = types.ModuleType("dspy")
    dspy_mod.Signature = _StubSignature  # type: ignore[attr-defined]
    dspy_mod.InputField = _StubInputField  # type: ignore[attr-defined]
    dspy_mod.OutputField = _StubOutputField  # type: ignore[attr-defined]
    dspy_mod.Tool = _StubTool  # type: ignore[attr-defined]
    dspy_mod.Module = _StubModule  # type: ignore[attr-defined]
    dspy_mod.Predict = _StubPredict  # type: ignore[attr-defined]

    adapters_mod = types.ModuleType("dspy.adapters")
    types_mod = types.ModuleType("dspy.adapters.types")
    base_type_mod = types.ModuleType("dspy.adapters.types.base_type")
    base_type_mod.Type = _StubBaseType  # type: ignore[attr-defined]
    types_mod.base_type = base_type_mod  # type: ignore[attr-defined]
    adapters_mod.types = types_mod  # type: ignore[attr-defined]
    dspy_mod.adapters = adapters_mod  # type: ignore[attr-defined]

    for name, mod_obj in [
        ("dspy", dspy_mod),
        ("dspy.adapters", adapters_mod),
        ("dspy.adapters.types", types_mod),
        ("dspy.adapters.types.base_type", base_type_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod_obj)
    monkeypatch.delitem(sys.modules, "gepa.adapters.dspy_adapter.instruction_proposal", raising=False)

    mod = importlib.import_module("gepa.adapters.dspy_adapter.instruction_proposal")
    return mod, _StubBaseType


def test_analyze_feedback_patterns_avoids_substring_and_negation_false_positives(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _import_instruction_proposal(monkeypatch)
    proposer = mod.SingleComponentMultiModalProposer()

    dataset = [
        {"Feedback": "The answer is incorrect and misses edge cases."},
        {"Feedback": "The extracted value is inaccurate."},
        {"Feedback": "The response is not correct and not accurate."},
        {"Feedback": "This approach is not good and is not well structured."},
        {"Feedback": "The agent dwells on irrelevant text and finished unsuccessfully."},
        {"Feedback": "The output is not good, although the format is correct."},
        {"Feedback": "The answer is accurate."},
        {"Feedback": "Needs domain-specific background context; the model should  know the schema."},
        {"Feedback": "Subdomain transfer with unspecific output."},
        {"Feedback": None},
        {"Feedback": ""},
        {},
    ]

    analysis = proposer._analyze_feedback_patterns(dataset)

    assert analysis["error_patterns"] == [
        "the answer is incorrect and misses edge cases.",
        "the extracted value is inaccurate.",
    ]
    assert analysis["success_patterns"] == [
        "the output is not good, although the format is correct.",
        "the answer is accurate.",
    ]
    assert analysis["domain_knowledge_gaps"] == [
        "needs domain-specific background context; the model should  know the schema.",
    ]
    assert analysis["summary"] == "Patterns identified: 2 error(s), 2 success(es), 1 knowledge gap(s)"


def test_format_examples_markdown_exact_structure_and_images(monkeypatch: pytest.MonkeyPatch):
    mod, base_type = _import_instruction_proposal(monkeypatch)
    proposer = mod.SingleComponentMultiModalProposer()

    class DummyImage(base_type):
        def __init__(self, label: str):
            self.label = label

    img1 = DummyImage("img1")
    img2 = DummyImage("img2")

    dataset = [
        {
            "Inputs": {"question": "  What is shown?  ", "empty_map": {}, "image": img1},
            "Items": [{"a": 1}, (), [img2, {"b": [{"c": "deep"}]}]],
            "Feedback": "The answer is incorrect.",
        },
        {
            "Inputs": "plain text",
            "Feedback": "The answer is correct.",
        },
    ]

    formatted, image_map = proposer._format_examples_with_pattern_analysis(dataset)

    assert image_map == {0: [img1, img2]}
    assert formatted.startswith("## Feedback Pattern Analysis\n")
    assert "**Common Issues Found (1 examples):**" in formatted
    assert "**Successful Approaches Found (1 examples):**" in formatted
    assert "The examples below include visual content (2 images total)." in formatted
    assert "[IMAGE-1 - see visual content]" in formatted
    assert "[IMAGE-2 - see visual content]" in formatted
    assert "### empty_map\n\n" in formatted
    assert "###### c\ndeep\n" in formatted

    multimodal = proposer._create_multimodal_examples(formatted, image_map)
    assert multimodal == [formatted, img1, img2]

    text_only, empty_map = proposer._format_examples_for_instruction_generation([{"Feedback": "ok"}])
    assert empty_map == {}
    assert proposer._create_multimodal_examples(text_only, empty_map) == text_only


def test_tool_proposer_preserves_predictor_keys_when_lm_returns_none(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _import_instruction_proposal(monkeypatch)

    @dataclass
    class FakeResult:
        improved_predictor_instruction: str | None = None
        improved_extract_instruction: str | None = None
        improved_tool_search_desc: str | None = "Updated search tool description"
        improved_tool_search_arg_query_desc: str | None = None

    _StubPredict.last_result = FakeResult()
    proposer = mod.ToolProposer()

    initial_config = {
        "react": "Original react instruction",
        "extract": "Original extract instruction",
        "tools": {
            "search": {
                "desc": "Original search desc",
                "args": {"query": {"type": "string", "description": "Original query desc"}},
            },
            "ping": {
                "desc": "Original ping desc",
            },
        },
    }
    candidate = {"agent": json.dumps(initial_config)}
    reflective_dataset = {"agent": [{"Feedback": "Failed to call search."}]}

    updated = proposer(candidate, reflective_dataset, ["agent"])
    parsed = json.loads(updated["agent"])

    assert parsed["react"] == "Original react instruction"
    assert parsed["extract"] == "Original extract instruction"
    assert parsed["tools"]["search"]["desc"] == "Updated search tool description"
    assert parsed["tools"]["search"]["args"]["query"]["description"] == "Original query desc"
    assert parsed["tools"]["ping"]["desc"] == "Original ping desc"

    # Feeding the updated config into a second optimization round must not raise IndexError
    updated_round_2 = proposer({"agent": updated["agent"]}, reflective_dataset, ["agent"])
    parsed_round_2 = json.loads(updated_round_2["agent"])
    assert parsed_round_2["react"] == "Original react instruction"
    assert parsed_round_2["extract"] == "Original extract instruction"


def test_tool_proposer_rejects_config_without_predictors_and_formats_debug_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    mod, _ = _import_instruction_proposal(monkeypatch)
    proposer = mod.ToolProposer()

    with caplog.at_level(logging.DEBUG, logger=mod.__name__):
        skipped = proposer(
            candidate={"a": json.dumps({"react": "inst", "tools": {}})},
            reflective_dataset={},
            components_to_update=["a"],
        )
    assert skipped == {}
    assert "not in candidate=False, not in reflective_dataset=True" in caplog.text

    with pytest.raises(ValueError, match="no predictor instruction keys"):
        proposer(
            candidate={"broken": json.dumps({"tools": {}})},
            reflective_dataset={"broken": [{"Feedback": "error"}]},
            components_to_update=["broken"],
        )


def test_tool_proposer_format_examples_matches_multimodal_text_output(monkeypatch: pytest.MonkeyPatch):
    mod, _ = _import_instruction_proposal(monkeypatch)
    proposer = mod.ToolProposer()
    examples = [
        {"Inputs": {"x": [1, {"y": "hello"}]}, "Generated Outputs": {"out": ""}, "Feedback": "missing field"},
        {"Inputs": {}, "Feedback": "good"},
    ]
    formatted = proposer._format_examples(examples)
    expected = (
        "# Example 1\n"
        "## Inputs\n"
        "### x\n"
        "#### Item 1\n"
        "1\n\n"
        "#### Item 2\n"
        "##### y\n"
        "hello\n\n"
        "## Generated Outputs\n"
        "### out\n"
        "\n\n"
        "## Feedback\n"
        "missing field\n\n"
        "\n\n"
        "# Example 2\n"
        "## Inputs\n"
        "\n"
        "## Feedback\n"
        "good\n\n"
    )
    assert formatted == expected
