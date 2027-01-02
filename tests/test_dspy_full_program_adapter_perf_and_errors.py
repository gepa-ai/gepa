# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Regression and performance-contract tests for DspyAdapter (full-program evolution)."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest


class _StubHistory:
    def __init__(self, messages: list[dict[str, Any]]):
        self.messages = messages


class _StubFailedPrediction:
    def __init__(self, completion_text: str):
        self.completion_text = completion_text


class _StubExample(dict):
    def __init__(self, data: dict[str, Any], input_keys: set[str]):
        super().__init__(data)
        self._input_keys = input_keys

    def inputs(self) -> dict[str, Any]:
        return {k: v for k, v in self.items() if k in self._input_keys}


class _StubPrediction(dict):
    pass


class _StubModule:
    def set_lm(self, lm: Any) -> None:
        self.lm = lm


def _import_full_program_adapter(monkeypatch: pytest.MonkeyPatch):
    """Import full_program_adapter using real dspy when installed, or a clean stub otherwise."""
    if importlib.util.find_spec("dspy") is not None:
        import gepa.adapters.dspy_full_program_adapter.full_program_adapter as mod

        return mod, mod.dspy.adapters.types.History, mod.dspy.teleprompt.bootstrap_trace.FailedPrediction, True

    dspy_mod = types.ModuleType("dspy")
    dspy_mod.LM = object  # type: ignore[attr-defined]
    dspy_mod.Module = _StubModule  # type: ignore[attr-defined]

    adapters_mod = types.ModuleType("dspy.adapters")
    types_mod = types.ModuleType("dspy.adapters.types")
    types_mod.History = _StubHistory  # type: ignore[attr-defined]
    adapters_mod.types = types_mod  # type: ignore[attr-defined]

    eval_mod = types.ModuleType("dspy.evaluate")
    eval_mod.Evaluate = MagicMock  # type: ignore[attr-defined]

    prim_mod = types.ModuleType("dspy.primitives")
    prim_mod.Example = _StubExample  # type: ignore[attr-defined]
    prim_mod.Prediction = _StubPrediction  # type: ignore[attr-defined]

    tele_mod = types.ModuleType("dspy.teleprompt")
    boot_mod = types.ModuleType("dspy.teleprompt.bootstrap_trace")
    boot_mod.FailedPrediction = _StubFailedPrediction  # type: ignore[attr-defined]
    boot_mod.TraceData = tuple  # type: ignore[attr-defined]
    boot_mod.bootstrap_trace_data = MagicMock  # type: ignore[attr-defined]
    tele_mod.bootstrap_trace = boot_mod  # type: ignore[attr-defined]

    dspy_mod.adapters = adapters_mod  # type: ignore[attr-defined]
    dspy_mod.evaluate = eval_mod  # type: ignore[attr-defined]
    dspy_mod.primitives = prim_mod  # type: ignore[attr-defined]
    dspy_mod.teleprompt = tele_mod  # type: ignore[attr-defined]

    for name, mod_obj in [
        ("dspy", dspy_mod),
        ("dspy.adapters", adapters_mod),
        ("dspy.adapters.types", types_mod),
        ("dspy.evaluate", eval_mod),
        ("dspy.primitives", prim_mod),
        ("dspy.teleprompt", tele_mod),
        ("dspy.teleprompt.bootstrap_trace", boot_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod_obj)
    monkeypatch.delitem(sys.modules, "gepa.adapters.dspy_full_program_adapter.full_program_adapter", raising=False)

    mod = importlib.import_module("gepa.adapters.dspy_full_program_adapter.full_program_adapter")
    return mod, _StubHistory, _StubFailedPrediction, False


def test_make_reflective_dataset_build_failure_skips_rebuild_and_returns_list(monkeypatch: pytest.MonkeyPatch):
    mod, _, _, _ = _import_full_program_adapter(monkeypatch)
    adapter = mod.DspyAdapter(task_lm=MagicMock(), metric_fn=MagicMock(), reflection_lm=MagicMock())
    adapter.build_program = MagicMock(side_effect=AssertionError("build_program must not be called on build error"))

    eval_batch = mod.EvaluationBatch(
        outputs=[None, None],
        scores=[0.0, 0.0],
        trajectories="Syntax Error in code: invalid syntax",
    )

    result = adapter.make_reflective_dataset(
        candidate={"program": "def broken("},
        eval_batch=eval_batch,
        components_to_update=["program"],
    )

    assert result == {"program": [{"Feedback": "Syntax Error in code: invalid syntax"}]}
    assert isinstance(result["program"], list)
    adapter.build_program.assert_not_called()


def test_make_reflective_dataset_validates_components_before_build_program(monkeypatch: pytest.MonkeyPatch):
    mod, _, _, _ = _import_full_program_adapter(monkeypatch)
    adapter = mod.DspyAdapter(task_lm=MagicMock(), metric_fn=MagicMock(), reflection_lm=MagicMock())
    adapter.build_program = MagicMock(side_effect=AssertionError("should validate components first"))

    eval_batch = mod.EvaluationBatch(outputs=[], scores=[], trajectories=[])
    with pytest.raises(AssertionError, match="components_to_update"):
        adapter.make_reflective_dataset(candidate={"program": ""}, eval_batch=eval_batch, components_to_update=["a"])


def test_make_reflective_dataset_hoists_named_predictors_and_caches_signatures(monkeypatch: pytest.MonkeyPatch):
    mod, history_cls, _, _ = _import_full_program_adapter(monkeypatch)
    adapter = mod.DspyAdapter(task_lm=MagicMock(), metric_fn=MagicMock(), reflection_lm=MagicMock())

    class FakeSig:
        def __init__(self, name: str):
            self.name = name
            self.equals_calls = 0

        def equals(self, other: Any) -> bool:
            self.equals_calls += 1
            return isinstance(other, FakeSig) and other.name == self.name

    class FakePredictor:
        def __init__(self, name: str):
            self.signature = FakeSig(name)

    predictors = [(f"mod_{i}", FakePredictor(f"sig_{i}")) for i in range(8)]
    proposed_program = MagicMock()
    proposed_program.named_predictors.return_value = predictors
    adapter.build_program = MagicMock(return_value=(proposed_program, None))

    shared_history = history_cls(messages=[{"a": f"msg-{i}"} for i in range(10)])
    trajectories = []
    for ex_i in range(20):
        trace = [(predictors[ex_i % 8][1], {"q": f"q-{ex_i}-{s}", "ctx": "c"}, {"ans": f"a-{s}"}) for s in range(6)]
        trajectories.append(
            {
                "trace": trace,
                "example": _StubExample({"q": f"q-{ex_i}"}, {"q"}),
                "prediction": {"ans": "done"},
                "score": 1.0,
            }
        )
    # Add a crashed/empty-trace example with prediction=None that must be skipped before unpacking
    trajectories.append(
        {
            "trace": [],
            "example": _StubExample({"q": "crashed"}, {"q"}),
            "prediction": None,
            "score": None,
        }
    )
    # Add a History-bearing trace entry
    trajectories.append(
        {
            "trace": [(predictors[0][1], {"q": "hq", "history": shared_history}, {"ans": "ha"})],
            "example": _StubExample({"q": "hq"}, {"q"}),
            "prediction": {"ans": "ha"},
            "score": 1.0,
        }
    )

    eval_batch = mod.EvaluationBatch(outputs=[], scores=[], trajectories=trajectories)
    result = adapter.make_reflective_dataset(
        candidate={"program": "dummy"},
        eval_batch=eval_batch,
        components_to_update=["program"],
    )

    assert len(result["program"]) == 21
    assert proposed_program.named_predictors.call_count == 1
    assert [pred.signature.equals_calls for _name, pred in predictors] == list(range(8, 0, -1))
    hist_inputs = result["program"][-1]["Program Trace"][0]["Inputs"]
    assert "```json\n  0: {'a': 'msg-0'}\n" in hist_inputs["Context"]
    assert "history" not in hist_inputs


def test_select_trace_instances_handles_case_variant_trajectory_and_shared_history(monkeypatch: pytest.MonkeyPatch):
    mod, history_cls, _, _ = _import_full_program_adapter(monkeypatch)

    pred = object()
    trace = [
        (pred, {"Trajectory": "step 0\n"}, {"thought": object()}),
        (pred, {"Trajectory": "step 0\nstep 1\n"}, {"thought": object()}),
    ]
    selected = mod._select_trace_instances_for_reflection(trace)
    assert selected == [trace[1]]

    # Shared history with non-shareable outputs collapses via O(1) id lookup
    react_pred = object()
    thoughts = [object(), object(), object()]
    hist = history_cls(messages=[{"thought": t, "extra": "x"} for t in thoughts])
    hist_trace = [(react_pred, {"q": "hi", "history": hist}, {"thought": t}) for t in thoughts]
    assert mod._select_trace_instances_for_reflection(hist_trace) == [hist_trace[-1]]

    # Shared history with only shareable outputs (strings) does not collapse
    const_hist = history_cls(messages=[{"a": "x", "b": "y"}])
    indep_trace = [
        (react_pred, {"q": "q1", "history": const_hist}, {"ans": "x"}),
        (react_pred, {"q": "q2", "history": const_hist}, {"ans": "y"}),
    ]
    assert mod._select_trace_instances_for_reflection(indep_trace) == indep_trace


def test_load_dspy_program_from_code_compiles_once_and_handles_errors(monkeypatch: pytest.MonkeyPatch):
    mod, _, _, using_real_dspy = _import_full_program_adapter(monkeypatch)
    adapter = mod.DspyAdapter(task_lm=MagicMock(), metric_fn=MagicMock(), reflection_lm=MagicMock())

    compile_calls = 0
    real_compile = compile

    def counting_compile(source, filename, mode, *args, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return real_compile(source, filename, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.compile", counting_compile)
    ctx = {"dspy": mod.dspy} if using_real_dspy else {"_StubModule": _StubModule}
    prog, err = adapter.load_dspy_program_from_code(
        "import dspy\nprogram = dspy.Predict('q -> a')" if using_real_dspy else "program = _StubModule()",
        ctx,
    )
    assert err is None
    assert prog is not None
    assert compile_calls == 1

    prog_syn, err_syn = adapter.load_dspy_program_from_code("def bad(:", {})
    assert prog_syn is None and "Syntax Error" in err_syn

    prog_rt, err_rt = adapter.load_dspy_program_from_code("raise ValueError('boom')", {})
    assert prog_rt is None and "Error in executing code" in err_rt

    prog_missing, err_missing = adapter.load_dspy_program_from_code("x = 1", {})
    assert prog_missing is None and "did not define a `program`" in err_missing

    prog_bad_type, err_bad_type = adapter.load_dspy_program_from_code("program = 123", {})
    assert prog_bad_type is None and "not `dspy.Module`" in err_bad_type
