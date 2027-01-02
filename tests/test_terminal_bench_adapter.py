# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Tests for TerminalBench adapter result parsing, crash resilience, and evaluation isolation."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest


class _StubCommandBatchResponse:
    def __init__(self, payload: dict[str, Any]):
        self._payload = payload

    @classmethod
    def model_validate_json(cls, raw: str) -> _StubCommandBatchResponse:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("expected JSON object")
        return cls(data)

    def model_dump_json(self) -> str:
        return json.dumps(self._payload)


def _import_terminal_bench_adapter(monkeypatch: pytest.MonkeyPatch):
    """Import terminal_bench_adapter using real terminal_bench when installed, or a clean stub otherwise."""
    if importlib.util.find_spec("terminal_bench") is not None:
        import gepa.adapters.terminal_bench_adapter.terminal_bench_adapter as mod

        return mod

    tb_mod = types.ModuleType("terminal_bench")
    agents_mod = types.ModuleType("terminal_bench.agents")
    term_mod = types.ModuleType("terminal_bench.agents.terminus_1")
    term_mod.CommandBatchResponse = _StubCommandBatchResponse  # type: ignore[attr-defined]
    agents_mod.terminus_1 = term_mod  # type: ignore[attr-defined]
    tb_mod.agents = agents_mod  # type: ignore[attr-defined]

    for name, mod_obj in [
        ("terminal_bench", tb_mod),
        ("terminal_bench.agents", agents_mod),
        ("terminal_bench.agents.terminus_1", term_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod_obj)
    monkeypatch.delitem(sys.modules, "gepa.adapters.terminal_bench_adapter.terminal_bench_adapter", raising=False)

    return importlib.import_module("gepa.adapters.terminal_bench_adapter.terminal_bench_adapter")


def _write_task_run(
    runs_dir: Path,
    run_id: str,
    task_id: str,
    subdir_name: str,
    *,
    results: dict[str, Any] | None,
    episodes: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] | None = None,
) -> Path:
    task_dir = runs_dir / run_id / task_id / subdir_name
    task_dir.mkdir(parents=True, exist_ok=True)
    if results is not None:
        (task_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    if episodes:
        agent_logs = task_dir / "agent-logs"
        agent_logs.mkdir(parents=True, exist_ok=True)
        for ep_name, (debug_obj, resp_obj) in episodes.items():
            ep_dir = agent_logs / ep_name
            ep_dir.mkdir(parents=True, exist_ok=True)
            if debug_obj is not None:
                (ep_dir / "debug.json").write_text(json.dumps(debug_obj), encoding="utf-8")
            if resp_obj is not None:
                (ep_dir / "response.json").write_text(json.dumps(resp_obj), encoding="utf-8")
    return task_dir


def test_get_results_avoids_task_id_prefix_collision_and_handles_non_numeric_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _import_terminal_bench_adapter(monkeypatch)
    run_id = "run-1"

    # Create both task_1 and task_10 under runs/<run_id>
    _write_task_run(
        tmp_path,
        run_id,
        "task_1",
        "task_1.1-of-1.20260101",
        results={"is_resolved": True, "parser_results": {"t1": "passed", "t2": "passed"}, "failure_mode": "none"},
        episodes={
            "episode-1": ({"input": [{"role": "user", "content": "start"}]}, {"cmd": "ls"}),
            "episode-10": ({"input": [{"role": "user", "content": "mid"}]}, {"cmd": "cat"}),
            "episode-2": ({"input": [{"role": "user", "content": "step2"}]}, {"cmd": "pwd"}),
            "episode-backup": ({"input": [{"role": "user", "content": "ignore"}]}, {"cmd": "bad"}),
        },
    )
    _write_task_run(
        tmp_path,
        run_id,
        "task_10",
        "task_10.1-of-1.20260101",
        results={"is_resolved": False, "parser_results": {"t1": "failed"}, "failure_mode": "parse_error"},
        episodes={},
    )

    success, score, reason, messages = mod.get_results("task_1", run_id, runs_dir=tmp_path)
    assert success is True
    assert score == 2
    assert reason == "none"
    assert messages == [
        {"role": "user", "content": "mid"},
        {"role": "assistant", "content": '{"cmd": "cat"}'},
    ]

    # Empty agent-logs must NOT raise UnboundLocalError and must preserve results.json verdict
    success_10, score_10, reason_10, messages_10 = mod.get_results("task_10", run_id, runs_dir=tmp_path)
    assert success_10 is False
    assert score_10 == 0
    assert reason_10 == "parse_error"
    assert messages_10 == []


def test_get_results_handles_missing_input_in_debug_json_and_missing_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _import_terminal_bench_adapter(monkeypatch)
    _write_task_run(
        tmp_path,
        "run-2",
        "task_x",
        "task_x.1-of-1",
        results={"is_resolved": False, "parser_results": None, "failure_mode": "timeout"},
        episodes={"episode-0": ({"metadata": "no input key"}, {"cmd": "echo hi"})},
    )

    success, score, reason, messages = mod.get_results("task_x", "run-2", runs_dir=tmp_path)
    assert success is False
    assert score == 0
    assert reason == "timeout"
    assert messages == [{"role": "assistant", "content": '{"cmd": "echo hi"}'}]

    with pytest.raises(ValueError, match="No logging directory found"):
        mod.get_results("missing_task", "run-2", runs_dir=tmp_path)


def test_terminus_adapter_empty_batch_capture_traces_and_unique_run_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _import_terminal_bench_adapter(monkeypatch)
    prompt_file = tmp_path / "prompt-templates" / "instruction_prompt.txt"
    runs_dir = tmp_path / "runs"

    recorded_calls: list[tuple[list[str], str, str]] = []

    def fake_run_agent_tb(task_ids, run_id, model_name, instruction_prompt, n_concurrent=6, prompt_template_path=""):
        recorded_calls.append((list(task_ids), run_id, model_name))
        for tid in task_ids:
            _write_task_run(
                runs_dir,
                run_id,
                tid,
                f"{tid}.1-of-1",
                results={"is_resolved": True, "parser_results": {"p1": "passed"}, "failure_mode": "none"},
                episodes={"episode-1": ({"input": [{"role": "user", "content": tid}]}, {"ok": True})},
            )
        return 0

    monkeypatch.setattr(mod, "run_agent_tb", fake_run_agent_tb)

    adapter = mod.TerminusAdapter(
        n_concurrent=2,
        instruction_prompt_path=str(prompt_file),
        runs_dir=runs_dir,
    )

    # Empty batch must not raise IndexError
    empty = adapter.evaluate([], {"instruction_prompt": "do x"}, capture_traces=False)
    assert empty.outputs == []
    assert empty.scores == []
    assert empty.trajectories is None
    assert recorded_calls == []

    # Back-to-back evaluations get distinct run IDs; capture_traces=False omits trajectories
    batch = [mod.TerminalBenchTask(task_id="t1", model_name="m1")]
    r1 = adapter.evaluate(batch, {"instruction_prompt": "p"}, capture_traces=False)
    r2 = adapter.evaluate(batch, {"instruction_prompt": "p"}, capture_traces=True)
    assert r1.trajectories is None
    assert r2.trajectories is not None and len(r2.trajectories) == 1
    assert recorded_calls[0][1] != recorded_calls[1][1]

    # make_reflective_dataset respects components_to_update and isolates mutable message lists
    ds = adapter.make_reflective_dataset(
        {"instruction_prompt": "p"},
        r2,
        components_to_update=["instruction_prompt", "extra_component"],
    )
    assert set(ds.keys()) == {"instruction_prompt", "extra_component"}
    assert ds["instruction_prompt"] == ds["extra_component"]
    assert ds["instruction_prompt"] is not ds["extra_component"]
    ds["instruction_prompt"][0]["Message History"].append({"role": "user", "content": "mutated"})
    assert len(ds["extra_component"][0]["Message History"]) == 2

    # None trajectories handled safely
    empty_traj_batch = mod.EvaluationBatch(outputs=[], scores=[], trajectories=None)
    assert adapter.make_reflective_dataset({"instruction_prompt": "p"}, empty_traj_batch, ["instruction_prompt"]) == {
        "instruction_prompt": []
    }
