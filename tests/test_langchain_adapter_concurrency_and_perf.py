# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Concurrency, data-isolation, logging-gate, and performance tests for LangChainAdapter."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor
from typing import Any

import pytest


class _StubBaseChatModel:
    def invoke(self, messages: Any) -> Any:
        raise NotImplementedError


class _StubMessage:
    def __init__(self, content: Any):
        self.content = content


def _import_langchain_adapter(monkeypatch: pytest.MonkeyPatch):
    """Import langchain_adapter using real langchain_core when installed, or a clean stub otherwise."""
    if importlib.util.find_spec("langchain_core") is not None:
        from langchain_core.language_models import BaseChatModel
        from langchain_core.messages import AIMessage, HumanMessage

        import gepa.adapters.langchain_adapter.langchain_adapter as mod

        return mod, AIMessage, HumanMessage, BaseChatModel

    lc_mod = types.ModuleType("langchain_core")
    lm_mod = types.ModuleType("langchain_core.language_models")
    lm_mod.BaseChatModel = _StubBaseChatModel  # type: ignore[attr-defined]
    msg_mod = types.ModuleType("langchain_core.messages")
    msg_mod.AIMessage = _StubMessage  # type: ignore[attr-defined]
    msg_mod.HumanMessage = _StubMessage  # type: ignore[attr-defined]
    lc_mod.language_models = lm_mod  # type: ignore[attr-defined]
    lc_mod.messages = msg_mod  # type: ignore[attr-defined]

    for name, mod_obj in [
        ("langchain_core", lc_mod),
        ("langchain_core.language_models", lm_mod),
        ("langchain_core.messages", msg_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod_obj)
    monkeypatch.delitem(sys.modules, "gepa.adapters.langchain_adapter.langchain_adapter", raising=False)

    mod = importlib.import_module("gepa.adapters.langchain_adapter.langchain_adapter")
    return mod, _StubMessage, _StubMessage, _StubBaseChatModel


def test_rejects_non_positive_num_threads(monkeypatch: pytest.MonkeyPatch):
    mod, _, _, _ = _import_langchain_adapter(monkeypatch)
    with pytest.raises(ValueError, match="num_threads must be >= 1"):
        mod.LangChainAdapter(rollout_fn=lambda c, e: {}, eval_fn=lambda e, s: (0.0, ""), num_threads=0)


def test_empty_and_single_worker_batches_skip_thread_pool(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, _ = _import_langchain_adapter(monkeypatch)

    def forbid_pool(*args: Any, **kwargs: Any):
        raise AssertionError("ThreadPoolExecutor must not be instantiated for empty or single-worker batches")

    monkeypatch.setattr(mod, "ThreadPoolExecutor", forbid_pool)

    def rollout(candidate, ex):
        return {"messages": [ai_msg_cls(content=f"ans:{ex['input']}")]}

    adapter = mod.LangChainAdapter(
        rollout_fn=rollout,
        eval_fn=lambda ex, state: (1.0, "ok"),
        num_threads=1,
        show_progress=False,
    )

    empty = adapter.evaluate(batch=[], candidate={"p": "hi"}, capture_traces=True)
    assert empty.outputs == []
    assert empty.scores == []
    assert empty.trajectories == []

    single = adapter.evaluate(batch=[{"input": "q1"}], candidate={"p": "hi"}, capture_traces=True)
    assert single.scores == [1.0]
    assert single.outputs[0]["response"] == "ans:q1"

    # Even with default num_threads=32, a 1-item batch must execute inline without spawning a pool
    adapter_default = mod.LangChainAdapter(rollout_fn=rollout, eval_fn=lambda e, s: (1.0, "ok"), show_progress=False)
    res = adapter_default.evaluate(batch=[{"input": "q2"}], candidate={"p": "hi"}, capture_traces=False)
    assert res.outputs[0]["response"] == "ans:q2"


def test_parallel_pool_caps_max_workers_to_batch_size_and_preserves_order(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, _ = _import_langchain_adapter(monkeypatch)
    seen_max_workers: list[int] = []

    class TrackingPool(RealThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            seen_max_workers.append(kwargs.get("max_workers", args[0] if args else None))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mod, "ThreadPoolExecutor", TrackingPool)

    def rollout(candidate, ex):
        return {"messages": [ai_msg_cls(content=ex["input"].upper())]}

    adapter = mod.LangChainAdapter(
        rollout_fn=rollout,
        eval_fn=lambda ex, state: (1.0, f"fb:{ex['input']}"),
        num_threads=32,
        show_progress=False,
    )
    batch = [{"input": f"item-{i}"} for i in range(4)]
    res = adapter.evaluate(batch=batch, candidate={"p": "sys"}, capture_traces=True)

    assert seen_max_workers == [4]
    assert [o["response"] for o in res.outputs] == ["ITEM-0", "ITEM-1", "ITEM-2", "ITEM-3"]
    assert res.trajectories is not None
    assert [t["feedback"] for t in res.trajectories] == ["fb:item-0", "fb:item-1", "fb:item-2", "fb:item-3"]


def test_debug_disabled_skips_truncate_and_handles_dict_messages(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, _ = _import_langchain_adapter(monkeypatch)
    truncate_calls = 0
    real_truncate = mod._truncate

    def spy_truncate(text: str, limit: int = 800) -> str:
        nonlocal truncate_calls
        truncate_calls += 1
        return real_truncate(text, limit=limit)

    monkeypatch.setattr(mod, "_truncate", spy_truncate)

    adapter_logger = logging.getLogger(mod.__name__)
    prev_level = adapter_logger.level
    adapter_logger.setLevel(logging.WARNING)
    try:

        def rollout(candidate, ex):
            if ex["input"] == "dict-msg":
                return {"messages": [{"role": "assistant", "content": "plain-dict-reply"}]}
            return {"messages": [ai_msg_cls(content=[{"type": "text", "text": None}, {"type": "text", "text": "ok"}])]}

        adapter = mod.LangChainAdapter(
            rollout_fn=rollout,
            eval_fn=lambda ex, state: (1.0, "line1\nline2"),
            num_threads=2,
            show_progress=False,
        )
        res = adapter.evaluate(
            batch=[{"input": "dict-msg"}, {"input": "block-msg"}],
            candidate={"system": "a\nb\nc"},
            capture_traces=False,
        )
        assert res.outputs[0]["response"] == "plain-dict-reply"
        assert res.outputs[1]["response"] == "ok"
        assert truncate_calls == 0
    finally:
        adapter_logger.setLevel(prev_level)


def test_make_reflective_dataset_isolates_components_from_cross_mutation(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, _ = _import_langchain_adapter(monkeypatch)

    def rollout(candidate, ex):
        return {"messages": [ai_msg_cls(content=f"out:{ex['input']}")]}

    adapter = mod.LangChainAdapter(
        rollout_fn=rollout,
        eval_fn=lambda ex, state: (1.0, "good"),
        num_threads=1,
        show_progress=False,
    )
    eval_batch = adapter.evaluate(
        batch=[{"input": "q1"}],
        candidate={"a": "p1", "b": "p2"},
        capture_traces=True,
    )

    ds = adapter.make_reflective_dataset(
        candidate={"a": "p1", "b": "p2"},
        eval_batch=eval_batch,
        components_to_update=["a", "b"],
    )

    assert ds["a"] == ds["b"]
    assert ds["a"] is not ds["b"]
    assert ds["a"][0] is not ds["b"][0]

    # Mutating component 'a' must not affect component 'b'
    ds["a"][0]["Feedback"] = "mutated"
    ds["a"].append({"Inputs": "extra"})
    assert ds["b"][0]["Feedback"] == "good"
    assert len(ds["b"]) == 1


def test_extract_content_text_handles_none_blocks_without_crashing(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, base_model_cls = _import_langchain_adapter(monkeypatch)
    state = {"messages": [ai_msg_cls(content=[{"type": "text", "text": None}, {"type": "text", "text": "hello"}])]}
    assert mod.last_message_text(state) == "hello"

    class DummyModel(base_model_cls):
        def invoke(self, messages):
            return ai_msg_cls(content=[{"type": "text", "text": None}, " world"])

    fn = mod.make_reflection_lm(DummyModel())
    assert fn("prompt") == " world"


def test_parallel_failure_counting_and_thread_safety(monkeypatch: pytest.MonkeyPatch):
    mod, ai_msg_cls, _, _ = _import_langchain_adapter(monkeypatch)
    counter_lock = threading.Lock()
    seen_threads: set[int] = set()

    def rollout(candidate, ex):
        with counter_lock:
            seen_threads.add(threading.get_ident())
        if ex["input"] == "bad":
            raise ValueError("boom")
        return {"messages": [ai_msg_cls(content="ok")]}

    adapter = mod.LangChainAdapter(
        rollout_fn=rollout,
        eval_fn=lambda ex, state: (0.0 if state.get("error") else 1.0, "fb"),
        num_threads=4,
        show_progress=False,
    )
    batch = [{"input": "good"}, {"input": "bad"}, {"input": "good"}]
    res = adapter.evaluate(batch=batch, candidate={"p": "sys"}, capture_traces=True)
    assert res.scores == [1.0, 0.0, 1.0]
    assert isinstance(res.trajectories[1]["state"]["error"], ValueError)
    assert len(seen_threads) >= 1
