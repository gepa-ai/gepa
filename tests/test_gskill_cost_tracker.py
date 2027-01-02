# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Unit and concurrency tests for UnifiedCostTracker (gskill)."""

from __future__ import annotations

import gc
import json
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from gepa.gskill.gskill import cost_tracker as ct_mod
from gepa.gskill.gskill.cost_tracker import UnifiedCostTracker, reset_tracker


@pytest.fixture(autouse=True)
def _restore_litellm_callbacks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "success_callback", list(litellm.success_callback))


def _make_response(total_tokens: int | None = 450, *, as_dict: bool = False) -> Any:
    if as_dict:
        return {"usage": {"total_tokens": total_tokens}}
    return SimpleNamespace(usage=SimpleNamespace(total_tokens=total_tokens))


class TestUnifiedCostTrackerFixes:
    def test_preserves_existing_litellm_callbacks_and_weakref_gc(self, tmp_path, monkeypatch):
        monkeypatch.setattr(litellm, "success_callback", ["user_custom_callback"])

        tracker = UnifiedCostTracker(log_dir=str(tmp_path))
        assert "user_custom_callback" in litellm.success_callback
        assert tracker._callback in litellm.success_callback

        ref = weakref.ref(tracker)
        tracker.close()
        assert tracker._callback not in litellm.success_callback
        assert "user_custom_callback" in litellm.success_callback
        del tracker

        # Also verify GC reclamation even if close() was not called explicitly
        tracker2 = UnifiedCostTracker(log_dir=str(tmp_path))
        ref2 = weakref.ref(tracker2)
        del tracker2
        gc.collect()
        assert ref() is None
        assert ref2() is None

    def test_write_summary_does_not_divide_by_zero_on_zero_elapsed(self, tmp_path, monkeypatch):
        fixed_time = datetime(2027, 1, 2, 12, 0, 0)

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_time

        monkeypatch.setattr(ct_mod, "datetime", _FrozenDatetime)
        tracker = UnifiedCostTracker(log_dir=str(tmp_path))
        try:
            summary = tracker.write_summary()
            assert "$0.0000/min" in summary
            assert "0.0 calls/min" in summary
            assert tracker.summary_file.exists()
        finally:
            tracker.close()

    def test_handles_none_tokens_none_metadata_none_model_and_dict_responses(self, tmp_path, monkeypatch):
        monkeypatch.setattr(litellm, "completion_cost", lambda **kw: 0.005)

        with UnifiedCostTracker(log_dir=str(tmp_path)) as tracker:
            now = datetime.now()
            # usage.total_tokens is None
            tracker._on_completion(
                {"model": None, "metadata": None},
                _make_response(None),
                now,
                now,
            )
            # dict response with usage.total_tokens
            tracker._on_completion(
                {"model": "custom/pro-model", "metadata": {"type": "reflection"}},
                _make_response(1200, as_dict=True),
                now,
                now,
            )
            # dict usage on object response
            tracker._on_completion(
                {"model": "agent-model"},
                SimpleNamespace(usage={"total_tokens": 300}),
                now,
                now,
            )

            stats = tracker.get_stats()
            assert stats["total_calls"] == 3
            assert stats["agent_calls"] == 2
            assert stats["reflection_calls"] == 1
            assert stats["total_tokens"] == 1500
            assert stats["total_cost"] == pytest.approx(0.015)
            assert stats["agent_cost"] == pytest.approx(0.010)
            assert stats["reflection_cost"] == pytest.approx(0.005)

        lines = [json.loads(line) for line in tracker.log_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 3
        assert lines[0]["model"] == "unknown"
        assert lines[0]["tokens"] == 0
        assert lines[1]["type"] == "REFLECTION"
        assert lines[1]["tokens"] == 1200
        assert lines[2]["type"] == "AGENT"
        assert lines[2]["tokens"] == 300

    def test_completion_cost_exception_defaults_to_zero(self, tmp_path, monkeypatch):
        def boom(**kw):
            raise RuntimeError("pricing unavailable")

        monkeypatch.setattr(litellm, "completion_cost", boom)
        with UnifiedCostTracker(log_dir=str(tmp_path)) as tracker:
            now = datetime.now()
            tracker._on_completion({"model": "unknown-model"}, _make_response(100), now, now)
            stats = tracker.get_stats()
            assert stats["total_calls"] == 1
            assert stats["total_cost"] == 0.0
            assert stats["total_tokens"] == 100


class TestUnifiedCostTrackerConcurrency:
    def test_parallel_logging_produces_exact_counts_and_valid_jsonl(self, tmp_path, monkeypatch):
        monkeypatch.setattr(litellm, "completion_cost", lambda **kw: 0.00125)

        n_threads = 6
        calls_per_thread = 50
        with UnifiedCostTracker(log_dir=str(tmp_path)) as tracker:
            now = datetime.now()

            def worker(tid: int) -> None:
                for i in range(calls_per_thread):
                    is_refl = (tid + i) % 3 == 0
                    kw = {
                        "model": "pro-model" if is_refl else "fast-model",
                        "metadata": {"type": "reflection" if is_refl else "agent"},
                    }
                    tracker._on_completion(kw, _make_response(100), now, now)

            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                futs = [pool.submit(worker, t) for t in range(n_threads)]
                for fut in futs:
                    fut.result()

            stats = tracker.get_stats()

        expected_total = n_threads * calls_per_thread
        assert stats["total_calls"] == expected_total
        assert stats["total_tokens"] == expected_total * 100
        assert stats["total_cost"] == pytest.approx(expected_total * 0.00125)

        lines = [json.loads(line) for line in tracker.log_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == expected_total
        assert sorted(entry["call_number"] for entry in lines) == list(range(1, expected_total + 1))
        assert lines[-1]["cumulative_cost"] == pytest.approx(expected_total * 0.00125)

    def test_get_stats_does_not_block_on_completion_cost(self, tmp_path, monkeypatch):
        entered_cost = threading.Event()
        release_cost = threading.Event()

        def slow_cost(**kw):
            entered_cost.set()
            release_cost.wait(timeout=5.0)
            return 0.01

        monkeypatch.setattr(litellm, "completion_cost", slow_cost)

        with UnifiedCostTracker(log_dir=str(tmp_path)) as tracker:
            now = datetime.now()
            writer = threading.Thread(
                target=tracker._on_completion,
                args=({"model": "agent"}, _make_response(50), now, now),
            )
            writer.start()
            assert entered_cost.wait(timeout=2.0)

            t0 = time.perf_counter()
            stats = tracker.get_stats()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            release_cost.set()
            writer.join(timeout=2.0)

            assert dt_ms < 50.0
            assert stats["total_calls"] == 0

        assert tracker.get_stats()["total_calls"] == 1

    def test_reset_tracker_closes_previous_instance(self, tmp_path):
        t1 = reset_tracker(log_dir=str(tmp_path))
        t2 = reset_tracker(log_dir=str(tmp_path))
        try:
            assert t1 is not t2
            assert t1._closed is True
        finally:
            t2.close()
