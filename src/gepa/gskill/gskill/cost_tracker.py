"""
Unified cost tracker for GEPA optimization.
Uses LiteLLM's built-in cost tracking for accuracy.
Thread-safe for parallel execution.
"""

from __future__ import annotations

import json
import threading
import weakref
from datetime import datetime
from pathlib import Path
from typing import Any

import litellm


def _extract_total_tokens(completion_response: Any) -> int:
    """Extract total token count from an object or dict response safely."""
    if isinstance(completion_response, dict):
        usage = completion_response.get("usage")
        if isinstance(usage, dict):
            tokens = usage.get("total_tokens", 0)
        elif usage is not None:
            tokens = getattr(usage, "total_tokens", 0)
        else:
            tokens = 0
    else:
        usage = getattr(completion_response, "usage", None)
        if usage is None:
            tokens = 0
        elif isinstance(usage, dict):
            tokens = usage.get("total_tokens", 0)
        else:
            tokens = getattr(usage, "total_tokens", 0)
    return int(tokens) if tokens is not None else 0


def _make_weak_callback(tracker: UnifiedCostTracker):
    """Create a LiteLLM callback bound via weakref so the tracker is not leaked."""
    tracker_ref = weakref.ref(tracker)

    def _callback(kwargs: Any, completion_response: Any, start_time: Any, end_time: Any) -> None:
        obj = tracker_ref()
        if obj is not None:
            obj._on_completion(kwargs, completion_response, start_time, end_time)

    _callback._gepa_cost_tracker_ref = tracker_ref  # type: ignore[attr-defined]
    return _callback


class UnifiedCostTracker:
    """
    Thread-safe cost tracker that uses LiteLLM's built-in cost calculation.
    Tracks agent and reflection costs separately.
    """

    def __init__(self, log_dir: str = "gepa_results/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.session_start = datetime.now()
        # Counter lock protects only in-memory counters (nanosecond hold time).
        self._lock = threading.Lock()
        # Separate I/O lock serializes file appends without blocking stats/counter updates.
        self._io_lock = threading.Lock()
        self._log_fh: Any = None
        self._closed = False

        # Counters
        self.total_cost = 0.0
        self.agent_cost = 0.0
        self.reflection_cost = 0.0
        self.call_count = 0
        self.agent_calls = 0
        self.reflection_calls = 0
        self.total_tokens = 0

        # Log files
        timestamp = self.session_start.strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"cost_log_{timestamp}.jsonl"
        self.summary_file = self.log_dir / "cost_summary.txt"

        # Register LiteLLM callback without clobbering existing callbacks or leaking self
        self._callback = _make_weak_callback(self)
        self._register_callback()

    def _register_callback(self) -> None:
        """Register ourselves as a LiteLLM success callback, preserving other callbacks."""
        existing = litellm.success_callback
        if not isinstance(existing, list):
            litellm.success_callback = [self._callback]
            return
        # Remove stale callbacks belonging to this tracker or GC'd trackers,
        # while keeping any unrelated user callbacks intact.
        cleaned = []
        for cb in existing:
            ref = getattr(cb, "_gepa_cost_tracker_ref", None)
            if ref is not None:
                if ref() is None or ref() is self:
                    continue
            cleaned.append(cb)
        cleaned.append(self._callback)
        litellm.success_callback = cleaned

    def _write_log_line(self, line: str) -> None:
        """Append a serialized JSONL line using a persistent flushed handle."""
        with self._io_lock:
            if self._closed:
                return
            try:
                fh = self._log_fh
                if fh is None or fh.closed:
                    fh = open(self.log_file, "a", encoding="utf-8")
                    self._log_fh = fh
                fh.write(line)
                fh.flush()
            except Exception:
                pass

    def close(self) -> None:
        """Unregister callback and close the underlying JSONL log handle."""
        with self._io_lock:
            self._closed = True
            fh = self._log_fh
            self._log_fh = None
            if fh is not None and not fh.closed:
                try:
                    fh.flush()
                except Exception:
                    pass
                try:
                    fh.close()
                except Exception:
                    pass
        if isinstance(litellm.success_callback, list):
            litellm.success_callback = [cb for cb in litellm.success_callback if cb is not self._callback]

    def __enter__(self) -> UnifiedCostTracker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _on_completion(self, kwargs, completion_response, start_time, end_time):
        """Called by LiteLLM after each successful completion."""
        # Perform all expensive pricing, parsing, timestamp, and JSON work
        # OUTSIDE the counter lock so parallel worker threads scale cleanly.
        raw_model = kwargs.get("model") if isinstance(kwargs, dict) else None
        model = str(raw_model) if raw_model is not None else "unknown"

        try:
            cost = float(litellm.completion_cost(completion_response=completion_response))
        except Exception:
            cost = 0.0

        tokens = _extract_total_tokens(completion_response)

        metadata = kwargs.get("metadata") if isinstance(kwargs, dict) else None
        call_category = metadata.get("type", "") if isinstance(metadata, dict) else ""
        is_reflection = "pro" in model.lower() or "reflection" in str(call_category).lower()
        call_type = "REFLECTION" if is_reflection else "AGENT"
        timestamp = datetime.now().isoformat()

        # Critical section: in-memory counter update + snapshot only.
        with self._lock:
            self.call_count += 1
            call_num = self.call_count
            self.total_tokens += tokens
            if is_reflection:
                self.reflection_cost += cost
                self.reflection_calls += 1
            else:
                self.agent_cost += cost
                self.agent_calls += 1
            self.total_cost += cost

            cumulative_cost = self.total_cost
            agent_cost = self.agent_cost
            reflection_cost = self.reflection_cost

        # Serialize and append outside the counter lock.
        line = (
            json.dumps(
                {
                    "timestamp": timestamp,
                    "call_number": call_num,
                    "type": call_type,
                    "model": model,
                    "tokens": tokens,
                    "cost": cost,
                    "cumulative_cost": cumulative_cost,
                    "agent_cost": agent_cost,
                    "reflection_cost": reflection_cost,
                }
            )
            + "\n"
        )
        self._write_log_line(line)

    def write_summary(self) -> str:
        """Write human-readable summary to file and return it."""
        with self._lock:
            elapsed = (datetime.now() - self.session_start).total_seconds()
            elapsed_min = elapsed / 60
            session_start_str = self.session_start.strftime("%Y-%m-%d %H:%M:%S")
            agent_calls = self.agent_calls
            agent_cost = self.agent_cost
            reflection_calls = self.reflection_calls
            reflection_cost = self.reflection_cost
            call_count = self.call_count
            total_cost = self.total_cost
            total_tokens = self.total_tokens

        cost_rate = total_cost / elapsed_min if elapsed_min > 0 else 0.0
        call_rate = call_count / elapsed_min if elapsed_min > 0 else 0.0

        summary = f"""
================================================================================
GEPA COST TRACKER - Experiment Summary
================================================================================

Session Start: {session_start_str}
Elapsed Time:  {elapsed_min:.1f} minutes

COST BREAKDOWN
--------------
Agent Calls:      {agent_calls:,} calls  |  ${agent_cost:.4f}
Reflection Calls: {reflection_calls:,} calls  |  ${reflection_cost:.4f}
Total Calls:      {call_count:,} calls  |  ${total_cost:.4f}

Total Tokens: {total_tokens:,}

RATES
-----
Cost Rate:  ${cost_rate:.4f}/min
Call Rate:  {call_rate:.1f} calls/min

PER-UNIT ESTIMATES
------------------
Per Agent Call:     ${agent_cost / max(agent_calls, 1):.4f}
Per Reflection Call: ${reflection_cost / max(reflection_calls, 1):.4f}

Log file: {self.log_file}
================================================================================
"""
        with self._io_lock:
            with open(self.summary_file, "w", encoding="utf-8") as f:
                f.write(summary)

        return summary

    def get_stats(self) -> dict:
        """Get current stats as a dictionary."""
        with self._lock:
            elapsed = (datetime.now() - self.session_start).total_seconds()
            total_cost = self.total_cost
            agent_cost = self.agent_cost
            reflection_cost = self.reflection_cost
            call_count = self.call_count
            agent_calls = self.agent_calls
            reflection_calls = self.reflection_calls
            total_tokens = self.total_tokens
        return {
            "total_cost": total_cost,
            "agent_cost": agent_cost,
            "reflection_cost": reflection_cost,
            "total_calls": call_count,
            "agent_calls": agent_calls,
            "reflection_calls": reflection_calls,
            "total_tokens": total_tokens,
            "elapsed_seconds": elapsed,
            "cost_per_minute": total_cost / (elapsed / 60) if elapsed > 0 else 0.0,
        }

    def print_summary(self):
        """Print and save final summary."""
        summary = self.write_summary()
        print(summary)


# Global tracker instance
_tracker: UnifiedCostTracker | None = None
_tracker_lock = threading.Lock()


def get_tracker(log_dir: str = "gepa_results/logs") -> UnifiedCostTracker:
    """Get or create global tracker instance."""
    global _tracker
    with _tracker_lock:
        if _tracker is None:
            _tracker = UnifiedCostTracker(log_dir=log_dir)
        return _tracker


def reset_tracker(log_dir: str = "gepa_results/logs") -> UnifiedCostTracker:
    """Reset and create a new tracker instance."""
    global _tracker
    with _tracker_lock:
        if _tracker is not None:
            _tracker.close()
        _tracker = UnifiedCostTracker(log_dir=log_dir)
        return _tracker


# For backwards compatibility
def log_call(model_name, input_tokens, output_tokens, operation="unknown"):
    """Legacy function - now a no-op since LiteLLM callbacks handle tracking."""
    pass  # Tracking is now automatic via LiteLLM callbacks
