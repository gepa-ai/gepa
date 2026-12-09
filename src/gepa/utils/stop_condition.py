"""
Utility functions for graceful stopping of GEPA runs.
"""

import os
import signal
import time
from typing import Literal, Protocol, runtime_checkable

from gepa.core.state import GEPAState


@runtime_checkable
class StopperProtocol(Protocol):
    """
    Protocol for stop condition objects.

    A stopper is a callable object that returns True when the optimization should stop.
    """

    def __call__(self, gepa_state: GEPAState) -> bool:
        """
        Check if the optimization should stop.

        Args:
            gepa_state: The current GEPA state containing optimization information

        Returns:
            True if the optimization should stop, False otherwise.
        """
        ...


class TimeoutStopCondition(StopperProtocol):
    """Stop callback that stops after a specified timeout."""

    def __init__(self, timeout_seconds: float):
        self.timeout_seconds = timeout_seconds
        self.start_time = time.monotonic()

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if timeout has been reached
        return time.monotonic() - self.start_time > self.timeout_seconds


class FileStopper(StopperProtocol):
    """
    Stop callback that stops when a specific file exists.
    """

    def __init__(self, stop_file_path: str):
        self.stop_file_path = stop_file_path

    def __call__(self, gepa_state: GEPAState) -> bool:
        # returns true if stop file exists
        return os.path.exists(self.stop_file_path)

    def remove_stop_file(self):
        # remove the stop file
        if os.path.exists(self.stop_file_path):
            os.remove(self.stop_file_path)


class ScoreThresholdStopper(StopperProtocol):
    """
    Stop callback that stops when a score threshold is reached.
    """

    def __init__(self, threshold: float):
        self.threshold = threshold

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if score threshold is reached
        try:
            current_best_score = (
                max(gepa_state.program_full_scores_val_set) if gepa_state.program_full_scores_val_set else 0.0
            )
            return current_best_score >= self.threshold
        except Exception:
            return False


class NoImprovementStopper(StopperProtocol):
    """
    Stop callback that stops after a specified number of iterations without improvement.
    """

    def __init__(self, max_iterations_without_improvement: int):
        self.max_iterations_without_improvement = max_iterations_without_improvement
        self.best_score = float("-inf")
        self.iterations_without_improvement = 0

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if max iterations without improvement reached
        try:
            current_score = (
                max(gepa_state.program_full_scores_val_set) if gepa_state.program_full_scores_val_set else 0.0
            )
            if current_score > self.best_score:
                self.best_score = current_score
                self.iterations_without_improvement = 0
            else:
                self.iterations_without_improvement += 1

            return self.iterations_without_improvement >= self.max_iterations_without_improvement
        except Exception:
            return False

    def reset(self):
        """Reset the counter (useful when manually improving the score)."""
        self.iterations_without_improvement = 0


class SignalStopper(StopperProtocol):
    """Stop callback that stops when a signal is received."""

    def __init__(self, signals=None):
        self.signals = signals or [signal.SIGINT, signal.SIGTERM]
        self._stop_requested = False
        self._original_handlers = {}
        self._setup_signal_handlers()

    def _setup_signal_handlers(self):
        """Set up signal handlers for graceful shutdown."""

        def signal_handler(signum, frame):
            self._stop_requested = True

        # Store original handlers and set new ones
        for sig in self.signals:
            try:
                self._original_handlers[sig] = signal.signal(sig, signal_handler)
            except (OSError, ValueError):
                # Signal not available on this platform
                pass

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if a signal was received
        return self._stop_requested

    def cleanup(self):
        """Restore original signal handlers."""
        for sig, handler in self._original_handlers.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass


class MaxTrackedCandidatesStopper(StopperProtocol):
    """
    Stop callback that stops after a maximum number of tracked candidates.
    """

    def __init__(self, max_tracked_candidates: int):
        self.max_tracked_candidates = max_tracked_candidates

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if max tracked candidates reached
        return len(gepa_state.program_candidates) >= self.max_tracked_candidates


class MaxMetricCallsStopper(StopperProtocol):
    """
    Stop callback that stops after a maximum number of metric calls.
    """

    def __init__(self, max_metric_calls: int):
        self.max_metric_calls = max_metric_calls

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if max metric calls reached
        return gepa_state.total_num_evals >= self.max_metric_calls


class MaxReflectionCostStopper(StopperProtocol):
    """Stop once the reflection LM's cumulative cost (USD) reaches a budget.

    Reads ``lm.total_cost`` from the :class:`~gepa.lm.LM` instance passed
    at construction time.  Custom callables wrapped in ``TrackingLM``
    always report ``0.0`` cost and never trip this stopper.
    """

    def __init__(self, max_reflection_cost_usd: float, reflection_lm: object | None = None):
        self.max_reflection_cost_usd = max_reflection_cost_usd
        self._reflection_lm = reflection_lm

    def __call__(self, gepa_state: GEPAState) -> bool:
        cost = getattr(self._reflection_lm, "total_cost", 0.0)
        return cost >= self.max_reflection_cost_usd


class MaxReflectionTokensStopper(StopperProtocol):
    """Stop once the reflection LM's cumulative token usage reaches a budget.

    Counts ``lm.total_tokens_in + lm.total_tokens_out`` from the
    :class:`~gepa.lm.LM` instance passed at construction time.  Unlike
    :class:`MaxReflectionCostStopper`, this also works for custom callables
    wrapped in ``TrackingLM``, whose token counts are estimated from string
    lengths (~4 characters per token).
    """

    def __init__(self, max_reflection_tokens: int, reflection_lm: object | None = None):
        self.max_reflection_tokens = max_reflection_tokens
        self._reflection_lm = reflection_lm

    def __call__(self, gepa_state: GEPAState) -> bool:
        tokens_in = getattr(self._reflection_lm, "total_tokens_in", 0) or 0
        tokens_out = getattr(self._reflection_lm, "total_tokens_out", 0) or 0
        return tokens_in + tokens_out >= self.max_reflection_tokens


class MaxCandidateProposalsStopper(StopperProtocol):
    """
    Stop callback that stops after a maximum number of candidate proposals.

    Note: state.i starts at -1, and is incremented at the START of each loop iteration.
    The stopper is checked BEFORE the increment, so when state.i = N-1, we're about to
    run proposal N. To allow exactly max_proposals proposals, we stop when
    state.i >= max_proposals - 1 (i.e., we've completed max_proposals proposals).
    """

    def __init__(self, max_proposals: int):
        self.max_proposals = max_proposals

    def __call__(self, gepa_state: GEPAState) -> bool:
        return gepa_state.i >= self.max_proposals - 1


class CompositeStopper(StopperProtocol):
    """
    Stop callback that combines multiple stopping conditions.

    Allows combining several stoppers and stopping when any or all of them are triggered.
    """

    def __init__(self, *stoppers: StopperProtocol, mode: Literal["any", "all"] = "any"):
        # initialize composite stopper

        self.stoppers = stoppers
        self.mode = mode

    def __call__(self, gepa_state: GEPAState) -> bool:
        # return true if stopping condition is met
        if self.mode == "any":
            return any(stopper(gepa_state) for stopper in self.stoppers)
        elif self.mode == "all":
            return all(stopper(gepa_state) for stopper in self.stoppers)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
