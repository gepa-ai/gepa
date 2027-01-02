from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from gepa.core.adapter import EvaluationBatch, GEPAAdapter, ProposalFn

logger = logging.getLogger(__name__)

DataInst = Mapping[str, Any]
RolloutState = dict[str, Any]
RolloutFn = Callable[[dict[str, str], DataInst], RolloutState]
EvalFn = Callable[[DataInst, RolloutState], tuple[float, str]]
ReflectiveRecordFn = Callable[[DataInst, RolloutState, float, str], Mapping[str, Any]]
ReflectionLM = Callable[[str], str]


def _extract_content_text(content: Any) -> str:
    """Extract plain text from a message content payload (string or structured content blocks)."""
    if type(content) is str:
        return content
    if isinstance(content, list):
        parts: list[str] = []
        append = parts.append
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text is not None:
                    append(text if type(text) is str else str(text))
            elif part is not None:
                append(part if type(part) is str else str(part))
        return "".join(parts)
    return "" if content is None else str(content)


def make_reflection_lm(model: BaseChatModel | Mapping[str, Any] | str) -> ReflectionLM:
    """Wrap a LangChain chat model into the `(prompt: str) -> str` callable GEPA expects.

    `model` accepts either:
      - a `BaseChatModel` instance,
      - a `provider:model` string (passed to `init_chat_model`), or
      - a kwargs mapping (passed via `init_chat_model(**model)`).
    """
    if not isinstance(model, BaseChatModel):
        from langchain.chat_models import init_chat_model

        model = init_chat_model(model) if isinstance(model, str) else init_chat_model(**dict(model))

    def reflection_lm(prompt: str) -> str:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("reflection prompt (%d chars):\n%s", len(prompt), prompt)
        result = model.invoke([HumanMessage(content=prompt)])
        text = _extract_content_text(result.content)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("reflection response (%d chars):\n%s", len(text), text)
        return text

    return reflection_lm


def _extract_message_text(msg: Any) -> str:
    if type(msg) is str:
        return msg
    if isinstance(msg, dict) and "content" in msg:
        return _extract_content_text(msg["content"])
    return _extract_content_text(getattr(msg, "content", msg))


def last_message_text(state: RolloutState) -> str:
    """Return the text content of the last message in a rollout state.

    Works for both single-turn rollouts (`{"messages": [AIMessage(...)]}`) and
    agent rollouts that follow LangGraph's standard state shape.
    """
    messages = state.get("messages") if isinstance(state, dict) else None
    if not messages:
        return ""
    return _extract_message_text(messages[-1])


def _default_reflective_record(data: DataInst, state: RolloutState, score: float, feedback: str) -> Mapping[str, Any]:
    inputs = data.get("input", data)
    return {
        "Inputs": inputs,
        "Generated Outputs": last_message_text(state),
        "Feedback": feedback,
    }


def _truncate(text: str, limit: int = 800) -> str:
    text = text.replace("\n", " ⏎ ")
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [+{len(text) - limit} chars]"


class LangChainAdapter(GEPAAdapter):
    """GEPA adapter for arbitrary LangChain rollouts.

    Caller supplies:
      - `rollout_fn(candidate, example) -> state dict`: any LangChain pipeline —
        a single chat-model invocation, an agent built with `create_agent`, a
        custom LangGraph graph, RAG, etc. Must return a state dict; for single-turn
        cases return a dict with the messages key
        `{"messages": messages + [AIMessage("llm response")]}`.
        For agents, return the full agent state directly (e.g. `agent.invoke(...)`).
      - `eval_fn(example, state) -> (score, feedback)`: scores the rollout state.
        Use `last_message_text(state)` if you only need the final assistant text;
        agents can inspect tool calls in `state["messages"]` directly.
        Note: if `rollout_fn` raises, the adapter substitutes a stand-in state
        of the form `{"messages": [AIMessage("ERROR: <type>: <msg>")], "error": e}`
        and still calls `eval_fn` with it. Check `state.get("error")` to detect
        rollout failures and score them appropriately (e.g. return 0.0 with a
        feedback string explaining the failure to the reflection LM).
      - `reflective_record_fn(example, state, score, feedback) -> mapping`
        (optional): builds the per-example record passed to the reflection LM.
        Defaults to `{"Inputs", "Generated Outputs", "Feedback"}` derived from
        `example["input"]` and `last_message_text(state)`. Override to surface
        tool-call traces, intermediate steps, or domain-specific context.
      - `num_threads`: parallelism for `evaluate` (default 32).
      - `custom_proposer`: optional `ProposalFn` to override GEPA's default
        text-proposal behavior.
      - `show_progress`: whether to render a tqdm progress bar during
        `evaluate` (default True).

    The candidate is a `dict[str, str]` of named text components; `rollout_fn`
    decides how those components are wired into the call.
    """

    def __init__(
        self,
        rollout_fn: RolloutFn,
        eval_fn: EvalFn,
        num_threads: int = 32,
        custom_proposer: ProposalFn | None = None,
        reflective_record_fn: ReflectiveRecordFn = _default_reflective_record,
        show_progress: bool = True,
    ):
        if num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads}")
        self.rollout_fn = rollout_fn
        self.eval_fn = eval_fn
        self.num_threads = num_threads
        self.reflective_record_fn = reflective_record_fn
        self.propose_new_texts = custom_proposer
        self.show_progress = show_progress

    def evaluate(
        self,
        batch: list[DataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        batch_len = len(batch)
        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        warning_enabled = logger.isEnabledFor(logging.WARNING)

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "evaluate: batch=%d capture_traces=%s components=%s",
                batch_len,
                capture_traces,
                list(candidate.keys()),
            )
        if debug_enabled:
            for name, text in candidate.items():
                logger.debug("candidate[%s]: %s", name, _truncate(text, limit=400))

        if batch_len == 0:
            return EvaluationBatch(
                outputs=[],
                scores=[],
                trajectories=[] if capture_traces else None,
            )

        outputs: list[Any] = [None] * batch_len
        scores: list[float] = [0.0] * batch_len
        trajectories: list[Any] | None = [None] * batch_len if capture_traces else None

        rollout_fn = self.rollout_fn
        eval_fn = self.eval_fn
        perf_counter = time.perf_counter
        measure_time = debug_enabled or warning_enabled
        extract_text = _extract_content_text
        ai_message_cls = AIMessage

        def run_one(idx: int, example: DataInst) -> tuple[int, RolloutState, float, str]:
            t0 = perf_counter() if measure_time else 0.0
            error: Exception | None = None
            try:
                state: RolloutState = rollout_fn(candidate, example)
                if not isinstance(state, dict):
                    raise TypeError(
                        f"rollout_fn must return a dict, got {type(state).__name__}. "
                        f"For single-turn chat use {{'messages': [SystemMessage(...), HumanMessage(...), AIMessage(...)]}}; "
                        f"for LangGraph agents return the agent state dict directly."
                    )
            except Exception as e:
                state = {"messages": [ai_message_cls(content=f"ERROR: {type(e).__name__}: {e}")], "error": e}
                error = e
            score, feedback = eval_fn(example, state)
            if error is not None:
                if warning_enabled:
                    elapsed_ms = (perf_counter() - t0) * 1000
                    input_preview = _truncate(str(example.get("input", example)), limit=120)
                    logger.warning(
                        "example %d FAILED after %.0fms: %s: %s | input=%s",
                        idx,
                        elapsed_ms,
                        type(error).__name__,
                        error,
                        input_preview,
                        exc_info=debug_enabled,
                    )
            elif debug_enabled:
                elapsed_ms = (perf_counter() - t0) * 1000
                logger.debug("example %d ok in %.0fms (score=%.2f)", idx, elapsed_ms, score)
            return idx, state, score, feedback

        running_correct = 0
        failure_counts: dict[str, int] = {}

        start = perf_counter()
        if self.num_threads == 1 or batch_len == 1:
            items_iter: Any = enumerate(batch)
            progress_bar: Any = None
            if self.show_progress:
                try:
                    from tqdm.auto import tqdm

                    progress_bar = tqdm(items_iter, total=batch_len, desc="evaluate", leave=False)
                    items_iter = progress_bar
                except ImportError:
                    pass

            for idx, ex in items_iter:
                _, state, score, feedback = run_one(idx, ex)
                running_correct = self._record_eval_result(
                    idx,
                    batch[idx],
                    state,
                    score,
                    feedback,
                    outputs,
                    scores,
                    trajectories,
                    running_correct,
                    failure_counts,
                    extract_text,
                )
                if progress_bar is not None:
                    progress_bar.set_postfix(correct=running_correct, refresh=False)
                if debug_enabled:
                    logger.debug(
                        "  example %d: score=%.3f feedback=%s",
                        idx,
                        score,
                        _truncate(feedback, limit=200),
                    )
        else:
            max_workers = self.num_threads if self.num_threads < batch_len else batch_len
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(run_one, i, ex) for i, ex in enumerate(batch)]
                if self.show_progress:
                    iterator: Any = as_completed(futures)
                    progress_bar = None
                    try:
                        from tqdm.auto import tqdm

                        progress_bar = tqdm(iterator, total=batch_len, desc="evaluate", leave=False)
                        iterator = progress_bar
                    except ImportError:
                        pass

                    for f in iterator:
                        idx, state, score, feedback = f.result()
                        running_correct = self._record_eval_result(
                            idx,
                            batch[idx],
                            state,
                            score,
                            feedback,
                            outputs,
                            scores,
                            trajectories,
                            running_correct,
                            failure_counts,
                            extract_text,
                        )
                        if progress_bar is not None:
                            progress_bar.set_postfix(correct=running_correct, refresh=False)
                        if debug_enabled:
                            logger.debug(
                                "  example %d: score=%.3f feedback=%s",
                                idx,
                                score,
                                _truncate(feedback, limit=200),
                            )
                else:
                    for f in futures:
                        idx, state, score, feedback = f.result()
                        running_correct = self._record_eval_result(
                            idx,
                            batch[idx],
                            state,
                            score,
                            feedback,
                            outputs,
                            scores,
                            trajectories,
                            running_correct,
                            failure_counts,
                            extract_text,
                        )
                        if debug_enabled:
                            logger.debug(
                                "  example %d: score=%.3f feedback=%s",
                                idx,
                                score,
                                _truncate(feedback, limit=200),
                            )

        elapsed = perf_counter() - start
        if logger.isEnabledFor(logging.INFO):
            total = sum(scores)
            mean = total / batch_len
            if failure_counts and warning_enabled:
                logger.warning(
                    "evaluate failures: %d/%d (by type: %s)",
                    sum(failure_counts.values()),
                    batch_len,
                    failure_counts,
                )
            logger.info(
                "evaluate done: mean=%.3f sum=%.3f n=%d in %.2fs",
                mean,
                total,
                batch_len,
                elapsed,
            )
        elif failure_counts and warning_enabled:
            logger.warning(
                "evaluate failures: %d/%d (by type: %s)",
                sum(failure_counts.values()),
                batch_len,
                failure_counts,
            )
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    @staticmethod
    def _record_eval_result(
        idx: int,
        example: DataInst,
        state: RolloutState,
        score: float,
        feedback: str,
        outputs: list[Any],
        scores: list[float],
        trajectories: list[Any] | None,
        running_correct: int,
        failure_counts: dict[str, int],
        extract_text: Callable[[Any], str],
    ) -> int:
        messages = state.get("messages")
        if messages:
            last_msg = messages[-1]
            if type(last_msg) is str:
                response_text = last_msg
            elif isinstance(last_msg, dict) and "content" in last_msg:
                response_text = extract_text(last_msg["content"])
            else:
                response_text = extract_text(getattr(last_msg, "content", last_msg))
        else:
            response_text = ""
        outputs[idx] = {"state": state, "response": response_text}
        scores[idx] = score
        if trajectories is not None:
            trajectories[idx] = {
                "data": example,
                "state": state,
                "score": score,
                "feedback": feedback,
            }
        if score == 1.0:
            running_correct += 1
        err = state.get("error")
        if err is not None:
            err_type = type(err).__name__
            failure_counts[err_type] = failure_counts.get(err_type, 0) + 1
        return running_correct

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        trajectories = eval_batch.trajectories
        if not trajectories:
            raise RuntimeError("No trajectories captured; cannot build reflective dataset.")
        record_fn = self.reflective_record_fn
        records = [
            dict(record_fn(traj["data"], traj["state"], traj["score"], traj["feedback"])) for traj in trajectories
        ]
        logger.info(
            "reflective dataset: %d records for components=%s",
            len(records),
            components_to_update,
        )
        if len(components_to_update) == 1:
            return {components_to_update[0]: records}
        return {comp: [dict(r) for r in records] for comp in components_to_update}
