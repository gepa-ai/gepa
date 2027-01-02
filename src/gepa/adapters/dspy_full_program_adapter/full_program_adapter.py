import logging
import random
import traceback
from typing import Any, Callable

import dspy
from dspy.adapters.types import History
from dspy.evaluate import Evaluate
from dspy.primitives import Example, Prediction
from dspy.teleprompt.bootstrap_trace import FailedPrediction, TraceData

from gepa import EvaluationBatch, GEPAAdapter
from gepa.proposer.reflective_mutation.base import LanguageModel
from gepa.strategies.instruction_proposal import run_proposal

logger = logging.getLogger(__name__)

# One DSPy trace entry: (predictor, inputs, outputs). outputs may be a FailedPrediction.
_TraceInstance = tuple[Any, dict[str, Any], Any]


def _format_failed_prediction(prediction: FailedPrediction) -> str:
    """Keep malformed completions visible as feedback instead of treating them as mappings."""
    return (
        "Couldn't parse the output as per the expected output format. The model's raw response was:\n"
        f"```\n{prediction.completion_text}\n```\n\n"
    )


def _trajectory_field_grew(key: str, prev: Any, curr: Any) -> bool:
    """True when ReAct's ``trajectory`` input grew as a strict prefix extension.

    Other string fields are not treated as cumulative. Independent calls that append a
    newline section to ``context`` or ``document`` must stay in the trace. History contents
    are not prefix-matched either: an empty or shared-prefix History is a valid independent
    input. History-based ReAct is handled by :func:`_history_records_previous_call`.
    """
    if key.lower() != "trajectory":
        return False
    if type(prev) is not str or type(curr) is not str:
        return False
    return prev != curr and curr.startswith(prev)


# Python may share instances of these between unrelated values, so identity says nothing about them.
_SHAREABLE_TYPES = (str, int, float, bool, type(None))


def _history_records_previous_call(prev: _TraceInstance, curr: _TraceInstance) -> bool:
    """True when both calls got the same History object and it holds an output object of ``prev``.

    History-based ReAct (``dspy.ReAct`` from DSPy 3.5, ``dspy.ReActV2`` before that) passes one
    History to every turn and appends each turn's outputs to it, so the trace holds the same
    object, already grown to the final conversation, on every call. Independent calls, even
    with empty or shared-prefix histories, get distinct History objects and are kept.
    """
    prev_outputs = prev[2]
    if not hasattr(prev_outputs, "values"):
        return False
    prev_inputs = prev[1]
    curr_inputs = curr[1]
    output_ids: set[int] | None = None
    for key, history in prev_inputs.items():
        if not isinstance(history, History) or curr_inputs.get(key) is not history:
            continue
        if output_ids is None:
            output_ids = {id(v) for v in prev_outputs.values() if type(v) not in _SHAREABLE_TYPES}
            if not output_ids:
                return False
        for message in history.messages:
            if isinstance(message, dict) and any(id(v) in output_ids for v in message.values()):
                return True
    return False


def _is_cumulative_repeat(prev: _TraceInstance, curr: _TraceInstance) -> bool:
    """True when curr is the same predictor continuing a ReAct run (a growing trajectory or a shared History)."""
    if prev[0] is not curr[0]:
        return False
    if isinstance(prev[2], FailedPrediction) or isinstance(curr[2], FailedPrediction):
        return False
    prev_inputs, curr_inputs = prev[1], curr[1]
    if not isinstance(prev_inputs, dict) or not isinstance(curr_inputs, dict):
        return False
    if "trajectory" in prev_inputs and "trajectory" in curr_inputs:
        prev_traj = prev_inputs["trajectory"]
        curr_traj = curr_inputs["trajectory"]
        if (
            type(prev_traj) is str
            and type(curr_traj) is str
            and prev_traj != curr_traj
            and curr_traj.startswith(prev_traj)
        ):
            return True
    else:
        for key, prev_val in prev_inputs.items():
            if isinstance(key, str) and not key.islower() and key.lower() == "trajectory":
                if key in curr_inputs and _trajectory_field_grew(key, prev_val, curr_inputs[key]):
                    return True
    return _history_records_previous_call(prev, curr)


def _select_trace_instances_for_reflection(trace_instances: list[_TraceInstance]) -> list[_TraceInstance]:
    """Choose which predictor calls to send to the reflection LM.

    Walk the trace in execution order. Consecutive calls to the same predictor are collapsed
    to the last call only when ReAct's ``trajectory`` string grew as a prefix, or when both
    calls share one History object that records the earlier call's outputs. Independent
    map calls, interleaved draft-critique-revise (A, B, A) calls, History inputs (including
    empty, shared-prefix, and growing conversations), and prefix-related ``context`` /
    ``document`` strings are kept.

    A FailedPrediction is never collapsed into a neighbor, so the raw completion stays in
    the trace together with the surrounding calls.
    """
    selected: list[_TraceInstance] = []
    for t in trace_instances:
        if selected and _is_cumulative_repeat(selected[-1], t):
            selected[-1] = t
        else:
            selected.append(t)
    return selected


class DspyAdapter(GEPAAdapter[Example, TraceData, Prediction]):
    def __init__(
        self,
        task_lm: dspy.LM,
        metric_fn: Callable,
        reflection_lm: LanguageModel,
        failure_score=0.0,
        num_threads: int | None = None,
        add_format_failure_as_feedback: bool = False,
        rng: random.Random | None = None,
    ):
        self.task_lm = task_lm
        self.metric_fn = metric_fn
        assert reflection_lm is not None, (
            "DspyAdapter for full-program evolution requires a reflection_lm to be provided"
        )
        self.reflection_lm = reflection_lm
        self.failure_score = failure_score
        self.num_threads = num_threads
        self.add_format_failure_as_feedback = add_format_failure_as_feedback
        self.rng = rng or random.Random(0)

    def build_program(self, candidate: dict[str, str]) -> tuple[dspy.Module, None] | tuple[None, str]:
        candidate_src = candidate["program"]
        context: dict[str, Any] = {}
        return self.load_dspy_program_from_code(candidate_src, context)

    def load_dspy_program_from_code(
        self,
        candidate_src: str,
        context: dict,
    ):
        try:
            compiled_code = compile(candidate_src, "<string>", "exec")
        except SyntaxError as e:
            tb = traceback.format_exc()
            return None, f"Syntax Error in code: {e}\n{tb}"

        try:
            exec(compiled_code, context)  # expose to current namespace
        except Exception as e:
            tb = traceback.format_exc()
            return None, f"Error in executing code: {e}\n{tb}"

        dspy_program = context.get("program")

        if dspy_program is None:
            return (
                None,
                "Your code did not define a `program` object. Please define a `program` object which is an instance of `dspy.Module`, either directly by dspy.Predict or dspy.ChainOfThought, or by instantiating a class that inherits from `dspy.Module`.",
            )
        if not isinstance(dspy_program, dspy.Module):
            return (
                None,
                f"Your code defined a `program` object, but it is an instance of {type(dspy_program)}, not `dspy.Module`. Please define a `program` object which is an instance of `dspy.Module`, either directly by dspy.Predict or dspy.ChainOfThought, or by instantiating a class that inherits from `dspy.Module`.",
            )

        dspy_program.set_lm(self.task_lm)

        return dspy_program, None

    def evaluate(self, batch, candidate, capture_traces=False):
        batch_len = len(batch)
        program, feedback = self.build_program(candidate)

        if program is None:
            return EvaluationBatch(
                outputs=[None] * batch_len, scores=[self.failure_score] * batch_len, trajectories=feedback
            )

        if capture_traces:
            # bootstrap_trace_data-like flow with trace capture
            from dspy.teleprompt.bootstrap_trace import bootstrap_trace_data

            trajs = bootstrap_trace_data(
                program=program,
                dataset=batch,
                metric=self.metric_fn,
                num_threads=self.num_threads,
                raise_on_error=False,
                capture_failed_parses=True,
                failure_score=self.failure_score,
                format_failure_score=self.failure_score,
            )
            # bootstrap_trace_data drops examples whose program raised, but GEPA indexes results by
            # batch position, so keep outputs, scores, and trajectories batch-sized. A dropped example
            # scores failure_score and gets an empty trace, which make_reflective_dataset skips.
            trajectories: list[dict[str, Any]] = [
                {"example": example, "prediction": Prediction(), "trace": [], "example_ind": i, "score": None}
                for i, example in enumerate(batch)
            ]
            outputs: list[Any] = [None] * batch_len
            scores: list[Any] = [self.failure_score] * batch_len
            for t in trajs:
                idx = t["example_ind"]
                trajectories[idx] = t
                outputs[idx] = t["prediction"]
                score = t.get("score")
                if score is not None:
                    scores[idx] = score["score"] if hasattr(score, "score") else score
            return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)
        else:
            evaluator = Evaluate(
                devset=batch,
                metric=self.metric_fn,
                num_threads=self.num_threads,
                return_all_scores=True,
                failure_score=self.failure_score,
                provide_traceback=True,
                max_errors=batch_len * 100 if batch else 100,
            )
            res = evaluator(program)
            outputs = [r[1] for r in res.results]
            scores = [r[2] for r in res.results]
            scores = [s["score"] if hasattr(s, "score") else s for s in scores]
            return EvaluationBatch(outputs=outputs, scores=scores, trajectories=None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        """Build reflection examples from captured DSPy traces.

        Each example includes program-level inputs and outputs plus a ``Program Trace``.
        Consecutive ReAct calls (a ``trajectory`` string that grew as a prefix, or one shared
        History that records each turn) are collapsed to the last call of that run.
        Independent repeats, History inputs, and interleaved calls are kept in execution order. A FailedPrediction stays in the trace and is
        not merged into a neighboring call. Failed program outputs also retain the raw
        completion as parse-error feedback.
        """
        assert set(components_to_update) == {"program"}, f"set(components_to_update) = {set(components_to_update)}"

        if isinstance(eval_batch.trajectories, str):
            return {"program": [{"Feedback": eval_batch.trajectories}]}

        proposed_program, _ = self.build_program(candidate)

        items: list[dict[str, Any]] = []
        named_predictors: list[tuple[str, Any]] | None = None
        sig_cache: dict[int, tuple[Any, str | None]] = {}
        failed_pred_type = FailedPrediction
        history_type = History

        for data in eval_batch.trajectories or []:
            trace = data["trace"]
            if not trace:
                continue

            trace_instances = _select_trace_instances_for_reflection(trace)

            trace_d: list[dict[str, Any]] = []
            for selected in trace_instances:
                predictor, inputs, outputs = selected

                sig = predictor.signature
                sig_id = id(sig)
                cached = sig_cache.get(sig_id)
                if cached is not None and cached[0] is sig:
                    pred_name = cached[1]
                else:
                    if named_predictors is None:
                        named_predictors = [
                            (name, pred.signature) for name, pred in proposed_program.named_predictors()
                        ]
                    pred_name = None
                    for name, pred_sig in named_predictors:
                        if pred_sig.equals(sig):
                            pred_name = name
                            break
                    sig_cache[sig_id] = (sig, pred_name)
                assert pred_name is not None, f"Could not find predictor for {sig}"

                new_inputs: dict[str, str] = {}
                history_val: History | None = None
                for input_key, input_val in inputs.items():
                    if isinstance(input_val, history_type):
                        assert history_val is None
                        history_val = input_val
                    else:
                        new_inputs[input_key] = input_val if type(input_val) is str else str(input_val)

                if history_val is not None:
                    lines = ["```json"]
                    lines.extend(f"  {i}: {message}" for i, message in enumerate(history_val.messages))
                    lines.append("```")
                    new_inputs["Context"] = "\n".join(lines)

                if isinstance(outputs, failed_pred_type):
                    new_outputs: Any = _format_failed_prediction(outputs)
                else:
                    new_outputs = {
                        output_key: (output_val if type(output_val) is str else str(output_val))
                        for output_key, output_val in outputs.items()
                    }

                trace_d.append({"Called Module": pred_name, "Inputs": new_inputs, "Generated Outputs": new_outputs})

            example = data["example"]
            prediction = data["prediction"]
            example_data: dict[str, Any] = {
                "Program Inputs": dict(example.inputs()),
                "Program Outputs": (
                    _format_failed_prediction(prediction)
                    if isinstance(prediction, failed_pred_type)
                    else dict(prediction)
                ),
                "Program Trace": trace_d,
            }

            module_score = data["score"]
            if hasattr(module_score, "feedback"):
                example_data["Feedback"] = module_score["feedback"]

            items.append(example_data)

        if len(items) == 0:
            raise Exception("No valid predictions found for program.")

        return {"program": items}

    def propose_new_texts(
        self,
        candidate: dict[str, str],
        reflective_dataset: dict[str, list[dict[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        from gepa.adapters.dspy_full_program_adapter.dspy_program_proposal_signature import DSPyProgramProposalSignature

        new_texts: dict[str, str] = {}
        for name in components_to_update:
            base_instruction = candidate[name]
            dataset_with_feedback = reflective_dataset[name]
            parsed, _prompt, _raw_output = run_proposal(
                DSPyProgramProposalSignature,
                lm=self.reflection_lm,
                input_dict={"curr_program": base_instruction, "dataset_with_feedback": dataset_with_feedback},
            )
            if parsed.text is None:
                logger.warning(
                    "Skipping malformed full-program reflection output for component %r: %s", name, parsed.error
                )
                continue
            new_texts[name] = parsed.text
        return new_texts
