import math
from unittest.mock import MagicMock

import pytest

from gepa.core.state import GEPAState, ValsetEvaluation
from gepa.logging.experiment_tracker import ExperimentTracker
from gepa.logging.utils import log_detailed_metrics_after_discovering_new_program
from gepa.strategies.eval_policy import FullEvaluationPolicy


class _RecordingLogger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def log(self, message: str) -> None:
        self.messages.append(message)


class _SpyTracker(ExperimentTracker):
    """Tracks calls to log_metrics and log_table while keeping configurable use_wandb/use_mlflow flags."""

    def __init__(self, *, use_wandb: bool = False, use_mlflow: bool = False) -> None:
        super().__init__(use_wandb=use_wandb, use_mlflow=use_mlflow)
        self.metrics_calls: list[tuple[int | None, dict]] = []
        self.table_calls: list[tuple[str, list[str], list[list]]] = []

    def log_metrics(self, metrics, step=None):
        self.metrics_calls.append((step, dict(metrics)))

    def log_table(self, table_name, columns, data):
        if self.use_wandb or self.use_mlflow:
            self.table_calls.append((table_name, columns, data))


class _DuckTypedTracker:
    """Duck-typed tracker without use_wandb / use_mlflow flags."""

    def __init__(self) -> None:
        self.metrics_calls: list[tuple[int | None, dict]] = []
        self.table_calls: list[tuple[str, list[str], list[list]]] = []

    def log_metrics(self, metrics, step=None):
        self.metrics_calls.append((step, dict(metrics)))

    def log_table(self, table_name, columns, data):
        self.table_calls.append((table_name, columns, data))


class _CustomEvalPolicy(FullEvaluationPolicy):
    def get_best_program(self, state):
        return 0

    def get_valset_score(self, program_idx, state):
        return state.get_program_average_val_subset(program_idx)[0] + 1.0


def _make_state() -> tuple[GEPAState, ValsetEvaluation]:
    base = ValsetEvaluation(
        outputs_by_val_id={0: "o0", 1: "o1"},
        scores_by_val_id={0: 0.4, 1: 0.6},
        objective_scores_by_val_id={0: {"acc": 0.4, "cost": 0.2}, 1: {"acc": 0.6, "cost": 0.3}},
    )
    state = GEPAState({"p": "0"}, base, frontier_type="hybrid")
    state.total_num_evals = 2
    state.full_program_trace.append({"i": 0, "iteration_id": "1"})
    ev = ValsetEvaluation(
        outputs_by_val_id={0: "o0", 1: "o1"},
        scores_by_val_id={0: 0.8, 1: 0.9},
        objective_scores_by_val_id={0: {"acc": 0.8, "cost": 0.1}, 1: {"acc": 0.9, "cost": 0.1}},
    )
    state.total_num_evals += 2
    state.update_state_with_new_program([0], {"p": "1"}, ev, None, 2, "1")
    return state, ev


def test_full_eval_policy_reuses_best_score_and_calls_get_valset_score_once():
    state, ev = _make_state()
    policy = MagicMock(wraps=FullEvaluationPolicy())
    logger = _RecordingLogger()
    tracker = _SpyTracker(use_wandb=False, use_mlflow=False)

    log_detailed_metrics_after_discovering_new_program(
        logger=logger,
        gepa_state=state,
        new_program_idx=1,
        valset_evaluation=ev,
        objective_scores={"acc": 0.85, "cost": 0.1, "note": "text"},
        experiment_tracker=tracker,
        linear_pareto_front_program_idx=1,
        valset_size=2,
        val_evaluation_policy=policy,
    )

    # get_valset_score called once for best_prog (1) and once for new_program (1) — NOT 3 times.
    assert policy.get_valset_score.call_count == 2
    assert len(tracker.metrics_calls) == 1
    step, metrics = tracker.metrics_calls[0]
    assert step == state.i + 1
    assert math.isclose(metrics["best_score_on_valset"], 0.85)
    assert math.isclose(metrics["val_program_average"], 0.85)
    assert metrics["objective/acc"] == 0.85
    assert "objective/note" not in metrics
    assert any(f"Iteration {state.i + 1}: Best valset aggregate score so far: 0.85" in m for m in logger.messages)


def test_skips_table_assembly_when_no_tracker_backend_enabled_but_keeps_duck_typed_trackers():
    state, ev = _make_state()
    policy = FullEvaluationPolicy()
    logger = _RecordingLogger()

    inactive_tracker = _SpyTracker(use_wandb=False, use_mlflow=False)
    log_detailed_metrics_after_discovering_new_program(
        logger=logger,
        gepa_state=state,
        new_program_idx=1,
        valset_evaluation=ev,
        objective_scores=None,
        experiment_tracker=inactive_tracker,
        linear_pareto_front_program_idx=1,
        valset_size=2,
        val_evaluation_policy=policy,
    )
    assert len(inactive_tracker.metrics_calls) == 1
    assert inactive_tracker.table_calls == []

    # Active tracker receives all 4 tables (valset_scores, valset_pareto_front, objective_scores, objective_pareto_front)
    active_tracker = _SpyTracker(use_wandb=False, use_mlflow=True)
    log_detailed_metrics_after_discovering_new_program(
        logger=logger,
        gepa_state=state,
        new_program_idx=1,
        valset_evaluation=ev,
        objective_scores=None,
        experiment_tracker=active_tracker,
        linear_pareto_front_program_idx=1,
        valset_size=2,
        val_evaluation_policy=policy,
    )
    table_names = [name for name, _, _ in active_tracker.table_calls]
    assert table_names == ["valset_scores", "valset_pareto_front", "objective_scores", "objective_pareto_front"]
    val_scores_table = active_tracker.table_calls[0]
    assert val_scores_table[1] == ["candidate_idx", "parent_ids", "0", "1"]
    assert val_scores_table[2] == [[1, "[0]", 0.8, 0.9]]

    # Duck-typed tracker without use_wandb/use_mlflow attributes still receives tables
    duck_tracker = _DuckTypedTracker()
    log_detailed_metrics_after_discovering_new_program(
        logger=logger,
        gepa_state=state,
        new_program_idx=1,
        valset_evaluation=ev,
        objective_scores=None,
        experiment_tracker=duck_tracker,
        linear_pareto_front_program_idx=1,
        valset_size=2,
        val_evaluation_policy=policy,
    )
    assert [name for name, _, _ in duck_tracker.table_calls] == [
        "valset_scores",
        "valset_pareto_front",
        "objective_scores",
        "objective_pareto_front",
    ]


def test_custom_eval_policy_subclass_preserves_max_program_full_scores_log():
    state, ev = _make_state()
    logger = _RecordingLogger()
    tracker = _SpyTracker(use_wandb=False, use_mlflow=False)

    log_detailed_metrics_after_discovering_new_program(
        logger=logger,
        gepa_state=state,
        new_program_idx=1,
        valset_evaluation=ev,
        objective_scores=None,
        experiment_tracker=tracker,
        linear_pareto_front_program_idx=1,
        valset_size=2,
        val_evaluation_policy=_CustomEvalPolicy(),
    )

    assert any("Best valset aggregate score so far: 0.85" in m for m in logger.messages)
    assert any("Best score on valset: 1.5" in m for m in logger.messages)


@pytest.mark.parametrize("bad_score", [float("nan"), float("-inf")])
def test_pareto_front_validation_rejects_nan_and_neg_inf(bad_score):
    ev_bad = ValsetEvaluation({0: None, 1: None}, {0: 0.9, 1: bad_score})
    state = GEPAState({"p": "0"}, ev_bad)
    state.total_num_evals = 2

    with pytest.raises(AssertionError, match="Should have at least one valid score per validation example"):
        log_detailed_metrics_after_discovering_new_program(
            logger=_RecordingLogger(),
            gepa_state=state,
            new_program_idx=0,
            valset_evaluation=ev_bad,
            objective_scores=None,
            experiment_tracker=ExperimentTracker(use_wandb=False, use_mlflow=False),
            linear_pareto_front_program_idx=0,
            valset_size=2,
            val_evaluation_policy=FullEvaluationPolicy(),
        )
