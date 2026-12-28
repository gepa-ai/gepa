import pytest

import gepa

dspy = pytest.importorskip("dspy")

from gepa.adapters.dspy_adapter.dspy_adapter import DspyAdapter  # noqa: E402


class ScoringProgram(dspy.Module):
    def forward(self, value):
        if value is None:
            raise ValueError("example could not be processed")
        return dspy.Prediction(answer=value)


@pytest.mark.parametrize("write_agent_state", [False, True])
@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.25, None, 0.75], {0: 0.25, 1: -0.5, 2: 0.75}),
        ([None, None, None], {0: -0.5, 1: -0.5, 2: -0.5}),
        ([0.25, 0.5, 0.75], {0: 0.25, 1: 0.5, 2: 0.75}),
    ],
)
def test_dspy_validation_scores_stay_aligned(values, expected, write_agent_state, tmp_path):
    examples = [dspy.Example(value=value).with_inputs("value") for value in values]
    adapter = DspyAdapter(
        student_module=ScoringProgram(),
        metric_fn=lambda _example, prediction, _trace=None: prediction.answer,
        feedback_map={},
        failure_score=-0.5,
        num_threads=1,
    )

    result = gepa.optimize(
        seed_candidate={"unused": "score the input"},
        trainset=[dspy.Example(value=1.0).with_inputs("value")],
        valset=examples,
        adapter=adapter,
        max_metric_calls=1,
        write_agent_state=write_agent_state,
        run_dir=str(tmp_path),
    )

    assert result.val_subscores == [expected]
    assert result.best_score == pytest.approx(sum(expected.values()) / len(values))
