# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import sys
from unittest.mock import Mock, patch

import pytest

from gepa.examples.rag_adapter import rag_optimization
from gepa.examples.rag_adapter.rag_optimization import RAGReflectionLM, create_llm_client
from gepa.lm import LMOutput


def test_qwen_reflection_has_a_separate_budget():
    model = "ollama/qwen3.5:9b"
    task = create_llm_client(model)
    with patch("gepa.lm.LM.__call__", autospec=True, return_value="new instructions") as call:
        assert RAGReflectionLM(model, 1600)("prompt") == "new instructions"
    reflection = call.call_args.args[0]
    assert task.completion_kwargs["max_tokens"] == 400
    assert reflection.completion_kwargs["max_tokens"] == 1600
    for lm in (task, reflection):
        assert lm.completion_kwargs["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "response", [LMOutput("  ", finish_reason="stop"), LMOutput("partial", finish_reason="length")]
)
def test_reflection_rejects_empty_or_truncated_output(response):
    with patch("gepa.lm.LM.__call__", return_value=response), pytest.raises(ValueError, match="reflection-max-tokens"):
        RAGReflectionLM("ollama/qwen3.5:9b", 1600)("prompt")


def test_rag_cloud_client_omits_sampling_parameters_and_propagates_failures():
    lm = create_llm_client("anthropic/claude-haiku-5-5")
    with patch("litellm.completion", side_effect=RuntimeError("provider error")) as call:
        with pytest.raises(RuntimeError, match="provider error"):
            lm("question")
    assert "temperature" not in call.call_args.kwargs
    assert "reasoning_effort" not in call.call_args.kwargs


@pytest.fixture
def run_cli(monkeypatch, capsys):
    store = Mock()
    store.similarity_search.return_value = [{"content": "Context.", "metadata": {"doc_id": "unrelated"}}]
    store.get_collection_info.return_value = {}
    monkeypatch.setattr(rag_optimization, "setup_vector_store", lambda _: store)

    def run(*, budget=5, answer=lambda messages: "unrelated", reflection=lambda prompt: "new instruction"):
        def complete(lm, messages):
            if lm.completion_kwargs["max_tokens"] == 1600:
                return reflection(messages)
            if messages[0]["content"] == "Say 'OK' only.":
                return "OK"
            return answer(messages)

        monkeypatch.setattr(rag_optimization.LM, "__call__", complete)
        monkeypatch.setattr(sys, "argv", ["rag_optimization.py", "--max-iterations", str(budget)])
        status = rag_optimization.main()
        store.client.close.assert_called_once()
        return status, capsys.readouterr().out

    return run


def test_cli_compares_same_validation_set_when_no_candidate_improves(run_cli):
    _, validation = rag_optimization.create_training_data()

    def answer(messages):
        if validation[1]["query"] in messages[-1]["content"]:
            return validation[1]["ground_truth_answer"]
        return "unrelated"

    status, output = run_cli(answer=answer)
    assert status == 0
    assert "Initial validation score: 0.140" in output
    assert "Best validation score: 0.140" in output
    assert "Improvement: +0.000" in output
    assert "Total metric calls:" in output


def test_cli_reports_an_improvement_when_a_new_prompt_wins(run_cli):
    train, validation = rag_optimization.create_training_data()

    def answer(messages):
        if messages[0]["content"] == "new instruction":
            return next(
                ex["ground_truth_answer"] for ex in train + validation if ex["query"] in messages[-1]["content"]
            )
        return "unrelated"

    status, output = run_cli(answer=answer)
    assert status == 0
    assert "Initial validation score: 0.000" in output
    assert "Best validation score: 0.280" in output
    assert "Improvement: +0.280" in output


@pytest.mark.parametrize("budget", [0, 5])
def test_cli_fails_on_answer_errors_after_successful_health_check(run_cli, budget):
    status, output = run_cli(budget=budget, answer=Mock(side_effect=RuntimeError("task unavailable")))
    assert status == 1
    assert "task unavailable" in output
    assert "completed successfully" not in output


def test_cli_reports_failed_reflections_even_when_optimizer_skips_them(run_cli):
    status, output = run_cli(reflection=lambda prompt: "")
    assert status == 1
    assert "All reflection attempts failed" in output
    assert "reflection-max-tokens" in output
    assert "completed successfully" not in output


@pytest.mark.parametrize("budget", [0, 2, 5])
def test_cli_allows_valid_zero_scores_and_optional_reflection(run_cli, budget):
    status, output = run_cli(budget=budget)
    assert status == 0
    assert "Initial validation score: 0.000" in output


def test_cli_accepts_a_successful_reflection_retry(run_cli):
    reflect = Mock(side_effect=[RuntimeError("transient error"), "new instruction"])
    status, output = run_cli(reflection=reflect)
    assert status == 0
    assert reflect.call_count == 2
    assert "completed successfully" in output


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5-5", "bedrock/us.anthropic.claude-haiku-5-5"])
def test_claude_budgets_allow_for_thinking_and_honor_overrides(model):
    assert create_llm_client(model).completion_kwargs["max_tokens"] == 4096
    assert RAGReflectionLM(model).lm.completion_kwargs["max_tokens"] == 16000
    assert RAGReflectionLM(model, max_tokens=800).lm.completion_kwargs["max_tokens"] == 800
