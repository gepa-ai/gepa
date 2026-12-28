# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from unittest.mock import patch

import pytest

from gepa.examples.rag_adapter.rag_optimization import create_llm_client, create_reflection_lm
from gepa.lm import LMOutput


def test_qwen_reflection_has_a_separate_budget():
    model = "ollama/qwen3.5:9b"
    task = create_llm_client(model)
    with patch("gepa.lm.LM.__call__", autospec=True, return_value="new instructions") as call:
        assert create_reflection_lm(model, 1600)("prompt") == "new instructions"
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
        create_reflection_lm("ollama/qwen3.5:9b", 1600)("prompt")


def test_rag_cloud_client_omits_sampling_parameters_and_propagates_failures():
    lm = create_llm_client("anthropic/claude-haiku-5-5")
    with patch("litellm.completion", side_effect=RuntimeError("provider error")) as call:
        with pytest.raises(RuntimeError, match="provider error"):
            lm("question")
    assert "temperature" not in call.call_args.kwargs
    assert "reasoning_effort" not in call.call_args.kwargs
