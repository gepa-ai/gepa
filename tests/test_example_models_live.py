# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Opt-in, billable checks for direct Anthropic and OpenRouter example routes.

Set ANTHROPIC_API_KEY and/or OPENROUTER_API_KEY. From the repository root run

    GEPA_RUN_LIVE_EXAMPLES=1 uv run --extra dev --extra langchain --with langchain-openrouter pytest tests/test_example_models_live.py

The normal test suite never needs credentials.
"""

import os

import pytest

from gepa.lm import LM

pytestmark = [
    pytest.mark.llm_live,
    pytest.mark.skipif(os.getenv("GEPA_RUN_LIVE_EXAMPLES") != "1", reason="Requires explicit opt-in to paid API calls"),
]

PROMPT = "Reply with just the word OK."


@pytest.mark.parametrize(
    "model", ["anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]
)
def test_direct_anthropic_example(model):
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("Requires ANTHROPIC_API_KEY")
    lm = LM(model, max_tokens=4096, num_retries=0)
    assert lm(PROMPT).strip()


def test_openrouter_langchain_example():
    if not os.getenv("OPENROUTER_API_KEY"):
        pytest.skip("Requires OPENROUTER_API_KEY")

    from langchain.chat_models import init_chat_model

    from gepa.adapters.langchain_adapter import make_reflection_lm

    task = init_chat_model("openrouter:openai/gpt-4o-mini")
    assert task.invoke(PROMPT).content
    reflection = init_chat_model("openrouter:openai/gpt-6.1-sol", reasoning={"effort": "medium"})
    assert make_reflection_lm(reflection)(PROMPT).strip()
