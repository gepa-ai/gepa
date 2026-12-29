# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import runpy
from pathlib import Path

import pytest

PREFLIGHT = Path(__file__).resolve().parents[1] / ".claude/skills/gepa-optimize-anything/scripts/preflight.py"


@pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5-5", "claude-sonnet-5-5"])
def test_preflight_distinguishes_anthropic_from_bedrock(monkeypatch, model):
    creds_for = runpy.run_path(str(PREFLIGHT))["_creds_for"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test")
    assert creds_for("bedrock/us.anthropic.claude-sonnet-5-5")[0]
    assert creds_for(model) == (False, "export ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert creds_for(model)[0]
