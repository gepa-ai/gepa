# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Tests for SWEHarness test-verdict parsing, container lifecycle, and concurrent pool handling."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest


def _import_gskill_modules(monkeypatch: pytest.MonkeyPatch, docker_client: Any = None):
    """Import swe_harness and swe_fitness_fn with lightweight dependency stubs."""
    miniswe = types.ModuleType("minisweagent")
    miniswe_agents = types.ModuleType("minisweagent.agents")
    miniswe_default = types.ModuleType("minisweagent.agents.default")
    miniswe_default.DefaultAgent = object  # type: ignore[attr-defined]
    miniswe_envs = types.ModuleType("minisweagent.environments")
    miniswe_docker = types.ModuleType("minisweagent.environments.docker")

    class _StubDockerEnv:
        pass

    class _StubDockerEnvConfig:
        def __init__(self, **kwargs: Any):
            for k, v in kwargs.items():
                setattr(self, k, v)

    miniswe_docker.DockerEnvironment = _StubDockerEnv  # type: ignore[attr-defined]
    miniswe_docker.DockerEnvironmentConfig = _StubDockerEnvConfig  # type: ignore[attr-defined]

    miniswe_models = types.ModuleType("minisweagent.models")
    miniswe_litellm = types.ModuleType("minisweagent.models.litellm_model")
    miniswe_litellm.LitellmModel = object  # type: ignore[attr-defined]

    swebench = types.ModuleType("swebench")
    swebench_h = types.ModuleType("swebench.harness")
    swebench_c = types.ModuleType("swebench.harness.constants")
    swebench_c.KEY_INSTANCE_ID = "instance_id"  # type: ignore[attr-defined]
    swebench_c.LOG_TEST_OUTPUT = "test_output.txt"  # type: ignore[attr-defined]
    swebench_c.RUN_EVALUATION_LOG_DIR = ""  # type: ignore[attr-defined]

    swesmith = types.ModuleType("swesmith")
    swesmith_h = types.ModuleType("swesmith.harness")
    swesmith_u = types.ModuleType("swesmith.harness.utils")
    swesmith_u.run_patch_in_container = lambda **kwargs: (None, False)  # type: ignore[attr-defined]
    swesmith_p = types.ModuleType("swesmith.profiles")
    swesmith_p.registry = object()  # type: ignore[attr-defined]

    docker_mod = types.ModuleType("docker")
    docker_mod.from_env = lambda: docker_client  # type: ignore[attr-defined]

    litellm_mod = types.ModuleType("litellm")
    litellm_mod.suppress_debug_info = False  # type: ignore[attr-defined]

    stubs = {
        "minisweagent": miniswe,
        "minisweagent.agents": miniswe_agents,
        "minisweagent.agents.default": miniswe_default,
        "minisweagent.environments": miniswe_envs,
        "minisweagent.environments.docker": miniswe_docker,
        "minisweagent.models": miniswe_models,
        "minisweagent.models.litellm_model": miniswe_litellm,
        "swebench": swebench,
        "swebench.harness": swebench_h,
        "swebench.harness.constants": swebench_c,
        "swesmith": swesmith,
        "swesmith.harness": swesmith_h,
        "swesmith.harness.utils": swesmith_u,
        "swesmith.profiles": swesmith_p,
        "docker": docker_mod,
    }
    for name, mod_obj in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod_obj)
    if "litellm" not in sys.modules:
        monkeypatch.setitem(sys.modules, "litellm", litellm_mod)

    for target in (
        "gepa.gskill.gskill.swe_fitness_fn",
        "gepa.gskill.gskill.swe_harness",
    ):
        monkeypatch.delitem(sys.modules, target, raising=False)

    harness_mod = importlib.import_module("gepa.gskill.gskill.swe_harness")
    fitness_mod = importlib.import_module("gepa.gskill.gskill.swe_fitness_fn")
    return harness_mod, fitness_mod


@pytest.mark.parametrize(
    ("output", "timed_out", "expected"),
    [
        ("tests/test_a.py::test_ok PASSED\n=== 1 passed in 0.12s ===", False, True),
        ("tests/test_a.py .\n3 passed, 1 warning in 0.45s", False, True),
        ("tests/test_a.py::test_ok PASSED", False, True),
        ("tests/test_a.py::test_ok PASSED\n0 failed, 2 passed in 0.20s", False, True),
        # Timed out despite PASSED text
        ("tests/test_a.py::test_ok PASSED\n1 passed in 300s", True, False),
        # Mixed pass and fail
        ("tests/test_a.py::test_ok PASSED\ntests/test_a.py::test_bad FAILED\n=== 1 failed, 1 passed ===", False, False),
        ("1 passed, 2 failed in 0.30s", False, False),
        ("1 passed, 1 error in 0.30s", False, False),
        ("ERROR collecting tests/test_a.py\n1 error in 0.05s", False, False),
        # Zero tests or missing pass evidence
        ("collected 0 items\n=== no tests ran in 0.01s ===", False, False),
        ("0 passed in 0.01s", False, False),
        ("Segmentation fault (core dumped)", False, False),
        ("The check was not passed", False, False),
        ("", False, False),
        # Patch apply failure
        ("test_a PASSED\nPatch Apply Failed", False, False),
    ],
)
def test_parse_test_output_passed_handles_false_positives_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch, output: str, timed_out: bool, expected: bool
):
    harness_mod, _ = _import_gskill_modules(monkeypatch)
    assert harness_mod._parse_test_output_passed(output, timed_out) is expected


def test_verify_with_patch_does_not_override_failure_or_timeout_with_passed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    client = types.SimpleNamespace(ping=lambda: True, close=lambda: None)
    harness_mod, _ = _import_gskill_modules(monkeypatch, docker_client=client)
    monkeypatch.setattr(harness_mod, "RUN_EVALUATION_LOG_DIR", str(tmp_path))

    harness = harness_mod.SWEHarness()
    harness.current_task = {"instance_id": "repo__task-1"}

    def run_case(test_output: str, timed_out: bool) -> bool:
        def fake_run(instance, run_id, log_dir, **kwargs):
            out_dir = Path(log_dir) / run_id / instance["instance_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / harness_mod.LOG_TEST_OUTPUT).write_text(test_output, encoding="utf-8")
            return (None, timed_out)

        monkeypatch.setattr(harness_mod, "run_patch_in_container", fake_run)
        passed, _ = harness.verify_with_patch("diff --git a/x b/x")
        return passed

    assert run_case("test_one PASSED\ntest_two FAILED\n1 passed, 1 failed", timed_out=False) is False
    assert run_case("test_one PASSED\n1 passed in 300s", timed_out=True) is False
    assert run_case("ERROR collecting test_one\n1 passed, 1 error", timed_out=False) is False
    assert run_case("test_one PASSED\n=== 1 passed in 0.1s ===", timed_out=False) is True


def test_harness_cleanup_removes_stopped_container_and_resets_state(monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []
    client = types.SimpleNamespace(ping=lambda: True, close=lambda: events.append("client_close"))
    harness_mod, _ = _import_gskill_modules(monkeypatch, docker_client=client)

    class FakeContainer:
        id = "deadbeef123456"

        def stop(self):
            events.append("stop")
            raise RuntimeError("container already exited")

        def remove(self):
            events.append("remove")

    harness = harness_mod.SWEHarness()
    harness.container = FakeContainer()
    harness.current_task = {"instance_id": "t1"}

    harness.cleanup()
    assert events == ["stop", "remove"]
    assert harness.container is None
    assert harness.current_task is None
    assert harness.repo_profile is None

    harness.close()
    assert events == ["stop", "remove", "client_close"]


def test_fitness_fn_blocks_gracefully_under_oversubscription_and_closes_pool(monkeypatch: pytest.MonkeyPatch):
    closed_count = 0
    count_lock = threading.Lock()
    client = types.SimpleNamespace(ping=lambda: True, close=lambda: None)
    _, fitness_mod = _import_gskill_modules(monkeypatch, docker_client=client)

    active = 0
    max_active = 0

    class FakeHarness:
        def setup_task(self, task_instance):
            nonlocal active, max_active
            with count_lock:
                active += 1
                max_active = max(max_active, active)

        def run_agent(self, problem, skills, model_name=None, config_path=None):
            time.sleep(0.02)
            return "diff --git a/x b/x", "trace", {"steps": 1, "estimated_tokens": 10}

        def verify_with_patch(self, patch, f2p_only=True, timeout=300):
            return True, "1 passed in 0.01s"

        def cleanup(self):
            nonlocal active
            with count_lock:
                active -= 1

        def close(self):
            nonlocal closed_count
            with count_lock:
                closed_count += 1

    monkeypatch.setattr(fitness_mod, "SWEHarness", FakeHarness)

    with pytest.raises(ValueError, match="n_workers must be >= 1"):
        fitness_mod.create_swe_fitness_fn(n_workers=0)

    fitness_fn = fitness_mod.create_swe_fitness_fn(n_workers=2)

    # Run 8 concurrent tasks across a 2-worker pool; baseline raised RuntimeError("pool exhausted")
    results: list[tuple[float, dict[str, Any]]] = []
    res_lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker(i: int):
        barrier.wait()
        out = fitness_fn({"skills": "s"}, {"instance_id": f"inst-{i}", "problem_statement": "fix bug"})
        with res_lock:
            results.append(out)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 8
    assert all(score == 1.0 for score, _ in results)
    assert max_active <= 2

    fitness_fn.close()
    assert closed_count == 2


def test_last_non_empty_line_handles_large_logs(monkeypatch: pytest.MonkeyPatch):
    _, fitness_mod = _import_gskill_modules(monkeypatch)
    big_log = ("line\n" * 50_000) + "   \n\t\nFAILED tests/test_x.py::test_y\n  \n"
    assert fitness_mod._last_non_empty_line(big_log) == "FAILED tests/test_x.py::test_y"
    assert fitness_mod._last_non_empty_line("   \n\t\n") is None
