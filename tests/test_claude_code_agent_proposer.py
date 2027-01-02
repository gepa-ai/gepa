# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from pathlib import Path
from unittest.mock import patch

from gepa.oa.budget import BudgetExhausted
from gepa.oa.config import OptimizeAnythingConfig
from gepa.oa.engines.gepa import GepaEngine
from gepa.oa.proposers.claude_code_agent import ClaudeCodeAgentProposer, _extract_fenced
from gepa.oa.task import Task
from gepa.optimize_anything import optimize_anything


def test_extract_fenced_uses_last_complete_block():
    body = "Explanation:\n```text\nexample\n```\nFinal proposal:\n```markdown\nactual proposal\n```"

    assert _extract_fenced(body) == "actual proposal"


def test_extract_fenced_preserves_unfenced_file_compatibility():
    assert _extract_fenced("  direct proposal  ") == "direct proposal"


def test_extract_fenced_rejects_visibly_truncated_file():
    assert _extract_fenced("<think>unfinished reasoning") == ""


class _StubClaudeCodeProposer(ClaudeCodeAgentProposer):
    """Test double that bypasses CLI/bwrap preflight and records parent files."""

    def __init__(self, run_dir: Path) -> None:
        self.model = "test-model"
        self.run_dir = Path(run_dir)
        self.objective = None
        self.background = None
        self.max_budget_usd = None
        self.max_thinking_tokens = None
        self.effort = None
        self.sandbox = False
        self.subdir_prefix = "proposals"
        self._total_cost = 0.0
        self._total_tokens_in = 0
        self._total_tokens_out = 0
        self._lock = __import__("threading").Lock()
        self._task_md_materialized = False
        self.seen_parent_components: list[dict[str, str]] = []
        self.seen_parent_dirs: list[Path | None] = []

    def __call__(self, candidate, reflective_dataset, components_to_update, *, metadata=None):
        meta = dict(metadata) if metadata else {}
        iteration_id = str(meta["iteration_id"]) if meta.get("iteration_id") is not None else None
        parent_iter_id = str(meta["parent_iteration_id"]) if meta.get("parent_iteration_id") is not None else None
        parent_dir: Path | None = None
        if parent_iter_id is not None:
            iter_dir = self.run_dir / "iterations" / parent_iter_id
            if iter_dir.is_dir():
                parent_dir = iter_dir
        subdir = self._allocate_subdir(iteration_id)
        stems = self._materialize(
            subdir=subdir,
            candidate=candidate,
            reflective_dataset=reflective_dataset,
            components_to_update=components_to_update,
            parent_iteration_dir=parent_dir,
        )
        comps_dir = subdir / "parent" / "components"
        self.seen_parent_dirs.append(parent_dir)
        self.seen_parent_components.append(
            {name: (comps_dir / f"{stems[name]}.txt").read_text() for name in components_to_update}
        )
        return {name: candidate[name] for name in components_to_update}


def test_gepa_engine_auto_sets_write_agent_state_for_claude_code_proposer(tmp_path):
    from gepa.oa.budget import BudgetTracker
    from gepa.oa.eval_server import EvalServer

    run_dir = tmp_path / "run"
    proposer = _StubClaudeCodeProposer(run_dir)
    config = OptimizeAnythingConfig(
        engine="gepa",
        max_evals=6,
        run_dir=str(run_dir),
        engine_config={
            "reflection": {
                "custom_candidate_proposer": proposer,
                "reflection_lm": None,
            }
        },
    )
    engine = GepaEngine(config)
    assert engine.gepa_config.engine.write_agent_state is True

    task = Task(
        name="test",
        seed_candidate="seed text",
        objective="Improve text",
    )
    server = EvalServer(
        task=task,
        evaluate=lambda c, ex=None: (len(c) / 100.0, {}),
        budget=BudgetTracker(max_evals=6),
    )
    try:
        engine.run(task, server)
    except BudgetExhausted:
        pass

    assert (run_dir / "iterations" / "seed" / "components").is_dir()
    assert len(proposer.seen_parent_components) >= 2
    assert any(p is not None for p in proposer.seen_parent_dirs)
    for comps in proposer.seen_parent_components:
        assert comps["current_candidate"] == "seed text"


def test_gepa_engine_keeps_write_agent_state_false_for_other_custom_proposers():
    config = OptimizeAnythingConfig(
        engine="gepa",
        max_evals=4,
        engine_config={
            "reflection": {
                "custom_candidate_proposer": lambda cand, ds, comps: cand,
                "reflection_lm": None,
            }
        },
    )
    engine = GepaEngine(config)
    assert engine.gepa_config.engine.write_agent_state is False


def test_materialize_writes_parent_components_when_iteration_dir_lacks_components_dir(tmp_path):
    run_dir = tmp_path / "run"
    proposer = _StubClaudeCodeProposer(run_dir)
    parent_iter_dir = run_dir / "iterations" / "2"
    parent_iter_dir.mkdir(parents=True)
    (parent_iter_dir / "plan.md").write_text("previous plan")

    subdir = tmp_path / "proposal"
    subdir.mkdir()
    stems = proposer._materialize(
        subdir=subdir,
        candidate={"prompt": "parent prompt text"},
        reflective_dataset={"prompt": [{"Feedback": "ok"}]},
        components_to_update=["prompt"],
        parent_iteration_dir=parent_iter_dir,
    )

    assert (subdir / "parent" / "plan.md").read_text() == "previous plan"
    assert (subdir / "parent" / "components" / f"{stems['prompt']}.txt").read_text() == "parent prompt text"


def test_optimize_anything_claude_code_proposer_writes_iteration_components(tmp_path):
    run_dir = tmp_path / "oa_run"
    proposer = _StubClaudeCodeProposer(run_dir)
    with patch("gepa.oa.sandbox.preflight_claude_engine", return_value=None):
        real_proposer = ClaudeCodeAgentProposer("test-model", run_dir, sandbox=False)
    assert real_proposer.run_dir == run_dir

    config = OptimizeAnythingConfig(
        engine="gepa",
        max_evals=6,
        run_dir=str(run_dir),
        engine_config={
            "reflection": {
                "custom_candidate_proposer": proposer,
                "reflection_lm": None,
            }
        },
    )
    try:
        optimize_anything(
            seed_candidate="seed text",
            evaluator=lambda c: (len(c) / 100.0, {}),
            config=config,
        )
    except BudgetExhausted:
        pass
    assert (run_dir / "iterations" / "seed" / "components").is_dir()
    assert len(proposer.seen_parent_components) >= 2
    assert any(p is not None for p in proposer.seen_parent_dirs)
    for comps in proposer.seen_parent_components:
        assert comps["current_candidate"] == "seed text"
