# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Unit, concurrency, and serialization tests for gskill ExperimentLogger."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from gepa.gskill.gskill.experiment_logger import ExperimentLogger, _extract_short_repo


class TestExperimentLoggerFixes:
    @pytest.mark.parametrize(
        ("repo", "expected_prefix"),
        [
            ("pygments__pygments", "run_pygments_"),
            ("org__sub__project", "run_project_"),
            ("owner/repo-name", "run_repo-name_"),
            ("single-name", "run_single-name_"),
            ("   ", "run_"),
            ("__", "run_"),
        ],
    )
    def test_repo_slug_extraction_handles_all_formats(self, tmp_path: Path, repo: str, expected_prefix: str):
        with ExperimentLogger(log_dir=str(tmp_path), repo=repo) as el:
            assert el.run_id.startswith(expected_prefix)
            assert el.log_dir.parent == tmp_path
            assert el.log_dir.is_dir()

    def test_run_name_path_traversal_sanitized(self, tmp_path: Path):
        with ExperimentLogger(log_dir=str(tmp_path), run_name="../../escape/evil") as el:
            assert el.log_dir.parent == tmp_path
            assert ".." not in el.run_id
            assert "/" not in el.run_id

    def test_patch_none_and_missing_output_fields_do_not_crash(self, tmp_path: Path):
        with ExperimentLogger(log_dir=str(tmp_path), repo="demo") as el:
            metrics = el.log_eval_batch(
                prompt="Line1\nLine2",
                outputs=[
                    {"steps": 3, "estimated_tokens": 120, "patch": None},
                    {"steps": 5, "estimated_tokens": 200, "patch": "  diff --git a/x b/x\n+1  "},
                    {"steps": 1, "estimated_tokens": 50, "patch": "   "},
                ],
                scores=[1.0, 1.0, 0.0],
                task_ids=["t1", "t2", "t3"],
            )

        assert metrics.num_tasks == 3
        assert metrics.num_passed == 2
        assert metrics.total_steps == 9
        assert metrics.total_tokens == 370
        assert [tm.has_patch for tm in metrics.task_metrics] == [False, True, False]

    def test_new_prompt_label_only_emitted_for_new_non_initial_prompts(self, tmp_path: Path, capsys):
        with ExperimentLogger(log_dir=str(tmp_path), repo="demo") as el:
            el.log_eval_batch("prompt A", [{"steps": 1, "estimated_tokens": 10}], [1.0], ["t1"])
            el.log_eval_batch("prompt B", [{"steps": 1, "estimated_tokens": 10}], [1.0], ["t1"])
            el.log_eval_batch("prompt B", [{"steps": 1, "estimated_tokens": 10}], [1.0], ["t1"])
            el.log_eval_batch("prompt A", [{"steps": 1, "estimated_tokens": 10}], [1.0], ["t1"])

        captured = capsys.readouterr().out
        headers = [ln for ln in captured.splitlines() if "Eval #" in ln]
        assert len(headers) == 4
        assert "(NEW PROMPT)" not in headers[0]
        assert "(NEW PROMPT)" in headers[1]
        assert "(NEW PROMPT)" not in headers[2]
        assert "(NEW PROMPT)" not in headers[3]

    def test_prompt_preview_matches_full_replace_for_long_multiline_prompts(self, tmp_path: Path):
        prompt = ("A\nB\r\nC " * 5000).strip()
        expected_preview = prompt.replace("\n", " ")[:100] + "..."

        with ExperimentLogger(log_dir=str(tmp_path), repo="demo") as el:
            metrics = el.log_eval_batch(prompt, [{"steps": 1, "estimated_tokens": 10}], [1.0], ["t1"])

        assert metrics.prompt_preview == expected_preview
        saved = json.loads(el.iterations_file.read_text(encoding="utf-8"))
        assert saved["prompt_preview"] == expected_preview

    def test_latest_symlink_points_to_most_recent_run(self, tmp_path: Path):
        with ExperimentLogger(log_dir=str(tmp_path), run_name="run_1") as el1:
            pass
        latest = tmp_path / "latest"
        if latest.is_symlink():
            assert latest.resolve() == el1.log_dir.resolve()
            with ExperimentLogger(log_dir=str(tmp_path), run_name="run_2") as el2:
                pass
            assert latest.resolve() == el2.log_dir.resolve()

    def test_jsonl_and_readable_outputs_and_summary(self, tmp_path: Path):
        records = [
            {"Inputs": {"Task ID": "t1"}, "Feedback": {"Status": "f2p_failed"}},
            {"Inputs": {"Task ID": "t2"}, "Feedback": {"Status": "all_passed"}},
        ]
        with ExperimentLogger(log_dir=str(tmp_path), repo="org__demo") as el:
            el.save_config({"max_iters": 5})
            el.log_eval_batch("seed prompt", [{"steps": 2, "estimated_tokens": 100, "patch": "p"}], [1.0], ["t1"])
            el.log_proposer_input(1, "seed prompt", records)
            summary = el.save_summary(best_prompt="seed prompt", extra_info={"note": "ok"})

        assert summary["total_eval_batches"] == 1
        assert summary["unique_prompts_tested"] == 1
        assert json.loads(el.summary_file.read_text(encoding="utf-8"))["total_eval_batches"] == 1

        prop_lines = el.proposer_file.read_text(encoding="utf-8").splitlines()
        assert len(prop_lines) == 1
        prop_obj = json.loads(prop_lines[0])
        assert prop_obj["iteration"] == 1
        assert prop_obj["reflection_records"] == records

        readable = (el.prompts_dir / "proposer_input_001.txt").read_text(encoding="utf-8")
        assert "=== PROPOSER INPUT FOR ITERATION 1 ===" in readable
        assert "--- Task 1 ---" in readable
        assert "--- Task 2 ---" in readable

    def test_concurrent_log_eval_batch_preserves_exact_jsonl_integrity(self, tmp_path: Path):
        with ExperimentLogger(log_dir=str(tmp_path), repo="concurrent") as el:

            def worker(tid: int) -> None:
                for i in range(15):
                    el.log_eval_batch(
                        f"prompt_{tid}_{i % 3}",
                        [{"steps": 2, "estimated_tokens": 50, "patch": "diff"}],
                        [1.0],
                        [f"task_{tid}_{i}"],
                    )

            with ThreadPoolExecutor(max_workers=4) as pool:
                for fut in [pool.submit(worker, t) for t in range(4)]:
                    fut.result()

            assert el.eval_count == 60

        lines = el.iterations_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 60
        eval_ids = [json.loads(line)["eval_id"] for line in lines]
        assert sorted(eval_ids) == list(range(60))

    def test_extract_short_repo_helper(self):
        assert _extract_short_repo("pygments__pygments") == "pygments"
        assert _extract_short_repo("a/b/c") == "c"
        assert _extract_short_repo("plain") == "plain"
        assert _extract_short_repo("") == ""
