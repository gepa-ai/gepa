"""
Fitness function for GEPA optimize_anything API.

This wraps the SWE harness logic into a simple fitness function that:
- Takes a candidate (prompt) and batch of tasks
- Returns (score, output, side_info) tuples for each task
"""

import queue
from typing import Any

from gepa.gskill.gskill.swe_harness import DEFAULT_TASK_MODEL, SWEHarness

_LOG_TAIL_SCAN_CHARS = 16384


def _last_non_empty_line(text: str, max_scan_chars: int = _LOG_TAIL_SCAN_CHARS) -> str | None:
    """Return the last non-empty line from the tail of ``text`` in O(1) memory."""
    tail = text[-max_scan_chars:] if len(text) > max_scan_chars else text
    for line in reversed(tail.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def create_swe_fitness_fn(model_name: str = DEFAULT_TASK_MODEL, n_workers: int = 6, config_path: str | None = None):
    """Create a fitness function for SWE tasks with Docker containers.

    Args:
        model_name: LiteLLM model name
        n_workers: Number of parallel workers
        config_path: Optional custom config path for the agent (defaults to mini.yaml)

    Returns:
        fitness_fn: Function that evaluates candidates on batches
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    # Create harness pool - one per worker, backed by a thread-safe FIFO queue
    harness_queue: queue.Queue[tuple[int, SWEHarness]] = queue.Queue(maxsize=n_workers)
    for idx in range(n_workers):
        harness_queue.put((idx, SWEHarness()))

    def process_single_task(
        task: dict[str, Any], skills: str, task_idx: int, total_tasks: int
    ) -> tuple[float, dict[str, Any], dict[str, Any]]:
        """Process a single task and return (score, output, side_info)."""

        # Block until a harness is available from the pool (no pool-exhaustion races)
        harness_idx, harness = harness_queue.get()
        instance_id = str(task.get("instance_id") or "unknown")[:50]

        try:
            print(f"[Task {task_idx + 1}/{total_tasks}] {instance_id}...", flush=True)

            # 1. Setup Docker Container
            harness.setup_task(task_instance=task)

            # 2. Run Agent
            problem = task["problem_statement"]
            patch, agent_trace, agent_metrics = harness.run_agent(
                problem, skills, model_name=model_name, config_path=config_path
            )

            # 3. Verify with tests
            has_patch = len(patch.strip()) > 0
            passed = False
            feedback_msg = ""
            test_output = ""

            if not has_patch:
                passed = False
                feedback_msg = "no_patch"
                test_output = "No patch to test."
            else:
                # Use SWE-smith's run_patch_in_container for proper verification
                # This creates a fresh container, checks out HEAD~1 (with tests),
                # applies the patch, and runs tests
                # First test FAIL_TO_PASS only
                f2p_passed, f2p_output = harness.verify_with_patch(patch, f2p_only=True)
                test_output = f"=== FAIL_TO_PASS TESTS ===\n{f2p_output}"

                if not f2p_passed:
                    passed = False
                    feedback_msg = "f2p_failed"
                else:
                    # PASS_TO_PASS Tests (Regression Check) - run full test suite
                    pass_to_pass = task.get("PASS_TO_PASS", [])

                    if pass_to_pass:
                        # Run full test (includes both f2p and p2p)
                        p2p_passed, p2p_output = harness.verify_with_patch(patch, f2p_only=False)
                        test_output += f"\n\n=== FULL TEST SUITE ===\n{p2p_output}"

                        if not p2p_passed:
                            passed = False
                            feedback_msg = "p2p_regression"
                        else:
                            passed = True
                            feedback_msg = "all_passed"
                    else:
                        passed = True
                        feedback_msg = "f2p_passed"

            score = 1.0 if passed else 0.0

            # Rollout output
            output = {
                "patch": patch,
                "success": passed,
                "steps": agent_metrics.get("steps", 0),
                "estimated_tokens": agent_metrics.get("estimated_tokens", 0),
            }

            # Side info for reflection
            side_info = {
                "Input": {
                    "Task ID": instance_id,
                    "Problem": problem[:200] + "..." if len(problem) > 200 else problem,
                },
                "Generated Outputs": {
                    "Patch": patch[:500] + "..." if len(patch) > 500 else patch,
                    "Agent Trace": agent_trace,
                },
                "Feedback": {
                    "Status": feedback_msg,
                    "Test Output": test_output[:500] + "..." + test_output[-500:]
                    if len(test_output) > 1000
                    else test_output,
                },
                "scores": {
                    "correctness": score,
                },
            }

            status = "✓ PASS" if passed else f"✗ FAIL ({feedback_msg})"
            print(f"  [{instance_id}] {status} [steps: {agent_metrics.get('steps', 0)}]", flush=True)

            # Show brief debug info on failure
            if not passed:
                last_line = _last_non_empty_line(test_output)
                if last_line:
                    print(f"    Last output: {last_line[:100]}", flush=True)

            # Cleanup
            harness.cleanup()

            return score, output, side_info

        except Exception as e:
            # Handle setup failures (e.g., git checkout failed, Docker issues)
            error_msg = str(e)
            print(f"  [{instance_id[:30]}] ✗ FAIL (setup_error)", flush=True)
            print(f"    Error: {error_msg[:100]}", flush=True)

            # Return failure with error info
            output = {"patch": "", "success": False, "steps": 0, "estimated_tokens": 0, "error": error_msg}
            problem_text = str(task.get("problem_statement") or "")
            side_info = {
                "Input": {
                    "Task ID": instance_id,
                    "Problem": problem_text[:200],
                },
                "Generated Outputs": {
                    "Patch": "",
                    "Agent Trace": "",
                },
                "Feedback": {
                    "Status": "setup_error",
                    "Test Output": f"Setup failed: {error_msg}",
                },
                "scores": {
                    "correctness": 0.0,
                },
            }

            try:
                harness.cleanup()
            except Exception:
                pass

            return 0.0, output, side_info

        finally:
            harness_queue.put((harness_idx, harness))

    def fitness_fn(
        candidate: dict[str, str],
        example: dict[str, Any],
    ) -> tuple[float, dict[str, Any]]:
        """Evaluate candidate on a single task (called per-example by GEPA).

        Args:
            candidate: Dict with 'skills' key
            example: A single task instance dict

        Returns:
            (score, side_info) tuple
        """
        skills = candidate["skills"]
        score, _output, side_info = process_single_task(example, skills, 0, 1)
        return score, side_info

    def close() -> None:
        """Close all harnesses currently idle in the pool."""
        drained: list[tuple[int, SWEHarness]] = []
        while True:
            try:
                drained.append(harness_queue.get_nowait())
            except queue.Empty:
                break
        for _idx, harness in drained:
            close_fn = getattr(harness, "close", None)
            if callable(close_fn):
                close_fn()
            else:
                harness.cleanup()

    fitness_fn.close = close  # type: ignore[attr-defined]
    return fitness_fn
