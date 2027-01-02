import json
import os
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from terminal_bench.agents.terminus_1 import CommandBatchResponse

from gepa import EvaluationBatch, GEPAAdapter


class TerminalBenchTask(BaseModel):
    task_id: str
    model_name: str


def run_agent_tb(
    task_ids: str | list[str],
    run_id: str,
    model_name: str,
    instruction_prompt: str,
    dataset_name: str = "terminal-bench-core",
    dataset_version: str = "head",
    agent_import_path: str = "train_terminus:TerminusWrapper",
    n_concurrent: int = 6,
    prompt_template_path: str = "prompt-templates/instruction_prompt.txt",
):
    """Run the replay agent for multiple task IDs using tb run command."""

    env = os.environ.copy()
    # write instruction prompt to file
    prompt_path = Path(prompt_template_path)
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(instruction_prompt, encoding="utf-8")

    cmd = [
        "tb",
        "run",
        "--dataset-name",
        dataset_name,
        "--dataset-version",
        dataset_version,
        "--agent-import-path",
        agent_import_path,
        "--model-name",
        model_name,
        "--run-id",
        run_id,
        "--n-concurrent",
        str(n_concurrent),
        "--output-path",
        str(Path.cwd() / "runs"),
    ]
    if isinstance(task_ids, list):
        for task_id in task_ids:
            cmd.extend(["--task-id", task_id])
    else:
        cmd.extend(["--task-id", task_ids])

    print(f"Running command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, env=env, cwd=prompt_path.parent.parent, check=True)
        print(f"Command completed successfully with return code: {result.returncode}")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"Command failed with return code: {e.returncode}")
        return e.returncode
    except Exception as e:
        print(f"Error running command: {e}")
        return 1


def _get_logging_dir(task_id: str, run_id: str, runs_dir: str | Path = "runs") -> Path:
    logging_dir_base = Path(runs_dir) / run_id / task_id
    prefixes = (f"{task_id}.", f"{task_id}_", f"{task_id}-")
    exact_match: Path | None = None
    prefix_matches: list[str] = []

    try:
        with os.scandir(logging_dir_base) as entries:
            for entry in entries:
                if not entry.is_dir():
                    continue
                if entry.name == task_id:
                    exact_match = Path(entry.path)
                    break
                if entry.name.startswith(prefixes):
                    prefix_matches.append(entry.path)
    except OSError:
        pass

    if exact_match is not None:
        return exact_match
    if prefix_matches:
        prefix_matches.sort()
        return Path(prefix_matches[-1])
    raise ValueError(f"No logging directory found for task {task_id} and run {run_id}")


def _find_last_episode_dir(trajectory_path: Path) -> Path | None:
    """Return the highest-numbered episode-* subdirectory in O(K) without sorting."""
    best_idx = -1
    best_path: str | None = None
    try:
        with os.scandir(trajectory_path) as entries:
            for entry in entries:
                name = entry.name
                if not name.startswith("episode-") or not entry.is_dir():
                    continue
                suffix = name[8:]
                if suffix.isascii() and suffix.isdigit():
                    idx = int(suffix)
                    if idx > best_idx:
                        best_idx = idx
                        best_path = entry.path
    except OSError:
        return None

    return Path(best_path) if best_path is not None else None


def _read_episode_response(episode_dir: Path) -> CommandBatchResponse | None:
    """Read and parse response.json from an episode directory."""
    response_file = episode_dir / "response.json"
    try:
        response_content = response_file.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        return CommandBatchResponse.model_validate_json(response_content)
    except Exception:
        return None


def get_results(task_id: str, run_id: str, runs_dir: str | Path = "runs") -> tuple[bool, int, Any, list[Any]]:
    logging_dir = _get_logging_dir(task_id, run_id, runs_dir=runs_dir)
    result_json = logging_dir / "results.json"
    with open(result_json, encoding="utf-8") as f:
        result = json.load(f)

    parser_results = result.get("parser_results")
    if isinstance(parser_results, dict) and parser_results:
        score = sum(1 for x in parser_results.values() if x == "passed")
    else:
        score = 0

    success = bool(result.get("is_resolved"))
    failed_reason = result.get("failure_mode", "unknown")

    trajectory_path = logging_dir / "agent-logs"
    last_episode_dir = _find_last_episode_dir(trajectory_path)

    messages: list[Any] = []
    if last_episode_dir is not None:
        debug_path = last_episode_dir / "debug.json"
        try:
            with open(debug_path, encoding="utf-8") as f:
                trajectory = json.load(f)
        except (OSError, json.JSONDecodeError):
            trajectory = None

        if isinstance(trajectory, dict):
            raw_input = trajectory.get("input")
            if isinstance(raw_input, list):
                messages = list(raw_input)

            parsed_response = _read_episode_response(last_episode_dir)
            if parsed_response is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": parsed_response.model_dump_json(),
                    }
                )

    return success, score, failed_reason, messages


class TerminusAdapter(GEPAAdapter):
    def __init__(
        self,
        n_concurrent: int = 6,
        instruction_prompt_path: str = "prompt-templates/instruction_prompt.txt",
        runs_dir: str | Path = "runs",
    ):
        self.n_concurrent = n_concurrent
        self.instruction_prompt_path = instruction_prompt_path
        self.runs_dir = Path(runs_dir)

    def evaluate(
        self,
        batch: list[TerminalBenchTask],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        batch_len = len(batch)
        if batch_len == 0:
            return EvaluationBatch(
                outputs=[],
                scores=[],
                trajectories=[] if capture_traces else None,
            )

        instruction_prompt = candidate["instruction_prompt"]
        run_timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        run_nonce = uuid.uuid4().hex[:8]

        # Group indices by model_name so homogeneous batches execute a single tb run call
        # while heterogeneous batches still honor each task's model_name.
        model_groups: dict[str, tuple[str, list[str]]] = {}
        for task in batch:
            group = model_groups.get(task.model_name)
            if group is None:
                model_groups[task.model_name] = (f"temp_gepa_run_{run_timestamp}_{run_nonce}", [task.task_id])
            else:
                group[1].append(task.task_id)

        for model_name, (run_id, task_ids) in model_groups.items():
            run_agent_tb(
                task_ids,
                run_id,
                model_name,
                instruction_prompt=instruction_prompt,
                n_concurrent=self.n_concurrent,
                prompt_template_path=self.instruction_prompt_path,
            )

        outputs: list[str] = []
        scores: list[int] = []
        trajectories: list[dict[str, Any]] | None = [] if capture_traces else None

        for example in batch:
            run_id = model_groups[example.model_name][0]
            try:
                success, score, failed_reason, messages = get_results(example.task_id, run_id, runs_dir=self.runs_dir)
            except Exception as e:
                print(f"Error running example {example.task_id} {run_id}: {e}")
                success = False
                score = 0
                failed_reason = str(e)
                messages = []

            outputs.append(
                f"Terminal Bench outputs are omitted. Please see runs/{run_id}/{example.task_id}/ for detailed logging."
            )
            scores.append(score)
            if trajectories is not None:
                trajectories.append(
                    {
                        "messages": messages,
                        "instruction_prompt": instruction_prompt,
                        "failed_reason": failed_reason,
                        "success": success,
                    }
                )

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> dict[str, list[dict[str, Any]]]:
        trajectories = eval_batch.trajectories or []
        prompt_val = candidate.get("instruction_prompt", "")
        reflective_dataset: dict[str, list[dict[str, Any]]] = {}

        for component in components_to_update:
            entries: list[dict[str, Any]] = []
            for trajectory in trajectories:
                if trajectory["success"]:
                    feedback = "Successfully solved the task!"
                else:
                    feedback = f"Failed to solve the task. Reason: {trajectory['failed_reason']}"
                entries.append(
                    {
                        "Message History": list(trajectory["messages"]),
                        "Instruction Prompt": prompt_val,
                        "Feedback": feedback,
                    }
                )
            reflective_dataset[component] = entries

        return reflective_dataset
