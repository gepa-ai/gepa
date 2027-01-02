"""
Structured experiment logging for GEPA + SWE-smith experiments.

Logs everything needed for analysis:
- Per-iteration metrics (tokens, steps, scores)
- Proposer inputs (prompts + traces sent to reflection LLM)
- Generated prompts at each iteration
- Aggregated statistics
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

_UNSAFE_PATH_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_run_id(value: str) -> str:
    """Sanitize a run identifier into a single safe directory component."""
    cleaned = _UNSAFE_PATH_RE.sub("_", value.strip())
    cleaned = cleaned.strip("._")
    return cleaned


def _extract_short_repo(repo: str) -> str:
    """Extract a short repository slug without assuming '__' is present."""
    stripped = repo.strip()
    if not stripped:
        return ""
    if "__" in stripped:
        parts = [p for p in stripped.split("__") if p]
        if not parts:
            return ""
        candidate = parts[-1] if len(parts) > 1 else parts[0]
    elif "/" in stripped:
        candidate = stripped.rsplit("/", 1)[-1]
    else:
        candidate = stripped
    return _sanitize_run_id(candidate)


def _eval_batch_to_dict(metrics: EvalBatchMetrics) -> dict[str, Any]:
    """Serialize EvalBatchMetrics directly without dataclasses.asdict() deepcopy overhead."""
    return {
        "eval_id": metrics.eval_id,
        "timestamp": metrics.timestamp,
        "prompt_hash": metrics.prompt_hash,
        "prompt_preview": metrics.prompt_preview,
        "num_tasks": metrics.num_tasks,
        "num_passed": metrics.num_passed,
        "pass_rate": metrics.pass_rate,
        "avg_steps": metrics.avg_steps,
        "avg_tokens": metrics.avg_tokens,
        "total_steps": metrics.total_steps,
        "total_tokens": metrics.total_tokens,
        "task_metrics": [
            {
                "instance_id": tm.instance_id,
                "success": tm.success,
                "score": tm.score,
                "steps": tm.steps,
                "estimated_tokens": tm.estimated_tokens,
                "has_patch": tm.has_patch,
            }
            for tm in metrics.task_metrics
        ],
    }


@dataclass
class TaskMetrics:
    """Metrics for a single task execution."""

    instance_id: str
    success: bool
    score: float
    steps: int
    estimated_tokens: int
    has_patch: bool


@dataclass
class EvalBatchMetrics:
    """
    Metrics for one adapter.evaluate() call.

    Note: GEPA calls evaluate() multiple times:
    - Different candidates (prompts) on same tasks
    - Train set sampling for reflection
    - Val set for Pareto selection

    Use prompt_hash to identify which candidate/prompt was used.
    Same prompt_hash = same prompt being evaluated.
    """

    eval_id: int  # Sequential counter of evaluate() calls
    timestamp: str
    prompt_hash: str  # Unique identifier for this prompt/candidate
    prompt_preview: str  # First 100 chars for quick reference

    # Task-level data
    num_tasks: int
    num_passed: int
    pass_rate: float

    # Aggregated metrics
    avg_steps: float  # Avg agent steps per task
    avg_tokens: float  # Avg agent tokens per task (estimated)
    total_steps: int
    total_tokens: int

    # Per-task breakdown (instance_id tells you which task)
    task_metrics: list[TaskMetrics] = field(default_factory=list)


@dataclass
class ProposerInput:
    """What gets sent to the proposer/reflection LLM."""

    iteration: int
    timestamp: str
    current_prompt: str
    reflection_records: list[dict[str, Any]]  # From make_reflective_dataset


class ExperimentLogger:
    """
    Comprehensive logging for GEPA experiments.

    Creates structured JSON files for later analysis:
    - iterations.jsonl: One line per iteration with all metrics
    - proposer_inputs.jsonl: What the proposer sees each iteration
    - prompts/: Directory with each prompt version
    - summary.json: Final experiment summary

    Each run gets its own folder: logs/run_YYYYMMDD_HHMMSS_<short_uuid>/
    """

    def __init__(self, log_dir: str = "gepa_results/logs", run_name: str | None = None, repo: str | None = None):
        # Generate unique run ID
        self.start_time = datetime.now()
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]

        if run_name:
            self.run_id = _sanitize_run_id(run_name) or f"run_{timestamp}_{short_id}"
        elif repo:
            # Extract short repo name (e.g., "pygments" from "pygments__pygments", "org/repo", or "pygments")
            short_repo = _extract_short_repo(repo)
            if short_repo:
                self.run_id = f"run_{short_repo}_{timestamp}_{short_id}"
            else:
                self.run_id = f"run_{timestamp}_{short_id}"
        else:
            self.run_id = f"run_{timestamp}_{short_id}"

        # Create run-specific directory
        self.base_log_dir = Path(log_dir)
        self.log_dir = self.base_log_dir / self.run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.prompts_dir = self.log_dir / "prompts"
        self.prompts_dir.mkdir(exist_ok=True)

        # Initialize log files
        self.iterations_file = self.log_dir / "iterations.jsonl"
        self.proposer_file = self.log_dir / "proposer_inputs.jsonl"
        self.summary_file = self.log_dir / "summary.json"
        self.config_file = self.log_dir / "config.json"

        self._lock = threading.Lock()
        self._iterations_fh: Any = None
        self._proposer_fh: Any = None
        self._closed = False

        # Track experiment state
        self.eval_count = 0  # Number of evaluate() calls
        self.all_evals: list[EvalBatchMetrics] = []
        self.baseline_metrics: EvalBatchMetrics | None = None
        self.prompts_seen: dict[str, str] = {}  # prompt_hash -> full prompt

        # Atomically update symlink to latest run (graceful fallback on platforms without symlinks)
        latest_link = self.base_log_dir / "latest"
        try:
            if os.name != "nt":
                tmp_link = self.base_log_dir / f".latest.{short_id}.tmp"
                if tmp_link.is_symlink() or tmp_link.exists():
                    tmp_link.unlink()
                os.symlink(self.run_id, tmp_link)
                os.replace(tmp_link, latest_link)
            else:
                if latest_link.is_symlink():
                    latest_link.unlink()
                if not latest_link.exists():
                    latest_link.symlink_to(self.run_id)
        except OSError:
            pass

        print("📊 Experiment logger initialized")
        print(f"   Run ID: {self.run_id}")
        print(f"   Run dir: {self.log_dir}")
        print(f"   Iterations: {self.iterations_file.name}")
        print(f"   Proposer inputs: {self.proposer_file.name}")
        print(f"   Prompts: {self.prompts_dir.name}/")
        print(f"   Latest symlink: {latest_link}")

    def close(self) -> None:
        """Flush and close open JSONL log handles."""
        with self._lock:
            self._closed = True
            for attr in ("_iterations_fh", "_proposer_fh"):
                fh = getattr(self, attr, None)
                if fh is not None:
                    setattr(self, attr, None)
                    try:
                        fh.flush()
                    except Exception:
                        pass
                    try:
                        fh.close()
                    except Exception:
                        pass

    def __enter__(self) -> ExperimentLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def save_config(self, config: dict[str, Any]):
        """Save experiment configuration at the start of the run."""
        config_with_meta = {"run_id": self.run_id, "start_time": self.start_time.isoformat(), **config}
        with open(self.config_file, "w", encoding="utf-8") as f:
            json.dump(config_with_meta, f, indent=2)
        print(f"   Config saved: {self.config_file.name}")

    def _prompt_hash(self, prompt: str) -> str:
        """Short hash for prompt identification."""
        return hashlib.md5(prompt.encode()).hexdigest()[:8]

    def _write_jsonl(self, attr: str, path: Path, line: str) -> None:
        """Append one JSONL line via a persistent flushed file handle (caller holds self._lock)."""
        if self._closed:
            return
        fh = getattr(self, attr, None)
        if fh is None or fh.closed:
            fh = open(path, "a", encoding="utf-8")
            setattr(self, attr, fh)
        fh.write(line)
        fh.flush()

    def log_eval_batch(
        self,
        prompt: str,
        outputs: list[dict[str, Any]],
        scores: list[float],
        task_ids: list[str],
        is_baseline: bool = False,
    ) -> EvalBatchMetrics:
        """
        Log metrics for one adapter.evaluate() call.

        Args:
            prompt: The system prompt used for this evaluation
            outputs: List of output dicts from adapter (with steps, tokens, etc.)
            scores: List of scores (0.0 or 1.0)
            task_ids: List of instance_ids
            is_baseline: Whether this is the baseline evaluation
        """
        timestamp = datetime.now().isoformat()
        prompt_hash = self._prompt_hash(prompt)

        # Single pass over task results to construct TaskMetrics and aggregates together
        task_metrics: list[TaskMetrics] = []
        tm_append = task_metrics.append
        num_passed = 0
        total_steps = 0
        total_tokens = 0
        for output, score, task_id in zip(outputs, scores, task_ids, strict=False):
            passed = score == 1.0
            if passed:
                num_passed += 1
            steps = output.get("steps", 0)
            tokens = output.get("estimated_tokens", 0)
            total_steps += steps
            total_tokens += tokens
            patch = output.get("patch")
            has_patch = bool(patch.strip()) if type(patch) is str else bool(patch)
            tm_append(
                TaskMetrics(
                    instance_id=task_id,
                    success=passed,
                    score=score,
                    steps=steps,
                    estimated_tokens=tokens,
                    has_patch=has_patch,
                )
            )

        num_tasks = len(scores)
        inv_n = (1.0 / num_tasks) if num_tasks else 0.0

        # Replacing 1-char '\n' with 1-char ' ' preserves indices, so slicing first
        # avoids scanning/copying arbitrarily large prompt strings.
        preview = prompt[:100].replace("\n", " ")
        prompt_preview = preview + "..." if len(prompt) > 100 else preview

        with self._lock:
            eval_id = self.eval_count
            is_new_hash = prompt_hash not in self.prompts_seen
            if is_new_hash:
                self.prompts_seen[prompt_hash] = prompt
                prompt_file = self.prompts_dir / f"prompt_{prompt_hash}.txt"
                if not prompt_file.exists():
                    prompt_file.write_text(prompt, encoding="utf-8")
            is_new_prompt = eval_id > 0 and is_new_hash

            metrics = EvalBatchMetrics(
                eval_id=eval_id,
                timestamp=timestamp,
                prompt_hash=prompt_hash,
                prompt_preview=prompt_preview,
                num_tasks=num_tasks,
                num_passed=num_passed,
                pass_rate=num_passed * inv_n,
                avg_steps=total_steps * inv_n,
                avg_tokens=total_tokens * inv_n,
                total_steps=total_steps,
                total_tokens=total_tokens,
                task_metrics=task_metrics,
            )

            # Track baseline for comparison
            if is_baseline or eval_id == 0:
                self.baseline_metrics = metrics

            self.all_evals.append(metrics)
            self.eval_count = eval_id + 1
            num_unique_prompts = len(self.prompts_seen)

            # Write directly to JSONL without dataclasses.asdict() deepcopy overhead
            line = json.dumps(_eval_batch_to_dict(metrics)) + "\n"
            self._write_jsonl("_iterations_fh", self.iterations_file, line)

        # Print summary
        label = "BASELINE" if is_baseline else f"Eval #{eval_id}"
        if is_new_prompt:
            label += " (NEW PROMPT)"
        print(f"\n📈 [{label}] {num_passed}/{num_tasks} passed ({metrics.pass_rate * 100:.1f}%)")
        print(f"   Avg steps: {metrics.avg_steps:.1f}, Avg tokens: {metrics.avg_tokens:.0f}")
        print(f"   Prompt: {prompt_hash} ({num_unique_prompts} unique prompts seen)")

        return metrics

    def log_proposer_input(self, iteration: int, current_prompt: str, reflection_records: list[dict[str, Any]]):
        """
        Log what gets sent to the proposer/reflection LLM.
        """
        timestamp = datetime.now().isoformat()

        # Build payload dict directly to avoid ProposerInput + asdict() deepcopying
        # the entire reflection_records structure.
        payload = {
            "iteration": iteration,
            "timestamp": timestamp,
            "current_prompt": current_prompt,
            "reflection_records": reflection_records,
        }
        jsonl_line = json.dumps(payload) + "\n"

        readable_file = self.prompts_dir / f"proposer_input_{iteration:03d}.txt"
        with self._lock:
            self._write_jsonl("_proposer_fh", self.proposer_file, jsonl_line)
            with open(readable_file, "w", encoding="utf-8") as f:
                write = f.write
                write(f"=== PROPOSER INPUT FOR ITERATION {iteration} ===\n")
                write(f"Timestamp: {timestamp}\n\n")
                write(f"=== CURRENT PROMPT ===\n{current_prompt}\n\n")
                write(f"=== REFLECTION RECORDS ({len(reflection_records)} tasks) ===\n")
                for i, record in enumerate(reflection_records):
                    write(f"\n--- Task {i + 1} ---\n")
                    write(json.dumps(record, indent=2))
                    write("\n")

        print(f"   📝 Proposer input logged ({len(reflection_records)} reflection records)")

    def get_comparison(self) -> dict[str, Any]:
        """Get before/after comparison metrics."""
        if not self.all_evals:
            return {}

        baseline = self.baseline_metrics or self.all_evals[0]
        latest = self.all_evals[-1]

        return {
            "baseline": {
                "eval_id": baseline.eval_id,
                "prompt_hash": baseline.prompt_hash,
                "pass_rate": baseline.pass_rate,
                "avg_steps": baseline.avg_steps,
                "avg_tokens": baseline.avg_tokens,
            },
            "latest": {
                "eval_id": latest.eval_id,
                "prompt_hash": latest.prompt_hash,
                "pass_rate": latest.pass_rate,
                "avg_steps": latest.avg_steps,
                "avg_tokens": latest.avg_tokens,
            },
            "improvement": {
                "pass_rate_delta": latest.pass_rate - baseline.pass_rate,
                "pass_rate_pct_change": ((latest.pass_rate - baseline.pass_rate) / baseline.pass_rate * 100)
                if baseline.pass_rate > 0
                else 0,
                "steps_delta": latest.avg_steps - baseline.avg_steps,
                "tokens_delta": latest.avg_tokens - baseline.avg_tokens,
            },
            "unique_prompts_tested": len(self.prompts_seen),
            "total_eval_batches": len(self.all_evals),
        }

    def save_summary(self, best_prompt: str | None = None, extra_info: dict | None = None):
        """Save final experiment summary."""
        comparison = self.get_comparison()

        summary = {
            "experiment_start": self.start_time.isoformat(),
            "experiment_end": datetime.now().isoformat(),
            "total_eval_batches": self.eval_count,
            "unique_prompts_tested": len(self.prompts_seen),
            "comparison": comparison,
            "best_prompt_hash": self._prompt_hash(best_prompt) if best_prompt else None,
            "prompts_seen": list(self.prompts_seen.keys()),  # List of all prompt hashes
            "extra_info": extra_info or {},
        }

        with open(self.summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'=' * 60}")
        print("EXPERIMENT SUMMARY")
        print(f"{'=' * 60}")
        if comparison:
            print(f"Total eval batches: {comparison.get('total_eval_batches', self.eval_count)}")
            print(f"Unique prompts tested: {comparison.get('unique_prompts_tested', len(self.prompts_seen))}")
            print()
            print(f"Baseline prompt: {comparison['baseline']['prompt_hash']}")
            print(f"Final prompt:    {comparison['latest']['prompt_hash']}")
            print()
            print(f"Baseline pass rate: {comparison['baseline']['pass_rate'] * 100:.1f}%")
            print(f"Final pass rate:    {comparison['latest']['pass_rate'] * 100:.1f}%")
            print(f"Improvement:        {comparison['improvement']['pass_rate_delta'] * 100:+.1f}%")
            print()
            print(f"Baseline avg steps:  {comparison['baseline']['avg_steps']:.1f}")
            print(f"Final avg steps:     {comparison['latest']['avg_steps']:.1f}")
            print(f"Steps delta:         {comparison['improvement']['steps_delta']:+.1f}")
            print()
            print(f"Baseline avg tokens: {comparison['baseline']['avg_tokens']:.0f}")
            print(f"Final avg tokens:    {comparison['latest']['avg_tokens']:.0f}")
            print(f"Tokens delta:        {comparison['improvement']['tokens_delta']:+.0f}")
        print(f"\nSummary saved to: {self.summary_file}")

        return summary


# Global logger instance (set during experiment)
_experiment_logger: ExperimentLogger | None = None


def get_logger() -> ExperimentLogger | None:
    """Get the global experiment logger."""
    return _experiment_logger


def set_logger(logger: ExperimentLogger):
    """Set the global experiment logger."""
    global _experiment_logger
    _experiment_logger = logger
