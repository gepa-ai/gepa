import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import gepa
from gepa.core.adapter import EvaluationBatch
from gepa.gepa_launcher import EvaluatorWrapper
from gepa.logging.logger import Logger


def test_overlapping_optimizations_keep_distinct_run_logs(tmp_path, capsys):
    first_inside = threading.Event()
    second_inside = threading.Event()
    first_exited = threading.Event()

    class Adapter:
        def __init__(self, name, ready, wait_for):
            self.name = name
            self.ready = ready
            self.wait_for = wait_for

        def evaluate(self, batch, candidate, capture_traces=False):
            self.ready.set()
            assert self.wait_for.wait(timeout=10)
            print(f"{self.name} evaluator stdout")
            print(f"{self.name} evaluator stderr", file=sys.stderr)
            return EvaluationBatch(outputs=[self.name], scores=[0.5])

        def propose_new_texts(self, *args, **kwargs):
            raise AssertionError("The run's budget only permits evaluating the seed")

    def optimize(name, ready, wait_for):
        try:
            return gepa.optimize(
                seed_candidate={"prompt": "seed"},
                trainset=["train"],
                valset=["validation"],
                adapter=Adapter(name, ready, wait_for),
                run_dir=str(tmp_path / name),
                max_metric_calls=1,
                display_progress_bar=False,
                raise_on_exception=True,
                use_cloudpickle=False,
            )
        finally:
            if name == "first":
                first_exited.set()

    original_stdout, original_stderr = sys.stdout, sys.stderr
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(optimize, "first", first_inside, second_inside)
            assert first_inside.wait(timeout=10)
            second = pool.submit(optimize, "second", second_inside, first_exited)
            assert first.result(timeout=10).best_score == 0.5
            assert second.result(timeout=10).best_score == 0.5
        print("caller stdout after both runs")
        print("caller stderr after both runs", file=sys.stderr)
    finally:
        # Keep pytest's capture usable even when the bug leaves a closed tee.
        sys.stdout, sys.stderr = original_stdout, original_stderr

    captured = capsys.readouterr()
    assert "caller stdout after both runs" in captured.out
    assert "caller stderr after both runs" in captured.err
    for name, other_name in (("first", "second"), ("second", "first")):
        stdout = (tmp_path / name / "run_log.txt").read_text(encoding="utf-8")
        stderr = (tmp_path / name / "run_log_stderr.txt").read_text(encoding="utf-8")
        assert f"{name} evaluator stdout" in stdout
        assert f"{name} evaluator stderr" in stderr
        assert f"{other_name} evaluator stdout" not in stdout
        assert f"{other_name} evaluator stderr" not in stderr


def test_run_logger_preserves_worker_logs_and_scoped_evaluator_capture(tmp_path, capsys):
    def evaluate(candidate):
        print("captured evaluator stdout")
        print("captured evaluator stderr", file=sys.stderr)
        return 0.5

    run_log = tmp_path / "run_log.txt"
    with Logger(str(run_log)) as logger:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(logger.log, "engine worker log").result(timeout=10)
        wrapped = EvaluatorWrapper(evaluate, single_instance_mode=True, capture_stdio=True)
        _, _, side_info = wrapped({"prompt": "seed"})
        print("owner log after capture")

    assert side_info["stdout"].strip() == "captured evaluator stdout"
    assert side_info["stderr"].strip() == "captured evaluator stderr"
    captured = capsys.readouterr()
    assert "captured evaluator" not in captured.out + captured.err
    assert "engine worker log" in captured.out
    stdout = run_log.read_text(encoding="utf-8")
    assert stdout.splitlines() == ["engine worker log", "owner log after capture"]
    assert (tmp_path / "run_log_stderr.txt").read_text(encoding="utf-8") == ""
