# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Tests for ``gepa.utils.code_execution``."""

import builtins
import pickle
import subprocess
import tempfile
import threading
import time

import pytest

from gepa.utils import code_execution
from gepa.utils.code_execution import ExecutionMode, execute_code

ALL_MODES = [ExecutionMode.IN_PROCESS, ExecutionMode.SUBPROCESS]


@pytest.mark.parametrize("mode", ALL_MODES)
def test_basic_execution_and_stdio_capture(mode):
    """Both modes execute code, extract variables, and preserve stdout/stderr."""
    code = "import sys\nprint('hello stdout')\nprint('hello stderr', file=sys.stderr)\nanswer = 21 * 2\n"
    result = execute_code(code, mode=mode, global_vars={"extra": 1})

    assert result.success is True, result.error
    assert result.error == ""
    assert result.traceback == ""
    assert result.stdout.splitlines() == ["hello stdout"]
    assert result.stderr.splitlines() == ["hello stderr"]
    assert result.variables["answer"] == 42
    assert result.variables["extra"] == 1


@pytest.mark.parametrize("mode", ALL_MODES)
def test_entry_point_invocation_with_args_kwargs_and_return_value(mode):
    """Entry point execution supports positional args, keyword args, and return extraction."""
    code = "def compute(a, b, *, scale=1):\n    print(f'computing {a}, {b}, {scale}')\n    return (a + b) * scale\n"
    result = execute_code(
        code,
        mode=mode,
        entry_point="compute",
        entry_point_args=(3, 4),
        entry_point_kwargs={"scale": 6},
    )

    assert result.success is True, result.error
    assert result.error == ""
    assert result.variables["__return__"] == 42
    assert result.stdout.splitlines() == ["computing 3, 4, 6"]


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("return_expr,expected", [("None", None), ("0", 0), ("False", False)])
def test_entry_point_falsy_return_values_are_preserved(mode, return_expr, expected):
    """Falsy return values from an entry point are still stored in variables['__return__']."""
    result = execute_code(
        f"def solve():\n    return {return_expr}\n",
        mode=mode,
        entry_point="solve",
    )

    assert result.success is True, result.error
    assert "__return__" in result.variables
    assert result.variables["__return__"] is expected


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("entry_point", ["solve", ""])
def test_missing_entry_point_fails_consistently(mode, entry_point):
    """Specifying an entry point that is not defined must fail with a diagnostic error."""
    code = "print('ran module')\ndef wrong_function():\n    return 42\n"
    result = execute_code(code, mode=mode, entry_point=entry_point)

    assert result.success is False
    assert repr(entry_point) in result.error
    assert "not found" in result.error.lower()
    assert "__return__" not in result.variables
    assert result.stdout.splitlines() == ["ran module"]


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "definition,expected_type",
    [("solve = 42", "int"), ("solve = None", "NoneType")],
)
def test_non_callable_entry_point_fails_with_name_and_type(mode, definition, expected_type):
    """Specifying a non-callable entry point must fail and identify its name and type."""
    code = f"print('before check')\n{definition}\n"
    result = execute_code(code, mode=mode, entry_point="solve")

    assert result.success is False
    assert "'solve'" in result.error
    assert "not callable" in result.error.lower()
    assert expected_type in result.error
    assert "__return__" not in result.variables
    assert result.stdout.splitlines() == ["before check"]


@pytest.mark.parametrize("mode", ALL_MODES)
def test_user_code_runtime_exception_preserves_diagnostics_and_stdio(mode):
    """Top-level user exceptions report structured error info, traceback, and stdio."""
    code = (
        "import sys\n"
        "print('out before crash')\n"
        "print('err before crash', file=sys.stderr)\n"
        "raise ValueError('bad input')\n"
    )
    result = execute_code(code, mode=mode)

    assert result.success is False
    assert "ValueError" in result.error
    assert "bad input" in result.error
    assert "ValueError: bad input" in result.traceback
    assert result.stdout.splitlines() == ["out before crash"]
    assert result.stderr.splitlines() == ["err before crash"]


@pytest.mark.parametrize("mode", ALL_MODES)
def test_empty_message_exception_still_populates_error_and_side_info(mode):
    """Exceptions with empty str(e) (like bare assert False) still populate error and side_info."""
    result = execute_code("assert False", mode=mode)

    assert result.success is False
    assert result.error == "AssertionError"
    assert "AssertionError" in result.traceback
    side_info = result.to_side_info_dict()
    assert side_info["Error"] == "AssertionError"
    assert "Traceback" in side_info


@pytest.mark.parametrize("mode", ALL_MODES)
def test_entry_point_runtime_exception_is_reported(mode):
    """Exceptions raised inside the entry point function are reported with traceback and stdio."""
    code = (
        "import sys\n"
        "def solve(x):\n"
        "    print('inside solve')\n"
        "    print('warn inside solve', file=sys.stderr)\n"
        "    return 10 / x\n"
    )
    result = execute_code(code, mode=mode, entry_point="solve", entry_point_args=(0,))

    assert result.success is False
    assert "ZeroDivisionError" in result.error
    assert "ZeroDivisionError" in result.traceback
    assert "__return__" not in result.variables
    assert result.stdout.splitlines() == ["inside solve"]
    assert result.stderr.splitlines() == ["warn inside solve"]


@pytest.mark.parametrize("control_exc", [KeyboardInterrupt, SystemExit])
def test_in_process_does_not_swallow_control_flow_exceptions(control_exc):
    """Control-flow BaseExceptions must propagate out of in-process execution."""
    with pytest.raises(control_exc):
        execute_code(f"raise {control_exc.__name__}()", mode=ExecutionMode.IN_PROCESS)


def test_subprocess_cleans_up_temp_resources_after_success(tmp_path, monkeypatch):
    """Subprocess execution leaves no temporary directories or files behind on success."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    result = execute_code("x = 123", mode=ExecutionMode.SUBPROCESS)

    assert result.success is True, result.error
    assert result.variables["x"] == 123
    assert list(tmp_path.iterdir()) == []


def test_subprocess_input_serialization_failure_returns_error_and_cleans_up(tmp_path, monkeypatch):
    """Unpicklable subprocess inputs return a structured error and leave no temp files behind."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    result = execute_code(
        "x = 1",
        mode=ExecutionMode.SUBPROCESS,
        global_vars={"lock": threading.Lock()},
    )

    assert result.success is False
    assert "serialize subprocess inputs" in result.error.lower()
    assert "TypeError" in result.error
    assert result.traceback != ""
    assert list(tmp_path.iterdir()) == []


def test_subprocess_wrapper_write_failure_returns_error_and_cleans_up(tmp_path, monkeypatch):
    """Failure writing the wrapper script returns a structured error and cleans up temp dir."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    real_open = builtins.open

    def failing_open(file, mode="r", *args, **kwargs):
        if isinstance(file, str) and file.endswith("wrapper.py") and "w" in mode:
            raise OSError("simulated write failure")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing_open)

    result = execute_code("x = 1", mode=ExecutionMode.SUBPROCESS)

    assert result.success is False
    assert "wrapper script" in result.error.lower()
    assert "OSError" in result.error
    assert "simulated write failure" in result.error
    assert list(tmp_path.iterdir()) == []


def test_subprocess_startup_failure_returns_error_and_cleans_up(tmp_path, monkeypatch):
    """Subprocess Popen failure returns a structured error and leaves no temp files behind."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def failing_popen(*args, **kwargs):
        raise FileNotFoundError("python executable not found")

    monkeypatch.setattr(subprocess, "Popen", failing_popen)

    result = execute_code("x = 1", mode=ExecutionMode.SUBPROCESS)

    assert result.success is False
    assert "start subprocess" in result.error.lower()
    assert "FileNotFoundError" in result.error
    assert "python executable not found" in result.error
    assert list(tmp_path.iterdir()) == []


def test_subprocess_startup_keyboard_interrupt_propagates_and_cleans_up(tmp_path, monkeypatch):
    """KeyboardInterrupt during subprocess startup propagates while still cleaning temp resources."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def interrupted_popen(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(subprocess, "Popen", interrupted_popen)

    with pytest.raises(KeyboardInterrupt):
        execute_code("x = 1", mode=ExecutionMode.SUBPROCESS)

    assert list(tmp_path.iterdir()) == []


def test_subprocess_output_serialization_failure_is_reported_clearly(tmp_path, monkeypatch):
    """Unpicklable entry-point return values report output serialization failure, not EOFError."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    code = "import threading\ndef solve():\n    print('returning lock')\n    return threading.Lock()\n"

    result = execute_code(code, mode=ExecutionMode.SUBPROCESS, entry_point="solve")

    assert result.success is False
    assert "serialize subprocess results" in result.error.lower()
    assert "TypeError" in result.error
    assert "Ran out of input" not in result.error
    assert result.stdout.splitlines() == ["returning lock"]
    assert list(tmp_path.iterdir()) == []


def test_subprocess_corrupted_result_file_is_reported(tmp_path, monkeypatch):
    """Corrupted/unreadable result pickle reports a structured result-loading error."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(code_execution, "_USE_CLOUDPICKLE", False)

    def broken_load(_file):
        raise pickle.UnpicklingError("corrupted payload")

    monkeypatch.setattr(pickle, "load", broken_load)

    result = execute_code("x = 1", mode=ExecutionMode.SUBPROCESS)

    assert result.success is False
    assert "load subprocess results" in result.error.lower()
    assert "UnpicklingError" in result.error
    assert "corrupted payload" in result.error
    assert list(tmp_path.iterdir()) == []


def test_subprocess_non_dict_result_payload_is_reported(tmp_path, monkeypatch):
    """Non-dict result pickle payload returns a structured failure instead of AttributeError."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(code_execution, "_USE_CLOUDPICKLE", False)
    monkeypatch.setattr(pickle, "load", lambda _file: "unexpected-payload")

    result = execute_code("x = 1", mode=ExecutionMode.SUBPROCESS)

    assert result.success is False
    assert "load subprocess results" in result.error.lower()
    assert "str" in result.error
    assert list(tmp_path.iterdir()) == []


def test_subprocess_missing_result_file_reports_exit_code(tmp_path, monkeypatch):
    """Subprocess exiting before writing results reports failure with exit code and cleans up."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    result = execute_code("import os\nos._exit(3)", mode=ExecutionMode.SUBPROCESS)

    assert result.success is False
    assert "before writing results" in result.error.lower()
    assert "3" in result.error
    assert list(tmp_path.iterdir()) == []


def test_subprocess_timeout_is_reported_as_failure():
    """A subprocess that runs past the timeout is reported as a failed timeout.

    This path does not require psutil, so it always runs.
    """
    result = execute_code(
        "import time\ntime.sleep(30)",
        timeout=1.0,
        mode=ExecutionMode.SUBPROCESS,
        kill_child_processes=False,
    )

    assert result.success is False
    assert "Timeout" in result.error


def test_subprocess_timeout_kills_spawned_grandchildren(tmp_path):
    """Regression: descendants spawned by the user code must be killed on timeout.

    Previously the subprocess was killed and reaped (``process.kill()`` +
    ``process.wait()``) *before* its children were enumerated. Once reaped, the
    subprocess PID no longer resolves to a live process, so
    ``psutil.Process(pid).children()`` found nothing to kill and the grandchildren
    leaked. Descendants are now captured before the parent is reaped.
    """
    psutil = pytest.importorskip("psutil")

    marker = tmp_path / "grandchild.pid"
    code = f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
with open({str(marker)!r}, "w") as f:
    f.write(str(child.pid))
    f.flush()
time.sleep(120)
"""

    result = execute_code(
        code,
        timeout=5.0,
        mode=ExecutionMode.SUBPROCESS,
        kill_child_processes=True,
    )

    assert result.success is False
    assert "Timeout" in result.error

    # The user code records the grandchild PID before hanging.
    for _ in range(60):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.05)
    assert marker.exists() and marker.read_text().strip(), "grandchild PID was never recorded"
    grandchild_pid = int(marker.read_text().strip())

    def _still_running(pid: int) -> bool:
        if not psutil.pid_exists(pid):
            return False
        try:
            proc = psutil.Process(pid)
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    # Allow a brief moment for the kill to take effect.
    deadline = time.time() + 10.0
    while time.time() < deadline and _still_running(grandchild_pid):
        time.sleep(0.1)

    running = _still_running(grandchild_pid)
    if running:
        # Don't leak the process if the assertion below fails.
        try:
            psutil.Process(grandchild_pid).kill()
        except psutil.NoSuchProcess:
            pass

    assert not running, "grandchild process outlived the subprocess timeout kill"
