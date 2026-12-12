# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from contextlib import ExitStack
from threading import get_ident
from typing import Protocol


class LoggerProtocol(Protocol):
    def log(self, message: str): ...


class StdOutLogger(LoggerProtocol):
    def log(self, message: str):
        print(message)


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)

    def flush(self):
        for f in self.files:
            if hasattr(f, "flush"):
                f.flush()

    def isatty(self):
        # True if any of the files is a terminal
        return any(hasattr(f, "isatty") and f.isatty() for f in self.files)

    def close(self):
        for f in self.files:
            if hasattr(f, "close"):
                f.close()

    def fileno(self):
        for f in self.files:
            if hasattr(f, "fileno"):
                return f.fileno()
        raise OSError("No underlying file object with fileno")


class Logger(LoggerProtocol):
    def __init__(self, filename, mode="a"):
        self.file_handle = open(filename, mode)
        self.file_handle_stderr = open(filename.replace("run_log.", "run_log_stderr."), mode)
        self._owner_thread: int | None = None

    def __enter__(self):
        # Import after core state and the stop conditions that depend on it are initialized.
        from gepa.utils.stdio_capture import stream_manager

        with ExitStack() as stack:
            stack.callback(self.file_handle.close)
            stack.callback(self.file_handle_stderr.close)
            stdout, stderr = stream_manager.acquire()
            stack.callback(stream_manager.release)
            stack.enter_context(stdout.tee_to(self.file_handle))
            stack.enter_context(stderr.tee_to(self.file_handle_stderr))
            self._stack = stack.pop_all()
        self._owner_thread = get_ident()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stack.close()
        self._owner_thread = None

    def log(self, *args, **kwargs):
        print(*args, **kwargs)
        if self._owner_thread is None:
            print(*args, file=self.file_handle_stderr, **kwargs)
        elif self._owner_thread != get_ident() and kwargs.get("file") is None:
            # An explicit engine log call from a worker still belongs to this run.
            print(*args, **{**kwargs, "file": self.file_handle})
        self.file_handle.flush()
        self.file_handle_stderr.flush()
