"""Private persistent worker; stdout contains only framed job messages."""

from __future__ import annotations

import importlib
import logging
import pickle
import queue
import struct
import sys
import threading
import traceback
from contextlib import redirect_stdout

from optiland_gui.services.job_records import CalculationCancelled, check_cancelled

logger = logging.getLogger(__name__)

MAX_MESSAGE_BYTES = 256 * 1024 * 1024


def encode_message(message: dict) -> bytes:
    """Encode one internally generated message; never an external file format."""
    payload = pickle.dumps(message, protocol=5)
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("Calculation message exceeds the 256 MiB transfer limit.")
    return struct.pack("!I", len(payload)) + payload


def _progress_reporter(job_id, cancelled, send):
    """Create a cancellation-aware reporter for counts and plain job metadata."""

    def progress(
        stage: str,
        completed: int | None = None,
        total: int | None = None,
        *,
        details: dict | None = None,
    ) -> None:
        check_cancelled(cancelled)
        send(
            {
                "event": "progress",
                "job_id": job_id,
                "stage": stage,
                "completed": completed,
                "total": total,
                "details": details,
            }
        )

    return progress


def _read_exact(count: int) -> bytes:
    """Read exactly ``count`` bytes from stdin; raise EOFError if it closes."""
    parts = bytearray()
    while len(parts) < count:
        part = sys.stdin.buffer.read(count - len(parts))
        if not part:
            raise EOFError()
        parts.extend(part)
    return bytes(parts)


class _CommandReader:
    """Reads framed commands from stdin and owns the per-job cancellation events.

    Args:
        incoming: Receives each ``run`` command, then ``None`` at the end.
    """

    def __init__(self, incoming: queue.Queue) -> None:
        self._incoming = incoming
        self._cancellations: dict[int, threading.Event] = {}
        self._lock = threading.Lock()

    def start(self) -> None:
        """Read commands on a daemon thread."""
        threading.Thread(target=self._read_commands, daemon=True).start()

    def event(self, job_id: int) -> threading.Event:
        """Return the cancellation event of a queued job."""
        with self._lock:
            return self._cancellations[job_id]

    def release(self, job_id: int) -> None:
        """Forget the cancellation event of a finished job."""
        with self._lock:
            self._cancellations.pop(job_id, None)

    def _read_commands(self) -> None:
        try:
            while True:
                size = struct.unpack("!I", _read_exact(4))[0]
                if size > MAX_MESSAGE_BYTES:
                    raise ValueError("Calculation request is too large.")
                if not self._dispatch(pickle.loads(_read_exact(size))):
                    break
        finally:
            with self._lock:
                for event in self._cancellations.values():
                    event.set()
            self._incoming.put(None)

    def _dispatch(self, message: dict) -> bool:
        """Handle one command; return False once the worker should shut down."""
        command = message["command"]
        if command == "cancel":
            with self._lock:
                event = self._cancellations.get(message["job_id"])
                if event is not None:
                    event.set()
        elif command == "run":
            with self._lock:
                self._cancellations[message["job_id"]] = threading.Event()
            self._incoming.put(message)
        return command != "shutdown"


def _run_job(message: dict, cancelled: threading.Event, progress) -> dict:
    """Run one job's handler and return its ``succeeded`` result message."""
    check_cancelled(cancelled)
    module_name, function_name = message["handler"].split(":", 1)
    if not module_name.startswith("optiland_gui."):
        raise ValueError("Calculation handlers must belong to optiland_gui.")
    with redirect_stdout(sys.stderr):
        handler = getattr(importlib.import_module(module_name), function_name)
        result = handler(
            message["snapshot"], message["parameters"], progress, cancelled
        )
    check_cancelled(cancelled)
    return {
        "event": "result",
        "job_id": message["job_id"],
        "status": "succeeded",
        "data": result,
    }


def main() -> None:
    """Keep cancellation readable while numerical work occupies the main thread."""
    incoming: queue.Queue = queue.Queue()
    commands = _CommandReader(incoming)
    output = sys.stdout.buffer

    def send(message: dict) -> None:
        output.write(encode_message(message))
        output.flush()

    commands.start()
    send({"event": "ready"})
    while (message := incoming.get()) is not None:
        job_id = message["job_id"]
        cancelled = commands.event(job_id)

        progress = _progress_reporter(job_id, cancelled, send)

        try:
            send(_run_job(message, cancelled, progress))
        except CalculationCancelled:
            send({"event": "result", "job_id": job_id, "status": "cancelled"})
        except Exception:
            logger.debug("Job failed.", exc_info=True)
            send(
                {
                    "event": "result",
                    "job_id": job_id,
                    "status": "failed",
                    "error": traceback.format_exc(),
                }
            )
        finally:
            commands.release(job_id)


if __name__ == "__main__":
    main()
