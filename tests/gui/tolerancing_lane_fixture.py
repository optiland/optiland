"""The real tolerancing worker plus trivial test handlers.

The worker only runs handlers of ``optiland_gui``, so a module of that name is
registered in the worker process.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
import types

from optiland_gui.services import tolerancing_worker
from optiland_gui.services.job_records import check_cancelled

HANDLERS = "optiland_gui._tolerancing_test_handlers"


def echo(snapshot, parameters, progress, cancelled):
    progress("started", 0, 1)
    time.sleep(parameters.get("delay", 0))
    progress("done", 1, 1)
    return {"value": parameters.get("value"), "pid": os.getpid()}


def pool_and_hang(snapshot, parameters, progress, cancelled):
    """Start a child that would outlive the job, report it, then ignore cancel."""
    child = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(60,))
    child.start()
    progress("child", details={"child": child.pid, "worker": os.getpid()})
    time.sleep(60)
    check_cancelled(cancelled)


if __name__ == "__main__":
    module = types.ModuleType(HANDLERS)
    module.echo = echo
    module.pool_and_hang = pool_and_hang
    sys.modules[HANDLERS] = module
    # Spawned children unpickle ``time.sleep`` only, not this module's names.
    tolerancing_worker.main()
