"""Entry point of the tolerancing worker process.

The calculation worker loop, plus containment of the processes a handler
starts: killing this worker must not leave pool children running. On Windows
the process puts itself in a job object that kills every member when the
worker's handle to it closes, however the worker ends.
"""

from __future__ import annotations

import logging
import sys

from optiland_gui.services import calculation_worker

logger = logging.getLogger(__name__)

_job_handle: int | None = None


def contain_children() -> bool:
    """Tie the lifetime of future child processes to this process.

    Only implemented on Windows.

    Returns:
        True if the process is now in a kill-on-close job object.
    """
    global _job_handle
    if sys.platform != "win32":
        return False
    if _job_handle is not None:
        return True

    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return False
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
    extended_limit_information = 9
    if not (
        kernel32.SetInformationJobObject(
            job,
            extended_limit_information,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        )
        and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    ):
        kernel32.CloseHandle(job)
        return False
    _job_handle = job  # held open for the life of the process
    return True


def main() -> None:
    """Contain child processes, then serve jobs."""
    if sys.platform == "win32" and not contain_children():
        logger.warning("Could not create a job object for tolerancing workers.")
    calculation_worker.main()


if __name__ == "__main__":
    main()
