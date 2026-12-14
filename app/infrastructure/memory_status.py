"""Best-effort system counters for Windows allocation failures."""

import ctypes
import sys


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


def memory_status():
    if sys.platform != "win32":
        return "unavailable"
    try:
        info = _PerformanceInformation()
        info.cb = ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            size = info.PageSize
            return (
                f"available_ram_bytes={info.PhysicalAvailable * size} "
                f"commit_bytes={info.CommitTotal * size} "
                f"commit_limit_bytes={info.CommitLimit * size} "
                f"system_processes={info.ProcessCount}"
            )
    except (OSError, AttributeError, MemoryError):
        pass
    return "unavailable"
