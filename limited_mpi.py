import ctypes as ct
from ctypes import wintypes as wt
import os
import runpy
from pathlib import Path

class BasicLimit(ct.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ct.c_int64),
        ("PerJobUserTimeLimit", ct.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ct.c_size_t),
        ("MaximumWorkingSetSize", ct.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ct.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]

class IoCounters(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount",
        "OtherOperationCount", "ReadTransferCount",
        "WriteTransferCount", "OtherTransferCount"
    )]

class ExtendedLimit(ct.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimit),
        ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", ct.c_size_t),
        ("JobMemoryLimit", ct.c_size_t),
        ("PeakProcessMemoryUsed", ct.c_size_t),
        ("PeakJobMemoryUsed", ct.c_size_t),
    ]

kernel = ct.WinDLL("kernel32", use_last_error=True)

kernel.CreateJobObjectW.argtypes = [ct.c_void_p, wt.LPCWSTR]
kernel.CreateJobObjectW.restype = wt.HANDLE

kernel.SetInformationJobObject.argtypes = [
    wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD
]
kernel.SetInformationJobObject.restype = wt.BOOL

kernel.GetCurrentProcess.restype = wt.HANDLE

kernel.AssignProcessToJobObject.argtypes = [
    wt.HANDLE, wt.HANDLE
]
kernel.AssignProcessToJobObject.restype = wt.BOOL

job = kernel.CreateJobObjectW(
    None, None
)

if not job:
    raise ct.WinError(ct.get_last_error())

limits = ExtendedLimit()
limits.BasicLimitInformation.LimitFlags = 0x200
limits.JobMemoryLimit = 6 * 1024**3

if not kernel.SetInformationJobObject(
    job, 9, ct.byref(limits), ct.sizeof(limits)
):
    raise ct.WinError(ct.get_last_error())

if not kernel.AssignProcessToJobObject(
    job, kernel.GetCurrentProcess()
):
    raise ct.WinError(ct.get_last_error())

runpy.run_path(
    str(Path(__file__).resolve().with_name("main.py")),
    run_name="__main__"
)

