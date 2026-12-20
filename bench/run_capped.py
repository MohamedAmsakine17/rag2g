"""Run a command under a HARD memory cap (Windows Job Object), e.g. 2048 MB.

The job limits *committed private memory* per process: any allocation past the cap fails,
so a run that completes proves the workload fits. (Linux equivalent: docker --memory=2g.)

usage: python bench/run_capped.py 2048 -- python bench/ingest_corpus.py docintel
"""
import ctypes
import subprocess
import sys
import time
from ctypes import wintypes

JobObjectExtendedLimitInformation = 9
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                  "OtherOperationCount", "ReadTransferCount",
                                                  "WriteTransferCount", "OtherTransferCount")]


class BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class EXTENDED(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def main():
    cap_mb = int(sys.argv[1])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    info.ProcessMemoryLimit = cap_mb * 2**20
    if not k32.SetInformationJobObject(wintypes.HANDLE(job), JobObjectExtendedLimitInformation,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error())
    p = subprocess.Popen(cmd)
    if not k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(p._handle))):
        raise OSError(ctypes.get_last_error())
    t = time.time()
    rc = p.wait()
    k32.QueryInformationJobObject(wintypes.HANDLE(job), JobObjectExtendedLimitInformation,
                                  ctypes.byref(info), ctypes.sizeof(info), None)
    print(f"\n[run_capped] cap={cap_mb}MB exit={rc} time={time.time() - t:.0f}s "
          f"peak committed memory={info.PeakProcessMemoryUsed / 2**20:.0f}MB")
    sys.exit(rc)


if __name__ == "__main__":
    main()
