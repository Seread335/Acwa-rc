"""Portable process high-water resident memory; KiB, or None if unsupported."""
import sys

def peak_kib():
    if sys.platform.startswith('linux') or sys.platform=='darwin':
        try:
            import resource
            value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(value/1024) if sys.platform=='darwin' else int(value)
        except (ImportError,OSError,AttributeError):
            return None
    if sys.platform=='win32':
        # Windows PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize is expressed in bytes.
        # https://learn.microsoft.com/windows/win32/api/psapi/ns-psapi-process_memory_counters
        try:
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
                    (name,ctypes.c_size_t) for name in (
                        'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage',
                        'QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
                        'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.GetCurrentProcess.argtypes=[]
            kernel.GetCurrentProcess.restype=wintypes.HANDLE
            psapi=ctypes.WinDLL('psapi',use_last_error=True)
            get=psapi.GetProcessMemoryInfo
            get.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
            get.restype=wintypes.BOOL
            counters=Counters();counters.cb=ctypes.sizeof(counters)
            if get(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
                return int(counters.PeakWorkingSetSize//1024)
        except (OSError,AttributeError,ImportError):
            pass
    return None
