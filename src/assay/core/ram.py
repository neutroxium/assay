"""How much RAM assay may plan for: the host total, capped by container limits and by what is free right now.

    from assay.core.ram import ram_gb
    budget = 0.6 * ram_gb()

Order: ``ASSAY_RAM_GB`` (a number of GB) wins outright. Otherwise the host total (``sysconf`` on Linux / macOS,
``GlobalMemoryStatusEx`` on Windows, ``sysctl hw.memsize`` as a macOS fallback) is capped by a Linux cgroup v2
``memory.max`` or cgroup v1 ``memory.limit_in_bytes`` limit and by the memory available now (``MemAvailable`` in
``/proc/meminfo``, or Windows ``ullAvailPhys``), so a container or a loaded machine is not told it can hold a model it
cannot. 16 GB if nothing can be read.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

__all__ = ["ram_gb", "host_total_gb", "cgroup_limit_gb", "available_gb"]

_GB = 1e9
_UNLIMITED = 1 << 60  # cgroup v1 reports "no limit" as a huge page-aligned number


def _windows_mem() -> tuple[float, float] | None:
    """(total, available) bytes from ``GlobalMemoryStatusEx``, or None off Windows."""
    try:
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("pf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                        ("virt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]

        m = _Mem()
        m.len = ctypes.sizeof(_Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):  # type: ignore[attr-defined]
            return float(m.total), float(m.avail)
    except Exception:  # noqa: BLE001 - not Windows, or no ctypes
        pass
    return None


def host_total_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / _GB
    except (AttributeError, ValueError, OSError):  # Windows has no sysconf
        pass
    w = _windows_mem()
    if w:
        return w[0] / _GB
    try:  # macOS without SC_PHYS_PAGES
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            return int(out.stdout.strip()) / _GB
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def cgroup_limit_gb(root: str | Path = "/sys/fs/cgroup") -> float | None:
    """The container memory limit (cgroup v2 ``memory.max``, else v1 ``memory/memory.limit_in_bytes``), or None."""
    root = Path(root)
    for f in (root / "memory.max", root / "memory" / "memory.limit_in_bytes", root / "memory.limit_in_bytes"):
        try:
            s = f.read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if not s or s == "max":
            return None
        try:
            v = int(s)
        except ValueError:
            continue
        return None if v <= 0 or v >= _UNLIMITED else v / _GB
    return None


def available_gb(meminfo: str | Path = "/proc/meminfo") -> float | None:
    """Memory available now: ``MemAvailable`` on Linux, ``ullAvailPhys`` on Windows, else None."""
    try:
        for line in Path(meminfo).read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                return int(parts[1]) * 1024 / _GB  # kB
    except (OSError, UnicodeDecodeError, ValueError, IndexError):
        pass
    w = _windows_mem()
    return w[1] / _GB if w else None


def ram_gb(*, cgroup_root: str | Path = "/sys/fs/cgroup", meminfo: str | Path = "/proc/meminfo") -> float:
    """GB of RAM to plan for (see the module docstring); ``ASSAY_RAM_GB`` overrides everything."""
    env = os.environ.get("ASSAY_RAM_GB")
    if env:
        try:
            v = float(env)
            if v > 0:
                return v
        except ValueError:
            pass
    caps = [v for v in (host_total_gb(), cgroup_limit_gb(cgroup_root), available_gb(meminfo)) if v and v > 0]
    return min(caps) if caps else 16.0
