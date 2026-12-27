"""Pauses face recognition and unloads its models while the system is almost out of RAM.

monitor() is the only place that decides (every CHECK_INTERVAL seconds). Work is
split into units (one image, one scene, one performer): a unit that already began
is finished, the next one waits in wait()/wait_blocking() until memory recovers.
"""
from __future__ import annotations

import asyncio
import ctypes
import gc
import logging
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Pause below this much available RAM; 0 turns the guard off.
MIN_FREE_PERCENT = float(os.environ.get("MIN_FREE_MEMORY_PERCENT", "5"))
# Resume only if this much more would still be free after loading the models again.
RESUME_MARGIN_PERCENT = 2.0
CHECK_INTERVAL = 2.0

_CGROUP = Path("/sys/fs/cgroup")

_paused = False
_in_use = 0  # units currently using the shared models
_peak_own_bytes = 0  # this process's own memory with the models loaded, during a pause


def _read_kb(path: str, key: str) -> int:
    """A "Key:  123 kB" line of a /proc file, in bytes."""
    match = re.search(rf"^{key}:\s+(\d+)", Path(path).read_text(), re.M)
    if not match:
        raise ValueError(f"{key} not in {path}")
    return int(match.group(1)) * 1024


def _available() -> Optional[tuple[int, int]]:
    """(available, total) bytes of the system or this container's memory limit,
    whichever is closer to running out. None if it can't be read."""
    try:
        total = _read_kb("/proc/meminfo", "MemTotal")
        available = _read_kb("/proc/meminfo", "MemAvailable")
    except (OSError, ValueError):
        return None
    try:
        limit = int((_CGROUP / "memory.max").read_text())  # ValueError: "max", no limit
        used = int((_CGROUP / "memory.current").read_text())
        stat = dict(line.split() for line in (_CGROUP / "memory.stat").read_text().splitlines())
        # File cache counts as used here, but the kernel drops it when memory runs short
        free = limit - used + int(stat["inactive_file"]) + int(stat["active_file"])
        if free / limit < available / total:
            return free, limit
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        pass
    return available, total


def _own_bytes() -> int:
    try:
        return _read_kb("/proc/self/status", "RssAnon")
    except (OSError, ValueError):
        return 0


def _release_freed_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)  # glibc otherwise keeps much of it
    except (OSError, AttributeError):
        pass


def is_paused() -> bool:
    return _paused


def check() -> None:
    """Update the paused state, and unload the models if paused and not in use.
    Runs on the event loop, like every in_use() block, so the two can't race."""
    global _paused, _peak_own_bytes
    memory = _available() if MIN_FREE_PERCENT > 0 else None
    if memory is None:
        _paused = False
        return
    available, total = memory
    percent = 100 * available / total

    if not _paused:
        if percent >= MIN_FREE_PERCENT:
            return
        _paused = True
        _peak_own_bytes = 0
        logger.warning("Only %.1f%% of memory is free: pausing face recognition", percent)

    own = _own_bytes()
    _peak_own_bytes = max(_peak_own_bytes, own)
    # What was freed by unloading is needed again on resume; without subtracting
    # it, resuming would run straight back into the limit.
    after_reload = 100 * (available - (_peak_own_bytes - own)) / total
    if after_reload >= MIN_FREE_PERCENT + RESUME_MARGIN_PERCENT:
        _paused = False
        logger.warning("%.1f%% of memory is free: resuming face recognition", percent)
        return

    if not _in_use:
        from resource_manager import get_resource_manager
        mgr = get_resource_manager()
        if mgr.is_loaded("face_recognition"):
            mgr.unload("face_recognition")
            _release_freed_memory()


async def monitor() -> None:
    while True:
        try:
            check()
        except Exception:
            logger.exception("Memory check failed")
        await asyncio.sleep(CHECK_INTERVAL)


@contextmanager
def in_use():
    """Keeps the shared models loaded for one unit of work. Event loop only; never
    call wait() inside, the models could then not be unloaded."""
    global _in_use
    _in_use += 1
    try:
        yield
    finally:
        _in_use -= 1


async def wait(should_stop: Optional[Callable[[], bool]] = None) -> bool:
    """Call before each unit. Returns once memory is fine: True to go on, False if
    should_stop() became true while paused."""
    while _paused:
        if should_stop and should_stop():
            return False
        await asyncio.sleep(0.5)
    return True


def wait_blocking(should_stop: Callable[[], bool]) -> bool:
    """wait() for worker threads. Drop your own models before calling it, see is_paused()."""
    _release_freed_memory()
    while _paused:
        if should_stop():
            return False
        time.sleep(0.5)
    return True
