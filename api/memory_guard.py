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
FACE_RESOURCES = ("face_models", "face_recognition")  # the models; the performer database and its index
LOG_INTERVAL = 300.0  # how often to log what a pause is still waiting for

GIB = 1024 ** 3
_CGROUP = Path("/sys/fs/cgroup")

_paused = False
_in_use = 0  # units currently using the shared models
_own_before_unload: Optional[int] = None  # this process's own memory with the models loaded but idle, during a pause
_index_bytes = 0  # size of the loaded, memory-mapped performer index
_blocked_load = 0  # bytes a load refused by check_room() needs
_waiting_reason: Optional[str] = None
_next_log = 0.0


class NotEnoughMemory(Exception):
    """A load was refused; wait() returns once there is room for it."""


def _read_kb(path: str, key: str) -> int:
    """A "Key:  123 kB" line of a /proc file, in bytes."""
    match = re.search(rf"^{key}:\s+(\d+)", Path(path).read_text(), re.M)
    if not match:
        raise ValueError(f"{key} not in {path}")
    return int(match.group(1)) * 1024


def _available() -> Optional[tuple[int, int, str]]:
    """(available, total, which) bytes of the system or this container's memory limit,
    whichever is closer to running out. None if it can't be read.
    The performer index is file cache, which the kernel reports as available. It isn't: without
    it in RAM every search reads from disk, and the system can hang without ever killing anything."""
    try:
        total = _read_kb("/proc/meminfo", "MemTotal")
        available = max(0, _read_kb("/proc/meminfo", "MemAvailable") - _index_bytes)
    except (OSError, ValueError):
        return None
    try:
        limit = int((_CGROUP / "memory.max").read_text())  # ValueError: "max", no limit
        used = int((_CGROUP / "memory.current").read_text())
        stat = dict(line.split() for line in (_CGROUP / "memory.stat").read_text().splitlines())
        # File cache counts as used here, but the kernel drops it when memory runs short
        free = max(0, limit - used + int(stat["inactive_file"]) + int(stat["active_file"]) - _index_bytes)
        if free / limit < available / total:
            return free, limit, "container limit"
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        pass
    return available, total, "system"


def _own_bytes() -> int:
    try:
        return _read_kb("/proc/self/status", "RssAnon") + _index_bytes
    except (OSError, ValueError):
        return _index_bytes


def set_index_bytes(size: int) -> None:
    """Call when the performer index was loaded (its file size) or unloaded (0)."""
    global _index_bytes
    _index_bytes = size


def check_room(needed: int, what: str) -> None:
    """Call before loading something big, from any thread. If it doesn't fit, pauses
    face recognition until it does and raises NotEnoughMemory."""
    global _paused, _own_before_unload, _blocked_load, _waiting_reason, _next_log
    memory = _available() if MIN_FREE_PERCENT > 0 else None
    if memory is None:
        return
    available, total, source = memory
    if available - needed >= total * MIN_FREE_PERCENT / 100:
        return
    reason = (
        f"loading the {what} needs {needed / GIB:.1f} GiB, "
        f"only {available / GIB:.1f} of {total / GIB:.1f} GiB ({source}) is available"
    )
    _blocked_load = max(_blocked_load, needed)
    if not _paused:
        _own_before_unload = None
        _waiting_reason = reason
        _next_log = 0.0
        _paused = True
    logger.warning("Pausing face recognition: %s", reason)
    raise NotEnoughMemory(reason)


def _release_freed_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)  # glibc otherwise keeps much of it
    except (OSError, AttributeError):
        pass


def unload_if_unused(*names: str) -> bool:
    """Unload these resource groups unless a unit of work is using them. True if
    anything was unloaded. Event loop only, like in_use()."""
    if _in_use:
        return False
    from resource_manager import get_resource_manager
    mgr = get_resource_manager()
    loaded = [name for name in names if mgr.is_loaded(name)]
    for name in loaded:
        mgr.unload(name)
    if loaded:
        _release_freed_memory()
    return bool(loaded)


def is_paused() -> bool:
    return _paused


def waiting_reason() -> Optional[str]:
    """How much memory is available and how much is needed to continue; None if not paused."""
    return _waiting_reason if _paused else None


def check() -> None:
    """Update the paused state, and unload the models if paused and not in use.
    Runs on the event loop, like every in_use() block, so the two can't race."""
    global _paused, _own_before_unload, _blocked_load, _waiting_reason, _next_log
    memory = _available() if MIN_FREE_PERCENT > 0 else None
    if memory is None:
        _paused = False
        return
    available, total, source = memory
    amount = f"{available / GIB:.1f} of {total / GIB:.1f} GiB ({source}) is available"

    if not _paused:
        if 100 * available / total >= MIN_FREE_PERCENT:
            return
        _paused = True
        _own_before_unload = None
        _next_log = 0.0
        logger.warning(
            "Pausing face recognition: only %s, the limit is %g%% (MIN_FREE_MEMORY_PERCENT)", amount, MIN_FREE_PERCENT,
        )

    # What was freed by unloading is needed again on resume; without counting
    # it, resuming would run straight back into the limit.
    reload_bytes = max(0, _own_before_unload - _own_bytes()) if _own_before_unload is not None else 0
    reload_bytes += _blocked_load
    needed = total * (MIN_FREE_PERCENT + RESUME_MARGIN_PERCENT) / 100 + reload_bytes
    if available >= needed:
        _blocked_load = 0
        _paused = False
        logger.warning("%s: resuming face recognition", amount)
        return
    _waiting_reason = (
        f"{amount}, {needed / GIB:.1f} GiB is needed to continue"
        + (f" (including {reload_bytes / GIB:.1f} GiB to load the models or database)" if reload_bytes else "")
    )

    if not _in_use:
        from resource_manager import get_resource_manager
        mgr = get_resource_manager()
        loaded = any(mgr.is_loaded(name) for name in FACE_RESOURCES)
        if loaded or _own_before_unload is None:
            # Only now, with no unit running: its video frames are not part of what
            # must fit again. Also covers the models local_performer_sync drops itself.
            _release_freed_memory()
            _own_before_unload = _own_bytes()
            unload_if_unused(*FACE_RESOURCES)
            _next_log = 0.0
            return  # the next check knows what that freed

    if time.monotonic() >= _next_log:
        _next_log = time.monotonic() + LOG_INTERVAL
        logger.warning("Face recognition is paused: %s", _waiting_reason)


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
