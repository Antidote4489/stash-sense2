"""LocalPerformerSyncJob while memory_guard has paused face recognition."""
import asyncio
import gc
import json
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import memory_guard
from jobs.local_performer_sync_job import EMBED_WORKERS, FETCH_CONCURRENCY, LocalPerformerSyncJob
from local_performer_index import LocalPerformerIndex
from tests.test_local_performer_sync_job import _FakeStash, _make_context, _patch_http, _patch_load_image

COUNT = 30


class _Env:
    """Counts fetches and generators; pauses the guard during detection number `pause_at`."""

    def __init__(self, monkeypatch):
        self._monkeypatch = monkeypatch
        self.pause_at = None
        self.detections = 0
        self.fetches = 0
        self.created = 0
        self.alive = weakref.WeakSet()
        self.paused = threading.Event()

    def set_paused(self, value: bool) -> None:
        self._monkeypatch.setattr(memory_guard, "_paused", value)
        if value:
            self.paused.set()

    async def get(self, url, **kwargs):
        self.fetches += 1
        return SimpleNamespace(content=b"img", raise_for_status=lambda: None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    env = _Env(monkeypatch)
    env.paths = tmp_path / "local.usearch", tmp_path / "local_faces.json"

    class _Generator:
        def __init__(self):
            env.created += 1
            env.alive.add(self)

        def detect_faces(self, image, min_confidence):
            env.detections += 1  # serialized by GPU_COMPUTE_LOCK
            if env.detections == env.pause_at:
                env.set_paused(True)
            return [SimpleNamespace(bbox={"w": 100, "h": 100}, generator=self)]

        def get_embedding(self, face):
            return SimpleNamespace(embedding=np.ones(512, dtype=np.float32))

    module = "jobs.local_performer_sync_job"
    monkeypatch.setattr(f"{module}.FaceEmbeddingGenerator", _Generator)
    monkeypatch.setattr(f"{module}.DatabaseConfig", lambda data_dir: SimpleNamespace(
        local_embedding_index_path=env.paths[0], local_faces_json_path=env.paths[1],
    ))
    stash = _FakeStash({
        i: {"name": f"P{i}", "image_path": f"http://stash/performer/{i}/image"} for i in range(1, COUNT + 1)
    })
    monkeypatch.setattr(f"{module}.get_stash_client", lambda: stash)
    monkeypatch.setattr("main.refresh_local_performer_index", MagicMock(return_value=True), raising=False)
    monkeypatch.setattr(memory_guard, "_paused", False)
    with _patch_load_image(), _patch_http(get_side_effect=env.get):
        yield env


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def _generators_freed(env) -> bool:
    gc.collect()
    return not env.alive


async def test_pause_midway_frees_models_then_finishes(env):
    env.pause_at = 5
    ctx = _make_context()
    task = asyncio.create_task(LocalPerformerSyncJob().run(ctx))
    await _until(env.paused.is_set)
    await _until(lambda: _generators_freed(env))
    created, detections = env.created, env.detections
    assert detections <= env.pause_at + EMBED_WORKERS  # only units already begun finish

    await asyncio.sleep(0.7)  # longer than every poll interval
    assert not task.done()
    assert (env.created, env.detections) == (created, detections)

    env.set_paused(False)
    assert await asyncio.wait_for(task, 5) is None
    assert env.created > created
    assert len(LocalPerformerIndex(*env.paths)) == COUNT
    assert f"{COUNT} added, 0 updated, 0 removed" in ctx.set_result_summary.call_args[0][0]


async def test_idle_worker_frees_models_and_fetching_waits(env):
    """Pause while the workers have nothing queued: they must not sit on their models."""
    release = threading.Event()

    async def _get(url, **kwargs):
        response = await env.get(url)
        if not url.endswith("/performer/1/image"):
            await asyncio.to_thread(release.wait)
        return response

    with _patch_http(get_side_effect=_get):
        task = asyncio.create_task(LocalPerformerSyncJob().run(_make_context()))
        try:
            await _until(lambda: env.detections == 1 and env.fetches > FETCH_CONCURRENCY)
            env.set_paused(True)
            await _until(lambda: _generators_freed(env))
            fetches = env.fetches
        finally:
            release.set()
        await asyncio.sleep(0.7)
        assert env.fetches == fetches
        assert env.detections == 1

        env.set_paused(False)
        assert await asyncio.wait_for(task, 5) is None
    assert len(LocalPerformerIndex(*env.paths)) == COUNT


@pytest.mark.parametrize("pause_at", [None, 5], ids=["paused from the start", "paused midway"])
async def test_stop_while_paused_loses_nothing(env, pause_at):
    # Already indexed with an outdated cover: must survive being left unprocessed.
    index = LocalPerformerIndex(*env.paths)
    index.upsert(COUNT, "Old", None, "outdated", None, np.ones(512, dtype=np.float32))
    index.save()

    env.pause_at = pause_at
    if pause_at is None:
        env.set_paused(True)
    ctx = _make_context()
    task = asyncio.create_task(LocalPerformerSyncJob().run(ctx))
    await _until(env.paused.is_set)
    await asyncio.sleep(0.2)
    created = env.created

    ctx._stop_requested = True
    cursor = await asyncio.wait_for(task, 2)

    assert env.created == created
    if pause_at is None:
        assert created == env.fetches == 0
    position = json.loads(cursor)["position"]
    index = LocalPerformerIndex(*env.paths)
    assert COUNT in index
    # Position N belongs to performer N + 1: everything before the cursor is done, the one at it isn't.
    assert all(pid in index for pid in range(1, position + 1))
    assert position + 1 not in index or position + 1 == COUNT
    assert ctx.report_progress.call_args[0][0] == env.detections  # nothing unprocessed counted
    ctx.set_result_summary.assert_not_called()

    env.set_paused(False)
    env.pause_at = None
    ctx = _make_context()
    assert await asyncio.wait_for(LocalPerformerSyncJob().run(ctx, cursor=cursor), 5) is None
    index = LocalPerformerIndex(*env.paths)
    assert len(index) == COUNT
    assert index.get_image_hash(COUNT) != "outdated"
