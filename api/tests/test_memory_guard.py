"""Face recognition pauses and unloads its models when RAM runs out, then resumes."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import memory_guard as guard
import resource_manager

GB = 1024 ** 3


@pytest.fixture
def system(monkeypatch):
    """A 100GB system whose loaded models use 3GB of this process's memory."""
    class System:
        free = 50.0
        loaded = True
        frames = 0  # GB used by the unit being processed

        def is_loaded(self, name):
            return self.loaded and name == "face_models"

        def unload(self, name):
            self.loaded = False
            self.free += 3

    system = System()
    monkeypatch.setattr(guard, "_paused", False)
    monkeypatch.setattr(guard, "_in_use", 0)
    monkeypatch.setattr(guard, "_waiting_reason", None)
    monkeypatch.setattr(guard, "_blocked_load", 0)
    monkeypatch.setattr(guard, "MIN_FREE_PERCENT", 5.0)
    monkeypatch.setattr(guard, "_available", lambda: (int(system.free * GB), 100 * GB, "system"))
    monkeypatch.setattr(guard, "_own_bytes", lambda: (system.frames + (4 if system.loaded else 1)) * GB)
    monkeypatch.setattr(resource_manager, "get_resource_manager", lambda: system)
    return system


def test_pauses_and_unloads_below_the_limit_only(system):
    system.free = 5.0
    guard.check()
    assert system.loaded and not guard.is_paused()
    system.free = 4.9
    guard.check()
    assert not system.loaded and guard.is_paused()


def test_resumes_only_with_room_to_load_the_models_again(system):
    system.free = 4.5
    guard.check()
    guard.check()  # 7.5% free, but only because the models are gone
    assert guard.is_paused()
    system.free = 9.9
    guard.check()
    assert guard.is_paused()
    system.free = 10.0
    guard.check()
    assert not guard.is_paused()


def test_models_stay_until_the_current_unit_is_done(system):
    system.free = 1.0
    with guard.in_use():
        guard.check()
        assert guard.is_paused() and system.loaded
    guard.check()
    assert not system.loaded


def test_memory_of_the_finished_unit_is_not_needed_to_resume(system):
    system.free, system.frames = 1.0, 6
    with guard.in_use():
        guard.check()
    system.free, system.frames = 6.9, 0
    guard.check()
    assert not system.loaded and guard.is_paused()
    guard.check()  # 9.9% free, 10% needed
    assert guard.is_paused()
    system.free = 10.0
    guard.check()
    assert not guard.is_paused()


def test_says_how_much_memory_it_waits_for(system, caplog):
    assert guard.waiting_reason() is None
    system.free = 4.5
    guard.check()
    assert "4.5 of 100.0 GiB" in caplog.text and "system" in caplog.text
    guard.check()
    assert "7.5 of 100.0 GiB" in guard.waiting_reason() and "10.0 GiB" in guard.waiting_reason()
    assert guard.waiting_reason() in caplog.text
    caplog.clear()
    guard.check()
    assert not caplog.text  # not every 2 seconds
    system.free = 50.0
    guard.check()
    assert guard.waiting_reason() is None and "resuming" in caplog.text


def test_zero_turns_it_off(system, monkeypatch):
    monkeypatch.setattr(guard, "MIN_FREE_PERCENT", 0)
    system.free = 0.1
    guard.check()
    assert not guard.is_paused() and system.loaded


def test_container_limit_counts_file_cache_as_free(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "_CGROUP", tmp_path)
    monkeypatch.setattr(guard, "_read_kb", lambda path, key: {"MemTotal": 100 * GB, "MemAvailable": 50 * GB}[key])
    assert guard._available() == (50 * GB, 100 * GB, "system")  # not in a container
    (tmp_path / "memory.max").write_text("max\n")
    assert guard._available() == (50 * GB, 100 * GB, "system")
    (tmp_path / "memory.max").write_text(f"{4 * GB}\n")
    (tmp_path / "memory.current").write_text(f"{3 * GB}\n")
    (tmp_path / "memory.stat").write_text(f"anon {2 * GB}\ninactive_file {GB // 2}\nactive_file {GB // 4}\n")
    assert guard._available() == (GB + GB // 2 + GB // 4, 4 * GB, "container limit")


def test_performer_index_does_not_count_as_available(monkeypatch):
    monkeypatch.setattr(guard, "_CGROUP", guard.Path("/nonexistent"))
    monkeypatch.setattr(guard, "_read_kb", lambda path, key: {"MemTotal": 6 * GB, "MemAvailable": 2 * GB}[key])
    monkeypatch.setattr(guard, "_index_bytes", GB)
    assert guard._available()[0] == GB
    monkeypatch.setattr(guard, "_index_bytes", 3 * GB)
    assert guard._available()[0] == 0


def test_a_load_that_does_not_fit_waits_for_room(system):
    system.loaded, system.free = False, 14.9
    with pytest.raises(guard.NotEnoughMemory, match="database needs 10.0 GiB"):
        guard.check_room(10 * GB, "database")
    assert guard.is_paused()
    system.free = 16.9  # 10 to load, 5 to keep free, 2 margin
    guard.check()
    guard.check()
    assert guard.is_paused() and "17.0 GiB" in guard.waiting_reason()
    system.free = 17.0
    guard.check()
    assert not guard.is_paused()
    guard.check_room(10 * GB, "database")
    system.free = 5.0
    guard.check()
    assert not guard.is_paused()  # nothing left over from the refused load


def test_background_work_waits_again_when_a_load_does_not_fit(monkeypatch):
    pytest.importorskip("usearch")
    pytest.importorskip("cv2")
    from fastapi import HTTPException
    import identification_router as router

    monkeypatch.setattr(guard, "_paused", False)
    calls = []

    async def load():
        calls.append(1)
        if len(calls) == 1:
            guard._paused = True
            asyncio.get_running_loop().call_later(0.05, setattr, guard, "_paused", False)
            raise HTTPException(503)

    assert asyncio.run(router.load_when_memory_allows(load)) and len(calls) == 2

    async def broken():
        raise HTTPException(503)

    with pytest.raises(HTTPException):
        asyncio.run(router.load_when_memory_allows(broken))


def test_loading_the_database_is_refused_before_anything_is_read(system, monkeypatch, tmp_path):
    pytest.importorskip("usearch")
    pytest.importorskip("cv2")
    import main
    from config import DatabaseConfig

    config = DatabaseConfig(data_dir=tmp_path)
    config.embedding_index_path.write_bytes(b"x" * 1000)
    config.faces_json_path.write_bytes(b"x" * 100)
    recognizer = MagicMock()
    monkeypatch.setattr(main, "FaceRecognizer", recognizer)
    seen = []
    monkeypatch.setattr(guard, "check_room", lambda needed, what: seen.append(needed) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        main._load_face_recognition(tmp_path)
    assert seen == [1400]
    recognizer.assert_not_called()


async def _until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("height", [1080, 2160])  # one by one, and in decode batches
def test_batch_waits_for_memory_and_can_be_stopped(monkeypatch, height):
    pytest.importorskip("usearch")
    pytest.importorskip("cv2")
    import identification_router as router
    from scene_batch_orchestrator import SceneBatchSpec, identify_scenes_batched

    monkeypatch.setattr(guard, "_paused", True)
    specs = [SceneBatchSpec(str(i), 100, height, None) for i in range(5)]
    done, marked, stop = [], [], []

    async def compute(*args, **kwargs):
        assert guard._in_use == 1
        return "result"

    async def mark(scene_id):
        marked.append(scene_id)

    async def run():
        async for scene_id, result in identify_scenes_batched(specs, lambda: bool(stop), None, mark):
            assert result == "result"
            done.append(scene_id)
            if len(done) == 2:
                guard._paused = True

    async def scenario():
        task = asyncio.create_task(run())
        await asyncio.sleep(0.05)
        assert not done and not marked
        guard._paused = False
        await _until(lambda: len(done) == 2)
        await asyncio.sleep(0.05)
        assert guard._in_use == 0
        stop.append(1)
        await asyncio.wait_for(task, 5)

    with patch.object(router, "_identify_scene_impl", compute), \
         patch.object(router, "_prepare_scene_identify", AsyncMock(return_value=MagicMock())), \
         patch.object(router, "_extract_scene_frames", AsyncMock()), \
         patch.object(router, "_identify_scene_compute", compute):
        asyncio.run(scenario())
    assert done == marked == ["0", "1"]  # none left marked as started but unfinished


def test_requests_are_refused_while_paused_and_hold_the_models(monkeypatch):
    pytest.importorskip("usearch")
    pytest.importorskip("cv2")
    from fastapi import Depends, FastAPI
    from fastapi.testclient import TestClient
    import identification_router as router

    app = FastAPI()

    @app.get("/x")
    async def x(_=Depends(router._models_for_request)):
        return guard._in_use

    client = TestClient(app)
    with patch.object(router, "require_db_available", AsyncMock()) as load:
        monkeypatch.setattr(guard, "_paused", True)
        response = client.get("/x")
        assert response.status_code == 503 and "memory" in response.json()["detail"]
        load.assert_not_called()
        monkeypatch.setattr(guard, "_paused", False)
        assert client.get("/x").json() == 1
        assert guard._in_use == 0
