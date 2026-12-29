"""Gallery Face Recommendations: the background scan and acting on its results."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

pytest.importorskip("usearch")
pytest.importorskip("cv2")

import identification_router as ident
import recommendations_router as rr
from analyzers.gallery_face_match import GalleryFaceMatchAnalyzer
from jobs.analysis_jobs import AnalysisJob, FULL_RUN_CURSOR, RESUME_CURSOR
from recommendations_db import RecommendationsDB


@pytest.fixture
def db(tmp_path):
    return RecommendationsDB(str(tmp_path / "test.db"))


def _gallery(gid, images=5):
    return {"id": str(gid), "title": "", "image_count": images, "files": [{"path": f"/g/set{gid}.zip"}], "folder": None}


def _performer(n, **kw):
    return ident.GalleryPerformerResult(**{
        "performer_id": f"uuid{n}", "universal_id": f"stashdb.org:uuid{n}", "endpoint": "stashdb.org",
        "name": f"P{n}", "best_distance": 0.2, "avg_distance": 0.3, "confidence": 0.8,
        "image_count": 2, "image_ids": ["1", "2"], **kw,
    })


def _result(gid, performers=(), incomplete=False):
    return ident.GalleryIdentifyResponse(
        gallery_id=str(gid), total_images=5, images_processed=5, faces_detected=3,
        performers=list(performers), incomplete=incomplete,
    )


async def _scan(db, galleries, results, incremental=True, stop_after=None):
    """results: gallery id -> response or exception. Returns (AnalysisResult, scanned gallery ids)."""
    stash = MagicMock()
    stash.get_galleries_without_performers = AsyncMock(return_value=(galleries, len(galleries)))
    analyzer = GalleryFaceMatchAnalyzer(stash, db)
    calls = []

    async def identify(request, should_stop, on_image, before_search):
        calls.append(request.gallery_id)
        if stop_after == len(calls):
            analyzer.request_stop()
            return _result(request.gallery_id, incomplete=True)
        r = results[request.gallery_id]
        if isinstance(r, Exception):
            raise r
        await before_search()
        return r

    with patch.object(ident, "_require_database", AsyncMock()), \
         patch("memory_guard.unload_if_unused"), \
         patch.object(ident, "identify_gallery_images", identify):
        return await analyzer.run(incremental), calls


def _recs(db, status="pending"):
    return db.get_recommendations(status=status, type="gallery_face_match")


async def test_finished_galleries_are_skipped_until_image_count_changes(db):
    results = {"1": _result(1, [_performer(1)]), "2": _result(2)}
    result, calls = await _scan(db, [_gallery(1), _gallery(2), _gallery(3, images=0)], results)
    assert calls == ["1", "2"]
    assert result.recommendations_created == 1
    assert _recs(db)[0].details["gallery_title"] == "set1.zip"

    _, calls = await _scan(db, [_gallery(1), _gallery(2)], results)
    assert calls == []
    _, calls = await _scan(db, [_gallery(1), _gallery(2, images=6)], results)
    assert calls == ["2"]
    _, calls = await _scan(db, [_gallery(1), _gallery(2)], results, incremental=False)
    assert calls == ["1", "2"]
    assert len(_recs(db)) == 1


async def test_failed_and_incomplete_galleries_are_retried(db):
    galleries = [_gallery(1), _gallery(2), _gallery(3)]
    results = {"1": RuntimeError("boom"), "2": _result(2, [_performer(1)], incomplete=True), "3": _result(3)}
    result, calls = await _scan(db, galleries, results)
    assert calls == ["1", "2", "3"]
    assert "2 failed" in result.summary
    assert len(_recs(db)) == 1  # partial results are still shown
    _, calls = await _scan(db, galleries, results)
    assert calls == ["1", "2"]


async def test_stop_keeps_finished_galleries_and_resumes(db):
    galleries = [_gallery(1), _gallery(2), _gallery(3)]
    results = {str(i): _result(i, [_performer(i)]) for i in (1, 2, 3)}
    result, _ = await _scan(db, galleries, results, stop_after=2)
    assert result.interrupted and len(_recs(db)) == 1
    _, calls = await _scan(db, galleries, results)
    assert calls == ["2", "3"]


async def test_models_and_database_are_never_needed_together(db, monkeypatch):
    """Each round finds all faces first, then unloads the models, then searches the database."""
    import analyzers.gallery_face_match as module
    log, clock = [], [0]
    monkeypatch.setattr(module, "ROUND_SECONDS", 2)
    monkeypatch.setattr(module, "time", MagicMock(monotonic=lambda: clock[0]))
    monkeypatch.setattr("memory_guard.unload_if_unused", lambda name: log.append(f"unload {name}"))

    async def identify(request, should_stop, on_image, before_search):
        clock[0] += 1
        log.append(f"detect {request.gallery_id}")
        await before_search()
        log.append(f"search {request.gallery_id}")
        return _result(request.gallery_id, [_performer(1)])

    stash = MagicMock()
    stash.get_galleries_without_performers = AsyncMock(return_value=([_gallery(i) for i in (1, 2, 3)], 3))
    with patch.object(ident, "_require_database", AsyncMock()), patch.object(ident, "identify_gallery_images", identify):
        result = await GalleryFaceMatchAnalyzer(stash, db).run()
    assert log == [
        "unload face_recognition", "detect 1", "detect 2", "unload face_models", "search 1", "search 2",
        "unload face_recognition", "detect 3", "unload face_models", "search 3",
    ]
    assert not result.interrupted and len(_recs(db)) == 3


async def test_results_for_galleries_tagged_or_deleted_meanwhile_are_dropped(db):
    await _scan(db, [_gallery(1)], {"1": _result(1, [_performer(1)])})
    await _scan(db, [], {})
    assert _recs(db) == []


async def test_dismissed_gallery_is_not_scanned_and_resolved_one_can_return(db):
    galleries = [_gallery(1), _gallery(2)]
    results = {"1": _result(1, [_performer(1)]), "2": _result(2, [_performer(2)])}
    await _scan(db, galleries, results)
    by_gallery = {r.target_id: r.id for r in _recs(db)}
    db.dismiss_recommendation(by_gallery["1"])
    db.resolve_recommendation(by_gallery["2"], action="accepted")
    _, calls = await _scan(db, galleries, results, incremental=False)
    assert calls == ["2"]
    assert [r.target_id for r in _recs(db)] == ["2"]


async def test_restarted_full_rescan_resumes_instead_of_starting_over(db):
    job_id = db.submit_job("gallery_face_match", priority=100, triggered_by="user", cursor=FULL_RUN_CURSOR)
    context = MagicMock(job_id=job_id)
    context.is_stop_requested.return_value = False
    context.is_user_cancelled.return_value = False
    context.report_progress = AsyncMock()
    run = AsyncMock(return_value=MagicMock(
        items_processed=1, recommendations_created=0, recommendations_updated=0, interrupted=True, summary="s"))
    with patch.object(GalleryFaceMatchAnalyzer, "run", run), \
         patch("jobs.analysis_jobs.get_rec_db", return_value=db), \
         patch("jobs.analysis_jobs.get_stash_client", return_value=MagicMock()):
        assert await AnalysisJob("gallery_face_match").run(context, FULL_RUN_CURSOR) == RESUME_CURSOR
    run.assert_awaited_once_with(incremental=False)
    assert db.get_job(job_id)["cursor"] == RESUME_CURSOR


@pytest.fixture
async def pending(db):
    """A pending gallery with one library performer and one missing from it."""
    await _scan(db, [_gallery(1)], {"1": _result(1, [
        _performer(1, local_performer_id="7", image_ids=["1", "99"]), _performer(2)])})
    stash = MagicMock()
    stash.get_gallery_by_id = AsyncMock(return_value={"id": "1", "images": [{"id": "1"}, {"id": "2"}]})
    stash.get_performer = AsyncMock(return_value={"id": "7"})
    stash.add_performers_to_gallery = AsyncMock()
    stash.add_performers_to_images = AsyncMock()
    mgr = MagicMock()
    mgr.get_endpoint_url.return_value = "https://stashdb.org/graphql"
    with patch.object(rr, "rec_db", db), patch.object(rr, "stash_client", stash), \
         patch("stashbox_connection_manager.get_connection_manager", return_value=mgr):
        yield _recs(db)[0].id, stash


def _accept(rec_id, *keys, **kw):
    return rr.accept_gallery_face_matches(rr.AcceptGalleryFaceMatchesRequest(
        recommendation_id=rec_id, selections=[{"key": f"stashdb.org:uuid{k}"} for k in keys], **kw))


async def test_accept_one_then_create_the_other(db, pending):
    rec_id, stash = pending
    assert (await _accept(rec_id, 1, tag_images=True))["status"] == "pending"
    stash.add_performers_to_gallery.assert_awaited_once_with("1", ["7"])
    stash.add_performers_to_images.assert_awaited_once_with(["1"], ["7"])  # 99 is gone from Stash

    # The gallery has a performer now, but the undecided one must survive the next scan
    await _scan(db, [], {})
    with patch.object(rr, "_create_performer_from_stashbox", AsyncMock(return_value={"id": "8"})):
        result = await _accept(rec_id, 2)
    assert result["status"] == "resolved"
    assert result["local_performer_ids"] == {"stashdb.org:uuid2": "8"}
    stash.add_performers_to_gallery.assert_awaited_with("1", ["8"])
    assert db.get_recommendation(rec_id).status == "resolved"


async def test_ambiguous_performer_applies_nothing(db, pending):
    rec_id, stash = pending
    exc = rr.PerformerIdentityAmbiguous.__new__(rr.PerformerIdentityAmbiguous)
    exc.candidates = [{"id": "42"}]
    with patch.object(rr, "_create_performer_from_stashbox", AsyncMock(side_effect=exc)):
        result = await _accept(rec_id, 1, 2)
    assert result["success"] is False and result["ambiguous"][0]["key"] == "stashdb.org:uuid2"
    stash.add_performers_to_gallery.assert_not_awaited()


async def test_stale_performer_is_reported(db, pending):
    rec_id, stash = pending
    stash.get_performer.return_value = None
    with pytest.raises(HTTPException) as e:
        await _accept(rec_id, 1)
    assert e.value.status_code == 409
    assert db.get_recommendation(rec_id).status == "pending"


async def test_dismissing_every_performer_dismisses_the_gallery(db, pending):
    rec_id, _ = pending

    async def dismiss(n, dismissed=True):
        return (await rr.set_gallery_candidate_dismissed(rr.SetGalleryCandidateDismissedRequest(
            recommendation_id=rec_id, key=f"stashdb.org:uuid{n}", dismissed=dismissed)))["status"]

    assert await dismiss(1) == "pending"
    assert await dismiss(1, dismissed=False) == "pending"
    assert await dismiss(1) == "pending"
    # A rescan keeps the per-performer decision
    await _scan(db, [_gallery(1)], {"1": _result(1, [_performer(1), _performer(2)])}, incremental=False)
    assert [c["status"] for c in _recs(db)[0].details["candidates"]] == ["dismissed", "pending"]
    assert await dismiss(2) == "dismissed"
    assert db.is_dismissed("gallery_face_match", "gallery", "1")


# ---- Identifying one gallery from its page: runs in the background ----


@pytest.fixture
def manual(db):
    """Run manual scans against a stub. `gate` holds the scan after its first image."""
    gate = asyncio.Event()
    outcome = {"result": _result(1, [_performer(1)])}

    async def detect(request, should_stop, on_image):
        on_image(0, 4)
        on_image(1, 4)
        await gate.wait()
        if isinstance(outcome["result"], Exception):
            raise outcome["result"]
        return ident._GalleryFaces(total_images=5, incomplete=should_stop())

    async def match(request, found, should_stop):
        return outcome["result"]

    with patch.object(rr, "rec_db", db), patch.dict(ident._gallery_scans, clear=True), \
         patch.object(ident, "require_db_available", AsyncMock()), \
         patch.object(ident, "_SCAN_WAIT_INTERVAL", 0), \
         patch.object(ident, "_detect_gallery_faces", detect), \
         patch.object(ident, "_match_gallery_faces", match):
        yield gate, outcome


async def _finish(gate):
    gate.set()
    await ident._gallery_scans["1"].task
    gate.clear()
    return await ident.get_gallery_scan_status("1")


async def test_manual_scan_progress_and_stored_result(db, manual):
    gate, _ = manual
    assert not (await ident.get_gallery_scan_status("1")).running
    assert (await ident.start_gallery_scan("1")).running
    await asyncio.sleep(0)
    task = ident._gallery_scans["1"].task
    status = await ident.start_gallery_scan("1")  # a second click joins the running scan
    assert ident._gallery_scans["1"].task is task
    assert (status.done, status.total, status.manual) == (1, 4, True)
    assert status.eta_seconds is not None and status.result is None

    # The overnight task must not scan the same gallery at the same time
    with pytest.raises(HTTPException):
        await ident.identify_gallery_images(ident.GalleryIdentifyRequest(gallery_id="1"))
    assert (await ident.get_gallery_scan_status("1")).running

    status = await _finish(gate)
    assert not status.running and status.result.performers[0].name == "P1"
    ident._gallery_scans.clear()  # as after a restart
    assert (await ident.get_gallery_scan_status("1")).result.performers[0].name == "P1"


async def test_stopped_or_failed_rescan_keeps_the_earlier_result(db, manual):
    gate, outcome = manual
    await ident.start_gallery_scan("1")
    await _finish(gate)

    await ident.start_gallery_scan("1")
    await ident.stop_gallery_scan("1")
    status = await _finish(gate)
    assert status.error is None and status.result.performers

    outcome["result"] = HTTPException(status_code=404, detail="Gallery not found")
    await ident.start_gallery_scan("1")
    status = await _finish(gate)
    assert status.error == "Gallery not found" and status.result.performers


async def test_background_task_scan_is_visible_but_not_stoppable_here(db, manual):
    gate, _ = manual
    task = asyncio.create_task(ident.identify_gallery_images(ident.GalleryIdentifyRequest(gallery_id="1")))
    await asyncio.sleep(0)
    status = await ident.get_gallery_scan_status("1")
    assert status.running and not status.manual
    with pytest.raises(HTTPException):
        await ident.stop_gallery_scan("1")
    gate.set()
    await task
    assert (await ident.get_gallery_scan_status("1")).result.performers


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_scans_wait_their_turn_and_manual_ones_go_first(db, manual):
    gate, _ = manual

    async def status(gid):
        return await ident.get_gallery_scan_status(gid)

    def background(gid):
        return asyncio.create_task(ident.identify_gallery_images(ident.GalleryIdentifyRequest(gallery_id=gid)))

    first = background("1")
    await _settle()
    await ident.start_gallery_scan("2")
    await ident.start_gallery_scan("3")
    await _settle()
    assert (await status("1")).waiting_for is None
    assert (await status("2")).waiting_for == (await status("3")).waiting_for == "another gallery scan"

    # A waiting scan can be cancelled
    await ident.stop_gallery_scan("3")
    await _settle()
    assert not (await status("3")).running

    # The background task reaches its next gallery the moment the first one ends
    gate.set()
    gate.clear()  # releases only the scan already waiting at the gate
    await first
    second = background("4")
    await _settle()
    assert (await status("2")).waiting_for is None
    assert (await status("4")).waiting_for == "another gallery scan"
    gate.set()
    await second
    assert (await status("2")).result


async def test_manual_scan_waits_for_other_gpu_tasks(db, manual):
    import queue_router
    gate, _ = manual
    queue = MagicMock()
    queue.get_status.return_value = {"running_jobs": [{"type": "fingerprint_generation"}]}
    with patch.object(queue_router, "_queue_manager", queue):
        await ident.start_gallery_scan("1")
        await _settle()
        assert (await ident.get_gallery_scan_status("1")).waiting_for == "Fingerprint Missing"
        # The gallery task itself takes turns instead of blocking for the whole night
        queue.get_status.return_value = {"running_jobs": [{"type": "gallery_face_match"}]}
        await _settle()
        assert (await ident.get_gallery_scan_status("1")).waiting_for is None
        await _finish(gate)


async def test_scan_pauses_while_memory_is_low(db, manual, monkeypatch):
    import memory_guard
    gate, _ = manual
    monkeypatch.setattr(memory_guard, "_paused", True)
    await ident.start_gallery_scan("1")
    await _settle()
    status = await ident.get_gallery_scan_status("1")
    assert status.running and status.waiting_for == "free memory"
    memory_guard._paused = False
    async with asyncio.timeout(5):
        while (await ident.get_gallery_scan_status("1")).waiting_for:
            await asyncio.sleep(0.05)
    await _finish(gate)
    assert (await ident.get_gallery_scan_status("1")).result
