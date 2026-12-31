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
    stash.get_gallery_location = AsyncMock(return_value={"id": "1"})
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


@pytest.mark.parametrize("alias, at_once", [("Other", 3), ("p3", 1)])
async def test_performers_are_created_at_once_unless_they_share_a_name(db, pending, alias, at_once):
    await _scan(db, [_gallery(2)], {"2": _result(2, [
        _performer(2, aliases=[alias]), _performer(3), _performer(4), _performer(5)])})
    rec_id = next(r.id for r in _recs(db) if r.target_id == "2")
    running, most = 0, 0

    async def create(*args, **kwargs):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return {"id": "8"}

    with patch.object(rr, "_create_performer_from_stashbox", create):
        assert (await _accept(rec_id, 2, 3, 4, 5))["status"] == "resolved"
    assert most == at_once


async def test_list_leaves_out_the_images(db, pending):
    listed = (await rr.list_recommendations(type="gallery_face_match", status="pending", limit=10, offset=0)).recommendations[0]
    assert [c["name"] for c in listed.details["candidates"]] == ["P1", "P2"]
    assert not any("image_ids" in c for c in listed.details["candidates"])
    assert (await rr.get_recommendation(pending[0])).details["candidates"][0]["image_ids"] == ["1", "99"]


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


# ==================== Merged performers and shared dismissals ====================

U1, U2 = "stashdb.org:uuid1", "stashdb.org:uuid2"


def _link(db, *keys, local=None):
    return db.save_performer_link_group(
        [{**c, "status": None} for c in _recs(db)[0].details["candidates"] if c["key"] in keys], keys[0], local)


@pytest.fixture
async def merged(db, pending):
    """The two performers of `pending`, merged. No source can be reached and none is in the library."""
    rec_id, stash = pending
    details = _recs(db)[0].details
    details["candidates"][0]["local_performer_id"] = None
    db.update_recommendation_details(rec_id, details)
    _link(db, U1, U2)
    stash._execute = AsyncMock(return_value={"findPerformer": None, "findPerformers": {"performers": []}})
    with patch("performer_links_router.apply_group", AsyncMock(return_value=[])) as apply_group:
        yield rec_id, stash, apply_group


async def _view(rec_id):
    return (await rr.get_recommendation(rec_id)).details["candidates"]


async def test_accepting_a_merged_match_accepts_every_record(db, merged):
    rec_id, stash, apply_group = merged
    [candidate] = await _view(rec_id)
    assert candidate["key"] == U1 and candidate["image_count"] >= 2
    with patch.object(rr, "_create_performer_from_stashbox", AsyncMock(return_value={"id": "8"})):
        result = await _accept(rec_id, 1, tag_images=True)
    assert result["status"] == "resolved" and result["local_performer_ids"] == {U1: "8"}
    stash.add_performers_to_gallery.assert_awaited_once_with("1", ["8"])
    assert apply_group.await_args.args[2:] == (U1, "8")
    # images of both records, without the one that is gone
    assert set(stash.add_performers_to_images.await_args.args[0]) <= {"1", "2"}
    stored = db.get_recommendation(rec_id).details["candidates"]
    assert [(c["key"], c["status"], c["local_performer_id"]) for c in stored] == [
        (U1, "accepted", "8"), (U2, "accepted", "8")]


async def test_dismissing_a_merged_match_dismisses_every_record(db, merged):
    rec_id, _, _ = merged
    result = await rr.set_gallery_candidate_dismissed(rr.SetGalleryCandidateDismissedRequest(
        recommendation_id=rec_id, key=U1, dismissed=True))
    assert result["status"] == "dismissed" and db.get_gallery_dismissals("1") == {U1, U2}


async def test_removing_a_connection_separates_undecided_matches(db, merged):
    rec_id, _, _ = merged
    assert len(await _view(rec_id)) == 1
    db.delete_performer_link_group(db.get_performer_links()[0]["group_id"])
    assert len(await _view(rec_id)) == 2


async def test_deleted_library_performer_is_offered_for_creation_again(db, merged):
    rec_id, _, _ = merged
    db.set_performer_link_local(db.get_performer_links()[0]["group_id"], "99")
    [candidate] = await _view(rec_id)
    assert candidate["local_performer_id"] is None
    assert {link["local_performer_id"] for link in db.get_performer_links()} == {None}


async def test_library_performer_of_any_merged_record_is_found(db, merged):
    rec_id, stash, _ = merged

    async def execute(query, variables=None, **kw):
        if "findPerformers" in query:
            wanted = variables["performer_filter"]["stash_id_endpoint"]["stash_id"]
            return {"findPerformers": {"performers": [{"id": "5"}] if wanted == "uuid2" else []}}
        return {"findPerformer": {"id": "5", "name": "Jane", "tags": [], "stash_ids": []}}

    stash._execute = execute
    [candidate] = await _view(rec_id)
    assert candidate["local_performer_id"] == "5"


async def _store_result(db, *numbers):
    db.save_gallery_result("1", _result(1, [_performer(n) for n in numbers]).model_dump())


async def _window():
    return {p.key: p.status for p in (await ident.get_gallery_scan_status("1")).result.performers}


def _dismiss(key, dismissed=True):
    return ident.dismiss_gallery_performer("1", ident.GalleryDismissRequest(key=key, dismissed=dismissed))


async def test_dismissals_are_shared_between_both_views(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    assert await _window() == {U1: "pending", U2: "pending"}
    await _dismiss(U1)
    assert [c["status"] for c in await _view(rec_id)] == ["dismissed", "pending"]
    assert await _window() == {U1: "dismissed", U2: "pending"}

    await rr.set_gallery_candidate_dismissed(rr.SetGalleryCandidateDismissedRequest(
        recommendation_id=rec_id, key=U1, dismissed=False))
    assert await _window() == {U1: "pending", U2: "pending"}


async def test_restoring_in_the_window_reopens_a_dismissed_gallery(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    await _dismiss(U1)
    await _dismiss(U2)
    assert db.get_recommendation(rec_id).status == "dismissed"
    await _dismiss(U2, dismissed=False)
    rec = db.get_recommendation(rec_id)
    assert rec.status == "pending" and not db.is_dismissed("gallery_face_match", "gallery", "1")
    assert [c["status"] for c in rec.details["candidates"]] == ["dismissed", "pending"]


async def test_reopening_a_gallery_shows_its_last_performer_in_both_views(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    await _dismiss(U1)
    await _dismiss(U2)
    await rr.undismiss_recommendation(rec_id)
    assert await _window() == {U1: "dismissed", U2: "pending"}


async def test_dismissal_in_the_window_survives_a_rescan(db):
    with patch.object(rr, "rec_db", db), patch.object(rr, "stash_client", MagicMock()):
        await _store_result(db, 1, 2)
        assert (await _dismiss(U1))["success"]
        await _scan(db, [_gallery(1)], {"1": _result(1, [_performer(1), _performer(2)])})
        assert [c["status"] for c in _recs(db)[0].details["candidates"]] == ["dismissed", "pending"]
        with pytest.raises(HTTPException) as e:
            await _dismiss("pornbox:unknown")
        assert e.value.status_code == 404


async def test_deleted_library_performer_can_be_created_again(db, merged):
    """The scan's own copy of the deleted performer's id must not come back on a later view."""
    rec_id, stash, _ = merged
    details = db.get_recommendation(rec_id).details
    details["candidates"][0]["local_performer_id"] = "99"
    db.update_recommendation_details(rec_id, details)
    db.set_performer_link_local(db.get_performer_links()[0]["group_id"], "99")
    for _ in range(2):
        assert [c["local_performer_id"] for c in await _view(rec_id)] == [None]
    with patch.object(rr, "_create_performer_from_stashbox", AsyncMock(return_value={"id": "8"})):
        assert (await _accept(rec_id, 1))["local_performer_ids"] == {U1: "8"}


async def test_restoring_in_the_window_works_after_the_others_were_accepted(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    await rr.set_gallery_candidate_dismissed(rr.SetGalleryCandidateDismissedRequest(
        recommendation_id=rec_id, key=U2, dismissed=True))
    assert (await _accept(rec_id, 1))["status"] == "resolved"
    assert (await _window())[U2] == "dismissed"
    await _dismiss(U2, dismissed=False)
    assert (await _window())[U2] == "pending"


async def test_dismissals_from_before_the_table_survive_resolving(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    details = db.get_recommendation(rec_id).details
    details["candidates"][1]["status"] = "dismissed"
    db.update_recommendation_details(rec_id, details)
    await _accept(rec_id, 1)
    assert (await _window())[U2] == "dismissed"


async def test_manual_rescan_refreshes_the_pending_recommendation(db, manual):
    gate, outcome = manual
    await _scan(db, [_gallery(1)], {"1": _result(1, [_performer(1), _performer(2)])})
    details = _recs(db)[0].details
    details["candidates"][0].update(status="accepted", local_performer_id="7")
    db.update_recommendation_details(_recs(db)[0].id, details)

    outcome["result"] = _result(1, [_performer(1), _performer(3)])
    await ident.start_gallery_scan("1")
    with patch.object(rr, "stash_client", MagicMock()):
        await _finish(gate)
        [rec] = _recs(db)
        assert [(c["key"], c["status"], c["local_performer_id"]) for c in rec.details["candidates"]] == [
            (U1, "accepted", "7"), ("stashdb.org:uuid3", "pending", None)]
        assert rec.details["gallery_title"] == details["gallery_title"]
        await _dismiss("stashdb.org:uuid3")
    assert db.get_recommendation(rec.id).status == "resolved"


async def test_restoring_after_a_rescan_reopens_the_gallery_with_the_new_performers(db, pending):
    rec_id, _ = pending
    await rr.dismiss_recommendation(rec_id, rr.DismissRequest())
    await _store_result(db, 1, 3)
    await _dismiss("stashdb.org:uuid3")
    await _dismiss("stashdb.org:uuid3", dismissed=False)
    assert [c["key"] for c in db.get_recommendation(rec_id).details["candidates"]] == [U1, "stashdb.org:uuid3"]


async def test_accepting_a_merged_match_for_someone_else_on_stashdb_is_refused(db, merged):
    rec_id, stash, _ = merged
    db.delete_performer_link_group(db.get_performer_links()[0]["group_id"])
    db.save_performer_link_group([
        {"key": U1, "stashdb_id": "uuid1"}, {"key": "pornbox:b", "stashdb_id": "b"}], U1, None)
    stranger = {"id": "5", "name": "Other", "tags": [], "image_path": None,
                "stash_ids": [{"endpoint": "https://stashdb.org/graphql", "stash_id": "other"}]}
    stash._execute = AsyncMock(return_value={"findPerformer": stranger, "findPerformers": {"performers": []}})
    with patch.object(rr, "_finalize_hard_match", AsyncMock()) as finalize, pytest.raises(HTTPException) as e:
        await rr.accept_gallery_face_matches(rr.AcceptGalleryFaceMatchesRequest(
            recommendation_id=rec_id, selections=[{"key": U1, "resolved_performer_id": "5"}]))
    assert e.value.status_code == 409 and "StashDB" in e.value.detail
    finalize.assert_not_awaited()


async def _rescan(db, *performers, **kw):
    """As a manual scan does."""
    from analyzers.gallery_face_match import refresh_pending
    result = _result(1, performers, **kw)
    db.save_gallery_result("1", result.model_dump())
    [rec] = _recs(db)
    refresh_pending(db, rec, result)


def _statuses(db):
    return {c["key"]: c["status"] for c in _recs(db)[0].details["candidates"]}


async def test_rescan_recognizes_an_accepted_performer_as_a_library_match(db, pending):
    rec_id, _ = pending
    await _accept(rec_id, 1)
    await _rescan(db, _performer(1, universal_id="local:7", endpoint="local", local_performer_id="7"), _performer(2))
    assert _statuses(db) == {U1: "accepted", U2: "pending"}


async def test_rescan_keeps_an_accepted_performer_it_does_not_find(db, pending):
    rec_id, _ = pending
    await _accept(rec_id, 1)
    await _rescan(db, _performer(2))
    assert _statuses(db) == {U1: "accepted", U2: "pending"}


async def test_rescan_recognizes_a_dismissed_performer_by_another_source(db, pending):
    await _store_result(db, 1, 2)
    await _dismiss(U2)
    await _rescan(db, _performer(1), _performer(9, universal_id="fansdb.cc:x", linked_universal_ids=[U2]))
    assert _statuses(db) == {U1: "pending", "fansdb.cc:x": "dismissed"}
    assert await _window() == {U1: "pending", "fansdb.cc:x": "dismissed"}
    await _dismiss("fansdb.cc:x", dismissed=False)
    assert (await _window())["fansdb.cc:x"] == _statuses(db)["fansdb.cc:x"] == "pending"


async def test_dismissing_a_merged_card_covers_records_not_found_yet(db, pending):
    await _store_result(db, 1, 2)
    db.save_performer_link_group([{"key": U2, "stashdb_id": "uuid2"}, {"key": "pornbox:9", "stashdb_id": "9"}], U2, None)
    await _dismiss(U2)
    await _rescan(db, _performer(1), _performer(9, universal_id="pornbox:9", source="pornbox"))
    assert _statuses(db) == {U1: "pending", "pornbox:9": "dismissed"}


async def test_older_dismissals_survive_incomplete_rescans(db, pending):
    rec_id, _ = pending
    details = db.get_recommendation(rec_id).details
    details["candidates"][0]["status"] = "dismissed"
    db.update_recommendation_details(rec_id, details)
    await _rescan(db, _performer(2), incomplete=True)
    await _rescan(db, _performer(1), _performer(2))
    assert _statuses(db) == {U1: "dismissed", U2: "pending"}


async def test_accepting_keeps_what_was_decided_meanwhile(db, pending):
    rec_id, stash = pending
    await _store_result(db, 1, 2)

    async def add(*a):
        await _dismiss(U2)

    stash.add_performers_to_gallery = add
    assert (await _accept(rec_id, 1))["status"] == "resolved"
    assert {c["key"]: c["status"] for c in db.get_recommendation(rec_id).details["candidates"]} == {
        U1: "accepted", U2: "dismissed"}


async def test_dismissing_the_gallery_shows_in_the_window(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 2)
    await rr.dismiss_recommendation(rec_id, rr.DismissRequest())
    assert await _window() == {U1: "dismissed", U2: "dismissed"}


async def test_window_can_dismiss_someone_the_recommendation_lacks(db, pending):
    rec_id, _ = pending
    await _store_result(db, 1, 3)
    assert (await _dismiss("stashdb.org:uuid3"))["success"]
    assert (await _window())["stashdb.org:uuid3"] == "dismissed"
    assert _statuses(db) == {U1: "pending", U2: "pending"}


def test_upgrade_keeps_earlier_dismissals(tmp_path):
    db = RecommendationsDB(tmp_path / "old.db")
    db.create_recommendation("gallery_face_match", "gallery", "5", {"candidates": [
        {"key": U1, "status": "dismissed"}, {"key": U2, "status": "accepted"}]})
    with db._connection() as conn:
        conn.executescript("DROP TABLE gallery_dismissals; DROP TABLE performer_links; UPDATE schema_version SET version = 27")
    assert RecommendationsDB(tmp_path / "old.db").get_gallery_dismissals("5") == {U1}
