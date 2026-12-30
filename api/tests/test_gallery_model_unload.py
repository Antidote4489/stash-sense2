"""A gallery scan loads only what it needs, and survives the face models being unloaded partway through."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest

pytest.importorskip("usearch")
pytest.importorskip("cv2")

from usearch.index import Index

import identification_router as router
import resource_manager
import stash_client_unified
from embeddings import DetectedFace
from recognizer import FaceDetector

PEOPLE = np.eye(2, 512, dtype=np.float32)


@pytest.fixture
def scan():
    """Runs a gallery scan of images whose bytes name the person on them. Yields (run, log)."""
    mgr = resource_manager.ResourceManager()
    log = []
    index = Index(ndim=512, metric="cos")
    index.add(np.arange(2), PEOPLE)

    def detect(image, min_confidence):
        person = image[0, 0, 0]
        if person == 9:
            raise ValueError("unreadable")
        return [DetectedFace(image=image, bbox={"x": 0, "y": 0, "w": size, "h": size}, confidence=0.9,
                             embedding=PEOPLE[person]) for size in (50, 30)]  # the second is too small

    def load_models():
        log.append("load models")
        detector = FaceDetector.__new__(FaceDetector)
        detector.generator, detector.detection_pool = SimpleNamespace(detect_faces=detect), []
        router.update_identification_globals(detector=detector)

    def recognize(face, config, embedding):
        assert face.image is None
        person = int(np.argmax(embedding.embedding))
        match = SimpleNamespace(
            stashdb_id=f"p{person}", universal_id=f"stashdb.org:p{person}", name=f"P{person}", combined_score=0.1,
            country=None, image_url=None)
        return [match], None, embedding

    def load_database():
        log.append("load database")
        router._recognizer = MagicMock(index=index, local_performer_index=None, recognize_face_v2=recognize, aliases={})

    mgr.register("face_models", load_models, lambda: router.update_identification_globals(detector=None))
    mgr.register("face_recognition", load_database, lambda: setattr(router, "_recognizer", None))

    async def get(url, headers):
        if url.endswith("/offline"):
            raise httpx.ConnectError("offline")
        return MagicMock(content=int(url.rsplit("/", 1)[1]))

    @asynccontextmanager
    async def fake_http(**kwargs):
        yield SimpleNamespace(get=get)

    def run(paths, on_image=lambda i, total: None, **kwargs):
        client = MagicMock()
        client.get_gallery_by_id = AsyncMock(return_value={
            "images": [{"id": str(i), "paths": {"image": f"http://stash/{p}"}} for i, p in enumerate(paths)]})
        with patch.object(stash_client_unified, "StashClientUnified", return_value=client):
            return asyncio.run(router.identify_gallery_images(
                router.GalleryIdentifyRequest(gallery_id="1"), on_image=on_image, **kwargs))

    with patch.object(resource_manager, "get_resource_manager", return_value=mgr), \
         patch.object(router.httpx, "AsyncClient", fake_http), \
         patch.object(router, "load_image", lambda data, max_side: np.full((80, 80, 3), data, np.uint8)), \
         patch.object(router, "save_image_fingerprints"), \
         patch.object(router, "get_rec_db"), \
         patch.object(router, "GALLERY_CHUNK_SIZE", 2), \
         patch.object(router, "_recognizer", None), \
         patch.object(router, "_detector", None), \
         patch.object(router, "_db_updater", None), \
         patch.object(router, "_db_manifest", {}), \
         patch.object(router, "_stash_url", "http://stash"), \
         patch.object(router, "_stash_api_key", ""):
        yield run, log, mgr


def test_database_is_loaded_only_after_the_models_were_unloaded(scan):
    run, log, mgr = scan

    async def before_search():
        assert mgr.is_loaded("face_models") and not mgr.is_loaded("face_recognition")
        mgr.unload("face_models")

    result = run([0, 1, 0, 0, 1], before_search=before_search)
    assert log == ["load models", "load database"] and not mgr.is_loaded("face_models")
    assert (result.images_processed, result.faces_detected, result.incomplete) == (5, 5, False)
    assert [(p.name, sorted(p.image_ids)) for p in result.performers] == [("P0", ["0", "2", "3"]), ("P1", ["1", "4"])]


def test_reloads_models_unloaded_mid_scan(scan):
    run, log, mgr = scan
    result = run([0, 0, 0, 0], on_image=lambda i, total: i == 2 and mgr.unload("face_models"))
    assert result.errors == [] and result.images_processed == 4
    assert log == ["load models", "load models", "load database"]


def test_a_bad_image_does_not_affect_the_others(scan):
    run, _, _ = scan
    result = run([0, 9, 0])
    assert result.images_processed == 2 and len(result.errors) == 1 and not result.incomplete
    result = run([0, "offline", 0])
    assert result.images_processed == 2 and result.incomplete


def test_empty_gallery_is_complete(scan):
    run, log, _ = scan
    assert not run([]).incomplete and log == []


def test_dataset_duplicates_are_one_performer_across_images(scan):
    run, _, _ = scan
    assert len(run([0, 1, 0, 1]).performers) == 2

    links = {"stashdb.org:p0": ["stashdb.org:p1"], "stashdb.org:p1": ["stashdb.org:p0"]}
    router._recognizer.dataset_link_index = links
    router._recognizer.local_catalogue_link_index = {}
    [performer] = run([0, 1, 0, 1]).performers
    assert performer.image_count == 4 and set(performer.member_ids) == {"p0", "p1"}
    assert set(performer.linked_universal_ids) == {"stashdb.org:p0", "stashdb.org:p1"}


def test_gallery_scan_ignores_user_links(scan):
    run, _, _ = scan
    run([0])
    configs = []
    original = router._recognizer.recognize_face_v2
    router._recognizer.recognize_face_v2 = lambda face, config, embedding: (
        configs.append(config), original(face, config, embedding))[1]
    router._recognizer.performer_link_index = {"stashdb.org:p0": ["stashdb.org:p1"]}
    assert len(run([0, 1, 0, 1]).performers) == 2
    assert configs and not any(c.apply_user_links for c in configs)


def test_result_has_what_the_same_person_hint_compares(scan, monkeypatch):
    run, _, _ = scan
    monkeypatch.setitem(globals(), "PEOPLE", np.eye(2, 512, dtype=np.float32))
    PEOPLE[1, 0] = 0.75  # not normalized: only the angle counts
    first, second = run([0, 1, 0, 1]).performers
    assert first.face_distances == {"stashdb.org:p1": 0.4} and second.face_distances == {"stashdb.org:p0": 0.4}

    router._recognizer.aliases = {"stashdb.org:p0": ["Zero"]}
    first, second = run([0, 1, 0, 1]).performers
    assert (first.aliases, second.aliases) == (["Zero"], [])


def test_unlike_faces_are_known_to_be_unlike(scan):
    run, _, _ = scan
    assert [p.face_distances for p in run([0, 1, 0, 1]).performers] == [{}, {}]
