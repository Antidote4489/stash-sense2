"""A gallery scan must survive the face models being unloaded partway through."""
import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("usearch")
pytest.importorskip("cv2")

import identification_router as router
import resource_manager
import stash_client_unified


def test_gallery_reloads_models_unloaded_mid_scan():
    mgr = resource_manager.ResourceManager()
    loads = []

    def unload():
        router._recognizer = None

    def recognize(*args, **kwargs):
        if len(loads) == 1:
            mgr.unload("face_recognition")  # after the first image
        return []

    def load():
        loads.append(1)
        router._recognizer = MagicMock(recognize_image=recognize)

    mgr.register("face_recognition", load, unload)
    images = [{"id": str(i), "paths": {"image": "http://stash/x"}} for i in range(3)]
    client = MagicMock()
    client.get_gallery_by_id = AsyncMock(return_value={"images": images})
    http = MagicMock()
    http.get = AsyncMock(return_value=MagicMock(content=b""))

    @asynccontextmanager
    async def fake_http(**kwargs):
        yield http

    async def scan():
        await router.require_db_available()
        return await router.identify_gallery(router.GalleryIdentifyRequest(gallery_id="1"))

    with patch.object(resource_manager, "get_resource_manager", return_value=mgr), \
         patch.object(stash_client_unified, "StashClientUnified", return_value=client), \
         patch.object(router.httpx, "AsyncClient", fake_http), \
         patch.object(router, "load_image", return_value=np.zeros((8, 8, 3), np.uint8)), \
         patch.object(router, "save_image_fingerprint"), \
         patch.object(router, "get_rec_db"), \
         patch.object(router, "_recognizer", None), \
         patch.object(router, "_db_updater", None), \
         patch.object(router, "_db_manifest", {}), \
         patch.object(router, "_stash_url", "http://stash"), \
         patch.object(router, "_stash_api_key", ""):
        result = asyncio.run(scan())

    assert result.errors == []
    assert result.images_processed == 3
    assert len(loads) == 2
