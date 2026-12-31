"""Face pictures that show who a gallery match is about."""

import io
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from PIL import Image

pytest.importorskip("usearch")
pytest.importorskip("cv2")

import identification_router as ident
import recommendations_router as rr
from recommendations_db import RecommendationsDB


@pytest.fixture
def stash(tmp_path):
    """A gallery with images 1-12. Faces: "a" on 1-10 (1 is the strongest), "b" on 11, and "a" on the deleted 99."""
    db = RecommendationsDB(tmp_path / "test.db")
    box = (0.6, 0.4, 0.1, 0.2)
    db.save_image_fingerprints("1", None, [
        *((str(i), 1, [("a", 1 - i / 20, i / 20, *box, 0.8)]) for i in range(1, 11)),
        ("11", 1, [("b", 0.1, 0.9, *box, 0.8)]), ("99", 1, [("a", 1.0, 0.0, *box, 0.8)]),
    ])
    client = MagicMock()
    client.get_gallery_by_id = AsyncMock(return_value={"images": [{"id": str(i)} for i in range(1, 13)]})
    client.get_image_by_id = AsyncMock(return_value={"paths": {"image": "http://stash/image/1"}})

    picture = Image.new("RGB", (1000, 500), "grey")
    picture.paste("red", (600, 200, 700, 300))
    data = io.BytesIO()
    picture.save(data, "PNG")

    @asynccontextmanager
    async def http(**kw):
        yield SimpleNamespace(get=AsyncMock(return_value=MagicMock(content=data.getvalue())))

    with patch.object(rr, "rec_db", db), patch.object(rr, "stash_client", client), \
         patch.object(ident.httpx, "AsyncClient", http):
        yield client


def test_spread():
    assert ident.spread(list(range(10))) == [0, 3, 6, 9]
    assert ident.spread([1, 2]) == [1, 2] and ident.spread([]) == []


async def _faces(*ids):
    return [(f["image_id"], f["performer_id"]) for f in (await ident.gallery_faces("1", list(ids)))["faces"]]


async def test_strong_and_weak_faces_of_images_still_in_the_gallery(stash):
    assert await _faces("a") == [("1", "a"), ("4", "a"), ("7", "a"), ("10", "a")]
    assert await _faces("nobody") == []


async def test_faces_of_all_merged_records_are_offered(stash):
    assert await _faces("a", "b") == [("1", "a"), ("4", "a"), ("8", "a"), ("11", "b")]


async def test_unclear_faces_are_not_shown(stash):
    rr.rec_db.update_performer_face("1", "a", (0.6, 0.4, 0.1, 0.2), 0.5)
    assert await _faces("a") == [("2", "a"), ("5", "a"), ("7", "a"), ("10", "a")]
    with pytest.raises(HTTPException) as e:
        await ident.gallery_face_crop("1", "a")
    assert e.value.status_code == 404


@pytest.mark.parametrize("confidence, shown", [(0.8, True), (0.5, False)])
async def test_face_of_an_old_version_is_looked_for_again(stash, confidence, shown):
    """Those stored a tilted face where it was in the rotated copy: here (200, 300) instead of (600, 200)."""
    with rr.rec_db._connection() as conn:
        conn.execute("UPDATE image_fingerprint_faces SET quality = NULL, bbox_x = 0.2, bbox_y = 0.6 WHERE stash_image_id = '1'")
    tilted = SimpleNamespace(
        bbox={"x": 200, "y": 300, "w": 100, "h": 100, "rotation_applied": 90.0}, confidence=confidence, yaw=0.0)
    other = SimpleNamespace(bbox={"x": 0, "y": 0, "w": 90, "h": 90, "rotation_applied": 90.0}, confidence=0.9, yaw=0.0)
    detector = MagicMock()
    detector.generator.detect_faces.return_value = [other, tilted]
    with patch.object(ident, "_detector", detector), patch.object(ident, "_require_models", AsyncMock()):
        for _ in range(2):
            if shown:
                crop = Image.open(io.BytesIO((await ident.gallery_face_crop("1", "a")).body))
                r, g, b = crop.getpixel((crop.width // 2, crop.height // 2))
                assert r > 200 and g < 60 and b < 60
            else:
                with pytest.raises(HTTPException) as e:
                    await ident.gallery_face_crop("1", "a")
                assert e.value.status_code == 404
    detector.generator.detect_faces.assert_called_once()  # the outcome is remembered
    assert (("1", "a") in await _faces("a")) is shown


async def test_crop_shows_the_face(stash):
    response = await ident.gallery_face_crop("1", "a")
    crop = Image.open(io.BytesIO(response.body))
    assert response.media_type == "image/jpeg" and max(crop.size) <= 256
    r, g, b = crop.getpixel((crop.width // 2, crop.height // 2))
    assert r > 200 and g < 60 and b < 60
    assert crop.getpixel((1, 1))[1] > 60  # with a margin around it


async def test_unknown_face_is_404(stash):
    with pytest.raises(HTTPException) as e:
        await ident.gallery_face_crop("1", "nobody")
    assert e.value.status_code == 404
    stash.get_image_by_id.return_value = None
    with pytest.raises(HTTPException) as e:
        await ident.gallery_face_crop("1", "a")
    assert e.value.status_code == 404


def test_position_of_a_tilted_face_refers_to_the_original_image(tmp_path):
    """Tilted faces are found on a rotated copy, whose coordinates mean nothing for the image itself."""
    db = RecommendationsDB(tmp_path / "test.db")
    # A quarter turn counter-clockwise of a 1000x500 image: what was at (600-700, 200-300) is at (200-300, 300-400)
    face = SimpleNamespace(bbox={"x": 200, "y": 300, "w": 100, "h": 100, "rotation_applied": 90.0}, confidence=0.8, yaw=0.0)
    match = SimpleNamespace(stashdb_id="a", combined_score=0.1)
    with patch.object(rr, "rec_db", db):
        rr.save_image_fingerprints("1", [("1", (500, 1000), [SimpleNamespace(face=face, matches=[match])])])
    [row] = db.get_performer_faces(["1"], ["a"])
    assert [round(row[f"bbox_{k}"], 2) for k in "xywh"] == [0.6, 0.4, 0.1, 0.2]


async def test_profile_photo_is_a_portrait_inside_the_image(stash):
    photo = Image.open(io.BytesIO(await ident.face_picture("1", "a", portrait=True)))
    # The face is 100x100 at (600, 200) of 1000x500: 200x300 with it in the upper half
    assert photo.size == (200, 300)
    r, g, b = photo.getpixel((100, 120))
    assert r > 200 and g < 60 and b < 60


def test_portrait_box_stays_in_the_image_and_keeps_its_shape():
    assert ident.portrait_box((1000, 500), 600, 200, 100, 100) == (550, 130, 750, 430)
    assert ident.portrait_box((1000, 500), 0, 0, 100, 100) == (0, 0, 200, 300)
    assert ident.portrait_box((1000, 500), 900, 400, 100, 100) == (800, 200, 1000, 500)
    # A face as large as the image
    assert ident.portrait_box((400, 300), 0, 0, 400, 300) == (100, 0, 300, 300)


async def test_faces_with_their_pictures(stash):
    one = AsyncMock(side_effect=[b"1", HTTPException(404), RuntimeError("Stash is slow"), b"4"])
    with patch.object(ident, "face_picture", one):
        faces = (await ident.gallery_faces("1", ["a"], pictures=True))["faces"]
    assert [(f["image_id"], f["data_uri"]) for f in faces] == [
        ("1", "data:image/jpeg;base64,MQ=="), ("10", "data:image/jpeg;base64,NA==")]
    with patch.object(ident, "face_picture", AsyncMock(side_effect=RuntimeError("Stash is down"))):
        with pytest.raises(HTTPException) as e:  # not "no faces", which the plugin would remember
            await ident.gallery_faces("1", ["a"], pictures=True)
    assert e.value.status_code == 502
