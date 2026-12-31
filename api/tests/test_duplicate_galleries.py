"""Duplicate Gallery Detection."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import recommendations_router as rr
from analyzers.duplicate_galleries import DuplicateGalleriesAnalyzer
from recommendations_db import RecommendationsDB


def _gallery(gallery_id, *paths):
    return {"id": gallery_id, "title": "", "files": [{"path": p} for p in paths], "folder": None, "performers": []}


def _image(image_id, galleries, phash=None):
    fingerprints = [{"type": "md5", "value": "x"}] + ([{"type": "phash", "value": f"{phash:x}"}] if phash else [])
    return {"id": str(image_id), "galleries": [{"id": g} for g in galleries], "visual_files": [
        {"path": f"/{g}.zip/{image_id}.jpg", "size": 1000 * int(g), "width": 1000, "height": 2000,
         "fingerprints": fingerprints} for g in galleries]}


async def _run(db, galleries, images):
    stash = MagicMock()
    stash.get_galleries_page = AsyncMock(return_value=(galleries, len(galleries)))
    stash.get_images_with_galleries = AsyncMock(return_value=(images, len(images)))
    result = await DuplicateGalleriesAnalyzer(stash, db).run()
    return result, {r.target_id: r for r in db.get_recommendations(status="pending", type="duplicate_galleries")}


@pytest.fixture
def db(tmp_path):
    return RecommendationsDB(tmp_path / "test.db")


GALLERIES = [_gallery(str(i), f"/{i}.zip") for i in (9, 10, 11)]


async def test_exact_copies_and_contained_galleries(db):
    """10 has all four images of 9 and more; 11 shares only one with them."""
    images = [_image(1, ["9", "10", "11"]), *(_image(i, ["9", "10"]) for i in (2, 3, 4)),
              *(_image(i, ["10"]) for i in (5, 6)), *(_image(i, ["11"]) for i in (7, 8, 9))]
    result, found = await _run(db, GALLERIES, images)
    assert list(found) == ["9:10"] and result.recommendations_created == 1
    details = found["9:10"].details
    assert (details["shared"], details["smaller"]) == (4, 4)
    assert [(c["title"], c["image_count"], c["megapixels"]) for c in details["copies"]] == [("9.zip", 4, 2.0), ("10.zip", 6, 2.0)]
    assert details["copies"][0]["size_formatted"] == "35.2 KB"  # its own files, not those of the other copy
    assert "Only exact copies" in result.summary


async def test_resized_copies_by_perceptual_hash(db):
    hashes = [0xF0F0F0F0F0F0F0F0, 0x123456789ABCDEF0, 0xAAAAAAAA55555555, 0x00FF00FF12345678]
    images = [_image(i, ["9"], h) for i, h in enumerate(hashes)]
    images += [_image(10 + i, ["10"], h ^ (0b111 if i else 0)) for i, h in enumerate(hashes)]  # nearly the same
    images += [_image(20 + i, ["11"], h ^ (0xFFFFF if i else 0)) for i, h in enumerate(hashes)]  # different
    result, found = await _run(db, GALLERIES, images)
    assert list(found) == ["9:10"] and found["9:10"].details["shared"] == 4
    assert "Only exact copies" not in result.summary


async def test_identical_zip_files_and_galleries_made_by_hand(db):
    images = [_image(i, ["9", "10"]) for i in range(3)]
    _, found = await _run(db, [_gallery("9", "/a.zip", "/b.zip"), _gallery("10")], images)
    assert list(found) == ["9"] and [c["path"] for c in found["9"].details["copies"]] == ["/a.zip", "/b.zip"]


async def test_dismissed_stays_dismissed_and_outdated_is_removed(db):
    images = [_image(i, ["9", "10", "11"]) for i in range(3)]
    _, found = await _run(db, GALLERIES, images)
    assert set(found) == {"9:10", "9:11", "10:11"}
    db.dismiss_recommendation(found["9:10"].id)
    _, found = await _run(db, GALLERIES[:2], [_image(i, ["9", "10"]) for i in range(3)])
    assert not found


async def test_opening_one_whose_copy_was_deleted_removes_it(db):
    _, found = await _run(db, GALLERIES, [_image(i, ["9", "10"]) for i in range(3)])
    rec, stash = found["9:10"], MagicMock()
    stash.get_gallery_location = AsyncMock(side_effect=lambda i: GALLERIES[int(i) - 9])
    await rr._prune_resolved_duplicate_gallery(rec, stash, db)
    assert db.get_recommendation(rec.id)
    stash.get_gallery_location = AsyncMock(return_value=None)
    with pytest.raises(HTTPException) as e:
        await rr._prune_resolved_duplicate_gallery(rec, stash, db)
    assert e.value.status_code == 404 and not db.get_recommendation(rec.id)
