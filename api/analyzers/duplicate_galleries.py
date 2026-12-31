"""Analyzer: find galleries with the same images.

Only reads Stash's database, never the images. Stash keeps identical files as
one image that is in several galleries, so exact copies share image ids. Resized
or re-compressed copies are only found if Stash generated perceptual hashes for
images. Identical zip files are one gallery with several files in Stash.
"""

import logging
from collections import Counter, defaultdict
from itertools import combinations
from typing import Optional

import numpy as np

from .base import BaseAnalyzer, AnalysisResult
from .duplicate_scene_files import format_size
from .gallery_face_match import _gallery_title

logger = logging.getLogger(__name__)

GALLERY_PAGE_SIZE = 500
IMAGE_PAGE_SIZE = 1000
MIN_SHARED_IMAGES = 3
MIN_SHARED_FRACTION = 0.8  # of the smaller gallery
MAX_PHASH_DISTANCE = 4  # of 64 bits
# An image in more galleries than this (a site's banner) says nothing about any two of them
MAX_GALLERIES_PER_IMAGE = 50


def gallery_paths(gallery: dict) -> list[str]:
    """Where a gallery is on disk. Empty for one put together by hand in Stash."""
    paths = [f.get("path") for f in gallery.get("files") or []] + [(gallery.get("folder") or {}).get("path")]
    return [p for p in paths if p]


def _phash(image: dict) -> Optional[int]:
    for file in image.get("visual_files") or []:
        for fingerprint in file.get("fingerprints") or []:
            if fingerprint["type"] == "phash":
                try:
                    return int(fingerprint["value"], 16) or None  # 0: a plain color
                except ValueError:
                    return None
    return None


def count_shared(a: dict[str, Optional[int]], b: dict[str, Optional[int]]) -> int:
    """How many images of the smaller gallery are also in the other one. {image id: perceptual hash or None}"""
    small, large = sorted((a, b), key=len)
    shared = len(small.keys() & large.keys())
    hashes = np.array([h for h in large.values() if h is not None], dtype=np.uint64)
    if len(hashes):
        shared += sum(
            int(np.bitwise_count(hashes ^ np.uint64(h)).min()) <= MAX_PHASH_DISTANCE
            for image_id, h in small.items() if h is not None and image_id not in large)
    return shared


def _candidate_pairs(images: dict[str, dict[str, Optional[int]]]) -> set[tuple[str, str]]:
    """Galleries with at least one image, or exactly the same perceptual hash, in common."""
    galleries_with = defaultdict(set)
    for gallery_id, hashes in images.items():
        for image_id, phash in hashes.items():
            galleries_with[image_id].add(gallery_id)
            if phash is not None:
                galleries_with[phash].add(gallery_id)
    return {
        pair for ids in galleries_with.values() if 1 < len(ids) <= MAX_GALLERIES_PER_IMAGE
        for pair in combinations(sorted(ids, key=int), 2)
    }


class DuplicateGalleriesAnalyzer(BaseAnalyzer):
    """Finds galleries with the same images. One recommendation per pair."""

    type = "duplicate_galleries"

    async def run(self, incremental: bool = True) -> AnalysisResult:
        galleries: dict[str, dict] = {}
        page = 1
        while True:
            if self.is_stop_requested():
                return AnalysisResult(0, 0, interrupted=True)
            found, total = await self.stash.get_galleries_page(page, GALLERY_PAGE_SIZE)
            galleries.update((str(g["id"]), g) for g in found if gallery_paths(g))
            if not found or page * GALLERY_PAGE_SIZE >= total:
                break
            page += 1

        images: dict[str, dict[str, Optional[int]]] = defaultdict(dict)
        sizes: Counter = Counter()
        pixels: Counter = Counter()
        processed, page = 0, 1
        while True:
            if self.is_stop_requested():
                return AnalysisResult(processed, 0, interrupted=True)
            found, total = await self.stash.get_images_with_galleries(page, IMAGE_PAGE_SIZE)
            if page == 1:
                self.set_items_total(total, "Comparing images")
            for image in found:
                phash = _phash(image)
                files = [f for f in image.get("visual_files") or [] if f.get("path")]
                for gallery_id in {str(g["id"]) for g in image["galleries"]} & galleries.keys():
                    images[gallery_id][str(image["id"])] = phash
                    # An image with identical files in several galleries: the one in this gallery
                    file = next((f for f in files for p in gallery_paths(galleries[gallery_id])
                                 if f["path"].startswith((p + "/", p + "\\"))), files[0] if files else {})
                    sizes[gallery_id] += file.get("size") or 0
                    pixels[gallery_id] += (file.get("width") or 0) * (file.get("height") or 0)
            processed += len(found)
            self.update_progress(processed, 0)
            if not found or page * IMAGE_PAGE_SIZE >= total:
                break
            page += 1

        def copy(gallery_id: str, path: str) -> dict:
            gallery, count = galleries[gallery_id], len(images[gallery_id])
            return {
                "gallery_id": gallery_id,
                "title": _gallery_title(gallery),
                "path": path,
                "image_count": count,
                "size_formatted": format_size(sizes[gallery_id]),
                "megapixels": round(pixels[gallery_id] / count / 1e6, 1) if count else 0,
                "performers": [p["name"] for p in gallery.get("performers") or []],
                "cover": ((gallery.get("cover") or {}).get("paths") or {}).get("thumbnail"),
            }

        duplicates: dict[str, tuple[dict, float]] = {}
        for gallery_id, gallery in galleries.items():
            if len(paths := gallery_paths(gallery)) > 1:
                duplicates[gallery_id] = {
                    "shared": len(images[gallery_id]), "smaller": len(images[gallery_id]), "same_file": True,
                    "copies": [copy(gallery_id, path) for path in paths],
                }, 1.0
        for a, b in _candidate_pairs(images):
            if self.is_stop_requested():
                return AnalysisResult(processed, 0, interrupted=True)
            smaller = min(len(images[a]), len(images[b]))
            if smaller < MIN_SHARED_IMAGES:
                continue
            shared = count_shared(images[a], images[b])
            if shared >= max(MIN_SHARED_IMAGES, MIN_SHARED_FRACTION * smaller):
                duplicates[f"{a}:{b}"] = {
                    "shared": shared, "smaller": smaller, "same_file": False,
                    "copies": [copy(i, gallery_paths(galleries[i])[0]) for i in (a, b)],
                }, shared / smaller

        for rec in self.rec_db.get_recommendations(status="pending", type=self.type, limit=1_000_000):
            if rec.target_id not in duplicates:
                self.rec_db.delete_recommendation(rec.id)
        created = updated = 0
        for target_id, (details, confidence) in duplicates.items():
            if self.create_recommendation("gallery", target_id, details, confidence):
                created += 1
            elif self.rec_db.update_pending_recommendation_details(self.type, "gallery", target_id, details, confidence):
                updated += 1

        summary = f"{len(galleries):,} galleries compared, {created:,} new duplicate(s) found"
        if processed and not any(h is not None for hashes in images.values() for h in hashes.values()):
            summary += ". Only exact copies: Stash has no perceptual hashes for your images"
        return AnalysisResult(processed, created, recommendations_updated=updated, summary=summary)
