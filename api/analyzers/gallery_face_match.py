"""Analyzer: identify performers in galleries that have none assigned yet.

One recommendation per gallery, listing every performer found in it. Unlike
scenes, nothing about a gallery scan is cached, so every gallery costs a full
detection pass over its images. Finished galleries are therefore remembered
(gallery_scans) and skipped until their image count changes, which is also what
lets a stopped or restarted run carry on where it left off. A full run forgets
them all first.
"""

import logging
import os

from fastapi import HTTPException

import memory_guard
from .base import BaseAnalyzer, AnalysisResult

logger = logging.getLogger(__name__)

PAGE_SIZE = 100


def _gallery_title(gallery: dict) -> str:
    """Stash leaves the title empty for most galleries and shows the file or folder name instead."""
    paths = [f.get("path") for f in gallery.get("files") or []] + [(gallery.get("folder") or {}).get("path")]
    path = next((p for p in paths if p), "")
    return gallery.get("title") or os.path.basename(path) or f"Gallery {gallery['id']}"


def _candidate(performer, status: str) -> dict:
    return {
        "key": performer.universal_id,
        "status": status,
        "stashdb_id": performer.performer_id,
        "distance": performer.best_distance,
        **performer.model_dump(include={
            "universal_id", "name", "original_name", "disambiguation", "endpoint", "confidence", "image_count",
            "image_ids", "country", "image_url", "local_performer_id", "source", "catalogue_url", "profile_url",
        }),
    }


class GalleryFaceMatchAnalyzer(BaseAnalyzer):
    """Identifies performers in galleries that have none assigned."""

    type = "gallery_face_match"

    async def run(self, incremental: bool = True) -> AnalysisResult:
        # Lazy import: circular, see scene_face_match.py
        from identification_router import GalleryIdentifyRequest, identify_gallery_images, require_db_available

        if not await memory_guard.wait(self.is_stop_requested):
            return AnalysisResult(0, 0, interrupted=True)
        try:
            await require_db_available()
        except HTTPException as e:
            logger.warning("[gallery_face_match] Face recognition unavailable, skipping run: %s", e.detail)
            return AnalysisResult(0, 0, errors=[str(e.detail)], summary=f"Nothing scanned: {e.detail}")

        if not incremental:
            self.rec_db.clear_gallery_scans()

        galleries: list[dict] = []
        offset = 0
        while True:
            if self.is_stop_requested():
                return AnalysisResult(0, 0, interrupted=True)
            page, total = await self.stash.get_galleries_without_performers(limit=PAGE_SIZE, offset=offset)
            galleries.extend(page)
            offset += len(page)
            if not page or offset >= total:
                break

        self._drop_outdated({str(g["id"]) for g in galleries})

        scanned = self.rec_db.get_gallery_scans()
        todo = [
            g for g in galleries
            if g.get("image_count")
            and scanned.get(str(g["id"])) != g["image_count"]
            and not self.is_dismissed("gallery", str(g["id"]))
        ]
        self.set_items_total(len(todo))

        done = matched = created = failed = 0
        interrupted = False
        errors: list[str] = []
        for gallery in todo:
            if self.is_stop_requested():
                interrupted = True
                break
            gallery_id, title = str(gallery["id"]), _gallery_title(gallery)

            def on_image(i: int, total_images: int, title: str = title) -> None:
                if i % 10 == 0 and self._job_label_callback:
                    self._job_label_callback(f"{title}: image {i}/{total_images}")

            try:
                result = await identify_gallery_images(
                    GalleryIdentifyRequest(gallery_id=gallery_id), self.is_stop_requested, on_image,
                )
                if result.incomplete and self.is_stop_requested():
                    interrupted = True
                    break  # half a gallery would give misleading counts; the next run redoes it
                if result.performers:
                    matched += 1
                created += self._save(gallery_id, title, result)
                if result.incomplete:
                    failed += 1
                    errors.append(f"Gallery {gallery_id}: {'; '.join(result.errors[:1]) or 'no image could be read'}")
                else:
                    self.rec_db.mark_gallery_scanned(gallery_id, gallery["image_count"])
            except Exception as e:
                failed += 1
                errors.append(f"Gallery {gallery_id}: {e}")
                logger.warning("[gallery_face_match] Gallery %s failed: %s", gallery_id, e)
            done += 1
            self.update_progress(done, created)

        summary = f"{done:,} gallery(s) scanned, {matched:,} with performers found"
        if failed:
            summary += f", {failed:,} failed or incomplete (retried on the next run)"
        if interrupted:
            summary += f", stopped with {len(todo) - done:,} left"
        return AnalysisResult(done, created, errors=errors, summary=summary, interrupted=interrupted)

    def _drop_outdated(self, candidate_ids: set[str]) -> None:
        """Delete pending results for galleries that were deleted or given performers in Stash
        since -- unless a performer was accepted from this very result and others are still undecided."""
        for rec in self.rec_db.get_recommendations(status="pending", type=self.type, limit=1_000_000):
            accepted = any(c["status"] == "accepted" for c in rec.details["candidates"])
            if rec.target_id not in candidate_ids and not accepted:
                self.rec_db.delete_recommendation(rec.id)

    def _save(self, gallery_id: str, title: str, result) -> int:
        """Store a gallery's result, replacing an earlier one. Returns 1 if it is a new recommendation."""
        existing = self.rec_db.get_recommendation_for_target(self.type, "gallery", gallery_id)
        pending = existing is not None and existing.status == "pending"
        dismissed = {
            c["key"] for c in existing.details["candidates"] if c["status"] == "dismissed"
        } if pending else set()
        candidates = [
            _candidate(p, "dismissed" if p.universal_id in dismissed else "pending") for p in result.performers
        ]
        if not any(c["status"] == "pending" for c in candidates):
            if pending and not result.incomplete:
                self.rec_db.delete_recommendation(existing.id)
            return 0

        details = {
            "gallery_id": gallery_id,
            "gallery_title": title,
            "total_images": result.total_images,
            "images_processed": result.images_processed,
            "faces_detected": result.faces_detected,
            "incomplete": result.incomplete,
            "candidates": candidates,
        }
        confidence = max(c["confidence"] for c in candidates if c["status"] == "pending")
        if pending:
            self.rec_db.update_pending_recommendation_details(self.type, "gallery", gallery_id, details, confidence)
            return 0
        if existing is not None and existing.status == "resolved":
            # Accepted before, but the gallery has no performers again
            self.rec_db.delete_recommendation(existing.id)
        return 1 if self.create_recommendation("gallery", gallery_id, details, confidence) else 0
