"""Analyzer: identify performers in galleries that have none assigned yet.

One recommendation per gallery, listing every performer found in it. Unlike
scenes, nothing about a gallery scan is cached, so every gallery costs a full
detection pass over its images. Finished galleries are therefore remembered
(gallery_scans) and skipped until their image count changes, which is also what
lets a stopped or restarted run carry on where it left off. A full run forgets
them all first.
"""

import asyncio
import logging
from typing import Optional
import os
import time

from fastapi import HTTPException

import memory_guard
from performer_links import person_ids
from .base import BaseAnalyzer, AnalysisResult

logger = logging.getLogger(__name__)

PAGE_SIZE = 100
ROUND_SECONDS = 15 * 60  # how long to look for faces before identifying them


def _gallery_title(gallery: dict) -> str:
    """Stash leaves the title empty for most galleries and shows the file or folder name instead."""
    paths = [f.get("path") for f in gallery.get("files") or []] + [(gallery.get("folder") or {}).get("path")]
    path = next((p for p in paths if p), "")
    return gallery.get("title") or os.path.basename(path) or f"Gallery {gallery['id']}"


_COPIED_FIELDS = (
    "universal_id", "name", "original_name", "disambiguation", "endpoint", "confidence", "image_count", "image_ids",
    "country", "image_url", "local_performer_id", "source", "catalogue_url", "profile_url", "member_ids",
    "linked_universal_ids", "aliases", "face_distances",
)


def candidate_from_result(performer: dict, status: str = "pending") -> dict:
    """A recommendation's candidate from a performer of a gallery result (GalleryPerformerResult as a dict)."""
    return {
        # Results stored by old versions may lack universal_id
        "key": performer.get("universal_id") or f"{performer.get('endpoint') or 'stashdb.org'}:{performer['performer_id']}",
        "status": status,
        "stashdb_id": performer["performer_id"],
        "distance": performer["best_distance"],
        **{field: performer.get(field) for field in _COPIED_FIELDS},
    }


def _details(gallery_id: str, title: str, result, candidates: list[dict]) -> tuple[dict, float]:
    return {
        "gallery_id": gallery_id,
        "gallery_title": title,
        "total_images": result.total_images,
        "images_processed": result.images_processed,
        "faces_detected": result.faces_detected,
        "incomplete": result.incomplete,
        "candidates": candidates,
    }, max(c["confidence"] for c in candidates if c["status"] == "pending")


def _with_dismissals(result, dismissed: set[str]) -> list[dict]:
    candidates = [candidate_from_result(p.model_dump()) for p in result.performers]
    return [{**c, "status": "pending" if dismissed.isdisjoint(person_ids(c)) else "dismissed"} for c in candidates]


def refresh_pending(db, rec, result, title: Optional[str] = None) -> None:
    """Bring a pending recommendation up to date with a new scan of its gallery, keeping what was decided."""
    db.set_gallery_dismissed(
        rec.target_id, [uid for c in rec.details["candidates"] if c["status"] == "dismissed" for uid in person_ids(c)], True)
    links = db.get_performer_links()
    group_of = {link["universal_id"]: link["group_id"] for link in links}

    def everyone(c: dict) -> set[str]:
        groups = {group_of[c["key"]]} if c["key"] in group_of else set()
        return person_ids(c) | {link["universal_id"] for link in links if link["group_id"] in groups}

    accepted = [c for c in rec.details["candidates"] if c["status"] == "accepted"]
    accepted_ids = set().union(*map(everyone, accepted))
    # Whoever was accepted stays, however or whether they are found now
    candidates = [*accepted, *(c for c in _with_dismissals(result, db.get_gallery_dismissals(rec.target_id))
                               if accepted_ids.isdisjoint(person_ids(c)))]
    if any(c["status"] == "pending" for c in candidates):
        details, confidence = _details(rec.target_id, title or rec.details.get("gallery_title"), result, candidates)
        db.update_pending_recommendation_details(rec.type, "gallery", rec.target_id, details, confidence)
    elif accepted:
        db.resolve_recommendation(rec.id, action="accepted")
    elif not result.incomplete:
        db.delete_recommendation(rec.id)


class GalleryFaceMatchAnalyzer(BaseAnalyzer):
    """Identifies performers in galleries that have none assigned."""

    type = "gallery_face_match"

    async def run(self, incremental: bool = True) -> AnalysisResult:
        # Lazy import: circular, see scene_face_match.py
        from identification_router import _require_database, load_when_memory_allows

        try:
            # only checks that it can be loaded; see the rounds below
            if not await load_when_memory_allows(_require_database, self.is_stop_requested):
                return AnalysisResult(0, 0, interrupted=True)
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

        done = matched = created = failed = started = 0
        errors: list[str] = []
        while started < len(todo) and not self.is_stop_requested():
            # First only the models are loaded, then only the performer database, never both
            # (unless a request needs them meanwhile).
            # ponytail: found faces are kept in memory, so a restart repeats up to ROUND_SECONDS
            # of work; store them if that ever hurts.
            round_: list[tuple[dict, asyncio.Event, asyncio.Task]] = []
            try:
                memory_guard.unload_if_unused("face_recognition")
                deadline = time.monotonic() + ROUND_SECONDS
                while started < len(todo) and time.monotonic() < deadline and not self.is_stop_requested():
                    gallery = todo[started]
                    search, paused = asyncio.Event(), asyncio.Event()
                    task = asyncio.create_task(self._identify(gallery, search, paused))
                    task.add_done_callback(lambda _, paused=paused: paused.set())
                    round_.append((gallery, search, task))
                    await paused.wait()
                    started += 1
                    self.update_progress(started, created)

                memory_guard.unload_if_unused("face_models")
                print(f"[gallery_face_match] Identifying the faces of {len(round_)} gallery(s), "
                      f"{started}/{len(todo)} searched so far")
                if self._job_label_callback:
                    self._job_label_callback(f"Searching the performer database for {len(round_):,} gallery(s)")
                for gallery, search, task in round_:
                    gallery_id = str(gallery["id"])
                    search.set()
                    try:
                        result = await task
                        if result.incomplete and self.is_stop_requested():
                            continue  # half a gallery would give misleading counts; the next run redoes it
                        if result.performers:
                            matched += 1
                        created += self._save(gallery_id, _gallery_title(gallery), result)
                        if result.incomplete:
                            failed += 1
                            errors.append(
                                f"Gallery {gallery_id}: {'; '.join(result.errors[:1]) or 'no image could be read'}"
                            )
                        else:
                            self.rec_db.mark_gallery_scanned(gallery_id, gallery["image_count"])
                    except Exception as e:
                        failed += 1
                        errors.append(f"Gallery {gallery_id}: {e}")
                        logger.warning("[gallery_face_match] Gallery %s failed: %s", gallery_id, e)
                    done += 1
                self.update_progress(started, created)
            finally:
                for _, _, task in round_:
                    task.cancel()  # no effect on finished ones
        interrupted = done < len(todo)

        summary = f"{done:,} gallery(s) scanned, {matched:,} with performers found"
        if failed:
            summary += f", {failed:,} failed or incomplete (retried on the next run)"
        if interrupted:
            summary += f", stopped with {len(todo) - done:,} left"
        return AnalysisResult(done, created, errors=errors, summary=summary, interrupted=interrupted)

    async def _identify(self, gallery: dict, search: asyncio.Event, paused: asyncio.Event):
        """Scan one gallery. Sets `paused` once all faces are found, then waits for `search`."""
        from identification_router import GalleryIdentifyRequest, identify_gallery_images

        def on_image(i: int, total_images: int) -> None:
            if self._job_label_callback:
                self._job_label_callback(f"{_gallery_title(gallery)}: image {i}/{total_images}")

        async def before_search() -> None:
            paused.set()
            await search.wait()

        return await identify_gallery_images(
            GalleryIdentifyRequest(gallery_id=str(gallery["id"])), self.is_stop_requested, on_image,
            before_search=before_search,
        )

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
        if existing is not None and existing.status == "pending":
            refresh_pending(self.rec_db, existing, result, title)
            return 0
        dismissed = self.rec_db.get_gallery_dismissals(gallery_id)
        candidates = _with_dismissals(result, dismissed)
        if not any(c["status"] == "pending" for c in candidates):
            return 0
        details, confidence = _details(gallery_id, title, result, candidates)
        if existing is not None and existing.status == "resolved":
            # Accepted before, but the gallery has no performers again
            self.rec_db.delete_recommendation(existing.id)
        return 1 if self.create_recommendation("gallery", gallery_id, details, confidence) else 0
