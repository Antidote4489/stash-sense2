"""Identification API endpoints for face recognition.

Provides routes for identifying performers in images, galleries, and scenes
using face recognition.
"""

import asyncio
import base64
import io
import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field as dataclass_field
from typing import Awaitable, Callable, Optional

import httpx
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from PIL import Image
from pydantic import BaseModel, Field

import face_config
import memory_guard
from recognizer import DETECTION_POOL_SIZE, FaceRecognizer, PerformerMatch, RecognitionResult
from embeddings import SCAN_MAX_SIDE, load_image, DetectedFace, FaceEmbedding, gpu_compute_lock
from frame_extractor import (
    ExtractionResult,
    FrameExtractionConfig,
    extract_frames_from_stash_scene,
    check_ffmpeg_available,
)
from matching import MatchingConfig, prefetched_searches
from scene_matcher import (
    _canonical_identity,
    _pick_priority_match,
    _recognizer_link_index,
    cluster_faces_by_person,
    merge_clusters_by_match,
    aggregate_matches,
    frequency_based_matching,
    clustered_frequency_matching,
    hybrid_matching,
)
from stashbox_utils import _get_stashbox_client, _extract_endpoint
from performer_disambiguation import get_disambiguation
from sprite_parser import fetch_sprite_from_stash
from analyzers.gallery_face_match import candidate_from_result, refresh_pending
from performer_links import DIFFERENT_FACES, person_ids, same_person_hints
from performer_links_router import view_candidates
from recommendations_router import (
    dismiss_in_gallery,
    gallery_dismissals,
    get_rec_db,
    get_stash_client,
    save_scene_fingerprint,
    CLEAR_FACE,
    face_position,
    face_quality,
    save_image_fingerprints,
    get_scene_signal_cache,
    is_scene_cache_compatible,
    save_scene_signal_cache,
    save_face_signal_cache,
    load_face_signal_cache,
    is_sprite_cache_checked,
    mark_sprite_cache_checked,
)
from database_updater import UpdateStatus

logger = logging.getLogger(__name__)

router = APIRouter(tags=["identification"])

# Image URL cache keyed by universal_id
_image_cache: dict[str, Optional[str]] = {}

# Best-effort, in-memory "what stage is this scene's /identify/scene call
# doing right now" tracker for the scene-page progress UI. Ephemeral and
# process-local (not persisted, not multi-worker safe) -- this is a coarse
# stage indicator for a single synchronous request, not a job/queue
# progress system. Keyed by scene_id since only one identify call per scene
# is expected at a time from the UI.
_scene_progress: dict[str, dict] = {}


def _set_stage(scene_id: str, stage: str) -> None:
    _scene_progress[scene_id] = {"stage": stage, "updated_at": time.time()}


def _scene_needs_vaapi(width: Optional[int], height: Optional[int]) -> bool:
    """True only for genuinely >=4K scenes (resolution-only trigger).

    FFMPEG_HWACCEL=vaapi exists specifically to keep 4K+ frame decode+resize
    off the CPU/RAM path -- large frames there were causing real OOM
    crashes. Below that threshold, CPU decode is fast enough on its own and
    skipping VAAPI also avoids driving GPU video-decode concurrently with
    ROCm/HIP compute on the same iGPU (the two were found to destabilize
    each other when run at once). FFMPEG_HWACCEL is the ceiling ("VAAPI
    allowed if set at all"); this decides whether a specific scene actually
    uses it.
    """
    return bool(width and width >= 3840) or bool(height and height >= 2160)

# Module-level globals set by init
_recognizer = None
_detector = None  # the face models (recognizer.FaceDetector), loaded and unloaded separately
_db_manifest = {}
_db_updater = None
_stash_url = ""
_stash_api_key = ""

# See embeddings.py's GPU_COMPUTE_LOCK/gpu_compute_lock() docstrings --
# shared process-wide, not local to this module, since
# local_performer_sync_job.py's own separate generator pool needs to
# serialize against the same GPU. Held only around actual detect calls,
# not extraction (ffmpeg, CPU-only), get_embeddings_batch (pure Python
# read-back, no GPU call -- see embeddings.py's own docstring), or matching
# (usearch query, cheap) -- see _process_sprite_frames/_identify_scene_compute.
_gpu_compute_lock = gpu_compute_lock


def init_identification_router(
    recognizer,
    db_manifest: dict,
    db_updater,
    stash_url: str,
    stash_api_key: str,
):
    """Initialize the identification router with runtime dependencies.

    Called from main.py lifespan after models are loaded.
    """
    global _recognizer, _db_manifest, _db_updater
    global _stash_url, _stash_api_key
    _recognizer = recognizer
    _db_manifest = db_manifest
    _db_updater = db_updater
    _stash_url = stash_url
    _stash_api_key = stash_api_key


_UNSET = object()  # sentinel to distinguish "not provided" from None


def update_identification_globals(
    recognizer=_UNSET,
    db_manifest=_UNSET,
    detector=_UNSET,
):
    """Update globals after a database hot-swap or idle unload."""
    global _recognizer, _db_manifest, _detector
    if detector is not _UNSET:
        _detector = detector
    if recognizer is not _UNSET:
        _recognizer = recognizer
    if _recognizer is not None and _detector is not None:
        _recognizer.use_detector(_detector)
    if db_manifest is not _UNSET:
        _db_manifest = db_manifest
    if recognizer is not _UNSET:
        refresh_user_links()


def refresh_user_links() -> None:
    """Give the loaded recognizer the user's current merges (it loads them itself later if it isn't loaded)."""
    if _recognizer is None:
        return
    try:
        _recognizer.apply_user_links(get_rec_db().get_performer_links())
    except Exception as e:  # noqa: BLE001 -- matching without them beats not matching
        logger.warning("Could not apply merged performers: %s", e)


# ==================== Pydantic Models ====================


class FaceBox(BaseModel):
    """Bounding box for a detected face."""
    x: int
    y: int
    width: int
    height: int
    confidence: float


class PerformerMatchResponse(BaseModel):
    """A potential performer match."""
    stashdb_id: str = Field(description="StashDB performer UUID")
    name: str = Field(description="Performer name")
    confidence: float = Field(description="Match confidence (0-1, higher is better)")
    distance: float = Field(description="Distance score (lower is better)")
    country: Optional[str] = None
    image_url: Optional[str] = Field(None, description="StashDB profile image URL")
    endpoint: Optional[str] = Field(None, description="StashBox endpoint domain (e.g. 'stashdb.org'), or 'local' for a local-library match")
    already_tagged: bool = Field(False, description="Whether this performer is already tagged on the scene")
    local_performer_id: Optional[str] = Field(None, description="Local Stash performer id, set only for local-index matches")
    source: Optional[str] = Field(None, description="Set only for catalogue (non-stash-box) matches, e.g. 'seekfans'")
    catalogue_url: Optional[str] = Field(None, description="Catalogue source's own profile page, set only for catalogue matches")
    profile_url: Optional[str] = Field(None, description="Link to the actual external content site (e.g. onlyfans.com), when the catalogue source has one")
    top_timestamps_sec: list[float] = Field(default_factory=list, description="Up to 4 timestamps (seconds) of this match's strongest frames, for scene-player jump buttons. Only populated by scene identification's live ffmpeg-extraction path (matching_mode='cluster' or 'hybrid', via hybrid's own internal cluster component); empty for 'frequency' mode or the cached-signal fast path (no per-frame timestamps available there -- see _identify_scene_from_cache).")
    top_timestamp_boxes: list[Optional[FaceBox]] = Field(default_factory=list, description="Same length and order as top_timestamps_sec -- top_timestamp_boxes[i] is the matched face's own bbox on that timestamp's frame (for a 'show me where' overlay next to the jump button), or None for that one entry. Only ever populated for a real extracted video frame (never a sprite-tile frame, whose bbox is in that tile's own small, un-persisted pixel space -- see _process_sprite_frames) with no in-plane rotation correction applied (a rotated detection's bbox is relative to a rotated+expanded canvas, not the original frame) -- see aggregate_matches' own docstring in scene_matcher.py for the full reasoning. Every gap top_timestamps_sec itself has (frequency mode, cached-signal fast path) applies here too, since both lists are derived together.")
    top_timestamp_embedding_indices: list[Optional[int]] = Field(default_factory=list, description="Same length and order as top_timestamps_sec -- top_timestamp_embedding_indices[i] is the specific reference embedding_index that timestamp's own frame nearest-matched against, or None (e.g. a local-library match, which has no such index). Unlike this response's single top-level matched_embedding_index (one representative value for the whole match), this can genuinely differ per timestamp -- different frames of the same tracked person can each resolve best against a different reference photo -- letting a caller jump straight to the exact reference face responsible for one specific timestamp.")
    universal_id: Optional[str] = Field(None, description="This match's own universal_id (e.g. 'stashdb.org:<uuid>', 'local:<id>', or '<source>:<id>' for a catalogue match), for callers that need to cross-reference a match without reconstructing endpoint+stashdb_id themselves.")
    matched_embedding_index: Optional[int] = Field(None, description="The usearch index position of the one specific reference face that won this match -- None for a local-index match (no such index) or if unavailable. Distinct from any StashDB performer id: this points at exactly which photo of that performer was matched.")
    disambiguation: Optional[str] = Field(None, description="The performer's disambiguation (e.g. a year or studio), shown after the name to tell same-name performers apart. Resolved from performers.db at response time; None for a local-library match (the plugin reads that one from Stash) or when the performer has none.")
    original_name: Optional[str] = Field(None, description="Set only when the 'Prefer Western Names' setting swapped `name` for a western-script alias -- this is the original (usually non-Latin-script) name, for an 'aka ...' display line.")
    linked_universal_ids: list[str] = Field(default_factory=list, description="Every stash-box id this person is known under, as '<domain>:<id>' with the database's own key first (the same person's StashDB and javstash records, a local library performer's own links). Lets a caller find the performer in the library or on the scene through any of them. Empty when only one id is known.")


class FaceResult(BaseModel):
    """Recognition result for a single detected face."""
    box: FaceBox
    matches: list[PerformerMatchResponse]


class IdentifyRequest(BaseModel):
    """Request to identify performers in an image."""
    image_url: Optional[str] = Field(None, description="URL to fetch image from")
    image_base64: Optional[str] = Field(None, description="Base64-encoded image data")
    top_k: int = Field(5, ge=1, le=20, description="Number of matches per face")
    max_distance: float = Field(0.6, ge=0.0, le=2.0, description="Maximum distance threshold")
    min_face_confidence: float = Field(0.5, ge=0.0, le=1.0, description="Minimum face detection confidence")


class IdentifyResponse(BaseModel):
    """Response with identification results."""
    faces: list[FaceResult]
    face_count: int


class ImageIdentifyRequest(BaseModel):
    """Request to identify performers in a Stash image by ID."""
    image_id: str = Field(description="Stash image ID")
    top_k: int = Field(5, ge=1, le=20, description="Number of matches per face")
    max_distance: float = Field(0.6, ge=0.0, le=2.0, description="Maximum distance threshold")
    min_face_confidence: float = Field(0.5, ge=0.0, le=1.0, description="Minimum face detection confidence")


class GalleryPerformerResult(BaseModel):
    """A performer identified across a gallery."""
    performer_id: str = Field(description="StashDB performer UUID")
    name: str
    best_distance: float
    avg_distance: float
    confidence: float = Field(description="Best match confidence (0-1)")
    image_count: int = Field(description="Number of images this performer appeared in")
    image_ids: list[str] = Field(description="Stash image IDs where performer was found")
    country: Optional[str] = None
    image_url: Optional[str] = Field(None, description="StashDB profile image URL")
    endpoint: Optional[str] = Field(None, description="StashBox endpoint domain")
    local_performer_id: Optional[str] = Field(None, description="Local Stash performer id, set only for local-index matches")
    disambiguation: Optional[str] = Field(None, description="The performer's disambiguation, shown after the name (see PerformerMatchResponse.disambiguation)")
    universal_id: Optional[str] = None
    source: Optional[str] = Field(None, description="Set only for catalogue (non-stash-box) matches")
    catalogue_url: Optional[str] = None
    profile_url: Optional[str] = None
    original_name: Optional[str] = None
    member_ids: list[str] = Field([], description="The performer_id of every record of this person that was found")
    linked_universal_ids: list[str] = Field([], description="Every id the database knows this person under")
    aliases: list[str] = Field([], description="Other names of this person in the database and the library")
    face_distances: Optional[dict[str, float]] = Field(None, description="Distance to the faces of the other performers, by universal id. Clearly different ones are left out.")
    # Only in GET /identify/gallery/{id}/status, where records the user merged are combined:
    key: Optional[str] = None
    status: Optional[str] = Field(None, description="'dismissed' or 'pending'")
    member_keys: list[str] = []
    merged: list[dict] = Field([], description="The other records of this person")
    stashdb_ids: list[str] = []


class GalleryIdentifyRequest(BaseModel):
    """Request to identify performers in a Stash gallery."""
    gallery_id: str = Field(description="Stash gallery ID")
    top_k: int = Field(5, ge=1, le=20, description="Number of matches per face")
    max_distance: float = Field(0.6, ge=0.0, le=2.0, description="Maximum distance threshold")
    min_face_confidence: float = Field(0.5, ge=0.0, le=1.0, description="Minimum face detection confidence")


class GalleryIdentifyResponse(BaseModel):
    """Response with gallery identification results."""
    gallery_id: str
    total_images: int
    images_processed: int
    faces_detected: int
    performers: list[GalleryPerformerResult]
    errors: list[str] = []
    incomplete: bool = Field(False, description="True if the scan was stopped or some images could not be fetched, so a retry may find more")
    same_person_hints: list[dict] = Field([], description="Only in the status: performers that might be one person, see performer_links.same_person_hints()")


class SceneIdentifyRequest(BaseModel):
    """Request to identify performers in a scene using ffmpeg frame extraction."""
    stash_url: Optional[str] = Field(None, description="Base URL of Stash instance (or use STASH_URL env var)")
    scene_id: str = Field(description="Scene ID in Stash")
    api_key: Optional[str] = Field(None, description="Stash API key (or use STASH_API_KEY env var)")

    # Frame extraction settings (defaults from face_config.py)
    num_frames: int = Field(face_config.NUM_FRAMES, ge=5, le=120, description="Number of frames to extract")
    start_offset_pct: float = Field(face_config.START_OFFSET_PCT, ge=0.0, le=0.5, description="Skip first N% of video")
    end_offset_pct: float = Field(face_config.END_OFFSET_PCT, ge=0.5, le=1.0, description="Stop at N% of video")

    # Face detection settings
    min_face_size: int = Field(face_config.MIN_FACE_SIZE, ge=20, le=200, description="Minimum face size in pixels")
    min_face_confidence: float = Field(face_config.MIN_FACE_CONFIDENCE, ge=0.1, le=1.0, description="Minimum face detection confidence")

    # Matching settings
    top_k: int = Field(face_config.TOP_K, ge=1, le=10, description="Matches per person")
    max_distance: float = Field(face_config.MAX_DISTANCE, ge=0.0, le=2.0, description="Maximum match distance")

    # Clustering settings
    cluster_threshold: float = Field(face_config.CLUSTER_THRESHOLD, ge=0.2, le=3.0, description="Distance threshold for face clustering")

    # Matching mode: "cluster", "frequency", or "hybrid"
    matching_mode: str = Field("frequency", description="Matching mode: 'cluster' (cluster faces then match), 'frequency' (count performer appearances), or 'hybrid' (combine both)")

    # Already-tagged performers (StashDB IDs) for boosting
    scene_performer_stashdb_ids: list[str] = Field(default_factory=list, description="Stash-box ids (any endpoint) of the performers already tagged on this scene")

    # Cache settings
    use_cache: bool = Field(True, description="Reuse a cached prior extraction on this scene when detection params match, skipping ffmpeg/detection/embedding and only redoing matching")
    scene_file_id: Optional[str] = Field(None, description="Optional hint from a caller that already knows the scene's current primary file (Stash file id), so the cached-faces check does not have to ask Stash again.")
    scene_duration_sec: Optional[float] = Field(None, description="Duration of that primary file; see scene_file_id.")

    # Sprite-sheet settings
    use_sprite: bool = Field(False, description="Additionally detect and match faces from the scene's sprite/thumbnail sheet (Stash's scrubber-bar preview tiles), merged in alongside video-frame results")
    skip_frame_extraction: bool = Field(False, description="Skip ffmpeg video-frame extraction entirely -- identify from sprite tiles only. No fingerprint is saved when this is set, since no video frames were analyzed.")


class PersonResult(BaseModel):
    """A unique person detected across multiple frames."""
    person_id: int = Field(description="Unique ID for this person in the scene")
    frame_count: int = Field(description="Number of frames this person appeared in")
    best_match: Optional[PerformerMatchResponse] = Field(description="Best performer match")
    all_matches: list[PerformerMatchResponse] = Field(description="All potential matches")


class SceneIdentifyResponse(BaseModel):
    """Response with scene identification results."""
    scene_id: str
    frames_analyzed: int
    frames_requested: int = 0
    faces_detected: int
    faces_after_filter: int = 0
    persons: list[PersonResult]
    errors: list[str] = []
    fingerprint_saved: bool = False
    fingerprint_error: Optional[str] = None
    timing: Optional[dict] = None
    used_cache: bool = False


# ==================== Helper Functions ====================


def distance_to_confidence(distance: float) -> float:
    """Convert distance score to confidence (0-1, higher is better)."""
    # Cosine distance ranges from 0 (identical) to 2 (opposite)
    # Map to confidence: 0 distance -> 1.0 confidence, 1.0 distance -> 0.0 confidence
    return max(0.0, min(1.0, 1.0 - distance))


def _match_to_response(m, **overrides) -> PerformerMatchResponse:
    """Convert a PerformerMatch (or PerformerMatchResponse) to PerformerMatchResponse."""
    uid = getattr(m, "universal_id", None)
    score = getattr(m, "combined_score", getattr(m, "distance", 0))
    defaults = dict(
        stashdb_id=m.stashdb_id,
        name=m.name,
        confidence=distance_to_confidence(score),
        distance=score,
        country=m.country,
        image_url=m.image_url,
        endpoint=_extract_endpoint(uid) or getattr(m, "endpoint", None),
        local_performer_id=getattr(m, "local_performer_id", None),
        source=getattr(m, "source", None),
        catalogue_url=getattr(m, "catalogue_url", None),
        profile_url=getattr(m, "profile_url", None),
        universal_id=uid,
        matched_embedding_index=getattr(m, "matched_embedding_index", None),
        original_name=getattr(m, "original_name", None),
        linked_universal_ids=list(getattr(m, "linked_universal_ids", None) or []),
        disambiguation=get_disambiguation(uid),
    )
    defaults.update(overrides)
    return PerformerMatchResponse(**defaults)


async def _fetch_image_for_match(match: PerformerMatch) -> None:
    """Fetch and cache image URL for a single match from StashBox."""
    uid = match.universal_id
    if uid in _image_cache:
        match.image_url = _image_cache[uid]
        return

    endpoint = _extract_endpoint(uid)
    if not endpoint:
        return

    client = _get_stashbox_client(endpoint)
    if not client:
        return

    try:
        performer = await client.get_performer(match.stashdb_id)
        if performer:
            images = performer.get("images") or []
            image_url = images[0].get("url") if images else None
            _image_cache[uid] = image_url
            match.image_url = image_url
        else:
            _image_cache[uid] = None
    except Exception as e:
        logger.debug(f"Failed to fetch image for {uid}: {e}")
        _image_cache[uid] = None


async def _fetch_missing_images(all_matches: list[PerformerMatch]) -> None:
    """Fetch missing image URLs from StashBox for matches that have None."""
    needs_fetch = [
        m for m in all_matches
        if m.image_url is None and m.universal_id not in _image_cache
    ]

    # Apply cache hits for already-cached entries
    for m in all_matches:
        if m.image_url is None and m.universal_id in _image_cache:
            m.image_url = _image_cache[m.universal_id]

    if not needs_fetch:
        return

    tasks = [_fetch_image_for_match(m) for m in needs_fetch]
    await asyncio.gather(*tasks, return_exceptions=True)


def _db_update_running() -> bool:
    return bool(_db_updater) and _db_updater._state.status in (UpdateStatus.SWAPPING, UpdateStatus.RELOADING)


async def _require_models() -> None:
    """require_db_available() for the face models alone: enough to find faces, not to identify them."""
    from resource_manager import get_resource_manager
    try:
        mgr = get_resource_manager()
        if _detector is None:
            await asyncio.to_thread(mgr.require, "face_models")
        else:
            mgr.touch("face_models")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Face models unavailable: {e}")


async def require_db_available():
    """Ensure the performer database and the face models are loaded."""
    await _require_database()
    await _require_models()


async def load_when_memory_allows(
    load: Callable[[], Awaitable[None]], should_stop: Optional[Callable[[], bool]] = None,
) -> bool:
    """memory_guard.wait() plus load() (require_db_available or part of it), for background work: waits
    again if there is no room to load. False if stopped. Never call it inside memory_guard.in_use()."""
    while await memory_guard.wait(should_stop):
        try:
            await load()
            return True
        except HTTPException:
            if not memory_guard.is_paused():
                raise
    return False


async def _require_database():
    """Ensure the performer database is loaded, return 503 if unavailable.

    Normally already loaded by main.py's startup eager-load task by the
    time any real request arrives; this is the fallback path (still eager
    triggers ResourceManager's lazy-load) for a request that lands while
    that background load is still in flight, or if it failed and a later
    request is retrying. Returns 503 if a database update is in progress
    or if loading fails.
    """
    if _db_update_running():
        raise HTTPException(
            status_code=503,
            detail="Database update in progress",
            headers={"Retry-After": "10"},
        )

    # Lazy-load face recognition via ResourceManager if not yet loaded,
    # and touch last_access on every request to prevent idle unloading
    # while the resource is actively in use (e.g. fingerprint generation).
    #
    # require() runs in a thread (not awaited inline) so this blocking,
    # multi-second model load doesn't stall the whole event loop -- a
    # concurrent /health poll needs to keep responding promptly (with
    # loading=True) so the frontend can show real feedback instead of the
    # request just hanging with no explanation.
    try:
        from resource_manager import get_resource_manager
        mgr = get_resource_manager()
        if _recognizer is None:
            await asyncio.to_thread(mgr.require, "face_recognition")
            # After require(), router globals are updated by the loader
        else:
            mgr.touch("face_recognition")
    except RuntimeError:
        # ResourceManager not initialized
        if _recognizer is None:
            raise HTTPException(status_code=503, detail="Database not loaded")
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Face recognition unavailable: {e}",
        )

    # Double-check after lazy load attempt
    if _recognizer is None:
        raise HTTPException(status_code=503, detail="Database not loaded")


# ==================== Route Handlers ====================


def _refuse_if_low_memory():
    if memory_guard.is_paused():
        raise HTTPException(
            status_code=503,
            detail="Face recognition is paused to keep the system from running out of memory"
            f" ({memory_guard.waiting_reason() or 'checking'}). Try again once more memory is free.",
        )


async def _models_for_request(_=Depends(_refuse_if_low_memory)):
    """Keeps the models loaded until the request is answered."""
    with memory_guard.in_use():
        await require_db_available()
        yield


@router.post("/identify", response_model=IdentifyResponse)
async def identify_performers(request: IdentifyRequest, _=Depends(_models_for_request)):
    """
    Identify performers in an image.

    Provide either `image_url` or `image_base64`. Returns detected faces
    with potential performer matches sorted by confidence.
    """
    # Validate input
    if not request.image_url and not request.image_base64:
        raise HTTPException(
            status_code=400,
            detail="Must provide either image_url or image_base64"
        )

    # Fetch/decode image
    try:
        if request.image_url:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(request.image_url)
                response.raise_for_status()
                image_bytes = response.content
        else:
            image_bytes = base64.b64decode(request.image_base64)

        image = load_image(image_bytes)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch image: {e}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {e}")

    # Run recognition
    try:
        async with _gpu_compute_lock():
            results = _recognizer.recognize_image(
                image,
                top_k=request.top_k,
                max_distance=request.max_distance,
                min_face_confidence=request.min_face_confidence,
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {e}")

    # Fetch missing images from StashBox
    all_matches = [m for r in results for m in r.matches]
    await _fetch_missing_images(all_matches)

    # Convert to response format
    faces = []
    for result in results:
        bbox = result.face.bbox  # dict with x, y, w, h in pixels
        face_box = FaceBox(
            x=int(bbox["x"]),
            y=int(bbox["y"]),
            width=int(bbox["w"]),
            height=int(bbox["h"]),
            confidence=result.face.confidence,
        )

        matches = [_match_to_response(m) for m in result.matches]

        faces.append(FaceResult(box=face_box, matches=matches))

    return IdentifyResponse(faces=faces, face_count=len(faces))


@router.post("/identify/url")
async def identify_from_url(
    url: str = Query(..., description="Image URL to analyze"),
    top_k: int = Query(5, ge=1, le=20),
    max_distance: float = Query(0.6, ge=0.0, le=2.0),
    _=Depends(_models_for_request),
):
    """Convenience endpoint to identify from URL via query params."""
    return await identify_performers(
        IdentifyRequest(image_url=url, top_k=top_k, max_distance=max_distance)
    )


@router.post("/identify/image", response_model=IdentifyResponse)
async def identify_image(request: ImageIdentifyRequest, _=Depends(_models_for_request)):
    """
    Identify performers in a Stash image by image ID.
    Fetches the image from Stash, runs face recognition, and stores fingerprint.
    Images above SCAN_MAX_SIDE pixels are shrunk to it first; face boxes then refer to the shrunk image.
    """
    base_url = _stash_url.rstrip("/")
    api_key = _stash_api_key

    if not base_url:
        raise HTTPException(status_code=400, detail="STASH_URL env var not set")

    # Fetch image info from Stash
    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(base_url, api_key)
    image_data = await stash_client.get_image_by_id(request.image_id)

    if not image_data:
        raise HTTPException(status_code=404, detail="Image not found")

    image_url = image_data.get("paths", {}).get("image")
    if not image_url:
        raise HTTPException(status_code=400, detail="Image has no image path")

    # Fetch the image
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = {"ApiKey": api_key} if api_key else {}
            response = await client.get(image_url, headers=headers)
            response.raise_for_status()
            image = await asyncio.to_thread(load_image, response.content, SCAN_MAX_SIDE)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch image: {e}")

    # Run recognition
    try:
        async with _gpu_compute_lock():
            results = _recognizer.recognize_image(
                image,
                top_k=request.top_k,
                max_distance=request.max_distance,
                min_face_confidence=request.min_face_confidence,
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {e}")

    # Fetch missing images from StashBox
    all_matches = [m for r in results for m in r.matches]
    await _fetch_missing_images(all_matches)

    faces = []
    img_h, img_w = image.shape[:2]

    for result in results:
        bbox = result.face.bbox
        face_box = FaceBox(
            x=int(bbox["x"]),
            y=int(bbox["y"]),
            width=int(bbox["w"]),
            height=int(bbox["h"]),
            confidence=result.face.confidence,
        )

        matches = [_match_to_response(m) for m in result.matches]

        faces.append(FaceResult(box=face_box, matches=matches))

    # Save fingerprint
    save_image_fingerprints(None, [(request.image_id, (img_h, img_w), results)], _db_manifest.get("version"))

    return IdentifyResponse(faces=faces, face_count=len(faces))


@router.post("/identify/gallery", response_model=GalleryIdentifyResponse)
async def identify_gallery(
    request: GalleryIdentifyRequest, _=Depends(_refuse_if_low_memory), __=Depends(require_db_available),
):
    """
    Identify all performers across a gallery.
    Processes each image, aggregates results per-performer, and stores fingerprints.
    """
    return await identify_gallery_images(request)


@dataclass
class _GalleryScan:
    """A running (or the last) scan of one gallery, for the status endpoint."""
    manual: bool = False  # started from the gallery page, so it can be stopped there
    running: bool = True
    waiting_for: Optional[str] = "its turn"  # None once it is actually scanning
    stop: bool = False
    done: int = 0
    total: int = 0
    started: Optional[float] = None  # when the first image was reached
    error: Optional[str] = None
    task: Optional[asyncio.Task] = None  # keeps the task referenced while it runs


# In memory only: a restart ends every scan, finished results are in the database.
_gallery_scans: dict[str, _GalleryScan] = {}


_SCAN_WAIT_INTERVAL = 1.0

MIN_GALLERY_FACE_SIZE = 40  # pixels
_MAX_READ_AHEAD_BYTES = 100 * 1024 ** 2
GALLERY_CHUNK_SIZE = 2 * DETECTION_POOL_SIZE  # images per map_parallel() call; live requests wait for one at most


def _gallery_scan_blocker(scan: _GalleryScan) -> Optional[str]:
    """What has to finish before this scan may begin, or None. One gallery is
    scanned at a time: manual scans in the order they were started, and ahead
    of the background task's next gallery."""
    is_ahead = True  # of `scan` in starting order
    for other in _gallery_scans.values():
        if other is scan:
            is_ahead = False
        elif other.running and (
            other.waiting_for is None or (other.manual and (is_ahead or not scan.manual))
        ):
            return "another gallery scan"
    if scan.manual:
        import queue_router
        from job_models import JOB_REGISTRY, ResourceType
        jobs = queue_router._queue_manager.get_status()["running_jobs"] if queue_router._queue_manager else []
        for job in jobs:
            defn = JOB_REGISTRY.get(job["type"])
            # The gallery task takes turns with manual scans, see above
            if defn and defn.resource == ResourceType.GPU and defn.type_id != "gallery_face_match":
                return defn.display_name
    return None


class GalleryScanStatus(BaseModel):
    running: bool = Field(description="Scanning, or waiting to")
    waiting_for: Optional[str] = Field(None, description="What must finish before this scan begins")
    memory_status: Optional[str] = Field(None, description="Available and needed memory while waiting for free memory")
    manual: bool = False
    done: int = 0
    total: int = 0
    eta_seconds: Optional[float] = None
    error: Optional[str] = Field(None, description="Why the last scan failed")
    result: Optional[GalleryIdentifyResponse] = Field(None, description="Latest finished result; omitted while running")
    finished_at: Optional[str] = Field(None, description="When that result finished (UTC)")


@router.get("/identify/gallery/{gallery_id}/status", response_model=GalleryScanStatus)
async def get_gallery_scan_status(gallery_id: str):
    """Progress of a gallery's running scan (from its page or the background job), or its latest result."""
    scan = _gallery_scans.get(gallery_id)
    if scan and scan.running:
        eta = None
        if scan.done and scan.started:
            eta = (time.time() - scan.started) / scan.done * (scan.total - scan.done)
        return GalleryScanStatus(
            running=True, waiting_for="free memory" if memory_guard.is_paused() else scan.waiting_for,
            memory_status=memory_guard.waiting_reason(), manual=scan.manual, done=scan.done, total=scan.total, eta_seconds=eta,
        )
    db = get_rec_db()
    result, finished_at = db.get_gallery_result(gallery_id)
    if result and result["performers"]:
        result["performers"] = await _performers_to_show(db, gallery_id, result["performers"])
        result["same_person_hints"] = same_person_hints(result["performers"])
    return GalleryScanStatus(
        running=False, error=scan.error if scan else None, result=result, finished_at=finished_at,
    )


async def _performers_to_show(db, gallery_id: str, performers: list[dict]) -> list[dict]:
    rec = db.get_recommendation_for_target("gallery_face_match", "gallery", gallery_id)
    dismissed = gallery_dismissals(db, gallery_id, rec)
    candidates = []
    for p in performers:
        c = candidate_from_result(p)
        candidates.append({**p, **c, "status": "pending" if dismissed.isdisjoint(person_ids(c)) else "dismissed"})
    combined = await view_candidates(db, candidates)
    return [
        {**c, "performer_id": c["stashdb_id"], "linked_universal_ids": c["linked_universal_ids"] or [],
         "aliases": c["aliases"] or []} for c in combined
    ]


def spread(items: list, count: int = 4) -> list:
    """`count` evenly spaced items, always with the first and the last."""
    if len(items) <= count:
        return list(items)
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


@router.get("/identify/gallery/{gallery_id}/faces")
async def gallery_faces(
    gallery_id: str, performer_id: list[str] = Query(description="Every record of the person"), pictures: bool = False,
):
    """A few clear faces of one performer in this gallery, from the best to the worst match: the bad ones reveal a
    mix-up. With `pictures` each comes with its picture, and those without a usable one are left out."""
    gallery = await get_stash_client().get_gallery_by_id(gallery_id)
    if not gallery:
        raise HTTPException(status_code=404, detail="Gallery not found")
    faces = get_rec_db().get_performer_faces([str(img["id"]) for img in gallery["images"]], performer_id)
    if any(f["quality"] is None for f in faces):
        # Found by an old version: only checked when its picture is requested, and weak matches are often no face
        faces = faces[:max(4, len(faces) // 2)]
    faces = [f for f in faces if f["quality"] is None or f["quality"] >= CLEAR_FACE]
    faces = [
        {"image_id": f["image_id"], "performer_id": f["performer_id"],
         "confidence": max(0.0, min(1.0, 1.0 - (f["distance"] if f["distance"] is not None else 1.0)))}
        for f in spread(faces)
    ]
    if not pictures:
        return {"faces": faces}
    shown, error = [], None
    for f in faces:  # one after the other: those of an opened gallery shouldn't wait for others loaded in advance
        try:
            data = await face_picture(f["image_id"], f["performer_id"])
            shown.append({**f, "data_uri": f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"})
        except Exception as e:  # noqa: BLE001
            if getattr(e, "status_code", None) != 404:
                logger.warning("Could not load a face picture from image %s: %r", f["image_id"], e)
                error = e
    if error and not shown:
        raise error if isinstance(error, HTTPException) else HTTPException(502, "The images could not be loaded")
    return {"faces": shown}


_FACE_CROP_SIZE = 256
_PORTRAIT_SIZE = 1200
_face_crop_slots = asyncio.Semaphore(2)  # originals can be huge


def portrait_box(size: tuple[int, int], x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
    """A 2:3 box for a profile photo: head and shoulders around a face, moved or shrunk to stay inside the image."""
    height = min(3 * max(w, h), size[1], size[0] * 1.5)
    width = height * 2 / 3
    left = min(max(x + w / 2 - width / 2, 0), size[0] - width)
    top = min(max(y + h / 2 - 0.4 * height, 0), size[1] - height)
    return round(left), round(top), round(left + width), round(top + height)


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    return shared / ((a[2] * a[3] + b[2] * b[3] - shared) or 1)


def _find_face_again(detected: list[DetectedFace], stored: tuple, img_w: int, img_h: int) -> tuple[tuple, float]:
    """Correct position and quality of a face saved by an old version, which stored tilted faces as they were in the
    rotated copy. Quality 0 if it isn't found anymore."""
    best, result = 0.5, (stored, 0.0)
    for face in detected:
        position = face_position(face.bbox, img_w, img_h)
        if not position:
            continue
        as_stored = face_position({**face.bbox, "rotation_applied": 0}, img_w, img_h)
        overlap = max(_overlap(position, stored), _overlap(as_stored, stored))
        if overlap > best:
            best, result = overlap, (position, face_quality(face))
    return result


async def _check_old_face(face: dict, img: np.ndarray) -> dict:
    """Look for a face saved by an old version again, once, and remember the outcome."""
    _refuse_if_low_memory()
    with memory_guard.in_use():
        await _require_models()
        async with _gpu_compute_lock():
            detected = await asyncio.to_thread(_detector.generator.detect_faces, img)
    keys = ("bbox_x", "bbox_y", "bbox_w", "bbox_h")
    height, width = img.shape[:2]
    position, quality = _find_face_again(detected, tuple(face[k] for k in keys), width, height)
    get_rec_db().update_performer_face(face["image_id"], face["performer_id"], position, quality)
    return {**face, **dict(zip(keys, position)), "quality": quality}


async def face_picture(image_id: str, performer_id: str, portrait: bool = False) -> bytes:
    """JPEG of the face a performer was recognized by in an image: a small close-up, or a photo for their profile."""
    face = next(iter(get_rec_db().get_performer_faces([image_id], [performer_id])), None)
    image = await get_stash_client().get_image_by_id(image_id) if face else None
    url = ((image or {}).get("paths") or {}).get("image")
    if not url:
        raise HTTPException(status_code=404, detail="Face not found")

    def crop(pixels: np.ndarray) -> bytes:
        img = Image.fromarray(pixels)
        box = (face["bbox_x"] * img.width, face["bbox_y"] * img.height,
               face["bbox_w"] * img.width, face["bbox_h"] * img.height)
        sub = img.crop(portrait_box(img.size, *box)) if portrait else _crop_face(img, *box)
        side = _PORTRAIT_SIZE if portrait else _FACE_CROP_SIZE
        sub.thumbnail((side, side))
        buf = io.BytesIO()
        sub.save(buf, format="JPEG", quality=90 if portrait else 85)
        return buf.getvalue()

    async with _face_crop_slots:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url, headers={"ApiKey": _stash_api_key} if _stash_api_key else {})
            resp.raise_for_status()
        pixels = await asyncio.to_thread(load_image, resp.content, SCAN_MAX_SIDE)  # the same size as in the scan
        if face["quality"] is None:
            face = await _check_old_face(face, pixels)
        if face["quality"] < CLEAR_FACE:
            raise HTTPException(status_code=404, detail="No clear face in this image")
        return await asyncio.to_thread(crop, pixels)


@router.get("/gallery-face-crop/{image_id}/{performer_id}")
async def gallery_face_crop(image_id: str, performer_id: str):
    return Response(content=await face_picture(image_id, performer_id), media_type="image/jpeg")


class GalleryDismissRequest(BaseModel):
    key: str
    dismissed: bool = True


@router.post("/identify/gallery/{gallery_id}/dismiss")
async def dismiss_gallery_performer(gallery_id: str, request: GalleryDismissRequest):
    """Dismiss (or restore) a performer for this gallery, also in Gallery Face Recommendations."""
    return {"success": True, "status": dismiss_in_gallery(get_rec_db(), gallery_id, request.key, request.dismissed)}


@router.post("/identify/gallery/{gallery_id}/start", response_model=GalleryScanStatus)
async def start_gallery_scan(gallery_id: str):
    """Scan a gallery in the background. Does nothing if it is already being scanned."""
    current = _gallery_scans.get(gallery_id)
    if not (current and current.running):
        scan = _GalleryScan(manual=True)
        _register_gallery_scan(gallery_id, scan)
        scan.task = asyncio.create_task(_run_manual_gallery_scan(gallery_id, scan))
    return await get_gallery_scan_status(gallery_id)


@router.post("/identify/gallery/{gallery_id}/stop", response_model=GalleryScanStatus)
async def stop_gallery_scan(gallery_id: str):
    """Stop a scan started from the gallery page, after its current image."""
    scan = _gallery_scans.get(gallery_id)
    if scan and scan.running:
        if not scan.manual:
            raise HTTPException(status_code=409, detail="This scan belongs to the background task; stop it in Operations")
        scan.stop = True
    return await get_gallery_scan_status(gallery_id)


def _register_gallery_scan(gallery_id: str, scan: _GalleryScan) -> None:
    _gallery_scans.pop(gallery_id, None)  # re-insert at the end, the order is the queue
    _gallery_scans[gallery_id] = scan


async def _run_manual_gallery_scan(gallery_id: str, scan: _GalleryScan) -> None:
    try:
        await load_when_memory_allows(require_db_available, lambda: scan.stop)
        result = await identify_gallery_images(GalleryIdentifyRequest(gallery_id=gallery_id), scan=scan)
        if result.total_images and not result.images_processed and not scan.stop:
            scan.error = result.errors[0] if result.errors else "No image could be read"
    except Exception as e:
        scan.error = str(getattr(e, "detail", None) or e) or type(e).__name__
        logger.warning("Scan of gallery %s failed: %s", gallery_id, scan.error)
    finally:
        scan.running = False


async def identify_gallery_images(
    request: GalleryIdentifyRequest,
    should_stop: Callable[[], bool] = lambda: False,
    on_image: Callable[[int, int], None] = lambda done, total: None,
    scan: Optional[_GalleryScan] = None,
    before_search: Optional[Callable[[], Awaitable[None]]] = None,
) -> GalleryIdentifyResponse:
    """Scan a gallery, tracking progress and storing the result for the status
    endpoint. Shared by the endpoints above and the background job
    (analyzers/gallery_face_match.py). should_stop is checked between images;
    on_image(done, total) reports progress. before_search is awaited once all
    faces are found, before the performer database is needed; other galleries
    may be scanned meanwhile."""
    gallery_id = request.gallery_id
    scan = scan or _GalleryScan()
    current = _gallery_scans.get(gallery_id)
    if current and current is not scan and current.running:
        raise HTTPException(status_code=409, detail="This gallery is already being scanned")
    if current is not scan:
        _register_gallery_scan(gallery_id, scan)

    stopped = GalleryIdentifyResponse(
        gallery_id=gallery_id, total_images=0, images_processed=0, faces_detected=0, performers=[], incomplete=True,
    )

    def stopping() -> bool:
        return scan.stop or should_stop()

    def progress(done: int, total: int) -> None:
        scan.started = scan.started or time.time()
        scan.done, scan.total = done, total
        on_image(done, total)

    try:
        # No await between the last check and clearing waiting_for, so two scans can't both begin
        while blocker := _gallery_scan_blocker(scan):
            scan.waiting_for = blocker
            if stopping():
                return stopped
            await asyncio.sleep(_SCAN_WAIT_INTERVAL)
        scan.waiting_for = None
        found = await _detect_gallery_faces(request, stopping, progress)
        if found.incomplete and stopping():
            return stopped
        if before_search:
            scan.waiting_for = "the other galleries of this round"
            await before_search()
            scan.waiting_for = None
        result = await _match_gallery_faces(request, found, stopping)
        # A stopped or completely failed scan must not replace an earlier good result
        if not (result.incomplete and stopping()) and (result.images_processed or not result.total_images):
            db = get_rec_db()
            db.save_gallery_result(gallery_id, result.model_dump())
            # Gallery Face Recommendations saves its own scans
            rec = db.get_recommendation_for_target("gallery_face_match", "gallery", gallery_id) if scan.manual else None
            if rec and rec.status == "pending":
                refresh_pending(db, rec, result)
        return result
    finally:
        scan.running = False


@dataclass
class _GalleryFaces:
    """What was found in a gallery's images, before searching the performer database."""
    total_images: int
    # (image id, (height, width), faces with their embeddings but without pixels)
    images: list[tuple[str, tuple[int, int], list[DetectedFace]]] = dataclass_field(default_factory=list)
    errors: list[str] = dataclass_field(default_factory=list)
    incomplete: bool = False


async def _detect_gallery_faces(
    request: GalleryIdentifyRequest, should_stop: Callable[[], bool], on_image: Callable[[int, int], None],
) -> _GalleryFaces:
    """Find the faces in all images of a gallery. Needs the models only, not the performer database."""
    base_url = _stash_url.rstrip("/")
    api_key = _stash_api_key

    if not base_url:
        raise HTTPException(status_code=400, detail="STASH_URL env var not set")

    # Fetch gallery info from Stash
    from stash_client_unified import StashClientUnified
    stash_client = StashClientUnified(base_url, api_key)
    gallery_data = await stash_client.get_gallery_by_id(request.gallery_id)

    if not gallery_data:
        raise HTTPException(status_code=404, detail="Gallery not found")

    images = gallery_data.get("images", [])
    found = _GalleryFaces(total_images=len(images))
    print(f"[identify_gallery] === START gallery_id={request.gallery_id}, {len(images)} images ===")
    t_start = next_log = time.monotonic()

    def detect(gen, data):
        """One image, in a worker thread. An error is returned, so it doesn't fail the other images."""
        if isinstance(data, Exception):
            return data
        try:
            image = load_image(data, SCAN_MAX_SIDE)
            faces = [
                f for f in gen.detect_faces(image, min_confidence=request.min_face_confidence)
                if f.bbox["w"] >= MIN_GALLERY_FACE_SIZE and f.bbox["h"] >= MIN_GALLERY_FACE_SIZE
            ]
            for face in faces:
                face.image = None  # a view that would keep the whole image in memory
            return image.shape[:2], faces
        except Exception as e:  # noqa: BLE001
            return e

    async with httpx.AsyncClient(timeout=30.0) as client:
        async def fetch(img):
            try:
                url = img.get("paths", {}).get("image")
                if not url:
                    raise ValueError("no URL")
                resp = await client.get(url, headers={"ApiKey": api_key} if api_key else {})
                resp.raise_for_status()
                return resp.content
            except Exception as e:  # noqa: BLE001
                return e

        chunks = [images[i:i + GALLERY_CHUNK_SIZE] for i in range(0, len(images), GALLERY_CHUNK_SIZE)]

        def fetch_chunk(i):
            """Download ahead, so detection never waits for it. Only decoded in the workers: pixels are large."""
            return asyncio.gather(*(fetch(img) for img in chunks[i])) if i < len(chunks) else None

        upcoming = fetch_chunk(0)
        try:
            for i, chunk in enumerate(chunks):
                if should_stop() or not await memory_guard.wait(should_stop):
                    found.incomplete = True
                    break
                on_image(i * GALLERY_CHUNK_SIZE, len(images))
                if i and time.monotonic() >= next_log:
                    next_log = time.monotonic() + 10
                    print(f"[identify_gallery] [{time.monotonic() - t_start:.1f}s] gallery_id={request.gallery_id}: "
                          f"searched {i * GALLERY_CHUNK_SIZE}/{len(images)} images for faces")
                downloads = await (upcoming or fetch_chunk(i))
                # Very large files are not kept twice
                size = sum(len(data) for data in downloads if isinstance(data, bytes))
                upcoming = fetch_chunk(i + 1) if size < _MAX_READ_AHEAD_BYTES else None
                try:
                    if not await load_when_memory_allows(_require_models, should_stop):
                        found.incomplete = True
                        break
                    # Per chunk, not just per request: keeps the idle timer from
                    # unloading the models mid-scan, and reloads them if they were.
                    with memory_guard.in_use():
                        await _require_models()
                        async with _gpu_compute_lock():
                            # Off the event loop, so the sidecar keeps responding during a long scan
                            outcomes = await asyncio.to_thread(_detector.map_parallel, detect, downloads)
                except Exception as e:  # noqa: BLE001
                    outcomes = [e] * len(chunk)
                for img, outcome in zip(chunk, outcomes):
                    if isinstance(outcome, Exception):
                        # Stash or the face models being unavailable says nothing about
                        # the image; an unreadable image fails the same way every time.
                        if isinstance(outcome, (httpx.TransportError, HTTPException)):
                            found.incomplete = True
                        found.errors.append(f"Image {img['id']}: {str(outcome)[:100]}")
                        print(f"[identify_gallery] Error processing image {img['id']}: {outcome}")
                    else:
                        found.images.append((img["id"], *outcome))
        finally:
            if upcoming:
                upcoming.cancel()
    return found


def _search_gallery_faces(request: GalleryIdentifyRequest, found: _GalleryFaces) -> list[list[RecognitionResult]]:
    """Search the performer database for all faces of a gallery at once. Results per image."""
    config = MatchingConfig(max_results=request.top_k, max_distance=request.max_distance, apply_user_links=False)
    embeddings = [face.embedding for _, _, faces in found.images for face in faces]
    local_index = _recognizer.local_performer_index
    with prefetched_searches(
        [(_recognizer.index, embeddings), (local_index.index if local_index else None, embeddings)], config.query_k,
    ):
        results = []
        for _, _, faces in found.images:
            results.append([])
            for face in faces:
                embedding = FaceEmbedding(embedding=face.embedding)
                matches, _, _ = _recognizer.recognize_face_v2(face, config, embedding=embedding)
                results[-1].append(RecognitionResult(face=face, matches=matches, embedding=embedding))
        return results


async def _match_gallery_faces(
    request: GalleryIdentifyRequest, found: _GalleryFaces, should_stop: Callable[[], bool],
) -> GalleryIdentifyResponse:
    """Identify the faces found by _detect_gallery_faces(). Needs the performer database only."""
    total_images = found.total_images
    appearances_of: dict[str, list[tuple[str, PerformerMatch]]] = defaultdict(list)  # person -> (image id, match)
    faces_of: dict[str, list[np.ndarray]] = defaultdict(list)
    average_faces: dict[str, np.ndarray] = {}  # universal id -> normalized
    images_processed = len(found.images)
    total_faces = sum(len(faces) for _, _, faces in found.images)
    errors, incomplete = found.errors, found.incomplete

    all_results = []
    if total_faces:
        while _db_update_running():
            await asyncio.sleep(1)
        if not await load_when_memory_allows(_require_database, should_stop):
            return GalleryIdentifyResponse(
                gallery_id=request.gallery_id, total_images=total_images, images_processed=0, faces_detected=0,
                performers=[], incomplete=True,
            )
        with memory_guard.in_use():
            await _require_database()
            all_results = await asyncio.to_thread(_search_gallery_faces, request, found)

    all_results = all_results or [[]] * images_processed
    # Off the event loop: at the end of a round this happens for thousands of images
    await asyncio.to_thread(
        save_image_fingerprints, request.gallery_id,
        [(img_id, shape, results) for (img_id, shape, _), results in zip(found.images, all_results)],
        _db_manifest.get("version"),
    )

    endpoint_domains = _recognizer._configured_endpoint_domains() if total_faces else []
    # Without the user's merges (see MatchingConfig.apply_user_links)
    link_index = _recognizer_link_index(_recognizer, user_links=False) if total_faces else {}
    for (img_id, _, _), results in zip(found.images, all_results):
        for result in results:
            if result.matches:
                best = result.matches[0]
                person = _canonical_identity(best, link_index) or best.stashdb_id
                appearances_of[person].append((img_id, best))
                faces_of[person].append(result.embedding.embedding)

    # Aggregate results
    performers = []
    for person, appearances in appearances_of.items():
        matches = [match for _, match in appearances]
        distances = [m.combined_score for m in matches]
        image_ids = list(dict.fromkeys(img_id for img_id, _ in appearances))
        image_count = len(image_ids)
        best_distance = min(distances)

        # Filter: 2+ appearances OR single match with distance < 0.4
        if image_count < 2 and best_distance >= 0.4:
            continue

        # The best match of each record this person was found as
        records: dict[str, PerformerMatch] = {}
        for match in sorted(matches, key=lambda m: m.combined_score):
            records.setdefault(match.universal_id, match)
        shown = _pick_priority_match(list(records.values()), endpoint_domains) if len(records) > 1 else matches[0]
        shown = records[shown.universal_id]
        known = [u for uid, m in records.items() for u in (uid, *(getattr(m, "linked_universal_ids", None) or []))]
        linked = [*known, *(u for uid in known for u in link_index.get(uid, []))]

        average = np.mean(faces_of[person], axis=0)
        average_faces[shown.universal_id] = average / (np.linalg.norm(average) or 1.0)
        local_id = next(filter(None, (getattr(m, "local_performer_id", None) for m in records.values())), None)
        aliases = [name for uid in dict.fromkeys(linked) for name in _recognizer.aliases.get(uid, [])]
        if local_id and _recognizer.local_performer_index:
            aliases += _recognizer.local_performer_index.mapping.get(str(local_id), {}).get("aliases") or []

        performers.append(GalleryPerformerResult(
            performer_id=shown.stashdb_id,
            name=shown.name,
            best_distance=best_distance,
            avg_distance=sum(distances) / len(distances),
            confidence=max(0.0, min(1.0, 1.0 - best_distance)),
            image_count=image_count,
            image_ids=image_ids,
            country=shown.country,
            image_url=shown.image_url,
            endpoint=_extract_endpoint(shown.universal_id),
            local_performer_id=local_id,
            disambiguation=get_disambiguation(shown.universal_id),
            universal_id=shown.universal_id,
            source=getattr(shown, "source", None),
            catalogue_url=getattr(shown, "catalogue_url", None),
            profile_url=getattr(shown, "profile_url", None),
            original_name=getattr(shown, "original_name", None),
            aliases=list(dict.fromkeys([*(m.name for m in records.values() if m.name != shown.name), *aliases])),
            member_ids=list(dict.fromkeys(m.stashdb_id for m in records.values())),
            linked_universal_ids=list(dict.fromkeys(linked)),
        ))

    for p in performers:
        p.face_distances = {
            uid: round(distance, 2) for uid, face in average_faces.items()
            if uid != p.universal_id and (distance := 1.0 - float(face @ average_faces[p.universal_id])) < DIFFERENT_FACES}

    # Sort by image count desc, then best distance asc
    performers.sort(key=lambda p: (-p.image_count, p.best_distance))

    top_names = [p.name for p in performers[:3]]
    print(f"[identify_gallery] === DONE gallery_id={request.gallery_id} === "
          f"{images_processed}/{total_images} images, {total_faces} faces, "
          f"{len(performers)} performers: {', '.join(top_names)}")

    return GalleryIdentifyResponse(
        gallery_id=request.gallery_id,
        total_images=total_images,
        images_processed=images_processed,
        faces_detected=total_faces,
        performers=performers,
        errors=errors[:10],
        incomplete=incomplete or (total_images > 0 and images_processed == 0),
    )


def _cluster_and_match(
    all_results: list[tuple[int, RecognitionResult]], request: "SceneIdentifyRequest",
    frame_timestamps: Optional[dict[int, float]] = None,
    frame_native_size: Optional[tuple[int, int]] = None,
) -> list["PersonResult"]:
    """Run the configured matching_mode (hybrid/frequency/cluster) over
    already-detected+embedded+matched results. Shared by the cache
    fast-path, the full ffmpeg pipeline, and sprite-only identification --
    factored out so all three stay in sync instead of duplicating this
    dispatch/dedup logic three times.

    frame_timestamps (frame_index -> timestamp_sec) is only available from
    the live ffmpeg-extraction path (identify_scene's main body) -- threaded
    into both the plain "cluster" branch's aggregate_matches() call below
    and into hybrid_matching() (which resolves timestamps via its own
    internal cluster component -- see its docstring); "frequency" mode has
    no per-frame-cluster concept to resolve timestamps from, so it's not
    threaded there. See aggregate_matches's own docstring for why this is
    live-extraction-only in the first place.

    frame_native_size (the original, unrotated frame's own (width, height))
    is threaded the exact same way, for de-rotating a rotation-corrected
    detection's bbox back to this frame's own coordinate space -- see
    _derotate_bbox's own docstring in scene_matcher.py. Not available from
    every caller (the cache fast-path fetches it separately, the sprite-
    only path never has a video frame at all to size), hence Optional all
    the way down; a caller without it just gets the pre-existing "omit a
    rotation-corrected bbox" behavior, not an error."""
    if request.matching_mode == "hybrid":
        return hybrid_matching(
            all_results, _recognizer,
            cluster_threshold=request.cluster_threshold,
            top_k=request.top_k * 2, max_distance=request.max_distance,
            frame_timestamps=frame_timestamps, frame_native_size=frame_native_size,
        )
    elif request.matching_mode == "frequency":
        return clustered_frequency_matching(
            all_results, _recognizer,
            cluster_threshold=request.cluster_threshold,
            top_k=request.top_k, max_distance=request.max_distance,
            scene_performer_stashdb_ids=request.scene_performer_stashdb_ids,
        )

    clusters = cluster_faces_by_person(all_results, _recognizer, distance_threshold=request.cluster_threshold)
    clusters = merge_clusters_by_match(clusters)
    persons = []
    used_performers: set[str] = set()
    all_persons = []
    for person_id, cluster in enumerate(clusters):
        aggregated_matches = aggregate_matches(
            cluster, top_k=request.top_k, frame_timestamps=frame_timestamps, frame_native_size=frame_native_size,
        )
        all_persons.append((len(cluster), PersonResult(
            person_id=person_id, frame_count=len(cluster),
            best_match=aggregated_matches[0] if aggregated_matches else None,
            all_matches=aggregated_matches,
        )))
    all_persons.sort(key=lambda x: x[0], reverse=True)
    for _, person in all_persons:
        if person.best_match:
            if person.best_match.stashdb_id in used_performers:
                for alt_match in person.all_matches[1:]:
                    if alt_match.stashdb_id not in used_performers:
                        person.best_match = alt_match
                        used_performers.add(alt_match.stashdb_id)
                        break
                else:
                    person.best_match = None
            else:
                used_performers.add(person.best_match.stashdb_id)
        person.all_matches = [m for m in person.all_matches if m.stashdb_id not in used_performers or m.stashdb_id == (person.best_match.stashdb_id if person.best_match else None)]
        persons.append(person)
    for i, person in enumerate(persons):
        person.person_id = i
    return persons


def _reconstruct_from_cached_faces(
    cached_faces: list[dict], match_config: "MatchingConfig",
) -> list[tuple[int, RecognitionResult]]:
    """Rebuild (frame_index, RecognitionResult) tuples from cached
    scene_face_embeddings rows -- shared by the video-frame cache-hit path
    (_identify_scene_from_cache) and the sprite-tile cache-hit path (see
    _prepare_scene_identify), since both reconstruct the identical shape
    from the same table, just filtered to a different is_sprite value."""
    results: list[tuple[int, RecognitionResult]] = []
    embeddings = [np.frombuffer(row["embedding"], dtype=np.float32) for row in cached_faces]
    local_index = getattr(_recognizer, "local_performer_index", None)
    # One batched search per index for the whole scene instead of one query per cached face (see
    # matching.prefetched_searches) -- the index queries were over half of re-matching a cached scene.
    with prefetched_searches(
        [(_recognizer.index, embeddings), (local_index.index if local_index else None, embeddings)],
        match_config.query_k,
    ):
        for row, vec in zip(cached_faces, embeddings):
            bbox = json.loads(row["bbox_json"])
            face = DetectedFace(image=None, bbox=bbox, confidence=row["confidence"], yaw=row["yaw"], embedding=None)
            embedding = FaceEmbedding(embedding=vec)
            matches, _match_result, _ = _recognizer.recognize_face_v2(face, match_config, embedding=embedding)
            results.append((row["frame_index"], RecognitionResult(face=face, matches=matches, embedding=embedding)))
    return results


async def _process_sprite_frames(
    base_url: str, scene_id: str, api_key: str,
    min_face_size: int, min_face_confidence: float, match_config: "MatchingConfig",
    t_start: float,
) -> Optional[tuple[list[tuple[int, RecognitionResult]], list[dict]]]:
    """Fetch the scene's sprite/VTT sheet, crop each tile, and run the same
    detect -> batch-embed -> match pipeline used for ffmpeg frames and the
    screenshot. Each detected face gets its own unique negative frame_index
    (-2, -3, -4, ... -- distinct per face, mirroring the -1 sentinel used
    for screenshot faces but never shared the way a single -2 constant used
    to be) specifically so its real tile timestamp survives into
    frame_timestamps and can resolve a jump-to-frame button, the same as a
    video frame's own frame_index does -- a shared sentinel meant every
    sprite match collapsed onto one dict key, permanently losing all but
    one candidate's timestamp.

    Returns (results, cache_rows) -- cache_rows are what the caller should
    persist via save_face_signal_cache(..., is_sprite=True) plus
    mark_sprite_cache_checked(), so this detection cost (real, if smaller
    than a full video pass) is paid once per scene rather than on every
    identify call, the same way video-frame results already are cached.

    Returns None (not a cache-worthy result) if the sprite sheet itself
    couldn't be fetched (e.g. Stash hasn't generated one for this scene
    yet) -- that's a transient "not ready", not "checked, no faces", and
    must not be marked as checked or a scene whose sprite gets generated
    later would be stuck looking sprite-less forever. An empty ([], [])
    IS cache-worthy: the sheet fetched fine and detection genuinely found
    nothing.
    """
    try:
        # Stash's REST route for sprite/vtt files is keyed by the file
        # checksum (e.g. /scene/<checksum>_sprite.jpg), not the numeric
        # scene ID -- these absolute URLs must come from the scene's own
        # paths, not be constructed from scene_id.
        async with httpx.AsyncClient(timeout=15.0) as client:
            gql_query = {
                "query": f'{{ findScene(id: "{scene_id}") {{ paths {{ sprite vtt }} }} }}'
            }
            headers = {"ApiKey": api_key, "Content-Type": "application/json"}
            response = await client.post(f"{base_url}/graphql", json=gql_query, headers=headers)
            response.raise_for_status()
            paths = response.json().get("data", {}).get("findScene", {}).get("paths") or {}
            sprite_url = paths.get("sprite")
            vtt_url = paths.get("vtt")

        if not sprite_url or not vtt_url:
            print(f"[identify_scene] [{time.time()-t_start:.1f}s] Sprite: scene has no sprite/vtt paths yet")
            return None

        sprite_frames = await fetch_sprite_from_stash(
            sprite_url, vtt_url, api_key, max_frames=face_config.SPRITE_MAX_FRAMES,
        )
    except Exception as e:
        print(f"[identify_scene] [{time.time()-t_start:.1f}s] Sprite fetch failed (scene may have no sprite generated yet): {e}")
        return None

    if not sprite_frames:
        return None

    detected: list[tuple[float, "DetectedFace", "np.ndarray"]] = []
    # Sprite tiles are all one fixed size per scene (Stash generates a
    # uniform grid), but a trailing tile can be shorter if the video's
    # duration doesn't divide evenly -- take the max across the batch so
    # every tile fits (a shorter tile just gets a little more letterbox
    # padding, still far smaller than the fixed default). See
    # set_det_size_for_dims's docstring for why this is worth doing at all.
    tile_w = max(sf.image.shape[1] for sf in sprite_frames)
    tile_h = max(sf.image.shape[0] for sf in sprite_frames)
    async with _gpu_compute_lock():
        _recognizer.set_det_size_for_dims(tile_w, tile_h)
        try:
            per_tile_faces = await asyncio.to_thread(
                _recognizer.detect_faces_parallel,
                [sf.image for sf in sprite_frames],
                min_face_confidence,
            )
        finally:
            # det_size is process-wide shared state -- must be back to the
            # production default before any other caller can acquire this
            # lock, or a real video-frame identify would silently detect at
            # sprite scale. See set_det_size_for_dims's docstring.
            _recognizer.reset_det_size()
    for sf, faces in zip(sprite_frames, per_tile_faces):
        for face in faces:
            if face.bbox["w"] >= min_face_size and face.bbox["h"] >= min_face_size:
                detected.append((sf.timestamp, face, sf.image))

    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Sprite: {len(sprite_frames)} tiles, {len(detected)} usable faces")
    if not detected:
        return [], []

    # get_embeddings_batch is pure Python (reads embeddings buffalo_l
    # already computed during detect_faces_parallel above), no separate GPU
    # call -- doesn't need _gpu_compute_lock.
    embeddings = _recognizer.generator.get_embeddings_batch([face for _, face, _ in detected])

    extra_results: list[tuple[int, RecognitionResult]] = []
    cache_rows: list[dict] = []
    for i, ((timestamp, face, tile_image), embedding) in enumerate(zip(detected, embeddings)):
        matches, _, _ = _recognizer.recognize_face_v2(face, match_config, embedding=embedding)
        sprite_frame_index = -2 - i
        extra_results.append((sprite_frame_index, RecognitionResult(face=face, matches=matches, embedding=embedding)))
        cache_rows.append({
            "frame_index": sprite_frame_index,
            "bbox": face.bbox,
            "confidence": face.confidence,
            "yaw": face.yaw,
            "embedding": np.asarray(embedding.embedding, dtype=np.float32).tobytes(),
            "timestamp_sec": timestamp,
        })

    return extra_results, cache_rows


async def _fetch_scene_native_size(scene_id: str) -> Optional[tuple[int, int]]:
    """The original video file's own (width, height), for de-rotating a
    rotation-corrected detection's bbox back to the frame it was actually
    extracted from (see _derotate_bbox's own docstring in scene_matcher.py)
    -- needed only by the cache fast-path below, which otherwise never
    fetches scene file metadata at all (the whole point of that path is
    skipping everything _extract_scene_frames already paid for on a prior
    run). Best-effort: returns None on any failure (scene not found,
    network hiccup, missing files) rather than raising -- the caller
    already treats a missing frame_native_size as "just omit the
    rotation-corrected box," not an error, same as before this existed."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            gql_query = {
                "query": f'{{ findScene(id: "{scene_id}") {{ files {{ width height }} }} }}'
            }
            headers = {"ApiKey": _stash_api_key, "Content-Type": "application/json"}
            response = await client.post(f"{_stash_url.rstrip('/')}/graphql", json=gql_query, headers=headers)
            response.raise_for_status()
            files = response.json().get("data", {}).get("findScene", {}).get("files") or []
            if not files:
                return None
            width, height = files[0].get("width"), files[0].get("height")
            return (width, height) if width and height else None
    except Exception:
        logger.warning("Could not fetch native size for scene %s", scene_id, exc_info=True)
        return None


def _needs_native_frame_size(all_results) -> bool:
    """True only if some VIDEO-frame face was detected with a rotation correction: the scene's native size is used
    solely to de-rotate such a face's bbox (scene_matcher.aggregate_matches), so for every other scene the Stash
    round trip to fetch it per scene is pure overhead. Sprite results (negative frame_index) never use it."""
    return any(
        idx >= 0 and (getattr(result.face, "bbox", None) or {}).get("rotation_applied", 0.0) != 0.0
        for idx, result in all_results
    )


async def _identify_scene_from_cache(
    request: "SceneIdentifyRequest",
    cache_meta: dict,
    t_start: float,
    extra_results: Optional[list[tuple[int, RecognitionResult]]] = None,
    sprite_timestamps: Optional[dict[int, float]] = None,
) -> "SceneIdentifyResponse":
    """Reconstruct matching inputs from cached face signals and rerun only
    the DB-dependent steps (matching, clustering).

    Skips ffmpeg frame extraction and buffalo_l detection+embedding
    entirely -- reused verbatim from a prior full run on this scene. This is
    what makes a performer-database version bump cheap: is_scene_cache_compatible()
    deliberately doesn't check db_version, so a stale-version scene still
    hits this path and only redoes matching, not detection.

    `extra_results` (optional) are results the caller resolved outside this
    function's own cache read -- sprite results, which live in the same
    scene_face_embeddings table (is_sprite=1) but are read/decided by the
    caller (_prepare_scene_identify) since whether to trust a cached sprite
    result or fetch fresh depends on scene_sprite_cache_status, a check
    that's irrelevant here -- concatenated in before clustering runs.
    `sprite_timestamps` (optional) is the caller's own frame_index ->
    timestamp_sec map for those same sprite results, merged below with the
    video-frame timestamps this function reconstructs from its own cached
    rows -- both are needed since this is the ONLY function that can see
    both halves of a mixed video+sprite match set.
    """
    scene_id_int = int(request.scene_id)

    match_config = MatchingConfig(
        query_k=100,
        max_results=request.top_k * 2,
        max_distance=request.max_distance,
    )

    _set_stage(request.scene_id, "cache_check")
    # is_sprite=False: sprite rows are this function's caller's concern
    # (via extra_results) -- see docstring above.
    cached_faces = load_face_signal_cache(scene_id_int, is_sprite=False)
    # Empty is a legitimate cached result here (this scene genuinely has no
    # detectable faces), not a cache miss -- the caller already confirmed
    # cache_meta exists and is param-compatible before calling this
    # function, and scene_signal_cache/scene_face_embeddings are always
    # written together (see _identify_scene_compute), so a scene can't have
    # one without the other.
    all_results = _reconstruct_from_cached_faces(cached_faces, match_config)
    if extra_results:
        all_results.extend(extra_results)

    # Video-frame rows carry their own timestamp_sec too (see
    # _identify_scene_compute's face_cache_rows) -- reconstructed here the
    # same way sprite_timestamps was built by the caller, then merged so a
    # cache-fast-path re-identify (the common case once a scene has been
    # fingerprinted once) still resolves real jump-to-frame timestamps
    # instead of silently losing them just because detection wasn't redone.
    frame_timestamps = {
        row["frame_index"]: row["timestamp_sec"]
        for row in cached_faces if row.get("timestamp_sec") is not None
    }
    if sprite_timestamps:
        frame_timestamps.update(sprite_timestamps)

    scene_all_matches = [m for _, r in all_results for m in r.matches]
    await _fetch_missing_images(scene_all_matches)

    t_match = time.time()
    _set_stage(request.scene_id, "matching_performers")
    frame_native_size = await _fetch_scene_native_size(request.scene_id) if _needs_native_frame_size(all_results) else None
    persons = _cluster_and_match(
        all_results, request, frame_timestamps=frame_timestamps, frame_native_size=frame_native_size,
    )

    top_names = [p.best_match.name for p in persons[:3] if p.best_match]
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] === DONE (cache) === Top matches: {', '.join(top_names)}")

    # Save the fingerprint even when zero performers matched -- that's a
    # valid, complete result (this scene simply has nobody recognizable in
    # it), not an error. Gating the save on non-empty persons left the
    # pre-emptive "error" status row (written before matching ever runs)
    # permanently in place for any such scene, so it never flipped to
    # "complete" no matter how many times fingerprinting re-ran.
    fingerprint_saved = False
    fingerprint_error = None
    current_db_version = _db_manifest.get("version")
    _set_stage(request.scene_id, "saving_fingerprint")
    fp_id, fp_error = save_scene_fingerprint(
        scene_id=scene_id_int,
        frames_analyzed=cache_meta["frames_analyzed"],
        persons=persons,
        db_version=current_db_version,
        used_sprite=request.use_sprite,
    )
    if fp_id:
        fingerprint_saved = True
    else:
        fingerprint_error = fp_error

    timing_data = {
        "total_ms": round((time.time() - t_start) * 1000),
        "matching_ms": round((time.time() - t_match) * 1000),
    }

    _set_stage(request.scene_id, "done")
    return SceneIdentifyResponse(
        scene_id=request.scene_id,
        frames_analyzed=cache_meta["frames_analyzed"],
        frames_requested=request.num_frames,
        faces_detected=len(all_results),
        faces_after_filter=len(all_results),
        persons=persons,
        errors=[],
        fingerprint_saved=fingerprint_saved,
        fingerprint_error=fingerprint_error,
        timing=timing_data,
        used_cache=True,
    )


@router.post("/identify/scene", response_model=SceneIdentifyResponse)
async def identify_scene(request: SceneIdentifyRequest, _=Depends(_models_for_request)):
    """
    Identify all performers in a scene using ffmpeg frame extraction.

    Extracts full-resolution frames from the video stream using ffmpeg,
    detects faces, clusters them by person, and returns matches.
    """
    return await _identify_scene_impl(request)


@dataclass
class SceneExtractionBundle:
    """Everything the compute half (_identify_scene_compute) needs from the
    decode half (_extract_scene_frames), so the two can run with a
    deliberate gap in between -- see scene_batch_orchestrator.py, which
    runs _extract_scene_frames for a whole batch of >=4K scenes to
    completion before starting compute for any of them, keeping VAAPI
    decode and ROCm/HIP compute from ever overlapping for those scenes."""
    extraction_result: ExtractionResult
    duration_sec: float
    screenshot_url: Optional[str]
    file_info: dict
    extraction_ms: float  # wall time of the ffmpeg extraction call itself


async def _extract_scene_frames(
    request: SceneIdentifyRequest, num_frames: int, t_start: float,
) -> SceneExtractionBundle:
    """Decode half of scene identification: resolves scene info from Stash
    (duration, resolution, screenshot path), decides per-scene hwaccel via
    _scene_needs_vaapi(), and extracts frames via ffmpeg. Pulled out of
    _identify_scene_impl (which still calls this directly for the live
    endpoint / non-batched callers) so scene_batch_orchestrator.py can also
    call it standalone for >=4K scenes -- see SceneExtractionBundle."""
    base_url = _stash_url.rstrip("/")
    api_key = _stash_api_key

    if not check_ffmpeg_available():
        raise HTTPException(status_code=503, detail="ffmpeg not available")

    print(f"[identify_scene] === START scene_id={request.scene_id} ===")
    print(f"[identify_scene] Settings: num_frames={request.num_frames}, min_face_size={request.min_face_size}, max_distance={request.max_distance}, mode={request.matching_mode}")

    # Get scene info from Stash
    screenshot_url = None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            gql_query = {
                "query": f'''{{
                    findScene(id: "{request.scene_id}") {{
                        files {{
                            id
                            duration
                            width
                            height
                        }}
                        paths {{
                            screenshot
                        }}
                    }}
                }}'''
            }
            headers = {"ApiKey": api_key, "Content-Type": "application/json"}
            response = await client.post(f"{base_url}/graphql", json=gql_query, headers=headers)
            response.raise_for_status()
            data = response.json()

            scene_data = data.get("data", {}).get("findScene", {})
            if not scene_data or not scene_data.get("files"):
                raise HTTPException(status_code=404, detail="Scene not found or has no files")

            file_info = scene_data["files"][0]
            duration_sec = file_info.get("duration", 0)
            if not duration_sec:
                raise HTTPException(status_code=400, detail="Scene has no duration")

            # Get screenshot URL if available
            paths = scene_data.get("paths", {})
            screenshot_url = paths.get("screenshot") if paths else None

            print(f"[identify_scene] [{time.time()-t_start:.1f}s] Scene info: duration={duration_sec:.1f}s, resolution={file_info.get('width')}x{file_info.get('height')}, screenshot={'yes' if screenshot_url else 'no'}")

    except httpx.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Failed to query scene: {e}")

    # Resolve frame extraction concurrency from settings
    max_concurrent = 8
    try:
        from settings import get_setting
        max_concurrent = int(get_setting("frame_extraction_concurrency"))
    except (RuntimeError, KeyError):
        pass

    # Configure frame extraction. FFMPEG_HWACCEL is a ceiling ("VAAPI
    # allowed if set at all") -- _scene_needs_vaapi() decides whether this
    # specific scene actually uses it, so below-4K scenes always decode on
    # CPU even when the env var permits VAAPI, keeping GPU video-decode from
    # ever running alongside ROCm/HIP compute for the common case.
    _hwaccel_env = os.environ.get("FFMPEG_HWACCEL", "none").lower().strip()
    _hwaccel_allowed = None if _hwaccel_env in ("none", "", "cpu") else _hwaccel_env
    hwaccel = (
        _hwaccel_allowed
        if _hwaccel_allowed and _scene_needs_vaapi(file_info.get("width"), file_info.get("height"))
        else None
    )

    # VAAPI requires a dynamically-linked ffmpeg to dlopen libva backend
    # plugins at runtime. The mwader static build (/usr/local/bin/ffmpeg)
    # is fully static and cannot load those plugins, so VAAPI silently fails
    # with "Device creation failed". Use the system package (/usr/bin/ffmpeg)
    # instead, which is dynamically linked and works correctly with libva +
    # mesa-va-drivers. CPU and CUDA modes use the static build as normal.
    ffmpeg_path = "/usr/bin/ffmpeg" if hwaccel == "vaapi" else "ffmpeg"

    config = FrameExtractionConfig(
        num_frames=num_frames,
        start_offset_pct=request.start_offset_pct,
        end_offset_pct=request.end_offset_pct,
        min_face_size=request.min_face_size,
        min_face_confidence=request.min_face_confidence,
        max_concurrent_extractions=max_concurrent,
        hwaccel=hwaccel,
        ffmpeg_path=ffmpeg_path,
    )

    # Extract frames using ffmpeg
    _set_stage(request.scene_id, "extracting_frames")
    t_extract = time.time()
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Extracting {request.num_frames} frames...")
    extraction_result = await extract_frames_from_stash_scene(
        stash_url=base_url,
        scene_id=request.scene_id,
        duration_sec=duration_sec,
        api_key=api_key,
        config=config,
    )

    extraction_ms = (time.time() - t_extract) * 1000
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Extracted {len(extraction_result.frames)} frames in {extraction_ms/1000:.1f}s")
    if extraction_result.errors:
        print(f"[identify_scene] Errors: {extraction_result.errors[:3]}")

    return SceneExtractionBundle(
        extraction_result=extraction_result,
        duration_sec=duration_sec,
        screenshot_url=screenshot_url,
        file_info=file_info,
        extraction_ms=extraction_ms,
    )


async def _identify_scene_compute(
    request: SceneIdentifyRequest,
    bundle: SceneExtractionBundle,
    num_frames: int,
    match_config: MatchingConfig,
    scene_id_int: int,
    sprite_extra_results: list[tuple[int, RecognitionResult]],
    t_start: float,
    sprite_timestamps: Optional[dict[int, float]] = None,
) -> "SceneIdentifyResponse":
    """Detect+embed+match+fingerprint half of scene identification, given
    an already-extracted bundle (see _extract_scene_frames). Pulled out of
    _identify_scene_impl (which still calls this directly right after
    _extract_scene_frames for the live endpoint / non-batched callers) so
    scene_batch_orchestrator.py can call it separately, after a deliberate
    gap where an entire batch of >=4K scenes finished decoding first."""
    api_key = _stash_api_key
    extraction_result = bundle.extraction_result
    duration_sec = bundle.duration_sec
    screenshot_url = bundle.screenshot_url
    file_info = bundle.file_info
    frame_timestamps = {f.frame_index: f.timestamp_sec for f in extraction_result.frames}
    if sprite_timestamps:
        frame_timestamps.update(sprite_timestamps)

    # Phase 1: Detect all faces from all frames -- spread across
    # _recognizer's detection pool (recognizer.py's DETECTION_POOL_SIZE
    # generators) instead of one shared generator processing frames
    # sequentially, off the event loop via asyncio.to_thread since
    # detect_faces_parallel() blocks until every frame is done.
    _set_stage(request.scene_id, "analyzing_frames")
    detected_faces: list[tuple[int, "DetectedFace", "np.ndarray"]] = []  # (frame_index, face, frame_image)
    total_faces = 0

    t_face_loop = time.time()
    t_det = time.time()
    async with _gpu_compute_lock():
        per_frame_faces = await asyncio.to_thread(
            _recognizer.detect_faces_parallel,
            [frame.image for frame in extraction_result.frames],
            request.min_face_confidence,
        )
    t_detect_total = time.time() - t_det

    for frame, faces in zip(extraction_result.frames, per_frame_faces):
        for face in faces:
            total_faces += 1
            if face.bbox["w"] >= request.min_face_size and face.bbox["h"] >= request.min_face_size:
                detected_faces.append((frame.frame_index, face, frame.image))

    filtered_faces = len(detected_faces)
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Detection: {t_detect_total:.1f}s | {total_faces} detected, {filtered_faces} after filter")

    # Phase 2: read back embeddings buffalo_l already computed during detection
    t_embed = time.time()
    if detected_faces:
        embeddings = _recognizer.generator.get_embeddings_batch([face for _, face, _ in detected_faces])
    else:
        embeddings = []
    t_embed_total = time.time() - t_embed
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Batch embedding: {t_embed_total:.1f}s for {len(embeddings)} faces ({t_embed_total*1000/max(1,len(embeddings)):.1f}ms/face)")

    # Phase 3: Match each face against the index using pre-computed embeddings
    all_results: list[tuple[int, RecognitionResult]] = []
    t_recognize_total = 0.0

    # Collected alongside matching and persisted via save_face_signal_cache
    # below -- this is what lets a later re-identify (e.g. after a
    # performer-database version bump) skip straight to
    # _identify_scene_from_cache instead of redoing detection+embedding.
    # Video-frame faces only, matching _identify_scene_from_cache's read
    # side -- screenshot/sprite faces are always recomputed fresh (see that
    # function's docstring).
    face_cache_rows: list[dict] = []

    for (frame_idx, face, frame_image), embedding in zip(detected_faces, embeddings):
        t_rec = time.time()
        matches, _match_result, _ = _recognizer.recognize_face_v2(face, match_config, embedding=embedding)
        t_recognize_total += time.time() - t_rec

        result = RecognitionResult(face=face, matches=matches, embedding=embedding)
        all_results.append((frame_idx, result))
        face_cache_rows.append({
            "frame_index": frame_idx,
            "bbox": face.bbox,
            "confidence": face.confidence,
            "yaw": face.yaw,
            "embedding": np.asarray(embedding.embedding, dtype=np.float32).tobytes(),
            # Lets a later cache-fast-path re-identify (_identify_scene_from_cache,
            # which skips ffmpeg extraction entirely) still resolve real
            # "jump to frame" timestamps instead of losing them -- see
            # _reconstruct_from_cached_faces and this column's existing use
            # for sprite tiles (replace_face_embeddings's own docstring).
            "timestamp_sec": frame_timestamps.get(frame_idx),
        })

    t_face_loop_total = time.time() - t_face_loop
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Matching: {t_recognize_total:.1f}s | Total face pipeline: {t_face_loop_total:.1f}s")

    # Process screenshot if available (high-quality cover image often has clear faces)
    # Stash serves thumbnails via paths.screenshot, so we scale up if needed
    _set_stage(request.scene_id, "analyzing_screenshot")
    screenshot_faces = 0
    if screenshot_url:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                headers = {"ApiKey": api_key}
                screenshot_resp = await client.get(screenshot_url, headers=headers)
                if screenshot_resp.status_code == 200:
                    screenshot_image = load_image(screenshot_resp.content)
                    img_h, img_w = screenshot_image.shape[:2]

                    # Scale up thumbnail if significantly smaller than video resolution
                    video_width = file_info.get("width", 1920)
                    if img_w < video_width * 0.8:
                        import cv2
                        scale_factor = video_width / img_w
                        new_w = int(img_w * scale_factor)
                        new_h = int(img_h * scale_factor)
                        screenshot_image = cv2.resize(screenshot_image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
                        print(f"[identify_scene] [{time.time()-t_start:.1f}s] Screenshot upscaled: {img_w}x{img_h} -> {new_w}x{new_h}")
                        img_w, img_h = new_w, new_h

                    async with _gpu_compute_lock():
                        screenshot_detected = _recognizer.generator.detect_faces(
                            screenshot_image,
                            min_confidence=request.min_face_confidence,
                        )
                    # Filter and batch-embed screenshot faces
                    ss_faces = [f for f in screenshot_detected
                                if f.bbox["w"] >= request.min_face_size and f.bbox["h"] >= request.min_face_size]
                    if ss_faces:
                        # Pure Python read-back (see the Phase 2 comment
                        # above) -- no GPU call, no lock needed.
                        ss_embeddings = _recognizer.generator.get_embeddings_batch(ss_faces)
                        for face, emb in zip(ss_faces, ss_embeddings):
                            matches, _, _ = _recognizer.recognize_face_v2(face, match_config, embedding=emb)
                            result = RecognitionResult(face=face, matches=matches, embedding=emb)
                            all_results.append((-1, result))
                            screenshot_faces += 1
                            top_match = matches[0].name if matches else "no match"
                            print(f"[identify_scene] [{time.time()-t_start:.1f}s] Screenshot face: {face.bbox['w']}x{face.bbox['h']}px -> {top_match}")
                    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Screenshot ({img_w}x{img_h}): {len(screenshot_detected)} faces, {screenshot_faces} usable")
        except Exception as e:
            print(f"[identify_scene] Screenshot processing failed: {e}")

    # Merge in sprite results resolved up front (see the comment where
    # sprite_extra_results was computed, near the top of this function).
    if sprite_extra_results:
        all_results.extend(sprite_extra_results)

    # Fetch missing images from StashBox for all detected matches
    scene_all_matches = [m for _, r in all_results for m in r.matches]
    await _fetch_missing_images(scene_all_matches)

    # Written together, unconditionally (including when face_cache_rows is
    # empty -- a scene with genuinely zero detectable faces is still a
    # valid, fast-path-cacheable result) so the two tables can never
    # diverge -- see _identify_scene_from_cache's cache_check comment.
    save_scene_signal_cache(
        scene_id_int,
        num_frames=num_frames,
        min_face_size=request.min_face_size,
        min_face_confidence=request.min_face_confidence,
        start_offset_pct=request.start_offset_pct,
        end_offset_pct=request.end_offset_pct,
        frames_analyzed=len(extraction_result.frames),
    )
    save_face_signal_cache(scene_id_int, face_cache_rows)

    # Choose matching mode
    t_match_end = 0.0
    t_match = time.time()
    _set_stage(request.scene_id, "matching_performers")
    frame_native_size = (
        (file_info.get("width"), file_info.get("height"))
        if file_info.get("width") and file_info.get("height") else None
    )
    persons = _cluster_and_match(
        all_results, request, frame_timestamps=frame_timestamps, frame_native_size=frame_native_size,
    )
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] Matching ({request.matching_mode}): {len(persons)} persons in {time.time()-t_match:.1f}s")

    t_match_end = time.time()
    top_names = [p.best_match.name for p in persons[:3] if p.best_match]
    print(f"[identify_scene] [{time.time()-t_start:.1f}s] === DONE === Top matches: {', '.join(top_names)}")

    # Persist fingerprint to stash_sense.db for duplicate detection.
    #
    # Save even when zero performers matched -- that's a valid, complete
    # result (nobody recognizable in this scene), not an error. Gating the
    # save on non-empty persons left the pre-emptive "error" status row
    # (written before matching ever runs, see the fingerprint generator's
    # create_scene_fingerprint call) permanently in place for any such
    # scene: it never flipped to "complete" no matter how many times
    # fingerprinting re-ran, silently inflating the "missing" count forever.
    fingerprint_saved = False
    fingerprint_error = None

    current_db_version = _db_manifest.get("version")
    _set_stage(request.scene_id, "saving_fingerprint")
    fp_id, fp_error = save_scene_fingerprint(
        scene_id=int(request.scene_id),
        frames_analyzed=len(extraction_result.frames),
        persons=persons,
        db_version=current_db_version,
        used_sprite=request.use_sprite,
    )
    if fp_id:
        fingerprint_saved = True
        print(f"[identify_scene] [{time.time()-t_start:.1f}s] Saved fingerprint #{fp_id} with {len(persons)} persons")
    else:
        fingerprint_error = fp_error
        print(f"[identify_scene] [{time.time()-t_start:.1f}s] Failed to save fingerprint: {fp_error}")

    timing_data = {
        "total_ms": round((time.time() - t_start) * 1000),
        "extraction_ms": round(bundle.extraction_ms),
        "face_loop_ms": round(t_face_loop_total * 1000),
        "detection_ms": round(t_detect_total * 1000),
        "embedding_ms": round(t_embed_total * 1000),
        "recognition_ms": round(t_recognize_total * 1000),
        "matching_ms": round((t_match_end - t_match) * 1000),
    }
    print(f"[identify_scene] Timing: {timing_data}")

    response_errors = list(extraction_result.errors[:5]) if extraction_result.errors else []

    _set_stage(request.scene_id, "done")
    return SceneIdentifyResponse(
        scene_id=request.scene_id,
        frames_analyzed=len(extraction_result.frames),
        frames_requested=request.num_frames,
        faces_detected=total_faces,
        faces_after_filter=filtered_faces,
        persons=persons,
        errors=response_errors[:5],
        fingerprint_saved=fingerprint_saved,
        fingerprint_error=fingerprint_error,
        timing=timing_data,
    )


@dataclass
class PreparedSceneIdentify:
    """Output of _prepare_scene_identify() when the scene needs the full
    decode+compute pipeline (no skip_frame_extraction / cache-hit short-
    circuit applied) -- everything _extract_scene_frames() and
    _identify_scene_compute() need, resolved once so a batch caller
    (scene_batch_orchestrator.py) doesn't redo sprite processing or the
    cache check for each scene it batches."""
    num_frames: int
    match_config: MatchingConfig
    scene_id_int: int
    sprite_extra_results: list[tuple[int, RecognitionResult]]
    sprite_timestamps: dict[int, float]
    t_start: float


async def _drop_caches_of_changed_file(
    request: "SceneIdentifyRequest", scene_id: int, base_url: str, api_key: Optional[str],
) -> None:
    from recommendations_router import rec_db
    from scene_file_signature import FileSignature, ensure_scene_cache_matches_file, fetch_scene_signature
    if rec_db is None:
        return
    if request.scene_file_id is not None or request.scene_duration_sec:
        current = FileSignature(
            file_id=str(request.scene_file_id) if request.scene_file_id is not None else None,
            duration_sec=request.scene_duration_sec,
        )
    else:
        current = await fetch_scene_signature(base_url, api_key or "", scene_id)
    await ensure_scene_cache_matches_file(rec_db, scene_id, current)


async def _prepare_scene_identify(
    request: SceneIdentifyRequest,
) -> "PreparedSceneIdentify | SceneIdentifyResponse":
    """Everything common to every /identify/scene call that happens before
    any ffmpeg decode: resolves num_frames/match_config, runs sprite-tile
    processing (independent of video decode -- sprites come from Stash's
    own pre-generated JPEG, not this scene's video file), and applies the
    skip_frame_extraction / cache-hit short-circuits.

    Returns a finished SceneIdentifyResponse directly for either short-
    circuit, or a PreparedSceneIdentify when the full decode+compute
    pipeline (_extract_scene_frames + _identify_scene_compute) is still
    needed -- callers must check which type they got back before deciding
    whether to proceed to decode."""
    t_start = time.time()

    base_url = _stash_url.rstrip("/")
    api_key = _stash_api_key

    if not base_url:
        raise HTTPException(status_code=400, detail="STASH_URL env var not set")

    # Resolve num_frames: use settings value when caller didn't override.
    # Done up front so it's available for the cache-compatibility check below.
    num_frames = request.num_frames
    try:
        from settings import get_setting
        settings_num_frames = int(get_setting("num_frames"))
        if num_frames == face_config.NUM_FRAMES:
            num_frames = settings_num_frames
    except (RuntimeError, KeyError):
        pass

    scene_id_int = int(request.scene_id)

    # Cached faces describe the video they were extracted from: drop them if the scene's primary file has since been
    # swapped or merged (see scene_file_signature.py). Before the sprite and frame caches below are consulted.
    await _drop_caches_of_changed_file(request, scene_id_int, base_url, api_key)

    match_config = MatchingConfig(
        query_k=100,  # Get more candidates before threshold-filtering
        max_results=request.top_k * 2,
        max_distance=request.max_distance,
    )

    # Sprite results are resolved once, up front, so they're available
    # regardless of which video-frame path runs after this (cache fast-path /
    # full pipeline / skipped entirely via skip_frame_extraction). Cached
    # the same way video-frame results already are (scene_face_embeddings,
    # is_sprite=1) -- once a scene's sprite sheet has been checked
    # (scene_sprite_cache_status), every later use_sprite=True call reuses
    # those embeddings and only redoes matching, never re-fetching/
    # re-detecting the sprite sheet itself.
    sprite_extra_results: list[tuple[int, RecognitionResult]] = []
    # frame_index -> timestamp_sec for sprite-tile faces, resolved
    # regardless of whether this call hit the sprite cache or freshly
    # processed the sheet -- both cached_sprite_faces and sprite_cache_rows
    # are lists of the same row shape (see replace_face_embeddings), each
    # carrying its own real timestamp_sec now that sprite faces no longer
    # share one frame_index sentinel. Threaded into every downstream
    # matching call below (skip_frame_extraction / cache fast-path / full
    # pipeline) so sprite-sourced matches can resolve real jump-to-frame
    # timestamps too, not just video-frame ones.
    sprite_timestamps: dict[int, float] = {}
    if request.use_sprite:
        _set_stage(request.scene_id, "analyzing_sprite")
        if is_sprite_cache_checked(scene_id_int):
            cached_sprite_faces = load_face_signal_cache(scene_id_int, is_sprite=True)
            sprite_extra_results = _reconstruct_from_cached_faces(cached_sprite_faces, match_config)
            sprite_timestamps = {
                row["frame_index"]: row["timestamp_sec"]
                for row in cached_sprite_faces if row.get("timestamp_sec") is not None
            }
        else:
            sprite_result = await _process_sprite_frames(
                base_url, request.scene_id, api_key,
                min_face_size=request.min_face_size,
                min_face_confidence=request.min_face_confidence,
                match_config=match_config, t_start=t_start,
            )
            if sprite_result is not None:
                sprite_extra_results, sprite_cache_rows = sprite_result
                if sprite_cache_rows:
                    save_face_signal_cache(scene_id_int, sprite_cache_rows, is_sprite=True)
                sprite_timestamps = {
                    row["frame_index"]: row["timestamp_sec"]
                    for row in sprite_cache_rows if row.get("timestamp_sec") is not None
                }
                mark_sprite_cache_checked(scene_id_int)
            # sprite_result is None (sheet not available yet) -- leave
            # sprite_extra_results empty for this call without marking as
            # checked, so a future call retries once the sheet exists.

    if request.skip_frame_extraction:
        # User declined to fingerprint an unfingerprinted scene -- identify
        # from sprite tiles only. No screenshot, no ffmpeg, no fingerprint
        # write (that would misrepresent this scene as fingerprinted).
        scene_all_matches = [m for _, r in sprite_extra_results for m in r.matches]
        await _fetch_missing_images(scene_all_matches)
        _set_stage(request.scene_id, "matching_performers")
        persons = _cluster_and_match(sprite_extra_results, request, frame_timestamps=sprite_timestamps)
        _set_stage(request.scene_id, "done")
        return SceneIdentifyResponse(
            scene_id=request.scene_id,
            frames_analyzed=0,
            frames_requested=0,
            faces_detected=len(sprite_extra_results),
            faces_after_filter=len(sprite_extra_results),
            persons=persons,
            errors=[],
            fingerprint_saved=False,
            fingerprint_error=None,
            timing={"total_ms": round((time.time() - t_start) * 1000)},
            used_cache=False,
        )

    if request.use_cache:
        cache_meta = get_scene_signal_cache(scene_id_int)
        if cache_meta is not None and is_scene_cache_compatible(
            cache_meta,
            num_frames=num_frames,
            min_face_size=request.min_face_size,
            min_face_confidence=request.min_face_confidence,
            start_offset_pct=request.start_offset_pct,
            end_offset_pct=request.end_offset_pct,
        ):
            print(f"[identify_scene] === START scene_id={request.scene_id} (cache hit) ===")
            try:
                return await _identify_scene_from_cache(
                    request, cache_meta, t_start,
                    extra_results=sprite_extra_results, sprite_timestamps=sprite_timestamps,
                )
            except Exception as e:
                logger.warning(f"[identify_scene] Cache fast-path failed for scene {request.scene_id}, falling back to full pipeline: {e}")

    return PreparedSceneIdentify(
        num_frames=num_frames,
        match_config=match_config,
        scene_id_int=scene_id_int,
        sprite_extra_results=sprite_extra_results,
        sprite_timestamps=sprite_timestamps,
        t_start=t_start,
    )


async def _identify_scene_impl(request: SceneIdentifyRequest) -> "SceneIdentifyResponse":
    """Actual scene-identify implementation, split out from the identify_scene
    route so callers other than the HTTP route (e.g. the scene_face_match
    analyzer's batch job) can invoke it directly without going through
    FastAPI's Depends machinery. Callers must ensure face recognition is
    available themselves first (see require_db_available).

    Internally this is a thin wrapper over _prepare_scene_identify (settings/
    sprite/cache/skip short-circuits), _extract_scene_frames (decode), and
    _identify_scene_compute (detect+embed+match+fingerprint) -- split out so
    scene_batch_orchestrator.py can run decode for a whole batch of >=4K
    scenes before compute starts for any of them."""
    prepared = await _prepare_scene_identify(request)
    if isinstance(prepared, SceneIdentifyResponse):
        return prepared

    bundle = await _extract_scene_frames(request, prepared.num_frames, prepared.t_start)
    return await _identify_scene_compute(
        request, bundle, prepared.num_frames, prepared.match_config,
        prepared.scene_id_int, prepared.sprite_extra_results, prepared.t_start,
        sprite_timestamps=prepared.sprite_timestamps,
    )


class SceneIdentifyProgressResponse(BaseModel):
    """Best-effort, coarse stage indicator for an in-flight /identify/scene
    call on a given scene -- not a percentage, just "which phase is this
    running right now" for the scene page's step-list progress UI."""
    stage: Optional[str] = None
    updated_at: Optional[float] = None


@router.get("/identify/scene/{scene_id}/progress", response_model=SceneIdentifyProgressResponse)
async def get_scene_identify_progress(scene_id: str):
    """Poll the current stage of an in-flight /identify/scene call for this
    scene. Ephemeral/process-local -- nothing is returned once the call
    finishes and enough time has passed, or if no call has run yet."""
    entry = _scene_progress.get(scene_id)
    if not entry:
        return SceneIdentifyProgressResponse()
    return SceneIdentifyProgressResponse(stage=entry["stage"], updated_at=entry["updated_at"])


def _crop_face(img: Image.Image, x: float, y: float, w: float, h: float) -> Image.Image:
    cx, cy = x + w / 2, y + h / 2
    margin = 0.3
    final_w, final_h = w * (1 + margin), h * (1 + margin)
    return img.crop((  # PIL pads an out-of-bounds crop with black
        round(cx - final_w / 2), round(cy - final_h / 2),
        round(cx + final_w / 2), round(cy + final_h / 2),
    ))


@router.get("/local-performer-crop/{performer_id}")
async def local_performer_crop(performer_id: int):
    """Tightly-cropped (bbox + margin) preview of a local Stash performer's
    own detected face within their cover photo -- the local-match
    counterpart to stash-sense2-data-gen's review_app's own
    /crop/{sha256}/{embedding_index} route for main-database faces (same
    rotate-then-slice-with-margin convention, same 0.3 margin fraction,
    mirrored here independently since review_app has no visibility into
    local-only performers at all -- they're never in the main database it
    reads. This sidecar is the only thing that both knows this Stash
    instance's own local performers AND can reach their cover image.

    Falls back to the whole, uncropped cover image when no bbox is stored
    yet (not (re-)synced since bbox capture was added 2026-10-01, or a
    genuinely bbox-less legacy entry) or the recognizer/local index isn't
    currently loaded at all -- same "right or absent, never confidently
    wrong" policy this project already applies elsewhere, not a hard
    error. Likewise falls back to the full image if the stored bbox turns
    out stale against the actual current cover image (e.g. its own
    dimensions no longer match -- the cover changed through some path
    that didn't go through a re-embed) rather than crop against the wrong
    frame."""
    if _recognizer is None or _recognizer.local_performer_index is None:
        raise HTTPException(status_code=404, detail="Local performer index not loaded")
    index = _recognizer.local_performer_index
    image_url = index.get_image_url(performer_id)
    if not image_url:
        raise HTTPException(status_code=404, detail="Local performer not indexed")

    full_url = f"{_stash_url.rstrip('/')}{image_url}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(full_url, headers={"ApiKey": _stash_api_key})
        resp.raise_for_status()
        image_bytes = resp.content

    bbox = index.get_bbox(performer_id)
    if not bbox:
        return Response(content=image_bytes, media_type="image/jpeg")

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if bbox.get("pad_applied"):
            # a roll-corrected detection that ran on the edge-padded copy (embeddings.detect_local_performer_faces)
            from embeddings import pad_image_for_bbox
            img = Image.fromarray(pad_image_for_bbox(np.array(img), bbox))
        rotation_applied = bbox.get("rotation_applied", 0.0) or 0.0
        if rotation_applied:
            img = img.rotate(rotation_applied, expand=True, resample=Image.BICUBIC)

        sub = _crop_face(img, bbox["x"], bbox["y"], bbox["w"], bbox["h"])
        buf = io.BytesIO()
        sub.save(buf, format="JPEG", quality=85)
        return Response(content=buf.getvalue(), media_type="image/jpeg")
    except Exception:
        logger.warning(
            "local_performer_crop: failed to crop performer %d, serving full image",
            performer_id, exc_info=True,
        )
        return Response(content=image_bytes, media_type="image/jpeg")
