"""Merging records of one person from different sources, starting from a gallery's matches (see performer_links.py)."""

import base64
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from local_performer_index import (
    LocalPerformerIndex, performer_metadata, stash_image_fetch_url,
)
from performer_data import SIMPLE_FIELDS, gap_fields, has_photo, load_library_performer, load_record_data, stash_id_key
from performer_links import combine_candidates, default_main, stashdb_uids, without_deleted
from rate_limiter import user_is_waiting
from recommendations_router import _find_linked_entity_by_stash_id, get_rec_db, get_stash_client
from stashbox_utils import normalize_url_for_compare

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/performer-links", tags=["performer-links"])

STASHDB_CONFLICT = (
    "These are two different performers on StashDB. If they are the same person, that has to be fixed on StashDB."
)


class CompareRequest(BaseModel):
    gallery_id: str
    keys: list[str] = Field(min_length=1)


class MergeRequest(BaseModel):
    gallery_id: str
    keys: list[str] = Field(min_length=1)
    main_key: str
    confirm_remove: list[str] = []  # the library performers the user agreed to delete


class ApplyRequest(BaseModel):
    performer_id: str
    key: str


class PhotoRequest(BaseModel):
    performer_id: str
    image_id: str
    face_performer_id: str  # whose face in the image, as in /gallery-face-crop


class RemoveRequest(BaseModel):
    group_id: int


@contextmanager
def _stash_must_answer():
    try:
        yield
    except (httpx.HTTPError, RuntimeError) as e:
        logger.warning("Stash request failed: %r", e)
        raise HTTPException(status_code=502, detail=f"Stash did not answer: {str(e) or type(e).__name__}") from e


def gallery_candidates(db, gallery_id: str) -> list[dict]:
    """Every record found in a gallery, not combined."""
    from analyzers.gallery_face_match import candidate_from_result
    result, _ = db.get_gallery_result(gallery_id)
    if result:
        return [candidate_from_result(p) for p in result["performers"]]
    rec = db.get_recommendation_for_target("gallery_face_match", "gallery", gallery_id)
    if not rec:
        raise HTTPException(status_code=404, detail="This gallery has no stored result. Scan it again.")
    return rec.details["candidates"]


def _chosen_records(db, gallery_id: str, keys: list[str]) -> list[dict]:
    """The records behind the chosen cards, including everything they were merged with before."""
    links = db.get_performer_links()
    raw = gallery_candidates(db, gallery_id)
    raw = [{**c, "status": None} for c in raw]
    found = {c["key"]: c for c in raw}
    # Also by a record's own key, for a page that was opened before it was merged
    cards = {k: c for c in combine_candidates(raw, links) for k in (*(r["key"] for r in c["merged"]), c["key"], *c["member_keys"])}
    if any(k not in cards for k in keys):
        raise HTTPException(status_code=422, detail="A chosen performer is not in this gallery's results")
    chosen = {}
    for key in keys:
        members = [found[k] for k in cards[key]["member_keys"]]
        chosen.update({m["key"]: dict(m) for m in members})
        # Groups are found through these ids too, see combine_candidates
        ids = {u for m in members for u in (m["key"], *(m.get("linked_universal_ids") or []))}
        groups = {link["group_id"] for link in links if link["universal_id"] in ids}
        for link in links:
            if link["group_id"] in groups:
                record = chosen.setdefault(link["universal_id"], dict(link["record"]))
                record["local_performer_id"] = link["local_performer_id"] or record.get("local_performer_id")
    return list(chosen.values())


async def _library_performers(stash, records: list[dict]) -> dict[str, dict]:
    """{record key: its performer in the library}, for those that have one."""
    from stashbox_connection_manager import get_connection_manager
    result, loaded = {}, {}
    for r in records:
        performer_id = r.get("local_performer_id")
        if not performer_id and r["key"].startswith("local:"):
            performer_id = r["key"].split(":", 1)[1]
        if performer_id and str(performer_id) not in loaded:
            loaded[str(performer_id)] = await load_library_performer(stash, str(performer_id))
        if performer_id and not loaded[str(performer_id)]:
            performer_id = None  # deleted or merged in Stash since the scan
        if not performer_id and not r.get("source") and not r["key"].startswith("local:"):
            domain, stash_id = r["key"].split(":", 1)
            endpoint = get_connection_manager().get_endpoint_url(domain) or domain
            performer_id = (await _find_linked_entity_by_stash_id(stash, "performer", endpoint, stash_id) or {}).get("id")
        if performer_id:
            performer_id = str(performer_id)
            if performer_id not in loaded:
                loaded[performer_id] = await load_library_performer(stash, performer_id)
            if loaded[performer_id]:
                result[r["key"]] = loaded[performer_id]
    return result


def _stashdb_conflict(records: list[dict], library: dict[str, dict]) -> Optional[str]:
    """Whether two different StashDB performers are involved. Ids the dataset itself or a library performer already
    lists as one person count as one."""
    import identification_router
    # The loaded dataset can know more than it did when the gallery was scanned
    known = getattr(identification_router._recognizer, "dataset_link_index", None) or {}
    people: list[set[str]] = []
    id_sets = [stashdb_uids([r, {"linked_universal_ids": known.get(r["key"])}]) for r in records]
    for performer in library.values():
        keys = [stash_id_key(i) for i in performer.get("stash_ids") or []]
        id_sets.append({f"{domain}:{stash_id}" for domain, stash_id in keys if domain == "stashdb.org"})
    for ids in filter(None, id_sets):
        same = [p for p in people if p & ids]
        people = [p for p in people if not p & ids] + [ids.union(*same)]
    return STASHDB_CONFLICT if len(people) > 1 else None


async def _fill(
    stash, performer: dict, records: list[dict], before: Optional[dict] = None, absorbed: Optional[dict[str, dict]] = None,
) -> tuple[list[str], dict[str, dict]]:
    """Fill a library performer's gaps from these records, in this order. Returns the sources whose data could not be
    added, and per record which stash-box ids and profile URLs were added, compared to `before` (default: `performer`).
    `absorbed`: the library performers that were just merged into this one, by record."""
    before = before or performer
    absorbed_ids = {key: p.get("stash_ids") or [] for key, p in (absorbed or {}).items()}
    sources, missing = [], []
    for r in records:
        fields, reached = await load_record_data(r)
        sources.append(fields)
        if not reached:
            missing.append(r.get("endpoint") or r["key"].split(":", 1)[0])
    try:
        await _update(stash, performer, gap_fields(performer, sources))
    except (httpx.HTTPError, RuntimeError) as e:
        # The connection itself is worth keeping, and trying again would fail the same way
        logger.warning("Performer %s could not be filled from %s: %r", performer["id"], [r["key"] for r in records], e)
        missing = [r.get("endpoint") or r["key"].split(":", 1)[0] for r in records if not r["key"].startswith("local:")]
        sources = [{} for _ in records]

    added = {}
    known_ids = {stash_id_key(i) for i in before.get("stash_ids") or []}
    known_urls = {normalize_url_for_compare(u) for u in before.get("urls") or []}
    for r, fields in zip(records, sources):
        ids = [*(fields.get("stash_ids") or []), *absorbed_ids.get(r["key"], [])]
        new = {
            "stash_ids": [i for i in {stash_id_key(i): i for i in ids}.values() if stash_id_key(i) not in known_ids],
            "urls": [u for u in dict.fromkeys((r.get("profile_url"), r.get("catalogue_url")))
                     if u and fields and normalize_url_for_compare(u) not in known_urls],
        }
        known_ids.update(stash_id_key(i) for i in new["stash_ids"])
        known_urls.update(normalize_url_for_compare(u) for u in new["urls"])
        added[r["key"]] = new
    return list(dict.fromkeys(missing)), added


async def _update(stash, performer: dict, fields: dict, photo_required: bool = False) -> None:
    if not fields:
        return
    try:
        await stash.update_performer(performer["id"], **fields)
    except (httpx.TimeoutException, RuntimeError) as e:
        # Stash downloads the photo itself, and some sites refuse that or never answer
        photo_failed = isinstance(e, httpx.TimeoutException) or "image" in str(e).lower()
        if photo_required or "image" not in fields or not photo_failed:
            raise
        logger.warning("Performer %s: could not set the photo %s: %r", performer["id"], fields["image"], e)
        fields = {k: v for k, v in fields.items() if k != "image"}
        if fields:
            await stash.update_performer(performer["id"], **fields)


async def _photo_data_uri(stash, performer: dict) -> Optional[str]:
    """The photo itself: it is about to be deleted with its performer."""
    if not has_photo(performer):
        return None
    async with httpx.AsyncClient(timeout=30.0) as client:
        key = getattr(stash, "api_key", "")
        response = await client.get(
            stash_image_fetch_url(performer["image_path"], stash), headers={"ApiKey": key} if key else {})
        response.raise_for_status()
    kind = response.headers.get("content-type", "image/jpeg")
    return f"data:{kind};base64,{base64.b64encode(response.content).decode()}"


def _lost_fields(keep: dict, other: dict) -> list[str]:
    """What a library performer has that the one it is merged into has a different value for."""
    lost = [f for f in SIMPLE_FIELDS if other.get(f) and keep.get(f) and other[f] != keep[f]]
    if other.get("disambiguation") and other["disambiguation"] != keep.get("disambiguation"):
        lost.append("disambiguation")
    if has_photo(other) and has_photo(keep):
        lost.append("photo")
    return lost


async def _absorb_library_performers(stash, keep: dict, others: list[dict]) -> dict:
    """Move everything of `others` to `keep`, without deleting them yet. Returns `keep` as it is now."""
    sources = []
    for other in others:
        needs_photo = not has_photo(keep) and not any(s["image"] for s in sources)
        sources.append({**other, "image": await _photo_data_uri(stash, other) if needs_photo else None})
    for other in others:
        await stash.merge_performers([other["id"]], keep["id"])
    current = await load_library_performer(stash, keep["id"])
    if not current:
        raise RuntimeError(f"{keep['name']} no longer exists")
    await _update(stash, current, gap_fields(current, sources), photo_required=True)
    return {**current, **(await load_library_performer(stash, keep["id"]) or {})}


def _update_local_index(performer_id: str, performer: Optional[dict]) -> None:
    """Bring the library index in line right away; the hook that otherwise does it is optional."""
    from config import DatabaseConfig
    db_config = DatabaseConfig(data_dir=Path(os.environ.get("DATA_DIR", "./data")))
    if not db_config.local_faces_json_path.exists():
        return
    index = LocalPerformerIndex(db_config.local_embedding_index_path, db_config.local_faces_json_path)
    if int(performer_id) not in index:
        return
    if performer:
        if not index.update_metadata(int(performer_id), performer_metadata(performer)):
            return
    else:
        index.remove(int(performer_id))
    index.save()
    from main import refresh_local_performer_index
    refresh_local_performer_index()


async def _refresh_local_index(stash, performer_id: str) -> None:
    try:
        _update_local_index(performer_id, await load_library_performer(stash, performer_id))
    except Exception as e:  # noqa: BLE001 -- the next Local Performer Sync catches up
        logger.warning("Could not update performer %s in the local index: %s", performer_id, e)


def _refresh_matcher() -> None:
    from identification_router import refresh_user_links
    refresh_user_links()


def _group_of(links: list[dict], key: str) -> list[dict]:
    group_id = next((link["group_id"] for link in links if link["universal_id"] == key), None)
    return [link for link in links if link["group_id"] == group_id] if group_id is not None else []


def _remember_added(db, group: list[dict], added: dict[str, dict]) -> None:
    for link in group:
        new, old = added.get(link["universal_id"]), link["added"]
        if new and (new["stash_ids"] or new["urls"]):
            db.set_performer_link_added(link["universal_id"], {
                field: [*(old.get(field) or []), *(v for v in new[field] if v not in (old.get(field) or []))]
                for field in ("stash_ids", "urls")
            })


async def view_candidates(db, candidates: list[dict]) -> list[dict]:
    """combine_candidates() for showing or accepting them: also checks which merged ones are in the library now."""
    links = db.get_performer_links()
    groups: dict[int, list[dict]] = {}
    for link in links:
        groups.setdefault(link["group_id"], []).append(link)
    shown = {u for c in candidates for u in (c["key"], *(c.get("linked_universal_ids") or []))}
    deleted = set()
    for group_id, group in groups.items():
        keys = {link["universal_id"] for link in group}
        if not keys & shown:
            continue
        known = group[0]["local_performer_id"]
        # Copied by the scan, so they can be outdated too
        scanned = {str(c["local_performer_id"]) for c in candidates if c.get("local_performer_id")
                   and keys & {c["key"], *(c.get("linked_universal_ids") or [])}}
        try:
            stash = get_stash_client()
            if known and await load_library_performer(stash, known):
                continue
            records = [{**link["record"], "local_performer_id": None} for link in group]
            found = await _library_performers(stash, records)
            deleted |= {i for i in scanned - {known} if not await load_library_performer(stash, i)}
        except Exception as e:  # noqa: BLE001 -- Stash not answering says nothing about the performer
            logger.warning("Could not look up a merged performer in Stash: %s", getattr(e, "detail", e))
            continue
        performer_id = next((str(p["id"]) for p in found.values()), None)
        if known:
            deleted.add(known)
        if performer_id != known:
            db.set_performer_link_local(group_id, performer_id)
            for link in group:
                link["local_performer_id"] = performer_id
        main = without_deleted(group, performer_id)[0]
        if not main["is_main"]:
            db.set_performer_link_main(group_id, main["universal_id"])
            for link in group:
                link["is_main"] = int(link is main)
            _refresh_matcher()
    if deleted:
        candidates = [{**c, "local_performer_id": None} if str(c.get("local_performer_id")) in deleted else c for c in candidates]
    return combine_candidates(candidates, links)


async def require_same_person(stash, db, key: str, performer_id: str) -> None:
    """Refuse to connect a merged match with a library performer that is someone else on StashDB."""
    group = _group_of(db.get_performer_links(), key)
    performer = await load_library_performer(stash, performer_id) if group else None
    if performer and (conflict := _stashdb_conflict([link["record"] for link in group], {"": performer})):
        raise HTTPException(status_code=409, detail=conflict)


async def apply_group(stash, db, key: str, performer_id: str) -> list[str]:
    """Give a library performer the data of everything merged with `key`, and remember it as that person. Returns the
    sources that could not be reached. Does nothing for a record that isn't merged."""
    group = _group_of(db.get_performer_links(), key)
    if not group:
        return []
    performer = await load_library_performer(stash, performer_id)
    if not performer:
        raise HTTPException(status_code=404, detail="Performer not found")
    if conflict := _stashdb_conflict([link["record"] for link in group], {"": performer}):
        raise HTTPException(status_code=409, detail=conflict)
    missing, added = await _fill(stash, performer, [link["record"] for link in group])
    db.set_performer_link_local(group[0]["group_id"], str(performer_id))
    _remember_added(db, _group_of(db.get_performer_links(), key), added)
    await _refresh_local_index(stash, performer_id)
    return missing


@router.get("")
async def list_links():
    """What the user merged, newest first."""
    groups: dict[int, dict] = {}
    for link in get_rec_db().get_performer_links():
        if link["universal_id"].startswith("local:") and link["universal_id"] != f"local:{link['local_performer_id']}":
            continue  # merged into another library performer or deleted
        group = groups.setdefault(link["group_id"], {
            "group_id": link["group_id"], "created_at": link["created_at"],
            "local_performer_id": link["local_performer_id"], "records": [],
        })
        group["records"].append(link["record"])
    return {"groups": sorted(groups.values(), key=lambda g: -g["group_id"])}


@router.post("/compare", dependencies=[Depends(user_is_waiting)])
async def compare(request: CompareRequest):
    """The data of the chosen records side by side."""
    stash, db = get_stash_client(), get_rec_db()
    records = _chosen_records(db, request.gallery_id, request.keys)
    with _stash_must_answer():
        library = await _library_performers(stash, records)
    result = []
    for r in records:
        fields, reached = await load_record_data(r)
        performer = library.get(r["key"])
        if performer:
            kept = {k: v for k, v in performer.items() if k not in ("id", "image_path", "tag_ids")}
            fields = {**kept, **gap_fields(performer, [fields])}
            fields.pop("tag_ids", None)
        fields.pop("image", None)
        result.append({
            "key": r["key"], "name": r.get("name"), "source": r.get("source") or r.get("endpoint"),
            "image_url": r.get("image_url"), "member_ids": r.get("member_ids") or [r.get("stashdb_id")],
            "is_library": performer is not None,
            "fields": fields, "reached": reached,
        })
    ranked = [{**r, "local_performer_id": library.get(r["key"], {}).get("id")} for r in records]
    main = next((link["universal_id"] for link in db.get_performer_links()
                 if link["is_main"] and any(r["key"] == link["universal_id"] for r in records)), None)
    suggested = default_main(ranked)
    if main and not suggested.startswith("stashdb.org:"):
        suggested = main  # keep an earlier choice unless StashDB joins
    return {"records": result, "default_main": suggested, "conflict": _stashdb_conflict(records, library)}


@router.post("/merge", dependencies=[Depends(user_is_waiting)])
async def merge(request: MergeRequest):
    """Treat the chosen records as one person from now on, everywhere."""
    stash, db = get_stash_client(), get_rec_db()
    records = _chosen_records(db, request.gallery_id, request.keys)
    main = next((r for r in records if r["key"] == request.main_key), None)
    if main is None or len(records) < 2:
        raise HTTPException(status_code=422, detail="Choose at least two performers, one of them as the main record")
    records = [main, *(r for r in records if r is not main)]

    with _stash_must_answer():
        library = await _library_performers(stash, records)
    if conflict := _stashdb_conflict(records, library):
        raise HTTPException(status_code=409, detail=conflict)

    performers = list({p["id"]: p for r in records if (p := library.get(r["key"]))}.values())
    keep, others = (performers[0], performers[1:]) if performers else (None, [])
    if not {p["id"] for p in others} <= set(request.confirm_remove):
        return {
            "success": False, "needs_confirmation": True, "keep": {"id": keep["id"], "name": keep["name"]},
            "remove": [{"id": p["id"], "name": p["name"], "lost": _lost_fields(keep, p)} for p in others],
        }

    missing, added, not_deleted = [], {}, []
    if keep:
        current = keep
        try:
            if others:
                current = await _absorb_library_performers(stash, keep, others)
        except Exception as e:
            logger.warning("Merging %s failed: %r", request.keys, e)
            raise HTTPException(
                status_code=502, detail=f"Stash could not merge the performers: {str(e) or type(e).__name__}") from e
        missing, added = await _fill(
            stash, current, records, keep, {k: p for k, p in library.items() if p["id"] != keep["id"]})

    db.save_performer_link_group(records, main["key"], keep["id"] if keep else None)
    _remember_added(db, _group_of(db.get_performer_links(), main["key"]), added)
    # Last, when nothing can be lost anymore
    for other in others:
        try:
            await stash.destroy_performer(other["id"])
        except Exception as e:  # noqa: BLE001 -- everything else is done
            logger.warning("Could not delete performer %s after merging: %r", other["id"], e)
            not_deleted.append(other["name"])
        await _refresh_local_index(stash, other["id"])
    if keep:
        await _refresh_local_index(stash, keep["id"])
    _refresh_matcher()
    return {"success": True, "missing_sources": missing, "not_deleted": not_deleted}


@router.post("/apply", dependencies=[Depends(user_is_waiting)])
async def apply(request: ApplyRequest):
    """For a performer that was just created or chosen for a merged match."""
    with _stash_must_answer():
        missing = await apply_group(get_stash_client(), get_rec_db(), request.key, request.performer_id)
    return {"success": True, "missing_sources": missing}


@router.post("/photo", dependencies=[Depends(user_is_waiting)])
async def photo(request: PhotoRequest):
    """Use a face from a gallery as a library performer's photo, unless they have one."""
    from identification_router import face_picture
    stash = get_stash_client()
    with _stash_must_answer():
        performer = await load_library_performer(stash, request.performer_id)
    if not performer:
        raise HTTPException(status_code=404, detail="Performer not found")
    if has_photo(performer):
        return {"success": True, "changed": False}
    with _stash_must_answer():
        data = await face_picture(request.image_id, request.face_performer_id, portrait=True)
        await stash.update_performer(performer["id"], image=f"data:image/jpeg;base64,{base64.b64encode(data).decode()}")
    return {"success": True, "changed": True}


@router.post("/remove", dependencies=[Depends(user_is_waiting)])
async def remove(request: RemoveRequest):
    """Treat the records as separate people again. The ids and profile URLs the merge gave the library performer have to
    go as well, because matching goes by them."""
    stash, db = get_stash_client(), get_rec_db()
    group = [link for link in db.get_performer_links() if link["group_id"] == request.group_id]
    if not group:
        raise HTTPException(status_code=404, detail="This connection no longer exists")
    performer_id = group[0]["local_performer_id"]
    ids = {stash_id_key(i) for link in group for i in link["added"].get("stash_ids") or []}
    urls = {normalize_url_for_compare(u) for link in group for u in link["added"].get("urls") or []}
    if performer_id and (ids or urls):
        try:
            performer = await load_library_performer(stash, performer_id)
            if performer:
                left_ids = [i for i in performer["stash_ids"] or [] if stash_id_key(i) not in ids]
                left_urls = [u for u in performer["urls"] or [] if normalize_url_for_compare(u) not in urls]
                await _update(stash, performer, {
                    **({"stash_ids": left_ids} if len(left_ids) < len(performer["stash_ids"] or []) else {}),
                    **({"urls": left_urls} if len(left_urls) < len(performer["urls"] or []) else {}),
                })
                await _refresh_local_index(stash, performer_id)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Stash could not be updated: {e}") from e
    db.delete_performer_link_group(request.group_id)
    _refresh_matcher()
    return {"success": True}
