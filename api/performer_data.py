"""A performer's data from the library, a stash-box or a catalogue match, all as Stash update fields, and filling the
gaps of one with the others."""

import logging
from typing import Optional

from stashbox_utils import normalize_url_for_compare

logger = logging.getLogger(__name__)

SIMPLE_FIELDS = (
    "gender", "birthdate", "death_date", "ethnicity", "country", "eye_color", "hair_color", "height_cm", "weight",
    "measurements", "fake_tits", "penis_length", "circumcised", "career_length", "tattoos", "piercings", "details",
    "rating100", "favorite",
)


def stashbox_update_fields(upstream: dict) -> dict:
    """Stash update fields for a performer as a stash-box returns it, without name and stash_ids."""
    from upstream_field_mapper import normalize_upstream_performer
    normalized = normalize_upstream_performer(upstream)
    fields: dict = {}

    for field in ("disambiguation", "gender", "country", "eye_color", "hair_color",
                  "ethnicity", "birthdate", "death_date", "tattoos", "piercings"):
        if normalized.get(field) is not None:
            fields[field] = normalized[field]

    if normalized.get("aliases"):
        fields["alias_list"] = normalized["aliases"]

    if normalized.get("height") is not None:
        try:
            fields["height_cm"] = int(normalized["height"])
        except (TypeError, ValueError):
            pass

    if normalized.get("breast_type") is not None:
        fields["fake_tits"] = normalized["breast_type"]

    # Measurement fields → compound string "38F-24-35"
    cup = normalized.get("cup_size") or ""
    band = normalized.get("band_size")
    waist = normalized.get("waist_size")
    hip = normalized.get("hip_size")
    if any(x is not None and x != "" for x in (cup, band, waist, hip)):
        bust = f"{band or ''}{cup}"
        parts = [bust, str(waist) if waist is not None else "", str(hip) if hip is not None else ""]
        measurements = "-".join(parts).rstrip("-")
        if measurements:
            fields["measurements"] = measurements

    # career years → compound "YYYY-YYYY"
    start_year = normalized.get("career_start_year")
    end_year = normalized.get("career_end_year")
    if start_year or end_year:
        fields["career_length"] = f"{start_year or ''}-{end_year or ''}".rstrip("-")

    if normalized.get("urls"):
        fields["urls"] = normalized["urls"]

    images = upstream.get("images") or []
    if images:
        fields["image"] = images[0]["url"]
    return fields


def has_photo(performer: dict) -> bool:
    """Stash marks its placeholder with default=true."""
    return bool(performer.get("image_path")) and "default=true" not in performer["image_path"]


async def load_library_performer(stash, performer_id: str) -> Optional[dict]:
    """A performer in Stash as update fields, plus id, name and image_path. None if it no longer exists."""
    data = await stash._execute(
        f"""
        query PerformerData($id: ID!) {{
          findPerformer(id: $id) {{
            id name disambiguation alias_list urls image_path {" ".join(SIMPLE_FIELDS)}
            tags {{ id }}
            stash_ids {{ endpoint stash_id }}
          }}
        }}
        """,
        {"id": str(performer_id)},
    )
    performer = data.get("findPerformer")
    if performer:
        performer["tag_ids"] = [t["id"] for t in performer.pop("tags", None) or []]
    return performer


async def load_record_data(record: dict) -> tuple[dict, bool]:
    """(update fields, whether the source could be reached) of a match (see performer_links.RECORD_FIELDS)."""
    urls = [u for u in (record.get("profile_url"), record.get("catalogue_url")) if u]
    fields = {
        "name": record.get("name"), "country": record.get("country"), "image": record.get("image_url"), "urls": urls,
        "alias_list": [record["original_name"]] if record.get("original_name") else [],
    }
    fields = {k: v for k, v in fields.items() if v}
    if record.get("source") or record["key"].startswith("local:"):
        return fields, True  # there is nothing more to fetch

    from stashbox_connection_manager import get_connection_manager
    domain, stash_id = record["key"].split(":", 1)
    upstream = None
    try:
        manager = get_connection_manager()
        fields["stash_ids"] = [{"endpoint": manager.get_endpoint_url(domain) or domain, "stash_id": stash_id}]
        client = manager.get_client(domain)
        upstream = await client.get_performer(stash_id) if client else None
    except Exception as e:  # noqa: BLE001 -- the caller reports the source as unreachable
        logger.warning("Could not load performer %s: %s", record["key"], e)
    if not upstream:
        return fields, False
    fetched = stashbox_update_fields(upstream)
    aliases = [*(fetched.get("alias_list") or []), *(fields.get("alias_list") or [])]
    fields.update(fetched)
    fields["name"] = upstream.get("name") or fields.get("name")
    if aliases:
        fields["alias_list"] = aliases
    return fields, True


def stash_id_key(entry: dict) -> tuple[str, str]:
    from local_performer_index import endpoint_domain
    return endpoint_domain(entry["endpoint"]) or entry["endpoint"], entry["stash_id"]


def gap_fields(current: dict, sources: list[dict]) -> dict:
    """The update that fills what `current` lacks: the first source with a value wins, lists are united. An existing
    value is never replaced. The disambiguation is left alone, it belongs to the name of its own source."""
    update = {}
    for field in SIMPLE_FIELDS:
        if not current.get(field):
            value = next((s[field] for s in sources if s.get(field)), None)
            if value is not None:
                update[field] = value
    if not has_photo(current):
        image = next((s["image"] for s in sources if s.get("image")), None)
        if image:
            update["image"] = image

    own_name = (current.get("name") or "").strip().lower()

    def unite(field, key, values):
        merged = list(current.get(field) or [])
        seen = {key(v) for v in merged}
        for value in values:
            if value and key(value) not in seen:
                seen.add(key(value))
                merged.append(value)
        if len(merged) > len(current.get(field) or []):
            update[field] = merged

    names = [str(n).strip() for s in sources for n in (s.get("name"), *(s.get("alias_list") or [])) if n]
    unite("alias_list", lambda n: n.strip().lower(), [n for n in names if n.lower() != own_name])
    unite("urls", normalize_url_for_compare, [u for s in sources for u in s.get("urls") or []])
    unite("stash_ids", stash_id_key, [i for s in sources for i in s.get("stash_ids") or []])
    unite("tag_ids", str, [t for s in sources for t in s.get("tag_ids") or []])
    return update
