"""Records of different sources that the user marked as the same person ("Same person..." on a gallery match).

The links are stored in stash_sense.db (performer_links). The matcher applies them to scenes and images
(recognizer.apply_user_links); stored gallery results stay per record and are combined here when they are read, so
adding or removing a link never has to rewrite a result.

A record (or candidate) is the dict analyzers/gallery_face_match.py's _candidate() builds; `key` is its universal id.
"""

import unicodedata
from itertools import combinations
from typing import Optional

RECORD_FIELDS = (
    "key", "universal_id", "stashdb_id", "name", "original_name", "disambiguation", "endpoint", "country",
    "image_url", "source", "catalogue_url", "profile_url", "linked_universal_ids",
)

# Cosine distance between the average faces of two matches. Not measured on real galleries yet: up to the first value
# the faces count as similar; from the second one on they are different people, even with the same name.
SIMILAR_FACES = 0.5
DIFFERENT_FACES = 0.8


def stashdb_uids(records: list[dict]) -> set[str]:
    """Every StashDB id these records stand for. More than one means they are different people on StashDB."""
    uids = {uid for r in records for uid in (r.get("key"), r.get("universal_id"), *(r.get("linked_universal_ids") or []))}
    return {uid for uid in uids if uid and uid.startswith("stashdb.org:")}


def person_ids(candidate: dict) -> set[str]:
    """Every id a candidate's person is known under. A later scan can find them as any of these."""
    local_id = candidate.get("local_performer_id")
    return {uid for uid in (
        candidate["key"], candidate.get("universal_id"), *(candidate.get("linked_universal_ids") or []),
        f"local:{local_id}" if local_id else None,
    ) if uid}


def may_join(group: set[str], uid: str, linked: list[str]) -> bool:
    """Whether a record the dataset links to a merged one belongs to them too. Not if it is someone else on StashDB:
    the user could not have merged those either. `linked`: what the dataset links to `uid`."""
    own = {u for u in group if u.startswith("stashdb.org:")}
    return not own or not uid.startswith("stashdb.org:") or uid in own or not own.isdisjoint(linked)


def without_deleted(group: list[dict], local_performer_id: Optional[str]) -> list[dict]:
    """A group's links without library performers that are gone, the main one first. If that one is gone, a stash-box
    record takes over: a performer can be created from it."""
    left = [link for link in group if not link["universal_id"].startswith("local:")
            or link["universal_id"] == f"local:{local_performer_id}"] or group
    return sorted(left, key=lambda link: (not link["is_main"], "." not in link["universal_id"].split(":")[0]))


def find_candidate(combined: list[dict], key: str, status: Optional[str]) -> Optional[dict]:
    """By its key, or by that of a record in it, for a page that was opened before the merge."""
    options = [c for c in combined if c.get("status") == status]
    return next((c for c in options if c["key"] == key), None) or next(
        (c for c in options if key in (*c["member_keys"], *(r["key"] for r in c["merged"]))), None)


def default_main(records: list[dict]) -> str:
    """The record to suggest as the main one: StashDB, else one in the library, else the best face match."""
    def rank(r):
        tier = 0 if r["key"].startswith("stashdb.org:") else 1 if r.get("local_performer_id") else 2
        distance = r.get("distance")
        return tier, distance if distance is not None else 1.0

    return min(records, key=rank)["key"]


def combine_candidates(candidates: list[dict], links: list[dict]) -> list[dict]:
    """Turn linked candidates with the same decision into one, shown as their main record (even if that one was not
    found itself). `links` is RecommendationsDB.get_performer_links(). Returns new dicts."""
    link_of = {link["universal_id"]: link for link in links}
    groups: dict[int, list[dict]] = {}
    for link in links:
        groups.setdefault(link["group_id"], []).append(link)

    parts: dict[tuple, list[dict]] = {}
    for c in candidates:
        # Also through a record the dataset lists as the same person
        linked = c.get("linked_universal_ids") or []
        link = next((link_of[u] for u in [c["key"], *linked] if u in link_of and may_join(
            {x["universal_id"] for x in groups[link_of[u]["group_id"]]}, c["key"], linked)), None)
        parts.setdefault((link["group_id"] if link else c["key"], c.get("status")), []).append(c)

    result = []
    for (group_id, _), members in parts.items():
        combined = {
            **members[0],
            "member_keys": [c["key"] for c in members],
            "member_ids": list(dict.fromkeys(i for c in members for i in (c.get("member_ids") or [c["stashdb_id"]]))),
            "merged": [],
        }
        group = groups.get(group_id)
        if group:
            combined["local_performer_id"] = group[0]["local_performer_id"] or next(
                (c["local_performer_id"] for c in members if c.get("local_performer_id")), None)
            group = without_deleted(group, combined["local_performer_id"])
            combined.update({field: group[0]["record"].get(field) for field in RECORD_FIELDS})
            combined["merged"] = [link["record"] for link in group[1:]]
            # An image identified on its own has its faces stored under the main record
            combined["member_ids"] = list(dict.fromkeys(
                [*combined["member_ids"], *(r["stashdb_id"] for link in group if (r := link["record"]).get("stashdb_id"))]))
            combined["image_ids"] = list(dict.fromkeys(i for c in members for i in c.get("image_ids") or []))
            combined["image_count"] = len(combined["image_ids"])
            combined["confidence"] = max(c.get("confidence") or 0 for c in members)
            # What same_person_hints() compares
            combined["aliases"] = list(dict.fromkeys(
                n for r in [*members, *combined["merged"]] for n in names_of(r).values()))
            known = [c["face_distances"] for c in members if c.get("face_distances") is not None]
            combined["face_distances"] = {
                uid: min(d[uid] for d in known if uid in d) for uid in set().union(*known)} if known else None
            for field in ("distance", "best_distance"):
                distances = [c[field] for c in members if c.get(field) is not None]
                if distances:
                    combined[field] = min(distances)
        combined["stashdb_ids"] = sorted(stashdb_uids([*members, *(link["record"] for link in group or [])]))
        result.append(combined)
    return result


def names_of(record: dict) -> dict[str, str]:
    """A record's names and aliases, by their letters and digits only (no accents, case or spaces)."""
    names = {}
    for name in (record.get("name"), record.get("original_name"), *(record.get("aliases") or [])):
        plain = "".join(ch for ch in unicodedata.normalize("NFKD", name or "").casefold() if ch.isalnum())
        if plain:
            names.setdefault(plain, name.strip())
    return names


def _face_distance(a: dict, b: dict) -> Optional[float]:
    """None if unknown (scanned before the distances were stored)."""
    if a.get("face_distances") is None or b.get("face_distances") is None:
        return None
    return min((x["face_distances"][key] for x, y in ((a, b), (b, a)) for key in y["member_keys"]
                if key in x["face_distances"]), default=1.0)


def same_person_hints(combined: list[dict]) -> list[dict]:
    """Undecided matches (from combine_candidates()) that might be one person, and why: [{keys, reasons: [{text, keys}]}].
    Only a hint for the user, who may not merge different StashDB performers, so those never share a group."""
    pending = [c for c in combined if c.get("status") == "pending"]
    names = {c["key"]: names_of(c) for c in pending}
    pairs = []
    for a, b in combinations(pending, 2):
        distance = _face_distance(a, b)
        similar = distance is not None and distance <= SIMILAR_FACES
        shared = [] if distance is not None and distance >= DIFFERENT_FACES else [
            n for n in names[a["key"]] if n in names[b["key"]]]
        if similar or shared:
            pairs.append((distance if distance is not None else 1.0, a["key"], b["key"], similar, shared))
    pairs.sort(key=lambda p: p[0])

    group_of = {c["key"]: {c["key"]} for c in pending}
    stashdb = {c["key"]: set(c.get("stashdb_ids") or []) for c in pending}
    for _, a, b, _, _ in pairs:
        one, other = group_of[a], group_of[b]
        ids, other_ids = (set().union(*(stashdb[k] for k in g)) for g in (one, other))
        if one is not other and (not ids or not other_ids or ids & other_ids):
            one |= other
            group_of.update(dict.fromkeys(other, one))

    hints = []
    for group in {id(g): g for g in group_of.values() if len(g) > 1}.values():
        reasons: dict[str, tuple[str, set]] = {}
        for _, a, b, similar, shared in pairs:
            if a in group and b in group:
                # One shared name is enough to explain it. "" stands for the faces
                for reason in [""] * similar + shared[:1]:
                    text = f'Same name or alias "{names[a][reason]}"' if reason else "Similar faces"
                    reasons.setdefault(reason, (text, set()))[1].update((a, b))
        in_order = [c["key"] for c in pending if c["key"] in group]
        hints.append({"keys": in_order, "reasons": [
            {"text": text, "keys": [k for k in in_order if k in keys]} for text, keys in reasons.values()]})
    return hints
