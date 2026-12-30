"""Matches the user marked as one person: storage, combining, and use by the matcher."""

import sqlite3

import pytest

from performer_links import combine_candidates, default_main, stashdb_uids
from recommendations_db import RecommendationsDB, SCHEMA_VERSION


def cand(uid, status="pending", **kw):
    endpoint, id_ = uid.split(":")
    return {"key": uid, "universal_id": uid, "stashdb_id": id_, "endpoint": endpoint, "name": uid,
            "status": status, "distance": 0.4, "confidence": 0.6, "image_ids": [], "image_count": 0,
            "local_performer_id": None, "source": None, **kw}


A, B, C = "stashdb.org:a", "pornbox:b", "iafd:c"


@pytest.fixture
def db(tmp_path):
    return RecommendationsDB(tmp_path / "test.db")


def test_combines_into_the_main_record(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    raw = [cand(B, image_ids=["1", "2"], distance=0.2, confidence=0.8), cand(A, image_ids=["2", "3"]), cand(C)]
    both, other = combine_candidates(raw, db.get_performer_links())
    assert (both["key"], both["name"], both["image_count"], both["distance"], both["confidence"]) == (A, A, 3, 0.2, 0.8)
    assert set(both["member_keys"]) == {A, B} and [r["key"] for r in both["merged"]] == [B]
    assert set(both["member_ids"]) == {"a", "b"}
    assert other["member_keys"] == [C] and other["merged"] == []
    assert raw[0]["key"] == B and "member_keys" not in raw[0]


def test_secondary_alone_is_shown_as_the_main_record(db):
    db.save_performer_link_group([cand(A), cand(B)], A, "7")
    [only] = combine_candidates([cand(B)], db.get_performer_links())
    assert (only["key"], only["endpoint"], only["local_performer_id"], only["member_keys"]) == (A, "stashdb.org", "7", [B])
    assert only["member_ids"] == ["b", "a"]  # an image identified on its own has the face stored as the main record


def test_different_decisions_do_not_combine(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    assert len(combine_candidates([cand(A), cand(B, status="dismissed")], db.get_performer_links())) == 2


def test_merging_again_extends_the_group(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    db.set_performer_link_added(B, {"stash_ids": [], "urls": ["https://x/b"]})
    for _ in range(2):
        db.save_performer_link_group([cand(B), cand(C)], A, None)
    links = db.get_performer_links()
    assert [link["universal_id"] for link in links if link["is_main"]] == [A]
    assert len({link["group_id"] for link in links}) == 1 and len(links) == 3
    assert next(link for link in links if link["universal_id"] == B)["added"]["urls"] == ["https://x/b"]


def test_joining_two_groups_leaves_one(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    db.save_performer_link_group([cand(C), cand("fansdb.cc:d")], C, "9")
    group = db.save_performer_link_group([cand(B), cand(C)], A, "9")
    links = db.get_performer_links()
    assert {link["group_id"] for link in links} == {group} and len(links) == 4
    assert {link["local_performer_id"] for link in links} == {"9"}
    db.delete_performer_link_group(group)
    assert db.get_performer_links() == []


def test_stashdb_ids_include_linked_ones():
    assert stashdb_uids([cand("local:5", linked_universal_ids=["stashdb.org:x"]), cand(A)]) == {"stashdb.org:x", A}


def test_default_main():
    assert default_main([cand(B, distance=0.1), cand("local:5", local_performer_id="5"), cand(A)]) == A
    assert default_main([cand(B, distance=0.1), cand("local:5", local_performer_id="5")]) == "local:5"
    assert default_main([cand(C, distance=0.3), cand(B, distance=0.1)]) == B


def test_gallery_dismissals(db):
    db.set_gallery_dismissed("1", [A, B], True)
    db.set_gallery_dismissed("1", [A], True)
    db.set_gallery_dismissed("1", [B], False)
    assert db.get_gallery_dismissals("1") == {A} and db.get_gallery_dismissals("2") == set()


def test_migrates_from_27(tmp_path):
    path = tmp_path / "old.db"
    RecommendationsDB(path)
    with sqlite3.connect(path) as conn:
        conn.executescript("DROP TABLE performer_links; DROP TABLE gallery_dismissals; UPDATE schema_version SET version = 27;")
    db = RecommendationsDB(path)
    assert db.get_performer_links() == [] and db.get_gallery_dismissals("1") == set()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION


# ==================== Matching ====================

DOMAINS = ["stashdb.org"]


def _recognizer(links=(), dataset_links=None):
    """A FaceRecognizer with three known performers and no models or face index."""
    pytest.importorskip("usearch")
    from recognizer import FaceRecognizer
    r = FaceRecognizer.__new__(FaceRecognizer)
    r.performers = {uid: {"name": uid.upper(), "source": uid.split(":")[0]} for uid in (A, B, C)}
    r.aliases, r.stashbox_siblings, r.stashbox_alt_primary = {}, {}, {}
    r.local_performer_index, r.local_catalogue_link_index = None, {}
    r.dataset_link_index = r.performer_link_index = dataset_links or {}
    r.index, r.faces, r.face_yaw = None, [], []
    r.apply_user_links(list(links))
    return r


def _face_matches(recognizer, monkeypatch, uids, config=None, distance=0.3):
    """recognize_face_v2 with these candidates found by the index search."""
    import matching
    import recognizer as module
    found = [matching.CandidateMatch(universal_id=u, name=u, face_index=1, distance=distance, combined_distance=distance)
             for u in uids]
    config = config or matching.MatchingConfig()

    def match_face(performer_link_index=None, endpoint_priority_domains=None, **kw):
        matches = matching.collapse_linked_candidates(found, performer_link_index, endpoint_priority_domains)
        return matching.MatchingResult(matches=matches)

    monkeypatch.setattr(module, "match_face", match_face)
    from embeddings import FaceEmbedding
    return recognizer.recognize_face_v2(None, config, embedding=FaceEmbedding(embedding=None))[0]


def test_user_main_outranks_endpoint_priority(db, monkeypatch):
    from scene_matcher import _pick_priority_match
    db.save_performer_link_group([cand(A), cand(B)], B, None)
    r = _recognizer(db.get_performer_links())
    monkeypatch.setattr("recognizer.get_connection_manager", lambda: 1 / 0)  # no endpoints configured
    assert [m.universal_id for m in _face_matches(r, monkeypatch, [A, B, C])] == [B, C]
    matches = [r.build_linked_substitute_match(u, _face_matches(r, monkeypatch, [C])[0]) for u in (A, B)]
    assert _pick_priority_match(matches, [B, *DOMAINS]).universal_id == B


def test_secondary_match_becomes_the_main_record(db, monkeypatch):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    [match] = _face_matches(_recognizer(db.get_performer_links()), monkeypatch, [B], distance=0.25)
    assert (match.universal_id, match.combined_score) == (A, 0.25)


def test_library_match_is_not_replaced(db, monkeypatch):
    from types import SimpleNamespace
    db.save_performer_link_group([cand(A), cand("local:5")], A, "5")
    r = _recognizer(db.get_performer_links())
    r.local_performer_index = SimpleNamespace(index=None, mapping={"5": {"name": "Jane"}})
    assert [m.universal_id for m in _face_matches(r, monkeypatch, ["local:5"])] == ["local:5"]


def test_removed_links_stop_applying(db, monkeypatch):
    from scene_matcher import _recognizer_link_index
    group = db.save_performer_link_group([cand(A), cand(B)], A, None)
    r = _recognizer(db.get_performer_links())
    assert A in _recognizer_link_index(r)[B]
    db.delete_performer_link_group(group)
    r.apply_user_links(db.get_performer_links())
    assert B not in _recognizer_link_index(r)
    assert [m.universal_id for m in _face_matches(r, monkeypatch, [B])] == [B]


def test_dataset_links_survive_user_links(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    r = _recognizer(db.get_performer_links(), dataset_links={B: [C], C: [B]})
    assert set(r.performer_link_index[B]) == {A, C} and r.dataset_link_index[B] == [C]
    assert set(r.performer_link_index[C]) == {A, B} and r.user_link_main[C] == A


def test_candidate_the_dataset_links_to_a_merged_record_joins_it(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    [only] = combine_candidates([cand(C, linked_universal_ids=[C, B])], db.get_performer_links())
    assert only["key"] == A and only["member_keys"] == [C]


def test_user_links_can_be_ignored(db, monkeypatch):
    from matching import MatchingConfig
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    r = _recognizer(db.get_performer_links())
    config = MatchingConfig(apply_user_links=False)
    assert [m.universal_id for m in _face_matches(r, monkeypatch, [B, A], config)] == [B, A]


def test_someone_else_on_stashdb_never_joins_through_the_dataset():
    link = {"group_id": 1, "local_performer_id": None}
    links = [{**link, "universal_id": u, "is_main": m, "record": {"key": u, "stashdb_id": u}}
             for u, m in (("stashdb.org:a", 1), ("fansdb.cc:f", 0))]
    stranger = {"key": "stashdb.org:a2", "stashdb_id": "a2", "linked_universal_ids": ["fansdb.cc:f"]}
    [card] = combine_candidates([stranger], links)
    assert card["key"] == "stashdb.org:a2" and card["merged"] == []
    # A duplicate the dataset knows of the merged performer itself still joins
    [card] = combine_candidates([{**stranger, "linked_universal_ids": ["stashdb.org:a"]}], links)
    assert card["key"] == "stashdb.org:a"


def test_matcher_keeps_someone_else_on_stashdb_apart(db):
    from scene_matcher import _link_key
    db.save_performer_link_group([cand(A), cand("fansdb.cc:f")], A, None)
    r = _recognizer(db.get_performer_links(), dataset_links={
        "fansdb.cc:f": ["stashdb.org:other"], "stashdb.org:other": ["fansdb.cc:f"]})
    assert "stashdb.org:other" not in r.user_link_main and r.user_link_main["fansdb.cc:f"] == A
    assert _link_key("stashdb.org:other", r.performer_link_index) != _link_key(A, r.performer_link_index)
