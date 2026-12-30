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
    assert only["member_ids"] == ["b"]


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
