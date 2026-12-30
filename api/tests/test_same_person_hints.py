"""The hint that several matches of a gallery might be one person. It never merges anything."""

from performer_links import combine_candidates, same_person_hints


def cand(uid, name, near=None, status="pending", **kw):
    """`near`: distances to the faces of the others, None for galleries scanned before they were stored."""
    return {"key": uid, "universal_id": uid, "stashdb_id": uid.split(":")[1], "name": name, "status": status,
            "face_distances": near, "image_ids": [], **kw}


A, A2, B, C = "stashdb.org:a", "stashdb.org:a2", "pornbox:b", "iafd:c"


def hints(*candidates, links=()):
    return same_person_hints(combine_candidates(list(candidates), list(links)))


def test_similar_faces_and_names_form_one_group_with_the_reasons():
    [hint] = hints(cand(A, "Jane Doe", {B: 0.2}), cand(B, "Someone", {A: 0.2, C: 0.7}, aliases=["Zoé Roe"]),
                   cand(C, "zoe-roe", {B: 0.7}))
    assert hint["keys"] == [A, B, C]
    assert hint["reasons"] == [{"text": "Similar faces", "keys": [A, B]},
                               {"text": 'Same name or alias "Zoé Roe"', "keys": [B, C]}]


def test_unrelated_matches_get_no_hint():
    assert hints(cand(A, "Jane", {B: 0.7}), cand(B, "Zoe", {A: 0.7}), cand(C, "???", {})) == []


def test_same_name_with_clearly_different_faces_is_no_hint():
    assert hints(cand(A, "Anna", {}), cand(B, "Anna", {})) == []


def test_galleries_scanned_before_still_compare_names():
    assert hints(cand(A, "Anna"), cand(B, "anna "))[0]["reasons"] == [{"text": 'Same name or alias "Anna"', "keys": [A, B]}]


def test_different_stashdb_performers_are_never_in_one_group():
    assert hints(cand(A, "Anna", {A2: 0.1}), cand(A2, "Anna", {A: 0.1})) == []
    # Not through a third one either: it goes with the closer face
    [hint] = hints(cand(A, "x", {B: 0.3}), cand(A2, "y", {B: 0.2}), cand(B, "z", {A: 0.3, A2: 0.2}))
    assert hint["keys"] == [A2, B] and hint["reasons"][0]["keys"] == [A2, B]


def test_only_undecided_matches():
    assert hints(cand(A, "Anna"), cand(B, "Anna", status="dismissed"), cand(C, "Anna", status="accepted")) == []


def test_a_merged_match_keeps_what_all_its_records_know():
    records = [cand(A, "Jane"), cand(B, "Zoe")]
    links = [{"universal_id": r["key"], "group_id": 1, "is_main": r["key"] == A, "local_performer_id": None, "record": r}
             for r in records]
    [hint] = hints(cand(A, "Jane", {}), cand(B, "Zoe", {C: 0.1}), cand(C, "Zoe", {B: 0.1}), links=links)
    assert hint["keys"] == [A, C]
    assert [r["text"] for r in hint["reasons"]] == ["Similar faces", 'Same name or alias "Zoe"']
