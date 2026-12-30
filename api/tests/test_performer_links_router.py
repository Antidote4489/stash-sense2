"""Merging gallery matches of one person, and removing that connection again."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

import performer_links_router as plr
import recommendations_router as rr
from recommendations_db import RecommendationsDB

A, A2, B, F = "stashdb.org:a", "stashdb.org:a2", "pornbox:b", "fansdb.cc:f"


def performer(uid, **kw):
    endpoint, id_ = uid.split(":")
    return {"performer_id": id_, "universal_id": uid, "endpoint": endpoint, "name": f"Name {id_}", "best_distance": 0.3,
            "avg_distance": 0.3, "confidence": 0.7, "image_count": 2, "image_ids": ["1", "2"],
            "source": endpoint if "." not in endpoint and endpoint != "local" else None,
            "profile_url": f"https://of.com/{id_}" if "." not in endpoint else None, **kw}


def library(id_, stash_ids=(), **kw):
    return {"id": id_, "name": f"Library {id_}", "alias_list": [], "urls": [], "tag_ids": [], "country": None,
            "image_path": f"http://stash/performer/{id_}/image?t=1",
            "stash_ids": [{"endpoint": f"https://{s.split(':')[0]}/graphql", "stash_id": s.split(":")[1]} for s in stash_ids],
            **kw}


@pytest.fixture
def env(tmp_path):
    """env.library: the performers in Stash; env.log: what was changed there, in order."""
    db = RecommendationsDB(tmp_path / "test.db")
    env = MagicMock(db=db, library={}, log=[], reachable=True)
    env.save_result = lambda *performers: db.save_gallery_result("1", {"performers": list(performers)})

    async def update(id_, **fields):
        env.log.append(("update", id_, fields))
        env.library[id_].update(fields)

    async def merge(sources, destination):
        env.log.append(("merge", sources, destination))

    async def destroy(id_):
        env.log.append(("destroy", id_))
        del env.library[id_]

    stash = env.stash = MagicMock(base_url="http://stash")
    stash.update_performer, stash.merge_performers, stash.destroy_performer = update, merge, destroy

    async def load(_, id_):
        return dict(env.library[str(id_)]) if str(id_) in env.library else None

    async def linked(_, kind, endpoint, stash_id):
        return next((p for p in env.library.values() if {"endpoint": endpoint, "stash_id": stash_id} in p["stash_ids"]), None)

    client = MagicMock(get_performer=AsyncMock(side_effect=lambda id_: {
        "name": f"Name {id_}", "birth_date": "1995-03-02", "urls": [{"url": f"https://x.com/{id_}"}]}))
    mgr = MagicMock()
    mgr.get_client.side_effect = lambda e: client if env.reachable else None
    mgr.get_endpoint_url.side_effect = lambda e: f"https://{e}/graphql"
    with patch.object(rr, "rec_db", db), patch.object(rr, "stash_client", stash), \
         patch.object(plr, "load_library_performer", load), \
         patch.object(plr, "_find_linked_entity_by_stash_id", linked), \
         patch.object(plr, "_update_local_index", MagicMock()), \
         patch("stashbox_connection_manager.get_connection_manager", return_value=mgr):
        yield env


def merge(*keys, main=None, **kw):
    return plr.merge(plr.MergeRequest(gallery_id="1", keys=list(keys), main_key=main or keys[0], **kw))


async def test_merging_remote_records_only_links_them(env):
    env.save_result(performer(A), performer(B))
    assert await merge(A, B) == {"success": True, "missing_sources": [], "not_deleted": []}
    assert [(link["universal_id"], link["is_main"]) for link in env.db.get_performer_links()] == [(A, 1), (B, 0)]
    assert env.log == []


@pytest.mark.parametrize("case", ["two cards", "library performer", "earlier merge", "library performer of an earlier merge"])
async def test_two_stashdb_ids_are_refused(env, case):
    env.save_result(performer(A), performer(A2), performer(B), performer(F, local_performer_id="7"))
    keys = [A, B]
    if case == "two cards":
        keys = [A, A2]
    elif case == "library performer":
        env.library["7"] = library("7", [A2])
        keys = [A, F]
    elif case == "earlier merge":
        await merge(A2, B)
    else:
        env.library["7"] = library("7", [A2])
        env.db.save_performer_link_group([performer(B, key=B)], B, "7")
    before = env.db.get_performer_links()
    with pytest.raises(HTTPException) as e:
        await merge(*keys)
    assert e.value.status_code == 409 and "StashDB" in e.value.detail
    assert env.db.get_performer_links() == before and env.log == []


async def test_same_stashdb_id_on_both_sides_is_allowed(env):
    env.library["7"] = library("7", [A])
    env.save_result(performer(A), performer("local:7", local_performer_id="7"))
    assert (await merge(A, "local:7"))["success"]


async def test_library_performer_is_filled_at_once(env):
    env.library["7"] = library("7", [A], urls=["https://mine"])
    env.save_result(performer(A), performer(B, country="CZ"))
    assert (await merge(A, B))["success"]
    p = env.library["7"]
    assert (p["birthdate"], p["country"]) == ("1995-03-02", "CZ")
    assert p["urls"] == ["https://mine", "https://x.com/a", "https://of.com/b"]
    assert {link["local_performer_id"] for link in env.db.get_performer_links()} == {"7"}


async def test_unreachable_source_still_merges(env):
    env.library["7"] = library("7", [A])
    env.save_result(performer(A), performer(F))
    env.reachable = False
    assert (await merge(A, F))["missing_sources"] == ["stashdb.org", "fansdb.cc"]
    assert len(env.db.get_performer_links()) == 2


async def test_two_library_performers_need_confirmation(env):
    env.library.update({"7": library("7", [A]), "8": library("8", birthdate="1990-01-01", details="Hi")})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))
    result = await merge(A, "local:8")
    assert result["needs_confirmation"] and result["keep"]["id"] == "7" and [p["id"] for p in result["remove"]] == ["8"]
    assert env.log == [] and env.db.get_performer_links() == []

    assert (await merge(A, "local:8", confirm_remove=["8"]))["success"]
    assert [entry[0] for entry in env.log][:2] == ["merge", "update"] and env.log[-1] == ("destroy", "8")
    assert env.log[0] == ("merge", ["8"], "7")
    assert env.library["7"]["details"] == "Hi" and "8" not in env.library


@pytest.mark.parametrize("failing", ["update_performer", "merge_performers"])
async def test_failed_library_merge_deletes_nothing(env, failing):
    env.library.update({"7": library("7", [A]), "8": library("8", details="Hi")})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))
    setattr(env.stash, failing, AsyncMock(side_effect=RuntimeError("Stash is down")))
    with pytest.raises(HTTPException) as e:
        await merge(A, "local:8", confirm_remove=["8"])
    assert e.value.status_code == 502
    assert set(env.library) == {"7", "8"} and env.db.get_performer_links() == []


async def test_remove_takes_back_only_what_was_added(env):
    env.library["7"] = library("7", [A], urls=["https://of.com/b/"])
    env.save_result(performer(A), performer(B, catalogue_url="https://pornbox.com/b"), performer(F))
    await merge(A, B, F)
    assert len(env.library["7"]["stash_ids"]) == 2
    [group] = (await plr.list_links())["groups"]
    assert [r["key"] for r in group["records"]] == [A, B, F]

    await plr.remove(plr.RemoveRequest(group_id=group["group_id"]))
    p = env.library["7"]
    assert p["urls"] == ["https://of.com/b/", "https://x.com/a", "https://x.com/f"]
    assert [s["stash_id"] for s in p["stash_ids"]] == ["a"] and p["birthdate"] == "1995-03-02"
    assert env.db.get_performer_links() == []


async def test_filling_twice_keeps_track_of_what_was_added(env):
    env.library["7"] = library("7", [A])
    env.save_result(performer(A), performer(B))
    await merge(A, B)
    await plr.apply_group(env.stash, env.db, B, "7")
    added = {link["universal_id"]: link["added"].get("urls") for link in env.db.get_performer_links()}
    assert added[B] == ["https://of.com/b"]


async def test_remove_works_when_the_performer_is_gone(env):
    env.library["7"] = library("7", [A])
    env.save_result(performer(A), performer(B))
    await merge(A, B)
    env.library.clear()
    [group] = (await plr.list_links())["groups"]
    assert (await plr.remove(plr.RemoveRequest(group_id=group["group_id"])))["success"]


async def test_failed_removal_keeps_the_connection(env):
    env.library["7"] = library("7", [A])
    env.save_result(performer(A), performer(B))
    await merge(A, B)
    env.stash.update_performer = AsyncMock(side_effect=RuntimeError("down"))
    [group] = (await plr.list_links())["groups"]
    with pytest.raises(HTTPException) as e:
        await plr.remove(plr.RemoveRequest(group_id=group["group_id"]))
    assert e.value.status_code == 502 and len(env.db.get_performer_links()) == 2


async def test_compare(env):
    env.library["7"] = library("7", [A2], country="US")
    env.save_result(performer(B, country="CZ", local_performer_id="7"), performer(A))
    result = await plr.compare(plr.CompareRequest(gallery_id="1", keys=[B, A]))
    assert result["default_main"] == A and "StashDB" in result["conflict"]
    in_library, remote = result["records"]
    assert in_library["is_library"] and in_library["fields"]["country"] == "US"
    assert not remote["is_library"] and remote["fields"]["birthdate"] == "1995-03-02" and remote["reached"]
    assert (await plr.compare(plr.CompareRequest(gallery_id="1", keys=[A])))["conflict"] is None


async def test_unknown_keys_are_refused(env):
    env.save_result(performer(A), performer(B))
    for keys in ([A], [A, "pornbox:nope"]):
        with pytest.raises(HTTPException) as e:
            await merge(*keys)
        assert e.value.status_code == 422
    with pytest.raises(HTTPException) as e:
        await merge(A, B, main=F)
    assert e.value.status_code == 422


async def test_gallery_photo_is_only_used_when_there_is_none(env):
    env.library["7"] = library("7", image_path="http://stash/performer/7/image?t=1&default=true")
    env.library["8"] = library("8")
    request = {"image_id": "1", "face_performer_id": "a"}
    with patch("identification_router.face_picture", AsyncMock(return_value=b"jpg")) as picture:
        assert await plr.photo(plr.PhotoRequest(performer_id="7", **request)) == {"success": True, "changed": True}
        assert env.log == [("update", "7", {"image": "data:image/jpeg;base64,anBn"})]
        assert await plr.photo(plr.PhotoRequest(performer_id="8", **request)) == {"success": True, "changed": False}
        assert len(env.log) == 1
        picture.assert_awaited_once_with("1", "a", portrait=True)
        with pytest.raises(HTTPException) as e:
            await plr.photo(plr.PhotoRequest(performer_id="9", **request))
        assert e.value.status_code == 404


async def test_deleted_library_main_is_replaced_by_another_record(env):
    """A card of the library itself can't be created again, its other sources can."""
    env.library["12"] = library("12")
    env.save_result(performer("local:12", local_performer_id="12"), performer(B), performer(F))
    await merge("local:12", B, F)
    env.library.clear()
    for _ in range(2):
        [card] = await plr.view_candidates(env.db, plr.gallery_candidates(env.db, "1"))
        assert (card["key"], card["local_performer_id"]) == (F, None)
        assert [r["key"] for r in card["merged"]] == [B]


async def test_removal_separates_performers_that_were_both_in_the_library(env):
    env.library.update({"7": library("7", [A]), "8": library("8", [F])})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))

    await merge(A, "local:8", confirm_remove=["8"])
    assert [s["stash_id"] for s in env.library["7"]["stash_ids"]] == ["a", "f"]
    [group] = (await plr.list_links())["groups"]
    await plr.remove(plr.RemoveRequest(group_id=group["group_id"]))
    assert [s["stash_id"] for s in env.library["7"]["stash_ids"]] == ["a"]


async def test_merged_match_is_not_applied_to_someone_else_on_stashdb(env):
    env.save_result(performer(A), performer(B))
    await merge(A, B)
    env.library["7"] = library("7", [A2])
    with pytest.raises(HTTPException) as e:
        await plr.apply(plr.ApplyRequest(performer_id="7", key=A))
    assert e.value.status_code == 409 and env.log == []


async def test_performer_is_not_deleted_if_its_photo_could_not_be_kept(env):
    env.library.update({"7": library("7", [A], image_path=None), "8": library("8")})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))

    async def update(id_, **fields):
        if "image" in fields:
            raise RuntimeError("could not decode image")

    env.stash.update_performer = update
    with patch.object(plr, "_photo_data_uri", AsyncMock(return_value="data:,x")), pytest.raises(HTTPException) as e:
        await merge(A, "local:8", confirm_remove=["8"])
    assert e.value.status_code == 502 and "8" in env.library


async def test_removal_leaves_a_performer_created_later_alone(env):
    env.library["7"] = library("7")
    env.save_result(performer(A), performer("local:7", local_performer_id="7"))
    await merge(A, "local:7")
    env.library.clear()
    cards = plr.gallery_candidates(env.db, "1")
    await plr.view_candidates(env.db, cards)
    env.library["9"] = library("9", [A])
    await plr.apply(plr.ApplyRequest(performer_id="9", key=A))
    [group] = (await plr.list_links())["groups"]
    await plr.remove(plr.RemoveRequest(group_id=group["group_id"]))
    assert [s["stash_id"] for s in env.library["9"]["stash_ids"]] == ["a"]


async def test_two_stashdb_ids_are_refused_with_an_outdated_library_id(env):
    """Performer 7 was merged into 8 in Stash since the scan."""
    env.library["8"] = library("8", [F, A2])
    env.save_result(performer(A), performer(F, local_performer_id="7"))
    with pytest.raises(HTTPException) as e:
        await merge(A, F)
    assert e.value.status_code == 409


async def _remove_all():
    for group in (await plr.list_links())["groups"]:
        await plr.remove(plr.RemoveRequest(group_id=group["group_id"]))


def _ids(p):
    return [s["stash_id"] for s in p["stash_ids"]]


async def test_removal_after_merging_into_another_performer_leaves_their_own_ids(env):
    env.library["7"] = library("7")
    env.save_result(performer("local:7", local_performer_id="7"), performer(F), performer(B),
                    performer("local:8", local_performer_id="8"))
    await merge("local:7", F, B)
    env.library["8"] = library("8", [F], urls=["https://of.com/b"])
    await merge("local:8", "local:7", confirm_remove=["7"])
    await _remove_all()
    assert _ids(env.library["8"]) == ["f"] and "https://of.com/b" in env.library["8"]["urls"]


async def test_failed_deletion_keeps_the_merge_and_says_so(env):
    env.library.update({"7": library("7", [A]), "8": library("8", [F])})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))
    env.stash.destroy_performer = AsyncMock(side_effect=RuntimeError("no"))
    result = await merge(A, "local:8", confirm_remove=["8"])
    assert result["success"] and result["not_deleted"] == ["Library 8"]
    await _remove_all()
    assert _ids(env.library["7"]) == ["a"]


@pytest.mark.parametrize("error", [RuntimeError("bad date"), httpx.ReadTimeout("")])
async def test_source_data_that_stash_refuses_does_not_block_the_merge(env, error):
    env.library.update({"7": library("7", [A]), "8": library("8", [F], details="Hi")})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"), performer(B))
    update = env.stash.update_performer

    async def refuse_remote(id_, **fields):
        if "birthdate" in fields:
            raise error
        await update(id_, **fields)

    env.stash.update_performer = refuse_remote
    result = await merge(A, "local:8", B, confirm_remove=["8"])
    assert result["success"] and set(result["missing_sources"]) >= {"stashdb.org", "pornbox"}
    assert "8" not in env.library and env.library["7"]["details"] == "Hi"
    await _remove_all()
    assert _ids(env.library["7"]) == ["a"]


async def test_confirmation_names_what_is_lost_and_who_is_deleted(env):
    env.library.update({"7": library("7", [A], details="Mine", country="US"),
                        "8": library("8", details="Other", country="US", birthdate="1990-01-01")})
    env.save_result(performer(A), performer("local:8", local_performer_id="8"))
    for confirmed in ([], ["9"]):
        result = await merge(A, "local:8", confirm_remove=confirmed)
        assert result["needs_confirmation"] and result["remove"] == [
            {"id": "8", "name": "Library 8", "lost": ["details", "photo"]}]


async def test_every_stashdb_id_of_a_library_performer_counts(env):
    env.library["7"] = library("7", [A2, A])
    env.save_result(performer(A), performer(B, local_performer_id="7"))
    assert (await merge(A, B))["success"]


async def test_dataset_knowledge_newer_than_the_scan_blocks_a_wrong_merge(env):
    env.save_result(performer(A), performer(F))
    with patch("identification_router._recognizer", MagicMock(dataset_link_index={F: [A2], A2: [F]})), \
         pytest.raises(HTTPException) as e:
        await merge(A, F)
    assert e.value.status_code == 409


async def test_deleted_library_main_is_replaced_for_good(env):
    env.library["12"] = library("12")
    env.save_result(performer("local:12", local_performer_id="12"), performer(B))
    await merge("local:12", B)
    env.library.clear()
    await plr.view_candidates(env.db, plr.gallery_candidates(env.db, "1"))
    env.library["13"] = library("13")
    await plr.apply(plr.ApplyRequest(performer_id="13", key=B))
    assert env.db.get_performer_links()[0]["universal_id"] == B


async def test_stash_being_down_is_reported_readably(env):
    env.save_result(performer(A), performer(B))
    with patch.object(plr, "load_library_performer", AsyncMock(side_effect=httpx.ConnectError("refused"))), \
         patch.object(plr, "_find_linked_entity_by_stash_id", AsyncMock(side_effect=httpx.ConnectError("refused"))):
        for call in (merge(A, B), plr.compare(plr.CompareRequest(gallery_id="1", keys=[A, B])),
                     plr.photo(plr.PhotoRequest(performer_id="7", image_id="1", face_performer_id="a"))):
            with pytest.raises(HTTPException) as e:
                await call
            assert e.value.status_code == 502 and "Stash" in e.value.detail


async def test_both_views_hint_at_the_same_person(env):
    import identification_router as ir
    from analyzers.gallery_face_match import candidate_from_result
    found = [performer(A, name="Jane", face_distances={B: 0.2}), performer(B, name="jane", face_distances={A: 0.2}),
             performer(F, name="Zoe", face_distances={})]
    expected = [{"keys": [A, B], "reasons": [{"text": "Similar faces", "keys": [A, B]},
                                             {"text": 'Same name or alias "Jane"', "keys": [A, B]}]}]
    env.db.save_gallery_result("1", {"gallery_id": "1", "total_images": 2, "images_processed": 2, "faces_detected": 4,
                                     "performers": found})
    with patch.object(ir, "get_rec_db", lambda: env.db):
        assert (await ir.get_gallery_scan_status("1")).result.same_person_hints == expected
    rec_id = env.db.create_recommendation("gallery_face_match", "gallery", "1", {
        "gallery_id": "1", "candidates": [candidate_from_result(p) for p in found]}, 0.7)
    with patch.object(rr, "_enrich_scene_face_match_candidates_with_local_links", AsyncMock()):
        assert (await rr.get_recommendation(rec_id)).details["same_person_hints"] == expected
