"""Filling a library performer's gaps from other sources."""

from unittest.mock import AsyncMock, MagicMock, patch

from performer_data import gap_fields, load_record_data


def test_library_values_stay_and_sources_fill_in_order():
    current = {"name": "Jane", "country": "US", "birthdate": None, "urls": ["https://www.x.com/jane/"],
               "alias_list": [], "stash_ids": [], "tag_ids": [], "image_path": "/performer/1/image?default=true"}
    fields = gap_fields(current, [
        {"name": "Jane", "country": "CZ", "eye_color": "BLUE", "urls": ["https://x.com/jane"]},
        {"name": "Jane D", "birthdate": "1995-03-02", "eye_color": "RED", "urls": ["https://y.com/j"],
         "disambiguation": "Pornbox", "image": "https://y.com/j.jpg"},
    ])
    assert fields == {"eye_color": "BLUE", "birthdate": "1995-03-02", "alias_list": ["Jane D"],
                      "urls": ["https://www.x.com/jane/", "https://y.com/j"], "image": "https://y.com/j.jpg"}


def test_nothing_to_fill():
    current = {"name": "Jane", "alias_list": ["JD"], "favorite": True, "image_path": "/performer/1/image?t=1",
               "stash_ids": [{"endpoint": "https://stashdb.org/graphql", "stash_id": "a"}]}
    assert gap_fields(current, [{
        "name": "JANE", "alias_list": ["jd", ""], "favorite": False, "image": "https://x/i.jpg",
        "stash_ids": [{"endpoint": "stashdb.org", "stash_id": "a"}]}]) == {}


def _manager(client):
    mgr = MagicMock()
    mgr.get_client.return_value = client
    mgr.get_endpoint_url.side_effect = lambda e: f"https://{e}/graphql"
    return patch("stashbox_connection_manager.get_connection_manager", return_value=mgr)


async def test_stashbox_record_is_fetched():
    client = MagicMock(get_performer=AsyncMock(return_value={
        "name": "Jane", "aliases": ["JD"], "height": 170, "cup_size": "C", "band_size": 34, "waist_size": 24,
        "hip_size": 35, "career_start_year": 2015, "urls": [{"url": "https://x.com/j"}], "images": [{"url": "https://i/1"}]}))
    record = {"key": "fansdb.cc:1", "stashdb_id": "1", "name": "Jane", "endpoint": "fansdb.cc"}
    with _manager(client):
        fields, reached = await load_record_data(record)
    assert reached
    assert (fields["height_cm"], fields["measurements"], fields["career_length"]) == (170, "34C-24-35", "2015")
    assert fields["stash_ids"] == [{"endpoint": "https://fansdb.cc/graphql", "stash_id": "1"}]
    assert (fields["alias_list"], fields["urls"], fields["image"]) == (["JD"], ["https://x.com/j"], "https://i/1")


async def test_unreachable_stashbox_keeps_what_the_match_carried():
    record = {"key": "fansdb.cc:1", "stashdb_id": "1", "name": "Jane", "endpoint": "fansdb.cc", "country": "CZ",
              "image_url": "https://i/1"}
    for client in (None, MagicMock(get_performer=AsyncMock(side_effect=RuntimeError("down")))):
        with _manager(client):
            fields, reached = await load_record_data(record)
        assert not reached and fields["stash_ids"][0]["stash_id"] == "1"
        assert (fields["name"], fields["country"], fields["image"]) == ("Jane", "CZ", "https://i/1")


async def test_catalogue_record_uses_the_match_itself():
    fields, reached = await load_record_data({
        "key": "pornbox:9", "stashdb_id": "9", "name": "Jane", "endpoint": "pornbox", "source": "pornbox",
        "original_name": "Яна", "profile_url": "https://of.com/jane", "catalogue_url": "https://pornbox.com/9"})
    assert reached and "stash_ids" not in fields
    assert fields["urls"] == ["https://of.com/jane", "https://pornbox.com/9"] and fields["alias_list"] == ["Яна"]
