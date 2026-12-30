# Merge Gallery Performers Implementation Plan

**Goal:** Let the user merge gallery matches of one person into one performer, check matches against gallery pictures, and do both (plus dismiss) in either gallery view.

**Architecture:** The user's links live in `stash_sense.db` and are applied in two places: the matcher (scenes, images) and a pure helper that combines stored gallery results when they are read. Stored gallery results stay per record. A new router offers compare, merge, apply, list and remove; a new plugin file holds the UI both gallery views share.

**Tech Stack:** Python 3.11, FastAPI, SQLite, Pillow, pytest; plain JS/CSS plugin.

**Spec:** `docs/plans/2026-12-30-merge-gallery-performers-design.md`

## Global Constraints

- Public repo: no AI tool mentions, attribution trailers, internal hosts or local paths in tracked files or commits.
- No new dependencies.
- Values already in the library are never overwritten; a library performer is never deleted without confirmation.
- Two different StashDB ids are never merged; enforced by the sidecar, not only the UI.
- Main record preselection: StashDB, then library performer, then best face match.
- Up to 4 pictures per match, spread from strongest to weakest.
- Sidecar 0.54.2 -> 0.55.0 (`api/main.py`, `api/settings_router.py`), plugin 0.45.3 -> 0.46.0 (`plugin/stash-sense-core.js`, `plugin/stash-sense.yml`), `MIN_SIDECAR_VERSION` -> 0.55.0.
- Changelog bullets: 1-2 sentences, user-visible effect only.
- Run tests from `api/` with `../.venv/bin/python -m pytest`; finish every task with `make test-ci` and `make lint` clean.
- Escape everything from a source with `SS.escapeHtml`; only render links that start with `http://` or `https://`.

## Review Focus

1. A source can't be reached while merging: the merge succeeds and names the source whose data is missing (Task 3).
2. The library performer of a link was deleted in Stash: the match is offered as "create" again, no error (Task 4).
3. Merging a card that is already merged, or the same merge sent twice: one group, no duplicate rows (Task 1).
4. An image was deleted since the scan: its picture is left out, the others still show (Task 5).
5. Merging a dismissed or accepted record with an undecided one: records keep their decision and don't combine (Task 1).

## Files

- Create `api/performer_links.py`: rules and combining, no I/O except the DB handle.
- Create `api/performer_data.py`: read, compare and fill performer data.
- Create `api/performer_links_router.py`: endpoints and merge/remove flow.
- Create `plugin/stash-sense-performer-merge.js`: pictures, compare window, "Merged performers" tab.
- Modify `api/recommendations_db.py`, `api/matching.py`, `api/scene_matcher.py`, `api/recognizer.py`, `api/identification_router.py`, `api/recommendations_router.py`, `api/analyzers/gallery_face_match.py`, `api/main.py`, `api/settings_router.py`.
- Modify `plugin/stash_sense_backend.py`, `plugin/stash-sense.js`, `plugin/stash-sense-recommendations.js`, `plugin/stash-sense-core.js`, `plugin/stash-sense.css`, `plugin/stash-sense.yml`.
- Tests: `api/tests/test_performer_links.py`, `test_performer_data.py`, `test_performer_links_router.py`, `test_gallery_face_pictures.py`; extend `test_gallery_face_match.py`.

---

### Task 1: Store links and combine candidates

**Files:** Create `api/performer_links.py`; modify `api/recommendations_db.py` (schema 28, both create and migrate paths); test `api/tests/test_performer_links.py`.

**Interfaces, produces:**

A *candidate* is the dict built by `gallery_face_match._candidate`. Its `key` is the universal id.

Tables:

```sql
CREATE TABLE IF NOT EXISTS performer_links (
    universal_id TEXT PRIMARY KEY,
    group_id INTEGER NOT NULL,
    is_main INTEGER NOT NULL DEFAULT 0,
    record TEXT NOT NULL,                 -- JSON: identity fields of the candidate
    added TEXT NOT NULL DEFAULT '{}',     -- JSON: {"stash_ids": [{endpoint, stash_id}], "urls": [...]}
    local_performer_id TEXT,              -- same for the whole group
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS gallery_dismissals (
    gallery_id TEXT NOT NULL,
    universal_id TEXT NOT NULL,
    PRIMARY KEY (gallery_id, universal_id)
);
```

`RecommendationsDB`:
- `get_performer_links() -> list[dict]` (JSON decoded, ordered by group, main first)
- `save_performer_link_group(records: list[dict], main_id: str, local_performer_id: str | None) -> int`: one transaction; replaces every group that any record belongs to, keeping their other members and all `added` values
- `set_performer_link_local(group_id: int, performer_id: str | None)`
- `set_performer_link_added(universal_id: str, added: dict)`
- `delete_performer_link_group(group_id: int)`
- `set_gallery_dismissed(gallery_id: str, universal_ids: list[str], dismissed: bool)`
- `get_gallery_dismissals(gallery_id: str) -> set[str]`

`performer_links.py`:
- `RECORD_FIELDS = ("key", "universal_id", "stashdb_id", "name", "original_name", "disambiguation", "endpoint", "country", "image_url", "source", "catalogue_url", "profile_url", "linked_universal_ids")`
- `stashdb_uids(records: list[dict]) -> set[str]`: every `stashdb.org:*` id among `key`, `universal_id` and `linked_universal_ids`
- `default_main(records: list[dict]) -> str`: key, by the constraint's order
- `combine_candidates(candidates: list[dict], links: list[dict]) -> list[dict]`: new dicts, input unchanged. Combines candidates with the same group and the same `status`. Identity comes from the main record, even if it isn't in `candidates`. `image_ids` and `member_ids` are unions, `image_count` is the size of that union, `confidence` the maximum, `distance`/`best_distance` the minimum. Adds `member_keys: list[str]` and `merged: list[record]` (the group's other records; empty when not merged), `local_performer_id` from the link or any member. A single linked candidate also takes the main identity. Order is kept by first member.

- [ ] **Step 1: Write failing tests**

```python
def cand(uid, status="pending", **kw):
    endpoint, id_ = uid.split(":")
    return {"key": uid, "universal_id": uid, "stashdb_id": id_, "endpoint": endpoint, "name": uid,
            "status": status, "distance": 0.4, "confidence": 0.6, "image_ids": [], "image_count": 0,
            "local_performer_id": None, "source": None, **kw}

A, B, C = "stashdb.org:a", "pornbox:b", "iafd:c"

def test_combines_into_the_main_record(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    raw = [cand(B, image_ids=["1", "2"], distance=0.2, confidence=0.8), cand(A, image_ids=["2", "3"]), cand(C)]
    both, other = combine_candidates(raw, db.get_performer_links())
    assert (both["key"], both["name"], both["image_count"], both["distance"]) == (A, A, 3, 0.2)
    assert set(both["member_keys"]) == {A, B} and [r["key"] for r in both["merged"]] == [B]
    assert other["member_keys"] == [C] and other["merged"] == []
    assert raw[0]["key"] == B

def test_secondary_alone_is_shown_as_the_main_record(db):
    db.save_performer_link_group([cand(A), cand(B)], A, "7")
    [only] = combine_candidates([cand(B)], db.get_performer_links())
    assert (only["key"], only["endpoint"], only["local_performer_id"], only["member_keys"]) == (A, "stashdb.org", "7", [B])

def test_different_decisions_do_not_combine(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    assert len(combine_candidates([cand(A), cand(B, status="dismissed")], db.get_performer_links())) == 2

def test_merging_again_extends_the_group(db):
    db.save_performer_link_group([cand(A), cand(B)], A, None)
    db.set_performer_link_added(B, {"stash_ids": [], "urls": ["https://x/b"]})
    for _ in range(2):
        db.save_performer_link_group([cand(B), cand(C)], A, None)
    links = db.get_performer_links()
    assert [l["universal_id"] for l in links if l["is_main"]] == [A]
    assert len({l["group_id"] for l in links}) == 1 and len(links) == 3
    assert next(l for l in links if l["universal_id"] == B)["added"]["urls"] == ["https://x/b"]

def test_stashdb_ids_include_linked_ones():
    assert stashdb_uids([cand("local:5", linked_universal_ids=["stashdb.org:x"]), cand(A)]) == {"stashdb.org:x", A}

def test_default_main():
    assert default_main([cand(B, distance=0.1), cand("local:5", local_performer_id="5"), cand(A)]) == A
    assert default_main([cand(B, distance=0.1), cand("local:5", local_performer_id="5")]) == "local:5"
    assert default_main([cand(C, distance=0.3), cand(B, distance=0.1)]) == B
```

Also `test_migrates_from_27`: create a DB, drop both tables, set version 27, reopen, both tables exist and version is 28.

- [ ] **Step 2:** Run `pytest tests/test_performer_links.py -v`. Expected: import error.
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Run again. Expected: all pass.
- [ ] **Step 5:** Commit `Store merged performers and combine their matches`.

### Task 2: Respect links in scene and image matching

**Files:** Modify `api/matching.py`, `api/scene_matcher.py`, `api/recognizer.py`, `api/identification_router.py`; test in `api/tests/test_performer_links.py`.

**Interfaces, consumes:** `get_performer_links()`. **Produces:**
- `FaceRecognizer.apply_user_links(links: list[dict]) -> None`: sets `user_link_main: dict[str, str]` (member -> main) and replaces `performer_link_index` with `merge_link_indexes(dataset_link_index, user index)` as a new dict object, because `_recognizer_link_index` caches by identity. The loaded file stays in `dataset_link_index`.
- `MatchingConfig.apply_user_links: bool = True`
- `refresh_user_links() -> None` in `identification_router.py`: no-op when the recognizer isn't loaded. Also called wherever a recognizer is installed after loading.
- `GalleryPerformerResult` gains `member_ids: list[str] = []` and `linked_universal_ids: list[str] = []`.

Decisions:
- `_endpoint_priority_domains()` returns the user's main ids before the domains. Both rank functions look up the full universal id first, then its domain. An unlinked `local:` id stays ahead of everything.
- After matching, `recognize_face_v2` replaces a user-linked match that isn't the main record using `build_linked_substitute_match(main, match)`, unless the match is a library performer or that returns None. Results are deduplicated by universal id.
- `_search_gallery_faces` sets `apply_user_links=False` and then uses only `dataset_link_index`, so removing a connection also separates stored results.
- `_match_gallery_faces` groups by `_canonical_identity(best, <dataset links merged with local_catalogue_link_index>)`. The shown record is the one `_pick_priority_match` picks among those found. `member_ids` holds every `stashdb_id` found, `linked_universal_ids` the match's own linked ids plus its full dataset group.

- [ ] **Step 1: Write failing tests**, using the recognizer stand-ins of `test_linked_substitute_match.py` and `test_gallery_model_unload.py`:
  - `test_user_main_outranks_endpoint_priority`: a pornbox main linked with a StashDB record; both present; `collapse_linked_candidates` and `_pick_priority_match` return pornbox.
  - `test_secondary_match_becomes_the_main_record`: only the secondary matches; `recognize_face_v2(...)[0][0].universal_id == main`, distance unchanged.
  - `test_library_match_is_not_replaced`: a `local:5` match in a user group stays `local:5`.
  - `test_removed_links_stop_applying`: `apply_user_links([])` afterwards; the secondary is returned again and `_recognizer_link_index` no longer lists it.
  - `test_gallery_scan_ignores_user_links_but_uses_dataset_links`: two images match two dataset-linked records -> one performer, `image_count == 2`, two `member_ids`; the same records linked only by the user -> two performers.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `make test-ci`. Expected: all pass, including the existing matcher tests unchanged.
- [ ] **Step 5:** Commit `Apply merged performers to scene and image matching`.

### Task 3: Compare, merge, fill and remove

**Files:** Create `api/performer_data.py`, `api/performer_links_router.py`; modify `api/recommendations_router.py` (field mapping), `api/main.py` (router); tests `test_performer_data.py`, `test_performer_links_router.py`.

**Interfaces, consumes:** Tasks 1 and 2. **Produces:**

`performer_data.py`:
- `stashbox_update_fields(upstream: dict) -> dict`: the mapping moved out of `_enrich_performer_after_create`, which now calls it
- `async load_library_performer(stash, performer_id: str) -> dict | None`: all fields below plus tags, rating100, favorite, details, weight, image_path
- `async load_record_data(record: dict) -> tuple[dict, bool]`: (Stash update fields, reached). Stash-box records are fetched live; catalogue records use name, country, image_url, original_name, profile_url, catalogue_url. Never raises.
- `gap_fields(current: dict, sources: list[dict]) -> dict`: pure. First source with a value wins. Unions for `urls` (by `normalize_url_for_compare`), `alias_list` (case-insensitive, without the performer's own name, including the sources' names), `stash_ids` and `tag_ids`. `disambiguation` is never filled. `image` only when `image_path` contains `default=true` or is empty.

`performer_links_router.py`, prefix `/performer-links`:

| Endpoint | Body | Result |
|---|---|---|
| `GET ""` | | `{"groups": [{group_id, created_at, local_performer_id, records}]}`, newest first, main record first |
| `POST /compare` | `{gallery_id, keys}` | `{records: [{key, name, source, image_url, is_library, fields, reached}], default_main, conflict: str or null}` |
| `POST /merge` | `{gallery_id, keys, main_key, confirm_library_merge=false}` | `{success, missing_sources: [str]}` or `{success: false, needs_confirmation: true, keep, remove: [..]}` |
| `POST /apply` | `{performer_id, key}` | `{success, missing_sources}` |
| `POST /remove` | `{group_id}` | `{success}` |

Shared functions: `gallery_candidates(db, gallery_id) -> list[dict]` (stored gallery result via `_candidate`, else the pending recommendation; 404 if neither), `async apply_group(stash, db, key, performer_id) -> list[str]` (missing sources; no-op for an unlinked key).

Merge order:
1. Expand the chosen keys with their existing groups and find every library performer involved (link, `local_performer_id`, or stash id lookup).
2. 409 with "These are two different performers on StashDB. If they are the same person, that has to be fixed on StashDB." if the records plus those performers' `stash_ids` contain more than one StashDB id.
3. More than one library performer: without confirmation, return `needs_confirmation`. Otherwise keep the main record's (else the first), and for each other one: fill the gaps, `merge_performers`, then `destroy_performer`. An error stops before the delete and is returned as 502; nothing is linked.
4. Save the group, then `apply_group` if a library performer exists, then `refresh_user_links()`.

`apply_group` stores in `added` only what each secondary record newly contributed: its own stash id, `profile_url` and `catalogue_url`. `/remove` takes exactly those off the performer (skipped if they no longer exist), deletes the group and refreshes the links. After either changes a performer, refresh their local index entry with `load_library_performer` + `LocalPerformerIndex.update_metadata`, `save()` and `refresh_local_performer_index()`; skip if they aren't indexed.

- [ ] **Step 1: Write failing tests**

```python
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
```

  Router tests against a real `RecommendationsDB` and a mocked Stash client:
  - `test_two_stashdb_ids_are_refused`, parametrized: two StashDB cards; a card and a library performer with another StashDB id; a card and an earlier group with another StashDB id. Each: 409, no links saved.
  - `test_same_stashdb_id_on_both_sides_is_allowed`
  - `test_unreachable_source_still_merges`: `missing_sources == ["fansdb.cc"]`, group saved.
  - `test_two_library_performers_need_confirmation`: first call changes nothing; confirmed call awaits `update_performer`, `merge_performers`, `destroy_performer` in that order.
  - `test_failed_library_merge_deletes_nothing`: `merge_performers` raises -> 502, `destroy_performer` not awaited, no links.
  - `test_remove_takes_back_only_what_was_added`: a URL the performer had before stays; the added stash id and URL go; `birthdate` stays.
  - `test_compare_reports_conflict_and_default_main`
- [ ] **Step 2:** Run both files. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `make test-ci`. Expected: all pass, including `test_performer_identity_resolution.py`.
- [ ] **Step 5:** Commit `Merge performers across sources`.

### Task 4: Combined results, accept and dismiss in both views

**Files:** Modify `api/recommendations_router.py`, `api/identification_router.py`, `api/analyzers/gallery_face_match.py`; extend `api/tests/test_gallery_face_match.py`.

**Interfaces, consumes:** `combine_candidates`, `apply_group`, dismissal methods. **Produces:**
- `GET /recommendations/{id}`, the recommendation list and `GET /identify/gallery/{id}/status` return combined candidates. Performers in the latter gain `key`, `status`, `member_keys`, `merged`.
- `POST /identify/gallery/{gallery_id}/dismiss` with `{key, dismissed}` -> `{success, status}`
- `set_gallery_dismissed(db, gallery_id, key, dismissed) -> str | None`: the one implementation, also used by `set-gallery-candidate-dismissed`. Writes the table and a pending recommendation; restoring in a gallery whose recommendation was dismissed as a whole restores that recommendation.

Decisions:
- `key` from a client is the combined key; look it up among the combined candidates and act on all its `member_keys`.
- Accept resolves the combined candidate, calls `apply_group`, stores the performer on the link, and updates the *stored, uncombined* candidates. `rec.details` returned to clients must never be written back.
- A linked library performer that no longer exists in Stash is cleared from the link, and the match counts as not in the library.
- `_save` treats a performer as dismissed if either the old recommendation or the table says so.
- `_candidate` also copies `member_ids` and `linked_universal_ids`.

- [ ] **Step 1: Write failing tests**
  - `test_accepting_a_merged_match_accepts_every_record`: two linked candidates; one `add_performers_to_gallery` call; both stored candidates `accepted`; recommendation resolved; stored details still hold two candidates.
  - `test_merged_match_tags_images_of_all_records`
  - `test_dismissing_a_merged_match_dismisses_every_record`
  - `test_dismissals_are_shared_between_both_views`: dismiss through the gallery endpoint -> recommendation candidate dismissed; dismiss through the recommendation -> status endpoint reports it; undo works from either.
  - `test_dismissal_in_the_window_survives_a_rescan`: also with no recommendation for that gallery.
  - `test_deleted_library_performer_is_offered_for_creation_again`
  - `test_removing_a_connection_separates_undecided_matches`
- [ ] **Step 2:** Run the file. Expected: new tests FAIL, old ones pass.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `make test-ci`. Expected: all pass.
- [ ] **Step 5:** Commit `Combine merged performers in gallery results and share dismissals`.

### Task 5: Face pictures

**Files:** Modify `api/recommendations_db.py`, `api/identification_router.py`; test `api/tests/test_gallery_face_pictures.py`.

**Interfaces, produces:**
- `RecommendationsDB.get_performer_faces(image_ids: list[str], performer_ids: list[str]) -> list[dict]`: `image_id, performer_id, distance, bbox_x/y/w/h`, strongest first, one per image
- `spread(items: list, count: int = 4) -> list`: evenly spaced, always including first and last
- `GET /identify/gallery/{gallery_id}/faces?key=...` -> `{"faces": [{image_id, performer_id, confidence}]}`, chosen among images still in the gallery
- `GET /gallery-face-crop/{image_id}/{performer_id}` -> JPEG, at most 256 px on the longer side

Decisions: move the 0.3 margin crop out of `local_performer_crop` into a shared `_crop_face(image, x, y, w, h)`. Load the original with `load_image(data, SCAN_MAX_SIDE)`, the same call as the scan, so the relative box fits. Decode and crop in a thread. Allow 2 crops at a time (semaphore), since originals can exceed 100 megapixels.

- [ ] **Step 1: Write failing tests**
  - `assert spread(list(range(10))) == [0, 3, 6, 9]`, `spread([1, 2]) == [1, 2]`, `spread([]) == []`
  - `test_faces_of_all_merged_records_are_offered`
  - `test_images_deleted_since_the_scan_are_left_out`
  - `test_crop_shows_the_face`: a grey 1000x500 PNG with a red box; the crop's centre pixel is red and its longer side is <= 256.
  - `test_unknown_face_is_404`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `make test-ci`. Expected: all pass.
- [ ] **Step 5:** Commit `Serve face pictures of gallery matches`.

### Task 6: Pictures, merge and dismiss in the plugin

**Files:** Create `plugin/stash-sense-performer-merge.js` (add it to `stash-sense.yml` after `stash-sense-core.js`); modify `plugin/stash_sense_backend.py`, `plugin/stash-sense-recommendations.js` (`renderGalleryFaceMatchDetail`), `plugin/stash-sense.js` (`renderGalleryResults`), `plugin/stash-sense.css`.

**Interfaces, consumes:** Tasks 3-5. **Produces:** `window.StashSense.PerformerMerge` with
- `facesHtml(key) -> string`, `loadFaces(root, galleryId) -> void` (starts when scrolled into view)
- `start({ root, galleryId, candidates, key, onMerged }) -> void`: selection, compare window, merge
- `applyLinks(performerId, key) -> Promise<void>`

Backend modes: `performer_links_list`, `performer_links_compare`, `performer_links_merge` (timeout 300), `performer_links_apply` (timeout 60), `performer_links_remove`, `gallery_faces`, `gallery_face_crop` (data URI like `local_performer_crop`), `identify_gallery_dismiss`. URL-encode ids in paths and queries.

Behaviour:
- Cards get a row of 4 square pictures and a small "Same person..." button. Each picture links to `/images/<id>` in a new tab and has its match percentage as title. With no pictures the row is hidden.
- "Same person..." turns the other undecided cards into choices, with "Compare" and "Cancel" in a bar. A card is disabled with the title "Different performer on StashDB" when it and the chosen ones have different StashDB ids.
- The compare window follows the sketch: a radio per record for the main one, photo, gallery pictures, field rows, "Show only differences" ticked, Cancel and Merge. A record that couldn't be reached says "Details unavailable". A `conflict` is shown and disables Merge.
- `needs_confirmation` asks: "Both are in your library. <remove> will be merged into <keep> and then deleted. This cannot be undone."
- Missing sources after a merge show a toast: "Merged, but <sources> could not be reached, so their details are missing."
- Merged cards show "Also: <source names>" as links.
- After a merge the view reloads its data; nothing is recomputed in the browser.
- Gallery window: Dismiss/Undismiss per performer, dismissed cards greyed out and skipped by Accept All. `applyToGallery` calls `applyLinks` first, which covers add, create and "Add as...".
- The window is a native `<dialog>`: Escape closes it and focus stays inside.

- [ ] **Step 1:** Add the backend modes and check `python -m py_compile plugin/stash_sense_backend.py`.
- [ ] **Step 2:** Write the shared file and wire up both views; `node --check` on each changed JS file. Expected: no output.
- [ ] **Step 3:** Browser check with Playwright against a throwaway page outside the repo that loads the real JS/CSS with a stubbed `fetch`: 3 matches (StashDB, second StashDB, Pornbox). Verify in both views: pictures load, the second StashDB card is disabled, compare hides equal rows, merge leaves two cards, dismiss and undismiss work. Look at the screenshots at 1400 px and 420 px width.
- [ ] **Step 4:** Commit `Merge, compare and check performers in both gallery views`.

### Task 7: "Merged performers" tab

**Files:** Modify `plugin/stash-sense-performer-merge.js`, `plugin/stash-sense.css`.

**Interfaces, consumes:** `performer_links_list`, `performer_links_remove`.

Behaviour: a tab before Settings, added the way `stash-sense-operations.js` adds its own, with `data-tab="merged"`. Per group: photo and name of the main record, link to the library performer if there is one, the other records with source and link, date, and "Remove connection". That asks: "New matches will treat these as separate people again. Added details stay, but the IDs and profile links from the merge are removed from the performer." Empty state: "Nothing merged yet. Use "Same person..." on a gallery match."

- [ ] **Step 1:** Implement; `node --check`.
- [ ] **Step 2:** Extend the browser check: list with two groups, removal takes the row away, empty state, opening the tab directly by URL, switching to every other tab and back.
- [ ] **Step 3:** Commit `Add an overview of merged performers`.

### Task 8: Versions and documentation

**Files:** the version files from Global Constraints, `changelog.txt`, the contributor notes (key files, schema version, how links apply), `README.md` if it describes gallery recommendations.

- [ ] **Step 1:** Bump versions; note in the `MIN_SIDECAR_VERSION` comment why. Run `./scripts/check-version.sh`. Expected: both pairs consistent.
- [ ] **Step 2:** Changelog entries for 0.55.0 (sidecar) and 0.46.0 (plugin, "now requires sidecar v0.55.0+").
- [ ] **Step 3:** Run `make test-ci` and `make lint`. Expected: clean.
- [ ] **Step 4:** Commit `Release notes for merging performers (sidecar 0.55.0, plugin 0.46.0)`. No tag, push or deployment without the user asking.
