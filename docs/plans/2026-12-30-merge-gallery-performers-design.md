# Merge gallery performers: design

## Why

One person often shows up several times in a gallery's matches, once per source (StashDB, other stash-boxes,
catalogue sites). The user wants to say "same person" once, get one complete performer out of it, and not be
asked again. They also want to check a match against the gallery's own pictures without opening the gallery.

Usually the second record is only in a remote source, not in the library.

## Goals

- Mark two or more matches as the same person. Remembered, and respected by gallery, image and scene matching.
- One performer with the data of all sources.
- Face pictures from the gallery on every match.
- Compare the records before merging, without crowding the cards.
- A list of the user's own merges, where a connection can be removed.
- The window behind the gallery button offers dismiss, merge and pictures too.

## Non-goals

- Restoring a deleted performer or reverting filled-in data.
- Choosing values field by field.
- Merge buttons in the scene and image windows (they do respect existing merges).
- Removing connections that come with the downloaded database.

Must not happen: overwriting a value already in the library, or deleting a library performer without asking.

## Behaviour

**Pictures.** Each match shows up to 4 face close-ups, spread from its strongest to its weakest match, since the weak
ones reveal a mix-up. Clicking one opens the image. Works for galleries that were already scanned.

**Merging.** "Same person..." on a card lets the user pick other cards, then opens the compare window: photo,
gallery faces and data per record, with "Show only differences" ticked. One record is the main record. Preselected:

1. StashDB
2. the performer already in the library
3. the best face match

The user can pick another. After merging, the cards become one, which can be added or dismissed as usual.

**At most one StashDB record.** Two different StashDB ids can never be merged: that is a mistake, or a duplicate to fix
on StashDB. So it is StashDB + other sources, or other sources only. This counts every StashDB id involved, including
those on library performers and in earlier merges. Cards that can't be combined are disabled with the reason, and the
sidecar refuses such a merge too.

**Combined data.** Values already in the library always stay. Gaps are filled from the main record, then from the
others. URLs, aliases and stash-box ids of all records are kept. This happens when the performer is added, or
right away if they are already in the library.

**Both in the library** (rare). After a confirmation, the second performer's data and content move to the main one and
the second is deleted. This cannot be undone.

**Later matches.** A match with any merged record counts as the main record, also when only a secondary source matched.
Matches in galleries that are still waiting for review are combined as well.

**Known duplicates.** Records the downloaded database already lists as one person are combined across the whole
gallery, not only within one face. This takes effect when a gallery is scanned (again). These don't appear in the list of the user's own merges.

**Merged performers tab.** Lists the user's merges with photos, sources and date. "Remove connection" makes the
records separate again for new and undecided matches. It also removes the stash-box ids and profile URLs that this
merge added to the library performer, because matching would otherwise reconnect them. Everything else stays.

**Dismiss in the gallery window.** Applies to that gallery, survives a rescan, and is shared with the
recommendations overview in both directions.

## Approaches

- **Undo by saving and recreating the deleted performer**: possible, but the user doesn't need it.
- **Undo by hiding instead of deleting**: clutters the library.
- **Merge for good, keep a record of the connection (chosen)**: simplest, and covers the usual case, where nothing in
  the library is deleted.

## Technical outline

- **Storage:** new tables in `stash_sense.db` (next schema version): one for the user's links (group, universal id, main
  record, display data, what was added to the library performer), one for dismissed performers per gallery.
- **Matching:** the user's links join `performer_link_index`, which `collapse_linked_candidates` and `scene_matcher.py`
  already use. The user's main record outranks the endpoint priority. Changes apply without reloading the index.
- **Galleries:** stored results stay per record and are combined when read, by one helper shared by both views and
  accept/dismiss. Merging or removing a connection therefore never rewrites results. Only undecided records combine.
- **Data:** split the field mapping out of `_enrich_performer_after_create` and reuse it for comparing and filling.
  Stash-box records are fetched live; catalogue records only have what the match carries (name, country, photo, URLs).
  If a source can't be reached, the merge still goes through and the user is told what is missing.
- **Library merge:** fill the gaps first, then the existing `merge_performers`, which only moves content and aliases.
  Delete the second performer only if both steps succeeded.
- **Pictures:** face positions come from `image_fingerprint_faces`. The sidecar crops the original image and the plugin
  fetches it through its proxy, like `/local-performer-crop`. Loaded only when scrolled into view.
- **Versions:** minor bump for sidecar and plugin; the plugin's `MIN_SIDECAR_VERSION` moves to the new sidecar version.

## Tests

- Links: later matches resolve to the main record, also from a secondary source alone; removing separates them again,
  including the ids and URLs on the library performer.
- StashDB rule: two different ids are refused, also through a library performer or an earlier merge; the same id on
  both sides is fine.
- Filling: library values are never overwritten, the order of sources is respected, URLs are not duplicated.
- Library merge: a failed step never deletes a performer.
- Galleries: combining, accepting and dismissing a combined match; dismissals survive a rescan.
- Both gallery views checked in a browser.

## Addition: a photo from the gallery

If no source of an undecided match has a photo, its face pictures can be ticked ("Use"). After the performer was added,
the sidecar cuts a portrait out of the original image and sets it, unless the performer already has a photo
(`POST /performer-links/photo`).
