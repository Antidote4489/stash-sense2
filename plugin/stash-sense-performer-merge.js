/**
 * Stash Sense Performer Merge
 * What both views of a gallery's matches share (the recommendations page and
 * the window of the gallery button): face pictures, and marking several matches
 * as the same person. Also the "Merged" tab.
 */
(function() {
  'use strict';

  const SS = window.StashSense;
  if (!SS) {
    console.error('[Stash Sense] Core module not loaded');
    return;
  }

  const esc = (value) => SS.escapeHtml(String(value ?? ''));
  const isWebUrl = (url) => /^https?:\/\//i.test(url || '');

  async function apiCall(mode, params = {}) {
    const settings = await SS.getSettings();
    const result = await SS.runPluginOperation(mode, { sidecar_url: settings.sidecarUrl, ...params });
    if (result.error) throw new Error(typeof result.error === 'string' ? result.error : 'The request was refused.');
    return result;
  }

  // Adding the last match reloads the page, so messages are shown again after that
  const NOTICES = 'ss-merge-notices';
  const NOTICE_MS = 8000;

  function notify(message, type = 'error') {
    SS.showToast?.(message, type, NOTICE_MS);
    try {
      const notices = JSON.parse(sessionStorage.getItem(NOTICES) || '[]');
      sessionStorage.setItem(NOTICES, JSON.stringify([...notices, { message, type, time: Date.now() }]));
    } catch (e) { /* no storage: shown once */ }
  }

  setTimeout(() => {
    try {
      const notices = JSON.parse(sessionStorage.getItem(NOTICES) || '[]');
      sessionStorage.removeItem(NOTICES);
      notices.filter(n => Date.now() - n.time < 2 * NOTICE_MS).forEach(n => SS.showToast?.(n.message, n.type, NOTICE_MS));
    } catch (e) { /* no storage */ }
  }, 500);

  function photoHtml(url, name) {
    const src = url ? SS.thumbnailUrl(url) : SS.fallbackIconUri('performer');
    return `<img src="${esc(src)}" alt="${esc(name)}" loading="lazy" onerror="window.StashSense.imgFallback(this,'performer')" />`;
  }

  // ==================== Face pictures ====================

  // Every picture is a separate request that starts a Python process in Stash
  const MAX_REQUESTS = 4;
  const waiting = [];
  let running = 0;

  function queued(task) {
    return new Promise((resolve, reject) => {
      waiting.push(() => task().then(resolve, reject));
      const next = () => {
        while (running < MAX_REQUESTS && waiting.length) {
          running += 1;
          waiting.shift()().finally(() => { running -= 1; next(); });
        }
      };
      next();
    });
  }

  // Views are re-rendered after every decision, so keep what was loaded. Failures are tried again.
  const loaded = new Map();

  function once(key, task) {
    if (!loaded.has(key)) {
      const promise = queued(task);
      loaded.set(key, promise);
      promise.catch(() => loaded.delete(key));
      if (loaded.size > 400) loaded.delete(loaded.keys().next().value);
    }
    return loaded.get(key);
  }

  // Faces chosen as the photo of a performer no source has one of: `gallery|match key` -> face
  const photos = new Map();

  /** The photo of a match, from whichever of its merged sources has one. */
  function photoUrl(candidate) {
    return [candidate, ...(candidate.merged || [])].map(c => c.image_url).find(url => url && !url.includes('default=true'));
  }

  /** The pictures of a match, to choose its photo from if it is still undecided and no source has one. */
  function matchFacesHtml(candidate, ids, undecided) {
    return facesHtml(ids, undecided && !photoUrl(candidate) ? candidate.key : null);
  }

  /** Placeholder for the pictures of one match; `ids` are its member_ids. Filled in by loadFaces(). */
  function facesHtml(ids, photoKey = null) {
    return `<div class="ss-face-strip" ${photoKey ? `data-photo-key="${esc(photoKey)}" ` : ''}data-face-ids="${esc(JSON.stringify(ids || []))}">${'<span class="ss-face-slot"></span>'.repeat(4)}</div>`;
  }

  const sameFace = (a, b) => a.image_id === b.image_id && a.performer_id === b.performer_id;

  const fetchFaces = (galleryId, ids) => once(`faces|${galleryId}|${ids.join(',')}`,
    () => apiCall('gallery_faces', { gallery_id: galleryId, performer_ids: ids }));
  const fetchCrop = (face) => once(`crop|${face.image_id}|${face.performer_id}`,
    () => apiCall('gallery_face_crop', { image_id: face.image_id, performer_id: face.performer_id }));

  let preloadRun = 0;

  /** Load the pictures of these gallery recommendations before they are opened. Replaces an earlier call. */
  async function preload(recs) {
    const run = ++preloadRun;
    for (const rec of recs) {
      const galleryId = rec.details.gallery_id || rec.target_id;
      for (const c of rec.details.candidates.filter(c => c.status === 'pending')) {
        const photo = photoUrl(c);
        if (photo) new Image().src = SS.thumbnailUrl(photo);
        try {
          const { faces } = await fetchFaces(galleryId, c.member_ids || [c.stashdb_id]);
          // One at a time, so that an opened gallery doesn't have to wait for these
          for (const face of faces) {
            if (run !== preloadRun) return;
            await fetchCrop(face).catch(() => {});
          }
        } catch (e) { /* tried again when the gallery is opened */ }
        if (run !== preloadRun) return;
      }
    }
  }

  async function fillStrip(strip, galleryId) {
    const ids = JSON.parse(strip.dataset.faceIds);
    try {
      const { faces: found } = ids.length
        ? await fetchFaces(galleryId, ids)
        : { faces: [] };
      const faces = [...found]; // `found` stays cached
      const photo = strip.dataset.photoKey && photos.get(`${galleryId}|${strip.dataset.photoKey}`);
      if (photo && !faces.some(f => sameFace(f, photo))) faces.splice(3, 1, photo); // chosen before a merge
      strip.innerHTML = faces.map((f, i) => {
        const title = `${Math.round(f.confidence * 100)}% match, open the image`;
        const link = `<a class="ss-face-slot" href="/images/${encodeURIComponent(f.image_id)}" target="_blank" rel="noopener" title="${title}" aria-label="${title}"></a>`;
        return strip.dataset.photoKey
          ? `<div class="ss-face-choice">${link}<label><input type="checkbox" aria-label="Use picture ${i + 1} as photo" /> Use</label></div>` : link;
      }).join('');
      if (strip.dataset.photoKey) offerPhotos(strip, faces, `${galleryId}|${strip.dataset.photoKey}`);
      strip.hidden = !faces.length;
      const slots = Array.from(strip.children);
      await Promise.all(faces.map(async (f, i) => {
        try {
          const { data_uri: src } = await fetchCrop(f);
          const img = document.createElement('img');
          img.src = src;
          img.alt = '';
          (slots[i].querySelector('a') || slots[i]).appendChild(img);
        } catch (e) {
          slots[i].remove();
          strip.hidden = !strip.children.length;
          if (strip.hidden) strip.previousElementSibling?.matches('.ss-photo-hint') && strip.previousElementSibling.remove();
        }
      }));
    } catch (e) {
      console.error(`[${SS.PLUGIN_NAME}] Could not load the pictures of a match:`, e);
      strip.hidden = true;
    }
  }

  function offerPhotos(strip, faces, photoKey) {
    if (!faces.length) return;
    strip.insertAdjacentHTML('beforebegin', '<div class="ss-merge-hint ss-photo-hint">No source has a photo. Use one of these?</div>');
    const boxes = Array.from(strip.querySelectorAll('input'));
    boxes.forEach((box, i) => {
      const saved = photos.get(photoKey);
      box.checked = !!saved && sameFace(saved, faces[i]);
      box.addEventListener('change', () => {
        boxes.forEach(other => { if (other !== box) other.checked = false; });
        if (box.checked) photos.set(photoKey, faces[i]);
        else photos.delete(photoKey);
      });
    });
  }

  /** Give a performer that was just added the photo chosen for their match, if any. They are added either way. */
  async function applyPhoto(galleryId, key, performerId) {
    const face = photos.get(`${galleryId}|${key}`);
    if (!face || !performerId) return;
    try {
      const { changed } = await apiCall('performer_links_photo', {
        performer_id: String(performerId), image_id: face.image_id, face_performer_id: face.performer_id,
      });
      photos.delete(`${galleryId}|${key}`);
      if (!changed) notify('The performer already has a photo, so it was kept.', 'info');
    } catch (e) {
      console.error(`[${SS.PLUGIN_NAME}] Could not set the photo of performer ${performerId}:`, e);
      notify(`Added, but the photo could not be set: ${e.message}`);
    }
  }

  function loadFaces(root, galleryId) {
    const observer = new IntersectionObserver((entries) => {
      entries.filter(e => e.isIntersecting).forEach(({ target }) => {
        observer.unobserve(target);
        fillStrip(target, galleryId);
      });
    }, { rootMargin: '200px' });
    root.querySelectorAll('.ss-face-strip').forEach(strip => observer.observe(strip));
  }

  // ==================== On the cards ====================

  /** The other sources of a merged match, as links. */
  function mergedHtml(candidate) {
    if (!candidate.merged?.length) return '';
    return `<div class="ss-merged-with">Also: ${candidate.merged.map(recordLink).join(', ')}</div>`;
  }

  function sourceOf(record) {
    return record.endpoint === 'local' ? 'Your library' : (record.source || record.endpoint || 'Unknown source');
  }

  function recordLink(record) {
    const [domain, ...id] = String(record.key || '').split(':');
    let url = record.profile_url || record.catalogue_url;
    if (domain === 'local') url = `/performers/${encodeURIComponent(id.join(':'))}`;
    else if (!record.source && domain.includes('.')) url = `https://${domain}/performers/${encodeURIComponent(id.join(':'))}`;
    const label = esc(sourceOf(record));
    return isWebUrl(url) || domain === 'local'
      ? `<a href="${esc(url)}" target="_blank" rel="noopener" class="ss-link" title="${esc(record.name)}">${label}</a>`
      : `<span title="${esc(record.name)}">${label}</span>`;
  }

  function buttonHtml(candidate) {
    return `<button type="button" class="ss-btn ss-btn-tiny ss-btn-secondary ss-merge-start-btn" data-key="${esc(candidate.key)}">Same person...</button>`;
  }

  function differentOnStashDb(chosen, candidate) {
    const known = new Set(chosen.flatMap(c => c.stashdb_ids || []));
    const own = candidate.stashdb_ids || [];
    return known.size > 0 && own.length > 0 && !own.some(id => known.has(id));
  }

  /**
   * Let the user choose the other matches of one person, compare and merge them.
   * `root` contains a [data-merge-key] element per undecided match. `onMerged`
   * is called once the sidecar has merged them, to load the results again.
   * `others`: keys that are ticked from the start.
   */
  function start({ root, galleryId, candidates, key, others = [], onMerged }) {
    root.querySelector('.ss-merge-bar')?._cancel();
    const first = candidates.find(c => c.key === key);
    const chosen = new Set([key, ...others]);
    const added = [];

    const bar = document.createElement('div');
    bar.className = 'ss-merge-bar';
    bar.innerHTML = `
      <span>Who else is <strong>${esc(first.name)}</strong>?</span>
      <span class="ss-merge-bar-actions">
        <button type="button" class="ss-btn ss-btn-primary ss-btn-sm" data-action="compare" disabled>Compare</button>
        <button type="button" class="ss-btn ss-btn-secondary ss-btn-sm" data-action="cancel">Cancel</button>
      </span>`;
    const compareBtn = bar.querySelector('[data-action="compare"]');

    const cancel = () => {
      root.classList.remove('ss-merge-choosing');
      [bar, ...added].forEach(el => el.remove());
    };
    bar._cancel = cancel;

    const update = () => {
      const chosenCandidates = candidates.filter(c => chosen.has(c.key));
      added.forEach(label => {
        const box = label.querySelector('input');
        const c = candidates.find(x => x.key === box.value);
        const blocked = !box.checked && differentOnStashDb(chosenCandidates, c);
        box.disabled = blocked || c.key === key;
        label.classList.toggle('ss-merge-choice-blocked', blocked);
        label.title = blocked ? 'Different performer on StashDB' : '';
        label.querySelector('span').textContent = blocked ? 'Different performer on StashDB' : 'Same person';
      });
      compareBtn.disabled = chosen.size < 2;
    };

    root.querySelectorAll('[data-merge-key]').forEach(card => {
      const label = document.createElement('label');
      label.className = 'ss-merge-choice';
      label.innerHTML = '<input type="checkbox" /> <span></span>';
      const box = label.querySelector('input');
      box.value = card.dataset.mergeKey;
      box.checked = chosen.has(box.value);
      box.addEventListener('change', () => {
        if (box.checked) chosen.add(box.value);
        else chosen.delete(box.value);
        update();
      });
      card.appendChild(label);
      added.push(label);
    });

    bar.querySelector('[data-action="cancel"]').addEventListener('click', cancel);
    compareBtn.addEventListener('click', () => openCompare({
      galleryId,
      keys: [...chosen],
      onMerged: (mainKey) => {
        const photo = [...chosen].map(k => photos.get(`${galleryId}|${k}`)).find(Boolean);
        if (photo) photos.set(`${galleryId}|${mainKey}`, photo);
        cancel();
        onMerged();
      },
    }));
    root.classList.add('ss-merge-choosing');
    root.appendChild(bar);
    update();
    added.map(label => label.querySelector('input:not(:disabled)')).find(Boolean)?.focus({ preventScroll: true });
  }

  /**
   * Point out matches that might be one person, and why, above `cards`. Call it
   * again whenever `candidates` (the undecided ones) change. Takes the options
   * of start().
   */
  function showHints({ root, cards, hints, candidates, ...options }) {
    root.querySelector('.ss-person-hints')?.remove();
    const byKey = new Map(candidates.map(c => [c.key, c]));
    const label = (key) => {
      const c = byKey.get(key);
      return `<strong>${esc(c.name)}</strong> (${esc(sourceOf(c))})`;
    };
    const box = document.createElement('div');
    box.className = 'ss-person-hints';
    for (const hint of hints || []) {
      const reasons = hint.reasons
        .map(r => ({ text: r.text, keys: r.keys.filter(k => byKey.has(k)) }))
        .filter(r => r.keys.length > 1);
      const keys = hint.keys.filter(k => reasons.some(r => r.keys.includes(k)));
      if (!keys.length) continue;
      const row = document.createElement('div');
      row.className = 'ss-person-hint';
      row.innerHTML = `
        <div>
          These ${keys.length} might be the same person: ${keys.map(label).join(', ')}
          <ul>${reasons.map(r => `<li>${esc(r.text)}${r.keys.length < keys.length ? `: ${r.keys.map(label).join(', ')}` : ''}</li>`).join('')}</ul>
        </div>
        <button type="button" class="ss-btn ss-btn-secondary ss-btn-sm">Same person...</button>`;
      row.querySelector('button').addEventListener('click', () => {
        start({ root, candidates, key: keys[0], others: keys.slice(1), ...options });
        cards.querySelector(`[data-merge-key="${CSS.escape(keys[0])}"]`)?.scrollIntoView({ block: 'nearest' });
      });
      box.appendChild(row);
    }
    if (box.children.length) cards.before(box);
  }

  // ==================== Compare window ====================

  const FIELDS = [
    ['name', 'Name'], ['alias_list', 'Aliases'], ['birthdate', 'Born'], ['death_date', 'Died'], ['gender', 'Gender'],
    ['country', 'Country'], ['ethnicity', 'Ethnicity'], ['eye_color', 'Eyes'], ['hair_color', 'Hair'],
    ['height_cm', 'Height (cm)'], ['weight', 'Weight (kg)'], ['measurements', 'Measurements'], ['fake_tits', 'Breast type'],
    ['career_length', 'Career'], ['tattoos', 'Tattoos'], ['piercings', 'Piercings'], ['urls', 'Links'],
  ];

  function valueHtml(field, value) {
    if (!value || (Array.isArray(value) && !value.length)) return '<span class="ss-merge-none">&ndash;</span>';
    if (field === 'urls') {
      return value.map(url => {
        const label = esc(url.replace(/^https?:\/\/(www\.)?/i, '').replace(/\/$/, ''));
        return isWebUrl(url) ? `<a href="${esc(url)}" target="_blank" rel="noopener" class="ss-link">${label}</a>` : label;
      }).join('<br>');
    }
    return esc(Array.isArray(value) ? value.join(', ') : value);
  }

  function rowHtml([field, label], records) {
    const values = records.map(r => r.fields[field]);
    if (!values.some(v => (Array.isArray(v) ? v.length : v))) return '';
    const comparable = values.map(v => JSON.stringify(Array.isArray(v) ? [...v].sort() : (v ?? null)).toLowerCase());
    const same = comparable.every(v => v === comparable[0]);
    return `<tr class="${same ? 'ss-merge-same' : ''}"><th scope="row">${label}</th>${values.map(v => `<td>${valueHtml(field, v)}</td>`).join('')}</tr>`;
  }

  let openDialog = null;
  SS.onNavigate(() => openDialog?.close());

  async function openCompare({ galleryId, keys, onMerged }) {
    // A real dialog: Escape closes it, and focus stays inside
    const dialog = document.createElement('dialog');
    dialog.className = 'ss-merge-dialog';
    dialog.setAttribute('aria-label', 'Same person?');
    dialog.innerHTML = '<h3>Same person?</h3><div class="ss-merge-content"><div class="ss-spinner"></div></div>';
    dialog.tabIndex = -1;
    let busy = false;
    // The windows below listen for Escape too, and get it when the focused button was just disabled
    const onKey = (e) => {
      if (e.key !== 'Escape') return;
      e.stopPropagation();
      e.preventDefault();
      if (!busy) dialog.close();
    };
    document.addEventListener('keydown', onKey, true);
    dialog.addEventListener('cancel', (e) => { if (busy) e.preventDefault(); });
    dialog.addEventListener('close', () => {
      document.removeEventListener('keydown', onKey, true);
      dialog.remove();
      if (openDialog === dialog) openDialog = null;
    });
    document.body.appendChild(dialog);
    dialog.showModal();
    openDialog = dialog;
    const content = dialog.querySelector('.ss-merge-content');

    let data;
    try {
      data = await apiCall('performer_links_compare', { gallery_id: galleryId, keys });
    } catch (e) {
      content.innerHTML = `<p class="ss-merge-error">${esc(e.message)}</p><div class="ss-merge-actions"><button type="button" class="ss-btn ss-btn-secondary">Close</button></div>`;
      content.querySelector('button').addEventListener('click', () => dialog.close());
      return;
    }

    const { records } = data;
    content.innerHTML = `
      <p class="ss-merge-hint">Choose the main record. Its details are used first, the others fill in what is missing. All links and aliases are kept, and nothing in your library is overwritten.</p>
      <div class="ss-merge-table-wrap"><table class="ss-merge-table">
        <thead><tr><td></td>${records.map(r => `
          <th scope="col"><label>
            <span class="ss-merge-photo">${photoHtml(r.image_url, r.name)}</span>
            <span><input type="radio" name="ss-merge-main" value="${esc(r.key)}" ${r.key === data.default_main ? 'checked' : ''} /> ${r.source === 'local' ? 'Your library' : esc(r.source)}</span>
          </label>
          ${r.is_library && r.source !== 'local' ? '<small>In your library</small>' : ''}
          ${r.reached ? '' : '<small class="ss-merge-error">Details unavailable</small>'}</th>`).join('')}</tr></thead>
        <tbody>
          <tr><th scope="row">In this gallery</th>${records.map(r => `<td>${facesHtml(r.member_ids)}</td>`).join('')}</tr>
          ${FIELDS.map(f => rowHtml(f, records)).join('')}
        </tbody>
      </table></div>
      <label class="ss-toggle-label"><input type="checkbox" data-role="differences" checked /> <span>Show only differences</span></label>
      <p class="ss-merge-message ss-merge-error" role="alert">${esc(data.conflict || '')}</p>
      <div class="ss-merge-actions">
        <button type="button" class="ss-btn ss-btn-secondary" data-action="cancel">Cancel</button>
        <button type="button" class="ss-btn ss-btn-primary" data-action="merge" ${data.conflict ? 'disabled' : ''}>Merge</button>
      </div>`;
    loadFaces(content, galleryId);

    const table = content.querySelector('table');
    const differences = content.querySelector('[data-role="differences"]');
    const showDifferences = () => table.classList.toggle('ss-merge-only-differences', differences.checked);
    differences.addEventListener('change', showDifferences);
    showDifferences();

    const message = content.querySelector('.ss-merge-message');
    const mergeBtn = content.querySelector('[data-action="merge"]');
    const cancelBtn = content.querySelector('[data-action="cancel"]');
    let confirmed = [];

    const reset = () => {
      confirmed = [];
      message.textContent = '';
      mergeBtn.textContent = 'Merge';
      mergeBtn.classList.remove('ss-btn-danger');
    };
    content.querySelectorAll('[name="ss-merge-main"]').forEach(radio => radio.addEventListener('change', () => {
      if (!data.conflict) reset();
    }));
    cancelBtn.addEventListener('click', () => dialog.close());
    mergeBtn.addEventListener('click', async () => {
      const controls = Array.from(content.querySelectorAll('input, button'));
      const mainKey = content.querySelector('[name="ss-merge-main"]:checked').value;
      busy = true;
      dialog.focus();
      controls.forEach(el => { el.disabled = true; });
      mergeBtn.textContent = 'Merging...';
      try {
        const result = await apiCall('performer_links_merge', {
          gallery_id: galleryId, keys, confirm_remove: confirmed, main_key: mainKey,
        });
        if (result.needs_confirmation) {
          confirmed = result.remove.map(p => p.id);
          const lost = [...new Set(result.remove.flatMap(p => p.lost))]
            .map(f => (FIELDS.find(([field]) => field === f)?.[1] || f.replace('100', '').replace(/_/g, ' ')).toLowerCase());
          message.textContent = `${result.remove.length > 1 ? 'Several of them' : 'Both'} are in your library. ${result.remove.map(p => p.name).join(', ')} will be merged into ${result.keep.name} and then deleted. This cannot be undone. Not kept: ${[...lost, 'custom fields'].join(', ')}.`;
          mergeBtn.textContent = 'Merge and delete';
          mergeBtn.classList.add('ss-btn-danger');
          return;
        }
        dialog.close();
        reportMissing(result.missing_sources);
        if (result.not_deleted?.length) notify(`Merged, but ${result.not_deleted.join(', ')} could not be deleted from Stash.`);
        onMerged(mainKey);
      } catch (e) {
        reset();
        message.textContent = e.message;
        if (!dialog.isConnected) notify(`Could not merge the performers: ${e.message}`);
      } finally {
        busy = false;
        controls.forEach(el => { el.disabled = false; });
        if (dialog.isConnected) mergeBtn.focus();
      }
    });
  }

  function reportMissing(sources) {
    if (sources?.length) {
      notify(`The details from ${sources.join(', ')} could not be added.`);
    }
  }

  /** Complete the library performer chosen or created for a merged match. Throws if they are someone else on StashDB. */
  async function applyLinks(performerId, key) {
    reportMissing((await apiCall('performer_links_apply', { performer_id: String(performerId), key })).missing_sources);
  }

  // ==================== "Merged" tab ====================

  function groupHtml(group) {
    const [main, ...others] = group.records;
    const date = new Date(`${group.created_at.replace(' ', 'T')}Z`).toLocaleDateString();
    return `
      <li class="ss-merged-group" data-group-id="${group.group_id}">
        <span class="ss-merge-photo">${photoHtml(main.image_url, main.name)}</span>
        <div class="ss-merged-info">
          <strong>${esc(main.name)}</strong>
          <span>${recordLink(main)} and ${others.map(r => `${esc(r.name)} (${recordLink(r)})`).join(', ')}</span>
          <span class="ss-merge-hint">Merged ${date}${group.local_performer_id
            ? ` &middot; <a href="/performers/${encodeURIComponent(group.local_performer_id)}" target="_blank" rel="noopener" class="ss-link">In your library</a>` : ''}</span>
        </div>
        <div class="ss-merged-remove"><button type="button" class="ss-btn ss-btn-secondary ss-btn-sm">Remove connection</button></div>
      </li>`;
  }

  async function renderMerged(panel) {
    panel.innerHTML = '<div class="ss-spinner"></div>';
    let groups;
    try {
      ({ groups } = await apiCall('performer_links_list'));
    } catch (e) {
      panel.innerHTML = `<p class="ss-merge-error">Could not load the merged performers: ${esc(e.message)}</p>`;
      return;
    }
    if (!groups.length) {
      panel.innerHTML = '<p class="ss-merge-hint">Nothing merged yet. Use "Same person..." on a gallery match.</p>';
      return;
    }
    panel.innerHTML = `
      <p class="ss-merge-hint">Performers you marked as the same person.</p>
      <ul class="ss-merged-list">${groups.map(groupHtml).join('')}</ul>`;
    panel.querySelectorAll('.ss-merged-group').forEach(row => {
      const area = row.querySelector('.ss-merged-remove');
      const askHtml = area.innerHTML;
      const ask = () => {
        area.innerHTML = askHtml;
        area.querySelector('button').addEventListener('click', confirm);
      };
      const confirm = () => {
        area.innerHTML = `
          <p>New matches will treat these as separate people again. Added details stay, but the IDs and profile links from the merge are removed from the performer.</p>
          <button type="button" class="ss-btn ss-btn-danger ss-btn-sm" data-action="remove">Remove connection</button>
          <button type="button" class="ss-btn ss-btn-secondary ss-btn-sm" data-action="keep">Keep</button>`;
        area.querySelector('[data-action="keep"]').addEventListener('click', () => { ask(); area.querySelector('button').focus(); });
        const remove = area.querySelector('[data-action="remove"]');
        remove.focus();
        remove.addEventListener('click', async () => {
          area.querySelectorAll('button').forEach(b => { b.disabled = true; });
          remove.textContent = 'Removing...';
          try {
            await apiCall('performer_links_remove', { group_id: Number(row.dataset.groupId) });
            SS.PerformerMerge.changed = true;
            await renderMerged(panel);
          } catch (e) {
            ask();
            SS.showToast?.(`Could not remove the connection: ${e.message}`, 'error', 6000);
          }
        });
      };
      ask();
    });
  }

  function injectTab() {
    const tabBar = document.querySelector('#ss-recommendations .ss-page-tabs');
    if (!tabBar || document.getElementById('ss-merged')) return;
    const settingsTab = tabBar.querySelector('[data-tab="settings"]');
    const settingsPanel = document.getElementById('ss-settings');
    if (!settingsTab || !settingsPanel) return;

    const tab = SS.createElement('button', {
      className: 'ss-page-tab', textContent: 'Merged', attrs: { 'data-tab': 'merged' },
    });
    settingsTab.before(tab);
    const panel = SS.createElement('div', { id: 'ss-merged', className: 'ss-page-panel', attrs: { 'data-panel': 'merged' } });
    settingsPanel.before(panel);

    const show = (name) => {
      panel.style.display = name === 'merged' ? '' : 'none';
      if (name === 'merged') renderMerged(panel);
    };
    // The active state, the URL and the other panels are handled by the settings and operations modules
    tabBar.addEventListener('click', (e) => {
      const name = e.target.closest('.ss-page-tab')?.dataset.tab;
      if (name) show(name);
    });
    const current = SS.getTabFromUrl();
    if (current === 'merged') tab.classList.add('active');
    show(current);
  }

  SS.onNavigate((route) => {
    if (route.type === 'plugin') setTimeout(injectTab, 900); // after the other tabs
  });
  if (SS.getRoute().type === 'plugin') setTimeout(injectTab, 900);

  SS.PerformerMerge = {
    matchFacesHtml, photoUrl, loadFaces, preload, mergedHtml, buttonHtml, start, showHints, applyLinks, applyPhoto, reportMissing,
    forgetFaces: () => loaded.clear(),
  };
})();
